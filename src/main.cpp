#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <cerrno>
#include <fcntl.h>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#ifdef __x86_64__
#include <x86intrin.h>
#include <cpuid.h>
#endif

namespace {

struct ProgramOptions {
    uint64_t iterations = 20000;
    uint64_t warmup = 2000;
    int package = -1; // -1: auto
    bool includeHyperthreads = false;
    bool csv = false;
};

uint64_t readFileUint(const std::string& path) {
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		int e = errno;
		throw std::runtime_error("open " + path + ": " + std::string(std::strerror(e)));
	}
	char buf[64];
	ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
	::close(fd);
	if (n <= 0) {
		int e = (n < 0 ? errno : 0);
		throw std::runtime_error("read " + path + (n < 0 ? ": " + std::string(std::strerror(e)) : ": empty"));
	}
	buf[n] = '\0';
	return std::strtoull(buf, nullptr, 10);
}

struct CpuInfo { int cpuId; int packageId; int coreId; };
// Define default ordering by cpuId to avoid repeating comparators at call sites
inline bool operator<(const CpuInfo& a, const CpuInfo& b) { return a.cpuId < b.cpuId; }

// Return the list of logical CPUs allowed for this process by current affinity.
// Uses sched_getaffinity() to obtain cpu_set_t, then iterates 0.._SC_NPROCESSORS_CONF-1
// and keeps CPUs for which CPU_ISSET(i, &set) is true (i.e. bit is set in the mask).
// This honors taskset/cgroups/container constraints and prevents pinning to disallowed CPUs.
std::vector<int> getAllowedCpusMask() {
	cpu_set_t set;
	CPU_ZERO(&set);
	if (sched_getaffinity(0, sizeof(set), &set) != 0) {
		int e = errno;
		throw std::runtime_error(std::string("sched_getaffinity: ") + std::strerror(e));
	}
	long nconf = sysconf(_SC_NPROCESSORS_CONF);
	if (nconf <= 0) throw std::runtime_error("sysconf(_SC_NPROCESSORS_CONF) returned <= 0");
	std::vector<int> cpus;
	for (int i = 0; i < nconf; ++i) {
		// CPU_ISSET tests bit i in cpu_set_t: true means CPU i is allowed by affinity
		if (CPU_ISSET(i, &set)) cpus.push_back(i);
	}
	return cpus;
}

std::vector<CpuInfo> detectTopology(const std::vector<int>& allowed, std::optional<int> onlyPackage, bool includeHyperthreads) {
	std::vector<CpuInfo> infos;
	infos.reserve(allowed.size());
	for (int cpuId : allowed) {
		std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpuId) + "/topology/";
		int pkg = static_cast<int>(readFileUint(base + "physical_package_id"));
		int core = static_cast<int>(readFileUint(base + "core_id"));
		infos.push_back({cpuId, pkg, core});
	}
	// Determine default package if not specified
	int targetPkg = onlyPackage.has_value() ? *onlyPackage : (infos.empty() ? 0 : infos.front().packageId);
	// Filter by package
	std::vector<CpuInfo> pkgInfos;
	pkgInfos.reserve(infos.size());
	for (const auto& ci : infos) if (ci.packageId == targetPkg) pkgInfos.push_back(ci);
	if (pkgInfos.empty()) throw std::runtime_error("No CPUs found for selected package");
	// Select CPUs: either all logical (includeHyperthreads) or only one per core
    if (includeHyperthreads) {
		std::sort(pkgInfos.begin(), pkgInfos.end());
		return pkgInfos;
	} else {
		// Select physical cores: group logical CPUs by topology core_id within the package.
		// All SMT/hyperthreads of one physical core share the same core_id in
		// /sys/devices/system/cpu/cpuN/topology/core_id. For each group we pick
		// exactly one representative logical CPU (the smallest cpuId) so that the
		// benchmark uses one thread per physical core and does not include hyperthreads.
		std::map<int, int> coreToCpu; // maps core_id -> representative (smallest) cpuId
		for (const auto& ci : pkgInfos) {
			auto it = coreToCpu.find(ci.coreId);
			if (it == coreToCpu.end() || ci.cpuId < it->second) coreToCpu[ci.coreId] = ci.cpuId;
		}
		std::vector<CpuInfo> phys;
		phys.reserve(coreToCpu.size());
		for (const auto& [core, cpu] : coreToCpu) phys.push_back({cpu, targetPkg, core}); // one logical per physical core
		std::sort(phys.begin(), phys.end());
		return phys;
	}
}

void setThreadAffinitySelf(int cpuId) {
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(cpuId, &set);
	int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
	if (rc != 0) {
		throw std::runtime_error(std::string("pthread_setaffinity_np: ") + std::strerror(rc));
	}
}

#ifdef __x86_64__
static inline uint64_t rdtsc_serialized() {
	unsigned int aux;
	return __rdtscp(&aux);
}
#else
static inline uint64_t rdtsc_serialized() {
	// Fallback to clock; much slower/less precise but keeps code compiling
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}
#endif

#ifdef __x86_64__
static bool cpuHasInvariantTSC() {
	unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
	unsigned int maxLeaf = __get_cpuid_max(0x80000000u, nullptr);
	if (maxLeaf < 0x80000007u) return false;
	if (!__get_cpuid(0x80000007u, &eax, &ebx, &ecx, &edx)) return false;
	return (edx & (1u << 8)) != 0; // Invariant TSC
}
#else
static bool cpuHasInvariantTSC() { return false; }
#endif

double calibrateNsPerCycle(unsigned calibMs, int pinCpu) {
	setThreadAffinitySelf(pinCpu);
	struct timespec ts0{}, ts1{};
	uint64_t c0 = rdtsc_serialized();
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts0);
	struct timespec req{ static_cast<time_t>(calibMs / 1000), static_cast<long>((calibMs % 1000) * 1000000L) };
	nanosleep(&req, nullptr);
	uint64_t c1 = rdtsc_serialized();
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
	uint64_t ns = static_cast<uint64_t>(ts1.tv_sec - ts0.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts1.tv_nsec - ts0.tv_nsec);
	uint64_t dc = c1 - c0;
	if (dc == 0) dc = 1;
	return static_cast<double>(ns) / static_cast<double>(dc);
}

struct alignas(64) CacheLine64 {
	std::atomic<uint64_t> value;
	char pad[64 - sizeof(std::atomic<uint64_t>)];
};
static_assert(sizeof(CacheLine64) == 64, "CacheLine64 must be 64 bytes");

struct SharedMailbox {
	CacheLine64 a2b0;
	CacheLine64 a2b1; // used only for 2-line test; adjacent
	CacheLine64 b2a0;
	CacheLine64 b2a1; // used only for 2-line test; adjacent
	std::atomic<bool> ready;
	SharedMailbox() {
		a2b0.value.store(0, std::memory_order_relaxed);
		a2b1.value.store(0, std::memory_order_relaxed);
		b2a0.value.store(0, std::memory_order_relaxed);
		b2a1.value.store(0, std::memory_order_relaxed);
		ready.store(false, std::memory_order_relaxed);
	}
};

static inline void cpu_relax() {
#if defined(__x86_64__)
	_mm_pause();
#else
	__asm__ __volatile__("" ::: "memory");
#endif
}

struct MeasureArgs {
	int cpuSender;
	int cpuReceiver;
	uint64_t warmup;
	uint64_t iterations;
	bool twoLines;
};

// Ping-pong round-trip measurement between two CPUs.
// Sender (cpuSender) publishes increasing seq to A->B cache line(s),
// receiver (cpuReceiver) waits for the same seq and immediately acknowledges
// back via B->A line(s). Sender measures cycles between t0 (before publish)
// and t1 (after receiving ack). Warmup iterations are executed but not
// recorded. If twoLines=true, both directions use two adjacent cache lines.
// The returned samples are full round-trip cycles; one-way stats are derived
// later as round-trip/2.
std::vector<uint64_t> measureRoundTripCycles(const MeasureArgs& args) {
	SharedMailbox shared;
	std::vector<uint64_t> samples;
	samples.reserve(args.iterations);
	// Receiver thread
	std::thread receiver([&]() {
		setThreadAffinitySelf(args.cpuReceiver);
		shared.ready.store(true, std::memory_order_release);
		uint64_t seqMax = args.warmup + args.iterations;
		for (uint64_t seq = 1; seq <= seqMax; ++seq) {
			// Wait for sender's message
			while (shared.a2b0.value.load(std::memory_order_acquire) != seq) cpu_relax();
			if (args.twoLines) {
				while (shared.a2b1.value.load(std::memory_order_acquire) != seq) cpu_relax();
			}
			// Ack back
			shared.b2a0.value.store(seq, std::memory_order_release);
			if (args.twoLines) shared.b2a1.value.store(seq, std::memory_order_release);
		}
	});
	// Sender (measuring) thread
	std::thread sender([&]() {
		setThreadAffinitySelf(args.cpuSender);
		// wait until receiver announced ready
		while (!shared.ready.load(std::memory_order_acquire)) cpu_relax();
		uint64_t seqMax = args.warmup + args.iterations;
		for (uint64_t seq = 1; seq <= seqMax; ++seq) {
			uint64_t t0 = rdtsc_serialized();
			shared.a2b0.value.store(seq, std::memory_order_release);
			if (args.twoLines) shared.a2b1.value.store(seq, std::memory_order_release);
			// wait for receiver ack
			while (shared.b2a0.value.load(std::memory_order_acquire) != seq) cpu_relax();
			if (args.twoLines) {
				while (shared.b2a1.value.load(std::memory_order_acquire) != seq) cpu_relax();
			}
			uint64_t t1 = rdtsc_serialized();
			if (seq > args.warmup) samples.push_back(t1 - t0);
		}
	});
	receiver.join();
	sender.join();
	return samples;
}

// Direct one-way measurement: sender writes timestamp to forward line(s),
// receiver detects change, reads timestamp, takes its own TSC and computes delta.
// Ack line(s) are used only for pacing and are not part of the measured path.
std::vector<uint64_t> measureOneWayCycles(const MeasureArgs& args) {
	SharedMailbox shared;
	std::vector<uint64_t> samples;
	samples.reserve(args.iterations);
	// Receiver thread
	std::thread receiver([&]() {
		setThreadAffinitySelf(args.cpuReceiver);
		uint64_t last0 = 0;
		shared.ready.store(true, std::memory_order_release);
		uint64_t seqMax = args.warmup + args.iterations;
		for (uint64_t seq = 1; seq <= seqMax; ++seq) {
			// wait for new message (timestamp changed)
			uint64_t v0;
			while ((v0 = shared.a2b0.value.load(std::memory_order_acquire)) == last0) cpu_relax();
			if (args.twoLines) {
				while (shared.a2b1.value.load(std::memory_order_acquire) == last0) cpu_relax();
			}
			uint64_t t1 = rdtsc_serialized();
			uint64_t t0 = v0; // timestamp written by sender
			if (seq > args.warmup) samples.push_back(t1 - t0);
			last0 = v0;
			// acknowledge to pace the sender
			shared.b2a0.value.store(seq, std::memory_order_release);
			if (args.twoLines) shared.b2a1.value.store(seq, std::memory_order_release);
		}
	});
	// Sender (publisher)
	std::thread sender([&]() {
		setThreadAffinitySelf(args.cpuSender);
		while (!shared.ready.load(std::memory_order_acquire)) cpu_relax();
		uint64_t seqMax = args.warmup + args.iterations;
		for (uint64_t seq = 1; seq <= seqMax; ++seq) {
			uint64_t t0 = rdtsc_serialized();
			shared.a2b0.value.store(t0, std::memory_order_release);
			if (args.twoLines) shared.a2b1.value.store(t0, std::memory_order_release);
			// wait for receiver ack to pace
			while (shared.b2a0.value.load(std::memory_order_acquire) != seq) cpu_relax();
			if (args.twoLines) {
				while (shared.b2a1.value.load(std::memory_order_acquire) != seq) cpu_relax();
			}
		}
	});
	receiver.join();
	sender.join();
	return samples;
}

struct LatencyStats { uint64_t medianNs; uint64_t p90Ns; uint64_t p95Ns; };

LatencyStats summarizeCyclesNs(const std::vector<uint64_t>& cycles, double nsPerCycle, long double scale) {
	if (cycles.empty()) return {0,0,0};
	std::vector<uint64_t> v = cycles;
	std::sort(v.begin(), v.end());
	const size_t n = v.size();
	auto idx = [&](double p){ return static_cast<size_t>(p * (n - 1)); };
	uint64_t med = v[idx(0.5)];
	uint64_t p90 = v[idx(0.90)];
	uint64_t p95 = v[idx(0.95)];
	auto toNs = [&](uint64_t c){ return static_cast<uint64_t>( static_cast<long double>(c) * nsPerCycle * scale ); };
	return { toNs(med), toNs(p90), toNs(p95) };
}

void printMatrix(const std::vector<int>& cpuIds, const std::vector<std::vector<LatencyStats>>& mat, const char* title, bool csv) {
	const size_t N = cpuIds.size();
	if (csv) {
		// Three CSV blocks: median, p90, p95
        auto printBlock = [&](auto getter, const char* metric){
			std::cout << title << "," << metric << "\n";
			std::cout << "cpu";
			for (size_t j = 0; j < N; ++j) std::cout << "," << cpuIds[j];
			std::cout << "\n";
			for (size_t i = 0; i < N; ++i) {
				std::cout << cpuIds[i];
				for (size_t j = 0; j < N; ++j) {
					if (i == j) {
						std::cout << ",NA";
					} else {
						uint64_t v = getter(mat[i][j]);
						std::cout << "," << v;
					}
				}
				std::cout << "\n";
			}
		};
        printBlock([](const LatencyStats& r){ return r.medianNs; }, "median_ns");
        printBlock([](const LatencyStats& r){ return r.p90Ns; }, "p90_ns");
        printBlock([](const LatencyStats& r){ return r.p95Ns; }, "p95_ns");
	} else {
        auto printBlock = [&](auto getter, const char* metric){
			std::cout << "\n" << title << " [" << metric << "] (ns)\n";
			std::cout << "     ";
			for (size_t j = 0; j < N; ++j) {
				char hbuf[32];
				std::snprintf(hbuf, sizeof(hbuf), "%6d", cpuIds[j]);
				std::cout << " " << hbuf;
			}
			std::cout << "\n";
			for (size_t i = 0; i < N; ++i) {
				std::cout << (cpuIds[i] < 10 ? "  " : (cpuIds[i] < 100 ? " " : "")) << cpuIds[i] << ":";
				for (size_t j = 0; j < N; ++j) {
					if (i == j) {
						const char* na = "    NA"; // width 6 to align with numbers
						std::cout << " " << na;
					} else {
						uint64_t v = getter(mat[i][j]);
						char buf[32];
						std::snprintf(buf, sizeof(buf), "%6" PRIu64, v);
						std::cout << " " << buf;
					}
				}
				std::cout << "\n";
			}
		};
        printBlock([](const LatencyStats& r){ return r.medianNs; }, "median");
        printBlock([](const LatencyStats& r){ return r.p90Ns; }, "p90");
        printBlock([](const LatencyStats& r){ return r.p95Ns; }, "p95");
	}
}

ProgramOptions parseArgs(int argc, char** argv) {
	ProgramOptions opt;
	for (int i = 1; i < argc; ++i) {
		std::string a(argv[i]);
		auto needVal = [&](int i){ if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a); };
		if (a == "--iterations") { needVal(i); opt.iterations = std::strtoull(argv[++i], nullptr, 10); }
		else if (a == "--warmup") { needVal(i); opt.warmup = std::strtoull(argv[++i], nullptr, 10); }
		else if (a == "--package") { needVal(i); opt.package = std::atoi(argv[++i]); }
		else if (a == "--include-ht") { opt.includeHyperthreads = true; }
		else if (a == "--csv") { opt.csv = true; }
		else if (a == "-h" || a == "--help") {
            std::cout << "Usage: " << argv[0] << " [--iterations N] [--warmup N] [--package ID] [--include-ht] [--csv]\n";
			std::exit(0);
		}
	}
	return opt;
}

} // namespace

int main(int argc, char** argv) {
	try {
		ProgramOptions opt = parseArgs(argc, argv);
        
		// Discover CPUs
		auto allowed = getAllowedCpusMask();
		auto cpus = detectTopology(allowed, (opt.package >= 0 ? std::optional<int>(opt.package) : std::nullopt), opt.includeHyperthreads);
		std::vector<int> cpuIds;
		cpuIds.reserve(cpus.size());
		for (auto& c : cpus) cpuIds.push_back(c.cpuId);
		if (cpuIds.size() < 2) throw std::runtime_error("Need at least 2 CPUs in the selected package");

		// Select a CPU for calibration and feature checks
		int calibCpu = cpuIds.front();
		setThreadAffinitySelf(calibCpu);
#ifdef __x86_64__
		if (!cpuHasInvariantTSC()) {
			throw std::runtime_error("TSC is not invariant on this system (CPUID 0x80000007 EDX[8] == 0). TSC-based measurement is not allowed.");
		}
#endif
		double nsPerCycle = calibrateNsPerCycle(200, calibCpu);
		if (!opt.csv) {
			int pkgId = (cpus.empty()? -1 : cpus.front().packageId);
			std::cout << "Using CPUs (package " << pkgId << ") — selected " << cpuIds.size() 
			          << " logical CPUs (include-ht=" << (opt.includeHyperthreads ? "true" : "false") << "):\n";
			for (size_t i = 0; i < cpuIds.size(); ++i) std::cout << (i?", ":"") << cpuIds[i];
			std::cout << "\n";
			std::cout << "TSC calibration: " << (1.0/nsPerCycle) << " cycles/ns\n";
			std::cout << "Method A: round-trip/2 (ping-pong)\n";
			std::cout << "Method B: direct one-way (timestamp propagation)\n";
		}

		const size_t N = cpuIds.size();
		std::vector<std::vector<LatencyStats>> mat1_rt(N, std::vector<LatencyStats>(N));
		std::vector<std::vector<LatencyStats>> mat2_rt(N, std::vector<LatencyStats>(N));
		std::vector<std::vector<LatencyStats>> mat1_direct(N, std::vector<LatencyStats>(N));
		std::vector<std::vector<LatencyStats>> mat2_direct(N, std::vector<LatencyStats>(N));

		for (size_t i = 0; i < N; ++i) {
			for (size_t j = 0; j < N; ++j) {
				// Skip same-core measurements: two threads on one CPU are dominated by scheduling,
				// not by inter-core coherence transport; we report NA on diagonal.
				if (i == j) { mat1_rt[i][j] = {0,0,0}; mat2_rt[i][j] = {0,0,0}; mat1_direct[i][j] = {0,0,0}; mat2_direct[i][j] = {0,0,0}; continue; }
				MeasureArgs base{ cpuIds[i], cpuIds[j], opt.warmup, opt.iterations, false };
				// 1-line tests
				auto s1_rt = measureRoundTripCycles(base);
				mat1_rt[i][j] = summarizeCyclesNs(s1_rt, nsPerCycle, 0.5L);
				auto s1_direct = measureOneWayCycles(base);
				mat1_direct[i][j] = summarizeCyclesNs(s1_direct, nsPerCycle, 1.0L);
				// 2-line tests
				base.twoLines = true;
				auto s2_rt = measureRoundTripCycles(base);
				mat2_rt[i][j] = summarizeCyclesNs(s2_rt, nsPerCycle, 0.5L);
				auto s2_direct = measureOneWayCycles(base);
				mat2_direct[i][j] = summarizeCyclesNs(s2_direct, nsPerCycle, 1.0L);
				if (!opt.csv) {
					std::cout << "." << std::flush;
				}
			}
		}
		if (!opt.csv) std::cout << "\n";

		printMatrix(cpuIds, mat1_rt, "1-line (round-trip/2)", opt.csv);
		printMatrix(cpuIds, mat1_direct, "1-line (direct)", opt.csv);
		printMatrix(cpuIds, mat2_rt, "2-line (round-trip/2)", opt.csv);
		printMatrix(cpuIds, mat2_direct, "2-line (direct)", opt.csv);
		return 0;
	} catch (const std::exception& ex) {
		std::cerr << "Error: " << ex.what() << "\n";
		return 1;
	}
}


