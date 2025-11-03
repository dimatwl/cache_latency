Latency matrix between CPU cores (C++)

Build

- Requirements: g++ (C++20), Linux
- Build: `make`

Run

```
./latency_matrix [--iterations N] [--warmup N] [--package ID] [--include-ht] [--csv]
```

What it does

- Measures core-to-core latency (ns) of cache-coherent message passing
- Prints four matrices per run:
  - 1-line (round-trip/2) and 1-line (direct one-way)
  - 2-line (round-trip/2) and 2-line (direct one-way)
- Each matrix shows median, P90, P95 per sender(row) → receiver(column); diagonal = NA
  - CSV (--csv) prints three blocks: median_ns, p90_ns, p95_ns

Notes

- Respects current CPU affinity (taskset/cgroups). Use --package to choose socket; by default only physical cores are used (add --include-ht for SMT)

Examples

- Measure on a subset of CPUs and print text matrices:
  - `taskset -c 0-7 ./latency_matrix --iterations 20000 --warmup 2000`
- Include SMT threads on package 0 and export CSV:
  - `./latency_matrix --package 0 --include-ht --csv`


