Latency matrix between CPU cores (C++)

Build

- Requirements: g++ (C++20), Linux
- Build: `make`

Run

```
./latency_matrix [--iterations N] [--warmup N] [--package ID] [--include-ht] [--line-size 64] [--csv]
```

What it does

- Measures one-way latency (ns) of cache-coherent message passing between cores
- Two tests: 1 cache line and 2 consecutive cache lines
- Results: matrices of median, P90, P95 per core pair (sender row -> receiver column)

Notes

- By default only physical cores from one CPU package are used
- TSC-based timing with calibration to nanoseconds; needs invariant TSC for best accuracy
- Spin loops with `pause`; set CPU affinity for each pair


