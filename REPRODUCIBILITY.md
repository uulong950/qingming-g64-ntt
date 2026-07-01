# Reproducibility

## Environment

Recommended initial environment:

```text
OS: Ubuntu 24.04 or compatible
ROCm: 7.x
Compiler: amdclang / hipcc from ROCm
GPU target: gfx1100
GPU: AMD Radeon RX 7900 XTX
```

## Build

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build -j$(nproc)
```

## Correctness

```bash
./build/qingming_test
```

Expected pass conditions:

```text
[PASS] GPU NTT/iNTT roundtrip
[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones
[PASS] All selected tests passed
```

## Benchmark

```bash
./build/qingming_bench --runs 20 --warmup 5 --mode both
```

Report all of the following when publishing benchmark results:

- GPU model
- ROCm version
- compiler version
- GPU clocks / power mode if modified
- command line
- warmup count
- run count
- median / p90 / min / max
- whether the result is host-to-host or device-only
