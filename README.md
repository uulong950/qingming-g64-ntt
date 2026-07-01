# qingming-g64-ntt

`qingming-g64-ntt` is a HIP implementation of a Goldilocks-field NTT for Qingming.

The main validated transform domain is `2^27`. The original logical data size is `2^24`, and the NTT is run after exact `8x` LDE expansion to `2^27`.

## Status

This repository contains:

- the validated `2^27` Qingming core implementation,
- correctness gates,
- CPU reference checking,
- performance benchmarks,
- scaling benchmark targets from `2^20` to `2^27`.

The default executable is still `qingming`, compiled for `2^27`.

Public naming is unified under `qingming`.

## Tested environment

The supplied validation results were measured on:

| Component | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX |
| GPU memory reported free | about `23.79 GiB` |
| ROCm | `7.2.4` |
| HIP | `7.2.53211-97f5574fe2` |
| AMD clang | `22.0.0git`, ROCm LLVM `roc-7.2.4` |
| CPU | AMD Ryzen 9 9950X |

`hipcc --version` from the validation machine:

```text
HIP version: 7.2.53211-97f5574fe2
AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.4 26084 f58b06dce1f9c15707c5f808fd002e18c2accf7e)
Target: x86_64-unknown-linux-gnu
Thread model: posix
InstalledDir: /opt/rocm-7.2.4/lib/llvm/bin
Configuration file: /opt/rocm-7.2.4/lib/llvm/bin/clang++.cfg
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default executable is:

```bash
./build/qingming
```

## Correctness commands

```bash
./build/qingming --self-test
./build/qingming --interface fast --delta --sampled --sample-coeffs 4096
./build/qingming --interface standard --prelayout tiled --prelayout-check --delta --sampled --sample-coeffs 4096
./build/qingming --interface fast --cpu-reference --threads 32 --cpu-logical 16777216
```

## Benchmark commands

```bash
./build/qingming --interface fast --bench --runs 50 --warmup 1
./build/qingming --interface standard --prelayout tiled --bench --runs 50 --warmup 1
./build/qingming --prelayout tiled --prelayout-only --runs 50 --warmup 1
```

## Scaling benchmark: `2^20` to `2^27`

The default `qingming` binary remains the validated `2^27` target.

For scaling, CMake defines additional executables:

```text
qingming_p20
qingming_p21
qingming_p22
qingming_p23
qingming_p24
qingming_p25
qingming_p26
qingming_p27
```

These are compiled with `QINGMING_LOG_N=20..27`.

Build all scaling binaries:

```bash
cmake --build build --target qingming_p20 qingming_p21 qingming_p22 qingming_p23 qingming_p24 qingming_p25 qingming_p26 qingming_p27 -j
```

Run one point directly:

```bash
./build/qingming_p20 --interface fast --bench --runs 50 --warmup 1 --csv
./build/qingming_p27 --interface fast --bench --runs 50 --warmup 1 --csv
```

Or run the full scaling benchmark through CMake:

```bash
cmake --build build --target bench_scaling_fast
cmake --build build --target bench_scaling_standard
```

The scaling targets print a CSV line with this schema:

```text
CSV,log_n,N,logical_size,interface,prelayout,runs,warmup,min_ms,median_ms,p95_ms,effective_logical_gb_s
```

Example parsing command:

```bash
cmake --build build --target bench_scaling_fast 2>&1 | grep '^CSV,'
```

### Important note on the scaling targets

The `2^27` default path is the original validated production target.

The scaling targets preserve the same three-stage Cooley-Tukey structure:

- two radix-512 stages,
- one final power-of-two stage,
- fused transpose/twiddle stages,
- the same mapped-output contract.

For `2^27`, the final stage is also radix-512, so the default path and `qingming_p27` use the same decomposition size.

## Validated `2^27` correctness results

### Host self-test

```text
[PASS] field arithmetic (20,000 randomized checks)
[PASS] primitive 2^27 root contract
[PASS] explicit base-512 layout bijection
```

### Fast interface

```text
[PASS] delta vector: mapped output is all ones over N=2^27
[PASS] sampled direct evaluation matched the explicit mapped_zyx contract
[PASS] All selected Qingming correctness gates passed.
```

### Standard interface

```text
[PASS] standard->fast direct mapping over all 2^27 elements
[PASS] fast->standard roundtrip over all 2^27 elements
[PASS] delta vector: mapped output is all ones over N=2^27
[PASS] sampled direct evaluation matched the explicit mapped_zyx contract
[PASS] All selected Qingming correctness gates passed.
```

### Full CPU reference

```text
[CPU reference] GPU pipeline: 19.94 ms
[CPU reference] total forward NTT: 1225.77 ms
[PASS] full CPU radix-2 reference matched explicit mapped_zyx output over all 2^27 elements
[PASS] All selected Qingming correctness gates passed.
```

## Validated `2^27` benchmark result

### Fast interface

Command:

```bash
./build/qingming --interface fast --bench --runs 50 --warmup 1
```

| Interface | Runs | Warmup | Min latency | Median latency | P95 latency | Effective logical BW |
|---|---:|---:|---:|---:|---:|---:|
| `fast_prelayout_xyz` | 50 | 1 | 17.9353 ms | 19.2176 ms | 19.4797 ms | 558.7280 GB/s |

### Standard compatibility interface

Command:

```bash
./build/qingming --interface standard --prelayout tiled --bench --runs 50 --warmup 1
```

| Interface | Prelayout | Runs | Warmup | Min latency | Median latency | P95 latency | Effective logical BW |
|---|---|---:|---:|---:|---:|---:|---:|
| `standard_compat` | `tiled_32x32` | 50 | 1 | 20.7305 ms | 21.9947 ms | 22.3882 ms | 585.8194 GB/s |

### Tiled prelayout only

Command:

```bash
./build/qingming --prelayout tiled --prelayout-only --runs 50 --warmup 1
```

| Prelayout | Runs | Warmup | Min latency | Median latency | P95 latency | Effective logical BW |
|---|---:|---:|---:|---:|---:|---:|
| `tiled_32x32` | 50 | 1 | 2.9157 ms | 3.1428 ms | 3.1524 ms | 683.3092 GB/s |

## CMake helper targets

```bash
cmake --build build --target run_self_test
cmake --build build --target run_fast_effect_test
cmake --build build --target run_standard_effect_test
cmake --build build --target run_cpu_reference
cmake --build build --target bench_fast
cmake --build build --target bench_standard
cmake --build build --target bench_prelayout_tiled
cmake --build build --target bench_scaling_fast
cmake --build build --target bench_scaling_standard
```

## Parameters

- Modulus: `0xFFFFFFFF00000001`
- Generator: `7`
- Default transform size: `2^27`
- Default logical size before exact 8x LDE: `2^24`
- Tiled prelayout: `32x32`
## Measured fast-interface scaling on RX 7900 XTX

The following scaling run was measured on AMD Radeon RX 7900 XTX, ROCm `7.2.4`, HIP `7.2.53211-97f5574fe2`, with AMD Ryzen 9 9950X host CPU.

Command:

```bash
cmake --build build --target bench_scaling_fast 2>&1 | grep '^CSV,'
```

CSV output:

```text
CSV,20,1048576,131072,fast_prelayout_xyz,none,50,1,0.5317,0.5458,1.1653,153.6901
CSV,21,2097152,262144,fast_prelayout_xyz,none,50,1,0.7262,0.7657,1.2159,219.1101
CSV,22,4194304,524288,fast_prelayout_xyz,none,50,1,0.9758,1.0649,1.0821,315.1048
CSV,23,8388608,1048576,fast_prelayout_xyz,none,50,1,1.5724,1.6696,1.7122,401.9453
CSV,24,16777216,2097152,fast_prelayout_xyz,none,50,1,2.5556,2.8914,2.9595,464.2042
CSV,25,33554432,4194304,fast_prelayout_xyz,none,50,1,4.4997,4.8422,5.4525,554.3665
CSV,26,67108864,8388608,fast_prelayout_xyz,none,50,1,9.1666,9.9209,10.2368,541.1500
CSV,27,134217728,16777216,fast_prelayout_xyz,none,50,1,17.9455,19.1927,19.4936,559.4528
```

| log2(N) | N | logical size | median ms | p95 ms | effective logical GB/s | NTT/s | billion elements/s | billion butterflies/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1,048,576 | 131,072 | 0.5458 | 1.1653 | 153.6901 | 1832.17 | 1.92 | 19.21 |
| 21 | 2,097,152 | 262,144 | 0.7657 | 1.2159 | 219.1101 | 1305.99 | 2.74 | 28.76 |
| 22 | 4,194,304 | 524,288 | 1.0649 | 1.0821 | 315.1048 | 939.06 | 3.94 | 43.33 |
| 23 | 8,388,608 | 1,048,576 | 1.6696 | 1.7122 | 401.9453 | 598.95 | 5.02 | 57.78 |
| 24 | 16,777,216 | 2,097,152 | 2.8914 | 2.9595 | 464.2042 | 345.85 | 5.80 | 69.63 |
| 25 | 33,554,432 | 4,194,304 | 4.8422 | 5.4525 | 554.3665 | 206.52 | 6.93 | 86.62 |
| 26 | 67,108,864 | 8,388,608 | 9.9209 | 10.2368 | 541.1500 | 100.80 | 6.76 | 87.94 |
| 27 | 134,217,728 | 16,777,216 | 19.1927 | 19.4936 | 559.4528 | 52.10 | 6.99 | 94.41 |

Generated data and charts:

- `docs/scaling_fast_7900xtx_rocm724.csv`
- `docs/scaling_fast_latency_7900xtx_rocm724.png`
- `docs/scaling_fast_bandwidth_7900xtx_rocm724.png`
- `docs/scaling_fast_butterflies_7900xtx_rocm724.png`

### Scaling interpretation

The curve shows three clear regions:

1. `2^20..2^22`: launch overhead, occupancy, and small-problem effects dominate. Effective logical bandwidth rises from about `154 GB/s` to `315 GB/s`.
2. `2^23..2^24`: the pipeline transitions into large-problem behavior. Effective logical bandwidth reaches about `402..464 GB/s`.
3. `2^25..2^27`: throughput reaches a stable high-volume plateau around `541..559 GB/s`.

At `2^27`, the implementation reaches:

- median latency: `19.1927 ms`,
- throughput: `52.10` size-`2^27` NTT/s,
- element rate: `6.99 billion elements/s`,
- butterfly rate: `94.41 billion butterflies/s`,
- p95/median ratio: `1.0157`.

The `2^25..2^27` plateau is the most important part of the curve. It indicates that the implementation scales cleanly into the memory-dominated large-domain regime rather than only performing well at a single size.
