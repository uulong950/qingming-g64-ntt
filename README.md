# Qingming G64 NTT

Qingming G64 NTT is a minimal AMD HIP implementation of Goldilocks/G64 NTT for STARK-scale workloads.

This repository focuses on one primitive only:

- Field: Goldilocks / G64
- Prime: `p = 2^64 - 2^32 + 1`
- Fixed domain size: `N = 2^24 = 16,777,216`
- Decomposition: `256 × 256 × 256`
- Local operator: 256-point register/wave-shuffle NTT
- Backend: AMD HIP / ROCm
- Initial tested environment:
  - ROCm: `7.2.4`
  - Compiler: `amdclang 22.0.0git`
  - Target: `gfx1100`
  - GPU: AMD Radeon RX 7900 XTX
  - CPU: AMD Ryzen 9 9950X

This is not a full ZK prover. It is a standalone NTT primitive.

## What this project provides

Qingming G64 NTT provides a fixed-domain Goldilocks/G64 NTT operator:

```text
N = 2^24 = 16,777,216
```

It supports:

- forward NTT
- inverse NTT
- host-to-host API
- device-resident API
- full-size GPU NTT/iNTT roundtrip validation
- delta-vector validation
- fixed-domain padded protocol validation
- full-size independent CPU reference validation
- host-to-host and device-only benchmark modes

## Layout

```text
qingming-g64-ntt/
├── include/qingming_g64_ntt.h
├── src/qingming_g64_ntt.hip
├── test/test_ntt.cpp
├── bench/bench_ntt.cpp
├── examples/simple_ntt.cpp
├── CMakeLists.txt
├── README.md
└── LICENSE
```

## Build

```bash
export ROCM_PATH=/opt/rocm-7.2.4
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib64:${LD_LIBRARY_PATH:-}

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build -j$(nproc)
```

## Test

```bash
./build/test_ntt
```

Observed output:

```text
Qingming G64 NTT correctness test
N = 16777216 = 2^24
[PASS] GPU NTT/iNTT roundtrip
[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones
[PASS] Fixed-domain padded protocol, logical_size=1 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=2 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=3 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=7 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=16 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=255 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=256 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=257 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=1024 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=65535 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=65536 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=1048699 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=8388608 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=16777216 padded_to=16777216
[PASS] All selected tests passed
```

## Fixed-domain padded protocol

Qingming G64 NTT is a fixed-domain operator specialized for:

```text
N = 2^24 = 16,777,216
```

For any logical input length:

```text
L <= 2^24
```

the input can be embedded into the fixed domain by zero-padding:

```text
logical input length L
→ place input[0..L) in the first L slots
→ zero-fill input[L..2^24)
→ run the same fixed N = 2^24 G64 NTT operator
```

Important distinction:

```text
This is not a native length-L NTT.
It is an N = 2^24 NTT of a zero-padded vector or polynomial.
```

This fixed-domain protocol is useful for STARK/LDE-style workloads, where a smaller trace or coefficient vector is embedded into a larger evaluation domain.

The test suite validates the fixed-domain padded protocol by checking:

```text
logical input
→ zero-padding to 2^24
→ GPU NTT
→ GPU iNTT
→ recovered[0..L) == original input[0..L)
→ recovered[L..2^24) == 0
```

## 8x LDE interpretation

Because the fixed operator domain is:

```text
N = 2^24
```

it naturally supports 8x LDE for logical coefficient vectors of length:

```text
L = 2^21
```

since:

```text
2^24 / 2^21 = 8
```

Protocol:

```text
2^21 coefficients
→ zero-pad to 2^24
→ run fixed N = 2^24 G64 NTT
→ obtain 8x LDE evaluations
```

More generally:

```text
L = 2^21  -> exact 8x LDE into the fixed 2^24 domain
L < 2^21  -> larger-than-8x fixed-domain extension
L > 2^21  -> still supported by the fixed operator, but expansion factor is less than 8x
```

So the current release should be understood as:

```text
A fixed N = 2^24 Goldilocks/G64 NTT operator that can be used as a zero-padded fixed-domain LDE primitive.
```

## Strong correctness validation with independent CPU reference

Default correctness test:

```bash
./build/test_ntt
```

Default mode runs:

- GPU NTT → GPU iNTT roundtrip
- delta-vector test: `NTT([1,0,...,0]) == [1,1,...,1]`
- fixed-domain padded protocol tests

Strong validation mode:

```bash
./build/test_ntt --cpu-reference --threads 32
```

This mode computes a full-size independent CPU reference NTT for:

```text
N = 2^24 = 16,777,216
```

The CPU reference intentionally does not reuse the GPU 3D decomposition. It uses a standard radix-2 iterative Cooley-Tukey NTT with bit-reversal permutation and compares the full GPU forward output against the CPU reference output.

On CPUs such as AMD Ryzen 9 9950X, this is intended as a strong correctness/audit path. It may take noticeably longer than the GPU benchmark.

### CPU reference validation results

32-thread CPU reference:

```text
./build/test_ntt --cpu-reference --threads 32

Qingming G64 NTT correctness test
N = 16777216 = 2^24
[PASS] GPU NTT/iNTT roundtrip
[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones
[PASS] Fixed-domain padded protocol, logical_size=1 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=2 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=3 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=7 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=16 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=255 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=256 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=257 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=1024 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=65535 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=65536 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=1048699 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=8388608 padded_to=16777216
[PASS] Fixed-domain padded protocol, logical_size=16777216 padded_to=16777216

[CPU reference] Full-size independent CPU reference enabled.
[CPU reference] This computes a standard radix-2 CPU NTT for N = 2^24.
[CPU reference] This may take seconds to minutes depending on CPU and compiler flags.
[CPU reference] Threads: 32
[CPU reference] CPU forward NTT time: 396.474 ms
[PASS] GPU forward NTT matches independent CPU reference
[PASS] All selected tests passed
```

16-thread CPU reference:

```text
./build/test_ntt --cpu-reference --threads 16

Qingming G64 NTT correctness test
N = 16777216 = 2^24
[PASS] GPU NTT/iNTT roundtrip
[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones

[CPU reference] Threads: 16
[CPU reference] CPU forward NTT time: 422.02 ms
[PASS] GPU forward NTT matches independent CPU reference
[PASS] All selected tests passed
```

8-thread CPU reference:

```text
./build/test_ntt --cpu-reference --threads 8

Qingming G64 NTT correctness test
N = 16777216 = 2^24
[PASS] GPU NTT/iNTT roundtrip
[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones

[CPU reference] Threads: 8
[CPU reference] CPU forward NTT time: 519.706 ms
[PASS] GPU forward NTT matches independent CPU reference
[PASS] All selected tests passed
```

Summary:

```text
Correctness:
  GPU NTT/iNTT roundtrip: PASS
  Delta vector test: PASS
  Fixed-domain padded protocol: PASS
  Full-size independent CPU reference: PASS

CPU forward NTT, N = 2^24:
  32 threads: 396.474 ms
  16 threads: 422.02 ms
   8 threads: 519.706 ms
```

## Benchmark

Host-to-host mode:

```bash
./build/bench_ntt --runs 20 --warmup 5 --mode host
```

Device-only mode:

```bash
./build/bench_ntt --runs 20 --warmup 5 --mode device
```

Run both:

```bash
./build/bench_ntt --runs 20 --warmup 5 --mode both
```

Host mode includes H2D copy, GPU kernels, D2H copy, and stream synchronization.

Device mode excludes per-run H2D/D2H copies. It includes device-to-device staging copies, GPU NTT kernels, API overhead, and stream synchronization.

### Benchmark results

Host-to-host mode:

```text
./build/bench_ntt --runs 20 --warmup 5 --mode host

Qingming G64 NTT Benchmark
Field: Goldilocks / G64
Prime: 2^64 - 2^32 + 1
N: 16777216 = 2^24
Warmup: 5
Runs: 20
Mode: host

[host mode] includes H2D + GPU NTT + D2H + stream sync.

Forward NTT host-to-host:
  median_ms: 17.3031
  p90_ms:    17.354
  min_ms:    17.0801
  max_ms:    17.3796
```

Device-only mode:

```text
./build/bench_ntt --runs 20 --warmup 5 --mode device

Qingming G64 NTT Benchmark
Field: Goldilocks / G64
Prime: 2^64 - 2^32 + 1
N: 16777216 = 2^24
Warmup: 5
Runs: 20
Mode: device

[device mode] excludes per-run H2D/D2H.
[device mode] includes device-to-device staging copies, GPU NTT kernels, API overhead, and stream sync.

Forward NTT device-only:
  median_ms: 8.72305
  p90_ms:    8.74063
  min_ms:    8.48737
  max_ms:    8.75238
```

Both modes:

```text
./build/bench_ntt --runs 20 --warmup 5 --mode both

Qingming G64 NTT Benchmark
Field: Goldilocks / G64
Prime: 2^64 - 2^32 + 1
N: 16777216 = 2^24
Warmup: 5
Runs: 20
Mode: both

[host mode] includes H2D + GPU NTT + D2H + stream sync.

Forward NTT host-to-host:
  median_ms: 17.363
  p90_ms:    17.4305
  min_ms:    17.0884
  max_ms:    17.5145

[device mode] excludes per-run H2D/D2H.
[device mode] includes device-to-device staging copies, GPU NTT kernels, API overhead, and stream sync.

Forward NTT device-only:
  median_ms: 8.73719
  p90_ms:    8.76283
  min_ms:    8.48459
  max_ms:    8.77394
```

Summary:

```text
Forward NTT, N = 2^24:

Host-to-host:
  median: 17.3031 ms
  p90:    17.354 ms
  min:    17.0801 ms
  max:    17.3796 ms

Device-only:
  median: 8.72305 ms
  p90:    8.74063 ms
  min:    8.48737 ms
  max:    8.75238 ms
```

## Example

```bash
./build/simple_ntt
```

Observed output:

```text
Roundtrip: PASS
```

## API

The public API is in:

```text
include/qingming_g64_ntt.h
```

Host APIs:

```c
qingming_g64_ntt_forward(ctx, 0, h_in, h_out);
qingming_g64_ntt_inverse(ctx, 0, h_out, h_recovered);
```

Device-resident APIs:

```c
qingming_g64_ntt_forward_device(ctx, 0, d_in, d_out);
qingming_g64_ntt_inverse_device(ctx, 0, d_out, d_recovered);
qingming_g64_ntt_sync(ctx, 0);
```
