# Qingming G64 NTT

Qingming G64 NTT is a minimal AMD HIP implementation of Goldilocks/G64 NTT for STARK-scale workloads.

This repository focuses on one primitive only:

- Field: Goldilocks / G64
- Prime: `p = 2^64 - 2^32 + 1`
- Domain size: `N = 2^24 = 16,777,216`
- Decomposition: `256 × 256 × 256`
- Local operator: 256-point register/wave-shuffle NTT
- Backend: AMD HIP / ROCm
- Initial tested environment:
  - ROCm: `7.2.4`
  - Compiler: `amdclang 22.0.0git`
  - Target: `gfx1100`
  - GPU: AMD Radeon RX 7900 XTX

This is not a full ZK prover. It is a standalone NTT primitive.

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

Expected:

```text
[PASS] NTT/iNTT roundtrip
```


## Strong correctness validation with independent CPU reference

Default correctness test:

```bash
./build/test_ntt
```

Default mode runs:

- GPU NTT → GPU iNTT roundtrip
- delta-vector test: `NTT([1,0,...,0]) == [1,1,...,1]`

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

## Example

```bash
./build/simple_ntt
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

## Scope

This first release is intentionally narrow:

- only `N = 2^24`
- only Goldilocks / G64
- only AMD HIP
- no Poseidon
- no Merkle tree
- no FRI
- no full ZK prover
