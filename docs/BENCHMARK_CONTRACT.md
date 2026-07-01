# Benchmark Contract

Qingming G64 NTT is benchmarked as a **native Goldilocks-field large-domain NTT** for a STARK-style LDE workload.

The goal of this document is to make the benchmark contract explicit: what is being measured, what is not being measured, what correctness checks are required, and what conditions are necessary for a fair comparison.

## 1. Native workload

Qingming does **not** target a proxy NTT benchmark. It targets the native Goldilocks LDE boundary used in STARK-style proving.

Validated target:

| Item | Value |
|---|---|
| Field | Goldilocks / G64 |
| Modulus | `p = 2^64 - 2^32 + 1 = 0xFFFFFFFF00000001` |
| Logical data size | `2^24` |
| LDE expansion | exact `8x` |
| Transform domain | `2^27` |
| Backend | AMD HIP / ROCm |
| Validated GPU | AMD Radeon RX 7900 XTX |
| ROCm / HIP | ROCm 7.2.4 / HIP 7.2.53211 |

The intended boundary is:

```text
2^24 logical data
-> exact 8x LDE
-> 2^27 Goldilocks NTT domain
```

This is the native workload Qingming is designed to study and push down.

## 2. Why this boundary matters

Many fast NTT benchmarks measure a different problem:

- a different field,
- a reduced or easier modulus,
- a smaller domain,
- a batched setting,
- a different output layout,
- or a timing scope that excludes integration costs.

Those benchmarks may be useful, but they do not necessarily answer the question Qingming is asking:

> Can the native Goldilocks LDE path of STARK proving be made practical on commodity GPU hardware?

Qingming keeps the native G64 field, exact 8x LDE expansion, and large `2^27` transform domain intact.

## 3. Primary timing scope

The primary fast-interface benchmark measures the **device-resident forward NTT pipeline**.

The primary benchmark does not include:

- CPU reference checking,
- random input generation,
- logging or CSV parsing,
- build time,
- correctness validation time.

The following costs are reported separately where applicable:

- host-to-device transfer,
- device-to-host transfer,
- standard-to-fast layout conversion,
- tiled prelayout,
- CPU reference checking.

Device-resident timing, host-to-host timing, and layout/prelayout timing should not be mixed into one number unless explicitly stated.

## 4. Reported statistics

Benchmarks report:

- minimum latency,
- median latency,
- p95 latency,
- run count,
- warmup count.

Median and p95 are treated as the primary performance numbers.

Single best-run numbers should not be used as the main comparison metric.

## 5. Validated 2^27 benchmark result

On the validated RX 7900 XTX environment, the `2^27` fast-interface benchmark reports:

| Metric | Value |
|---|---:|
| Median latency | `19.1927 ms` |
| P95 latency | `19.4936 ms` |
| Throughput | `52.10` size-`2^27` NTT/s |
| Element rate | `6.99` billion elements/s |
| Butterfly rate | `94.41` billion butterflies/s |
| P95 / median ratio | about `1.016` |

The standard compatibility interface with tiled prelayout reports around `21.99 ms` median.

The tiled prelayout-only stage is measured separately at around `3.14 ms` median.

## 6. Correctness contract

Correctness is part of the benchmark contract, not an afterthought.

Qingming includes the following correctness gates:

- randomized field arithmetic checks,
- primitive `2^27` root contract,
- explicit base-512 layout bijection,
- delta-vector validation,
- sampled direct evaluation against the mapped output contract,
- standard/fast layout checks,
- full CPU radix-2 reference comparison over the full `2^27` output.

A performance result should not be treated as validated unless the relevant correctness gates pass.

## 7. Layout contract

Qingming uses an explicit mapped-output contract.

This matters because NTT benchmarks are easy to compare incorrectly when one implementation hides or omits layout conversion, output reordering, or compatibility-layout costs.

A fair comparison should state whether the output layout is:

- natural order,
- bit-reversed,
- mapped,
- tiled,
- standard-compatible,
- or implementation-specific.

Layout and prelayout costs should be reported separately when they are not part of the primary device-resident fast path.

## 8. Scaling targets

Qingming includes scaling benchmark targets from `2^20` to `2^27`.

The validated production target remains `2^27`.

The large-domain region is the most important part of the scaling curve, because it reflects the memory-dominated behavior relevant to STARK-scale LDE workloads.

## 9. Comparison policy

Qingming should not be compared directly against generic “64-bit NTT” results unless the benchmark conditions are aligned.

A fair comparison should make explicit:

- whether the field is native Goldilocks/G64,
- whether the modulus is exactly `2^64 - 2^32 + 1`,
- whether the domain size is the same,
- whether batch size is `1` or greater,
- whether timing is device-only or host-to-host,
- whether layout/reordering cost is included,
- whether precomputation is included,
- whether median and p95 are reported,
- whether correctness is checked against an independent reference.

In particular, “64-bit NTT” does not automatically mean native Goldilocks/G64 NTT.

## 10. Suggested fair benchmark protocol

For aligned comparisons against GPU-NTT, ICICLE, sppark, Plonky3 internals, or other implementations, the recommended protocol is:

| Item | Recommended setting |
|---|---|
| Field | native Goldilocks/G64 where possible |
| Modulus | `2^64 - 2^32 + 1` |
| Domain sizes | `2^20` to `2^27` |
| Batch size | `1`, unless explicitly reported otherwise |
| Main timing table | device-resident forward NTT |
| Host transfers | separate table |
| Layout/prelayout | separate table or explicitly included |
| Precomputation | excluded or separately reported |
| Statistics | min, median, p95 |
| Correctness | independent CPU/reference validation where feasible |
| Profiling | AMD/NVIDIA profiler counters where available |

## 11. Current backend status

The current validated implementation targets AMD HIP / ROCm.

Validated environment:

```text
GPU:       AMD Radeon RX 7900 XTX
ROCm:      7.2.4
HIP:       7.2.53211
CPU:       AMD Ryzen 9 9950X
```

A CUDA / RTX 4090 version is not part of the current validated implementation.

Any NVIDIA comparison should use the same field, modulus, domain size, layout contract, batch size, timing scope, and median/p95 reporting.

## 12. One-sentence summary

Qingming is not a proxy NTT benchmark. It pushes down the native Goldilocks LDE boundary for STARK-style proving:

```text
2^24 logical data -> exact 8x LDE -> 2^27 Goldilocks NTT domain
```
