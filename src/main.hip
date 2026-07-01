#include <hip/hip_runtime.h>

#include "qingming/field.hpp"
#include "qingming/layout.hpp"
#include "qingming/params.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace qm = qingming;
using qm::u64;

#define HIP_CHECK(expr)                                                        \
    do {                                                                       \
        const hipError_t _status = (expr);                                     \
        if (_status != hipSuccess) {                                           \
            std::cerr << "HIP error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << hipGetErrorString(_status) << "\n";          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (false)

enum class InterfaceMode {
    Fast,
    Standard
};

enum class PrelayoutKind {
    Scalar,
    Tiled
};

struct Options {
    InterfaceMode interface_mode = InterfaceMode::Fast;
    PrelayoutKind prelayout = PrelayoutKind::Tiled;

    bool self_test = false;
    bool prelayout_check = false;
    bool prelayout_only = false;
    bool bench = false;
    bool delta = false;
    bool sampled = false;
    bool cpu_reference = false;
    bool csv = false;
    bool help = false;

    int runs = 50;
    int warmup = 1;
    int threads = 32;
    u64 sample_coeffs = 4096;
    u64 cpu_logical = qm::kLogicalExact8x;
};

static const char* interface_name(InterfaceMode mode) {
    return mode == InterfaceMode::Fast ? "fast_prelayout_xyz" : "standard_compat";
}

static const char* prelayout_name(PrelayoutKind kind) {
    return kind == PrelayoutKind::Scalar ? "scalar_oracle" : "tiled_32x32";
}

template <class Fn>
void parallel_ranges(u64 total, int requested_threads, Fn&& fn) {
    if (total == 0) {
        return;
    }
    const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
    const int threads = std::max(
        1,
        std::min<int>(
            requested_threads > 0 ? requested_threads : static_cast<int>(hardware),
            static_cast<int>(std::min<u64>(total, 256ULL))
        )
    );

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        const u64 begin = total * static_cast<u64>(tid) / static_cast<u64>(threads);
        const u64 end = total * static_cast<u64>(tid + 1) / static_cast<u64>(threads);
        workers.emplace_back([&, begin, end, tid]() {
            fn(begin, end, tid);
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

static inline u64 reverse_bits_64(u64 x) {
    x = ((x & 0x5555555555555555ULL) << 1) |
        ((x >> 1) & 0x5555555555555555ULL);
    x = ((x & 0x3333333333333333ULL) << 2) |
        ((x >> 2) & 0x3333333333333333ULL);
    x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) |
        ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    x = ((x & 0x00FF00FF00FF00FFULL) << 8) |
        ((x >> 8) & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16) |
        ((x >> 16) & 0x0000FFFF0000FFFFULL);
    return (x << 32) | (x >> 32);
}

static constexpr unsigned ceil_div_u64(u64 value, u64 divisor) {
    return static_cast<unsigned>((value + divisor - 1ULL) / divisor);
}

__global__ void fill_input_kernel(
    u64* destination,
    int fast_layout,
    u64 logical_coefficients
) {
    const u64 n = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= qm::kN) {
        return;
    }
    const u64 value =
        (n < logical_coefficients) ? qm::deterministic_value_hd(n) : 0ULL;
    const u64 position = fast_layout ? qm::standard_to_fast(n) : n;
    destination[position] = value;
}

__global__ void set_delta_kernel(u64* destination, int fast_layout) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const u64 position = fast_layout ? qm::standard_to_fast(0) : 0ULL;
        destination[position] = 1ULL;
    }
}

__global__ __launch_bounds__(qm::kNttThreads)
void ntt512_natural_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output,
    const u64* __restrict__ twiddles512
) {
    const int tid = static_cast<int>(threadIdx.x);
    const u64 base = static_cast<u64>(blockIdx.x) * qm::kAxis;

    __shared__ u64 values[qm::kAxis];
    __shared__ u64 twiddles[qm::kAxis / 2];

    twiddles[tid] = twiddles512[tid];
    values[tid] = input[base + static_cast<u64>(tid)];
    values[tid + qm::kAxis / 2] =
        input[base + static_cast<u64>(tid + qm::kAxis / 2)];
    __syncthreads();

    #pragma unroll
    for (int len = qm::kAxis / 2; len > 0; len >>= 1) {
        const int offset = tid % len;
        const int butterfly_group = tid / len;
        const int left = butterfly_group * len * 2 + offset;
        const int right = left + len;

        const u64 a = values[left];
        const u64 b = values[right];
        const u64 w = twiddles[offset * ((qm::kAxis / 2) / len)];

        values[left] = qm::gl_add(a, b);
        values[right] = qm::gl_mul(qm::gl_sub(a, b), w);
        __syncthreads();
    }

    const int k0 = tid;
    const int k1 = tid + qm::kAxis / 2;
    const int rev0 = static_cast<int>(__brev(static_cast<unsigned>(k0)) >> (32 - qm::kAxisBits));
    const int rev1 = static_cast<int>(__brev(static_cast<unsigned>(k1)) >> (32 - qm::kAxisBits));

    output[base + static_cast<u64>(k0)] = values[rev0];
    output[base + static_cast<u64>(k1)] = values[rev1];
}

__global__ __launch_bounds__(qm::kNttThreads)
void ntt_final_axis_natural_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output,
    const u64* __restrict__ twiddles_final
) {
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int axis = static_cast<int>(qm::kFinalAxis);
    constexpr int half_axis = axis / 2;

    __shared__ u64 values[qm::kAxis];
    __shared__ u64 twiddles[qm::kAxis / 2];

    if (tid < half_axis) {
        const u64 base = static_cast<u64>(blockIdx.x) * qm::kFinalAxis;
        twiddles[tid] = twiddles_final[tid];
        values[tid] = input[base + static_cast<u64>(tid)];
        values[tid + half_axis] =
            input[base + static_cast<u64>(tid + half_axis)];
    }
    __syncthreads();

    #pragma unroll
    for (int len = half_axis; len > 0; len >>= 1) {
        if (tid < half_axis) {
            const int offset = tid % len;
            const int butterfly_group = tid / len;
            const int left = butterfly_group * len * 2 + offset;
            const int right = left + len;

            const u64 a = values[left];
            const u64 b = values[right];
            const u64 w = twiddles[offset * (half_axis / len)];

            values[left] = qm::gl_add(a, b);
            values[right] = qm::gl_mul(qm::gl_sub(a, b), w);
        }
        __syncthreads();
    }

    if (tid < half_axis) {
        const u64 base = static_cast<u64>(blockIdx.x) * qm::kFinalAxis;
        const int k0 = tid;
        const int k1 = tid + half_axis;
        const int rev0 = static_cast<int>(
            __brev(static_cast<unsigned>(k0)) >> (32 - qm::kFinalAxisBits));
        const int rev1 = static_cast<int>(
            __brev(static_cast<unsigned>(k1)) >> (32 - qm::kFinalAxisBits));

        output[base + static_cast<u64>(k0)] = values[rev0];
        output[base + static_cast<u64>(k1)] = values[rev1];
    }
}

// [x][y][k0] -> [x][k0][y]
// Fuses the Cooley-Tukey twiddle omega^(kFinalAxis*y*k0).
__global__ __launch_bounds__(qm::kTile * qm::kTileRowsPerBlock)
void transpose_y_k0_twiddle_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output,
    const u64* __restrict__ twiddle_stride_low
) {
    __shared__ u64 tile[qm::kTile][qm::kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int x = static_cast<int>(blockIdx.z);

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int y = static_cast<int>(blockIdx.y) * qm::kTile + ty + j;
        const int k0 = static_cast<int>(blockIdx.x) * qm::kTile + tx;

        const u64 input_position =
            static_cast<u64>(x) * qm::kAxis2 +
            static_cast<u64>(y) * qm::kAxis +
            static_cast<u64>(k0);

        const u64 twiddle_position =
            static_cast<u64>(y) * qm::kAxis + static_cast<u64>(k0);

        tile[ty + j][tx] =
            qm::gl_mul(input[input_position], twiddle_stride_low[twiddle_position]);
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int k0_out = static_cast<int>(blockIdx.x) * qm::kTile + ty + j;
        const int y_out = static_cast<int>(blockIdx.y) * qm::kTile + tx;

        const u64 output_position =
            static_cast<u64>(x) * qm::kAxis2 +
            static_cast<u64>(k0_out) * qm::kAxis +
            static_cast<u64>(y_out);

        output[output_position] = tile[tx][ty + j];
    }
}

// [x][k0][k1] -> [k0][k1][x]
// Fuses omega^(x*k0 + kFinalAxis*x*k1).
__global__ __launch_bounds__(qm::kTile * qm::kTileRowsPerBlock)
void transpose_x_k1_twiddle_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output,
    const u64* __restrict__ twiddle_plain,
    const u64* __restrict__ twiddle_stride_low
) {
    __shared__ u64 tile[qm::kTile][qm::kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int k0 = static_cast<int>(blockIdx.z);

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int x = static_cast<int>(blockIdx.y) * qm::kTile + ty + j;
        const int k1 = static_cast<int>(blockIdx.x) * qm::kTile + tx;

        u64 value = 0ULL;
        if (x < static_cast<int>(qm::kFinalAxis) && k1 < static_cast<int>(qm::kAxis)) {
            const u64 input_position =
                static_cast<u64>(x) * qm::kAxis2 +
                static_cast<u64>(k0) * qm::kAxis +
                static_cast<u64>(k1);

            const u64 plain_position =
                static_cast<u64>(x) * qm::kAxis + static_cast<u64>(k0);
            const u64 stride_low_position =
                static_cast<u64>(x) * qm::kAxis + static_cast<u64>(k1);

            value = qm::gl_mul(input[input_position], twiddle_plain[plain_position]);
            value = qm::gl_mul(value, twiddle_stride_low[stride_low_position]);
        }
        tile[ty + j][tx] = value;
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int k1_out = static_cast<int>(blockIdx.x) * qm::kTile + ty + j;
        const int x_out = static_cast<int>(blockIdx.y) * qm::kTile + tx;

        if (k1_out < static_cast<int>(qm::kAxis) &&
            x_out < static_cast<int>(qm::kFinalAxis)) {
            const u64 output_position =
                static_cast<u64>(k0) * qm::kFinalPlane +
                static_cast<u64>(k1_out) * qm::kFinalAxis +
                static_cast<u64>(x_out);

            output[output_position] = tile[tx][ty + j];
        }
    }
}

// The standard<->fast permutation is a matrix transpose of outer and inner
// digits for each fixed middle digit. It is an involution.
__global__ __launch_bounds__(qm::kTile * qm::kTileRowsPerBlock)
void prelayout_tiled_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output
) {
    __shared__ u64 tile[qm::kTile][qm::kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int middle = static_cast<int>(blockIdx.z);

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int outer = static_cast<int>(blockIdx.y) * qm::kTile + ty + j;
        const int inner = static_cast<int>(blockIdx.x) * qm::kTile + tx;

        u64 value = 0ULL;
        if (outer < static_cast<int>(qm::kAxis) &&
            inner < static_cast<int>(qm::kFinalAxis)) {
            const u64 input_position =
                static_cast<u64>(outer) * qm::kFinalPlane +
                static_cast<u64>(middle) * qm::kFinalAxis +
                static_cast<u64>(inner);

            value = input[input_position];
        }

        tile[ty + j][tx] = value;
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < qm::kTile; j += qm::kTileRowsPerBlock) {
        const int inner_out = static_cast<int>(blockIdx.x) * qm::kTile + ty + j;
        const int outer_out = static_cast<int>(blockIdx.y) * qm::kTile + tx;

        if (inner_out < static_cast<int>(qm::kFinalAxis) &&
            outer_out < static_cast<int>(qm::kAxis)) {
            const u64 output_position =
                static_cast<u64>(inner_out) * qm::kAxis2 +
                static_cast<u64>(middle) * qm::kAxis +
                static_cast<u64>(outer_out);

            output[output_position] = tile[tx][ty + j];
        }
    }
}

__global__ void prelayout_scalar_kernel(
    const u64* __restrict__ input,
    u64* __restrict__ output
) {
    const u64 position = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position < qm::kN) {
        output[qm::reverse_base512_digits(position)] = input[position];
    }
}

__global__ void check_all_ones_kernel(
    const u64* __restrict__ data,
    unsigned long long* mismatch_count,
    unsigned long long* first_mismatch
) {
    const u64 position = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position < qm::kN && data[position] != 1ULL) {
        atomicAdd(mismatch_count, 1ULL);
        atomicMin(first_mismatch, static_cast<unsigned long long>(position));
    }
}

__global__ void check_standard_pattern_kernel(
    const u64* __restrict__ standard_data,
    u64 logical_coefficients,
    unsigned long long* mismatch_count,
    unsigned long long* first_mismatch
) {
    const u64 n = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= qm::kN) {
        return;
    }
    const u64 expected =
        (n < logical_coefficients) ? qm::deterministic_value_hd(n) : 0ULL;
    if (standard_data[n] != expected) {
        atomicAdd(mismatch_count, 1ULL);
        atomicMin(first_mismatch, static_cast<unsigned long long>(n));
    }
}

__global__ void check_fast_pattern_kernel(
    const u64* __restrict__ fast_data,
    u64 logical_coefficients,
    unsigned long long* mismatch_count,
    unsigned long long* first_mismatch
) {
    const u64 n = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= qm::kN) {
        return;
    }
    const u64 expected =
        (n < logical_coefficients) ? qm::deterministic_value_hd(n) : 0ULL;
    const u64 position = qm::standard_to_fast(n);
    if (fast_data[position] != expected) {
        atomicAdd(mismatch_count, 1ULL);
        atomicMin(first_mismatch, static_cast<unsigned long long>(n));
    }
}

class Engine {
public:
    Engine() {
        int least_priority = 0;
        int greatest_priority = 0;
        HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
        HIP_CHECK(hipStreamCreateWithPriority(
            &stream_, hipStreamNonBlocking, greatest_priority));

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));

        const std::size_t data_bytes = static_cast<std::size_t>(qm::kN) * sizeof(u64);
        const std::size_t required = data_bytes * 2 +
            static_cast<std::size_t>(qm::kAxis / 2) * sizeof(u64) +
            static_cast<std::size_t>(qm::kAxis / 2) * sizeof(u64) +
            static_cast<std::size_t>(qm::kAxis2) * sizeof(u64) * 2 +
            sizeof(unsigned long long) * 2;

        std::cout << "[Device memory] free="
                  << std::fixed << std::setprecision(2)
                  << static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0)
                  << " GiB, required~"
                  << static_cast<double>(required) / (1024.0 * 1024.0 * 1024.0)
                  << " GiB\n";

        if (free_bytes < required) {
            throw std::runtime_error(
                "Insufficient free VRAM for the selected transform buffers.");
        }

        HIP_CHECK(hipMalloc(&buffer_a_, data_bytes));
        HIP_CHECK(hipMalloc(&buffer_b_, data_bytes));
        HIP_CHECK(hipMalloc(&twiddles512_,
                            static_cast<std::size_t>(qm::kAxis / 2) * sizeof(u64)));
        HIP_CHECK(hipMalloc(&twiddles_final_,
                            static_cast<std::size_t>(qm::kAxis / 2) * sizeof(u64)));
        HIP_CHECK(hipMalloc(&twiddle_plain_,
                            static_cast<std::size_t>(qm::kAxis2) * sizeof(u64)));
        HIP_CHECK(hipMalloc(&twiddle_stride_low_,
                            static_cast<std::size_t>(qm::kAxis2) * sizeof(u64)));
        HIP_CHECK(hipMalloc(&mismatch_count_, sizeof(unsigned long long)));
        HIP_CHECK(hipMalloc(&first_mismatch_, sizeof(unsigned long long)));

        build_and_upload_tables();
    }

    ~Engine() {
        if (mismatch_count_) hipFree(mismatch_count_);
        if (first_mismatch_) hipFree(first_mismatch_);
        if (twiddle_stride_low_) hipFree(twiddle_stride_low_);
        if (twiddle_plain_) hipFree(twiddle_plain_);
        if (twiddles_final_) hipFree(twiddles_final_);
        if (twiddles512_) hipFree(twiddles512_);
        if (buffer_b_) hipFree(buffer_b_);
        if (buffer_a_) hipFree(buffer_a_);
        if (stream_) hipStreamDestroy(stream_);
    }

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    u64 root_n() const {
        return root_n_;
    }

    hipStream_t stream() const {
        return stream_;
    }

    u64* output() const {
        return buffer_b_;
    }

    u64* fast_buffer() const {
        return buffer_a_;
    }

    u64* standard_buffer() const {
        return buffer_b_;
    }

    void prepare_pattern(InterfaceMode mode, u64 logical_coefficients) {
        u64* destination =
            (mode == InterfaceMode::Fast) ? buffer_a_ : buffer_b_;
        const int fast = (mode == InterfaceMode::Fast) ? 1 : 0;
        constexpr int threads = 256;
        const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
        hipLaunchKernelGGL(
            fill_input_kernel,
            blocks,
            dim3(threads),
            0,
            stream_,
            destination,
            fast,
            logical_coefficients
        );
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    void prepare_delta(InterfaceMode mode) {
        u64* destination =
            (mode == InterfaceMode::Fast) ? buffer_a_ : buffer_b_;
        const std::size_t bytes = static_cast<std::size_t>(qm::kN) * sizeof(u64);
        HIP_CHECK(hipMemsetAsync(destination, 0, bytes, stream_));
        hipLaunchKernelGGL(
            set_delta_kernel,
            dim3(1),
            dim3(1),
            0,
            stream_,
            destination,
            mode == InterfaceMode::Fast ? 1 : 0
        );
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    void launch_prelayout(PrelayoutKind kind) {
        if (kind == PrelayoutKind::Scalar) {
            constexpr int threads = 256;
            const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
            hipLaunchKernelGGL(
                prelayout_scalar_kernel,
                blocks,
                dim3(threads),
                0,
                stream_,
                buffer_b_,
                buffer_a_
            );
        } else {
            const dim3 threads(qm::kTile, qm::kTileRowsPerBlock, 1);
            const dim3 blocks(
                ceil_div_u64(qm::kFinalAxis, qm::kTile),
                qm::kAxis / qm::kTile,
                qm::kAxis
            );
            hipLaunchKernelGGL(
                prelayout_tiled_kernel,
                blocks,
                threads,
                0,
                stream_,
                buffer_b_,
                buffer_a_
            );
        }
        HIP_CHECK(hipGetLastError());
    }

    void launch_reverse_prelayout(PrelayoutKind kind) {
        // The permutation is an involution. Input is buffer_a_ (fast);
        // output is buffer_b_ (standard).
        if (kind == PrelayoutKind::Scalar) {
            constexpr int threads = 256;
            const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
            hipLaunchKernelGGL(
                prelayout_scalar_kernel,
                blocks,
                dim3(threads),
                0,
                stream_,
                buffer_a_,
                buffer_b_
            );
        } else {
            const dim3 threads(qm::kTile, qm::kTileRowsPerBlock, 1);
            const dim3 blocks(
                ceil_div_u64(qm::kFinalAxis, qm::kTile),
                qm::kAxis / qm::kTile,
                qm::kAxis
            );
            hipLaunchKernelGGL(
                prelayout_tiled_kernel,
                blocks,
                threads,
                0,
                stream_,
                buffer_a_,
                buffer_b_
            );
        }
        HIP_CHECK(hipGetLastError());
    }

    void launch_fast_pipeline() {
        const dim3 ntt_threads(qm::kNttThreads);
        const dim3 ntt512_blocks(static_cast<unsigned>(qm::kN / qm::kAxis));
        const dim3 final_ntt_blocks(static_cast<unsigned>(qm::kN / qm::kFinalAxis));
        const dim3 transpose_threads(qm::kTile, qm::kTileRowsPerBlock, 1);
        const dim3 transpose_y_blocks(
            qm::kAxis / qm::kTile,
            qm::kAxis / qm::kTile,
            qm::kFinalAxis
        );
        const dim3 transpose_x_blocks(
            qm::kAxis / qm::kTile,
            ceil_div_u64(qm::kFinalAxis, qm::kTile),
            qm::kAxis
        );

        hipLaunchKernelGGL(
            ntt512_natural_kernel,
            ntt512_blocks,
            ntt_threads,
            0,
            stream_,
            buffer_a_,
            buffer_b_,
            twiddles512_
        );

        hipLaunchKernelGGL(
            transpose_y_k0_twiddle_kernel,
            transpose_y_blocks,
            transpose_threads,
            0,
            stream_,
            buffer_b_,
            buffer_a_,
            twiddle_stride_low_
        );

        hipLaunchKernelGGL(
            ntt512_natural_kernel,
            ntt512_blocks,
            ntt_threads,
            0,
            stream_,
            buffer_a_,
            buffer_b_,
            twiddles512_
        );

        hipLaunchKernelGGL(
            transpose_x_k1_twiddle_kernel,
            transpose_x_blocks,
            transpose_threads,
            0,
            stream_,
            buffer_b_,
            buffer_a_,
            twiddle_plain_,
            twiddle_stride_low_
        );

        if constexpr (qm::kFinalAxis == qm::kAxis) {
            hipLaunchKernelGGL(
                ntt512_natural_kernel,
                ntt512_blocks,
                ntt_threads,
                0,
                stream_,
                buffer_a_,
                buffer_b_,
                twiddles512_
            );
        } else {
            hipLaunchKernelGGL(
                ntt_final_axis_natural_kernel,
                final_ntt_blocks,
                ntt_threads,
                0,
                stream_,
                buffer_a_,
                buffer_b_,
                twiddles_final_
            );
        }

        HIP_CHECK(hipGetLastError());
    }

    void launch_pipeline(InterfaceMode mode, PrelayoutKind prelayout) {
        if (mode == InterfaceMode::Standard) {
            launch_prelayout(prelayout);
        }
        launch_fast_pipeline();
    }

    std::pair<unsigned long long, unsigned long long>
    check_all_ones() {
        reset_mismatch();
        constexpr int threads = 256;
        const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
        hipLaunchKernelGGL(
            check_all_ones_kernel,
            blocks,
            dim3(threads),
            0,
            stream_,
            buffer_b_,
            mismatch_count_,
            first_mismatch_
        );
        HIP_CHECK(hipGetLastError());
        return read_mismatch();
    }

    std::pair<unsigned long long, unsigned long long>
    check_fast_pattern(u64 logical_coefficients) {
        reset_mismatch();
        constexpr int threads = 256;
        const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
        hipLaunchKernelGGL(
            check_fast_pattern_kernel,
            blocks,
            dim3(threads),
            0,
            stream_,
            buffer_a_,
            logical_coefficients,
            mismatch_count_,
            first_mismatch_
        );
        HIP_CHECK(hipGetLastError());
        return read_mismatch();
    }

    std::pair<unsigned long long, unsigned long long>
    check_standard_pattern(u64 logical_coefficients) {
        reset_mismatch();
        constexpr int threads = 256;
        const dim3 blocks(static_cast<unsigned>((qm::kN + threads - 1) / threads));
        hipLaunchKernelGGL(
            check_standard_pattern_kernel,
            blocks,
            dim3(threads),
            0,
            stream_,
            buffer_b_,
            logical_coefficients,
            mismatch_count_,
            first_mismatch_
        );
        HIP_CHECK(hipGetLastError());
        return read_mismatch();
    }

private:
    void build_and_upload_tables() {
        root_n_ = qm::gl_pow(
            qm::kGenerator,
            (qm::kModulus - 1ULL) / qm::kN
        );
        const u64 root512 = qm::gl_pow(
            qm::kGenerator,
            (qm::kModulus - 1ULL) / qm::kAxis
        );
        const u64 root_final = qm::gl_pow(
            qm::kGenerator,
            (qm::kModulus - 1ULL) / qm::kFinalAxis
        );

        std::vector<u64> h_twiddles(qm::kAxis / 2);
        u64 current = 1;
        for (u64 i = 0; i < qm::kAxis / 2; ++i) {
            h_twiddles[static_cast<std::size_t>(i)] = current;
            current = qm::gl_mul(current, root512);
        }

        std::vector<u64> h_twiddles_final(qm::kAxis / 2, 1ULL);
        current = 1;
        for (u64 i = 0; i < qm::kFinalAxis / 2; ++i) {
            h_twiddles_final[static_cast<std::size_t>(i)] = current;
            current = qm::gl_mul(current, root_final);
        }

        std::vector<u64> h_plain(qm::kAxis2, 1ULL);
        std::vector<u64> h_stride_low(qm::kAxis2, 1ULL);

        for (u64 i = 0; i < qm::kAxis; ++i) {
            const u64 base_stride_low = qm::gl_pow(root_n_, i * qm::kFinalAxis);

            u64 value_stride_low = 1;
            for (u64 j = 0; j < qm::kAxis; ++j) {
                const u64 position = i * qm::kAxis + j;
                h_stride_low[static_cast<std::size_t>(position)] = value_stride_low;
                value_stride_low = qm::gl_mul(value_stride_low, base_stride_low);
            }
        }

        for (u64 i = 0; i < qm::kFinalAxis; ++i) {
            const u64 base_plain = qm::gl_pow(root_n_, i);

            u64 value_plain = 1;
            for (u64 j = 0; j < qm::kAxis; ++j) {
                const u64 position = i * qm::kAxis + j;
                h_plain[static_cast<std::size_t>(position)] = value_plain;
                value_plain = qm::gl_mul(value_plain, base_plain);
            }
        }

        HIP_CHECK(hipMemcpyAsync(
            twiddles512_,
            h_twiddles.data(),
            h_twiddles.size() * sizeof(u64),
            hipMemcpyHostToDevice,
            stream_
        ));
        HIP_CHECK(hipMemcpyAsync(
            twiddles_final_,
            h_twiddles_final.data(),
            h_twiddles_final.size() * sizeof(u64),
            hipMemcpyHostToDevice,
            stream_
        ));
        HIP_CHECK(hipMemcpyAsync(
            twiddle_plain_,
            h_plain.data(),
            h_plain.size() * sizeof(u64),
            hipMemcpyHostToDevice,
            stream_
        ));
        HIP_CHECK(hipMemcpyAsync(
            twiddle_stride_low_,
            h_stride_low.data(),
            h_stride_low.size() * sizeof(u64),
            hipMemcpyHostToDevice,
            stream_
        ));
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    void reset_mismatch() {
        const unsigned long long zero = 0;
        const unsigned long long none =
            std::numeric_limits<unsigned long long>::max();
        HIP_CHECK(hipMemcpyAsync(
            mismatch_count_, &zero, sizeof(zero),
            hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(
            first_mismatch_, &none, sizeof(none),
            hipMemcpyHostToDevice, stream_));
    }

    std::pair<unsigned long long, unsigned long long> read_mismatch() {
        unsigned long long count = 0;
        unsigned long long first = 0;
        HIP_CHECK(hipMemcpyAsync(
            &count, mismatch_count_, sizeof(count),
            hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(
            &first, first_mismatch_, sizeof(first),
            hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        return {count, first};
    }

    hipStream_t stream_ = nullptr;
    u64* buffer_a_ = nullptr;
    u64* buffer_b_ = nullptr;
    u64* twiddles512_ = nullptr;
    u64* twiddles_final_ = nullptr;
    u64* twiddle_plain_ = nullptr;
    u64* twiddle_stride_low_ = nullptr;
    unsigned long long* mismatch_count_ = nullptr;
    unsigned long long* first_mismatch_ = nullptr;
    u64 root_n_ = 0;
};

static void print_banner(const Options& options) {
    std::cout << "Qingming G64 NTT 2^" << qm::kLogN << " Contract\n"
              << "N = " << qm::kN << " = 2^" << qm::kLogN << "\n"
              << "Exact 8x LDE logical size = 2^" << (qm::kLogN - 3)
              << " = " << qm::kLogicalExact8x << "\n"
              << "Interface = " << interface_name(options.interface_mode) << "\n";
    if (options.interface_mode == InterfaceMode::Standard ||
        options.prelayout_check || options.prelayout_only) {
        std::cout << "Prelayout = " << prelayout_name(options.prelayout) << "\n";
    }
}

static bool run_host_self_test() {
    std::cout << "\n[Self-test] field, roots and layout contract\n";
    bool ok = true;

    std::mt19937_64 rng(0xC0FFEE1234ULL);
    for (int i = 0; i < 20000; ++i) {
        const u64 a = rng() % qm::kModulus;
        const u64 b = rng() % qm::kModulus;
        const u64 expected_mul = static_cast<u64>(
            (static_cast<__uint128_t>(a) * b) % qm::kModulus
        );
        const u64 expected_add = static_cast<u64>(
            (static_cast<__uint128_t>(a) + b) % qm::kModulus
        );
        if (qm::gl_mul(a, b) != expected_mul || qm::gl_add(a, b) != expected_add) {
            std::cerr << "[FAIL] field arithmetic at iteration " << i << "\n";
            ok = false;
            break;
        }
    }
    if (ok) {
        std::cout << "[PASS] field arithmetic (20,000 randomized checks)\n";
    }

    const u64 root_n = qm::gl_pow(
        qm::kGenerator,
        (qm::kModulus - 1ULL) / qm::kN
    );
    if (qm::gl_pow(root_n, qm::kN) != 1ULL ||
        qm::gl_pow(root_n, qm::kN / 2) == 1ULL) {
        std::cerr << "[FAIL] primitive 2^" << qm::kLogN << " root contract\n";
        ok = false;
    } else {
        std::cout << "[PASS] primitive 2^" << qm::kLogN << " root contract\n";
    }

    const u64 fixed[] = {
        0ULL, 1ULL, 2ULL, 3ULL, 511ULL, 512ULL, 513ULL,
        1234567ULL, qm::kN / 2 - 1ULL, qm::kN / 2ULL, qm::kN - 1ULL
    };
    for (u64 index : fixed) {
        const u64 mapped = qm::reverse_base512_digits(index);
        const u64 roundtrip = qm::reverse_base512_digits(mapped);
        if (roundtrip != index || mapped >= qm::kN) {
            std::cerr << "[FAIL] layout roundtrip at index=" << index << "\n";
            ok = false;
            break;
        }
    }
    for (int i = 0; i < 10000 && ok; ++i) {
        const u64 index = rng() & (qm::kN - 1ULL);
        if (qm::reverse_base512_digits(
                qm::reverse_base512_digits(index)) != index) {
            std::cerr << "[FAIL] randomized layout roundtrip\n";
            ok = false;
            break;
        }
    }
    if (ok) {
        std::cout << "[PASS] explicit base-512 layout bijection\n";
    }

    return ok;
}

static std::vector<float> benchmark_pipeline(
    Engine& engine,
    const Options& options
) {
    engine.prepare_pattern(options.interface_mode, qm::kLogicalExact8x);

    for (int i = 0; i < options.warmup; ++i) {
        engine.launch_pipeline(options.interface_mode, options.prelayout);
        HIP_CHECK(hipStreamSynchronize(engine.stream()));
    }

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(options.runs));

    for (int i = 0; i < options.runs; ++i) {
        HIP_CHECK(hipEventRecord(start, engine.stream()));
        engine.launch_pipeline(options.interface_mode, options.prelayout);
        HIP_CHECK(hipEventRecord(stop, engine.stream()));
        HIP_CHECK(hipEventSynchronize(stop));

        float elapsed_ms = 0.0F;
        HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
        samples.push_back(elapsed_ms);
    }

    hipEventDestroy(stop);
    hipEventDestroy(start);
    return samples;
}

static std::vector<float> benchmark_prelayout(
    Engine& engine,
    const Options& options
) {
    engine.prepare_pattern(InterfaceMode::Standard, qm::kN);

    for (int i = 0; i < options.warmup; ++i) {
        engine.launch_prelayout(options.prelayout);
        HIP_CHECK(hipStreamSynchronize(engine.stream()));
    }

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(options.runs));

    for (int i = 0; i < options.runs; ++i) {
        HIP_CHECK(hipEventRecord(start, engine.stream()));
        engine.launch_prelayout(options.prelayout);
        HIP_CHECK(hipEventRecord(stop, engine.stream()));
        HIP_CHECK(hipEventSynchronize(stop));

        float elapsed_ms = 0.0F;
        HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
        samples.push_back(elapsed_ms);
    }

    hipEventDestroy(stop);
    hipEventDestroy(start);
    return samples;
}

static void print_benchmark(
    const std::vector<float>& original_samples,
    const Options& options,
    bool prelayout_only
) {
    if (original_samples.empty()) {
        return;
    }

    std::vector<float> samples = original_samples;
    std::sort(samples.begin(), samples.end());

    const auto percentile = [&](double p) {
        const std::size_t index = static_cast<std::size_t>(
            std::min<double>(
                samples.size() - 1,
                std::floor(p * static_cast<double>(samples.size() - 1))
            )
        );
        return samples[index];
    };

    const float minimum = samples.front();
    const float median = percentile(0.5);
    const float p95 = percentile(0.95);

    const double logical_kernels = prelayout_only
        ? 1.0
        : (options.interface_mode == InterfaceMode::Fast ? 5.0 : 6.0);
    const double logical_bytes =
        logical_kernels * 2.0 * static_cast<double>(qm::kN) * sizeof(u64);
    const double effective_gb_s =
        logical_bytes / (static_cast<double>(median) / 1000.0) / 1.0e9;

    std::cout << "\n==========================================\n";
    if (prelayout_only) {
        std::cout << " Qingming Standard Prelude Only\n";
    } else {
        std::cout << " Qingming G64 NTT 2^" << qm::kLogN << " Contract\n";
    }
    std::cout << "==========================================\n"
              << "Runs                    : " << options.runs << "\n"
              << "Warmup                  : " << options.warmup << "\n";
    if (!prelayout_only) {
        std::cout << "Interface                : "
                  << interface_name(options.interface_mode) << "\n";
    }
    if (prelayout_only || options.interface_mode == InterfaceMode::Standard) {
        std::cout << "Prelayout                : "
                  << prelayout_name(options.prelayout) << "\n";
    }
    std::cout << "Logical read+write kernels: " << logical_kernels << "\n"
              << "Minimum latency          : " << std::fixed << std::setprecision(4)
              << minimum << " ms\n"
              << "Median latency           : " << median << " ms\n"
              << "P95 latency              : " << p95 << " ms\n"
              << "Effective logical BW     : " << effective_gb_s << " GB/s\n"
              << "==========================================\n";

    if (options.csv) {
        std::cout << "CSV,"
                  << qm::kLogN << ","
                  << qm::kN << ","
                  << qm::kLogicalExact8x << ","
                  << interface_name(options.interface_mode) << ",";
        if (prelayout_only || options.interface_mode == InterfaceMode::Standard) {
            std::cout << prelayout_name(options.prelayout);
        } else {
            std::cout << "none";
        }
        std::cout << ","
                  << options.runs << ","
                  << options.warmup << ","
                  << minimum << ","
                  << median << ","
                  << p95 << ","
                  << effective_gb_s << "\n";
    }
}

static bool run_prelayout_check(Engine& engine, const Options& options) {
    std::cout << "\n[Prelayout contract] kernel="
              << prelayout_name(options.prelayout) << "\n";

    engine.prepare_pattern(InterfaceMode::Standard, qm::kN);
    engine.launch_prelayout(options.prelayout);
    HIP_CHECK(hipStreamSynchronize(engine.stream()));

    const auto fast_result = engine.check_fast_pattern(qm::kN);
    if (fast_result.first != 0ULL) {
        std::cerr << "[FAIL] standard->fast direct mapping; mismatches="
                  << fast_result.first << ", first_standard_index="
                  << fast_result.second << "\n";
        return false;
    }
    std::cout << "[PASS] standard->fast direct mapping over all 2^" << qm::kLogN << " elements\n";

    engine.launch_reverse_prelayout(options.prelayout);
    HIP_CHECK(hipStreamSynchronize(engine.stream()));

    const auto standard_result = engine.check_standard_pattern(qm::kN);
    if (standard_result.first != 0ULL) {
        std::cerr << "[FAIL] fast->standard roundtrip; mismatches="
                  << standard_result.first << ", first_standard_index="
                  << standard_result.second << "\n";
        return false;
    }
    std::cout << "[PASS] fast->standard roundtrip over all 2^" << qm::kLogN << " elements\n";
    return true;
}

static bool run_delta(Engine& engine, const Options& options) {
    std::cout << "\n[Delta] interface=" << interface_name(options.interface_mode);
    if (options.interface_mode == InterfaceMode::Standard) {
        std::cout << ", prelayout=" << prelayout_name(options.prelayout);
    }
    std::cout << "\n";

    engine.prepare_delta(options.interface_mode);
    engine.launch_pipeline(options.interface_mode, options.prelayout);
    HIP_CHECK(hipStreamSynchronize(engine.stream()));

    const auto result = engine.check_all_ones();
    if (result.first == 0ULL) {
        std::cout << "[PASS] delta vector: mapped output is all ones over N=2^" << qm::kLogN << "\n";
        return true;
    }

    u64 got = 0;
    HIP_CHECK(hipMemcpy(
        &got,
        engine.output() + result.second,
        sizeof(got),
        hipMemcpyDeviceToHost
    ));
    std::cerr << "[FAIL] delta vector mismatches=" << result.first
              << ", first_mapped_position=" << result.second
              << ", got=" << got << ", expected=1\n";
    return false;
}

static u64 direct_evaluate_sparse(u64 root_n, u64 k, u64 coefficients) {
    const u64 step = qm::gl_pow(root_n, k);
    u64 power = 1;
    u64 sum = 0;

    for (u64 n = 0; n < coefficients; ++n) {
        const u64 term = qm::gl_mul(qm::deterministic_value(n), power);
        sum = qm::gl_add(sum, term);
        power = qm::gl_mul(power, step);
    }
    return sum;
}

static bool run_sampled(Engine& engine, const Options& options) {
    const u64 coefficients =
        std::min<u64>(options.sample_coeffs, qm::kLogicalExact8x);

    std::cout << "\n[Sampled] interface=" << interface_name(options.interface_mode)
              << ", sparse_coefficients=" << coefficients << "\n";

    engine.prepare_pattern(options.interface_mode, coefficients);
    engine.launch_pipeline(options.interface_mode, options.prelayout);
    HIP_CHECK(hipStreamSynchronize(engine.stream()));

    std::vector<u64> ks;
    const u64 fixed[] = {
        0ULL, 1ULL, 2ULL, 3ULL,
        511ULL, 512ULL, 513ULL,
        1234567ULL,
        qm::kN / 2 - 7ULL,
        qm::kN / 2ULL,
        qm::kN - 1ULL
    };
    for (u64 k : fixed) {
        if (k < qm::kN) {
            ks.push_back(k);
        }
    }

    std::mt19937_64 rng(0x12C0FFEEULL);
    for (int i = 0; i < 8; ++i) {
        ks.push_back(rng() & (qm::kN - 1ULL));
    }

    bool ok = true;
    for (u64 k : ks) {
        const u64 mapped_position = qm::standard_frequency_to_mapped(k);
        u64 got = 0;
        HIP_CHECK(hipMemcpy(
            &got,
            engine.output() + mapped_position,
            sizeof(got),
            hipMemcpyDeviceToHost
        ));

        const u64 expected =
            direct_evaluate_sparse(engine.root_n(), k, coefficients);

        const bool point_ok = (got == expected);
        std::cout << "[Sampled] k=" << std::setw(10) << k
                  << " mapped_pos=" << std::setw(10) << mapped_position
                  << " expected=" << expected
                  << " got=" << got
                  << "  " << (point_ok ? "OK" : "MISMATCH") << "\n";
        ok = ok && point_ok;
    }

    if (ok) {
        std::cout << "[PASS] sampled direct evaluation matched the explicit "
                     "mapped_zyx contract\n";
    } else {
        std::cerr << "[FAIL] sampled direct evaluation mismatch\n";
    }
    return ok;
}

static void cpu_ntt_forward(
    std::vector<u64>& values,
    u64 root_n,
    int threads
) {
    const auto total_start = std::chrono::steady_clock::now();

    const auto bit_start = std::chrono::steady_clock::now();
    parallel_ranges(qm::kN, threads, [&](u64 begin, u64 end, int) {
        for (u64 i = begin; i < end; ++i) {
            const u64 reversed = reverse_bits_64(i) >> (64 - qm::kLogN);
            if (i < reversed) {
                std::swap(values[static_cast<std::size_t>(i)],
                          values[static_cast<std::size_t>(reversed)]);
            }
        }
    });
    const auto bit_end = std::chrono::steady_clock::now();
    std::cout << "[CPU reference] bit reversal: "
              << std::chrono::duration<double, std::milli>(bit_end - bit_start).count()
              << " ms\n";

    for (int log_len = 1; log_len <= qm::kLogN; ++log_len) {
        const u64 len = 1ULL << log_len;
        const u64 half = len >> 1;
        const u64 butterflies = qm::kN / 2;
        const u64 wlen = qm::gl_pow(root_n, qm::kN / len);

        const auto stage_start = std::chrono::steady_clock::now();

        parallel_ranges(butterflies, threads, [&](u64 begin, u64 end, int) {
            u64 q = begin;
            while (q < end) {
                const u64 block = q / half;
                const u64 j0 = q - block * half;
                const u64 available = half - j0;
                const u64 count = std::min<u64>(available, end - q);

                const u64 base = block * len + j0;
                u64 w = qm::gl_pow(wlen, j0);

                for (u64 offset = 0; offset < count; ++offset) {
                    const u64 left_position = base + offset;
                    const u64 right_position = left_position + half;

                    const u64 left =
                        values[static_cast<std::size_t>(left_position)];
                    const u64 right = qm::gl_mul(
                        values[static_cast<std::size_t>(right_position)], w);

                    values[static_cast<std::size_t>(left_position)] =
                        qm::gl_add(left, right);
                    values[static_cast<std::size_t>(right_position)] =
                        qm::gl_sub(left, right);

                    w = qm::gl_mul(w, wlen);
                }
                q += count;
            }
        });

        const auto stage_end = std::chrono::steady_clock::now();
        std::cout << "[CPU reference] stage log_len=" << log_len
                  << " len=" << len
                  << " time_ms="
                  << std::chrono::duration<double, std::milli>(
                         stage_end - stage_start).count()
                  << "\n";
    }

    const auto total_end = std::chrono::steady_clock::now();
    std::cout << "[CPU reference] total forward NTT: "
              << std::chrono::duration<double, std::milli>(
                     total_end - total_start).count()
              << " ms\n";
}

static bool run_cpu_reference(Engine& engine, const Options& options) {
    const u64 logical = std::min<u64>(options.cpu_logical, qm::kN);
    const std::size_t data_bytes =
        static_cast<std::size_t>(qm::kN) * sizeof(u64);

    std::cout << "\n[CPU reference] interface="
              << interface_name(options.interface_mode)
              << ", logical_coefficients=" << logical
              << ", threads=" << options.threads << "\n"
              << "[CPU reference] host memory requirement is about 2 GiB.\n";

    engine.prepare_pattern(options.interface_mode, logical);

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start, engine.stream()));
    engine.launch_pipeline(options.interface_mode, options.prelayout);
    HIP_CHECK(hipEventRecord(stop, engine.stream()));
    HIP_CHECK(hipEventSynchronize(stop));

    float gpu_ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&gpu_ms, start, stop));
    hipEventDestroy(stop);
    hipEventDestroy(start);
    std::cout << "[CPU reference] GPU pipeline: "
              << gpu_ms << " ms\n";

    std::vector<u64> gpu_output(static_cast<std::size_t>(qm::kN));
    std::vector<u64> cpu_values(static_cast<std::size_t>(qm::kN), 0ULL);

    std::cout << "[CPU reference] copying full mapped GPU output D2H...\n";
    HIP_CHECK(hipMemcpy(
        gpu_output.data(),
        engine.output(),
        data_bytes,
        hipMemcpyDeviceToHost
    ));

    std::cout << "[CPU reference] generating standard-order CPU input...\n";
    parallel_ranges(logical, options.threads, [&](u64 begin, u64 end, int) {
        for (u64 n = begin; n < end; ++n) {
            cpu_values[static_cast<std::size_t>(n)] =
                qm::deterministic_value(n);
        }
    });

    cpu_ntt_forward(cpu_values, engine.root_n(), options.threads);

    std::atomic<unsigned long long> mismatch_count{0ULL};
    std::atomic<unsigned long long> first_mismatch{
        std::numeric_limits<unsigned long long>::max()
    };

    parallel_ranges(qm::kN, options.threads, [&](u64 begin, u64 end, int) {
        unsigned long long local_count = 0;
        unsigned long long local_first =
            std::numeric_limits<unsigned long long>::max();

        for (u64 k = begin; k < end; ++k) {
            const u64 mapped = qm::standard_frequency_to_mapped(k);
            if (cpu_values[static_cast<std::size_t>(k)] !=
                gpu_output[static_cast<std::size_t>(mapped)]) {
                ++local_count;
                if (local_first ==
                    std::numeric_limits<unsigned long long>::max()) {
                    local_first = k;
                }
            }
        }

        mismatch_count.fetch_add(local_count, std::memory_order_relaxed);
        if (local_first != std::numeric_limits<unsigned long long>::max()) {
            auto current = first_mismatch.load(std::memory_order_relaxed);
            while (local_first < current &&
                   !first_mismatch.compare_exchange_weak(
                       current, local_first, std::memory_order_relaxed)) {
            }
        }
    });

    if (mismatch_count.load() == 0ULL) {
        std::cout << "[PASS] full CPU radix-2 reference matched explicit "
                     "mapped_zyx output over all 2^" << qm::kLogN << " elements\n";
        return true;
    }

    const u64 first = first_mismatch.load();
    const u64 mapped = qm::standard_frequency_to_mapped(first);
    std::cerr << "[FAIL] full CPU reference mismatches="
              << mismatch_count.load()
              << ", first_standard_k=" << first
              << ", mapped_position=" << mapped
              << ", expected=" << cpu_values[static_cast<std::size_t>(first)]
              << ", got=" << gpu_output[static_cast<std::size_t>(mapped)]
              << "\n";
    return false;
}

static void print_help(const char* program) {
    std::cout
        << "Usage: " << program << " [options]\n\n"
        << "Interface:\n"
        << "  --interface fast|standard\n"
        << "  --prelayout scalar|tiled\n\n"
        << "Actions (can be combined):\n"
        << "  --self-test\n"
        << "  --prelayout-check\n"
        << "  --prelayout-only\n"
        << "  --bench\n"
        << "  --delta\n"
        << "  --sampled\n"
        << "  --cpu-reference\n\n"
        << "Output:\n"
        << "  --csv               print an extra machine-readable benchmark line\n\n"
        << "Tuning:\n"
        << "  --runs N\n"
        << "  --warmup N\n"
        << "  --threads N\n"
        << "  --sample-coeffs N\n"
        << "  --cpu-logical N\n\n"
        << "Recommended first validation:\n"
        << "  " << program << " --self-test\n"
        << "  " << program << " --interface fast --delta --sampled\n"
        << "  " << program << " --interface standard --prelayout tiled "
                          "--prelayout-check --delta --sampled\n";
}

static Options parse_options(int argc, char** argv) {
    Options options;

    auto need_value = [&](int& index, const char* name) -> std::string {
        if (index + 1 >= argc) {
            throw std::runtime_error(std::string("Missing value after ") + name);
        }
        return argv[++index];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        if (argument == "--interface") {
            const std::string value = need_value(i, "--interface");
            if (value == "fast") {
                options.interface_mode = InterfaceMode::Fast;
            } else if (value == "standard") {
                options.interface_mode = InterfaceMode::Standard;
            } else {
                throw std::runtime_error("--interface must be fast or standard");
            }
        } else if (argument == "--prelayout" ||
                   argument == "--prelayout-kernel") {
            const std::string value = need_value(i, argument.c_str());
            if (value == "scalar") {
                options.prelayout = PrelayoutKind::Scalar;
            } else if (value == "tiled") {
                options.prelayout = PrelayoutKind::Tiled;
            } else {
                throw std::runtime_error("--prelayout must be scalar or tiled");
            }
        } else if (argument == "--self-test") {
            options.self_test = true;
        } else if (argument == "--prelayout-check") {
            options.prelayout_check = true;
        } else if (argument == "--prelayout-only") {
            options.prelayout_only = true;
        } else if (argument == "--bench") {
            options.bench = true;
        } else if (argument == "--delta") {
            options.delta = true;
        } else if (argument == "--sampled") {
            options.sampled = true;
        } else if (argument == "--cpu-reference") {
            options.cpu_reference = true;
        } else if (argument == "--csv") {
            options.csv = true;
        } else if (argument == "--runs") {
            options.runs = std::stoi(need_value(i, "--runs"));
        } else if (argument == "--warmup") {
            options.warmup = std::stoi(need_value(i, "--warmup"));
        } else if (argument == "--threads") {
            options.threads = std::stoi(need_value(i, "--threads"));
        } else if (argument == "--sample-coeffs") {
            options.sample_coeffs =
                static_cast<u64>(std::stoull(need_value(i, "--sample-coeffs")));
        } else if (argument == "--cpu-logical") {
            options.cpu_logical =
                static_cast<u64>(std::stoull(need_value(i, "--cpu-logical")));
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else {
            throw std::runtime_error("Unknown option: " + argument);
        }
    }

    if (options.runs <= 0 || options.warmup < 0 || options.threads <= 0) {
        throw std::runtime_error("runs/threads must be positive; warmup non-negative");
    }

    const bool any_action =
        options.self_test || options.prelayout_check || options.prelayout_only ||
        options.bench || options.delta || options.sampled ||
        options.cpu_reference || options.help;

    if (!any_action) {
        options.help = true;
    }

    return options;
}

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.help) {
            print_help(argv[0]);
            return EXIT_SUCCESS;
        }

        print_banner(options);

        bool all_ok = true;
        if (options.self_test) {
            all_ok = run_host_self_test() && all_ok;
        }

        const bool needs_gpu =
            options.prelayout_check || options.prelayout_only ||
            options.bench || options.delta || options.sampled ||
            options.cpu_reference;

        if (!needs_gpu) {
            return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
        }

        // These must be set before HIP creates a context.
        setenv("HSA_POLL_PUT", "1", 0);
        setenv("HSA_ENABLE_INTERRUPT", "0", 0);
        const hipError_t flags_status = hipSetDeviceFlags(hipDeviceScheduleSpin);
        if (flags_status != hipSuccess) {
            // Some runtimes reject changing flags after implicit context setup.
            // This tuning is optional; correctness does not depend on it.
            std::cerr << "[Runtime note] hipSetDeviceFlags: "
                      << hipGetErrorString(flags_status)
                      << " (continuing without spin scheduling)\n";
        }

        Engine engine;

        if (options.prelayout_check) {
            all_ok = run_prelayout_check(engine, options) && all_ok;
        }

        if (options.prelayout_only) {
            const auto samples = benchmark_prelayout(engine, options);
            print_benchmark(samples, options, true);
        }

        if (options.delta) {
            all_ok = run_delta(engine, options) && all_ok;
        }

        if (options.sampled) {
            all_ok = run_sampled(engine, options) && all_ok;
        }

        if (options.cpu_reference) {
            all_ok = run_cpu_reference(engine, options) && all_ok;
        }

        if (options.bench) {
            const auto samples = benchmark_pipeline(engine, options);
            print_benchmark(samples, options, false);
        }

        if (all_ok) {
            std::cout << "\n[PASS] All selected Qingming correctness gates passed.\n";
            return EXIT_SUCCESS;
        }

        std::cerr << "\n[FAIL] One or more Qingming correctness gates failed.\n";
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Fatal error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
}
