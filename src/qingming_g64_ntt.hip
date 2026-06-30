#include "qingming_g64_ntt.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>

#define GOLDILOCKS_PRIME 0xFFFFFFFF00000001ULL

static constexpr int N_SIZE = QINGMING_G64_NTT_N;
static constexpr size_t DATA_BYTES = static_cast<size_t>(N_SIZE) * sizeof(uint64_t);

#define QM_RETURN_IF_HIP_ERROR(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        std::fprintf(stderr, "[qingming-g64-ntt] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        return QINGMING_ERROR_HIP; \
    } \
} while (0)

#define QM_KERNEL_CHECK() QM_RETURN_IF_HIP_ERROR(hipGetLastError())

__host__ __device__ __forceinline__ uint64_t goldilocks_add(uint64_t a, uint64_t b) {
    uint64_t res = a + b;
    if (res < a) res += 0xFFFFFFFFULL;
    if (res >= GOLDILOCKS_PRIME) res -= GOLDILOCKS_PRIME;
    return res;
}

__host__ __device__ __forceinline__ uint64_t goldilocks_sub(uint64_t a, uint64_t b) {
    uint64_t res = a - b;
    if (a < b) res -= 0xFFFFFFFFULL;
    return res;
}

__host__ __device__ __forceinline__ uint64_t goldilocks_mul(uint64_t a, uint64_t b) {
#ifndef __HIP_DEVICE_COMPILE__
    unsigned __int128 prod = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(prod % GOLDILOCKS_PRIME);
#else
    uint64_t L = a * b;
    uint64_t H = __umul64hi(a, b);
    uint32_t H_hi = static_cast<uint32_t>(H >> 32);
    uint32_t H_lo = static_cast<uint32_t>(H & 0xFFFFFFFFU);
    uint64_t t = static_cast<uint64_t>(H_lo) << 32;
    uint64_t res = L;
    bool carry = (res > 0xFFFFFFFFFFFFFFFFULL - t);
    res += t;
    uint64_t sub = static_cast<uint64_t>(H_lo) + H_hi;
    bool borrow = (res < sub);
    res -= sub;
    if (carry && !borrow) {
        bool c2 = (res > 0xFFFFFFFFFFFFFFFFULL - 0xFFFFFFFFULL);
        res += 0xFFFFFFFFULL;
        if (c2) res += 0xFFFFFFFFULL;
    } else if (borrow && !carry) {
        bool b2 = (res < 0xFFFFFFFFULL);
        res -= 0xFFFFFFFFULL;
        if (b2) res -= 0xFFFFFFFFULL;
    }
    if (res >= GOLDILOCKS_PRIME) res -= GOLDILOCKS_PRIME;
    return res;
#endif
}

__host__ __device__ __forceinline__ uint64_t goldilocks_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    while (exp > 0) {
        if (exp & 1) res = goldilocks_mul(res, base);
        base = goldilocks_mul(base, base);
        exp >>= 1;
    }
    return res;
}

__host__ __device__ __forceinline__ uint64_t goldilocks_inv(uint64_t x) {
    return goldilocks_pow(x, GOLDILOCKS_PRIME - 2);
}

__device__ __forceinline__ uint64_t wave_shfl_xor_64(uint64_t val, int lane_mask) {
    uint32_t lo = __shfl_xor(static_cast<uint32_t>(val), lane_mask);
    uint32_t hi = __shfl_xor(static_cast<uint32_t>(val >> 32), lane_mask);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__global__ __launch_bounds__(32) void qingming_ntt_256_l0_kernel_dif(
    uint64_t* __restrict__ d_data,
    const uint64_t* __restrict__ twiddles,
    int num_batches
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= num_batches) return;

    int tid = threadIdx.x;
    uint64_t* my_batch_ptr = d_data + static_cast<size_t>(batch_idx) * 256;
    uint64_t reg[8];

    #pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] = my_batch_ptr[tid + i * 32];

    #pragma unroll
    for (int stage = 0, stride = 4; stage < 3; ++stage, stride >>= 1) {
        int half = stride * 32;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & stride) == 0) {
                uint64_t u = reg[i];
                uint64_t v = reg[i + stride];
                int logical_pos = tid + i * 32;
                int twid_idx = (logical_pos % half) * (128 / half);
                reg[i] = goldilocks_add(u, v);
                reg[i + stride] = goldilocks_mul(goldilocks_sub(u, v), twiddles[twid_idx]);
            }
        }
    }

    #pragma unroll
    for (int stage = 0, stride = 16; stage < 5; ++stage, stride >>= 1) {
        int half = stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint64_t partner_val = wave_shfl_xor_64(reg[i], stride);
            bool is_top = (tid & stride) == 0;
            uint64_t u = is_top ? reg[i] : partner_val;
            uint64_t v = is_top ? partner_val : reg[i];
            int logical_pos = tid + i * 32;
            int twid_idx = (logical_pos % half) * (128 / half);
            uint64_t new_u = goldilocks_add(u, v);
            uint64_t v_twid = goldilocks_mul(goldilocks_sub(u, v), twiddles[twid_idx]);
            reg[i] = is_top ? new_u : v_twid;
        }
    }

    __shared__ uint64_t smem[256];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int logical_pos = tid + i * 32;
        int reversed_pos = __brev(static_cast<unsigned int>(logical_pos)) >> 24;
        smem[reversed_pos] = reg[i];
    }

    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) my_batch_ptr[tid + i * 32] = smem[tid + i * 32];
}

__global__ void transpose_0_kernel(uint64_t* __restrict__ B, const uint64_t* __restrict__ A) {
    __shared__ uint64_t tile[32][33];
    int y = blockIdx.z;
    int x_in = blockIdx.x * 32 + threadIdx.x;
    int z_in = blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        tile[threadIdx.y + i][threadIdx.x] =
            A[static_cast<size_t>(z_in + i) * 65536 + static_cast<size_t>(y) * 256 + x_in];
    }

    __syncthreads();

    int z_out = blockIdx.y * 32 + threadIdx.x;
    int x_out = blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        B[static_cast<size_t>(x_out + i) * 65536 + static_cast<size_t>(y) * 256 + z_out] =
            tile[threadIdx.x][threadIdx.y + i];
    }
}

__global__ void transpose_1_kernel(uint64_t* __restrict__ A, const uint64_t* __restrict__ B, const uint64_t* __restrict__ twiddles) {
    __shared__ uint64_t tile[32][33];
    int x = blockIdx.z;
    int m3_in = blockIdx.x * 32 + threadIdx.x;
    int y_in = blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        tile[threadIdx.y + i][threadIdx.x] =
            B[static_cast<size_t>(x) * 65536 + static_cast<size_t>(y_in + i) * 256 + m3_in];
    }

    __syncthreads();

    int y_out = blockIdx.y * 32 + threadIdx.x;
    int m3_out = blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        uint64_t val = tile[threadIdx.x][threadIdx.y + i];
        uint64_t exp = static_cast<uint64_t>(m3_out + i) * static_cast<uint64_t>(y_out * 256 + x);
        A[static_cast<size_t>(x) * 65536 + static_cast<size_t>(m3_out + i) * 256 + y_out] =
            goldilocks_mul(val, twiddles[exp]);
    }
}

__global__ void transpose_2_kernel(uint64_t* __restrict__ B, const uint64_t* __restrict__ A, const uint64_t* __restrict__ twiddles) {
    __shared__ uint64_t tile[32][33];
    int m3 = blockIdx.z;
    int m2_in = blockIdx.x * 32 + threadIdx.x;
    int x_in = blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        tile[threadIdx.y + i][threadIdx.x] =
            A[static_cast<size_t>(x_in + i) * 65536 + static_cast<size_t>(m3) * 256 + m2_in];
    }

    __syncthreads();

    int x_out = blockIdx.y * 32 + threadIdx.x;
    int m2_out = blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        uint64_t val = tile[threadIdx.x][threadIdx.y + i];
        uint64_t exp = static_cast<uint64_t>(m2_out + i) * static_cast<uint64_t>(x_out) * 256ULL;
        B[static_cast<size_t>(m2_out + i) * 65536 + static_cast<size_t>(m3) * 256 + x_out] =
            goldilocks_mul(val, twiddles[exp]);
    }
}

__global__ void transpose_3_kernel(uint64_t* __restrict__ A, const uint64_t* __restrict__ B) {
    __shared__ uint64_t tile[32][33];
    int c_in = blockIdx.x * 32 + threadIdx.x;
    int r_in = blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        tile[threadIdx.y + i][threadIdx.x] =
            B[static_cast<size_t>(r_in + i) * 256 + c_in];
    }

    __syncthreads();

    int r_out = blockIdx.y * 32 + threadIdx.x;
    int c_out = blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        A[static_cast<size_t>(c_out + i) * 65536 + r_out] =
            tile[threadIdx.x][threadIdx.y + i];
    }
}

__global__ void qingming_normalize_kernel(uint64_t* __restrict__ d_data, uint64_t n_inv, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) d_data[idx] = goldilocks_mul(d_data[idx], n_inv);
}

struct qingming_g64_ntt_context {
    int num_streams;
    uint64_t* d_twiddles_256;
    uint64_t* d_global_twiddles;
    uint64_t* d_inv_twiddles_256;
    uint64_t* d_inv_global_twiddles;
    uint64_t n_inv;
    std::vector<hipStream_t> streams;
    std::vector<uint64_t*> d_buffer_A;
    std::vector<uint64_t*> d_buffer_B;
};

static bool valid_context_and_stream(qingming_g64_ntt_context* ctx, int stream_id) {
    return ctx && stream_id >= 0 && stream_id < ctx->num_streams;
}

static void generate_twiddles(int N, uint64_t omega, std::vector<uint64_t>& t_256, std::vector<uint64_t>& t_global) {
    uint64_t root_256 = goldilocks_pow(omega, static_cast<uint64_t>(N / 256));

    uint64_t w = 1;
    for (int i = 0; i < 128; i++) {
        t_256[i] = w;
        w = goldilocks_mul(w, root_256);
    }

    uint64_t w_global = 1;
    for (int i = 0; i < N; i++) {
        t_global[i] = w_global;
        w_global = goldilocks_mul(w_global, omega);
    }
}

static qingming_status execute_forward_internal(qingming_g64_ntt_context* ctx, int stream_id) {
    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];
    uint64_t* d_B = ctx->d_buffer_B[stream_id];

    dim3 grid_t0_1_2(8, 8, 256);
    dim3 grid_t3(8, 2048);
    dim3 block_t(32, 8);
    dim3 grid_ntt(65536, 1, 1);

    transpose_0_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_B, d_A);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_B, ctx->d_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_1_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_A, d_B, ctx->d_global_twiddles);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_A, ctx->d_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_2_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_B, d_A, ctx->d_global_twiddles);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_B, ctx->d_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_3_kernel<<<grid_t3, block_t, 0, stream>>>(d_A, d_B);
    QM_KERNEL_CHECK();

    return QINGMING_SUCCESS;
}

static qingming_status execute_inverse_internal(qingming_g64_ntt_context* ctx, int stream_id) {
    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];
    uint64_t* d_B = ctx->d_buffer_B[stream_id];

    dim3 grid_t0_1_2(8, 8, 256);
    dim3 grid_t3(8, 2048);
    dim3 block_t(32, 8);
    dim3 grid_ntt(65536, 1, 1);

    transpose_0_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_B, d_A);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_B, ctx->d_inv_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_1_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_A, d_B, ctx->d_inv_global_twiddles);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_A, ctx->d_inv_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_2_kernel<<<grid_t0_1_2, block_t, 0, stream>>>(d_B, d_A, ctx->d_inv_global_twiddles);
    QM_KERNEL_CHECK();

    qingming_ntt_256_l0_kernel_dif<<<grid_ntt, 32, 0, stream>>>(d_B, ctx->d_inv_twiddles_256, 65536);
    QM_KERNEL_CHECK();

    transpose_3_kernel<<<grid_t3, block_t, 0, stream>>>(d_A, d_B);
    QM_KERNEL_CHECK();

    int threads = 256;
    int blocks = (N_SIZE + threads - 1) / threads;
    qingming_normalize_kernel<<<blocks, threads, 0, stream>>>(d_A, ctx->n_inv, N_SIZE);
    QM_KERNEL_CHECK();

    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_create(qingming_g64_ntt_context** out_ctx, int num_streams) {
    if (!out_ctx || num_streams <= 0) return QINGMING_ERROR_INVALID_ARGUMENT;
    *out_ctx = nullptr;

    qingming_g64_ntt_context* ctx = nullptr;
    try {
        ctx = new qingming_g64_ntt_context();
    } catch (const std::bad_alloc&) {
        return QINGMING_ERROR_ALLOCATION;
    }

    ctx->num_streams = num_streams;
    ctx->d_twiddles_256 = nullptr;
    ctx->d_global_twiddles = nullptr;
    ctx->d_inv_twiddles_256 = nullptr;
    ctx->d_inv_global_twiddles = nullptr;
    ctx->n_inv = goldilocks_inv(static_cast<uint64_t>(N_SIZE));

    uint64_t omega = goldilocks_pow(7ULL, 0xFFFFFFFF00000000ULL / static_cast<uint64_t>(N_SIZE));
    uint64_t inv_omega = goldilocks_inv(omega);

    std::vector<uint64_t> h_twiddles_256(128);
    std::vector<uint64_t> h_global_twiddles(N_SIZE);
    std::vector<uint64_t> h_inv_twiddles_256(128);
    std::vector<uint64_t> h_inv_global_twiddles(N_SIZE);

    generate_twiddles(N_SIZE, omega, h_twiddles_256, h_global_twiddles);
    generate_twiddles(N_SIZE, inv_omega, h_inv_twiddles_256, h_inv_global_twiddles);

    QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_twiddles_256), 128 * sizeof(uint64_t)));
    QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_global_twiddles), DATA_BYTES));
    QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_inv_twiddles_256), 128 * sizeof(uint64_t)));
    QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_inv_global_twiddles), DATA_BYTES));

    QM_RETURN_IF_HIP_ERROR(hipMemcpy(ctx->d_twiddles_256, h_twiddles_256.data(), 128 * sizeof(uint64_t), hipMemcpyHostToDevice));
    QM_RETURN_IF_HIP_ERROR(hipMemcpy(ctx->d_global_twiddles, h_global_twiddles.data(), DATA_BYTES, hipMemcpyHostToDevice));
    QM_RETURN_IF_HIP_ERROR(hipMemcpy(ctx->d_inv_twiddles_256, h_inv_twiddles_256.data(), 128 * sizeof(uint64_t), hipMemcpyHostToDevice));
    QM_RETURN_IF_HIP_ERROR(hipMemcpy(ctx->d_inv_global_twiddles, h_inv_global_twiddles.data(), DATA_BYTES, hipMemcpyHostToDevice));

    ctx->streams.resize(num_streams);
    ctx->d_buffer_A.resize(num_streams, nullptr);
    ctx->d_buffer_B.resize(num_streams, nullptr);

    for (int i = 0; i < num_streams; ++i) {
        QM_RETURN_IF_HIP_ERROR(hipStreamCreate(&(ctx->streams[i])));
        QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_buffer_A[i]), DATA_BYTES));
        QM_RETURN_IF_HIP_ERROR(hipMalloc(&(ctx->d_buffer_B[i]), DATA_BYTES));
    }

    *out_ctx = ctx;
    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_destroy(qingming_g64_ntt_context* ctx) {
    if (!ctx) return QINGMING_SUCCESS;

    if (ctx->d_twiddles_256) hipFree(ctx->d_twiddles_256);
    if (ctx->d_global_twiddles) hipFree(ctx->d_global_twiddles);
    if (ctx->d_inv_twiddles_256) hipFree(ctx->d_inv_twiddles_256);
    if (ctx->d_inv_global_twiddles) hipFree(ctx->d_inv_global_twiddles);

    for (int i = 0; i < ctx->num_streams; ++i) {
        if (ctx->streams[i]) hipStreamDestroy(ctx->streams[i]);
        if (ctx->d_buffer_A[i]) hipFree(ctx->d_buffer_A[i]);
        if (ctx->d_buffer_B[i]) hipFree(ctx->d_buffer_B[i]);
    }

    delete ctx;
    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_forward(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* h_in,
    uint64_t* h_out
) {
    if (!valid_context_and_stream(ctx, stream_id) || !h_in || !h_out) return QINGMING_ERROR_INVALID_ARGUMENT;

    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_A, h_in, DATA_BYTES, hipMemcpyHostToDevice, stream));

    qingming_status st = execute_forward_internal(ctx, stream_id);
    if (st != QINGMING_SUCCESS) return st;

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(h_out, d_A, DATA_BYTES, hipMemcpyDeviceToHost, stream));
    QM_RETURN_IF_HIP_ERROR(hipStreamSynchronize(stream));

    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_inverse(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* h_in,
    uint64_t* h_out
) {
    if (!valid_context_and_stream(ctx, stream_id) || !h_in || !h_out) return QINGMING_ERROR_INVALID_ARGUMENT;

    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_A, h_in, DATA_BYTES, hipMemcpyHostToDevice, stream));

    qingming_status st = execute_inverse_internal(ctx, stream_id);
    if (st != QINGMING_SUCCESS) return st;

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(h_out, d_A, DATA_BYTES, hipMemcpyDeviceToHost, stream));
    QM_RETURN_IF_HIP_ERROR(hipStreamSynchronize(stream));

    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_forward_device(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* d_in,
    uint64_t* d_out
) {
    if (!valid_context_and_stream(ctx, stream_id) || !d_in || !d_out) return QINGMING_ERROR_INVALID_ARGUMENT;

    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_A, d_in, DATA_BYTES, hipMemcpyDeviceToDevice, stream));

    qingming_status st = execute_forward_internal(ctx, stream_id);
    if (st != QINGMING_SUCCESS) return st;

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_out, d_A, DATA_BYTES, hipMemcpyDeviceToDevice, stream));
    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_inverse_device(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* d_in,
    uint64_t* d_out
) {
    if (!valid_context_and_stream(ctx, stream_id) || !d_in || !d_out) return QINGMING_ERROR_INVALID_ARGUMENT;

    hipStream_t stream = ctx->streams[stream_id];
    uint64_t* d_A = ctx->d_buffer_A[stream_id];

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_A, d_in, DATA_BYTES, hipMemcpyDeviceToDevice, stream));

    qingming_status st = execute_inverse_internal(ctx, stream_id);
    if (st != QINGMING_SUCCESS) return st;

    QM_RETURN_IF_HIP_ERROR(hipMemcpyAsync(d_out, d_A, DATA_BYTES, hipMemcpyDeviceToDevice, stream));
    return QINGMING_SUCCESS;
}

extern "C" qingming_status qingming_g64_ntt_sync(qingming_g64_ntt_context* ctx, int stream_id) {
    if (!valid_context_and_stream(ctx, stream_id)) return QINGMING_ERROR_INVALID_ARGUMENT;
    QM_RETURN_IF_HIP_ERROR(hipStreamSynchronize(ctx->streams[stream_id]));
    return QINGMING_SUCCESS;
}

extern "C" const char* qingming_g64_ntt_status_string(qingming_status status) {
    switch (status) {
        case QINGMING_SUCCESS: return "QINGMING_SUCCESS";
        case QINGMING_ERROR_INVALID_ARGUMENT: return "QINGMING_ERROR_INVALID_ARGUMENT";
        case QINGMING_ERROR_HIP: return "QINGMING_ERROR_HIP";
        case QINGMING_ERROR_UNSUPPORTED_SIZE: return "QINGMING_ERROR_UNSUPPORTED_SIZE";
        case QINGMING_ERROR_ALLOCATION: return "QINGMING_ERROR_ALLOCATION";
        default: return "QINGMING_ERROR_UNKNOWN";
    }
}
