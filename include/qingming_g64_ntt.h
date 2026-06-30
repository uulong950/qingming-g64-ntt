#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QINGMING_G64_NTT_LOG_N 24
#define QINGMING_G64_NTT_N 16777216
#define QINGMING_G64_NTT_PRIME 0xFFFFFFFF00000001ULL

typedef struct qingming_g64_ntt_context qingming_g64_ntt_context;

typedef enum {
    QINGMING_SUCCESS = 0,
    QINGMING_ERROR_INVALID_ARGUMENT = -1,
    QINGMING_ERROR_HIP = -2,
    QINGMING_ERROR_UNSUPPORTED_SIZE = -3,
    QINGMING_ERROR_ALLOCATION = -4
} qingming_status;

qingming_status qingming_g64_ntt_create(qingming_g64_ntt_context** ctx, int num_streams);
qingming_status qingming_g64_ntt_destroy(qingming_g64_ntt_context* ctx);

qingming_status qingming_g64_ntt_forward(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* h_in,
    uint64_t* h_out
);

qingming_status qingming_g64_ntt_inverse(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* h_in,
    uint64_t* h_out
);

qingming_status qingming_g64_ntt_forward_device(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* d_in,
    uint64_t* d_out
);

qingming_status qingming_g64_ntt_inverse_device(
    qingming_g64_ntt_context* ctx,
    int stream_id,
    const uint64_t* d_in,
    uint64_t* d_out
);

qingming_status qingming_g64_ntt_sync(qingming_g64_ntt_context* ctx, int stream_id);
const char* qingming_g64_ntt_status_string(qingming_status status);

#ifdef __cplusplus
}
#endif
