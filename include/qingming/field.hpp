#pragma once

#include "qingming/params.hpp"

#include <cstdint>

namespace qingming {

__host__ __device__ __forceinline__
u64 gl_add(u64 a, u64 b) {
    u64 sum = a + b;
    const u64 carry = (sum < a) ? 0xFFFFFFFFULL : 0ULL;
    sum += carry;
    if (sum >= kModulus || sum < carry) {
        sum -= kModulus;
    }
    return sum;
}

__host__ __device__ __forceinline__
u64 gl_sub(u64 a, u64 b) {
    return (a >= b) ? (a - b) : (a + (kModulus - b));
}

__host__ __device__ __forceinline__
u64 gl_mul(u64 a, u64 b) {
    const __uint128_t product = static_cast<__uint128_t>(a) * b;
    const u64 lo = static_cast<u64>(product);
    const u64 hi = static_cast<u64>(product >> 64);

    const u64 hi_lo = static_cast<std::uint32_t>(hi);
    const u64 hi_hi = hi >> 32;

    u64 t = lo + (hi_lo << 32);
    const u64 carry = (t < lo) ? 1ULL : 0ULL;
    const u64 sub = hi_lo + hi_hi;

    t += carry * 0xFFFFFFFFULL;
    if (t >= sub) {
        t -= sub;
    } else {
        t = t + kModulus - sub;
    }
    if (t >= kModulus) {
        t -= kModulus;
    }
    return t;
}

inline u64 gl_pow(u64 base, u64 exponent) {
    u64 result = 1;
    while (exponent != 0) {
        if (exponent & 1ULL) {
            result = gl_mul(result, base);
        }
        base = gl_mul(base, base);
        exponent >>= 1;
    }
    return result;
}

inline u64 gl_inv(u64 value) {
    return gl_pow(value, kModulus - 2ULL);
}

inline u64 deterministic_value(u64 standard_index) {
    // Deliberately simple, reproducible and identical under host/device
    // unsigned 64-bit wraparound.
    u64 value = standard_index * 0x9E3779B97F4A7C15ULL
              + 0xD1B54A32D192ED03ULL;
    if (value >= kModulus) {
        value -= kModulus;
    }
    return value;
}

__host__ __device__ __forceinline__
u64 deterministic_value_hd(u64 standard_index) {
    u64 value = standard_index * 0x9E3779B97F4A7C15ULL
              + 0xD1B54A32D192ED03ULL;
    if (value >= kModulus) {
        value -= kModulus;
    }
    return value;
}

} // namespace qingming
