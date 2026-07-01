#pragma once

#include "qingming/params.hpp"

namespace qingming {

// Standard scalar index for the scaling family:
//   n = x + kFinalAxis*y + kFinalAxis*512*z
//
// For the default target, kFinalAxis = 512, so this is exactly:
//   n = x + 512*y + 512^2*z
//
// Standard physical storage:
//   standard[z][y][x]
//
// Fast input:
//   fast[x][y][z] = standard[z][y][x]
//
// Mapped output:
//   mapped[k0][k1][k2] = standard_ntt[k2][k1][k0]
//
// The same digit-reversal permutation is used by standard->fast input
// and standard-frequency->mapped-output.

__host__ __device__ __forceinline__
u64 reverse_base_digits(u64 index) {
    const u64 d0 = index & kFinalAxisMask;
    const u64 d1 = (index >> kFinalAxisBits) & kAxisMask;
    const u64 d2 = index >> (kFinalAxisBits + kAxisBits);
    return d0 * kAxis2 + d1 * kAxis + d2;
}

__host__ __device__ __forceinline__
u64 reverse_base512_digits(u64 index) {
    return reverse_base_digits(index);
}

__host__ __device__ __forceinline__
u64 standard_to_fast(u64 standard_index) {
    return reverse_base_digits(standard_index);
}

__host__ __device__ __forceinline__
u64 fast_to_standard(u64 fast_index) {
    return reverse_base_digits(fast_index);
}

__host__ __device__ __forceinline__
u64 standard_frequency_to_mapped(u64 standard_k) {
    return reverse_base_digits(standard_k);
}

__host__ __device__ __forceinline__
u64 mapped_to_standard_frequency(u64 mapped_position) {
    return reverse_base_digits(mapped_position);
}

} // namespace qingming
