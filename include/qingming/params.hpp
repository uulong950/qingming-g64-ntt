#pragma once

#include <cstdint>

#ifndef QINGMING_LOG_N
#define QINGMING_LOG_N 27
#endif

namespace qingming {

using u64 = std::uint64_t;

inline constexpr u64 kModulus = 0xFFFFFFFF00000001ULL;
inline constexpr u64 kGenerator = 7ULL;

inline constexpr int kAxisBits = 9;
inline constexpr u64 kAxis = 1ULL << kAxisBits;          // 512
inline constexpr u64 kAxisMask = kAxis - 1ULL;
inline constexpr u64 kAxis2 = kAxis * kAxis;             // 2^18

inline constexpr int kLogN = QINGMING_LOG_N;
static_assert(kLogN >= 20 && kLogN <= 27,
              "QINGMING_LOG_N scaling targets currently support 20..27.");

inline constexpr int kFinalAxisBits = kLogN - 2 * kAxisBits;
inline constexpr u64 kFinalAxis = 1ULL << kFinalAxisBits;
inline constexpr u64 kFinalAxisMask = kFinalAxis - 1ULL;
inline constexpr u64 kFinalPlane = kAxis * kFinalAxis;

inline constexpr u64 kN = kFinalAxis * kAxis * kAxis;
inline constexpr u64 kLogicalExact8x = kN >> 3;

inline constexpr int kNttThreads = 256;
inline constexpr int kTile = 32;
inline constexpr int kTileRowsPerBlock = 8;

static_assert(kN == (1ULL << kLogN));
static_assert(kNttThreads * 2 == kAxis);
static_assert(kFinalAxis >= 4 && kFinalAxis <= kAxis);

} // namespace qingming
