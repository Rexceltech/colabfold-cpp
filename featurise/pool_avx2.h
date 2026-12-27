// Shared runtime-dispatched AVX2 primitives for MSA pool parsing, compaction,
// tokenization, and tiled profile/deletion reductions across protenix_pool.h,
// boltz_pool.h, rf3_pool.h, and bioemu2_features.h.
//
// Compile-time escape hatch: -DLF_POOL_AVX2=0 (or -DLF_POOL_X86_AVX2=0) disables
// all AVX2 code paths for pure scalar fallback verification.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#undef LF_POOL_AVX2
#define LF_POOL_AVX2 0
#elif defined(LF_POOL_X86_AVX2) && !LF_POOL_X86_AVX2
#undef LF_POOL_AVX2
#define LF_POOL_AVX2 0
#elif !defined(LF_POOL_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_POOL_AVX2 1
#else
#define LF_POOL_AVX2 0
#endif
#endif

#if LF_POOL_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf::pool_avx2 {

inline bool hasAvx2() noexcept {
#if LF_POOL_AVX2 && !defined(__CUDACC__)
  static const bool yes = [] {
#if defined(__AVX2__)
    return true;
#else
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
#endif
  }();
  return yes;
#else
  return false;
#endif
}

inline int ctz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(mask);
#else
  int n = 0;
  while ((mask & 1u) == 0u) { mask >>= 1; ++n; }
  return n;
#endif
}

inline int clz32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_clz(mask);
#else
  int n = 0;
  while ((mask & 0x80000000u) == 0u) { mask <<= 1; ++n; }
  return n;
#endif
}

inline int popcnt32(uint32_t mask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(mask);
#else
  mask = mask - ((mask >> 1) & 0x55555555u);
  mask = (mask & 0x33333333u) + ((mask >> 2) & 0x33333333u);
  return (int)((((mask + (mask >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
}

inline constexpr std::array<uint64_t, 256> makeCompact8Lut() noexcept {
  std::array<uint64_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint64_t word = 0x8080808080808080ULL;
    int out = 0;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        word = (word & ~(0xFFULL << (out * 8))) | ((uint64_t)b << (out * 8));
        ++out;
      }
    }
    t[(size_t)m] = word;
  }
  return t;
}

inline constexpr std::array<uint8_t, 256> makePopcnt8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += (uint8_t)((m >> b) & 1);
    t[(size_t)m] = c;
  }
  return t;
}

inline constexpr auto COMPACT8_LUT = makeCompact8Lut();
inline constexpr auto POPCNT8_LUT = makePopcnt8Lut();

#if LF_POOL_AVX2 && !defined(__CUDACC__)

// Compact active bytes of `v` selected by `mask` into `dst` via 4x8-byte vpshufb.
// Caller MUST guarantee at least 32 writable bytes at `dst` (INV-3).
__attribute__((target("avx2")))
inline size_t compact32BytesAvx2(__m256i v, uint32_t mask, uint8_t* dst) noexcept {
  const __m128i lo128 = _mm256_castsi256_si128(v);
  const __m128i hi128 = _mm256_extracti128_si256(v, 1);
  const uint8_t m0 = (uint8_t)(mask & 0xFFu);
  const uint8_t m1 = (uint8_t)((mask >> 8) & 0xFFu);
  const uint8_t m2 = (uint8_t)((mask >> 16) & 0xFFu);
  const uint8_t m3 = (uint8_t)((mask >> 24) & 0xFFu);
  uint8_t* p = dst;
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                   _mm_shuffle_epi8(lo128, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&COMPACT8_LUT[m0]))));
  p += POPCNT8_LUT[m0];
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                   _mm_shuffle_epi8(_mm_srli_si128(lo128, 8),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&COMPACT8_LUT[m1]))));
  p += POPCNT8_LUT[m1];
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                   _mm_shuffle_epi8(hi128, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&COMPACT8_LUT[m2]))));
  p += POPCNT8_LUT[m2];
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                   _mm_shuffle_epi8(_mm_srli_si128(hi128, 8),
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&COMPACT8_LUT[m3]))));
  p += POPCNT8_LUT[m3];
  return (size_t)(p - dst);
}

// Load SSOT vpshufb lookup vectors for ASCII 'A'..'Z' directly from a 256-entry LUT.
// Offsets 'A' (65..80) and 'Q' (81..96) are strictly within [0, 256).
__attribute__((target("avx2")))
inline void loadUpperLutAvx2(const int8_t* lut256, __m256i& vLutLo, __m256i& vLutHi) noexcept {
  vLutLo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut256 + 'A')));
  vLutHi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut256 + 'Q')));
}

// Map uppercase 'A'..'Z' via 2x vpshufb and blend '-' to `vGap`.
__attribute__((target("avx2")))
inline __m256i lookupUpperDashAvx2(__m256i v, __m256i vLutLo, __m256i vLutHi,
                                   __m256i isDash, __m256i vGap) noexcept {
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i idx = _mm256_sub_epi8(v, vA);
  const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
  const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
  const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
  return _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);
}

__attribute__((target("avx2")))
inline const char* findFirstLowerAvx2(const char* p, size_t n) noexcept {
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isLo = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const uint32_t mask = (uint32_t)_mm256_movemask_epi8(isLo);
    if (mask != 0u) return p + i + (size_t)ctz32(mask);
  }
  for (; i < n; ++i) {
    if ((unsigned)((unsigned char)p[i] - (unsigned char)'a') < 26u) return p + i;
  }
  return nullptr;
}

// Strip lowercase 'a'..'z' bytes from src[0..n) into dst (capacity >= n).
__attribute__((target("avx2")))
inline size_t stripLowerAvx2(const char* src, size_t n, char* dst) noexcept {
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  size_t i = 0, out = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i isLo = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const uint32_t keepMask = ~(uint32_t)_mm256_movemask_epi8(isLo);
    if (keepMask == 0xFFFFFFFFu) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + out), v);
      out += 32;
    } else if (keepMask != 0u) {
      // Safe: out <= i and i + 32 <= n => out + 32 <= n (INV-3).
      out += compact32BytesAvx2(v, keepMask, reinterpret_cast<uint8_t*>(dst + out));
    }
  }
  for (; i < n; ++i) {
    if ((unsigned)((unsigned char)src[i] - (unsigned char)'a') >= 26u) dst[out++] = src[i];
  }
  return out;
}

// Count bytes NOT in 'a'..'z' (aligned A3M width for BioEmu2).
__attribute__((target("avx2")))
inline size_t countNonLowerAvx2(const char* p, size_t n) noexcept {
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  size_t lower = 0, i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isLo = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    lower += (size_t)popcnt32((uint32_t)_mm256_movemask_epi8(isLo));
  }
  for (; i < n; ++i) {
    lower += ((unsigned)((unsigned char)p[i] - (unsigned char)'a') < 26u) ? 1u : 0u;
  }
  return n - lower;
}

// Count bytes in 'A'..'Z' or '-' (aligned columns for Protenix & RF3).
__attribute__((target("avx2")))
inline size_t countAlignedUpperDashAvx2(const char* p, size_t n) noexcept {
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  size_t cols = 0, i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isAl = _mm256_or_si256(isUp, _mm256_cmpeq_epi8(v, vDash));
    cols += (size_t)popcnt32((uint32_t)_mm256_movemask_epi8(isAl));
  }
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    cols += ((unsigned)(c - (unsigned char)'A') < 26u || c == (unsigned char)'-') ? 1u : 0u;
  }
  return cols;
}

__attribute__((target("avx2")))
inline bool hasUpperAvx2(const char* p, size_t n) noexcept {
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    if (!_mm256_testz_si256(isUp, isUp)) return true;
  }
  for (; i < n; ++i) {
    if ((unsigned)((unsigned char)p[i] - (unsigned char)'A') < 26u) return true;
  }
  return false;
}

// Exact match for !detail::isWsChar (whitespace: ' ', '\t', '\n', '\v', '\f', '\r').
__attribute__((target("avx2")))
inline bool hasNonWsAvx2(const char* p, size_t n) noexcept {
  const __m256i vSpace = _mm256_set1_epi8(' ');
  const __m256i vWsLo = _mm256_set1_epi8(8);   // '\t' - 1
  const __m256i vWsHi = _mm256_set1_epi8(14);  // '\r' + 1
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i isWs = _mm256_or_si256(
        _mm256_cmpeq_epi8(v, vSpace),
        _mm256_and_si256(_mm256_cmpgt_epi8(v, vWsLo), _mm256_cmpgt_epi8(vWsHi, v)));
    if ((uint32_t)_mm256_movemask_epi8(isWs) != 0xFFFFFFFFu) return true;
  }
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if (!(c == ' ' || (c >= '\t' && c <= '\r'))) return true;
  }
  return false;
}

__attribute__((target("avx2")))
inline bool hasNonByteAvx2(const uint8_t* p, size_t n, uint8_t target) noexcept {
  const __m256i vT = _mm256_set1_epi8((char)target);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    if ((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vT)) != 0xFFFFFFFFu) return true;
  }
  for (; i < n; ++i) {
    if (p[i] != target) return true;
  }
  return false;
}

__attribute__((target("avx2")))
inline int countEqualBytesAvx2(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
  int same = 0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    same += popcnt32((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)));
  }
  for (; i < n; ++i) same += (a[i] == b[i]) ? 1 : 0;
  return same;
}

__attribute__((target("avx2")))
inline void fillInt32Avx2(int* dst, size_t n, int val) noexcept {
  const __m256i v = _mm256_set1_epi32(val);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24), v);
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
  for (; i < n; ++i) dst[i] = val;
}

__attribute__((target("avx2")))
inline void widenI8ToI32Avx2(const int8_t* src, int* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0), _mm256_cvtepi8_epi32(lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_cvtepi8_epi32(hi));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24), _mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
  }
  for (; i + 8 <= n; i += 8) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi32(v));
  }
  for (; i < n; ++i) dst[i] = (int)src[i];
}

__attribute__((target("avx2")))
inline void widenU8ToI32Avx2(const uint8_t* src, int* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0), _mm256_cvtepu8_epi32(lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_cvtepu8_epi32(hi));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24), _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
  }
  for (; i + 8 <= n; i += 8) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi32(v));
  }
  for (; i < n; ++i) dst[i] = (int)src[i];
}

// Single-pass L1-hot row accumulation dst[i] += src[i] (uint8_t -> uint32_t, 32 cols/iter).
__attribute__((target("avx2")))
inline void addU8ToU32Avx2(const uint8_t* src, uint32_t* dst, size_t n) noexcept {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0),
                        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 0)),
                                         _mm256_cvtepu8_epi32(lo)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8),
                        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 8)),
                                         _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16),
                        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 16)),
                                         _mm256_cvtepu8_epi32(hi)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24),
                        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 24)),
                                         _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))));
  }
  for (; i + 8 <= n; i += 8) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                                         _mm256_cvtepu8_epi32(v)));
  }
  for (; i < n; ++i) dst[i] += src[i];
}

// Exact modulo-256 truncation dst[i] = (int8_t)src[i] (zero signed saturation on OOB/damaged ints).
__attribute__((target("avx2")))
inline void narrowI32ToI8TruncAvx2(const int* src, int8_t* dst, size_t n) noexcept {
  const __m256i vFF = _mm256_set1_epi32(0xFF);
  const __m256i vPerm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0)), vFF);
    const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8)), vFF);
    const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16)), vFF);
    const __m256i v3 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 24)), vFF);
    const __m256i p01 = _mm256_packus_epi32(v0, v1);
    const __m256i p23 = _mm256_packus_epi32(v2, v3);
    const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), vPerm);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
  }
  for (; i < n; ++i) dst[i] = (int8_t)src[i];
}

// Flush dual uint8_t[32] histogram banks into uint32_t[32] (or int[32]) using 4 AVX2 ops.
template <class DstT>
__attribute__((target("avx2")))
inline void flushProfileDualBank32Avx2(const uint8_t* b0, const uint8_t* b1, DstT* dst) noexcept {
  static_assert(sizeof(DstT) == 4);
  const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0));
  const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 16));
  const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1));
  const __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 16));

  const __m256i s0 = _mm256_add_epi32(_mm256_cvtepu8_epi32(a0), _mm256_cvtepu8_epi32(c0));
  const __m256i s1 = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(a0, 8)),
                                      _mm256_cvtepu8_epi32(_mm_srli_si128(c0, 8)));
  const __m256i s2 = _mm256_add_epi32(_mm256_cvtepu8_epi32(a1), _mm256_cvtepu8_epi32(c1));
  const __m256i s3 = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(a1, 8)),
                                      _mm256_cvtepu8_epi32(_mm_srli_si128(c1, 8)));

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0)), s0));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 8)), s1));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 16)), s2));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 24),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 24)), s3));
}

template <class DstT>
__attribute__((target("avx2")))
inline void flushProfileBank32Avx2(const uint8_t* b0, DstT* dst) noexcept {
  static_assert(sizeof(DstT) == 4);
  const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0));
  const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 16));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 0)),
                                       _mm256_cvtepu8_epi32(a0)));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 8)),
                                       _mm256_cvtepu8_epi32(_mm_srli_si128(a0, 8))));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 16)),
                                       _mm256_cvtepu8_epi32(a1)));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 24),
                      _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 24)),
                                       _mm256_cvtepu8_epi32(_mm_srli_si128(a1, 8))));
}

// 255-row uint16_t -> uint32_t (<=16M rows) -> uint64_t tiled deletion-sum accumulator (contiguous rows).
// Accumulates into dst[0..cw) (adds to existing dst values).
__attribute__((target("avx2")))
inline void accumU8TileContig255Avx2(const uint8_t* base, size_t stride, size_t nRows,
                                     int cw, uint64_t* dst) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  int kk = 0;
  for (; kk + 32 <= cw; kk += 32) {
    size_t ri = 0;
    while (ri < nRows) {
      const size_t outerEnd = std::min(nRows, ri + (size_t)16000000);
      __m256i sum32_0 = vZero, sum32_1 = vZero, sum32_2 = vZero, sum32_3 = vZero;
      while (ri < outerEnd) {
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        __m256i accLo = vZero, accHi = vZero;
        for (; ri < batchEnd; ++ri) {
          const uint8_t* row = base + ri * stride + (size_t)kk;
          const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
          accLo = _mm256_add_epi16(accLo, _mm256_unpacklo_epi8(v, vZero));
          accHi = _mm256_add_epi16(accHi, _mm256_unpackhi_epi8(v, vZero));
        }
        sum32_0 = _mm256_add_epi32(sum32_0, _mm256_unpacklo_epi16(accLo, vZero));
        sum32_1 = _mm256_add_epi32(sum32_1, _mm256_unpackhi_epi16(accLo, vZero));
        sum32_2 = _mm256_add_epi32(sum32_2, _mm256_unpacklo_epi16(accHi, vZero));
        sum32_3 = _mm256_add_epi32(sum32_3, _mm256_unpackhi_epi16(accHi, vZero));
      }
      alignas(32) uint32_t s0[8], s1[8], s2[8], s3[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(s0), sum32_0);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s1), sum32_1);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s2), sum32_2);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s3), sum32_3);
      for (int j = 0; j < 4; ++j) {
        dst[kk + 0 + j]  += (uint64_t)s0[j];
        dst[kk + 4 + j]  += (uint64_t)s1[j];
        dst[kk + 8 + j]  += (uint64_t)s2[j];
        dst[kk + 12 + j] += (uint64_t)s3[j];
        dst[kk + 16 + j] += (uint64_t)s0[4 + j];
        dst[kk + 20 + j] += (uint64_t)s1[4 + j];
        dst[kk + 24 + j] += (uint64_t)s2[4 + j];
        dst[kk + 28 + j] += (uint64_t)s3[4 + j];
      }
    }
  }
  for (; kk < cw; ++kk) {
    uint64_t s = 0;
    for (size_t ri = 0; ri < nRows; ++ri) s += base[ri * stride + (size_t)kk];
    dst[kk] += s;
  }
}

#endif  // LF_POOL_AVX2 && !defined(__CUDACC__)

}  // namespace lf::pool_avx2
