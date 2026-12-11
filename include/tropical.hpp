#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <nmmintrin.h>
#include <smmintrin.h>

namespace tropical {

inline int16_t maxplus_dot_reference(const int8_t* a, const int8_t* b, int k) {
    if (k <= 0) throw std::invalid_argument("K must be positive");
    int16_t best = std::numeric_limits<int16_t>::min();
    for (int x = 0; x < k; ++x) {
        const int16_t candidate =
            static_cast<int16_t>(a[x]) + static_cast<int16_t>(b[x]);
        best = std::max(best, candidate);
    }
    return best;
}

// Requires SSE4.1. Loads are deliberately unaligned-safe.
inline int16_t maxplus_dot_sse41(const int8_t* a, const int8_t* b, int k) {
    if (k <= 0) throw std::invalid_argument("K must be positive");

    const __m128i zero = _mm_setzero_si128();
    __m128i vmax = _mm_set1_epi16(std::numeric_limits<int16_t>::min());
    int x = 0;

    for (; x + 8 <= k; x += 8) {
        const __m128i a8 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(a + x));
        const __m128i b8 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(b + x));

        const __m128i sign_a = _mm_cmpgt_epi8(zero, a8);
        const __m128i sign_b = _mm_cmpgt_epi8(zero, b8);
        const __m128i a16 = _mm_unpacklo_epi8(a8, sign_a);
        const __m128i b16 = _mm_unpacklo_epi8(b8, sign_b);

        const __m128i sum = _mm_add_epi16(a16, b16);
        vmax = _mm_max_epi16(vmax, sum);
    }

    alignas(16) int16_t lanes[8];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), vmax);

    int16_t best = *std::max_element(lanes, lanes + 8);
    for (; x < k; ++x) {
        const int16_t candidate =
            static_cast<int16_t>(a[x]) + static_cast<int16_t>(b[x]);
        best = std::max(best, candidate);
    }
    return best;
}

inline void matmul_reference(const int8_t* A, const int8_t* B, int16_t* C,
                             int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int16_t best = std::numeric_limits<int16_t>::min();
            for (int k = 0; k < K; ++k) {
                const int16_t v = static_cast<int16_t>(A[i*K+k]) +
                                  static_cast<int16_t>(B[k*N+j]);
                best = std::max(best, v);
            }
            C[i*N+j] = best;
        }
    }
}

inline void matmul_sse41(const int8_t* A, const int8_t* B, int16_t* C,
                         int M, int K, int N) {
    // Gather one B column into a contiguous temporary vector. This keeps
    // the reduction SIMD-friendly; a blocked implementation can remove this
    // gather cost in a later optimization.
    std::vector<int8_t> column(static_cast<size_t>(K));
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) column[k] = B[k*N+j];
        for (int i = 0; i < M; ++i)
            C[i*N+j] = maxplus_dot_sse41(A + i*K, column.data(), K);
    }
}

inline uint32_t sparse_offset(uint64_t mask, uint32_t bit_index) {
    if (bit_index > 64) return UINT32_MAX;
    const uint64_t prior = bit_index == 0 ? 0 :
        (bit_index == 64 ? mask : mask & ((uint64_t(1) << bit_index) - 1));
    return static_cast<uint32_t>(_mm_popcnt_u64(prior));
}

} // namespace tropical
