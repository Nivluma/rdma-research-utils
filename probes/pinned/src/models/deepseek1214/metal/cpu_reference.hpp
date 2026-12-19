#pragma once
// ============================================================================
// Independent Deterministic CPU Reference & Fixture Utilities for DeepSeek-1214
//
// Pure C++20 header (no Metal / Objective-C dependencies).
// All low-precision format decoders here are derived directly from IEEE-754,
// OFP8 (E4M3FN), and OCP MX (E2M1, E8M0) bit-field arithmetic — intentionally
// independent of the lookup tables in matrix_kernels.metal.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ink::deepseek1214::cpu_ref {

// ----------------------------------------------------------------------------
// 1. Independent Bit-Formula Scalar Decoders & Encoders
// ----------------------------------------------------------------------------

// OCP MX FP4 E2M1 (1 sign bit [3], 2 exponent bits [2:1] bias=1, 1 mantissa bit [0]):
//   exp == 0: (-1)^s * (mant * 0.5) * 2^0   -> ±0.0, ±0.5
//   exp >= 1: (-1)^s * (1.0 + mant * 0.5) * 2^(exp - 1) -> ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0
inline float decode_e2m1(uint8_t nibble) noexcept {
    const uint8_t code = nibble & 0x0Fu;
    const int sign = (code >> 3u) & 1;
    const int exp = (code >> 1u) & 3;
    const int mant = code & 1;
    float mag = 0.0f;
    if (exp == 0) {
        mag = static_cast<float>(mant) * 0.5f;
    } else {
        mag = (1.0f + static_cast<float>(mant) * 0.5f) * std::ldexp(1.0f, exp - 1);
    }
    return sign ? -mag : mag;
}

// OFP8 E4M3FN (1 sign bit [7], 4 exponent bits [6:3] bias=7, 3 mantissa bits [2:0], no Inf):
//   exp == 15 && mant == 7 (0x7F, 0xFF) -> quiet NaN
//   exp == 0                            -> (-1)^s * (mant / 8.0) * 2^-6
//   1 <= exp <= 15 (excl. 0x7F/0xFF)    -> (-1)^s * (1.0 + mant / 8.0) * 2^(exp - 7)
inline float decode_e4m3fn(uint8_t byte) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(byte) >> 7u) & 1u;
    const int exp = static_cast<int>((byte >> 3u) & 0x0Fu);
    const int mant = static_cast<int>(byte & 0x07u);
    if (exp == 15 && mant == 7) {
        const uint32_t qnan_bits = (sign << 31u) | 0x7FC00000u;
        float nan_val = 0.0f;
        std::memcpy(&nan_val, &qnan_bits, sizeof(float));
        return nan_val;
    }
    float mag = 0.0f;
    if (exp == 0) {
        mag = (static_cast<float>(mant) * 0.125f) * std::ldexp(1.0f, -6);
    } else {
        mag = (1.0f + static_cast<float>(mant) * 0.125f) * std::ldexp(1.0f, exp - 7);
    }
    return sign ? -mag : mag;
}

// OCP MX UE8M0 / float8_e8m0fnu (unsigned 8-bit exponent, bias=127, no sign, no mantissa):
//   byte in [0, 254] -> 2^(int(byte) - 127)  (note: byte==0 -> 2^-127, FP32 subnormal)
//   byte == 255      -> quiet NaN
inline float decode_e8m0(uint8_t byte) noexcept {
    if (byte == 0xFFu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0f, static_cast<int>(byte) - 127);
}

inline double decode_e8m0_f64(uint8_t byte) noexcept {
    if (byte == 0xFFu) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::ldexp(1.0, static_cast<int>(byte) - 127);
}

inline float decode_bf16(uint16_t bits) noexcept {
    const uint32_t u32 = static_cast<uint32_t>(bits) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &u32, sizeof(float));
    return out;
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 encoder (preserves NaNs).
inline uint16_t encode_bf16_rne(float v) noexcept {
    uint32_t u32 = 0;
    std::memcpy(&u32, &v, sizeof(uint32_t));
    if (((u32 & 0x7F800000u) == 0x7F800000u) && ((u32 & 0x007FFFFFu) != 0u)) {
        return static_cast<uint16_t>((u32 >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u32 >> 16u) & 1u;
    u32 += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u32 >> 16u);
}

// Pack two 4-bit E2M1 nibbles into 1 byte: even column k in low nibble, odd column k+1 in high nibble.
inline uint8_t pack_mxfp4_pair_low_first(uint8_t nib_even, uint8_t nib_odd) noexcept {
    return static_cast<uint8_t>((nib_even & 0x0Fu) | ((nib_odd & 0x0Fu) << 4u));
}

// ----------------------------------------------------------------------------
// 2. Deterministic Cross-Platform PRNG (SplitMix64)
//    Identical bit sequence across Linux x86_64/ARM64 and macOS Apple Silicon.
// ----------------------------------------------------------------------------

struct DeterministicRng {
    uint64_t state;

    explicit constexpr DeterministicRng(uint64_t seed = 0xD51214CA2B0E5EEDULL) noexcept
        : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    constexpr uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32u);
    }

    // Uniform float in [-scale, +scale] with exact 24-bit dyadic mantissa.
    float next_f32(float scale = 1.0f) noexcept {
        const int32_t signed_i = static_cast<int32_t>(next_u32() >> 8u) - (1 << 23);
        return (static_cast<float>(signed_i) / static_cast<float>(1 << 23)) * scale;
    }

    // Simulated activation-QDQ FP32 input: quantized to FP8 E4M3FN + UE8M0 per-32 and dequantized to FP32.
    void fill_qdq_fp32_activations(float* dst, uint32_t M, uint32_t K, float scale = 2.0f) noexcept {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
                const uint32_t blk_end = (k0 + 32u < K) ? (k0 + 32u) : K;
                const uint8_t e8 = static_cast<uint8_t>(122u + (next_u32() % 9u)); // 2^-5 .. 2^+3
                const float s = decode_e8m0(e8);
                for (uint32_t k = k0; k < blk_end; ++k) {
                    // Pick a finite E4M3FN code (avoid 0x7F and 0xFF NaN codes)
                    uint8_t code = static_cast<uint8_t>(next_u32() & 0xFFu);
                    if ((code & 0x7Fu) == 0x7Fu) code ^= 0x01u;
                    dst[static_cast<size_t>(m) * K + k] = (decode_e4m3fn(code) * s) * (scale * 0.01f);
                }
            }
        }
    }
};

// ----------------------------------------------------------------------------
// 3. Independent CPU Reference Matrix Multiplications (Row-Major)
//    Y[m, n] = beta * Y[m, n] + alpha * sum_{k=0}^{K-1} X[m, k] * dequant(W[n, k])
//    Note: When beta == 0.0f, Y is overwritten without reading prior Y[m, n].
// ----------------------------------------------------------------------------

inline void matmul_mxfp4_ref(
    const float* X,
    const uint8_t* W_packed,
    const uint8_t* W_e8m0,
    float* Y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha = 1.0f,
    float beta = 0.0f,
    double* Y_f64_out = nullptr) noexcept
{
    const size_t w_stride = static_cast<size_t>(K >> 1u);
    const size_t sc_cols = static_cast<size_t>((K + 31u) >> 5u);

    for (uint32_t m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t* w_row = W_packed + static_cast<size_t>(n) * w_stride;
            const uint8_t* s_row = W_e8m0 + static_cast<size_t>(n) * sc_cols;

            float sum_f32 = 0.0f;
            double sum_f64 = 0.0;

            for (uint32_t k = 0; k < K; ++k) {
                const uint8_t packed = w_row[k >> 1u];
                const uint8_t nib = ((k & 1u) == 0u) ? (packed & 0x0Fu) : ((packed >> 4u) & 0x0Fu);
                const uint8_t e = s_row[k >> 5u];

                const float w_raw = decode_e2m1(nib);
                float w_deq_f32 = 0.0f;
                if (e == 0xFFu) {
                    w_deq_f32 = std::numeric_limits<float>::quiet_NaN();
                } else if (e == 0u) {
                    w_deq_f32 = (w_raw * 0.5f) * std::ldexp(1.0f, -126);
                } else {
                    w_deq_f32 = w_raw * decode_e8m0(e);
                }
                const double w_deq_f64 = static_cast<double>(w_raw) * decode_e8m0_f64(e);

                const float xv = x_row[k];
                sum_f32 = std::fma(xv, w_deq_f32, sum_f32);
                sum_f64 += static_cast<double>(xv) * w_deq_f64;
            }

            const size_t out_idx = static_cast<size_t>(m) * N + n;
            const float prev_y = (beta != 0.0f) ? Y_f32[out_idx] : 0.0f;
            float out_f32 = sum_f32 * alpha;
            double out_f64 = sum_f64 * static_cast<double>(alpha);
            if (beta != 0.0f) {
                out_f32 = std::fma(beta, prev_y, out_f32);
                out_f64 += static_cast<double>(beta) * static_cast<double>(prev_y);
            }
            Y_f32[out_idx] = out_f32;
            if (Y_f64_out) {
                Y_f64_out[out_idx] = out_f64;
            }
        }
    }
}

inline void matmul_fp8_e4m3_ref(
    const float* X,
    const uint8_t* W_fp8,
    const uint8_t* W_e8m0_32x32,
    float* Y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha = 1.0f,
    float beta = 0.0f,
    double* Y_f64_out = nullptr) noexcept
{
    const size_t sc_cols = static_cast<size_t>((K + 31u) >> 5u);

    for (uint32_t m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const uint8_t* w_row = W_fp8 + static_cast<size_t>(n) * K;
            const uint8_t* s_row = W_e8m0_32x32 + static_cast<size_t>(n >> 5u) * sc_cols;

            float sum_f32 = 0.0f;
            double sum_f64 = 0.0;

            for (uint32_t k = 0; k < K; ++k) {
                const float w_raw = decode_e4m3fn(w_row[k]);
                const uint8_t e = s_row[k >> 5u];

                float w_deq_f32 = 0.0f;
                if (e == 0xFFu) {
                    w_deq_f32 = std::numeric_limits<float>::quiet_NaN();
                } else if (e == 0u) {
                    w_deq_f32 = (w_raw * 0.5f) * std::ldexp(1.0f, -126);
                } else {
                    w_deq_f32 = w_raw * decode_e8m0(e);
                }
                const double w_deq_f64 = static_cast<double>(w_raw) * decode_e8m0_f64(e);

                const float xv = x_row[k];
                sum_f32 = std::fma(xv, w_deq_f32, sum_f32);
                sum_f64 += static_cast<double>(xv) * w_deq_f64;
            }

            const size_t out_idx = static_cast<size_t>(m) * N + n;
            const float prev_y = (beta != 0.0f) ? Y_f32[out_idx] : 0.0f;
            float out_f32 = sum_f32 * alpha;
            double out_f64 = sum_f64 * static_cast<double>(alpha);
            if (beta != 0.0f) {
                out_f32 = std::fma(beta, prev_y, out_f32);
                out_f64 += static_cast<double>(beta) * static_cast<double>(prev_y);
            }
            Y_f32[out_idx] = out_f32;
            if (Y_f64_out) {
                Y_f64_out[out_idx] = out_f64;
            }
        }
    }
}

inline void matmul_bf16_ref(
    const float* X,
    const uint16_t* W_bf16,
    float* Y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha = 1.0f,
    float beta = 0.0f,
    double* Y_f64_out = nullptr) noexcept
{
    for (uint32_t m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * K;

            float sum_f32 = 0.0f;
            double sum_f64 = 0.0;

            for (uint32_t k = 0; k < K; ++k) {
                const float w_f32 = decode_bf16(w_row[k]);
                const float xv = x_row[k];
                sum_f32 = std::fma(xv, w_f32, sum_f32);
                sum_f64 += static_cast<double>(xv) * static_cast<double>(w_f32);
            }

            const size_t out_idx = static_cast<size_t>(m) * N + n;
            const float prev_y = (beta != 0.0f) ? Y_f32[out_idx] : 0.0f;
            float out_f32 = sum_f32 * alpha;
            double out_f64 = sum_f64 * static_cast<double>(alpha);
            if (beta != 0.0f) {
                out_f32 = std::fma(beta, prev_y, out_f32);
                out_f64 += static_cast<double>(beta) * static_cast<double>(prev_y);
            }
            Y_f32[out_idx] = out_f32;
            if (Y_f64_out) {
                Y_f64_out[out_idx] = out_f64;
            }
        }
    }
}

} // namespace ink::deepseek1214::cpu_ref
