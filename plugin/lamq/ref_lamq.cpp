#include "lamq.h"
#include "lamq_math.h"
#include "../../core/format/lamq_rht_consts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

static inline float sign_bit(const uint32_t* bits, int64_t k) {
    return ((bits[k >> 5] >> (k & 31)) & 1u) ? -1.0f : 1.0f;
}

static void fwht_inplace(float* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

static void mx_round_row(float* row, int64_t K) {
    for (int64_t b = 0; b < K; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(row[b + j]));
        const float s = lamq_mx_scale(amax);
        const float inv = 1.0f / s;
        for (int j = 0; j < 32; ++j) {
            float q = lamq_fp8_e4m3fn_round(row[b + j] * inv) * s;
            row[b + j] = lamq_bf16_to_f32(lamq_f32_to_bf16(q));
        }
    }
}

template <int RATE>
static void moe_ref_impl(const RadLamqMoeCall& c) {
    using T = LamqRateTraits<RATE>;
    const int64_t total_bits = (c.K / 4) * T::S;
    const int64_t periods = c.K / 4;
    std::vector<float> lut(4096);
    for (int i = 0; i < 4096; ++i) lut[i] = lamq_f16_to_f32(c.codebook[i]);

    for (int64_t s = 0; s < c.slots; ++s) {
        uint16_t* yr = c.y + s * c.y_ld;
        if (s >= c.eoff[c.n_expert] || c.sorted[s] < 0) {
            std::memset(yr, 0, (size_t)c.N * sizeof(uint16_t));
            continue;
        }
        int64_t lo = 0, hi = c.n_expert;
        while (lo + 1 < hi) {
            int64_t mid = (lo + hi) >> 1;
            if (c.eoff[mid] <= s) lo = mid;
            else hi = mid;
        }
        const int64_t e = lo;
        const int64_t ar = c.sorted_a ? s : (c.sorted[s] / c.top_k);
        if (ar < 0 || ar >= c.Arows) {
            std::memset(yr, 0, (size_t)c.N * sizeof(uint16_t));
            continue;
        }
        const float* a_row = c.a + ar * c.a_ld;
        const uint8_t* ptr = c.w_step
            ? (const uint8_t*)c.w + e * c.w_step
            : ((const uint8_t* const*)c.w)[e];
        const uint32_t* codes = (const uint32_t*)ptr;
        const uint16_t* scales = (const uint16_t*)(ptr + c.N * c.row_words * 4);
        for (int64_t n = 0; n < c.N; ++n) {
            const uint32_t* rc = codes + n * c.row_words;
            float acc = 0.0f;
            for (int64_t p = 0; p < periods; ++p) {
                const int64_t base_bit = total_bits - T::S * p - T::S;
                const int64_t word = base_bit >> 5;
                const int shift = (int)(base_bit & 31);
                const uint32_t w0 = rc[word];
                const uint32_t w1 = (word + 1 < c.row_words) ? rc[word + 1] : 0u;
                const uint64_t win = (((uint64_t)w1 << 32) | (uint64_t)w0) >> shift;
                const float v3 = lut[(uint32_t)(win) & 4095u];
                const float v2 = lut[(uint32_t)(win >> T::D2) & 4095u];
                const float v1 = lut[(uint32_t)(win >> T::D1) & 4095u];
                const float v0 = lut[(uint32_t)(win >> T::D0) & 4095u];
                const int64_t col = p * 4;
                acc += v0 * a_row[col + 0] + v1 * a_row[col + 1]
                     + v2 * a_row[col + 2] + v3 * a_row[col + 3];
            }
            const float val = acc * lamq_f16_to_f32(scales[n]);
            yr[n] = c.act_relu2
                ? lamq_clamped_relu2(val, c.limit, c.round_bf16)
                : lamq_f32_to_bf16(val);
        }
    }
}

}  /* namespace */

int rad_ref_lamq_rotate(const RadArgs* a, RadStream) {
    RadLamqRotateCall c{};
    const int rc = rad_lamq_rotate_args(a, &c);
    if (rc != RAD_OK) return rc;
    std::vector<float> buf((size_t)c.K);
    std::vector<float> tmp((size_t)c.K);
    const float inv_s = 1.0f / std::sqrt((float)c.K);
    for (int64_t m = 0; m < c.M; ++m) {
        const uint16_t* xr = c.x + m * c.x_ld;
        float* yr = c.y + m * c.y_ld;
        for (int64_t k = 0; k < c.K; ++k) buf[k] = lamq_bf16_to_f32(xr[k]);
        if (c.mx_act) mx_round_row(buf.data(), c.K);
        if (c.K == 768) {
            for (int64_t k = 0; k < 768; ++k) buf[k] *= sign_bit(kLamqSigns768, k);
            /* Reshape (64, 12): FWHT along axis 0 (64), scale by 1/sqrt(768), then @ Paley12^T */
            float col[64];
            for (int p = 0; p < 12; ++p) {
                for (int h = 0; h < 64; ++h) col[h] = buf[h * 12 + p];
                fwht_inplace(col, 64);
                for (int h = 0; h < 64; ++h) tmp[h * 12 + p] = col[h] * inv_s;
            }
            for (int h = 0; h < 64; ++h) {
                for (int po = 0; po < 12; ++po) {
                    float acc = 0.0f;
                    for (int pi = 0; pi < 12; ++pi)
                        acc += tmp[h * 12 + pi] * (float)kLamqPaley12[po][pi];
                    yr[h * 12 + po] = acc;
                }
            }
        } else {
            for (int64_t k = 0; k < 4096; ++k) buf[k] *= sign_bit(kLamqSigns4096, k);
            fwht_inplace(buf.data(), 4096);
            for (int64_t k = 0; k < 4096; ++k) yr[k] = buf[k] * inv_s;
        }
    }
    return RAD_OK;
}

int rad_ref_lamq_moe(const RadArgs* a, RadStream) {
    RadLamqMoeCall c{};
    const int rc = rad_lamq_moe_args(a, &c);
    if (rc != RAD_OK) return rc;
    switch (c.rate) {
    case LAMQ_RTR2:    moe_ref_impl<1>(c); return RAD_OK;
    case LAMQ_RTR2P25: moe_ref_impl<2>(c); return RAD_OK;
    case LAMQ_RTR2P5:  moe_ref_impl<3>(c); return RAD_OK;
    case LAMQ_RTR2P75: moe_ref_impl<4>(c); return RAD_OK;
    case LAMQ_RTR3:    moe_ref_impl<5>(c); return RAD_OK;
    default: return RAD_E_INVAL;
    }
}
