/* plugin/lamq/lamq.hip -- High-throughput RDNA4 (gfx1201) HIP kernels for LookAtMyQuant Row Trellis MoE. */
#include "lamq.h"
#include "lamq_math.h"
#include "../../core/format/lamq_rht_consts.h"
#include "../../libr4d/r4d_common.h"
#include "../../libr4d/r4d_emit.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

__device__ __forceinline__ float lamq_wave_max(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

__device__ __forceinline__ float lamq_wave_sum(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        v += __shfl_xor(v, d, 32);
    return v;
}

__device__ __forceinline__ float lamq_mx_round_wave32(float v) {
    const float amax = lamq_wave_max(fabsf(v));
    const float s = lamq_mx_scale(amax);
    const float q = lamq_fp8_e4m3fn_round(v * (1.0f / s)) * s;
    return lamq_bf16_to_f32(lamq_f32_to_bf16(q));
}

/* K = 768 = 64 x 12: 384 threads (12 waves of 32), 1 block per row. */
template <bool MX_ACT>
__global__ __launch_bounds__(384) void lamq_rht_rotate_768_kernel(
    const uint16_t* __restrict__ x, float* __restrict__ y,
    uint32_t x_ld, uint32_t y_ld) {
    __shared__ float sh[64 * 13];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* xr = x + (size_t)row * x_ld;

#pragma unroll
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t b = wave + pass * 12u;
        const uint32_t k = b * 32u + lane;
        float v = lamq_bf16_to_f32(xr[k]);
        if (MX_ACT) v = lamq_mx_round_wave32(v);
        const uint32_t bit = (kLamqSigns768[k >> 5] >> (k & 31u)) & 1u;
        v = bit ? -v : v;
        const uint32_t h = k / 12u;
        const uint32_t p = k - h * 12u;
        sh[h * 13u + p] = v;
    }
    __syncthreads();

    {
        const uint32_t p = wave;
        float v0 = sh[lane * 13u + p];
        float v1 = sh[(lane + 32u) * 13u + p];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float o0 = __shfl_xor(v0, d, 32);
            float o1 = __shfl_xor(v1, d, 32);
            v0 = (lane & (uint32_t)d) ? (o0 - v0) : (v0 + o0);
            v1 = (lane & (uint32_t)d) ? (o1 - v1) : (v1 + o1);
        }
        constexpr float inv_sqrt768 = 0.03608439182435161f;
        sh[lane * 13u + p] = (v0 + v1) * inv_sqrt768;
        sh[(lane + 32u) * 13u + p] = (v0 - v1) * inv_sqrt768;
    }
    __syncthreads();

    float* yr = y + (size_t)row * y_ld;
#pragma unroll
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t t = tid + pass * 384u;
        const uint32_t h = t / 12u;
        const uint32_t po = t - h * 12u;
        const float* row_sh = sh + h * 13u;
        float acc = 0.0f;
#pragma unroll
        for (int pi = 0; pi < 12; ++pi)
            acc += row_sh[pi] * (float)kLamqPaley12[po][pi];
        yr[t] = acc;
    }
}

/* K = 4096: pure 12-stage FWHT, 256 threads (8 waves), 1 block per row. */
template <bool MX_ACT>
__global__ __launch_bounds__(256) void lamq_rht_rotate_4096_kernel(
    const uint16_t* __restrict__ x, float* __restrict__ y,
    uint32_t x_ld, uint32_t y_ld) {
    __shared__ float sh[128 * 33];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* xr = x + (size_t)row * x_ld;

    for (uint32_t b = wave; b < 128u; b += 8u) {
        const uint32_t k = b * 32u + lane;
        float v = lamq_bf16_to_f32(xr[k]);
        if (MX_ACT) v = lamq_mx_round_wave32(v);
        const uint32_t bit = (kLamqSigns4096[k >> 5] >> (k & 31u)) & 1u;
        v = bit ? -v : v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float o = __shfl_xor(v, d, 32);
            v = (lane & (uint32_t)d) ? (o - v) : (v + o);
        }
        sh[b * 33u + lane] = v;
    }
    __syncthreads();

    for (uint32_t c = wave; c < 32u; c += 8u) {
        float v0 = sh[(lane +  0u) * 33u + c];
        float v1 = sh[(lane + 32u) * 33u + c];
        float v2 = sh[(lane + 64u) * 33u + c];
        float v3 = sh[(lane + 96u) * 33u + c];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float o0 = __shfl_xor(v0, d, 32);
            float o1 = __shfl_xor(v1, d, 32);
            float o2 = __shfl_xor(v2, d, 32);
            float o3 = __shfl_xor(v3, d, 32);
            if (lane & (uint32_t)d) {
                v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
            } else {
                v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
            }
        }
        const float t0 = v0 + v1, t1 = v0 - v1;
        const float t2 = v2 + v3, t3 = v2 - v3;
        constexpr float inv64 = 1.0f / 64.0f;
        sh[(lane +  0u) * 33u + c] = (t0 + t2) * inv64;
        sh[(lane + 32u) * 33u + c] = (t1 + t3) * inv64;
        sh[(lane + 64u) * 33u + c] = (t0 - t2) * inv64;
        sh[(lane + 96u) * 33u + c] = (t1 - t3) * inv64;
    }
    __syncthreads();

    float* yr = y + (size_t)row * y_ld;
    for (uint32_t b = wave; b < 128u; b += 8u) {
        yr[b * 32u + lane] = sh[b * 33u + lane];
    }
}

/* ================================================================== moe_gemm_lamq (v2 tuned) */

struct LamqMoeMeta {
    const float*    a;
    const void*     w;
    const uint16_t* codebook;
    const int32_t*  sorted;
    const int32_t*  eoff;
    uint16_t*       y;
    int64_t         w_step;
    uint32_t        Arows, slots, N, K, n_expert, top_k;
    uint32_t        a_ld, y_ld, row_words;
    uint32_t        sorted_a, round_bf16;
    float           limit;
};

__device__ __forceinline__ const uint8_t* lamq_wptr(const void* base, int64_t step, uint32_t e) {
    return step ? ((const uint8_t*)base + (int64_t)e * step)
                : ((const uint8_t* const*)base)[e];
}

/* 256 threads (8 waves of 32), RPW output rows per wave (RPW=4 for w1 => 32 rows/block,
 * RPW=2 for w2 => 16 rows/block).
 * - Pre-converts 4096-entry f16 codebook into float s_lut[4096] (16 KB LDS) once per block.
 * - Wave-cooperative coalesced load of 13..14 uint32 code words + __shfl broadcast (zero LDS!).
 * - Reuses float4 activation loads across all RPW output rows in registers! */
template <int RATE, bool ACT_RELU2, bool DECODE_GRID, int RPW>
__global__ __launch_bounds__(256) void moe_gemm_lamq_kernel(LamqMoeMeta m) {
    using T = LamqRateTraits<RATE>;
    __shared__ __half s_lut[4096];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n0 = (blockIdx.x * 8u + wave) * (uint32_t)RPW;

    uint32_t e = 0, start = 0, end = 0;
    if (DECODE_GRID) {
        const uint32_t s0 = blockIdx.y;
        const uint32_t used = (uint32_t)m.eoff[m.n_expert];
        if (s0 >= used) {
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (n0 + (uint32_t)r < m.N) m.y[(size_t)s0 * m.y_ld + n0 + (uint32_t)r] = 0u;
            }
            return;
        }
        uint32_t lo = 0, hi = m.n_expert;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if ((uint32_t)m.eoff[mid] <= s0) lo = mid;
            else hi = mid;
        }
        e = lo;
        start = (uint32_t)m.eoff[e];
        if (s0 != start) return;
        end = (uint32_t)m.eoff[e + 1u];
        if (end > m.slots) end = m.slots;
        if (start >= end) return;
    } else {
        if (blockIdx.y == m.n_expert) {
            const uint32_t used = (uint32_t)m.eoff[m.n_expert];
            if (lane == 0) {
                for (uint32_t s = used; s < m.slots; ++s) {
#pragma unroll
                    for (int r = 0; r < RPW; ++r)
                        if (n0 + (uint32_t)r < m.N) m.y[(size_t)s * m.y_ld + n0 + (uint32_t)r] = 0u;
                }
            }
            return;
        }
        e = blockIdx.y;
        start = (uint32_t)m.eoff[e];
        end = (uint32_t)m.eoff[e + 1u];
        if (end > m.slots) end = m.slots;
        if (start >= end) return;
    }

    /* Cooperative 8 KB uint4 load into LDS (2 uint4 = 16 halves / thread) */
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(m.codebook);
        uint4* dst4 = reinterpret_cast<uint4*>(s_lut);
        dst4[tid]        = src4[tid];
        dst4[tid + 256u] = src4[tid + 256u];
    }
    __syncthreads();

    if (n0 >= m.N) return;

    const uint8_t* ptr = lamq_wptr(m.w, m.w_step, e);
    const uint32_t* codes_base = reinterpret_cast<const uint32_t*>(ptr);
    const __half* scales = reinterpret_cast<const __half*>(
        ptr + (size_t)m.N * m.row_words * 4u);
    const uint32_t periods = m.K >> 2;
    const uint32_t total_bits = periods * (uint32_t)T::S;
    const uint32_t rw = m.row_words;

    float sc[RPW];
    const uint32_t* rc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint32_t nr = n0 + (uint32_t)r;
        sc[r] = (nr < m.N) ? __half2float(scales[nr]) : 0.0f;
        rc[r] = (nr < m.N) ? (codes_base + (size_t)nr * rw) : codes_base;
    }

    for (uint32_t rs = start; rs < end; rs += 4u) {
        const uint32_t rcnt = (end - rs) < 4u ? (end - rs) : 4u;
        const float4* a_ptr[4];
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            if (t < rcnt) {
                const int32_t sid = m.sorted[rs + t];
                const int32_t ar = (sid < 0) ? -1 : (m.sorted_a ? (int32_t)(rs + t) : (sid / (int32_t)m.top_k));
                a_ptr[t] = (ar >= 0 && (uint32_t)ar < m.Arows)
                    ? reinterpret_cast<const float4*>(m.a + (size_t)ar * m.a_ld)
                    : nullptr;
            } else {
                a_ptr[t] = nullptr;
            }
        }

        if (rcnt == 1u) {
            float acc[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) acc[r] = 0.0f;
            const float4* ap = a_ptr[0];
            if (ap) {
                for (uint32_t p_base = 0; p_base < periods; p_base += 32u) {
                    const uint32_t p = p_base + lane;
                    const float4 a4 = ap[p];
                    const uint32_t base_bit = total_bits - (uint32_t)T::S * p - (uint32_t)T::S;
                    const uint32_t word = base_bit >> 5;
                    const uint32_t shift = base_bit & 31u;
                    const bool has_hi = (word + 1u) < rw;
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const uint32_t lo = rc[r][word];
                        const uint32_t hi = has_hi ? rc[r][word + 1u] : 0u;
                        const uint64_t win = (((uint64_t)hi << 32) | (uint64_t)lo) >> shift;
                        const float w3 = __half2float(s_lut[(uint32_t)(win) & 4095u]);
                        const float w2 = __half2float(s_lut[(uint32_t)(win >> T::D2) & 4095u]);
                        const float w1 = __half2float(s_lut[(uint32_t)(win >> T::D1) & 4095u]);
                        const float w0 = __half2float(s_lut[(uint32_t)(win >> T::D0) & 4095u]);
                        acc[r] = fmaf(w0, a4.x, fmaf(w1, a4.y, fmaf(w2, a4.z, fmaf(w3, a4.w, acc[r]))));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                float s_acc = lamq_wave_sum(acc[r]);
                if (lane == 0u && n0 + (uint32_t)r < m.N) {
                    const float v = s_acc * sc[r];
                    m.y[(size_t)rs * m.y_ld + n0 + (uint32_t)r] = ACT_RELU2
                        ? lamq_clamped_relu2(v, m.limit, (int)m.round_bf16)
                        : lamq_f32_to_bf16(v);
                }
            }
        } else {
            float acc[RPW][4];
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;

            for (uint32_t p_base = 0; p_base < periods; p_base += 32u) {
                const uint32_t p = p_base + lane;
                float4 a4[4];
#pragma unroll
                for (uint32_t t = 0; t < 4u; ++t)
                    a4[t] = (t < rcnt && a_ptr[t]) ? a_ptr[t][p] : float4{ 0.f, 0.f, 0.f, 0.f };
                const uint32_t base_bit = total_bits - (uint32_t)T::S * p - (uint32_t)T::S;
                const uint32_t word = base_bit >> 5;
                const uint32_t shift = base_bit & 31u;
                const bool has_hi = (word + 1u) < rw;
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lo = rc[r][word];
                    const uint32_t hi = has_hi ? rc[r][word + 1u] : 0u;
                    const uint64_t win = (((uint64_t)hi << 32) | (uint64_t)lo) >> shift;
                    const float w3 = __half2float(s_lut[(uint32_t)(win) & 4095u]);
                    const float w2 = __half2float(s_lut[(uint32_t)(win >> T::D2) & 4095u]);
                    const float w1 = __half2float(s_lut[(uint32_t)(win >> T::D1) & 4095u]);
                    const float w0 = __half2float(s_lut[(uint32_t)(win >> T::D0) & 4095u]);
#pragma unroll
                    for (uint32_t t = 0; t < 4u; ++t) {
                        if (t < rcnt)
                            acc[r][t] = fmaf(w0, a4[t].x, fmaf(w1, a4[t].y,
                                        fmaf(w2, a4[t].z, fmaf(w3, a4[t].w, acc[r][t]))));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
#pragma unroll
                for (uint32_t t = 0; t < 4u; ++t) {
                    if (t < rcnt) {
                        float s_acc = lamq_wave_sum(acc[r][t]);
                        if (lane == 0u && n0 + (uint32_t)r < m.N) {
                            const float v = s_acc * sc[r];
                            m.y[(size_t)(rs + t) * m.y_ld + n0 + (uint32_t)r] = ACT_RELU2
                                ? lamq_clamped_relu2(v, m.limit, (int)m.round_bf16)
                                : lamq_f32_to_bf16(v);
                        }
                    }
                }
            }
        }
    }
}

template <int RATE>
int dispatch_moe_rate(const LamqMoeMeta& m, bool act_relu2, bool decode_grid, RadStream stream) {
    const uint32_t gy = decode_grid ? m.slots : (m.n_expert + 1u);
    if (false && m.N >= 2048u && (m.N & 31u) == 0u) {
        const uint32_t gx = m.N / 32u;
        if (act_relu2) {
            if (decode_grid)
                return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, true, true, 4>), dim3(gx, gy), dim3(256), 0, m);
            return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, true, false, 4>), dim3(gx, gy), dim3(256), 0, m);
        } else {
            if (decode_grid)
                return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, false, true, 4>), dim3(gx, gy), dim3(256), 0, m);
            return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, false, false, 4>), dim3(gx, gy), dim3(256), 0, m);
        }
    }
    const uint32_t gx = (m.N + 15u) / 16u;
    if (act_relu2) {
        if (decode_grid)
            return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, true, true, 2>), dim3(gx, gy), dim3(256), 0, m);
        return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, true, false, 2>), dim3(gx, gy), dim3(256), 0, m);
    } else {
        if (decode_grid)
            return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, false, true, 2>), dim3(gx, gy), dim3(256), 0, m);
        return R4D_EMIT(stream, (moe_gemm_lamq_kernel<RATE, false, false, 2>), dim3(gx, gy), dim3(256), 0, m);
    }
}

}  /* namespace */

extern "C" int rad_lamq_rotate_launch(const RadArgs* a, RadStream stream) {
    RadLamqRotateCall c{};
    const int rc = rad_lamq_rotate_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.K == 768) {
        if (c.mx_act)
            return R4D_EMIT(stream, (lamq_rht_rotate_768_kernel<true>),
                            dim3((uint32_t)c.M), dim3(384), 0,
                            c.x, c.y, (uint32_t)c.x_ld, (uint32_t)c.y_ld);
        return R4D_EMIT(stream, (lamq_rht_rotate_768_kernel<false>),
                        dim3((uint32_t)c.M), dim3(384), 0,
                        c.x, c.y, (uint32_t)c.x_ld, (uint32_t)c.y_ld);
    }
    if (c.mx_act)
        return R4D_EMIT(stream, (lamq_rht_rotate_4096_kernel<true>),
                        dim3((uint32_t)c.M), dim3(256), 0,
                        c.x, c.y, (uint32_t)c.x_ld, (uint32_t)c.y_ld);
    return R4D_EMIT(stream, (lamq_rht_rotate_4096_kernel<false>),
                    dim3((uint32_t)c.M), dim3(256), 0,
                    c.x, c.y, (uint32_t)c.x_ld, (uint32_t)c.y_ld);
}

extern "C" int rad_lamq_moe_launch(const RadArgs* a, RadStream stream) {
    RadLamqMoeCall c{};
    const int rc = rad_lamq_moe_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (((uintptr_t)c.a & 15u) || (c.a_ld & 3)) return RAD_E_STRIDE;
    LamqMoeMeta m{};
    m.a = c.a;
    m.w = c.w;
    m.codebook = c.codebook;
    m.sorted = c.sorted;
    m.eoff = c.eoff;
    m.y = c.y;
    m.w_step = c.w_step;
    m.Arows = (uint32_t)c.Arows;
    m.slots = (uint32_t)c.slots;
    m.N = (uint32_t)c.N;
    m.K = (uint32_t)c.K;
    m.n_expert = (uint32_t)c.n_expert;
    m.top_k = (uint32_t)c.top_k;
    m.a_ld = (uint32_t)c.a_ld;
    m.y_ld = (uint32_t)c.y_ld;
    m.row_words = (uint32_t)c.row_words;
    m.sorted_a = (uint32_t)c.sorted_a;
    m.round_bf16 = (uint32_t)c.round_bf16;
    m.limit = c.limit;
    const bool decode_grid = c.slots <= 128 && c.slots <= c.n_expert;
    switch (c.rate) {
    case LAMQ_RTR2:    return dispatch_moe_rate<1>(m, c.act_relu2 != 0, decode_grid, stream);
    case LAMQ_RTR2P25: return dispatch_moe_rate<2>(m, c.act_relu2 != 0, decode_grid, stream);
    case LAMQ_RTR2P5:  return dispatch_moe_rate<3>(m, c.act_relu2 != 0, decode_grid, stream);
    case LAMQ_RTR2P75: return dispatch_moe_rate<4>(m, c.act_relu2 != 0, decode_grid, stream);
    case LAMQ_RTR3:    return dispatch_moe_rate<5>(m, c.act_relu2 != 0, decode_grid, stream);
    default: return RAD_E_INVAL;
    }
}
