#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#define LAMQ_HD __host__ __device__ __forceinline__
#else
#define LAMQ_HD static inline
#endif

LAMQ_HD uint32_t lamq_f2u(float f) {
#ifdef __HIP_DEVICE_COMPILE__
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}

LAMQ_HD float lamq_u2f(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

LAMQ_HD float lamq_bf16_to_f32(uint16_t h) {
    return lamq_u2f((uint32_t)h << 16);
}

LAMQ_HD uint16_t lamq_f32_to_bf16(float x) {
    uint32_t b = lamq_f2u(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((b >> 16) | 0x0040u);
    uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return (uint16_t)(b >> 16);
}

LAMQ_HD float lamq_f16_to_f32(uint16_t h) {
#ifdef __HIP_DEVICE_COMPILE__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return lamq_u2f(s);
        float v = (float)m * (1.0f / 16777216.0f);  /* m * 2^-24 */
        return s ? -v : v;
    }
    if (e == 31) return lamq_u2f(s | 0x7F800000u | (m << 13));
    return lamq_u2f(s | ((e + 112u) << 23) | (m << 13));
#endif
}

/* Bit-exact IEEE OCP float8_e4m3fn round-to-nearest-even on x clamped to [-448, 448]. */
LAMQ_HD float lamq_fp8_e4m3fn_round(float x) {
    const uint32_t sign = lamq_f2u(x) & 0x80000000u;
    float u = fabsf(x);
    if (u > 448.0f) u = 448.0f;
    float r;
    if (u < (1.0f / 64.0f)) {
        r = rintf(u * 512.0f) * (1.0f / 512.0f);
    } else {
        uint32_t bits = lamq_f2u(u);
        uint32_t lsb = (bits >> 20) & 1u;
        uint32_t rounded = (bits + 0x7FFFFu + lsb) & 0xFFF00000u;
        r = lamq_u2f(rounded);
    }
    return lamq_u2f(lamq_f2u(r) | sign);
}

/* Match runtime_cuda/mistral5/arch.py:clamped_relu2(x, scale=16.0, routed=True/False) */
LAMQ_HD uint16_t lamq_clamped_relu2(float x, float limit, int round_bf16) {
    if (round_bf16) x = lamq_bf16_to_f32(lamq_f32_to_bf16(x));
    float z = tanhf(x / limit) * limit;
    if (round_bf16) z = lamq_bf16_to_f32(lamq_f32_to_bf16(z));
    if (z <= 0.0f) return 0u;
    return lamq_f32_to_bf16(z * z);
}

/* Upward power-of-two scale matching arch.py:fp8_round(x, 32) */
LAMQ_HD float lamq_mx_scale(float amax) {
    float ratio = amax / 448.0f;
    uint32_t ri = lamq_f2u(ratio);
    float s = lamq_u2f((ri + 0x7FFFFFu) & 0x7F800000u);
    return (s == 0.0f) ? 1.0f : s;
}

template <int RATE>
struct LamqRateTraits;

template <> struct LamqRateTraits<1> { /* rtr2: (2,) */
    static constexpr int S = 8, D0 = 6, D1 = 4, D2 = 2;
};
template <> struct LamqRateTraits<2> { /* rtr2p25: (2,2,2,3) */
    static constexpr int S = 9, D0 = 7, D1 = 5, D2 = 3;
};
template <> struct LamqRateTraits<3> { /* rtr2p5: (2,3) */
    static constexpr int S = 10, D0 = 8, D1 = 5, D2 = 3;
};
template <> struct LamqRateTraits<4> { /* rtr2p75: (2,3,3,3) */
    static constexpr int S = 11, D0 = 9, D1 = 6, D2 = 3;
};
template <> struct LamqRateTraits<5> { /* rtr3: (3,) */
    static constexpr int S = 12, D0 = 9, D1 = 6, D2 = 3;
};
