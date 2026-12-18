/* plugin/lamq/lamq.h -- LookAtMyQuant Row Trellis MoE kernels for RDNA4 (gfx1201).
 *
 * Two ops:
 * - lamq_rht_rotate: optional per-32 upward-pow2 E4M3FN activation rounding + exact seed=0
 *   Sylvester x Paley RHT rotation for K=768 (64 x 12) and K=4096 (pure 12-stage FWHT).
 * - moe_gemm_lamq: grouped MoE GEMV/GEMM reading RAD_WTAB of packed [codes | f16_scales] blobs
 *   (rtr2, rtr2p25, rtr2p5, rtr2p75, rtr3) with per-layer 8 KB f16 LUT staged in LDS and optional
 *   fused tanh-clamped ReLU^2 epilogue.
 */
#pragma once
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

enum { RAD_LAMQ_N_OPS = 2, RAD_LAMQ_N_DEV = 2, RAD_LAMQ_N_REF = 2 };

enum RadLamqRate {
    LAMQ_RATE_INVALID = 0,
    LAMQ_RTR2    = 1,   /* k_seq = (2,)           S=8  bits / 4 cols */
    LAMQ_RTR2P25 = 2,   /* k_seq = (2, 2, 2, 3)   S=9  bits / 4 cols */
    LAMQ_RTR2P5  = 3,   /* k_seq = (2, 3)         S=10 bits / 4 cols */
    LAMQ_RTR2P75 = 4,   /* k_seq = (2, 3, 3, 3)   S=11 bits / 4 cols */
    LAMQ_RTR3    = 5,   /* k_seq = (3,)           S=12 bits / 4 cols */
};

static inline int rad_lamq_parse_rate(const char* s) {
    if (!s) return LAMQ_RATE_INVALID;
    if (!std::strcmp(s, "rtr2"))    return LAMQ_RTR2;
    if (!std::strcmp(s, "rtr2p25")) return LAMQ_RTR2P25;
    if (!std::strcmp(s, "rtr2p5"))  return LAMQ_RTR2P5;
    if (!std::strcmp(s, "rtr2p75")) return LAMQ_RTR2P75;
    if (!std::strcmp(s, "rtr3"))    return LAMQ_RTR3;
    return LAMQ_RATE_INVALID;
}

static inline int rad_lamq_bits_per_4(int rate) {
    switch (rate) {
    case LAMQ_RTR2:    return 8;
    case LAMQ_RTR2P25: return 9;
    case LAMQ_RTR2P5:  return 10;
    case LAMQ_RTR2P75: return 11;
    case LAMQ_RTR3:    return 12;
    default:           return 0;
    }
}

static inline int64_t rad_lamq_row_words(int rate, int64_t K) {
    const int s = rad_lamq_bits_per_4(rate);
    if (s <= 0 || K <= 0 || (K & 3)) return 0;
    const int64_t total_bits = (K / 4) * s;
    return (total_bits + 31) / 32;
}

static inline int64_t rad_lamq_blob_bytes(int rate, int64_t N, int64_t K) {
    const int64_t rw = rad_lamq_row_words(rate, K);
    if (rw <= 0 || N <= 0) return 0;
    return N * rw * 4 + N * 2;
}

struct RadLamqRotateCall {
    const uint16_t* x;    /* [M, K] bf16 */
    float*          y;    /* [M, K] f32 */
    int64_t         M, K;
    int64_t         x_ld, y_ld;
    int             mx_act;
};

struct RadLamqMoeCall {
    const float*    a;         /* [Arows, K] f32 */
    const void*     w;         /* RAD_WTAB: ptr array (w_step==0) or contiguous bytes */
    const uint16_t* codebook;  /* [4096] f16 */
    const int32_t*  sorted;    /* [slots] i32 */
    const int32_t*  eoff;      /* [n_expert + 1] i32 */
    uint16_t*       y;         /* [slots, N] bf16 */
    int64_t         Arows, slots, N, K, n_expert, top_k;
    int64_t         a_ld, y_ld, w_step, blob_bytes, row_words;
    int             rate;
    int             sorted_a;  /* 0: token order (sorted[s]/top_k), 1: sorted order (s) */
    int             act_relu2; /* 0: none, 1: relu2_clamped */
    int             round_bf16;
    float           limit;
};

int rad_lamq_schema_count();
const RadOpSchema* rad_lamq_schema_at(int i);
RadKernelInfo rad_lamq_row(int i, RadLaunchFn launch);

int rad_lamq_rotate_args(const RadArgs* a, RadLamqRotateCall* out);
int rad_lamq_moe_args(const RadArgs* a, RadLamqMoeCall* out);

int rad_ref_lamq_rotate(const RadArgs* a, RadStream s);
int rad_ref_lamq_moe(const RadArgs* a, RadStream s);
#ifdef RAD_LAMQ_WITH_DEVICE
extern "C" int rad_lamq_rotate_launch(const RadArgs* a, RadStream s);
extern "C" int rad_lamq_moe_launch(const RadArgs* a, RadStream s);
#endif
