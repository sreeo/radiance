#include "lamq.h"

#include <cmath>
#include <cstring>

namespace {

#define PI(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define PF(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define PS(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }

const RadParamSpec kRotParams[] = {
    PI("M"), PI("K"), PI("mx_act"), PS("dtype"),
};
const RadOperandSpec kRotOperands[] = {
    { "x", RAD_OPD_IN,  0 },
    { "y", RAD_OPD_OUT, 0 },
};

const RadParamSpec kMoeParams[] = {
    PI("M"), PI("N"), PI("K"), PI("n_expert"), PI("top_k"),
    PS("rate"), PS("a_order"), PS("act"), PF("limit"), PI("round"),
};
const RadOperandSpec kMoeOperands[] = {
    { "a",        RAD_OPD_IN,     0 },
    { "w",        RAD_OPD_WTAB,   0 },
    { "codebook", RAD_OPD_WEIGHT, 0 },
    { "sorted",   RAD_OPD_IN,     0 },
    { "eoff",     RAD_OPD_IN,     0 },
    { "y",        RAD_OPD_OUT,    0 },
};
#undef PI
#undef PF
#undef PS

const RadOpSchema kSchemas[RAD_LAMQ_N_OPS] = {
    { "lamq_rht_rotate", kRotParams, 4, kRotOperands, 2,
      "Optional per-32 upward-pow2 E4M3FN rounding + exact seed=0 Sylvester x Paley RHT rotation "
      "(K=768 or K=4096): bf16 [M, K] -> f32 [M, K]." },
    { "moe_gemm_lamq", kMoeParams, 10, kMoeOperands, 6,
      "Grouped MoE GEMV/GEMM over LookAtMyQuant Row Trellis experts (rtr2..rtr3) stored as "
      "RAD_WTAB of packed [codes|f16_scales] blobs, with per-layer f16 [4096] LUT and optional "
      "fused tanh-clamped ReLU^2 epilogue." },
};

const RadConstraint kRotC[] = {
    RAD_CGE("M", 1),
    RAD_CIN("dtype", "bf16"),
};

const RadConstraint kMoeC[] = {
    RAD_CGE("M", 1),
    RAD_CDIV("N", 8),
    RAD_CDIV("K", 128),
    RAD_CGE("n_expert", 1),
    RAD_CGE("top_k", 1),
    RAD_CIN("rate", "rtr2,rtr2p25,rtr2p5,rtr2p75,rtr3"),
    RAD_CIN("a_order", "token,sorted"),
    RAD_CIN("act", "none,relu2_clamped"),
};

bool mat2d(const RadTensor* t, uint32_t dt, int64_t rows, int64_t cols) {
    return t && t->dtype == dt && t->rank == 2 && t->shape[0] == rows && t->shape[1] == cols &&
           t->stride[1] == 1 && t->stride[0] >= cols;
}

}  /* namespace */

int rad_lamq_schema_count() { return RAD_LAMQ_N_OPS; }
const RadOpSchema* rad_lamq_schema_at(int i) {
    return i >= 0 && i < RAD_LAMQ_N_OPS ? &kSchemas[i] : nullptr;
}

RadKernelInfo rad_lamq_row(int i, RadLaunchFn launch) {
    RadKernelInfo r{};
    if (i == 0) {
        r.name = "lamq_rht_rotate_r4d";
        r.op = "lamq_rht_rotate";
        r.family = "quant";
        r.computes = "LookAtMyQuant fused per-32 E4M3FN rounding + seed=0 Sylvester x Paley RHT";
        r.shape = "K=768 or K=4096";
        r.dtypes = "bf16 in, f32 out";
        r.domain = RAD_DOMAIN_DEVICE;
        r.priority = 100;
        r.constraints = kRotC;
        r.n_constraints = (int)(sizeof kRotC / sizeof kRotC[0]);
        r.launch = launch;
        return r;
    }
    if (i == 1) {
        r.name = "lamq_moe_gemm_r4d";
        r.op = "moe_gemm_lamq";
        r.family = "moe";
        r.computes = "LookAtMyQuant grouped MoE GEMV/GEMM over rtr2..rtr3 Row Trellis blobs with "
                     "8 KB LDS codebook and optional fused clamped relu^2";
        r.shape = "N multiple of 8, K multiple of 128";
        r.dtypes = "f32 rotated in, u8 blob wtab, f16 codebook, bf16 out";
        r.domain = RAD_DOMAIN_DEVICE;
        r.priority = 100;
        r.constraints = kMoeC;
        r.n_constraints = (int)(sizeof kMoeC / sizeof kMoeC[0]);
        r.launch = launch;
        return r;
    }
    return r;
}

int rad_lamq_rotate_args(const RadArgs* a, RadLamqRotateCall* out) {
    if (!a || !out || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int mx_act = (int)rad_args_geti_or(a, "mx_act", 1);
    if (K != 768 && K != 4096) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return RAD_E_DTYPE;
    if (x->rank != 2 || y->rank != 2) return RAD_E_SHAPE;
    const int64_t M = x->shape[0];
    if (M < 1 || M > INT32_MAX || !mat2d(x, RAD_BF16, M, K) || !mat2d(y, RAD_F32, M, K))
        return RAD_E_SHAPE;
    RadLamqRotateCall c{};
    c.x = (const uint16_t*)x->data;
    c.y = (float*)y->data;
    c.M = M;
    c.K = K;
    c.x_ld = x->stride[0];
    c.y_ld = y->stride[0];
    c.mx_act = mx_act != 0 ? 1 : 0;
    *out = c;
    return RAD_OK;
}

int rad_lamq_moe_args(const RadArgs* a, RadLamqMoeCall* out) {
    if (!a || !out || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* ta     = rad_arg_in(a, 0);
    const RadTensor* tw     = rad_arg_in(a, 1);
    const RadTensor* tcb    = rad_arg_in(a, 2);
    const RadTensor* tsort  = rad_arg_in(a, 3);
    const RadTensor* teoff  = rad_arg_in(a, 4);
    const RadTensor* ty     = rad_arg_in(a, 5);
    if (!ta || !tw || !tcb || !tsort || !teoff || !ty) return RAD_E_INVAL;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t n_expert = rad_args_geti_or(a, "n_expert", 0);
    const int64_t top_k = rad_args_geti_or(a, "top_k", 0);
    const int rate = rad_lamq_parse_rate(rad_args_gets_or(a, "rate", ""));
    const char* a_order = rad_args_gets_or(a, "a_order", "token");
    const char* act = rad_args_gets_or(a, "act", "none");
    const double limit = rad_args_getf_or(a, "limit", 0.0);
    const int round_bf16 = (int)rad_args_geti_or(a, "round", 1);

    if (rate == LAMQ_RATE_INVALID || N <= 0 || (N & 7) || K <= 0 || (K & 127) ||
        n_expert <= 0 || top_k <= 0)
        return RAD_E_SHAPE;
    const int sorted_a = !std::strcmp(a_order, "sorted") ? 1
                       : !std::strcmp(a_order, "token")  ? 0 : -1;
    const int act_relu2 = !std::strcmp(act, "relu2_clamped") ? 1
                        : !std::strcmp(act, "none")          ? 0 : -1;
    if (sorted_a < 0 || act_relu2 < 0) return RAD_E_INVAL;
    if (act_relu2 && (!std::isfinite(limit) || limit <= 0.0)) return RAD_E_INVAL;

    if (ta->dtype != RAD_F32 || tw->dtype != RAD_U8 || tcb->dtype != RAD_F16 ||
        tsort->dtype != RAD_I32 || teoff->dtype != RAD_I32 || ty->dtype != RAD_BF16)
        return RAD_E_DTYPE;

    const int64_t rw = rad_lamq_row_words(rate, K);
    const int64_t blob = rad_lamq_blob_bytes(rate, N, K);
    if (tw->rank != 2 || tw->shape[0] != n_expert || tw->shape[1] != blob || tw->stride[1] != 1)
        return RAD_E_SHAPE;
    if (tcb->rank != 1 || tcb->shape[0] != 4096 || tcb->stride[0] != 1)
        return RAD_E_SHAPE;
    if (tsort->rank != 1 || teoff->rank != 1 || teoff->shape[0] != n_expert + 1)
        return RAD_E_SHAPE;
    const int64_t slots = tsort->shape[0];
    if (slots < 1 || ta->rank != 2 || ta->shape[1] != K || ta->stride[1] != 1 ||
        ta->stride[0] < K || !mat2d(ty, RAD_BF16, slots, N))
        return RAD_E_SHAPE;

    RadLamqMoeCall c{};
    c.a = (const float*)ta->data;
    c.w = tw->data;
    c.codebook = (const uint16_t*)tcb->data;
    c.sorted = (const int32_t*)tsort->data;
    c.eoff = (const int32_t*)teoff->data;
    c.y = (uint16_t*)ty->data;
    c.Arows = ta->shape[0];
    c.slots = slots;
    c.N = N;
    c.K = K;
    c.n_expert = n_expert;
    c.top_k = top_k;
    c.a_ld = ta->stride[0];
    c.y_ld = ty->stride[0];
    c.w_step = tw->stride[0];
    c.blob_bytes = blob;
    c.row_words = rw;
    c.rate = rate;
    c.sorted_a = sorted_a;
    c.act_relu2 = act_relu2;
    c.round_bf16 = round_bf16 != 0 ? 1 : 0;
    c.limit = (float)limit;
    *out = c;
    return RAD_OK;
}
