/* rad_block_latent_moe.h -- NemoChonk-Nano's feed-forward sublayers: the latent shortcut MoE (`E`)
 * and the dense clamped-relu^2 FFN (`-`). The arch plugin (mistrallarge5.cpp) owns the wide residual
 * around them: it writes the two normed inputs and consumes the update(s).
 *
 * Ground truth is nemochonk-ref's verified spec, moe.md (cited as §n below), which reads Mistral's
 * vLLM fork (`ML5/` = vllm/models/mistral/mistral_large5/nvidia/).
 *
 *   NemoChonkMoe (`E`, §4)
 *     shortcut.x -> gemm_nt_f32 (gate, BF16 -> F32) -> router_sigmoid_topk          -> ids, ew
 *                   (router_biases F32 for selection only, unbiased sigmoid weights renormalised,
 *                    x routed_scale 3.16; MoeQ's sigmoid router over Config::router_k, §4.2)
 *     shortcut   -> routed_expert_down_proj (hidden -> latent 768, BF16 linear, §6.3) -> lat.x
 *                -> quant_act_fp8 32/ue8m0 (MXFP8 activation, §4.3, §6.2)
 *                -> MoeQ: scatter, MXFP4 w1 (moe_gemm_q mxfp4a8, a_group 32), relu2_clamped
 *                   (c = 16, bf16-rounded clamp: the routed reference, §3), quant 32/ue8m0, MXFP4
 *                   w2, gather (weight after GEMM2, f32 sum, one bf16 rounding) into lat.x;
 *                   at world > 1 the all-reduce of that latent partial (MoeQ's own collective)
 *                -> rmsnorm (routed_expert_norm, eps 1e-5, over the latent)          -> ln
 *                -> routed_expert_up_proj (latent -> hidden, BF16 linear)            -> out
 *     in         -> shared_experts.w1 -> relu2_clamped (c = 16, f32, one rounding, §3/§4.4)
 *                -> shared_experts.w2                                                -> sout
 *     out += sout   (Config::combine; §4.5)
 *
 *   NemoChonkDense (`-`, §5)
 *     in -> ffn.ffn.w1 [12288, 3072] -> relu2_clamped (c = 16, f32) -> ffn.ffn.w2 -> out
 *
 * ============================== WHY THE REDUCTION SITS IN THE LATENT ==============================
 *
 * Nemotron-H's LatentMoe (arch/nemotronh) applies fc2 per rank to its partial latent sum and
 * all-reduces once over the hidden width. That is wrong here: routed_expert_norm is an RMSNorm
 * between the routed sum and the up projection, and a norm of a partial is not the partial of a
 * norm. The reference all-reduces the latent before the norm (ML5/moe.py:421-429), and so does this
 * block: the experts are expert-parallel (whole experts [expert_base, expert_base + n_expert) a
 * rank, the replicated router picking from all 512), MoeQ's gather writes the rank's partial latent
 * sum and its all-reduce (Config::no_reduce 0) sums it over the 768-wide row -- a quarter of the
 * hidden width. Everything after it (norm, up projection) and the whole trunk side (router,
 * down projection, shared expert, dense FFN) is replicated, so the block's output is whole on every
 * rank and the wide residual needs no collective. ERNIE-5.5's latent MoE (arch/ernie55) does the
 * same; this differs from it in the router (one sigmoid gate over a separate input), the ungated
 * clamped experts and a BF16 trunk.
 *
 * ============================== TWO INPUTS ==============================
 *
 * The router and the down projection read `shortcut`, the block-input streams read before the mixer
 * and normed by shortcut_moe_pre_norm; the shared expert reads `in`, the post-mixer FFN read normed
 * by ffn_norm (§4.1; ML5/moe.py:431-453 `router_input`/`down_proj_input` vs `ffn_input`). Both are
 * the caller's.
 *
 * ============================== PRECISION ==============================
 *
 * The routed experts stay byte-exact MXFP4 (E2M1 codes, an E8M0 per 32 of K, low nibble = even
 * element, §6.1) against per-32 E4M3 activations under E8M0 scales: the serving numerics of
 * ML5's SM100 kernel (§4.3), not training's (UNRESOLVED 5). Their activation pairs are declared at
 * an expert geometry with `w_bf16` off, whatever the trunk: a BF16 trunk still needs codes here.
 * The trunk linears are whatever the container holds (LinearQ): BF16 as stored for the native
 * recipe, where the reference serves an MXFP8 re-quantisation of them (§6.2, UNRESOLVED 2).
 *
 * Rounding choices (all rounding-level, recorded so a parity hunt knows where to look):
 *   - routing weight applied after GEMM2, as ML5 serves it; NS's training reference applies it
 *     before GEMM2 with a bf16 round (§4.3, UNRESOLVED 3);
 *   - router renormalisation adds 1e-20 to the sum (router_sigmoid_topk's); ML5 adds none (§7);
 *     a sum of ten sigmoids is never small enough for that to move a bit;
 *   - rmsnorm rounds once after the gain (the fused form); the native norm rounds before it
 *     (§3, UNRESOLVED 7);
 *   - the combine rounds routed + shared to bf16 (`add`, the torch fallback); the fused CUDA write
 *     keeps it f32 into the streams (§4.5). Config::combine 0 hands both to the caller instead.
 *
 * ============================== NAMES ==============================
 *
 *   checkpoint (`pre` = "layers.L", L the mixer's sublayer index, §2)
 *     pre.gate.weight [512, 3072] BF16           pre.router_biases [512] F32
 *     pre.routed_expert_down_proj.weight         pre.routed_expert_norm.weight
 *     pre.routed_expert_up_proj.weight           pre.experts.E.{w1,w2}.weight (+ .weight_scale)
 *     pre.shared_experts.{w1,w2}.weight          dense: pre.ffn.ffn.{w1,w2}.weight
 *   declared (`l` = the caller's layer number)
 *     blk.l.glm_router.{weight,correction}       blk.l.ffn_latent_in / ffn_latent_out
 *     blk.l.ffn_latent_norm.weight               blk.l.ffn_{gate_up,down}_exps.E (MoeQ's)
 *     blk.l.ffn_up_shexp / ffn_down_shexp        dense: blk.l.ffn_up / ffn_down
 *
 * What this header does not do: the wide-residual reads/writes, the MTP layer's use of it, and the
 * loader's import of `.weight_scale` (radiance_map.md §6 gap 4) -- the arch unit's and the
 * converter's. */
#ifndef RAD_BLOCK_NEMOCHONK_LATENT_MOE_H
#define RAD_BLOCK_NEMOCHONK_LATENT_MOE_H

#include <arch/rad_linear.h>
#include <arch/rad_block_moe_q.h>
#include <cstring>
#include <string>
#include <unordered_map>

#include <cmath>
#include <cstdio>

namespace rad {
namespace arch {

/* The released geometry (params.json, §1). The arch unit fills it from metadata; check() refuses a
 * geometry these blocks were not written for. */
struct NemoChonkFfnShape {
    int64_t embd = 3072;          /* dim */
    int64_t dense_ff = 12288;     /* hidden_dim, the `-` FFN's width */
    int64_t experts = 512;        /* moe.num_experts */
    int64_t top_k = 10;           /* moe.num_experts_per_tok */
    int64_t expert_ff = 4096;     /* moe.expert_hidden_dim */
    int64_t latent = 768;         /* moe.expert_latent_dim */
    int64_t shared_ff = 4096;     /* expert_hidden_dim * num_shared_experts (ML5/moe.py:374-381) */
    double  route_scale = 3.16;   /* moe.routed_scale, applied once by the router (§4.2) */
    double  clamp = 16.0;         /* squared_relu_tanh_clamp_scale (§3) */
    double  eps = 1e-5;           /* norm_eps, routed_expert_norm's (§3) */

    int check() const {
        const bool ok = embd > 0 && dense_ff > 0 && experts >= 1 && experts <= 512 && top_k >= 1 &&
                        top_k <= experts && expert_ff > 0 && latent > 0 && shared_ff >= 0 &&
                        std::isfinite(route_scale) && route_scale > 0 && std::isfinite(clamp) &&
                        clamp > 0 && std::isfinite(eps) && eps > 0 &&
                        /* MXFP4 rows are K/2 bytes under an E8M0 a 32 of K, and the grouped GEMM
                         * takes K in 128s (moe_gemm_mxfp4a8): both expert K's. */
                        latent % 128 == 0 && expert_ff % 128 == 0 && embd % RAD_MX_GROUP == 0;
        if (!ok)
            fprintf(stderr, "radiance: mistrallarge5: feed-forward geometry (dim %lld, latent %lld, "
                            "expert ff %lld, %lld experts top-%lld, clamp %g) is not one these "
                            "blocks serve\n",
                    (long long)embd, (long long)latent, (long long)expert_ff, (long long)experts,
                    (long long)top_k, clamp);
        return ok ? RAD_OK : RAD_E_UNSUPPORTED;
    }
};

/* The routed experts' side of a geometry: their activation pairs and MoeQ are declared with codes
 * even on a BF16 trunk (see PRECISION). */
inline Geom mistrallarge5_expert_geom(const Geom& g, int64_t width) {
    Geom ge = g;
    ge.w_bf16 = false;
    ge.n_embd = width;
    return ge;
}

/* One ungated clamped-relu^2 MLP: up [ff, embd] -> relu2_clamped (f32, one rounding: the
 * dense/shared-expert kernel, ML5/mlp.py:17-35, §3) -> down [embd, ff]. The shared expert and the
 * dense FFN; replicated on every rank. */
struct NemoChonkRelu2Mlp {
    LinearQ   up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   hup = 0, out = 0;
    int64_t   n_ff = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* up_base,
                const char* down_base, const char* src_up, const char* src_down, int64_t width,
                double clamp, const ActQ& input, rad_buf up_out, const ActQ& inter,
                rad_buf output) {
        in = input;
        ff = inter;
        hup = up_out;
        out = output;
        n_ff = width;
        if (!in.x || !hup || !ff.x || !out || n_ff <= 0 || !(clamp > 0)) return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        RAD_ARCH_TRY(up.declare(b, nm, g, up_base, n_ff, g.n_embd, RAD_SHARD_NONE, grp,
                                { src_up }, in, hup));
        /* Probe the down projection first: a plain (bf16) one reads the product itself, so the
         * activation writes no codes nobody reads. */
        if (!down.mapped) RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src_down }));
        act.silu_only = down.reads_x;
        act.relu2_round = false;
        RAD_ARCH_TRY(act.declare(b, g, hup, ff, n_ff, "relu2", 0, true, false, clamp));
        return down.declare(b, nm, g, down_base, g.n_embd, n_ff, RAD_SHARD_NONE, grp,
                            { src_down }, ff, out);
    }
    void step(RadCtx* c, int64_t T) const {
        up.step(c, in, hup, T);
        act.step(c, hup, T);
        down.step(c, ff, out, T);
    }
};

/* ================================================================== `-`: the dense FFN */
struct NemoChonkDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, embd]      ffn_norm's output, set by the caller */
        rad_buf out = 0;   /* [max_tok, embd]      bf16, the update; set by the caller */
        rad_buf up = 0;    /* [max_tok, dense_ff]  bf16, w1's output */
        ActQ    ff{};      /* [max_tok, dense_ff]  the clamped relu^2 (+ codes for a quantised w2) */
    };
    Geom              g{};
    Wire              w{};
    NemoChonkRelu2Mlp mlp{};

    /* The scratch, once for every dense layer; `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        w->up = decl_b(b, nm.f("mistrallarge5_dense.up"), RAD_BF16, { g.max_tok, s.dense_ff });
        w->ff.x = decl_b(b, nm.f("mistrallarge5_dense.ff"), RAD_BF16, { g.max_tok, s.dense_ff });
        if (!w->up || !w->ff.x) return RAD_E_INVAL;
        /* An int8 trunk (Geom::i8_group) reads the down projection's codes; a bf16 trunk keeps the
         * FP8 pair the activation has always carried. */
        const bool i8 = g.i8_group != 0;
        return w->ff.declare_qs(b, nm, g, "mistrallarge5_dense.ff", s.dense_ff, 0, i8, !i8,
                                i8 ? g.i8_group : RAD_SCALE_GROUP);
    }

    /* `pre`: the checkpoint's "layers.L" for the `-` sublayer itself (dense tensors are filed under
     * the `-` index, §2). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& s,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        if (g.n_embd != s.embd || !w.in.x || !w.out || !w.up || !w.ff.x) {
            fprintf(stderr, "radiance: layer %d: the dense FFN reads Wire::in and writes Wire::out "
                            "at width %lld; its scratch is NemoChonkDense::declare_wire's\n",
                    l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        return mlp.declare(b, nm, g, l, nm.f("blk.%d.ffn_up", l), nm.f("blk.%d.ffn_down", l),
                           nm.ckpt("%s.ffn.ffn.w1.weight", pre),
                           nm.ckpt("%s.ffn.ffn.w2.weight", pre), s.dense_ff, s.clamp, w.in, w.up,
                           w.ff, w.out);
    }
    /* in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const { mlp.step(c, batch->n_tok); }
};

/* ================================================================== `E`: the latent MoE */
struct NemoChonkMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's. 0: all. */
        int64_t n_expert = 0, expert_base = 0;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. */
        int64_t rows = 0;
        /* Add the shared expert into `out` (bf16). Off: `out` is the routed update and `sout` the
         * shared one, for a wide-residual write that sums them in f32 (§4.5). */
        bool    combine = true;
        /* Round the routed experts' clamp to bf16 before squaring (the reference, §3); off squares
         * in f32 like the shared expert. A parity knob. */
        bool    routed_round = true;
        /* Option B: IQR-V4 / rotated int8 / rotated 4-bit routed experts (mirrors ErnieMoe). */
        bool    expert_iqr   = false;
        /* Option A: LookAtMyQuant Row Trellis (rtr2..rtr3) routed experts via plugin/lamq. */
        bool    expert_lamq  = false;
        bool    lamq_mx_act  = true;
        const std::unordered_map<int, std::string>* lamq_rates = nullptr;
        /* Cached probe result for the probed layer so declare() skips re-mapping its first expert. */
        int64_t probed_layer = -1, probed_expert = 0, probed_count = 0;
        bool    probed_iqr = false, probed_i8 = false, probed_w4 = false,
                probed_nl = false, probed_g64 = false, probed_known = false;
    };
    struct Wire {
        ActQ    shortcut{};    /* [max_tok, embd]   shortcut_moe_pre_norm's output; caller's */
        ActQ    in{};          /* [max_tok, embd]   ffn_norm's output; caller's */
        rad_buf out = 0;       /* [max_tok, embd]   the routed update (+ shared); caller's */
        rad_buf sout = 0;      /* [max_tok, embd]   the shared expert's output */
        rad_buf sup = 0;       /* [max_tok, shared_ff] */
        ActQ    sff{};         /* [max_tok, shared_ff] */
        /* routed_expert_down_proj's output with its MXFP8 pair (32/ue8m0); then MoeQ's gather,
         * the routed latent sum, all-reduced in place at world > 1. */
        ActQ    lat{};         /* [max_tok, latent] */
        ActQ    ln{};          /* [max_tok, latent] routed_expert_norm's output */
        /* The routed arm's planes (logits, ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32,
         * edn); its `h` and `route` are set at declare. */
        MoeQ::Wire moe{};
        /* Option A (plugin/lamq): rotated FP32 activation scratch for w1 (K=768) and w2 (K=4096). */
        rad_buf lat_rot = 0;
        rad_buf eff_rot = 0;
    };

    Geom              g{};
    NemoChonkFfnShape s{};
    Config            cfg{};
    Wire              w{};
    int               layer = 0;
    rad_weight        w_lnorm = 0;
    LinearQ           fc1{}, fc2{};
    QuantAct          lat_q{};
    NormQuantPair     ln_nq{};
    NemoChonkRelu2Mlp shared{};
    MoeQ              moe{};
    /* Option A (plugin/lamq) routed arm: GlmRouter + scatter + rotate + moe_gemm_lamq + gather. */
    GlmRouter         lamq_router{};
    rad_weight        w_lamq_cb = 0;
    std::vector<rad_weight> w_lamq_gu, w_lamq_dn;
    rad_op            op_lamq_scatter = 0, op_lamq_rot1 = 0, op_lamq_gu = 0,
                      op_lamq_rot2 = 0, op_lamq_dn = 0, op_lamq_gather = 0;
    rad_op            op_add = 0;

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }
    static int64_t local_experts(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_expert > 0 ? c.n_expert : s.experts;
    }

    static int check_config(const NemoChonkFfnShape& s, const Config& c) {
        const int64_t ne = local_experts(s, c);
        if (ne < 1 || c.expert_base < 0 || c.expert_base + ne > s.experts || c.rows < 0) {
            fprintf(stderr, "radiance: mistrallarge5: a rank takes whole experts inside the model's "
                            "%lld; asked for [%lld, %lld)\n",
                    (long long)s.experts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* This rank's even share of whole experts at `world` ranks, or an error naming why not. */
    static int expert_window(const NemoChonkFfnShape& s, int world, int rank, Config* c) {
        if (!c || world < 1 || rank < 0 || rank >= world) return RAD_E_INVAL;
        if (s.experts % world) {
            fprintf(stderr, "radiance: mistrallarge5: %lld experts do not split evenly over %d ranks\n",
                    (long long)s.experts, world);
            return RAD_E_UNSUPPORTED;
        }
        c->n_expert = s.experts / world;
        c->expert_base = (int64_t)rank * c->n_expert;
        return RAD_OK;
    }

    static void fill_moe_src(Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                             const Config& c, const char* pre, MoeQ::Src* ms) {
        *ms = MoeQ::Src{};
        ms->router = nm.ckpt("%s.gate.weight", pre);
        ms->router_bias = nm.ckpt("%s.router_biases", pre);
        ms->experts = nm.ckpt("%s.experts", pre);
        /* Ungated: w1 is the only up shard and w2 the down projection (ML5/moe.py:366, §2). */
        ms->expert_up = "w1";
        ms->expert_down = "w2";
        MoeQ::Config& mc = ms->cfg;
        mc.n_expert = local_experts(s, c);
        mc.n_expert_all = s.experts;
        mc.expert_base = c.expert_base;
        mc.top_k = s.top_k;
        mc.n_ff_exp = s.expert_ff;
        /* NORMALIZED_SIGMOID: sigmoid scores, the F32 bias added to the scores for selection only
         * (router_bias_space "score"), the kept unbiased scores renormalised then x routed_scale
         * (§4.2). */
        mc.sigmoid_router = 1;
        mc.norm_topk = 1;
        mc.route_scale = s.route_scale;
        mc.router_k = s.embd;
        mc.ungated = 1;
        mc.relu2_limit = s.clamp;
        mc.relu2_round = c.routed_round ? 1 : 0;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = 0;   /* the latent all-reduce before the norm (see the header) */
        mc.rows = pass_rows(g, c);
        mc.probed_expert = c.expert_base;
    }

    static int64_t lamq_blob_bytes_for(const std::string& rate, int64_t N, int64_t K) {
        int s_bits = 0;
        if (rate == "rtr2")         s_bits = 8;
        else if (rate == "rtr2p25") s_bits = 9;
        else if (rate == "rtr2p5")  s_bits = 10;
        else if (rate == "rtr2p75") s_bits = 11;
        else if (rate == "rtr3")    s_bits = 12;
        else return 0;
        const int64_t rw = ((K / 4) * s_bits + 31) / 32;
        return N * rw * 4 + N * 2;
    }

    static bool int8_arm(const MoeQ::Config& mc) {
        return mc.expert_rot && (mc.expert_iqr || mc.expert_i8 || mc.expert_w4);
    }

    static int probe_format(RadBuilder* b, Names& nm, const Geom& g, int l,
                            const NemoChonkFfnShape& s, const char* pre, Config* c) {
        if (!b || !pre || !c) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, *c));
        const char* pn0 = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, (long long)c->expert_base);
        RAD_ARCH_TRY(map_copy(b, pn0, nm.ckpt("%s.experts.%lld.w1.weight", pre,
                                              (long long)c->expert_base)));
        RadEncoding e0{};
        const bool known0 = weight_enc(b, pn0, &e0);
        if (known0 && rad_enc_is(&e0, "plain") && e0.n_planes == 1 && e0.plane[0].dtype == RAD_U8) {
            c->expert_lamq = true;
            c->expert_iqr = false;
            c->probed_layer = l;
            c->probed_expert = c->expert_base;
            c->probed_count = 1;
            c->probed_known = true;
            if (c->rows <= 0) c->rows = 256;
            return RAD_OK;
        }
        c->expert_lamq = false;
        c->probed_layer = l;
        c->probed_expert = c->expert_base;
        c->probed_count = 1;
        c->probed_known = known0;
        if (!known0) {
            c->expert_iqr = false;
            return RAD_OK;
        }
        const int f = MoeQ::format_of(e0);
        if (f < 0) {
            char en[256] = {};
            rad_enc_format(&e0, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s; NemoChonk routed experts require OCP MXFP4, "
                            "IQR-V4/rotated int8, or LAMQ Row Trellis (plain u8)\n", pn0, en);
            return RAD_E_DTYPE;
        }
        const MoeQ::MoeFmtSpec& fs = MoeQ::kMoeFmts[f];
        if (fs.rot && (fs.iqr || fs.i8 || fs.w4)) {
            c->expert_iqr = true;
            c->probed_iqr = fs.iqr != 0;
            c->probed_i8  = fs.i8 != 0;
            c->probed_w4  = fs.w4 != 0;
            c->probed_nl  = fs.nl != 0;
            c->probed_g64 = fs.g64 != 0;
            return RAD_OK;
        }
        if (fs.mx) {
            c->expert_iqr = false;
            return RAD_OK;
        }
        char en[256] = {};
        rad_enc_format(&e0, en, sizeof en);
        fprintf(stderr, "radiance: '%s' is %s; NemoChonk routed experts require OCP MXFP4, "
                        "IQR-V4/rotated int8, or LAMQ Row Trellis\n", pn0, en);
        return RAD_E_DTYPE;
    }

    static int probe(RadBuilder* b, Names& nm, const Geom& g, int l, const NemoChonkFfnShape& s,
                     const Config& c, const char* pre, MoeQ::Src* out) {
        if (!b || !pre || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        fill_moe_src(nm, g, s, c, pre, out);
        MoeQ::Config& mc = out->cfg;
        if (l == c.probed_layer && c.probed_count > 0) {
            mc.probed_layer = c.probed_layer;
            mc.probed_expert = c.probed_expert;
            mc.probed_count = c.probed_count;
            if (c.probed_known) {
                mc.expert_rot = c.expert_iqr ? 1 : 0;
                mc.expert_iqr = (c.expert_iqr && c.probed_iqr) ? 1 : 0;
                mc.expert_i8  = (c.expert_iqr && c.probed_i8)  ? 1 : 0;
                mc.expert_w4  = (c.expert_iqr && c.probed_w4)  ? 1 : 0;
                mc.expert_nl  = (c.expert_iqr && c.probed_nl)  ? 1 : 0;
                mc.expert_g64 = (c.expert_iqr && c.probed_g64) ? 1 : 0;
                mc.expert_mx  = c.expert_iqr ? 0 : 1;
            } else {
                if (c.expert_iqr) { mc.expert_rot = 1; mc.expert_iqr = 1; }
                else              { mc.expert_mx = 1; }
            }
            return RAD_OK;
        }
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, *out, &mc));
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (!weight_enc(b, pn, &e)) {
            if (c.expert_iqr) { mc.expert_rot = 1; mc.expert_iqr = 1; }
            else              { mc.expert_mx = 1; }
            return RAD_OK;
        }
        const bool ok = c.expert_iqr ? int8_arm(mc) : (mc.expert_mx != 0);
        if (!ok) {
            char en[256] = {};
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s; inconsistent routed expert format in layer %d\n",
                    pn, en, l);
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    /* The scratch, once for every MoE layer (the routed planes are sized by the shape and Config,
     * which every layer shares); `shortcut`, `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            const Config& c, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * s.top_k, ne = local_experts(s, c);
        w->sup = decl_b(b, nm.f("mistrallarge5_moe.shared_up"), RAD_BF16, { T, s.shared_ff });
        w->sff.x = decl_b(b, nm.f("mistrallarge5_moe.shared_ff"), RAD_BF16, { T, s.shared_ff });
        w->sout = decl_b(b, nm.f("mistrallarge5_moe.shared_out"), RAD_BF16, { T, s.embd });
        w->lat.x = decl_b(b, nm.f("mistrallarge5_moe.latent"), RAD_BF16, { T, s.latent });
        w->ln.x = decl_b(b, nm.f("mistrallarge5_moe.latent_norm"), RAD_BF16, { T, s.latent });
        if (!w->sup || !w->sff.x || !w->sout || !w->lat.x || !w->ln.x) return RAD_E_INVAL;
        RAD_ARCH_TRY(w->sff.declare_qs(b, nm, g, "mistrallarge5_moe.shared_ff", s.shared_ff));
        RAD_ARCH_TRY(w->ln.declare_qs(b, nm, g, "mistrallarge5_moe.latent_norm", s.latent));
        const int64_t pr = pass_rows(g, c);
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) -> int {
            if (c.expert_lamq) return RAD_OK;
            Geom ge = mistrallarge5_expert_geom(g, width);
            if (c.expert_iqr) {
                ge.i8_group = RAD_SCALE_GROUP;
                a.q8_fed = true;
                a.q8_rot = true;
                a.g8 = RAD_SCALE_GROUP;
                a.ue8m0 = false;
                return a.declare_qs(b, nm, ge, name, width, rows, true, false, RAD_SCALE_GROUP);
            }
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, ge, name, width, rows);
        };
        RAD_ARCH_TRY(decl_exp_act(w->lat, "mistrallarge5_moe.latent", s.latent, 0));

        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.logits = decl_b(b, nm.f("mistrallarge5_moe.logits"), RAD_F32, { T, s.experts });
        m.ids = decl_b(b, nm.f("mistrallarge5_moe.ids"), RAD_I32, { T, s.top_k });
        m.ew = decl_b(b, nm.f("mistrallarge5_moe.ew"), RAD_F32, { T, s.top_k });
        m.eoff = decl_b(b, nm.f("mistrallarge5_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("mistrallarge5_moe.sorted"), RAD_I32, { slots });
        if (!c.expert_lamq)
            m.egu = decl_b(b, nm.f("mistrallarge5_moe.egu"), RAD_BF16, { slots, s.expert_ff });
        m.eff.x = decl_b(b, nm.f("mistrallarge5_moe.eff"), RAD_BF16, { slots, s.expert_ff });
        m.edn = decl_b(b, nm.f("mistrallarge5_moe.edn"), RAD_BF16, { slots, s.latent });
        if (c.expert_lamq) {
            w->lat_rot = decl_b(b, nm.f("mistrallarge5_moe.lat_rot"), RAD_F32, { pr, s.latent });
            w->eff_rot = decl_b(b, nm.f("mistrallarge5_moe.eff_rot"), RAD_F32, { slots, s.expert_ff });
            if (!w->lat_rot || !w->eff_rot) return RAD_E_INVAL;
        }
        if (!m.logits || !m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted ||
            (!c.expert_lamq && !m.egu) || !m.eff.x || !m.edn)
            return RAD_E_INVAL;
        return decl_exp_act(m.eff, "mistrallarge5_moe.eff", s.expert_ff, slots);
    }

    /* `pre`: the checkpoint's "layers.L", L the index of the mixer before the `E` (MoE tensors are
     * filed there, §2), or "mtp_layers.0". `probed`: this layer's probe() result, or null to probe
     * here. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& shape,
                const Config& config, const Wire& wire, const char* pre,
                const MoeQ::Src* probed = nullptr) {
        g = geom;
        s = shape;
        cfg = config;
        w = wire;
        layer = l;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, cfg));
        const bool lat_ok = cfg.expert_lamq
            ? (w.lat_rot && w.eff_rot)
            : cfg.expert_iqr
                ? (w.lat.q8 && w.lat.s8 && w.lat.q8_fed && w.lat.q8_rot &&
                   w.lat.g8 == RAD_SCALE_GROUP && w.moe.eff.q8 && w.moe.eff.s8 && w.moe.eff.q8_fed)
                : (w.lat.q && w.lat.s && w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 &&
                   !w.lat.q8_fed && w.moe.eff.q && w.moe.eff.s &&
                   w.moe.eff.group == RAD_MX_GROUP && w.moe.eff.ue8m0);
        if (g.n_embd != s.embd || !w.shortcut.x || !w.in.x || !w.out || !w.sout || !w.sup ||
            !w.sff.x || !w.lat.x || !lat_ok || !w.ln.x || !w.moe.logits || !w.moe.ids ||
            !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE reads Wire::shortcut and Wire::in "
                            "and writes Wire::out at width %lld; its scratch is "
                            "NemoChonkMoe::declare_wire's\n", l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);

        /* ---- routed_expert_down_proj: hidden -> latent over the shortcut. */
        RAD_ARCH_TRY(fc1.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), s.latent, s.embd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.routed_expert_down_proj.weight", pre) },
                                 w.shortcut, w.lat.x));

        if (cfg.expert_lamq) {
            if (g.world > 1) {
                fprintf(stderr, "radiance: layer %d: LAMQ Row Trellis experts currently support TP1 only\n", l);
                return RAD_E_UNSUPPORTED;
            }
            if (!rad_op_declared(b, "lamq_rht_rotate") || !rad_op_declared(b, "moe_gemm_lamq")) {
                fprintf(stderr, "radiance: layer %d: LAMQ experts require kernel plugin 'lamq' "
                                "(add lamq to server.kernels ahead of libr4d)\n", l);
                return RAD_E_UNSUPPORTED;
            }
            const int64_t ne = local_experts(s, cfg);
            const int64_t pr = pass_rows(g, cfg);
            const int64_t slots = pr * s.top_k;
            std::string rate = "rtr2";
            if (cfg.lamq_rates) {
                auto it = cfg.lamq_rates->find(l);
                if (it != cfg.lamq_rates->end() && !it->second.empty()) rate = it->second;
            }
            const int64_t w1_bytes = lamq_blob_bytes_for(rate, s.expert_ff, s.latent);
            const int64_t w2_bytes = lamq_blob_bytes_for(rate, s.latent, s.expert_ff);
            if (w1_bytes <= 0 || w2_bytes <= 0) {
                fprintf(stderr, "radiance: layer %d: unknown LAMQ rate '%s'\n", l, rate.c_str());
                return RAD_E_INVAL;
            }
            GlmRouter::Config rc{};
            rc.experts = s.experts;
            rc.top_k = s.top_k;
            rc.rows = pr;
            rc.norm = 1;
            rc.route_scale = s.route_scale;
            const GlmRouter::Wire rw_in{ w.shortcut.x, w.moe.logits, w.moe.ids, w.moe.ew };
            const GlmRouter::Src rsrc{ nm.ckpt("%s.gate.weight", pre),
                                       nm.ckpt("%s.router_biases", pre), nullptr };
            RAD_ARCH_TRY(lamq_router.declare(b, nm, g, l, nm.f("blk.%d.glm_router", l), rc, rw_in, rsrc));

            {
                const RadParam ps[] = { RAD_RANGE("M", 1, pr), RAD_INT("n_expert", ne),
                                        RAD_INT("top_k", s.top_k), RAD_INT("expert_base", cfg.expert_base) };
                op_lamq_scatter = rw(b, rad_decl_op(b, "moe_scatter", ps, 4, RAD_NOWEIGHTS),
                                     { w.moe.ids }, { w.moe.sorted, w.moe.eoff, w.moe.ecnt });
                if (!op_lamq_scatter) return RAD_E_INVAL;
            }

            {
                const char* cbn = nm.f("blk.%d.lamq_codebook", l);
                RAD_ARCH_TRY(map_copy(b, cbn, nm.ckpt("%s.lamq_codebook", pre)));
                w_lamq_cb = decl_w(b, cbn, RAD_F16, { 4096 }, RAD_ACCESS_PER_TOKEN,
                                   RAD_SHARD_NONE, grp);
                if (!w_lamq_cb) return RAD_E_INVAL;
            }

            w_lamq_gu.resize((size_t)ne);
            w_lamq_dn.resize((size_t)ne);
            for (int64_t e = 0; e < ne; ++e) {
                const long long ge = (long long)(cfg.expert_base + e);
                const char* wn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge);
                if (!(l == cfg.probed_layer && ge == cfg.probed_expert))
                    RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.experts.%lld.w1.weight", pre, ge)));
                w_lamq_gu[(size_t)e] = decl_w(b, wn, RAD_U8, { w1_bytes },
                                              RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                              grp_expert_slot(l, (int)e, 0));
                if (!w_lamq_gu[(size_t)e]) return RAD_E_INVAL;
            }
            for (int64_t e = 0; e < ne; ++e) {
                const long long ge = (long long)(cfg.expert_base + e);
                const char* wn = nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge);
                RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.experts.%lld.w2.weight", pre, ge)));
                w_lamq_dn[(size_t)e] = decl_w(b, wn, RAD_U8, { w2_bytes },
                                              RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                              grp_expert_slot(l, (int)e, 1));
                if (!w_lamq_dn[(size_t)e]) return RAD_E_INVAL;
            }

            op_lamq_rot1 = rw(b, RAD_OP(b, "lamq_rht_rotate",
                                        RAD_PARAMS(RAD_RANGE("M", 1, pr), RAD_INT("K", s.latent),
                                                   RAD_INT("mx_act", cfg.lamq_mx_act ? 1 : 0),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_NOWEIGHTS),
                              { w.lat.x }, { w.lat_rot });
            std::vector<rad_weight> w1_all = w_lamq_gu;
            w1_all.push_back(w_lamq_cb);
            op_lamq_gu = rw(b, rad_decl_op(b, "moe_gemm_lamq",
                                           RAD_PARAMS(RAD_RANGE("M", 1, pr),
                                                      RAD_INT("N", s.expert_ff),
                                                      RAD_INT("K", s.latent),
                                                      RAD_INT("n_expert", ne),
                                                      RAD_INT("top_k", s.top_k),
                                                      RAD_STR("rate", rate.c_str()),
                                                      RAD_STR("a_order", "token"),
                                                      RAD_STR("act", "relu2_clamped"),
                                                      RAD_F64("limit", s.clamp),
                                                      RAD_INT("round", cfg.routed_round ? 1 : 0)),
                                           w1_all.data(), (int)w1_all.size()),
                            { w.lat_rot, w.moe.sorted, w.moe.eoff }, { w.moe.eff.x });
            op_lamq_rot2 = rw(b, RAD_OP(b, "lamq_rht_rotate",
                                        RAD_PARAMS(RAD_RANGE("M", 1, slots), RAD_INT("K", s.expert_ff),
                                                   RAD_INT("mx_act", cfg.lamq_mx_act ? 1 : 0),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_NOWEIGHTS),
                              { w.moe.eff.x }, { w.eff_rot });
            std::vector<rad_weight> w2_all = w_lamq_dn;
            w2_all.push_back(w_lamq_cb);
            op_lamq_dn = rw(b, rad_decl_op(b, "moe_gemm_lamq",
                                           RAD_PARAMS(RAD_RANGE("M", 1, pr),
                                                      RAD_INT("N", s.latent),
                                                      RAD_INT("K", s.expert_ff),
                                                      RAD_INT("n_expert", ne),
                                                      RAD_INT("top_k", s.top_k),
                                                      RAD_STR("rate", rate.c_str()),
                                                      RAD_STR("a_order", "sorted"),
                                                      RAD_STR("act", "none"),
                                                      RAD_F64("limit", 0.0),
                                                      RAD_INT("round", 0)),
                                           w2_all.data(), (int)w2_all.size()),
                            { w.eff_rot, w.moe.sorted, w.moe.eoff }, { w.moe.edn });
            op_lamq_gather = rw(b, RAD_OP(b, "moe_gather",
                                          RAD_PARAMS(RAD_RANGE("M", 1, pr), RAD_INT("n", s.latent),
                                                     RAD_INT("top_k", s.top_k), RAD_STR("dtype", "bf16"),
                                                     RAD_STR("act", "none")),
                                          RAD_NOWEIGHTS),
                                { w.moe.edn, w.moe.ew, w.moe.sorted }, { w.lat.x });
            if (!op_lamq_rot1 || !op_lamq_gu || !op_lamq_rot2 || !op_lamq_dn || !op_lamq_gather)
                return RAD_E_INVAL;
        } else {
            Geom gl = mistrallarge5_expert_geom(g, s.latent);
            if (cfg.expert_iqr) gl.i8_group = RAD_SCALE_GROUP;
            RAD_ARCH_TRY(lat_q.declare(b, gl, w.lat, s.latent));

            MoeQ::Src ms{};
            if (probed) {
                ms = *probed;
            } else {
                RAD_ARCH_TRY(probe(b, nm, g, l, s, cfg, pre, &ms));
            }
            if (cfg.expert_iqr ? !int8_arm(ms.cfg) : !ms.cfg.expert_mx) return RAD_E_DTYPE;
            Geom ge = gl;
            ge.n_ff_all = s.expert_ff;
            MoeQ::Wire mw = w.moe;
            mw.h = w.lat;
            mw.route = w.shortcut.x;
            RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));
        }

        /* ---- routed_expert_norm over the (whole) latent sum, then routed_expert_up_proj back to
         * the hidden width (§4.3; ML5/moe.py:421-429). */
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.routed_expert_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            Geom gn = g;
            gn.eps = s.eps;
            RAD_ARCH_TRY(ln_nq.declare(b, gn, w_lnorm, w.lat.x, w.ln, s.latent));
        }
        RAD_ARCH_TRY(fc2.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), s.embd, s.latent,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.routed_expert_up_proj.weight", pre) }, w.ln,
                                 w.out));

        /* ---- the shared expert over ffn_in (§4.4), and the combine (§4.5). */
        RAD_ARCH_TRY(shared.declare(b, nm, g, l, nm.f("blk.%d.ffn_up_shexp", l),
                                    nm.f("blk.%d.ffn_down_shexp", l),
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre), s.shared_ff,
                                    s.clamp, w.in, w.sup, w.sff, w.sout));
        op_add = 0;
        if (cfg.combine) {
            op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { w.out, w.sout }, { w.out });
            if (!op_add) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* shortcut, in -> out (and sout), overwriting both. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }
    /* The same over the first `T` rows of the wires only (the MTP head's history pass runs its
     * MoE at the proposal rows, gathered to the front: rad_block_ml5_mtp.h). */
    void step_rows(RadCtx* c, int64_t T) const { step_impl(c, nullptr, T); }

private:
    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        fc1.step(c, w.shortcut, w.lat.x, T);
        if (cfg.expert_lamq) {
            const int64_t ne = local_experts(s, cfg);
            const int64_t pr = pass_rows(g, cfg);
            const int64_t k = s.top_k;
            for (int64_t r0 = 0; r0 < T; r0 += pr) {
                const int64_t rows = (T - r0) < pr ? (T - r0) : pr;
                const int64_t sl = rows * k;
                lamq_router.step(c, r0, rows, 0);
                RAD_ISSUE_N(c, op_lamq_scatter, rows,
                            brows(w.moe.ids, rows),
                            brows(w.moe.sorted, sl), brows(w.moe.eoff, ne + 1),
                            brows(w.moe.ecnt, ne));
                RAD_ISSUE_N(c, op_lamq_rot1, rows,
                            brow_slice(w.lat.x, r0, rows, s.latent),
                            brows(w.lat_rot, rows));
                RAD_ISSUE_N(c, op_lamq_gu, rows,
                            brows(w.lat_rot, rows),
                            RAD_WTAB(w_lamq_gu[0], ne), RAD_W(w_lamq_cb),
                            brows(w.moe.sorted, sl), brows(w.moe.eoff, ne + 1),
                            brows(w.moe.eff.x, sl));
                RAD_ISSUE_N(c, op_lamq_rot2, sl,
                            brows(w.moe.eff.x, sl),
                            brows(w.eff_rot, sl));
                RAD_ISSUE_N(c, op_lamq_dn, rows,
                            brows(w.eff_rot, sl),
                            RAD_WTAB(w_lamq_dn[0], ne), RAD_W(w_lamq_cb),
                            brows(w.moe.sorted, sl), brows(w.moe.eoff, ne + 1),
                            brows(w.moe.edn, sl));
                RAD_ISSUE_N(c, op_lamq_gather, rows,
                            brows(w.moe.edn, sl), brows(w.moe.ew, rows),
                            brows(w.moe.sorted, sl), RAD_NONE, RAD_NONE,
                            brow_slice(w.lat.x, r0, rows, s.latent));
            }
            RadRouting rr{};
            rr.expert_ids    = (const int32_t*)rad_buf_ptr(c, w.moe.ids);
            rr.expert_w      = nullptr;
            rr.expert_count  = (const int32_t*)rad_buf_ptr(c, w.moe.ecnt);
            rr.sorted_tok    = (const int32_t*)rad_buf_ptr(c, w.moe.sorted);
            rr.expert_offset = (const int32_t*)rad_buf_ptr(c, w.moe.eoff);
            rr.top_k         = s.top_k;
            rr.n_expert      = ne;
            rad_route_report(c, layer, &rr);
        } else {
            lat_q.step(c, T);
            if (batch) moe.step(c, batch);
            else       moe.step_rows(c, T);
        }
        ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln);
        fc2.step(c, w.ln, w.out, T);
        shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_NEMOCHONK_LATENT_MOE_H */
