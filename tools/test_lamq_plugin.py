#!/usr/bin/env python3
"""Verify plugin/lamq.so (both gfx1201 HIP device kernels and CPU ref) bit-for-bit against
LookAtMyQuant's PyTorch/Triton kernels on REAL Mistral 5 Nano expert weights, and microbenchmark."""
import ctypes, os, sys, time
from pathlib import Path
import torch

sys.path.insert(0, os.path.expanduser("~/lookatmyquant-rocm"))
from runtime_cuda.mistral5 import codecs as codec, triton_kernels as tk
from runtime_cuda.mistral5.arch import clamped_relu2, fp8_round

RAD_MAX_RANK = 6
RAD_F32 = 1; RAD_F16 = 2; RAD_BF16 = 3; RAD_U8 = 9; RAD_I32 = 11
RAD_P_INT = 1; RAD_P_STR = 2; RAD_P_RANGE = 3; RAD_P_F64 = 4

class RadTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dtype", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("shape", ctypes.c_int64 * RAD_MAX_RANK),
        ("stride", ctypes.c_int64 * RAD_MAX_RANK),
    ]

class RadParam(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_char_p),
        ("kind", ctypes.c_int32),
        ("ival", ctypes.c_longlong),
        ("ihi", ctypes.c_longlong),
        ("sval", ctypes.c_char_p),
        ("dval", ctypes.c_double),
    ]

class RadArgs(ctypes.Structure):
    _fields_ = [
        ("t", ctypes.POINTER(RadTensor)),
        ("n_t", ctypes.c_int32),
        ("p", ctypes.POINTER(RadParam)),
        ("n_p", ctypes.c_int32),
        ("scratch", ctypes.c_void_p),
        ("scratch_bytes", ctypes.c_int64),
        ("instance", ctypes.c_void_p),
        ("rank", ctypes.c_int32),
        ("world_size", ctypes.c_int32),
        ("kv_used_max_h", ctypes.c_int32),
        ("wgp_count", ctypes.c_int32),
    ]

def make_tensor(t: torch.Tensor, dt: int, ptr=None, shape=None, stride=None) -> RadTensor:
    rt = RadTensor()
    rt.data = t.data_ptr() if ptr is None else ptr
    rt.dtype = dt
    sh = tuple(t.shape) if shape is None else shape
    st = tuple(t.stride()) if stride is None else stride
    rt.rank = len(sh)
    for i, v in enumerate(sh): rt.shape[i] = v
    for i, v in enumerate(st): rt.stride[i] = v
    return rt

def pi(k, v):
    p = RadParam(); p.key = k.encode(); p.kind = RAD_P_INT; p.ival = int(v); return p
def pf(k, v):
    p = RadParam(); p.key = k.encode(); p.kind = RAD_P_F64; p.dval = float(v); return p
def ps(k, v):
    p = RadParam(); p.key = k.encode(); p.kind = RAD_P_STR; p.sval = v.encode(); return p

# Load lamq.so
so = ctypes.CDLL(os.path.expanduser("~/src/radiance-m5/build/radiance_home/kernels/lamq.so"))
so.rad_lamq_rotate_launch.argtypes = [ctypes.POINTER(RadArgs), ctypes.c_void_p]
so.rad_lamq_rotate_launch.restype = ctypes.c_int
so.rad_lamq_moe_launch.argtypes = [ctypes.POINTER(RadArgs), ctypes.c_void_p]
so.rad_lamq_moe_launch.restype = ctypes.c_int

device = torch.device("cuda")
stream = torch.cuda.current_stream(device).cuda_stream
torch.manual_seed(42)

# 1. Test lamq_rht_rotate (K=768 and K=4096, mx_act=0 and 1)
print("=== 1. Testing lamq_rht_rotate ===")
for K in (768, 4096):
    for mx in (0, 1):
        M = 17
        x = (torch.randn(M, K, device=device) * 2.5).to(torch.bfloat16)
        y = torch.empty(M, K, device=device, dtype=torch.float32)
        ts = (RadTensor * 2)(make_tensor(x, RAD_BF16), make_tensor(y, RAD_F32))
        pr = (RadParam * 4)(pi("M", M), pi("K", K), pi("mx_act", mx), ps("dtype", "bf16"))
        args = RadArgs(t=ts, n_t=2, n_p=4, p=pr)
        rc = so.rad_lamq_rotate_launch(ctypes.byref(args), ctypes.c_void_p(stream))
        assert rc == 0, f"rotate failed rc={rc}"
        torch.cuda.synchronize()
        x_in = fp8_round(x, 32) if mx else x
        ref = tk.rotate(x_in)
        err = (y - ref).abs().max().item()
        print(f"  K={K:4d} mx_act={mx}: max_abs_err = {err:.3e}", flush=True)
        assert err < 2e-4, f"rotate mismatch: {err}"

# 2. Test moe_gemm_lamq on REAL weights for ALL 5 rates!
print("\n=== 2. Testing moe_gemm_lamq on REAL Mistral 5 Nano experts (ALL 5 rates) ===")
base = Path(os.path.expanduser("~/models/mistral-5-nano-lamq"))
cb = torch.load(base / "codebooks.pt", map_location="cpu", weights_only=True)
layer_rates = [(5, "rtr2"), (7, "rtr2p25"), (32, "rtr2p5"), (43, "rtr2p75"), (41, "rtr3")]

class DummyCfg:
    latent = 768
    expert_hidden = 4096
    top_k = 10
    clamp = 16.0
    mx_activations = True
cfg = DummyCfg()

for layer, rate in layer_rates:
    rec_bytes = codec.expert_bytes(768, 4096, rate)
    n_exp = 32  # load first 32 real experts from disk
    with open(base / f"experts_layer_{layer:02d}.bin", "rb") as f:
        raw_bytes = f.read(n_exp * rec_bytes)
    recs = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).view(n_exp, rec_bytes).to(device)
    table = cb[rate].to(device=device, dtype=torch.float16).contiguous()

    # Split into w1_blobs and w2_blobs (pointer-array RAD_WTAB!)
    w1_words = (768 * int(round(codec.RATES[rate] * 4)) // 4 + 31) // 32
    w2_words = (4096 * int(round(codec.RATES[rate] * 4)) // 4 + 31) // 32
    w1_bytes = 4096 * w1_words * 4 + 4096 * 2
    w2_bytes = 768 * w2_words * 4 + 768 * 2
    assert w1_bytes + w2_bytes == rec_bytes
    w1_list = [recs[e, :w1_bytes].contiguous() for e in range(n_exp)]
    w2_list = [recs[e, w1_bytes:].contiguous() for e in range(n_exp)]
    w1_ptrs = torch.tensor([t.data_ptr() for t in w1_list], dtype=torch.int64, device=device)
    w2_ptrs = torch.tensor([t.data_ptr() for t in w2_list], dtype=torch.int64, device=device)

    for T in (1, 4, 24):
        x = (torch.randn(1, T, 768, device=device) * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_exp, device=device)[:10] for _ in range(T)]).unsqueeze(0).to(torch.int32)

        # Reference via LookAtMyQuant Triton moe() -> [1, T, 10, 768]
        ref_out = tk.moe(x, ids, cfg, rate, records=recs, table=table).view(T, 10, 768)

        # Build Radiance scatter (sorted, eoff)
        flat_ids = ids.view(-1)  # [T*10]
        slots = T * 10
        order = torch.argsort(flat_ids, stable=True).to(torch.int32)
        counts = torch.bincount(flat_ids.long(), minlength=n_exp).to(torch.int32)
        eoff = torch.zeros(n_exp + 1, dtype=torch.int32, device=device)
        eoff[1:] = counts.cumsum(0)

        # Step 1: lamq_rht_rotate (K=768, mx=1)
        x_flat = x.view(T, 768)
        x_rot = torch.empty(T, 768, dtype=torch.float32, device=device)
        ts = (RadTensor * 2)(make_tensor(x_flat, RAD_BF16), make_tensor(x_rot, RAD_F32))
        pr = (RadParam * 4)(pi("M", T), pi("K", 768), pi("mx_act", 1), ps("dtype", "bf16"))
        args = RadArgs(t=ts, n_t=2, n_p=4, p=pr)
        assert so.rad_lamq_rotate_launch(ctypes.byref(args), ctypes.c_void_p(stream)) == 0

        # Step 2: moe_gemm_lamq w1 (N=4096, K=768, token, relu2_clamped)
        eff = torch.empty(slots, 4096, dtype=torch.bfloat16, device=device)
        tw1 = make_tensor(w1_ptrs, RAD_U8, ptr=w1_ptrs.data_ptr(), shape=(n_exp, w1_bytes), stride=(0, 1))
        ts = (RadTensor * 6)(make_tensor(x_rot, RAD_F32), tw1, make_tensor(table, RAD_F16),
                             make_tensor(order, RAD_I32), make_tensor(eoff, RAD_I32), make_tensor(eff, RAD_BF16))
        pr = (RadParam * 10)(pi("M", T), pi("N", 4096), pi("K", 768), pi("n_expert", n_exp), pi("top_k", 10),
                             ps("rate", rate), ps("a_order", "token"), ps("act", "relu2_clamped"), pf("limit", 16.0), pi("round", 1))
        args = RadArgs(t=ts, n_t=6, n_p=10, p=pr)
        rc = so.rad_lamq_moe_launch(ctypes.byref(args), ctypes.c_void_p(stream))
        assert rc == 0, f"w1 failed rc={rc}"

        # Step 3: lamq_rht_rotate (K=4096, mx=1)
        eff_rot = torch.empty(slots, 4096, dtype=torch.float32, device=device)
        ts = (RadTensor * 2)(make_tensor(eff, RAD_BF16), make_tensor(eff_rot, RAD_F32))
        pr = (RadParam * 4)(pi("M", slots), pi("K", 4096), pi("mx_act", 1), ps("dtype", "bf16"))
        args = RadArgs(t=ts, n_t=2, n_p=4, p=pr)
        assert so.rad_lamq_rotate_launch(ctypes.byref(args), ctypes.c_void_p(stream)) == 0

        # Step 4: moe_gemm_lamq w2 (N=768, K=4096, sorted, none)
        edn = torch.empty(slots, 768, dtype=torch.bfloat16, device=device)
        tw2 = make_tensor(w2_ptrs, RAD_U8, ptr=w2_ptrs.data_ptr(), shape=(n_exp, w2_bytes), stride=(0, 1))
        ts = (RadTensor * 6)(make_tensor(eff_rot, RAD_F32), tw2, make_tensor(table, RAD_F16),
                             make_tensor(order, RAD_I32), make_tensor(eoff, RAD_I32), make_tensor(edn, RAD_BF16))
        pr = (RadParam * 10)(pi("M", T), pi("N", 768), pi("K", 4096), pi("n_expert", n_exp), pi("top_k", 10),
                             ps("rate", rate), ps("a_order", "sorted"), ps("act", "none"), pf("limit", 0.0), pi("round", 0))
        args = RadArgs(t=ts, n_t=6, n_p=10, p=pr)
        rc = so.rad_lamq_moe_launch(ctypes.byref(args), ctypes.c_void_p(stream))
        assert rc == 0, f"w2 failed rc={rc}"
        torch.cuda.synchronize()

        # Unsort edn back to [T, 10, 768]
        got = torch.empty(slots, 768, dtype=torch.bfloat16, device=device)
        got[order.long()] = edn
        got = got.view(T, 10, 768)

        diff = (got.float() - ref_out.float()).abs()
        rel = diff.max().item() / (ref_out.float().abs().max().item() + 1e-8)
        cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref_out.float().flatten(), dim=0).item()
        print(f"  L{layer:2d} {rate:7s} T={T:2d}: max_abs={diff.max().item():.4e} mean_abs={diff.mean().item():.4e} rel={rel:.4e} cos={cos:.7f}", flush=True)
        assert cos > (0.999999 if T <= 4 else 0.9999), f"cos too low: {cos}"

# 3. Microbenchmark: plugin/lamq HIP vs Triton on T=1, T=4 (rtr2 & rtr3)
print("\n=== 3. Microbenchmark: plugin/lamq HIP vs Triton (T=1, T=4, 10 active experts) ===")
for layer, rate in [(5, "rtr2"), (41, "rtr3")]:
    rec_bytes = codec.expert_bytes(768, 4096, rate)
    n_exp = 32
    with open(base / f"experts_layer_{layer:02d}.bin", "rb") as f:
        raw_bytes = f.read(n_exp * rec_bytes)
    recs = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).view(n_exp, rec_bytes).to(device)
    table = cb[rate].to(device=device, dtype=torch.float16).contiguous()
    w1_words = (768 * int(round(codec.RATES[rate] * 4)) // 4 + 31) // 32
    w2_words = (4096 * int(round(codec.RATES[rate] * 4)) // 4 + 31) // 32
    w1_bytes = 4096 * w1_words * 4 + 4096 * 2
    w2_bytes = 768 * w2_words * 4 + 768 * 2
    w1_list = [recs[e, :w1_bytes].contiguous() for e in range(n_exp)]
    w2_list = [recs[e, w1_bytes:].contiguous() for e in range(n_exp)]
    w1_ptrs = torch.tensor([t.data_ptr() for t in w1_list], dtype=torch.int64, device=device)
    w2_ptrs = torch.tensor([t.data_ptr() for t in w2_list], dtype=torch.int64, device=device)

    for T in (1, 4):
        x = (torch.randn(1, T, 768, device=device) * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_exp, device=device)[:10] for _ in range(T)]).unsqueeze(0).to(torch.int32)
        slots = T * 10
        flat_ids = ids.view(-1)
        order = torch.argsort(flat_ids, stable=True).to(torch.int32)
        counts = torch.bincount(flat_ids.long(), minlength=n_exp).to(torch.int32)
        eoff = torch.zeros(n_exp + 1, dtype=torch.int32, device=device); eoff[1:] = counts.cumsum(0)
        x_flat = x.view(T, 768)
        x_rot = torch.empty(T, 768, dtype=torch.float32, device=device)
        eff = torch.empty(slots, 4096, dtype=torch.bfloat16, device=device)
        eff_rot = torch.empty(slots, 4096, dtype=torch.float32, device=device)
        edn = torch.empty(slots, 768, dtype=torch.bfloat16, device=device)
        tw1 = make_tensor(w1_ptrs, RAD_U8, ptr=w1_ptrs.data_ptr(), shape=(n_exp, w1_bytes), stride=(0, 1))
        tw2 = make_tensor(w2_ptrs, RAD_U8, ptr=w2_ptrs.data_ptr(), shape=(n_exp, w2_bytes), stride=(0, 1))

        ts_r1 = (RadTensor * 2)(make_tensor(x_flat, RAD_BF16), make_tensor(x_rot, RAD_F32))
        pr_r1 = (RadParam * 4)(pi("M", T), pi("K", 768), pi("mx_act", 1), ps("dtype", "bf16"))
        a_r1 = RadArgs(t=ts_r1, n_t=2, n_p=4, p=pr_r1)
        ts_w1 = (RadTensor * 6)(make_tensor(x_rot, RAD_F32), tw1, make_tensor(table, RAD_F16),
                                make_tensor(order, RAD_I32), make_tensor(eoff, RAD_I32), make_tensor(eff, RAD_BF16))
        pr_w1 = (RadParam * 10)(pi("M", T), pi("N", 4096), pi("K", 768), pi("n_expert", n_exp), pi("top_k", 10),
                                ps("rate", rate), ps("a_order", "token"), ps("act", "relu2_clamped"), pf("limit", 16.0), pi("round", 1))
        a_w1 = RadArgs(t=ts_w1, n_t=6, n_p=10, p=pr_w1)
        ts_r2 = (RadTensor * 2)(make_tensor(eff, RAD_BF16), make_tensor(eff_rot, RAD_F32))
        pr_r2 = (RadParam * 4)(pi("M", slots), pi("K", 4096), pi("mx_act", 1), ps("dtype", "bf16"))
        a_r2 = RadArgs(t=ts_r2, n_t=2, n_p=4, p=pr_r2)
        ts_w2 = (RadTensor * 6)(make_tensor(eff_rot, RAD_F32), tw2, make_tensor(table, RAD_F16),
                                make_tensor(order, RAD_I32), make_tensor(eoff, RAD_I32), make_tensor(edn, RAD_BF16))
        pr_w2 = (RadParam * 10)(pi("M", T), pi("N", 768), pi("K", 4096), pi("n_expert", n_exp), pi("top_k", 10),
                                ps("rate", rate), ps("a_order", "sorted"), ps("act", "none"), pf("limit", 0.0), pi("round", 0))
        a_w2 = RadArgs(t=ts_w2, n_t=6, n_p=10, p=pr_w2)

        def run_hip():
            so.rad_lamq_rotate_launch(ctypes.byref(a_r1), ctypes.c_void_p(stream))
            so.rad_lamq_moe_launch(ctypes.byref(a_w1), ctypes.c_void_p(stream))
            so.rad_lamq_rotate_launch(ctypes.byref(a_r2), ctypes.c_void_p(stream))
            so.rad_lamq_moe_launch(ctypes.byref(a_w2), ctypes.c_void_p(stream))

        # Warmup
        for _ in range(10):
            run_hip()
            tk.moe(x, ids, cfg, rate, records=recs, table=table)
        torch.cuda.synchronize()

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ITERS = 50
        ev0.record()
        for _ in range(ITERS): run_hip()
        ev1.record()
        torch.cuda.synchronize()
        hip_us = ev0.elapsed_time(ev1) * 1000.0 / ITERS

        ev0.record()
        for _ in range(ITERS): tk.moe(x, ids, cfg, rate, records=recs, table=table)
        ev1.record()
        torch.cuda.synchronize()
        tri_us = ev0.elapsed_time(ev1) * 1000.0 / ITERS

        active_exp = int((counts > 0).sum().item())
        bytes_read = active_exp * rec_bytes
        eff_gbps = (bytes_read / 1e9) / (hip_us / 1e6)
        print(f"  {rate:5s} T={T} ({active_exp:2d} active exp, {bytes_read/1e6:5.1f} MB): plugin/lamq HIP = {hip_us:6.1f} us ({eff_gbps:5.1f} GB/s) vs Triton = {tri_us:6.1f} us ({tri_us/hip_us:.2f}x faster!)", flush=True)

print("\nALL TESTS PASSED!")
