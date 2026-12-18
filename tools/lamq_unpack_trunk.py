#!/usr/bin/env python3
"""Prepare a lightweight Radiance staging directory from a LookAtMyQuant Mistral 5 Nano bundle.

Decodes ONLY the trunk (spine.safetensors + mtp dense.safetensors, ~8.5 GB BF16) using
LookAtMyQuant's exact codec on GPU, converts tekken.json -> HF tokenizer.json, dumps
per-layer codebooks + exact seed=0 RHT sign/Paley constants, and references the 29 GB
expert .bin files and 1.6 GB embed.bin in-place with zero copy.
"""
import json, math, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/lookatmyquant-rocm"))
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from runtime_cuda.mistral5 import codecs as codec

BASE = Path(os.path.expanduser("~/models/mistral-5-nano-lamq"))
MTP  = Path(os.path.expanduser("~/models/mistral-5-nano-lamq-mtp/mtp_rtr2"))
OUT  = Path(os.path.expanduser("~/models/mistral-5-nano-lamq-stage"))
RAD  = Path(os.path.expanduser("~/src/radiance-m5"))

def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[lamq_unpack_trunk] device={device} out={OUT}", flush=True)

    # 1. params.json without vision_encoder (no vision weights downloaded)
    params = json.loads((BASE / "params.json").read_text())
    params.pop("vision_encoder", None)
    (OUT / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    # 2. tokenizer.json via Radiance's tekken_to_hf.py
    if not (OUT / "tokenizer.json").exists():
        print("[lamq_unpack_trunk] converting tekken.json -> tokenizer.json...", flush=True)
        subprocess.run([
            sys.executable, str(RAD / "tools/tekken_to_hf.py"),
            str(BASE / "tekken.json"), str(OUT),
            "--chat-template", str(RAD / "deploy/chat-templates/mistrallarge5.jinja"),
        ], check=True)
        print(f"[lamq_unpack_trunk] tokenizer.json ready ({time.time()-t0:.1f}s)", flush=True)

    # 3. Export exact seed=0 RHT sign bitmasks & Paley(11)+I header
    signs768 = codec._rht_signs(768, 0).to(torch.int32).tolist()
    signs4096 = codec._rht_signs(4096, 0).to(torch.int32).tolist()
    paley12 = codec._paley(11).to(torch.int32).tolist()
    a768, b768 = codec.hadamard_factors(768)
    assert a768.shape == (64, 64) and b768.shape == (12, 12)
    assert b768.to(torch.int32).tolist() == paley12

    def pack_bits(vals):
        # bit i = 1 iff sign[i] < 0
        words = []
        for i in range(0, len(vals), 32):
            w = 0
            for b in range(32):
                if vals[i + b] < 0:
                    w |= (1 << b)
            words.append(w)
        return words

    s768_w = pack_bits(signs768)
    s4096_w = pack_bits(signs4096)

    hdr = [
        "#ifndef RAD_LAMQ_RHT_CONSTS_H",
        "#define RAD_LAMQ_RHT_CONSTS_H",
        "#include <stdint.h>",
        "// Exact PyTorch _rht_signs(768, 0) & _rht_signs(4096, 0) bitmasks (bit i=1 => -1.0f, 0 => +1.0f)",
        f"static constexpr uint32_t kLamqSigns768[{len(s768_w)}] = {{",
    ]
    for i in range(0, len(s768_w), 8):
        hdr.append("    " + ", ".join(f"0x{x:08x}u" for x in s768_w[i:i+8]) + ",")
    hdr.append("};")
    hdr.append(f"static constexpr uint32_t kLamqSigns4096[{len(s4096_w)}] = {{")
    for i in range(0, len(s4096_w), 8):
        hdr.append("    " + ", ".join(f"0x{x:08x}u" for x in s4096_w[i:i+8]) + ",")
    hdr.append("};")
    hdr.append("// Exact Paley(11)+I 12x12 +/-1 matrix (row-major B[r][c])")
    hdr.append("static constexpr int8_t kLamqPaley12[12][12] = {")
    for row in paley12:
        hdr.append("    { " + ", ".join(f"{v:2d}" for v in row) + " },")
    hdr.append("};")
    hdr.append("#endif")
    hdr_text = "\n".join(hdr) + "\n"
    (RAD / "core/format/lamq_rht_consts.h").write_text(hdr_text)
    print("[lamq_unpack_trunk] wrote core/format/lamq_rht_consts.h", flush=True)

    # 4. Decode spine.safetensors + mtp dense.safetensors -> lamq_trunk.safetensors
    cb = torch.load(BASE / "codebooks.pt", map_location="cpu", weights_only=True)
    cb_mtp = torch.load(MTP / "codebooks.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    mtp_manifest = json.loads((MTP / "manifest.json").read_text())

    out_tensors = {}
    def load_and_decode(sf_path, matrices, codebooks, tag):
        t1 = time.time()
        n_plain = n_dec = 0
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            for k in keys:
                if k.endswith(".codes") or k.endswith(".scales"):
                    continue
                out_tensors[k] = f.get_tensor(k).contiguous()
                n_plain += 1
            for name, meta in sorted(matrices.items()):
                codes = f.get_tensor(name + ".codes").to(device)
                scales = f.get_tensor(name + ".scales").to(device)
                rate = meta["rate"]
                table = codebooks[rate].to(device)
                p = {
                    "codes": codes,
                    "scales": scales,
                    "rate": rate,
                    "shape": tuple(meta["shape"]),
                    "seed": meta["seed"],
                    "block": meta.get("block", 0),
                }
                w = codec.decode_dense_matrix(p, dtype=torch.bfloat16, table=table)
                out_tensors[name] = w.cpu().contiguous()
                del codes, scales, w
                n_dec += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(f"[lamq_unpack_trunk] {tag}: {n_plain} plain + {n_dec} decoded ({time.time()-t1:.1f}s)", flush=True)

    load_and_decode(BASE / "spine.safetensors", manifest["spine"]["matrices"], cb, "spine")
    load_and_decode(MTP / "dense.safetensors", mtp_manifest["dense"]["matrices"], cb_mtp, "mtp_dense")

    # Add per-layer codebooks (F16 [4096]) into the same safetensors!
    layers_meta = {}
    for l_str, info in sorted(manifest["layers"].items(), key=lambda x: int(x[0])):
        li = int(l_str)
        rate = info["rate"]
        out_tensors[f"layers.{li}.lamq_codebook"] = cb[rate].to(torch.float16).clone().contiguous()
        w1_words = math.ceil(768 * codec.RATES[rate] / 32)
        w2_words = math.ceil(4096 * codec.RATES[rate] / 32)
        w1_bytes = 4096 * w1_words * 4 + 4096 * 2
        w2_bytes = 768 * w2_words * 4 + 768 * 2
        assert w1_bytes + w2_bytes == info["record_bytes"], (li, rate, w1_bytes+w2_bytes, info["record_bytes"])
        layers_meta[str(li)] = {
            "rate": rate,
            "file": str(BASE / f"experts_layer_{li:02d}.bin"),
            "record_bytes": info["record_bytes"],
            "w1_bytes": w1_bytes,
            "w2_bytes": w2_bytes,
            "w1_words": w1_words,
            "w2_words": w2_words,
            "prefix": f"layers.{li}",
        }
    mtp_rate = mtp_manifest["experts"]["rate"]
    out_tensors["mtp_layers.0.lamq_codebook"] = cb_mtp[mtp_rate].to(torch.float16).clone().contiguous()
    w1_words = math.ceil(768 * codec.RATES[mtp_rate] / 32)
    w2_words = math.ceil(4096 * codec.RATES[mtp_rate] / 32)
    w1_bytes = 4096 * w1_words * 4 + 4096 * 2
    w2_bytes = 768 * w2_words * 4 + 768 * 2
    layers_meta["72"] = {
        "rate": mtp_rate,
        "file": str(MTP / "experts.bin"),
        "record_bytes": w1_bytes + w2_bytes,
        "w1_bytes": w1_bytes,
        "w2_bytes": w2_bytes,
        "w1_words": w1_words,
        "w2_words": w2_words,
        "prefix": "mtp_layers.0",
    }

    trunk_sf = OUT / "consolidated.safetensors"
    print(f"[lamq_unpack_trunk] saving {len(out_tensors)} tensors to {trunk_sf}...", flush=True)
    save_file(out_tensors, str(trunk_sf))

    bundle = {
        "format": "mistral5-nano-lamq-radiance-stage-v1",
        "embed_bin": str(BASE / "embed_bf16/embed.bin"),
        "embed_shape": [262144, 3072],
        "mx_activations": True,
        "latent": 768,
        "expert_hidden": 4096,
        "n_experts": 512,
        "layers": layers_meta,
    }
    (OUT / "lamq_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"[lamq_unpack_trunk] DONE in {time.time()-t0:.1f}s ({trunk_sf.stat().st_size/1e9:.2f} GB)", flush=True)

if __name__ == "__main__":
    main()
