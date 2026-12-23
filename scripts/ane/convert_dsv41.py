"""Converts DeepSeek-V4.1-Flash's dense projections into Core AI models for the Apple Neural Engine (docs/mac/ane.md).

Per layer L, three models in OUT/S<rows>-<wq>/:
  L<L>_attn_in.aimodel   x [S,5120] -> qa [S,1280], kv [S,512], q [S,32768]   (wq_a, wkv; q_norm; wq_b)
  L<L>_attn_out.aimodel  o [S,32768] -> y [S,5120]                            (wo_a in 8 groups; wo_b)
  L<L>_shared.aimodel    x [S,5120] -> y [S,5120]                             (shared expert: w1, w3, SwiGLU limit 10, w2)
All FP16 in and out. Weights: the checkpoint's FP8 x UE8M0 block scales, dequantized to FP16 (exact: every value is an
FP16 value), times 2^WSHIFT so that none is an FP16 subnormal (the ANE flushes those to zero), the outputs times
2^-WSHIFT. --wq int8: Core AI's per-output-channel INT8 instead (half the bytes, faster on the ANE, not exact).
The activations are not FP8-quantized as in the official code (act_quant): the ANE computes them in FP16.

  ~/venvs/coreai/bin/python scripts/ane/convert_dsv41.py [--layers 0-39] [--rows 512] [--wq fp16|int8] [--out DIR]
Never writes under ~/models.
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from safetensors import safe_open

WSHIFT = 6
RMS = os.environ.get("ANE_RMS", "hand")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
ap.add_argument("--layers", default="0-39")
ap.add_argument("--rows", type=int, default=512)
ap.add_argument("--wq", default="fp16", choices=["fp16", "int8"])
ap.add_argument("--kinds", default="attn_in,attn_out,shared")
ap.add_argument("--out", default=os.path.expanduser("~/models-ane/dsv41"))
ap.add_argument("--check", action="store_true", help="compare each model (CPU torch, FP32) with an FP32 reference")
a = ap.parse_args()
assert not os.path.realpath(a.out).startswith(os.path.realpath(os.path.expanduser("~/models")) + "/"), "never under ~/models"

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
_files = {}
def get(k):
    f = idx[k]
    if f not in _files:
        _files[f] = safe_open(os.path.join(a.model, f), "pt")
    return _files[f].get_tensor(k)

def deq(name):
    """FP8 E4M3 weight x UE8M0 32x32 block scales -> FP32 (exact)."""
    w = get(name + ".weight").float()
    s = get(name + ".scale").float()
    s = s.repeat_interleave(32, 0).repeat_interleave(32, 1)[: w.shape[0], : w.shape[1]]
    return w * s

KPIECE = 2048  # the ANE runs a product at 5-7 TFLOPS when its K is 4,096 or more, at 12-15 with K in pieces of <= 2,048

class KLin(torch.nn.Module):
    """y = x W^T (times 2^WSHIFT) as a sum of products over pieces of K of at most KPIECE (FP16 sum of the pieces)."""
    def __init__(s, w):
        super().__init__()
        k = w.shape[1]
        p = -(-k // KPIECE)
        while k % p or (k // p) % 32: p += 1
        s.kk = k // p
        s.ls = torch.nn.ModuleList()
        for i in range(p):
            l = torch.nn.Linear(s.kk, w.shape[0], bias=False)
            l.weight.data = (w[:, i * s.kk:(i + 1) * s.kk] * 2.0**WSHIFT).half()
            s.ls.append(l)
    def forward(s, x):
        y = s.ls[0](x[..., : s.kk]) if len(s.ls) > 1 else s.ls[0](x)
        for i in range(1, len(s.ls)):
            y = y + s.ls[i](x[..., i * s.kk:(i + 1) * s.kk])
        return y

def lin(w):
    return KLin(w)

class AttnIn(torch.nn.Module):
    def __init__(s, L):
        super().__init__()
        s.wq_a = lin(deq(f"layers.{L}.attn.wq_a"))
        s.wkv = lin(deq(f"layers.{L}.attn.wkv"))
        s.wq_b = lin(deq(f"layers.{L}.attn.wq_b"))
        s.register_buffer("qn", get(f"layers.{L}.attn.q_norm.weight").float().half())
    def forward(s, x):
        qa = s.wq_a(x) * 2.0**-WSHIFT
        kv = s.wkv(x) * 2.0**-WSHIFT
        # q_norm (eps 1e-20, nothing in FP16). Core AI's rms_norm composite: a hand-written x * rsqrt(mean(x^2)) after the
        # scaled product came out 4x off on the ANE (a constant folded wrongly), the composite is right (check_layer.py)
        if RMS == "composite":
            qr = torch.nn.functional.rms_norm(qa, (qa.shape[-1],), eps=0.0) * s.qn
        else:  # by hand, all on the ANE (the composite casts to FP32 and so runs on the GPU)
            qr = qa * torch.rsqrt(torch.mean(qa * qa, dim=-1, keepdim=True)) * s.qn
        q = s.wq_b(qr) * 2.0**-WSHIFT
        return qa, kv, q

class AttnOut(torch.nn.Module):
    def __init__(s, L):
        super().__init__()
        wa = deq(f"layers.{L}.attn.wo_a")  # [8 x 1024, 4096]
        s.ga = torch.nn.ModuleList([lin(wa[g * 1024:(g + 1) * 1024]) for g in range(8)])
        s.wo_b = lin(deq(f"layers.{L}.attn.wo_b"))
    def forward(s, o):
        S = o.shape[0]
        og = o.view(S, 8, 4096)
        low = torch.cat([s.ga[g](og[:, g, :]) for g in range(8)], dim=-1) * 2.0**-WSHIFT
        return s.wo_b(low) * 2.0**-WSHIFT

class Shared(torch.nn.Module):
    def __init__(s, L):
        super().__init__()
        s.w1 = lin(deq(f"layers.{L}.ffn.shared_experts.w1"))
        s.w3 = lin(deq(f"layers.{L}.ffn.shared_experts.w3"))
        s.w2 = lin(deq(f"layers.{L}.ffn.shared_experts.w2"))
    def forward(s, x):
        g = s.w1(x) * 2.0**-WSHIFT
        u = s.w3(x) * 2.0**-WSHIFT
        g = torch.clamp(g, max=10.0)
        mid = g * torch.sigmoid(g) * torch.clamp(u, -10.0, 10.0)
        return s.w2(mid) * 2.0**-WSHIFT

KINDS = {"attn_in": (AttnIn, 5120, ["x"], ["qa", "kv", "q"]),
         "attn_out": (AttnOut, 32768, ["o"], ["y"]),
         "shared": (Shared, 5120, ["x"], ["y"])}

def layers(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            x, y = part.split("-"); out += list(range(int(x), int(y) + 1))
        else:
            out.append(int(part))
    return out

def main():
    from coreai_torch import TorchConverter, get_decomp_table
    outdir = Path(a.out) / f"S{a.rows}-{a.wq}"
    outdir.mkdir(parents=True, exist_ok=True)
    for L in layers(a.layers):
        for kind in a.kinds.split(","):
            path = outdir / f"L{L}_{kind}.aimodel"
            if path.exists():
                continue
            t0 = time.time()
            cls, kin, inn, outn = KINDS[kind]
            m = cls(L).eval()
            x = torch.randn(a.rows, kin, dtype=torch.float16)
            ep = torch.export.export(m, args=(x,)).run_decompositions(get_decomp_table())
            conv = TorchConverter()
            try:
                conv = conv.add_exported_program(ep, input_names=inn, output_names=outn)
            except TypeError:
                conv = conv.add_exported_program(ep)
            prog = conv.to_coreai()
            if a.wq == "int8":
                from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
                from coreai_opt.coreai_utils.common import CompressionGranularity, DType
                prog = quantize_weights(prog, DType.INT8, granularity=CompressionGranularity.PER_CHANNEL)
            tmp = path.with_suffix(".tmp.aimodel")
            prog.save_asset(tmp)
            os.rename(tmp, path)
            print(f"L{L} {kind}: {time.time() - t0:.1f}s -> {path}", flush=True)
            del m, ep, prog

if __name__ == "__main__":
    main()
