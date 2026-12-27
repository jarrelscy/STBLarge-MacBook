"""MIL text and weight blobs of DeepSeek-V4.1-Flash's dense projections for the private ANE route
(STBL_MAC_ANE_BACKEND=private, docs/mac/ane.md "Private route").

The same 3 x 40 programs as convert_dsv41.py (attn_in, attn_out, shared; see there), with the same arithmetic: weights the
checkpoint's FP8 x UE8M0 values dequantized to FP16 (no scaling), K split in pieces of at most 2,048 summed in FP16 in the
same order, the hand-written q_norm, the shared expert's clamps. Written as MIL text for _ANEInMemoryModel instead of a
Core AI model:

  OUT/L<L>/model.mil           the layer's program: three functions (procedures) attn_in, attn_out, shared
  OUT/L<L>/weights/weight.bin  its weights (one constant per K piece: slicing one big constant blows the program up)
One program per layer, not per kind: a process can load 119 programs at most ("no ANE resources" for the 120th).
Inputs / outputs: attn_in x -> qa, kv, q; attn_out o -> ao; shared xs -> sy (names are unique across the functions).

I/O are row-major [S, C] FP16, the engine's chunk buffers. --layout lin (the default): rank-2 [S, C] tensors and linear
ops; rm: [1, 1, S, C] I/O transposed to the ANE's [1, C, 1, S] for conv ops and back; cm: [1, C, 1, S] I/O, no
transposes (wrong layout for the engine, for measuring only).

  ~/venvs/coreai/bin/python scripts/ane/convert_dsv41_mil.py [--layers 0-39] [--rows 512] [--out DIR]
Never writes under ~/models.
"""
import argparse, json, os, struct, time
import numpy as np
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
ap.add_argument("--layers", default="0-39")
ap.add_argument("--rows", type=int, default=512)
ap.add_argument("--kinds", default="attn_in,attn_out,shared")
ap.add_argument("--layout", default="lin", choices=["lin", "rm", "cm"])
ap.add_argument("--kpiece", type=int, default=2048)
ap.add_argument("--out", default=None, help="default ~/models-ane/dsv41/S<rows>-fp16-mil")
a = ap.parse_args()
OUT = a.out or os.path.expanduser(f"~/models-ane/dsv41/S{a.rows}-fp16-mil" + ("" if a.layout == "lin" else "-" + a.layout))
assert not os.path.realpath(OUT).startswith(os.path.realpath(os.path.expanduser("~/models")) + "/"), "never under ~/models"
S = a.rows
LIN = a.layout == "lin"
def sh(c):
    """an activation of c channels: [S, c] (lin) or [1, c, 1, S]"""
    return [S, c] if LIN else [1, c, 1, S]
CAX = 1  # the channel axis in both

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
_files = {}
def get(k):
    f = idx[k]
    if f not in _files:
        _files[f] = safe_open(os.path.join(a.model, f), "pt")
    return _files[f].get_tensor(k)

def deq(name):
    """FP8 E4M3 weight x UE8M0 32x32 block scales -> FP32 (exact); as convert_dsv41.deq."""
    w = get(name + ".weight").float()
    s = get(name + ".scale").float()
    s = s.repeat_interleave(32, 0).repeat_interleave(32, 1)[: w.shape[0], : w.shape[1]]
    return w * s

def pieces(k):
    """convert_dsv41.KLin's split of K."""
    p = -(-k // a.kpiece)
    while k % p or (k // p) % 32:
        p += 1
    return p, k // p

class Prog:
    """One MIL program and its weight blob (the format of ~/src/ane-mx-probe/src/gen.py)."""
    def __init__(s):
        s.lines, s.blobs, s.n, s.funcs = [], [], 0, []
    def name(s, p="v"):
        s.n += 1
        return f"{p}{s.n}"
    def op(s, shape, expr, nm=None, dt="fp16"):
        nm = nm or s.name()
        sh = ", ".join(map(str, shape))
        s.lines.append(f'tensor<{dt}, [{sh}]> {nm} = {expr}[name = string("{nm}")];')
        return nm
    def ints(s, vals):
        nm = s.name("c")
        s.lines.append(f'tensor<int32, [{len(vals)}]> {nm} = const()[name = string("{nm}"), val = tensor<int32, [{len(vals)}]>([{", ".join(map(str, vals))}])];')
        return nm
    def scalar(s, dt, val):
        nm = s.name("c")
        s.lines.append(f'{dt} {nm} = const()[name = string("{nm}"), val = {dt}({val})];')
        return nm
    def const(s, arr):
        """an FP16 constant from the blob"""
        arr = np.ascontiguousarray(arr.astype(np.float16))
        s.blobs.append(arr.tobytes())
        nm = s.name("w")
        sh = ", ".join(map(str, arr.shape))
        s.lines.append(f'tensor<fp16, [{sh}]> {nm} = const()[name = string("{nm}"), val = tensor<fp16, [{sh}]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(@B{len(s.blobs) - 1}@)))];')
        return nm
    # [1, C, 1, S] ops
    def slice_c(s, x, c0, c1):
        if LIN:
            return s.op(sh(c1 - c0), f"slice_by_index(x = {x}, begin = {s.ints([0, c0])}, end = {s.ints([S, c1])})")
        return s.op(sh(c1 - c0), f"slice_by_index(x = {x}, begin = {s.ints([0, c0, 0, 0])}, end = {s.ints([1, c1, 1, S])})")
    def lin(s, x, w):
        """y = x W^T, W [N, K] (FP32 torch), K in pieces summed in order (convert_dsv41.KLin)"""
        n, k = w.shape
        p, kk = pieces(k)
        acc = None
        for i in range(p):
            wi = s.const(w[:, i * kk:(i + 1) * kk].half().numpy().reshape((n, kk) if LIN else (n, kk, 1, 1)))
            xi = x if p == 1 else s.slice_c(x, i * kk, (i + 1) * kk)
            if LIN:
                y = s.op(sh(n), f"linear(x = {xi}, weight = {wi})")
            else:
                y = s.op(sh(n), f"conv(dilations = {s.cv['dl']}, groups = {s.cv['gr']}, pad = {s.cv['pd']}, pad_type = {s.cv['pt']}, strides = {s.cv['st']}, weight = {wi}, x = {xi})")
            acc = y if acc is None else s.op(sh(n), f"add(x = {acc}, y = {y})")
        return acc
    def endfunc(s, fname, ins, outs):
        """the lines so far are function fname; ins / outs: [(name, channels)]"""
        if LIN:
            sig = ", ".join(f"tensor<fp16, [{S}, {c}]> {n}" for n, c in ins)
        elif a.layout == "rm":
            sig = ", ".join(f"tensor<fp16, [1, 1, {S}, {c}]> {n}_rm" for n, c in ins)
        else:
            sig = ", ".join(f"tensor<fp16, [1, {c}, 1, {S}]> {n}" for n, c in ins)
        s.funcs.append((fname, sig, s.lines, outs))
        s.lines = []
    def write(s, path):
        hdr = bytearray(struct.pack("<II", len(s.blobs), 2) + b"\0" * 56)
        offs, body = [], bytearray()
        for b in s.blobs:
            meta = len(hdr) + len(body)
            offs.append(meta)
            body += struct.pack("<IIQQQ", 0xDEADBEEF, 1, len(b), meta + 64, 0) + b"\0" * 32
            body += b + b"\0" * ((-len(b)) % 64)
        fs = []
        for fname, sig, lines, outs in s.funcs:
            text = "\n".join("        " + l for l in lines)
            fs.append(f"    func {fname}<ios18>({sig}) {{\n{text}\n    }} -> ({', '.join(n for n, _ in outs)});\n")
        text = "".join(fs)
        for i, o in enumerate(offs):
            text = text.replace(f"@B{i}@", str(o), 1)
        mil = ('program(1.3)\n'
               '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, '
               '{"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]\n{\n'
               f"{text}}}\n")
        tmp = path + ".tmp"
        os.makedirs(tmp + "/weights", exist_ok=True)
        with open(tmp + "/weights/weight.bin", "wb") as f:
            f.write(hdr), f.write(body)
        open(tmp + "/model.mil", "w").write(mil)
        os.rename(tmp, path)

def start(p, ins):
    if LIN:
        return
    p.cv = {k: p.name(k) for k in ("pt", "st", "pd", "dl", "gr")}  # conv's parameters (names unique in the program)
    c = p.cv
    p.lines += [f'string {c["pt"]} = const()[name = string("{c["pt"]}"), val = string("valid")];',
                f'tensor<int32, [2]> {c["st"]} = const()[name = string("{c["st"]}"), val = tensor<int32, [2]>([1, 1])];',
                f'tensor<int32, [4]> {c["pd"]} = const()[name = string("{c["pd"]}"), val = tensor<int32, [4]>([0, 0, 0, 0])];',
                f'tensor<int32, [2]> {c["dl"]} = const()[name = string("{c["dl"]}"), val = tensor<int32, [2]>([1, 1])];',
                f'int32 {c["gr"]} = const()[name = string("{c["gr"]}"), val = int32(1)];']
    if a.layout == "rm":  # [1, 1, S, C] -> [1, C, 1, S]
        pin = p.ints([0, 3, 1, 2])
        for n, c in ins:
            p.op([1, c, 1, S], f"transpose(perm = {pin}, x = {n}_rm)", nm=n)

def finish(p, y, n, c):
    """the output y [1, c, 1, S] as n"""
    if LIN:  # the op that makes y is the output: renamed (no copy)
        import re
        p.lines = [re.sub(rf"\b{y}\b", n, l) for l in p.lines]
    elif a.layout == "rm":
        p.op([1, 1, S, c], f"transpose(perm = {p.ints([0, 2, 3, 1])}, x = {y})", nm=n)
    else:
        p.op([1, c, 1, S], f"identity(x = {y})", nm=n)

def attn_in(p, L):
    start(p, [("x", 5120)])
    qa = p.lin("x", deq(f"layers.{L}.attn.wq_a"))
    kv = p.lin("x", deq(f"layers.{L}.attn.wkv"))
    qn = get(f"layers.{L}.attn.q_norm.weight").float().half().numpy()
    # qr = qa * rsqrt(mean(qa * qa)) * qn (convert_dsv41 RMS=hand)
    sq = p.op(sh(1280), f"mul(x = {qa}, y = {qa})")
    ms = p.op(sh(1), f"reduce_mean(x = {sq}, axes = {p.ints([CAX])}, keep_dims = {p.scalar('bool', 'true')})")
    rs = p.op(sh(1), f"rsqrt(x = {ms}, epsilon = {p.scalar('fp16', '0x0p+0')})")
    t = p.op(sh(1280), f"mul(x = {qa}, y = {rs})")
    qr = p.op(sh(1280), f"mul(x = {t}, y = {p.const(qn.reshape((1, 1280) if LIN else (1, 1280, 1, 1)))})")
    q = p.lin(qr, deq(f"layers.{L}.attn.wq_b"))
    finish(p, qa, "qa", 1280), finish(p, kv, "kv", 512), finish(p, q, "q", 32768)
    p.endfunc("attn_in", [("x", 5120)], [("qa", 1280), ("kv", 512), ("q", 32768)])

def attn_out(p, L):
    start(p, [("o", 32768)])
    wa = deq(f"layers.{L}.attn.wo_a")  # [8 x 1024, 4096]
    gs = [p.lin(p.slice_c("o", g * 4096, (g + 1) * 4096), wa[g * 1024:(g + 1) * 1024]) for g in range(8)]
    low = p.op(sh(8192), f"concat(values = ({', '.join(gs)}), axis = {p.scalar('int32', 1)}, interleave = {p.scalar('bool', 'false')})")
    y = p.lin(low, deq(f"layers.{L}.attn.wo_b"))
    finish(p, y, "ao", 5120)
    p.endfunc("attn_out", [("o", 32768)], [("ao", 5120)])

def shared(p, L):
    start(p, [("xs", 5120)])
    w1 = deq(f"layers.{L}.ffn.shared_experts.w1")
    g = p.lin("xs", w1)
    u = p.lin("xs", deq(f"layers.{L}.ffn.shared_experts.w3"))
    F = w1.shape[0]
    g = p.op(sh(F), f"minimum(x = {g}, y = {p.scalar('fp16', '0x1.4p+3')})")  # clamp(max=10)
    u = p.op(sh(F), f"clip(x = {u}, alpha = {p.scalar('fp16', '-0x1.4p+3')}, beta = {p.scalar('fp16', '0x1.4p+3')})")
    sg = p.op(sh(F), f"sigmoid(x = {g})")
    si = p.op(sh(F), f"mul(x = {g}, y = {sg})")
    mid = p.op(sh(F), f"mul(x = {si}, y = {u})")
    y = p.lin(mid, deq(f"layers.{L}.ffn.shared_experts.w2"))
    finish(p, y, "sy", 5120)
    p.endfunc("shared", [("xs", 5120)], [("sy", 5120)])

KINDS = {"attn_in": attn_in, "attn_out": attn_out, "shared": shared}

def layers(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            x, y = part.split("-"); out += list(range(int(x), int(y) + 1))
        else:
            out.append(int(part))
    return out

def main():
    os.makedirs(OUT, exist_ok=True)
    for L in layers(a.layers):
        path = os.path.join(OUT, f"L{L}")
        if os.path.exists(path + "/model.mil") and os.path.exists(path + "/weights/weight.bin"):
            continue
        t0 = time.time()
        p = Prog()
        for kind in a.kinds.split(","):
            KINDS[kind](p, L)
        p.write(path)
        print(f"L{L}: {time.time() - t0:.1f}s -> {path}", flush=True)

if __name__ == "__main__":
    with torch.no_grad():
        main()
