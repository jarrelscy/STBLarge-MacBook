# ane: the Apple Neural Engine in the Mac prefill (opt-in)

The prefill can run the attention's dense projections and the shared expert on the Neural Engine (ANE), through Core AI
(macOS 27), while the GPU runs the attention itself, the routed experts and everything else. The two overlap. It is off
by default. Without `STBL_MAC_ANE=1` the engine is bit-identical to `mac-dsv41` (no code path changes).

Result on the M5 Max (90 GiB cap, prompt lbv2-66f39aa7, 15,834 tokens; lbv2-66fcf2f2, 22,435 tokens):

| | prefill tok/s 15.8K | 22.4K | chip J / prefill token (macmon) | above idle |
|---|---|---|---|---|
| exact (default) | 285-289 | 288 | 0.209 | 0.148-0.154 |
| ANE (`STBL_MAC_ANE=1`) | 389-401 | 381 | 0.139-0.143 | 0.088-0.112 |

So about +38% prefill speed and about -33% chip energy per prefill token. Decode does not use the ANE. Decode after an
ANE prefill ran at 16.5-16.7 tok/s against 17.3-17.4 for the default. The generated text differs, and so does the
drafter's acceptance (2.1-2.2 vs 2.4-2.9 tokens a pass). The verify passes themselves were not slower (116-120 vs
125-156 ms). So the gap comes from the content, not from the 15 GB of wired ANE models. Decode energy: 2.85-3.06 vs
2.56-2.66 chip J/token, for the same reason.

Default path: with `STBL_MAC_ANE` unset, 64 generated tokens and their top-1 match a build of the branch base
(462df10) exactly on lbv2-66fcf2f2.
Chip = CPU + GPU + ANE + DRAM power from IOReport. The ANE itself draws only 2.6-3.1 W on average.

## Use

```
make -C stbl/mac                       # also builds stbl/libstbl_ane.dylib (the Swift bridge) when the SDK has CoreAI
~/venvs/coreai/bin/python scripts/ane/convert_dsv41.py --layers 0-39      # ~45 s, ~12.4 GB, ~/models-ane/dsv41/S512-fp16
STBL_MAC_ANE=1 <engine...>
```

| Env | Meaning |
|---|---|
| `STBL_MAC_ANE=1` | Turn the ANE prefill on. Loading fails loudly if the models are missing. |
| `STBL_MAC_ANE_DIR` | Model folder (default `~/models-ane/dsv41/S512-fp16`). |
| `STBL_MAC_ANE_ROWS` | Rows per ANE call; must match the converted models (default 512). |
| `STBL_MAC_ANE_WOB=gpu` | Trial: `wo_b` on the GPU (pf_gemm, BF16 input), encoded with the attention two chunks later; the ANE runs `attn_oa` (wo_a only; convert with `--kinds attn_oa`). 389-409 vs 397-401 tok/s: within noise, and the logits are a little further from the exact path. Not recommended. |
| `STBL_MAC_ANE_LIB` | Path of `libstbl_ane.dylib` (default: next to `libstbl.dylib`). |
| `STBL_MAC_PREFILL_DUMP=f` | Measuring: append the logits of every 32nd prompt position (`_STRIDE` to change) to `f`, for `scripts/ane/compare_logits.py`. |

The first load of a new model set compiles it (~130 s for 120 programs). Core AI caches the result; later loads take
about 2-30 s.

## What runs where

Per layer and per pass of up to 4096 rows, in chunks of 512 rows:

| ANE program (per layer) | Content |
|---|---|
| `attn_in` | `qa = wq_a x`, `kv = wkv x`, `q = wq_b(rms_norm(qa) * q_norm)` |
| `attn_out` | `y = wo_b(wo_a o)` (wo_a in its 8 groups) |
| `shared` | the shared expert, `w2(silu(clamp(w1 x)) * clamp(w3 x))` |

The GPU runs the mHC front, the compressor and indexer (BF16), the attention core, the FFN front and router, the
routed experts and the combine. The pipeline per layer:

1. GPU: mHC front for the pass, convert to FP16 per chunk.
2. ANE `attn_in(c+1)` while the GPU runs the attention of chunk c (its FP8 projections are swapped for copies of the ANE
   outputs via the `attn_set_gemm` hook). Then ANE `attn_out(c)` when the GPU's chunk is done.
3. GPU: FFN front and router. ANE: `shared` for every chunk, overlapped with the GPU's routed experts.

Code: `stbl/mac/ane/` (Swift bridge `ane_bridge.swift` -> `libstbl_ane.dylib`, loaded with dlopen by `ane.mm`),
`stbl/mac/prefill/pf_ane.{h,mm}` (models, buffers, the worker thread), `prefill.mm` (the `if (ane)` branches).

Weights are the checkpoint's FP8 E4M3 x UE8M0 values dequantized to FP16. This is exact for normal values. The
activations are FP16 (the exact path quantizes them to FP8 per 32). Against an FP32 reference the ANE layer outputs
are about 10x closer than the exact path's own (2-6e-4 vs 2-4e-2 relative).

## Quality

Logits of every 32nd position of the 15.8K prompt (495 positions), compared with the default path. The
`STBL_MAC_PREFILL_MM=1` trial (exact-class arithmetic, another summation order) is the noise floor:

| vs default | top-1 agree | other top-1 in ref top-5 | median max\|dlogit\| | KL median | KL p99 |
|---|---|---|---|---|---|
| MM trial (noise floor) | 93.1% | 99.6% | 2.31 | 7.5e-3 | 0.22 |
| ANE FP16 | 93.1% | 99.6% | 2.37 | 7.8e-3 | 0.50 |
| ANE + wo_b on GPU | 92.5% | 99.6% | 2.58 | 9.1e-3 | 0.42 |
| ANE INT8 weights | 93.9% | 99.6% | 2.29 | 7.4e-3 | 0.16 (one position max\|d\| 96) |

The ANE path is at the noise floor of a reordered exact sum. Flips happen at near ties (median reference margin 0.12).
Generated answers (256-384 tokens after the prompt) read correctly and say the same things; the texts diverge in
wording after a few dozen tokens, as the MM trial does.

## ANE limits found (M5 Max, macOS 27.2)

- **Throughput.** FP16 matmul about 10 TFLOPS. With K >= 4096 it drops to 5-7 TFLOPS. Splitting K into pieces of 2048
  or less and summing the partial products gives 12-15 TFLOPS. Layout (linear, conv, transposed) does not matter.
- **Power.** 5-10 W when busy, against 100-125 W for the GPU on the same matmul: about 1.3-1.6 TFLOPS/W vs 0.42.
- **Weights dtypes.** Per-channel INT8 works (15.6 TFLOPS, half the size). Per-block INT8 gives wrong results on the
  ANE (correct on CPU). FP8 is not supported: it silently falls back to the GPU. FP4 fails to compile ("Invalid palette
  information").
- **FP16 subnormals.** The ANE flushes subnormal weights to zero (~0.2% of this checkpoint's weights, all tiny).
  Scaling the weights up by 2^6 keeps them, but it overflowed FP16 in some products on a real prompt (NaN logits at 4
  positions). The models use no scaling.
- **Latency.** At least 0.23-0.25 ms per call.
- **Call cost and buffer size.** A call on views into a large MTLBuffer is slower than on a buffer of the view's size
  (attn_in 3.7 -> 5.2 ms with 8x larger buffers). The engine uses one buffer per 512-row chunk; this alone took the
  prefill from 350 to 400 tok/s.
- **Op placement.** `torch.nn.functional.rms_norm` (FP32 internally) is placed partly off the ANE: attn_in then took
  14 ms instead of 4 ms when the GPU was busy with compute. A hand-written `x * rsqrt(mean(x^2))` stays on the ANE.
  Core AI's compute-plan tool reports "GPU" for every op even when the power trace shows the ANE doing the work: trust
  macmon instead.
- **Concurrency.** ANE work and a bandwidth-bound GPU kernel run side by side with no slowdown.
- **Memory.** The 120 models (12.4 GB FP16) wire about 15 GB while loaded. Loading them logs two "no ANE resources
  (transient; retry)" errors. All programs still run on the ANE (power traces and timings). Loading one layer's 3 models
  on demand takes about 1.6 s (cached), too slow to swap layers in a prefill.
- **Compile.** First load of a model about 1 s each, then cached (0.1-0.45 s).

## Dead ends

- **Decode.** At 4 rows a call, attn_in takes 0.86 ms and attn_out 1.17 ms on the ANE: about 2.6 ms a layer with the
  shared expert, about 105 ms a pass for the dense part alone. That is weight bandwidth (FP16, ~125 GB/s), against
  ~120 ms for a whole verify pass on the GPU today. The ANE would make decode slower.
- **DSpark drafter on the ANE.** The drafter has its own 128-expert MoE and the 129K-row head; drafting is ~12 ms of a
  ~130 ms pass. Not worth it.
- **Routed experts on the ANE.** They are FP4; the ANE has no FP4, and FP16 copies would be 4x the size.
- **INT8 weights.** Half the size, but no faster once K is split, a little slower in the engine (345 vs 400 tok/s),
  and one position had a large logit error. Kept as `--wq int8` in the converter only.

## Tools

- `scripts/ane/convert_dsv41.py` (converter), `check_layer.py` (layer vs FP32/exact references), `compare_logits.py`,
  `energy.py` (macmon around a bench run, J/token per window), `micro_*.py` (microbenchmarks).
- `tests/mac/ane/test_bridge.mm` (correctness, latency, GPU concurrency), `test_contend.mm` (call times beside GPU
  load; `BIG=k` for the buffer-size effect), `test_mem.mm`, `test_window.mm`.

## Next

- The routed experts (~14.6 s of the 39 s on the GPU) and the attention core are now the limit; the ANE has spare time
  in the FFN phase.
- The GPU is now the limit: dense 15-18 s plus routed experts 14.6-15.5 s of a 39 s prefill. Moving more work to the
  ANE needs ops it does not have yet in this path: the BF16 compressor and indexer projections (FP16 copies, not exact)
  are the next candidates.
- Wired memory: the 15 GB of ANE models count against the machine. With the 90 GiB cap this did not slow decode, but a
  larger cap would collide with them. Freeing them after a prefill is not practical (1.6 s a layer to load again).
