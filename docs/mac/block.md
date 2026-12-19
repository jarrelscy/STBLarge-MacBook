# block: mHC, norms, router, shared expert, MoE sum, embedding and output head on Metal

Everything of a DeepSeek-V4.1-Flash-1214 layer that is not attention, routed-expert compute or Engram, for decode (1 row)
and verify (2 to 16 rows), plus the embedding and the output head. Files:

| File | What |
|---|---|
| `stbl/mac/block/block.h`, `block.mm` | The engine's interface (`stbl::mac::block`): `load`, `embed`, `attn_in`, `attn_out`, `router`, `guess`, `shared`, `combine`, `final_norm`, `head`, `has_screen`, `screened_ok`, `resident_bytes`, plus `fp8_input` and `screen_counts`. Exactly the functions of the engine's expected header (`engine/expected/block/block.h`). |
| `stbl/mac/block/kernels.h`, `kernels.mm` | The kernel-level API (`blk_*`): plain functions that encode into a `MTLComputeCommandEncoder` on `BlkBuf` (buffer + offset) arguments. Usable without the engine (the tests use it). |
| `stbl/mac/block/block.metal` | The kernels. Compiled at load from `stbl_mac_metal_sources` (`block/block.metal`) with `MTLMathModeSafe` and `#pragma METAL fp contract(off)`. |
| `stbl/mac/block/module.mk` | `MAC_SRCS += kernels.mm block.mm`, `MAC_METAL += block.metal`. |
| `stbl/mac/block/Makefile` | `test` (`test-synth`, `test-real`, `test-api`), `bench`. It builds core's shared copy and a one-entry `stbl_mac_metal_sources` of its own. |
| `tests/mac/block/` | `ref.h` (CPU references), `test_block.mm` (synthetic data, real shapes), `test_real.mm` (one layer + embedding + head from the checkpoint), `test_api.mm` (the engine interface, 40 real layers), `bench_block.mm`, `util.h`. |

## The step as the block module sees it (engine order)

```
embed                      h[j][0..3] = embed[tok_j] (BF16 -> FP32), pre_mix = (1,0,0,0)
for il in 0..39:
  attn_in(il)              mixes of h with hc_attn_* -> attn_pre, apost, acomb; xn = attn_norm(hc_pre(h, pre_mix)); xq
  [attn::forward reads xn (or xq), writes sub]
  attn_out(il)             res = hc_post(sub, h, apost, acomb);
                           mixes of res with hc_ffn_* -> pre_mix (next layer's), fpost, fcomb; xn = ffn_norm(hc_pre(res, attn_pre)); xq
  router(il)               Route.ids / w  (GPU top-6)
  guess(il + 1)            Route.guess    (layer il+1's router on this xn, interleaved by rank)
  shared(il)               acts.shared = Expert(xq)  (FP8 w1, w3, w2)
  [linear::routed writes acts.routed]
  combine(il)              y = bf16(sum routed (ascending expert id) + shared); h = hc_post(y, res, fpost, fcomb)
final_norm                 xn = norm(hc_pre(h, pre_mix))
head                       acts.top (screened, n <= 4) or acts.logits + acts.top (full)
```

The block's own state between calls (`pre_mix`, `attn_pre`, the halves' post / comb, `xq`) lives in the `Block` and is
rewritten by every forward. Nothing of it survives a forward, so rollback needs nothing from this module.

## Math, and where it comes from

The reference is the official `inference/model.py` and `kernel.py` in the checkpoint. The CUDA engine decides the
rounding points where the official code leaves them implicit: its activations are BF16, so `.to(bfloat16)` happens at
each module boundary. The CUDA engine (`stbl/ops/*.cu`, `models/deepseek_v41/*.cu`) keeps FP32 buffers holding
BF16-rounded values, and so does this module:

| Piece | Official | CUDA engine | Here |
|---|---|---|---|
| hc_mixes | `Block.hc_mixes`: `rsqrt(mean(x^2) + 1e-20)` over the flattened 4 x 5120 stream, `F.linear(x, hc_fn) * rsqrt`; `kernel.hc_split_sinkhorn` (pre = sigmoid + eps, post = 2 sigmoid, comb = softmax + eps, column normalisation, then 19 x (row, column)) | `ops/hc_mhc.cu(h)` | `blk_hc_dot` + `blk_hc_sinkhorn` / `blk_hc_finish`, the Sinkhorn by one simdgroup with shuffles in index order, as `hc_sinkhorn_warp` |
| hc_pre | `sum(pre * x, dim=2)` then BF16 | products rounded, added in j order, BF16 | same, no FMA |
| RMSNorm | `x * rsqrt(mean + eps)`, `weight * x`, BF16 | `bf16(w * (x * r))` | same |
| hc_post | `post * x + sum_i comb[i][j] * res[i]`, BF16 | i-sum in order, then post's product added | same |
| Gate | `sqrt(softplus(x . W))` FP32 (threshold 20), top 6 of score + bias, weights from the unbiased scores, `/ (sum + 1e-20)`, `* 1.5` | `top_k` on the host: ties to the lower index; the sum in rank order | on the GPU, the same rule (`blk_route_host` is the host copy) |
| Shared expert | `linear()`: `act_quant(x, 32, ue8m0)` (scale `2^ceil(log2(max(amax,1e-4)/448))`, E4M3 RNE), `fp8_gemm` (per-32 block sums times both scales, BF16 out); clamp up both ways and gate above at 10, `silu(g) * u`, BF16, again for w2 | `act_quant_fp8`, `gemv_fp8`, `swiglu` | `blk_act_quant`, `blk_linear_fp8`, the SwiGLU fused into the second act_quant |
| MoE sum | `y = 0 (fp32); y += expert_i(x)` for i ascending; `y += shared`; BF16 | `k_moe_sum`: rank order, then shared, BF16 | ascending expert id, as the official (`STBL_MAC_MOE_SUM=rank`: rank order, as the CUDA engine) |
| Embedding | `F.embedding`, repeated to 4 copies; `pre_mix` one-hot | `k_embed` | `blk_embed` |
| Head | final `hc_pre(h, pre_mix)`, `norm`, `F.linear(x.float(), head)` FP32 | `stbl_gemv_bf16` / the FP8 screen (`core/head_screen.cu`, `ops/head_screen.cu`) | `blk_head_logits` / `blk_head_screen` |

`noaux_tc` here has no grouping: the official `Gate.forward` takes the top 6 of 384 directly, and so does the CUDA engine.
`n_group` and `topk_group` are 1. The VL bias (`gate.bias_vl`, image tokens) is not loaded: text only, like the Mac
engine.

## Accuracy: what is tested, against what, with which tolerance

`make -C stbl/mac/block test` runs three binaries. Every check also runs at n = 1 and n = 16, and a row's result must be
the same bit for bit in both: no kernel's arithmetic for a row depends on the other rows.

Synthetic data at the model's shapes (`test_block`, about 4 s):

- **Bit for bit** against FP32 mirrors of the official order of operations: embedding, hc_pre (t), hc_post, the MoE sum
  plus hc_post, act_quant (to E4M3 and back), the SwiGLU + act_quant (0 differences; tolerance 1e-4 of values, one E4M3
  step, for a device `exp` an ulp off the host's), the router's ids and weights from the GPU's scores, argmax, top-1/8/64,
  the head screen's result against the full head's argmax (index and value bits).
- **Against FP64 within a stated bound**: the 24 mixes and the Sinkhorn (pre / post / comb within 1e-5 absolute; measured
  2e-7). The router's scores stay within the FP32 dot product's rounding bound gamma(m) * sum |w x| propagated through
  sqrt(softplus), plus 4 ulp (measured: 0.001 to 0.009 of the bound). The shared expert's three projections stay within
  gamma * sum |w x| + half a BF16 step (measured 0.95 to 0.99 of the bound, which the BF16 rounding dominates). The head's
  logits stay within gamma(165) * sum |w x| (measured 0.002 of it).
- **The norm** (FP32 sum of squares against the FP64 one): equal, or one BF16 step apart on fewer than 1% of values
  (measured 0 to 2 of 5120).
- **Ties**: experts with identical gate rows (identical scores, bit for bit) and equal bias come out lowest index first.
  Head rows copied to 3 indices give the lowest.
- **Layouts**: the router with 8-slot rows (the engine's `Route`) equals 6-slot rows; the combine with 8-slot rows equals
  6-slot rows; `as_given` order; guesses equal the host's `interleave_topk`.

The checkpoint's tensors (`test_real`, layer 1 + embedding + norm + head) run the same checks on real values. The
measured values were: mixes 1.7e-7 against FP64; router selection equal to the FP64 scores' on all 16 rows, the smallest
6th-to-7th key gap being 1.06e-3; the shared expert 0.986 / 0.989 of its bound; head logits 0.002 of their bound;
screened head equal to the full argmax.

The engine interface (`test_api`, all 40 layers loaded, 5.07 GB in 1.1 s from the page cache). The attention's and the
routed experts' outputs are zeros here, since they belong to other modules:

- Every layer's router ids (rank order) equal the top 6 of the FP64 scores on the GPU's own xn, with a smallest gap of
  1.9e-4. Its weights are within 1e-5 of FP64. Every layer's guesses equal the FP64 `interleave_topk` of the next
  layer's router.
- Screened head = full head (token and logit bits); `acts.top` = argmax of `acts.logits`; an n = 1 forward = row 0 of an
  n = 4 forward, bit for bit.

### The head screen's exactness argument

The screen is the CUDA engine's STBL_HEAD_SCREEN. Each head row has an FP8 copy q: E4M3, with one UE8M0 scale per 32
values of the row (finer than the CUDA engine's 32 x 32 tiles). Each row also has a bound cb >= |w - q| + gamma(|w| +
|q|), where gamma = m u / (1 - m u) with m = k/32 + 42 = 202. That m covers the longest rounding chain of either kernel:
the BF16 GEMV has 160 FMAs per lane plus 5 simd_sum levels, and the FP8 one has 32 + 5 + 5. cb is computed in FP32 with
a 1e-3 margin, which covers its own rounding.

The screen then works per position. z_r = q_r . x. L = max_r (z_r - cb_r |x|), rounded down. The candidates are the rows
with z_r + cb_r |x| >= L, rounded up, each margin including 1e-30 for flushed subnormals. The candidates are re-scored
with `dot_bf16_row`. That is the same per-row arithmetic as `blk_gemv_bf16`, so the values are bit for bit those of the
full head. The true argmax is always a candidate, so the result is the full head's argmax, ties to the lower row.

The candidate list holds every row (cap = vocab), so no count needs a second pass. On real decode states the count is
what decides whether the screen pays, and that is still to be measured with real attention (see "Not done").

## Timings (GPU, per call)

`make bench`: `reps` calls back to back in one serial encoder, the best of 15 command buffers, and the per-cell minimum
over 4 runs of the bench. Weight-heavy calls rotate over copies of their weights larger than the GPU's caches: 40
layers' mHC and gate matrices, and 8 shared experts (283 MB). The GPU and memory were shared with other agents' jobs
during every run, including the ref module's CPU reference at 400% CPU on mmapped weights. Single runs varied up to 10x,
so these are the minima seen.

| function \ rows (us) | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| embed | 1.0 | 1.0 | 1.1 | 1.3 | 1.8 |
| hc_mixes (24 x 20480 dots + Sinkhorn), 2 dispatches | 9.9 | 10.8 | 12.8 | 17.0 | 27.6 |
| hc_pre + rms_norm | 6.6 | 6.7 | 6.8 | 6.9 | 6.9 |
| **hc_front** (mixes + hc_pre + norm, 2 dispatches) | 11.3 | 11.4 | 13.4 | 18.8 | 30.2 |
| **hc_front + FP8 copy of xn** | 10.6 | 11.1 | 13.4 | 18.8 | 29.8 |
| hc_post | 1.6 | 1.5 | 1.7 | 1.9 | 2.6 |
| **MoE sum + hc_post** (6 routed + shared) | 4.3 | 4.3 | 4.5 | 7.1 | 11.2 |
| **router** (BF16 384 x 5120, sqrtsoftplus, top 6) | 16.0 | 16.8 | 17.9 | 21.7 | 30.1 |
| **shared expert** (FP8 w1+w3, SwiGLU+quant, w2) | 79.0 | 81.4 | 116.3 | 195.2 | 414.9 |
| of which w1 + w3 (one dispatch, 23.6 MB) | 48.0 | 52.0 | 73.1 | 124.9 | 281.6 |
| of which w2 (11.8 MB) | 25.0 | 29.1 | 46.8 | 77.0 | 147.4 |
| **final hc_pre + norm** | 7.1 | 7.2 | 7.3 | 7.0 | 7.0 |
| **head logits** (BF16 129280 x 5120, 1.32 GB) | 2519 | 2657 | 2423 | 3128 | 6181 |
| argmax over 129,280 | 6.0 | 7.1 | 9.0 | 12.6 | 18.2 |
| top-64 over 129,280 | 176 | 205 | 251 | 361 | 596 |
| **head screen**, peaked x (1 candidate) | 1252 | 1295 | 1899 | 5797 | 15276 |
| head screen, flat x, kernel API's default cap 4096 exceeded (every row) | 3903 | 4631 | 6599 | 13367 | 30231 |
| **one layer** (attn_in, hc_post, ffn front, router, shared, combine): serial encoder | 140 | | | | 600 |
| one layer, concurrent encoder (router and shared expert overlap) | 128.5 | | | | 660 |
| one layer, unfused (hc_mixes + hc_pre_norm separately, 14 dispatches) | 157 | | | | 680 |

At n = 1 this is 40 x 140 us = 5.6 ms of block work per forward (5.1 ms concurrent), plus the head: 1.25 ms screened when
the candidates are few, 2.5 ms full.

Real weights, the whole block part of a forward in one command buffer (`test_api`: 40 layers of attn_in, attn_out,
router, guess, shared, combine, then final_norm and head; contended GPU): n = 1: 8.9 to 9.5 ms with the screened head, 8.4 to 10.0 ms with the full head; n = 4: 11.8 to 14.1 / 10.6 to 11.5 ms; n = 8 (full head either way): 16.2 to 17.0 ms (the range over runs; the stand-in hidden gives 37,500 candidates, so the screen saves nothing here).

What the numbers say:

- At n = 1 the layer is latency-bound. Its weights are 43.3 MB (shared expert 35.4, mHC 3.9, gate 3.9), which is 80 to
  90 us at full bandwidth, but it takes about 135 us in 11 dispatches. In a concurrent encoder, where the router and the
  shared expert overlap, it takes about 121 us. The fusions done so far: hc_mixes + hc_pre + norm (+ act_quant) in 2
  dispatches instead of 4, the shared expert's act_quant taken from the norm, and the MoE sum fused into hc_post.
- The weight-heavy kernels at n = 1 are near bandwidth: the shared expert at about 500 GB/s with its weights not in
  cache, and the full head at about 560 GB/s. The screen reads 0.68 GB instead of 1.32 GB.
- From 4 rows up, the FP8 and BF16 GEMVs (shared expert, head, screen's FP8 pass) are limited by re-reading x per weight
  row, not by bandwidth. Sharing x loads over 2 or 4 rows per simdgroup was tried for the BF16 GEMV and was slower
  (register pressure). This needs simdgroup-matrix kernels: see Requests.

## Resident bytes

| What | Bytes |
|---|---|
| Per layer: hc_attn_fn + hc_ffn_fn (FP32 24 x 20480 each) | 3.93 MB |
| Per layer: gate (BF16 384 x 5120) + bias | 3.93 MB |
| Per layer: shared expert (FP8 w1, w3, w2 + scales) | 35.42 MB |
| Per layer: norms, hc scales / bases | 0.02 MB |
| **40 layers** | **1.73 GB** |
| embed.weight (BF16 129280 x 5120) | 1.32 GB |
| head.weight (BF16) | 1.32 GB |
| head screening copy (E4M3 + 1x32 UE8M0 + bound) | 0.68 GB |
| scratch (8 positions) | about 0.01 GB |
| **Total** (`resident_bytes`, measured) | **5.07 GB** |

The embedding needs only one 10 KB row per token. Mapping the shard without copying (core's `ctx_wrap` over
`map_shard`) would take 1.3 GB out of the count, if Metal does not wire the whole range. Not tried.

## Not done

- **The screen's payoff on real decode states.** With zeros standing in for the attention and the routed experts, the
  final hidden gives flat logits and about 37,500 candidates out of 129,280. At that count the screen costs about the
  same as the full head. On a real model's confident tokens the count should be small, as it is on the synthetic
  "peaked" rows, where it is 1. The engine should log `screen_counts` on real prompts. If counts are large, an MXFP6 copy
  (the CUDA engine's STBL_HEAD_MX6) tightens the bound at 0.99 GB read instead of 0.68.
- **Multi-row (verify) speed** of the FP8 and BF16 GEMVs. See above.
- **The VL routing bias** (`bias_vl`) for image tokens. The router takes one bias for all rows.
- **DSpark's blocks** (mtp.0..2) have the same hc, norm, gate and shared-expert tensors, with 128 experts and top 3. The
  kernels cover that (`BlkCfg.experts` / `topk`). `block::load` loads only the 40 main layers. dspark can make its own
  `BlkKernels` with that config, or ask for a `load_mtp`.
- Bit-exactness of the 20 Sinkhorn iterations against the official tilelang kernel: the order of operations is the same
  and it is checked against FP64 (2e-7), but the official kernel has not been run here (no CUDA).

## Requests to other modules

- **engine**:
  - `combine` adds the routed outputs in ascending expert id, the official `MoE.forward` order. That is bit for bit the
    reference's, given the same expert outputs. The engine's doc says rank order, the CUDA engine's; `STBL_MAC_MOE_SUM=rank`
    gives that.
  - `head(full=false)` is screened only for n <= 4 and uses the full head above. `screened_ok` is always true, because
    every candidate count is handled on the GPU in the same pass.
  - `guess` with `il_next` past the last layer writes count 0 from the host at encode time.
  - In a concurrent encoder, put a barrier before each call that reads an earlier call's output. `router` and `shared`
    both read only `xn` / `fp8_input`, so they can overlap. Measured: a layer takes 121 us against 135 us serial.
- **attn**: `block::fp8_input(b)` after `attn_in` is `act_quant(acts.xn)` per 32, exactly the official `linear()`'s FP8
  input for wq_a and wkv. It saves the attention its own quantize dispatch.
- **linear / experts**: the same buffer after `attn_out` is the routed experts' FP8 input (the official `linear()`
  quantizes x to FP8 before `fp4_gemm`). `blk_linear_fp8` (kernels.h) is the one function to replace with your FP8 GEMV
  for the shared expert. At 4 to 16 rows mine is 2 to 7 times slower than at one row, and a simdgroup-matrix kernel
  should fix that. The same applies to the BF16 head and router GEMVs, but the head's row arithmetic must stay
  `dot_bf16_row`'s for the screen to stay exact: change both together.
- **dspark**: `BlkCfg{experts = 128, topk = 3}` gives the drafter's router. `blk_hc_front`, `blk_shared_expert` and
  `blk_moe_combine_post` take the mtp blocks' tensors unchanged.
- **core**: nothing needed. The module uses `ctx_alloc`, `step_encoder` and `st::Model::read`.
