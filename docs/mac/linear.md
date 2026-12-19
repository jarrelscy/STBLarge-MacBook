# linear: the matrix-vector kernels of decode and verify on Metal

`stbl/mac/linear/` holds the kernels that multiply the checkpoint's weights, in their stored formats, by 1 to 16 activation
rows. It covers decode (1 row) and the speculative verify (2 to 16 rows). It also holds the routed-expert path the engine
calls (`routed`), the fused gate+up+SwiGLU kernels of the routed and shared experts, and the FP8 activation quantization
those inputs need. Nothing is requantized: FP8 E4M3 with 32x32 UE8M0 scales, FP4 E2M1 with 1x32 UE8M0 scales, BF16 and
F32 are read as the shards store them.

| File | What |
|---|---|
| `linear.h` | The API: `Linear` (dense GEMV, multi-matrix and grouped GEMV, expert kernels, act quant), `Job`, `ExpertLayout`, `Cfg`, `routed` / `routed_encode` |
| `linear.metal` | The kernels (compiled at load: this Mac has no offline Metal toolchain) |
| `linear.mm` | Pipelines (built on first use per configuration, or all at once by `prepare()`), encoders |
| `routed.mm` | `linear::routed`, the engine's call (docs/mac/engine.md), and `routed_encode` (the same without the engine's types) |
| `module.mk` | The library build's sources: `linear.mm routed.mm`, Metal `linear.metal` |
| `Makefile` | `make test` (tests below), `make bench`, `build/bench_linear tune [name]` |
| `tests/mac/linear/` | `test_linear.mm` (synthetic, FP64 reference), `test_routed.mm` (routed through core's Step and the engine's Acts / Route), `test_real.mm` (the checkpoint's tensors), `bench_linear.mm`, `ref.h` (CPU reference), `harness.h` |

## API (linear.h)

Every call encodes into the compute encoder it is given and never commits or waits. Activations are FP32. The k values of
a row are contiguous, and rows are `stride` floats apart.

- `Linear::init(device)`. Kernels compile on first use: one small library per (kernel, format, configuration). Call
  `prepare()` at load so that decode never compiles.
- `gemv(enc, Matrix m, x, x_stride, y, y_stride, ncol, round_bf16)` computes y[c] = W x[c] for c < ncol <= 16.
  `round_bf16` rounds every output to BF16, the dtype the official GEMMs return; use it everywhere the official code has
  a bf16 linear output. Leave it off for the router and the compressor, which compute in FP32.
- `gemv_grouped(...)` handles a block-diagonal matrix: `wo_a`, 8 groups of 1,024 rows, each reading its own 4,096 inputs.
- `gemv_multi(enc, m[], y[], ...)` runs several matrices of one format and k that read the same input in one dispatch:
  wq_a + wkv, compressor wkv + wgate, indexer, and so on. This is the CUDA engine's `STBL_GEMV_MERGE`. Each dispatch costs
  about 3.4 us, so merge where you can. The matrices must share one weight buffer and one scale buffer (any offsets) and
  one output buffer.
- `gemv_jobs(...)` is the general form: a table of `Job`s in a buffer (it can be filled on the GPU). Each job is one
  matrix at byte offsets `woff` / `soff`, with its own row count (optional), `ncol` columns, an input row `xrow[c]`, an
  output row `yrow[c]`, a routing weight `weight[c]`, and `xoff` / `yoff` offsets. A job with `ncol` 0 is skipped.
- `expert_gate_up(enc, ExpertLayout, slots, jobs, ...)` handles routed experts. Each job is one expert slot and its
  columns. It writes mid = act_quant_fp8(bf16(silu(min(bf16(w1 x), 10)) * clamp(bf16(w3 x), -10, 10) * weight)), the
  input of the down projection. Gate, up, SwiGLU, routing weight and FP8 quantization happen in one kernel; a
  threadgroup owns 32 intermediate rows, which is exactly one quantization block.
  `expert_down(...)` computes y = bf16(w2 mid). Both can take an indirect grid.
- `shared_gate_up(enc, w1, w3, x, ..., scratch)` is the shared expert (FP8) with the same epilogue and weight 1. Pass a
  `scratch` buffer (ncol x 2 x 2304 floats). From 3 rows on, gate/up then go through `gemv_multi` plus `swiglu_quant`
  (two dispatches). The fused kernel has only 72 threadgroups and leaves the GPU part idle at those sizes. The values are
  the same either way. The down projection is `gemv(w2, mid, round_bf16 = true)`.
- `act_quant_fp8(enc, src, dst, n)` is the official `act_quant(x, 32, ue8m0)` as a quantize-dequantize to FP32, the way
  the CUDA engine keeps activations: per 32 values, s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) s).
- `expert_jobs(...)` builds the job tables on the GPU (see `routed`).
- `routed(Step&, ModelCfg, pool, expert_bytes, topk, Acts, n, Route, pass)` is exactly the engine's expected signature.
  It encodes into `step_encoder(s)` and runs four dispatches (n <= 2) or six:
  1. `lin_route_prep` (one dispatch) reads `Route.w / hit / slot` on the GPU and builds the job tables. Pass 0 takes the
     pairs with `hit`, pass 1 the others. The pairs of one slot become one job, so each expert is read once per pass.
     Jobs of 1-2 positions go to one table and jobs of 3+ to another. It writes the indirect grids and quantizes
     `acts.xn` to FP8 in the same dispatch.
  2. Gate/up and down for each table: the row-dot kernels for 1-2 columns, the simdgroup-matrix kernels for 3+.

  Each (j, k) writes row j * kMaxTopk + k of `acts.routed`, BF16, with the weight applied inside the SwiGLU
  (`WeightAt::kInAct`). Rows of the other pass are untouched. `routed_encode` is the same call without the engine's
  types.
- `ExpertLayout` gives a slot's matrix offsets. The default is the checkpoint's own order, which two preads give:
  w1, w2, w3 codes (17,694,720 B), then w1, w2, w3 scales (1,105,920 B). `ExpertLayout::cuda()` is the CUDA engine's
  order, and `expert_layout(dim, inter, expert_bytes)` builds the default for a slot pitch.
- `Cfg` overrides a kernel configuration (`bench_linear tune` explores them). `pick()` / `resolve()` show the built-in
  choice for a shape.

Weights may be only 8-byte aligned, as a shard's mmap gives them: the kernels' 16-byte loads return the same bits at an
8-byte offset (tested). k must be a multiple of 32. The simdgroup-matrix kernels need k % 64 (FP8, BF16) or k % 128 (FP4),
and other shapes fall back to the row-dot kernel. Every shape of the checkpoint fits.

## The kernels

**Row-dot (`lin_gemv`, `lin_gate_up`)** is the decode kernel: 1 row, and 2. A simdgroup's 32 lanes form G groups,
and each group owns RS weight rows. Lane i takes 32-value blocks i, i + 32/G, ... of the row with 16-byte loads (FP8: 32
bytes, FP4: 16, BF16: 64). It decodes them by bit moves into half, which is exact: an E4M3 value / 256 and an E2M1 value /
16,384 are halves. It multiplies by the block's power-of-two scale (exact) and accumulates in 4 FP32 FMA chains per row
and column (one per float4 lane). The chains are added pairwise, then an xor butterfly adds the group's lanes.

**Simdgroup-matrix (`lin_gemv_mma`, `lin_gate_up_mma`)** handles 3-16 rows (2 for BF16). It uses
`simdgroup_multiply_accumulate` on 8x8 FP32 tiles: weights x columns. k is permuted inside each chunk of 8 S values, so
that the thread holding the A elements of a row needs 2 S contiguous weights (one 16-byte load, decoded once per chunk) and
the thread holding B elements needs S contiguous inputs. Each input fragment then serves every row tile, which removes the
row-dot kernel's input re-reads: that kernel is load-bound beyond 1-2 rows. The sum over k does not depend on the
permutation.

**Measured limits on this GPU** (`mmabench`, a microbenchmark not kept in the tree): simdgroup MMA runs at about
7.5 TMAC/s, with FP32 or FP16 operands alike. FP4 at 8 rows needs about 16 MACs per weight byte, roughly 9 TMAC/s at full
bandwidth. So FP4 experts with 3+ columns are compute-bound at about 60% of bandwidth. In practice that is rare: in a
verify most experts are shared by only 1-2 positions, and `routed` sends those jobs to the row-dot kernel.

## Numerics, compared with the official implementation and the CUDA engine

- **Inputs.** The official `linear()` quantizes the activation to FP8 (block 32, UE8M0) before every FP8 and FP4 GEMM, and
  its GEMMs then multiply FP8 by FP8 in blocks. The CUDA engine (and this module) keeps the quantized activation as FP32
  values (`act_quant_fp8`, or fused into the producer as the CUDA engine's `k_norm_q`). A product w x of an FP8 or FP4
  weight and an FP8-quantized activation is then exact in FP32, as on the tensor cores. `routed` quantizes `xn` itself;
  dense callers pass quantized inputs (block / attn fuse the quantization into their norms).
- **Scales.** UE8M0 is decoded as the CUDA engine does (`e8m0`): code s gives the float with exponent field s. So code 0
  gives 0 (the true value is 2^-127) and 255 gives inf (true: NaN). The real scales are 108 to 127. E4M3 codes 0x7f / 0xff
  (NaN in the format) decode to +-480. No checkpoint tensor has them; the tests cover all 256 codes with these semantics.
- **Accumulation order** differs from the official kernels, which accumulate an FP8 MMA per 32-k block and then add
  scaled block sums in FP32. The CUDA engine uses a 32-product xor tree per block, then block sums in order. Here:
  - row-dot: 4 FMA chains per lane, then a butterfly;
  - simdgroup-matrix: one FP32 accumulator per (row, column) per simdgroup over its chunks (MMA order inside), then the
    simdgroups in order.

  All of them are FP32 sums of the same exact products, so they differ only in rounding. The measured error against
  FP64, relative to sum |terms|, is about 1e-8 for FP8/FP4 (exact products) and up to 2.7e-7 for BF16 x FP32 at 6
  columns on the head. That last figure comes from the length of the MMA accumulator chain (one simdgroup over all
  5,120 k): it falls to 4e-8 with 8 simdgroups. It is not reduced precision in the MMA. These errors are 3 to 5 orders of
  magnitude below the BF16 rounding of the outputs (2^-9), which is the same as in the official code. So they change a
  BF16 output only where an FP32 sum sits on a rounding boundary, which is what "differs only by summation order" means
  (technical report, Appendix A).
- **SwiGLU** follows the official `Expert.forward`: gate and up are rounded to BF16 (the GEMM output dtype), then
  up = clamp(up, -10, 10), gate = min(gate, 10), and h = bf16(silu(gate) * up * weight) with silu = g / (1 + exp(-g))
  (`precise::exp`, as the CUDA engine's `expf`). Then the FP8 quantization of h for the down projection, as the
  official `w2` linear does.
- Fast math is off for every kernel (`MTLMathModeSafe`).

## Tests (`make -C stbl/mac/linear test`)

Tolerance: a sum must be within gamma_n x sum |terms| of the FP64 reference, with gamma_n = n u / (1 - n u),
u = 2^-24, and n the longest chain of additions the kernel's order gives one output. That is the standard bound for FP32
summation, so a wrong product, block, scale or order larger than rounding fails it, while any legal summation order
passes. The roundings are checked bit for bit against the same operations applied to the kernel's own unrounded sums
(BF16 outputs, FP8 act quant, SwiGLU). For the SwiGLU, up to 0.1% of values may sit one FP8 step off, where `exp` differs
by an ulp between the CPU and the GPU; none have so far.

TEST_RESULTS

## Measured (M5 Max, 40-core GPU)

BENCH_RESULTS

## Resident bytes

None of the weights (they belong to the callers). `routed` keeps about 2.8 MB of scratch: FP8 inputs 16 x 5,120, mid 256 x
2,304, two job tables of 256 jobs, the indirect grids. Pipelines are a few MB.

## Not done

- FP4 experts at 3+ columns per expert, and dense matrices at 12-16 rows, reach 45-65% of bandwidth. FP4 is compute-bound
  on the simdgroup MMA (7.5 TMAC/s), and the dense 12-16-row case has twice the MMA work per byte of the 8-row case. The
  M5's GPU neural accelerators (Metal 4 tensor ops, FP16 / INT8) could lift this. FP16 operands would be exact here only
  with a per-32-block rescale of the inputs, so it is not done.
- `routed` keeps one set of scratch buffers per process. Its dispatches must run in GPU order on one queue (they do in the
  engine's step). Two queues running `routed` at once would need a scratch set each.
- The routed-expert path does not overlap with other work by itself: concurrent dispatch is the engine's choice.
- `pick()` is tuned at the model's shapes on this Mac, from sweeps taken while other modules' GPU jobs were running.
  Re-run `bench_linear tune` on an idle machine to refine it.
- The official `act_quant` can also produce FP8 codes and scales (1 byte per value). The kernels read FP32 inputs instead:
  an input row is 20 KB, against MBs of weights.

## Requests to other modules

- **experts**: store a slot in the checkpoint's order (two preads: the codes of w1, w2, w3 from `w1.weight`'s offset,
  then their scales from `w1.scale`'s), at any `expert_bytes` pitch of at least 18,800,640 B. `routed` reads
  `expert_layout(dim, inter, expert_bytes)`. Slots need only 8-byte alignment.
- **engine**: `routed` is the expected signature. Build: `module.mk` lists `linear.mm routed.mm` and `linear.metal`.
  `linear.mm` takes its Metal text from a global, unmangled `stbl_mac_metal_sources` table of `{name, text}` pairs. It
  finds the entry whose name ends in `linear.metal`; linear defines a weak empty table, which the library's strong one
  replaces. If that table is absent, it uses the copy its own Makefile embeds, then `linear.metal` next to `linear.mm`.
  Call `Linear::prepare()` (or one routed call) during load so that the first decode does not compile kernels: about
  50 ms each, 40 configurations.
- **block / attn / dspark**: hand the dense kernels FP8-quantized inputs for FP8 weights, as the CUDA engine's `k_norm_q`
  / `quant8_warp` do. Set `round_bf16` where the official linear returns bf16. Use `gemv_multi` for matrices that share
  an input (wq_a + wkv; compressor wkv + wgate; indexer wq_b and weights_proj have different formats, so they stay
  separate). Use `gemv_grouped` for wo_a. Give the shared expert a `scratch` buffer for verify.
- **core**: nothing needed. linear's decodes are the same bit moves as `formats.metal.h` and are checked over all codes
  here too.
