# The Mac engine: C interface, step, memory, budget, build (module `engine`)

This is the integration contract of the Metal engine for DeepSeek-V4.1-Flash-1214 (`docs/mac/PLAN.md`). It says which
functions of `stbl/stbl.h` the Python front end calls and what each must do, how one decode step and one speculative
round run on Metal, how memory is split, where the 45 ms per token goes, and what each other module must provide.

Status (2026-12-19): `make -C stbl/mac` builds `stbl/libstbl.dylib` with core's published copy (Metal context,
safetensors reader) and every other module as a stub. `stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214` on this Mac
loads the dylib, reads the checkpoint's config, tokenizes with the checkpoint's own chat encoding (unchanged), and stops
with a clear "not implemented yet" that names the missing modules; with `STBL_MAC_STUBS=1` it opens the model (a Metal
context, the 48 shards' headers, the activations, the memory line), and the prompt's first forward stops at the first
stub it needs (`block::embed`). `make -C stbl/mac/engine test` passes (section 9).

## 1. The C interface the front end calls

How the library is found: `stbl/run.py` defines `LIB` as `stbl/libstbl.dylib` on macOS (`stbl/libstbl.so` elsewhere).
`run.py`, `cli.py` (`stblarge run`, `stblarge list`), `serve.py` (`--lib` default) and `doctor.py` use it; `run.check_lib`
says to build it with `make -C stbl/mac`. Everything goes through `ctypes.CDLL` with the argtypes those files set, so the
names and C signatures are exactly `stbl/stbl.h`'s. The dylib exports all 69 functions of `stbl.h`
(`tests/mac/engine/test_api.py` checks it), because `serve.py` binds some with `getattr` at load and
`scripts/bench_suite.py` with `hasattr`.

Who calls what, for this model (`grep -o "stbl_[a-z_0-9]*"` over each file, then read at the call):

- `stblarge run MODEL -p PROMPT` and the terminal chat: `cli.chat` -> `serve.Engine` (the same object `stblarge serve`
  uses) -> `chat_cli.run`. So `run` needs everything `serve.Engine` binds.
- `stblarge serve`: `serve.Engine` (`STBL_DSPARK=1` by default, so the drafter is on).
- `stbl/run.py` (the comparison tool for `scripts/compare.py`).
- `scripts/bench_suite.py` (the speed target's measurement; it sets `STBL_DSPARK=1`).

Required means the path fails without it. R: `stblarge run` / `serve`; P: `run.py`; B: `bench_suite.py`.

| Function | Used by | Semantics (stbl.h, core/engine_api.cu) | Mac status |
|---|---|---|---|
| `stbl_open(path, ctx, expert_slots, err, errlen)` | R P B | Load the checkpoint; ctx = max positions; expert_slots <= 0: size the cache from memory. NULL + err on failure. Reads `STBL_*` switches. | required; implemented (engine/api.mm `load`): config, modules, cache sizing under the memory cap (section 3) |
| `stbl_vocab`, `stbl_dim`, `stbl_error`, `stbl_pos` | R P B | vocab 129,280; dim 5,120; last error text; next position | implemented |
| `stbl_step(m, token, logits)` | P | one position; fp32 logits if not NULL; returns argmax or -1 | required; implemented over `forward` |
| `stbl_step_n(m, tokens, n<=8, logits, next)` | R P B | n positions in one pass, bit for bit as n steps; `next[j]` greedy after j | required; implemented (the verify forward, section 2) |
| `stbl_prefill(m, tokens, n, logits)` | R P B | any n; last position's logits; returns greedy token; afterwards rollback has nothing to drop | required; implemented: `prefill::run` when the prefill module is in and n >= its minimum, else forwards of 8 |
| `stbl_rollback(m, keep)` | R P B | keep the first `keep` positions of the last `stbl_step_n` | required; implemented (attn undo log, Engram history, drafter windows; ends a `stbl_draft_auto` round) |
| `stbl_rollback_path(m, keep, leaf, k, miss)` | R P B | rollback with the leaf; without a leaf state it is `stbl_rollback` | implemented as `stbl_rollback` (no leaf on the Mac) |
| `stbl_draft_leaf(m, &depth, &token)` | R P B | 1 when the round hung a leaf | returns 0 (no leaf) |
| `stbl_draft(m, token, ids, conf)` | R P B | the drafter's block (5) after `token`; conf = confidence logits; count or -1 | required (drafter on); forwards to `dspark::draft` |
| `stbl_draft_lazy(m)` | R P B | 1: draft through `stbl_draft_auto` | implemented: drafter loaded and `STBL_DRAFT_LAZY` (default 1) |
| `stbl_draft_auto(m, token, ids, conf, a, s, draft_s)` | R P B | the dynamic-verification rule inside: drafts up to the last worth verifying | required; forwards to `dspark::draft` with the rule (core/spec.cu `draft`) |
| `stbl_head_screen_mode(m)` | R B | 1: forwards without logits use the screened head | implemented: 1 only when block has the screening copy; else 0 and serve asks for full logits |
| `stbl_top1(m, out)` | R B | top logit per position after a screened forward | implemented (from `acts.top`) |
| `stbl_logit_at`, `stbl_sample_gpu`, `stbl_sample_logits` | R | screened-head extras; `stbl_sample_gpu(n=0)` returns the cap or -2 | -1 / -2 (serve then samples on the host from the full logits) |
| `stbl_reset(m)` | R | position 0, drafter calibration to priors | implemented |
| `stbl_state_size/save/load` | R | the sequence's state in host memory (serve's sessions and prefix snapshots) | implemented: format `STBLMAC1` (attn, Engram, drafter sections; section "State") |
| `stbl_cache_keys`, `stbl_cache_warm`, `stbl_cache_free_slots` | R B | the expert cache manifest, read back at the next start | forwarded to `experts::keys / warm / free_slots` |
| `stbl_stats(m, &hits, &misses)` | R P B | expert cache hits / misses | forwarded to `experts::stats` |
| `stbl_draft_stats` | P B | the drafter's expert lookups | forwarded to `dspark::stats` |
| `stbl_close(m)` | R P B | free everything | implemented |
| `stbl_timing`, `stbl_prefetch`, `stbl_lookahead`, `stbl_dsguess`, `stbl_draft_alt` | P | diagnostics behind switches | timing: host seconds (forward, routing waits, read waits); the rest zeros / -1 |
| `stbl_io_bytes`, `stbl_read_wait`, `stbl_blocking`, `stbl_pf_disposition`, `stbl_guess_stats`, `stbl_head_screen_stats`, `stbl_leaf_stats`, `stbl_bw_state` | B | always-on counters in the bench JSON | zeros with the counts stbl.h gives (8, layers, 3, 10, 209, 9, 0, -1); to be filled from experts' counters later |
| `stbl_memguard_poll`, `stbl_mem_lendable/borrow/return/poll` | (serve images) | the cache lending memory | -1 / 0 (not on the Mac) |
| `stbl_dsv_has_vision`, `stbl_dsv_encode`, `stbl_dsv_prefill` | R (images only) | the vision tower | 0 / -1; `stbl_dsv_prefill` with no image is `stbl_prefill` |
| `stbl_conc_*` (13) | serve `--parallel`, conc.py | batched sequence slots | `stbl_conc_open` returns NULL with the reason; the rest -1 |
| `stbl_block_test`, `stbl_last_route`, `stbl_leaf_test`, `stbl_slot_pools`, `stbl_prefill_fast`, `stbl_cluster_*` | tests, tools | | -1 / 0 / mode 0 only; `stbl_last_route` from the last layer's `Route` |

Python changes for darwin (CUDA behaviour unchanged): `run.py` (`LIB`, `MAC`, `MAC_MODELS = ("deepseek_v41",)`
refused otherwise in `use_model`, `check_lib`'s darwin message, `--mem-cap`), `cli.py` (`--lib` default, `stblarge list`'s
hint, `stblarge run --mem-cap`), `serve.py` (`--lib` default, `--mem-cap`), `doctor.py` (macOS checks: machine, memory under
the cap, library, Python, model), `session_files.py` (`STBL_MEM_CAP_GIB` is not part of a saved state's fingerprint), and
the two tests that pinned the old darwin behaviour (`stbl/test_doctor.py`, `stbl/test_cli_errors.py`). `model_registry.py`
needs no change: `deepseek_v41` has no `convert` steps, so `ensure_copies` says "needs no copies" and nothing CUDA-built
runs. The tokenizer (`tokenizers`) and the checkpoint's `encoding/encoding.py` work unchanged on macOS (Python 3.12):
`[{"role": "user", "content": "Hello, who are you?"}]` encodes to `[0, 128803, 19923, 14, 995, 477, 440, 33, 128804,
128822]` (`<｜begin▁of▁sentence｜><｜User｜>Hello, who are you?<｜Assistant｜></think>`), eos 1.

## 2. The step

### What the CUDA engine does (the specification)

`stbl_step_n` -> `forward` (core/engine_forward.cu): the drafter's flush; the recipe's `begin` (Engram history, its row
reads started on a thread, the embeddings into the 4 hc copies, pre_mix one-hot); then per layer `block_front` and
`block_back`, the front of layer il + 1 queued right after the back of il; `final_hidden`; the head (screened FP8 copy +
exact rows, or the full BF16 head); `m->pos += n`.

Per layer (models/deepseek_v41/recipe.cu, core/engine_graph.cu, core/moe_sched.cu, models/deepseek_v41/attn_dsa.cu):

1. Engram (layers 1 and 14): wait for the rows read at `begin` (host), gate them into the stream.
2. `front(part 0)`: mHC mixes of h (Sinkhorn, 20 iterations), hc_pre, RMSNorm (+ FP8 quantization), attention part 0:
   wq_a, q_norm, wkv, kv_norm + RoPE + FP8, wq_b, RoPE; compressor (wkv / wgate) on kv-source layers; indexer q / w on
   index-source layers.
3. `front(part 1)`: per position: the window slot (undo-logged when n > 1), the compressor state and pooled latent, the
   index keys, the indexer's top 512 (`index_pick`: on the host only past 2,048 x 8 positions without `STBL_IDX_BATCH`),
   the sparse attention.
4. `front(part 2)`: the batched sparse attention and window write, inverse RoPE on o, wo_a (grouped), wo_b; hc_post into
   res; the FFN half's mixes, hc_pre, norm.
5. `moe_front`: the router GEMV (and the next layer's router on the same input for the guesses), sqrtsoftplus, the scores
   **copied to the host**, an event; then the shared expert queued behind it.
6. `moe` (host): **wait for the event**, top 6 of score + bias per position on the host, weights; cache lookups; reads of
   the missing experts queued (io_uring, 2 MiB pieces); prefetches of the guesses for il + 1; the cached experts launched,
   then each missing one as it lands; the sum.
7. `back`: hc_post into h.

So the host waits once per routed layer (40 per forward), and the routed experts cannot start before the host has seen
the scores. `rollback` (core/engine_rollback.cu) replays the undo log backwards and cuts the Engram history.

### The Mac step (engine/step.mm)

A host wait per layer as the CUDA engine does it costs 120 to 155 us of commit-and-wait each on Metal (measured below), and
the GPU idles through it: 5 to 6 ms of a forward. The Mac step moves the routing and the cache lookup to the GPU and keeps
the host only for what needs it, the SSD reads:

```
command buffer (4 layers each; two committed ahead of the layer the host serves):
  layer il:
    [Engram il: wait for event ev_rows]  engram::apply
    block::attn_in  [dspark::capture at 37..39]  attn::forward  block::attn_out
    block::router -> Route[il].ids, w          (GPU top-6 of sqrtsoftplus + bias, weights x 1.5)
    block::guess (il+1's router on this xn)    -> Route[il].guess   (prefetch candidates)
    experts::lookup                            -> Route[il].slot, hit, miss list (device slot table)
    signal ev = R(il)
    block::shared                              (shared expert)
    linear::routed pass 0                      (the experts that were cached)
    wait ev >= S(il)
    linear::routed pass 1                      (the experts that were missing, now in their slots)
    block::combine                             (shared + routed in rank order, hc_post -> h)
  after layer 39: block::final_norm, block::head

host, per forward:
  engram::begin (row reads start)  -> encode + commit buffers 0 and 1
  engram::rows_ready -> set ev_rows
  for il in 0..39:
    spin until ev >= R(il)            (shared memory; no copy, no commit)
    misses = experts::resolve(Route[il])   (pin hits; slots for misses, reads started; guesses prefetched)
    if misses: experts::wait(il)      (only then does the host block)
    set ev = S(il); experts::release(il-1); encode + commit the next buffer when due
  wait for the last buffer; logits / top1 from shared memory
```

Why it is exact and safe:

- Event values only grow: R(il) = base + 2 il + 1, S(il) = R(il) + 1, `base` advancing past each forward. The Engram rows
  have their own event (`ev_rows`): on one event the GPU's own R(0) could satisfy a wait meant for the rows.
- Slot reuse: while the host serves layer il, the GPU is at most at layer il's wait, so the only queued kernels that read
  slots are layer il's hit pass. `resolve` pins those; everything else may be evicted, and the slot table entries of later
  layers are read by their own `lookup`, which comes after the host has set S(il).
- Bit-exact sums whatever hit or missed: each (position, rank) writes its own row `acts.routed[j][k]`, and `combine` sums
  them in rank order; the hit/miss split changes only when a row is computed, not the arithmetic.
- A failing forward sets both events past every value it uses, so everything committed runs out, then rethrows;
  the sequence is marked half written (`stbl_reset` or a state load before the next forward), as the CUDA engine does.

Where the SSD reads overlap: a miss's read starts when the host sees R(il) (the GPU then runs the shared expert and the
hit experts meanwhile, about 0.3 ms at decode); the guesses for il + 1 start reading at the same time and land while layer
il finishes and layer il + 1's attention runs (about 0.5 to 0.7 ms). The Engram rows start before anything is encoded.
The next steps for I/O (not in the skeleton): the CUDA engine's stall-time lookahead (run il + 1's attention and router on
a second queue while il waits, only to choose reads), and prefetching the drafter's verify positions' guesses
(`STBL_DSGUESS`).

The verify forward (`stbl_step_n`, n <= 8) is the same sequence with n rows: `attn::forward` handles the causal batch and
logs its overwrites; the router, lookup and `linear::routed` take n positions and read each distinct expert once.

The speculative round as `serve.py` / `run.py` drive it: `stbl_draft_auto(token, a, s, draft_s)` -> `dspark::draft` (its
windows flushed with the kept positions; 3 blocks of the 5-position draft; its MoE through the expert store's groups
40..42, with the same GPU-routing handshake; the Markov head and the rule draft by draft, each argmax on the host since
the next draft's context needs it) -> `stbl_step_n([token, drafts..])` -> the caller compares -> `stbl_rollback_path(keep)`
-> `attn::rollback`, `engram::rollback`, `dspark::rollback`, `dspark::round_end` (online calibration).

### Measured: the GPU <-> host handshake (tests/mac/engine/event_rtt.mm)

`make -C stbl/mac/engine event_rtt`, M5 Max (40-core GPU), macOS 27.2; other agents' GPU tests were running, so the
numbers are upper bounds. Three runs:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| commit + waitUntilCompleted, tiny kernel (p50) | 155 us | 143 us | 131 us |
| one buffer: tiny, signal R, wait S, tiny: commit -> R seen / S set -> done | 116 / 173 us | 109 / 161 us | 94 / 155 us |
| handshake added, 0 us of work between signal and wait | +122 us | +110 us | +117 us |
| ... 25 us between | +53 | +102 | +67 |
| ... 50 us between | +7 | +36 | +23 |
| ... 100 us between | -5 | +4 | +10 |
| ... 200 us between | +8 | +1 | +4 |
| 40 layers, A 250 / B 120 / C 30 us: added per layer | +13.5 us | +10.1 us | +4.3 us |
| 40 layers, A 150 / B 40 / C 20 us | +68 us | +49 us | +31 us |
| 40 layers, nothing between signal and wait | +125 us | +126 us | +127 us |

Reading: a GPU already blocked on `encodeWaitForEvent` takes about 120 us to resume after the host sets the value; if
the host sets it before the GPU gets there (here: with 100 us or more of work between the signal and the wait), the wait
costs nothing. The host's side (spinning on `signaledValue`, then setting it) is fast enough to be hidden by that much
work; its own latency was not isolated (commit-to-seen includes the GPU's start and the work before the signal). Hence the order above: signal as soon as the lookup is done, and put the
shared expert and the hit experts (about 0.3 ms at decode; the shared expert alone is 35 MB, about 70 us) between the
signal and the wait. With misses the resume (about 120 us) adds to the read (about 1.3 ms per expert) on the stalled
layers only.

## 3. Memory

The user's decision: the engine's whole footprint is capped at **90 GiB by default** (what the NestQuant server ran at for two weeks on this Mac; up to 100 when little else is open) (resident weights + attention caches
+ activations + Engram row cache + drafter + the expert cache + the engine's host headroom), leaving about 28 GiB of the
128 to macOS and other programs. The expert cache takes what is left under the cap.

`engine/api.mm cache_bytes`:

```
fixed   = block + attn weights + attn caches(ctx) + Engram (weights, row cache) + drafter + activations
head    = STBL_CACHE_HEADROOM_GIB (default 4 GiB + 4 KiB x ctx, as on CUDA; run.py --reserve adds to it)
        + STBL_CACHE_RESERVE_GIB  (serve's sessions; stblarge run's chat sets 2)
cache   = min(STBL_MEM_CAP_GIB (default 90) - fixed - head,
              GPU working set (recommendedMaxWorkingSetSize: 107.5 GiB here) - fixed - 0.5 GiB,
              STBL_CACHE_MAX_GIB if set)
expert_slots > 0 (stbl_open): that many slots instead
```

Options: `--mem-cap GIB` on `stblarge run` / `stblarge serve` / `run.py` (sets `STBL_MEM_CAP_GIB`; upstream had no
total cap), and upstream's `--reserve`, `--headroom`, `--cache-max-gib` work unchanged. `stbl_open` prints one line with
the cap, the fixed part, the headroom and the cache; `stblarge doctor` shows the cap against the machine's memory.

Estimate at ctx 32,768 with the drafter: resident weights read per token 7.2 GiB (technical report, Appendix C: with the
FP8 screening head) plus the BF16 head and the embedding 2.5 GiB, the drafter about 1 GiB, caches about 0.3 GiB, Engram's
row cache about 1 GiB (the engram module sets it): fixed about 12 GiB; head 4.1 + 2; cache about 82 GiB, about 4,700
experts of 17.9 MiB, 30% of the 15,360 (the Spark's 104 GiB held 39%).

## 4. Time budget: 45 ms per token (22.2 tok/s)

Spark reference (technical report, Tables C.2 / C.11): 22.2 tok/s on the 13-sample mean with the drafter and dynamic
verification, 1.7 to 6.3 tokens per forward, about 105 ms per pass on prose and chat (drafting included); its base engine
(no drafter) 75.6 ms per token on en-story, of which 15.1 ms GPU idle waiting for the SSD, kernels within 19% of the
bandwidth floor (7.16 GiB resident at 223 GiB/s + 240 experts at 229 GiB/s = 51 ms).

Mac assumptions (E: estimate, M: measured): memory read rate 500 GB/s effective (E; the M5 Pro read 295 GB/s in
docs/metal/phase0-m5pro-results.json, the Max has twice its channels; core / linear measure it); SSD 14 GB/s at expert size
with 8 readers (M on the M5 Pro: docs/metal/phase3-handoff.md; experts measures the Max), one expert 1.35 ms alone; the
handshake hidden (M, section 2); the same tokens per pass as the Spark (the drafter and the rule are the same).

A typical pass: 3 positions verified, 2.4 tokens kept (prose / chat-like; code and tool calls keep more):

| Part | per pass | per token | Basis |
|---|---|---|---|
| Drafter (3 blocks x 5 positions, its experts, Markov head, rule; host argmax per draft) | 8 ms | 3.3 ms | E: Spark 22 ms (run.py's prior draft_avg), half the bytes time and fewer host round trips |
| Resident weights of the verify forward (attention, mHC, router, shared expert, compressor / indexer), read once for the 3 positions | 17 ms | 7.1 ms | 7.2 GiB / 500 GB/s = 15.4 ms + 10% kernel overhead (E) |
| Attention per position (sparse over 128 + 512 rows, the indexer's scores and top 512) | 2 ms | 0.8 ms | E: small at 32 K context; grows with context on the 8 index layers |
| Routed experts compute (about 14 distinct per layer for 3 positions) | 21 ms | 8.8 ms | 560 x 18.8 MB / 500 GB/s (E) |
| Engram (2 layers: gating on the GPU; rows read at the forward's start, overlapped) | 0.5 ms | 0.2 ms | E |
| Output head (FP8 screen 0.62 GiB, or BF16 1.23 GiB, 3 rows) | 1.5 to 2.6 ms | 0.6 to 1.1 ms | E |
| Host: handshakes (40 x about 10 us left), encoding (overlapped), the rule and Python per pass | 1.5 ms | 0.6 ms | M (handshake) + E |
| Expert I/O stalls: about 13 misses per token (Spark: 8.7 to 17.2 by sample; our cache is 20% smaller), 1.35 ms each, 40% hidden behind compute and prefetch, plus 120 us resume per stalled layer | 27 ms | 11 ms | E |
| **Total** | **79 ms** | **33 ms** (30 tok/s) | |
| Target | 108 ms | 45 ms (22.2 tok/s) | |

The margin (12 ms per token) belongs to the I/O: the misses decide the speed, as on the Spark. The GPU part (about 21 ms per
token) is half the Spark's. What moves the budget most: the cache's hit rate under the 90 GiB cap (every 1% of hit rate
is up to 2.4 misses per token: 1% of a token's 240 routed experts), prefetch accuracy and timing, and whether the routed-expert kernels reach the
bandwidth floor at 3 to 8 positions.

## 5. Build and the module convention

`stbl/mac/Makefile` builds `stbl/libstbl.dylib` (objects in `stbl/build/mac/`):

- A module is in when `stbl/mac/<module>/module.mk` exists. The Makefile includes it with `D` = the module's directory
  (relative to `stbl/mac`), and the module.mk only appends: `MAC_SRCS += $(D)/x.cpp $(D)/y.mm` (library sources),
  `MAC_METAL += $(D)/k.metal` (Metal sources), `MAC_METAL_H += $(D)/k.metal.h` (headers they include), `MAC_FLAGS`,
  `MAC_LIBS`. No rules, no targets; the variables are simple (`:=`), so `$(D)` expands when read. Its tests are its own
  `stbl/mac/<module>/Makefile`'s `test` target (`make -C stbl/mac test` runs every module's, then the engine's).
- A module without module.mk is replaced by its stub (`stbl/mac/engine/stubs/<module>/`): the header the engine expects
  (`include/<module>/<module>.h`, first on the include path only while the module is a stub) and an implementation whose
  calls throw "not implemented yet". `make -C stbl/mac modules` lists what is in and what is a stub. `stbl_open` refuses
  a build with stubs unless `STBL_MAC_STUBS=1`.
- core has no stub. Until `stbl/mac/core/module.mk` exists, the library builds core's shared copy
  (`CORE_SHARED`, default `~/src/external/mac-dsv41-shared/core`: `mac_ctx.mm`, `safetensors.cpp`, with
  `STBL_MAC_CORE_SRC_DIR` pointing there for its Metal includes). Without either, make stops and says so.
- Metal: this Mac has no offline Metal toolchain, so kernels compile at load. A module either compiles its `.metal` by path
  (`ctx_library_file(c, core_dir() + "/../<module>/x.metal")`; the engine sets the context's include dirs to `core_dir()`
  and `core_dir()/..`, so `"formats.metal.h"` and `"<module>/x.metal.h"` resolve), or lists it in `MAC_METAL` and compiles
  the embedded text (`stbl_mac_metal_sources`, `{name, text}` ending with `{nullptr, nullptr}`, includes inlined by
  `engine/embed_metal.py`) with `ctx_library_source`, which keeps working away from the source tree.
- C++20, `-ffp-contract=off`, `.mm` with ARC; linked with Metal and Foundation. The engine's own sources: `api.mm` (the C
  interface, load, cache sizing, state), `step.mm` (the forward, rollback), `events.mm`, `config.cpp` (config.json; plain
  C++).

## 6. What each other module must provide

The stub headers are the contract, exactly: `stbl/mac/engine/stubs/<module>/include/<module>/<module>.h`, also copied to
`~/src/external/mac-dsv41-shared/engine/expected/`. The engine's own types are in `stbl/mac/engine/types.h` (`Acts`,
`Route`, `Modules`, `NotImplemented`) and `stbl/mac/engine/config.h` (`ModelCfg`, `kMaxPos = 8`, `kMaxTopk = 8`,
`kMaxGuess = 32`); modules include them as `"engine/types.h"`. All of it is Objective-C++ with ARC on core's types:
`Ctx *` (core's context), `Step &` (one command buffer, its open encoder from `step_encoder(s)`, its command buffer from
`step_cmdbuf(s)`), `id<MTLBuffer>`, `st::Model *` (core's safetensors reader). Every encode call adds work to the step it
is handed and neither commits nor waits; `n` is the forward's positions (rows 0 .. n - 1 of the `Acts` buffers).

core: used as it is published (`core/mac_ctx.h`, `core/safetensors.h`: `ctx_create`, `ctx_destroy`, `core_dir`,
`ctx_alloc`, `buf_ptr` / `buf_as`, `step_begin`, `step_encoder`, `step_cmdbuf`, `step_commit`, `step_wait`,
`st::Model::open`); the engine needs nothing more from it. The shared events of the step are the engine's own
(`engine/events.h`: `make`, `signal`, `wait_for`, `set`, `wait_value` on `id<MTLSharedEvent>`).

block (`block/block.h`, `stbl::mac::block`):
```objc
Block *load(Ctx *c, st::Model *k, const ModelCfg &cfg, std::string &err);  void unload(Block *b);
size_t resident_bytes(const Block *b);
void embed(Block *b, Step &s, const Acts &a, int n);
void attn_in(Block *b, Step &s, int il, const Acts &a, int n);
void attn_out(Block *b, Step &s, int il, const Acts &a, int n);
void router(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
void guess(Block *b, Step &s, int il_next, const Acts &a, int n, const Route &r, int top);
void shared(Block *b, Step &s, int il, const Acts &a, int n);
void combine(Block *b, Step &s, int il, const Acts &a, int n, const Route &r);
void final_norm(Block *b, Step &s, const Acts &a, int n);
void head(Block *b, Step &s, const Acts &a, int n, bool full);
bool has_screen(const Block *b);  bool screened_ok(const Block *b, int n);
```
attn (`attn/attn.h`, `stbl::mac::attn`):
```objc
Attn *load(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);  void unload(Attn *a);
size_t resident_bytes(const Attn *a);  size_t cache_bytes(const Attn *a);
void forward(Attn *a, Step &s, int il, int pos0, int n, const Acts &acts);  // xn -> sub, caches written, undo logged
void rollback(Attn *a, Step &s, int keep);  void reset(Attn *a);
size_t state_bytes(const Attn *a, int pos);
bool save(const Attn *a, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Attn *a, int pos, const uint8_t *src, size_t len, std::string &err);
```
experts (`experts/experts.h`, `stbl::mac::experts`):
```objc
Store *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int64_t cache_bytes /* < 0: a slot count */, std::string &err);
void close(Store *x);  int slots(const Store *x);  int free_slots(const Store *x);
size_t expert_bytes(const Store *x, int group);  id<MTLBuffer> pool(const Store *x);
void lookup(Store *x, Step &s, int n, const Route &r);     // GPU: ids -> slot / hit / miss list (device slot table)
int resolve(Store *x, int n, const Route &r);              // host: pins, slots for misses, reads, prefetch of guesses
bool wait(Store *x, int group, uint64_t timeout_ns, std::string &err);
void release(Store *x, int group);
void stats(const Store *x, uint64_t *hits, uint64_t *misses);
int keys(const Store *x, uint64_t *keys, int cap);  int warm(Store *x, const uint64_t *keys, int n);
void prefetch_stats(const Store *x, uint64_t out[4]);
```
linear (`linear/linear.h`, `stbl::mac::linear`): the engine calls only
```objc
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass);   // pass 0: the (position, rank) pairs with hit = 1; pass 1: the others
```
(its dense FP8 / BF16 kernels are attn's, block's, dspark's and prefill's to call).

engram (`engram/engram.h`, `stbl::mac::engram`):
```objc
Engram *open(Ctx *c, st::Model *k, const ModelCfg &cfg, int ctx, std::string &err);  void close(Engram *e);
size_t resident_bytes(const Engram *e);  bool has(const Engram *e, int il);
void begin(Engram *e, const int *tokens, int n, int pos0);   // host: history, hashes, row reads started
bool rows_ready(Engram *e, uint64_t timeout_ns, std::string &err);
void apply(Engram *e, Step &s, int il, const Acts &acts, int n);
void rollback(Engram *e, int pos);  void reset(Engram *e);
size_t state_bytes(const Engram *e, int pos);
bool save(const Engram *e, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Engram *e, int pos, const uint8_t *src, size_t len, std::string &err);
```
dspark (`dspark/dspark.h`, `stbl::mac::dspark`):
```objc
struct Rule { double a = 0, s = 0, draft_s = 0; };
Dspark *load(const Modules &m, std::string &err);   // may keep &m: m.experts is set after it
void close(Dspark *d);  size_t resident_bytes(const Dspark *d);  int block(const Dspark *d);
bool is_target(const Dspark *d, int il);
void capture(Dspark *d, Step &s, int il, const Acts &acts, int n);
void forwarded(Dspark *d, int pos0, int n);  void rollback(Dspark *d, int keep);  void reset(Dspark *d);
int draft(Dspark *d, int token, int pos, int n, const Rule *rule, int *ids, float *conf, std::string &err);
void round_end(Dspark *d, int verified, int kept);
void stats(const Dspark *d, uint64_t *hits, uint64_t *misses);
size_t state_bytes(const Dspark *d, int pos);
bool save(const Dspark *d, int pos, uint8_t *dst, size_t cap, std::string &err);
bool restore(Dspark *d, int pos, const uint8_t *src, size_t len, std::string &err);
```
prefill (`prefill/prefill.h`, `stbl::mac::prefill`):
```objc
Prefill *open(const Modules &m, int ctx, std::string &err);   // nullptr with err empty: none (forwards of 8)
void close(Prefill *p);  int min_tokens(const Prefill *p);
int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err);
```
ref: `scripts/bench_suite.py` defaults `--lib` to `stbl/libstbl.so`; on macOS it must default to `stbl/libstbl.dylib`
(`run.LIB`), or be given `--lib`.

## 7. Switches the engine reads

`STBL_DSPARK` (the drafter; serve and bench set 1), `STBL_DRAFT_LAZY` (1), `STBL_HEAD_SCREEN`, `STBL_PREFETCH` (guesses
per position, 5; 0 none), `STBL_MEM_CAP_GIB` (90), `STBL_CACHE_HEADROOM_GIB`, `STBL_CACHE_RESERVE_GIB`,
`STBL_CACHE_MAX_GIB`, `STBL_MAC_COMMIT_LAYERS` (layers per command buffer, 4), `STBL_MAC_SPIN_US` (host spin before
sleeping, 200), `STBL_MAC_STUBS` (open a build with stub modules).

## 8. State

`stbl_state_save`: a header (`STBLMAC1`, version 1, positions, which parts, a fingerprint of the model's shape, the three
sections' sizes), then attn's, Engram's and the drafter's sections, each from the module's `save` at that position. A
CUDA engine's state (`STBLSES2`) or another model's is refused: prefill again. A state without the drafter's part loads
with the drafter's windows empty. The expert cache is not part of it.

## 9. Tests

`make -C stbl/mac/engine test` (builds the library first):

- `test_config` (C++, ASan/UBSan): the checkpoint's config.json (`tests/mac/engine/data/config.json`, 1214's) read into
  `ModelCfg` field by field; another model_type, a missing key, a missing file and malformed JSON refused; the JSON reader's
  escapes and nesting.
- `test_api.py`: all 69 `stbl.h` functions exported; `stbl_open` refuses a stub build and names the stubs; bad
  directories, another model, a tiny ctx refused; with `STBL_MAC_STUBS=1` it opens, reports vocab / dim / position, a
  forward fails naming the first missing module and marks the sequence, input checks (count, token range), rollback past
  the batch refused, `stbl_sample_gpu(n=0)` = -2, `stbl_conc_open` NULL, the state frame round-trips and a foreign one is
  refused; `STBL_MEM_CAP_GIB` reaches the cache sizing.
- `test_python_darwin.py`: `run.LIB` is the dylib; `check_lib` says `make -C stbl/mac`; `--mem-cap`; `stblarge doctor`
  runs the macOS checks; the chat encoding gives the ids above; `stblarge run DIR -p ...` reaches the engine and stops
  with "not implemented yet" (with and without `STBL_MAC_STUBS`), no traceback.

Output on 2026-12-19 (core from its shared copy; stubs: the seven other modules): `test_config: ok`; `test_api.py`: 5 tests OK;
`test_python_darwin.py`: 6 tests OK (the tokenizer files from `STBL_TEST_TOKENIZER_DIR`, the checkpoint's download still
running). `stbl/test_doctor.py`: 0 failed; `stbl/test_cli_errors.py`: 0 failed.

## 10. Not done, and requests

- The step is written against the interfaces and compiles; it has not run a layer (every other module is a stub). The
  first integration target: core + block + attn + linear + experts on synthetic weights, one layer, then 40.
- The always-on counters `bench_suite.py` stores (`stbl_io_bytes`, `stbl_read_wait`, `stbl_blocking`, ...) are zeros; they
  will come from the experts module's counters.
- `stbl/test_cli_run.py` stops with an I/O error writing to its pseudo-terminal when run from this agent's shell (not looked
  into; it may need a real terminal).

Requests to other modules:

- core: a `module.mk` (`MAC_SRCS += $(D)/mac_ctx.mm $(D)/safetensors.cpp`, `MAC_FLAGS += -DSTBL_MAC_CORE_SRC_DIR=...`) so
  the library builds core from the tree instead of the shared copy. The step ends the compute encoder at each event
  (`step_cmdbuf`), so a layer is several compute passes; buffers are tracked (`ctx_alloc` default), which orders them.
- experts: `lookup` on the GPU against a device slot table; `resolve` must never evict a slot pinned by the current
  layer's hit pass; the counters behind `stbl_io_bytes` / `stbl_read_wait` / `stbl_blocking`.
- block: the router's top-k on the GPU must order ties as the CUDA engine (`top_k`: ties to the lower index); `guess`
  interleaved by rank as `interleave_topk`.
- linear: `routed` writing each (position, rank) to its own row, the weight in the SwiGLU (`WeightAt::kInAct`).
- dspark: the rule of `core/spec.cu` `draft` inside `draft`, and its MoE through the store (groups 40 to 42) with the same
  handshake.
- ref: `bench_suite.py --lib` default on macOS.
