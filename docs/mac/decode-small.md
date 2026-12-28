# Decode with a smaller expert cache (branch `decode-small`)

With the ANE prefill on (`STBL_MAC_ANE=1`) the ANE models take about 15 GiB of the 90 GiB cap, and the expert cache
drops from 75.5 to 60.4 GiB in the bench and from 62.4 to 47.3 GiB under `serve`. Decode then reads more routed experts
from the SSD. This note is what was measured and changed on the decode side for those cache sizes.

Method: `scripts/bench_suite.py` samples run one per process (cold), `STBL_MEM_CAP_GIB=90`, the cache bounded with
`STBL_CACHE_MAX_GIB`; screens use short decodes (`--tokens 256`) and one run per setting, since the run-to-run spread is
about 2% (more when another agent's GPU job runs beside, which happened once and is left out). Peak footprints are
`/usr/bin/time -l`'s "peak memory footprint".

## 1. Where the time goes at 47 GiB

Chat, full decode (462 tokens), one run each (`~/mk-runs/decode-small/base`):

| cache | tok/s | misses/token | tokens/pass | host read wait ms/token |
|---|---:|---:|---:|---:|
| 75.6 GiB | 19.7 | 15.7 | 1.83 | 8.0 |
| 60 GiB | 18.6 | 20.8 | | |
| 47 GiB | 16.0 | 26.5 | 1.75 | 16.5 |

- At 75.6 GiB the read wait is 16% of a token's 50.7 ms; at 47 GiB it is 26% of 62.3 ms. The rest of the 11.6 ms
  difference is the drafter drafting fewer positions (its verify cost model sees costlier passes).
- Layer 0 waits most (0.59 s of 7.6 s of read wait on chat at 47 GiB): no layer before it guesses its experts. Its
  experts are poorly predicted by the previous forward's (12-27% of them, against 43-52% at layer 20).

## 2. Eviction at 47 and 60 GiB (simulator, the 12 bench route logs)

`expert_sim --log` on the route logs of a 90 GiB bench run (`~/mk-runs/dsv41-bench-cap90-0106`), mean misses per token
of the 12 samples (the simulator counts prompt-pass resolves too, so only the comparison matters):

| policy | 47 GiB | 60 GiB |
|---|---:|---:|
| default (half-life 128, tail 0.5) | 53.32 | 46.07 |
| half-life 64 / 256 / 512 | 53.73 / 53.46 / 53.75 | 46.68 / 46.05 / 46.24 |
| tail 0.25 / 0.75 / 1.0 | 54.01 / 53.79 / 54.27 | 46.57 / 46.22 / 46.52 |
| half-life 512, tail 0.75 | 54.69 | 46.78 |

The default is still the best at the smaller sizes, as it was at 67.7-75 GiB (b3fb365). Belady's optimum on chat is
19.4 misses/token at 47 GiB against 29.2 for the default, so there is room in principle, but no online rule tried
(here or in b3fb365) gets near it.

## 3. Guesses at 47 GiB (screen, `--tokens 256`)

| setting | chat tok/s | en-story tok/s |
|---|---:|---:|
| default | 16.88 | 15.33 |
| `STBL_MAC_LOOKAHEAD=2` (fewer misses: 26.3 against 28.4) | 16.41 | 15.20 |
| `STBL_PREFETCH=7` | 16.06 | 13.00 |

Deeper or wider guessing reads more and is slower at 47 GiB as at 75 GiB: the defaults stay.

A second screen on another run, with `STBL_MAC_GUESS_STATS=1` (counts at exit):

| setting | chat tok/s | en-story tok/s |
|---|---:|---:|
| default | 15.83 | 14.85 |
| guessed reads in 2 MiB pieces (`STBL_MAC_GUESS_PIECE_KIB=2048`, new) | 15.89 | 14.61 |
| guesses on 2 of the 4 readers (`STBL_MAC_GUESS_READERS=2`) | 15.81 | 14.54 |

(The default ran 1 tok/s slower than in the screen above: the spread between blocks is larger than within one.)

What the counts say about the reads at 47 GiB (chat, 256 tokens):

- The SSD is busy: 153 GiB read in 16.1 s, 9.5 GiB/s against its 12.8 GiB/s (13.7 GB/s). The misses alone need
  0.54 GB a token, about 39 ms of SSD time against about 42 ms of GPU time per token, so at this size the two are about
  equal and only better overlap or fewer misses help.
- Router guesses are right but late: of 8,801 issued, 4,993 were routed, and 4,179 of those were still reading when
  their layer routed (half read on average). 957 not routed had started (12.8 GB wasted), 2,851 were cancelled unread.
- Demand read latency (new: `STBL_MAC_GUESS_STATS` prints it by guess pieces in flight and demand pieces queued ahead):
  a lone miss with nothing else in flight takes 1.79 ms; a routed guess promoted half read, 1.2-1.3 ms more; a miss
  behind 6 or more queued demand pieces (the verify passes' multi-miss layers), 9.6-11.7 ms. Smaller guess pieces or
  fewer guess readers do not change these.

## 4. Serve's expert cache: 13 GiB smaller than the bench's at the same cap (changed)

At a 90 GiB cap without the ANE, the bench's cache is 75.5 GiB and serve's was 62.4 GiB. The 13.1 GiB were:

- `--mode agent`'s reserve, serve's default: 10.75 GiB at ctx 65,536 (15 GiB "left free in all" less the engine's own
  headroom). That is upstream's way to leave memory to other programs on a machine with no cap. On the Mac the cap
  (`--mem-cap`, `STBL_MEM_CAP_GIB`) already does that: it bounds the engine's whole footprint and leaves the rest of
  the 128 GB to macOS and other programs. So the reserve sat inside the cap and only shrank the cache.
- The sessions' host memory, `--session-budget-gib` (2 GiB), kept out by `STBL_CACHE_RESERVE_GIB`. Needed.
- A larger context (65,536 against the bench's prompt-sized one): attention caches and 4 KiB a position of headroom,
  about 0.4 GiB. Needed.

Change: on macOS serve's default reserve is 0 (`--mode turbo`'s); elsewhere it stays agent's, and `--reserve` /
`--mode` still set it. The cache under serve at the 90 GiB cap goes from 62.4 to 73.2 GiB (and with the ANE's 15.1 GiB
counted, from 47.3 to about 58 GiB).

Measured (`serve.py` at its defaults, ctx 65,536, under `/usr/bin/time -l`; 8 conversations of about 4,100 tokens each,
saved to host memory between turns, one 25,977-token prompt, then 4 second turns that restore saved sessions): peak
footprint **87.6 GiB**, under the 90 GiB cap. Idle after load it is 84.5 GiB (cache 73.2 + fixed 10.6 + 0.7).
(Measured before the vision tower: its 0.90 GiB now comes off the expert cache at load, engine.md section 8b.)

## 5. The first token after idle time

After the GPU has idled for about a second, a forward's first use of the expert pool waits 0.6-0.8 s (7395e67). Serve,
6 short chats 3 s apart (streaming, time to the first content token), median of 6:

| | TTFT |
|---|---:|
| default | 1.94 s |
| `STBL_MAC_POOL_RESIDENT_MS=100` (the pool in a residency set, kept resident by a thread) | 1.34 s |

Decode with it on, full cache, `--tokens 256`: chat 18.28 -> 17.63, en-story 16.00 -> 16.33 tok/s (within the spread
between runs; no values change). The other wait 7395e67 saw (now and then, about 0.03 s into the first decode forward
after a short prompt pass) is not removed by it. Change: serve sets `STBL_MAC_POOL_RESIDENT_MS=100` by default on macOS
(the environment still overrides it; 0 turns it off), and the variable is not part of a saved state's fingerprint
(`session_files.NOT_STATE`), so prefix snapshots made without it still load. The terminal (`stblarge run`) and the
bench do not set it.

## 6. What serve's larger cache is worth

One block, `--tokens 256`, the cache set to serve's sizes before and after section 4's change (load average about 18
from other agents' CPU work during it, so the tok/s are noisy; misses per token are not):

| cache | case | chat tok/s | en-story tok/s | mean | misses/token (chat, en-story) |
|---|---|---:|---:|---:|---|
| 47.3 GiB | serve with the ANE, before | 15.53 | 12.53 | 14.03 | 28.1, 29.3 |
| 58 GiB | serve with the ANE, after | 16.72 | 15.37 | 16.05 (+14%) | 22.4, 24.1 |
| 62.4 GiB | serve without the ANE, before | 17.07 | 13.43 | 15.25 | 21.4, 21.9 |
| 73.2 GiB | serve without the ANE, after | 16.05 | 15.58 | 15.82 (+4%) | 17.7, 19.6 |

## 7. Not done

- **Earlier guesses.** At 47 GiB the SSD and the GPU each need about 40 ms a token; the guesses are right but land
  late, and guessing deeper (lookahead 2) or wider reads too much more. Layer 0, the one layer with no guess, waits most;
  a guess for it from the drafter's time would save at most about 1% (its share of the read wait).

## 8. Memory under the cap: 3.6 GiB more expert cache (2026-12-28)

Where the 90 GiB went (bench, compact experts, drafter on; `STBL_MAC_PROFILE=1` for the split, peak footprints from
`/usr/bin/time -l` and `proc_pid_rusage` every 0.5 s):

| | before | after |
|---|---|---|
| block (shared experts, head 1.23, its FP8 screening copy 0.62, routers, mHC) | 3.49 | 3.49 |
| attention weights | 4.80 | 4.80 |
| attention caches (ctx 1,280 / 16,640) | 0.05 / 0.10 | 0.05 / 0.10 |
| Engram (weights, row cache) | 0.34 | 0.34 |
| drafter | 1.67 | 1.05 (its FP8 head is the block's screening copy, the same bytes, checked at load) |
| activations | 0.01 | 0.01 |
| vision tower (loaded on the first image) | 0.90, kept from the start | 0 (takes cache slots when it loads) |
| headroom (+ 4 KiB a position) | 4.0 | 2.0 |
| expert cache (ctx 1,280; ctx 16,640) | 74.7 (4,410 slots); 74.6 | 78.3 (4,623 slots); 78.1 |
| peak footprint, lbv2-66f39aa7 (15,834-token prompt, then 496) | 87.9 (decode 85.9) | 89.1 (decode 88.6) |

What used memory outside the counted parts: 0.8-0.9 GiB at decode (Python, Metal's own, malloc), and on the 16K-token
prompt 2.2 GiB more for the prompt pass: its scratch (`make_bufs`, 1.5 GiB at 4,096-row passes), the embedding rows and
Engram's staging (12.4 KiB a position). Those now live in the expert slots the pass already borrowed for H (no-copy
buffers over the slots' memory, zeroed as new buffers are; Engram's reader joined before the slots go back), so the
prompt pass adds 0.2 GiB beyond decode. The vision tower's weights go into slots taken for good at the first image
(`experts::borrow_keep`). Output bits unchanged (gates, and the speed runs' ids and tops equal to the base's); prompt
speed unchanged (lbv2 488 / 502 / 504 tok/s base / after / after, one run each).

Speed at the bench's defaults (drafter on, 90 GiB), two runs each, base then after and after then base:

| sample | before | after | |
|---|---|---|---|
| chat | 23.95 | 24.50 | +2.3% |
| en-story | 19.24 | 19.44 | +1.0% |
| c-hashtable | 30.26 | 32.45 | +7.2% |
| tau-airline-113 | 22.16 | 23.16 | +4.5% |
| mean | 23.90 | 24.89 | +4.1% |

Misses per token fell 5-7% on every sample (chat 15.8 -> 15.0, tau-airline 24.4 -> 22.8). lbv2-66f39aa7 (one run each):
18.51 -> 19.43 tok/s, its prompt at 496 / 481 tok/s.

Serve's setup (ctx 65,536, the sessions' 2 GiB, the ANE helper, the pool's residency set) had a larger leak: the
residency set kept the ANE tail's buffer after its release, so after the first long prompt the engine sat at 99.3 GiB
under a 90 GiB cap (ane.md, "The expert cache's tail"). Fixed with it: 87.1 GiB peak on the same run, with the cache
75.8 GiB instead of 72.3.

## 9. Earlier guesses: what the logs say (branch `decode-predict`, 2026-12-28)

Question: can better or earlier guesses of the routed experts (layer 0 of the next forward from the tokens; layers two
ahead; learned maps) cut the read wait? Measured at the 90 GiB cap with compact experts, drafting on. Short answer: no
guess source tried covers enough of the misses that are actually waited for, and guessing earlier at the same count
trades fewer misses for slower demand reads. Nothing in the engine's behaviour changed.

Tools (all off by default; no value changes): `STBL_MAC_STEP_LOG=path` (per forward its tokens; per layer that waits, the
reads pending, the wait and the experts missing at lookup), `STBL_MAC_DUMP_MIN=1` (with `STBL_MAC_DUMP`: only each layer's
FFN input and routing), and `stbl/mac/experts/tools/guess_study.py` (the analyses below). Logs in
`~/mk-runs/decode-predict/log1`, dumps (3,957 positions, drafting off) in `~/mk-runs/decode-predict/dump`.

**Where the wait is** (`guess_study.py stalls`, full decodes; read wait as a share of decode time: chat 22%, en-story
19%, py-lru 39%, lbv2-66f39aa7 43%, tau-airline-113 48%):

- Layer 0 has 5-8% of the read wait (1-3.5% of decode time), layers 1-3 9-10%, layers 4-39 82-85%.
- A layer's wait grows by about 1.2 ms for each further read pending (1: 0.25-0.46 ms, since most are guessed and part
  read; 2: 0.9-1.5; 4: 3.4-3.8; 6: 6.0-6.3): within a layer the reads run at the SSD's full rate, so a layer with
  several misses is bandwidth-bound in its own window, and only reads started earlier (during earlier layers) help.
- On the code and agent samples most of the wait is in verify forwards of 3-6 positions (py-lru 59% in forwards of 6).

**Layer 0 of the next forward from the tokens** (`guess_study.py first-layers` / `oracle`). Share of layer 0's waited
misses each guess would cover (precision: share of the guessed experts that layer 0 routed to):

| guess | chat | en-story | py-lru | tau-airline-113 | lbv2-66f39aa7 |
|---|---:|---:|---:|---:|---:|
| the previous forward's layer 0 experts | 0% | 0% | 0% | 0.1% | 0% |
| token -> experts at its last sighting in this run, position 0 only | 2.0% | 5.7% | 4.7% | 9.5% | 2.7% |
| the same, all positions (drafts too) | 5.6% | 7.3% | 19.2% | 37.8% | 13.6% |
| a table from the other 4 samples' logs, all positions | 16.8% | 16.1% | 18.7% | 21.8% | 20.2% |
| both | 20.4% | 19.6% | 30.5% | 43.8% | 27.8% |
| the whole run's own table (leave this sighting out), all positions | 25.6% | 20.7% | 41.5% | 49.3% | 37.7% |

Layer 0's routing is mostly the token's (precision 63-75% for a token seen before), but the misses are, nearly by
definition, the experts of tokens not seen lately: a token seen recently has its experts in the cache. Position 0 (the
one token known a whole draft before the forward) covers 2-13%; the drafted positions are known only when the forward
starts (lead: the embedding and layer 0's attention, well under a read). Even a perfect guess of layer 0 would save at
most its 1-3.5% of decode time, so this is under the bench's 2% spread at any realistic cover. Not built.

**Learned maps and two-ahead guesses** (`guess_study.py fit`, the dumps; train 3,534 positions from 7 samples, test
zh-essay's 423). Mean recall of the 6 routed experts by the top k guesses per position:

| guess of layer l + d from layer l's FFN input | k = 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| d = 1, layer l + 1's router (the engine's guess, top 5) | 46.0 | 58.6 | 68.8 | 76.5 | 84.2 |
| d = 1, a fitted 384 x 5120 map (ridge towards the router, lam 1) | 47.4 | 60.7 | 71.6 | 79.3 | 86.3 |
| d = 2, layer l + 2's router (`STBL_MAC_LOOKAHEAD=2`'s guess) | 44.2 | | 64.3 | 70.9 | 78.7 |
| d = 2, fitted (1,921 train positions) | 45.3 | | 66.3 | 72.9 | 80.0 |

A fitted map adds 2-3 points of recall (less with less regularisation: it overfits); guess-count changes of that size
were already neutral on the bench (fair-pf4: within 1%). The two-ahead router guess is only 4.5 points worse than the
one-ahead one, so guessing two ahead instead of one (twice the lead, same count) was screened (`--tokens 512`, one run
each, `~/mk-runs/decode-predict/scr1`):

| setting | chat | en-story | py-lru | tau-airline-113 |
|---|---:|---:|---:|---:|
| default (one ahead, top 5) | 23.93 | 19.00 | 24.89 | 21.69 |
| `STBL_PREFETCH=0 STBL_MAC_LOOKAHEAD=2 STBL_MAC_AHEAD_TOP=5` (two ahead only) | 23.93 | 19.01 | 19.35 | 20.79 |
| the same with top 6 | 21.40 | 17.61 | 23.90 | 19.98 |

Two ahead: misses per token fell 5-13% (chat 15.4 -> 13.5) and guesses landed in time three times as often (routed and
landed: chat 429 -> 1,235), but the read wait per token rose (chat 9.0 -> 9.7 ms, en-story 10.6 -> 11.5) with 17-22%
more bytes read: the wrong early guesses slow the demand reads more than the right ones save. As with `STBL_PREFETCH=7`
and lookahead added on top (fair-la2), the guesses are limited by what the wrong ones cost the SSD, not by their lead.
