# experts: the SSD expert stream of DeepSeek-V4.1-Flash-1214 on the M5 Max

The routed experts (40 layers x 384, plus the drafter's 3 x 128; FP4 with UE8M0 scales, 18.8 MB each, 288.8 GB in
all) do not fit in 128 GB. They are read from the internal SSD into a cache of slots in one shared `MTLBuffer`. This
module holds the store the engine calls, the cache under it, a measurement of the SSD, and a simulator that estimates
the decode speed the I/O allows.

| File | What it is |
|---|---|
| `stbl/mac/experts/experts.h`, `store.mm` | The engine's interface (`open`, `lookup` on the GPU, `resolve` / `wait` / `release` on the host, `keys`, `warm`, counters, `hold`) |
| `cache.h`, `cache.mm` | `ExpertCache`: slots, reader threads, pins (leases), eviction, guesses |
| `layout.h`, `layout.cpp` | Which bytes of which shard make each expert, and the slot layout |
| `sim.h`, `sim.cpp`, `sim_main.cpp` | Route traces, synthetic routes, the cache policy without I/O, the timing model, `expert_sim` |
| `replay_main.mm` | `cache_replay`: the real cache on the real shards, driven by a trace, compared with the simulator |
| `ssd_bench.mm` | The SSD benchmark |
| `module.mk` | Adds `layout.cpp cache.mm store.mm` to the engine's library |
| `tests/mac/experts/` | `test_layout`, `test_cache` (also built with TSan), `test_sim`, `test_store` |

`make -C stbl/mac/experts test` runs all of them. Build products go to `stbl/build/mac/experts/` (git-ignored).

## 1. The SSD

The Mac's internal SSD is 4 TB on Apple Fabric, and it holds `~/models`. The measurement used `ssd_bench`:

- `pread` of a 100 GiB test file written with `F_NOCACHE`, 4 s per row.
- Reads land in page-aligned slots of one shared `MTLBuffer`, rotating over 64 slots.
- `cached` is the fraction of 4,096 random pages of the file in the buffer cache before each row (from `mincore`). It
  was 0.0% for every row below, so these are SSD numbers, not memory numbers.
- Two other agents' jobs used the disk lightly during the run (about 0.3 GB/s; iostat logged alongside).

### F_NOCACHE pread at 4 KiB-aligned random offsets

`thr` is the number of threads, each with one read in flight.

| Read size | thr | GB/s | p50 ms | p99 ms |
|---|---:|---:|---:|---:|
| expert, 18,800,640 B | 1 | 10.68 | 1.65 | 3.74 |
| | 2 | 12.57 | 2.89 | 6.62 |
| | 4 | 13.58 | 5.50 | 8.90 |
| | 8 | 13.45 | 11.20 | 15.63 |
| | 16 | 13.69 | 22.03 | 30.77 |
| weights of one expert, 17,694,720 B | 1 | 11.35 | 1.50 | 2.06 |
| | 4 | 13.53 | 5.17 | 7.26 |
| | 16 | 13.82 | 20.57 | 23.07 |
| one FP4 tensor, 5,898,240 B | 1 | 9.47 | 0.60 | 0.98 |
| | 4 | 13.73 | 1.71 | 2.32 |
| | 16 | 13.98 | 6.80 | 7.46 |
| scales of one expert, 1,105,920 B | 1 | 4.44 | 0.24 | 0.31 |
| | 4 | 12.22 | 0.35 | 0.61 |
| | 16 | 13.77 | 1.29 | 2.00 |
| one scale tensor, 368,640 B | 1 | 1.86 | 0.15 | 1.25 |
| | 8 | 11.89 | 0.23 | 0.46 |
| | 16 | 12.90 | 0.43 | 0.92 |
| 4 MiB piece | 1 | 8.10 | 0.51 | 0.77 |
| | 2 | 13.14 | 0.62 | 1.14 |
| | 4 | 13.72 | 1.20 | 1.76 |
| | 8 | 13.84 | 2.40 | 3.14 |
| 2 MiB piece | 2 | 12.14 | 0.33 | 0.51 |
| | 4 | 13.54 | 0.61 | 0.98 |
| | 8 | 13.75 | 1.20 | 1.74 |

What the table shows:

- The SSD saturates at **13.7 to 13.9 GB/s** once about 4 reads of 2 MiB or more are in flight.
- Sequential reads (`seq`, with `F_RDAHEAD`) are no faster: 10.8 to 13.6 GB/s.
- One expert read alone takes **1.65 ms**. Split into 4 MiB pieces on 4 readers, it takes about **1.37 ms**
  (18.8 MB at 13.7 GB/s).
- For comparison, the DGX Spark's SSD gives 11.35 GiB/s (12.2 GB/s) to the CUDA engine's pattern (technical report).
  This Mac's is about 12% faster.

### Two findings that shaped the design

1. **Misaligned reads go through the buffer cache, even with F_NOCACHE.** A read skips the buffer cache only when both
   the file offset and the destination are 4 KiB-aligned. Otherwise macOS reads through the buffer cache. That is
   about half the speed (5.0 to 5.7 GB/s from one thread at expert sizes), and it leaves the file's pages cached:
   70% of the 100 GiB test file was resident after a few misaligned runs.

   The experiment (1 GiB regions of a fresh file, 18.8 MB reads, one thread):

   | Offset alignment | Destination alignment | Pages cached after | GB/s |
   |---|---|---:|---:|
   | 4 KiB | 16 KiB | 0% | 11.9 |
   | 4 KiB | 16 KiB + 4096 | 0% | 11.8 |
   | 4 KiB + 4096 | 16 KiB + 4096 | 0% | 11.8 |
   | 4 KiB | 16 KiB + 16376 | 94% | 10.3 |
   | 4 KiB | 16 KiB + 8 | 94% | 9.1 |
   | 4 KiB + 8 | 16 KiB | 94% | 9.0 |

   The checkpoint's expert extents are not 4 KiB-aligned (see section 2), so the cache reads the 4 KiB-aligned range
   around each extent and then moves the bytes down into place.
2. **The first run of the benchmark was wrong.** It showed up to 86 GB/s. The file it had just written was still in the
   buffer cache, and its misaligned and buffered rows filled the cache further. The `cached` column now catches that,
   and the uncached aligned rows run first.

Other measurements:

- A 17.7 MB `memmove` (the move after an aligned read) costs 0.36 ms on one core on a quiet machine. Inside the cache,
  with the machine loaded by other agents, it measured 0.5 to 0.7 ms per expert.
- Writing to the SSD runs at 7.0 to 12.7 GB/s.

## 2. Which bytes make one routed expert

The checkpoint stores `layers.L.ffn.experts.E` (and `mtp.S.ffn.experts.E` for the drafter) as six tensors:

| Tensor | dtype | Shape | Bytes |
|---|---|---|---:|
| `w1.weight` (gate), `w3.weight` (up) | I8: FP4 E2M1 two per byte, low nibble first | [2304, 2560] | 5,898,240 each |
| `w2.weight` (down) | I8 | [5120, 1152] | 5,898,240 |
| `w1.scale`, `w3.scale` | F8_E8M0, one per 32 inputs | [2304, 160] | 368,640 each |
| `w2.scale` | F8_E8M0 | [5120, 72] | 368,640 |
| **One expert** | | | **18,800,640** |

How the shards lay them out:

- Each shard writes all of a layer's scales first, then all of its weights. Each group is in w1, w2, w3 order and
  contiguous per expert. Shards 3 to 42 hold one layer each, and experts are in name order (0, 1, 10, 100, ...).
- So **one expert is two extents of one shard**: 17,694,720 bytes of weights (w1 | w2 | w3) and, elsewhere in the same
  shard, 1,105,920 bytes of scales (s1 | s2 | s3).
- `scan_checkpoint` checks this for every expert. On the full checkpoint (48 shards, all complete), all 15,744 experts
  are two extents; none is split and none is missing.
- The extents start at offsets that are 0 or 8 mod 16. Their offsets mod 4096 are anywhere: for weights the value is
  one per shard (816, 2568, 3928, ...), and for scales it varies between experts.

The upstream CUDA engine does the same for DeepSeek: raw byte ranges of the shards, no converted file
(`models/deepseek_v41/experts.cu` `expert_srcs`, `io_uring.cu`). It reads them with O_DIRECT, rounded to 4 KiB, through
a staging buffer. Its f11 and f12 files are only for BF16 experts of other models.

### Slot layout

The slot stride is 18,825,216 bytes (1,149 pages of 16 KiB):

```
0            w1   5,898,240 B      FP4 [2304][2560]
5,898,240    w2   5,898,240 B      FP4 [5120][1152]
11,796,480   w3   5,898,240 B      FP4 [2304][2560]
17,694,720   (16 KiB gap: room for the aligned read's overhang)
17,711,104   s1   368,640 B        UE8M0 [2304][160]
18,079,744   s2   368,640 B        UE8M0 [5120][72]
18,448,384   s3   368,640 B        UE8M0 [2304][160]
18,817,024   (8 KiB gap)
```

- The fixed offsets are `SlotOffsets::` in `layout.h`. Slot s starts at `s * expert_bytes()` in `pool()`.
- w1 and s1 are 16 KiB-aligned, and every tensor is at least 16-byte aligned.

### A packed copy of the experts (designed, not built, not run)

The move after each aligned read costs 0.4 to 0.7 ms per miss, on a 1.4 ms read. A one-time conversion would remove
it, and turn two reads per expert into one:

- What it writes: `experts-LL.bin` per group, expert e at `e * 18,825,216`, already in the slot layout above.
- Its cost: 289 GB more on disk (1.5 TB free now), and about 1 to 2 minutes at the measured 7 to 12 GB/s write and
  13.7 GB/s read.
- What changes in the cache: `ExpertSource` takes one extent per expert, `dst` 0, with offset and length page-aligned,
  so no move is needed. `ShardSource` stays as the fallback when the file is absent.
- Verifying it: CRC32C per expert against the shards at conversion time. The bytes are the checkpoint's bytes, only
  placed differently.

This changes no weight, so quality is not affected. It needs a decision because it doubles the disk footprint of the
experts.

## 3. The cache and the store

### Engine interface (`experts.h`, as `docs/mac/engine.md` expects)

| Function | What it does |
|---|---|
| `Store *open(Ctx*, st::Model*, const ModelCfg&, int64_t cache_bytes, std::string &err)` | `cache_bytes >= 0` gives bytes; `< 0` gives a slot count. Clamped to one `MTLBuffer` (see Memory below). Checks that every expert of the 43 groups is in a complete shard. |
| `close`, `slots`, `free_slots`, `expert_bytes(x, group)` (= 18,825,216), `pool(x)` | |
| `lookup(Store*, Step&, int n, const Route&)` | GPU, one thread: `ids` -> `slot` / `hit` through the device slot table `int32 [43][384]`, and `miss = {count, distinct missing ids by position, then rank}`. |
| `int resolve(Store*, int n, const Route&)` | Host. Pins the route's distinct experts, including the hits pass 0 reads. Gives each miss a slot and starts its read. Writes every entry's slot into `r.slot`. Prefetches `r.guess` for group + 1, within the main layers or within the drafter's. Returns how many are still reading, so 0 means no wait. A guess that landed after the GPU's lookup is resolved as present. |
| `bool wait(Store*, int group, uint64_t timeout_ns, std::string&)` | Until the group's reads have landed. The slot table entry is written when the bytes are in place, never before. |
| `release(Store*, int group)` | Drops the group's pins. |
| `stats`, `keys` (most used first), `warm` (free slots only, never evicts), `prefetch_stats` | `prefetch_stats` returns {guesses read, routed and landed, routed and still reading, not routed}. |
| `io_stats(x, &bytes, &wait_s, &blocking)` | Added for `stbl_io_bytes`, `stbl_read_wait`, `stbl_blocking`. |
| `hold(x, on)` | Added for Engram's priority (below). |

The pins work as the engine's step needs them:

- A slot is evicted only when it has landed and is unpinned.
- `resolve(il)` pins layer il's experts. `release(il - 1)` comes after `S(il)`.
- So the slots the GPU's pass 0 and pass 1 read are never reused under it.
- A slot being read (`Reading`) is never chosen for eviction, including while its bytes are being moved into place.

### `ExpertCache` (`cache.h`)

Slots and keys:

- Slots are spread over one or more MTLBuffers. The store uses one.
- The key is `layer * 384 + expert`, with layers 40..42 being the drafter's `mtp.0..2`.
- Slot states are Free, Reading, Ready and Failed. A slot also carries pins, last use, a guess flag and a generation.

Reads:

- Reader threads (4 in the store) pull 4 MiB pieces from two queues: demand first, then guesses.
- Each piece is a 4 KiB-aligned `pread` with `F_NOCACHE` and `F_RDAHEAD 0` into the slot.
- The last piece of a slot does the moves for the misalignment, outside the lock, while the slot is still Reading.
- A piece that is already reading is never cancelled.

Eviction (the CUDA engine's DeepSeek setting, `expert_store.cu` and `evict_scan.cu`):

- Among evictable slots, take the coldest `tail_frac` = 0.5 by last use.
- From those, evict the one with the lowest decayed routing count, where each route adds `exp((position - pos0) / 128)`
  and the counts are renormalised when the exponent passes 600.
- Ties go to the older slot.
- The store advances the position by n at each resolve of group 0. The drafter's groups do not advance it.

Guesses are settled as the CUDA engine settles them:

| Guess state when its layer routes | Routed to | Not routed to |
|---|---|---|
| Landed | hit | demoted (last use 0, so first to go) |
| Reading | promoted: its unread pieces go to the demand queue | abandoned: the slot is freed when its in-flight pieces land |
| Not started | promoted | cancelled: the slot is freed at once |

A second prefetch for a layer replaces that layer's earlier guesses that are not guessed again.

**Engram's priority** (`docs/mac/engram.md` asks for it). Engram's 48 to 96 small row reads per token slow from about
0.6 ms to 1.2 to 1.8 ms median, and up to 28 ms p99, behind expert streaming. Two changes address it:

1. The store runs 4 readers instead of 8. 4 x 4 MiB in flight already reach 13.7 GB/s, so the SSD queue is shallower
   at no throughput cost.
2. `hold(x, true)` stops starting guessed pieces and keeps at most one demand piece (4 MiB, about 0.3 ms) in flight
   until `hold(x, false)`. The engine should call it right before `engram::begin` queues a token's rows, and release it
   at `rows_ready` (request below).

Tested (`test_cache` "hold"): guesses do not start while held, demand reads still complete, and the guesses go on
release.

**Memory.**

- 18,825,216 B per slot.
- The engine's 90 GiB cap leaves about 70 to 72 GB, which is 3,700 to 3,830 slots.
- **One `MTLBuffer` is at most 86.59 GB on this device (`maxBufferLength`), so at most 4,599 slots (80.6 GiB).** The
  engine binds a single `pool`. A cache above 80.6 GiB would need a second pool buffer, and `linear::routed` would have
  to take (buffer, offset) per slot. Not needed under the 90 GiB cap.
- Small fixed costs: the device slot table is 66 KB and each reader thread's pieces are in the slots themselves.
- The UBC stays empty for expert reads, because the reads are aligned and use F_NOCACHE.

## 4. The simulator and the decode speed the I/O allows

### What the simulator does

`expert_sim` replays a route trace (text: `routes <layers> <experts> <topk>`, then `<token> <layer> <ids...>` per line)
through the cache policy. That policy is a copy of `ExpertCache`'s, checked against the real cache acquire by acquire
in `test_cache`. The timing model:

- **SSD:** n misses of one layer take `max(1.37 ms, n x 18.8 MB / rate(n))`, with the measured rate of 13.1 to
  13.8 GB/s.
- **Guesses:** a fraction `cover` of a layer's misses start `lead` ms early, and `waste` adds unused reads to the SSD's
  busy time.
- **Steps:** a step verifies k positions, looks up their union once per layer, and yields `accepted` tokens.
- **Output, per produced token:** misses, GB read, SSD busy ms, stall ms, and tok/s = 1000 / (GPU ms + stall ms).

### Check against the real machine

`cache_replay` runs `ExpertCache` on the real shards with 500 slots, 8 readers, a synthetic trace and no GPU:

- Its misses per token were 133.52, the simulator's exactly the same.
- The measured wait was 205 ms per token against the simulator's 183 ms. The effective rate while waiting was 12.2 GB/s
  against the model's 13.7, a gap of 12%.
- The difference is the move after aligned reads (0.69 ms per expert in that run) and other agents' load on the
  machine.
- So the simulated stall below is about 10% optimistic, until the packed copy removes the moves.

### Routes

There are no real route traces yet: the `ref` and `engine` modules will produce them. Upstream ships no expert-usage
data for DeepSeek (no heat or calibration file; `calib.cu` measures only the machine).

Until then the synthetic routes do this per layer:

- A fixed Zipf popularity, exponent 1.0, over a random order of the 384 experts.
- Each top-6 pick re-draws with probability `reuse` from the same layer's picks of the last `window` tokens.

The parameters are calibrated to the CUDA engine's reported misses (technical report): 12.6 routed-expert misses per
token of 240 with the Spark's 104 GiB (5,931-slot) cache, base engine, one token per step.

| Trace | reuse | window | Misses/token at 104 GiB |
|---|---:|---:|---:|
| A | 0.80 | 128 | 11.2 |
| B (harder) | 0.85 | 512 | 19.5 |

Real routes will replace both. Rerun with `expert_sim --trace FILE --gib 65,72,80,90`.

### Results: one token per step, guesses on

Settings:

- 2,000 tokens after 1,000 warm-up tokens. Guesses cover 40% of misses, 0.6 ms early (the engine's estimate of when
  il + 1's guesses land), with 30% extra reads.
- GPU time is the engine's budget estimate of 21 ms per token (`docs/mac/engine.md` section 4).
- The I/O ceiling is the speed if every read overlapped compute: 1000 / max(SSD busy ms, GPU ms).

**Trace A**

| Cache | Slots | Hit rate | Misses/token | GB read/token | Stall ms/token | tok/s | I/O ceiling tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65 GiB | 3,707 | 87.9% | 29.0 | 0.71 | 37.1 | 17.2 | 20.3 |
| **72 GiB (90 GiB cap)** | 4,106 | 90.1% | 23.9 | 0.58 | 31.0 | **19.2** | 25.1 |
| 75 GiB | 4,277 | 90.8% | 22.1 | 0.54 | 28.8 | 20.1 | 27.4 |
| 80 GiB (100 GiB cap) | 4,562 | 91.9% | 19.4 | 0.47 | 25.6 | 21.5 | 31.5 |
| 80.6 GiB (one MTLBuffer's limit) | 4,597 | 92.0% | 19.1 | 0.47 | 25.2 | 21.6 | 32.1 |
| 90 GiB | 5,133 | 93.6% | 15.4 | 0.38 | 20.6 | 24.0 | 40.5 |
| 104 GiB (Spark's) | 5,931 | 95.4% | 11.2 | 0.27 | 15.2 | 27.6 | 47.6 |

**Trace B (harder)**

| Cache | Hit rate | Misses/token | Stall ms/token | tok/s |
|---|---:|---:|---:|---:|
| 65 GiB | 82.3% | 42.4 | 52.6 | 13.6 |
| 72 GiB | 84.6% | 36.9 | 46.3 | 14.9 |
| 80 GiB | 86.9% | 31.5 | 40.0 | 16.4 |
| 90 GiB | 89.3% | 25.8 | 33.3 | 18.4 |
| 104 GiB | 91.9% | 19.5 | 25.8 | 21.4 |

### Verify steps of 3 positions

With 2.2 accepted tokens per step (an assumption; the real acceptance comes from `dspark`) and 46.2 ms of GPU per step,
on trace A:

| Cache | tok/s |
|---|---:|
| 65 GiB | 14.7 |
| 72 GiB | 16.6 |
| 80 GiB | 18.9 |
| 90 GiB | 21.4 |

On trace B, 72 GiB gives 12.2 tok/s.

The synthetic trace makes the 3 positions independent consecutive tokens. Real verify positions share more of their
experts, so this case is pessimistic and the least certain of all.

### What it means

- **What the cap costs.** Going from the 100 GiB cap (about 80 GiB of cache) to the 90 GiB cap (about 72 GiB) costs
  about 4.5 misses per token. That is about 6 ms of stall, or roughly 2.3 tok/s at this operating point (21.5 to 19.2
  on trace A). Each GiB of cache is worth about 0.6 to 0.7 misses per token, about 0.85 ms.
- **Against the target.** The routes matter more than anything else here.
  - On trace A, decode reaches the 22.2 tok/s target only at about 82 GiB or more. That is just past one MTLBuffer,
    and above both caps.
  - At the 90 GiB cap, the I/O allows about 19 tok/s on trace A and about 15 on trace B, unless more of the misses are
    hidden behind compute.
  - The CUDA engine hides more with its stall-time lookahead (running il + 1's front early to choose reads; report:
    coordinated prefetch +4.6%, all mechanisms +8.9%).
- **The SSD itself is not the limit.** The SSD runs at 13.7 GB/s while the reads average 0.5 to 0.7 GB per token, about
  45 ms of SSD time at 20 tok/s, out of 50. The limit is the latency of each layer's few misses, about 1.4 ms each,
  that nothing overlaps. Hiding it needs earlier, better guesses, not more bandwidth.

## 5. Tests (`make -C stbl/mac/experts test`, all pass)

| Test | What it checks |
|---|---|
| `test_layout` | A synthetic shard in the checkpoint's order: 2 extents per expert, bytes equal the named tensors. The real checkpoint: 48 shards complete, 43 expert groups, 15,744 experts as 2 extents, 0 split, 0 problems. 10 experts read through the map equal their named tensors byte for byte. |
| `test_cache` | Run plain and under ThreadSanitizer. On a synthetic shard-like file, misaligned by 8 bytes like the checkpoint: contents of every slot after aligned reads and moves; duplicates; hits and misses; three buffers; all slots pinned leading to a refused acquire; a failed read leading to `wait` false and the slot reusable; the eviction order (count versus recency); guesses landed, demoted, cancelled, abandoned, promoted and late; `hold`; 300 random steps with 8 readers and guesses with every slot's content checked; the simulator's policy agreeing with the cache on every acquire; a Metal kernel summing each slot through `slot_refs` matching the CPU. On the real checkpoint: 6 experts read by the cache equal their 36 named tensors. |
| `test_sim` | Trace save and load; one miss per distinct expert with a cache holding all; LRU against count-kept behaviour; zero stall when warm; cold stall equal to 40 x read_ms(6); a step's union looked up once; guesses shortening the wait and not the SSD time. |
| `test_store` | On the real checkpoint with core's context and reader: the GPU lookup's miss list (12 entries, 10 distinct, in order); `resolve` / `wait` giving slots whose bytes at `slot * expert_bytes` in `pool()` equal the named tensors; the same route giving all hits with the same slots and nothing to wait for; guesses for layer 4 landing and then hitting on the GPU (`prefetch_stats` 3 issued, 3 hit); a pinned layer surviving 210 further reads into a 160-slot cache; evicted experts being -1 in the device table; the drafter's group 41 (mtp.1, top 3 of 128); `keys`; `warm` into a new store followed by a GPU hit. |

Times measured in the tests, on a machine loaded by other agents:

- 6 experts (112.8 MB) from cold: 4.7 to 31 ms.
- Moves: 0.5 to 0.7 ms per expert.

Tools:

- `stbl/build/mac/experts/ssd_bench run FILE`: the matrix above. Also `make FILE GiB` and `one ...`.
- `expert_sim [--trace F] --gib ...`, and `--calibrate`.
- `cache_replay --slots N --readers R --piece MiB [--guess-oracle P] [--gpu-ms-layer MS]`. It uses N x 18.8 MB of
  memory, so keep N at or below 1,000 for under 20 GB.

## 6. Not done

- **Real route traces.** Everything in section 4 rests on calibrated synthetic routes. When `ref` or `engine` writes
  traces, rerun `expert_sim --trace`.
- **The packed aligned copy** (section 2). It is designed but not written. It would remove the 0.4 to 0.7 ms move per
  miss.
- **The stall-time lookahead** (CUDA `STBL_SPEC`, `guess_front.cu`): running il + 1's front early on a second queue only
  to pick reads. That belongs to the engine and block; the store already settles such guesses.
- **Accept-heat** (`accept_heat.h`, off by default upstream): subtracting counts of experts routed only by rejected
  draft positions. The policy has no hook for it yet.
- **A second pool buffer** for caches above 80.6 GiB. Not needed under the 90 GiB cap.
- **The prefetch queue's depth** is not capped by count. Guesses yield to demand pieces and are dropped when their
  layer routes, but a burst of 32 guesses queues 32 x 5 pieces.
- **Timings with the GPU running the model alongside.** The SSD's reads and the GPU's memory traffic share the memory
  system. This was not measured.

## 7. Requests to other modules

- **engine.**
  - Call `experts::hold(x, true)` right before `engram::begin` queues a token's rows, and `hold(x, false)` at
    `rows_ready`.
  - Read `experts::io_stats` for `stbl_io_bytes`, `stbl_read_wait` and `stbl_blocking`.
  - Both functions are in `experts.h` but not in the expected header yet.
  - The cache is clamped to 4,599 slots (80.6 GiB, one MTLBuffer). The engine's "about 82 GiB" under the 100 GiB cap
    would be clamped.
  - Write route traces (`<token> <layer> <ids...>`) from a run, for the simulator.
- **linear.**
  - `routed` reads slot s at `s * expert_bytes(x, group)` in `pool(x)`, with the six tensors at `SlotOffsets::`
    (`layout.h`; s1 is at 17,711,104, not right after w3).
  - All tensors are 16 KiB-aligned (w1, s1) or at least 16-byte aligned.
- **ref.** Route traces from the official implementation on a few bench prompts (40 layers x top-6 ids per token), to
  replace the synthetic routes.
- **dspark.** Its experts are groups 40..42 of the store (`mtp.0..2`, 128 experts, top 3). It needs the same handshake
  (`lookup`, `resolve`, `wait`, `release`). The measured acceptance per verify step would replace the 2.2 assumed
  above.
