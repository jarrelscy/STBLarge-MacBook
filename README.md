<!-- README.zh-CN.md is this page in 简体中文: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD-streaming inference engine that eliminates waiting on the disk and pushes the machine to its limit.</b></p>

<p align="center">
  <a href="docs/STBLarge-technical-report.pdf"><img src="https://img.shields.io/badge/docs-Technical_report-blue" alt="docs: Technical report"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-green" alt="License: AGPL-3.0"></a>
</p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

## This branch: DeepSeek-V4.1-Flash-1214 on Apple silicon (Metal)

Branch `mac-dsv41` runs DeepSeek-V4.1-Flash-1214 on a 128 GB Apple M5 Max with Metal kernels. It uses the
released weights as they are: FP8 with 32x32 block scales, FP4 routed experts and BF16. Nothing is
requantized. The Python front end (`stblarge run`, `stblarge serve`, `scripts/bench_suite.py`) is upstream's,
unchanged. The engine behind it is new and lives in `stbl/mac/`. It builds `stbl/libstbl.dylib` and
implements the same C interface as the CUDA engine (`stbl/stbl.h`).

It is a work in progress. It produces correct text. Its average decode speed is 99% of one DGX Spark's.

### Speed

Decode speed in tokens per second, from `scripts/bench_suite.py` at its defaults: one sample per process,
cold start, greedy, DSpark drafting on. Measured on an Apple M5 Max (40-core GPU, 128 GB): under the default 90 GiB
memory cap at commit `0d19ffc` (2026-12-21), under a 100 GiB cap (`STBL_MEM_CAP_GIB=100`) at `43e2be9` (2026-12-20). Both write
the same tokens. Spark figures are upstream's chart.

| Sample | Mac, 90 GiB cap | Mac, 100 GiB cap | DGX Spark |
|---|---:|---:|---:|
| Code, C | 29.9 | 32.5 | 31.0 |
| Code, Python | 25.8 | 28.3 | 26.7 |
| Tool call, simple | 25.8 | 28.0 | 26.4 |
| Tool call, parallel | 21.1 | 23.2 | 26.2 |
| Tool call, multiple | 25.2 | 28.1 | 26.2 |
| Airline support | 20.4 | 22.6 | 22.2 |
| Chat | 22.8 | 24.1 | 19.3 |
| Long document 1 (15,834-token prompt) | 18.2 | 20.5 | 21.3 |
| Long writing, English | 21.5 | 21.0 | 18.4 |
| Long writing, Chinese | 20.7 | 20.4 | 19.0 |
| Essay, Chinese | 19.6 | 20.4 | 17.4 |
| Story, English | 19.4 | 19.5 | 15.5 |
| **Average of these 12** | **22.5** | **24.1** | **22.5** |

- Long document 2 (a 22,435-token prompt) decodes at 19.9 tokens per second (21.7 under the 100 GiB cap).
- Prefill of the two long prompts is 284 and 293 tokens per second, against the Spark's 277. The prompt pass runs
  layer by layer, so each layer's experts are read from the SSD once per prompt, and the next layer's are read while
  this one computes. Its attention runs 128 rows per call, with each row's sums in the same order as before.
- What limits decode is reading routed experts from the SSD. The expert cache is 75.6 GiB under the 90 GiB cap and
  85.6 GiB under the 100 GiB cap, against about 104 GiB on the Spark.
- Under the 100 GiB cap the cache takes two Metal buffers, since one is at most 80.6 GiB on this GPU
  (`docs/mac/experts.md`, "Memory"). Before, it stopped at 80.6 GiB, for an average of 23.2 (at `12383f0`, before
  exact drafting). The process's peak footprint is 99.0 GiB, on the 22,435-token prompt, and macOS did not swap during
  the run. macOS can still swap at this cap when other large apps are open.
- Since drafting became exact (see Quality), drafting-on runs write the drafting-off text. Some samples changed
  text and so changed speed: Airline support 20.6 to 19.3, Story 19.9 to 18.8, Chat 21.5 to 22.9.
- The speed went from 19.4 to 22.3 in these changes:
  - The expert store guesses only one layer ahead (`STBL_MAC_LOOKAHEAD`, default 1, was 3).
  - The drafter's routed experts go through the expert store, as the model's own do. This took 6.7 GiB of
    fixed memory off and gave it to the cache.
  - The prompt pass leaves each layer's most used experts in the cache. Before, the cache held mostly the last
    layers' experts after a prompt, and decode started by missing the first layers'.
  - The embedding table is read from the checkpoint a row at a time, 1.2 GiB more cache.
  - The stall-time guess takes 7 experts per position (was 8).
  - Guessed reads use at most 3 of the 4 SSD reader threads, so a stalled layer's own reads start at once.

### Quality

- Every weight keeps the bits of the released checkpoint. Activations are quantized as the official code
  quantizes them, and sums are kept in FP32.
- Against the official implementation, run on this Mac's CPU (`ref/mac/`), the logit differences are, at the
  median, the same size as the official implementation's own differences when only its chunking changes. The
  largest differences are somewhat bigger (6.8 against 4.5).
- With drafting off, the output is identical across cache sizes, and with the stall-time guess on or off. Each
  speed change above was checked to give identical tokens.
- With drafting on, the output is the same tokens as with drafting off, and the same from run to run. Every
  kernel of a forward gives a position the same bits whatever the forward's row count (up to 8): the matrix
  kernels keep the one-row order at 2 to 8 rows (`docs/mac/linear.md`, "Row-count independence";
  `tests/mac/engine/rowcount.py` checks every stage of every layer). Drafting-off output is unchanged, and the
  speed cost is won back by faster exact kernels.

### Serving

- `stblarge serve` closes a connection when a read or write waits longer than `--io-timeout-s` (60 s), for
  example when a client stops reading a stream. Bad requests get a 400 or 413 reply.
- When a client leaves during a prompt pass, the pass stops within about a second, and the engine goes back to
  its state before the request.
- A second SIGINT or SIGTERM cuts the running request; a third exits at once.
- On macOS `stblarge serve` no longer keeps `--mode agent`'s reserve by default. The 90 GiB cap already leaves the
  rest of the machine free, so the reserve only shrank the expert cache: 62.4 GiB before, 73.2 GiB now.
  `--reserve GIB` or `--mode agent` gives the old behaviour. Serve also keeps the expert pool resident through idle
  time (`STBL_MAC_POOL_RESIDENT_MS=100`), so the first request after a pause starts faster (TTFT 1.94 to 1.34 s).
  Details: `docs/mac/decode-small.md`.
- `--kv-shared HOST:PORT` (or `STBL_KV_SHARED`) also keeps prefix snapshots in a Kvrocks or Redis server that other Macs
  running the same model and engine build can reach. On a local miss the server looks there, for at most 3 s
  (`--kv-shared-deadline-s`), before it prefills; new snapshots are pushed in the background. If the server cannot be
  reached, the local disk is used as before. The password is read from `~/.config/lmcache-shared/kvrocks.pass`
  (`--kv-shared-pass-file`). Keys are `stbl-mac@<namespace>@prefix@<hash>@...` with a 7-day expiry. The namespace
  holds the served model name and a hash of the engine sources, its switches and a sample of the weights, so two
  different checkpoints never share states. See `stbl/kv_shared.py`.

### ANE prefill (opt-in)

`STBL_MAC_ANE=1` runs part of each long prompt pass on the Neural Engine: the attention's dense projections and the
shared expert. Prompts of 4,096 tokens or more start a helper process (`stbl_ane_helper`) that holds the ANE models.
While it runs, the last 15.1 GiB of the expert cache is given back to make room for it. The helper exits before decode,
so decode keeps the full cache. Shorter prompts never start it. Without the variable the engine is unchanged and writes
the same tokens. Details: `docs/mac/ane.md`.

Prefill on lbv2-66f39aa7 (15,834 tokens), 90 GiB cap, single runs with other apps open:

| | ANE off | ANE on |
|---|---|---|
| bench (`scripts/bench_suite.py`) | 260 tok/s | 320-344 tok/s |
| `stblarge serve` | 174-191 tok/s | 338 tok/s |

Decode after the prompt is about the same either way, since the cache is the same size (serve: 14.4 tok/s off,
15.7 on). On a quiet machine (rounds 1-2 in the doc) prefill went from 285-289 to 389-401 tok/s, and chip energy
per prompt token from 0.21 to about 0.14 J.

### What you need

- An Apple silicon Mac with 128 GB of memory. Tested only on an M5 Max.
- Xcode 26 with its licence accepted (`sudo xcodebuild -license accept`).
- [`uv`](https://docs.astral.sh/uv/) and Python 3.12.
- About 810 GB of free disk: 510 GB for the checkpoint and 296 GB for the packed copy of the experts.

### Quick start: one command

```bash
curl -fsSL https://raw.githubusercontent.com/jarrelscy/STBLarge-MacBook/mac-dsv41/scripts/mac-setup.sh | bash
```

It checks the Mac (Apple silicon, 128 GB, Xcode and its licence, free disk), installs `uv` if needed, clones and
builds the engine, downloads the checkpoint (510 GB, resumes if cut off), writes the packed experts (296 GB) and
starts a chat. Each step is skipped when it is already done, so after an interruption run it again.
`STBL_DRY_RUN=1` only checks the Mac and says what it would download; `STBL_NO_RUN=1` sets up without starting
the chat; `STBL_MODEL_DIR` and `STBL_DIR` choose where the model and the code go. The steps it runs are below.

### Install and run (by hand)

```bash
git clone --branch mac-dsv41 https://github.com/jarrelscy/STBLarge-MacBook.git && cd STBLarge-MacBook
uv venv .venv --python 3.12 && . .venv/bin/activate && uv pip install -e .
make -C stbl/mac                      # builds stbl/libstbl.dylib
```

Download the checkpoint (about 510 GB) to `~/models/DeepSeek-V4.1-Flash-1214`. The tested revision is
`1589ebaad349c28fa53ee02584ff0b48c1728522`.

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir ~/models/DeepSeek-V4.1-Flash-1214
```

Write the packed copy of the routed experts. This is a one-time step of a few minutes that writes 296 GB to
`~/models/DeepSeek-V4.1-Flash-1214.mac-experts`. Each expert becomes one page-aligned block, so a cache miss
is one direct read. Without it, the engine reads from the shards; a lone miss then takes 3.1 ms instead of
1.9 ms, and the simulator puts decode about 25% slower.

```bash
make -C stbl/mac/experts pack
stbl/build/mac/experts/pack --rev 1589ebaad349c28fa53ee02584ff0b48c1728522
stbl/build/mac/experts/pack --check --deep   # optional: re-reads every expert and checks its CRC
```

Then run it as upstream does:

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214            # chat in the terminal
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214          # HTTP API on port 8008
```

### Memory

The engine keeps about 18 GiB of weights resident: attention, shared experts, the head, the DSpark drafter
and Engram's small parts. Everything left under the cap is the expert cache.

- The default cap is **90 GiB**. That leaves room for macOS and a few apps.
- Use `--mem-cap 100` (or `STBL_MEM_CAP_GIB=100`) when little else is open. It is about 8% faster on average (24.1 against 22.3 tokens per second).
- Upstream's `--reserve`, `--headroom` and `--cache-max-gib` still work.
- Nothing else large can run at the same time.

### Benchmark

```bash
python scripts/bench_suite.py fetch && python scripts/bench_suite.py build
python scripts/bench_suite.py run OUT SAMPLE --lib stbl/libstbl.dylib   # one sample; repeat for each
python scripts/bench_suite.py summary OUT
```

### Where things are

| Path | What it is |
|---|---|
| `docs/mac/PLAN.md` | The plan: goals, quality bar, modules |
| `docs/mac/<module>.md` | Each module: what it computes, how it was checked, measured times, what is not done |
| `stbl/mac/core/` | Metal context, checkpoint reader, FP8 / FP4 / BF16 decoding |
| `stbl/mac/linear/` | FP8 and BF16 matrix kernels for 1 to 16 rows, and the fused FP4 expert kernels |
| `stbl/mac/experts/` | The SSD expert stream: cache, reader threads, packed copy, simulator |
| `stbl/mac/attn/` | Attention of all 40 layers: compressed KV, indexer, candidate blocks |
| `stbl/mac/block/` | mHC, router, shared expert, embedding, screened output head |
| `stbl/mac/engram/` | Engram on layers 1 and 14, rows read from the SSD |
| `stbl/mac/dspark/` | The DSpark drafter and the draft-and-verify protocol |
| `stbl/mac/prefill/` | The layer-wise prompt pass |
| `stbl/mac/engine/` | The step, the stall-time guess of the next layer's experts, and the C interface |
| `ref/mac/` | The official implementation on the CPU, golden data, comparisons |

### Next

1. A lone expert miss takes about 1.9 ms to read, more than one layer's compute. Answers with few accepted drafts
   (chat, stories) read only 7 to 8 GB/s of the SSD's 13.7, waiting on misses one layer at a time.
2. The stall-time guess held its layer until it finished, even when the layer's reads landed first. It is now committed
   only if the reads are still going when the GPU reaches it (`STBL_MAC_SPEC_LAZY`, docs/mac/engine.md); what still
   holds layers is 0.25 to 0.5 s per 512 tokens. Letting those go too needs the guess's attention to write to scratch
   rows of its own.
3. Compute each missing expert as soon as its read lands. Measured, it would save about 36 us per extra miss (0.17 s per
   512 tokens on chat), less than the extra waits and dispatches every layer would carry: not worth it as such.
4. Guesses are mostly right but late. On chat (512 tokens), of the guesses issued, 5,025 of 9,965 router guesses and
   3,010 of 5,132 stall-time guesses were routed, but only 749 had landed by then. A guess that is not routed is already
   cancelled if it has not started (4,455) or cut short if it is reading. What they read is about 35 GB of the 240 GB
   (`STBL_MAC_GUESS_STATS`). Reading less does not by itself help: fewer router guesses (`STBL_PREFETCH` 3 or 4) read
   8 to 19 GB less and run 0.5 to 3% slower. Dropping the stall-time guess's 7th per position, almost never routed,
   saves 2 to 10 GB at the same or better speed (now the default). By offline study of route logs, the previous token's
   routing at the same layer is a worse guess (54% right, against 82% for the router guess), and guessing two or more
   layers ahead was already dropped (`STBL_MAC_LOOKAHEAD`). What would help is guesses that land earlier.
5. Faster prefill of short prompts (under about 1,000 tokens), which still wait on SSD reads.

The Metal work builds on [Yide-Milo-Li/STBLarge-MacBook](https://github.com/Yide-Milo-Li/STBLarge-MacBook)'s
earlier Metal port (its dispatcher and SSD expert cache design). Licence: AGPL-3.0, as upstream.

---


## Upstream: STBLarge on the DGX Spark


**Single NVIDIA DGX Spark • 131 GB memory • single stream • cold start**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for each supported model on one DGX Spark" width="880">
  </picture>
</p>

<details>
<summary>GLM-5.3-Flash</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-glm-dark.png">
    <img src=".github/assets/speed-glm.png" alt="Speed of each sample and the average, for GLM-5.3-Flash on one DGX Spark" width="880">
  </picture>
</p>
</details>

<p align="center">If you find STBLarge useful, a star helps more people find it. ⭐️</p>

## Beyond the Single DGX Spark

The engine is mainly developed and tested on only one NVIDIA DGX Spark. If you have other machines, I would be glad to work with you to bring this method to them, and what you built will be shown below:

<details>
<summary>NVIDIA DGX Spark + ASUS Ascent GX10 connected by 200G DAC cable</summary>

By [azampatti](https://github.com/azampatti) with DeepSeek-V4.1-Flash-1017, from main's `bench_suite.py` at its default settings, on a kernel with 64K pages:

| Sample | Two machines, decode tokens/s |
|---|---|
| c-hashtable | 42.65 |
| py-lru | 37.16 |
| bfcl-simple_python_0 | 29.63 |
| bfcl-parallel_0 | 30.17 |
| bfcl-multiple_0 | 33.04 |
| tau-airline-113 | 29.60 |
| chat | 24.06 |
| lbv2-66fcf2f2 | 27.09 |
| lbv2-66f39aa7 | 24.26 |
| lbw-en-98 | 23.94 |
| lbw-zh-95 | 21.76 |
| zh-essay | 21.02 |
| en-story | 20.99 |

Decode **28.1 tokens/s** on average, **up to 42.7**. Prefill **368 tokens/s**. The output tokens are the same as on one machine. To set it up, see [docs/cluster](docs/cluster/README.md).

</details>

<details>
<summary>Two NVIDIA DGX Sparks connected by ConnectX-7 at 200 Gb/s</summary>

By [hiboute](https://github.com/hiboute) with DeepSeek-V4.1-Flash-1214, with the experts split between the two machines by usage, on 7 samples cut at 1,024 tokens:

| Sample | Two machines, decode tokens/s |
|---|---|
| c-hashtable | 41.27 |
| py-lru | 36.49 |
| en-story | 21.57 |
| zh-essay | 21.09 |
| chat | 25.24 |
| bfcl-simple_python_0 | 29.34 |
| bfcl-multiple_0 | 36.47 |

Decode **30.2 tokens/s** on average, **up to 41.3**. The output tokens are the same as on one machine. How it was measured is in [docs/cluster/04-usage-split.md](docs/cluster/04-usage-split.md).

</details>

Before you open a pull request, please read [CONTRIBUTING.md](CONTRIBUTING.md).

## Philosophy

The quality of the model output is always the first priority. We speed models up through GPU engineering, I/O scheduling, and runtime design, instead of quantizing them and trading quality for speed. (Quantized checkpoints are welcome too, but the official weights always come first.)

Quality is measured by math, not benchmarks: the weights that compute each token keep the exact bits of the released weights, and the output is compared with the official implementation position by position.

Everything is built from scratch, from first principles, staying as faithful to the official computation and output as floating-point math allows.

With our [core techniques](docs/STBLarge-technical-report.pdf) and ongoing research, we believe limited RAM shouldn't force a trade-off—everyone should be able to run large models fast at their full quality!

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

`stblarge doctor` checks whether the machine has what the engine needs ([docs/doctor.md](docs/doctor.md)).

`stblarge run MODEL` does everything in one step. The first time, it downloads the model and converts it if the model needs that, and then it opens a chat. Later runs start from what is already on the machine, and a download or a conversion that was stopped goes on from where it stopped.

`stblarge serve MODEL` starts an HTTP API server on port 8008. It has `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`, with streaming and tools. Its options are under "Server parameters" below.

**[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214
```

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)** (441 GB download; the one-time conversion takes about 4 minutes; about 776 GB of free space in all)

```bash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (328 GB download; the one-time conversion takes about 30 minutes; about 954 GB of free space in all, of which 257 GB is an intermediate copy that can be deleted afterwards)

```bash
stblarge run zai-org/GLM-5.3-Flash
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (360 GB download and a one-time conversion; about 646 GB of free space in all)

```bash
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next, NVFP4 weights](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)** (106 GB download; 4-bit weights published by a third party)

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

The [abliterated version](https://huggingface.co/huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated) (106 GB download):

```bash
stblarge run huginnfork/Qwen3.8-Flash-Next-NVFP4-Abliterated
```

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (114 GB download and a one-time conversion; about 264 GB of free space in all)

```bash
stblarge run Qwen/Qwen4-35B-A3B
```

`stblarge run` checks the free space before it starts. `stblarge list` shows the models on this machine and the path of that intermediate copy. For a model that needs conversion, `stblarge convert MODEL` downloads and converts it without opening a chat.

<details>
<summary>Launch parameters</summary>

### `stblarge run`

`stblarge run MODEL` downloads the model and makes its converted copies when they are missing, then opens a chat in the terminal. With a prompt after the model, with `-p`, or with text from a pipe, it prints one answer and exits. Piped text goes before the prompt. When the copies cannot be made or used, it runs from the original weights, more slowly, and says why each time it starts. With `HF_HUB_OFFLINE=1`, nothing is downloaded.

- `-p, --prompt TEXT`: one prompt; the answer is printed and the command exits.
- `-n, --max-tokens N`: tokens per answer at most (default 4096).
- `--system TEXT`: system prompt.
- `--think[=LEVEL]`, `--thinking`: thinking mode; the reasoning is printed too. `LEVEL` is an effort the model takes, such as `low`, or `off`.
- `--hidethinking`: do not print the reasoning.
- `--verbose`: after each answer, print the time to the first token and the prefill and generation speeds.
- `--log`: show the engine's own lines in the terminal. Without it, on a terminal, they go to `run.log` beside the history file (`~/.local/state/stblarge/`), and after an error, the last 12 lines are printed.
- `--format json`: answer in JSON.
- `--ctx N`: context length in tokens (default 32768).
- `--reserve GIB`: memory left to other programs (default 0, the fastest). The answers stay the same.
- `--prefill-chunk-s S`: in the chat, feed a long prompt in pieces of about S seconds, so Ctrl+C stops it within about S seconds. The answer is the same as when the prompt goes in at once, but each piece adds a small fixed cost, so the prefill is slightly slower (default 3; 0 feeds the prompt at once). A prompt given with `-p`, after the model, or from a pipe always goes in at once.
- `--revision REV`: revision of the Hugging Face repo (default: the revision this release was checked with; when only another complete revision is on this machine, that one is used, with a note, and nothing is downloaded; a newer upstream revision is only reported).
- `--state-dir DIR`: where the engine keeps its measurements of the machine (default `~/.cache/stblarge`).

In the chat, `/?` lists every command.

- `/set temperature|top_k|top_p|seed VALUE`: sampling settings.
- `/set think [on|off|EFFORT]`, `/set nothink`: thinking mode.
- `/set system TEXT`: system prompt (`"""` for several lines).
- `/set accept R`: `draft_accept_ratio` (see [docs/server.md](docs/server.md)).
- `/set format json`, `/set noformat`: answer in JSON, or freely.
- `/set verbose`, `/set quiet`: print the speeds after each answer, or not.
- `/set hidethinking`, `/set showthinking`: hide or show the reasoning.
- `/set contextshift on|off`: `context_shift` (see [docs/server.md](docs/server.md)).
- `/set history`, `/set nohistory`: keep typed lines in the input history, or not.
- `/show info|parameters|system|context`: the model, the settings, the system prompt, or how much of the context is used.
- `/save NAME`, `/load NAME`: save or load the conversation, with its engine state, in the same files as `/slots` (see [docs/server.md](docs/server.md)). A file saved by another engine build loads the conversation only, and the next message prefills all of it again.
- `/clear`: clear the conversation. `/bye`, `/quit`, `/exit`: exit.
- `"""` starts a message of several lines. Ctrl+C stops the current answer; at the prompt, Ctrl+C twice in a row exits, as Ctrl+D does.

### `stblarge list`

`stblarge list` shows the models on this machine: where each one is, its size, its converted copies, and whether it can run.

</details>

<details>
<summary>Server parameters</summary>

### `stblarge serve`

`stblarge serve MODEL` serves an HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`), with streaming and tools. It also answers `/v1/models`, `/health`, `/metrics`, and `POST /slots/{id}`. Without `--parallel`, it serves one request at a time; with `--parallel N`, it serves N at once, on Qwen3.8-Flash-Next with NVFP4 weights only. A request is decoded greedily unless it sets `temperature` above 0. With `temperature` above 0, it is sampled, and `top_p`, `top_k`, and `seed` apply. Like `stblarge run`, it downloads and converts what the model needs. Meanwhile, the port is already open, and every endpoint answers 503 until the model is loaded. When a client disconnects, its generation stops at the next step.

- `--host ADDR`: address to listen on (default 127.0.0.1; 0.0.0.0 for all interfaces).
- `--port N`: port (default 8008).
- `--api-key KEY`: require this key on every endpoint except `/health`.
- `--ctx N`: context length in tokens (default 65536).
- `--parallel N`: requests served at once, each in its own slot of `--ctx` tokens (default 1, from 1 to 64). Each request's output is the same as when it runs alone (greedy, or sampled with a `seed`). Prefills are not batched; they take turns with the other requests' generation. N above 1 works only on Qwen3.8-Flash-Next with NVFP4 weights, and only when every expert is held in memory and the N − 1 extra slots fit in the memory left free after the model loads, with 1 GiB to spare. When the model does not support it or a condition is not met, the server exits and says why. An engine library built before this release must be built again (`make -C stbl`).
- `--max-queue N`: with `--parallel`, a request that finds every slot busy waits its turn; one that finds N requests already waiting gets a 503 (default 0, no limit). A waiting stream still gets its heartbeat lines.
- `--reserve GIB`: memory left to other programs (by default the server leaves 15 GiB free in all; on macOS 0, since
  `--mem-cap` already bounds the engine's whole footprint).
- `--headroom GIB`: memory left free when the expert cache is sized, in place of the engine's own headroom (`--reserve` adds to it).
- `--served-model-name NAME`: model name in `/v1/models` and in responses.
- `--cache-max-gib GIB`: upper bound of the expert cache.
- `--session-budget-gib GIB`: memory for the saved states of other conversations (default 2).
- `--max-prefixes N`, `--prefix-min N`: how many system-prompt prefixes are kept (default 8), and the shortest one worth keeping in tokens (default 64).
- `--no-warm`: do not reload the expert cache of the last run at start.
- `--default-chat-template-kwargs JSON`: thinking settings for requests that do not set them (default: no thinking).
- `--override-generation-config JSON`: `temperature`, `top_k`, `top_p`, `min_p`, and the XTC and mirostat settings for requests that do not set them (default: none, so those requests are greedy). The defaults in a model's `generation_config.json` are not used.
- `--thinking-budget N`, `--draft-accept-ratio R`, `--context-shift`: defaults for the request parameters `thinking_budget`, `draft_accept_ratio`, and `context_shift` (default: no budget, 1, and off).
- `--context-shift-ratio F`: with context shift on, turns are dropped until the prompt fills at most 1 − F of the context (default 0.25).
- `--repetition-stop PERIOD,SPAN`: end a generation once its last SPAN tokens repeat a stretch of at most PERIOD tokens; `finish_reason` is then `length` (default 64,1024; 0 turns it off).
- `--heartbeat-s S`: while a stream waits, send a comment line every S seconds (default 15).
- `--mid-system inline|merge|reject`: a system message in the middle of a conversation stays where it is (as a user message inside `<system-reminder>` tags when the chat template cannot place it there), goes into the first system message, or is a 400 (default inline).
- `--prefill-chunk-s S`: feed a streamed request's long prompt in pieces of about S seconds, so a client that disconnects stops it at the next piece. The output is the same, but the prefill is slightly slower. A request without `stream` goes in at once (default 0, off).
- `--no-prompt-checkpoint`: do not save a conversation's state where each prompt's history ends (saved by default).
- `--message-checkpoints`: also save a conversation's state at earlier message boundaries, so a history changed in the middle is prefilled again only from the last boundary before the change. They share `--session-budget-gib`. The first one also measures the state's size; when the budget cannot hold three states of a full context, no more are saved, and the log says so (default off).
- `--responses-store N`: keep the last N responses of `/v1/responses` in memory, for `previous_response_id` and `GET /v1/responses/{id}`. The least recently used go first, and all are lost at a restart (default 256; 0 keeps none).
- `--responses-strict-tools`: on `/v1/responses`, a hosted tool is a 400 instead of being skipped (default off).
- `--slot-save-path DIR`: the folder where `/slots` saves and restores files (default: none, and save and restore answer 501).
- `--revision REV`, `--state-dir DIR`: as above.

Endpoints and request parameters: [docs/server.md](docs/server.md).

</details>

<details>
<summary>Docker</summary>

To run the server in Docker, with a model directory `M` already on the machine ([docs/docker.md](docs/docker.md) explains each flag):

```bash
docker build -f docker/Dockerfile -t stblarge . && mkdir -p ~/.cache/stblarge
docker run --rm --gpus all --init --hostname stblarge --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1 --security-opt seccomp=docker/seccomp-io_uring.json \
  -p 127.0.0.1:8008:8008 -v "$M:$M:ro" -v ~/.cache/stblarge:/home/stbl/.cache/stblarge -e HF_HUB_OFFLINE=1 \
  stblarge serve "$M" --host 0.0.0.0 --port 8008
```

</details>

## Why convert?

The weights are repacked, not quantized. The converted files decode to the exact bits of the released weights. Because they are packed smaller, less is read from the SSD and more experts fit in memory. The output is the same as with the original files.

## Does it wear out the SSD?

No, because streaming only **reads** the weights, and reading wears an SSD very little; writing is what wears it.

The internal SSD of my DGX Spark has read more than **8.8 PB**, over 2,000 times its capacity. Its own log shows **0%** of its life used, no media errors, and no time at its warning temperature.

## In Progress

- Inkling 2 Small with its official weights, on a single DGX Spark
- GLM-5.3-Flash with NVFP4 weights
- Faster prefill on more models
- AMD and macOS ports, by the community
- Kimi K3.1 Pro on four DGX Sparks, by the community

## License

STBLarge is licensed under the [GNU Affero General Public License v3.0](LICENSE). I am open to commercial partnerships.

## Contact

Email: joyzhang144@gmail.com<br>
Discord: `joyzhang14`
