// stbl/mac/prefill/prefill.h: the prompt path as the engine calls it (docs/mac/engine.md, section 6). The kernels are in
// pf_kernels.h, the chunk plan in pf_plan.h; docs/mac/prefill.md has the design and the measurements.
#pragma once
#include <atomic>
#include <string>

#include "engine/types.h"

namespace stbl::mac::prefill {

struct Prefill;  // batched GEMM scratch, chunking, the experts grouped by expert across a chunk

// nullptr with err empty: no layer-wise prefill in this build (the engine feeds the prompt as forwards of 8).
Prefill *open(const Modules &m, int ctx, std::string &err);
void close(Prefill *p);
int min_tokens(const Prefill *p);
// A flag (stbl_cancel) run() checks before each pass of each layer: set, it stops there as on an error ("cancelled"; every
// pin and borrowed slot given back), the caches part written.
void set_cancel(Prefill *p, const std::atomic<int64_t> *flag);  // the flag: when it was set (steady-clock ns), 0 off  // below it the engine feeds the prompt as forwards of 8 positions

// Positions pos0 .. pos0 + n - 1, layer by layer over chunks, each position's result as the forwards of 8 would give it
// (the caches, the Engram history and the drafter's windows written as they would). logits: the last position's [vocab]
// when not null. Returns the greedy token after the last position, or -1 with err.
int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err);

}  // namespace stbl::mac::prefill
