// The routed experts of one layer on the expert store's slots (engine/routed.mm): linear::routed's work on the store's
// slot layout. linear::routed assumes the checkpoint's order with the scales right after the codes (ExpertLayout's
// default, s1 = 17,694,720); the store puts the scales 16 KiB further (experts/layout.h SlotOffsets::s1 = 17,711,104, so
// that both preads land page-aligned). Until the two agree (docs/mac/engine.md, requests), the engine encodes the same
// kernels with the store's offsets.
#pragma once
#include "engine/types.h"

namespace stbl::mac {

// As linear::routed (linear/linear.h): pass 0 the pairs with r.hit != 0, pass 1 the others.
// From 2 positions the job tables' dispatches run in a concurrent encoder (the gate/up of the 1-, 2- and 3+-position
// tables side by side, then their down projections): the same kernels and values as one after the other
// (STBL_MAC_ROUTED_CONC=0: a serial encoder, as before).
void routed(Step &s, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk, const Acts &acts, int n,
            const Route &r, int pass);

// The stages of routed() into encoder e, for a caller that interleaves other independent work in a concurrent encoder:
// mask 1 the job tables and the FP8 inputs, 2 gate/up, 4 down. Each stage reads what the one before wrote: in a
// concurrent encoder put a buffer barrier between them.
void routed_stages(id<MTLComputeCommandEncoder> e, const ModelCfg &cfg, id<MTLBuffer> pool, size_t expert_bytes, int topk,
                   const Acts &acts, int n, const Route &r, int pass, int mask);
// Whether routed() / the engine's step use concurrent encoders (STBL_MAC_ROUTED_CONC, default 1).
bool routed_concurrent();

}  // namespace stbl::mac
