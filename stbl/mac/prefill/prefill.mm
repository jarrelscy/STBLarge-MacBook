// The engine's entry points of the prompt path (prefill.h). The layer-wise pass (docs/mac/prefill.md, "Orchestration of
// a chunk") needs the multi-row entry points of attn, block, engram and experts listed under "Requests to other modules";
// until they exist, open() declines and the engine feeds prompts as forwards of 8 (the same results, slower).
// STBL_MAC_PREFILL=1 makes open() fail with the reason instead of declining, so that a run that wants the pass sees why.
#include "prefill.h"

#include <cstdlib>

#include "pf_kernels.h"

namespace stbl::mac::prefill {

struct Prefill {
    PfCtx k;   // the kernels, on core's device and queue
    int ctx = 0;
};

Prefill *open(const Modules &m, int ctx, std::string &err) {
    err.clear();
    const char *want = getenv("STBL_MAC_PREFILL");
    if (!(want && want[0] == '1')) return nullptr;
    err = "prefill: the layer-wise pass is not implemented yet (its kernels are; docs/mac/prefill.md)";
    (void)m, (void)ctx;
    return nullptr;
}

void close(Prefill *p) { delete p; }

int min_tokens(const Prefill *p) { return p ? 64 : 0x7fffffff; }

int run(Prefill *p, int pos0, const int *tokens, int n, float *logits, std::string &err) {
    (void)p, (void)pos0, (void)tokens, (void)n, (void)logits;
    err = "prefill: the layer-wise pass is not implemented yet";
    return -1;
}

}  // namespace stbl::mac::prefill
