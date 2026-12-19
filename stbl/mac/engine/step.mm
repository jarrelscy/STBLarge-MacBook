// One forward of n <= kMaxPos positions on Metal (docs/mac/engine.md, "The step").
//
// The CUDA engine (core/engine_forward.cu, core/moe_sched.cu) waits on the host once per routed layer: the router's scores
// come back, the host takes the top 6, looks the experts up, reads the missing ones and launches the experts. On Metal one
// such commit-and-wait costs about 120 us (docs/metal/phase3-handoff.md), and the GPU idles meanwhile. Here the routing and
// the cache lookup run on the GPU, and the host is told through a shared event:
//
//   per layer il, in one command buffer (several layers per buffer, committed ahead of the GPU):
//     [Engram il: wait for its rows (ev_rows)]  attn_in  attention  attn_out  router  (guess il+1)  lookup
//     signal R(il) -> shared expert, hit experts -> wait S(il) -> missed experts, combine
//   host: wait for R(il); resolve (pin hits, read misses into slots, prefetch guesses); wait for the reads only if there
//     were misses; signal S(il).
//
// With no miss the host's turn (event seen, resolve, signal) overlaps the shared expert and the hit experts, so the GPU
// does not stop; with misses the GPU stops only for the reads. The values R(il) = base + 2 il + 1, S(il) = R(il) + 1 grow
// within a forward and from one forward to the next (m->ev_next), so a wait never sees an older forward's value.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "engine/engine.h"

namespace stbl::mac {
namespace {

using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct Forward {
    stbl_model *m;
    int n, pos0;
    uint64_t base, rows;  // ev's values start after base; ev_rows reaches rows when this forward's Engram rows are in
    int layers, chunk, chunks;
    std::vector<Step> cmds;  // committed, in order
    bool want_logits;

    uint64_t R(int il) const { return base + 2 * (uint64_t)il + 1; }  // the GPU: layer il routed and looked up
    uint64_t S(int il) const { return R(il) + 1; }                    // the host: layer il's slots all there
    uint64_t end() const { return base + 2 * (uint64_t)layers + 1; }

    // Layer il into the step k (this file's header).
    void layer(Step &k, int il) {
        const ModelCfg &c = m->cfg;
        Modules &md = m->mods;
        const Acts &a = m->acts;
        Route &r = m->routes[il];
        if (engram::has(md.engram, il)) {
            ev::wait_for(k, m->ev_rows, rows);  // its rows: a second event, so that no GPU signal of ev can pass for it
            engram::apply(md.engram, k, il, a, n);
        }
        block::attn_in(md.block, k, il, a, n);
        if (md.dspark && dspark::is_target(md.dspark, il)) dspark::capture(md.dspark, k, il, a, n);
        attn::forward(md.attn, k, il, pos0, n, a);
        block::attn_out(md.block, k, il, a, n);
        block::router(md.block, k, il, a, n, r);
        if (m->guess_top > 0 && il + 1 < layers) block::guess(md.block, k, il + 1, a, n, r, m->guess_top);
        experts::lookup(md.experts, k, n, r);
        ev::signal(k, m->ev, R(il));
        block::shared(md.block, k, il, a, n);
        id<MTLBuffer> pool = experts::pool(md.experts);
        const size_t eb = experts::expert_bytes(md.experts, il);
        linear::routed(k, c, pool, eb, c.topk, a, n, r, 0);
        ev::wait_for(k, m->ev, S(il));
        linear::routed(k, c, pool, eb, c.topk, a, n, r, 1);
        block::combine(md.block, k, il, a, n, r);
    }

    // Layers [c * chunk, (c + 1) * chunk) as one command buffer, committed; the embedding before the first, the head after
    // the last.
    void encode(int ci) {
        Step k = step_begin(m->mods.ctx);
        k.cb.label = @"stbl forward";
        try {
            if (ci == 0) block::embed(m->mods.block, k, m->acts, n);
            const int l0 = ci * chunk, l1 = std::min(layers, l0 + chunk);
            for (int il = l0; il < l1; il++) layer(k, il);
            if (l1 == layers) {
                block::final_norm(m->mods.block, k, m->acts, n);
                block::head(m->mods.block, k, m->acts, n, want_logits || m->head_screen != 1);
            }
        } catch (...) {
            step_cmdbuf(k);  // never committed: its encoder ended, the buffer dropped
            throw;
        }
        step_commit(k);
        cmds.push_back(k);
    }

    // A forward that fails part way: the GPU's waits all satisfied, so that what was committed runs out; then the
    // command buffers are waited for and freed.
    void drain() {
        ev::set(m->ev, end());
        ev::set(m->ev_rows, rows);
        for (Step &k : cmds) {
            try {
                step_wait(k);
            } catch (...) {
            }
        }
        cmds.clear();
    }
};

int argmax(const float *row, int v) { return (int)(std::max_element(row, row + v) - row); }

}  // namespace

void forward(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    const ModelCfg &c = m->cfg;
    Modules &md = m->mods;
    if (n < 1 || n > kMaxPos) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    const auto t0 = clk::now();
    Forward f{m, n, m->pos};
    f.layers = c.layers;
    f.chunk = std::max(1, std::min(m->commit_layers, c.layers));
    f.chunks = (c.layers + f.chunk - 1) / f.chunk;
    f.want_logits = logits != nullptr;
    // the values of this forward: R / S of each layer after base; the rows' value
    f.base = m->ev_next;
    m->ev_next = f.end() + 1;
    f.rows = ++m->rows_next;
    m->batch_pos0 = m->pos, m->batch_n = n;
    memcpy(buf_ptr(m->acts.tokens), tokens, sizeof(int) * n);
    const bool has_engram = !c.engram_layers.empty();
    if (has_engram) engram::begin(md.engram, tokens, n, m->pos);  // its row reads start before anything is encoded
    try {
        f.encode(0);
        if (f.chunks > 1) f.encode(1);
        if (has_engram) {  // the rows, before layer 1 waits for them
            std::string e;
            if (!engram::rows_ready(md.engram, m->timeout_ns, e)) throw std::runtime_error("Engram rows: " + e);
            ev::set(m->ev_rows, f.rows);
        }
        for (int il = 0; il < c.layers; il++) {
            const auto tw = clk::now();
            if (!ev::wait_value(m->ev, f.R(il), m->spin_ns, m->timeout_ns))
                throw std::runtime_error("layer " + std::to_string(il) + ": the GPU did not reach its routing (timeout)");
            m->host_wait_s += since(tw);
            m->layer_waits++;
            const int misses = experts::resolve(md.experts, n, m->routes[il]);
            if (misses > 0) {
                const auto tr = clk::now();
                std::string e;
                if (!experts::wait(md.experts, il, m->timeout_ns, e)) throw std::runtime_error("layer " + std::to_string(il) + " experts: " + e);
                m->read_wait_s += since(tr);
                m->miss_layers++;
            }
            ev::set(m->ev, f.S(il));
            if (il > 0) experts::release(md.experts, il - 1);  // the GPU is past layer il - 1's experts (R(il) came after them)
            // keep two command buffers ahead of the layer the host serves
            if ((il + 1) % f.chunk == 0) {
                const int ci = (il + 1) / f.chunk + 1;
                if (ci < f.chunks) f.encode(ci);
            }
        }
        for (Step &k : f.cmds) step_wait(k);  // throws with the command buffer's error
        experts::release(md.experts, c.layers - 1);
        f.cmds.clear();
    } catch (...) {
        f.drain();
        throw;
    }
    // the head: the full logits, or the screened greedy tokens (with a full pass when the screen could not decide)
    bool full = logits != nullptr || m->head_screen != 1;
    if (!full && !block::screened_ok(md.block, n)) {
        Step k = step_begin(md.ctx);
        block::head(md.block, k, m->acts, n, true);
        step_wait(k);
        full = true;
    }
    const float *lg = buf_as<const float>(m->acts.logits);
    if (full) {
        if (logits) memcpy(logits, lg, sizeof(float) * (size_t)n * c.vocab);
        for (int j = 0; j < n; j++) next[j] = argmax(lg + (size_t)j * c.vocab, c.vocab);
        m->top1_n = -1;
    } else {
        const int *ids = buf_as<const int>(m->acts.top);
        const float *val = (const float *)(ids + kMaxPos);
        for (int j = 0; j < n; j++) next[j] = ids[j], m->top1[j] = val[j];
        m->top1_n = n;
    }
    if (md.dspark) dspark::forwarded(md.dspark, m->pos, n);
    m->pos += n;
    m->forwards++;
    m->tsum[0] += since(t0);
}

void rollback(stbl_model *m, int keep) {
    if (keep < 0 || keep > m->batch_n) throw std::runtime_error("bad rollback");
    Modules &md = m->mods;
    if (keep < m->batch_n && m->batch_n > 1) {
        Step k = step_begin(md.ctx);
        attn::rollback(md.attn, k, keep);
        step_wait(k);
    }
    m->pos = m->batch_pos0 + keep;
    if (md.engram) engram::rollback(md.engram, m->pos);
    if (md.dspark) dspark::rollback(md.dspark, keep);
    m->batch_n = keep;
}

}  // namespace stbl::mac
