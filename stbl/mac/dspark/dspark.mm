// The engine's interface of the drafter (dspark.h) over Drafter (drafter.h): loading through core's safetensors reader,
// the capture on the engine's step, the positions of its forwards, the draft round, the state.
#include "dspark/dspark.h"

#include <string.h>

#include <memory>
#include <stdexcept>

#include "core/safetensors.h"
#include "dspark/drafter.h"

// the modules' Metal sources embedded in the library (stbl/mac/Makefile, engine/embed_metal.py)
struct StblMetalSource {
    const char *name, *text;
};
extern "C" const StblMetalSource stbl_mac_metal_sources[];

// The block module's BF16 embedding table (docs/mac/engine.md asks block for `id<MTLBuffer> embedding(const Block *)`): a
// weak default that says "none" until block defines it, so that the drafter shares the table from the build that has it on,
// with no change here or in the engine; until then it loads its own copy.
namespace stbl::mac::block {
__attribute__((weak)) id<MTLBuffer> embedding(const Block *) { return nil; }
}  // namespace stbl::mac::block

namespace stbl::mac::dspark {

namespace {

// core's st::Model as the drafter's TensorSource
class CoreSource : public TensorSource {
   public:
    explicit CoreSource(st::Model &m) : m_(m) {}
    bool find(const std::string &name, SrcTensor &out) const override {
        const st::Tensor *t = m_.find(name);
        if (!t || !m_.readable(*t)) return false;
        out.dtype = st::dtype_name(t->dtype), out.shape = t->shape, out.nbytes = t->nbytes, out.handle = t;
        return true;
    }
    void read(const SrcTensor &t, uint64_t off, uint64_t n, void *dst) const override {
        std::string e;
        if (!m_.read(*(const st::Tensor *)t.handle, dst, off, n, &e)) throw std::runtime_error("dspark: " + e);
    }

   private:
    st::Model &m_;
};

Config config_of(const ModelCfg &m) {
    Config c;
    c.dim = m.dim, c.hc = m.hc, c.vocab = m.vocab, c.heads = m.heads, c.head_dim = m.head_dim, c.rope = m.rope_dim;
    c.q_rank = m.q_rank, c.o_rank = m.o_rank, c.o_groups = m.o_groups, c.window = m.window, c.inter = m.inter;
    c.experts = m.ds_experts, c.topk = m.ds_topk, c.blocks = m.ds_layers, c.block = m.ds_block, c.noise = m.ds_noise;
    c.rank = m.ds_markov, c.targets = m.ds_targets, c.eps = m.eps, c.hc_eps = m.hc_eps, c.swiglu_limit = m.swiglu_limit;
    c.route_scale = m.route_scale, c.sinkhorn = m.sinkhorn, c.rope_theta = m.rope_theta;
    if (c.blocks < 1 || c.block < 1 || c.block + 1 > kMaxPos || c.targets.empty() || c.topk < 1 || c.topk > 8 || c.rank < 1 ||
        c.head_dim > 512 || c.hc > 4 || c.window + kMaxPos > 160)
        throw std::runtime_error("dspark: unexpected dspark_* config");
    return c;
}

std::string embedded_source() {
    for (const StblMetalSource *s = stbl_mac_metal_sources; s && s->name; s++)
        if (!strcmp(s->name, "dspark/dspark.metal")) return s->text;
    return "";  // not embedded: the file (DSPARK_METAL or the path compiled in)
}

}  // namespace

struct Dspark {
    std::unique_ptr<Drafter> d;
    const Modules *m = nullptr;
    int batch_pos0 = 0;
};

Dspark *load(const Modules &m, std::string &err) {
    try {
        auto x = std::make_unique<Dspark>();
        x->m = &m;
        const Config c = config_of(*m.cfg);
        const int ctx = m.cfg->max_pos > 0 ? m.cfg->max_pos : 1 << 20;
        if (const char *sy = getenv("DSPARK_SYNTHETIC"); sy && sy[0]) {
            x->d = Drafter::synthetic(strtoull(sy, nullptr, 10), ctx, c, m.ctx->dev, m.ctx->queue, embedded_source());
        } else {
            if (!m.ckpt) throw std::runtime_error("dspark: no checkpoint reader");
            CoreSource src(*m.ckpt);
            id<MTLBuffer> emb = m.block ? block::embedding(m.block) : nil;
            if (const char *v = getenv("DSPARK_OWN_EMBED"); v && v[0] && atoi(v)) emb = nil;
            x->d = Drafter::open(src, c, ctx, m.ctx->dev, m.ctx->queue, embedded_source(), emb, 0);
        }
        // the rule's switches as the CUDA engine reads them (core/engine_load.cu): STBL_CONF_MARGIN (1), STBL_CONF_DYN_VER (1;
        // STBL_CONF_PRICE its older name)
        RuleSwitches &sw = x->d->switches();
        if (const char *v = getenv("STBL_CONF_MARGIN"); v && v[0]) sw.margin = atoi(v) != 0;
        const char *dv = getenv("STBL_CONF_DYN_VER");
        if (!dv || !dv[0]) dv = getenv("STBL_CONF_PRICE");
        if (dv && dv[0]) sw.dyn_ver = atoi(dv);
        return x.release();
    } catch (const std::exception &e) {
        err = e.what();
        return nullptr;
    }
}

void close(Dspark *d) { delete d; }
size_t resident_bytes(const Dspark *d) { return d->d->resident_bytes(); }
int block(const Dspark *d) { return d->d->config().block; }

static int target_index(const Dspark *d, int il) {
    const std::vector<int> &t = d->d->config().targets;
    for (size_t i = 0; i < t.size(); i++)
        if (t[i] == il) return (int)i;
    return -1;
}
bool is_target(const Dspark *d, int il) { return target_index(d, il) >= 0; }

void capture(Dspark *d, Step &s, int il, const Acts &acts, int n) {
    const int t = target_index(d, il);
    if (t < 0) throw std::runtime_error("dspark: layer " + std::to_string(il) + " is not a target layer");
    d->d->encode_capture(step_encoder(s), t, acts.h, 0, d->d->pos(), n);
}

void capture_rows(Dspark *d, Step &s, int il, id<MTLBuffer> h, size_t off, int pos0, int n) {
    const int t = target_index(d, il);
    if (t < 0) throw std::runtime_error("dspark: layer " + std::to_string(il) + " is not a target layer");
    d->d->encode_capture(step_encoder(s), t, h, off, pos0, n);
}

void forwarded(Dspark *d, int pos0, int n) {
    d->d->forward_done(pos0, n);
    d->batch_pos0 = pos0;
}

void rollback(Dspark *d, int keep) { d->d->rollback(d->batch_pos0 + keep); }

void reset(Dspark *d) {
    d->d->reset();
    d->batch_pos0 = 0;
}

int draft(Dspark *d, int token, int pos, int n, const Rule *rule, int *ids, float *conf, std::string &err) {
    try {
        if (pos != d->d->pos())
            throw std::runtime_error("dspark: draft at position " + std::to_string(pos) + ", the drafter is at " + std::to_string(d->d->pos()));
        if (!rule) return d->d->draft(token, ids, conf, n);
        return d->d->draft_auto(token, ids, conf, DraftRule{rule->a, rule->s, rule->draft_s}, n);
    } catch (const std::exception &e) {
        err = e.what();
        return -1;
    }
}

void round_end(Dspark *d, int verified, int kept) { d->d->round_end(kept + 1); }

void stats(const Dspark *, uint64_t *hits, uint64_t *misses) { *hits = *misses = 0; }

// the state: {"DSPK", version 1, pos, blocks, window, head_dim}, the rule's 5 doubles, each block's window ring
namespace {
struct StateHead {
    char magic[4];
    uint32_t version, pos, blocks, window, head_dim;
};
}  // namespace

size_t state_bytes(const Dspark *d, int) {
    const Config &c = d->d->config();
    return sizeof(StateHead) + 5 * sizeof(double) + (size_t)c.blocks * c.window * c.head_dim * sizeof(float);
}

bool save(const Dspark *d, int pos, uint8_t *dst, size_t cap, std::string &err) {
    try {
        Drafter &dr = *d->d;
        const Config &c = dr.config();
        if (pos != dr.pos()) throw std::runtime_error("dspark: save at " + std::to_string(pos) + ", the drafter is at " + std::to_string(dr.pos()));
        if (cap < state_bytes(d, pos)) throw std::runtime_error("dspark: state buffer too small");
        dr.flush();
        StateHead h{{'D', 'S', 'P', 'K'}, 1, (uint32_t)pos, (uint32_t)c.blocks, (uint32_t)c.window, (uint32_t)c.head_dim};
        memcpy(dst, &h, sizeof h);
        dst += sizeof h;
        dr.rule_state().save((double *)dst);
        dst += 5 * sizeof(double);
        for (int b = 0; b < c.blocks; b++) {
            const std::vector<float> w = dr.window(b);
            memcpy(dst, w.data(), w.size() * 4);
            dst += w.size() * 4;
        }
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

bool restore(Dspark *d, int pos, const uint8_t *src, size_t len, std::string &err) {
    try {
        Drafter &dr = *d->d;
        const Config &c = dr.config();
        StateHead h;
        if (len < sizeof h) throw std::runtime_error("dspark: state too short");
        memcpy(&h, src, sizeof h);
        if (memcmp(h.magic, "DSPK", 4) || h.version != 1 || h.blocks != (uint32_t)c.blocks || h.window != (uint32_t)c.window ||
            h.head_dim != (uint32_t)c.head_dim || h.pos != (uint32_t)pos || len != state_bytes(d, pos))
            throw std::runtime_error("dspark: not this drafter's state");
        src += sizeof h;
        double rw[5];
        memcpy(rw, src, sizeof rw);
        dr.rule_state().load(rw);
        src += sizeof rw;
        for (int b = 0; b < c.blocks; b++) {
            dr.set_window(b, (const float *)src);
            src += (size_t)c.window * c.head_dim * 4;
        }
        dr.sync(pos);
        d->batch_pos0 = pos;
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

}  // namespace stbl::mac::dspark
