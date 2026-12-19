// Engram's GPU side (engram.h Kernels, Engram, load_layer_weights) on the core module's Metal context.
#include "engram.h"

#include <cmath>
#include <atomic>
#include <map>
#include <stdexcept>

namespace stbl::mac::engram {

#ifndef STBL_ENGRAM_DIR
#define STBL_ENGRAM_DIR "."
#endif

static std::string engram_dir() {
    const char *e = getenv("STBL_ENGRAM_DIR");
    return e && e[0] ? e : STBL_ENGRAM_DIR;
}

// ---- kernels ----

struct Kernels::Impl {
    Ctx *c;
    id<MTLComputePipelineState> quant, gate;
    std::map<int, id<MTLComputePipelineState>> gemv;  // by NP
};

Kernels::Kernels(Ctx *c) : p_(new Impl) {
    p_->c = c;
    id<MTLLibrary> lib = ctx_library_file(c, engram_dir() + "/engram.metal", {}, {core_dir()});
    p_->quant = ctx_pipeline(c, lib, "engram_rows_quant");
    p_->gate = ctx_pipeline(c, lib, "engram_gate");
    for (int np : {1, 2, 4, 8, 16}) p_->gemv[np] = ctx_pipeline(c, lib, "engram_gemv_fp8_" + std::to_string(np));
}
Kernels::~Kernels() = default;

void Kernels::rows_quant(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> rows, size_t rows_off, id<MTLBuffer> x,
                         size_t x_off, int nrows) {
    const uint32_t total = (uint32_t)nrows * 256;
    [enc setComputePipelineState:p_->quant];
    [enc setBuffer:rows offset:rows_off atIndex:0];
    [enc setBuffer:x offset:x_off atIndex:1];
    [enc setBytes:&total length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Kernels::gemv_fp8(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, id<MTLBuffer> ws, id<MTLBuffer> x,
                       size_t x_off, id<MTLBuffer> y, size_t y_off, int rows, int k, int n) {
    if (n < 1 || n > 16 || k % 512 || rows % 32) throw std::runtime_error("engram gemv: unsupported shape");
    const int np = n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16;
    const uint32_t dims[4] = {(uint32_t)rows, (uint32_t)k, (uint32_t)n, 0};
    [enc setComputePipelineState:p_->gemv[np]];
    [enc setBuffer:w offset:0 atIndex:0];
    [enc setBuffer:ws offset:0 atIndex:1];
    [enc setBuffer:x offset:x_off atIndex:2];
    [enc setBuffer:y offset:y_off atIndex:3];
    [enc setBytes:dims length:16 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Kernels::gate(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h, size_t h_off, id<MTLBuffer> kv, size_t kv_off,
                   id<MTLBuffer> qk, id<MTLBuffer> dead, size_t dead_off, int n, float eps) {
    struct {
        uint32_t dim, hc;
        float eps, inv_sqrt_dim;
    } a = {kDim, kHc, eps, (float)(1.0 / std::sqrt((double)kDim))};
    [enc setComputePipelineState:p_->gate];
    [enc setBuffer:h offset:h_off atIndex:0];
    [enc setBuffer:kv offset:kv_off atIndex:1];
    [enc setBuffer:qk offset:0 atIndex:2];
    [enc setBuffer:dead offset:dead_off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n * kHc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ---- the whole Engram ----

struct Engram::Impl {
    Ctx *c;
    Layout L;
    EngramOptions o;
    std::vector<LayerWeights> w;
    id<MTLBuffer> stage, x, kv, dead;
    std::unique_ptr<Kernels> k;
    std::unique_ptr<RowReader> r;
    std::vector<id<MTLSharedEvent>> ev;  // [slot][li]
    std::map<uint64_t, int> slot_of;                       // the caller's thread only
    std::unique_ptr<std::atomic<uint64_t>[]> ticket_of;    // per slot, read by the reader threads
    uint64_t next_ticket = 1;
    int nl = 0, per = 0;
    size_t xs = 0, kvs = 0;  // per slot: bytes of x, kv

    int slot(uint64_t t) const {
        auto it = slot_of.find(t);
        if (it == slot_of.end()) throw std::runtime_error("engram: unknown ticket");
        return it->second;
    }
};

Engram::Engram(Ctx *c, const Layout &L, const std::vector<TableSrc> &tables, const std::vector<LayerWeights> &weights,
               const EngramOptions &o)
    : p_(new Impl) {
    Impl &m = *p_;
    m.c = c, m.L = L, m.o = o, m.w = weights, m.nl = L.layers(), m.per = L.rows_per_layer();
    if ((int)weights.size() != m.nl) throw std::runtime_error("engram: weights of every Engram layer");
    if (m.per * L.head_dim != 6144 || L.head_dim != kRowBytes) throw std::runtime_error("engram: unexpected layout");
    const int S = o.io.slots, P = o.io.max_pos;
    m.stage = ctx_alloc(c, RowReader::stage_bytes(L, o.io), "engram.stage");
    m.xs = (size_t)P * m.per * 256 * 4, m.kvs = (size_t)P * (kHc + 1) * kDim * 4;
    m.x = ctx_alloc(c, S * m.xs, "engram.x");
    m.kv = ctx_alloc(c, S * m.kvs, "engram.kv");
    m.dead = ctx_alloc(c, (size_t)S * P, "engram.dead");
    m.k.reset(new Kernels(c));
    for (int i = 0; i < S * m.nl; i++) m.ev.push_back([c->dev newSharedEvent]);
    m.r.reset(new RowReader(L, tables, o.io, (uint8_t *)[m.stage contents]));
    m.ticket_of.reset(new std::atomic<uint64_t>[S]);
    for (int i = 0; i < S; i++) m.ticket_of[i] = 0;
    m.r->on_ready([&m](int slot, int li) { m.ev[(size_t)slot * m.nl + li].signaledValue = m.ticket_of[slot].load(); });
}

Engram::~Engram() = default;

uint64_t Engram::prepare(const int32_t *tokens, int64_t pos0, int n, const uint8_t *dead) {
    Impl &m = *p_;
    const uint64_t t = m.next_ticket++;
    // the slot prepare will take: registered first, so that on_ready (maybe on this thread, maybe a reader's) finds it
    int s = -1;
    for (int i = 0; i < m.o.io.slots && s < 0; i++) {
        bool used = false;
        for (auto &e : m.slot_of) used |= e.second == i;
        if (!used) s = i;
    }
    if (s < 0) throw std::runtime_error("engram: every staging slot in use (release tickets once their GPU work is done)");
    m.slot_of[t] = s;
    m.ticket_of[s] = t;
    uint8_t *d = (uint8_t *)[m.dead contents] + (size_t)s * m.o.io.max_pos;
    for (int j = 0; j < m.o.io.max_pos; j++) d[j] = j < n && dead ? dead[j] : 0;
    const int got = m.r->prepare(tokens, pos0, n, dead);
    if (got != s) throw std::runtime_error("engram: reader slot mismatch");
    return t;
}

void Engram::prefetch(const int32_t *tokens, int64_t pos0, int n) { p_->r->prefetch(tokens, pos0, n); }

void Engram::encode_wait(id<MTLCommandBuffer> cb, uint64_t t, int li) {
    Impl &m = *p_;
    [cb encodeWaitForEvent:m.ev[(size_t)m.slot(t) * m.nl + li] value:t];
}

void Engram::wait(uint64_t t, int li) { p_->r->wait(p_->slot(t), li); }

void Engram::encode(id<MTLComputeCommandEncoder> enc, uint64_t t, int li, id<MTLBuffer> h, size_t h_off) {
    Impl &m = *p_;
    const int s = m.slot(t), n = m.r->n_of(s);
    const size_t row0 = (size_t)(m.r->staged(s, li, 0) - (const uint8_t *)[m.stage contents]);
    const size_t pos_stride = (size_t)(m.r->staged(s, li, n > 1 ? 1 : 0) - m.r->staged(s, li, 0));
    // the staging holds [pos][layer][24 rows]: one dequant per position (its 24 rows are contiguous)
    for (int j = 0; j < n; j++)
        m.k->rows_quant(enc, m.stage, row0 + j * pos_stride, m.x, s * m.xs + (size_t)j * m.per * 256 * 4, m.per);
    const LayerWeights &w = m.w[li];
    m.k->gemv_fp8(enc, w.wkv, w.wkv_scale, m.x, s * m.xs, m.kv, s * m.kvs, (kHc + 1) * kDim, m.per * 256, n);
    m.k->gate(enc, h, h_off, m.kv, s * m.kvs, w.qk, m.dead, (size_t)s * m.o.io.max_pos, n, m.o.eps);
}

void Engram::encode_layer(Step &s, uint64_t t, int li, id<MTLBuffer> h, size_t h_off) {
    encode_wait(step_cmdbuf(s), t, li);
    encode(step_encoder(s), t, li, h, h_off);
}

void Engram::release(uint64_t t) {
    Impl &m = *p_;
    const int s = m.slot(t);
    m.slot_of.erase(t);
    m.r->release(s);  // throws if one of its reads failed
}

int Engram::n_of(uint64_t t) const { return p_->r->n_of(p_->slot(t)); }
RowReader &Engram::reader() { return *p_->r; }
Kernels &Engram::kernels() { return *p_->k; }

size_t Engram::resident_bytes() const {
    const Impl &m = *p_;
    size_t b = m.stage.length + m.x.length + m.kv.length + m.dead.length;
    for (auto &w : m.w) b += w.wkv.length + w.wkv_scale.length + w.qk.length;
    b += (size_t)m.nl * m.o.io.cache_rows * (kStageRow + 8 + 1 + 32);  // data, key, ref bit, hash map entry (about)
    if (m.o.io.resident_scales)
        for (uint64_t n : m.L.num_embeddings) b += n * kScaleBytes;
    return b;
}

// ---- weights ----

static std::vector<float> read_floats(const st::Model &m, const st::Tensor &t) {
    std::vector<float> out((size_t)t.numel());
    std::string err;
    if (t.dtype == st::DType::F32) {
        if (!m.read(t, out.data(), 0, UINT64_MAX, &err)) throw std::runtime_error(err);
    } else if (t.dtype == st::DType::BF16) {
        std::vector<uint16_t> b(out.size());
        if (!m.read(t, b.data(), 0, UINT64_MAX, &err)) throw std::runtime_error(err);
        for (size_t i = 0; i < b.size(); i++) {
            const uint32_t u = (uint32_t)b[i] << 16;
            memcpy(&out[i], &u, 4);
        }
    } else {
        throw std::runtime_error(t.name + ": expected F32 or BF16");
    }
    return out;
}

LayerWeights load_layer_weights(Ctx *c, const st::Model &m, int layer_id) {
    const std::string b = "layers." + std::to_string(layer_id) + ".engram.";
    const st::Tensor &w = m.need(b + "wkv.weight"), &s = m.need(b + "wkv.scale");
    const st::Tensor &q = m.need(b + "q_weight"), &k = m.need(b + "k_weight");
    if (w.dtype != st::DType::F8_E4M3 || s.dtype != st::DType::F8_E8M0 || w.shape != std::vector<int64_t>{(kHc + 1) * kDim, 6144} ||
        s.shape != std::vector<int64_t>{(kHc + 1) * kDim / 32, 6144 / 32} || q.numel() != kHc * kDim || k.numel() != kHc * kDim)
        throw std::runtime_error("unexpected Engram weights in layer " + std::to_string(layer_id));
    LayerWeights lw;
    std::string err;
    lw.wkv = ctx_alloc(c, w.nbytes, "engram.wkv");
    lw.wkv_scale = ctx_alloc(c, s.nbytes, "engram.wkv_scale");
    if (!m.read(w, [lw.wkv contents], 0, UINT64_MAX, &err) || !m.read(s, [lw.wkv_scale contents], 0, UINT64_MAX, &err))
        throw std::runtime_error(err);
    const std::vector<float> qf = read_floats(m, q), kf = read_floats(m, k);
    lw.qk = ctx_alloc(c, qf.size() * 4, "engram.qk");
    float *qk = (float *)[lw.qk contents];
    for (size_t i = 0; i < qf.size(); i++) qk[i] = qf[i] * kf[i];  // q_weight.float() * k_weight.float()
    return lw;
}

}  // namespace stbl::mac::engram
