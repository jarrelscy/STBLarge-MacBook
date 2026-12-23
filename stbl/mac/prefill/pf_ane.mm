// The prompt pass's ANE path: model loading, buffers, the worker (pf_ane.h, docs/mac/ane.md).
#include "pf_ane.h"

#include <chrono>
#include <stdexcept>

namespace stbl::mac::prefill {

PfAne::~PfAne() {
    {
        std::lock_guard<std::mutex> l(mu);
        stop = true;
    }
    cv.notify_all();
    if (th.joinable()) th.join();
    for (auto *v : {&in, &out, &sh})
        for (ane::Fn *f : *v) ane::free_fn(f);
}

void PfAne::submit(std::function<void()> f) {
    {
        std::lock_guard<std::mutex> l(mu);
        q.push_back(std::move(f));
    }
    cv.notify_one();
}

void PfAne::drain() {
    std::unique_lock<std::mutex> l(mu);
    done.wait(l, [&] { return q.empty() && !running; });
    err.clear();
    n_in = 0, n_out = 0, n_sh = 0;
}

void PfAne::wait(const std::atomic<int> &c, int v) {
    std::unique_lock<std::mutex> l(mu);
    done.wait(l, [&] { return c.load() >= v || !err.empty(); });
    if (!err.empty()) throw std::runtime_error(err);
}

PfAne *pf_ane_open(const std::string &dir, int layers, int rows, bool wob_gpu, std::string &err) {
    auto a = std::make_unique<PfAne>();
    a->S = rows, a->layers = layers, a->wob_gpu = wob_gpu;
    const auto t0 = std::chrono::steady_clock::now();
    for (int il = 0; il < layers; il++) {
        for (int k = 0; k < 3; k++) {
            static const char *kind[3] = {"attn_in", "attn_out", "shared"};
            const std::string path = dir + "/L" + std::to_string(il) + "_" + (k == 1 && wob_gpu ? "attn_oa" : kind[k]) + ".aimodel";
            ane::Fn *f = ane::load(path, nullptr, ane::NEURAL_ENGINE, &err);
            if (!f) return nullptr;
            (k == 0 ? a->in : k == 1 ? a->out : a->sh).push_back(f);
        }
    }
    // attn_in's output order
    a->in_order.assign(3, -1);
    for (int i = 0; i < 3; i++) {
        const std::string nm = ane::io_name(a->in[0], true, i);
        const int which = nm == "qa" ? 0 : nm == "kv" ? 1 : nm == "q" ? 2 : -1;
        if (which < 0) {
            err = "ane: attn_in output " + nm + " unknown";
            return nullptr;
        }
        a->in_order[which] = i;
    }
    fprintf(stderr, "stbl: ane: %d layers' models from %s in %.1f s (%d rows a call)\n", layers, dir.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rows);
    PfAne *pa = a.get();
    a->th = std::thread([pa] {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(pa->mu);
                pa->cv.wait(l, [&] { return pa->stop || !pa->q.empty(); });
                if (pa->stop) return;
                f = std::move(pa->q.front());
                pa->q.pop_front();
                pa->running = true;
            }
            try {
                f();
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> l(pa->mu);
                if (pa->err.empty()) pa->err = e.what();
            }
            {
                std::lock_guard<std::mutex> l(pa->mu);
                pa->running = false;
            }
            pa->done.notify_all();
        }
    });
    return a.release();
}

void pf_ane_bufs(PfAne *a, id<MTLDevice> dev, int P) {
    const int nc = (P + a->S - 1) / a->S;
    const size_t S = a->S;
    auto A = [&](size_t n) { return [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared]; };
    while ((int)a->ch.size() < nc) {
        PfAne::Chunk c;
        c.XH = A(S * 5120), c.QA = A(S * 1280), c.KV = A(S * 512), c.Q = A(S * 32768);
        c.OH = A(S * 32768), c.YH = A(S * 5120), c.FH = A(S * 5120), c.SH = A(S * 5120);
        if (a->wob_gpu) c.LOW = A(S * 8192);
        a->ch.push_back(c);
    }
    a->rows_cap = (int)(a->ch.size() * S);
    if (a->wob_gpu && (!a->LOWB || a->LOWB.length < (size_t)a->rows_cap * 8192 * 2)) a->LOWB = A((size_t)a->rows_cap * 8192);
}

namespace {
void run1(PfAne *a, int kind, ane::Fn *f, const ane::Value *in, int ni, const ane::Value *out, int no) {
    std::string e;
    const auto t = std::chrono::steady_clock::now();
    if (!ane::run(f, in, ni, out, no, &e)) throw std::runtime_error(e);
    const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    a->t_busy += d, a->busy[kind] += d;
}
}  // namespace

void pf_ane_attn_in(PfAne *a, int il, int c) {
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.XH, 0, ane::F16, {S, 5120});
    ane::Value o[3];
    o[a->in_order[0]] = ane::view(k.QA, 0, ane::F16, {S, 1280});
    o[a->in_order[1]] = ane::view(k.KV, 0, ane::F16, {S, 512});
    o[a->in_order[2]] = ane::view(k.Q, 0, ane::F16, {S, 32768});
    run1(a, 0, a->in[il], &x, 1, o, 3);
}

void pf_ane_attn_out(PfAne *a, int il, int c) {
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.OH, 0, ane::F16, {S, 32768});
    const ane::Value y = a->wob_gpu ? ane::view(k.LOW, 0, ane::F16, {S, 8192}) : ane::view(k.YH, 0, ane::F16, {S, 5120});
    run1(a, 1, a->out[il], &x, 1, &y, 1);
}

void pf_ane_shared(PfAne *a, int il, int c) {
    const int S = a->S;
    const PfAne::Chunk &k = a->ch.at(c);
    const ane::Value x = ane::view(k.FH, 0, ane::F16, {S, 5120});
    const ane::Value y = ane::view(k.SH, 0, ane::F16, {S, 5120});
    run1(a, 2, a->sh[il], &x, 1, &y, 1);
}

}  // namespace stbl::mac::prefill
