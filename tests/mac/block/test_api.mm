// The block module through the engine's interface (block.h) on the checkpoint: load (every layer, the embedding, the
// final norm, the head and its screening copy), then forwards of 40 layers with core's Step and the engine's Acts and
// Route, the attention's output and the routed experts' outputs standing in as zeros (other modules). Checks:
// - per layer (one command buffer per layer): the router's ids and weights == the host rule on FP64 scores of the GPU's
//   own xn with the layer's gate (selection), the guesses == interleave_topk of layer il + 1's router (host, FP64);
// - the screened head == the full head (token and logit bits) on the final hidden of the 40 layers;
// - a row's result does not depend on the forward's other rows (n = 1 vs n = 4, bits);
// - timing: the whole block part of a forward (40 layers + head) in one command buffer, n = 1 and 4.
// Usage: test_api <model dir>. Skips (exit 0) when a shard is not complete.
#include "block/block.h"
#include "ref.h"

#include <chrono>

using namespace stbl::mac;

static Tally T;

static ModelCfg cfg_of(const std::string &dir) {  // config.json's values (the engine parses it: engine/config.cpp)
    ModelCfg c;
    c.dir = dir, c.vocab = 129280, c.dim = 5120, c.layers = 40, c.experts = 384, c.topk = 6, c.inter = 2304, c.shared_experts = 1;
    c.eps = 1e-20f, c.hc_eps = 1e-6f, c.route_scale = 1.5f, c.swiglu_limit = 10.f, c.scoring = "sqrtsoftplus", c.topk_method = "noaux_tc";
    c.norm_topk = true, c.hc = 4, c.sinkhorn = 20;
    return c;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const std::string dir = argc > 1 ? argv[1] : std::string(getenv("HOME")) + "/models/DeepSeek-V4.1-Flash-1214";
        st::Model ck;
        std::string err;
        if (!ck.open(dir, &err)) {
            printf("SKIP: %s\n", err.c_str());
            return 0;
        }
        const ModelCfg cfg = cfg_of(dir);
        for (const char *nm : {"embed.weight", "norm.weight", "head.weight"}) {
            const st::Tensor *t = ck.find(nm);
            if (!t || !ck.readable(*t)) return printf("SKIP: %s not readable yet\n", nm), 0;
        }
        for (int il = 0; il < cfg.layers; il++) {
            const st::Tensor *t = ck.find("layers." + std::to_string(il) + ".ffn.shared_experts.w2.weight");
            if (!t || !ck.readable(*t)) return printf("SKIP: layer %d not readable yet\n", il), 0;
        }
        Ctx *c = ctx_create();
        const auto t0 = std::chrono::steady_clock::now();
        block::Block *b = block::load(c, &ck, cfg, err);
        if (!b) {
            printf("FAIL: load: %s\n", err.c_str());
            return 1;
        }
        printf("block::load %.1f s, resident %.2f GB, screen %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               block::resident_bytes(b) / 1e9, block::has_screen(b) ? "on" : "off");
        const int D = cfg.dim, V = cfg.vocab, P = kMaxPos, Ex = cfg.experts, K = cfg.topk, L = cfg.layers;
        Acts a;
        a.tokens = ctx_alloc(c, P * 4), a.h = ctx_alloc(c, (size_t)P * 4 * D * 4), a.res = ctx_alloc(c, (size_t)P * 4 * D * 4);
        a.xn = ctx_alloc(c, (size_t)P * D * 4), a.sub = ctx_alloc(c, (size_t)P * D * 4), a.shared = ctx_alloc(c, (size_t)P * D * 4);
        a.routed = ctx_alloc(c, (size_t)P * kMaxTopk * D * 4), a.logits = ctx_alloc(c, (size_t)P * V * 4), a.top = ctx_alloc(c, P * 8);
        memset(a.sub.contents, 0, a.sub.length), memset(a.routed.contents, 0, a.routed.length);
        std::vector<Route> routes(L);
        for (int il = 0; il < L; il++) {
            Route &r = routes[il];
            r.group = il, r.ids = ctx_alloc(c, P * kMaxTopk * 4), r.w = ctx_alloc(c, P * kMaxTopk * 4), r.hit = ctx_alloc(c, P * kMaxTopk * 4);
            r.slot = ctx_alloc(c, P * kMaxTopk * 4), r.miss = ctx_alloc(c, (1 + P * kMaxTopk) * 4), r.guess = ctx_alloc(c, (1 + kMaxGuess) * 4);
        }
        const std::vector<int> toks = {0, 19923, 995, 128803};
        auto set_tokens = [&](int n, int first) {
            for (int j = 0; j < n; j++) buf_as<int>(a.tokens)[j] = toks[(first + j) % toks.size()];
        };
        auto layer = [&](Step &s, int il, int n) {
            block::attn_in(b, s, il, a, n);
            block::attn_out(b, s, il, a, n);
            block::router(b, s, il, a, n, routes[il]);
            block::guess(b, s, il + 1, a, n, routes[il], 6);
            block::shared(b, s, il, a, n);
            block::combine(b, s, il, a, n, routes[il]);
        };

        // 1) layer by layer at n = 4, checking the router and the guesses on the GPU's own xn
        const int n = 4;
        set_tokens(n, 0);
        {
            Step s = step_begin(c);
            block::embed(b, s, a, n);
            step_run(s);
        }
        int selbad = 0, wbad = 0, gbad = 0;
        double min_gap = 1e30;
        std::vector<uint16_t> gate((size_t)Ex * D), gnext((size_t)Ex * D);
        std::vector<float> bias(Ex), bnext(Ex);
        auto read_gate = [&](int il, std::vector<uint16_t> &g, std::vector<float> &bb) {
            const std::string p = "layers." + std::to_string(il) + ".ffn.gate.";
            ck.read(ck.need(p + "weight"), g.data()), ck.read(ck.need(p + "bias"), bb.data());
        };
        auto scores64 = [&](const std::vector<uint16_t> &g, const float *x, std::vector<double> &s64) {
            for (int e = 0; e < Ex; e++) {
                double y, m;
                ref_dot_bf16(&g[(size_t)e * D], x, D, &y, &m);
                s64[e] = ref_sqrt_softplus(y);
            }
        };
        for (int il = 0; il < L; il++) {
            Step s = step_begin(c);
            layer(s, il, n);
            // the layer's xn is the FFN side's until the next attn_in: read it after the step
            step_run(s);
            read_gate(il, gate, bias);
            if (il + 1 < L) read_gate(il + 1, gnext, bnext);
            const Route &r = routes[il];
            std::vector<std::vector<int>> next_rows(n);
            for (int j = 0; j < n; j++) {
                const float *x = buf_as<float>(a.xn) + (size_t)j * D;
                std::vector<double> s64(Ex);
                scores64(gate, x, s64);
                std::vector<int> o(Ex);
                for (int e = 0; e < Ex; e++) o[e] = e;
                std::stable_sort(o.begin(), o.end(), [&](int p, int q) { return s64[p] + bias[p] > s64[q] + bias[q]; });
                min_gap = std::min(min_gap, (s64[o[K - 1]] + bias[o[K - 1]]) - (s64[o[K]] + bias[o[K]]));
                double sum = 0;
                for (int t = 0; t < K; t++) sum += s64[o[t]];
                for (int t = 0; t < K; t++) {
                    selbad += buf_as<int>(r.ids)[j * kMaxTopk + t] != o[t];
                    wbad += fabs(buf_as<float>(r.w)[j * kMaxTopk + t] - s64[o[t]] / sum * 1.5) > 1e-5;
                }
                if (il + 1 < L) {
                    std::vector<double> sn(Ex);
                    scores64(gnext, x, sn);
                    std::vector<int> on(Ex);
                    for (int e = 0; e < Ex; e++) on[e] = e;
                    std::stable_sort(on.begin(), on.end(), [&](int p, int q) { return sn[p] + bnext[p] > sn[q] + bnext[q]; });
                    next_rows[j].assign(on.begin(), on.begin() + 6);
                }
            }
            if (il + 1 < L) {
                std::vector<int> want;
                for (int q = 0; q < 6; q++)
                    for (int j = 0; j < n; j++)
                        if (std::find(want.begin(), want.end(), next_rows[j][q]) == want.end() && (int)want.size() < kMaxGuess) want.push_back(next_rows[j][q]);
                bool ok = buf_as<int>(r.guess)[0] == (int)want.size();
                for (size_t i = 0; ok && i < want.size(); i++) ok = buf_as<int>(r.guess)[1 + i] == want[i];
                gbad += !ok;
            } else {
                gbad += buf_as<int>(r.guess)[0] != 0;
            }
        }
        T.check(selbad == 0, "40 layers: router ids (rank order) == FP64 scores' top 6 on the GPU's xn", "%g differ; smallest 6th-7th gap %.2e", selbad, min_gap);
        T.check(wbad == 0, "40 layers: router weights within 1e-5 of FP64", "%g differ", wbad);
        T.check(gbad == 0, "40 layers: guesses == FP64 interleave_topk of the next layer (last: count 0)", "%g layers differ", gbad);

        // 2) final norm, screened head, then the full head on the same xn
        std::vector<int> top_scr(n), top_full(n);
        std::vector<float> val_scr(n), val_full(n);
        {
            Step s = step_begin(c);
            block::final_norm(b, s, a, n);
            block::head(b, s, a, n, false);
            step_run(s);
            for (int j = 0; j < n; j++) top_scr[j] = buf_as<int>(a.top)[j], val_scr[j] = buf_as<float>(a.top)[P + j];
            Step s2 = step_begin(c);
            block::head(b, s2, a, n, true);
            step_run(s2);
            for (int j = 0; j < n; j++) top_full[j] = buf_as<int>(a.top)[j], val_full[j] = buf_as<float>(a.top)[P + j];
        }
        int hbad = 0;
        for (int j = 0; j < n; j++) hbad += top_scr[j] != top_full[j] || fbits(val_scr[j]) != fbits(val_full[j]);
        int cmax = 0;
        for (int j = 0; j < n; j++) cmax = std::max(cmax, buf_as<int>(block::screen_counts(b))[j]);
        T.check(hbad == 0, "screened head == full head after 40 layers (token, logit bits)", "tokens %g %g ...; most candidates %g", top_full[0],
                top_full[1], cmax);
        // the full logits' argmax on the host == acts.top
        int abad = 0;
        for (int j = 0; j < n; j++) {
            const float *l = buf_as<float>(a.logits) + (size_t)j * V;
            int bi = 0;
            for (int i = 1; i < V; i++)
                if (l[i] > l[bi]) bi = i;
            abad += bi != top_full[j];
        }
        T.check(abad == 0, "full head: acts.top == argmax of acts.logits");

        // 3) one command buffer per forward: n = 1 (row 0's token) must give row 0's result bit for bit; and the timing
        auto forward = [&](int nn, bool full) {
            Step s = step_begin(c);
            block::embed(b, s, a, nn);
            for (int il = 0; il < L; il++) layer(s, il, nn);
            block::final_norm(b, s, a, nn);
            block::head(b, s, a, nn, full);
            step_run(s);
            return step_gpu_ms(s);
        };
        set_tokens(1, 0);
        forward(1, false);
        T.check(buf_as<int>(a.top)[0] == top_scr[0] && fbits(buf_as<float>(a.top)[P]) == fbits(val_scr[0]), "n=1 forward == row 0 of n=4 (bits)");
        for (int nn : {1, 4, 8}) {
            set_tokens(nn, 0);
            double best_s = 1e30, best_f = 1e30;
            for (int i = 0; i < 6; i++) best_s = std::min(best_s, forward(nn, false)), best_f = std::min(best_f, forward(nn, true));
            printf("  block part of a forward, 40 layers + head, n=%d: %.2f ms (screened head), %.2f ms (full head)\n", nn, best_s, best_f);
        }
        block::unload(b);
        printf("%s: %d failed\n", T.fails ? "FAIL" : "PASS", T.fails);
        return T.fails;
    }
}
