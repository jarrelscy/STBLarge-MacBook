// tests/mac/linear/bench_routed.mm: where the routed experts' GPU time goes at decode and verify sizes (1-16 positions).
// Builds routed_encode's dispatches itself (the same calls) so that each stage can be timed alone and in sequence:
//   prep     lin_route_prep (job tables + act quant), alone
//   gu       the gate/up dispatches alone (tables prepared beforehand)
//   dn       the down dispatches alone
//   gu+dn    both
//   pass0    prep + gu + dn (one routed_encode, pass 0)
//   layer    pass 0 + the empty pass 1 (what the engine runs per layer with every expert cached)
// Slots rotate over 8 disjoint sets (>= 1.2 GB) so that every call reads DRAM. Each figure: the best of 7 command
// buffers of 20 layers. Usage: bench_routed [raw|compact] [n ...]   (default compact, n = 1 2 3 4 6 8)
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <random>
#include <set>
#include <vector>

#include "harness.h"

using namespace lintest;

namespace {

constexpr int kRot = 8, kKt = 8, kTopk = 6, kDim = 5120, kInter = 2304;

struct Tables {
    Buf js, jb, jm, ind, xq, mid;
};

struct RCase {
    int n = 1;
    Buf w, hit, slot[kRot];
    int distinct = 0;
    int jobs1 = 0, jobs2 = 0, jobs3 = 0;  // jobs by column count (1, 2, 3+)
};

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        bool compact = true;
        std::vector<int> ns;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "raw")) compact = false;
            else if (!strcmp(argv[i], "compact")) compact = true;
            else ns.push_back(atoi(argv[i]));
        }
        if (ns.empty()) ns = {1, 2, 3, 4, 6, 8};
        Dev d;
        if (!d.open()) return 1;
        const size_t eb = compact ? ExpertLayout::kCompactSlot : 18825216;
        const ExpertLayout lay = expert_layout(kDim, kInter, eb);
        const double read_bytes = 17694720.0 + (compact ? 94464.0 * 2 + 102400.0 : 1105920.0);
        const int nslots = 40 * kRot + 8;
        Buf pool = d.buf(eb * nslots);
        {
            uint32_t *p = d.ptr<uint32_t>(pool);
            const uint64_t nw = eb * nslots / 4;
            for (uint64_t j = 0; j < nw; j++) p[j] = (uint32_t)(j * 2654435761u) & 0x77777777u;  // compact bases < 0xfe
        }
        Buf xn = d.buf((size_t)16 * kDim * 4), out = d.buf((size_t)16 * kKt * kDim * 4);
        for (int i = 0; i < 16 * kDim; i++) d.ptr<float>(xn)[i] = (float)((i % 13) - 6) * 0.125f;
        std::mt19937 g(7);
        std::vector<RCase> cases;
        for (int n : ns) {
            RCase c;
            c.n = n;
            c.w = d.buf(16 * kKt * 4), c.hit = d.buf(16 * kKt * 4);
            for (auto &b : c.slot) b = d.buf(16 * kKt * 4);
            std::set<int> uniq;
            std::vector<int> cnt(40, 0);
            // drafts share experts: position j draws from a window of 16 experts around the first's choice
            for (int j = 0; j < n; j++) {
                std::vector<int> pick;
                while ((int)pick.size() < kTopk) {
                    const int e = j == 0 || g() % 3 == 0 ? (int)(g() % 40) : (int)(g() % 16);
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < kTopk; k++) {
                    d.ptr<float>(c.w)[j * kKt + k] = 0.2f, d.ptr<int>(c.hit)[j * kKt + k] = 1;
                    for (int v = 0; v < kRot; v++) d.ptr<int>(c.slot[v])[j * kKt + k] = pick[k] + 40 * v;
                    uniq.insert(pick[k]);
                    cnt[pick[k]]++;
                }
            }
            for (int e = 0; e < 40; e++) {
                if (cnt[e] >= (getenv("BR_BIGMIN") ? atoi(getenv("BR_BIGMIN")) : 3)) c.jobs3++;
                else if (cnt[e] >= 2) c.jobs2++;
                else if (cnt[e] == 1) c.jobs1++;
            }
            c.distinct = (int)uniq.size();
            cases.push_back(c);
        }
        Tables T[kRot];
        for (auto &t : T) {
            t.js = d.buf(256 * sizeof(Job)), t.jb = d.buf(256 * sizeof(Job)), t.jm = d.buf(256 * sizeof(Job));
            t.ind = d.buf(96), t.xq = d.buf((size_t)16 * kDim * 4), t.mid = d.buf((size_t)16 * 16 * kInter * 4);
        }
        Linear &L = d.lin;
        // the stages of routed_encode (stbl/mac/linear/routed.mm), on rotation r's tables
        auto stages = [&](id<MTLComputeCommandEncoder> e, const RCase &c, int r, int pass, int mask) {
            const int n = c.n;
            const bool three = !Linear::fast_mode() && n >= 2;
            static const int bm = getenv("BR_BIGMIN") ? atoi(getenv("BR_BIGMIN")) : 3;  // 4: the mid table takes 2-3 columns
            const int small = three ? 1 : std::min(n, 2), big_min = n >= bm ? bm : 0, mid_min = three ? 2 : 0;
            const int midc = std::min(n, bm - 1);
            const int njobs = n * kTopk;
            auto env = [](const char *v, Cfg dflt) {
                const char *s = getenv(v);
                if (!s) return dflt;
                Cfg c;
                sscanf(s, "%d,%d,%d,%d", &c.g, &c.rs, &c.nsg, &c.mma);
                return c;
            };
            const Cfg gs = env("BR_GS", Linear::pick_gate_up(Fmt::FP4, small));
            const Cfg ds = Linear::resolve(Fmt::FP4, kDim, kInter, small, njobs, env("BR_DS", Cfg{0, 0, 0, 0}));
            const Cfg gm = env("BR_GM", Linear::pick_gate_up(Fmt::FP4, 2));
            const Cfg dm = Linear::resolve(Fmt::FP4, kDim, kInter, midc, njobs, env("BR_DM", Cfg{0, 0, 0, 0}));
            const Cfg gb = env("BR_GB", Linear::pick_gate_up(Fmt::FP4, std::max(n, bm)));
            const Cfg db = Linear::resolve(Fmt::FP4, kDim, kInter, std::max(n, bm), njobs, env("BR_DB", Cfg{}));
            const int dn_small = (kDim + Linear::rows_per_threadgroup(ds) - 1) / Linear::rows_per_threadgroup(ds);
            const int dn_mid = (kDim + Linear::rows_per_threadgroup(dm) - 1) / Linear::rows_per_threadgroup(dm);
            const int dn_big = (kDim + Linear::rows_per_threadgroup(db) - 1) / Linear::rows_per_threadgroup(db);
            const Tables &t = T[r];
            const Buf pb{pool.buf, 0};
            if (mask & 1)
                L.expert_jobs(e, Buf{c.w.buf, 0}, Buf{c.hit.buf, 0}, Buf{c.slot[r].buf, 0}, n, kTopk, kKt, pass, eb, big_min,
                              t.js, t.jb, t.ind, kInter / 32, dn_small, dn_big, Buf{xn.buf, 0}, t.xq, kDim, true, mid_min,
                              t.jm, dn_mid);
            const int tsel = (mask >> 3) & 7 ? (mask >> 3) & 7 : 7;
            const bool conc = e.dispatchType == MTLDispatchTypeConcurrent;
            if (conc && (mask & 1) && (mask & 6)) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            static const bool lpt = getenv("BR_LPT") && atoi(getenv("BR_LPT"));
            if ((mask & 2) && lpt) {
                if (big_min && (tsel & 2)) L.expert_gate_up(e, lay, pb, t.jb, njobs, n, t.xq, t.mid, 10.f, {}, gb, Buf{t.ind.buf, 24});
                if (mid_min && (tsel & 4)) L.expert_gate_up(e, lay, pb, t.jm, njobs, midc, t.xq, t.mid, 10.f, {}, gm, Buf{t.ind.buf, 48});
                if (tsel & 1) L.expert_gate_up(e, lay, pb, t.js, njobs, small, t.xq, t.mid, 10.f, {}, gs, Buf{t.ind.buf, 0});
            } else if (mask & 2) {
                if (tsel & 1) L.expert_gate_up(e, lay, pb, t.js, njobs, small, t.xq, t.mid, 10.f, {}, gs, Buf{t.ind.buf, 0});
                if (big_min && (tsel & 2)) L.expert_gate_up(e, lay, pb, t.jb, njobs, n, t.xq, t.mid, 10.f, {}, gb, Buf{t.ind.buf, 24});
                if (mid_min && (tsel & 4)) L.expert_gate_up(e, lay, pb, t.jm, njobs, midc, t.xq, t.mid, 10.f, {}, gm, Buf{t.ind.buf, 48});
            }
            if (conc && (mask & 2) && (mask & 4)) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if ((mask & 4) && lpt) {
                if (big_min && (tsel & 2)) L.expert_down(e, lay, pb, t.jb, njobs, n, t.mid, Buf{out.buf, 0}, db, Buf{t.ind.buf, 36});
                if (mid_min && (tsel & 4)) L.expert_down(e, lay, pb, t.jm, njobs, midc, t.mid, Buf{out.buf, 0}, dm, Buf{t.ind.buf, 60});
                if (tsel & 1) L.expert_down(e, lay, pb, t.js, njobs, small, t.mid, Buf{out.buf, 0}, ds, Buf{t.ind.buf, 12});
            } else if (mask & 4) {
                if (tsel & 1) L.expert_down(e, lay, pb, t.js, njobs, small, t.mid, Buf{out.buf, 0}, ds, Buf{t.ind.buf, 12});
                if (big_min && (tsel & 2)) L.expert_down(e, lay, pb, t.jb, njobs, n, t.mid, Buf{out.buf, 0}, db, Buf{t.ind.buf, 36});
                if (mid_min && (tsel & 4)) L.expert_down(e, lay, pb, t.jm, njobs, midc, t.mid, Buf{out.buf, 0}, dm, Buf{t.ind.buf, 60});
            }
            if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        const int reps = 20, tries = 7;
        auto run_conc = [&](const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
            id<MTLCommandBuffer> cb = [d.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            f(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        auto timeit_c = [&](bool conc, const std::function<void(id<MTLComputeCommandEncoder>, int)> &f) {
            double best = 1e30;
            for (int t = 0; t < tries; t++) {
                auto body = [&](id<MTLComputeCommandEncoder> e) {
                    for (int i = 0; i < reps; i++) f(e, i % kRot);
                };
                best = std::min(best, conc ? run_conc(body) : d.run(body));
            }
            return best / reps * 1e6;
        };
        auto timeit = [&](const std::function<void(id<MTLComputeCommandEncoder>, int)> &f) { return timeit_c(false, f); };
        printf("routed experts, %s slots (%zu B), us per layer (GB/s of distinct expert bytes; %% of 577 GB/s)\n",
               compact ? "compact" : "raw", eb);
        printf("%3s %4s %9s %8s %8s %8s %8s %8s %8s\n", "n", "exp", "jobs1/2/3", "prep", "gu", "dn", "gu+dn", "pass0", "layer");
        for (auto &c : cases) {
            // tables for every rotation, then the stages alone
            d.run([&](id<MTLComputeCommandEncoder> e) {
                for (int r = 0; r < kRot; r++) stages(e, c, r, 0, 1);
            });
            const double tp = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 1); });
            d.run([&](id<MTLComputeCommandEncoder> e) {
                for (int r = 0; r < kRot; r++) stages(e, c, r, 0, 1);
            });
            const double tg = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 2); });
            const double td = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 4); });
            const double tgd = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 6); });
            const double t0 = timeit([&](id<MTLComputeCommandEncoder> e, int r) {
                routed_encode(e, kDim, kInter, 10.f, kKt, pool.buf, eb, kTopk, xn.buf, out.buf, c.n, c.w.buf, c.hit.buf,
                              c.slot[r].buf, 0);
            });
            const double tl = timeit([&](id<MTLComputeCommandEncoder> e, int r) {
                routed_encode(e, kDim, kInter, 10.f, kKt, pool.buf, eb, kTopk, xn.buf, out.buf, c.n, c.w.buf, c.hit.buf,
                              c.slot[r].buf, 0);
                routed_encode(e, kDim, kInter, 10.f, kKt, pool.buf, eb, kTopk, xn.buf, out.buf, c.n, c.w.buf, c.hit.buf,
                              c.slot[r].buf, 1);
            });
            if (const char *dp = getenv("BR_DUMP")) {  // pass 0 on rotation 0, its output rows to DUMP.n<n> (bit comparisons)
                memset(d.ptr<float>(out), 0, (size_t)16 * kKt * kDim * 4);
                d.run([&](id<MTLComputeCommandEncoder> e) { stages(e, c, 0, 0, 1); });
                d.run([&](id<MTLComputeCommandEncoder> e) { stages(e, c, 0, 0, 6); });
                char fn[512];
                snprintf(fn, sizeof fn, "%s.n%d", dp, c.n);
                FILE *f = fopen(fn, "wb");
                fwrite(d.ptr<float>(out), 4, (size_t)c.n * kKt * kDim, f);
                fclose(f);
            }
            if (getenv("BR_TABLES") && c.n >= 2) {
                for (int tb = 1; tb <= 4; tb <<= 1) {
                    const double a = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 2 | tb << 3); });
                    const double b = timeit([&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 4 | tb << 3); });
                    printf("    table %s: gu %.1f dn %.1f us\n", tb == 1 ? "1-col" : tb == 2 ? "3+col" : "2-col", a, b);
                }
            }
            const double tc = timeit_c(true, [&](id<MTLComputeCommandEncoder> e, int r) { stages(e, c, r, 0, 7); });
            printf("    concurrent encoder, pass 0 (prep | gu x3 | dn x3): %.1f us\n", tc);
            if (getenv("BR_SHARED")) {
                // the shared expert (FP8 w1 / w3 / w2) before routed pass 0, as the engine runs them: serial, and
                // interleaved in a concurrent encoder (shared gu | prep; barrier; shared w2 | routed gu; barrier; dn)
                static std::vector<Matrix> W1, W3, W2;
                static Buf smid, sout;
                if (W1.empty()) {
                    for (int r = 0; r < kRot; r++) {
                        auto mk = [&](int rows, int k) {
                            Matrix m;
                            m.fmt = Fmt::FP8, m.rows = rows, m.k = k;
                            m.w = d.buf((size_t)rows * k), m.s = d.buf((size_t)(rows / 32) * (k / 32));
                            uint32_t *p = d.ptr<uint32_t>(m.w);
                            for (size_t j = 0; j < (size_t)rows * k / 4; j++) p[j] = (uint32_t)(j * 2654435761u) & 0x3e3e3e3eu;
                            memset(d.ptr<uint8_t>(m.s), 120, (size_t)(rows / 32) * (k / 32));
                            return m;
                        };
                        W1.push_back(mk(kInter, kDim)), W3.push_back(mk(kInter, kDim)), W2.push_back(mk(kDim, kInter));
                    }
                    smid = d.buf((size_t)16 * kInter * 4), sout = d.buf((size_t)16 * kDim * 4);
                }
                auto sh_gu = [&](id<MTLComputeCommandEncoder> e, int r) {
                    L.shared_gate_up(e, W1[r], W3[r], T[r].xq, kDim, smid, kInter, c.n, 10.f);
                };
                auto sh_dn = [&](id<MTLComputeCommandEncoder> e, int r) { L.gemv(e, W2[r], smid, kInter, sout, kDim, c.n, true); };
                const double ts = timeit([&](id<MTLComputeCommandEncoder> e, int r) { sh_gu(e, r), sh_dn(e, r); });
                const double tser = timeit([&](id<MTLComputeCommandEncoder> e, int r) {
                    sh_gu(e, r), sh_dn(e, r);
                    stages(e, c, r, 0, 7);
                });
                const double tconc = timeit_c(true, [&](id<MTLComputeCommandEncoder> e, int r) {
                    sh_gu(e, r);
                    stages(e, c, r, 0, 1);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    sh_dn(e, r);
                    stages(e, c, r, 0, 2);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    stages(e, c, r, 0, 4);
                });
                const double tconc2 = timeit_c(true, [&](id<MTLComputeCommandEncoder> e, int r) {
                    sh_gu(e, r);
                    stages(e, c, r, 0, 1);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    stages(e, c, r, 0, 2);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    sh_dn(e, r);
                    stages(e, c, r, 0, 4);
                });
                printf("    shared alone %.1f; shared + pass 0: serial %.1f, concurrent interleaved %.1f (w2 beside down: %.1f) us\n", ts, tser, tconc, tconc2);
            }
            const double bytes = c.distinct * read_bytes;
            const double gb = 2.0 / 3.0 * bytes, db = 1.0 / 3.0 * bytes;  // gate+up vs down (scales likewise, roughly)
            char jb[32];
            snprintf(jb, sizeof jb, "%d/%d/%d", c.jobs1, c.jobs2, c.jobs3);
            printf("%3d %4d %9s %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f\n", c.n, c.distinct, jb, tp, tg, td, tgd, t0, tl);
            printf("%3s %4s %9s %8s %7.0f%% %7.0f%% %7.0f%% %7.0f%% %7.0f%%\n", "", "", "", "", 100 * gb / tg / 577e3,
                   100 * db / td / 577e3, 100 * bytes / tgd / 577e3, 100 * bytes / t0 / 577e3, 100 * bytes / tl / 577e3);
            fflush(stdout);
        }
        return 0;
    }
}
