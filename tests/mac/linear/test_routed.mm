// tests/mac/linear/test_routed.mm: linear::routed (the engine's call: core's Step, the engine's Acts / Route) on synthetic
// experts in cache slots. Every (position, rank) row of acts.routed must equal, bit for bit, the direct expert kernels
// (test_linear checks those against FP64) run on that pair alone with the configuration routed uses for its job, and
// rows outside the pass (or past topk / n) must stay untouched. Covers both passes, experts shared by several positions
// (one job, 1 to n columns), the split of 1-2-column and 3+-column jobs, and slots expert_bytes apart with
// expert_bytes > one expert.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>

#include "experts/cscale.h"
#include "harness.h"
#include "ref.h"

#if LINEAR_HAS_ENGINE
#include "core/mac_ctx.h"
#endif

using namespace lintest;
using namespace linref;

static int g_fail = 0;
static void report(const std::string &name, bool ok, const std::string &detail) {
    printf("%-64s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) g_fail++;
    fflush(stdout);
}

int main() {
    @autoreleasepool {
        Dev d;
        if (!d.open()) return 1;
        const int D = 5120, I = 2304, KT = 8, NS = 10;
        const float limit = 10.f;
        const size_t eb = 18825216;  // the expert store's slot stride (experts::kSlotBytes)
        const ExpertLayout lay = stbl::mac::linear::expert_layout(D, I, eb);
        Buf pool = d.buf(eb * NS);
        {
            uint8_t *p = d.ptr<uint8_t>(pool);
            pfor(NS * 64, [&](int t) {
                Rng rr(0xabc0000ull + t);
                const int e = t / 64, part = t % 64;
                uint8_t *sl = p + eb * e;
                for (size_t i = part; i < lay.s1; i += 64) sl[i] = (uint8_t)rr.u32();
                for (size_t i = lay.s1 + part; i < lay.s3 + (size_t)I * D / 32; i += 64) {
                    const bool w2 = i >= lay.s2 && i < lay.s3;
                    const size_t row = (i - (w2 ? lay.s2 : i >= lay.s3 ? lay.s3 : lay.s1)) / ((w2 ? I : D) / 32);
                    sl[i] = (uint8_t)(w2 ? 115 + rr.u32() % 5 : 114 + rr.u32() % 5 + (row % 6 == 0 ? 7 : 0));
                }
            });
        }
        Rng r(99);
        for (int n : {1, 2, 3, 6, 8}) {
            const int topk = 6;
            // routing: position j picks topk distinct ids of NS; id e lives in slot (e * 7) % NS; ~70% hits
            Buf w = d.buf(8 * KT * 4), hit = d.buf(8 * KT * 4), slot = d.buf(8 * KT * 4), xn = d.buf((size_t)8 * D * 4),
                out = d.buf((size_t)8 * KT * D * 4);
            std::vector<std::vector<float>> xq(n);
            for (int j = 0; j < n; j++) {
                std::vector<int> pick;
                // positions overlap a lot (as verify drafts do): ids from a window of 8 of the 10 experts
                while ((int)pick.size() < topk) {
                    const int e = (j % 3 + (int)(r.u32() % 8)) % NS;
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < topk; k++) {
                    d.ptr<float>(w)[j * KT + k] = (float)(0.05 + 0.4 * r.uni());
                    d.ptr<int>(hit)[j * KT + k] = r.uni() < 0.7;
                    d.ptr<int>(slot)[j * KT + k] = (pick[k] * 7) % NS;
                }
                for (int i = 0; i < D; i++) d.ptr<float>(xn)[(size_t)j * D + i] = bf16r((float)r.normal());
                xq[j].assign(d.ptr<float>(xn) + (size_t)j * D, d.ptr<float>(xn) + (size_t)(j + 1) * D);
                act_quant_fp8(xq[j].data(), D);
            }
            const uint32_t sentinel = 0x7fc12345u;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) d.ptr<uint32_t>(out)[i] = sentinel;
#if LINEAR_HAS_ENGINE
            {
                using namespace stbl::mac;
                Ctx *c = ctx_create();
                ModelCfg cfg;
                cfg.dim = D, cfg.inter = I, cfg.swiglu_limit = limit;
                Acts acts{};
                acts.xn = xn.buf, acts.routed = out.buf;
                Route rt;
                rt.w = w.buf, rt.hit = hit.buf, rt.slot = slot.buf;
                Step s = step_begin(c);
                linear::routed(s, cfg, pool.buf, eb, topk, acts, n, rt, 0);
                linear::routed(s, cfg, pool.buf, eb, topk, acts, n, rt, 1);
                step_run(s);
                ctx_destroy(c);
            }
            const char *via = "routed(Step, Acts, Route)";
#else
            d.run([&](id<MTLComputeCommandEncoder> e) {
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 0);
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 1);
            });
            const char *via = "routed_encode";
#endif
            // expected: each pair alone through the direct kernels, with its job's configuration
            const int small = std::min(n, 2);
            const Cfg gs = Linear::pick_gate_up(Fmt::FP4, small), gb = Linear::pick_gate_up(Fmt::FP4, std::max(n, 3));
            const Cfg ds = Linear::resolve(Fmt::FP4, D, I, small, n * topk, Cfg{0, 0, 0, 0});
            const Cfg db = Linear::resolve(Fmt::FP4, D, I, std::max(n, 3), n * topk, Cfg{});  // as routed (forwards)
            Buf xb = d.buf((size_t)D * 4), mb = d.buf((size_t)I * 4), yb = d.buf((size_t)D * 4), jb = d.buf(sizeof(Job));
            int bad = 0, bigjobs = 0, maxcols = 0;
            std::set<std::pair<int, int>> jobs_seen;
            for (int j = 0; j < n; j++)
                for (int k = 0; k < topk; k++) {
                    const int p = d.ptr<int>(hit)[j * KT + k] ? 0 : 1, sl = d.ptr<int>(slot)[j * KT + k];
                    int cnt = 0;
                    for (int q = 0; q < n * topk; q++)
                        if ((d.ptr<int>(hit)[(q / topk) * KT + q % topk] ? 0 : 1) == p && d.ptr<int>(slot)[(q / topk) * KT + q % topk] == sl)
                            cnt++;
                    const bool big = n >= 3 && cnt >= 3;
                    if (jobs_seen.insert({p, sl}).second) bigjobs += big;
                    maxcols = std::max(maxcols, cnt);
                    Job job;
                    job.woff = job.soff = (uint64_t)sl * eb;
                    job.ncol = 1, job.xrow[0] = 0, job.yrow[0] = 0, job.weight[0] = d.ptr<float>(w)[j * KT + k];
                    memcpy(d.ptr<Job>(jb), &job, sizeof job);
                    memcpy(d.ptr<float>(xb), xq[j].data(), (size_t)D * 4);
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.expert_gate_up(e, lay, pool, jb, 1, big ? std::max(n, 3) : small, xb, mb, limit, {}, big ? gb : gs);
                        d.lin.expert_down(e, lay, pool, jb, 1, big ? std::max(n, 3) : small, mb, yb, big ? db : ds);
                    });
                    if (memcmp(d.ptr<float>(yb), d.ptr<float>(out) + (size_t)(j * KT + k) * D, (size_t)D * 4) != 0) bad++;
                }
            int touched = 0;  // rows that no pair of a pass owns
            for (int row = 0; row < 8 * KT; row++) {
                const int j = row / KT, k = row % KT;
                if (j < n && k < topk) continue;
                for (int i = 0; i < D; i++) touched += d.ptr<uint32_t>(out)[(size_t)row * D + i] != sentinel;
            }
            char nm[128], det[160];
            snprintf(nm, sizeof nm, "%s: %d pos x top%d, 2 passes", via, n, topk);
            snprintf(det, sizeof det, "%d of %d rows differ from the direct kernels; %d foreign values written; %zu jobs (%d of 3+ cols), max %d cols",
                     bad, n * topk, touched, jobs_seen.size(), bigjobs, maxcols);
            report(nm, bad == 0 && touched == 0, det);
        }
        {
            // misses the host never resolved (slot -1 from the GPU lookup: the layers a failed forward's drain runs): pass 1
            // must write nothing. Grouped by slot they were one job of 48 columns, past a job's 16, whose writes went far
            // outside the tables and the output (into the expert pool, in the engine).
            const int n = 8, topk = 6;
            Buf w = d.buf(8 * KT * 4), hit = d.buf(8 * KT * 4), slot = d.buf(8 * KT * 4), xn = d.buf((size_t)8 * D * 4),
                out = d.buf((size_t)8 * KT * D * 4);
            for (int i = 0; i < 8 * KT; i++) d.ptr<float>(w)[i] = 0.1f, d.ptr<int>(hit)[i] = 0, d.ptr<int>(slot)[i] = -1;
            for (size_t i = 0; i < (size_t)8 * D; i++) d.ptr<float>(xn)[i] = 0.5f;
            const uint32_t sentinel = 0x7fc12345u;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) d.ptr<uint32_t>(out)[i] = sentinel;
            d.run([&](id<MTLComputeCommandEncoder> e) {
                stbl::mac::linear::routed_encode(e, D, I, limit, KT, pool.buf, eb, topk, xn.buf, out.buf, n, w.buf, hit.buf, slot.buf, 1);
            });
            int touched = 0;
            for (size_t i = 0; i < (size_t)8 * KT * D; i++) touched += d.ptr<uint32_t>(out)[i] != sentinel;
            report("routed_encode: 8 pos x top6 unresolved misses (slot -1), pass 1", touched == 0,
                   std::to_string(touched) + " values written (none expected)");
        }
        {
            // compact slots (experts/cscale.h): the same experts with their scales packed must give the same bits, every
            // job kind (1, 2, 3+ columns), both passes, fast mode too. Scales: most parts within 3 of their base, some
            // 4-15 wide (pool copies with 4-bit deltas), some wider (raw pool copies).
            namespace X = stbl::mac::experts;
            const size_t ceb = X::kCsSlotBytes;
            Buf rawp = d.buf(eb * NS), csp = d.buf(ceb * NS);
            uint8_t *rp = d.ptr<uint8_t>(rawp), *cp = d.ptr<uint8_t>(csp);
            memcpy(rp, d.ptr<uint8_t>(pool), eb * NS);
            int okpack = 1;
            uint64_t parts = 0;
            for (int e = 0; e < NS; e++) {
                Rng rr(0x5ca1e000ull + e);
                uint8_t *sl = rp + eb * e;
                auto fill = [&](size_t off, size_t rows, int nblk, int P) {
                    for (size_t row = 0; row < rows; row++)
                        for (int q = 0; q < nblk / P; q++) {
                            const uint32_t u = rr.u32() % 1000, base = 110 + rr.u32() % 8;
                            const uint32_t span = u < 5 ? 40 : u < 30 ? 12 : 4;  // 0.5% raw, 2.5% 4-bit, else 2-bit
                            for (int i = 0; i < P; i++) sl[off + row * nblk + q * P + i] = (uint8_t)(base + rr.u32() % span);
                        }
                };
                fill(lay.s1, I, D / 32, 160), fill(lay.s2, D, I / 32, 36), fill(lay.s3, I, D / 32, 160);
                memset(cp + ceb * e, 0, ceb);
                okpack &= X::cs_pack_slot(sl, cp + ceb * e, &parts);
            }
            report("compact slots: packed", okpack, std::to_string(parts) + " parts in the pools");
            for (int fast = 0; fast < 2; fast++)
                for (int n : {1, 2, 3, 5, 8, 16}) {
                    const int topk = 6;
                    Buf w = d.buf(16 * KT * 4), hit = d.buf(16 * KT * 4), slot = d.buf(16 * KT * 4), xn = d.buf((size_t)16 * D * 4),
                        o1 = d.buf((size_t)16 * KT * D * 4), o2 = d.buf((size_t)16 * KT * D * 4);
                    for (int j = 0; j < n; j++) {
                        std::vector<int> pick;
                        while ((int)pick.size() < topk) {
                            const int e = (j % 3 + (int)(r.u32() % 8)) % NS;
                            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                        }
                        for (int k = 0; k < topk; k++) {
                            d.ptr<float>(w)[j * KT + k] = (float)(0.05 + 0.4 * r.uni());
                            d.ptr<int>(hit)[j * KT + k] = r.uni() < 0.7;
                            d.ptr<int>(slot)[j * KT + k] = (pick[k] * 7) % NS;
                        }
                        for (int i = 0; i < D; i++) d.ptr<float>(xn)[(size_t)j * D + i] = bf16r((float)r.normal());
                    }
                    memset(d.ptr<uint8_t>(o1), 0, (size_t)16 * KT * D * 4), memset(d.ptr<uint8_t>(o2), 0, (size_t)16 * KT * D * 4);
                    Linear::set_fast_mode(fast);
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        for (int pass = 0; pass < 2; pass++)
                            stbl::mac::linear::routed_encode(e, D, I, limit, KT, rawp.buf, eb, topk, xn.buf, o1.buf, n, w.buf, hit.buf, slot.buf, pass);
                    });
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        for (int pass = 0; pass < 2; pass++)
                            stbl::mac::linear::routed_encode(e, D, I, limit, KT, csp.buf, ceb, topk, xn.buf, o2.buf, n, w.buf, hit.buf, slot.buf, pass);
                    });
                    Linear::set_fast_mode(false);
                    size_t diff = 0, nz = 0;
                    for (size_t i = 0; i < (size_t)n * KT * D; i++)
                        diff += d.ptr<uint32_t>(o1)[i] != d.ptr<uint32_t>(o2)[i], nz += d.ptr<uint32_t>(o1)[i] != 0;
                    char nm[128];
                    snprintf(nm, sizeof nm, "compact slots: %d pos x top%d, 2 passes%s", n, topk, fast ? ", fast mode" : "");
                    report(nm, diff == 0 && nz > 0, std::to_string(diff) + " values differ from the raw slots' (" + std::to_string(nz) + " written)");
                }
            // the prefill-shaped direct kernels on one job: gate-up and down by the matmul2d configurations too
            for (int mma : {0, 1, 2, 3}) {
                const ExpertLayout cl = stbl::mac::linear::expert_layout(D, I, ceb);
                Buf xb = d.buf((size_t)16 * D * 4), m1 = d.buf((size_t)16 * I * 4), m2 = d.buf((size_t)16 * I * 4),
                    y1 = d.buf((size_t)16 * D * 4), y2 = d.buf((size_t)16 * D * 4), jb = d.buf(sizeof(Job));
                const int nc = mma == 2 ? 16 : mma == 3 ? 4 : mma == 1 ? 6 : 1;
                Job job{};
                job.ncol = nc;
                for (int c = 0; c < nc; c++) job.xrow[c] = c, job.yrow[c] = c, job.weight[c] = 0.3f;
                for (size_t i = 0; i < (size_t)nc * D; i++) d.ptr<float>(xb)[i] = bf16r((float)r.normal());
                for (int c = 0; c < nc; c++) act_quant_fp8(d.ptr<float>(xb) + (size_t)c * D, D);
                int bad = 0;
                for (int sl = 0; sl < NS; sl++) {
                    job.woff = job.soff = (uint64_t)sl * eb;
                    memcpy(d.ptr<Job>(jb), &job, sizeof job);
                    const Cfg gc = mma == 2 ? Cfg{128, 16, 8, 2} : Linear::pick_gate_up(Fmt::FP4, nc);
                    const Cfg dc = mma == 2 ? Cfg{128, 16, 8, 2} : mma == 3 ? Cfg{Linear::decode_g(Fmt::FP4, I), 1, 4, 3}
                                 : mma == 1 ? Cfg{0, 1, 4, 1} : Linear::resolve(Fmt::FP4, D, I, nc, 1, Cfg{0, 0, 0, 0});
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.expert_gate_up(e, lay, rawp, jb, 1, nc, xb, m1, limit, {}, gc);
                        d.lin.expert_down(e, lay, rawp, jb, 1, nc, m1, y1, dc);
                    });
                    job.woff = job.soff = (uint64_t)sl * ceb;
                    memcpy(d.ptr<Job>(jb), &job, sizeof job);
                    d.run([&](id<MTLComputeCommandEncoder> e) {
                        d.lin.expert_gate_up(e, cl, csp, jb, 1, nc, xb, m2, limit, {}, gc);
                        d.lin.expert_down(e, cl, csp, jb, 1, nc, m2, y2, dc);
                    });
                    bad += memcmp(d.ptr<float>(m1), d.ptr<float>(m2), (size_t)nc * I * 4) != 0;
                    bad += memcmp(d.ptr<float>(y1), d.ptr<float>(y2), (size_t)nc * D * 4) != 0;
                }
                char nm[128];
                snprintf(nm, sizeof nm, "compact slots: direct kernels, %d cols, down config mma %d", nc, mma);
                report(nm, bad == 0, std::to_string(bad) + " of " + std::to_string(2 * NS) + " products differ");
            }
        }
        printf("\n%s: %d failed\n", g_fail ? "FAIL" : "OK", g_fail);
        return g_fail ? 1 : 0;
    }
}
