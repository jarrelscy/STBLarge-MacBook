// The private ANE route (ane_private.h) against the Core AI route on the same programs: one layer's attn_in, attn_out and
// shared (the private route: one program, L<layer>/, with the three as functions), the same input (seeded normal) in an IOSurface that is also the Core AI call's Metal buffer (no copy). Prints
// per kind: load (compile) seconds, per-call medians of both routes, and how far the outputs are apart.
//   test_private COREAI_DIR MIL_DIR [layer=0] [calls=50]
// build: clang++ -O2 -std=c++20 -fobjc-arc -I stbl/mac tests/mac/ane/test_private.mm stbl/mac/ane/ane.mm stbl/mac/ane/ane_private.mm \
//          -framework Metal -framework Foundation -framework IOSurface -o /tmp/test_private  (needs stbl/libstbl_ane.dylib: STBL_MAC_ANE_LIB)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#import <Metal/Metal.h>
#include "ane/ane.h"
#include "ane/ane_private.h"
using namespace stbl::mac;
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
static const int S = 512;

struct T {  // a [S, C] FP16 tensor in an IOSurface, wrapped as a Metal buffer
    int C;
    IOSurfaceRef s;
    id<MTLBuffer> b;
    __fp16 *p;
};
static T tensor(id<MTLDevice> dev, int C) {
    const size_t n = ((size_t)S * C * 2 + 16383) / 16384 * 16384;
    T t{C, ane::priv::surface(n, false), nil, nullptr};
    t.p = (__fp16 *)IOSurfaceGetBaseAddress(t.s);
    t.b = [dev newBufferWithBytesNoCopy:t.p length:n options:MTLResourceStorageModeShared deallocator:nil];
    return t;
}
static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    if (argc < 3) return fprintf(stderr, "usage: test_private COREAI_DIR MIL_DIR [layer] [calls]\n"), 2;
    const std::string cdir = argv[1], mdir = argv[2];
    const int L = argc > 3 ? atoi(argv[3]) : 0, calls = argc > 4 ? atoi(argv[4]) : 50;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.f, 1.f);
        struct K {
            const char *name;
            int cin;
            std::vector<std::pair<const char *, int>> outs;
            float scale;
            std::vector<const char *> pnames;  // the outputs' names in the private program
        };
        const K kinds[3] = {{"attn_in", 5120, {{"qa", 1280}, {"kv", 512}, {"q", 32768}}, 1.f, {"qa", "kv", "q"}},
                            {"attn_out", 32768, {{"y", 5120}}, 0.5f, {"ao"}},
                            {"shared", 5120, {{"y", 5120}}, 1.f, {"sy"}}};
        int bad = 0;
        std::string perr;
        bool compiled = false;
        auto tp0 = clk::now();
        ane::priv::Prog *p = ane::priv::load(mdir + "/L" + std::to_string(L), &perr, &compiled);
        if (!p) return fprintf(stderr, "%s\n", perr.c_str()), 1;
        const double lp = ms_since(tp0);
        if (getenv("ATTRS")) printf("%s\n", ane::priv::attributes(p).c_str());
        printf("L%d private program: load %.0f ms (%s)\n", L, lp, compiled ? "compiled" : "cached");
        for (const K &k : kinds) {
            T x = tensor(dev, k.cin);
            // DIST=heavy: magnitudes over several decades, 1% FP16 subnormals and a few values near the top of FP16's range
            const bool heavy = getenv("DIST") && !strcmp(getenv("DIST"), "heavy");
            std::uniform_real_distribution<float> ud(0.f, 1.f);
            for (size_t i = 0; i < (size_t)S * k.cin; i++) {
                float v = nd(rng) * k.scale;
                if (heavy) {
                    const float u = ud(rng);
                    v *= std::exp(1.5f * nd(rng));
                    if (u < 0.01f) v = (nd(rng) > 0 ? 1 : -1) * 3e-6f * ud(rng);  // subnormal (< 6.1e-5)
                    else if (u < 0.0102f) v = (nd(rng) > 0 ? 1 : -1) * 2000.f;
                }
                x.p[i] = (__fp16)v;
            }
            // INPUT=prefix: the input from a file the helper saved (STBL_MAC_ANE_SAVE), prefix + "<kind>_c<chunk>_<piece>.bin"
            // up to the kind, e.g. INPUT=dir/L39_ with CHUNK=0 (default): real activations instead of random ones
            if (const char *in = getenv("INPUT")) {
                static const char *piece[3] = {"x", "o", "xs"};
                const std::string fn = std::string(in) + k.name + "_c" + (getenv("CHUNK") ? getenv("CHUNK") : "0") + "_" +
                                       piece[&k - kinds] + ".bin";
                FILE *fi = fopen(fn.c_str(), "rb");
                if (!fi || fread(x.p, 2, (size_t)S * k.cin, fi) != (size_t)S * k.cin) return fprintf(stderr, "cannot read %s\n", fn.c_str()), 1;
                fclose(fi);
            }
            std::vector<T> oc, op;
            for (auto &o : k.outs) oc.push_back(tensor(dev, o.second)), op.push_back(tensor(dev, o.second));
            // Core AI
            std::string err;
            auto t0 = clk::now();
            ane::Fn *f = ane::load(cdir + "/L" + std::to_string(L) + "_" + k.name + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
            if (!f) return fprintf(stderr, "%s\n", err.c_str()), 1;
            const double lc = ms_since(t0);
            const ane::Value xv = ane::view(x.b, 0, ane::F16, {S, k.cin});
            std::vector<ane::Value> ov(k.outs.size());
            for (size_t i = 0; i < k.outs.size(); i++) {
                const std::string nm = ane::io_name(f, true, (int)i);
                size_t w = 0;
                while (w < k.outs.size() && nm != k.outs[w].first) w++;
                if (w == k.outs.size()) return fprintf(stderr, "output %s?\n", nm.c_str()), 1;
                ov[i] = ane::view(oc[w].b, 0, ane::F16, {S, k.outs[w].second});
            }
            std::vector<double> tc, tp;
            for (int i = 0; i < calls + 3; i++) {
                auto t = clk::now();
                if (!ane::run(f, &xv, 1, ov.data(), (int)ov.size(), &err)) return fprintf(stderr, "%s\n", err.c_str()), 1;
                if (i >= 3) tc.push_back(ms_since(t));
            }
            // private: the function's outputs by name
            ane::priv::Proc pr;
            if (!ane::priv::procedure(p, k.name, &pr)) return fprintf(stderr, "no function %s\n", k.name), 1;
            const ane::priv::Buf bi{x.s, 0};
            std::vector<ane::priv::Buf> bo;
            for (const std::string &n : pr.out_names) {
                size_t w = 0;
                while (w < k.pnames.size() && n != k.pnames[w]) w++;
                if (w == k.pnames.size()) return fprintf(stderr, "%s: output %s?\n", k.name, n.c_str()), 1;
                bo.push_back({op[w].s, 0});
            }
            ane::priv::Req *r = ane::priv::request(pr, &bi, bo.data());
            for (int i = 0; i < calls + 3; i++) {
                auto t = clk::now();
                if (!ane::priv::run(p, r, &err)) return fprintf(stderr, "%s\n", err.c_str()), 1;
                if (i >= 3) tp.push_back(ms_since(t));
            }
            printf("%s L%d: load coreai %.0f ms; call coreai %.3f ms, private %.3f ms (function %d)\n", k.name, L, lc, med(tc), med(tp), pr.id);
            if (const char *dd = getenv("DUMP"))  // DUMP=dir: both routes' outputs, dir/{coreai,private}_<kind>_<output>.bin
                for (size_t w = 0; w < k.outs.size(); w++)
                    for (int r2 = 0; r2 < 2; r2++)
                        if (FILE *fo = fopen((std::string(dd) + (r2 ? "/private_" : "/coreai_") + k.name + "_" + k.outs[w].first + ".bin").c_str(), "wb"))
                            fwrite((r2 ? op : oc)[w].p, 2, (size_t)S * k.outs[w].second, fo), fclose(fo);
            for (size_t w = 0; w < k.outs.size(); w++) {
                const size_t n = (size_t)S * k.outs[w].second;
                double md = 0, mx = 0, s2 = 0, d2 = 0;
                size_t same = 0, nan = 0;
                for (size_t i = 0; i < n; i++) {
                    const double a = oc[w].p[i], b = op[w].p[i];
                    if (std::isnan(b) || std::isnan(a)) {
                        nan++;
                        continue;
                    }
                    md = std::max(md, std::fabs(a - b)), mx = std::max(mx, std::fabs(a));
                    s2 += a * a, d2 += (a - b) * (a - b), same += oc[w].p[i] == op[w].p[i];
                }
                const double rel = std::sqrt(d2 / std::max(s2, 1e-30));
                printf("   %-3s max|a| %.3g  max|d| %.3g  rel rms %.2e  bit-equal %.1f%%  nan %zu\n", k.outs[w].first, mx, md, rel,
                       100.0 * same / n, nan);
                if (nan || rel > 1e-2) bad++;
            }
            ane::priv::free_req(r);
            ane::free_fn(f);
        }
        ane::priv::free_prog(p);
        printf(bad ? "FAIL\n" : "ok\n");
        return bad ? 1 : 0;
    }
}
