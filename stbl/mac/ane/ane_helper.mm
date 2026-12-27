// stbl_ane_helper: the process that holds the ANE prefill's models (ane_proc.h, docs/mac/ane.md "Helper").
//   stbl_ane_helper DIR LAYERS ROWS CHUNKS SHM_FD SOCK_FD
//   stbl_ane_helper DIR LAYERS ROWS CHUNKS ios:ID,ID,... SOCK_FD    the private route (ane_private.h): the MIL programs
//     L<il>/{model.mil,weights/weight.bin} in DIR (functions attn_in, attn_out, shared), the chunks' pieces in the engine's global IOSurfaces (8 a chunk, in Layout's order)
// Loads L<il>_{attn_in,attn_out,shared}.aimodel for every layer, maps the shared region (CHUNKS chunks of ROWS rows),
// says ready (Rep, secs = load seconds; status != 0 and err: it could not), then runs one call per request until QUIT or
// the engine's end of the socket closes.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <tuple>
#include <vector>
#include "ane.h"
#include "ane_private.h"
#include "ane_proc.h"

using namespace stbl::mac;
using namespace stbl::mac::ane::proc;

static bool put(int fd, const void *p, size_t n) {
    const char *c = (const char *)p;
    while (n) {
        ssize_t w = write(fd, c, n);
        if (w <= 0) return false;
        c += w, n -= (size_t)w;
    }
    return true;
}
static bool get(int fd, void *p, size_t n) {
    char *c = (char *)p;
    while (n) {
        ssize_t r = read(fd, c, n);
        if (r <= 0) return false;
        c += r, n -= (size_t)r;
    }
    return true;
}
static void fail(int sock, const std::string &e) {
    fprintf(stderr, "stbl: %s\n", e.c_str());  // whole (the reply holds 240 characters)
    Rep r{};
    r.status = 1;
    snprintf(r.err, sizeof r.err, "%s", e.c_str());
    put(sock, &r, sizeof r);
}

// Measuring (STBL_MAC_ANE_SAVE=DIR): the first call of each (kind, layer, chunk) for the layers in
// STBL_MAC_ANE_SAVE_LAYERS (default 0,20,39) and chunks 0 and 7 writes its input and outputs to
// DIR/L<layer>_<kind>_c<chunk>_<piece>.bin (pieces x qa kv q o ao xs sy), for comparing the routes on real activations.
struct Saver {
    std::string dir;
    std::vector<int> layers;
    std::vector<std::string> done;
    Saver() {
        if (const char *d = getenv("STBL_MAC_ANE_SAVE"); d && *d) dir = d;
        const char *l = getenv("STBL_MAC_ANE_SAVE_LAYERS");
        for (const char *p = l && *l ? l : "0,20,39"; *p;) {
            char *e = nullptr;
            layers.push_back((int)strtol(p, &e, 10));
            p = *e == ',' ? e + 1 : e;
        }
    }
    // pieces: (name, address, bytes)
    void save(int kind, int layer, int chunk, std::initializer_list<std::tuple<const char *, const void *, size_t>> pieces) {
        static const char *kinds[3] = {"attn_in", "attn_out", "shared"};
        if (dir.empty() || (chunk != 0 && chunk != 7) || std::find(layers.begin(), layers.end(), layer) == layers.end()) return;
        const std::string key = "L" + std::to_string(layer) + "_" + kinds[kind] + "_c" + std::to_string(chunk);
        if (std::find(done.begin(), done.end(), key) != done.end()) return;
        done.push_back(key);
        for (const auto &[n, p, b] : pieces)
            if (FILE *f = fopen((dir + "/" + key + "_" + n + ".bin").c_str(), "wb")) fwrite(p, 1, b, f), fclose(f);
    }
};

// The private route: one program per layer (functions attn_in, attn_out, shared), one request per (kind, chunk) on the
// engine's IOSurfaces, bound by name; a request serves every layer's program.
static int run_private(const std::string &dir, int layers, int S, int nch, const char *ids, int sock) {
    @autoreleasepool {
        std::vector<IOSurfaceRef> surf;
        for (const char *p = ids; *p;) {
            char *e = nullptr;
            const unsigned long id = strtoul(p, &e, 10);
            IOSurfaceRef s = e != p ? IOSurfaceLookup((IOSurfaceID)id) : nullptr;
            if (!s) return fail(sock, "ane helper: IOSurfaceLookup(" + std::to_string(id) + ") failed"), 1;
            surf.push_back(s);
            p = *e == ',' ? e + 1 : e;
        }
        if ((int)surf.size() != nch * 8) return fail(sock, "ane helper: " + std::to_string(surf.size()) + " IOSurfaces for " + std::to_string(nch) + " chunks"), 1;
        std::string err;
        if (!ane::priv::available(&err)) return fail(sock, err), 1;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ane::priv::Prog *> fn;
        int compiled = 0;
        for (int il = 0; il < layers; il++) {
            bool c = false;
            ane::priv::Prog *f = ane::priv::load(dir + "/L" + std::to_string(il), &err, &c);
            if (!f) return fail(sock, err), 1;
            compiled += c;
            fn.push_back(f);
        }
        if (compiled) fprintf(stderr, "stbl: ane helper: compiled %d of %d programs\n", compiled, layers);
        // the functions, the same in every layer's program; their inputs and outputs by name: the chunk's piece (Layout's
        // order XH QA KV Q OH YH FH SH)
        static const char *kind[3] = {"attn_in", "attn_out", "shared"};
        auto piece = [](std::string n) {
            if (n.size() > 3 && n.compare(n.size() - 3, 3, "_rm") == 0) n.resize(n.size() - 3);
            static const char *names[8] = {"x", "qa", "kv", "q", "o", "ao", "xs", "sy"};
            for (int k = 0; k < 8; k++)
                if (n == names[k]) return k;
            return -1;
        };
        ane::priv::Proc pr[3];
        for (int k = 0; k < 3; k++) {
            if (!ane::priv::procedure(fn[0], kind[k], &pr[k])) return fail(sock, std::string("ane helper: no function ") + kind[k] + " in " + dir + "/L0"), 1;
            for (int il = 1; il < layers; il++) {
                ane::priv::Proc q;
                if (!ane::priv::procedure(fn[il], kind[k], &q) || q.id != pr[k].id || q.in_sym != pr[k].in_sym || q.out_sym != pr[k].out_sym)
                    return fail(sock, std::string("ane helper: function ") + kind[k] + " differs in layer " + std::to_string(il)), 1;
            }
            for (const auto &n : pr[k].in_names)
                if (piece(n) < 0) return fail(sock, "ane helper: unknown input " + n), 1;
            for (const auto &n : pr[k].out_names)
                if (piece(n) < 0) return fail(sock, "ane helper: unknown output " + n), 1;
        }
        std::vector<ane::priv::Req *> rq[3];
        for (int c = 0; c < nch; c++) {
            IOSurfaceRef *p = &surf[(size_t)c * 8];
            for (int k = 0; k < 3; k++) {
                std::vector<ane::priv::Buf> in, out;
                for (const auto &n : pr[k].in_names) in.push_back({p[piece(n)], 0});
                for (const auto &n : pr[k].out_names) out.push_back({p[piece(n)], 0});
                rq[k].push_back(ane::priv::request(pr[k], in.data(), out.data()));
                if (!rq[k].back()) return fail(sock, "ane helper: _ANERequest failed"), 1;
            }
        }
        Rep ready{};
        ready.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!put(sock, &ready, sizeof ready)) return 1;
        Saver sv;
        Req q;
        while (get(sock, &q, sizeof q) && q.kind != QUIT) {
            Rep r{};
            if (q.layer < 0 || q.layer >= layers || q.chunk < 0 || q.chunk >= nch || q.kind < 0 || q.kind > 2) {
                r.status = 1;
                snprintf(r.err, sizeof r.err, "ane helper: bad request %d %d %d", q.kind, q.layer, q.chunk);
            } else {
                const auto t = std::chrono::steady_clock::now();
                const bool ok = ane::priv::run(fn[q.layer], rq[q.kind][q.chunk], &err);
                r.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
                if (!sv.dir.empty()) {
                    IOSurfaceRef *p = &surf[(size_t)q.chunk * 8];
                    auto B = [&](int k) { return IOSurfaceGetBaseAddress(p[k]); };
                    const size_t s = (size_t)S * 2;
                    if (q.kind == ATTN_IN) sv.save(0, q.layer, q.chunk, {{"x", B(0), s * 5120}, {"qa", B(1), s * 1280}, {"kv", B(2), s * 512}, {"q", B(3), s * 32768}});
                    else if (q.kind == ATTN_OUT) sv.save(1, q.layer, q.chunk, {{"o", B(4), s * 32768}, {"ao", B(5), s * 5120}});
                    else sv.save(2, q.layer, q.chunk, {{"xs", B(6), s * 5120}, {"sy", B(7), s * 5120}});
                }
                if (!ok) r.status = 2, snprintf(r.err, sizeof r.err, "%s", err.c_str());
            }
            if (!put(sock, &r, sizeof r)) return 1;
        }
    }
    return 0;  // the exit gives the programs' memory back (no unload: the process ends)
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: stbl_ane_helper DIR LAYERS ROWS CHUNKS SHM_FD SOCK_FD (the engine starts it)\n");
        return 2;
    }
    const std::string dir = argv[1];
    const int layers = atoi(argv[2]), S = atoi(argv[3]), nch = atoi(argv[4]), sock = atoi(argv[6]);
    if (!strncmp(argv[5], "ios:", 4)) return run_private(dir, layers, S, nch, argv[5] + 4, sock);
    const int shm = atoi(argv[5]);
    @autoreleasepool {
        const Layout L = layout(S);
        uint8_t *base = (uint8_t *)mmap(nullptr, L.bytes * nch, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
        if (base == MAP_FAILED) return fail(sock, "ane helper: mmap of the shared region failed"), 1;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        struct Ch {
            id<MTLBuffer> XH, QA, KV, Q, OH, YH, FH, SH;
        };
        std::vector<Ch> ch(nch);
        for (int c = 0; c < nch; c++) {
            uint8_t *b = base + (size_t)c * L.bytes;
            auto W = [&](size_t o, size_t n) {
                return [dev newBufferWithBytesNoCopy:b + o length:n options:MTLResourceStorageModeShared deallocator:nil];
            };
            ch[c] = {W(L.XH, L.nXH), W(L.QA, L.nQA), W(L.KV, L.nKV), W(L.Q, L.nQ), W(L.OH, L.nOH), W(L.YH, L.nYH), W(L.FH, L.nFH), W(L.SH, L.nSH)};
            if (!ch[c].XH || !ch[c].SH) return fail(sock, "ane helper: no-copy Metal buffers failed"), 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ane::Fn *> fn[3];
        std::string err;
        for (int il = 0; il < layers; il++)
            for (int k = 0; k < 3; k++) {
                static const char *kind[3] = {"attn_in", "attn_out", "shared"};
                ane::Fn *f = ane::load(dir + "/L" + std::to_string(il) + "_" + kind[k] + ".aimodel", nullptr, ane::NEURAL_ENGINE, &err);
                if (!f) return fail(sock, err), 1;
                fn[k].push_back(f);
            }
        int ord[3] = {-1, -1, -1};  // attn_in's outputs: the function's index of qa, kv, q
        for (int i = 0; i < 3; i++) {
            const std::string nm = ane::io_name(fn[0][0], true, i);
            const int w = nm == "qa" ? 0 : nm == "kv" ? 1 : nm == "q" ? 2 : -1;
            if (w < 0) return fail(sock, "ane helper: attn_in output " + nm + " unknown"), 1;
            ord[w] = i;
        }
        Rep ready{};
        ready.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!put(sock, &ready, sizeof ready)) return 1;
        Saver sv;
        Req q;
        while (get(sock, &q, sizeof q) && q.kind != QUIT) {
            Rep r{};
            if (q.layer < 0 || q.layer >= layers || q.chunk < 0 || q.chunk >= nch || q.kind < 0 || q.kind > 2) {
                r.status = 1;
                snprintf(r.err, sizeof r.err, "ane helper: bad request %d %d %d", q.kind, q.layer, q.chunk);
            } else {
                @autoreleasepool {
                    const Ch &c = ch[q.chunk];
                    const auto t = std::chrono::steady_clock::now();
                    bool ok;
                    if (q.kind == ATTN_IN) {
                        const ane::Value x = ane::view(c.XH, 0, ane::F16, {S, 5120});
                        ane::Value o[3];
                        o[ord[0]] = ane::view(c.QA, 0, ane::F16, {S, 1280});
                        o[ord[1]] = ane::view(c.KV, 0, ane::F16, {S, 512});
                        o[ord[2]] = ane::view(c.Q, 0, ane::F16, {S, 32768});
                        ok = ane::run(fn[0][q.layer], &x, 1, o, 3, &err);
                    } else if (q.kind == ATTN_OUT) {
                        const ane::Value x = ane::view(c.OH, 0, ane::F16, {S, 32768}), y = ane::view(c.YH, 0, ane::F16, {S, 5120});
                        ok = ane::run(fn[1][q.layer], &x, 1, &y, 1, &err);
                    } else {
                        const ane::Value x = ane::view(c.FH, 0, ane::F16, {S, 5120}), y = ane::view(c.SH, 0, ane::F16, {S, 5120});
                        ok = ane::run(fn[2][q.layer], &x, 1, &y, 1, &err);
                    }
                    r.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
                    if (!ok) r.status = 2, snprintf(r.err, sizeof r.err, "%s", err.c_str());
                    if (!sv.dir.empty()) {
                        const size_t s = (size_t)S * 2;
                        auto B = [&](id<MTLBuffer> b) { return (const void *)b.contents; };
                        if (q.kind == ATTN_IN) sv.save(0, q.layer, q.chunk, {{"x", B(c.XH), s * 5120}, {"qa", B(c.QA), s * 1280}, {"kv", B(c.KV), s * 512}, {"q", B(c.Q), s * 32768}});
                        else if (q.kind == ATTN_OUT) sv.save(1, q.layer, q.chunk, {{"o", B(c.OH), s * 32768}, {"ao", B(c.YH), s * 5120}});
                        else sv.save(2, q.layer, q.chunk, {{"xs", B(c.FH), s * 5120}, {"sy", B(c.SH), s * 5120}});
                    }
                }
            }
            if (!put(sock, &r, sizeof r)) return 1;
        }
    }
    return 0;  // the exit gives the models' memory back
}
