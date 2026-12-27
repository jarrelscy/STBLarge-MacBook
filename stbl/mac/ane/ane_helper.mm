// stbl_ane_helper: the process that holds the ANE prefill's models (ane_proc.h, docs/mac/ane.md "Helper").
//   stbl_ane_helper DIR LAYERS ROWS CHUNKS SHM_FD SOCK_FD
//   stbl_ane_helper DIR LAYERS ROWS CHUNKS ios:ID,ID,... SOCK_FD    the private route (ane_private.h): the MIL programs
//     L<il>_<kind>/{model.mil,weights/weight.bin} in DIR, the chunks' pieces in the engine's global IOSurfaces (8 a chunk, in Layout's order)
// Loads L<il>_{attn_in,attn_out,shared}.aimodel for every layer, maps the shared region (CHUNKS chunks of ROWS rows),
// says ready (Rep, secs = load seconds; status != 0 and err: it could not), then runs one call per request until QUIT or
// the engine's end of the socket closes.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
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

// The private route: one program per (kind, layer), one request per (kind, chunk) on the engine's IOSurfaces.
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
        std::vector<ane::priv::Prog *> fn[3];
        int compiled = 0;
        for (int il = 0; il < layers; il++)
            for (int k = 0; k < 3; k++) {
                static const char *kind[3] = {"attn_in", "attn_out", "shared"};
                bool c = false;
                ane::priv::Prog *f = ane::priv::load(dir + "/L" + std::to_string(il) + "_" + kind[k], &err, &c);
                if (!f) return fail(sock, err), 1;
                compiled += c;
                fn[k].push_back(f);
            }
        if (compiled) fprintf(stderr, "stbl: ane helper: compiled %d of %d programs\n", compiled, 3 * layers);
        // requests: attn_in's outputs in the daemon's order (by name: kv, q, qa), checked on layer 0's program
        int ord[3] = {-1, -1, -1};  // the request's output i is the chunk's piece 1 + ord[i] (QA KV Q)
        const std::vector<std::string> on = ane::priv::output_names(fn[0][0]);
        for (size_t i = 0; i < on.size() && i < 3; i++) ord[i] = on[i] == "qa" ? 0 : on[i] == "kv" ? 1 : on[i] == "q" ? 2 : -1;
        if (on.size() != 3 || ord[0] < 0 || ord[1] < 0 || ord[2] < 0 || ord[0] == ord[1] || ord[1] == ord[2] || ord[0] == ord[2])
            return fail(sock, "ane helper: attn_in's outputs not qa, kv, q (" + std::to_string(on.size()) + " names)"), 1;
        std::vector<ane::priv::Req *> rq[3];
        for (int c = 0; c < nch; c++) {
            IOSurfaceRef *p = &surf[(size_t)c * 8];  // XH QA KV Q OH YH FH SH
            const ane::priv::Buf xh{p[0], 0}, oh{p[4], 0}, fh{p[6], 0}, yh{p[5], 0}, sh{p[7], 0};
            const ane::priv::Buf ino[3] = {{p[1 + ord[0]], 0}, {p[1 + ord[1]], 0}, {p[1 + ord[2]], 0}};
            rq[0].push_back(ane::priv::request(&xh, 1, ino, 3));
            rq[1].push_back(ane::priv::request(&oh, 1, &yh, 1));
            rq[2].push_back(ane::priv::request(&fh, 1, &sh, 1));
            if (!rq[0].back() || !rq[1].back() || !rq[2].back()) return fail(sock, "ane helper: _ANERequest failed"), 1;
        }
        Rep ready{};
        ready.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!put(sock, &ready, sizeof ready)) return 1;
        Req q;
        while (get(sock, &q, sizeof q) && q.kind != QUIT) {
            Rep r{};
            if (q.layer < 0 || q.layer >= layers || q.chunk < 0 || q.chunk >= nch || q.kind < 0 || q.kind > 2) {
                r.status = 1;
                snprintf(r.err, sizeof r.err, "ane helper: bad request %d %d %d", q.kind, q.layer, q.chunk);
            } else {
                const auto t = std::chrono::steady_clock::now();
                const bool ok = ane::priv::run(fn[q.kind][q.layer], rq[q.kind][q.chunk], &err);
                r.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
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
                }
            }
            if (!put(sock, &r, sizeof r)) return 1;
        }
    }
    return 0;  // the exit gives the models' memory back
}
