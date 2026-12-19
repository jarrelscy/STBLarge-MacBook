// Timings of the prefill kernels at the model's shapes (GPU time from the command buffers, best of several runs):
// every dense product of a layer for chunks of M positions, and the routed experts of a chunk of n positions with routes
// spread over all 384 experts (uniform). Prints TFLOPS and the time per layer and per chunk (40 layers).
//   bench_prefill [--tiles]   (--tiles: every tile of every shape, to choose the defaults)
#include "prefill.h"
#include "pf_plan.h"
#include "pf_ref.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace stbl_mac;
using namespace pfref;

static double gpu_time(PfCtx &c, int reps, const std::function<void(id<MTLComputeCommandEncoder>)> &f) {
    double best = 1e30;
    for (int it = 0; it < reps + 1; it++) {
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        f(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) printf("error: %s\n", [[cb.error description] UTF8String]);
        const double t = cb.GPUEndTime - cb.GPUStartTime;
        if (it && t < best) best = t;  // the first run warms the pipeline and the caches' TLB
    }
    return best;
}

struct Op {
    const char *name;
    int N, K, groups;
    PfWType wt;
    double per_layer;  // how many of this product a layer has on average (index/compressor layers are a subset)
};

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool tiles = argc > 1 && !strcmp(argv[1], "--tiles");
        PfCtx c;
        std::string err;
        if (!pf_ctx_init(c, &err)) return printf("%s\n", err.c_str()), 1;
        Rng r(5);
        // per-layer dense products (DeepSeek-V4.1-Flash-1214): 38 of 40 layers have compressed KV (ratio 1 or 2), 4 are KV
        // source layers (their compressor), 8 index source layers (indexer wq_b / weights_proj / wk)
        const Op ops[] = {
            {"wq_a", 1280, 5120, 1, PF_W_FP8, 1},
            {"wkv", 512, 5120, 1, PF_W_FP8, 1},
            {"wq_b", 32768, 1280, 1, PF_W_FP8, 1},
            {"wo_a (8 groups)", 1024, 4096, 8, PF_W_FP8, 1},
            {"wo_b", 5120, 8192, 1, PF_W_FP8, 1},
            {"shared w1", 2304, 5120, 1, PF_W_FP8, 1},
            {"shared w3", 2304, 5120, 1, PF_W_FP8, 1},
            {"shared w2", 5120, 2304, 1, PF_W_FP8, 1},
            {"router (bf16)", 384, 5120, 1, PF_W_BF16, 1},
            {"indexer wq_b", 4096, 1280, 1, PF_W_FP8, 8.0 / 40},
            {"compressor wkv+wgate (bf16)", 1024, 5120, 1, PF_W_BF16, 4.0 / 40},
        };
        const int Ms[] = {64, 128, 256, 512, 1024, 2048, 4096};
        const int maxM = 4096;
        id<MTLBuffer> x = pf_buf(c, (size_t)maxM * 32768 * 2), y = pf_buf(c, (size_t)maxM * 32768 * 4);
        for (size_t i = 0; i < x.length / 2; i++) ((uint16_t *)x.contents)[i] = bf16_of((float)(r.normal()));
        printf("dense products, BF16 (FP8-quantized) activations, FP32 out; ms per call and TFLOPS\n");
        printf("%-28s", "product");
        for (int M : Ms) printf(" %15d", M);
        printf("\n");
        std::vector<double> layer_ms(sizeof Ms / sizeof *Ms, 0.0);
        std::vector<double> layer_flop(layer_ms.size(), 0.0);
        for (const Op &o : ops) {
            const size_t rows = (size_t)o.N * o.groups;
            id<MTLBuffer> w = pf_buf(c, rows * o.K * (o.wt == PF_W_FP8 ? 1 : 2)), s = pf_buf(c, (rows / 32 + 1) * (o.K / 32));
            if (o.wt == PF_W_FP8) fill_fp8((uint8_t *)w.contents, w.length, r), fill_scales((uint8_t *)s.contents, s.length, r);
            else for (size_t i = 0; i < w.length / 2; i++) ((uint16_t *)w.contents)[i] = bf16_of((float)(r.normal() * 0.02));
            printf("%-28s", o.name);
            for (size_t mi = 0; mi < layer_ms.size(); mi++) {
                const int M = Ms[mi];
                PfGemm g;
                g.x = {x, 0}, g.w = {w, 0}, g.scale = {s, 0}, g.y = {y, 0}, g.wt = o.wt, g.M = M, g.N = o.N, g.K = o.K, g.groups = o.groups;
                g.x_gk = o.groups > 1 ? o.K : 0, g.y_gn = o.groups > 1 ? o.N : 0;
                const double flop = 2.0 * M * o.N * o.K * o.groups;
                double t = gpu_time(c, 4, [&](id<MTLComputeCommandEncoder> e) { pf_gemm(c, e, g); });
                if (tiles) {
                    for (const char *tl : {"32x64", "64x64", "128x64", "256x64", "128x128"}) {
                        g.tile = tl;
                        const double tt = gpu_time(c, 3, [&](id<MTLComputeCommandEncoder> e) { pf_gemm(c, e, g); });
                        printf("\n    tile %-8s M %5d: %.3f ms %.1f TFLOPS", tl, M, tt * 1e3, flop / tt / 1e12);
                    }
                    printf("\n%-28s", "");
                }
                printf(" %7.3f %5.1fT", t * 1e3, flop / t / 1e12);
                layer_ms[mi] += t * 1e3 * o.per_layer;
                layer_flop[mi] += flop * o.per_layer;
            }
            printf("\n");
        }
        printf("%-28s", "dense per layer (ms)");
        for (size_t mi = 0; mi < layer_ms.size(); mi++) printf(" %7.3f %5.1fT", layer_ms[mi], layer_flop[mi] / layer_ms[mi] / 1e9);
        printf("\n%-28s", "dense us per position");
        for (size_t mi = 0; mi < layer_ms.size(); mi++) printf(" %15.3f", layer_ms[mi] * 1e3 / Ms[mi]);
        printf("\n\n");

        // routed experts: 384 experts in one slot buffer, chunk of n positions, uniform routes
        const int D = 5120, I = 2304, E = 384, topk = 6;
        PfSlotLayout lay = pf_slot_layout_packed(D, I);
        const size_t slot = (lay.bytes + 16383) / 16384 * 16384;
        id<MTLBuffer> slots = pf_buf(c, slot * E);
        for (int e = 0; e < E; e++) {
            uint8_t *b = (uint8_t *)slots.contents + (size_t)e * slot;
            arc4random_buf(b, lay.bytes);
            for (int sg = 1; sg < 6; sg += 2) {
                const size_t ns = (sg == 5 ? lay.bytes : lay.seg[sg + 1]) - lay.seg[sg];
                fill_scales(b + lay.seg[sg], ns, r, 116, 121);
            }
        }
        printf("routed experts (FP4), %d experts of %.2f MB in one buffer, uniform routes; gather + gate/up/SwiGLU + act_quant + down + sum\n",
               E, lay.bytes / 1e6);
        const int ns[] = {64, 256, 512, 1024, 2048, 4096, 8192, 16384};
        const int maxn = 16384;
        id<MTLBuffer> xq = pf_buf(c, (size_t)maxn * D * 2), xg = pf_buf(c, ((size_t)maxn * topk + 256) * D * 2), gub = pf_buf(c, (size_t)maxn * topk * I * 8),
                      midq = pf_buf(c, ((size_t)maxn * topk + 256) * I * 2), eo = pf_buf(c, (size_t)maxn * topk * D * 2), sh = pf_buf(c, (size_t)maxn * D * 4),
                      out = pf_buf(c, (size_t)maxn * D * 4);
        for (size_t i = 0; i < (size_t)maxn * D; i++) ((uint16_t *)xq.contents)[i] = bf16_of(bf16r((float)r.normal()));
        for (int n : ns) {
            std::vector<int> ids(n * topk);
            std::vector<float> wts(n * topk, 0.2f);
            for (int j = 0; j < n; j++)
                for (int k = 0; k < topk; k++) {
                    int e;
                    bool dup;
                    do {
                        e = (int)(r.next() % E), dup = false;
                        for (int q = 0; q < k; q++) dup |= ids[j * topk + q] == e;
                    } while (dup);
                    ids[j * topk + k] = e;
                }
            PfExpertBatch b = pf_group_routes(ids.data(), wts.data(), n, topk, E);
            const int Q = (int)b.xi.size(), ne = (int)b.expert.size();
            auto ibuf = [&](const std::vector<int> &v) { id<MTLBuffer> bb = pf_buf(c, v.size() * 4); memcpy(bb.contents, v.data(), v.size() * 4); return bb; };
            id<MTLBuffer> xi = ibuf(b.xi), yi = ibuf(b.yi), q0 = ibuf(b.q0), cnt = ibuf(b.cnt), wt = pf_buf(c, Q * 4), off = pf_buf(c, ne * 8);
            memcpy(wt.contents, b.wt.data(), Q * 4);
            for (int e = 0; e < ne; e++) ((uint64_t *)off.contents)[e] = (uint64_t)b.expert[e] * slot;
            PfExperts ex;
            ex.xg = {xg, 0}, ex.slots = {slots, 0}, ex.off = {off, 0}, ex.q0 = {q0, 0}, ex.cnt = {cnt, 0}, ex.yi = {yi, 0}, ex.wt = {wt, 0};
            ex.gu = {gub, 0}, ex.midq = {midq, 0}, ex.eo = {eo, 0}, ex.ne = ne, ex.Q = Q, ex.widest = b.widest, ex.lay = lay;
            std::vector<int> items;
            pf_expert_tiles(b.cnt, items, ex.cls);
            id<MTLBuffer> itb = ibuf(items);
            ex.items = {itb, 0};
            const double flop = 2.0 * Q * 3.0 * D * I;
            auto all = [&](id<MTLComputeCommandEncoder> e) {
                pf_gather_rows(c, e, {xq, 0}, {xi, 0}, {xg, 0}, Q, D);
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_experts(c, e, ex);
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_moe_sum(c, e, {eo, 0}, {sh, 0}, {out, 0}, n, topk, D);
            };
            const double t = gpu_time(c, 3, all);
            printf("n %5d: %3d experts, %6d pairs, widest %4d, mean %6.1f rows: %8.3f ms per layer, %5.1f TFLOPS, %7.3f us per position, %6.2f s per chunk (40 layers)\n",
                   n, ne, Q, b.widest, (double)Q / ne, t * 1e3, flop / t / 1e12, t * 1e6 / n, t * 40);
            if (tiles)
                for (int fr : {32, 64, 128, 256}) {
                    pf_expert_tiles(b.cnt, items, ex.cls, fr);
                    id<MTLBuffer> it2 = ibuf(items);
                    ex.items = {it2, 0};
                    const double tt = gpu_time(c, 2, all);
                    printf("    all tiles of %3d rows %8.3f ms %5.1f TFLOPS\n", fr, tt * 1e3, flop / tt / 1e12);
                }
        }
        return 0;
    }
}
