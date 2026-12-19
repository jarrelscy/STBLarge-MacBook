// The prefill kernels (stbl/mac/prefill): batched matrix products on the checkpoint's stored formats for chunks of
// 64 to 16,384 positions, on the M5's matrix units through MetalPerformancePrimitives' matmul2d.
//
// Arithmetic. A weight tile is decoded in threadgroup memory to BF16 values that equal the stored values exactly: an FP8
// E4M3 code times its UE8M0 power-of-two scale has 4 significant bits, an FP4 E2M1 code times its scale 2, and BF16 has
// 8 bits and FP32's exponent range, so no decoded weight is rounded. The activations of every FP8 / FP4 product are
// FP8-quantized first (act_quant: per 32 values, a power-of-two scale and E4M3 codes, as the official implementation and
// the CUDA engine do), so they too are BF16 values exactly. Every product of two such values is exact in FP32, and the sums
// accumulate in FP32 on the matrix units. What differs from the CUDA engine is only the order of the FP32 additions.
//
// Layouts. Activations row-major: row m (a position, or a (position, expert) pair) at x + m * ldx. Weights as stored:
// W [N][K] (output row n, input k), FP8 scales [N / 32][K / 32]; routed experts per slot: codes [N][K / 2] (low nibble
// first) and scales [N][K / 32]. Outputs FP32 row-major (y + m * ldy), or BF16 where named.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---- formats ---------------------------------------------------------------------------------------------------

inline float e4m3f(uint c) {  // E4M3 (bias 7, no infinities; 0x7f / 0xff are NaN and do not occur in weights)
    const uint e = (c >> 3) & 15u, m = c & 7u;
    const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (c & 128u) ? -v : v;
}
inline float e8m0f(uint s) { return as_type<float>(s << 23); }  // UE8M0: 2^(s - 127) (s = 0 gives 0, as the CUDA engine)
constant float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

inline float pow2_ceil(float t) {  // the smallest power of two >= t (t > 0, normal)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
inline float e4m3_round(float x) {  // round to nearest even on the E4M3 grid, |x| <= 448
    const float a = fabs(x);
    if (a < 0.015625f) return rint(x * 512.f) * 0.001953125f;  // subnormal step 2^-9
    const int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;  // 2^e <= a
    const float q = as_type<float>(uint(e - 3 + 127) << 23);    // step 2^(e-3)
    return rint(x / q) * q;
}
inline float bf16r(float v) { return float(bfloat(v)); }  // round to BF16, nearest even

// ---- act_quant: FP8 per 32 values -------------------------------------------------------------------------------
// The official act_quant(x, 32, ue8m0): per 32 consecutive values of a row, s = 2^ceil(log2(max(amax, 1e-4) / 448)),
// value = bf16(e4m3(clamp(x / s)) * s). One thread a value, a SIMD group a block (rows of k % 32 == 0 values).
// Writes the BF16 values (exact) into qb and, when f32 != 0, the same values as FP32 into qf.
kernel void pf_act_quant_fp8(device const float *x [[buffer(0)]], device bfloat *qb [[buffer(1)]], device float *qf [[buffer(2)]],
                             constant uint3 &p [[buffer(3)]],  // n values, ld src (0: packed), f32 out
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;  // n % 32 == 0: whole SIMD groups leave together
    const float v = x[i];
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const float q = bf16r(e4m3_round(clamp(v / s, -448.f, 448.f)) * s);
    qb[i] = bfloat(q);
    if (p.z) qf[i] = q;
}

// ---- dense GEMM: Y[M][N] = X[M][K] . W[N][K]^T -------------------------------------------------------------------
struct GemmP {
    int M, N, K;     // per group
    int ldx, ldy;    // row strides (elements)
    int x_gk;        // group g reads x columns g * x_gk ..
    int y_gn;        // and writes y columns g * y_gn ..; its weights are rows g * N .. of the matrix
    int round_out;   // 1: outputs rounded to BF16 (the official BF16 tensors)
    int ksc;         // FP8: scale columns (K_total / 32) of the stored matrix
};

// Decodes rows n0 .. n0 + BN - 1, columns k0 .. k0 + BK - 1 of W into ws [BN][BK].
template <int WT, int BN, int BK, int NT>
inline void deq_tile(threadgroup bfloat *ws, device const uchar *w, device const uchar *sc, int n0, int nlast, int k0, int K, int ksc, uint tid) {
    if (WT == 0) {  // FP8 E4M3 with 32 x 32 UE8M0 scales
        for (int i = tid; i < BN * BK / 4; i += NT) {
            const int r = i / (BK / 4), c = (i % (BK / 4)) * 4, n = min(n0 + r, nlast);  // rows past the matrix: its last (not stored)
            const uint v = *(device const uint *)(w + (size_t)n * K + k0 + c);
            const float s = e8m0f(sc[(size_t)(n >> 5) * ksc + ((k0 + c) >> 5)]);
            threadgroup bfloat *d = ws + r * BK + c;
            d[0] = bfloat(e4m3f(v & 255u) * s), d[1] = bfloat(e4m3f((v >> 8) & 255u) * s);
            d[2] = bfloat(e4m3f((v >> 16) & 255u) * s), d[3] = bfloat(e4m3f(v >> 24) * s);
        }
    } else {  // BF16 as stored
        for (int i = tid; i < BN * BK / 4; i += NT) {
            const int r = i / (BK / 4), c = (i % (BK / 4)) * 4, n = min(n0 + r, nlast);
            *(threadgroup uint2 *)(ws + r * BK + c) = *(device const uint2 *)((device const bfloat *)w + (size_t)n * K + k0 + c);
        }
    }
}

template <typename XT, int WT, int BM, int BN, int NSG>
inline void gemm_body(device const XT *x, device const uchar *w, device const uchar *sc, device float *y, constant GemmP &p,
                      threadgroup bfloat *ws, uint3 tg, uint tid) {
    constexpr int BK = 64, NT = NSG * 32;
    const int g = tg.z, m0 = tg.y * BM, n0 = tg.x * BN, nw0 = g * p.N + n0;
    x += (size_t)g * p.x_gk;
    y += (size_t)g * p.y_gn;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device XT, dextents<int32_t, 2>, tensor_inline> X((device XT *)x, dextents<int32_t, 2>(p.K, p.M), array<int, 2>{1, p.ldx});
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W0(ws, extents<int32_t, BK, BN>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W1(ws + BN * BK, extents<int32_t, BK, BN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X), decltype(W0), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    const bool full = m0 + BM <= p.M;
    for (int k0 = 0, t = 0; k0 < p.K; k0 += BK, t ^= 1) {
        deq_tile<WT, BN, BK, NT>(ws + t * BN * BK, w, sc, nw0, g * p.N + p.N - 1, k0, p.K, p.ksc, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            auto tX = X.template slice<BK, BM>(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        } else {
            auto tX = X.slice(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);  // [0] column (n), [1] row (m)
        const int m = m0 + idx[1], n = n0 + idx[0];
        if (m < p.M && n < p.N) y[(size_t)m * p.ldy + n] = p.round_out ? bf16r(cT[i]) : cT[i];
    }
}

#define PF_GEMM(name, XT, WT, BM, BN, NSG)                                                                                         \
    kernel void name(device const XT *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], \
                     device float *y [[buffer(3)]], constant GemmP &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]]) {                                                                   \
        threadgroup bfloat ws[2 * BN * 64];                                                                                        \
        gemm_body<XT, WT, BM, BN, NSG>(x, w, sc, y, p, ws, tg, tid);                                                               \
    }
#define PF_GEMM_TILES(xn, XT, wn, WT)                         \
    PF_GEMM(pf_gemm_##xn##_##wn##_128x64, XT, WT, 128, 64, 4) \
    PF_GEMM(pf_gemm_##xn##_##wn##_64x64, XT, WT, 64, 64, 4)   \
    PF_GEMM(pf_gemm_##xn##_##wn##_32x64, XT, WT, 32, 64, 4)   \
    PF_GEMM(pf_gemm_##xn##_##wn##_256x64, XT, WT, 256, 64, 8) \
    PF_GEMM(pf_gemm_##xn##_##wn##_128x128, XT, WT, 128, 128, 8)
PF_GEMM_TILES(bf16, bfloat, fp8, 0)
PF_GEMM_TILES(f16, half, fp8, 0)
PF_GEMM_TILES(f32, float, fp8, 0)
PF_GEMM_TILES(bf16, bfloat, bf16, 1)
PF_GEMM_TILES(f32, float, bf16, 1)

// ---- routed experts (FP4 E2M1, scales per row per 32 inputs), grouped by expert ------------------------------------
// The chunk's (position, expert) pairs sorted by expert: expert batch entry e has rows q0[e] .. q0[e] + cnt[e] - 1 of the
// gathered activations, its weights at slot byte offset off[e] of the slot buffer.
struct ExpP {
    int D, I;            // hidden 5120, intermediate 2304
    float limit;         // SwiGLU clamp (10)
    int pad;
    ulong seg[6];        // byte offsets in a slot: w1 codes, w1 scales, w3 codes, w3 scales, w2 codes, w2 scales
};

// Rows n0 .. n0 + BN - 1, inputs k0 .. k0 + BK - 1 of an FP4 matrix (K inputs a row) into ws [BN][BK].
template <int BN, int BK, int NT>
inline void deq_fp4(threadgroup bfloat *ws, device const uchar *w, device const uchar *sc, int n0, int k0, int K, uint tid) {
    for (int i = tid; i < BN * BK / 8; i += NT) {  // 4 bytes = 8 values a step
        const int r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        const uint v = *(device const uint *)(w + (size_t)(n0 + r) * (K / 2) + (k0 + c) / 2);
        const float s = e8m0f(sc[(size_t)(n0 + r) * (K / 32) + ((k0 + c) >> 5)]);
        threadgroup bfloat *d = ws + r * BK + c;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) d[j] = bfloat(kFp4[(v >> (4 * j)) & 15u] * s);
    }
}

// gate and up of every pair row of every expert of the batch, SwiGLU with the clamps, times the pair's routing weight:
// mid[q][i] = bf16(silu(min(g, L)) * clamp(u, -L, L) * wt[q]), g = bf16(x_q . w1_i), u = bf16(x_q . w3_i) (the CUDA engine's
// k_pf_swiglu on its round_out GEMMs). Grid: (I / BN, row tiles of the widest expert, experts).
template <int BM, int BN, int NSG>
inline void gu_body(device const bfloat *xg, device const uchar *slots, device const ulong *off, device const int *q0, device const int *cnt,
                    device const float *wt, device float *mid, constant ExpP &p, threadgroup bfloat *ws, uint3 tg, uint tid) {
    constexpr int BK = 64, NT = NSG * 32;
    const int e = tg.z, rows = cnt[e], m0 = tg.y * BM, n0 = tg.x * BN;
    if (m0 >= rows) return;
    const int qa = q0[e], K = p.D;
    device const uchar *slot = slots + off[e];
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X((device bfloat *)xg + (size_t)qa * K, dextents<int32_t, 2>(K, rows));
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> G(ws, extents<int32_t, BK, BN>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> U(ws + BN * BK, extents<int32_t, BK, BN>());
    auto cg = op.template get_destination_cooperative_tensor<decltype(X), decltype(G), float>();
    auto cu = op.template get_destination_cooperative_tensor<decltype(X), decltype(G), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cg.get_capacity(); ++i)
        if (cg.is_valid_element(i)) cg[i] = 0.f, cu[i] = 0.f;
    const bool full = m0 + BM <= rows;
    for (int k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        deq_fp4<BN, BK, NT>(ws, slot + p.seg[0], slot + p.seg[1], n0, k0, K, tid);
        deq_fp4<BN, BK, NT>(ws + BN * BK, slot + p.seg[2], slot + p.seg[3], n0, k0, K, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            auto tX = X.template slice<BK, BM>(k0, m0);
            op.run(tX, G, cg), op.run(tX, U, cu);
        } else {
            auto tX = X.slice(k0, m0);
            op.run(tX, G, cg), op.run(tX, U, cu);
        }
    }
    const float L = p.limit;
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cg.get_capacity(); ++i) {
        if (!cg.is_valid_element(i)) continue;
        const auto idx = cg.get_multidimensional_index(i);
        const int m = m0 + idx[1], n = n0 + idx[0];
        if (m >= rows) continue;
        float gv = bf16r(cg[i]), uv = bf16r(cu[i]);
        if (L > 0) uv = clamp(uv, -L, L), gv = min(gv, L);
        mid[(size_t)(qa + m) * p.I + n] = bf16r(gv / (1.f + exp(-gv)) * uv * wt[qa + m]);
    }
}

// down: eo[yi[q]][d] = bf16(mid_q . w2_d) (mid FP8-quantized, as BF16), the pair's output row yi[q] (position j, route r:
// j * topk + r). Grid: (D / BN, row tiles, experts).
template <int BM, int BN, int NSG>
inline void dn_body(device const bfloat *mq, device const uchar *slots, device const ulong *off, device const int *q0, device const int *cnt,
                    device const int *yi, device bfloat *eo, constant ExpP &p, threadgroup bfloat *ws, uint3 tg, uint tid) {
    constexpr int BK = 64, NT = NSG * 32;
    const int e = tg.z, rows = cnt[e], m0 = tg.y * BM, n0 = tg.x * BN;
    if (m0 >= rows) return;
    const int qa = q0[e], K = p.I;
    device const uchar *slot = slots + off[e];
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> X((device bfloat *)mq + (size_t)qa * K, dextents<int32_t, 2>(K, rows));
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W0(ws, extents<int32_t, BK, BN>());
    tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline> W1(ws + BN * BK, extents<int32_t, BK, BN>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X), decltype(W0), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    const bool full = m0 + BM <= rows;
    for (int k0 = 0, t = 0; k0 < K; k0 += BK, t ^= 1) {
        deq_fp4<BN, BK, NT>(ws + t * BN * BK, slot + p.seg[4], slot + p.seg[5], n0, k0, K, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full) {
            auto tX = X.template slice<BK, BM>(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        } else {
            auto tX = X.slice(k0, m0);
            if (t) op.run(tX, W1, cT); else op.run(tX, W0, cT);
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);
        const int m = m0 + idx[1], n = n0 + idx[0];
        if (m < rows) eo[(size_t)yi[qa + m] * p.D + n] = bfloat(cT[i]);
    }
}

#define PF_GU(name, BM, BN, NSG)                                                                                                  \
    kernel void name(device const bfloat *xg [[buffer(0)]], device const uchar *slots [[buffer(1)]], device const ulong *off [[buffer(2)]], \
                     device const int *q0 [[buffer(3)]], device const int *cnt [[buffer(4)]], device const float *wt [[buffer(5)]],        \
                     device float *mid [[buffer(6)]], constant ExpP &p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],             \
                     uint tid [[thread_index_in_threadgroup]]) {                                                                          \
        threadgroup bfloat ws[2 * BN * 64];                                                                                               \
        gu_body<BM, BN, NSG>(xg, slots, off, q0, cnt, wt, mid, p, ws, tg, tid);                                                           \
    }
#define PF_DN(name, BM, BN, NSG)                                                                                                  \
    kernel void name(device const bfloat *mq [[buffer(0)]], device const uchar *slots [[buffer(1)]], device const ulong *off [[buffer(2)]], \
                     device const int *q0 [[buffer(3)]], device const int *cnt [[buffer(4)]], device const int *yi [[buffer(5)]],          \
                     device bfloat *eo [[buffer(6)]], constant ExpP &p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],             \
                     uint tid [[thread_index_in_threadgroup]]) {                                                                          \
        threadgroup bfloat ws[2 * BN * 64];                                                                                               \
        dn_body<BM, BN, NSG>(mq, slots, off, q0, cnt, yi, eo, p, ws, tg, tid);                                                            \
    }
PF_GU(pf_exp_gu_32x64, 32, 64, 4)
PF_GU(pf_exp_gu_64x64, 64, 64, 4)
PF_GU(pf_exp_gu_128x64, 128, 64, 4)
PF_GU(pf_exp_gu_256x64, 256, 64, 8)
PF_DN(pf_exp_dn_32x64, 32, 64, 4)
PF_DN(pf_exp_dn_64x64, 64, 64, 4)
PF_DN(pf_exp_dn_128x64, 128, 64, 4)
PF_DN(pf_exp_dn_256x64, 256, 64, 8)

// ---- gathers and sums ---------------------------------------------------------------------------------------------
// dst[q][k] = src[xi[q]][k] (BF16 rows of k values, 4 a thread)
kernel void pf_gather_rows(device const bfloat *src [[buffer(0)]], device const int *xi [[buffer(1)]], device bfloat *dst [[buffer(2)]],
                           constant uint2 &p [[buffer(3)]],  // k, rows
                           uint2 i [[thread_position_in_grid]]) {
    const uint c = i.x * 4, q = i.y;
    if (c >= p.x || q >= p.y) return;
    *(device uint2 *)(dst + (size_t)q * p.x + c) = *(device const uint2 *)(src + (size_t)xi[q] * p.x + c);
}

// out[j][d] = bf16(sum over r < topk of eo[j * topk + r][d] (in route order) + shared[j][d]) (the CUDA k_pf_moe_sum)
kernel void pf_moe_sum(device const bfloat *eo [[buffer(0)]], device const float *shared [[buffer(1)]], device float *out [[buffer(2)]],
                       constant uint3 &p [[buffer(3)]],  // positions, topk, dim
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.z) return;
    const uint j = i / p.z, d = i % p.z;
    float v = 0.f;
    for (uint r = 0; r < p.y; r++) v += float(eo[((size_t)j * p.y + r) * p.z + d]);
    out[i] = bf16r(v + shared[i]);
}
