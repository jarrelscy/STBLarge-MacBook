// stbl/mac/linear/linear.metal: the matrix-vector kernels of decode and of the speculative verify (1 to 16 rows) on the
// checkpoint's stored formats, no requantization. Compiled at load (linear.mm) with fast math off.
//
// Formats (one "block" = 32 consecutive values of a weight row along K):
//   FP8   E4M3 codes [rows][k], UE8M0 scales [ceil(rows/32)][k/32] (32x32 blocks)        32 bytes per block
//   FP4   E2M1 codes [rows][k/2] (value 2i in the low nibble of byte i), UE8M0 scales
//         [rows][k/32] (1x32 blocks)                                                      16 bytes per block
//   BF16  [rows][k]                                                                       64 bytes per block
//   F32   [rows][k]                                                                      128 bytes per block
//
// Arithmetic: a decoded weight times its block scale is exact (the scale is a power of two), so each product
// w * s * x rounds as the official w * x then * s does. Each lane keeps 4 FP32 FMA chains per (row, column) over its
// blocks (values i, i+4, .. of a 32-block in chain i % 4 ... see linear.md), adds them pairwise, then the lanes sharing a
// row are added by an xor butterfly. Outputs are FP32, optionally rounded to BF16 (the official GEMMs output BF16).
#include <metal_stdlib>
using namespace metal;

// ---- helpers ------------------------------------------------------------------------------------------------------

inline float bf16r(float x) {  // round to nearest even BF16, returned as FP32
    uint b = as_type<uint>(x);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;  // inf / nan unchanged
    b += 0x7fffu + ((b >> 16) & 1u);
    return as_type<float>(b & 0xffff0000u);
}

inline float e8m0f(uint s) { return as_type<float>(s << 23); }  // 2^(s-127); code 0 gives 0 as the CUDA engine's

// E4M3 value of a code, exactly (RNE grid, no NaN handling: codes 0x7f / 0xff decode to +-480)
inline float e4m3_value(uint c) {
    const uint h = ((c & 0x7fu) << 7) | ((c & 0x80u) << 8);
    return float(as_type<half>(ushort(h))) * 256.0f;
}

// 4 E4M3 codes (the bytes of w, byte 0 first) as float4, each value / 256 (exact: halves hold the E4M3 grid / 256)
inline float4 fp8x4(uint w) {
    const uint a = ((w & 0x007f007fu) << 7) | ((w & 0x00800080u) << 8);                // bytes 0 and 2
    const uint b = (((w >> 8) & 0x007f007fu) << 7) | (((w >> 8) & 0x00800080u) << 8);  // bytes 1 and 3
    const half2 ha = as_type<half2>(a), hb = as_type<half2>(b);
    return float4(float(ha.x), float(hb.x), float(ha.y), float(hb.y));
}

// 8 E2M1 codes (nibble i of w = value i) as two float4, each value / 16384 (exact)
inline void fp4x8(uint w, thread float4 &lo, thread float4 &hi) {
    const uint ev = w & 0x0f0f0f0fu, od = (w >> 4) & 0x0f0f0f0fu;  // values 0,2,4,6 / 1,3,5,7 in bytes 0..3
    const uint a = ((ev & 0x00070007u) << 9) | ((ev & 0x00080008u) << 12);                // values 0, 4
    const uint b = (((ev >> 8) & 0x00070007u) << 9) | (((ev >> 8) & 0x00080008u) << 12);  // values 2, 6
    const uint c = ((od & 0x00070007u) << 9) | ((od & 0x00080008u) << 12);                // values 1, 5
    const uint d = (((od >> 8) & 0x00070007u) << 9) | (((od >> 8) & 0x00080008u) << 12);  // values 3, 7
    const half2 ha = as_type<half2>(a), hb = as_type<half2>(b), hc = as_type<half2>(c), hd = as_type<half2>(d);
    lo = float4(float(ha.x), float(hc.x), float(hb.x), float(hd.x));
    hi = float4(float(ha.y), float(hc.y), float(hb.y), float(hd.y));
}

inline float4 bf16x2x2(uint a, uint b) {  // values 0,1 from a, 2,3 from b
    return float4(as_type<float>(a << 16), as_type<float>(a & 0xffff0000u), as_type<float>(b << 16),
                  as_type<float>(b & 0xffff0000u));
}

// E4M3 round to nearest even of x within [-448, 448] (subnormals step 2^-9)
inline float e4m3_round(float x) {
    const float a = fabs(x);
    if (a == 0.0f) return x;
    int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    e = max(e, -6);
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    return copysign(rint(a / step) * step, x);  // a / step: division by a power of two, exact
}

inline float pow2_ceil(float t) {  // 2^ceil(log2 t), t positive normal (the official fast_log2_ceil)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return as_type<float>(uint(e + 127) << 23);
}

// ---- the job table --------------------------------------------------------------------------------------------------
// A job: one matrix (rows a.rows, k a.k) at byte offsets woff / soff of the weight / scale buffers (plus the kernel's own
// offsets), applied to ncol <= 16 input rows. Column c reads x[xrow[c] * x_stride + xoff ..] and writes
// y[yrow[c] * y_stride + yoff + r]; weight[c] is the routing weight (gate/up kernel only).
struct LinJob {
    ulong woff, soff;
    uint ncol, yoff, xoff, pad1;  // xoff: floats added to every column's x
    uint xrow[16];
    uint yrow[16];
    float weight[16];
};

struct GemvArgs {
    ulong w_base, s_base;  // added to every job's woff / soff
    uint rows, k, nblk;    // nblk = k / 32
    uint x_stride, y_stride;
    uint round_out;        // 1: round outputs to BF16
    uint srow_stride;      // FP8: scale bytes per 32-row block (nblk); FP4: per row (nblk)
    uint x_by_yrow;        // 1: column c reads x row yrow[c] (the routed down projection reads its pair's mid)
};

// ---- formats --------------------------------------------------------------------------------------------------------
// Each format loads one row's block kb into W words and returns its q-th float4 (values 4q .. 4q+3), times sc.

enum { F_FP8 = 0, F_FP4 = 1, F_BF16 = 2, F_F32 = 3 };

template <int F> struct Fmt;

template <> struct Fmt<F_FP8> {
    static constant constexpr int W = 8, BYTES = 32;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[8]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 32u);
        const uint4 a = p[0], b = p[1];
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    }
    static inline float scale(device const uchar *s, uint row, uint kb, uint stride) {
        return e8m0f(s[(row >> 5) * stride + kb]) * 256.0f;
    }
};
template <> struct Fmt<F_FP4> {
    static constant constexpr int W = 4, BYTES = 16;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[4]) {
        const uint4 a = *(device const uint4 *)(row + kb * 16u);
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
    }
    static inline float scale(device const uchar *s, uint row, uint kb, uint stride) {
        return e8m0f(s[row * stride + kb]) * 16384.0f;
    }
};
template <> struct Fmt<F_BF16> {
    static constant constexpr int W = 16, BYTES = 64;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[16]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 64u);
        for (int i = 0; i < 4; i++) {
            const uint4 a = p[i];
            w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = a.z, w[4 * i + 3] = a.w;
        }
    }
    static inline float scale(device const uchar *, uint, uint, uint) { return 1.0f; }
};
template <> struct Fmt<F_F32> {
    static constant constexpr int W = 32, BYTES = 128;
    static inline void load(device const uchar *row, uint kb, thread uint (&w)[32]) {
        device const uint4 *p = (device const uint4 *)(row + kb * 128u);
        for (int i = 0; i < 8; i++) {
            const uint4 a = p[i];
            w[4 * i] = a.x, w[4 * i + 1] = a.y, w[4 * i + 2] = a.z, w[4 * i + 3] = a.w;
        }
    }
    static inline float scale(device const uchar *, uint, uint, uint) { return 1.0f; }
};

// the 8 float4 of a loaded block, times sc, handed to f(q, value4)
template <int F> struct Dec;
template <> struct Dec<F_FP8> {
    template <class Fn> static inline void each(thread const uint (&w)[8], float sc, Fn f) {
        for (int q = 0; q < 8; q++) f(q, fp8x4(w[q]) * sc);
    }
};
template <> struct Dec<F_FP4> {
    template <class Fn> static inline void each(thread const uint (&w)[4], float sc, Fn f) {
        for (int q = 0; q < 4; q++) {
            float4 lo, hi;
            fp4x8(w[q], lo, hi);
            f(2 * q, lo * sc);
            f(2 * q + 1, hi * sc);
        }
    }
};
template <> struct Dec<F_BF16> {
    template <class Fn> static inline void each(thread const uint (&w)[16], float, Fn f) {
        for (int q = 0; q < 8; q++) f(q, bf16x2x2(w[2 * q], w[2 * q + 1]));
    }
};
template <> struct Dec<F_F32> {
    template <class Fn> static inline void each(thread const uint (&w)[32], float, Fn f) {
        for (int q = 0; q < 8; q++)
            f(q, float4(as_type<float>(w[4 * q]), as_type<float>(w[4 * q + 1]), as_type<float>(w[4 * q + 2]),
                        as_type<float>(w[4 * q + 3])));
    }
};

// ---- the row-dot core -----------------------------------------------------------------------------------------------
// One simdgroup: G groups of L = 32 / G lanes; group g owns rows row0 + g*RS .. + RS-1 (row0 for the simdgroup);
// lane li of a group takes blocks li, li + L, ... Returns, in every lane of a group, the full sums of its rows by
// column (after the butterfly), in out[r][c].
template <int F, int G, int RS, int NC>
inline void rows_dot(device const uchar *wbase, device const uchar *sbase, uint row_g, uint rows, uint k, uint nblk,
                     uint sstride, thread device const float *(&xp)[NC], uint li, thread float (&out)[RS][NC]) {
    constexpr int L = 32 / G;
    using T = Fmt<F>;
    device const uchar *wr[RS];
    uint rr[RS];
    for (int r = 0; r < RS; r++) {
        rr[r] = min(row_g + uint(r), rows - 1u);
        wr[r] = wbase + (ulong)rr[r] * (ulong)(nblk * T::BYTES);
    }
    float4 acc[RS][NC];
    for (int r = 0; r < RS; r++)
        for (int c = 0; c < NC; c++) acc[r][c] = float4(0.0f);
    for (uint kb = li; kb < nblk; kb += L) {
        uint w[RS][T::W];
        float sc[RS];
        for (int r = 0; r < RS; r++) {
            T::load(wr[r], kb, w[r]);
            sc[r] = T::scale(sbase, rr[r], kb, sstride);
        }
        for (int r = 0; r < RS; r++) {
            Dec<F>::each(w[r], sc[r], [&](int q, float4 wv) {
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(device const float4 *)(xp[c] + kb * 32u + uint(q) * 4u);
                    acc[r][c] = fma(wv, xv, acc[r][c]);
                }
            });
        }
    }
    for (int r = 0; r < RS; r++)
        for (int c = 0; c < NC; c++) {
            float s = (acc[r][c].x + acc[r][c].y) + (acc[r][c].z + acc[r][c].w);
            for (int o = L / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, ushort(o));
            out[r][c] = s;
        }
}

// ---- dense / job GEMV -----------------------------------------------------------------------------------------------
// Grid: (ceil(rows / (NSG G RS)), njobs); threads NSG * 32.
template <int F, int G, int RS, int NC>
kernel void lin_gemv(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                     device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                     constant GemvArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int L = 32 / G;
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint g = lane / L, li = lane % L;
    const uint row_g = (tg.x * nsg + sg) * (G * RS) + g * RS;
    if ((tg.x * nsg + sg) * (G * RS) >= a.rows) return;  // the whole simdgroup is past the end (no barriers here)
    device const float *xp[NC];
    for (int c = 0; c < NC; c++) {
        const uint cc = uint(c) < ncol ? uint(c) : 0u;
        xp[c] = X + (ulong)(a.x_by_yrow ? j.yrow[cc] : j.xrow[cc]) * a.x_stride + j.xoff;
    }
    float out[RS][NC];
    rows_dot<F, G, RS, NC>(Wb + a.w_base + j.woff, Sb + a.s_base + j.soff, row_g, a.rows, a.k, a.nblk, a.srow_stride,
                           xp, li, out);
    if (li != 0) return;
    for (int r = 0; r < RS; r++) {
        const uint row = row_g + uint(r);
        if (row >= a.rows) break;
        for (int c = 0; c < NC; c++) {
            if (uint(c) >= ncol) break;
            const float v = out[r][c];
            Y[(ulong)j.yrow[c] * a.y_stride + j.yoff + row] = a.round_out ? bf16r(v) : v;
        }
    }
}

// ---- gate + up + SwiGLU (+ routing weight) + FP8 act quant ----------------------------------------------------------
// One threadgroup: 32 consecutive intermediate rows m0 .. m0+31 of one job: gate rows (w1) and up rows (w3), 64 weight
// rows over NSG = 64 / (G RS) simdgroups, all of the job's columns. Then per column, as the official Expert and the CUDA
// engine's k_swiglu_q: g = bf16(gate), u = bf16(up); u = clamp(u, -limit, limit), g = min(g, limit) (limit > 0);
// h = bf16(silu(g) * u * weight); mid = act_quant_fp8(h) over the 32 values (bf16(e4m3(h / s) * s)).
// Optional debug output gu: [pair][2][inter] the unrounded gate / up sums.
struct GateUpArgs {
    ulong w1, s1, w3, s3;  // offsets added to each job's woff (codes) / soff (scales)
    uint inter, k, nblk;   // inter rows, k = input width
    uint x_stride, mid_stride;
    uint srow_stride;
    float limit;
    uint debug;  // 1: also write the unrounded gate / up sums into gu
};

template <int F, int G, int RS, int NC>
kernel void lin_gate_up(device const uchar *Wb [[buffer(0)]], device const uchar *Sb [[buffer(1)]],
                        device const float *X [[buffer(2)]], device float *MID [[buffer(3)]],
                        constant GateUpArgs &a [[buffer(4)]], device const LinJob *jobs [[buffer(5)]],
                        device float *GU [[buffer(6)]], device const uchar *W3b [[buffer(7)]],
                        device const uchar *S3b [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int L = 32 / G;
    threadgroup float part[64][NC];
    device const LinJob &j = jobs[tg.y];
    const uint ncol = j.ncol;
    if (ncol == 0) return;
    const uint g = lane / L, li = lane % L;
    const uint m0 = tg.x * 32u;
    const uint wrow = sg * (G * RS) + g * RS;  // 0..63: < 32 gate rows, >= 32 up rows (a group never straddles)
    const bool up = wrow >= 32u;
    device const float *xp[NC];
    for (int c = 0; c < NC; c++) xp[c] = X + (ulong)j.xrow[uint(c) < ncol ? c : 0] * a.x_stride + j.xoff;
    float out[RS][NC];
    device const uchar *wb = (up ? W3b + a.w3 : Wb + a.w1) + j.woff;
    device const uchar *sb = (up ? S3b + a.s3 : Sb + a.s1) + j.soff;
    rows_dot<F, G, RS, NC>(wb, sb, m0 + (wrow & 31u), a.inter, a.k, a.nblk, a.srow_stride, xp, li, out);
    if (li == 0)
        for (int r = 0; r < RS; r++)
            for (int c = 0; c < NC; c++) part[wrow + uint(r)][c] = out[r][c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < ncol; c += nsg) {
        const float gs = part[lane][c], us = part[32 + lane][c];
        float gv = bf16r(gs), uv = bf16r(us);
        if (a.limit > 0.0f) {
            uv = min(max(uv, -a.limit), a.limit);
            gv = min(gv, a.limit);
        }
        const float h = bf16r(gv / (1.0f + precise::exp(-gv)) * uv * j.weight[c]);
        const float amax = max(simd_max(fabs(h)), 1e-4f);
        const float s = pow2_ceil(amax * (1.0f / 448.0f));
        const float q = bf16r(e4m3_round(min(max(h / s, -448.0f), 448.0f)) * s);
        const ulong o = (ulong)j.yrow[c] * a.mid_stride + m0 + lane;
        MID[o] = q;
        if (a.debug) {
            GU[(ulong)j.yrow[c] * 2u * a.inter + m0 + lane] = gs;
            GU[(ulong)j.yrow[c] * 2u * a.inter + a.inter + m0 + lane] = us;
        }
    }
}

// ---- act_quant_fp8: per 32 values, s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) * s) ------------
kernel void lin_act_quant_fp8(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                              constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float v = i < n ? src[i] : 0.0f;  // n % 32 == 0: whole simdgroups are in or out
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    if (i < n) dst[i] = bf16r(e4m3_round(min(max(v / s, -448.0f), 448.0f)) * s);
}

// ---- peak read bandwidth probe: each thread sums uint4 loads, strided over the grid ---------------------------------
kernel void lin_bw_read(device const uint4 *src [[buffer(0)]], device uint *sink [[buffer(1)]],
                        constant ulong &n4 [[buffer(2)]], uint i [[thread_position_in_grid]],
                        uint nt [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (ulong p = i; p < n4; p += nt * 4ul) {
        const uint4 a = src[p];
        const uint4 b = p + nt < n4 ? src[p + nt] : uint4(0);
        const uint4 c = p + 2ul * nt < n4 ? src[p + 2ul * nt] : uint4(0);
        const uint4 d = p + 3ul * nt < n4 ? src[p + 3ul * nt] : uint4(0);
        acc ^= a ^ b ^ c ^ d;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) sink[0] = 1u;
}

// ---- instances ------------------------------------------------------------------------------------------------------
#define LIN_GEMV(F, FN, G, RS, NC)                                                                                      \
    template [[host_name("lin_gemv_" #FN "_g" #G "_r" #RS "_c" #NC)]] kernel void lin_gemv<F, G, RS, NC>(            \
        device const uchar *, device const uchar *, device const float *, device float *, constant GemvArgs &,        \
        device const LinJob *, uint2, uint, uint, uint);
#define LIN_GU(F, FN, G, RS, NC)                                                                                        \
    template [[host_name("lin_gate_up_" #FN "_g" #G "_r" #RS "_c" #NC)]] kernel void lin_gate_up<F, G, RS, NC>(      \
        device const uchar *, device const uchar *, device const float *, device float *, constant GateUpArgs &,      \
        device const LinJob *, device float *, device const uchar *, device const uchar *, uint2, uint, uint, uint);

// linear.mm appends the LIN_GEMV / LIN_GU lines of the instances it uses
