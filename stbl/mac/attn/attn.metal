// DeepSeek-V4.1 attention kernels (stbl/mac/attn). Compiled at load with the safe math mode (no fast math): the
// rounding points (bf16, FP8 E4M3, FP4 E2M1) follow the official inference/model.py and kernel.py, so the divisions,
// exp and rsqrt must be the precise ones.
//
// Activations are float buffers holding bf16-representable values where the official keeps bf16. Caches hold bf16
// bits (ushort). Weights stay in the checkpoint's formats: FP8 E4M3 bytes with UE8M0 scales per 32x32 block, BF16,
// F32.
#include <metal_stdlib>
using namespace metal;

// ---- number formats ----------------------------------------------------------------------------------------------

inline float bf16r(float x) {  // round to nearest even bf16, kept in a float
    uint u = as_type<uint>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}
inline float bf16_val(ushort h) { return as_type<float>(uint(h) << 16); }
inline ushort bf16_bits(float x) { return ushort(as_type<uint>(bf16r(x)) >> 16); }
inline float e4m3_val(uchar b) {  // E4M3 (bias 7) through fp16 (bias 15): exact, subnormals included
    const ushort h = ushort((uint(b & 0x80u) << 8) | (uint(b & 0x7fu) << 7));
    return float(as_type<half>(h)) * 256.0f;
}
inline float e8m0_val(uchar s) { return as_type<float>(uint(s) << 23); }
inline float pow2_ceil(float t) {  // 2^ceil(log2 t), positive normal t (official fast_round_scale)
    const uint b = as_type<uint>(t);
    const int e = int((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return as_type<float>(uint(e + 127) << 23);
}
inline float e4m3_round(float x) {  // RNE onto the E4M3 grid, |x| <= 448
    const float a = fabs(x);
    if (a == 0.0f) return x;
    int e = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    e = max(e, -6);
    const float step = as_type<float>(uint(e - 3 + 127) << 23);
    return copysign(rint(a / step) * step, x);
}
inline float fp4_round(float v) {  // RNE onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, |v| <= 6
    const float a = fabs(v);
    const float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f);
    return copysign(rint(a / step) * step, v);
}
inline uint fkey(float f) {  // unsigned key in the order of the float, -0 == +0
    const uint u = f == 0.0f ? 0u : as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- activation quantization (official act_quant / fp4_act_quant with inplace=True) ------------------------------

// FP8 per 32 with power-of-two scales: dst[i] = bf16(e4m3(x / s) * s), s = 2^ceil(log2(max(amax, 1e-4) / 448)).
// One simdgroup per block of 32 (n a multiple of 32).
kernel void k_act_quant_fp8(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                            constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const bool in = i < n;
    const float v = in ? src[i] : 0.0f;
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    if (in) dst[i] = bf16r(e4m3_round(clamp(v / s, -448.0f, 448.0f)) * s);
}

// quant modes of k_rope_quant
constant int QM_NONE = 0;     // bf16 rounding only
constant int QM_FP8 = 1;      // FP8 E4M3 per 32, UE8M0 scale (act_quant)
constant int QM_FP4_32 = 2;   // FP4 E2M1 per 32, UE8M0 scale (indexer)
constant int QM_FP4_16 = 3;   // FP4 E2M1 per 16, E4M3 scale (compressed KV)

// store modes of k_rope_quant
constant int ST_INPLACE = 0;  // back into x (float)
constant int ST_RING = 1;     // bf16 into cache row (pos % ring)
constant int ST_COMP = 2;     // bf16 into cache row pos / ratio, only when (pos + 1) % ratio == 0

struct RopeQuantArgs {
    uint heads, width, rope;   // rows of `width` per position, RoPE on the last `rope` of each
    uint xstride;              // floats between positions in x
    int pos0;                  // position of row 0
    int pos_shift;             // the RoPE position is pos + pos_shift
    int inverse;               // conjugate rotation
    int qmode, smode;
    uint ring;                 // ST_RING: slots
    int ratio;                 // ST_COMP
    uint cstride;              // ushorts between cache rows
    int norm;                  // RMSNorm the row first (heads == 1; weight at buffer 4)
    float eps;
    int wbf16;                 // the norm weight is bf16 (else f32)
    int write_back;            // store the normed row (before RoPE) back into x
};

// Thread `tid` of a row of `width` (lanes of a simdgroup on 32 consecutive values): RoPE of the tail at position rp
// (adjacent pairs as complex numbers, bf16 as apply_rotary_emb's copy back), then the quantization. Every lane calls it.
inline float rope_quant_val(float val, uint tid, uint width, uint rope, device const float *table, int rp, int inverse, int qmode) {
    const uint base = width - rope;
    const float other = simd_shuffle_xor(val, 1);  // the pair's partner (pairs never straddle a simdgroup)
    if (tid >= base) {
        const uint j = tid - base, p = j >> 1;
        const float c = table[(uint(rp) * (rope / 2) + p) * 2], s0 = table[(uint(rp) * (rope / 2) + p) * 2 + 1];
        const float s = inverse ? -s0 : s0;
        const float re = (j & 1) ? other : val, im = (j & 1) ? val : other;
        val = (j & 1) ? bf16r(re * s + im * c) : bf16r(re * c - im * s);
    } else {
        val = bf16r(val);
    }
    if (qmode == QM_FP8) {
        const float amax = max(simd_max(fabs(val)), 1e-4f);
        const float sc = pow2_ceil(amax * (1.0f / 448.0f));
        val = bf16r(e4m3_round(clamp(val / sc, -448.0f, 448.0f)) * sc);
    } else if (qmode == QM_FP4_32) {
        const float amax = max(simd_max(fabs(val)), 6.0f * exp2(-126.0f));
        const float sc = pow2_ceil(amax * (1.0f / 6.0f));
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    } else if (qmode == QM_FP4_16) {
        float amax = fabs(val);
        for (ushort o = 8; o > 0; o >>= 1) amax = max(amax, simd_shuffle_xor(amax, o));
        amax = max(amax, 6.0f * exp2(-9.0f));
        const float sc = e4m3_round(amax / 6.0f);
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    }
    return val;
}

// RMSNorm of a row held one value per thread (official RMSNorm: fp32, weight * (x * rsqrt(mean(x^2) + eps)), bf16).
inline float row_norm(float val, uint tid, uint width, device const void *w, int wbf16, float eps, threadgroup float *part,
                      uint sg, uint lane) {
    float s = simd_sum(val * val);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint v = 0; v < width / 32; v++) t += part[v];
    const float r = 1.0f / sqrt(t / float(width) + eps);
    const float wi = wbf16 ? bf16_val(((device const ushort *)w)[tid]) : ((device const float *)w)[tid];
    return bf16r(wi * (val * r));
}

// One threadgroup per (head, row) with `width` threads (a multiple of 32): [RMSNorm,] RoPE, quantization, store.
kernel void k_rope_quant(device float *x [[buffer(0)]], device const float *table [[buffer(1)]],
                         device ushort *cache [[buffer(2)]], constant RopeQuantArgs &a [[buffer(3)]],
                         device const void *nw [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const uint h = tg.x, row = tg.y;
    const int pos = a.pos0 + int(row);
    if (a.smode == ST_COMP && ((pos + 1) % a.ratio) != 0) return;
    device float *v = x + row * a.xstride + h * a.width;
    float val = v[tid];
    if (a.norm) {
        val = row_norm(val, tid, a.width, nw, a.wbf16, a.eps, part, sg, lane);
        if (a.write_back) v[tid] = val;
    }
    val = rope_quant_val(val, tid, a.width, a.rope, table, pos + a.pos_shift, a.inverse, a.qmode);
    if (a.smode == ST_INPLACE) {
        v[tid] = val;
    } else if (a.smode == ST_RING) {
        cache[(uint(pos) % a.ring) * a.cstride + h * a.width + tid] = bf16_bits(val);
    } else {
        cache[uint(pos / a.ratio) * a.cstride + h * a.width + tid] = bf16_bits(val);
    }
}

// ---- RMSNorm (official RMSNorm: fp32, weight * (x * rsqrt(mean(x^2) + eps)), then bf16) ---------------------------

struct NormArgs {
    uint dim, xstride, ystride;
    float eps;
    int wbf16;      // weight dtype: 1 bf16, 0 f32
    int pos0, ratio;  // ratio > 0: only rows with (pos0 + row + 1) % ratio == 0
    int fp8;        // also write act_quant(y) (FP8 per 32) to buffer 4 (dim a multiple of the threadgroup size)
};
kernel void k_rms_norm(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const void *w [[buffer(2)]], constant NormArgs &a [[buffer(3)]], device float *yq [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (a.ratio > 0 && ((a.pos0 + int(row) + 1) % a.ratio) != 0) return;
    threadgroup float part[32];
    device const float *xr = x + row * a.xstride;
    float s = 0.0f;
    for (uint i = tid; i < a.dim; i += nt) s += xr[i] * xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = 1.0f / sqrt(part[0] / float(a.dim) + a.eps);
    device float *yr = y + row * a.ystride;
    for (uint i = tid; i < a.dim; i += nt) {
        const float wi = a.wbf16 ? bf16_val(((device const ushort *)w)[i]) : ((device const float *)w)[i];
        const float v = bf16r(wi * (xr[i] * r));
        yr[i] = v;
        if (a.fp8) {  // lanes of a simdgroup hold one block of 32
            const float amax = max(simd_max(fabs(v)), 1e-4f);
            const float s = pow2_ceil(amax * (1.0f / 448.0f));
            yq[row * a.ystride + i] = bf16r(e4m3_round(clamp(v / s, -448.0f, 448.0f)) * s);
        }
    }
}

// ---- dense projections (simple, correct; the linear module's GEMVs replace them) ---------------------------------

struct LinArgs {
    uint rows, k;         // per group: output rows and inputs (k a multiple of 32)
    uint xstride, ystride;
    uint n;               // positions (<= 16)
    int round_out;        // bf16 output
    uint group_rows;      // block-diagonal groups: rows [g*group_rows, ...) read x[g*k, ...); 0 = one group
    uint total_rows;
};

// y[j][r] = sum_c W[r][c] * x[j][c] (* scale of block (r/32, c/32)); one simdgroup per output row, 16 bytes of weight
// per lane per step, N positions at once (a compile-time count: the accumulators stay in registers). DT: 0 FP8 E4M3 +
// UE8M0 scales, 1 BF16, 2 F32. x rows 16-byte aligned.
template <int DT, int N>
kernel void k_lin(device const uchar *w [[buffer(0)]], device const uchar *sc [[buffer(1)]],
                  device const float *x [[buffer(2)]], device float *y [[buffer(3)]], constant LinArgs &a [[buffer(4)]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint r = tg * nsg + sg;
    if (r >= a.total_rows) return;
    const uint g = a.group_rows ? r / a.group_rows : 0;
    x += g * a.k;
    constexpr uint esz = DT == 0 ? 1 : (DT == 1 ? 2 : 4);
    constexpr uint per = 16 / esz;  // values per lane per step
    float acc[N];
    for (int j = 0; j < N; j++) acc[j] = 0.0f;
    device const uchar *wr = w + (size_t)r * a.k * esz;
    device const uchar *sr = sc + (r / 32) * (a.k / 32);
    for (uint c0 = lane * per; c0 < a.k; c0 += 32 * per) {
        const uint2 r0 = *(device const uint2 *)(wr + (size_t)c0 * esz), r1 = *(device const uint2 *)(wr + (size_t)c0 * esz + 8);
        float wv[per];
        if (DT == 0) {
            const uint u[4] = {r0.x, r0.y, r1.x, r1.y};
            for (uint t = 0; t < 16; t++) wv[t] = e4m3_val(uchar((u[t / 4] >> (8 * (t % 4))) & 0xffu));
        } else if (DT == 1) {
            const uint u[4] = {r0.x, r0.y, r1.x, r1.y};
            for (uint t = 0; t < 8; t++) wv[t] = bf16_val(ushort((u[t / 2] >> (16 * (t % 2))) & 0xffffu));
        } else {
            wv[0] = as_type<float>(r0.x), wv[1] = as_type<float>(r0.y), wv[2] = as_type<float>(r1.x), wv[3] = as_type<float>(r1.y);
        }
        const float s = DT == 0 ? e8m0_val(sr[c0 / 32]) : 1.0f;
        for (int j = 0; j < N; j++) {
            device const float4 *xj = (device const float4 *)(x + j * a.xstride + c0);
            float d = 0.0f;
            for (uint t = 0; t < per / 4; t++) {
                const float4 xv = xj[t];
                d += wv[4 * t] * xv.x + wv[4 * t + 1] * xv.y + wv[4 * t + 2] * xv.z + wv[4 * t + 3] * xv.w;
            }
            acc[j] += d * s;
        }
    }
    for (int j = 0; j < N; j++) {
        const float v = simd_sum(acc[j]);
        if (lane == 0) y[j * a.ystride + r] = a.round_out ? bf16r(v) : v;
    }
}
#define LIN_INST(DT, NAME, N) template [[host_name(NAME #N)]] kernel void k_lin<DT, N>(device const uchar *, device const uchar *, \
    device const float *, device float *, constant LinArgs &, uint, uint, uint, uint);
#define LIN_ALL(DT, NAME) LIN_INST(DT, NAME, 1) LIN_INST(DT, NAME, 2) LIN_INST(DT, NAME, 3) LIN_INST(DT, NAME, 4) \
    LIN_INST(DT, NAME, 5) LIN_INST(DT, NAME, 6) LIN_INST(DT, NAME, 7) LIN_INST(DT, NAME, 8) LIN_INST(DT, NAME, 9) \
    LIN_INST(DT, NAME, 10) LIN_INST(DT, NAME, 11) LIN_INST(DT, NAME, 12) LIN_INST(DT, NAME, 13) LIN_INST(DT, NAME, 14) \
    LIN_INST(DT, NAME, 15) LIN_INST(DT, NAME, 16)
LIN_ALL(0, "k_lin_fp8_")
LIN_ALL(1, "k_lin_bf16_")
LIN_ALL(2, "k_lin_f32_")

// ---- compressor ----------------------------------------------------------------------------------------------------

struct CompArgs {
    uint width;      // head_dim
    int pos0, ratio;
    uint ring;       // slots of the per-position state ring
    float eps;
    int wbf16;       // the norm weight is bf16
    uint rope;
};
// The Compressor of row j (official Compressor.forward, decode), one threadgroup of `width` threads per row:
//   ratio 1: lat = norm(wkv x) (bf16 Linear);
//   ratio r > 1: the row's fp32 wkv / wgate outputs into the state ring (slot pos % ring); when the group completes,
//   pooled = bf16(sum_r kv_r * softmax_r(score_r)) over its r positions (this call's rows from kv / sc, earlier ones from
//   the ring), lat = norm(pooled).
// Then, for completed groups: lat (before RoPE, for the index keys) into lat[j], and RoPE at the group's first position,
// FP4 per 16 with E4M3 scales, into the compressed cache row pos / r.
kernel void k_comp_finish(device const float *kv [[buffer(0)]], device const float *sc [[buffer(1)]],
                          device float *skv [[buffer(2)]], device float *ssc [[buffer(3)]], device float *lat [[buffer(4)]],
                          device ushort *comp [[buffer(5)]], device const void *nw [[buffer(6)]],
                          device const float *table [[buffer(7)]], constant CompArgs &a [[buffer(8)]],
                          uint j [[threadgroup_position_in_grid]], uint c [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const int pos = a.pos0 + int(j);
    float x;
    if (a.ratio == 1) {
        x = kv[j * a.width + c];
    } else {
        const uint slot = uint(pos) % a.ring;
        skv[slot * a.width + c] = kv[j * a.width + c];
        ssc[slot * a.width + c] = sc[j * a.width + c];
        if (((pos + 1) % a.ratio) != 0) return;
        float kr[8], sr[8];
        float mx = -INFINITY;
        for (int r = 0; r < a.ratio; r++) {
            const int p = pos - a.ratio + 1 + r;
            if (p >= a.pos0) kr[r] = kv[uint(p - a.pos0) * a.width + c], sr[r] = sc[uint(p - a.pos0) * a.width + c];
            else kr[r] = skv[(uint(p) % a.ring) * a.width + c], sr[r] = ssc[(uint(p) % a.ring) * a.width + c];
            mx = max(mx, sr[r]);
        }
        float sum = 0.0f;
        for (int r = 0; r < a.ratio; r++) sum += exp(sr[r] - mx);
        float acc = 0.0f;
        for (int r = 0; r < a.ratio; r++) acc += kr[r] * (exp(sr[r] - mx) / sum);
        x = bf16r(acc);
    }
    x = row_norm(x, c, a.width, nw, a.wbf16, a.eps, part, sg, lane);
    lat[j * a.width + c] = x;
    x = rope_quant_val(x, c, a.width, a.rope, table, pos + 1 - a.ratio, 0, QM_FP4_16);
    comp[uint(pos / a.ratio) * a.width + c] = bf16_bits(x);
}

// ---- indexer -------------------------------------------------------------------------------------------------------

struct IdxArgs {
    uint heads, dim;     // 32, 128
    int pos0, ratio;     // row j sees (pos0 + j + 1) / ratio keys
    uint sstride;        // floats between rows of the score scratch
    float wscale;        // weights_proj output scale (index_head_dim^-0.5 * n_heads^-0.5)
};
// score[j][t] = bf16(sum_h bf16(relu(bf16(q_h . k_t)) * w_h)), w_h = bf16(bf16(proj_h) * wscale): the official
// einsum in bf16, relu, * weights, sum over heads. One thread per key t; row j's q (heads x dim) in threadgroup memory.
kernel void k_index_score(device const float *q [[buffer(0)]], device const ushort *keys [[buffer(1)]],
                          device const float *w [[buffer(2)]], device float *score [[buffer(3)]],
                          constant IdxArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint2 ntv [[threads_per_threadgroup]]) {
    const uint nt = ntv.x;
    threadgroup float4 qs[32 * 128 / 4];
    threadgroup float ws[32];
    const uint j = tg.y;
    const uint n = uint((a.pos0 + int(j) + 1) / a.ratio);
    const uint t = tg.x * nt + tid;
    if (tg.x * nt >= n) return;
    device const float4 *qj = (device const float4 *)(q + j * a.heads * a.dim);
    for (uint i = tid; i < a.heads * a.dim / 4; i += nt) qs[i] = qj[i];
    for (uint i = tid; i < a.heads; i += nt) ws[i] = bf16r(w[j * a.heads + i] * a.wscale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= n) return;
    device const ushort *kr = keys + (size_t)t * a.dim;
    float acc[32];
    for (uint h = 0; h < 32; h++) acc[h] = 0.0f;
    const uint d4 = a.dim / 4;
    for (uint c = 0; c < d4; c++) {
        const uint2 raw = *(device const uint2 *)(kr + 4 * c);
        const float4 kv = float4(bf16_val(ushort(raw.x & 0xffffu)), bf16_val(ushort(raw.x >> 16)),
                                 bf16_val(ushort(raw.y & 0xffffu)), bf16_val(ushort(raw.y >> 16)));
        for (uint h = 0; h < 32; h++) acc[h] += dot(qs[h * d4 + c], kv);  // heads == 32 (checked at create)
    }
    float s = 0.0f;
    for (uint h = 0; h < 32; h++) s += bf16r(max(bf16r(acc[h]), 0.0f) * ws[h]);
    score[j * a.sstride + t] = bf16r(s);
}

// ---- top-k (the indexer's picks, the candidate blocks) ------------------------------------------------------------------
// The keys are bf16 values (the scores are rounded to bf16; a block's key is its best score, or +inf for the newest),
// so the top 16 bits of the float's order key decide the order exactly. Four dispatches over all rows j:
//   k_tk_hist    histogram of the 16-bit keys (65,536 bins per row, device atomics, one add per simdgroup for a shared bin)
//   k_tk_select  one threadgroup per row: the bin T of the k-th largest and how many keys equal to T are kept (the
//                lowest indices first), from the top; then it clears the histogram for the next use
//   k_tk_count   per chunk of 1024 elements: keys above T, keys equal to T
//   k_tk_emit    per chunk: the kept elements' ranks in index order -> picks (ascending) or the candidate keep flags
// Rows with no more than k elements keep them all (T = 0 is below every key).

struct TkArgs {
    int pos0, ratio;       // row j has n = (pos0 + j + 1) / ratio scores
    uint sstride;          // floats between score rows
    uint k;                // elements to keep: index_topk (picks) or candidate_topk_blocks (blocks)
    uint pstride;          // ints between pick rows
    int use_mask;          // picks: scores outside the candidate blocks are -inf (when there are more blocks than cand_k)
    uint block;            // candidate block size
    uint kstride;          // bytes between keep rows
    uint cand_k;           // candidate_topk_blocks
    int mode;              // 0 picks from the scores, 1 candidate blocks
    uint cstride;          // chunks per row in the count scratch
};

inline uint tk_scores(constant TkArgs &a, uint j) { return uint((a.pos0 + int(j) + 1) / a.ratio); }
inline uint tk_n(constant TkArgs &a, uint j) {
    const uint n = tk_scores(a, j);
    return a.mode ? (n + a.block - 1) / a.block : n;
}
// A block's key: its best score; the block of the newest position pinned at +inf.
inline uint bkey(device const float *s, uint n, uint block, uint last, uint b) {
    if (b == last) return fkey(INFINITY);
    float m = -INFINITY;
    for (uint i = b * block; i < min(n, (b + 1) * block); i++) m = max(m, s[i]);
    return fkey(m);
}
inline uint tk_key(constant TkArgs &a, device const float *s, device const uchar *kp, uint ns, bool masked, uint i) {
    if (a.mode == 0) return fkey((masked && !kp[i / a.block]) ? -INFINITY : s[i]) >> 16;
    return bkey(s, ns, a.block, (ns - 1) / a.block, i) >> 16;
}
inline bool tk_masked(constant TkArgs &a, uint ns) { return a.mode == 0 && a.use_mask && (ns + a.block - 1) / a.block > a.cand_k; }

// grid (ceil(max n / 4096), rows), 256 threads: 16 elements each
kernel void k_tk_hist(device const float *score [[buffer(0)]], device const uchar *keep [[buffer(1)]],
                      device atomic_uint *hist [[buffer(2)]], constant TkArgs &a [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (n <= a.k || tg.x * 4096 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep + j * a.kstride;
    device atomic_uint *h = hist + j * 65536;
    const bool masked = tk_masked(a, ns);
    for (uint e = 0; e < 16; e++) {
        const uint i = tg.x * 4096 + e * 256 + tid;
        const uint bin = i < n ? tk_key(a, s, kp, ns, masked, i) : 0xffffffffu;
        const uint first = simd_broadcast_first(bin);
        const uint same = simd_sum(bin == first ? 1u : 0u);
        if (lane == 0 && first != 0xffffffffu) atomic_fetch_add_explicit(&h[first], same, memory_order_relaxed);
        if (bin != first && bin != 0xffffffffu) atomic_fetch_add_explicit(&h[bin], 1u, memory_order_relaxed);
    }
}

// grid (rows), 1024 threads: thread t sums bins 65535 - 64 t - 63 .. 65535 - 64 t
kernel void k_tk_select(device uint *hist [[buffer(0)]], device uint *sel [[buffer(1)]], constant TkArgs &a [[buffer(2)]],
                        uint j [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tot[32];
    const uint n = tk_n(a, j);
    if (n <= a.k) {
        if (tid == 0) sel[2 * j] = 0, sel[2 * j + 1] = 0;
        return;
    }
    device uint *h = hist + j * 65536;
    const int top = 65535 - 64 * int(tid);
    uint sum = 0;
    for (int b = top; b > top - 64; b--) sum += h[b];
    const uint px = simd_prefix_exclusive_sum(sum), st = simd_sum(sum);
    if (lane == 0) tot[sg] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = px;
    for (uint v = 0; v < sg; v++) before += tot[v];
    if (before < a.k && before + sum >= a.k) {
        uint c = before;
        for (int b = top; b > top - 64; b--) {
            const uint hb = h[b];
            if (c + hb >= a.k) {
                sel[2 * j] = uint(b), sel[2 * j + 1] = a.k - c;
                break;
            }
            c += hb;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int b = top; b > top - 64; b--) h[b] = 0;
}

// grid (ceil(max n / 1024), rows), 256 threads: 4 consecutive elements each
kernel void k_tk_count(device const float *score [[buffer(0)]], device const uchar *keep [[buffer(1)]],
                       device const uint *sel [[buffer(2)]], device uint *cnt [[buffer(3)]], constant TkArgs &a [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_g[8], tg_e[8];
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (tg.x * 1024 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep + j * a.kstride;
    const bool masked = tk_masked(a, ns);
    const uint T = sel[2 * j];
    uint g = 0, e = 0;
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        if (i >= n) break;
        const uint key = n <= a.k ? 0xffffffffu : tk_key(a, s, kp, ns, masked, i);
        g += key > T ? 1u : 0u, e += key == T ? 1u : 0u;
    }
    g = simd_sum(g), e = simd_sum(e);
    if (lane == 0) tg_g[sg] = g, tg_e[sg] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint G = 0, E = 0;
        for (uint v = 0; v < 8; v++) G += tg_g[v], E += tg_e[v];
        cnt[(j * a.cstride + tg.x) * 2] = G, cnt[(j * a.cstride + tg.x) * 2 + 1] = E;
    }
}

kernel void k_tk_emit(device const float *score [[buffer(0)]], device const uchar *keep_in [[buffer(1)]],
                      device const uint *sel [[buffer(2)]], device const uint *cnt [[buffer(3)]], device int *picks [[buffer(4)]],
                      device uchar *keep_out [[buffer(5)]], constant TkArgs &a [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_g[8], tg_e[8], base[2];
    const uint j = tg.y, n = tk_n(a, j), ns = tk_scores(a, j);
    if (tg.x * 1024 >= n) return;
    device const float *s = score + j * a.sstride;
    device const uchar *kp = keep_in + j * a.kstride;
    const bool masked = tk_masked(a, ns);
    const uint T = sel[2 * j], quota = sel[2 * j + 1];
    if (sg == 0) {  // the kept ones of the earlier chunks
        uint G = 0, E = 0;
        for (uint c = lane; c < tg.x; c += 32) G += cnt[(j * a.cstride + c) * 2], E += cnt[(j * a.cstride + c) * 2 + 1];
        G = simd_sum(G), E = simd_sum(E);
        if (lane == 0) base[0] = G, base[1] = E;
    }
    uint key[4], g = 0, e = 0;
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        key[u] = i >= n ? 0u : (n <= a.k ? 0xffffffffu : tk_key(a, s, kp, ns, masked, i));
        if (i < n) g += key[u] > T ? 1u : 0u, e += key[u] == T ? 1u : 0u;
    }
    const uint pg = simd_prefix_exclusive_sum(g), pe = simd_prefix_exclusive_sum(e);
    const uint sgg = simd_sum(g), sge = simd_sum(e);
    if (lane == 0) tg_g[sg] = sgg, tg_e[sg] = sge;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint G = base[0] + pg, E = base[1] + pe;
    for (uint v = 0; v < sg; v++) G += tg_g[v], E += tg_e[v];
    for (uint u = 0; u < 4; u++) {
        const uint i = tg.x * 1024 + 4 * tid + u;
        if (i >= n) break;
        const bool gt = key[u] > T, eq = key[u] == T;
        const bool kept = gt || (eq && E < quota);
        if (a.mode == 0) {
            if (kept) picks[j * a.pstride + G + min(E, quota)] = int(i);
        } else {
            keep_out[j * a.kstride + i] = kept ? 1 : 0;
        }
        G += gt ? 1u : 0u, E += eq ? 1u : 0u;
    }
}

// ---- sparse attention (official sparse_attn over the window and the picked compressed rows, with the sink) ----------

struct AttnArgs {
    uint heads, d;         // 64, 512
    uint rope;
    int pos0;
    uint window, ring;     // window positions; the window cache's slots (ring >= window + rows)
    int ratio;             // 0: no compressed rows
    uint topk, pstride;    // picks per row (at most), ints between pick rows
    uint lmax;             // window + topk: the score scratch's entries per head
    float scale;           // head_dim^-0.5
};

inline device const ushort *attn_row(constant AttnArgs &a, device const ushort *win, device const ushort *comp,
                                     device const int *pk, int pos, uint nwin, uint t) {
    if (t < nwin) return win + (size_t)(uint(pos - int(nwin) + 1 + int(t)) % a.ring) * a.d;
    return comp + (size_t)pk[t - nwin] * a.d;
}
inline uint attn_count(constant AttnArgs &a, int pos, thread uint &nwin) {
    nwin = min(a.window, uint(pos + 1));
    const uint np = a.ratio ? min(a.topk, uint((pos + 1) / a.ratio)) : 0u;
    return nwin + np;
}

// Scores sc[j][h][t] = scale * q[j][h] . kv(t) for 8 heads per threadgroup; each simdgroup takes 4 list entries
// (lanes over d, 16 values each). grid (ceil(lmax / 32), heads / 8, n), 256 threads.
kernel void k_attn_scores(device const float *q [[buffer(0)]], device const ushort *win [[buffer(1)]],
                          device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                          device float *sc [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[8 * 512];
    const uint j = tg.z, h0 = tg.y * 8;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    if (tg.x * 32 >= cnt) return;
    device const float *qj = q + ((size_t)j * a.heads + h0) * a.d;
    for (uint i = tid; i < 8 * a.d; i += 256) qs[i] = qj[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const int *pk = picks + j * a.pstride;
    for (uint e = 0; e < 4; e++) {
        const uint t = tg.x * 32 + sg * 4 + e;
        if (t >= cnt) break;
        device const ushort *r = attn_row(a, win, comp, pk, pos, nwin, t);
        float kv[16];
        for (uint c = 0; c < 16; c++) kv[c] = bf16_val(r[lane + 32 * c]);
        for (uint hh = 0; hh < 8; hh++) {
            float p = 0.0f;
            for (uint c = 0; c < 16; c++) p += qs[hh * 512 + lane + 32 * c] * kv[c];
            p = simd_sum(p);
            if (lane == 0) sc[((size_t)j * a.heads + h0 + hh) * a.lmax + t] = p * a.scale;
        }
    }
}

// Softmax with the sink, as official sparse_attn_kernel does it: the list in blocks of 64 (the official list: the 128
// window slots oldest first, unfilled ones -1, then the picks), a running max m_b over the blocks, probabilities rounded
// to bf16 against the running max of their block, fp32 sums. In place over the scores:
//   p_t = bf16(exp(s_t - m_b(t))) e^(m_b(t) - m),  den = sum_t exp(s_t - m_b(t)) e^(m_b(t) - m) + exp(sink - m)
// with m the last running max. One simdgroup per head; grid (heads / 4, n), 128 threads.
kernel void k_attn_soft(device float *sc [[buffer(0)]], device const float *sink [[buffer(1)]], device float *den [[buffer(2)]],
                        constant AttnArgs &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, h = tg.x * 4 + sg;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    const uint off = a.window - nwin;  // list entry t is entry t + off of the official list
    const uint nblk = (off + cnt + 63) / 64;
    device float *sh = sc + ((size_t)j * a.heads + h) * a.lmax;
    float mb[16];
    float m = -1e30f;
    for (uint b = 0; b < nblk; b++) {
        const int t0 = int(b * 64) - int(off);
        float bm = -INFINITY;
        for (int t = t0 + int(lane); t < t0 + 64; t += 32)
            if (t >= 0 && t < int(cnt)) bm = max(bm, sh[t]);
        m = max(m, simd_max(bm));
        mb[b] = m;
    }
    float sum = 0.0f;
    for (uint t = lane; t < cnt; t += 32) {
        const float m_b = mb[(t + off) / 64];
        const float e = exp(sh[t] - m_b), f = exp(m_b - m);
        sum += e * f;
        sh[t] = bf16r(e) * f;
    }
    sum = simd_sum(sum);
    if (lane == 0) den[j * a.heads + h] = sum + exp(sink[h] - m);
}

// The weighted sum of the rows over a quarter of the list: part[j][q][h][i] = sum_t p_t v_t[i] for t in quarter q.
// 4 heads x 128 dims per threadgroup of 128 threads; grid (d / 128, heads / 4, 4 n).
kernel void k_attn_pv(device const float *sc [[buffer(0)]], device const ushort *win [[buffer(1)]],
                      device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                      device float *part [[buffer(4)]], constant AttnArgs &a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 pr[160];
    threadgroup uint rowoff[160];
    const uint j = tg.z / 4, q = tg.z % 4, h0 = tg.y * 4, i = tg.x * 128 + tid;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    const uint len = (cnt + 3) / 4, t0 = q * len, t1 = min(cnt, t0 + len);
    device const float *s = sc + ((size_t)j * a.heads + h0) * a.lmax;
    device const int *pk = picks + j * a.pstride;
    for (uint t = t0 + tid; t < t1; t += 128) {
        pr[t - t0] = float4(s[t], s[a.lmax + t], s[2 * a.lmax + t], s[3 * a.lmax + t]);
        rowoff[t - t0] = t < nwin ? (uint(pos - int(nwin) + 1 + int(t)) % a.ring) * a.d : uint(pk[t - nwin]) * a.d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0.0f;
    uint t = t0;
    const uint w1 = min(t1, max(t0, nwin));  // window rows t0 .. w1 - 1, then compressed rows
    for (; t + 8 <= w1; t += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = bf16_val(win[rowoff[t - t0 + u] + i]);
        for (uint u = 0; u < 8; u++) acc += pr[t - t0 + u] * v[u];
    }
    for (; t < w1; t++) acc += pr[t - t0] * bf16_val(win[rowoff[t - t0] + i]);
    for (; t + 8 <= t1; t += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = bf16_val(comp[rowoff[t - t0 + u] + i]);
        for (uint u = 0; u < 8; u++) acc += pr[t - t0 + u] * v[u];
    }
    for (; t < t1; t++) acc += pr[t - t0] * bf16_val(comp[rowoff[t - t0] + i]);
    device float *o = part + (((size_t)j * 4 + q) * a.heads + h0) * a.d + i;
    o[0] = acc.x, o[a.d] = acc.y, o[2 * a.d] = acc.z, o[3 * a.d] = acc.w;
}

// o[j][h] = act_quant(rope^-1(bf16((part_0 + part_1 + part_2 + part_3) / den[j][h]))): the attention's output, its RoPE
// removed at the row's position and FP8 per 32 (official: o, apply_rotary_emb(inverse), act_quant before wo_a).
// One threadgroup of d threads per (head, row).
kernel void k_attn_comb(device const float *part [[buffer(0)]], device const float *den [[buffer(1)]],
                        device float *out [[buffer(2)]], constant AttnArgs &a [[buffer(3)]], device const float *table [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, j = tg.y, hd = a.heads * a.d;
    device const float *p = part + (size_t)j * 4 * hd + h * a.d + i;
    float v = bf16r((((p[0] + p[hd]) + p[2 * hd]) + p[3 * hd]) / den[j * a.heads + h]);
    v = rope_quant_val(v, i, a.d, a.rope, table, a.pos0 + int(j), 1, QM_FP8);
    out[(size_t)j * hd + h * a.d + i] = v;
}
