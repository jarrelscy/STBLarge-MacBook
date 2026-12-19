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
};

// One threadgroup per (head, row) with `width` threads (a multiple of 32): RoPE on the tail (adjacent pairs as complex
// numbers, rounded to bf16 as apply_rotary_emb's copy back), then the quantization, then the store.
kernel void k_rope_quant(device float *x [[buffer(0)]], device const float *table [[buffer(1)]],
                         device ushort *cache [[buffer(2)]], constant RopeQuantArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, row = tg.y;
    const int pos = a.pos0 + int(row);
    if (a.smode == ST_COMP && ((pos + 1) % a.ratio) != 0) return;
    device float *v = x + row * a.xstride + h * a.width;
    const uint base = a.width - a.rope;
    float val = v[tid];
    // pair (even, odd): the partner through the simdgroup (pairs never straddle a simdgroup)
    const float other = simd_shuffle_xor(val, 1);
    if (tid >= base) {
        const uint j = tid - base, p = j >> 1;
        const int rp = pos + a.pos_shift;
        const float c = table[(uint(rp) * (a.rope / 2) + p) * 2], s0 = table[(uint(rp) * (a.rope / 2) + p) * 2 + 1];
        const float s = a.inverse ? -s0 : s0;
        const float re = (j & 1) ? other : val, im = (j & 1) ? val : other;
        val = (j & 1) ? bf16r(re * s + im * c) : bf16r(re * c - im * s);
    } else {
        val = bf16r(val);
    }
    if (a.qmode == QM_FP8) {
        const float amax = max(simd_max(fabs(val)), 1e-4f);
        const float sc = pow2_ceil(amax * (1.0f / 448.0f));
        val = bf16r(e4m3_round(clamp(val / sc, -448.0f, 448.0f)) * sc);
    } else if (a.qmode == QM_FP4_32) {
        float amax = max(simd_max(fabs(val)), 6.0f * exp2(-126.0f));
        const float sc = pow2_ceil(amax * (1.0f / 6.0f));
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    } else if (a.qmode == QM_FP4_16) {
        float amax = fabs(val);
        for (ushort o = 8; o > 0; o >>= 1) amax = max(amax, simd_shuffle_xor(amax, o));
        amax = max(amax, 6.0f * exp2(-9.0f));
        const float sc = e4m3_round(amax / 6.0f);
        val = bf16r(fp4_round(clamp(val / sc, -6.0f, 6.0f)) * sc);
    }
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
};
kernel void k_rms_norm(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const void *w [[buffer(2)]], constant NormArgs &a [[buffer(3)]],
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
        yr[i] = bf16r(wi * (xr[i] * r));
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
};
// Row j's wkv / wgate outputs (fp32) into the state ring slot (pos0 + j) % ring. grid (width, n).
kernel void k_comp_state(device const float *kv [[buffer(0)]], device const float *sc [[buffer(1)]],
                         device float *skv [[buffer(2)]], device float *ssc [[buffer(3)]], constant CompArgs &a [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, j = gid.y;
    if (c >= a.width) return;
    const uint slot = uint(a.pos0 + int(j)) % a.ring;
    skv[slot * a.width + c] = kv[j * a.width + c];
    ssc[slot * a.width + c] = sc[j * a.width + c];
}
// Rows whose group completes: lat[j][c] = bf16(sum_r kv[r][c] * softmax_r(score[.][c])) over the group's `ratio`
// positions (official Compressor: fp32 pooling, then .to(bf16) before the norm). grid (width, n).
kernel void k_comp_pool(device const float *skv [[buffer(0)]], device const float *ssc [[buffer(1)]],
                        device float *lat [[buffer(2)]], constant CompArgs &a [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, j = gid.y;
    const int pos = a.pos0 + int(j);
    if (c >= a.width || ((pos + 1) % a.ratio) != 0) return;
    float mx = -INFINITY;
    for (int r = 0; r < a.ratio; r++) mx = max(mx, ssc[(uint(pos - a.ratio + 1 + r) % a.ring) * a.width + c]);
    float sum = 0.0f;
    for (int r = 0; r < a.ratio; r++) sum += exp(ssc[(uint(pos - a.ratio + 1 + r) % a.ring) * a.width + c] - mx);
    float acc = 0.0f;
    for (int r = 0; r < a.ratio; r++) {
        const uint s = uint(pos - a.ratio + 1 + r) % a.ring;
        acc += skv[s * a.width + c] * (exp(ssc[s * a.width + c] - mx) / sum);
    }
    lat[j * a.width + c] = bf16r(acc);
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

// Radix select over n keys (one threadgroup of 1024 threads): the k-th largest key T and how many keys equal to T are
// kept (the lowest indices first). KEY(i) is the key of element i.
#define RADIX_SELECT(KEY, N, K, T_OUT, QUOTA_OUT)                                                          \
    {                                                                                                     \
        if (tid == 0) prefix = 0u, need = (K);                                                            \
        for (int shift = 24; shift >= 0; shift -= 8) {                                                    \
            for (uint b = tid; b < 256; b += nt) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed); \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
            const uint hi = shift == 24 ? 0u : (0xffffffffu << uint(shift + 8));                          \
            const uint pf = prefix;                                                                       \
            for (uint i0 = 0; i0 < (N); i0 += nt) {                                                       \
                const uint i = i0 + tid;                                                                  \
                uint bin = 0xffffffffu;                                                                   \
                if (i < (N)) {                                                                            \
                    const uint key = KEY(i);                                                              \
                    if ((key & hi) == pf) bin = (key >> uint(shift)) & 255u;                              \
                }                                                                                         \
                /* clustered scores share a bin: one add per simdgroup for the first lane's bin */         \
                const uint first = simd_broadcast_first(bin);                                             \
                const uint same = simd_sum(bin == first ? 1u : 0u);                                       \
                if (lane == 0 && first != 0xffffffffu)                                                    \
                    atomic_fetch_add_explicit(&hist[first], same, memory_order_relaxed);                  \
                if (bin != first && bin != 0xffffffffu)                                                   \
                    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);                      \
            }                                                                                             \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
            if (tid == 0) {                                                                               \
                int b = 255;                                                                              \
                uint nd = need;                                                                           \
                while (atomic_load_explicit(&hist[b], memory_order_relaxed) < nd) nd -= atomic_load_explicit(&hist[b--], memory_order_relaxed); \
                need = nd;                                                                                \
                prefix = pf | (uint(b) << uint(shift));                                                   \
            }                                                                                             \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
        }                                                                                                 \
        T_OUT = prefix;                                                                                   \
        QUOTA_OUT = need;                                                                                 \
    }

// The ordered pass: element i is kept when key > T, or key == T among the first `quota` such; EMIT(i, slot) with slot
// its rank in index order among the kept ones.
#define ORDERED_PASS(KEY, N, T, QUOTA, EMIT)                                                             \
    {                                                                                                     \
        uint base_g = 0, base_e = 0;                                                                      \
        for (uint c0 = 0; c0 < (N); c0 += nt) {                                                           \
            const uint i = c0 + tid;                                                                      \
            const uint key = i < (N) ? KEY(i) : 0u;                                                       \
            const uint gt = (i < (N) && key > (T)) ? 1u : 0u, eq = (i < (N) && key == (T)) ? 1u : 0u;     \
            const uint pg = simd_prefix_exclusive_sum(gt), pe = simd_prefix_exclusive_sum(eq);            \
            const uint sg_g = simd_sum(gt), sg_e = simd_sum(eq);                                          \
            if (lane == 0) wg[sg] = sg_g, we[sg] = sg_e;                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
            uint g = base_g, e = base_e;                                                                  \
            for (uint v = 0; v < sg; v++) g += wg[v], e += we[v];                                         \
            g += pg, e += pe;                                                                             \
            if (gt || (eq && e < (QUOTA))) { EMIT(i, g + min(e, (QUOTA))); }                             \
            for (uint v = 0; v < nsg; v++) base_g += wg[v], base_e += we[v];                              \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
        }                                                                                                 \
    }

struct TopkArgs {
    int pos0, ratio;       // row j has n = (pos0 + j + 1) / ratio scores
    uint sstride;          // floats between score rows
    uint k;                // index_topk
    uint pstride;          // ints between pick rows
    int use_mask;          // 1: scores outside the candidate blocks are -inf
    uint block;            // candidate block size
    uint kstride;          // bytes between keep rows
    uint cand_k;           // candidate_topk_blocks
};

// Row j's picks: the indices of its min(k, n) largest scores in ascending order (lowest index first among equal
// scores), as official topk(...).indices.sort(). One threadgroup of 1024 per row.
kernel void k_index_topk(device const float *score [[buffer(0)]], device int *picks [[buffer(1)]],
                         device const uchar *keep [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                         uint j [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix, need;
    threadgroup uint wg[32], we[32];
    const uint n = uint((a.pos0 + int(j) + 1) / a.ratio);
    device const float *s = score + j * a.sstride;
    device int *pk = picks + j * a.pstride;
    device const uchar *kp = keep + j * a.kstride;
    const bool masked = a.use_mask && (n + a.block - 1) / a.block > a.cand_k;
    if (n <= a.k) {
        for (uint i = tid; i < n; i += nt) pk[i] = int(i);
        return;
    }
#define IKEY(i) fkey((masked && !kp[(i) / a.block]) ? -INFINITY : s[(i)])
    uint T, quota;
    RADIX_SELECT(IKEY, n, a.k, T, quota)
#define IEMIT(i, slot) pk[(slot)] = int(i)
    ORDERED_PASS(IKEY, n, T, quota, IEMIT)
#undef IKEY
#undef IEMIT
}

// A block's key: its best score; the block of the newest position pinned at +inf.
inline uint bkey(device const float *s, uint n, uint block, uint last, uint b) {
    if (b == last) return fkey(INFINITY);
    float m = -INFINITY;
    for (uint i = b * block; i < min(n, (b + 1) * block); i++) m = max(m, s[i]);
    return fkey(m);
}

// The candidate source layer: keep[j][b] = 1 for the cand_k blocks of `block` scores with the highest best score, the
// block of the newest position pinned (official select_candidate_blocks); all blocks when there are no more than cand_k.
kernel void k_cand_blocks(device const float *score [[buffer(0)]], device uchar *keep [[buffer(1)]],
                          constant TopkArgs &a [[buffer(2)]], uint j [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix, need;
    threadgroup uint wg[32], we[32];
    const uint n = uint((a.pos0 + int(j) + 1) / a.ratio);
    const uint nb = (n + a.block - 1) / a.block;
    device const float *s = score + j * a.sstride;
    device uchar *kp = keep + j * a.kstride;
    if (nb <= a.cand_k) {
        for (uint b = tid; b < nb; b += nt) kp[b] = 1;
        return;
    }
    for (uint b = tid; b < nb; b += nt) kp[b] = 0;
    threadgroup_barrier(mem_flags::mem_device);
    const uint last = (n - 1) / a.block;
#define BKEY(b) bkey(s, n, a.block, last, (b))
    uint T, quota;
    RADIX_SELECT(BKEY, nb, a.cand_k, T, quota)
#define BEMIT(b, slot) kp[(b)] = 1
    ORDERED_PASS(BKEY, nb, T, quota, BEMIT)
#undef BKEY
#undef BEMIT
}

// ---- sparse attention (official sparse_attn over the window and the picked compressed rows, with the sink) ----------

struct AttnArgs {
    uint heads, d;         // 64, 512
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

// Softmax with the sink and the weighted sum of the rows, as official sparse_attn_kernel does it: the list in blocks of
// 64 (the official list: the 128 window slots oldest first, unfilled ones -1, then the picks), a running max m_b over
// the blocks, probabilities rounded to bf16 against the running max of their block, fp32 sums:
//   out[j][h][i] = bf16(sum_t bf16(exp(s_t - m_b(t))) e^(m_b(t) - m) v_t[i] / (sum_t exp(s_t - m_b(t)) e^(m_b(t) - m)
//                       + exp(sink_h - m))), m the last running max.
// 4 heads x 128 dims per threadgroup of 128 threads; grid (d / 128, heads / 4, n).
kernel void k_attn_out(device const float *sc [[buffer(0)]], device const ushort *win [[buffer(1)]],
                       device const ushort *comp [[buffer(2)]], device const int *picks [[buffer(3)]],
                       device const float *sink [[buffer(4)]], device float *out [[buffer(5)]],
                       constant AttnArgs &a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 pr[640];
    threadgroup uint rowoff[640];
    threadgroup float red[4];
    threadgroup float mb[4][16];  // running max after block b
    const uint j = tg.z, h0 = tg.y * 4, i = tg.x * 128 + tid;
    const int pos = a.pos0 + int(j);
    uint nwin;
    const uint cnt = attn_count(a, pos, nwin);
    const uint off = a.window - nwin;  // list entry t is entry t + off of the official list
    const uint nblk = (off + cnt + 63) / 64;
    device const float *s = sc + ((size_t)j * a.heads + h0) * a.lmax;
    {  // simdgroup hh: the running maxima and the sum of head h0 + hh
        const uint hh = sg;
        device const float *sh = s + hh * a.lmax;
        float m = -1e30f;
        for (uint b = 0; b < nblk; b++) {
            const int t0 = int(b * 64) - int(off);
            float bm = -INFINITY;
            for (int t = t0 + int(lane); t < t0 + 64; t += 32)
                if (t >= 0 && t < int(cnt)) bm = max(bm, sh[t]);
            m = max(m, simd_max(bm));
            if (lane == 0) mb[hh][b] = m;
        }
        float sum = 0.0f;
        for (uint t = lane; t < cnt; t += 32) {
            const float m_b = mb[hh][(t + off) / 64];
            sum += exp(sh[t] - m_b) * exp(m_b - m);
        }
        sum = simd_sum(sum);
        if (lane == 0) red[hh] = sum + exp(sink[h0 + hh] - m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint last = nblk - 1;
    device const int *pk = picks + j * a.pstride;
    for (uint t = tid; t < cnt; t += 128) {
        const uint b = (t + off) / 64;
        float4 p;
        for (uint hh = 0; hh < 4; hh++)
            p[hh] = bf16r(exp(s[hh * a.lmax + t] - mb[hh][b])) * exp(mb[hh][b] - mb[hh][last]);
        pr[t] = p;
        rowoff[t] = t < nwin ? (uint(pos - int(nwin) + 1 + int(t)) % a.ring) * a.d : uint(pk[t - nwin]) * a.d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0.0f;
    uint t = 0;
    for (; t + 8 <= nwin; t += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = bf16_val(win[rowoff[t + u] + i]);
        for (uint u = 0; u < 8; u++) acc += pr[t + u] * v[u];
    }
    for (; t < nwin; t++) acc += pr[t] * bf16_val(win[rowoff[t] + i]);
    for (; t + 8 <= cnt; t += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = bf16_val(comp[rowoff[t + u] + i]);
        for (uint u = 0; u < 8; u++) acc += pr[t + u] * v[u];
    }
    for (; t < cnt; t++) acc += pr[t] * bf16_val(comp[rowoff[t] + i]);
    device float *o = out + ((size_t)j * a.heads + h0) * a.d + i;
    o[0] = bf16r(acc.x / red[0]);
    o[a.d] = bf16r(acc.y / red[1]);
    o[2 * a.d] = bf16r(acc.z / red[2]);
    o[3 * a.d] = bf16r(acc.w / red[3]);
}
