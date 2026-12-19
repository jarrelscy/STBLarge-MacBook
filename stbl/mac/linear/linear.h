// stbl/mac/linear/linear.h: the matrix-vector kernels of decode (1 row) and of the speculative verify (2 to 16 rows) on
// the checkpoint's stored formats (FP8 E4M3 with 32x32 UE8M0 scales, FP4 E2M1 with 1x32 UE8M0 scales, BF16, F32), and
// the routed / shared expert kernels (gate + up + SwiGLU + FP8 act quant fused; down). See docs/mac/linear.md.
//
// Every function encodes into the compute encoder it is handed; nothing commits or waits. Activations are FP32. A
// "row" of an activation buffer is one token (position); "columns" in the kernels' sense are those rows.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace stbl::mac::linear {

enum class Fmt : int { FP8 = 0, FP4 = 1, BF16 = 2, F32 = 3 };

constexpr int kMaxCols = 16;  // input rows per job (verify of up to 16 positions)

// One matrix applied to ncol input rows (the job table of lin_gemv / lin_gate_up; layout shared with linear.metal).
// Column c reads x[xrow[c] * x_stride + xoff ..] and writes y[yrow[c] * y_stride + yoff + r] (gate/up: mid[yrow[c] *
// mid_stride + r]); weight[c] is its routing weight (gate/up only; 1 for the shared expert). woff / soff: byte offsets
// of the matrix's codes / scales in the bound weight / scale buffers (an expert: its cache slot's offset, both).
// A job with ncol 0 is skipped, so a table can be sized for the most experts and filled on the GPU.
struct Job {
    uint64_t woff = 0, soff = 0;
    uint32_t ncol = 0, yoff = 0, xoff = 0, rows = 0;  // rows: 0 = the call's
    uint32_t xrow[kMaxCols] = {};
    uint32_t yrow[kMaxCols] = {};
    float weight[kMaxCols] = {};
};
static_assert(sizeof(Job) == 224, "Job layout is shared with linear.metal");

// Where the three matrices of a routed expert sit in its cache slot (byte offsets from the slot's start; codes 16-byte
// aligned). Default: the checkpoint's own order, so that a slot is the expert's two preads (docs/mac/core.md): the codes
// of w1, w2, w3 (17,694,720 B), then the scales of w1, w2, w3 (1,105,920 B); 18,800,640 B. cuda(): the CUDA engine's
// slot (experts.cu expert_srcs): w1 codes, w1 scales, w3 codes, w3 scales, w2 codes, w2 scales.
struct ExpertLayout {
    uint64_t w1 = 0, w2 = 5898240, w3 = 11796480, s1 = 17694720, s2 = 18063360, s3 = 18432000;
    uint64_t slot = 18800640;
    int dim = 5120, inter = 2304;
    static ExpertLayout cuda() {
        ExpertLayout l;
        l.w1 = 0, l.s1 = 5898240, l.w3 = 6266880, l.s3 = 12165120, l.w2 = 12533760, l.s2 = 18432000;
        return l;
    }
};

// A kernel configuration. Row-dot kernel (mma 0): G lane groups per simdgroup (each 32 / G lanes over the blocks of a
// row), RS rows per group, NSG simdgroups per threadgroup. Simdgroup-matrix kernel (mma 1, 2+ columns): RS row tiles of 8
// per threadgroup, NSG simdgroups splitting k. 0 (mma -1) = the built-in choice for the shape.
struct Cfg {
    int g = 0, rs = 0, nsg = 0, mma = -1;
};

#ifdef __OBJC__
struct Buf {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0;
};

// A weight matrix as stored: codes w ([rows][k] FP8 / BF16 / F32, [rows][k / 2] FP4) and scales s (FP8:
// [ceil(rows / 32)][k / 32]; FP4: [rows][k / 32]; none for BF16 / F32). k % 32 == 0; w, s 16-byte aligned (FP8 / FP4
// scales: any alignment).
struct Matrix {
    Fmt fmt = Fmt::FP8;
    Buf w, s;
    int rows = 0, k = 0;
};

class Linear {
public:
    // Compiles nothing yet: kernels are built on first use (or by prepare()); the source is linear.metal, embedded.
    bool init(id<MTLDevice> dev, std::string *err = nullptr);

    // y[c][yoff + r] = sum_k W[r][k] x[c][k] for c < ncol (1..16), r < rows; x row c at x + c * x_stride floats, y row
    // c at y + c * y_stride floats. round_bf16: outputs rounded to BF16 (the official GEMMs' output dtype).
    void gemv(id<MTLComputeCommandEncoder> enc, const Matrix &m, Buf x, int x_stride, Buf y, int y_stride, int ncol,
              bool round_bf16, Cfg cfg = {});

    // A block-diagonal matrix (wo_a): groups of rows_per_group rows each read their own input slice: rows
    // g * rows_per_group .. of output row c read x[c * x_stride + g * group_x_stride ..] (k values each).
    void gemv_grouped(id<MTLComputeCommandEncoder> enc, const Matrix &m, int rows_per_group, int group_x_stride, Buf x,
                      int x_stride, Buf y, int y_stride, int ncol, bool round_bf16, Cfg cfg = {});

    // The general form: njobs jobs (in a buffer, e.g. filled on the GPU) of one shape, codes at wbuf + w_base + job.woff,
    // scales at sbuf + s_base + job.soff. max_ncol bounds every job's ncol (it picks the kernel). x_by_yrow: column c
    // reads x row yrow[c] instead of xrow[c].
    void gemv_jobs(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                   uint64_t s_base, Buf jobs, int njobs, int max_ncol, Buf x, int x_stride, Buf y, int y_stride,
                   bool round_bf16, Cfg cfg = {}, bool x_by_yrow = false);

    // Several matrices of one format and k that read the same input rows (wq_a + wkv; compressor wkv + wgate; shared w1
    // + w3 ...), in one dispatch: y[i] = m[i] x as gemv would give each (at most 18 matrices).
    void gemv_multi(id<MTLComputeCommandEncoder> enc, const Matrix *m, const Buf *y, const int *y_stride, int nm, Buf x,
                    int x_stride, int ncol, bool round_bf16, Cfg cfg = {});

    // Routed experts, gate + up + SwiGLU + weight + FP8 quant: for each job (an expert slot at slots + job.woff) and
    // column c: mid[yrow[c]][0 .. inter) = act_quant_fp8(bf16(silu(min(bf16(w1 x), limit)) *
    // clamp(bf16(w3 x), -limit, limit) * weight[c])), x row xrow[c] of x (stride dim). debug_gu (optional): the
    // unrounded w1 x, w3 x sums at [yrow][2][inter].
    void expert_gate_up(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                        int max_ncol, Buf x, Buf mid, float limit, Buf debug_gu = {}, Cfg cfg = {});
    // Routed experts, down: y[yrow[c]][0 .. dim) = bf16(w2 mid[yrow[c]]) (mid stride inter, y stride dim).
    void expert_down(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                     int max_ncol, Buf mid, Buf y, Cfg cfg = {});

    // The shared expert (FP8 w1 / w3 [inter][dim], w2 [dim][inter]) on ncol input rows: mid as expert_gate_up with
    // weight 1 (then gemv(w2, mid, round_bf16 = true) gives its output).
    void shared_gate_up(id<MTLComputeCommandEncoder> enc, const Matrix &w1, const Matrix &w3, Buf x, int x_stride,
                        Buf mid, int mid_stride, int ncol, float limit, Buf debug_gu = {}, Cfg cfg = {});

    // act_quant(x, 32, ue8m0) quantize-dequantize as the official kernel (in place when src == dst): per 32 values
    // s = 2^ceil(log2(max(amax, 1e-4) / 448)), v -> bf16(e4m3(v / s) * s). n % 32 == 0.
    void act_quant_fp8(id<MTLComputeCommandEncoder> enc, Buf src, Buf dst, int n);

    // Peak read bandwidth probe (bytes % 64 == 0); variant 0: 16 B per thread and step, 1: 64 B, 2: 128 B.
    void bw_read(id<MTLComputeCommandEncoder> enc, Buf src, uint64_t bytes, Buf sink, int threads, int variant = 0);

    // Builds the kernels the model's shapes use (so that decode never compiles); returns false on a compile error.
    bool prepare(std::string *err = nullptr);

    // The configuration gemv picks for a shape.
    static Cfg pick(Fmt fmt, int rows, int k, int ncol, int njobs = 1);
    static Cfg pick_gate_up(Fmt fmt, int ncol);
    static int cols_instance(int ncol);
    static bool mma_ok(Fmt fmt, int k);  // whether the simdgroup-matrix kernel takes the shape  // the kernel's compiled column count for ncol (1, 2, 3, 4, 6, 8, 12, 16)

    // A pipeline by kernel kind ("gemv" / "gate_up": G, RS, NC; "mma": RS, NC = column tiles), format (compiled on
    // first use; nil on error).
    id<MTLComputePipelineState> pipeline(const char *kind, Fmt fmt, int g, int rs, int nc, std::string *err = nullptr);

private:
    void encode_gemv(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                     uint64_t s_base, Buf jobs, const void *inline_jobs, int njobs, int max_ncol, Buf x, int x_stride,
                     Buf y, int y_stride, bool round_bf16, bool x_by_yrow, Cfg cfg);
    id<MTLDevice> dev_ = nil;
    id<MTLComputePipelineState> act_quant_ = nil, bw_ = nil, bw4_ = nil, bw8_ = nil;
    struct Impl;
    Impl *impl_ = nullptr;
};
#endif

}  // namespace stbl::mac::linear
