// stbl/mac/linear/linear.mm: pipelines and encoders of the linear kernels (linear.h, linear.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear.h"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace stbl::mac::linear {

namespace {

const char *kSource =
#include "linear_src.inc"
    ;

const char *fmt_name(Fmt f) {
    switch (f) {
        case Fmt::FP8: return "fp8";
        case Fmt::FP4: return "fp4";
        case Fmt::BF16: return "bf16";
        case Fmt::F32: return "f32";
    }
    return "?";
}
const char *fmt_enum(Fmt f) {
    switch (f) {
        case Fmt::FP8: return "F_FP8";
        case Fmt::FP4: return "F_FP4";
        case Fmt::BF16: return "F_BF16";
        case Fmt::F32: return "F_F32";
    }
    return "?";
}

// the argument blocks of linear.metal
struct GemvArgs {
    uint64_t w_base, s_base;
    uint32_t rows, k, nblk, x_stride, y_stride, round_out, srow_stride, x_by_yrow;
};
struct GateUpArgs {
    uint64_t w1, s1, w3, s3;
    uint32_t inter, k, nblk, x_stride, mid_stride, srow_stride;
    float limit;
    uint32_t debug;
};

void fail(std::string *err, const std::string &m) {
    if (err) *err = m;
}

}  // namespace

struct Linear::Impl {
    std::mutex mu;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
};

bool Linear::init(id<MTLDevice> dev, std::string *err) {
    dev_ = dev;
    if (!impl_) impl_ = new Impl;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    o.languageVersion = MTLLanguageVersion3_2;
    NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:o error:&e];
    if (!lib) return fail(err, e ? e.localizedDescription.UTF8String : "linear.metal: compile failed"), false;
    auto make = [&](const char *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> f = [lib newFunctionWithName:@(name)];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) fail(err, std::string("linear: no pipeline ") + name);
        return p;
    };
    act_quant_ = make("lin_act_quant_fp8");
    bw_ = make("lin_bw_read");
    if (!act_quant_ || !bw_) return false;
    return true;
}

int Linear::cols_instance(int ncol) {
    static const int k[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (int c : k)
        if (ncol <= c) return c;
    throw std::invalid_argument("linear: more than 16 columns");
}

id<MTLComputePipelineState> Linear::pipeline(const char *kind, Fmt fmt, int g, int rs, int nc, std::string *err) {
    char name[96];
    snprintf(name, sizeof name, "lin_%s_%s_g%d_r%d_c%d", kind, fmt_name(fmt), g, rs, nc);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->pipes.find(name);
    if (it != impl_->pipes.end()) return it->second;
    char inst[160];
    snprintf(inst, sizeof inst, "\n%s(%s, %s, %d, %d, %d)\n", strcmp(kind, "gemv") == 0 ? "LIN_GEMV" : "LIN_GU",
             fmt_enum(fmt), fmt_name(fmt), g, rs, nc);
    std::string src = std::string(kSource) + inst;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    o.languageVersion = MTLLanguageVersion3_2;
    NSError *e = nil;
    id<MTLLibrary> lib = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    id<MTLFunction> f = lib ? [lib newFunctionWithName:@(name)] : nil;
    id<MTLComputePipelineState> p = f ? [dev_ newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) {
        fail(err, std::string(name) + ": " + (e ? e.localizedDescription.UTF8String : "no function"));
        return nil;
    }
    impl_->pipes[name] = p;
    return p;
}

// Built-in choices (bench_linear tunes them; docs/mac/linear.md has the table). L = 32 / G lanes per row.
Cfg Linear::pick(Fmt fmt, int rows, int k, int ncol) {
    const int nblk = k / 32;
    Cfg c;
    int lanes = nblk >= 128 ? 32 : nblk >= 64 ? 8 : nblk >= 32 ? 8 : 4;
    if (fmt == Fmt::FP4 && nblk == 72) lanes = 8;  // routed down: 9 blocks per lane
    c.g = 32 / lanes;
    const int nc = cols_instance(ncol);
    int rs = nc == 1 ? 4 : nc <= 4 ? 2 : 1;
    if (fmt == Fmt::F32 || fmt == Fmt::BF16) rs = nc == 1 ? 2 : 1;
    c.rs = rs;
    c.nsg = 4;
    // small matrices: fewer rows per threadgroup so that the grid fills the GPU
    while (c.nsg > 1 && (rows + c.nsg * c.g * c.rs - 1) / (c.nsg * c.g * c.rs) < 160) c.nsg /= 2;
    return c;
}

Cfg Linear::pick_gate_up(Fmt fmt, int ncol) {
    (void)fmt;
    const int nc = cols_instance(ncol);
    Cfg c;
    c.g = 2;  // 16 lanes per row: 10 blocks each at k 5120
    c.rs = nc == 1 ? 4 : nc <= 4 ? 2 : 1;
    c.nsg = 64 / (c.g * c.rs);
    return c;
}

void Linear::gemv_jobs(id<MTLComputeCommandEncoder> enc, Fmt fmt, int rows, int k, Buf wbuf, uint64_t w_base, Buf sbuf,
                       uint64_t s_base, Buf jobs, int njobs, int max_ncol, Buf x, int x_stride, Buf y, int y_stride,
                       bool round_bf16, Cfg cfg, bool x_by_yrow) {
    if (k % 32 || rows <= 0 || njobs <= 0 || max_ncol < 1 || max_ncol > kMaxCols)
        throw std::invalid_argument("linear::gemv: bad shape");
    const int nc = cols_instance(max_ncol);
    Cfg d = pick(fmt, rows, k, max_ncol);
    if (!cfg.g) cfg.g = d.g;
    if (!cfg.rs) cfg.rs = d.rs;
    if (!cfg.nsg) cfg.nsg = d.nsg;
    std::string err;
    id<MTLComputePipelineState> p = pipeline("gemv", fmt, cfg.g, cfg.rs, nc, &err);
    if (!p) throw std::runtime_error(err);
    GemvArgs a = {};
    a.w_base = w_base, a.s_base = s_base;
    a.rows = rows, a.k = k, a.nblk = k / 32, a.x_stride = x_stride, a.y_stride = y_stride;
    a.round_out = round_bf16, a.srow_stride = k / 32, a.x_by_yrow = x_by_yrow;
    [enc setComputePipelineState:p];
    [enc setBuffer:wbuf.buf offset:wbuf.off atIndex:0];
    [enc setBuffer:(sbuf.buf ? sbuf.buf : wbuf.buf) offset:(sbuf.buf ? sbuf.off : wbuf.off) atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:y.buf offset:y.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc setBuffer:jobs.buf offset:jobs.off atIndex:5];
    const int per_tg = cfg.nsg * cfg.g * cfg.rs;
    [enc dispatchThreadgroups:MTLSizeMake((rows + per_tg - 1) / per_tg, njobs, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}

namespace {
// a job table passed inline (setBytes, at most 4 KB: 18 jobs)
void set_inline_jobs(id<MTLComputeCommandEncoder> enc, const std::vector<Job> &jobs, int index) {
    [enc setBytes:jobs.data() length:jobs.size() * sizeof(Job) atIndex:index];
}
}  // namespace

void Linear::gemv(id<MTLComputeCommandEncoder> enc, const Matrix &m, Buf x, int x_stride, Buf y, int y_stride, int ncol,
                  bool round_bf16, Cfg cfg) {
    gemv_grouped(enc, m, m.rows, 0, x, x_stride, y, y_stride, ncol, round_bf16, cfg);
}

void Linear::gemv_grouped(id<MTLComputeCommandEncoder> enc, const Matrix &m, int rows_per_group, int group_x_stride,
                          Buf x, int x_stride, Buf y, int y_stride, int ncol, bool round_bf16, Cfg cfg) {
    if (rows_per_group <= 0 || m.rows % rows_per_group || ncol < 1 || ncol > kMaxCols)
        throw std::invalid_argument("linear::gemv_grouped: bad shape");
    if (m.fmt == Fmt::FP8 && rows_per_group != m.rows && rows_per_group % 32) throw std::invalid_argument("linear: FP8 groups of 32-row blocks");
    const int groups = m.rows / rows_per_group;
    if (groups > 18) throw std::invalid_argument("linear::gemv_grouped: at most 18 groups");
    const uint64_t esz = m.fmt == Fmt::FP8 ? 1 : m.fmt == Fmt::BF16 ? 2 : m.fmt == Fmt::F32 ? 4 : 0;
    const uint64_t row_bytes = m.fmt == Fmt::FP4 ? (uint64_t)m.k / 2 : (uint64_t)m.k * esz;
    std::vector<Job> jobs(groups);
    for (int g = 0; g < groups; g++) {
        Job &j = jobs[g];
        j.woff = (uint64_t)g * rows_per_group * row_bytes;
        j.soff = m.fmt == Fmt::FP8   ? (uint64_t)g * (rows_per_group / 32) * (m.k / 32)
                 : m.fmt == Fmt::FP4 ? (uint64_t)g * rows_per_group * (m.k / 32)
                                     : 0;
        j.ncol = ncol, j.yoff = g * rows_per_group, j.xoff = g * group_x_stride;
        for (int c = 0; c < ncol; c++) j.xrow[c] = c, j.yrow[c] = c, j.weight[c] = 1.f;
    }
    // gemv_jobs with the table inline
    const int nc = cols_instance(ncol);
    Cfg d = pick(m.fmt, rows_per_group, m.k, ncol);
    if (!cfg.g) cfg.g = d.g;
    if (!cfg.rs) cfg.rs = d.rs;
    if (!cfg.nsg) cfg.nsg = d.nsg;
    std::string err;
    id<MTLComputePipelineState> p = pipeline("gemv", m.fmt, cfg.g, cfg.rs, nc, &err);
    if (!p) throw std::runtime_error(err);
    GemvArgs a = {};
    a.rows = rows_per_group, a.k = m.k, a.nblk = m.k / 32, a.x_stride = x_stride, a.y_stride = y_stride;
    a.round_out = round_bf16, a.srow_stride = m.k / 32;
    [enc setComputePipelineState:p];
    [enc setBuffer:m.w.buf offset:m.w.off atIndex:0];
    [enc setBuffer:(m.s.buf ? m.s.buf : m.w.buf) offset:(m.s.buf ? m.s.off : m.w.off) atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:y.buf offset:y.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    set_inline_jobs(enc, jobs, 5);
    const int per_tg = cfg.nsg * cfg.g * cfg.rs;
    [enc dispatchThreadgroups:MTLSizeMake((rows_per_group + per_tg - 1) / per_tg, groups, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}

namespace {
void encode_gate_up(Linear &L, id<MTLComputeCommandEncoder> enc, Fmt fmt, Buf w1b, Buf s1b, Buf w3b, Buf s3b,
                    const GateUpArgs &a, Buf jobs, const std::vector<Job> *inline_jobs, int njobs, int max_ncol, Buf x,
                    Buf mid, Buf gu, Cfg cfg) {
    const int nc = Linear::cols_instance(max_ncol);
    Cfg d = Linear::pick_gate_up(fmt, max_ncol);
    if (!cfg.g) cfg.g = d.g;
    if (!cfg.rs) cfg.rs = d.rs;
    cfg.nsg = 64 / (cfg.g * cfg.rs);
    if (cfg.nsg * cfg.g * cfg.rs != 64 || cfg.nsg > 32) throw std::invalid_argument("linear: gate_up config");
    std::string err;
    id<MTLComputePipelineState> p = L.pipeline("gate_up", fmt, cfg.g, cfg.rs, nc, &err);
    if (!p) throw std::runtime_error(err);
    [enc setComputePipelineState:p];
    [enc setBuffer:w1b.buf offset:w1b.off atIndex:0];
    [enc setBuffer:s1b.buf offset:s1b.off atIndex:1];
    [enc setBuffer:x.buf offset:x.off atIndex:2];
    [enc setBuffer:mid.buf offset:mid.off atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    if (inline_jobs) set_inline_jobs(enc, *inline_jobs, 5);
    else [enc setBuffer:jobs.buf offset:jobs.off atIndex:5];
    [enc setBuffer:(gu.buf ? gu.buf : mid.buf) offset:(gu.buf ? gu.off : mid.off) atIndex:6];
    [enc setBuffer:w3b.buf offset:w3b.off atIndex:7];
    [enc setBuffer:s3b.buf offset:s3b.off atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(a.inter / 32, njobs, 1) threadsPerThreadgroup:MTLSizeMake(32 * cfg.nsg, 1, 1)];
}
}  // namespace

void Linear::expert_gate_up(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                            int max_ncol, Buf x, Buf mid, float limit, Buf debug_gu, Cfg cfg) {
    if (lay.inter % 32 || lay.dim % 32 || max_ncol < 1 || max_ncol > kMaxCols)
        throw std::invalid_argument("linear::expert_gate_up: bad shape");
    GateUpArgs a = {};
    a.w1 = lay.w1, a.s1 = lay.s1, a.w3 = lay.w3, a.s3 = lay.s3;
    a.inter = lay.inter, a.k = lay.dim, a.nblk = lay.dim / 32, a.x_stride = lay.dim, a.mid_stride = lay.inter;
    a.srow_stride = lay.dim / 32, a.limit = limit, a.debug = debug_gu.buf != nil;
    encode_gate_up(*this, enc, Fmt::FP4, slots, slots, slots, slots, a, jobs, nullptr, njobs, max_ncol, x, mid,
                   debug_gu, cfg);
}

void Linear::expert_down(id<MTLComputeCommandEncoder> enc, const ExpertLayout &lay, Buf slots, Buf jobs, int njobs,
                         int max_ncol, Buf mid, Buf y, Cfg cfg) {
    gemv_jobs(enc, Fmt::FP4, lay.dim, lay.inter, slots, lay.w2, slots, lay.s2, jobs, njobs, max_ncol, mid, lay.inter, y,
              lay.dim, true, cfg, true);
}

void Linear::shared_gate_up(id<MTLComputeCommandEncoder> enc, const Matrix &w1, const Matrix &w3, Buf x, int x_stride,
                            Buf mid, int mid_stride, int ncol, float limit, Buf debug_gu, Cfg cfg) {
    if (w1.fmt != Fmt::FP8 || w3.fmt != Fmt::FP8 || w1.rows != w3.rows || w1.k != w3.k || w1.rows % 32 ||
        ncol < 1 || ncol > kMaxCols)
        throw std::invalid_argument("linear::shared_gate_up: bad shape");
    GateUpArgs a = {};
    a.inter = w1.rows, a.k = w1.k, a.nblk = w1.k / 32, a.x_stride = x_stride, a.mid_stride = mid_stride;
    a.srow_stride = w1.k / 32, a.limit = limit, a.debug = debug_gu.buf != nil;
    std::vector<Job> jobs(1);
    jobs[0].ncol = ncol;
    for (int c = 0; c < ncol; c++) jobs[0].xrow[c] = c, jobs[0].yrow[c] = c, jobs[0].weight[c] = 1.f;
    encode_gate_up(*this, enc, Fmt::FP8, w1.w, w1.s, w3.w, w3.s, a, {}, &jobs, 1, ncol, x, mid, debug_gu, cfg);
}

void Linear::act_quant_fp8(id<MTLComputeCommandEncoder> enc, Buf src, Buf dst, int n) {
    if (n % 32) throw std::invalid_argument("linear::act_quant_fp8: n % 32");
    const uint32_t un = n;
    [enc setComputePipelineState:act_quant_];
    [enc setBuffer:src.buf offset:src.off atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&un length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Linear::bw_read(id<MTLComputeCommandEncoder> enc, Buf src, uint64_t bytes, Buf sink, int threads) {
    const uint64_t n4 = bytes / 16;
    [enc setComputePipelineState:bw_];
    [enc setBuffer:src.buf offset:src.off atIndex:0];
    [enc setBuffer:sink.buf offset:sink.off atIndex:1];
    [enc setBytes:&n4 length:8 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Linear::prepare(std::string *err) {
    // the model's shapes (docs/mac/linear.md): dense FP8 at k 5120 / 1280 / 4096 / 8192 / 2304, BF16 / F32 at 5120,
    // routed FP4 down at k 2304, gate/up FP4 and FP8, for every column count
    const int ks[][3] = {{(int)Fmt::FP8, 1280, 5120},  {(int)Fmt::FP8, 32768, 1280}, {(int)Fmt::FP8, 512, 5120},
                         {(int)Fmt::FP8, 1024, 4096},  {(int)Fmt::FP8, 5120, 8192},  {(int)Fmt::FP8, 5120, 2304},
                         {(int)Fmt::FP8, 2304, 5120},  {(int)Fmt::BF16, 129280, 5120}, {(int)Fmt::BF16, 384, 5120},
                         {(int)Fmt::FP4, 5120, 2304}};
    for (int nc : {1, 2, 3, 4, 6, 8, 12, 16}) {
        for (auto &s : ks) {
            const Cfg c = pick((Fmt)s[0], s[1], s[2], nc);
            if (!pipeline("gemv", (Fmt)s[0], c.g, c.rs, nc, err)) return false;
        }
        for (Fmt f : {Fmt::FP4, Fmt::FP8}) {
            const Cfg c = pick_gate_up(f, nc);
            if (!pipeline("gate_up", f, c.g, c.rs, nc, err)) return false;
        }
    }
    return true;
}

}  // namespace stbl::mac::linear
