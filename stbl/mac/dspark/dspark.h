// The DSpark drafter of DeepSeek-V4.1-Flash on Metal (stbl/mac/dspark): its 3 blocks (mHC, DSpark attention over a 128-slot
// window of the target's features, its own MoE of 128 FP4 experts top 3 plus a shared expert), the Markov head, the
// confidence head, the draft output head (the CUDA engine's FP8 copy of the target's output head), and the draft round
// (core/spec.cu draft(): stbl_draft and stbl_draft_auto). The protocol around it (verify chain, accept, rollback, rule):
// protocol.h. Notes: docs/mac/dspark.md.
//
// The engine's calls, in a decode loop:
//   forward of rows pos0 .. pos0 + n - 1 (n <= 8; a prefill: any n, the last 128 rows captured):
//       encode_capture(enc, t, h, off, row, n) at the attention input of each target layer t (37, 38, 39: t = 0, 1, 2),
//       forward_done(pos0, n) once the forward is encoded (before the next draft is asked for).
//   draft_auto(token, ids, conf, rule) -> nv; verify [token, ids[0..nv)]; accept (protocol.h); rollback(pos0 + keep).
// The drafter's state is the window ring of each block (positions < pos, written lazily at the next draft from the kept
// rows' features: positions a rollback drops never enter it), so rollback is only a position.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "protocol.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace dspark {

// The drafter's shape (config.json text_config: hidden_size .. dspark_*; the attention's from the main model's).
struct Config {
    int dim = 5120, hc = 4, vocab = 129280, heads = 64, head_dim = 512, rope = 64, q_rank = 1280, o_rank = 1024, o_groups = 8;
    int window = 128, inter = 2304, experts = 128, topk = 3, blocks = 3, block = 5, noise = 128799, rank = 256;
    std::vector<int> targets{37, 38, 39};
    float eps = 1e-20f, hc_eps = 1e-6f, swiglu_limit = 10.f, route_scale = 1.5f;
    int sinkhorn = 20;
    double rope_theta = 10000;  // the draft blocks' compress ratio is 0: plain RoPE, no YaRN
    static Config from_json(const std::string &config_json);  // throws on a missing key
    int T() const { return (int)targets.size(); }
};

// Times of the last draft call (microseconds; wall clock on the host around the GPU waits).
struct DraftTiming {
    double flush_us = 0, blocks_us = 0, head_us = 0, steps_us = 0, total_us = 0;
    int steps = 0, flushed = 0;
};

class Drafter {
   public:
    ~Drafter();
    // The checkpoint's mtp.* (with embed.weight and head.weight) from the complete shards of dir; ctx: the longest sequence.
    // Throws when a tensor is missing.
    static std::unique_ptr<Drafter> open(const std::string &dir, int ctx);
    // Random weights at the real shapes (seeded), the same formats: for tests while the shards download.
    static std::unique_ptr<Drafter> synthetic(uint64_t seed, int ctx, const Config &c = Config());
#ifdef __OBJC__
    // Share the engine's device and queue (default: the system default device and a queue of the drafter's own).
    static std::unique_ptr<Drafter> open(const std::string &dir, int ctx, id<MTLDevice> dev, id<MTLCommandQueue> q);
    // The target side: the BF16 mean of the hc copies of the stream h (rows [n][hc][dim] at byte offset off) for target layer
    // t (0 .. T - 1), into feature row `row` of the forward (0 .. 127). Encoded on the engine's encoder.
    void encode_capture(id<MTLComputeCommandEncoder> enc, int t, id<MTLBuffer> h, size_t off, int row, int n);
    id<MTLDevice> device() const;
#endif
    const Config &config() const;
    DraftCalib &calib();
    RuleState &rule_state();
    RuleSwitches &switches();

    // Host features (tests, or an engine that has them on the host): rows [n][T][dim] for the forward at pos0.
    void set_features(int pos0, int n, const float *mh);
    // The target forward of n rows from pos0 is encoded (its features captured); its kept rows enter the windows at the next
    // draft. A prefill longer than 128 captures its last 128 rows (row j = position pos0 + n - 128 + j) and says so here.
    void forward_done(int pos0, int n);
    // Writes the windows of the kept positions not yet in them (waits). The engine calls it before a forward that follows
    // another forward with no draft between (prefill chunks, plain steps); a draft does it itself.
    void flush();
    // The target kept positions < pos (a verify's rollback: pos = pos0 + keep).
    void rollback(int pos);
    // After a state load or reset: the windows stand for positions < pos (nothing to write).
    void sync(int pos);
    int pos() const;

    // stbl_draft: the block's n drafts (0: the drafter's block) after `token` (the greedy token following the last position).
    // ids[k]: the guess k + 1 positions after token; conf[k]: its confidence logit. Returns n.
    int draft(int token, int *ids, float *conf, int n = 0);
    // stbl_draft_auto: the rule round (protocol.h run_rule) inside: returns nv (0 .. n), the drafts worth verifying.
    int draft_auto(int token, int *ids, float *conf, const DraftRule &rule, int n = 0);
    // The rule's round bookkeeping at the verify's rollback (stbl_rollback's round end). Call with the keep of the verify.
    void round_end(int keep);
    // stbl_reset: the rule's prices back to the priors, position 0.
    void reset();
    const DraftTiming &timing() const;

    // For tests: the last draft's per-position outputs: features (the blocks' output before the norm, [n][dim]), the head
    // input ([n][dim]), logits ([n][vocab], with the head run), and the Markov context of draft k ([rank]).
    std::vector<float> last_features() const;
    std::vector<float> last_head_input() const;
    std::vector<float> last_logits(int rows) const;
    std::vector<float> last_top2() const;  // [n][2]
    // The bias the Markov head gives after token (vocab floats) and its embedding (rank floats).
    std::vector<float> markov_bias(int token);
    std::vector<float> markov_embed(int token) const;
    // an internal buffer's floats after the last call (tests): qa qr kvs q o low sub h scores ids wts mid eo shout xq
    std::vector<float> debug(const std::string &buf, size_t count) const;
    // the window ring of block b (window x head_dim)
    std::vector<float> window(int b) const;

    // Weight access for the reference (tests): a tensor's bytes and its format as stored on the device.
    struct Tensor {
        const void *data = nullptr, *scale = nullptr;
        int rows = 0, cols = 0;
        int type = 0;  // 0 F32, 1 BF16, 2 FP8 E4M3 (+ 32x32 UE8M0 scale), 3 FP4 experts (slot layout)
    };
    Tensor tensor(const std::string &name) const;  // names as the checkpoint's under mtp.<b>. / embed / head8
    size_t resident_bytes() const;
    uint64_t expert_slot_bytes() const;
    const float *confidence_weights() const;  // [dim + rank]

    struct Impl;

   private:
    Drafter();
    std::unique_ptr<Impl> p_;
};

}  // namespace dspark
