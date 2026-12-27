// Prompt lookup drafting (STBL_PLD): drafts copied from the sequence's own committed tokens, verified like DSpark's.
//
// After ds41-fast's include/ds41_prompt_lookup.hpp and ds41_c1_adaptive_depth.hpp (MIT): a hash index of the 4-token
// sequences of the committed history; at a round's start the history's tail (with the round's token) is looked up, the
// longest earlier occurrence (newest first, at most 16 looked at, extended back up to 64 tokens) whose match is at least
// min_match tokens gives its continuation as the drafts, and the DSpark draft of that round is skipped. Whether to take
// it, and how many of its tokens, is priced with the caller's verify cost (a + s x positions) against the DSpark rounds'
// measured rate. The verify forward and the accept rule are the same as for any draft, so the tokens are those of
// decoding one at a time whatever is drafted: only the number of positions a forward checks changes.
//
// Plain C++ (no Metal): api.mm calls it, tests/mac/engine/test_pld.cpp drives it.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

namespace stbl::mac::pld {

struct Proposal {
    static constexpr int kMax = 7;  // a forward's widest (8 rows) less the round's token
    int tokens[kMax] = {};
    int count = 0;      // continuation tokens available (<= kMax)
    int match_len = 0;  // tokens of the tail matched (0: no occurrence)
};

// The committed history (position p's token, -1 where not known: positions of a loaded state, image positions) and the
// 4-gram index over its first idx_end positions. The index is built lazily at a lookup, over positions below the
// sequence's position then: a rollback only drops positions of the last forward, which start at or after it, so an
// indexed position is never dropped except by reset / a load / a truncation below it (then the index is rebuilt).
class History {
public:
    static constexpr int kGram = 4, kWalk = 16, kBack = 64;
    static constexpr uint32_t kHash = 1u << 16, kNone = 0xffffffffu;

    History() { clear(); }

    void clear() {
        hist_.clear();
        unindex();
    }
    // a loaded state of pos positions: their tokens are not known
    void unknown(int pos) {
        hist_.assign((size_t)std::max(pos, 0), -1);
        unindex();
    }
    // the tokens of positions pos0 .. pos0 + n - 1 (after a forward): what was at or past pos0 is replaced
    void feed(int pos0, const int *tokens, int n) {
        truncate(pos0);
        if ((int)hist_.size() < pos0) hist_.resize((size_t)pos0, -1);
        hist_.insert(hist_.end(), tokens, tokens + n);
    }
    void mark_unknown(int pos) {
        if (pos >= 0 && pos < (int)hist_.size()) {
            if (pos < idx_end_) unindex();
            hist_[(size_t)pos] = -1;
        }
    }
    void truncate(int pos) {
        if (pos < 0) pos = 0;
        if (pos < (int)hist_.size()) hist_.resize((size_t)pos);
        if (idx_end_ > pos) unindex();
    }
    int size() const { return (int)hist_.size(); }
    int at(int p) const { return hist_[(size_t)p]; }

    // The continuation after the longest earlier occurrence of the tail (history + token); at most cap tokens, from the
    // history and the token itself (a self-overlapping copy runs into the token as ds41-fast's does), never past it.
    Proposal propose(int token, int cap) {
        Proposal out;
        const int end = (int)hist_.size() + 1;  // with the token at end - 1
        cap = std::min(cap, Proposal::kMax);
        if (cap <= 0 || end <= kGram + 1) return out;
        index_to((int)hist_.size());
        auto tok = [&](int i) { return i < (int)hist_.size() ? hist_[(size_t)i] : token; };
        const int te = end - 1;
        const int t0 = token, t1 = tok(te - 1), t2 = tok(te - 2), t3 = tok(te - 3);
        if (t1 < 0 || t2 < 0 || t3 < 0) return out;
        uint32_t cand = head_[hash4(t3, t2, t1, t0)];
        int best = -1, best_len = 0, walked = 0;
        while (cand != kNone && walked < kWalk) {
            const int c = (int)cand;  // the occurrence's last position (< idx_end <= te)
            const uint32_t next = prev_[(size_t)c];
            walked++;
            if (hist_[(size_t)c] == t0 && hist_[(size_t)c - 1] == t1 && hist_[(size_t)c - 2] == t2 && hist_[(size_t)c - 3] == t3) {
                int m = kGram;
                while (m < kBack && c - m >= 0 && hist_[(size_t)(c - m)] >= 0 && hist_[(size_t)(c - m)] == tok(te - m)) m++;
                if (m > best_len) {  // newest first: strictly longer wins, ties keep the latest
                    best_len = m, best = c;
                    if (best_len >= kBack) break;
                }
            }
            cand = next;
        }
        if (best < 0) return out;
        out.match_len = best_len;
        for (int j = 0; j < cap && best + 1 + j < end; j++) {
            const int v = tok(best + 1 + j);
            if (v < 0) break;
            out.tokens[out.count++] = v;
        }
        return out;
    }

private:
    std::vector<int> hist_;
    std::vector<uint32_t> head_, prev_;
    int idx_end_ = 0;

    static uint32_t hash4(int a, int b, int c, int d) {
        const uint64_t x = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b, y = ((uint64_t)(uint32_t)c << 32) | (uint32_t)d;
        uint64_t h = x ^ (y * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 30, h *= 0xBF58476D1CE4E5B9ULL, h ^= h >> 27, h *= 0x94D049BB133111EBULL, h ^= h >> 31;
        return (uint32_t)h & (kHash - 1);
    }
    void unindex() {
        head_.assign(kHash, kNone);
        prev_.clear();
        idx_end_ = 0;
    }
    void index_to(int e) {
        if ((int)prev_.size() < e) prev_.resize((size_t)e, kNone);
        for (int p = idx_end_; p < e; p++) {
            prev_[(size_t)p] = kNone;
            if (p < kGram - 1) continue;
            const int a = hist_[(size_t)p - 3], b = hist_[(size_t)p - 2], c = hist_[(size_t)p - 1], d = hist_[(size_t)p];
            if (a < 0 || b < 0 || c < 0 || d < 0) continue;
            const uint32_t h = hash4(a, b, c, d);
            prev_[(size_t)p] = head_[h];
            head_[h] = (uint32_t)p;
        }
        idx_end_ = std::max(idx_end_, e);
    }
};

// The last rounds' (drafts verified, drafts accepted) of one source: a Kaplan-Meier estimate of P(draft j right),
// blended with a prior (ds41-fast's CensoredSurvivalWindow).
struct Survival {
    static constexpr int kCap = 16, kDepth = Proposal::kMax;
    uint8_t prop[kCap] = {}, acc[kCap] = {};
    int size = 0, next = 0;
    void observe(int p, int a) {
        if (p <= 0) return;
        p = std::min(p, kDepth), a = std::clamp(a, 0, p);
        prop[next] = (uint8_t)p, acc[next] = (uint8_t)a;
        next = (next + 1) % kCap;
        size = std::min(size + 1, kCap);
    }
    double km(int d) const {
        double s = 1;
        for (int k = 1; k <= d; k++) {
            int risk = 0, fail = 0;
            for (int i = 0; i < size; i++) {
                if (k > prop[i] || k > acc[i] + 1) continue;
                risk++;
                if (k > acc[i]) fail++;
            }
            if (risk) s *= (double)(risk - fail) / risk;
        }
        return s;
    }
    // P(drafts 1..d all right)
    double surv(int d, double prior_p, double prior_w) const {
        const double prior = pow(prior_p, d);
        if (!size) return prior;
        return (prior_w * prior + size * km(d)) / (prior_w + size);
    }
};

struct Switches {
    bool on = true;      // STBL_PLD (default 1)
    int min_match = 6;   // STBL_PLD_MIN_MATCH: the tail's tokens an occurrence must match
    int strong = 16;     // a match this long is taken through the cooldown
    double margin = 1.0; // STBL_PLD_MARGIN: the copy's priced rate must reach the DSpark rounds' times this
};

struct Stats {
    uint64_t lookups = 0, hits = 0, rounds = 0, drafted = 0, accepted = 0, ds_rounds = 0;
};

// The choice between a copy and the DSpark round, and what each source's rounds showed.
//
// How far a copy holds depends mostly on how long its match is (the bench's outputs, every position: P(first draft
// right) 0.54 at matches of 4-5 tokens, 0.68 at 6-7, 0.77 at 8-9, 0.89 at 10-15, 0.95 at 16 or more; drafts kept of
// 7: 1.7, 2.6, 3.5, 4.3, 5.8). So the copies' rounds are kept apart by match length (four classes), each class's P(drafts 1..j right)
// from its last rounds blended with its prior. A class whose estimate keeps it out is tried again after 16 such hits,
// so that a few bad rounds do not shut it out for good.
class Chooser {
public:
    static constexpr int kClasses = 4, kRetry = 16;
    Switches sw;
    Stats st;

    static int cls(int match_len) { return match_len >= 16 ? 3 : match_len >= 10 ? 2 : match_len >= 6 ? 1 : 0; }

    void reset() {
        for (auto &c : pld) c = Survival();
        for (auto &r : rejected) r = 0;
        ds_keep = ds_sec = ds_nv = 0, ds_n = 0;
        low = cooldown = 0;
        last_cls = 0;
    }

    // drafts to verify from the copy (0: the DSpark round); ids filled. a, s: the caller's verify seconds a + s x positions.
    int choose(History &h, int token, int room, double a, double s, int *ids) {
        if (!sw.on || room <= 0) return 0;
        st.lookups++;
        const Proposal p = h.propose(token, std::min(room, Proposal::kMax));
        if (p.count == 0 || p.match_len < sw.min_match) return 0;
        st.hits++;
        if (cooldown > 0 && p.match_len < sw.strong) return 0;
        if (!(a > 0) || !(s > 0)) a = 0.10, s = 0.025;  // run.py's prior
        const int c = cls(p.match_len);
        static constexpr double kPrior[kClasses] = {0.6, 0.75, 0.85, 0.93};
        double tokens = 1, best_rate = 0;
        int best = 0;
        for (int j = 1; j <= p.count; j++) {
            tokens += pld[c].surv(j, kPrior[c], 4.0);
            const double rate = tokens / (a + s * (j + 1));
            if (rate > best_rate) best_rate = rate, best = j;
        }
        if (!best) return 0;
        // the DSpark rounds' rate at this cost: tokens kept / (its draft + the verify of its drafts); none yet: one token
        // a forward (a copy is then always worth a try)
        const double ds_rate = ds_n ? ds_keep / (ds_sec + a + s * (ds_nv + 1)) : 1.0 / (a + s);
        if (!(best_rate >= ds_rate * sw.margin)) {
            if (++rejected[c] < kRetry) return 0;
            // a retry: the copy's whole length, so that every depth is observed again
            best = p.count;
        }
        rejected[c] = 0;
        last_cls = c;
        std::copy(p.tokens, p.tokens + best, ids);
        return best;
    }

    void observe_copy(int verified, int kept_drafts) {
        pld[last_cls].observe(verified, kept_drafts);
        st.rounds++, st.drafted += verified, st.accepted += std::clamp(kept_drafts, 0, verified);
        if (kept_drafts < 2) {
            if (++low >= 2) cooldown = 2, low = 0;
        } else {
            low = cooldown = 0;
        }
    }
    void observe_dspark(int verified, int keep, double draft_s) {
        st.ds_rounds++;
        const double w = ds_n ? 0.2 : 1.0;
        ds_keep += w * (keep - ds_keep), ds_sec += w * (draft_s - ds_sec), ds_nv += w * (verified - ds_nv);
        ds_n++;
        if (cooldown > 0) cooldown--;
    }

private:
    Survival pld[kClasses];
    int rejected[kClasses] = {};
    double ds_keep = 0, ds_sec = 0, ds_nv = 0;
    int ds_n = 0, low = 0, cooldown = 0, last_cls = 0;
};

}  // namespace stbl::mac::pld
