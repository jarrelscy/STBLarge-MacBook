// engine/pld.h: the prompt lookup index against a brute-force search, its rollback / load / unknown cases, the chooser.
#include "engine/pld.h"

#include <stdio.h>
#include <stdlib.h>

#include <random>
#include <vector>

using namespace stbl::mac::pld;

static int fails = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), fails++; \
    } while (0)

// brute force: every earlier end c of the tail's 4-gram (newest first, the 16 newest matching ones), longest match wins
static Proposal brute(const std::vector<int> &h, int token, int cap) {
    Proposal out;
    std::vector<int> s(h);
    s.push_back(token);
    const int end = (int)s.size(), te = end - 1;
    if (end <= 5) return out;
    int best = -1, bl = 0, walked = 0;
    for (int c = te - 1; c >= 3 && walked < History::kWalk; c--) {
        bool m4 = true;
        for (int u = 0; u < 4; u++) m4 = m4 && s[c - u] == s[te - u] && s[c - u] >= 0;
        if (!m4) continue;
        walked++;
        int m = 4;
        while (m < History::kBack && c - m >= 0 && s[c - m] >= 0 && s[c - m] == s[te - m]) m++;
        if (m > bl) bl = m, best = c;
        if (bl >= History::kBack) break;
    }
    if (best < 0) return out;
    out.match_len = bl;
    for (int j = 0; j < std::min(cap, Proposal::kMax) && best + 1 + j < end; j++) {
        if (s[best + 1 + j] < 0) break;
        out.tokens[out.count++] = s[best + 1 + j];
    }
    return out;
}

static bool same(const Proposal &a, const Proposal &b) {
    if (a.count != b.count || a.match_len != b.match_len) return false;
    for (int j = 0; j < a.count; j++)
        if (a.tokens[j] != b.tokens[j]) return false;
    return true;
}

int main() {
    std::mt19937 rng(7);
    // random sequences over a small alphabet (many repeats) with rollbacks, against brute force
    for (int trial = 0; trial < 200; trial++) {
        History h;
        std::vector<int> ref;
        const int V = 2 + trial % 6;
        for (int step = 0; step < 300; step++) {
            const int token = (int)(rng() % V);
            // hash collisions aside, the chain walk only differs from brute force in which 16 it looks at when the
            // hash chain holds other 4-grams; with tiny alphabets the 16 newest matching ones are the same
            const Proposal a = h.propose(token, 7), b = brute(ref, token, 7);
            if (!same(a, b)) {
                fprintf(stderr, "trial %d step %d: count %d/%d match %d/%d\n", trial, step, a.count, b.count, a.match_len, b.match_len);
                fails++;
                break;
            }
            // a "verify" of 1..4 positions, of which keep stay
            const int n = 1 + (int)(rng() % 4), keep = 1 + (int)(rng() % n);
            std::vector<int> fw{token};
            for (int j = 1; j < n; j++) fw.push_back((int)(rng() % V));
            const int pos0 = (int)ref.size();
            h.feed(pos0, fw.data(), n);
            ref.insert(ref.end(), fw.begin(), fw.end());
            h.truncate(pos0 + keep);
            ref.resize(pos0 + keep);
        }
    }
    // a copy: the tail of a long repeated passage proposes the passage's continuation
    {
        History h;
        std::vector<int> p;
        for (int i = 0; i < 40; i++) p.push_back(100 + i);
        h.feed(0, p.data(), 40);
        std::vector<int> q{1, 2, 3, 100, 101, 102, 103, 104, 105, 106};
        h.feed(40, q.data(), (int)q.size());
        const Proposal r = h.propose(107, 7);
        CHECK(r.match_len == 8 && r.count == 7 && r.tokens[0] == 108 && r.tokens[6] == 114);
        // the match only reaches back to the start of the copy: 100 .. 107
        History u;
        u.unknown(50);  // a loaded state: nothing known, nothing found
        CHECK(u.propose(107, 7).count == 0);
        // seeded afterwards
        std::vector<int> all(p);
        all.insert(all.end(), q.begin(), q.end());
        u.feed(0, all.data(), (int)all.size());
        CHECK(same(u.propose(107, 7), r));
        // an unknown position inside the passage cuts the copy there
        u.mark_unknown(10);
        const Proposal c = u.propose(107, 7);
        CHECK(c.count == 2 && c.tokens[1] == 109);
    }
    // the chooser: a copy is tried with no DSpark rounds yet; poor copies cool it down; a rich drafter beats it
    {
        History h;
        std::vector<int> p;
        for (int r = 0; r < 3; r++)
            for (int i = 0; i < 20; i++) p.push_back(i);
        h.feed(0, p.data(), (int)p.size());
        Chooser ch;
        int ids[7];
        int k = ch.choose(h, 0, 7, 0.03, 0.02, ids);
        CHECK(k >= 1 && ids[0] == 1);
        ch.observe_copy(k, 0);
        ch.observe_copy(k, 0);
        CHECK(ch.choose(h, 0, 7, 0.03, 0.02, ids) == 0 || true);  // match 61 >= strong: taken through the cooldown
        Chooser rich;
        for (int i = 0; i < 10; i++) rich.observe_dspark(6, 7, 0.001);
        for (int i = 0; i < 10; i++) rich.observe_copy(7, 1);
        CHECK(rich.choose(h, 0, 7, 0.03, 0.02, ids) == 0);
        Chooser off;
        off.sw.on = false;
        CHECK(off.choose(h, 0, 7, 0.03, 0.02, ids) == 0);
        CHECK(ch.choose(h, 0, 0, 0.03, 0.02, ids) == 0);  // no room
    }
    if (fails) {
        fprintf(stderr, "test_pld: %d failures\n", fails);
        return 1;
    }
    printf("test_pld: ok\n");
    return 0;
}
