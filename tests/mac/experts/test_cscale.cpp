// experts/cscale.h: compact slots against their raw slots, every scale of every table; synthetic wide parts; and, when
// the packed copy is present, real experts of a main layer and of mtp.1 (the one with many wide s2 parts).
#include "experts/cscale.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <random>
#include <string>
#include <vector>

using namespace stbl::mac::experts;

static int check(const uint8_t *raw, const uint8_t *cs, const char *what) {
    const SlotFormat r = SlotFormat::raw(), c = SlotFormat::packed();
    int bad = 0;
    if (memcmp(raw, cs, kCsTables) != 0) bad++, fprintf(stderr, "%s: codes differ\n", what);
    struct T { uint64_t ro, co; uint32_t rows, rs, cst; } ts[3] = {
        {r.s1, c.s1, kInter, r.s13_stride, c.s13_stride}, {r.s2, c.s2, kHidden, r.s2_stride, c.s2_stride},
        {r.s3, c.s3, kInter, r.s13_stride, c.s13_stride}};
    for (auto &t : ts)
        for (uint32_t row = 0; row < t.rows; row++)
            for (uint32_t kb = 0; kb < t.rs; kb++)
                if (cs_scale(raw + t.ro, row, kb, t.rs) != cs_scale(cs + t.co, row, kb, t.cst)) {
                    if (bad++ < 5) fprintf(stderr, "%s: row %u block %u differs\n", what, row, kb);
                }
    return bad;
}

int main(int argc, char **argv) {
    int fails = 0;
    std::vector<uint8_t> raw(kSlotBytes), cs(kCsSlotBytes);
    std::mt19937 rng(3);
    // synthetic: codes random, scales 108..127 within 0..3 of a per-part base, with some wide parts and a few 0xFF parts
    for (int trial = 0; trial < 3; trial++) {
        for (auto &b : raw) b = (uint8_t)rng();
        auto fill = [&](uint64_t off, uint32_t rows, uint32_t nblk, uint32_t P, double wide) {
            for (uint32_t r = 0; r < rows; r++)
                for (uint32_t q = 0; q < nblk / P; q++) {
                    const uint32_t base = 108 + rng() % 16;
                    const bool w = (rng() % 100000) < wide * 100000, ff = rng() % 20000 == 0;
                    for (uint32_t i = 0; i < P; i++)
                        raw[off + (uint64_t)r * nblk + q * P + i] = ff ? 0xff : (uint8_t)(base + (w ? rng() % 40 : rng() % 4));
                }
        };
        fill(SlotOffsets::s1, kInter, kHidden / 32, kCsPart13, trial == 2 ? 0.0 : 0.002);
        fill(SlotOffsets::s2, kHidden, kInter / 32, kCsPart2, trial == 1 ? 1.0 : 0.001);
        fill(SlotOffsets::s3, kInter, kHidden / 32, kCsPart13, 0.001);
        std::fill(cs.begin(), cs.end(), 0);
        uint64_t parts = 0;
        const bool ok = cs_pack_slot(raw.data(), cs.data(), &parts);
        printf("synthetic %d: packed %s, %llu raw parts\n", trial, ok ? "ok" : "overflow", (unsigned long long)parts);
        if (trial == 1) {
            if (ok) fails++, fprintf(stderr, "expected an overflow with 20%% wide s2 parts\n");
            continue;
        }
        if (!ok) { fails++; continue; }
        fails += check(raw.data(), cs.data(), "synthetic");
    }
    // real experts from the packed copy (argv[1]: its directory)
    if (argc > 1) {
        for (int g : {7, 40, 41, 42}) {
            char p[512];
            snprintf(p, sizeof p, "%s/group-%02d.bin", argv[1], g);
            int fd = open(p, O_RDONLY);
            if (fd < 0) { printf("%s: not there, skipped\n", p); continue; }
            uint64_t parts = 0, most = 0;
            const int n = g >= 40 ? 128 : 16;
            for (int e = 0; e < n; e++) {
                if (pread(fd, raw.data(), kSlotBytes, 16384 + (uint64_t)e * kSlotBytes) != (ssize_t)kSlotBytes) { fails++; break; }
                std::fill(cs.begin(), cs.end(), 0);
                uint64_t pe = 0;
                if (!cs_pack_slot(raw.data(), cs.data(), &pe)) { fails++, fprintf(stderr, "group %d expert %d: pool overflow\n", g, e); continue; }
                parts += pe, most = pe > most ? pe : most;
                fails += check(raw.data(), cs.data(), p);
            }
            close(fd);
            printf("group %d: %d experts equal, raw parts %llu (most %llu in one)\n", g, n, (unsigned long long)parts, (unsigned long long)most);
        }
    }
    printf("slot %llu -> %llu bytes (%.2f%% smaller)\n", (unsigned long long)kSlotBytes, (unsigned long long)kCsSlotBytes,
           100.0 * (1 - (double)kCsSlotBytes / kSlotBytes));
    if (fails) { fprintf(stderr, "test_cscale: %d failures\n", fails); return 1; }
    printf("test_cscale: ok\n");
    return 0;
}
