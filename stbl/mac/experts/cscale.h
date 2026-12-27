// Compact expert slots: the routed experts' UE8M0 scales packed losslessly (after ds41-fast's
// include/ds41_tp2_compact_slot.hpp, MIT), so that a slot is 3.4% smaller (18,186,240 bytes), in the cache and on the SSD.
//
// A raw slot (layout.h) is [w1 | w2 | w3 | gap | s1 | s2 | s3 | gap], 18,825,216 bytes. A compact slot is
//   [w1 | w2 | w3 | c1 | c2 | c3 | pool | zeros to a 16 KiB page]
// with the FP4 codes byte for byte at the same offsets and each scale table packed by parts of P blocks:
//   s1, s3 [2304 rows][160 blocks]: one part a row, P = 160: 1 + 160 / 4 = 41 bytes
//   s2     [5120 rows][72 blocks]:  two parts a row, P = 36: 1 + 36 / 4 = 10 bytes each
// A part is its smallest scale (the base byte) and a 2-bit delta per block, block i in bits 2 (i % 4) of byte
// 1 + i / 4; it packs so when max - min <= 3 and the base is below 0xFE. Any other part (about 1 in 7,000 of the main
// layers' parts; in the drafter's mtp.2 up to every s2 part of an expert) goes to the slot's pool, and its packed part
// says where: [0xFE or 0xFF, the byte offset from the part's own first byte to its copy, 24 bits little endian]. 0xFE:
// the copy is a base byte and a 4-bit delta per block (low nibble first), for spans up to 15 (every part of the
// checkpoint: the widest span is mtp.2's 11); 0xFF: the copy is the P raw scales.
// So a scale is one byte load and a shift in the common case, and every one of the 256 scale values stays exact.
//
// The kernels (linear, prefill) take a scale row stride: a raw table's blocks per row, or a compact table's code
// kCsCompact | P << 16 | blocks per row (cs_stride), and decode with the same arithmetic as cs_scale below.
#pragma once
#include <stdint.h>
#include <string.h>

#include "layout.h"

namespace stbl::mac::experts {

constexpr uint32_t kCsCompact = 0x80000000u;
constexpr uint32_t kCsPart13 = 160, kCsPart2 = 36;
constexpr uint32_t kCsPartBytes13 = 1 + kCsPart13 / 4, kCsPartBytes2 = 1 + kCsPart2 / 4;  // 41, 10
constexpr uint64_t kCs13Bytes = (uint64_t)kInter * (kHidden / 32 / kCsPart13) * kCsPartBytes13;  // 94,464
constexpr uint64_t kCs2Bytes = (uint64_t)kHidden * (kInter / 32 / kCsPart2) * kCsPartBytes2;    // 102,400
constexpr uint64_t kCsTables = 2 * kW13Bytes + kW2Bytes;                                         // c1's offset
constexpr uint64_t kCsPool = kCsTables + 2 * kCs13Bytes + kCs2Bytes;                             // the pool's offset
// The pool's room: an mtp.2 expert has all 10,240 of its s2 parts wide (19 bytes each with 4-bit deltas: 194,560
// bytes); the main layers' experts need a few parts at most.
constexpr uint64_t kCsPoolCap = 192 * 1024;
constexpr uint64_t kCsSlotBytes = (kCsPool + kCsPoolCap + kPage - 1) / kPage * kPage;           // 18,186,240

constexpr uint32_t cs_stride(uint32_t part, uint32_t nblk) { return kCsCompact | part << 16 | nblk; }

// Where an expert's tensors are in a slot and how its scales are read: what the store hands the kernels.
struct SlotFormat {
    uint64_t bytes = kSlotBytes;
    uint64_t w1 = SlotOffsets::w1, w2 = SlotOffsets::w2, w3 = SlotOffsets::w3;
    uint64_t s1 = SlotOffsets::s1, s2 = SlotOffsets::s2, s3 = SlotOffsets::s3;
    uint32_t s13_stride = kHidden / 32, s2_stride = kInter / 32;  // raw: blocks per row
    bool compact = false;
    static SlotFormat raw() { return SlotFormat(); }
    static SlotFormat packed() {
        SlotFormat f;
        f.bytes = kCsSlotBytes;
        f.s1 = kCsTables, f.s2 = kCsTables + kCs13Bytes, f.s3 = kCsTables + kCs13Bytes + kCs2Bytes;
        f.s13_stride = cs_stride(kCsPart13, kHidden / 32), f.s2_stride = cs_stride(kCsPart2, kInter / 32);
        f.compact = true;
        return f;
    }
};

// The scale of (row, block kb) of a table at t with a stride as the kernels take it (raw or compact).
inline uint32_t cs_scale(const uint8_t *t, uint32_t row, uint32_t kb, uint32_t stride) {
    if (!(stride & kCsCompact)) return t[(uint64_t)row * stride + kb];
    const uint32_t nblk = stride & 0xffffu, P = (stride >> 16) & 0xffu, part = kb / P, kp = kb - part * P, pb = 1 + P / 4;
    const uint8_t *rp = t + ((uint64_t)row * (nblk / P) + part) * pb;
    const uint32_t base = rp[0];
    if (base < 0xfeu) return base + ((rp[1 + kp / 4] >> (2 * (kp & 3))) & 3u);
    const uint8_t *q = rp + (rp[1] | (uint32_t)rp[2] << 8 | (uint32_t)rp[3] << 16);
    if (base == 0xffu) return q[kp];
    return q[0] + ((q[1 + kp / 2] >> (4 * (kp & 1))) & 15u);
}

// A raw slot (layout.h, kSlotBytes) into a compact one (kCsSlotBytes, zeroed by the caller): codes copied, the three
// tables packed. False when the pool overflows (raw parts that need more than kCsPoolCap). raw_parts: how many.
inline bool cs_pack_slot(const uint8_t *raw, uint8_t *dst, uint64_t *raw_parts = nullptr) {
    memcpy(dst, raw, kCsTables);  // w1 | w2 | w3, the same offsets
    const SlotFormat f = SlotFormat::packed();
    uint64_t used = 0;  // pool bytes taken
    bool ok = true;
    auto table = [&](const uint8_t *src, uint64_t dst_off, uint32_t rows, uint32_t nblk, uint32_t P) {
        const uint32_t pb = 1 + P / 4, parts = nblk / P;
        for (uint32_t r = 0; r < rows && ok; r++)
            for (uint32_t q = 0; q < parts && ok; q++) {
                const uint8_t *s = src + (uint64_t)r * nblk + (uint64_t)q * P;
                uint8_t *rp = dst + dst_off + ((uint64_t)r * parts + q) * pb;
                uint32_t lo = 255, hi = 0;
                for (uint32_t i = 0; i < P; i++) lo = s[i] < lo ? s[i] : lo, hi = s[i] > hi ? s[i] : hi;
                if (hi - lo <= 3 && lo < 0xfeu) {
                    rp[0] = (uint8_t)lo;
                    for (uint32_t i = 0; i < P; i++) rp[1 + i / 4] |= (uint8_t)((s[i] - lo) << (2 * (i & 3)));
                    continue;
                }
                const bool nib = hi - lo <= 15;
                const uint64_t need = nib ? 1 + P / 2 : P, at = kCsPool + used, rpo = (uint64_t)(rp - dst);
                if (used + need > kCsPoolCap) { ok = false; break; }
                const uint64_t off = at - rpo;
                uint8_t *cp = dst + at;
                if (nib) {
                    cp[0] = (uint8_t)lo;
                    for (uint32_t i = 0; i < P; i++) cp[1 + i / 2] |= (uint8_t)((s[i] - lo) << (4 * (i & 1)));
                } else {
                    memcpy(cp, s, P);
                }
                used += need;
                rp[0] = nib ? 0xfe : 0xff, rp[1] = (uint8_t)off, rp[2] = (uint8_t)(off >> 8), rp[3] = (uint8_t)(off >> 16);
                if (raw_parts) ++*raw_parts;
            }
    };
    table(raw + SlotOffsets::s1, f.s1, kInter, kHidden / 32, kCsPart13);
    table(raw + SlotOffsets::s2, f.s2, kHidden, kInter / 32, kCsPart2);
    table(raw + SlotOffsets::s3, f.s3, kInter, kHidden / 32, kCsPart13);
    return ok;
}

}  // namespace stbl::mac::experts
