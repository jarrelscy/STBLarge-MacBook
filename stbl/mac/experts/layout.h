// Where one routed expert of DeepSeek-V4.1-Flash-1214 lives in the checkpoint, and where it lands in a cache slot.
//
// In the released safetensors shards a routed expert `layers.L.ffn.experts.E` is six tensors:
//   w1.weight, w2.weight, w3.weight : FP4 E2M1 packed two per byte (dtype I8), [2304, 2560], [5120, 1152], [2304, 2560]
//   w1.scale,  w2.scale,  w3.scale  : UE8M0 (F8_E8M0), one per 32 inputs, [2304, 160], [5120, 72], [2304, 160]
// The shard writer stores all scales of a layer first and all weights after, each group in w1, w2, w3 order and
// contiguous per expert, so one expert is exactly two extents of one shard file:
//   weights: 3 x 5,898,240 = 17,694,720 bytes      scales: 3 x 368,640 = 1,105,920 bytes
// (verified on every expert of model-00004; `scan_checkpoint` checks it for every expert it finds and reports any
// expert that does not fit, in which case it falls back to one extent per tensor).
//
// A cache slot holds the expert as [w1 | w2 | w3 | s1 | s2 | s3] at the fixed offsets below, so the `linear` module's
// kernels need only the slot's base offset. Slot size is rounded up to 16 KiB (the page size), so every slot and every
// destination of a read is page-aligned.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace stbl::mac::experts {

constexpr int kHidden = 5120;
constexpr int kInter = 2304;
constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kTopK = 6;

constexpr uint64_t kW13Bytes = (uint64_t)kInter * kHidden / 2;         // 5,898,240  (w1, w3: [2304][2560] bytes)
constexpr uint64_t kW2Bytes = (uint64_t)kHidden * kInter / 2;          // 5,898,240  (w2: [5120][1152] bytes)
constexpr uint64_t kS13Bytes = (uint64_t)kInter * (kHidden / 32);      // 368,640    (s1, s3: [2304][160])
constexpr uint64_t kS2Bytes = (uint64_t)kHidden * (kInter / 32);       // 368,640    (s2: [5120][72])
constexpr uint64_t kExpertBytes = 2 * kW13Bytes + kW2Bytes + 2 * kS13Bytes + kS2Bytes;  // 18,800,640
constexpr uint64_t kPage = 16384;
constexpr uint64_t kSlotBytes = (kExpertBytes + kPage - 1) / kPage * kPage;              // 18,808,832

// Offsets of the six tensors inside a slot (checkpoint order: weights w1 w2 w3, then scales w1 w2 w3).
struct SlotOffsets {
  static constexpr uint64_t w1 = 0;
  static constexpr uint64_t w2 = kW13Bytes;
  static constexpr uint64_t w3 = kW13Bytes + kW2Bytes;
  static constexpr uint64_t s1 = 2 * kW13Bytes + kW2Bytes;  // 17,694,720 = 1080 pages: page-aligned
  static constexpr uint64_t s2 = s1 + kS13Bytes;
  static constexpr uint64_t s3 = s2 + kS2Bytes;
};

// One contiguous read: `len` bytes at `off` of file `file` go to `dst` bytes into the slot.
struct Extent {
  int file = -1;
  uint64_t off = 0;
  uint64_t len = 0;
  uint64_t dst = 0;
};

// The extents of one expert (normally 2; up to 6 if the shard does not keep an expert's tensors together).
struct ExpertExtents {
  std::vector<Extent> ext;
  bool present() const { return !ext.empty(); }
};

// Layer index used throughout this module: backbone layers 0..39; the checkpoint's `mtp.N` layers (the DSpark
// drafter's experts) are layer kLayers + N.
struct CheckpointMap {
  std::vector<std::string> files;                   // shard paths, indexed by Extent::file
  std::vector<bool> file_complete;                  // header's last offset + header length + 8 == file size
  std::map<int, std::vector<ExpertExtents>> layer;  // layer -> experts (size = expert count of that layer)
  std::vector<std::string> problems;                // anything that did not match the expected layout
  int n_two_extent = 0, n_split = 0;                // experts stored as 2 extents / as more than 2

  const ExpertExtents* find(int l, int e) const;
  int complete_layers(int n_experts = kExperts) const;  // layers whose every expert is in a complete shard
};

// Reads the headers of every `model-*.safetensors` in `dir` (complete or not: a partial shard's header is complete
// once its first bytes are down, but only complete shards are marked readable) and builds the map.
CheckpointMap scan_checkpoint(const std::string& dir);

// Minimal safetensors header reading (stand-in until the `core` module's reader is published).
struct StTensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // absolute file offsets (data region start already added)
};
bool read_safetensors_header(const std::string& path, std::vector<StTensor>* out, uint64_t* data_end,
                             std::string* err);

}  // namespace stbl::mac::experts
