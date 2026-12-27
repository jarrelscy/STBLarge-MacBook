#include "pack.h"

#include "cscale.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "../../core/crc32c.h"

namespace stbl::mac::experts {

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string default_pack_dir(const std::string& checkpoint_dir) {
  std::string d = checkpoint_dir;
  while (d.size() > 1 && d.back() == '/') d.pop_back();
  return d + ".mac-experts";
}

std::string pack_file(const std::string& pack_dir, int group) {
  char b[32];
  snprintf(b, sizeof b, "/group-%02d.bin", group);
  return pack_dir + b;
}

static uint32_t header_crc(const PackHeader& h) {
  PackHeader c = h;
  c.header_crc = 0;
  return stblcrc::crc32c(0, &c, sizeof c);
}

static bool pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
  uint64_t got = 0;
  while (got < n) {
    ssize_t r = pread(fd, (uint8_t*)dst + got, n - got, off + got);
    if (r <= 0) return false;
    got += r;
  }
  return true;
}

static bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
  uint64_t put = 0;
  while (put < n) {
    ssize_t r = pwrite(fd, (const uint8_t*)src + put, n - put, off + put);
    if (r <= 0) return false;
    put += r;
  }
  return true;
}

static void* alloc_slot() {  // room for either slot (kSlotBytes >= kCsSlotBytes)
  void* p = nullptr;
  if (posix_memalign(&p, kPage, kSlotBytes) != 0) return nullptr;
  return p;
}
static_assert(kCsSlotBytes <= kSlotBytes, "alloc_slot holds a compact slot");

// The slot layout a header of this version must state: tensor offsets and bytes, slot bytes.
static void expected_layout(uint32_t version, uint64_t to[6], uint64_t tb[6], uint64_t* slot) {
  if (version == kPackVersionCompact) {
    const SlotFormat f = SlotFormat::packed();
    const uint64_t o[6] = {f.w1, f.w2, f.w3, f.s1, f.s2, f.s3}, b[6] = {kW13Bytes, kW2Bytes, kW13Bytes, kCs13Bytes, kCs2Bytes, kCs13Bytes};
    memcpy(to, o, sizeof o), memcpy(tb, b, sizeof b), *slot = kCsSlotBytes;
    return;
  }
  const uint64_t o[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3, SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
  const uint64_t b[6] = {kW13Bytes, kW2Bytes, kW13Bytes, kS13Bytes, kS2Bytes, kS13Bytes};
  memcpy(to, o, sizeof o), memcpy(tb, b, sizeof b), *slot = kSlotBytes;
}

bool read_pack_header(const std::string& path, PackHeader* h, bool deep, std::string* err) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) { *err = "no " + path; return false; }
  struct stat st{};
  fstat(fd, &st);
  bool ok = pread_all(fd, h, sizeof *h, 0);
  auto fail = [&](const std::string& why) { *err = path + ": " + why; close(fd); return false; };
  if (!ok) return fail("short header");
  if (memcmp(h->magic, kPackMagic, 8) != 0) return fail("bad magic");
  if (h->version != kPackVersion && h->version != kPackVersionCompact) return fail("version " + std::to_string(h->version));
  if (h->header_crc != header_crc(*h)) return fail("header CRC mismatch");
  uint64_t to[6], tb[6], SB;
  expected_layout(h->version, to, tb, &SB);
  if (h->slot_bytes != SB || h->expert_bytes != kExpertBytes || h->header_bytes != kPackHeaderBytes ||
      memcmp(h->tensor_off, to, sizeof to) != 0 || memcmp(h->tensor_bytes, tb, sizeof tb) != 0)
    return fail("slot layout differs from this build's (layout.h, cscale.h)");
  if (h->n_experts == 0 || h->n_experts > (uint32_t)kPackMaxExperts) return fail("bad expert count");
  if ((uint64_t)st.st_size != kPackHeaderBytes + (uint64_t)h->n_experts * SB) return fail("wrong file size");
  for (uint32_t e = 0; e < h->n_experts; ++e)
    if (h->entry[e].offset != kPackHeaderBytes + e * SB || h->entry[e].bytes != SB)
      return fail("bad index entry " + std::to_string(e));
  if (deep) {
    fcntl(fd, F_NOCACHE, 1);
    void* buf = alloc_slot();
    for (uint32_t e = 0; e < h->n_experts && ok; ++e) {
      ok = pread_all(fd, buf, SB, h->entry[e].offset) &&
           stblcrc::crc32c(0, buf, SB) == h->entry[e].crc;
      if (!ok) *err = path + ": expert " + std::to_string(e) + " CRC mismatch or read error";
    }
    free(buf);
    if (!ok) { close(fd); return false; }
  }
  close(fd);
  return true;
}

bool read_expert_from_shards(const std::vector<Extent>& ext, const std::vector<int>& fds, uint8_t* slot,
                             std::string* err) {
  memset(slot, 0, kSlotBytes);
  for (auto& e : ext) {
    // The 4 KiB-aligned cover of the extent, read at e.dst (aligned), then moved down by the misalignment. The
    // two-extent layout leaves room for the overhang (layout.h); a split expert is read in place without alignment.
    uint64_t head = ext.size() == 2 ? e.off % kDirectAlign : 0;
    uint64_t len = ext.size() == 2 ? (head + e.len + kDirectAlign - 1) / kDirectAlign * kDirectAlign : e.len;
    uint64_t got = 0;
    while (got < len) {
      ssize_t r = pread(fds[e.file], slot + e.dst + got, len - got, e.off - head + got);
      if (r < 0 || (r == 0 && got < head + e.len)) { *err = "read error in shard " + std::to_string(e.file); return false; }
      if (r == 0) break;
      got += r;
    }
    if (head) memmove(slot + e.dst, slot + e.dst + head, e.len);
  }
  // Zero the gaps (the overhang of the aligned reads lands there).
  memset(slot + SlotOffsets::w3 + kW13Bytes, 0, SlotOffsets::s1 - (SlotOffsets::w3 + kW13Bytes));
  memset(slot + SlotOffsets::s3 + kS13Bytes, 0, kSlotBytes - (SlotOffsets::s3 + kS13Bytes));
  return true;
}

bool pack_checkpoint(const CheckpointMap& map, const std::string& pack_dir, const std::string& source_rev, int g0,
                     int g1, int threads, PackStats* st, std::string* err) {
  mkdir(pack_dir.c_str(), 0755);
  std::vector<int> src_fds;
  for (size_t i = 0; i < map.files.size(); ++i) {
    int fd = map.file_complete[i] ? open(map.files[i].c_str(), O_RDONLY) : -1;
    if (fd >= 0) {
      fcntl(fd, F_NOCACHE, 1);
      fcntl(fd, F_RDAHEAD, 0);
    }
    src_fds.push_back(fd);
  }
  auto close_src = [&] {
    for (int fd : src_fds)
      if (fd >= 0) close(fd);
  };
  double t0 = now_s();
  for (int g = g0; g < g1; ++g) {
    auto it = map.layer.find(g);
    if (it == map.layer.end()) { *err = "group " + std::to_string(g) + " has no experts in the checkpoint"; close_src(); return false; }
    const int n = (int)it->second.size();
    for (int e = 0; e < n; ++e)
      if (!it->second[e].present() || src_fds[it->second[e].ext[0].file] < 0) {
        *err = "group " + std::to_string(g) + " expert " + std::to_string(e) + " missing or in an incomplete shard";
        close_src();
        return false;
      }
    std::string final_path = pack_file(pack_dir, g), tmp = final_path + ".tmp";
    int fd = open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) { *err = "cannot create " + tmp; close_src(); return false; }
    fcntl(fd, F_NOCACHE, 1);
    if (ftruncate(fd, kPackHeaderBytes + (uint64_t)n * kSlotBytes) != 0) { *err = "ftruncate " + tmp; close(fd); close_src(); return false; }
    PackHeader h{};
    memcpy(h.magic, kPackMagic, 8);
    h.version = kPackVersion;
    h.group = g;
    h.n_experts = n;
    h.header_bytes = kPackHeaderBytes;
    h.slot_bytes = kSlotBytes;
    h.expert_bytes = kExpertBytes;
    const uint64_t to[6] = {SlotOffsets::w1, SlotOffsets::w2, SlotOffsets::w3,
                            SlotOffsets::s1, SlotOffsets::s2, SlotOffsets::s3};
    const uint64_t tb[6] = {kW13Bytes, kW2Bytes, kW13Bytes, kS13Bytes, kS2Bytes, kS13Bytes};
    memcpy(h.tensor_off, to, sizeof to);
    memcpy(h.tensor_bytes, tb, sizeof tb);
    snprintf(h.source, sizeof h.source, "%s", map.files.empty() ? "" : map.files[0].substr(0, map.files[0].rfind('/')).c_str());
    snprintf(h.source_rev, sizeof h.source_rev, "%s", source_rev.c_str());
    std::atomic<int> next{0};
    std::atomic<uint64_t> mism{0}, written{0};
    std::mutex emu;
    std::string werr;
    std::vector<std::thread> ws;
    for (int t = 0; t < threads; ++t)
      ws.emplace_back([&] {
        uint8_t* a = (uint8_t*)alloc_slot();
        uint8_t* b = (uint8_t*)alloc_slot();
        std::string e2;
        for (int e; (e = next++) < n;) {
          const uint64_t off = kPackHeaderBytes + (uint64_t)e * kSlotBytes;
          bool ok = read_expert_from_shards(it->second[e].ext, src_fds, a, &e2) && pwrite_all(fd, a, kSlotBytes, off) &&
                    pread_all(fd, b, kSlotBytes, off);
          if (!ok) {
            std::lock_guard<std::mutex> g2(emu);
            werr = "group " + std::to_string(g) + " expert " + std::to_string(e) + ": " + (e2.empty() ? "I/O error" : e2);
            continue;
          }
          if (memcmp(a, b, kSlotBytes) != 0) ++mism;
          h.entry[e] = {off, (uint32_t)kSlotBytes, stblcrc::crc32c(0, a, kSlotBytes)};  // each e written by one thread
          written += kSlotBytes;
        }
        free(a);
        free(b);
      });
    for (auto& w : ws) w.join();
    st->bytes_written += written;
    st->mismatches += mism;
    if (!werr.empty() || mism) {
      *err = werr.empty() ? "read-back mismatch in group " + std::to_string(g) : werr;
      close(fd);
      unlink(tmp.c_str());
      close_src();
      return false;
    }
    h.header_crc = header_crc(h);
    std::vector<uint8_t> page(kPackHeaderBytes, 0);
    memcpy(page.data(), &h, sizeof h);
    bool ok = pwrite_all(fd, page.data(), kPackHeaderBytes, 0) && fsync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp.c_str(), final_path.c_str()) != 0) { *err = "cannot finish " + final_path; close_src(); return false; }
    st->experts += n;
    double dt = now_s() - t0;
    fprintf(stderr, "pack: group %2d: %d experts; total %llu experts, %.1f GB in %.1f s (%.2f GB/s written)\n", g, n,
            (unsigned long long)st->experts, st->bytes_written / 1e9, dt, st->bytes_written / 1e9 / dt);
  }
  st->seconds = now_s() - t0;
  close_src();
  return true;
}

bool pack_compact(const std::string& src_dir, const std::string& dst_dir, int g0, int g1, int threads, PackStats* st,
                  uint64_t* raw_parts, std::string* err) {
  if (src_dir == dst_dir) { *err = "pack --compact-from: the source and the output are the same folder"; return false; }
  mkdir(dst_dir.c_str(), 0755);
  double t0 = now_s();
  for (int g = g0; g < g1; ++g) {
    PackHeader sh;
    const std::string sp = pack_file(src_dir, g);
    if (!read_pack_header(sp, &sh, false, err)) return false;
    if (sh.version != kPackVersion) { *err = sp + ": not a raw (version 1) group file"; return false; }
    int sfd = open(sp.c_str(), O_RDONLY);
    if (sfd < 0) { *err = "cannot open " + sp; return false; }
    fcntl(sfd, F_NOCACHE, 1);
    fcntl(sfd, F_RDAHEAD, 0);
    const int n = (int)sh.n_experts;
    std::string final_path = pack_file(dst_dir, g), tmp = final_path + ".tmp";
    int fd = open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) { *err = "cannot create " + tmp; close(sfd); return false; }
    fcntl(fd, F_NOCACHE, 1);
    if (ftruncate(fd, kPackHeaderBytes + (uint64_t)n * kCsSlotBytes) != 0) { *err = "ftruncate " + tmp; close(fd); close(sfd); return false; }
    PackHeader h = sh;
    h.version = kPackVersionCompact;
    uint64_t SB;
    expected_layout(kPackVersionCompact, h.tensor_off, h.tensor_bytes, &SB);
    h.slot_bytes = kCsSlotBytes;
    memset(h.entry, 0, sizeof h.entry);
    std::atomic<int> next{0};
    std::atomic<uint64_t> written{0}, parts{0};
    std::mutex emu;
    std::string werr;
    std::vector<std::thread> ws;
    const SlotFormat rf = SlotFormat::raw(), cf = SlotFormat::packed();
    for (int t = 0; t < threads; ++t)
      ws.emplace_back([&] {
        uint8_t* a = (uint8_t*)alloc_slot();
        uint8_t* c = (uint8_t*)alloc_slot();
        uint8_t* b = (uint8_t*)alloc_slot();
        for (int e; (e = next++) < n;) {
          const uint64_t off = kPackHeaderBytes + (uint64_t)e * kCsSlotBytes;
          std::string why;
          uint64_t pe = 0;
          if (!pread_all(sfd, a, kSlotBytes, sh.entry[e].offset)) why = "read error";
          else if (stblcrc::crc32c(0, a, kSlotBytes) != sh.entry[e].crc) why = "source CRC mismatch";
          if (why.empty()) {
            memset(c, 0, kCsSlotBytes);
            if (!cs_pack_slot(a, c, &pe)) why = "the scale pool overflows (kCsPoolCap)";
          }
          if (why.empty() && memcmp(a, c, kCsTables) != 0) why = "codes differ";
          if (why.empty()) {  // every scale back, as the kernels decode it
            struct T { uint64_t ro, co; uint32_t rows, rs, cst; } ts[3] = {
                {rf.s1, cf.s1, kInter, rf.s13_stride, cf.s13_stride}, {rf.s2, cf.s2, kHidden, rf.s2_stride, cf.s2_stride},
                {rf.s3, cf.s3, kInter, rf.s13_stride, cf.s13_stride}};
            for (auto& tt : ts)
              for (uint32_t r = 0; r < tt.rows && why.empty(); r++)
                for (uint32_t kb = 0; kb < tt.rs; kb++)
                  if (cs_scale(a + tt.ro, r, kb, tt.rs) != cs_scale(c + tt.co, r, kb, tt.cst)) { why = "a scale decodes wrong"; break; }
          }
          if (why.empty() && !(pwrite_all(fd, c, kCsSlotBytes, off) && pread_all(fd, b, kCsSlotBytes, off))) why = "write error";
          if (why.empty() && memcmp(b, c, kCsSlotBytes) != 0) why = "read-back mismatch";
          if (!why.empty()) {
            std::lock_guard<std::mutex> g2(emu);
            werr = "group " + std::to_string(g) + " expert " + std::to_string(e) + ": " + why;
            continue;
          }
          h.entry[e] = {off, (uint32_t)kCsSlotBytes, stblcrc::crc32c(0, c, kCsSlotBytes)};
          written += kCsSlotBytes;
          parts += pe;
        }
        free(a), free(b), free(c);
      });
    for (auto& w : ws) w.join();
    close(sfd);
    if (!werr.empty()) { *err = werr; close(fd); unlink(tmp.c_str()); return false; }
    h.header_crc = header_crc(h);
    std::vector<uint8_t> page(kPackHeaderBytes, 0);
    memcpy(page.data(), &h, sizeof h);
    bool ok = pwrite_all(fd, page.data(), kPackHeaderBytes, 0) && fsync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp.c_str(), final_path.c_str()) != 0) { *err = "cannot finish " + final_path; return false; }
    st->experts += n;
    st->bytes_written += written;
    if (raw_parts) *raw_parts += parts;
    double dt = now_s() - t0;
    fprintf(stderr, "pack: compact group %2d: %d experts, %llu pool parts; total %llu experts, %.1f GB in %.1f s\n", g, n,
            (unsigned long long)parts.load(), (unsigned long long)st->experts, st->bytes_written / 1e9, dt);
  }
  st->seconds = now_s() - t0;
  return true;
}

bool PackedSource::open(const std::string& pack_dir, const std::vector<int>& experts_per_group, bool nocache,
                        std::string* err) {
  for (size_t g = 0; g < experts_per_group.size(); ++g) {
    PackHeader h;
    std::string path = pack_file(pack_dir, (int)g);
    if (!read_pack_header(path, &h, false, err)) return false;
    if (h.group != g || (int)h.n_experts != experts_per_group[g]) {
      *err = path + ": holds group " + std::to_string(h.group) + " with " + std::to_string(h.n_experts) + " experts";
      return false;
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { *err = "cannot open " + path; return false; }
    fcntl(fd, F_NOCACHE, nocache ? 1 : 0);
    fcntl(fd, F_RDAHEAD, 0);
    if (g > 0 && h.slot_bytes != slot_bytes_) {
      ::close(fd);
      *err = path + ": a " + (h.version == kPackVersionCompact ? "compact" : "raw") + " group file among the other kind";
      return false;
    }
    slot_bytes_ = h.slot_bytes;
    fds_.push_back(fd);
    hdr_.push_back(h);
  }
  return true;
}

PackedSource::~PackedSource() {
  for (int fd : fds_) close(fd);
}

std::vector<Extent> PackedSource::extents(int layer, int expert) const {
  if (layer < 0 || layer >= (int)hdr_.size() || expert < 0 || expert >= (int)hdr_[layer].n_experts) return {};
  return {{layer, hdr_[layer].entry[expert].offset, slot_bytes_, 0}};
}

uint32_t PackedSource::crc(int layer, int expert) const {
  if (layer < 0 || layer >= (int)hdr_.size() || expert < 0 || expert >= (int)hdr_[layer].n_experts) return 0;
  return hdr_[layer].entry[expert].crc;
}

}  // namespace stbl::mac::experts
