// miss_lat: the latency of one expert read alone (a "lone miss") from the packed copy, split into k concurrent
// pieces on k spinning reader threads, after an idle gap. Read-only, F_NOCACHE, 16 KiB-aligned.
//
//   miss_lat <packed dir> [reps] [busy 0|1]
//
// For each k in {1,2,3,4,6,8} and gap in {0,0.5,2,5} ms: reps reads of random experts of groups 0..39; prints p50 / p90
// of the whole read and the p50 of the time the first two thirds of the slot (w1 and the first part of w2 in slot
// order) had landed. busy=1 keeps one extra thread reading 4 MiB pieces of other experts all the time.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const uint64_t kSlot = 18186240, kHdr = 16384, kPage = 16384;

struct Job {
  std::atomic<int> go{0};
  int fd;
  uint64_t off, len;
  char* dst;
  std::atomic<double> done{0};
};

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: miss_lat <dir> [reps] [busy]\n"); return 2; }
  const int reps = argc > 2 ? atoi(argv[2]) : 100;
  const int busy = argc > 3 ? atoi(argv[3]) : 0;
  std::vector<int> fds;
  std::vector<uint64_t> nexp;
  for (int g = 0; g < 40; g++) {
    char p[1024];
    snprintf(p, sizeof p, "%s/group-%02d.bin", argv[1], g);
    int fd = open(p, O_RDONLY);
    if (fd < 0) { perror(p); return 1; }
    fcntl(fd, F_NOCACHE, 1);
    fcntl(fd, F_RDAHEAD, 0);
    struct stat st;
    fstat(fd, &st);
    fds.push_back(fd);
    nexp.push_back((st.st_size - kHdr) / kSlot);
  }
  const int kMax = 8;
  char* buf = (char*)mmap(nullptr, kSlot * 2, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  memset(buf, 1, kSlot * 2);
  Job jobs[kMax];
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  for (int i = 0; i < kMax; i++)
    th.emplace_back([&, i] {
      Job& j = jobs[i];
      for (;;) {
        while (!j.go.load(std::memory_order_acquire)) {
          if (stop) return;
        }
        uint64_t got = 0;
        while (got < j.len) {
          ssize_t r = pread(j.fd, j.dst + got, j.len - got, j.off + got);
          if (r <= 0) { perror("pread"); exit(1); }
          got += r;
        }
        j.done.store(now_s());
        j.go.store(0, std::memory_order_release);
      }
    });
  std::thread bg;
  if (busy) {
    bg = std::thread([&] {
      char* b = (char*)mmap(nullptr, 4 << 20, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
      memset(b, 1, 4 << 20);
      std::mt19937_64 r(99);
      while (!stop) {
        int g = r() % 40;
        uint64_t off = kHdr + (r() % nexp[g]) * kSlot;
        pread(fds[g], b, 4 << 20, off);
      }
    });
  }
  std::mt19937_64 rng(1234);
  const int ks[] = {1, 2, 3, 4, 6, 8};
  const double gaps[] = {0, 0.5, 2, 5};
  printf("k  gap_ms   p50_ms  p90_ms  min_ms   2/3-landed p50_ms\n");
  for (double gap : gaps)
    for (int k : ks) {
      std::vector<double> lat, part;
      for (int rep = 0; rep < reps + 3; rep++) {
        if (gap > 0) {
          double t = now_s() + gap * 1e-3;
          while (now_s() < t) {}
        }
        int g = rng() % 40;
        uint64_t base = kHdr + (rng() % nexp[g]) * kSlot;
        // k pieces, page multiples, in slot order
        uint64_t per = (kSlot / k + kPage - 1) / kPage * kPage;
        double t0 = now_s();
        int np = 0;
        for (uint64_t o = 0; o < kSlot; o += per, np++) {
          Job& j = jobs[np];
          j.fd = fds[g], j.off = base + o, j.len = std::min(per, kSlot - o), j.dst = buf + o;
          j.go.store(1, std::memory_order_release);
        }
        for (int i = 0; i < np; i++)
          while (jobs[i].go.load(std::memory_order_acquire)) {}
        double end = 0, two3 = 0;
        for (int i = 0; i < np; i++) {
          end = std::max(end, jobs[i].done.load());
          if ((i + 1) * per <= kSlot * 2 / 3 + per - 1) two3 = std::max(two3, jobs[i].done.load());
        }
        if (rep < 3) continue;
        lat.push_back((end - t0) * 1e3);
        part.push_back((two3 - t0) * 1e3);
      }
      std::sort(lat.begin(), lat.end());
      std::sort(part.begin(), part.end());
      printf("%d  %5.1f   %6.3f  %6.3f  %6.3f   %6.3f\n", k, gap, lat[lat.size() / 2], lat[lat.size() * 9 / 10], lat[0],
             part[part.size() / 2]);
      fflush(stdout);
    }
  stop = true;
  for (auto& t : th) t.join();
  if (busy) bg.join();
  return 0;
}
