// Round 36 part S (patch 0154, docs/keepwalk-r36.md): VGPU_HOST_GPU_KEEPHUGE. The rules of r36kh::Marks on a model of the kernel's pages (what is marked,
// written, one huge page or split), checked after every step of random marks and writes against the only thing that matters: a write to a kept chunk
// since it was marked is still seen. Then the same on the real kernel through WriteWatch, when this machine has the watch, with the huge pages
// counted by the kernel's own answer. No driver, no card.
#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "vgpu/host_gpu_resident.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
constexpr uint64_t kChunk = r36kh::kChunk, kBlockBytes = r36kh::kBlock;
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

// One bit a chunk (a page is more than the rules need): marked = write-protected and not written since.
struct Model {
  struct B { bool huge = true; uint32_t marked = 0; };
  std::vector<B> b;
  uint64_t splits = 0;
  explicit Model(size_t n) : b(n) {}
  r36kh::Page look(uint64_t block) const {
    const B& x = b[block / kBlockBytes];
    return !x.huge ? r36kh::Page::Small : x.marked ? r36kh::Page::HugeMarked : r36kh::Page::HugeOpen;
  }
  void split(B& x) { if (x.huge) x.huge = false, ++splits; }
  bool protect(uint64_t lo, uint64_t len) {
    for (uint64_t a = lo; a < lo + len; a += kChunk) {
      B& x = b[a / kBlockBytes];
      const uint64_t block = a & ~(kBlockBytes - 1);
      if (lo > block || lo + len < block + kBlockBytes) split(x);
      x.marked |= 1u << (a - block) / kChunk;
    }
    return true;
  }
  void write(uint64_t c) {
    B& x = b[c / 32];
    if (x.marked >> (c % 32) & 1) split(x), x.marked &= ~(1u << (c % 32));   // (the kernel splits a marked huge page and clears the page's mark)
  }
  bool written(uint64_t c) const { return !(b[c / 32].marked >> (c % 32) & 1); }
};
}  // namespace

VTEST(the_switch) {
  g_env = {{"VGPU_HOST_GPU_KEEPHUGE", "1"}};
  VCHECK(r36kh::on_with(env));
  g_env = {{"VGPU_HOST_GPU_KEEPHUGE", "0"}};
  VCHECK(!r36kh::on_with(env));
  g_env = {};
  VCHECK(r36kh::on_with(env) == r28_default_on("VGPU_HOST_GPU_KEEPHUGE"));
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r36kh::on_with(env));
}

VTEST(the_chunks_of_a_part) {
  VCHECK(r36kh::Marks::bits(0, 0, kBlockBytes) == ~0u);
  VCHECK(r36kh::Marks::bits(0, 0, kChunk) == 1u);
  VCHECK(r36kh::Marks::bits(kBlockBytes, 2 * kBlockBytes - kChunk, 2 * kBlockBytes) == 0x80000000u);
  VCHECK(r36kh::Marks::bits(0, kChunk, 3 * kChunk) == 6u);
}

VTEST(neighbouring_tensors_keep_their_huge_pages) {
  Model k(64);
  r36kh::Marks m;
  const auto yes = [](uint64_t, uint64_t) { return true; };
  const auto look = [&](uint64_t b) { return k.look(b); };
  const auto prot = [&](uint64_t a, uint64_t n) { return k.protect(a, n); };
  for (uint64_t c = 0; c + 23 <= 64 * 32; c += 23) VCHECK(m.mark(c * kChunk, (c + 23) * kChunk, yes, look, prot));   // (Qwen4's runs: 1.46 MB)
  VCHECK(k.splits == 0);
  for (uint64_t c = 0; c < 64 * 32 / 23 * 23; ++c) VCHECK(!k.written(c));
  // not covered by the watch: only the run's own part is marked
  Model u(2);
  r36kh::Marks n;
  VCHECK(n.mark(kChunk, 3 * kChunk, [](uint64_t, uint64_t) { return false; }, [&](uint64_t b) { return u.look(b); }, [&](uint64_t a, uint64_t l) { return u.protect(a, l); }));
  VCHECK(u.b[0].marked == 6u && n.parts == 1);
}

VTEST(no_write_to_a_kept_chunk_is_forgotten) {
  std::mt19937 rng(36);
  for (int trial = 0; trial < 200; ++trial) {
    Model k(6);
    r36kh::Marks m;
    std::vector<uint8_t> kept(6 * 32, 0), dirty(6 * 32, 0);   // dirty: written since it was marked
    for (int step = 0; step < 300; ++step) {
      if (rng() % 3 == 0) {
        const uint64_t c = rng() % kept.size(), n = std::min<uint64_t>(1 + rng() % 70, kept.size() - c);
        VCHECK(m.mark(c * kChunk, (c + n) * kChunk, [](uint64_t, uint64_t) { return true; }, [&](uint64_t b) { return k.look(b); },
                      [&](uint64_t a, uint64_t l) { return k.protect(a, l); }));
        for (uint64_t i = c; i < c + n; ++i) kept[i] = 1, dirty[i] = 0;
      } else if (rng() % 8 == 0) {   // the marks of a block come off whole and it is one huge page again: the case the second rule is for
        auto& b = k.b[rng() % 6];
        const size_t i = (&b - k.b.data()) * 32;
        b.huge = true, b.marked = 0;
        for (size_t j = i; j < i + 32; ++j) dirty[j] = kept[j];
      } else {
        const uint64_t c = rng() % kept.size();
        k.write(c);
        dirty[c] = kept[c];
      }
      for (size_t c = 0; c < kept.size(); ++c)
        if (kept[c]) VCHECK(k.written(c) == static_cast<bool>(dirty[c]));
    }
  }
}

VTEST(the_real_kernel) {
  WriteWatch w;
  if (!w.available()) {
    std::printf("no write watch here (%s): skipped\n", w.why());
    return;
  }
  const uint64_t blocks = 8, bytes = blocks * kBlockBytes;
  void* m = ::mmap(nullptr, bytes + kBlockBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  VCHECK(m != MAP_FAILED);
  auto* p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(m) + kBlockBytes - 1) & ~(kBlockBytes - 1));
  ::madvise(p, bytes, MADV_HUGEPAGE);
  for (uint64_t i = 0; i < bytes; i += 4096) p[i] = 1;
  w.keephuge(true);
  const uint64_t chunks = bytes / kChunk, run = 23;
  uint64_t end = 0;
  for (uint64_t c = 0; c + run <= chunks; c += run) {
    VCHECK(w.arm(p + c * kChunk, run * kChunk, true));
    end = c + run;
  }
  const auto changed = [&] {
    std::vector<uint8_t> v(chunks, 0);
    VCHECK(w.scan(p, end * kChunk, [&](uint64_t a, uint64_t b) {
      for (uint64_t i = (a - reinterpret_cast<uintptr_t>(p)) / kChunk; reinterpret_cast<uintptr_t>(p) + i * kChunk < b; ++i) v[i] = 1;
    }));
    return v;
  };
  for (uint8_t v : changed()) VCHECK(!v);
  std::printf("blocks marked whole %llu, already %llu, in parts %llu\n", static_cast<unsigned long long>(w.huge_marks().whole),
              static_cast<unsigned long long>(w.huge_marks().already), static_cast<unsigned long long>(w.huge_marks().parts));
  // random writes and marks: exactly the chunks written since their mark are reported
  std::mt19937 rng(7);
  std::vector<uint8_t> dirty(chunks, 0);
  for (int step = 0; step < 400; ++step) {
    const uint64_t c = rng() % end;
    if (rng() % 4 == 0) {
      const uint64_t n = std::min<uint64_t>(1 + rng() % 40, end - c);
      VCHECK(w.arm(p + c * kChunk, n * kChunk, true));
      for (uint64_t i = c; i < c + n; ++i) dirty[i] = 0;
    } else {
      p[c * kChunk + rng() % kChunk] ^= 1;
      dirty[c] = 1;
    }
    if (step % 20 == 0) VCHECK(changed() == dirty);
  }
  VCHECK(changed() == dirty);
  ::munmap(m, bytes + kBlockBytes);
}

VTEST_MAIN
