// CPU turbo, patch 0042 (docs/ergo-moe-route.md): turbo_gemm16's 16-bit products with the operator read in place (turbo_gemm16_view.hpp).
// The claim is "the same bits as the copying pass (gemm_tn, gemm_nn of patch 0027)": every product here is made both ways, the operator cut
// into pieces as MemoryManager::view_run gives them (chunks of any length, pieces with no bytes of their own that read as a fill byte, host
// addresses that are odd, a pitch wider than a line), on every instruction-set target the host has, on one and on three threads, and the two
// results compared bit for bit, NaN payloads included (the random operands hold NaNs now and then: two NaNs meeting in one fused
// multiply-add are what showed gemm_nn_view must call the kernel on gemm_nn's own segments of columns). view_products is driven through a
// stand-in for vgpu_turbo_with_device_view_v1 (the runtime shim's entry). Round 25: rows read in place off a 64-byte boundary are multiplied
// from an aligned copy (rows_off_a_line_are_multiplied_from_an_aligned_copy).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemm16.hpp"
#include "vgpu/simd/turbo_gemm16_view.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemm16::Fmt;
using turbo_gemm16::Piece;

namespace {

struct Target {
  const char* name;
  simd::turbo::Caps caps;
  bool runnable;
};
std::vector<Target> targets() {
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  const bool base = hw.avx2 && hw.fma && hw.f16c;
  const simd::turbo::CpuLevel level = simd::turbo::cpu_level_of(hw);
  return {{"avx2", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx2), base},
          {"avx512", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512), base && level >= simd::turbo::CpuLevel::Avx512},
          {"bf16", simd::turbo::limit(hw, simd::turbo::CpuLevel::Bf16), base && level >= simd::turbo::CpuLevel::Bf16 && hw.avx512bf16}};
}

const auto pfor = [](unsigned nt, int64_t items, const auto& fn) {
  std::atomic<int64_t> next{0};
  auto worker = [&] {
    for (;;) {
      const int64_t i = next.fetch_add(1);
      if (i >= items) break;
      fn(i);
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
  worker();
  for (auto& t : pool) t.join();
};

uint16_t random16(std::mt19937_64& rng, Fmt f) {
  const float v = static_cast<float>(static_cast<int>(rng() % 4001) - 2000) / 512.0f;
  if (rng() % 64 == 0) return static_cast<uint16_t>(rng());   // any bits now and then: NaNs, infinities, subnormals
  return f == Fmt::Bf16 ? simd::f32_to_bf16_bits(v) : simd::f32_to_f16_bits(v);
}

// The bytes of a "device" range as pieces: cut at random lengths (some 64 KiB, as the chunks are), each piece's bytes copied to a buffer of
// its own at a random (sometimes odd) host offset, some pieces with no bytes (a fill byte, which the range then holds there).
struct Pieces {
  std::vector<std::vector<uint8_t>> store;
  std::vector<Piece> list;
};
Pieces cut(std::mt19937_64& rng, std::vector<uint8_t>& bytes) {
  Pieces p;
  size_t at = 0;
  while (at < bytes.size()) {
    size_t len = rng() % 3 == 0 ? 65536 - (at == 0 ? rng() % 4096 : 0) : 1 + rng() % 9000;
    len = std::min(len, bytes.size() - at);
    if (rng() % 9 == 0) {
      const uint8_t fill = rng() % 2 ? 0 : static_cast<uint8_t>(rng());
      std::memset(bytes.data() + at, fill, len);   // the range reads as the fill there
      p.list.push_back({nullptr, len, fill});
    } else {
      const size_t shift = rng() % 4 == 0 ? 1 + rng() % 7 : 0;
      p.store.emplace_back(len + 8);
      std::memcpy(p.store.back().data() + shift, bytes.data() + at, len);
      p.list.push_back({p.store.back().data() + shift, len, 0});
    }
    at += len;
  }
  return p;
}

// The stand-in for the runtime shim's view: "device pointers" are keys of this map.
std::map<uintptr_t, Pieces*> g_ranges;
bool g_decline = false;
}  // namespace

bool vgpu_turbo_with_device_view_v1(const void* src, size_t len, void (*use)(void* ctx, const vgpu::MemoryManager::ViewPiece* pieces, size_t count), void* ctx) {
  const auto it = g_ranges.find(reinterpret_cast<uintptr_t>(src));
  if (g_decline || it == g_ranges.end()) return false;
  std::vector<vgpu::MemoryManager::ViewPiece> v;
  size_t total = 0;
  for (const Piece& p : it->second->list) {
    if (total >= len) break;
    const uint64_t take = std::min<uint64_t>(p.len, len - total);
    v.push_back({p.host, take, p.fill});
    total += take;
  }
  if (total < len) return false;
  use(ctx, v.data(), v.size());
  return true;
}

VTEST(line_runs_cover_every_line_once_in_order) {
  std::mt19937_64 rng(0x42a);
  for (int iter = 0; iter < 300; ++iter) {
    const int64_t len = 1 + static_cast<int64_t>(rng() % 900), pitch = len + (rng() % 3 == 0 ? static_cast<int64_t>(rng() % 40) : 0);
    const int64_t lines = 1 + static_cast<int64_t>(rng() % 200);
    std::vector<uint8_t> bytes(static_cast<size_t>(((lines - 1) * pitch + len) * 2));
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    Pieces p = cut(rng, bytes);
    std::vector<turbo_gemm16::LineRun> runs;
    std::vector<uint16_t> scratch;
    VCHECK(turbo_gemm16::line_runs(p.list.data(), p.list.size(), lines, len, pitch, &runs, &scratch));
    int64_t next = 0;
    for (const auto& r : runs) {
      VCHECK(r.first == next && r.count >= 1);
      for (int64_t l = 0; l < r.count; ++l)
        VCHECK(std::memcmp(r.p + l * len, bytes.data() + (r.first + l) * pitch * 2, static_cast<size_t>(len) * 2) == 0);
      next += r.count;
    }
    VCHECK(next == lines);
    // Pieces that hold fewer bytes than the lines need.
    std::vector<Piece> short_list(p.list);
    short_list.back().len -= 1;
    if (short_list.back().len > 0) VCHECK(!turbo_gemm16::line_runs(short_list.data(), short_list.size(), lines, len, pitch, &runs, &scratch));
  }
}

VTEST(in_place_products_have_the_copying_products_bits) {
  std::mt19937_64 rng(0x42b);
  int compared = 0;
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    for (int iter = 0; iter < 160; ++iter) {
      const Fmt f = iter % 2 ? Fmt::Bf16 : Fmt::F16;
      const bool tn = (iter / 2) % 2 == 0;
      const int64_t m = 1 + static_cast<int64_t>(rng() % (iter % 5 == 0 ? 2000 : 300)), n = 1 + static_cast<int64_t>(rng() % 11),
                    k = 1 + static_cast<int64_t>(rng() % (iter % 7 == 0 ? 1500 : 400));
      const int64_t len = tn ? k : m, lines = tn ? m : k;
      const int64_t lda = len + (rng() % 4 == 0 ? static_cast<int64_t>(rng() % 33) : 0);
      std::vector<uint8_t> A(static_cast<size_t>(((lines - 1) * lda + len) * 2));
      for (size_t i = 0; i + 1 < A.size(); i += 2) {
        const uint16_t v = random16(rng, f);
        std::memcpy(A.data() + i, &v, 2);
      }
      Pieces p = cut(rng, A);   // (A now reads as the pieces do: fill bytes where a piece has none)
      std::vector<uint16_t> B(static_cast<size_t>(n * k));
      for (auto& b : B) b = random16(rng, f);
      const auto copy = [&](uint16_t* dst, int64_t first, int64_t count) {
        for (int64_t l = 0; l < count; ++l) std::memcpy(dst + l * len, A.data() + (first + l) * lda * 2, static_cast<size_t>(len) * 2);
        return true;
      };
      for (unsigned threads : {1u, 3u}) {
        std::vector<float> want(static_cast<size_t>(m * n), -1.0f), got(static_cast<size_t>(m * n), -2.0f);
        const bool ok1 = tn ? turbo_gemm16::gemm_tn(f, m, n, k, B.data(), copy, want.data(), m, t.caps, threads, pfor)
                            : turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, want.data(), m, t.caps, threads, pfor);
        const bool ok2 = tn ? turbo_gemm16::gemm_tn_view(f, m, n, k, lda, B.data(), p.list.data(), p.list.size(), got.data(), m, t.caps, threads, pfor)
                            : turbo_gemm16::gemm_nn_view(f, m, n, k, lda, B.data(), p.list.data(), p.list.size(), got.data(), m, t.caps, threads, pfor);
        VCHECK(ok1 && ok2);
        VCHECK(std::memcmp(want.data(), got.data(), want.size() * 4) == 0);
        ++compared;
      }
    }
  }
  VCHECK(compared >= 320);
}

// Round 25 (docs/ergo-prefill-r25.md): a block of rows read in place off a 64-byte boundary is multiplied from an aligned copy
// (detail::aligned_rows). The operator at every even offset class from a line (0, 2, 16, 32, 48, 62 bytes), in one piece and in 64 KiB
// pieces, on every target and on one and three threads: the bits of the copying pass, and a copy made exactly when the rows are off a line.
VTEST(rows_off_a_line_are_multiplied_from_an_aligned_copy) {
  std::mt19937_64 rng(0x425);
  int compared = 0;
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    for (Fmt f : {Fmt::Bf16, Fmt::F16}) {
      const int64_t m = 700, n = 12, k = 256;
      std::vector<uint16_t> A(static_cast<size_t>(m * k)), B(static_cast<size_t>(n * k));
      for (auto& a : A) a = random16(rng, f);
      for (auto& b : B) b = random16(rng, f);
      const auto copy = [&](uint16_t* dst, int64_t first, int64_t count) {
        std::memcpy(dst, A.data() + first * k, static_cast<size_t>(count * k) * 2);
        return true;
      };
      std::vector<float> want(static_cast<size_t>(m * n), -1.0f);
      VCHECK(turbo_gemm16::gemm_tn(f, m, n, k, B.data(), copy, want.data(), m, t.caps, 1, pfor));
      std::vector<uint8_t> store(A.size() * 2 + 256);
      const uintptr_t line = (reinterpret_cast<uintptr_t>(store.data()) + 63) & ~uintptr_t(63);
      for (size_t off : {0u, 2u, 16u, 32u, 48u, 62u})
        for (bool chunks : {false, true})
          for (unsigned threads : {1u, 3u}) {
            uint8_t* at = reinterpret_cast<uint8_t*>(line + off);
            std::memcpy(at, A.data(), A.size() * 2);
            std::vector<Piece> ps;
            for (size_t b = 0; b < A.size() * 2; b += chunks ? 65536 : A.size() * 2)
              ps.push_back({at + b, std::min<size_t>(chunks ? 65536 : A.size() * 2, A.size() * 2 - b), 0});
            std::vector<float> got(static_cast<size_t>(m * n), -2.0f);
            const uint64_t c0 = turbo_gemm16::detail::aligned_blocks().load();
            VCHECK(turbo_gemm16::gemm_tn_view(f, m, n, k, k, B.data(), ps.data(), ps.size(), got.data(), m, t.caps, threads, pfor));
            const uint64_t copies = turbo_gemm16::detail::aligned_blocks().load() - c0;
            VCHECK(std::memcmp(want.data(), got.data(), want.size() * 4) == 0);
            if (turbo_gemm16::detail::align_enabled()) VCHECK((copies > 0) == (off % 64 != 0));
            else VCHECK(copies == 0);
            ++compared;
          }
    }
  }
  std::printf("  %d products, the copying pass's bits; copies made exactly for rows off a line\n", compared);
}

VTEST(view_products_reads_through_the_runtime_view_and_declines_with_it) {
  std::mt19937_64 rng(0x42c);
  const simd::turbo::Caps& hw = simd::turbo::detect();
  if (!turbo_gemm16::available(hw)) return;
  for (int iter = 0; iter < 40; ++iter) {
    const Fmt f = iter % 2 ? Fmt::Bf16 : Fmt::F16;
    const bool tn = (iter / 2) % 2 == 0;
    const int64_t m = 1 + static_cast<int64_t>(rng() % 600), n = 1 + static_cast<int64_t>(rng() % 6), k = 1 + static_cast<int64_t>(rng() % 600);
    const int64_t len = tn ? k : m, lines = tn ? m : k, lda = len + (iter % 3 == 0 ? 5 : 0);
    std::vector<uint8_t> A(static_cast<size_t>(((lines - 1) * lda + len) * 2));
    for (size_t i = 0; i + 1 < A.size(); i += 2) {
      const uint16_t v = random16(rng, f);
      std::memcpy(A.data() + i, &v, 2);
    }
    Pieces p = cut(rng, A);
    const uintptr_t dev = 0x7000000000ull + static_cast<uintptr_t>(iter) * 0x100000000ull;
    g_ranges[dev] = &p;
    std::vector<uint16_t> B(static_cast<size_t>(n * k));
    for (auto& b : B) b = random16(rng, f);
    const auto copy = [&](uint16_t* dst, int64_t first, int64_t count) {
      for (int64_t l = 0; l < count; ++l) std::memcpy(dst + l * len, A.data() + (first + l) * lda * 2, static_cast<size_t>(len) * 2);
      return true;
    };
    std::vector<float> want(static_cast<size_t>(m * n)), got(static_cast<size_t>(m * n));
    VCHECK(tn ? turbo_gemm16::gemm_tn(f, m, n, k, B.data(), copy, want.data(), m, hw, 2, pfor)
              : turbo_gemm16::gemm_nn(f, m, n, k, B.data(), copy, want.data(), m, hw, 2, pfor));
    g_decline = false;
    VCHECK(turbo_gemm16::view_products(tn, f, m, n, k, lda, reinterpret_cast<const void*>(dev), B.data(), got.data(), 2, pfor));
    VCHECK(std::memcmp(want.data(), got.data(), want.size() * 4) == 0);
    // The view declines (a range the runtime will not show in place): nothing done, the caller copies.
    g_decline = true;
    std::vector<float> untouched(got.size(), 7.0f), keep = untouched;
    VCHECK(!turbo_gemm16::view_products(tn, f, m, n, k, lda, reinterpret_cast<const void*>(dev), B.data(), untouched.data(), 2, pfor));
    VCHECK(untouched == keep);
    g_decline = false;
    // A pitch narrower than a line is not a layout.
    VCHECK(!turbo_gemm16::view_products(tn, f, m, n, k, len - 1, reinterpret_cast<const void*>(dev), B.data(), got.data(), 2, pfor) || len == 1);
    g_ranges.erase(dev);
  }
}

VTEST_MAIN
