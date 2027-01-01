// CPU turbo, the matrix-vector product read in place and on several host threads (include/vgpu/simd/turbo_gemv_mt.hpp, MemoryManager::view_run;
// patch 0024, docs/ergo-mt.md).
//
// What is held here:
//  * gemv_view gives the bits gemv_rows (patch 0021) gives, at every dispatch target the host can run, for bf16 and f16, at 1, 2, 3, 8 and 16
//    threads, for a matrix cut into pieces anywhere (in the middle of a row, in the middle of an element), with pieces that have no bytes of
//    their own (zero and one repeated byte), with a leading dimension larger than k, and from an odd address;
//  * it refuses a view that is shorter than the matrix, and a host with no function;
//  * the pool calls the body on the caller, lets several callers in at once (the second runs on its own thread), and every piece of work is
//    done exactly once;
//  * MemoryManager::view_run describes the bytes read() copies (real, uniform and untouched chunks, any offset and length), and declines
//    what read() could answer differently: an armed fault (copies, loads), a host mapping in reach, a trial, a range that is not inside one
//    allocation.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/memory.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv.hpp"
#include "vgpu/simd/turbo_gemv_mt.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemv::Fmt;
using turbo_gemv::Piece;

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

uint16_t enc(Fmt f, float v) { return f == Fmt::Bf16 ? simd::f32_to_bf16_bits(v) : simd::f32_to_f16_bits(v); }

// The bytes of a matrix cut into pieces, each piece's bytes in an allocation of its own (exactly as long as the piece, so a read past a
// piece's end is outside it), or no bytes at all where the whole piece is one byte value and `fills` says to use that.
struct Cut {
  std::vector<std::unique_ptr<uint8_t[]>> own;
  std::vector<Piece> pieces;
  Cut(const std::vector<uint8_t>& bytes, const std::vector<size_t>& cuts, bool fills, bool odd) {
    size_t at = 0;
    for (size_t i = 0; i <= cuts.size(); ++i) {
      const size_t end = i < cuts.size() ? cuts[i] : bytes.size();
      const size_t n = end - at;
      bool uniform = fills && n > 0;
      for (size_t j = 1; uniform && j < n; ++j) uniform = bytes[at + j] == bytes[at];
      if (uniform) {
        pieces.push_back({nullptr, n, bytes[at]});
      } else {
        own.emplace_back(new uint8_t[n + 1]);
        uint8_t* p = own.back().get() + (odd ? 1 : 0);   // (new[] is aligned: + 1 is an odd address)
        if (n) std::memcpy(p, bytes.data() + at, n);
        pieces.push_back({p, n, 0});
      }
      at = end;
    }
  }
};

}  // namespace

VTEST(the_view_gives_the_bits_of_the_copying_pass_for_any_pieces_and_any_thread_count) {
  std::mt19937 rng(24);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  struct Shape {
    int64_t m, k, lda;
  };
  const std::vector<Shape> shapes = {{1, 1, 1},     {3, 7, 7},      {5, 33, 33},    {9, 129, 129},  {64, 257, 257},   {40, 4096, 4096},
                                     {700, 512, 512}, {9, 300, 512},  {33, 100, 101}, {130, 1000, 1024}, {2048, 96, 96}, {17, 4100, 4100}};
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  skipped: target %s (not on this host)\n", t.name);
      continue;
    }
    size_t n = 0;
    for (Fmt f : {Fmt::Bf16, Fmt::F16})
      for (const Shape& s : shapes) {
        // A matrix with a zero stretch and a stretch of one repeated byte (rows 2.. of the second quarter), so some pieces have no bytes.
        const size_t total = (size_t(s.m - 1) * s.lda + s.k) * 2;
        std::vector<uint8_t> bytes(total);
        std::vector<uint16_t> A(total / 2), x(size_t(s.k));
        for (auto& a : A) a = enc(f, u(rng) * 3.f);
        for (size_t i = A.size() / 4; i < A.size() / 2; ++i) A[i] = (i < A.size() * 3 / 8) ? 0 : 0x3e3e;
        if (s.m > 2) A[size_t(1) * s.lda] = f == Fmt::Bf16 ? 0x7fc0 : 0x7e00;   // a NaN row
        for (auto& v : x) v = enc(f, u(rng) * 2.f);
        std::memcpy(bytes.data(), A.data(), total);
        // The reference: the copying pass of patch 0021 on one thread.
        std::vector<float> want(size_t(s.m), -1.f);
        const auto copy = [&](uint16_t* dst, int64_t r0, int64_t nr) {
          for (int64_t r = 0; r < nr; ++r) std::memcpy(dst + size_t(r) * s.k, A.data() + size_t(r0 + r) * s.lda, size_t(s.k) * 2);
          return true;
        };
        VCHECK(turbo_gemv::gemv_rows(f, s.m, s.k, x.data(), copy, want.data(), t.caps));
        for (int layout = 0; layout < 6; ++layout) {
          std::vector<size_t> cuts;
          if (layout == 1) {   // chunks of 64 KiB from an offset inside a chunk, as device memory gives them
            for (size_t c = 65536 - 4096 - 256; c < total; c += 65536) cuts.push_back(c);
          } else if (layout == 2) {   // exactly on rows
            for (int64_t r = 1; r < s.m; r += 3) cuts.push_back(size_t(r) * s.lda * 2);
          } else if (layout >= 3) {   // anywhere, odd offsets and empty pieces included
            const int ncuts = 1 + int(rng() % 9);
            for (int i = 0; i < ncuts; ++i) cuts.push_back(size_t(rng() % (total + 1)));
            std::sort(cuts.begin(), cuts.end());
          }
          const Cut cut(bytes, cuts, /*fills=*/layout != 3, /*odd=*/layout == 5);
          for (unsigned threads : {1u, 2u, 3u, 8u, 16u}) {
            std::vector<float> got(size_t(s.m), -2.f);
            VCHECK(turbo_gemv::gemv_view(f, s.m, s.k, s.lda, x.data(), cut.pieces.data(), cut.pieces.size(), got.data(), t.caps, threads));
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0)
              throw vtest::Failure(std::string(t.name) + (f == Fmt::Bf16 ? " bf16" : " f16") + " m=" + std::to_string(s.m) + " k=" + std::to_string(s.k) +
                                   " lda=" + std::to_string(s.lda) + " layout " + std::to_string(layout) + " threads " + std::to_string(threads) +
                                   ": the view's bits differ from the copying pass");
            ++n;
          }
        }
      }
    std::printf("  %s: %zu products, every bit as the copying pass\n", t.name, n);
  }
}

VTEST(the_view_refuses_what_it_cannot_serve) {
  const simd::turbo::Caps hw = simd::turbo::detect_hardware();
  std::vector<uint16_t> A(4 * 64, 0x3f80), x(64, 0x3f80);
  std::vector<float> out(4);
  Piece whole{reinterpret_cast<const uint8_t*>(A.data()), A.size() * 2, 0};
  simd::turbo::Caps none{};
  VCHECK(!turbo_gemv::gemv_view(Fmt::Bf16, 4, 64, 64, x.data(), &whole, 1, out.data(), none, 4));
  if (!(hw.avx2 && hw.fma && hw.f16c)) return;
  VCHECK(turbo_gemv::gemv_view(Fmt::Bf16, 4, 64, 64, x.data(), &whole, 1, out.data(), hw, 4));
  for (float v : out) VCHECK(v == 64.f);
  Piece shorter{whole.host, whole.len - 2, 0};
  VCHECK(!turbo_gemv::gemv_view(Fmt::Bf16, 4, 64, 64, x.data(), &shorter, 1, out.data(), hw, 4));
  VCHECK(!turbo_gemv::gemv_view(Fmt::Bf16, 4, 64, 63, x.data(), &whole, 1, out.data(), hw, 4));   // lda < k
  VCHECK(!turbo_gemv::gemv_view(Fmt::Bf16, 0, 64, 64, x.data(), &whole, 1, out.data(), hw, 4));
  VCHECK(!turbo_gemv::gemv_view(Fmt::Bf16, 4, 64, 64, x.data(), nullptr, 0, out.data(), hw, 4));
}

VTEST(the_pool_does_every_piece_of_work_once_whoever_calls) {
  turbo_gemv::Pool& pool = turbo_gemv::Pool::instance();
  // One caller, several sizes: the body is a claim loop, every index claimed once.
  for (unsigned n : {1u, 2u, 5u, 16u})
    for (int rep = 0; rep < 200; ++rep) {
      constexpr int kItems = 97;
      std::atomic<int> next{0};
      std::atomic<int> done[kItems] = {};
      std::atomic<int> calls{0};
      pool.run(n, [&] {
        calls.fetch_add(1);
        for (;;) {
          const int i = next.fetch_add(1);
          if (i >= kItems) break;
          done[i].fetch_add(1);
        }
      });
      VCHECK(calls.load() >= 1 && calls.load() <= int(n));
      for (auto& d : done) VCHECK(d.load() == 1);
    }
  VCHECK(pool.threads() <= 15);   // (the largest request was 16: the caller and fifteen)
  // Four callers at once: each one's work is done once and each returns; a caller that finds the pool taken runs alone.
  std::vector<std::thread> callers;
  std::atomic<int> bad{0};
  for (int c = 0; c < 4; ++c)
    callers.emplace_back([&] {
      for (int rep = 0; rep < 300; ++rep) {
        constexpr int kItems = 61;
        std::atomic<int> next{0};
        std::atomic<int> done[kItems] = {};
        pool.run(8, [&] {
          for (;;) {
            const int i = next.fetch_add(1);
            if (i >= kItems) break;
            done[i].fetch_add(1);
          }
        });
        for (auto& d : done)
          if (d.load() != 1) bad.fetch_add(1);
      }
    });
  for (auto& t : callers) t.join();
  VCHECK(bad.load() == 0);
}

namespace {
struct Faults : MemoryManager::AccessFault {
  uint64_t copies = 0, loads = 0;
  Faults() {
    copy_pending = &copies;
    load_pending = &loads;
  }
  uint64_t on_load(uint64_t, uint32_t, uint64_t value) override { return value; }
  uint64_t on_store(uint64_t, uint32_t, uint64_t value) override { return value; }
  uint64_t on_shared_load(uint64_t, uint32_t, uint64_t value) override { return value; }
  void on_read(uint64_t, uint8_t*, uint64_t) override {}
  uint64_t on_alu(uint64_t value, uint32_t) override { return value; }
  void on_copy(uint64_t, uint8_t*, uint64_t) override {}
};

// Whether the pieces are the bytes read() gives for the range, and are cut as the chunks are.
bool same_as_read(const MemoryManager& mm, uint64_t addr, uint64_t len, const std::vector<MemoryManager::ViewPiece>& ps) {
  std::vector<uint8_t> want(len), got;
  mm.read(addr, want.data(), len);
  for (const auto& p : ps) {
    if (p.len == 0 || p.len > kChunkSize) return false;
    if (p.host) got.insert(got.end(), p.host, p.host + p.len);
    else got.insert(got.end(), p.len, p.fill);
  }
  return got == want;
}
}  // namespace

VTEST(a_view_of_device_memory_is_the_bytes_a_read_copies_and_is_declined_where_a_read_could_differ) {
  constexpr uint64_t kChunks = 8, kTotal = kChunks * kChunkSize - 100;
  MemoryManager mm{1ull << 28};
  const uint64_t before = mm.alloc(3000);
  const uint64_t p = mm.alloc(kTotal);
  std::mt19937_64 rng(0x24);
  std::vector<uint8_t> bytes(kChunkSize);
  const uint8_t pat[2] = {0x5A, 0xC3};
  for (uint64_t c = 0; c < kChunks; ++c) {
    // chunks 0, 3, 6 and 7 real; 1 and 4 uniform; 2 and 5 untouched
    if (c == 0 || c == 3 || c == 6 || c == 7) {
      for (auto& b : bytes) b = static_cast<uint8_t>(rng());
      mm.write(p + c * kChunkSize, bytes.data(), c == kChunks - 1 ? kChunkSize - 100 : kChunkSize);
    } else if (c == 1 || c == 4) {
      mm.fill(p + c * kChunkSize, &pat[c == 1 ? 0 : 1], 1, kChunkSize);
    }
  }
  std::vector<MemoryManager::ViewPiece> ps;
  VCHECK(mm.view_run(p, kTotal, &ps));
  VCHECK(ps.size() == kChunks && same_as_read(mm, p, kTotal, ps));
  VCHECK(ps[0].host && !ps[1].host && ps[1].fill == 0x5A && !ps[2].host && ps[2].fill == 0 && ps[3].host && !ps[4].host && ps[4].fill == 0xC3);
  for (int i = 0; i < 2000; ++i) {
    const uint64_t off = rng() % kTotal, len = 1 + rng() % std::min<uint64_t>(kTotal - off, i % 2 ? 3 * kChunkSize : 300);
    VCHECK(mm.view_run(p + off, len, &ps));
    VCHECK(same_as_read(mm, p + off, len, ps));
  }
  // A write after the view is seen through it (the pieces are the memory, not a copy), in a chunk that was real when the view was taken.
  VCHECK(mm.view_run(p + 3 * kChunkSize + 8, 16, &ps) && ps.size() == 1 && ps[0].host);
  mm.store_scalar(p + 3 * kChunkSize + 8, 8, 0x1122334455667788ull);
  uint64_t seen = 0;
  std::memcpy(&seen, ps[0].host, 8);
  VCHECK(seen == 0x1122334455667788ull);

  // Declined, nothing written to the vector: nothing to view, past the end, across two allocations, below the base, freed.
  const std::vector<MemoryManager::ViewPiece> mark = {{nullptr, 77, 7}};
  const auto declined = [&](const MemoryManager& m, uint64_t addr, uint64_t len) {
    ps = mark;
    return !m.view_run(addr, len, &ps) && ps.size() == 1 && ps[0].len == 77;
  };
  VCHECK(declined(mm, p, 0));
  VCHECK(declined(mm, p, kTotal + 1));
  VCHECK(declined(mm, p + kTotal - 4, 8));
  VCHECK(declined(mm, before, 3000 + 512));
  VCHECK(declined(mm, p - 8, 16));
  VCHECK(!mm.view_run(p, 16, nullptr));
  {
    const uint64_t q = mm.alloc(4096);
    VCHECK(mm.view_run(q, 4096, &ps));
    mm.free(q);
    VCHECK(declined(mm, q, 4096));
  }
  // An armed fault on copies or on loads: read() applies the first, and the second means every access is the hook's to see.
  {
    Faults fault;
    mm.set_access_fault(&fault);
    VCHECK(mm.view_run(p, 4096, &ps));   // attached and not armed: taken
    fault.copies = 1;
    VCHECK(declined(mm, p, 4096));
    fault.copies = 0;
    fault.loads = 1;
    VCHECK(declined(mm, p, 4096));
    mm.set_access_fault(nullptr);
  }
  // A host buffer mapped in reach of the range's start or end.
  {
    void* host = std::aligned_alloc(4096, 4096);
    std::memset(host, 0x33, 4096);
    mm.map_host(p + 3 * kChunkSize, host, 4096);
    VCHECK(declined(mm, p + 3 * kChunkSize, 64));
    VCHECK(declined(mm, p + 3 * kChunkSize - 64, 128));
    mm.unmap_host(p + 3 * kChunkSize);
    std::free(host);
  }
  // A trial in progress (exact threads): its reads are noted one by one, which a view cannot do.
  {
    MemoryManager m2{1ull << 28};
    const uint64_t q = m2.alloc(4 * kChunkSize);
    m2.store_scalar(q + 64, 4, 7);
    VCHECK(m2.view_run(q, 4096, &ps));
    m2.spec_begin(2);
    m2.spec_enter(0);
    m2.spec_block(0);
    const bool d = declined(m2, q, 4096);
    m2.spec_leave();
    m2.spec_end();
    VCHECK(d);
  }
}

VTEST_MAIN
