// The question the SASS tier's global memory handlers ask of a warp's address rows (vgpu/exec/sass_mem_rows.hpp), against the lane-by-lane code
// it replaced:
//  * global_run: whether the lanes of a contiguous mask are on consecutive elements, and the first lane's address, for a base that is a pair of
//    rows, a single row or none, any added offset (carries from the low half into the high one among them), element sizes 1 to 16, and rows
//    that are a run, a run with one lane off by a single bit, or random;
#include <algorithm>
#include <cstdint>
#include <random>

#include "vgpu/exec/mem_counters.hpp"
#include "vgpu/exec/sass_mem_rows.hpp"
#include "vgpu/simd/simd.hpp"
#include "vtest.hpp"

namespace sm = vgpu::exec::sassmem;
namespace simd = vgpu::simd;

namespace {

uint64_t lane_address(const uint32_t* lo, const uint32_t* hi, uint64_t add, unsigned l) {
  if (!lo) return add;
  return (hi ? (static_cast<uint64_t>(hi[l]) << 32) | lo[l] : uint64_t{lo[l]}) + add;
}

}  // namespace

VTEST(global_run_agrees_with_the_lane_loop) {
  std::mt19937_64 rng(5);
  unsigned runs = 0, nonruns = 0;
  for (int round = 0; round < 200000; ++round) {
    uint32_t lo[32], hi[32];
    const unsigned bytes = 1u << (rng() % 5);
    const unsigned kind = rng() % 6;   // 0 pair, 1 pair with a run, 2 row, 3 row with a run, 4 none, 5 run through a carry
    const bool pair = kind == 0 || kind == 1 || kind >= 5;
    const bool run = kind == 1 || kind == 3 || kind >= 5;
    const uint64_t add = pair && rng() % 3 == 0 ? rng() : rng() % 4096;
    uint64_t start = !pair ? add + rng() % 1000000 : rng() % 3 == 0 ? rng() : 0x7f0000000000ull + (rng() & 0xffffff);
    if (kind == 5) start = 0xfffffff0ull - (rng() % 8) * bytes + (rng() % 2 ? 0 : uint64_t{1} << 32);
    for (unsigned l = 0; l < 32; ++l) {
      uint64_t a = run ? start + uint64_t{l} * bytes - add : rng();
      if (!pair) a = static_cast<uint32_t>(a);
      lo[l] = static_cast<uint32_t>(a);
      hi[l] = static_cast<uint32_t>(a >> 32);
    }
    // A mask of consecutive lanes (a full warp half the time), and sometimes one lane's address a bit off.
    unsigned first = 0, count = 32;
    if (rng() % 2) {
      first = rng() % 32;
      count = 1 + rng() % (32 - first);
    }
    if (run && rng() % 3 == 0) {
      const unsigned l = first + rng() % count;
      (pair && rng() % 2 ? hi : lo)[l] ^= 1u << (rng() % 32);
    }
    const uint32_t* plo = kind == 4 ? nullptr : lo;
    const uint32_t* phi = pair ? hi : nullptr;
    uint64_t want_g0 = lane_address(plo, phi, add, first), differ = 0;
    for (unsigned i = 0; i < count; ++i) differ |= lane_address(plo, phi, add, first + i) ^ (want_g0 + uint64_t{i} * bytes);
    uint64_t g0 = 0;
    VCHECK_EQ(sm::global_run(plo, phi, add, first, count, bytes, g0), differ == 0);
    VCHECK_EQ(g0, want_g0);
    (differ == 0 ? runs : nonruns) += 1;
  }
  VCHECK(runs > 20000 && nonruns > 20000);
}

VTEST(full_warp_addresses_are_the_lane_loops_and_find_a_lane_in_the_window) {
  std::mt19937_64 rng(11);
  constexpr uint64_t kWindow = 0x6ff9'0000'0000ull, kSpan = uint64_t{1} << 32;
  unsigned inside = 0, outside = 0, edges = 0;
  for (int round = 0; round < 100000; ++round) {
    uint32_t lo[32], hi[32];
    const unsigned kind = rng() % 3;   // a pair of rows, a row, none
    const uint64_t add = rng() % 2 ? rng() % 4096 : rng();
    // Most warps far from the window; some with a lane (or all) in it, at its first byte, its last, and one before and after.
    const unsigned where = rng() % 6;   // 0..2 far, 3 in, 4 on the edges, 5 near the edges
    for (unsigned l = 0; l < 32; ++l) {
      uint64_t a = rng();
      if (kind == 1) a = static_cast<uint32_t>(a);
      if (where == 3 && (l == 0 || rng() % 4 == 0)) a = kWindow + rng() % kSpan - add;
      if (where >= 4 && l == rng() % 32) {
        static const int64_t d[] = {0, -1, 1, static_cast<int64_t>(kSpan) - 1, static_cast<int64_t>(kSpan), static_cast<int64_t>(kSpan) + 1};
        a = kWindow + static_cast<uint64_t>(d[rng() % 6]) - add;
      }
      if (kind == 1 && where == 3) a = static_cast<uint32_t>(a);
      lo[l] = static_cast<uint32_t>(a);
      hi[l] = static_cast<uint32_t>(a >> 32);
    }
    const uint32_t* plo = kind == 2 ? nullptr : lo;
    const uint32_t* phi = kind == 0 ? hi : nullptr;
    uint64_t got[32];
    const uint64_t nearest = sm::full_warp_addresses(plo, phi, add, kWindow, got);
    bool any_in = false;
    for (unsigned l = 0; l < 32; ++l) {
      const uint64_t want = lane_address(plo, phi, add, l);
      VCHECK_EQ(got[l], want);
      any_in |= want >= kWindow && want < kWindow + kSpan;
      edges += want == kWindow || want == kWindow + kSpan - 1 || want == kWindow - 1 || want == kWindow + kSpan;
    }
    VCHECK_EQ(nearest < kSpan, any_in);
    (any_in ? inside : outside) += 1;
  }
  VCHECK(inside > 5000 && outside > 10000 && edges > 1000);
}

VTEST(a_window_that_is_not_on_a_4_gib_boundary_takes_the_scalar_distance) {
  // The vector pass compares high words and so needs a window on a multiple of 4 GiB; any other window is the scalar loop, whose answer is
  // the smallest distance above the window (below 2^32 when a lane is in it).
  std::mt19937_64 rng(23);
  unsigned inside = 0, outside = 0;
  for (int round = 0; round < 50000; ++round) {
    const uint64_t window = (rng() % 8 + 1) * (uint64_t{1} << 32) + (rng() % 2 ? rng() % (uint64_t{1} << 32) : 0x1000);
    uint32_t lo[32], hi[32];
    const unsigned near_lane = rng() % 2 ? rng() % 32 : 32;   // half the warps have one lane within 2 GiB of the window's ends
    for (unsigned l = 0; l < 32; ++l) {
      uint64_t a = l != near_lane ? rng() : window + rng() % (uint64_t{1} << 33) - (uint64_t{1} << 31);
      lo[l] = static_cast<uint32_t>(a);
      hi[l] = static_cast<uint32_t>(a >> 32);
    }
    uint64_t got[32];
    const uint64_t nearest = sm::full_warp_addresses(lo, hi, 0, window, got);
    bool any_in = false;
    for (unsigned l = 0; l < 32; ++l) {
      VCHECK_EQ(got[l], lane_address(lo, hi, 0, l));
      any_in |= got[l] - window < (uint64_t{1} << 32);
    }
    VCHECK_EQ(nearest < (uint64_t{1} << 32), any_in);
    (any_in ? inside : outside) += 1;
  }
  VCHECK(inside > 5000 && outside > 5000);
}

VTEST(a_lane_in_the_window_is_found_in_every_position_and_by_its_high_word_alone) {
  // One lane in the constant window, at each lane number, with the low word anything (the vector compare looks at the high word only), and
  // every other lane a word away from it in the high half; and none.
  constexpr uint64_t kWindow = 0x6ff9'0000'0000ull;
  std::mt19937_64 rng(31);
  for (unsigned at = 0; at < 32; ++at)
    for (int round = 0; round < 200; ++round) {
      uint32_t lo[32], hi[32];
      for (unsigned l = 0; l < 32; ++l) {
        lo[l] = static_cast<uint32_t>(rng());
        hi[l] = static_cast<uint32_t>(kWindow >> 32) + 1 + static_cast<uint32_t>(rng() % 3);   // just above the window
        if (rng() % 3 == 0) hi[l] = static_cast<uint32_t>(kWindow >> 32) - 1 - static_cast<uint32_t>(rng() % 3);   // or just below
      }
      uint64_t got[32];
      VCHECK(sm::full_warp_addresses(lo, hi, 0, kWindow, got) >= (uint64_t{1} << 32));
      hi[at] = static_cast<uint32_t>(kWindow >> 32);
      VCHECK(sm::full_warp_addresses(lo, hi, 0, kWindow, got) < (uint64_t{1} << 32));
      // the same lane found through the added offset's carry: the pair is just below the window and `add` lifts it in
      for (unsigned l = 0; l < 32; ++l) lo[l] = 0;   // (no other lane carries into the window)
      hi[at] = static_cast<uint32_t>(kWindow >> 32) - 1;
      lo[at] = 0xfffffff0u;
      VCHECK(sm::full_warp_addresses(lo, hi, 0x20, kWindow, got) < (uint64_t{1} << 32));
      VCHECK(sm::full_warp_addresses(lo, hi, 0x10, kWindow, got) < (uint64_t{1} << 32));   // (to the window's first byte exactly)
      VCHECK(sm::full_warp_addresses(lo, hi, 0xf, kWindow, got) >= (uint64_t{1} << 32));   // (one byte short)
    }
}

VTEST(full_warp_store_values_are_the_lane_loop) {
  std::mt19937_64 rng(41);
  const unsigned sizes[] = {1, 2, 4, 8};
  for (int round = 0; round < 20000; ++round) {
    uint32_t rows[64];
    for (uint32_t& w : rows) w = static_cast<uint32_t>(rng());
    for (unsigned bytes : sizes) {
      uint64_t got[32], want[32];
      std::fill(got, got + 32, 0x5a5a5a5a5a5a5a5aull);
      sm::full_warp_store_values(rows, bytes, got);
      for (unsigned l = 0; l < 32; ++l) {
        const uint32_t v0 = rows[l], v1 = bytes == 8 ? rows[32 + l] : 0u;
        want[l] = bytes == 8 ? (static_cast<uint64_t>(v1) << 32 | v0) : bytes == 4 ? v0 : (v0 & ((1u << (8 * bytes)) - 1));
        VCHECK_EQ(got[l], want[l]);
      }
    }
  }
  uint64_t z[32];
  std::fill(z, z + 32, 7);
  sm::full_warp_store_values(nullptr, 4, z);   // RZ stores zeros
  for (unsigned l = 0; l < 32; ++l) VCHECK_EQ(z[l], 0u);
}

// The AVX2 kernel behind the tier's full-warp global access (simd::warp_rows_kernel; null on a host or at a VGPU_SIMD level without AVX2, where the scalar
// full_warp_addresses is all there is and the VGPU_SIMD=base twin of this test runs only the checks that do not need it): the addresses, the first
// lane's, the stride of the first two, whether a lane is in the window and whether all lanes are on the stride, against the lane definitions, over the
// shapes a warp's addresses come in -- every lane the same, a stride, a carry out of the low half, a wrap of the 64-bit sum -- and a lane moved off the
// stride by one bit or into the window alone. And the sectors of such a warp from (a0, stride) against the lane-walking count of its addresses.
VTEST(warp_rows_kernel_shapes) {
  constexpr uint64_t kWindow = 0x6ff9'0000'0000ull, kSpan = uint64_t{1} << 32;
  const uint64_t adds[] = {0, 1, 0xffff'ffffull, 0x1'0000'0000ull, ~uint64_t{0}, ~uint64_t{0} - 7, 0x8000'0000'0000'0000ull, kWindow};
  const uint64_t bases[] = {0, 0xffff'ffe0ull, 0xffff'ffffull, 0x7f00'0000'0000ull, kWindow - 4, kWindow - 1, kWindow, kWindow + kSpan - 1,
                            kWindow + kSpan, ~uint64_t{0} - 100, 0xffff'ffff'ffff'ff00ull, 0x7fff'ffff'fff0ull};
  const int64_t strides[] = {0, 1, 4, 8, 16, 32, 33, 128, 1000, 0x1000'0000, -4, -32, -1000, int64_t{1} << 32, -(int64_t{1} << 32), (int64_t{1} << 32) + 32};
  const simd::WarpRowsFn kernel = simd::warp_rows_kernel();
  unsigned prog = 0, off = 0, inw = 0, counted = 0, declined = 0;
  for (uint64_t add : adds)
    for (uint64_t base : bases)
      for (int64_t stride : strides)
        for (unsigned kind = 0; kind < 3; ++kind)
          for (unsigned lone = 0; lone < 34; ++lone) {   // lone: 32 none, 33 a bit flipped in a lane, else a lane moved into the window alone
            uint32_t lo[32], hi[32];
            for (unsigned l = 0; l < 32; ++l) {
              uint64_t a = base + uint64_t{l} * static_cast<uint64_t>(stride) - add;
              if (lone < 32 && l == lone) a = kWindow + 5 - add;
              if (lone == 33 && l == 19) a ^= uint64_t{1} << (l % 40);
              if (kind == 1) a = static_cast<uint32_t>(a);
              lo[l] = static_cast<uint32_t>(a);
              hi[l] = static_cast<uint32_t>(a >> 32);
            }
            const uint32_t* plo = kind == 2 ? nullptr : lo;
            const uint32_t* phi = kind == 0 ? hi : nullptr;
            uint64_t ref[32];
            bool want_in = false, want_prog = true;
            for (unsigned l = 0; l < 32; ++l) {
              ref[l] = lane_address(plo, phi, add, l);
              want_in |= ref[l] - kWindow < kSpan;
            }
            const uint64_t want_stride = ref[1] - ref[0];
            for (unsigned l = 0; l < 32; ++l) want_prog &= ref[l] == ref[0] + uint64_t{l} * want_stride;
            if (kernel) {
              uint64_t got[32];
              simd::WarpRowsInfo ri{};
              kernel(plo, phi, add, kWindow, got, ri);
              for (unsigned l = 0; l < 32; ++l) VCHECK_EQ(got[l], ref[l]);
              VCHECK_EQ(ri.a0, ref[0]);
              VCHECK_EQ(ri.stride, want_stride);
              VCHECK_EQ(ri.in_window, want_in);
              VCHECK_EQ(ri.progression, want_prog);
              (want_prog ? prog : off) += 1;
              inw += want_in;
            }
            if (want_prog) {   // the closed form of the progression against the count of its addresses, whenever it answers
              for (unsigned bytes : {1u, 2u, 4u, 8u}) {
                uint64_t d;
                if (vgpu::exec::memcount::detail::full_warp_progression_sectors(ref[0], want_stride, bytes, d)) {
                  VCHECK_EQ(d, vgpu::exec::memcount::distinct_sectors_uncapped(ref, 0xffffffffu, 32, bytes));
                  ++counted;
                } else {
                  ++declined;
                }
              }
            }
          }
  if (simd::level() == simd::Level::Avx2) VCHECK(kernel != nullptr);   // (the kernel is there wherever the host and VGPU_SIMD have AVX2)
  if (kernel) VCHECK(prog > 1000 && off > 1000 && inw > 500);
  VCHECK(counted > 1000 && declined > 100);
}

// simd::warp_run_kernel: whether the 32 lanes' base rows are on consecutive elements of 1, 2, 4 or 8 bytes (or, with a width of 0, all on one address), without making the addresses. Held to the
// definition on the rows (lane l's pair is lane 0's plus l * bytes, modulo 2^64) over: runs that start anywhere in the low word (so that the carry into
// the high word happens at every lane, and at none), runs whose high word is all ones (the wrap of the 64-bit sum), rows with no high row (a carry then
// makes the pair differ from the run, which would have a high word of one), and one lane off by a single bit of either word, by a whole element, or
// by the carry alone (the high word left where it was before the wrap). The run test of h_global is this answer plus lane 0's address.
VTEST(warp_run_kernel_is_the_definition) {
  const simd::WarpRunFn kernel = simd::warp_run_kernel();
  if (simd::level() == simd::Level::Avx2) VCHECK(kernel != nullptr);
  if (!kernel) return;
  std::mt19937_64 rng(77);
  unsigned runs = 0, nonruns = 0, carried = 0;
  const auto definition = [](const uint32_t* lo, const uint32_t* hi, unsigned bytes) {
    const auto pair = [&](unsigned l) { return hi ? (static_cast<uint64_t>(hi[l]) << 32) | lo[l] : uint64_t{lo[l]}; };
    for (unsigned l = 0; l < 32; ++l)
      if (pair(l) != pair(0) + uint64_t{l} * bytes) return false;
    return true;
  };
  for (int round = 0; round < 400000; ++round) {
    uint32_t lo[32], hi[32];
    const unsigned bytes = rng() % 6 == 0 ? 0u : 1u << (rng() % 4);   // (0: every lane the same address)
    const bool pair = rng() % 4 != 0;
    // The first lane: a low word within a warp's reach of 2^32 (every lane at which the carry starts), at zero, at all ones, or anywhere.
    uint64_t start = rng();
    switch (rng() % 5) {
      case 0: start = (start & ~uint64_t{0xffff'ffff}) | (0x1'0000'0000ull - (rng() % 260)); break;
      case 1: start = (start & ~uint64_t{0xffff'ffff}) | (rng() % 260); break;
      case 2: start = ~uint64_t{0} - (rng() % 260); break;   // wraps the 64-bit sum
      case 3: start = rng() % 3 == 0 ? 0 : start & 0xffff'ffffull; break;
      default: break;
    }
    if (!pair) start &= 0xffff'ffffull;
    for (unsigned l = 0; l < 32; ++l) {
      const uint64_t a = start + uint64_t{l} * bytes;
      lo[l] = static_cast<uint32_t>(a);
      hi[l] = pair ? static_cast<uint32_t>(a >> 32) : 0u;
    }
    carried += pair && hi[31] != hi[0];
    switch (rng() % 6) {   // most rows stay runs; the rest are a lane off
      case 0: lo[rng() % 32] ^= 1u << (rng() % 32); break;
      case 1: if (pair) hi[rng() % 32] ^= 1u << (rng() % 32); break;
      case 2: lo[rng() % 32] += bytes; break;
      case 3: { const unsigned l = rng() % 32; hi[l] = pair ? hi[l] - 1 : hi[l]; break; }   // the carry's high word one short (or one over)
      case 4: { const unsigned l = rng() % 32; if (pair) hi[l] += 1; break; }
      default: break;
    }
    const bool want = definition(lo, pair ? hi : nullptr, bytes);
    VCHECK_EQ(kernel(lo, pair ? hi : nullptr, bytes), want);
    (want ? runs : nonruns) += 1;
  }
  VCHECK(runs > 50000 && nonruns > 50000 && carried > 20000);
  // A row of zeros is no run of any width, and it is one address.
  uint32_t zero[32] = {};
  for (unsigned bytes : {1u, 2u, 4u, 8u}) VCHECK(!kernel(zero, zero, bytes));
  VCHECK(kernel(zero, zero, 0) && kernel(zero, nullptr, 0));
}

// simd::warp_tile_kernel: whether the 32 lanes' base rows are a fragment tile (lane 4g + t at lane 0's pair + g * pitch + 4 t, pitch = lane 4's low word less lane 0's, 64 to 2^20).
// Held to the definition on the rows over tiles that start anywhere in the low word (the carry into the high word at every lane and at none), tiles whose high word is all ones, rows
// with no high row, pitches under 64, over 2^20 and not a multiple of 4 (the kernel does not judge alignment: the caller does), and one lane off by a bit of either word, by 4 bytes or
// by the carry alone.
VTEST(warp_tile_kernel_is_the_definition) {
  const simd::WarpTileFn kernel = simd::warp_tile_kernel();
  if (simd::level() == simd::Level::Avx2) VCHECK(kernel != nullptr);
  if (!kernel) return;
  std::mt19937_64 rng(4242);
  unsigned tiles = 0, nontiles = 0, carried = 0;
  const auto definition = [](const uint32_t* lo, const uint32_t* hi, uint32_t& pitch) {
    const auto pair = [&](unsigned l) { return hi ? (static_cast<uint64_t>(hi[l]) << 32) | lo[l] : uint64_t{lo[l]}; };
    pitch = lo[4] - lo[0];
    if (pitch < 64 || pitch > (1u << 20)) return false;
    for (unsigned l = 0; l < 32; ++l)
      if (pair(l) != pair(0) + uint64_t{l / 4} * pitch + 4 * (l % 4)) return false;
    return true;
  };
  for (int round = 0; round < 400000; ++round) {
    uint32_t lo[32], hi[32];
    uint64_t pitch = 64 + rng() % (rng() % 2 ? 4096 : (1u << 20) - 63);
    switch (rng() % 8) {
      case 0: pitch = rng() % 80; break;                       // too small (and zero)
      case 1: pitch = (1u << 20) + rng() % 8; break;           // past the top, and one just on it
      case 2: pitch |= 3; break;                               // not a multiple of 4
      default: break;
    }
    const bool pair = rng() % 4 != 0;
    uint64_t start = rng();
    switch (rng() % 5) {
      case 0: start = (start & ~uint64_t{0xffff'ffff}) | (0x1'0000'0000ull - (rng() % (8 * pitch + 20))); break;   // the carry starts inside the tile
      case 1: start = (start & ~uint64_t{0xffff'ffff}) | (rng() % 260); break;
      case 2: start = ~uint64_t{0} - (rng() % (8 * pitch + 20)); break;   // wraps the 64-bit sum
      case 3: start = rng() % 3 == 0 ? 0 : start & 0xffff'ffffull; break;
      default: break;
    }
    if (!pair) start &= 0xffff'ffffull;
    for (unsigned l = 0; l < 32; ++l) {
      const uint64_t a = start + uint64_t{l / 4} * pitch + 4 * (l % 4);
      lo[l] = static_cast<uint32_t>(a);
      hi[l] = pair ? static_cast<uint32_t>(a >> 32) : 0u;
    }
    carried += pair && hi[31] != hi[0];
    switch (rng() % 7) {   // most rows stay tiles; the rest are a lane off
      case 0: lo[rng() % 32] ^= 1u << (rng() % 32); break;
      case 1: if (pair) hi[rng() % 32] ^= 1u << (rng() % 32); break;
      case 2: lo[rng() % 32] += 4; break;
      case 3: { const unsigned l = rng() % 32; hi[l] = pair ? hi[l] - 1 : hi[l]; break; }
      case 4: { const unsigned l = rng() % 32; if (pair) hi[l] += 1; break; }
      case 5: { const unsigned l = 1 + rng() % 31; std::swap(lo[l], lo[l ^ 1]); break; }   // two lanes swapped (equal ones leave the tile as it is)
      default: break;
    }
    uint32_t want_pitch = 0, got_pitch = 0xdeadbeef;
    const bool want = definition(lo, pair ? hi : nullptr, want_pitch);
    VCHECK_EQ(kernel(lo, pair ? hi : nullptr, got_pitch), want);
    if (want) VCHECK_EQ(got_pitch, want_pitch);
    (want ? tiles : nontiles) += 1;
  }
  VCHECK(tiles > 50000 && nontiles > 50000 && carried > 20000);
}

VTEST_MAIN
