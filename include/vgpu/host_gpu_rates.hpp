// Round 18 (docs/card-rule.md, patch 0036): the card rule with rates measured on this machine, not written in.
//
// Patches 0029 and 0034 decided "card or host" for a product, a cuBLASLt strip of sums, an attention operation or an MXFP4 decode launch with fixed rates
// (host 1.5e9 multiply-adds a second for one row, 4e8 for several, 1e9 for MXFP4), measured on AVX2 rigs before the stack's own host paths (0024, 0027,
// 0030) made the host 10 to 300 times faster. On an AVX-512 host the same constants sent work to the card that the host did faster. Here the two sides are
// timed on this machine, on the work itself:
//
//  * A cell is (path, rows class, log2 of the work). The path is the host function that would run (the cuBLAS matrix-vector product of 0021/0024, the wide
//    product of 0027, cuBLASLt sums, attention of 0026, the MXFP4 kernel of 0030); rows: 1, 2-8, 9-64, more. Shapes of one cell take about the same time.
//  * Each side keeps its last three times per unit of work; the cell's estimate is their median (one slow first call does not decide).
//  * The host is tried first (kHostProbes calls), because the host is what turbo does without a card, so a cell the card never wins costs nothing extra.
//    Then the card is tried (kCardProbes calls) unless the host's time is already under what a card call costs at the least (kCardFloorS), or the bytes the
//    call would copy to the card take longer than the host's time by themselves (the probe waits for a call that finds them there). After that the
//    faster side by its estimate (the card's with the bytes it must be sent now), and every kReexplore calls of a cell the other side once again, so a
//    side that got faster (weights that came to sit in a cache, a card that warmed up) is seen.
//  * The card's time is the launch, the wait and the copy back; the copy to the card is not in it (it depends on what the card already holds) and is added
//    at the decision from the bytes to move and the measured copy rate. Bytes the card never held count at 1 / reuse, as in 0029, and are copied only
//    once the host has spent on the cell what the full copy costs (rent or buy).
//
// No driver here: unit tested (tests/unit/test_turbo_card_rates.cpp). VGPU_HOST_GPU_RATES=0 gives back the fixed rules of 0029 and 0034.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vgpu::hostgpu {

enum class RatePath : uint8_t { Gemv = 0, Wide = 1, Sums = 2, Sdpa = 3, Fp4 = 4 };
inline constexpr int kRatePaths = 5;
inline constexpr int kRateRows = 4;
inline constexpr int kRateBuckets = 48;
inline constexpr int kHostProbes = 2;
inline constexpr int kCardProbes = 2;
inline constexpr uint32_t kReexplore = 256;
inline constexpr double kCardFloorS = 20e-6;   // no call to the card returns sooner than this (a launch, a wait and a copy back: 27 us and more were measured)

inline const char* rate_path_name(RatePath p) {
  static const char* const n[kRatePaths] = {"gemv", "wide", "sums", "sdpa", "fp4"};
  return n[static_cast<int>(p)];
}

struct RateSide {
  float per_work[3] = {0, 0, 0};   // seconds per unit of work, the last three samples
  uint32_t n = 0;                  // samples taken
  void add(double s_per_work) { per_work[n++ % 3] = static_cast<float>(s_per_work); }
  // The median of what is there (one sample: it; two: the smaller, so that one cold call does not condemn a side).
  double estimate() const {
    if (n == 0) return -1;
    if (n == 1) return per_work[0];
    if (n == 2) return std::min(per_work[0], per_work[1]);
    float a = per_work[0], b = per_work[1], c = per_work[2];
    return std::max(std::min(a, b), std::min(std::max(a, b), c));
  }
};

struct RateCell {
  RateSide host, card;
  uint32_t since = 0;      // decisions since the losing side was last tried
  double host_spent = 0;   // seconds the host has spent on this cell's calls
};

enum class RatePick : uint8_t { Host, Card };
enum class RateWhy : uint8_t { HostProbe, CardProbe, HostFaster, CardFaster, Reexplore, UnderFloor, CardSlow };

struct RateBook {
  RateCell cells[kRatePaths][kRateRows][kRateBuckets];
  double margin = 1.1;       // the card must be this much faster by the estimates
  double move_per_s = 4e9;   // bytes a second to the card, measured as pushes happen (move_note)
  double reuse = 8;
  double moved_bytes = 0, moved_s = 0;
  uint64_t picks[2] = {0, 0}, probes[2] = {0, 0};

  static int rows_class(int64_t n) { return n <= 1 ? 0 : n <= 8 ? 1 : n <= 64 ? 2 : 3; }
  static int bucket(double work) {
    if (!(work >= 1)) return 0;
    return std::clamp(static_cast<int>(std::floor(std::log2(work))), 0, kRateBuckets - 1);
  }
  RateCell& cell(RatePath p, int64_t rows, double work) { return cells[static_cast<int>(p)][rows_class(rows)][bucket(work)]; }
  const RateCell& cell(RatePath p, int64_t rows, double work) const { return cells[static_cast<int>(p)][rows_class(rows)][bucket(work)]; }

  void note_host(RatePath p, int64_t rows, double work, double seconds) {
    if (work > 0 && seconds > 0) {
      RateCell& c = cell(p, rows, work);
      c.host.add(seconds / work);
      c.host_spent += seconds;
    }
  }
  void note_card(RatePath p, int64_t rows, double work, double seconds) {
    if (work > 0 && seconds > 0) cell(p, rows, work).card.add(seconds / work);
  }
  // A copy to the card of `bytes` that took `seconds` (only copies of 1 MiB and more say anything about the rate).
  void move_note(double bytes, double seconds) {
    if (bytes < (1 << 20) || seconds <= 0) return;
    moved_bytes += bytes;
    moved_s += seconds;
    move_per_s = std::clamp(moved_bytes / moved_s, 1e8, 1e11);
  }
  double move_seconds(uint64_t push_again, uint64_t push_first) const {
    return (static_cast<double>(push_again) + static_cast<double>(push_first) / reuse) / move_per_s;
  }

  // Card or host for one call. `push_again`, `push_first`: the bytes the card lacks now (written since it had them / never had them).
  RatePick choose(RatePath p, int64_t rows, double work, uint64_t push_again, uint64_t push_first, RateWhy* why = nullptr) {
    RateCell& c = cell(p, rows, work);
    RateWhy w;
    RatePick pick;
    const double h = c.host.estimate() * work, k = c.card.estimate() * work;
    // Bytes the card never held are bought once the host has spent on the cell what copying them costs in full (rent or buy: a short program never pays a
    // copy it cannot repay, a long one pays it at most once more than it had to).
    const bool bought = c.host_spent >= static_cast<double>(push_first) / move_per_s;
    if (c.host.n < kHostProbes) {
      pick = RatePick::Host, w = RateWhy::HostProbe;
    } else if (h < kCardFloorS) {
      pick = RatePick::Host, w = RateWhy::UnderFloor;
    } else if (c.card.n < kCardProbes && !(c.card.n == 1 && k > 3 * h) && move_seconds(push_again, push_first) < h && bought) {
      // (a first card sample three times the host's: the second probe is not worth its cost; nor is a probe whose copy alone takes longer than the host:
      // the card cannot win that call, and the next call of the cell may find the bytes there)
      pick = RatePick::Card, w = RateWhy::CardProbe;
    } else {
      const bool card = c.card.n >= kCardProbes && (k + move_seconds(push_again, push_first)) * margin < h && bought;
      pick = card ? RatePick::Card : RatePick::Host;
      w = card ? RateWhy::CardFaster : c.card.n < kCardProbes ? RateWhy::CardSlow : RateWhy::HostFaster;
      if (++c.since >= kReexplore && (card || (move_seconds(push_again, push_first) < h && bought))) {   // (the card again only when its copy does not lose the call by itself)
        c.since = 0;
        pick = card ? RatePick::Host : RatePick::Card;
        w = RateWhy::Reexplore;
      }
    }
    ++picks[static_cast<int>(pick)];
    if (w == RateWhy::HostProbe || w == RateWhy::CardProbe || w == RateWhy::Reexplore) ++probes[static_cast<int>(pick)];
    if (why) *why = w;
    return pick;
  }
};

// The program's identity for the history (host_gpu.cpp note_program_image): the fatbins it registers, hashed. Before round 18 this was the history's
// Hasher over every word in turn, one dependent chain: 0.23 s of a PyTorch process (docs/ergo-bigcard.md section 9). Eight independent chains over 64-byte
// blocks, folded at the end, give a digest as good for this use (telling programs apart) at memory speed.
inline uint64_t image_digest(const void* p, size_t n) {
  const auto mix = [](uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
  };
  const unsigned char* b = static_cast<const unsigned char*>(p);
  uint64_t lane[8];
  for (int i = 0; i < 8; ++i) lane[i] = 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    uint64_t w[8];
    std::memcpy(w, b + i, 64);
    for (int j = 0; j < 8; ++j) lane[j] = (lane[j] ^ w[j]) * 0x9FB21C651E98DF25ull + (lane[j] >> 29);
  }
  uint64_t h = mix(static_cast<uint64_t>(n));
  for (int j = 0; j < 8; ++j) h = mix(h ^ mix(lane[j] + static_cast<uint64_t>(j)));
  uint64_t tail = 0;
  for (size_t k = 0; i < n; ++i, ++k) {
    tail = (tail << 8) | b[i];
    if ((k & 7) == 7) h = mix(h ^ tail), tail = 0;
  }
  return mix(h ^ tail);
}

// The program's identity as host_gpu.cpp keeps it (note_program_image): an image of up to kImageFullBytes is digested whole; a larger one by its first and
// last 64 KiB and 256 bytes every 256 KiB between, with its length. PyTorch registers about a GiB of device code: reading all of it was 0.05 s and the
// page faults of a mapped library's pages in every process with a card (the history is kept only then); this reads one page in 64. Two builds of a
// program differ in length or throughout their code, so the samples tell them apart; what a collision would cost is a history (start-up and failed-kernel
// hints, never results) used for the other program.
inline constexpr size_t kImageFullBytes = size_t{1} << 20;
inline uint64_t image_sample_digest(const void* p, size_t n) {
  if (n <= kImageFullBytes) return image_digest(p, n);
  const unsigned char* b = static_cast<const unsigned char*>(p);
  constexpr size_t kEnd = 64 << 10, kStride = 256 << 10, kTake = 256;
  std::vector<unsigned char> s;
  s.reserve(2 * kEnd + (n / kStride + 1) * kTake);
  s.insert(s.end(), b, b + kEnd);
  for (size_t o = kEnd; o + kTake <= n - kEnd; o += kStride) s.insert(s.end(), b + o, b + o + kTake);
  s.insert(s.end(), b + n - kEnd, b + n);
  return image_digest(s.data(), s.size()) ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
}

}  // namespace vgpu::hostgpu

namespace vgpu::hostgpu {
// Round 18 (iii): the default order of two paths that both could take a launch (host_gpu.cpp try_launch; VGPU_HOST_GPU_FP4_ORDER, VGPU_HOST_GPU_PTXK_ORDER =
// host | card override). true: the host's path first; false: the card's, as before this patch. docs/card-rule.md section 4 has both orders measured: the
// MXFP4 decode kernel is the host's (patch 0030 is 6x faster than the card's run of the program's own image on the RTX PRO 6000, copies included).
inline constexpr bool kFp4OrderHostDefault = true;   // (measured: docs/card-rule.md section 4)
inline constexpr bool kPtxkOrderHostDefault = false;
}  // namespace vgpu::hostgpu
