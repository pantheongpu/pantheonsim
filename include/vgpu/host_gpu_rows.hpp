// Round 23 (docs/card-rows.md, patch 0050): the rows where turbo with a card still lost to turbo on the host alone.
//
// ImageRent: rent or buy for a module's card image. The first launch of a module that the size policy does not keep before its verdict (patch 0036's early
// test) made the card's image of the module: the fatbin's image for the card decompressed (CardSource::fill) and its code read (sass::analyze), 2.6 ms a MiB
// on the RTX PRO 6000 rig, 0.34 s for the 14 PyTorch modules of a mini-Ergo h1024 prefill, every launch of which the policy then kept anyway. Here a module's
// image is made only once the simulator has spent on its launches (those the early test lets through) what making the image costs, or when the launch at hand
// alone is predicted to (its lower-bound time from the simulator's code): a short program never pays for images it cannot repay, a long one pays at most once
// more than it had to, and a large launch goes to its verdict at once, as before. The cost is the module's size in the simulator (its cubin's bytes, known
// without decompressing anything) times seconds a byte, measured on the images this process made (kPrior until 1 MiB of them was made).
//
// No driver here: unit tested (tests/unit/test_turbo_card_rows.cpp). VGPU_HOST_GPU_IMAGE_RENT=0: every image is made at once, as before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>

namespace vgpu::hostgpu {

struct ImageRent {
  static constexpr double kPrior = 3e-9;                 // seconds a byte of the simulator's cubin (measured 2.6e-9 on the RTX PRO 6000 rig, docs/card-rows.md)
  static constexpr double kMeasureMinBytes = 1 << 20;    // the measured rate replaces the prior after this many bytes of made images
  double s_per_byte = kPrior;
  double made_s = 0, made_bytes = 0;
  uint64_t kept = 0, bought_early = 0, bought_paid = 0;
  struct Entry {
    double spent = 0;   // the simulator's seconds on the module's launches kept here
    bool bought = false;
  };
  std::map<const void*, Entry> mods;

  double cost(size_t sim_bytes) const { return s_per_byte * static_cast<double>(sim_bytes); }
  // Make the module's image for this launch? `predicted_s`: the launch's own lower-bound time in the simulator.
  bool buy(const void* key, size_t sim_bytes, double predicted_s) {
    Entry& e = mods[key];
    if (e.bought) return true;
    const double c = cost(sim_bytes);
    if (predicted_s >= c) {
      e.bought = true;
      ++bought_early;
      return true;
    }
    if (e.spent >= c) {
      e.bought = true;
      ++bought_paid;
      return true;
    }
    ++kept;
    return false;
  }
  // A launch kept by buy() ran in the simulator for `seconds`.
  void note_spent(const void* key, double seconds) {
    if (seconds > 0) mods[key].spent += seconds;
  }
  // A module's image was made in `seconds`; the simulator's cubin of the module has `sim_bytes`.
  void note_made(size_t sim_bytes, double seconds) {
    if (!(seconds > 0) || sim_bytes == 0) return;
    made_s += seconds;
    made_bytes += static_cast<double>(sim_bytes);
    if (made_bytes >= kMeasureMinBytes) s_per_byte = made_s / made_bytes;
  }
};

// The pinned copies to the card (host_gpu_rows_members.inc push_range): how many host threads read a block of n bytes, at most `threads`, each at least
// `slice` bytes, and the part [lo, hi) thread i reads. The parts cover [0, n) once, in order, with no gap and no overlap (the test checks it).
inline unsigned read_threads(uint64_t n, unsigned threads, uint64_t slice) {
  if (n == 0 || threads == 0 || slice == 0) return 1;
  const uint64_t by_size = (n + slice - 1) / slice;
  return static_cast<unsigned>(by_size < threads ? by_size : threads);
}
inline void read_part(uint64_t n, unsigned t, unsigned i, uint64_t* lo, uint64_t* hi) {
  const uint64_t per = (n + t - 1) / t;
  const uint64_t a = static_cast<uint64_t>(i) * per;
  *lo = a < n ? a : n;
  *hi = *lo + per < n ? *lo + per : n;
}

// PushRent: rent or buy for the first push of a recorded PTX kernel (patch 0032). The size policy charges such a kernel what its last card launch moved, and
// nothing before its first one, so its first launch went to the card whatever it had to push: moe_ergo grouped's k_swiglu pushed all 256 experts (866 MiB)
// for a program the host runs in 0.044 s. Until the rule has bought once, such a launch goes only when the simulator has spent on this process what the push
// costs at the measured copy rate, or the launch alone is predicted to take that long (as ImageRent). Once bought, the rule is done for the process: what is
// pushed later is what the program wrote since, which the policy already charges.
struct PushRent {
  double spent = 0;   // the simulator's seconds on this process's launches while not bought
  bool bought = false;
  uint64_t kept = 0, held_bytes = 0, kept_early = 0;
  // Would a launch with this push and prediction buy now? (no change: the test before a verdict, host_gpu.cpp)
  bool pays(uint64_t push_bytes, double move_per_s, double predicted_s) const {
    if (bought) return true;
    const double c = move_per_s > 0 ? static_cast<double>(push_bytes) / move_per_s : 0.0;
    return predicted_s >= c || spent >= c;
  }
  bool buy(uint64_t push_bytes, double move_per_s, double predicted_s) {
    if (pays(push_bytes, move_per_s, predicted_s)) {
      bought = true;
      return true;
    }
    ++kept;
    held_bytes = push_bytes;
    return false;
  }
  void note_spent(double seconds) {
    if (!bought && seconds > 0) spent += seconds;
  }
};

// What a recorded PTX kernel's card launch is charged for its next launches (patch 0032's PtxCardHistory: the size policy charges a recorded kernel what its
// last card launch moved). The process's first push by such a launch is the card buying every byte it never held (Ollama: the model's weights, 454 to 598 MiB
// for smollm2:135m), a cost that does not come again; charged to the kernel that happened to carry it, it kept that kernel in the simulator for the rest of
// the process, as its charge is renewed only by a card launch the charge itself prevents. That is why each rent-or-buy rule of round 18 cost Ollama's
// warm prefill (docs/card-rows.md section 3): holding the first launches back moved the buy onto convert_unary<half, float>, which then ran 207 times a
// prefill in the simulator, 353 against 491 tokens/s. The first push is not charged; what the kernel writes is, and later pushes are.
inline uint64_t ptx_charged_push(uint64_t pushed, bool* first_done) {
  if (!*first_done && pushed) {
    *first_done = true;
    return 0;
  }
  return pushed;
}

}  // namespace vgpu::hostgpu
