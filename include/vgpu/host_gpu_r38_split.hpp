// Round 38 part B (docs/split-r38.md, patch 0218): VGPU_HOST_GPU_SPLIT, a program whose live memory is larger than the host card runs on the card, with the part that does not
// fit in the host's memory.
//
// Turbo gives the card physical memory at the simulator's own addresses. When the card had no room for all of the live memory every launch stayed in the simulator. With the
// switch on, a range that crowds the card is backed in units (kUnit), and what does not fit is backed by pinned HOST memory mapped at the same address (cuMemCreate at
// CU_MEM_LOCATION_TYPE_HOST). The card's kernels reach it over PCIe without a fault or a copy, so a launch reads only the bytes it touches; nothing is evicted, and no
// kernel, address or image changes: the results are the card's either way.
//
// Which unit lies where: while the memory is first backed, allocations of kBig or more stop reserve() short of the card's end (1.5 GiB, or an eighth of a small card), so that what is allocated later (a KV cache,
// the compute buffers) finds room. After that the launches say what is hot: every argument that points into the window counts for the bytes from it to the next address any
// launch was given (a tensor starts at each of them). A launch is taken to read kPerThread bytes a thread of it, and no more than all of it: a dense layer's weights are read
// whole, of a mixture of experts' tensor (150 MB, eight experts of 256 used) a few MB. Units are ranked by bytes read per byte, and the hottest are moved onto
// the card, after 4096 launches and then each time the count has grown by half (a
// model's first launches fill its weights and say nothing of how they are used; a look that moves nothing costs under a millisecond).
//
// "1" on; anything else off (read through r28_env; not a default). VGPU_HOST_GPU_SPLIT_HOST_MIB: the most host memory it may take (unset: half of the machine's; never the
// last 4 GiB available). VGPU_HOST_GPU_SPLIT_CARD_MIB: pretends the card has only so much (tests). VGPU_HOST_GPU_SPLIT_MOVE=0: units stay where they were first put.
// VGPU_HOST_GPU_SPLIT_AFTER=<n>: the launches before the first move (tests).
//
// (round 39 part b, docs/splitgive-r39.md, patch 0242) A launch the card refuses runs in the simulator between launches of the card's, and the memory changes sides twice for it. Two such
// kernels of PyTorch's made a too-large program 0.035 tokens a second, so the time those changes take is counted (Loss) and the split gives up when they take most of the run
// (VGPU_HOST_GPU_SPLIT_LOSS=0: never). The answer is kept beside the router's record (Marks), so that the next run of the program does not lose the same time again.
//
// Here: the switch, where a new unit goes, what is hot and which units change places; no card (unit test tests/unit/test_turbo_split_r38.cpp).
#pragma once

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#if __has_include("vgpu/host_gpu_r38_notice.hpp")   // (round 38 part J, patch 0227)
#include "vgpu/host_gpu_r38_notice.hpp"
#define VGPU_R38SP_NOTICE 1
#endif

namespace vgpu::hostgpu::r38sp {

inline constexpr uint64_t kUnit = 8ull << 20;
inline constexpr uint64_t kBig = 256ull << 20;             // the largest mapping that is moved, too
inline uint64_t reserve(uint64_t card_total) { return std::min<uint64_t>(1536ull << 20, card_total / 8); }    // what a big range leaves free on the card
inline uint64_t settled(uint64_t card_total) { return std::min<uint64_t>(512ull << 20, card_total / 16); }    // what a move leaves free, and never less than the window's reserve
inline constexpr uint64_t kHostFloor = 4ull << 30;       // host memory never taken
inline constexpr uint64_t kFirstLook = 4096;             // launches before the first move
inline uint64_t next_look(uint64_t launches) { return launches + std::max<uint64_t>(launches / 2, 1); }
inline constexpr uint64_t kPerThread = 16;               // (measured on ggml's products, Q4 and Q6: 9 to 18 bytes)
inline constexpr double kPays = 1;
// The router and a program that is split. Its trials and its record price policies for memory that moves to the card once; here the CPU policy is a run several times slower, tried again
// in later runs (h8192x6 on an A10G: 5.26 tok/s, then 2.11 and 0 launches on the card), and leaving the card brings back all it holds. So while the split backs the overflow the
// program runs under the card policy from the first launch that finds it larger than the card (or finds host memory in use), whatever a record says; the router is set aside, the run is
// not recorded, and the router is back when the split gives up. A policy the user fixed (VGPU_HOST_GPU_ROUTE=default, card or cpu) stays.
enum class Route { Same, Aside, Back };
// `room`: what of the card a program can have (r38sp::room).
inline uint64_t room(uint64_t card_total, uint64_t reserve) {
  const uint64_t keep = std::max(reserve, settled(card_total));
  return card_total > keep ? card_total - keep : 0;
}
// Before the driver has started (a run planned without the card) its size is not known to the runtime. Starting it to ask changes the run: the wait is a one-time cost the router takes
// off a trial's time, and a CPU trial of a program that fits, half a second better than it was, was not ended (h8192 on an A10G: 39 tok/s, then 4 in the runs after). So every run with the
// switch on that starts the driver writes the size beside the router's record, and the driver is started only for a program that does not fit it. Only while no run has written it is
// the driver started to ask, for a program of kAskCard or more. (NVML would know, but loading the machine's own in this process made it call the simulated libcuda.)
inline constexpr uint64_t kAskCard = 4ull << 30;
inline uint64_t read_size(const std::string& path) {
  unsigned long long v = 0;
  if (FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb")) {
    if (std::fscanf(f, "%llu", &v) != 1) v = 0;
    std::fclose(f);
  }
  return v;
}
inline bool write_size(const std::string& path, uint64_t bytes) {
  if (path.empty() || read_size(path) == bytes) return false;
  const std::string tmp = path + "." + std::to_string(::getpid());
  FILE* const f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fprintf(f, "%llu\n", static_cast<unsigned long long>(bytes)) > 0;
  if ((std::fclose(f) == 0) & ok && std::rename(tmp.c_str(), path.c_str()) == 0) return true;
  std::remove(tmp.c_str());
  return false;
}
inline bool must_start(bool started, uint64_t live, uint64_t card, uint64_t reserve) { return !started && (card ? live > room(card, reserve) : live >= kAskCard); }
inline Route route(bool on, bool aside, bool user, uint64_t live, uint64_t room, uint64_t host) {
  if (aside) return on ? Route::Same : Route::Back;
  return on && !user && (host > 0 || (room && live > room)) ? Route::Aside : Route::Same;
}
inline constexpr size_t kMaxAddrs = 1u << 18;

struct Switch {
  bool on = false, move = true;
  uint64_t host_max = 0;   // 0: half of the machine's memory
  uint64_t card_max = 0;   // 0: the card's own
  uint64_t after = kFirstLook;
  bool loss = true;        // (round 39 part b) give up when the changes of side take most of the run
  double loss_floor = 2.0; // seconds lost before anything is decided (VGPU_HOST_GPU_SPLIT_LOSS_MS, tests)
};
inline Switch switch_with(const char* (*get)(const char*)) {
  Switch s;
  const char* v = r28_env_with("VGPU_HOST_GPU_SPLIT", get);
  s.on = v && v[0] == '1' && !v[1];
  const auto mib = [&](const char* n) -> uint64_t {
    const char* t = get(n);
    if (!t || *t < '0' || *t > '9') return 0;
    return std::min<uint64_t>(std::strtoull(t, nullptr, 10), 1ull << 40) << 20;
  };
  s.host_max = mib("VGPU_HOST_GPU_SPLIT_HOST_MIB");
  s.card_max = mib("VGPU_HOST_GPU_SPLIT_CARD_MIB");
  if (const char* n = get("VGPU_HOST_GPU_SPLIT_AFTER"); n && *n >= '1' && *n <= '9') s.after = std::strtoull(n, nullptr, 10);
  const char* m = get("VGPU_HOST_GPU_SPLIT_MOVE");
  s.move = !(m && m[0] == '0' && !m[1]);
  const char* l = get("VGPU_HOST_GPU_SPLIT_LOSS");
  s.loss = !(l && l[0] == '0' && !l[1]);
  if (const char* f = get("VGPU_HOST_GPU_SPLIT_LOSS_MS"); f && *f >= '0' && *f <= '9') s.loss_floor = std::strtod(f, nullptr) / 1e3;
  return s;
}
inline const Switch& sw() {
  static const Switch s = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// Whether live memory larger than the card is backed by host memory in this process: what part A's rule for such programs (patch 0217) reads. Before the driver has started it is
// the switch's word; after that false when this process cannot (several simulated devices, the helper's driver, UNBACK off), and from the moment
// an overflow could not be backed: the live memory is larger than the card and the host's part together (outgrown), or a piece found no room. It does not become true again.
inline std::atomic<bool>& cannot() {
  static std::atomic<bool> c{false};
  return c;
}
inline bool outgrown(uint64_t live, uint64_t card, uint64_t host) { return live > card + host; }
inline bool overflow_host_backed() { return sw().on && !cannot().load(std::memory_order_relaxed); }

// What a user is told, once a run (part J's notice: patch 0227): when two looks have found the same amount in host memory (a model's weights come one by one), else at the exit.
inline std::string hosted_text(uint64_t card_total, uint64_t card, uint64_t host) {
  char s[320];
  std::snprintf(s, sizeof s,
                "this program's GPU memory does not fit the host GPU (%.1f GiB): %.1f GiB of it is on the card and %.1f GiB in host memory, which the card reads over PCIe, so it runs slower than on a "
                "card that holds all of it",
                card_total / 1073741824.0, card / 1073741824.0, host / 1073741824.0);
  return s;
}
struct Told {
  uint64_t seen = 0;
  bool said = false;
  // At a look, or at the exit (`last`): whether to say it now.
  bool now(uint64_t host, bool last) {
    if (said || !host) return false;
    said = last || host == seen;
    seen = host;
    return said;
  }
};

// The router's records as this run found them, before its first save of each. A checkpoint saves while the program still loads and fits the card; once the split has taken over, the run measures no
// policy, and a record left from before makes the program's next run a trial without the card. F: r38rf::File.
template <class Rec>
class Found {
 public:
  void before(uint64_t key, const Rec* r) {
    if (!was_.count(key)) was_.emplace(key, r ? std::optional<Rec>(*r) : std::nullopt);
  }
  // Each record this run has written is again what it was, or goes. How many; the file is the caller's to write.
  template <class F>
  size_t put_back(F& file) {
    const size_t n = was_.size();
    for (const auto& [key, r] : was_) {
      if (r) file.edit(key) = *r;
      else file.erase(key);
    }
    was_.clear();
    return n;
  }

 private:
  std::map<uint64_t, std::optional<Rec>> was_;
};

// ---- round 39 part b (docs/splitgive-r39.md): what a refused launch costs a split program -------------------------------------------------------------------
//
// A trip: a launch the simulator ran after one of the card's, until the card has the memory again. lost_s: the time of its bookkeeping and copies both ways (not of the launch itself: a
// refused kernel is the simulator's whatever is decided here). run_s: the program's time since its first trip, a pause of more than kPause (a server that waits) counted as kPause.
inline constexpr uint64_t kTrips = 64;        // a first run has a few refusals while kernels are prepared
inline constexpr double kLossShare = 0.5;     // of the run
inline constexpr double kPause = 5.0;
struct Loss {
  uint64_t trips = 0;
  double lost_s = 0, run_s = 0, last = -1;
  void trip(double now, double lost) {        // `now`: when the trip ended
    if (last >= 0) run_s += std::min(now - last, kPause);
    else run_s += lost;
    last = now;
    ++trips;
    lost_s += lost;
  }
  bool give_up(double floor_s) const { return trips >= kTrips && lost_s >= floor_s && lost_s > kLossShare * run_s; }
};
// The loss can be small and giving up still right: with cheap changes of side (VGPU_HOST_GPU_FLIPLIST) the refused launches themselves, run by the simulator between the card's, are the cost
// (an RTX PRO 6000 as an A10G: 12,501 trips before the time said so, two prompts of three at a sixth of the speed). So the share of the launches the card refuses (no image of the kernel for
// this card, its code, a safety rule, no room, its name) counts by itself, once enough launches were made while host memory was held. What only takes time (a kernel that is still prepared) is
// not in that count; later the trips count whatever their reason was.
inline constexpr uint64_t kShareLaunches = 512;
inline constexpr uint64_t kAnyLaunches = 4096;
inline constexpr double kShare = 0.1;
// The launches refused so far, whatever the reason: the kernel's code (never, atomics, off, exact: each counted with refused_kernel too), no image, a safety rule (refused_launch), no room, its
// name. S: hostgpu::Stats.
template <class S>
uint64_t refused(const S& s, uint64_t named) {
  return std::max(s.refused_kernel, s.refused_never + s.refused_atomics + s.refused_off + s.refused_exact) + s.refused_image + s.refused_launch + s.refused_fit + named;
}
struct Refused {
  bool begun = false;
  uint64_t n0 = 0, r0 = 0, n = 0, r = 0;
  void at(uint64_t launches, uint64_t refused) {
    if (!begun) begun = true, n0 = launches, r0 = refused;
    n = launches - n0, r = refused - r0;
  }
  bool give_up(uint64_t trips) const {
    const double least = kShare * static_cast<double>(n);
    return trips >= kTrips && ((n >= kShareLaunches && static_cast<double>(r) >= least) || (n >= kAnyLaunches && static_cast<double>(trips) >= least));
  }
};
// Whether giving up was right is known only afterwards: the simulator may be slower still for a program whose kernels are its own (ggml's, 150 times). Pace: launches a second over
// the program's time (pauses as above), before and after. A run that was slower after giving up says so in the mark, and the program's later runs keep the split.
struct Pace {
  uint64_t n0 = 0, n = 0;
  double s = 0, last = -1;
  void at(double now, uint64_t launches) {
    if (last < 0) n0 = launches;
    else s += std::min(now - last, kPause);
    last = now;
    n = launches;
  }
  double rate() const { return s > 0 ? static_cast<double>(n - n0) / s : 0; }
};
inline constexpr uint64_t kPaceLaunches = 512;   // after giving up, before the two are compared
inline constexpr double kWorse = 0.8;            // the pace after, over the pace before, under which giving up was wrong
enum class Mark : uint8_t { None, Lost, Keep };
inline Mark judge(const Pace& before, const Pace& after) {
  if (after.n - after.n0 < kPaceLaunches || after.s <= 0 || before.s <= 0) return Mark::Lost;   // (not known: the loss was measured)
  return after.rate() < kWorse * before.rate() ? Mark::Keep : Mark::Lost;
}
// The marks: a line a program ("<signature> lost|keep"), the newest last, at most kMaxMarks. The file's name has the build, the driver, the card and the simulated card (it is the router's
// record's name), so another pair starts without marks.
inline constexpr size_t kMaxMarks = 256;
inline std::vector<std::pair<uint64_t, Mark>> read_marks(const std::string& path) {
  std::vector<std::pair<uint64_t, Mark>> out;
  if (FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb")) {
    char line[128], word[8];
    unsigned long long k = 0;
    while (std::fgets(line, sizeof line, f)) {
      if (std::sscanf(line, "%llx %7s", &k, word) != 2) continue;
      const std::string w = word;
      if (w == "lost" || w == "keep") out.push_back({k, w == "lost" ? Mark::Lost : Mark::Keep});
    }
    std::fclose(f);
  }
  return out;
}
inline Mark mark_of(const std::string& path, uint64_t program) {
  Mark m = Mark::None;
  for (const auto& [k, v] : read_marks(path))
    if (k == program) m = v;
  return m;
}
inline bool write_mark(const std::string& path, uint64_t program, Mark mark) {
  if (path.empty() || mark == Mark::None) return false;
  auto all = read_marks(path);   // (another run may have written since)
  all.erase(std::remove_if(all.begin(), all.end(), [&](const auto& e) { return e.first == program; }), all.end());
  all.push_back({program, mark});
  const std::string tmp = path + "." + std::to_string(::getpid());
  FILE* const f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = true;
  for (size_t i = all.size() > kMaxMarks ? all.size() - kMaxMarks : 0; i < all.size(); ++i)
    ok = std::fprintf(f, "%016llx %s\n", static_cast<unsigned long long>(all[i].first), all[i].second == Mark::Lost ? "lost" : "keep") > 0 && ok;
  if ((std::fclose(f) == 0) & ok && std::rename(tmp.c_str(), path.c_str()) == 0) return true;
  std::remove(tmp.c_str());
  return false;
}

// What of `total` bytes of host memory the split may take.
inline uint64_t host_budget(const Switch& s, uint64_t total) { return s.host_max ? s.host_max : total / 2; }

struct Part {
  uint64_t lo = 0, hi = 0;
  bool host = false;
  bool operator==(const Part& o) const { return lo == o.lo && hi == o.hi && host == o.host; }
};

// How [lo, hi) (whole granules) is backed. A range under kBig, and a bigger one that leaves half of the card (`card_total`) free, is cut as without the switch (the last
// granule alone: the next allocation may begin in it), so a program that fits is backed as it always was; other big ranges are cut into units. Each part goes to the card
// while `card_free` lasts, less what must stay free: `keep_free` always, reserve() for a big range. The rest goes to the host while `host_free` lasts. False: there is no room
// for all of it.
inline bool place(uint64_t lo, uint64_t hi, uint64_t granule, uint64_t card_total, uint64_t card_free, uint64_t keep_free, uint64_t host_free, std::vector<Part>* out) {
  out->clear();
  const uint64_t size = hi - lo;
  const bool big = size >= kBig, whole = !big || (card_free >= size && card_free - size >= std::max(card_total / 2, keep_free));
  const uint64_t keep = big ? std::max(keep_free, reserve(card_total)) : keep_free;
  for (uint64_t at = lo; at < hi;) {
    uint64_t to = whole ? hi : std::min(hi, (at / kUnit + 1) * kUnit);
    if (to == hi && to - at > granule) to = hi - granule;
    const uint64_t n = to - at;
    Part p{at, to, false};
    if (card_free >= n && card_free - n >= keep) card_free -= n;
    else if (host_free >= n) host_free -= n, p.host = true;
    else return false;
    out->push_back(p);
    at = to;
  }
  return true;
}

// The addresses launches were given, how often, and by how many threads.
class Heat {
 public:
  void use(uint64_t addr, uint64_t threads) {
    auto it = m_.find(addr);
    if (it == m_.end()) {
      if (m_.size() >= kMaxAddrs) return;
      it = m_.emplace(addr, Use{}).first;
    }
    it->second.n += 1;
    it->second.threads += static_cast<double>(threads);
  }
  void halve() {   // (an address keeps marking where a tensor starts when its count has faded)
    for (auto& [a, u] : m_) u.n /= 2, u.threads /= 2;
  }
  size_t size() const { return m_.size(); }
  // The bytes read of each of `parts` (sorted, no overlap): a span's reads are spread evenly over it. `live`: the allocations, (base, size), sorted; a span ends with its
  // allocation. Every count is taken `weight` times.
  std::vector<double> of(const std::vector<Part>& parts, const std::vector<std::pair<uint64_t, uint64_t>>& live, double weight = 1) const {
    std::vector<double> out(parts.size(), 0.0);
    size_t p = 0, l = 0;
    for (auto it = m_.begin(); it != m_.end(); ++it) {
      const uint64_t a = it->first;
      while (l < live.size() && live[l].first + live[l].second <= a) ++l;
      if (l == live.size()) break;
      if (a < live[l].first) continue;
      uint64_t end = live[l].first + live[l].second;
      if (const auto nx = std::next(it); nx != m_.end()) end = std::min(end, nx->first);
      const double len = static_cast<double>(end - a), per_byte = std::min(it->second.n, it->second.threads * static_cast<double>(kPerThread) / len);
      while (p < parts.size() && parts[p].hi <= a) ++p;
      for (size_t q = p; q < parts.size() && parts[q].lo < end; ++q)
        out[q] += weight * per_byte * static_cast<double>(std::min(end, parts[q].hi) - std::max(a, parts[q].lo));
    }
    return out;
  }

 private:
  struct Use {
    double n = 0, threads = 0;
  };
  std::map<uint64_t, Use> m_;
};

// How many launches there were: the ones seen, one by one, and the ones a graph made again on the card (a running count). weight(): how many times what was seen counts, both
// fading as the heat does.
class Seen {
 public:
  void launch(uint64_t replayed) {
    ++n_;
    seen_ += 1;
    replays(replayed);
  }
  void replays(uint64_t replayed) {
    again_ += static_cast<double>(replayed - replayed_);
    replayed_ = replayed;
  }
  uint64_t all() const { return n_ + replayed_; }
  double weight() const { return seen_ > 0 ? 1 + again_ / seen_ : 1; }
  void halve() { seen_ /= 2, again_ /= 2; }

 private:
  uint64_t n_ = 0, replayed_ = 0;
  double seen_ = 0, again_ = 0;
};

// Which parts change places. `room`: bytes the card may still take. The hottest per byte belong on the card; a pair is exchanged only when the one that comes is read
// at least 1.25 times as much per byte as the one that goes, and when it pays: the bytes it saves on PCIe (since the last looks, which is about what the time to the next
// one brings) are kPays times those the exchange itself sends. A mixture's experts, each used now and then, are not worth it; layers that every token reads are. `away`: from the card to the host, `in`: from the host to the card (indices; do the away ones first).
struct Moves {
  std::vector<size_t> away, in;
};
inline Moves plan(const std::vector<Part>& parts, const std::vector<double>& uses, uint64_t room) {
  std::vector<size_t> host, card;
  const auto per = [&](size_t i) { return uses[i] / static_cast<double>(parts[i].hi - parts[i].lo); };
  for (size_t i = 0; i < parts.size(); ++i) (parts[i].host ? host : card).push_back(i);
  std::stable_sort(host.begin(), host.end(), [&](size_t a, size_t b) { return per(a) > per(b); });
  std::stable_sort(card.begin(), card.end(), [&](size_t a, size_t b) { return per(a) < per(b); });
  Moves m;
  size_t c = 0;
  for (const size_t h : host) {
    if (uses[h] <= 0) break;
    const uint64_t need = parts[h].hi - parts[h].lo;
    const size_t c0 = c;
    uint64_t got = room;
    double saved = uses[h], sent = static_cast<double>(need);
    for (; got < need && c < card.size() && per(card[c]) * 1.25 <= per(h); ++c) {
      const uint64_t n = parts[card[c]].hi - parts[card[c]].lo;
      got += n;
      sent += static_cast<double>(n);
      saved -= uses[card[c]];
    }
    if (got < need || saved < kPays * sent) {   // (a small part that would push a big one out may not pay where the next one does)
      c = c0;
      continue;
    }
    for (size_t k = c0; k < c; ++k) m.away.push_back(card[k]);
    m.in.push_back(h);
    room = got - need;
  }
  return m;
}

}  // namespace vgpu::hostgpu::r38sp
