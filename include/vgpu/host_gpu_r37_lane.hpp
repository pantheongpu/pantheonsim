// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md), VGPU_HOST_GPU_LAUNCHLANE: the launches that follow a launch site's (patch 0184) with nothing changed in
// between. On when not set since round 38 (patch 0221); "0" turns it off (read through r28_env), and nothing without VGPU_HOST_GPU_LAUNCHPATH.
//
// A site's launch asks each question by itself: some 1,800 cycles of our own in Qwen4 (0.8 us; 0.2 us in a loop that keeps the caches), spread over about 30 functions
// and 120 cache lines. The answers change only with something the lane can compare in a few words: every change under the card's lock (GateLock) moves
// its generation, and the rest have a flag or a generation of their own. So the last site launch leaves its answers here (Lane), and the next launch of the
// same thread, if all the words are still equal, is one table entry, one short lock and the driver's call. Anything else goes 0184's way, which leaves the answers anew.
//
// The books (counts, the router's units, the telemetry's launches) are kept in a list and written together: whoever takes the card's lock next does it first
// (GateLock::lane_n), so nothing under the lock is seen without them. A lane is left after kBatch launches or a pause, so the things only 0184 asks
// (an armed `vgpu fault`, the trial's bound) are asked that often.
//
// No driver and no card in this header: tests/unit/test_turbo_lane_r37.cpp. nvidia/src/runtime_r37_lane.inc has the launch, src/runtime/host_gpu_r37_lane_members.inc the books.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <string>
#include <sys/mman.h>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_launchpath.hpp"

namespace vgpu {
class MemoryManager;
namespace runtime { class Device; }
}  // namespace vgpu
namespace vgpu::hostgpu {
class GateLock;
}
namespace vgpu::hostgpu::r37lane {

inline bool on_with(r36lp::Get get) {
  const char* v = r28_env_with("VGPU_HOST_GPU_LAUNCHLANE", get);
  return v && v[0] == '1' && !v[1] && r36lp::on_with(get);
}
inline bool on() {
  static const bool v = on_with(&r36lp::process_env);
  return v;
}

inline constexpr uint32_t kBatch = 64;
inline constexpr uint64_t kPause = 1000000;   // ticks of ticks(): 0.25 to 1 ms

// A clock that costs no memory: only differences of it are used, against the real clock read at both ends.
inline uint64_t ticks() {
#if defined(__x86_64__)
  return __builtin_ia32_rdtsc();
#else
  return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}
// The time of the tick `at` between two points where both clocks were read.
inline double time_at(uint64_t at, uint64_t tick0, double t0, uint64_t tick1, double t1) {
  if (tick1 <= tick0 || at <= tick0) return t0;
  if (at >= tick1) return t1;
  return t0 + (t1 - t0) * (static_cast<double>(at - tick0) / static_cast<double>(tick1 - tick0));
}

// A site as the lane sends it: two cache lines.
struct alignas(64) Entry {
  const void* stub = nullptr;
  r36lp::Shape shape{};
  uint16_t nargs = 0;
  bool trap = false;                           // the kernel may assert or trap: the next wait asks (CardHalf::trap_queued)
  void* f = nullptr;
  const std::string* name = nullptr;
  uint64_t answers = 0;                        // Lane::answers when it was made
  void* key = nullptr;                         // the router's KeyStat
  std::array<uint8_t, r36lp::kMaxArgs> words{};   // each argument's whole 8-byte words (a pointer into host memory is looked for in them)
};
static_assert(sizeof(Entry) == 128);
inline constexpr size_t kSets = 4096;             // of two entries (Qwen4 has about 630 sites; one entry a set lost 22 % of its launches to entries that shared it)
inline size_t set_of(const void* stub, const r36lp::Shape& s) {
  uint64_t a = reinterpret_cast<uintptr_t>(stub) ^ (uint64_t{s[0]} << 32 | s[3]), b = (uint64_t{s[1]} << 32 | s[2]) ^ (uint64_t{s[4]} << 40 | uint64_t{s[5]} << 20 | s[6]);
  a = a * 0x9E3779B97F4A7C15ull ^ b * 0xBF58476D1CE4E5B9ull;
  a ^= a >> 29;
  return (a * 0x94D049BB133111EBull) >> 52;
}
static_assert(kSets == 1u << (64 - 52));
// False: the site is not one the lane takes (an argument too long to say its words).
inline bool fill(Entry* e, const r36lp::Site& s, uint64_t answers) {
  if (!s.card.f || s.nargs > r36lp::kMaxArgs) return false;
  Entry n;
  for (uint32_t i = 0; i < s.nargs; ++i) {
    if (s.size[i] / 8 > 255) return false;
    n.words[i] = static_cast<uint8_t>(s.size[i] / 8);
  }
  n.stub = s.stub;
  n.shape = s.shape;
  n.nargs = static_cast<uint16_t>(s.nargs);
  n.trap = s.card.trap;
  n.f = s.card.f;
  n.name = s.card.name;
  n.answers = answers;
  n.key = s.card.key;
  *e = n;
  return true;
}
// No argument may point into mapped host memory, and each has an address (r36lp::may_point_to_host's test over all of them).
template <class Range>
inline bool args_plain(const Entry& e, void* const* args, const Range& r) {
  uint64_t bad = 0;
  if (r.hi <= r.lo) {
    for (uint32_t i = 0; i < e.nargs; ++i) bad |= args[i] == nullptr;
    return !bad;
  }
  for (uint32_t i = 0; i < e.nargs; ++i) {
    if (!args[i]) return false;
    bad |= r36lp::may_point_to_host(args[i], size_t{e.words[i]} * 8, r);
  }
  return !bad;
}

// A cuBLAS product the lane sends (one, not batched; patch 0184's r36lp_gemm took one with the same settings before): everything of the call but the addresses.
struct ProductKey {
  uint32_t ops = 0;                            // transa, transb, the handle's math mode
  int32_t compute = 0;
  int32_t types[3] = {-1, -1, -1};             // of A, B and C (cudaDataType)
  int32_t dims[6] = {};                        // m, n, k, lda, ldb, ldc
  float alpha = 1, beta = 0;
  int32_t none = 0;                            // (no unnamed bytes: compared and hashed as memory)
  int64_t ws = -1;                             // the size of the handle's cublasSetWorkspace, -1: never
  bool operator==(const ProductKey& o) const { return !std::memcmp(this, &o, sizeof *this); }
};
static_assert(sizeof(ProductKey) == 64);
inline uint32_t product_ops(int ta, int tb, int math) { return static_cast<uint32_t>(ta) | static_cast<uint32_t>(tb) << 4 | static_cast<uint32_t>(math + 1) << 8; }
struct alignas(64) Product {
  ProductKey key;
  uint64_t answers = 0;                        // Lane::answers when it was made; 0: empty
  uint64_t span[3] = {};                       // the bytes from the first to the last of A, B and C
  uint8_t alpha[8] = {}, beta[8] = {};         // as the library takes them
};
inline constexpr size_t kProducts = 512;
inline size_t product_slot(const ProductKey& k) {
  uint64_t w[sizeof(ProductKey) / 8] = {}, h = 0x9E3779B97F4A7C15ull;
  std::memcpy(w, &k, sizeof w);
  for (const uint64_t v : w) h = (h ^ (h >> 29) ^ v) * 0xBF58476D1CE4E5B9ull;
  return h >> 55;
}
static_assert(kProducts == 1u << (64 - 55));
// C, which the product writes, lies in neither operand.
inline bool apart(uint64_t c, uint64_t cn, uint64_t x, uint64_t xn) { return c + cn <= x || x + xn <= c; }

// The allocations the products' operands lie in, by their address: a program's tensors are in a few hundred of the allocator's blocks and come again each step.
struct Spans {
  struct Place { uint64_t base = 0, end = 0, at = 0; };   // `at`: the allocations' generation, 0: empty
  std::array<Place, 256> v{};
  static size_t slot(uint64_t a) { return ((a >> 16) * 0x9E3779B97F4A7C15ull) >> 56; }
  bool holds(uint64_t a, uint64_t n, uint64_t at) const {
    const Place& p = v[slot(a)];
    return p.at == at && a >= p.base && a + n <= p.end;
  }
  void note(uint64_t a, uint64_t base, uint64_t size, uint64_t at) { v[slot(a)] = {base, base + size, at}; }
};

// Why a launch was not the lane's (the exit line).
enum Why : int { kThread = 0, kCall, kFlag, kNames, kFull, kChanged, kMemory, kSite, kArgs, kWhys };

// What a card's-side launch leaves for the next one.
struct CardHalf {
  // The lock all of this struct and of Lane (but the two atomics) is read and written under. It is asked for before the lock is held, so it is atomic; it changes from
  // null to one lock and never to another's (Lane::owner).
  std::atomic<GateLock*> gate{nullptr};
  MemoryManager* mem = nullptr;
  uint64_t gate_gen = 0, layout = 0, blockers = 0, residency = 0;
  uint64_t router = 0, table_writes = 0, wmap = 0, enters = 0;   // (what entries depend on beside the names)
  void* ctx = nullptr;
  void* const* ctx_note = nullptr;                               // this thread's note of the driver's current context
  int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
  std::atomic<const std::string*>* watch_name = nullptr;
  r36lp::LastName* last_name = nullptr;
  bool* trap_queued = nullptr;
  __attribute__((noreturn)) void (*failed)(void* impl, int r, const std::string* name) = nullptr;
  void* impl = nullptr;
  // One product as `p`, on the card's library (the card's lock held by lane_lock): the library's status, or -1 when this way is not sure of it.
  int (*product)(void* impl, const Product& p, uint64_t a, uint64_t b, uint64_t c) = nullptr;
};

// The lane's tables, in one huge page where the kernel gives one: a launch then finds its entry with no walk of the page tables. Never freed.
struct Tables {
  Entry entries[kSets][2];
  Product products[kProducts];
  Spans spans;
  uint32_t turn = 0;
  // The entry of the site, or null.
  const Entry* find(size_t set, const void* stub, const r36lp::Shape& s, uint64_t answers) const {
    for (const Entry& e : entries[set])
      if (e.stub == stub && e.answers == answers && e.shape == s) return &e;
    return nullptr;
  }
  Entry& place(size_t set, const void* stub, const r36lp::Shape& s, uint64_t answers) {
    for (Entry& e : entries[set])
      if (e.stub == stub && e.shape == s) return e;
    for (Entry& e : entries[set])
      if (e.answers != answers) return e;
    return entries[set][turn++ & 1];
  }
};
inline Tables* new_tables() {
  constexpr size_t kPage = size_t{2} << 20;
  static_assert(sizeof(Tables) <= kPage);
  void* const p = std::aligned_alloc(kPage, kPage);
  if (!p) return nullptr;
  (void)::madvise(p, kPage, MADV_HUGEPAGE);
  return new (p) Tables;
}

struct Lane {
  std::atomic<const void*> owner{nullptr};   // the simulated device's card side the lane belongs to: the first to open it. The launches of others go the site's way,
                                              // as one lock cannot guard what two of them write.
  std::atomic<uintptr_t> thread{0};   // the thread whose launches may take the lane; 0: none. The rest is written and read under the card's lock.
  CardHalf card;
  // the shim's half
  const int* depth[2] = {};
  const int* device = nullptr;
  int32_t dev = -1;
  vgpu::runtime::Device* d = nullptr;
  void (*telemetry)(vgpu::runtime::Device*, uint32_t) = nullptr;   // the device's launches, for `vgpu smi`
  uint64_t names[4] = {};             // the module maps' generation, the registrations, the drivers loaded, the device's unload epoch
  uint64_t env = 0;                   // vgpu::r37env::generation() of the thread (patch 0207): another number once the environment differs
  uint64_t answers = 1;               // another number when an entry made before may not be used any more
  uint64_t tick0 = 0, last = 0;       // the site launch's tick, the last launch's
  double t0 = 0;                      // ... and its time on the router's clock
  Tables* tables = nullptr;
  uint32_t n = 0, np = 0;             // launches, products not in the books yet
  std::array<void*, kBatch> keys{};
  uint64_t sent = 0, folds = 0, armed = 0, filled = 0, products_sent = 0, products_left = 0, why[kWhys] = {};
};
inline Lane g_lane;
inline void line(const Lane& l, char* out, size_t n) {
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::snprintf(out, n, "host_gpu_launchlane: on=1 sent=%llu folds=%llu armed=%llu entries=%llu answers=%llu left_thread=%llu left_call=%llu left_flag=%llu left_names=%llu left_full=%llu left_changed=%llu left_memory=%llu left_site=%llu left_args=%llu products=%llu products_left=%llu",
                u(l.sent), u(l.folds), u(l.armed), u(l.filled), u(l.answers), u(l.why[kThread]), u(l.why[kCall]), u(l.why[kFlag]), u(l.why[kNames]), u(l.why[kFull]), u(l.why[kChanged]), u(l.why[kMemory]), u(l.why[kSite]), u(l.why[kArgs]), u(l.products_sent), u(l.products_left));
}

}  // namespace vgpu::hostgpu::r37lane
