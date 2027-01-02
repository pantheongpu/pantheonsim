// Round 33 part G (docs/amddelta-r33.md): a stand-in for ROCm's libamdhip64.so.7, so the AMD card path (amdcard, 0110 + the round 33 delta copies)
// runs without an AMD card. The "card" is host memory: the window is an mmap at the address asked for, copies are memcpy, and a launch runs the kernel
// on the CPU if it is one this stub knows by name: the page-signature kernel (vgpu_amdcard_pagehash, as vgpu::amdcard::card_sig) and the kernels of
// delta_test.cpp. Any other kernel fails to load (card_load), so the simulator runs it. Built and run by run_stub.sh.
//
// Round 36 part O (docs/amdwatch-r36.md): a card that hangs or is slow. Launches are the program's (the page-signature kernel is not counted), copies are
// numbered from 1 in each direction.
//   STUB_HIP_HANG=launch:<n> | h2d:<n> | d2h:<n> | hash:<n> | start   that call never completes. A hung launch returns from hipModuleLaunchKernel, as a real one
//                             does, after spoiling the start of its output on the card; the wait after it never ends. Every later call that waits for the
//                             queue would wait too: the stub reports it ("CALL AFTER HANG") and waits. So does its teardown at exit ("TEARDOWN AFTER HANG").
//   STUB_HIP_LATE_S=<s>       the hung call ends after all, that much later; a late copy from the card writes 0xAB over the host buffer it was given.
//   STUB_HIP_SLOW=<n>:<s>     launch n completes, after s seconds.
//   STUB_HIP_LAUNCH_US=<us>   every launch takes that long (for the overhead measurement).
//
// Round 37 part V (docs/amdfeat-r37.md), for resident_test.cpp:
//   STUB_HIP_DEFER=1          a launch does not run until something waits for the queue (a synchronize, a copy, a fill): a caller that forgets to wait reads old bytes
//   STUB_HIP_FAIL=launch:<n> | h2d:<n> | d2h:<n>   that call returns an error (a launch: after spoiling the start of its output)
//   STUB_HIP_HOSTPTR=other    hipHostGetDevicePointer gives a registered buffer another address, as on some cards
// Round 39 part m (docs/amdcard2-r39.md): events, as far as the card path uses them; with STUB_HIP_DEFER=1 launches go on being queued behind one that hangs, as on a
// real card; and a call after the teardown at exit is reported ("CALL AFTER TEARDOWN"): real ROCm crashes there.
// Host buffers a kernel uses must be registered (hipHostRegister), once each: anything else is reported ("stub_hip: BAD ...").
//
// STUB_HIP_ARCH (default gfx942) is the card's processor. STUB_HIP_LOG=1 prints each copy. At exit: "stub_hip: h2d=<bytes> d2h=<bytes> memset=<bytes>
// launches=<n> hashes=<n>" on stderr.
#include <ctype.h>
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vgpu/amdcard_r33.hpp"
#include "vgpu/hip_abi.hpp"

namespace {
std::atomic<uint64_t> g_h2d{0}, g_d2h{0}, g_memset{0}, g_launches{0}, g_hashes{0};

// ---- hangs and slow kernels
const char* env(const char* n) { const char* v = std::getenv(n); return v ? v : ""; }
bool hang_at(const char* what, uint64_t n) {   // is this the call STUB_HIP_HANG names?
  static const std::string h = env("STUB_HIP_HANG");
  return !h.empty() && h == (n ? std::string(what) + ":" + std::to_string(n) : std::string(what));
}
bool fail_at(const char* what, uint64_t n) {
  static const std::string h = env("STUB_HIP_FAIL");
  return !h.empty() && h == std::string(what) + ":" + std::to_string(n);
}
std::vector<std::function<void()>> g_deferred;   // STUB_HIP_DEFER: launches not yet run
uint64_t g_run = 0;                              // ... and how many have run
bool deferring() { static const bool on = *env("STUB_HIP_DEFER") == '1'; return on; }
std::atomic<bool> g_down{false};                 // the teardown at exit has run
std::map<uintptr_t, size_t> g_host;              // registered host buffers
std::map<std::string, void*> g_vars;             // module variables, by name
std::atomic<uint64_t> g_d2d{0}, g_registered{0};
std::atomic<bool> g_blocked{false};   // a call is waiting for the hung card
bool g_queue_hung = false;            // the last launch never completes
std::atomic<uint64_t> g_late_calls{0};
std::chrono::steady_clock::time_point g_done_at{};
void block() {   // waits for the hung card: for ever, or STUB_HIP_LATE_S
  g_blocked = true;
  const double late = std::atof(env("STUB_HIP_LATE_S"));
  if (late > 0) {
    std::this_thread::sleep_for(std::chrono::duration<double>(late));
    std::fprintf(stderr, "stub_hip: LATE CALL ENDS\n");
    return;
  }
  for (;;) std::this_thread::sleep_for(std::chrono::seconds(3600));
}
void enter(const char* fn) {   // every call but hipGetErrorString
  if (g_down) std::fprintf(stderr, "stub_hip: CALL AFTER TEARDOWN %s\n", fn);
  if (!g_blocked) return;
  ++g_late_calls;
  std::fprintf(stderr, "stub_hip: CALL AFTER HANG %s\n", fn);
  block();
}
void queue_wait() {
  if (g_queue_hung) block();
  for (auto& f : g_deferred) f();
  g_run += g_deferred.size();
  g_deferred.clear();
  while (std::chrono::steady_clock::now() < g_done_at) {
    const auto left = g_done_at - std::chrono::steady_clock::now();
    if (left > std::chrono::milliseconds(1)) std::this_thread::sleep_for(left);
  }
}
uint64_t g_n_h2d = 0, g_n_d2h = 0;

struct Report {
  ~Report() {
    g_down = true;
    if (g_blocked || g_queue_hung) {   // (clr's teardown waits for the last command)
      std::fprintf(stderr, "stub_hip: TEARDOWN AFTER HANG\n");
      for (;;) std::this_thread::sleep_for(std::chrono::seconds(3600));
    }
    std::fprintf(stderr, "stub_hip: h2d=%llu d2h=%llu memset=%llu launches=%llu hashes=%llu d2d=%llu registered=%llu still_registered=%zu\n", (unsigned long long)g_h2d.load(),
                 (unsigned long long)g_d2h.load(), (unsigned long long)g_memset.load(), (unsigned long long)g_launches.load(),
                 (unsigned long long)g_hashes.load(), (unsigned long long)g_d2d.load(), (unsigned long long)g_registered.load(), g_host.size());
  }
} g_report;
bool logging() { return std::getenv("STUB_HIP_LOG") != nullptr; }
enum Fn : uintptr_t { kNone = 0, kHash = 1, kScale = 2, kAddOne = 3, kSaxpy = 4, kAffine = 5, kMix = 6, kVar = 7, kSay = 8 };
int g_module_tag;
bool g_fail_sync = false;   // STUB_HIP_FAIL=launch: the next synchronize says so
}  // namespace

extern "C" {
int hipInit(unsigned) {
  enter("hipInit");
  // (Round 37 part U) ROCm's hipInit reads the character tables of this link namespace's C library, on whatever thread calls it. A thread that library did not
  // set up has a null table there: the real one crashed (docs/amdverify-r37.md), this one says so first.
  const unsigned short* table = *__ctype_b_loc();
  const __int32_t* lower = *__ctype_tolower_loc();
  if (!table || !lower) std::fprintf(stderr, "stub_hip: no character tables on the thread that calls hipInit\n"), std::abort();
  if (!(table[static_cast<unsigned char>('7')] & _ISdigit) || lower[static_cast<unsigned char>('A')] != 'a') return 999;
  if (hang_at("start", 0)) block();
  return 0;
}
int hipGetDeviceCount(int* n) { return enter("hipGetDeviceCount"), *n = 1, 0; }
int hipSetDevice(int) { return enter("hipSetDevice"), 0; }
int hipGetDevicePropertiesR0600(vgpu::amd::abi::DevicePropR0600* p, int) {
  const char* a = std::getenv("STUB_HIP_ARCH");
  std::snprintf(p->gcnArchName, sizeof p->gcnArchName, "%s:sramecc+:xnack-", a && *a ? a : "gfx942");
  std::snprintf(p->name, sizeof p->name, "stub AMD card");
  return 0;
}
int hipMemGetInfo(size_t* f, size_t* t) { return enter("hipMemGetInfo"), *f = *t = 64ull << 30, 0; }
int hipMemAddressReserve(void** p, size_t size, size_t, void* addr, unsigned long long) {
  void* r = mmap(addr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
  if (r == MAP_FAILED) return 2;
  *p = r;
  return 0;
}
int hipMemCreate(void** h, size_t size, const vgpu::amd::abi::MemAllocationProp*, unsigned long long) { return enter("hipMemCreate"), *h = reinterpret_cast<void*>(size), 0; }
// (round 36 part T) the mapped pieces, newest first: ROCm 7.2's hipMemSetAccess takes only a size that is a prefix sum of its list (hip_vm.cpp), and
// this card refuses a copy that crosses two pieces
static std::vector<std::pair<char*, size_t>> g_maps;
static bool crosses(const void* p, size_t n) {
  const char* b = static_cast<const char*>(p);
  for (const auto& [m, k] : g_maps)
    if (b >= m && b < m + k) return n > static_cast<size_t>(m + k - b);
  return false;
}
int hipMemMap(void* p, size_t size, size_t, void*, unsigned long long) {
  enter("hipMemMap");
  if (mprotect(p, size, PROT_READ | PROT_WRITE)) return 2;
  g_maps.insert(g_maps.begin(), {static_cast<char*>(p), size});
  return 0;
}
int hipMemSetAccess(void*, size_t size, const vgpu::amd::abi::MemAccessDesc*, size_t) {
  enter("hipMemSetAccess");
  size_t sum = 0;
  for (const auto& m : g_maps)
    if ((sum += m.second) >= size) return sum == size ? 0 : 1;
  return 1;
}
int hipMemsetD16(void* p, unsigned short v, size_t n) {
  enter("hipMemsetD16"), queue_wait();
  if (crosses(p, n * 2)) return 1;
  for (size_t i = 0; i < n; ++i) static_cast<unsigned short*>(p)[i] = v;
  return g_memset += n * 2, 0;
}
int hipMemsetD32(void* p, int v, size_t n) {
  enter("hipMemsetD32"), queue_wait();
  if (crosses(p, n * 4)) return 1;
  for (size_t i = 0; i < n; ++i) static_cast<int*>(p)[i] = v;
  return g_memset += n * 4, 0;
}
int hipHostRegister(void* p, size_t n, unsigned) {
  enter("hipHostRegister");
  if (!g_host.emplace(reinterpret_cast<uintptr_t>(p), n).second) return std::fprintf(stderr, "stub_hip: BAD hipHostRegister: registered twice\n"), 1;
  return ++g_registered, 0;
}
int hipHostUnregister(void* p) {
  enter("hipHostUnregister");
  if (!g_deferred.empty()) std::fprintf(stderr, "stub_hip: BAD hipHostUnregister: launches still queued\n");
  if (!g_host.erase(reinterpret_cast<uintptr_t>(p))) return std::fprintf(stderr, "stub_hip: BAD hipHostUnregister: not registered\n"), 1;
  return 0;
}
int hipHostMalloc(void** p, size_t n, unsigned) {
  enter("hipHostMalloc");
  if (!(*p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096))) return 2;
  std::memset(*p, 0x5A, n);
  return g_host[reinterpret_cast<uintptr_t>(*p)] = n, 0;
}
int hipHostFree(void* p) {
  if (!g_deferred.empty()) std::fprintf(stderr, "stub_hip: BAD hipHostFree: launches still queued\n");
  if (!g_host.erase(reinterpret_cast<uintptr_t>(p))) return std::fprintf(stderr, "stub_hip: BAD hipHostFree: not allocated\n"), 1;
  return std::free(p), 0;
}
int hipHostGetDevicePointer(void** d, void* p, unsigned) {
  enter("hipHostGetDevicePointer");
  return *d = static_cast<char*>(p) + (std::string(env("STUB_HIP_HOSTPTR")) == "other" ? 4096 : 0), 0;
}
static bool on_card(const void* p, size_t n) {   // the window, whole, or a registered host buffer
  const char* b = static_cast<const char*>(p);
  for (const auto& [m, k] : g_maps)
    if (b >= m && b < m + k) return true;
  auto it = g_host.upper_bound(reinterpret_cast<uintptr_t>(p));
  if (it != g_host.begin() && (--it, reinterpret_cast<uintptr_t>(p) + n <= it->first + it->second)) return true;
  std::fprintf(stderr, "stub_hip: BAD kernel argument %p: neither card memory nor a registered buffer\n", p);
  return false;
}
int hipMemset(void* p, int v, size_t n) {
  enter("hipMemset"), queue_wait();
  if (crosses(p, n)) return 1;
  std::memset(p, v, n);
  g_memset += n;
  return 0;
}
int hipMemcpy(void* d, const void* s, size_t n, int kind) {
  if (crosses(kind == 1 ? d : s, n)) return 1;
  enter("hipMemcpy");
  queue_wait();
  if (kind == 3) {
    if (crosses(d, n)) return 1;
    std::memcpy(d, s, n);
    return g_d2d += n, 0;
  }
  if (fail_at(kind == 1 ? "h2d" : "d2h", (kind == 1 ? g_n_h2d : g_n_d2h) + 1)) return kind == 1 ? ++g_n_h2d : ++g_n_d2h, 1;
  if (kind == 1 ? hang_at("h2d", ++g_n_h2d) : hang_at("d2h", ++g_n_d2h)) {
    block();
    if (kind != 1) std::memset(d, 0xAB, n);   // (the caller gave up long ago: what it does with `d` now must not matter)
    return 0;
  }
  std::memcpy(d, s, n);
  (kind == 1 ? g_h2d : g_d2h) += n;
  if (logging()) std::fprintf(stderr, "stub_hip: %s %zu bytes at %p\n", kind == 1 ? "h2d" : "d2h", n, kind == 1 ? d : s);
  return 0;
}
int hipMalloc(void** p, size_t n) { return enter("hipMalloc"), (*p = std::malloc(n)) ? 0 : 2; }
int hipFree(void* p) { return enter("hipFree"), queue_wait(), std::free(p), 0; }
int hipModuleLoadData(void** m, const void*) { return enter("hipModuleLoadData"), *m = &g_module_tag, 0; }
int hipModuleGetFunction(void** f, void*, const char* name) {
  enter("hipModuleGetFunction");
  const std::string n = name;
  uintptr_t k = kNone;
  if (n == "vgpu_amdcard_pagehash") k = kHash;
  else if (n.find("scale") != std::string::npos) k = kScale;
  else if (n.find("add_one") != std::string::npos) k = kAddOne;
  else if (n.find("saxpy") != std::string::npos) k = kSaxpy;
  else if (n.find("affine_card") != std::string::npos) k = kAffine;
  else if (n.find("mix_card") != std::string::npos) k = kMix;
  else if (n.find("var_card") != std::string::npos) k = kVar;
  else if (n.find("say_card") != std::string::npos) k = kSay;
  if (k == kNone) return 500;   // hipErrorNotFound
  *f = reinterpret_cast<void*>(k);
  return 0;
}
int hipModuleGetGlobal(void** p, size_t* n, void*, const char* name) {   // (a module variable: card memory of its own, as the real loader gives)
  enter("hipModuleGetGlobal");
  if (std::strncmp(name, ".str", 4) == 0) return 500;   // (a private constant: the real loader exports none, hipErrorNotFound)
  *p = std::calloc(1, 1 << 16);
  *n = 1 << 16;
  g_vars[name] = *p;
  return *p ? 0 : 2;
}
int hipModuleLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned, void*, void**, void** extra) {
  if (!extra) return 1;
  const uint8_t* a = nullptr;
  for (int i = 0; extra[i] != reinterpret_cast<void*>(0x03); i += 2)
    if (extra[i] == reinterpret_cast<void*>(0x01)) a = static_cast<const uint8_t*>(extra[i + 1]);
  if (!a) return 1;
  const uint64_t items = uint64_t{gx} * gy * gz * bx * by * bz;
  enter("hipModuleLaunchKernel");
  if (g_queue_hung && !deferring()) block();
  ++g_launches;
  const bool hash = reinterpret_cast<uintptr_t>(f) == kHash;
  const uint64_t nth = hash ? g_hashes.load() + 1 : g_launches.load() - g_hashes.load();
  if (hang_at(hash ? "hash" : "launch", nth)) {
    g_queue_hung = true;
    if (!hash) {   // every kernel here writes the buffer its first argument names, 4 bytes per work-item: half-done, wrong
      void* out;
      std::memcpy(&out, a, 8);
      std::memset(out, 0xCD, std::min<uint64_t>(items, 4096));
    }
    return 0;
  }
  if (!hash) {
    static const std::string slow = env("STUB_HIP_SLOW");
    static const uint64_t slow_n = std::strtoull(slow.c_str(), nullptr, 10);
    if (slow_n && nth == slow_n) g_done_at = std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<long>(1e6 * std::atof(slow.c_str() + slow.find(':') + 1)));
  }
  static const long launch_us = std::atol(env("STUB_HIP_LAUNCH_US"));
  if (launch_us) g_done_at = std::max(g_done_at, std::chrono::steady_clock::now() + std::chrono::microseconds(launch_us));
  if (!hash && fail_at("launch", nth)) {
    void* out;
    std::memcpy(&out, a, 8);
    queue_wait(), std::memset(out, 0xCD, std::min<uint64_t>(items, 4096));
    g_fail_sync = true;
    return 0;
  }
  if (reinterpret_cast<uintptr_t>(f) >= kAffine) {   // (resident_test.cpp: the arguments are read now, the memory when the kernel runs)
    const auto arg = [&](int at, auto v) { std::memcpy(&v, a + at, sizeof v); return v; };
    std::function<void()> run;
    using P = uint32_t*;
    if (f == reinterpret_cast<void*>(kAffine)) {   // (x, mul, add, n)
      const P x = arg(0, P{});
      const uint32_t mul = arg(8, 0u), add = arg(12, 0u), n = arg(16, 0u);
      run = [=] { if (on_card(x, n * 4ull)) for (uint32_t i = 0; i < n; ++i) x[i] = x[i] * mul + add; };
    } else if (f == reinterpret_cast<void*>(kMix)) {   // (y, x, n)
      const P y = arg(0, P{}), x = arg(8, P{});
      const uint32_t n = arg(16, 0u);
      run = [=] { if (on_card(x, n * 4ull) && on_card(y, n * 4ull)) for (uint32_t i = 0; i < n; ++i) y[i] = y[i] * 3 + x[i]; };
    } else if (f == reinterpret_cast<void*>(kVar)) {   // (x, n): x += g_step[1]; g_step[0] += 1
      const P x = arg(0, P{}), v = static_cast<P>(g_vars["g_step"]);
      const uint32_t n = arg(8, 0u);
      run = [=] { if (v && on_card(x, n * 4ull)) { for (uint32_t i = 0; i < n; ++i) x[i] += v[1]; ++v[0]; } };
    } else {   // say_card(v): one work-item prints
      const uint32_t v = arg(0, 0u);
      run = [=] { std::printf("kernel says %u\n", v); };
    }
    if (deferring()) g_deferred.push_back(std::move(run));
    else run();
    return 0;
  }
  queue_wait();   // (the others run at once, after what is queued)
  switch (reinterpret_cast<uintptr_t>(f)) {
    case kHash: {   // (base, size, first_page, out)
      uint64_t base, size, first;
      uint64_t* out;
      std::memcpy(&base, a, 8), std::memcpy(&size, a + 8, 8), std::memcpy(&first, a + 16, 8), std::memcpy(&out, a + 24, 8);
      for (uint64_t i = 0; i < gx; ++i) {
        const uint64_t off = (first + i) * 4096, n = std::min<uint64_t>(4096, size - off);
        out[i] = vgpu::amdcard::card_sig(reinterpret_cast<const uint8_t*>(base + off), n);
      }
      ++g_hashes;
      return 0;
    }
    case kScale: {   // (float* x, float s, int n)
      float* x;
      float s;
      int n;
      std::memcpy(&x, a, 8), std::memcpy(&s, a + 8, 4), std::memcpy(&n, a + 12, 4);
      for (uint64_t i = 0; i < items && i < uint64_t(n); ++i) x[i] *= s;
      return 0;
    }
    case kAddOne: {   // (int* x, int n)
      int* x;
      int n;
      std::memcpy(&x, a, 8), std::memcpy(&n, a + 8, 4);
      for (uint64_t i = 0; i < items && i < uint64_t(n); ++i) x[i] += 1;
      return 0;
    }
    case kSaxpy: {   // (float* y, const float* x, float a, int n)
      float* y;
      const float* x;
      float s;
      int n;
      std::memcpy(&y, a, 8), std::memcpy(&x, a + 8, 8), std::memcpy(&s, a + 16, 4), std::memcpy(&n, a + 20, 4);
      for (uint64_t i = 0; i < items && i < uint64_t(n); ++i) y[i] = s * x[i] + y[i];
      return 0;
    }
  }
  return 1;
}
struct StubEvent {
  uint64_t seq = 0;          // the launches before it
  bool after_hang = false;
};
int hipEventCreate(void** e) { return enter("hipEventCreate"), *e = new StubEvent, 0; }
int hipEventRecord(void* e, void*) { return enter("hipEventRecord"), *static_cast<StubEvent*>(e) = {g_run + g_deferred.size(), g_queue_hung}, 0; }
int hipEventSynchronize(void* p) {
  enter("hipEventSynchronize");
  const StubEvent e = *static_cast<StubEvent*>(p);
  if (e.after_hang) block();
  const uint64_t n = e.seq > g_run ? std::min<uint64_t>(e.seq - g_run, g_deferred.size()) : 0;
  for (uint64_t i = 0; i < n; ++i) g_deferred[i]();
  g_deferred.erase(g_deferred.begin(), g_deferred.begin() + static_cast<long>(n)), g_run += n;
  return std::exchange(g_fail_sync, false) ? 1 : 0;
}
int hipDeviceSynchronize() { return enter("hipDeviceSynchronize"), queue_wait(), std::exchange(g_fail_sync, false) ? 1 : 0; }
const char* hipGetErrorString(int e) { return e ? "stub error" : "no error"; }
}
