// Round 30 part L (patch 0110, docs/amdcard-r30.md): a simulated HIP launch on a real AMD card. Included by hip_api.cpp inside its anonymous
// namespace, just before run_launch (it needs Module, Kernel and LaunchJob). The rules that need no card are vgpu/amdcard_r30.hpp.
//
// How (write-through, the same first form as the NVIDIA path's, turbo/files/src/runtime/host_gpu.cpp): ROCm's own HIP is loaded in a link
// namespace of its own (dlmopen), so the shim keeps the names libamdhip64 and libhsa-runtime64 in the program's namespace. The card reserves the
// simulated device's 1 TiB window at the same virtual address (hipMemAddressReserve with the address asked for, checked: a card that gives another
// address is not used), and backs the part in use with 2 MiB granules. For a launch, every live allocation is copied to the card at its address,
// the module's variables to the card module's, the program's code object (the one the simulator runs, kept when it was loaded) runs there through
// hipModuleLaunchKernel with the program's own argument bytes, and everything is copied back. A launch the card refuses or fails runs in the
// simulator as before; nothing of the simulator's memory is changed until the card has finished.
//
// VGPU_HOST_GPU_AMD=1                 the switch (off by default; only under vgpu-enterprise --mode turbo)
// VGPU_HOST_GPU_AMD_VERIFY=1          run every card launch in the simulator too and compare by tolerance (host_gpu_tol.hpp); the simulator's result is kept
// VGPU_HOST_GPU_AMD_DEVICE=<n>        the card's HIP ordinal (default: the first whose processor runs the simulated profile's code)
// VGPU_HOST_GPU_AMD_ROCM=<dir>        where ROCm's libraries are (default $ROCM_PATH, then /opt/rocm): <dir>/lib/libamdhip64.so.7
// VGPU_HOST_GPU_AMD_WATCHDOG_S=<s>    the time limit of a launch or copy on the card (round 36 part O, docs/amdwatch-r36.md; derived when not set, 0: none)
// VGPU_HOST_GPU_LOG=1                 one line per launch: card, or the reason it stayed; and the summary at exit (printed anyway unless VGPU_QUIET)

namespace amdcard_r30 {

using vgpu::amdcard::Refusal;

constexpr uint64_t kGranule = 2ull << 20;
constexpr int kH2D = 1, kD2H = 2;   // hipMemcpyHostToDevice, hipMemcpyDeviceToHost

struct RealHip {
  void* lib = nullptr;
  void (*ctype_init)() = nullptr;   // (round 37 part U: the namespace's C library, see on_card_thread)
  int (*hipInit)(unsigned) = nullptr;
  int (*hipGetDeviceCount)(int*) = nullptr;
  int (*hipSetDevice)(int) = nullptr;
  int (*hipGetDevicePropertiesR0600)(vgpu::amd::abi::DevicePropR0600*, int) = nullptr;
  int (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
  int (*hipMemAddressReserve)(void**, size_t, size_t, void*, unsigned long long) = nullptr;
  int (*hipMemCreate)(void**, size_t, const vgpu::amd::abi::MemAllocationProp*, unsigned long long) = nullptr;
  int (*hipMemMap)(void*, size_t, size_t, void*, unsigned long long) = nullptr;
  int (*hipMemSetAccess)(void*, size_t, const vgpu::amd::abi::MemAccessDesc*, size_t) = nullptr;
  int (*hipMemset)(void*, int, size_t) = nullptr;
  int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
  int (*hipModuleLoadData)(void**, const void*) = nullptr;
  int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
  int (*hipModuleGetGlobal)(void**, size_t*, void*, const char*) = nullptr;
  int (*hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
  int (*hipDeviceSynchronize)() = nullptr;
  const char* (*hipGetErrorString)(int) = nullptr;
  int (*hipMalloc)(void**, size_t) = nullptr;   // (round 33 part G: the page signatures' card memory)
  int (*hipFree)(void*) = nullptr;
  // (round 37 part V) null where the library lacks them: what needs them is then not done
  int (*hipHostRegister)(void*, size_t, unsigned) = nullptr;
  int (*hipHostUnregister)(void*) = nullptr;
  int (*hipHostGetDevicePointer)(void**, void*, unsigned) = nullptr;
  int (*hipHostMalloc)(void**, size_t, unsigned) = nullptr;
  int (*hipHostFree)(void*) = nullptr;
  int (*hipMemsetD16)(void*, unsigned short, size_t) = nullptr;
  int (*hipMemsetD32)(void*, int, size_t) = nullptr;
  int (*hipEventCreate)(void**) = nullptr;   // (round 39 part m: how far the queue has got, res_settle)
  int (*hipEventRecord)(void*, void*) = nullptr;
  int (*hipEventSynchronize)(void*) = nullptr;
  int (*ns_fflush)(void*) = nullptr;   // the card's namespace has a C library, and a stdout buffer, of its own
};

struct CardModule {
  void* mod = nullptr;
  bool failed = false;
  std::map<std::string, void*> functions;
  // The module's variables: where the simulator has them (from Module::globals) and where the card's loader put them.
  struct Var {
    uint64_t sim = 0, card = 0, size = 0;
  };
  std::vector<Var> vars;
  vgpu::amdcard::At vars_at = vgpu::amdcard::At::Host;   // (round 37 part V, RESIDENT: all of the module's variables together)
};

struct Stats {
  uint64_t card = 0, sim = 0, pushed = 0, pulled = 0;
  uint64_t why[static_cast<int>(Refusal::Count)] = {};
  double card_s = 0, copy_s = 0, start_s = 0;
  vgpu::hostgpu::TolReport verify;
  uint64_t verified = 0, verify_outside_launches = 0;
};

struct Card {
  std::mutex mu;
  // (round 36 part O, vgpu/amdcard_r36_watch.hpp) every call that can wait for the card goes through guarded()
  vgpu::amdcard::WatchConfig watch = vgpu::amdcard::WatchConfig::parse(std::getenv("VGPU_HOST_GPU_AMD_WATCHDOG_S"));
  vgpu::amdcard::CardWorker worker;
  bool hung = false;               // the card is not used again in this process
  std::atomic<bool> expired{false};   // ... because a call did not come back
  std::string kernel, hung_in;     // the launch being made; what did not come back
  bool tried = false, ok = false;
  std::atomic<pthread_t> user{};   // (round 39 part m) the thread of the program that queued work first (note_caller)
  std::atomic<bool> used{false}, users{false};   // ... that there is one, and more than one
  double pending_s = 0;            // (round 37 part V, QUEUE) the limits of launches queued and not yet waited for: any later call may wait for them
  bool span_ran = false;           // (round 37 part V, ADMIT) the launch being made ran on the card and may have written the program's own memory
  std::string why;
  RealHip h;
  int dev = 0;
  std::string arch;
  uint64_t base = 0, mapped_end = 0;
  bool map_failed = false;   // (round 36 part T) a piece of the window could not be backed
  std::map<uint64_t, std::vector<uint8_t>> images;   // by Module::code_object_id: the code object as the program gave it
  std::map<uint64_t, CardModule> modules;            // by Module::code_object_id
  std::map<uint64_t, uint64_t> image_at;             // (round 37 part V) Module::globals -> code_object_id: the allocations that hold modules, not data
  std::vector<uint8_t> buf;
  Stats st;
  // A verify launch's card result, per range, compared after the simulator ran (after()).
  struct Pending {
    bool on = false;
    std::string kernel;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    std::vector<std::vector<uint8_t>> bytes;
  } pending;
};

Card& card() {
  static Card* c = new Card;   // never destroyed: the real HIP's own exit handlers may still run after the shim's statics
  return *c;
}

bool enabled() {
  // (as enterprise_turbo_allowed in vgpu/host_gpu.hpp: off under `vgpu --mode simple`, else what VGPU_HOST_GPU_AMD asks for)
  static const bool on = [] {
    if (!vgpu::amdcard::switch_on(std::getenv("VGPU_HOST_GPU_AMD"))) return false;
    const char* m = std::getenv("VGPU_ENTERPRISE_MODE");
    if (!m || std::strcmp(m, "turbo") == 0) return true;
    std::fprintf(stderr, "amdcard: VGPU_HOST_GPU_AMD=1 is not used in simple mode: run vgpu --mode turbo; mode off\n");
    return false;
  }();
  return on;
}
bool verify_on() {
  static const bool on = vgpu::amdcard::switch_on(std::getenv("VGPU_HOST_GPU_AMD_VERIFY"));
  return on;
}
bool logging() {
  static const bool on = vgpu::amdcard::switch_on(std::getenv("VGPU_HOST_GPU_LOG"));
  return on;
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- (round 36 part O, docs/amdwatch-r36.md) the time limit --------------------------------------------------------------------------------------
// exit() ends with the loader running every library's finalisers, ROCm's among them, and those wait for the queue's last command without a limit (clr:
// ~RuntimeTearDown, HostQueue::terminate). So once a call is not coming back, the finalisers of the libraries in the card's link namespace (load_real:
// ROCm's and their own copies of the C and C++ libraries, nothing of the program's) are replaced by one that does nothing. The program's exit handlers,
// destructors, output and exit status are untouched. The process's end gives the card's resources back to the kernel driver.
void no_finaliser() {}
void drop_card_finalisers(Card& c) {
  static std::atomic<bool> done{false};
  link_map* lm = nullptr;
  if (!c.h.lib || dlinfo(c.h.lib, RTLD_DI_LINKMAP, &lm) || !lm || done.exchange(true)) return;
  while (lm->l_prev) lm = lm->l_prev;
  const long page = sysconf(_SC_PAGESIZE);
  for (; lm; lm = lm->l_next) {
    uint64_t at = 0, bytes = 0;
    for (const ElfW(Dyn)* d = lm->l_ld; d && d->d_tag != DT_NULL; ++d) {
      if (d->d_tag == DT_FINI_ARRAY) at = lm->l_addr + d->d_un.d_ptr;
      if (d->d_tag == DT_FINI_ARRAYSZ) bytes = d->d_un.d_val;
    }
    if (!at || !bytes) continue;
    const uint64_t lo = at / page * page;   // (read-only after relocation)
    if (mprotect(reinterpret_cast<void*>(lo), at + bytes - lo, PROT_READ | PROT_WRITE)) {
      std::fprintf(stderr, "amdcard: cannot drop the finalisers of %s: the end of this process may wait for the card\n", lm->l_name);
      continue;
    }
    for (uint64_t i = 0; i + sizeof(void*) <= bytes; i += sizeof(void*)) *reinterpret_cast<void (**)()>(at + i) = &no_finaliser;
  }
}

constexpr int kAbandoned = -1001;

// (round 37 part V, amdcard_r37_resident.inc) RESIDENT: whether the card holds bytes the simulator does not; and the end of a program that lost them.
bool card_holds_data();
[[noreturn]] void data_lost(Card& c, const char* what);
// (Round 37 part U, docs/amdverify-r37.md) A C library sets up its per-thread character tables on the threads it starts itself and on the thread that loads it.
// The helper thread (round 36 part O) is started by the program's C library, so in the card's link namespace isdigit() and the like read a null table there: ROCm's
// hipInit died with SIGSEGV in every program that started the card. (The NVIDIA path has the same call, host_gpu_r26_libs_ns.inc.) Before the first call on a thread.
void on_card_thread(void (*ctype_init)()) {
  static thread_local bool done = false;
  if (done || !ctype_init) return;
  done = true;
  ctype_init();
}

// Runs `f` (calls to the card's HIP; an int, 0 for success) on the helper thread and waits for it at most `limit_s`. kAbandoned: it did not come back,
// now or earlier. `f` may then still be running: it holds what it uses by value or by shared_ptr, and a buffer it was given goes to keep(). With the
// limit off, `f` runs here.
int guarded(Card& c, const char* what, double limit_s, std::function<int()> f) {
  using End = vgpu::amdcard::CardWorker::End;
  if (c.hung) return kAbandoned;
  if (!c.watch.on) return on_card_thread(c.h.ctype_init), f();
  limit_s += std::min(c.pending_s, 600.0);   // (round 37 part V, QUEUE: launches queued before this call run first)
  int rc = 0;
  switch (c.worker.run([f, init = c.h.ctype_init] { return on_card_thread(init), f(); }, limit_s, &rc)) {
    case End::Done: return rc;
    case End::NoThread:   // (only at the first call, the card's start: this process then works without the limit)
      c.watch.on = false;
      return on_card_thread(c.h.ctype_init), f();
    case End::Gone:   // a forked child: the card's HIP and the helper thread are the parent's
      c.hung = true, c.ok = false;
      c.why = "forked after the card started";
      return kAbandoned;
    case End::Expired: break;
  }
  c.hung = true, c.ok = false;
  c.expired.store(true, std::memory_order_release);
  c.hung_in = what;
  c.why = std::string("no answer from the card in ") + what;
  if (card_holds_data()) data_lost(c, (std::string("the card did not finish ") + what + " in time").c_str());
  drop_card_finalisers(c);
  std::fprintf(stderr,
               "amdcard: %s: the card did not finish %s within %.3g s (VGPU_HOST_GPU_AMD_WATCHDOG_S). This program stops using the card; the simulator runs this launch and "
               "every later one. The card may still be busy or hung: check it (dmesg, amd-smi) before giving it more work.\n",
               c.kernel.c_str(), what, limit_s);
  return kAbandoned;
}

// A buffer an abandoned call may still read or write: kept for the rest of the process.
template <class T>
void keep(T& v) {
  static auto* kept = new std::vector<std::shared_ptr<void>>;   // (Card::mu is held)
  kept->push_back(std::make_shared<T>(std::move(v)));
  v = T{};
}

// Kept from report_loaded, for every module, while the switch is on: the card loads the same bytes the simulator runs.
void note_image(const Module& m, const void* image, size_t size) {
  if (!enabled() || !image || size < 4 || std::memcmp(image, "\x7F" "ELF", 4) != 0) return;   // (an offload bundle: load_module passes the ELF itself)
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  const uint8_t* b = static_cast<const uint8_t*>(image);
  c.images[m.code_object_id].assign(b, b + size);
  if (m.globals) c.image_at[m.globals] = m.code_object_id;   // (round 37 part V, RESIDENT)
}

// (round 39 part a, docs/int-r39.md) The program's threads that queue work, told by the shim's in_order() on the caller's own thread. Not to be asked in guarded(): a launch
// is made there by the stream's thread, which is never the one that exits, so every program looked like one with a second thread.
void note_caller() {
  if (!enabled()) return;
  Card& c = card();
  if (c.users.load(std::memory_order_relaxed)) return;
  if (!c.used.load(std::memory_order_acquire)) {
    static std::mutex first;
    std::lock_guard<std::mutex> g(first);
    if (!c.used.load(std::memory_order_relaxed)) return c.user.store(pthread_self()), c.used.store(true, std::memory_order_release);
  }
  if (!pthread_equal(c.user.load(std::memory_order_relaxed), pthread_self())) c.users.store(true, std::memory_order_release);
}

void delta_summary();

void route_save();
void r37_summary();
bool res_drain_at_exit(Card& c);

void summary() {
  route_save();   // (round 34 part R: the gate's per-program record, amdcard_r33_delta.inc)
  Card& c = card();
  // (round 39 part m, docs/amdcard2-r39.md) A thread of the program other than this one has queued work: it may launch again while exit() goes on, and a launch made after ROCm's
  // finalisers have run crashes in ROCm (a worker that is idle at this moment says nothing about the next one).
  const bool others = c.users.load(std::memory_order_acquire) || (c.used.load(std::memory_order_acquire) && !pthread_equal(c.user.load(), pthread_self()));
  if (others || c.worker.busy() || (c.pending_s > 0 && c.ok && !res_drain_at_exit(c))) drop_card_finalisers(c);   // (round 36 part O: exit() with a call still out, on another thread: its end is not waited for)
  const Stats& s = c.st;
  if (std::getenv("VGPU_QUIET") && !logging()) return;
  std::string why;
  for (int i = 1; i < static_cast<int>(Refusal::Count); ++i)
    if (s.why[i]) why += std::string(why.empty() ? "" : ",") + vgpu::amdcard::refusal_name(static_cast<Refusal>(i)) + ":" + std::to_string(s.why[i]);
  std::fprintf(stderr, "amdcard: card=%s launches_card=%llu launches_sim=%llu kept={%s} pushed_mib=%.1f pulled_mib=%.1f card_s=%.3f copy_s=%.3f start_s=%.3f",
               c.ok || (c.hung && !c.arch.empty()) ? c.arch.c_str() : "none", static_cast<unsigned long long>(s.card), static_cast<unsigned long long>(s.sim), why.c_str(),
               s.pushed / 1048576.0, s.pulled / 1048576.0, s.card_s, s.copy_s, s.start_s);
  if (verify_on())
    std::fprintf(stderr, " verify: launches=%llu words=%llu different=%llu outside=%llu max_abs=%.3g max_rel=%.3g launches_outside=%llu",
                 static_cast<unsigned long long>(s.verified), static_cast<unsigned long long>(s.verify.words),
                 static_cast<unsigned long long>(s.verify.different), static_cast<unsigned long long>(s.verify.outside), s.verify.max_abs,
                 s.verify.max_rel, static_cast<unsigned long long>(s.verify_outside_launches));
  delta_summary();   // (round 33 part G, amdcard_r33_delta.inc)
  r37_summary();     // (round 37 part V: nothing unless one of its switches is on)
  std::fprintf(stderr, " watchdog: on=%d expired=%d", c.watch.on ? 1 : 0, c.expired.load() ? 1 : 0);
  if (c.expired.load()) std::fprintf(stderr, " in=\"%s\"", c.hung_in.c_str());
  if (!c.ok && c.tried) std::fprintf(stderr, " why=\"%s\"", c.why.c_str());
  std::fprintf(stderr, "\n");
}

// ROCm's HIP in a link namespace of its own: the C library first (as the NVIDIA path does, host_gpu_r26_libs_ns.inc), then the libraries whose
// names the shim also answers to, by path, so the loader finds them already there when libamdhip64 asks for them.
bool load_real(Card& c) {
  std::string rocm;
  if (const char* r = std::getenv("VGPU_HOST_GPU_AMD_ROCM"); r && *r) rocm = r;
  else if (const char* r2 = std::getenv("ROCM_PATH"); r2 && *r2) rocm = r2;
  else rocm = "/opt/rocm";
  void* lc = dlmopen(LM_ID_NEWLM, "libc.so.6", RTLD_NOW | RTLD_LOCAL);
  Lmid_t ns = 0;
  if (!lc || dlinfo(lc, RTLD_DI_LMID, &ns)) {
    const char* e = dlerror();
    c.why = std::string("dlmopen of the C library failed: ") + (e ? e : "?");
    return false;
  }
  // (Round 37 part M, patch 0207, as patch 0189 for the NVIDIA driver.) The namespace's C library starts with the address of the program's array of variables, which the
  // program's next setenv may free: it gets a copy that nothing frees.
  if (char*** env = reinterpret_cast<char***>(dlsym(lc, "environ"))) *env = vgpu::hostgpu::r36ls::LiveEnv::copy(&::environ);
  for (const char* n : {"librocprofiler-register.so.0", "libhsa-runtime64.so.1", "libamd_comgr.so.3"}) {
    const std::string p = rocm + "/lib/" + n;
    dlmopen(ns, p.c_str(), RTLD_NOW | RTLD_LOCAL);   // (comgr and the register library may be absent; libamdhip64 says so if it needs them)
  }
  c.h.ctype_init = reinterpret_cast<void (*)()>(dlsym(lc, "__ctype_init"));
  const std::string hip = rocm + "/lib/libamdhip64.so.7";
  c.h.lib = dlmopen(ns, hip.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!c.h.lib) {
    const char* e = dlerror();
    c.why = "cannot load " + hip + ": " + (e ? e : "?");
    return false;
  }
  bool all = true;
#define VGPU_AC_SYM(n) all = (reinterpret_cast<void*&>(c.h.n) = dlsym(c.h.lib, #n)) != nullptr && all;
  VGPU_AC_SYM(hipInit) VGPU_AC_SYM(hipGetDeviceCount) VGPU_AC_SYM(hipSetDevice) VGPU_AC_SYM(hipGetDevicePropertiesR0600) VGPU_AC_SYM(hipMemGetInfo)
  VGPU_AC_SYM(hipMemAddressReserve) VGPU_AC_SYM(hipMemCreate) VGPU_AC_SYM(hipMemMap) VGPU_AC_SYM(hipMemSetAccess) VGPU_AC_SYM(hipMemset)
  VGPU_AC_SYM(hipMemcpy) VGPU_AC_SYM(hipModuleLoadData) VGPU_AC_SYM(hipModuleGetFunction) VGPU_AC_SYM(hipModuleGetGlobal)
  VGPU_AC_SYM(hipModuleLaunchKernel) VGPU_AC_SYM(hipDeviceSynchronize) VGPU_AC_SYM(hipGetErrorString)
  VGPU_AC_SYM(hipMalloc) VGPU_AC_SYM(hipFree)
#undef VGPU_AC_SYM
#define VGPU_AC_OPT(n) reinterpret_cast<void*&>(c.h.n) = dlsym(c.h.lib, #n);
  VGPU_AC_OPT(hipHostRegister) VGPU_AC_OPT(hipHostUnregister) VGPU_AC_OPT(hipHostGetDevicePointer) VGPU_AC_OPT(hipHostMalloc) VGPU_AC_OPT(hipHostFree) VGPU_AC_OPT(hipMemsetD16) VGPU_AC_OPT(hipMemsetD32)
  VGPU_AC_OPT(hipEventCreate) VGPU_AC_OPT(hipEventRecord) VGPU_AC_OPT(hipEventSynchronize)
#undef VGPU_AC_OPT
  reinterpret_cast<void*&>(c.h.ns_fflush) = dlsym(lc, "fflush");
  if (!all) c.why = "ROCm's libamdhip64 lacks a call this path uses";
  return all;
}

// The first launch starts the card: ROCm's HIP, the card (the one asked for, or the first whose processor runs `want_isa`), the window.
bool start(Card& c, const vgpu::MemoryManager& mem, const std::string& want_isa) {
  if (c.tried) return c.ok;
  c.tried = true;
  const double t0 = now_s();
  do {
    if (!load_real(c)) break;
    c.base = mem.va_base();
    int want = -1;
    if (const char* d = std::getenv("VGPU_HOST_GPU_AMD_DEVICE"); d && *d) want = std::atoi(d);
    struct Got {
      std::string why, arch;
      int dev = 0;
    };
    auto got = std::make_shared<Got>();
    const int e = guarded(c, "its start", c.watch.start_limit(), [h = &c.h, got, want, want_isa, base = c.base] {
      if (int r = h->hipInit(0)) return got->why = std::string("hipInit: ") + h->hipGetErrorString(r), 1;
      int n = 0;
      if (h->hipGetDeviceCount(&n) || n <= 0) return got->why = "no AMD card", 1;
      auto prop = std::make_unique<vgpu::amd::abi::DevicePropR0600>();   // (the real call fills the R0600 layout, which the shim's abi has)
      for (int i = 0; i < n && got->arch.empty(); ++i) {
        if (want >= 0 && i != want) continue;
        std::memset(prop.get(), 0, sizeof *prop);
        if (h->hipGetDevicePropertiesR0600(prop.get(), i)) continue;
        const std::string a(prop->gcnArchName, strnlen(prop->gcnArchName, sizeof prop->gcnArchName));
        if (want >= 0 || vgpu::amdcard::isa_runs_on(want_isa, a)) got->dev = i, got->arch = a;
      }
      if (got->arch.empty()) return got->why = "no card runs " + want_isa + " code", 1;
      if (h->hipSetDevice(got->dev)) return got->why = "hipSetDevice failed", 1;   // (this thread makes every later call too)
      void* p = nullptr;
      const int r = h->hipMemAddressReserve(&p, vgpu::kDeviceVaStride, 0, reinterpret_cast<void*>(base), 0);
      if (r || reinterpret_cast<uint64_t>(p) != base) {
        char t[160];
        std::snprintf(t, sizeof t, "the card did not give the simulator's address window (asked 0x%llx, got %p, %s)",
                      static_cast<unsigned long long>(base), p, r ? h->hipGetErrorString(r) : "no error");
        return got->why = t, 1;
      }
      return 0;
    });
    if (e == kAbandoned) break;   // (guarded said so)
    if (e) { c.why = got->why.empty() ? "the start failed" : got->why; break; }
    c.dev = got->dev, c.arch = got->arch;
    c.mapped_end = c.base;
    c.ok = true;
  } while (false);
  c.st.start_s = now_s() - t0;
  if (!c.ok && !c.hung && !std::getenv("VGPU_QUIET")) std::fprintf(stderr, "amdcard: %s; every launch stays in the simulator\n", c.why.c_str());
  if (c.ok && logging()) std::fprintf(stderr, "amdcard: HIP device %d (%s), window 0x%llx, %.3f s\n", c.dev, c.arch.c_str(), static_cast<unsigned long long>(c.base), c.st.start_s);
  return c.ok;
}

// (round 36 part T, docs/rdna2-r36.md) The window is backed in pieces of one size. ROCm 7.2's hipMemSetAccess adds up the sizes of the mapped pieces of
// the whole reservation, first piece first, and gives hipErrorInvalidValue unless some prefix is exactly `size` (clr hip_vm.cpp): a second mapping
// of another size failed or not by the order of its list. With equal pieces the first one always matches. A copy never crosses two pieces.
uint64_t map_chunk() {
  static const uint64_t n = [] {   // (VGPU_HOST_GPU_AMD_CHUNK_MIB: a test's smaller piece)
    const double v = vgpu::amdcard::env_double("VGPU_HOST_GPU_AMD_CHUNK_MIB", 64);
    return static_cast<uint64_t>(std::clamp(v, 2.0, 4096.0)) / 2 * kGranule;
  }();
  return n;
}
uint64_t piece(const Card& c, uint64_t card_at, uint64_t len) {
  return vgpu::amdcard::piece_len(card_at, len, c.base, c.mapped_end, map_chunk());
}

// Backs [base, hi) of the window with card memory (zeroed when first mapped).
bool ensure_mapped(Card& c, uint64_t hi) {
  hi = vgpu::amdcard::granule_end(hi - c.base, map_chunk()) + c.base;
  if (hi <= c.mapped_end) return true;
  if (c.map_failed) return false;   // (a failed piece is neither asked for again nor mapped over)
  struct Got {
    uint64_t end = 0;
    bool full = false;
    const char* step = "";
  };
  auto got = std::make_shared<Got>();
  got->end = c.mapped_end;
  const uint64_t size = map_chunk();
  const int e = guarded(c, "a memory mapping", c.watch.call_limit(hi - c.mapped_end), [h = &c.h, got, hi, size, dev = c.dev] {
    size_t freeb = 0, total = 0;
    if (h->hipMemGetInfo(&freeb, &total) || hi - got->end + (256ull << 20) > freeb) return got->full = true, 1;
    while (got->end < hi) {
      const uint64_t lo = got->end;
      vgpu::amd::abi::MemAllocationProp prop{};
      prop.type = 1;            // hipMemAllocationTypePinned
      prop.location.type = 1;   // hipMemLocationTypeDevice
      prop.location.id = dev;
      void* handle = nullptr;
      got->step = "hipMemCreate";
      int r = h->hipMemCreate(&handle, size, &prop, 0);
      if (!r) got->step = "hipMemMap", r = h->hipMemMap(reinterpret_cast<void*>(lo), size, 0, handle, 0);
      vgpu::amd::abi::MemAccessDesc ad{};
      ad.location = prop.location;
      ad.flags = 3;   // read and write
      if (!r) got->step = "hipMemSetAccess", r = h->hipMemSetAccess(reinterpret_cast<void*>(lo), size, &ad, 1);
      if (!r) got->step = "hipMemset", r = h->hipMemset(reinterpret_cast<void*>(lo), 0, size);
      if (r) return r;
      got->end = lo + size;
    }
    return 0;
  });
  if (e == kAbandoned) return false;
  c.mapped_end = got->end;
  if (e && !got->full) {
    c.map_failed = true;
    if (logging()) std::fprintf(stderr, "amdcard: mapping 0x%llx + %llu MiB failed in %s: %s\n", static_cast<unsigned long long>(got->end), static_cast<unsigned long long>(size >> 20), got->step, c.h.hipGetErrorString(e));
  }
  return e == 0;
}

CardModule* module_on_card(Card& c, const Module& m) {
  auto it = c.modules.find(m.code_object_id);
  if (it != c.modules.end()) return it->second.failed ? nullptr : &it->second;
  CardModule& cm = c.modules[m.code_object_id];
  const auto im = c.images.find(m.code_object_id);
  if (im == c.images.end()) {
    cm.failed = true;
    return nullptr;
  }
  struct Got {
    void* mod = nullptr;
    std::vector<CardModule::Var> vars;
    std::vector<std::string> names;
  };
  auto got = std::make_shared<Got>();
  std::set<std::string> own;   // r37 (0214, ADMIT or RESIDENT): constants the card's loader does not export
  if (vgpu::amdcard::admit_on() || vgpu::amdcard::resident_on()) own = vgpu::amdcard::private_constants(im->second.data(), im->second.size());
  for (const vgpu::amd::GlobalVar& g : m.object.globals) {
    if (!g.size || own.count(g.name)) continue;
    // A kernel descriptor (<kernel>.kd) is an STT_OBJECT in .rodata, so the simulator's parser lists it with the variables. It is the
    // loader's, not the program's: the card's HIP has its own, and its hipModuleGetGlobal ABORTS the process on one ("Cannot create
    // GlobalVar Obj for symbol: ....kd", clr hip_global.cpp; seen on MI350X, ROCm 7.2.4, round 32). Never ask for it.
    if (vgpu::amdcard::kernel_descriptor(g.name)) continue;
    got->vars.push_back({m.globals + g.offset, 0, g.size});
    got->names.push_back(g.name);
  }
  const int e = guarded(c, "a module load", c.watch.call_limit(im->second.size()), [h = &c.h, got, image = im->second.data()] {   // (images are kept)
    if (int r = h->hipModuleLoadData(&got->mod, image)) return r;
    for (size_t i = 0; i < got->vars.size(); ++i) {
      void* p = nullptr;
      size_t n = 0;
      if (h->hipModuleGetGlobal(&p, &n, got->mod, got->names[i].c_str()) || !p) return 1;   // a variable the card does not have: its kernels could not see the simulator's value
      got->vars[i].card = reinterpret_cast<uint64_t>(p);
      got->vars[i].size = std::min<uint64_t>(got->vars[i].size, n);
    }
    return 0;
  });
  if (e) {
    cm.failed = true;
    return nullptr;
  }
  cm.mod = got->mod;
  cm.vars = std::move(got->vars);
  return &cm;
}

bool push(Card& c, vgpu::MemoryManager& mem, uint64_t sim, uint64_t card_at, uint64_t len) {
  for (uint64_t at = 0; at < len;) {
    const uint64_t n = piece(c, card_at + at, std::min<uint64_t>(len - at, 32ull << 20));
    c.buf.resize(n);
    mem.read(sim + at, c.buf.data(), n);
    if (const int e = guarded(c, "a copy to the card", c.watch.call_limit(n), [h = &c.h, to = card_at + at, from = c.buf.data(), n] {
          return h->hipMemcpy(reinterpret_cast<void*>(to), from, n, kH2D);
        })) {
      if (e == kAbandoned) keep(c.buf);
      return false;
    }
    c.st.pushed += n;
    at += n;
  }
  return true;
}

// Fills `to` (sized by the caller) from the card. A copy that never came back may still write there: `to` is then kept and comes back empty.
int res_settle(Card& c);
bool pull(Card& c, uint64_t card_at, std::vector<uint8_t>& to) {
  if (res_settle(c)) return false;   // (round 39 part m: queued launches first, each within its own limit)
  for (uint64_t at = 0, len = to.size(); at < len;) {
    const uint64_t n = piece(c, card_at + at, std::min<uint64_t>(len - at, 32ull << 20));
    if (const int e = guarded(c, "a copy from the card", c.watch.call_limit(n), [h = &c.h, dst = to.data() + at, from = card_at + at, n] {
          return h->hipMemcpy(dst, reinterpret_cast<const void*>(from), n, kD2H);
        })) {
      if (e == kAbandoned) keep(to);
      return false;
    }
    c.st.pulled += n;
    at += n;
  }
  return true;
}

// Round 33 part G: delta copies and the size gate (VGPU_HOST_GPU_AMD_DELTA / _GATE, vgpu/amdcard_r33.hpp).
#include "amdcard_r33_delta.inc"
// Round 37 part V: pinned memory and printing kernels (VGPU_HOST_GPU_AMD_ADMIT); results left on the card, launches queued (_RESIDENT, _QUEUE).
bool start(Card& c, const vgpu::MemoryManager& mem, const std::string& want_isa);
#include "amdcard_r37_admit.inc"
#include "amdcard_r37_resident.inc"

Refusal refuse(Card& c, const LaunchJob& job, Refusal r) {
  if (c.hung) {   // (round 36 part O) whatever step gave up, this is why; and the records have no use any more
    r = Refusal::Hung;
    const DeltaLock dg(delta());
    delta().sigs.clear();
  }
  if (c.span_ran) host_half_done(c, "its results could not be copied back");   // (round 37 part V)
  res_before_sim(c);   // (round 37 part V: what only the card holds comes back first)
  ++c.st.why[static_cast<int>(r)];
  ++c.st.sim;
  sim_runs(job);   // (round 33: the simulator runs it; its pages are hashed before the next push, and its time teaches the gate)
  t_sim_kept = r == Refusal::Gate;
  if (logging()) std::fprintf(stderr, "amdcard: %s stays in the simulator: %s\n", job.kernel->name.c_str(), vgpu::amdcard::refusal_name(r));
  return r;
}

// Before the simulator runs `job`. True: the card ran it and the simulator's memory holds its result (run_launch returns). False: the simulator
// runs it (refused, or a verify launch, whose card result after() compares).
bool before(const LaunchJob& job) {
  if (!enabled()) return false;
  Card& c = card();
  std::unique_lock<std::shared_mutex> copies(res().ops);   // (round 37 part V; round 38 part I: with or without RESIDENT, no copy or fill of the program's is half done)
  std::lock_guard<std::mutex> g(c.mu);
  static const bool summary_at_exit = (std::atexit(summary), true);   // (round 33: also when the gate never starts the card)
  (void)summary_at_exit;
  c.pending.on = false;
  t_route_key = 0;   // (round 34 part R: set by gate_takes for the launch it decides)
  vgpu::MemoryManager& mem = job.device->memory();
  const Module& m = *job.module;
  const Kernel& k = *job.kernel;
  vgpu::amdcard::LaunchShape shape;
  shape.hsa_packet = job.kernarg_at != 0;
  shape.cooperative = job.cooperative;
  shape.grid_items = job.grid_items[0] || job.grid_items[1] || job.grid_items[2];
  shape.peers = !job.peers.empty();
  shape.linked = !m.members.empty();
  shape.profiler = profiler() != nullptr;
  const std::vector<vgpu::MemoryManager::HostSpan> spans_now = mem.host_spans();
  shape.host_memory = !spans_now.empty() && !vgpu::amdcard::admit_on();
  shape.admit_hostcall = vgpu::amdcard::admit_on();
  for (const vgpu::amd::KernelArg& a : k.args)
    if (a.hidden()) shape.hidden_kinds.push_back(a.kind);
  if (const Refusal r = vgpu::amdcard::shape_refusal(shape); r != Refusal::None) return refuse(c, job, r), false;
  if (!c.images.count(m.code_object_id)) return refuse(c, job, Refusal::NoImage), false;
  if (c.hung) return refuse(c, job, Refusal::Hung), false;   // (round 36 part O)
  c.kernel = k.name;
  // (round 38 part I, docs/amdcard-r38.md) Another thread's launch is running in the simulator. Its pages would be signed for the records before it has finished
  // writing them, and what comes back from the card could be written over its results: this launch runs beside it, in the simulator. (It must not wait: the other
  // kernel may be waiting for this one.)
  if (!verify_on() && res().sim_running) return refuse(c, job, Refusal::Gate), false;
  if (res().active) {   // (round 37 part V) the card is running and holds the program's memory: the launch goes there
    if (const Refusal r = res_launch(c, job, spans_now); r != Refusal::None) return refuse(c, job, r), false;
    return true;
  }
  const auto ranges = mem.live_ranges();
  // (round 33 part G, VGPU_HOST_GPU_AMD_GATE=1) a launch the simulator does faster than the card's start, copies and launch stays here; the card
  // does not even start for a program whose launches all stay
  if (!gate_takes(c, job, ranges, mem) && !res_pays(job)) return refuse(c, job, Refusal::Gate), false;
  const std::string isa = isa_of(c, m);
  if (!start(c, mem, job.device->profile().gcn_arch_full)) return refuse(c, job, Refusal::CardError), false;
  const double t_card0 = now_s();   // (round 34 part R: the card's time for this launch, after the start, for the route record)
  if (!vgpu::amdcard::isa_runs_on(isa, c.arch)) return refuse(c, job, Refusal::Arch), false;
  if (!c.watch.on) on_card_thread(c.h.ctype_init), c.h.hipSetDevice(c.dev);   // (the helper thread set it once, at the start)
  if (vgpu::amdcard::resident_on()) {   // (round 37 part V: from the first card launch on)
    if (const Refusal r = res_launch(c, job, spans_now); r != Refusal::None) return refuse(c, job, r), false;
    return true;
  }
  CardModule* cm = module_on_card(c, m);
  void* f = nullptr;
  if (cm) {
    if (auto it = cm->functions.find(k.name); it != cm->functions.end()) f = it->second;
    else {
      auto got = std::make_shared<void*>(nullptr);
      if (!guarded(c, "a kernel's lookup", c.watch.call_limit(0), [h = &c.h, got, mod = cm->mod, name = k.name] { return h->hipModuleGetFunction(got.get(), mod, name.c_str()); }))
        f = cm->functions[k.name] = *got;
    }
  }
  if (!f) return refuse(c, job, Refusal::CardLoad), false;
  uint64_t hi = c.base;
  for (const auto& [b, n] : ranges) {
    if (b < c.base || b + n > c.base + vgpu::kDeviceVaStride) return refuse(c, job, Refusal::HostMemory), false;
    hi = std::max(hi, b + n);
  }
  if (!ensure_mapped(c, hi)) return refuse(c, job, Refusal::Memory), false;
  if (!spans_now.empty() && !host_on_card(c, mem, spans_now)) return refuse(c, job, Refusal::HostMemory), false;   // (round 37 part V, ADMIT)
  const bool prints = admit_hostcall(c, k);
  const double t0 = now_s();
  const bool deltas = vgpu::amdcard::delta_on() && !verify_on();   // (verify compares every word: it copies everything, as before)
  if (deltas) {
    delta_attach(mem);
    if (&mem != delta().owner) return refuse(c, job, Refusal::HostMemory), false;
    if (!delta_push(c, mem, ranges)) return refuse(c, job, Refusal::CardError), false;
  } else {
    for (const auto& [b, n] : ranges)
      if (!push(c, mem, b, b, n)) return refuse(c, job, Refusal::CardError), false;
  }
  for (const CardModule::Var& v : cm->vars)
    if (!push(c, mem, v.sim, v.card, v.size)) return refuse(c, job, Refusal::CardError), false;
  std::vector<vgpu::amdcard::ArgSpan> spans;
  for (const vgpu::amd::KernelArg& a : k.args) spans.push_back({a.offset, a.size, a.hidden()});
  std::vector<uint8_t> args(job.args);
  size_t nbytes = std::min<size_t>(vgpu::amdcard::explicit_bytes(spans, static_cast<uint32_t>(args.size())), args.size());
  args.resize(std::max<size_t>(nbytes, 8));
  const double limit_s = launch_limit(c, job);
  const double t1 = now_s();
  auto ran = std::make_shared<bool>(false);   // (round 37 part V: the card took the launch)
  const int r = guarded(c, "the kernel", limit_s, [ran, h = &c.h, f, grid = job.grid, block = job.block, shared = job.shared, args = std::move(args), nbytes, prints]() mutable {
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &nbytes, HIP_LAUNCH_PARAM_END};
    const int e = h->hipModuleLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, nullptr, nullptr, nbytes ? extra : nullptr);
    *ran = !e;
    const int w = e ? e : h->hipDeviceSynchronize();
    if (prints && h->ns_fflush) h->ns_fflush(nullptr);   // (round 37 part V: what the kernel printed is out before the program goes on)
    return w;
  });
  const double t2 = now_s();
  if (r && !spans_now.empty() && (r == kAbandoned || *ran)) host_half_done(c, r == kAbandoned ? "did not finish in time" : c.h.hipGetErrorString(r));   // (round 37 part V)
  c.span_ran = !r && !spans_now.empty();
  if (r == kAbandoned) {
    route_card_lost();   // (the next run of the program keeps this shape in the simulator)
    return refuse(c, job, Refusal::Hung), false;
  }
  if (r) {
    if (logging()) std::fprintf(stderr, "amdcard: %s failed on the card: %s\n", k.name.c_str(), c.h.hipGetErrorString(r));
    if (deltas) {   // (what the card holds now is not known: every allocation starts over at the next card launch)
      const DeltaLock dg(delta());
      delta().sigs.clear();
    }
    return refuse(c, job, Refusal::CardError), false;
  }
  c.st.card_s += t2 - t1;
  if (verify_on()) {   // the card's result kept aside; the simulator runs the launch and after() compares
    c.pending.on = true;
    c.pending.kernel = k.name;
    c.pending.ranges = ranges;
    c.pending.bytes.assign(ranges.size(), {});
    for (size_t i = 0; i < ranges.size(); ++i) {
      c.pending.bytes[i].resize(ranges[i].second);
      if (!pull(c, ranges[i].first, c.pending.bytes[i])) {
        c.pending.on = false;
        break;
      }
    }
    c.st.copy_s += (t1 - t0) + (now_s() - t2);
    ++c.st.sim;
    sim_runs(job);
    return false;
  }
  // Pulled into a whole copy first, then written: a copy that fails leaves the simulator's memory as it was, and the launch runs there.
  std::vector<std::vector<uint8_t>> out(deltas ? 0 : ranges.size());
  for (size_t i = 0; i < out.size(); ++i) {
    out[i].resize(ranges[i].second);
    if (!pull(c, ranges[i].first, out[i])) return refuse(c, job, Refusal::CardError), false;
  }
  std::vector<std::vector<uint8_t>> vout(cm->vars.size());
  for (size_t i = 0; i < cm->vars.size(); ++i) {
    vout[i].resize(cm->vars[i].size);
    if (!pull(c, cm->vars[i].card, vout[i])) {
      if (deltas) {
        const DeltaLock dg(delta());
        delta().sigs.clear();
      }
      return refuse(c, job, Refusal::CardError), false;
    }
  }
  // (round 33: with deltas, only the pages the card changed come back, written here once all of them have arrived)
  if (deltas && !delta_pull(c, mem, ranges)) return refuse(c, job, Refusal::CardError), false;
  for (size_t i = 0; i < out.size(); ++i) mem.write(ranges[i].first, out[i].data(), out[i].size());
  for (size_t i = 0; i < cm->vars.size(); ++i) mem.write(cm->vars[i].sim, vout[i].data(), vout[i].size());
  c.span_ran = false;
  c.st.copy_s += (t1 - t0) + (now_s() - t2);
  route_card_done(now_s() - t_card0);
  ++c.st.card;
  if (logging()) std::fprintf(stderr, "amdcard: %s on the card, %.3f ms\n", k.name.c_str(), (t2 - t1) * 1e3);
  return true;
}

// After the simulator ran a verify launch: its memory against the card's, by tolerance (VGPU_HOST_GPU_RTOL / ATOL / TOL_TYPE as the NVIDIA path).
void after(const LaunchJob& job) {
  if (!enabled()) return;
  sim_done(job);   // (round 33: the simulator's time for this kernel, for the gate)
  if (!verify_on()) return;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  if (!c.pending.on) return;
  c.pending.on = false;
  vgpu::hostgpu::Tolerance t;
  if (const char* v = std::getenv("VGPU_HOST_GPU_RTOL")) vgpu::hostgpu::parse_tolerance(v, &t.rtol);
  if (const char* v = std::getenv("VGPU_HOST_GPU_ATOL")) vgpu::hostgpu::parse_tolerance(v, &t.atol);
  if (const char* v = std::getenv("VGPU_HOST_GPU_TOL_TYPE")) vgpu::hostgpu::parse_reading(v, &t.reading);
  vgpu::MemoryManager& mem = job.device->memory();
  vgpu::hostgpu::TolReport rep;
  std::vector<uint8_t> sim;
  for (size_t i = 0; i < c.pending.ranges.size(); ++i) {
    const auto [b, n] = c.pending.ranges[i];
    sim.resize(n);
    mem.read(b, sim.data(), n);
    vgpu::hostgpu::compare_words(c.pending.bytes[i].data(), sim.data(), b, n, t, rep);
  }
  c.st.verify.add(rep);
  ++c.st.verified;
  if (rep.outside) ++c.st.verify_outside_launches;
  if (logging() || rep.outside)
    std::fprintf(stderr, "amdcard: verify %s: words=%llu different=%llu outside=%llu max_rel=%.3g\n", c.pending.kernel.c_str(),
                 static_cast<unsigned long long>(rep.words), static_cast<unsigned long long>(rep.different),
                 static_cast<unsigned long long>(rep.outside), rep.max_rel);
  c.pending.bytes.clear();
}

}  // namespace amdcard_r30
