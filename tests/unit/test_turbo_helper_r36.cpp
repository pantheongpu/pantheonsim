// Round 36 part V (patch 0158, docs/helper-r36.md): VGPU_HOST_GPU_HELPER. Both ends of the helper on a fake driver: the card's memory is a memfd mapped at
// the card's address, so an exported handle outlives a killed helper as the real driver's does [measured on an A10G, scripts/r36-helper/survive.c].
// The helper is a forked process here, and is killed for real. No card.
#include "vgpu/host_gpu_history.hpp"
#include "vgpu/host_gpu_r36_helper.hpp"

#include <functional>
#include <sys/wait.h>

#include "vtest.hpp"

using namespace vgpu::hostgpu;
using r36h::u64;

namespace {

constexpr u64 kWindow = 1ull << 30, kMiB = 1ull << 20;
constexpr size_t kJournalOver = r36h::kJournalWrite + 4096;
// The card's window: held from the start, so that nothing else of this process, nor of the forked ones, is ever put there.
const u64 kBase = reinterpret_cast<u64>(::mmap(nullptr, kWindow, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));

// ---- the fake driver ----
struct Shared {   // of the test and its helpers
  std::atomic<bool> no_room{false};   // the card has no memory left
  std::atomic<int> fail_at{-1};   // the helper's launch that fails
  std::atomic<int> kill_at{-1};   // the helper's launch to die in, half done
  std::atomic<int> launches{0}, sessions_mem{0};
  // (patch 0170) the fake cuBLAS in the helper: calls made, the one to die in, the one to refuse, handles made, whether it can be loaded
  std::atomic<int> libs{0}, lib_kill_at{-1}, lib_refuse_at{-1}, lib_opens{0}, dnn_plans{0};
  std::atomic<bool> lib_missing{false};
  // (patch 0206) the helper's contexts: those there are now, those made so far, no room for one; card memory another process has; the lives handed on
  std::atomic<int> ctx{0}, ctx_made{0}, again{0};
  std::atomic<bool> no_ctx{false};
  std::atomic<size_t> other{0};
};
Shared* g_sh = [] {
  void* p = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  return new (p) Shared;
}();
bool g_is_helper = false;
int g_starts = 0;          // driver starts in this process
size_t g_card_used = 0;
struct FakeModule { std::string text; uint32_t word[16] = {}; };
struct FakeFn { FakeModule* m; std::string name; int attr = 0; };
std::vector<std::unique_ptr<FakeModule>> g_modules;   // (kept to the end: the driver frees them at a process's exit)
std::vector<std::unique_ptr<FakeFn>> g_fns;

int f_ok0() { return 0; }
int f_init(unsigned) { return 0; }
int f_dev(int* d, int) { return *d = 7, 0; }
int f_count(int* n) { return *n = 1, 0; }
int f_attr(int* v, int a, int d) { return *v = d == 7 ? 100 + a : -1, 0; }
int f_retain(void** c, int) {
  if (g_is_helper && g_sh->no_ctx) return 2;
  if (g_is_helper) ++g_sh->ctx, ++g_sh->ctx_made;
  return *c = &g_starts, 0;
}
int f_give(int) { return g_is_helper ? void(--g_sh->ctx) : void(), 0; }
int f_set(void*) { return 0; }
int f_reserve(u64* p, size_t n, size_t, u64 at, u64) {
  void* r = ::mmap(reinterpret_cast<void*>(at), n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | (at == kBase ? MAP_FIXED : 0), -1, 0);
  return *p = reinterpret_cast<u64>(r), r == MAP_FAILED ? 2 : 0;
}
int f_free(u64 p, size_t n) {
  if (p == kBase) return ::mmap(reinterpret_cast<void*>(p), n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED;
  return ::munmap(reinterpret_cast<void*>(p), n);
}
int f_create(u64* h, size_t n, const r36h::Mem* m, u64) {
  if (g_is_helper && g_sh->no_room) return 2;
  if (n > 256 * kMiB) return 2;
  if (g_is_helper && m->handles != r36h::kFdHandle) return 1;
  const int fd = static_cast<int>(::syscall(SYS_memfd_create, "card", 0));
  if (::ftruncate(fd, static_cast<off_t>(n))) return 2;
  g_card_used += n;
  return *h = static_cast<u64>(fd) + 1000, 0;
}
int f_release(u64 h) {
  struct stat st;
  ::fstat(static_cast<int>(h - 1000), &st);
  g_card_used -= static_cast<size_t>(st.st_size);
  return ::close(static_cast<int>(h - 1000));
}
int f_map(u64 va, size_t n, size_t, u64 h, u64) {
  return ::mmap(reinterpret_cast<void*>(va), n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, static_cast<int>(h - 1000), 0) == MAP_FAILED ? 1 : 0;
}
int f_unmap(u64 va, size_t n) { return ::mmap(reinterpret_cast<void*>(va), n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == MAP_FAILED; }
int f_access(u64, size_t, const r36h::Access* a, size_t) { return a->flags == 3 ? 0 : 1; }
int f_export(void* out, u64 h, int, u64) {
  const int fd = ::dup(static_cast<int>(h - 1000));
  return std::memcpy(out, &fd, sizeof fd), 0;
}
int f_import(u64* h, void* fd, int) { return *h = static_cast<u64>(::dup(static_cast<int>(reinterpret_cast<intptr_t>(fd)))) + 1000, 0; }
int f_set8(u64 p, unsigned char v, size_t n) { return std::memset(reinterpret_cast<void*>(p), v, n), 0; }
int f_htod(u64 p, const void* h, size_t n) { return std::memcpy(reinterpret_cast<void*>(p), h, n), 0; }
int f_dtoh(void* h, u64 p, size_t n) { return std::memcpy(h, reinterpret_cast<void*>(p), n), 0; }
int f_dtod(u64 a, u64 b, size_t n) { return std::memmove(reinterpret_cast<void*>(a), reinterpret_cast<void*>(b), n), 0; }
int f_htoda(u64 p, const void* h, size_t n, void*) { return f_htod(p, h, n); }
int f_dtoha(void* h, u64 p, size_t n, void*) { return f_dtoh(h, p, n); }
int f_info(size_t* f, size_t* t) { return *t = 1024 * kMiB, *f = *t - g_card_used - g_sh->other, 0; }
int f_hreg(void*, size_t, unsigned) { return 0; }
int f_hunreg(void*) { return 0; }
int f_hptr(u64* d, void* p, unsigned) { return *d = reinterpret_cast<u64>(p), 0; }
int f_evc(void** e, unsigned) { return *e = &g_starts, 0; }
int f_evr(void*, void*) { return 0; }
int f_evs(void*) { return 0; }
int f_load(void** m, const void* text) {
  if (std::strcmp(static_cast<const char*>(text), "module") != 0) return 200;
  g_modules.push_back(std::make_unique<FakeModule>(FakeModule{static_cast<const char*>(text)}));
  return *m = g_modules.back().get(), 0;
}
int f_unload(void*) { return 0; }
int f_getfn(void** f, void* m, const char* n) { return g_fns.push_back(std::make_unique<FakeFn>(FakeFn{static_cast<FakeModule*>(m), n})), *f = g_fns.back().get(), 0; }
int f_global(u64* p, size_t* n, void* m, const char*) { return *p = reinterpret_cast<u64>(static_cast<FakeModule*>(m)->word), *n = 64, 0; }
int f_fset(void* f, int, int v) { return static_cast<FakeFn*>(f)->attr = v, 0; }
int f_fget(int* v, int, void* f) { return *v = static_cast<FakeFn*>(f)->attr, 0; }
int f_occ(int* v, void*, int b, size_t) { return *v = 2 * b, 0; }
// x[i] = x[i] * 3 + a + the module's global word, i < n. Not idempotent: run twice, or on a half written x, it shows.
constexpr uint32_t kTraps = 0xdead;   // the argument that makes the fake kernel assert half way; the synchronize says so, as CUDA's does
int g_trapped = 0;
int f_sync() { return g_trapped; }
int f_launch(void* fn, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void** p, void**) {
  auto* f = static_cast<FakeFn*>(fn);
  auto* x = *static_cast<uint32_t**>(p[0]);
  const uint32_t n = *static_cast<uint32_t*>(p[1]), a = *static_cast<uint32_t*>(p[2]), g = f->m->word[0];
  const int at = g_is_helper ? g_sh->launches++ : -1;
  for (uint32_t i = 0; i < n; ++i) {
    if (at >= 0 && at == g_sh->fail_at) return 700;
    if (at >= 0 && at == g_sh->kill_at && i == n / 2) ::raise(SIGKILL);
    if (i == n / 2 && a == kTraps) return g_trapped = 710, 0;
    x[i] = x[i] * 3 + a + g;
  }
  return 0;
}
int f_coop(void* f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned h, void* s, void** p) { return f_launch(f, a, b, c, d, e, g, h, s, p, nullptr); }
int f_version(int* v) { return *v = 13000, 0; }
// (the card's own memory, for the libraries' workspace and lists: anywhere outside the window)
// The runtime keeps its libraries until the process ends: what they hold is still reachable here, so the leak check sees only what is really lost.
template <class T>
T* kept(T* p) {
  static std::mutex m;
  static auto& all = *new std::vector<void*>;
  std::lock_guard<std::mutex> g(m);
  return all.push_back(p), p;
}
int f_alloc(u64* p, size_t n) { return *p = reinterpret_cast<u64>(kept(std::calloc(1, n))), 0; }
int f_mfree(u64 p) { return std::free(reinterpret_cast<void*>(p)), 0; }

// ---- the fake cuBLAS (patch 0170) ----
// A "product" of m words: c[i] = c[i] * 5 + a[i] + b[i] + alpha + the math mode. Not idempotent, as f_launch.
struct FakeBlas { int math = -7; };
int b_create(void** h) { return *h = kept(new FakeBlas), g_is_helper ? void(++g_sh->lib_opens) : void(), 0; }
int b_math(void* h, int m) { return static_cast<FakeBlas*>(h)->math = m, 0; }
int b_ptr(void*, int m) { return m; }
int b_ws(void*, void* p, size_t n) { return p && n ? 0 : 1; }
int product(int math, const void* al, const void* a, const void* b, void* c, int m) {
  const int at = g_is_helper ? g_sh->libs++ : -1;
  if (at >= 0 && at == g_sh->lib_refuse_at) return 15;
  float f;
  std::memcpy(&f, al, 4);
  for (int i = 0; i < m; ++i) {
    if (at >= 0 && at == g_sh->lib_kill_at && i == m / 2) ::raise(SIGKILL);
    auto* x = static_cast<uint32_t*>(c) + i;
    *x = *x * 5 + static_cast<const uint32_t*>(a)[i] + static_cast<const uint32_t*>(b)[i] + static_cast<uint32_t>(f) + static_cast<uint32_t>(math);
  }
  return 0;
}
int b_gemm(void* h, int, int, int m, int, int, const void* al, const void* a, int, int, const void* b, int, int, const void*, void* c, int, int, int, int) {
  return product(static_cast<FakeBlas*>(h)->math, al, a, b, c, m);
}
int b_strided(void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long, const void*, void*, int, int, long long, int, int, int) { return 15; }
int b_batched(void* h, int, int, int m, int, int, const void* al, const void* const* a, int, int, const void* const* b, int, int, const void*, void* const* c, int, int, int n, int, int) {
  for (int i = 0; i < n; ++i)
    if (const int r = product(static_cast<FakeBlas*>(h)->math, al, a[i], b[i], c[i], m)) return r;
  return 0;
}
template <class... A>
int b_no(A...) { return 15; }
int l_create(void** h) { return *h = &g_starts, 0; }
int l_desc(void** d, int, int) { return *d = new int(0), 0; }
int l_desc_set(void* d, int attr, const void* v, size_t n) { return attr == 9 && n == 4 ? (std::memcpy(d, v, 4), 0) : 1; }   // (what the product adds)
int l_free(void* d) { return delete static_cast<int*>(d), 0; }
int l_layout(void** l, int, uint64_t rows, uint64_t, int64_t) { return *l = new int(static_cast<int>(rows)), 0; }
int l_set(void*, int, const void*, size_t) { return 0; }
int l_heur(void*, void*, void*, void*, void*, void*, void*, int, void*, int* got) { return *got = 1, 0; }
int l_matmul(void*, void* d, const void* al, const void* a, void* la, const void* b, void*, const void*, const void*, void*, void* out, void*, const void*, void*, size_t, void*) {
  return product(*static_cast<int*>(d), al, a, b, out, *static_cast<int*>(la));
}
bool load_fake(r36hl::Fns* f, const std::string& dir, int ver) {
  if (dir != "/libs" || ver != 13 || (g_is_helper && g_sh->lib_missing)) return false;
  f->create = b_create, f->set_math = b_math, f->set_pointer = b_ptr, f->set_ws = b_ws, f->gemm = b_gemm, f->gemm_strided = b_strided, f->gemm_batched = b_batched;
  f->strsm = b_no, f->dtrsm = b_no, f->strsm_batched = b_no, f->dtrsm_batched = b_no;
  f->lt_create = l_create, f->desc_create = l_desc, f->desc_set = l_desc_set, f->desc_destroy = l_free, f->layout_create = l_layout, f->layout_set = l_set, f->layout_destroy = l_free;
  f->pref_create = l_create, f->pref_set = l_set, f->pref_destroy = [](void*) { return 0; }, f->heuristic = l_heur, f->matmul = l_matmul;
  return true;
}

// The fake cuDNN: a forward convolution of n words, y[i] = y[i] * 5 + x[i] + w[i] + alpha; the algorithm asks for a workspace and must get it.
int d_new(void** d) { return *d = kept(new int(0)), 0; }
int d_free(void* d) { return delete static_cast<int*>(d), 0; }
int d_tensor(void* d, int, int, const int* dims, const int*) { return *static_cast<int*>(d) = dims[0], 0; }
int d_filter(void* d, int, int, int, const int* dims) { return *static_cast<int*>(d) = dims[0], 0; }
int d_algo(void*, void*, void*, void*, void*, int, int* got, void* perf) {
  struct P { int algo, status; float time; size_t memory; } p{5, 0, 0, 4096};
  return std::memcpy(perf, &p, sizeof p), ++g_sh->dnn_plans, *got = 1, 0;
}
int d_fwd(void*, const void* al, void* xd, const void* x, void*, const void* w, void*, int algo, void* ws, size_t n, const void*, void*, void* y) {
  return algo == 5 && ws && n == 4096 ? product(0, al, x, w, y, *static_cast<int*>(xd)) : 3;
}
int d_bn(void*, int, const void* al, const void*, void* xd, const void* x, void*, void* y, void*, const void* s, const void*, const void*, const void*, double) {
  return product(0, al, x, s, y, *static_cast<int*>(xd));
}
bool load_fake_dnn(r36hl::DnnFns* f, const std::string& dir) {
  if (dir != "/dnn" || (g_is_helper && g_sh->lib_missing)) return false;
  f->create = [](void** h) { return *h = &g_starts, g_is_helper ? void(++g_sh->lib_opens) : void(), 0; };
  f->tensor_create = f->filter_create = f->conv_create = d_new, f->tensor_destroy = f->filter_destroy = f->conv_destroy = d_free;
  f->tensor_set = d_tensor, f->filter_set = d_filter, f->conv_set = [](void*, int, const int*, const int*, const int*, int, int) { return 0; };
  f->conv_groups = f->conv_math = [](void*, int) { return 0; };
  f->fwd_algo = f->data_algo = f->filter_algo = d_algo, f->fwd = f->data = f->filter = d_fwd, f->bn_inference = d_bn;
  f->bn_training = [](void*, int, const void*, const void*, void*, const void*, void*, void*, void*, const void*, const void*, double, void*, void*, double, void*, void*) { return 9; };
  return true;
}
const r36hl::Loads g_loads{load_fake, load_fake_dnn};

r36h::Drv fake() {
  r36h::Drv d;
  d.cuInit = f_init, d.cuDeviceGet = f_dev, d.cuDeviceGetCount = f_count, d.cuDeviceGetAttribute = f_attr, d.cuDevicePrimaryCtxRetain = f_retain;
  d.cuDevicePrimaryCtxRelease = f_give;
  d.cuCtxSetCurrent = f_set, d.cuCtxSynchronize = f_sync, d.cuMemAddressReserve = f_reserve, d.cuMemAddressFree = f_free, d.cuMemCreate = f_create;
  d.cuMemRelease = f_release, d.cuMemMap = f_map, d.cuMemUnmap = f_unmap, d.cuMemSetAccess = f_access, d.cuMemExportToShareableHandle = f_export;
  d.cuMemImportFromShareableHandle = f_import, d.cuMemsetD8 = f_set8, d.cuMemcpyHtoD = f_htod, d.cuMemcpyDtoH = f_dtoh, d.cuMemcpyDtoD = f_dtod;
  d.cuMemcpyHtoDAsync = f_htoda, d.cuMemcpyDtoHAsync = f_dtoha, d.cuMemGetInfo = f_info, d.cuMemHostRegister = f_hreg, d.cuMemHostUnregister = f_hunreg;
  d.cuMemHostGetDevicePointer = f_hptr, d.cuEventCreate = f_evc, d.cuEventRecord = f_evr, d.cuEventSynchronize = f_evs, d.cuEventDestroy = f_hunreg;
  d.cuModuleLoadData = f_load, d.cuModuleUnload = f_unload, d.cuModuleGetFunction = f_getfn, d.cuModuleGetGlobal = f_global, d.cuFuncSetAttribute = f_fset;
  d.cuFuncGetAttribute = f_fget, d.cuOccupancyMaxActiveBlocksPerMultiprocessor = f_occ, d.cuLaunchKernel = f_launch, d.cuLaunchCooperativeKernel = f_coop;
  d.cuDriverGetVersion = f_version, d.cuMemAlloc = f_alloc, d.cuMemFree = f_mfree;
  return d;
}
bool start_fake(r36h::Drv* d, int* dev, void** ctx) { return *d = fake(), *dev = 7, *ctx = &g_starts, ++g_starts, true; }

// ---- a helper of its own directory ----
struct Helper {
  std::string dir, base;
  pid_t pid = 0;
  r36h::LibsAhead ahead;
  explicit Helper(r36h::Life idle = 30, r36h::LibsAhead a = {}) : ahead(std::move(a)) {
    char t[] = "/tmp/vgpu-helper-test-XXXXXX";
    dir = ::mkdtemp(t);
    base = dir + "/k";
    start(idle);
  }
  void start(r36h::Life idle) {
    g_sh->ctx = 0, g_sh->ctx_made = 0, g_sh->again = 0, g_sh->no_ctx = false, g_sh->other = 0;
    g_sh->launches = 0, g_sh->kill_at = -1, g_sh->fail_at = -1, g_sh->no_room = false;
    g_sh->libs = 0, g_sh->lib_kill_at = -1, g_sh->lib_refuse_at = -1, g_sh->lib_opens = 0, g_sh->dnn_plans = 0, g_sh->lib_missing = false;
    if (const int fd = ::open((base + ".lock").c_str(), O_WRONLY); fd >= 0) r36h::set_state(fd, 0), ::close(fd);   // (a killed one's last word)
    if ((pid = ::fork()) == 0) {
      g_is_helper = true;
      const std::function<void(const r36h::Life&)> again = [&](const r36h::Life& l) {   // (the process goes on without a new program; its context goes with the old one's)
        ++g_sh->again, g_sh->ctx = 0;
        ::fcntl(l.lock, F_SETFD, 0);
        ::_exit(r36h::helper_life(base, 0, r36h::Life::from(l.text()), start_fake, g_loads, ahead, again));
      };
      ::_exit(r36h::helper_life(base, 0, idle, start_fake, g_loads, ahead, again));
    }
    wait_state(idle.card == 0 ? 'd' : 'w');
  }
  bool wait_state(char c) const {
    for (int i = 0; i < 4000; ++i, ::usleep(1000))
      if (r36h::state(base) == c && ((c != 'w' && c != 'd') || ::access((base + ".sock").c_str(), F_OK) == 0)) return true;
    return false;
  }
  int end(int sig) {
    int st = 0;
    if (pid <= 0) return -1;
    if (sig) ::kill(pid, sig);
    ::waitpid(pid, &st, 0);
    pid = 0;
    return st;
  }
  ~Helper() {
    end(SIGKILL);
    for (const char* e : {".sock", ".lock", ".seen"}) ::unlink((base + e).c_str());
    ::rmdir(dir.c_str());
  }
};

// A program: 64 Ki words on the card, launches of f_launch on them, and what they must be.
struct Program {
  r36h::Client c;
  std::vector<uint32_t> want;
  void *mod = nullptr, *fn = nullptr;
  uint32_t global = 0;
  uint32_t n = 65536;
  bool up(const std::string& base) {
    if (!c.connect(base, start_fake, nullptr)) return false;
    u64 p = 0, h = 0;
    bool ok = c.reserve(&p, kWindow, kBase) == 0 && p == kBase && c.create(&h, 2 * kMiB) == 0 && c.map(kBase, 2 * kMiB, h) == 0;
    ok = ok && c.load(&mod, "module") == 0 && c.function(&fn, mod, "f") == 0;
    want.resize(n);
    for (uint32_t i = 0; i < n; ++i) want[i] = i * 7 + 1;
    return ok && push() == 0;
  }
  int push() { return c.htod(kBase, want.data(), 4 * n); }
  int launch(uint32_t a, bool clean, bool trap = false) {
    const u64 x = kBase;
    std::vector<std::vector<uint8_t>> args(3);
    const auto put = [&](int i, const void* v, size_t s) { args[i].assign(static_cast<const uint8_t*>(v), static_cast<const uint8_t*>(v) + s); };
    put(0, &x, 8), put(1, &n, 4), put(2, &a, 4);
    std::vector<void*> ps;
    for (auto& v : args) ps.push_back(v.data());
    c.next_launch(&args, clean, trap);
    const int r = c.launch(fn, {1, 1, 1, 1, 1, 1, 0}, ps.data(), false);
    if (!r)
      for (uint32_t& w : want) w = w * 3 + a + global;
    return r;
  }
  // (patch 0170) A product of the first `m` words with two others of the same memory, and what they must be. `kind` 0: cuBLAS, 1: its pointer lists, 2: cuBLASLt.
  int product(int alpha, int math, bool clean, int kind = 0, int m = 20000) {
    LibCall k;
    const u64 a = kBase + 4 * 20000, b = kBase + 4 * 40000;
    if (kind == 2) {
      k.kind = LibCall::kLt;
      const float f = static_cast<float>(alpha);
      std::memcpy(k.lt.alpha, &f, 4);
      std::vector<uint8_t> v(4);
      std::memcpy(v.data(), &math, 4);
      k.lt.attrs.emplace_back(9, v);
      k.lt.la.rows = static_cast<uint64_t>(m), k.lt.a = a, k.lt.b = b, k.lt.c = k.lt.d = kBase;
    } else {
      k.kind = LibCall::kGemm, k.math_mode = math;
      k.gemms.resize(1);
      LibGemm& g = k.gemms[0];
      g.m = m, g.n = 1, g.k = 1, g.alpha = alpha;
      if (kind == 1) g.pa = {a, a}, g.pb = {b, b}, g.pc = {kBase, kBase};
      else g.a = a, g.b = b, g.c = kBase;
    }
    const int r = c.lib(k, clean, &status);
    if (!r && !status)
      for (int again = 0; again < (kind == 1 ? 2 : 1); ++again)
        for (int i = 0; i < m; ++i) want[i] = want[i] * 5 + want[20000 + i] + want[40000 + i] + static_cast<uint32_t>(alpha + math);
    return r;
  }
  int libs() { return c.set_loader(g_loads), c.lib_open("/libs", 13, 1 << 20); }
  // The same words through cuDNN: a forward convolution, or a batch normalization at inference.
  int dnn(int alpha, bool clean, bool norm = false, int m = 20000) {
    Lib2Call k;
    const auto t = [&](u64 at) {
      Lib2Tensor x = lib2_span(at, kLibF32, static_cast<uint64_t>(m));
      x.rank = 3, x.dims[1] = x.dims[2] = x.strides[1] = x.strides[2] = 1;
      return x;
    };
    const Lib2Tensor x = t(kBase + 4 * 20000), w = t(kBase + 4 * 40000), y = t(kBase);
    k.family = norm ? kL2Norm : kL2Conv, k.op = norm ? kL2BnInference : kL2ConvFwd;
    k.t = norm ? std::vector<Lib2Tensor>{x, y, w, w, w, w} : std::vector<Lib2Tensor>{x, w, y};
    k.i = norm ? std::vector<int64_t>{0} : std::vector<int64_t>{1, 1, 0, 0, 0, 1, 1, 0};
    k.d = norm ? std::vector<double>{double(alpha), 0, 0} : std::vector<double>{double(alpha), 0};
    const int r = c.lib(k, clean, &status);
    if (!r && !status)
      for (int i = 0; i < m; ++i) want[i] = want[i] * 5 + want[20000 + i] + want[40000 + i] + static_cast<uint32_t>(alpha);
    return r;
  }
  int status = 0;
  bool same() {
    std::vector<uint32_t> got(n);
    return c.dtoh(got.data(), kBase, 4 * n) == 0 && got == want;
  }
  ~Program() {
    if (!c.remote()) f_free(kBase, kWindow);
    c.bye();
  }
};

}  // namespace

VTEST(a_program_runs_through_the_helper) {
  Helper h;
  Program p;
  const int starts = g_starts;
  VCHECK(p.up(h.base));
  for (uint32_t i = 0; i < 10; ++i) VCHECK(p.launch(i, i == 0) == 0);
  VCHECK(p.same());
  int v = 0;
  VCHECK(p.c.attribute(&v, 5) == 0 && v == 105);
  VCHECK(p.c.set_attr(p.fn, 8, 42) == 0 && p.c.get_attr(&v, 8, p.fn) == 0 && v == 42);
  VCHECK(p.c.occupancy(&v, p.fn, 64, 0) == 0 && v == 128);
  VCHECK(p.c.remote() && g_starts == starts);   // (no driver in this process)
  VCHECK(p.c.stats().launches == 10 && p.c.stats().shadows == 1);   // (one copy aside: nothing was written from outside after it)
}

VTEST(a_refused_image_is_an_error_not_the_end) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  void* m = nullptr;
  VCHECK(p.c.load(&m, "not a module") == 200);
  VCHECK(p.launch(1, true) == 0 && p.same() && p.c.remote());
}

VTEST(copies_through_the_staging_and_beside_it) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  void *a = nullptr, *b = nullptr, *none = nullptr, *ev = nullptr;
  VCHECK(p.c.host_alloc(&a, 16 * kMiB) == 0 && p.c.host_alloc(&b, 16 * kMiB) == 0);
  VCHECK(p.c.host_alloc(&none, 64 * kMiB) != 0);
  VCHECK(p.c.event_create(&ev, 2) == 0);
  std::memcpy(a, p.want.data(), 4 * p.n);
  static_cast<uint32_t*>(a)[9] = p.want[9] = 77;
  VCHECK(p.c.htod_async(kBase, a, 4 * p.n) == 0 && p.c.event_record(ev) == 0 && p.c.event_sync(ev) == 0);
  VCHECK(p.same());
  VCHECK(p.c.dtoh_async(b, kBase, 4 * p.n) == 0 && p.c.event_record(ev) == 0 && p.c.event_sync(ev) == 0);
  VCHECK(std::memcmp(b, p.want.data(), 4 * p.n) == 0);
}

VTEST(killed_in_a_launch_that_only_the_card_could_repeat) {
  for (int at : {1, 2, 5, 70, 150, 540, 590}) {   // (past kJournal launches a second copy aside is made)
    Helper h;
    Program p;
    VCHECK(p.up(h.base));
    g_sh->kill_at = at;
    for (uint32_t i = 0; i < 600; ++i) VCHECK(p.launch(i, i == 0) == 0);
    VCHECK(p.same());
    VCHECK(!p.c.remote() && p.c.lost() && p.c.stats().replayed >= 1);
    VCHECK(std::string(p.c.stats().why) == "died");
    VCHECK(WIFSIGNALED(h.end(0)));
  }
}

VTEST(killed_with_host_writes_between_the_launches) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  u64 g = 0;
  size_t gn = 0;
  VCHECK(p.c.global(&g, &gn, p.mod, "g") == 0 && gn == 64);
  p.global = 5;
  VCHECK(p.c.htod(g, &p.global, 4) == 0);   // (the module's own memory: written again when the module is loaded again)
  g_sh->kill_at = 7;
  for (uint32_t i = 0; i < 12; ++i) {
    if (i % 3 == 0) {
      p.want[i] = 1000 + i;
      VCHECK(p.c.htod(kBase + 4 * i, &p.want[i], 4) == 0);
    }
    VCHECK(p.launch(i, false) == 0);
  }
  VCHECK(p.same() && p.c.lost());   // (the last launch is still out: the read finds the helper gone)
  VCHECK(p.c.stats().shadows == 1 && p.c.stats().replayed == 8);   // (the small writes are in the journal: no copy aside for each)
}

VTEST(killed_with_sets_copies_and_big_writes_between_the_launches) {
  for (int at = 1; at < 12; ++at) {
    Helper h;
    Program p;
    VCHECK(p.up(h.base));
    g_sh->kill_at = at;
    std::vector<uint8_t> big(kJournalOver, 0);
    for (uint32_t i = 0; i < 12; ++i) {
      if (i % 4 == 1) {
        VCHECK(p.c.set(kBase + 400, 3, 40) == 0);
        std::memset(&p.want[100], 3, 40);
      }
      if (i % 4 == 2) {
        VCHECK(p.c.dtod(kBase + 4000, kBase, 400) == 0);
        std::copy_n(p.want.begin(), 100, p.want.begin() + 1000);
      }
      if (i % 4 == 3) {   // (over what the journal takes: a new copy aside)
        VCHECK(p.c.dtoh(big.data(), kBase, 4 * p.n) == 0 && p.c.htod(kBase, big.data(), big.size() > 2 * kMiB ? 2 * kMiB : big.size()) == 0);
      }
      VCHECK(p.launch(i, i == 0) == 0);
    }
    VCHECK(p.same() && p.c.lost());   // (the last launch is still out: the read finds the helper gone)
  }
}

VTEST(killed_in_a_launch_the_simulator_can_run) {
  Helper h;
  Program p;
  const int starts = g_starts;
  VCHECK(p.up(h.base));
  g_sh->kill_at = 0;
  VCHECK(p.launch(1, true) == r36h::kGone);   // (the runtime gives it to the simulator)
  VCHECK(!p.c.remote() && g_starts == starts);
  int v = 0;
  VCHECK(p.c.attribute(&v, 5) != 0 && p.launch(2, true) != 0 && !p.same());   // (every later call fails, none crashes)
}

VTEST(no_room_for_the_copy_aside) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base) && p.launch(0, true) == 0);
  g_sh->no_room = true;
  for (uint32_t i = 1; i < 4; ++i) VCHECK(p.launch(i, false) == 0);
  VCHECK(!p.c.remote() && !p.c.lost() && std::string(p.c.stats().why) == "no_shadow" && p.same());   // (its own driver, from the first such launch)
}

VTEST(a_failed_launch_is_said_at_the_sync) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  g_sh->fail_at = 2;
  VCHECK(p.launch(0, true) == 0 && p.launch(1, false) == 0 && p.c.sync() == 0);
  VCHECK(p.launch(2, false) == 0);   // (queued)
  VCHECK(p.c.sync() == 700 && p.c.sync() == 700 && p.launch(3, false) == 700);
  p.c.bye();
  VCHECK(WEXITSTATUS(h.end(0)) == 2);   // (a helper whose context a kernel broke does not serve another program)
}

VTEST(killed_between_launches) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  for (uint32_t i = 0; i < 3; ++i) VCHECK(p.launch(i, i == 0) == 0);
  h.end(SIGKILL);
  VCHECK(p.same() && p.c.lost());
  VCHECK(p.launch(9, false) == 0 && p.same());
}

VTEST(one_program_at_a_time) {
  Helper h;
  auto a = std::make_unique<Program>();
  VCHECK(a->up(h.base) && h.wait_state('b'));
  r36h::Client second;
  const double t0 = r36h::now_s();
  VCHECK(!second.connect(h.base, start_fake, nullptr) && r36h::now_s() - t0 < 0.05);   // (busy: at once, not after a wait)
  VCHECK(a->launch(3, true) == 0 && a->same());
  a.reset();
  Program b;
  VCHECK(b.up(h.base) && b.launch(4, true) == 0 && b.same());   // (right after: the helper's freeing is waited for)
}

VTEST(two_programs_race_for_it) {
  Helper h;
  int got = 0;
  pid_t kids[2];
  for (pid_t& k : kids)
    if ((k = ::fork()) == 0) {
      Program p;
      if (!p.up(h.base)) ::_exit(2);   // (this one starts its own driver)
      bool ok = true;
      for (uint32_t i = 0; i < 300; ++i) ok = ok && p.launch(i, i == 0) == 0;
      ::usleep(100000);
      ::_exit(ok && p.same() ? 0 : 1);
    }
  for (pid_t k : kids) {
    int st = 0;
    ::waitpid(k, &st, 0);
    VCHECK(WIFEXITED(st) && WEXITSTATUS(st) != 1);
    got += WEXITSTATUS(st) == 0;
  }
  VCHECK(got == 1);
}

VTEST(a_dead_programs_memory_is_freed) {
  Helper h;
  const pid_t k = ::fork();
  if (k == 0) {
    Program p;
    if (!p.up(h.base)) ::_exit(1);
    u64 m = 0;
    p.c.alloc(&m, 100 * kMiB);
    ::raise(SIGKILL);
  }
  ::waitpid(k, nullptr, 0);
  VCHECK(h.wait_state('w'));   // (it could not say that it ends: the helper takes a moment to see it)
  Program p;
  VCHECK(p.up(h.base));
  size_t f = 0, t = 0;
  VCHECK(p.c.mem_info(&f, &t) == 0 && t - f == 2 * kMiB);   // (this program's own)
}

VTEST(leaving_the_helper_keeps_the_program_and_frees_the_helper) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  void* a = nullptr;
  VCHECK(p.c.host_alloc(&a, 16 * kMiB) == 0);
  std::memset(a, 0x5a, 4096);
  for (uint32_t i = 0; i < 3; ++i) VCHECK(p.launch(i, i == 0) == 0);
  VCHECK(p.c.leave("kernel") && !p.c.remote() && !p.c.lost());
  VCHECK(p.launch(8, false) == 0 && p.same());
  // The next program's staging is not this one's.
  r36h::Client q;
  void* b = nullptr;
  VCHECK(q.connect(h.base, start_fake, nullptr) && q.host_alloc(&b, 16 * kMiB) == 0);
  std::memset(b, 0x11, 4096);
  VCHECK(static_cast<uint8_t*>(a)[100] == 0x5a);
  q.bye();
}

VTEST(a_launch_with_unknown_arguments_leaves) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base) && p.launch(1, true) == 0);
  const u64 x = kBase;
  const uint32_t a = 2;
  void* ps[] = {const_cast<u64*>(&x), &p.n, const_cast<uint32_t*>(&a)};
  VCHECK(p.c.launch(p.fn, {1, 1, 1, 1, 1, 1, 0}, ps, false) == 0);
  for (uint32_t& w : p.want) w = w * 3 + 2;
  VCHECK(!p.c.remote() && std::string(p.c.stats().why) == "arguments" && p.same());
}

VTEST(a_killed_helpers_socket_is_stale) {
  Helper h;
  h.end(SIGKILL);
  VCHECK(::access((h.base + ".sock").c_str(), F_OK) == 0 && !r36h::alive(h.base));
  r36h::Client c;
  const double t0 = r36h::now_s();
  VCHECK(!c.connect(h.base, start_fake, nullptr) && r36h::now_s() - t0 < 0.05);
  h.start(30);
  Program p;
  VCHECK(r36h::alive(h.base) && p.up(h.base));
}

VTEST(one_helper_per_key) {
  Helper h;
  const pid_t k = ::fork();
  if (k == 0) ::_exit(r36h::helper_life(h.base, 0, 30, start_fake) == 0 ? 0 : 1);
  int st = 1;
  ::waitpid(k, &st, 0);
  VCHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  Program p;
  VCHECK(p.up(h.base));
}

VTEST(an_idle_helper_exits) {
  Helper h(1);
  const double t0 = r36h::now_s();
  const int st = h.end(0);
  VCHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  VCHECK(r36h::now_s() - t0 < 3 && !r36h::alive(h.base) && ::access((h.base + ".sock").c_str(), F_OK) != 0);
}

VTEST(only_a_private_directory) {
  char t[] = "/tmp/vgpu-helper-test-XXXXXX";
  const std::string d = ::mkdtemp(t);
  VCHECK(r36h::private_dir(d));
  ::chmod(d.c_str(), 0750);
  VCHECK(!r36h::private_dir(d));
  ::chmod(d.c_str(), 0700);
  const std::string l = d + "/link", s = d + "/sub";
  VCHECK(r36h::private_dir(s));
  VCHECK(::symlink(s.c_str(), l.c_str()) == 0 && !r36h::private_dir(l));
  ::unlink(l.c_str());
  ::rmdir(s.c_str());
  ::rmdir(d.c_str());
}

VTEST(the_key_follows_the_drivers_environment) {
  char a[] = "CUDA_VISIBLE_DEVICES=0", b[] = "CUDA_VISIBLE_DEVICES=1", x[] = "OTHER=1", c[] = "CUDA_CACHE_PATH=/x";
  char *e1[] = {a, c, nullptr}, *e2[] = {c, x, a, nullptr}, *e3[] = {b, c, nullptr};
  const std::string k = r36h::key("/bin/sh", "/lib/libcuda.so.1", 0, e1);
  VCHECK(k == r36h::key("/bin/sh", "/lib/libcuda.so.1", 0, e2));
  VCHECK(k != r36h::key("/bin/sh", "/lib/libcuda.so.1", 0, e3) && k != r36h::key("/bin/ls", "/lib/libcuda.so.1", 0, e1));
  VCHECK(k != r36h::key("/bin/sh", "/lib/other.so", 0, e1) && k != r36h::key("/bin/sh", "/lib/libcuda.so.1", 1, e1));
}

VTEST(the_switch_and_its_seconds) {
  VCHECK(!r36h::on_value(nullptr) && !r36h::on_value("") && !r36h::on_value("0") && !r36h::on_value("off") && r36h::on_value("1"));
  VCHECK(r36h::idle_s(nullptr) == 60 && r36h::idle_s("5") == 5 && r36h::idle_s("0") == 60 && r36h::idle_s("x") == 60 && r36h::idle_s("999999") == 3600);
}

VTEST(the_size_of_an_image) {
  VCHECK(r36h::image_size("//ptx\n") == 7);
  std::vector<uint8_t> elf(64 + 100 + 2 * 64, 0);
  std::memcpy(elf.data(), "\x7f" "ELF", 4);
  const auto put = [&](size_t at, auto v) { std::memcpy(elf.data() + at, &v, sizeof v); };
  put(40, uint64_t{164}), put(58, uint16_t{64}), put(60, uint16_t{2});
  put(164 + 64 + 4, uint32_t{1}), put(164 + 64 + 24, uint64_t{64}), put(164 + 64 + 32, uint64_t{100});
  VCHECK(r36h::image_size(elf.data()) == elf.size());
  std::vector<uint8_t> fat(16, 0);
  const uint32_t magic = 0xBA55ED50;
  const uint16_t hs = 16;
  const uint64_t body = 1000;
  std::memcpy(fat.data(), &magic, 4), std::memcpy(fat.data() + 6, &hs, 2), std::memcpy(fat.data() + 8, &body, 8);
  VCHECK(r36h::image_size(fat.data()) == 1016);
}

// ---- patch 0170: the card's cuBLAS in the helper ----

VTEST(a_kernel_that_may_assert) {
  for (bool clean : {false, true}) {
    Helper h;
    Program p;
    VCHECK(p.up(h.base));
    VCHECK(p.launch(1, false) == 0 && p.launch(2, clean, true) == 0 && p.launch(3, false) == 0);
    VCHECK(p.same() && p.c.remote());   // (it does not: nothing special)
    const auto before = p.want;
    VCHECK(p.launch(kTraps, clean, true) == 0);   // (made again on the program's own driver, whose synchronize then has the error and which printed it)
    VCHECK(!p.c.remote() && p.c.sync() == 710 && p.c.stats().replayed >= 1);
    std::vector<uint32_t> got(p.n);
    p.c.dtoh(got.data(), kBase, 4 * p.n);
    VCHECK(got[0] == before[0] * 3 + kTraps + p.global && got[p.n - 1] == before[p.n - 1]);   // (once, and only as far as it came)
    g_trapped = 0;
  }
}
VTEST(killed_in_a_kernel_that_may_assert) {
  Helper h;
  g_sh->kill_at = 1;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.launch(1, false) == 0 && p.launch(2, true, true) == 0 && p.launch(3, false) == 0);
  VCHECK(p.c.lost() && p.same());
}
VTEST(copies_longer_than_the_scratch) {   // (through its two halves; sizes around their edges)
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  const u64 at = kBase + 64 * kMiB;
  u64 block = 0;
  VCHECK(p.c.create(&block, 16 * kMiB) == 0 && p.c.map(at, 16 * kMiB, block) == 0);
  for (size_t n : {size_t{1}, r36h::kHalf - 1, r36h::kHalf, r36h::kHalf + 1, 2 * r36h::kHalf, 5 * r36h::kHalf + 77}) {
    std::vector<uint8_t> a(n), b(n);
    for (size_t i = 0; i < n; ++i) a[i] = static_cast<uint8_t>(i * 7 + (i >> 11) + n);
    VCHECK(p.c.htod(at, a.data(), n) == 0 && p.c.dtoh(b.data(), at, n) == 0 && a == b);
  }
}
VTEST(library_calls_through_the_helper) {
  Helper h;
  const int starts = g_starts;
  for (int round = 0; round < 2; ++round) {
    Program p;
    VCHECK(p.up(h.base));
    VCHECK(p.libs() == 0);
    VCHECK(p.product(3, round, false) == 0 && p.status == 0);
    VCHECK(p.launch(5, false) == 0);
    VCHECK(p.product(2, 1, false, 1) == 0 && p.status == 0);
    VCHECK(p.product(4, 6, true, 2) == 0 && p.status == 0);
    VCHECK(p.same());
    VCHECK(p.c.remote() && p.c.stats().libs == 3 && p.c.stats().libs_local == 0);
    p.c.bye();
    VCHECK(h.wait_state('w'));
  }
  VCHECK(g_sh->lib_opens == 1);   // (the second program found them loaded)
  VCHECK(g_starts == starts);
}
VTEST(libraries_loaded_before_the_first_program) {
  Helper h(30, {"/libs", 13, 1 << 20, kBase, kWindow, "/dnn"});
  VCHECK(g_sh->lib_opens == 2);
  Program p;
  VCHECK(p.up(h.base));   // (the window is free again)
  VCHECK(p.libs() == 0 && p.product(1, 1, false) == 0 && p.same());
  VCHECK(p.c.lib_open("/dnn", 0, 0) == 0 && p.dnn(1, false) == 0 && p.status == 0 && p.same());
  VCHECK(g_sh->lib_opens == 2);
  const r36h::LibsAhead a = r36h::LibsAhead::from({"x", "/libs", "13", "4096", "77", "88", "-"}, 1);
  VCHECK(a.dir == "/libs" && a.ver == 13 && a.workspace == 4096 && a.window == 77 && a.window_bytes == 88 && a.dnn_dir.empty() && a.args().size() == 6);
  VCHECK(r36h::LibsAhead::from({"x", "y"}, 1).args().empty());
}
VTEST(killed_in_a_library_call) {
  for (int at : {0, 1, 3})
    for (int kind : {0, 1, 2}) {
      Helper h;
      g_sh->lib_kill_at = at;
      Program p;
      VCHECK(p.up(h.base));
      VCHECK(p.libs() == 0);
      for (int i = 0; i < 5; ++i) {
        VCHECK(p.product(i, i & 1, false, i == at ? kind : 0) == 0 && p.status == 0);
        VCHECK(p.launch(static_cast<uint32_t>(i), false) == 0);
      }
      VCHECK(!p.c.remote() && p.c.lost());
      VCHECK(p.c.stats().replayed > 0 && p.c.stats().libs_local > 0);
      VCHECK(p.same());
    }
}
VTEST(killed_in_a_launch_after_library_calls) {
  Helper h;
  g_sh->kill_at = 1;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0);
  VCHECK(p.launch(1, false) == 0 && p.product(3, 2, false) == 0 && p.launch(2, false) == 0 && p.product(4, 0, false) == 0);
  VCHECK(p.c.lost() && p.same());
}
VTEST(killed_in_a_library_call_the_simulator_can_run) {
  Helper h;
  g_sh->lib_kill_at = 0;
  const int starts = g_starts;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0);
  VCHECK(p.product(1, 0, true) != 0);
  VCHECK(p.c.sync() != 0);         // (the runtime then ends the mode and computes it)
  VCHECK(g_starts == starts);
}
VTEST(killed_between_library_calls) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0);
  VCHECK(p.product(1, 2, false) == 0);
  h.end(SIGKILL);
  VCHECK(p.product(2, 3, false) == 0 && p.status == 0);
  VCHECK(p.c.lost() && p.same());
}
VTEST(a_refused_library_call) {
  Helper h;
  g_sh->lib_refuse_at = 1;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0);
  VCHECK(p.product(1, 2, false) == 0 && p.status == 0);
  VCHECK(p.product(1, 2, false) == 0 && p.status == 15);
  VCHECK(p.c.sync() == 0);
  g_sh->lib_kill_at = 3;   // (the memory is copied aside anew after a refusal)
  VCHECK(p.product(1, 2, false) == 0 && p.product(2, 2, false) == 0 && p.same());
  VCHECK(p.c.lost());
}
VTEST(library_calls_after_the_helper_was_left) {
  Helper h;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0);
  VCHECK(p.product(1, 2, false) == 0);
  VCHECK(p.c.leave("test"));
  VCHECK(p.product(2, 1, false) == 0 && p.product(2, 1, true, 1) == 0 && p.status == 0);
  VCHECK(p.c.stats().libs == 1 && p.c.stats().libs_local == 2);
  VCHECK(p.same());
}
VTEST(a_helper_without_the_libraries) {
  Helper h;
  g_sh->lib_missing = true;
  Program p;
  VCHECK(p.up(h.base));
  VCHECK(p.libs() == 0 && !p.c.remote());   // (the program's own driver and libraries)
  VCHECK(p.product(1, 2, false) == 0 && p.same());
}
VTEST(cudnn_calls_through_the_helper) {
  Helper h;
  for (int round = 0; round < 2; ++round) {
    Program p;
    VCHECK(p.up(h.base));
    VCHECK(p.libs() == 0 && p.c.lib_open("/dnn", 0, 0) == 0);
    VCHECK(p.dnn(3, false) == 0 && p.status == 0);
    VCHECK(p.dnn(4, true) == 0 && p.dnn(1, false, true) == 0 && p.status == 0);
    VCHECK(p.launch(5, false) == 0 && p.product(2, 1, false) == 0);
    VCHECK(p.same() && p.c.remote());
    p.c.bye();
    VCHECK(h.wait_state('w'));
  }
  VCHECK(g_sh->dnn_plans == 1 && g_sh->lib_opens == 2);
}
VTEST(killed_in_a_cudnn_call) {
  for (bool norm : {false, true}) {
    Helper h;
    g_sh->lib_kill_at = 2;
    Program p;
    VCHECK(p.up(h.base));
    VCHECK(p.libs() == 0 && p.c.lib_open("/dnn", 0, 0) == 0);
    for (int i = 0; i < 3; ++i) VCHECK(p.dnn(i, false, norm) == 0 && p.status == 0);
    VCHECK(p.c.lost() && p.dnn(7, false) == 0 && p.same());
  }
}
VTEST(a_cudnn_call_as_bytes) {
  Lib2Call c;
  c.family = kL2Conv, c.op = kL2ConvData, c.i = {1, 2, 3}, c.d = {0.5}, c.t = {lib2_matrix(77, kLibF16, 3, 4, 5), Lib2Tensor{}};
  std::vector<uint8_t> b, b2;
  VCHECK(r36hl::encode(c, &b));
  Lib2Call d;
  VCHECK(r36hl::decode(b.data(), b.size(), &d));
  VCHECK(r36hl::encode(d, &b2) && b == b2 && d.op == c.op && d.t[0].strides[0] == 5 && lib2_plan_key(c) == lib2_plan_key(d));
  for (size_t n = 0; n < b.size(); ++n) VCHECK(!r36hl::decode(b.data(), n, &d));
  c.family = kL2Fft;
  VCHECK(!r36hl::encode(c, &b));
  r36hl::Call k;
  VCHECK(!r36hl::decode(b.data(), b.size(), &k));
}
VTEST(a_library_call_as_bytes) {
  LibCall c;
  c.kind = LibCall::kGemm, c.math_mode = 2;
  c.gemms.resize(2);
  c.gemms[0].m = 7, c.gemms[0].alpha = 0.1, c.gemms[0].sc = -3, c.gemms[0].batch = 9;
  c.gemms[1].pa = {1, 2, 3}, c.gemms[1].pb = {4, 5, 6}, c.gemms[1].pc = {7, 8, 9}, c.gemms[1].algo = -1;
  LibCall l;
  l.kind = LibCall::kLt;
  l.lt.compute = 77, l.lt.attrs = {{3, {1, 2, 3, 4, 5, 6, 7, 8}}, {4, {}}}, l.lt.lc.stride = 12, l.lt.ld.order = 1, l.lt.device_scalars = true, l.lt.beta_dev = 99, l.lt.beta[15] = 5;
  r29p4::R29Trsm t;
  t.m = 5, t.alpha = 2.5, t.pa = {1}, t.pb = {2};
  LibCall s;
  s.kind = LibCall::kTrsm, s.r29 = &t;
  for (const LibCall* k : {&c, &l, &s}) {
    std::vector<uint8_t> b, b2;
    VCHECK(r36hl::encode(*k, &b));
    r36hl::Call d;
    VCHECK(r36hl::decode(b.data(), b.size(), &d));
    VCHECK(r36hl::encode(d.c, &b2) && b == b2);
    for (size_t n = 0; n < b.size(); ++n) {
      r36hl::Call x;
      VCHECK(!r36hl::decode(b.data(), n, &x));
    }
    if (k == &c) VCHECK(d.c.gemms[0].alpha == 0.1 && d.c.gemms[0].sc == -3 && d.c.gemms[0].batch == 9 && d.c.gemms[1].pc[2] == 9 && d.c.math_mode == 2);
    if (k == &l) VCHECK(d.c.lt.attrs == l.lt.attrs && d.c.lt.lc.stride == 12 && d.c.lt.ld.order == 1 && d.c.lt.device_scalars && d.c.lt.beta_dev == 99 && d.c.lt.beta[15] == 5);
    if (k == &s) VCHECK(d.trsm.m == 5 && d.trsm.alpha == 2.5 && d.trsm.pb[0] == 2);
  }
  s.r29 = nullptr;
  std::vector<uint8_t> b;
  VCHECK(!r36hl::encode(s, &b));
}
VTEST(a_long_program_is_remembered) {
  char d[] = "/tmp/vgpu-r36hl-XXXXXX";
  VCHECK(::mkdtemp(d) != nullptr);
  const std::string a = r36hl::long_mark(d, std::string("python\0a.py", 11)), b = r36hl::long_mark(d, std::string("python\0b.py", 11));
  VCHECK(a != b && !r36hl::is_long(a));
  r36hl::mark_long(a);
  VCHECK(r36hl::is_long(a) && !r36hl::is_long(b) && !r36hl::own_cmdline().empty());
  ::unlink(a.c_str()), ::rmdir(d);
}
VTEST(the_libraries_own_settings) {
  char a[] = "CUDA_X=1", b[] = "CUBLAS_WORKSPACE_CONFIG=:4096:8", c[] = "CUBLASLT_LOG_LEVEL=5", d[] = "CUDNN_LOGLEVEL_DBG=3", f[] = "CUDNN_FRONTEND_CUDART_LIB_NAME=x";
  char *none[] = {a, nullptr}, *one[] = {a, b, nullptr}, *lt[] = {c, nullptr}, *dnn[] = {d, nullptr}, *fe[] = {f, nullptr};
  VCHECK(!r36hl::own_settings(none) && r36hl::own_settings(one) && r36hl::own_settings(lt) && r36hl::own_settings(dnn) && !r36hl::own_settings(fe));
}

// ---- (patch 0206) the context given back while the driver stays up ----

VTEST(the_context_goes_when_its_time_is_over_and_comes_back_for_a_program) {
  Helper h({30, 0.2});
  VCHECK(g_sh->ctx == 1);
  for (int round = 0; round < 3; ++round) {
    VCHECK(h.wait_state('d'));
    for (int i = 0; i < 1000 && g_sh->ctx; ++i) ::usleep(1000);
    VCHECK(g_sh->ctx == 0);
    Program p;
    VCHECK(p.up(h.base) && g_sh->ctx == 1 && g_sh->ctx_made == round + 2);
    for (uint32_t i = 0; i < 5; ++i) VCHECK(p.launch(i, i == 0) == 0);
    VCHECK(p.same() && p.c.remote());
  }
}

VTEST(no_time_at_all_for_the_context) {
  Helper h({30, 0});
  VCHECK(g_sh->ctx_made == 0);   // (it starts without one)
  for (int round = 0; round < 20; ++round) {   // (each right after the last: the program meets the helper freeing, giving back, or waiting)
    Program p;
    VCHECK(p.up(h.base) && p.launch(3, true) == 0 && p.launch(4, false) == 0 && p.same() && p.c.remote());
  }
  VCHECK(h.wait_state('d'));
  for (int i = 0; i < 1000 && g_sh->ctx; ++i) ::usleep(1000);
  VCHECK(g_sh->ctx == 0);
}

VTEST(the_context_stays_for_a_program_that_comes_in_time) {
  Helper h({30, 20});
  for (int round = 0; round < 3; ++round) {
    Program p;
    VCHECK(p.up(h.base) && p.launch(3, true) == 0 && p.same());
    p.c.bye();
    VCHECK(h.wait_state('w') && g_sh->ctx == 1 && g_sh->ctx_made == 1);
  }
}

VTEST(the_context_goes_at_once_when_another_process_comes_to_the_card) {
  Helper h({30, 20});
  ::usleep(200000);
  VCHECK(r36h::state(h.base) == 'w' && g_sh->ctx == 1);
  g_sh->other = 250 * kMiB;
  const double t0 = r36h::now_s();
  VCHECK(h.wait_state('d') && r36h::now_s() - t0 < 5);
  Program p;
  VCHECK(p.up(h.base) && p.launch(3, true) == 0 && p.same());   // (and a program is still served)
}

VTEST(no_room_for_the_context) {
  Helper h({30, 0});
  g_sh->no_ctx = true;
  r36h::Client c;
  const double t0 = r36h::now_s();
  VCHECK(!c.connect(h.base, start_fake, nullptr) && r36h::now_s() - t0 < 0.5);   // (told by the hang-up: it starts its own driver)
  g_sh->no_ctx = false;
  VCHECK(h.wait_state('d'));
  Program p;
  VCHECK(p.up(h.base) && p.launch(3, true) == 0 && p.same());
}

VTEST(killed_while_the_context_is_away) {
  Helper h({30, 0});
  h.end(SIGKILL);
  r36h::Client c;
  VCHECK(!c.connect(h.base, start_fake, nullptr));
  h.start({30, 0});
  Program p;
  VCHECK(p.up(h.base));
  g_sh->kill_at = 2;
  for (uint32_t i = 0; i < 6; ++i) VCHECK(p.launch(i, i == 0) == 0);
  VCHECK(p.same() && p.c.lost() && p.c.stats().replayed >= 1);
}

VTEST(idle_ends_a_helper_without_a_context) {
  Helper h({1, 0});
  const int st = h.end(0);
  VCHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0 && r36h::state(h.base) == 'e' && ::access((h.base + ".sock").c_str(), F_OK) != 0);
}

VTEST(a_helper_with_libraries_goes_on_as_a_new_process) {
  Helper h({30, 0.2});
  {
    Program p;
    VCHECK(p.up(h.base) && p.libs() == 0 && p.product(2, 0, true) == 0 && p.same());
  }
  for (int i = 0; i < 4000 && !g_sh->again; ++i) ::usleep(1000);
  VCHECK(g_sh->again == 1 && h.wait_state('d') && r36h::alive(h.base) && g_sh->ctx == 0);
  Program p;
  VCHECK(p.up(h.base) && p.libs() == 0 && p.product(3, 0, true) == 0 && p.same() && p.c.remote());
}

// Each new process of it has what was left of the idle time, and all of it again after a program.
VTEST(a_helper_that_goes_on_keeps_its_idle_time) {
  Helper h({2, 0.1});
  for (int n = 1; n <= 3; ++n) {
    {
      Program p;
      VCHECK(p.up(h.base) && p.libs() == 0 && p.product(2, 0, true) == 0 && p.same());
    }
    for (int i = 0; i < 4000 && g_sh->again < n; ++i) ::usleep(1000);
    VCHECK(g_sh->again == n && h.wait_state('d'));
  }
  ::usleep(1300000);
  VCHECK(r36h::alive(h.base));
  for (int i = 0; i < 300 && r36h::alive(h.base); ++i) ::usleep(10000);
  VCHECK(!r36h::alive(h.base));
}

VTEST(two_short_programs_in_a_row) {
  char t[] = "/tmp/vgpu-helper-test-XXXXXX";
  const std::string b = std::string(::mkdtemp(t)) + "/k";
  VCHECK(!r36h::in_a_row(b, 0.1, 10));   // (the first one)
  VCHECK(r36h::in_a_row(b, 0.1, 10));
  ::usleep(300000);
  VCHECK(!r36h::in_a_row(b, 0.01, 0.1));   // (it began 0.29 s after the last one's end)
  ::usleep(300000);
  VCHECK(r36h::in_a_row(b, 0.29, 0.1));   // (it began at once, and lived 0.29 s)
  const timespec ahead[2] = {{::time(nullptr) + 3600, 0}, {::time(nullptr) + 3600, 0}};
  ::utimensat(AT_FDCWD, (b + ".seen").c_str(), ahead, 0);
  VCHECK(!r36h::in_a_row(b, 0.1, 10) && r36h::in_a_row(b, 0.1, 10));   // (a clock set back)
  ::unlink((b + ".seen").c_str());
  VCHECK(::symlink("/dev/null", (b + ".seen").c_str()) == 0 && !r36h::in_a_row(b, 0.1, 10));
  ::unlink((b + ".seen").c_str());
  ::rmdir(t);
}

VTEST(a_run_with_a_helper_leaves_the_history_s_verdict) {
  using namespace vgpu::hostgpu::history;
  Record rec;
  rec.verdict = Verdict::Candidate;   // (pathfinder: five launches, 9 ms on the card through the helper, 95 ms in the simulator)
  Observed o;
  o.launches = 5, o.card_s = 0.009;
  Kernel k;
  k.name = "k", k.launches = 5, k.card_s = 0.009, k.card_ok = true;
  o.kernels.push_back(k);
  const Verdict was = rec.verdict;
  update(&rec, o, limits_for_start_cost(0.25));
  VCHECK(rec.verdict == Verdict::Unknown);   // (what it was before patch 0206: the next run starts the driver)
  VCHECK(r36h::kept_verdict(false, was, rec.verdict) == Verdict::Unknown);
  rec.verdict = r36h::kept_verdict(true, was, rec.verdict);
  VCHECK(rec.verdict == Verdict::Candidate && decide_start(&rec).hold && !decide_start(&rec).start_driver);
}

VTEST(what_a_helper_is_told_about_its_life) {
  const r36h::Life a = r36h::Life::from(r36h::Life(7, 2.5, 4, 1.5).text()), b = r36h::Life::from("60"), c = r36h::Life::from("x");
  VCHECK(a.idle == 7 && a.card == 2.5 && a.lock == 4 && a.left == 1.5 && b.left < 0 && b.idle == 60 && b.card < 0 && b.lock == -1 && c.idle == 60 && c.card < 0);
  VCHECK(r36h::seconds(nullptr, -1) == -1 && r36h::seconds("0", -1) == 0 && r36h::seconds("0.5", 9) == 0.5 && r36h::seconds("no", 9) == 9 && r36h::seconds("-3", 9) == 9);
}

VTEST(the_helper_as_a_default_could_be) {
  for (const char* n : {"VGPU_HOST_GPU_HELPER", "VGPU_HOST_GPU_HELPER_AUTO", "VGPU_HOST_GPU_HELPER_CARD_S", "VGPU_HOST_GPU_HELPER_AFTER", "VGPU_HOST_GPU_DEFAULTS"}) ::unsetenv(n);
  ::setenv("VGPU_HOST_GPU_HELPER", "1", 1);
  VCHECK(r36h::on() && !r36h::auto_on() && r36h::card_s() < 0 && r36h::after_s() < 0);   // (as patch 0158 made it)
  ::setenv("VGPU_HOST_GPU_HELPER_AUTO", "1", 1);
  VCHECK(r36h::on() && !r36h::auto_on() && r36h::card_s() < 0);
  ::setenv("VGPU_HOST_GPU_HELPER", "0", 1);
  VCHECK(!r36h::on());
  ::unsetenv("VGPU_HOST_GPU_HELPER");
  VCHECK(r36h::on() && r36h::auto_on() && r36h::card_s() == r36h::kAutoCard && r36h::after_s() == r36h::kAutoAfter);
  ::setenv("VGPU_HOST_GPU_HELPER_CARD_S", "0", 1);
  VCHECK(r36h::card_s() == 0);
  ::unsetenv("VGPU_HOST_GPU_HELPER_CARD_S");
  ::setenv("VGPU_HOST_GPU_HELPER_AUTO", "0", 1);
  VCHECK(!r36h::on());
  ::unsetenv("VGPU_HOST_GPU_HELPER_AUTO");
  VCHECK(r36h::auto_on() == r28_default_on("VGPU_HOST_GPU_HELPER_AUTO"));   // (nothing set: what 0090's list says)
  ::setenv("VGPU_HOST_GPU_DEFAULTS", "0", 1);
  VCHECK(!r36h::on());
  ::unsetenv("VGPU_HOST_GPU_DEFAULTS");
}

VTEST_MAIN
