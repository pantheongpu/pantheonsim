// xv_dark.inc -- cuGetExportTable: the UUID-keyed internal tables ("dark API") that nvcc's default, statically linked
// cudart needs from libcuda. Included by xv_drv.cpp, after xv_core.hpp, xv_types.h and the hip headers.
//
// Slot lists, argument meanings and the integrity hash come from three sources, all recorded in EXPORT_TABLES.md:
//   * observation: tools/etrace.cpp wraps every slot of the real NVIDIA 595 driver and logs what a CUDA 13.2 static
//     runtime passes (arguments, results, call order) for nine test programs;
//   * ZLUDA's open-source dark_api crate (MIT OR Apache-2.0), which names the slots and gives the integrity algorithm;
//   * the pantheonsim repository's nvidia/docs/dark-api.md (which of the seven tables are mandatory).
// Every table keeps the size the real driver reports; a slot nobody implemented points at a stub that says so (once,
// on stderr) and returns CUDA_ERROR_NOT_SUPPORTED. A slot is never silently "successful" unless the real driver's
// behaviour for it is observed to be a no-op (each such case says so).
#include <pthread.h>

#include <atomic>
#include <tuple>
#include <utility>

#include "xv_dark_hash.hpp"

namespace dark {

enum { ERR_DEINITIALIZED = 4, ERR_INVALID_CONTEXT = 201, ERR_INVALID_HANDLE = 400 };

// Set by an atexit handler registered when libcuda is loaded, i.e. after the program's own static destructors were
// registered, so it runs before them (as the real driver's teardown does: the runtime's destructor then sees
// CUDA_ERROR_DEINITIALIZED (4) from context_local_storage_delete, cuLibraryUnload and cuDevicePrimaryCtxRelease, observed
// with etrace). This matters: answering success to context_local_storage_delete at exit sends the runtime down a path that
// frees its context state with the driver still alive and crashes it in free() (reproduced in all 8 programs that do not call
// cudaDeviceReset), so the shim must look torn down at that point, like the real driver.
static std::atomic<bool> g_deinit{false};

// ------------------------------------------------------------------ plumbing
struct Uuid { unsigned char b[16]; };
static std::string uuid_hex(const Uuid* u) {
  char h[40] = "";
  for (int i = 0; i < 16; i++) snprintf(h + 2 * i, 3, "%02x", u->b[i]);
  return h;
}

struct TableSpec {
  const char* name;
  const char* uuid_hex;   // as the runtime passes it: 16 bytes in memory order
  int words;              // total length in 8-byte words, as the real driver reports it
  bool size_word;         // word 0 holds the table's size in bytes
};
enum { T_LOG, T_CUDART, T_HOOKS, T_TLS, T_CLS, T_CHECKS, T_INTEGRITY, T_COUNT };
static const TableSpec kSpec[T_COUNT] = {
    {"LOG_SINK (f8cff951)", "f8cff95121468b4eb9e2fb469e7c0dd9", 3, true},
    {"CUDART_INTERFACE", "6bd5fb6c5bf4e74a8987d93912fd9df9", 13, true},
    {"TOOLS_RUNTIME_CALLBACK_HOOKS", "a094798c2e742e7493f20800200c0a66", 7, true},
    {"TOOLS_TLS (42d85a81)", "42d85a8123f6cb478298f6e78a3aecdc", 3, true},
    {"CONTEXT_LOCAL_STORAGE_INTERFACE_V0301", "c693336e1121df11a8c368f355d89593", 4, false},
    {"CONTEXT_CHECKS (263e8860)", "263e88607cd2614392f6bbd5006dfa7e", 17, true},
    {"INTEGRITY_CHECK", "d4082055bde6704b8d34ba123c66e1f2", 3, true},
};
// Tables other CUDA components are known to ask for (names from ZLUDA) that the CUDA 13.2 static runtime did not
// request in any of the test programs: not served, and the refusal says which one it was.
struct KnownUnserved { const char* uuid_hex; const char* name; };
static const KnownUnserved kUnserved[] = {
    {"0ca50b8c1004929a89a7d0df10e77286", "CTX_CREATE_BYPASS (ZLUDA name; the NVIDIA 595 driver serves a 2-word table: size 0x10, one function, a cuCtxCreate variant)"},
    {"195bcbf4d67d024aacc51d29cea631ae", "HEAP_ACCESS (ZLUDA name; the NVIDIA 595 driver does not serve it: INVALID_VALUE, so older drivers only)"},
    {"b10541e1f7c7c74a9f64f223be99f1e2", "DEVICE_EXTENDED_RT (ZLUDA name; the NVIDIA 595 driver serves 33 words, size 0x108, extended device attributes)"},
    {"dd9e98a4f410484499b0e2aeb7b432b5", "HYBRID_CUDART (Windows runtime loader; the Linux driver serves a 3-word table, size 0x18)"},
};

static void* g_tab[T_COUNT][20];   // the served tables (static storage: the integrity hash covers their addresses)
static bool g_built = false;

static void report_loud(int t, int s, const long* a) {
  static std::mutex m;
  static std::set<int> seen;
  std::lock_guard<std::mutex> g(m);
  if (seen.insert(t * 100 + s).second)
    logf("export table %s: slot %d was called and is not implemented (returning CUDA_ERROR_NOT_SUPPORTED); "
         "first arguments 0x%lx 0x%lx 0x%lx 0x%lx; see EXPORT_TABLES.md",
         kSpec[t].name, s, a[0], a[1], a[2], a[3]);
}
template <int T, int S>
static long loud_slot(long a0, long a1, long a2, long a3, long, long) {
  long a[4] = {a0, a1, a2, a3};
  report_loud(T, S, a);
  return CUDA_ERROR_NOT_SUPPORTED;
}
template <int T, int... S>
static void fill_loud(std::integer_sequence<int, S...>) {
  void* fns[] = {(void*)&loud_slot<T, S>...};
  for (int i = 0; i < (int)sizeof...(S); i++) g_tab[T][i] = fns[i];
}

// ------------------------------------------------------------------ context-local storage (T_CLS)
// The runtime keeps its per-context state here: put(ctx, key, value, dtor_cb) binds `value` to (ctx, key); get returns
// it; the driver calls dtor_cb(ctx, key, value) when the context is reset or destroyed. ctx == NULL means the
// current context; with none current the real driver answers CUDA_ERROR_INVALID_CONTEXT (201), a missing key is
// CUDA_ERROR_INVALID_HANDLE (400) (both observed).
typedef void (*ClsDtor)(CUcontext, void*, void*);
struct ClsEntry { void* value; ClsDtor dtor; };
static std::mutex g_cls_mu;
static std::map<std::pair<void*, void*>, ClsEntry> g_cls;

static CUresult cls_ctx(CUcontext in, void** out) {
  if (in) { *out = in; return 0; }
  if (!ctx_alive()) return ERR_INVALID_CONTEXT;
  *out = t_cuda_ctx;
  return 0;
}
static CUresult cls_put(CUcontext ctx, void* key, void* value, ClsDtor dtor) {
  if (trace_on()) logf("dark: context_local_storage_put(ctx=%p key=%p value=%p)", (void*)ctx, key, value);
  void* c;
  if (CUresult r = cls_ctx(ctx, &c)) return r;
  std::lock_guard<std::mutex> g(g_cls_mu);
  g_cls[{c, key}] = {value, dtor};
  return 0;
}
static CUresult cls_delete(CUcontext ctx, void* key) {
  if (trace_on()) logf("dark: context_local_storage_delete(ctx=%p key=%p)", (void*)ctx, key);
  if (g_deinit) return ERR_DEINITIALIZED;   // observed: the real driver answers 4 here at process exit (see g_deinit)
  void* c;
  if (CUresult r = cls_ctx(ctx, &c)) return r;
  ClsEntry e{};
  {
    std::lock_guard<std::mutex> g(g_cls_mu);
    auto it = g_cls.find({c, key});
    if (it == g_cls.end()) return ERR_INVALID_HANDLE;
    e = it->second;
    g_cls.erase(it);
  }
  return 0;
}
static CUresult cls_get(void** value, CUcontext ctx, void* key) {
  void* c = nullptr;
  CUresult r = cls_ctx(ctx, &c);
  if (!r) {
    std::lock_guard<std::mutex> g(g_cls_mu);
    auto it = g_cls.find({c, key});
    if (it == g_cls.end())
      r = ERR_INVALID_HANDLE;
    else
      *value = it->second.value;
  }
  if (trace_on()) logf("dark: context_local_storage_get(ctx=%p key=%p) -> %d", (void*)ctx, key, (int)r);
  return r;
}
// Called when a context is reset or destroyed: run the registered destructors (outside the lock: they call the driver).
static void cls_context_gone(void* ctx) {
  std::vector<std::tuple<void*, ClsEntry>> run;
  {
    std::lock_guard<std::mutex> g(g_cls_mu);
    for (auto it = g_cls.begin(); it != g_cls.end();)
      if (it->first.first == ctx) {
        run.push_back({it->first.second, it->second});
        it = g_cls.erase(it);
      } else
        ++it;
  }
  for (auto& [key, e] : run)
    if (e.dtor) e.dtor((CUcontext)ctx, key, e.value);
}

// ------------------------------------------------------------------ CUDART_INTERFACE
static hipCtx_t primary_ctx(int dev) {
  static std::mutex m;
  static std::map<int, hipCtx_t> cache;
  std::lock_guard<std::mutex> g(m);
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second;
  hipCtx_t c = nullptr;
  if (hipDevicePrimaryCtxRetain(&c, dev) != hipSuccess) return nullptr;
  return cache[dev] = c;
}
// slot 2: the primary context of `dev`, available before cuDevicePrimaryCtxRetain (observed: called right after cuDeviceGet)
static CUresult rt_primary_ctx(CUcontext* pctx, int dev) {
  if (trace_on()) logf("dark: cudart_interface slot 2 (primary context of device %d)", dev);
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  hipCtx_t c = primary_ctx(dev);
  if (!c) return 101 /* CUDA_ERROR_INVALID_DEVICE */;
  *pctx = (CUcontext)c;
  return 0;
}
// slot 4: cuDevicePrimaryCtxRetain + cuDevicePrimaryCtxSetFlags (ZLUDA's description; not called by the 13.2 runtime in our tests)
static CUresult rt_primary_ctx_retain_flags(int dev, unsigned flags) {
  hipCtx_t c = primary_ctx(dev);
  if (!c) return 101;
  return xv_drv(hipDevicePrimaryCtxSetFlags(dev, flags));
}
// slots 1, 6, 8: load a module from the fatbin wrapper / header (the pre-CUDA-12.? runtimes did this at registration; the
// 13.2 runtime uses cuLibraryLoadData instead). Same path as cuModuleLoadData.
static CUresult rt_get_module(CUmodule* m, const void* fatbin) { return load_image(m, fatbin); }
static CUresult rt_get_module_ext1(CUmodule* m, const void* fatbin, void* a3, void* a4, unsigned a5) {
  if (a3 || a4 || a5) return xv_unsupported("cudart_interface slot 6 with extra arguments");
  return load_image(m, fatbin);
}
static CUresult rt_get_module_ext2(const void* fatbin, CUmodule* m, void* a3, void* a4, unsigned a5) {
  if (a3 || a4 || a5) return xv_unsupported("cudart_interface slot 8 with extra arguments");
  return load_image(m, fatbin);
}
static void rt_fn7(unsigned long) {}              // void, one integer argument; ZLUDA: no-op (not called in our tests)
static CUresult rt_load_compilers() { return 0; }   // "loads PTX compiler, libnvvm, tileir" in the real driver; nothing to load here

// ------------------------------------------------------------------ TOOLS_RUNTIME_CALLBACK_HOOKS
// slots 2 and 6 hand out two driver-owned buffers (1024 and 14 bytes); the real driver's are all zero at this point
// (checked with etrace: BUF lines), they are the "tools callbacks enabled" flag arrays, i.e. no profiler attached.
static unsigned char g_hook_buf1[1024], g_hook_buf2[14];
static void hooks_buf1(void** p, size_t* n) { *p = g_hook_buf1; *n = sizeof g_hook_buf1; }
static void hooks_buf2(void** p, size_t* n) { *p = g_hook_buf2; *n = sizeof g_hook_buf2; }

// Slots 1 and 4 of the hooks table and slot 2 of TOOLS_TLS: a statically linked runtime calls them at the start of
// cudaGetDeviceProperties (observed: props test, once per process; the others never reach them). Their meaning is
// "is a profiler/debugger attached, and what is its per-thread / per-API record": the real driver, probed black-box in
// tools/probe_hooks.c with nothing attached, answers 0 for all of them and writes a NULL pointer through the out parameter
// of TLS slot 2 and hooks slot 4, and writes nothing for hooks slot 1. That is all the shim reproduces (no tools here).
static long hooks_slot1(long /*api id*/, void* /*out*/) { return 0; }
static long hooks_slot4(long /*api id*/, void** out) { if (out) *out = nullptr; return 0; }
static long tls_slot2(void** out, void* /*key*/, long /*size*/) { if (out) *out = nullptr; return 0; }

// ------------------------------------------------------------------ CONTEXT_CHECKS
// slot 2 reports two "context is in a special state" results; real driver: result1 = 0 always, result2 untouched, rc 0.
static CUresult checks_context(CUcontext, unsigned* r1, void**) {
  if (r1) *r1 = 0;
  return 0;
}
static unsigned checks_fn3() { return 0; }   // returns 0 (observed)

// ------------------------------------------------------------------ LOG_SINK (f8cff951), slot 1
// The runtime's error-log hook (CUDA's "error log management"): called as (component, 0, format, va_list*, ...) when the
// runtime reports a user error, e.g. "Invalid device number %d provided" (seen in the errors test). The real driver
// writes it to CUDA_LOG_FILE / a registered callback only when logging is switched on; the shim has no logging
// facility, so the message is dropped (the observed return value is 0).
static long log_sink(long, long, const char*, void*, long, long) { return 0; }

// ------------------------------------------------------------------ INTEGRITY_CHECK
static CUresult integrity_check(unsigned version, uint64_t unix_seconds, uint64_t* result) {
  if (!result) return CUDA_ERROR_INVALID_VALUE;
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess) return 100;
  std::vector<xv_dark::DeviceHashInfo> devs(n);
  for (int i = 0; i < n; i++) {
    // the runtime hashes what the driver API told it about each device: use the same entry points it called
    cuDeviceGetUuid_v2((void*)devs[i].uuid, i);
    cuDeviceGetAttribute(&devs[i].pci_domain, 50, i);
    cuDeviceGetAttribute(&devs[i].pci_bus, 33, i);
    cuDeviceGetAttribute(&devs[i].pci_device, 34, i);
  }
  int dv = 0;
  cuDriverGetVersion(&dv);
  xv_dark::integrity(version, unix_seconds, (unsigned)dv, (unsigned)getpid(), (unsigned)(uintptr_t)pthread_self(), g_tab[T_INTEGRITY],
                     g_tab[T_CUDART], g_tab[T_INTEGRITY][1], devs.data(), (unsigned)n, result);
  return 0;
}

// ------------------------------------------------------------------ the tables
static void build() {
  for (int t = 0; t < T_COUNT; t++) {
    switch (t) {
      case T_LOG: fill_loud<T_LOG>(std::make_integer_sequence<int, 20>{}); break;
      case T_CUDART: fill_loud<T_CUDART>(std::make_integer_sequence<int, 20>{}); break;
      case T_HOOKS: fill_loud<T_HOOKS>(std::make_integer_sequence<int, 20>{}); break;
      case T_TLS: fill_loud<T_TLS>(std::make_integer_sequence<int, 20>{}); break;
      case T_CLS: fill_loud<T_CLS>(std::make_integer_sequence<int, 20>{}); break;
      case T_CHECKS: fill_loud<T_CHECKS>(std::make_integer_sequence<int, 20>{}); break;
      case T_INTEGRITY: fill_loud<T_INTEGRITY>(std::make_integer_sequence<int, 20>{}); break;
    }
    for (int i = kSpec[t].words; i < 20; i++) g_tab[t][i] = nullptr;
    if (kSpec[t].size_word) g_tab[t][0] = (void*)(uintptr_t)(8 * kSpec[t].words);
  }
  g_tab[T_LOG][1] = (void*)&log_sink;
  g_tab[T_CUDART][1] = (void*)&rt_get_module;
  g_tab[T_CUDART][2] = (void*)&rt_primary_ctx;
  g_tab[T_CUDART][4] = (void*)&rt_primary_ctx_retain_flags;
  g_tab[T_CUDART][6] = (void*)&rt_get_module_ext1;
  g_tab[T_CUDART][7] = (void*)&rt_fn7;
  g_tab[T_CUDART][8] = (void*)&rt_get_module_ext2;
  g_tab[T_CUDART][12] = (void*)&rt_load_compilers;
  g_tab[T_HOOKS][1] = (void*)&hooks_slot1;
  g_tab[T_HOOKS][4] = (void*)&hooks_slot4;
  g_tab[T_TLS][2] = (void*)&tls_slot2;
  g_tab[T_HOOKS][2] = (void*)&hooks_buf1;
  g_tab[T_HOOKS][6] = (void*)&hooks_buf2;
  g_tab[T_CLS][0] = (void*)&cls_put;
  g_tab[T_CLS][1] = (void*)&cls_delete;
  g_tab[T_CLS][2] = (void*)&cls_get;
  g_tab[T_CLS][3] = nullptr;
  g_tab[T_CHECKS][2] = (void*)&checks_context;
  g_tab[T_CHECKS][3] = (void*)&checks_fn3;
  g_tab[T_INTEGRITY][1] = (void*)&integrity_check;
}

static bool uuid_is(const Uuid* id, const char* hex) { return uuid_hex(id) == hex; }

static CUresult get_export_table(const void** table, const Uuid* id) {
  if (!table || !id) return CUDA_ERROR_INVALID_VALUE;
  *table = nullptr;
  static std::once_flag once;
  std::call_once(once, [] { build(); g_built = true; });
  for (int t = 0; t < T_COUNT; t++)
    if (uuid_is(id, kSpec[t].uuid_hex)) {
      if (trace_on()) logf("cuGetExportTable(%s) -> %s", kSpec[t].uuid_hex, kSpec[t].name);
      *table = g_tab[t];
      return 0;
    }
  std::string h = uuid_hex(id);
  const char* nm = "unknown to us";
  for (auto& k : kUnserved)
    if (h == k.uuid_hex) nm = k.name;
  // The real driver answers an unknown UUID with CUDA_ERROR_INVALID_VALUE and a NULL table (checked with tools/probe_tables.c);
  // a table that exists on the real driver but is not implemented here is CUDA_ERROR_NOT_SUPPORTED. Both say so on stderr, once.
  bool known = nm[0] != 'u';
  static std::mutex m;
  static std::set<std::string> seen;
  {
    std::lock_guard<std::mutex> g(m);
    if (seen.insert(h).second)
      logf("cuGetExportTable: table %s (%s) is not served; returning %s", h.c_str(), nm, known ? "CUDA_ERROR_NOT_SUPPORTED" : "CUDA_ERROR_INVALID_VALUE");
  }
  return known ? CUDA_ERROR_NOT_SUPPORTED : CUDA_ERROR_INVALID_VALUE;
}

}  // namespace dark
