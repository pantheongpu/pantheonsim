// libamdhip64.so.7 stand-in: the HIP runtime API on top of the CUDA driver API.
// gfx1030 code objects are lifted to PTX at load time (python3 -m amd2ptx, cached by content hash) and
// launched with the explicit arguments only.  Every exported symbol of the real library that is not
// implemented here is a stub (stubs.cpp) that prints its name once and returns hipErrorNotSupported.
#include <hip/hip_runtime_api.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <mutex>
#include <unistd.h>
#include <sys/stat.h>

#define API(ret, name) extern "C" __attribute__((visibility("default"))) ret name

// ---- bookkeeping --------------------------------------------------------------------------
static std::mutex g_mu;
static thread_local hipError_t t_last = hipSuccess;
static CUcontext g_ctx = nullptr;
static bool g_init = false;

extern "C" int hip_unsupported(const char* name) {
  static std::set<std::string> seen; static std::mutex m;
  std::lock_guard<std::mutex> l(m);
  if (seen.insert(name).second) fprintf(stderr, "[hip-shim] %s is not supported (hipErrorNotSupported)\n", name);
  t_last = hipErrorNotSupported;
  return hipErrorNotSupported;
}

static hipError_t map_err(CUresult r) {
  switch (r) {
    case CUDA_SUCCESS: return hipSuccess;
    case CUDA_ERROR_INVALID_VALUE: return hipErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY: return hipErrorOutOfMemory;
    case CUDA_ERROR_NOT_INITIALIZED: return hipErrorNotInitialized;
    case CUDA_ERROR_NOT_READY: return hipErrorNotReady;
    case CUDA_ERROR_INVALID_HANDLE: return hipErrorInvalidResourceHandle;
    case CUDA_ERROR_NOT_FOUND: return hipErrorNotFound;
    case CUDA_ERROR_NOT_SUPPORTED: return hipErrorNotSupported;
    default: return hipErrorUnknown;
  }
}
static hipError_t fin(CUresult r, const char* what = nullptr) {
  hipError_t e = map_err(r);
  if (e != hipSuccess) {
    const char* s = nullptr; cuGetErrorString(r, &s);
    if (what && getenv("HIP_SHIM_TRACE")) fprintf(stderr, "[hip-shim] %s failed: %d %s\n", what, (int)r, s ? s : "?");
    t_last = e;
  }
  return e;
}
static hipError_t ensure() {
  static thread_local bool set = false;
  if (!g_init) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_init) {
      CUresult r = cuInit(0); if (r) return fin(r, "cuInit");
      CUdevice d; r = cuDeviceGet(&d, 0); if (r) return fin(r, "cuDeviceGet");
      r = cuDevicePrimaryCtxRetain(&g_ctx, d); if (r) return fin(r, "primary ctx");
      g_init = true;
    }
  }
  if (!set) { CUresult r = cuCtxSetCurrent(g_ctx); if (r) return fin(r, "cuCtxSetCurrent"); set = true; }
  return hipSuccess;
}
#define ENSURE() do { hipError_t _e = ensure(); if (_e) return _e; } while (0)

// ---- code objects: bundle parse, hash, lift (cached), load ---------------------------------
struct ShimModule;
struct ShimFunction { CUfunction f = nullptr; std::string name; ShimModule* mod = nullptr; std::string unsupported; size_t dyn_fixed = 0; bool dyn = false; size_t argbytes = 0; };
struct ShimModule {
  CUmodule m = nullptr; std::string ptx; std::map<std::string, ShimFunction*> fns; std::string err;
  std::vector<std::string> bad_kernels;
};

static std::string hash_hex(const std::string& d) {
  uint64_t a = 1469598103934665603ULL, b = 0x9E3779B97F4A7C15ULL;
  for (unsigned char c : d) { a = (a ^ c) * 1099511628211ULL; b = (b + c) * 0xff51afd7ed558ccdULL; b ^= b >> 29; }
  char buf[40]; snprintf(buf, sizeof buf, "%016llx%016llx", (unsigned long long)a, (unsigned long long)b); return buf;
}
static std::string read_file(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); if (!f) return ""; std::string s; char b[65536]; size_t n;
  while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s;
}
static void mkdirs(const std::string& p) { std::string c; for (size_t i = 0; i < p.size(); i++) { c += p[i]; if (p[i] == '/' || i + 1 == p.size()) mkdir(c.c_str(), 0755); } }

// Extract the gfx103x code object from a clang offload bundle (or accept a bare ELF).
static bool extract_co(const std::string& blob, std::string& co, std::string& why) {
  if (blob.size() > 4 && memcmp(blob.data(), "\x7f" "ELF", 4) == 0) { co = blob; return true; }
  if (blob.size() < 32 || memcmp(blob.data(), "__CLANG_OFFLOAD_BUNDLE__", 24) != 0) { why = "not an ELF or clang offload bundle (compressed bundles are not supported)"; return false; }
  uint64_t n; memcpy(&n, blob.data() + 24, 8); size_t p = 32;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t off, sz, idl; memcpy(&off, blob.data() + p, 8); memcpy(&sz, blob.data() + p + 8, 8); memcpy(&idl, blob.data() + p + 16, 8);
    std::string id = blob.substr(p + 24, idl); p += 24 + idl;
    if (id.find("gfx1030") != std::string::npos || id.find("gfx1031") != std::string::npos) { co = blob.substr(off, sz); return true; }
  }
  why = "no gfx1030/gfx1031 code object in the bundle (the lifter handles RDNA2 wave32 only)"; return false;
}

static ShimFunction* get_function(ShimModule* m, const char* name);
static ShimModule* load_code_object(const std::string& blob, std::string& why) {
  std::string co;
  if (!extract_co(blob, co, why)) return nullptr;
  // the cache key covers the lifter's own sources, so a lifter change never serves a stale PTX
  std::string key = co;
  if (const char* ah0 = getenv("AMD2PTX_HOME")) for (const char* f : {"lift", "emit_ptx", "passes", "decode", "elfco", "ir", "cli"}) key += read_file(std::string(ah0) + "/amd2ptx/" + f + ".py");
  for (const char* ev : {"AMD2PTX_CHECK_UNIFORM", "AMD2PTX_NO_UNROLL", "AMD2PTX_NOOPT", "AMD2PTX_DISABLE"}) if (getenv(ev)) key += std::string("|") + ev + getenv(ev);   // lifter switches are part of the cache key
  std::string h = hash_hex(key);
  const char* home = getenv("HOME"); std::string dir = std::string(getenv("AMD2PTX_CACHE") ? getenv("AMD2PTX_CACHE") : (home ? std::string(home) + "/.cache/amd2ptx" : "/tmp/amd2ptx"));
  mkdirs(dir);
  std::string ptxp = dir + "/" + h + ".ptx";
  std::string ptx = read_file(ptxp);
  if (ptx.empty()) {
    std::string cop = dir + "/" + h + ".co"; FILE* f = fopen(cop.c_str(), "wb"); fwrite(co.data(), 1, co.size(), f); fclose(f);
    const char* ah = getenv("AMD2PTX_HOME");
    std::string cmd = std::string("PYTHONPATH=") + (ah ? ah : ".") + " python3 -m amd2ptx --keep-going '" + cop + "' -o '" + ptxp + ".tmp' 2>" + dir + "/" + h + ".log";
    if (getenv("HIP_SHIM_TRACE")) fprintf(stderr, "[hip-shim] lifting %s\n", cop.c_str());
    int rc = system(cmd.c_str());
    if (rc != 0) { why = "lifter failed: " + read_file(dir + "/" + h + ".log"); return nullptr; }
    rename((ptxp + ".tmp").c_str(), ptxp.c_str());
    ptx = read_file(ptxp);
  }
  ShimModule* m = new ShimModule; m->ptx = ptx;
  // kernels the lifter refused
  size_t pos = 0; const std::string tag = "// AMD2PTX-UNSUPPORTED ";
  while ((pos = ptx.find(tag, pos)) != std::string::npos) {
    size_t e = ptx.find('\n', pos); std::string line = ptx.substr(pos + tag.size(), e - pos - tag.size());
    size_t c = line.find(':'); std::string nm = line.substr(0, c);
    ShimFunction* fn = new ShimFunction; fn->name = nm; fn->mod = m; fn->unsupported = line; m->fns[nm] = fn; pos = e;
  }
  char elog[4096] = {0};
  CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void* vals[2] = {elog, (void*)(uintptr_t)sizeof elog};
  CUresult r = cuModuleLoadDataEx(&m->m, ptx.c_str(), 2, opts, vals);
  if (r != CUDA_SUCCESS) { why = std::string("cuModuleLoadData(lifted PTX) failed: ") + elog; delete m; return nullptr; }
  // per-kernel facts the lifter left in the PTX: dynamic-LDS static part, and the explicit-argument byte size (for the HIP `extra` launch form)
  size_t p0 = 0; const std::string dt = "// AMD2PTX-DYNLDS ";
  while ((p0 = ptx.find(dt, p0)) != std::string::npos) {
    size_t e = ptx.find('\n', p0); std::string l = ptx.substr(p0 + dt.size(), e - p0 - dt.size()); size_t sp = l.find(' ');
    std::string nm = l.substr(0, sp); size_t fx = strtoull(l.c_str() + sp + 1, nullptr, 10);
    ShimFunction* fn = get_function(m, nm.c_str()); if (fn) { fn->dyn = true; fn->dyn_fixed = fx; } p0 = e;
  }
  p0 = 0; const std::string et = ".visible .entry ";
  while ((p0 = ptx.find(et, p0)) != std::string::npos) {
    size_t lp = ptx.find('(', p0), rp = ptx.find(')', lp); std::string nm = ptx.substr(p0 + et.size(), lp - p0 - et.size());
    std::string params = ptx.substr(lp, rp - lp); size_t off = 0, q = 0;
    while ((q = params.find(".param ", q)) != std::string::npos) {
      size_t eol = params.find_first_of(",\n)", q); if (eol == std::string::npos) eol = params.size(); std::string ln = params.substr(q, eol - q); size_t sz, al;
      size_t b8 = ln.find(".b8");
      if (b8 != std::string::npos) { size_t lb = ln.find('['); sz = strtoull(ln.c_str() + lb + 1, nullptr, 10); size_t ap = ln.find(".align "); al = ap == std::string::npos ? 1 : strtoull(ln.c_str() + ap + 7, nullptr, 10); }
      else { sz = ln.find(".u64") != std::string::npos ? 8 : 4; al = sz; }
      off = (off + al - 1) / al * al + sz; q = eol;
    }
    ShimFunction* fn = get_function(m, nm.c_str()); if (fn) fn->argbytes = off; p0 = rp;
  }
  return m;
}

static ShimFunction* get_function(ShimModule* m, const char* name) {
  auto it = m->fns.find(name);
  if (it != m->fns.end()) return it->second;
  ShimFunction* fn = new ShimFunction; fn->name = name; fn->mod = m;
  CUresult r = cuModuleGetFunction(&fn->f, m->m, name);
  if (r != CUDA_SUCCESS) { delete fn; return nullptr; }
  m->fns[name] = fn; return fn;
}
static void note_bad_function(ShimFunction* f) {
  static std::set<std::string> seen;
  if (seen.insert(f->name).second) fprintf(stderr, "[hip-shim] kernel %s could not be lifted: %s\n", f->name.c_str(), f->unsupported.c_str());
}

// ---- errors, versions, device ---------------------------------------------------------------
API(const char*, hipGetErrorString)(hipError_t e) {
  switch (e) {
    case hipSuccess: return "no error"; case hipErrorInvalidValue: return "invalid argument"; case hipErrorOutOfMemory: return "out of memory";
    case hipErrorNotInitialized: return "initialization error"; case hipErrorInvalidDevice: return "invalid device ordinal";
    case hipErrorNotSupported: return "operation not supported"; case hipErrorNotReady: return "device not ready";
    case hipErrorInvalidResourceHandle: return "invalid resource handle"; case hipErrorNotFound: return "named symbol not found";
    default: return "unknown error";
  }
}
API(const char*, hipGetErrorName)(hipError_t e) {
  switch (e) {
    case hipSuccess: return "hipSuccess"; case hipErrorInvalidValue: return "hipErrorInvalidValue"; case hipErrorOutOfMemory: return "hipErrorOutOfMemory";
    case hipErrorNotInitialized: return "hipErrorNotInitialized"; case hipErrorInvalidDevice: return "hipErrorInvalidDevice";
    case hipErrorNotSupported: return "hipErrorNotSupported"; case hipErrorNotReady: return "hipErrorNotReady";
    case hipErrorInvalidResourceHandle: return "hipErrorInvalidResourceHandle"; case hipErrorNotFound: return "hipErrorNotFound";
    default: return "hipErrorUnknown";
  }
}
API(hipError_t, hipGetLastError)(void) { hipError_t e = t_last; t_last = hipSuccess; return e; }
API(hipError_t, hipPeekAtLastError)(void) { return t_last; }
API(hipError_t, hipInit)(unsigned int) { ENSURE(); return hipSuccess; }
API(hipError_t, hipDriverGetVersion)(int* v) { if (!v) return hipErrorInvalidValue; *v = 70251831; return hipSuccess; }
API(hipError_t, hipRuntimeGetVersion)(int* v) { if (!v) return hipErrorInvalidValue; *v = 70251831; return hipSuccess; }
API(hipError_t, hipGetDeviceCount)(int* n) { ENSURE(); if (!n) return hipErrorInvalidValue; *n = 1; return hipSuccess; }
API(hipError_t, hipSetDevice)(int d) { ENSURE(); return d == 0 ? hipSuccess : hipErrorInvalidDevice; }
API(hipError_t, hipGetDevice)(int* d) { ENSURE(); if (!d) return hipErrorInvalidValue; *d = 0; return hipSuccess; }
API(hipError_t, hipDeviceSynchronize)(void) { ENSURE(); return fin(cuCtxSynchronize(), "sync"); }
API(hipError_t, hipDeviceReset)(void) { ENSURE(); return hipSuccess; }

static int cuattr(CUdevice_attribute a) { int v = 0; CUdevice d; cuDeviceGet(&d, 0); cuDeviceGetAttribute(&v, a, d); return v; }
API(hipError_t, hipGetDevicePropertiesR0600)(hipDeviceProp_tR0600* p, int dev) {
  ENSURE(); if (!p || dev != 0) return hipErrorInvalidDevice;
  memset(p, 0, sizeof *p);
  CUdevice d; cuDeviceGet(&d, 0);
  char nm[200]; cuDeviceGetName(nm, sizeof nm, d);
  snprintf(p->name, sizeof p->name, "%s (gfx1030 lifted by hip-shim)", nm);
  size_t tot = 0; cuDeviceTotalMem(&tot, d); p->totalGlobalMem = tot;
  p->sharedMemPerBlock = cuattr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
  p->regsPerBlock = cuattr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
  p->warpSize = 32;                       // the lifted code is wave32
  p->maxThreadsPerBlock = 1024;
  p->maxThreadsDim[0] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X); p->maxThreadsDim[1] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y); p->maxThreadsDim[2] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z);
  p->maxGridSize[0] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X); p->maxGridSize[1] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y); p->maxGridSize[2] = cuattr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z);
  p->clockRate = cuattr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
  p->totalConstMem = cuattr(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY);
  p->major = 10; p->minor = 3;            // gfx1030
  p->multiProcessorCount = cuattr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
  p->l2CacheSize = cuattr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
  p->maxSharedMemoryPerMultiProcessor = cuattr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
  p->integrated = 0; p->concurrentKernels = 1; p->managedMemory = 0;
  p->pciBusID = cuattr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID); p->pciDeviceID = cuattr(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
  strcpy(p->gcnArchName, "gfx1030");
  p->maxThreadsPerMultiProcessor = cuattr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
  return hipSuccess;
}
API(hipError_t, hipDeviceGetAttribute)(int* pi, hipDeviceAttribute_t a, int dev) {
  ENSURE(); if (!pi || dev != 0) return hipErrorInvalidValue;
  switch (a) {
    case hipDeviceAttributeWarpSize: *pi = 32; return hipSuccess;
    case hipDeviceAttributeMaxThreadsPerBlock: *pi = 1024; return hipSuccess;
    case hipDeviceAttributeMultiprocessorCount: *pi = cuattr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT); return hipSuccess;
    case hipDeviceAttributeComputeCapabilityMajor: *pi = 10; return hipSuccess;
    case hipDeviceAttributeComputeCapabilityMinor: *pi = 3; return hipSuccess;
    case hipDeviceAttributeMaxSharedMemoryPerBlock: *pi = cuattr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK); return hipSuccess;
    case hipDeviceAttributeClockRate: *pi = cuattr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE); return hipSuccess;
    case hipDeviceAttributeMaxBlockDimX: *pi = cuattr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X); return hipSuccess;
    case hipDeviceAttributeMaxGridDimX: *pi = cuattr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X); return hipSuccess;
    default: hip_unsupported("hipDeviceGetAttribute(attr)"); return hipErrorNotSupported;
  }
}
API(hipError_t, hipMemGetInfo)(size_t* f, size_t* t) { ENSURE(); return fin(cuMemGetInfo(f, t), "meminfo"); }

// ---- memory ---------------------------------------------------------------------------------
API(hipError_t, hipMalloc)(void** p, size_t n) { ENSURE(); if (!p) return hipErrorInvalidValue; if (!n) { *p = nullptr; return hipSuccess; }
  CUdeviceptr d; CUresult r = cuMemAlloc(&d, n); if (r) return fin(r, "hipMalloc"); *p = (void*)d; return hipSuccess; }
API(hipError_t, hipFree)(void* p) { ENSURE(); if (!p) return hipSuccess; return fin(cuMemFree((CUdeviceptr)p), "hipFree"); }
API(hipError_t, hipHostMalloc)(void** p, size_t n, unsigned int fl) { ENSURE(); if (!p) return hipErrorInvalidValue; return fin(cuMemHostAlloc(p, n, 0), "hipHostMalloc"); }
API(hipError_t, hipHostFree)(void* p) { ENSURE(); return p ? fin(cuMemFreeHost(p), "hipHostFree") : hipSuccess; }
API(hipError_t, hipFreeHost)(void* p) { ENSURE(); return p ? fin(cuMemFreeHost(p), "hipFreeHost") : hipSuccess; }
API(hipError_t, hipMemcpy)(void* d, const void* s, size_t n, hipMemcpyKind) { ENSURE(); if (!n) return hipSuccess; return fin(cuMemcpy((CUdeviceptr)d, (CUdeviceptr)s, n), "hipMemcpy"); }
API(hipError_t, hipMemcpyAsync)(void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t st) { ENSURE(); if (!n) return hipSuccess; return fin(cuMemcpyAsync((CUdeviceptr)d, (CUdeviceptr)s, n, (CUstream)st), "hipMemcpyAsync"); }
API(hipError_t, hipMemcpyHtoD)(hipDeviceptr_t d, const void* s, size_t n) { ENSURE(); return fin(cuMemcpyHtoD((CUdeviceptr)d, s, n), "hipMemcpyHtoD"); }
API(hipError_t, hipMemcpyDtoH)(void* d, hipDeviceptr_t s, size_t n) { ENSURE(); return fin(cuMemcpyDtoH(d, (CUdeviceptr)s, n), "hipMemcpyDtoH"); }
API(hipError_t, hipMemcpyDtoD)(hipDeviceptr_t d, hipDeviceptr_t s, size_t n) { ENSURE(); return fin(cuMemcpyDtoD((CUdeviceptr)d, (CUdeviceptr)s, n), "hipMemcpyDtoD"); }
API(hipError_t, hipMemset)(void* p, int v, size_t n) { ENSURE(); if (!n) return hipSuccess; return fin(cuMemsetD8((CUdeviceptr)p, (unsigned char)v, n), "hipMemset"); }
API(hipError_t, hipMemsetAsync)(void* p, int v, size_t n, hipStream_t s) { ENSURE(); if (!n) return hipSuccess; return fin(cuMemsetD8Async((CUdeviceptr)p, (unsigned char)v, n, (CUstream)s), "hipMemsetAsync"); }
API(hipError_t, hipMemsetD32)(hipDeviceptr_t p, int v, size_t n) { ENSURE(); return fin(cuMemsetD32((CUdeviceptr)p, (unsigned)v, n), "hipMemsetD32"); }

// ---- streams and events ---------------------------------------------------------------------
API(hipError_t, hipStreamCreate)(hipStream_t* s) { ENSURE(); return fin(cuStreamCreate((CUstream*)s, 0), "hipStreamCreate"); }
API(hipError_t, hipStreamCreateWithFlags)(hipStream_t* s, unsigned int f) { ENSURE(); return fin(cuStreamCreate((CUstream*)s, f), "hipStreamCreateWithFlags"); }
API(hipError_t, hipStreamDestroy)(hipStream_t s) { ENSURE(); return fin(cuStreamDestroy((CUstream)s), "hipStreamDestroy"); }
API(hipError_t, hipStreamSynchronize)(hipStream_t s) { ENSURE(); return fin(cuStreamSynchronize((CUstream)s), "hipStreamSynchronize"); }
API(hipError_t, hipStreamQuery)(hipStream_t s) { ENSURE(); CUresult r = cuStreamQuery((CUstream)s); return r == CUDA_ERROR_NOT_READY ? hipErrorNotReady : fin(r, "hipStreamQuery"); }
API(hipError_t, hipStreamWaitEvent)(hipStream_t s, hipEvent_t e, unsigned int f) { ENSURE(); return fin(cuStreamWaitEvent((CUstream)s, (CUevent)e, f), "hipStreamWaitEvent"); }
API(hipError_t, hipEventCreate)(hipEvent_t* e) { ENSURE(); return fin(cuEventCreate((CUevent*)e, 0), "hipEventCreate"); }
API(hipError_t, hipEventCreateWithFlags)(hipEvent_t* e, unsigned int f) { ENSURE(); return fin(cuEventCreate((CUevent*)e, f), "hipEventCreateWithFlags"); }
API(hipError_t, hipEventRecord)(hipEvent_t e, hipStream_t s) { ENSURE(); return fin(cuEventRecord((CUevent)e, (CUstream)s), "hipEventRecord"); }
API(hipError_t, hipEventSynchronize)(hipEvent_t e) { ENSURE(); return fin(cuEventSynchronize((CUevent)e), "hipEventSynchronize"); }
API(hipError_t, hipEventQuery)(hipEvent_t e) { ENSURE(); CUresult r = cuEventQuery((CUevent)e); return r == CUDA_ERROR_NOT_READY ? hipErrorNotReady : fin(r, "hipEventQuery"); }
API(hipError_t, hipEventElapsedTime)(float* ms, hipEvent_t a, hipEvent_t b) { ENSURE(); return fin(cuEventElapsedTime(ms, (CUevent)a, (CUevent)b), "hipEventElapsedTime"); }
API(hipError_t, hipEventDestroy)(hipEvent_t e) { ENSURE(); return fin(cuEventDestroy((CUevent)e), "hipEventDestroy"); }

// ---- modules and launches -------------------------------------------------------------------
// HIP_SHIM_KTIME=1: sum of per-launch GPU time (events around each launch), printed at exit as KTIME_MS=...
static bool g_ktime = getenv("HIP_SHIM_KTIME") != nullptr; static double g_ktime_ms = 0; static long g_klaunches = 0;
struct KtimePrinter { ~KtimePrinter() { if (g_ktime) fprintf(stderr, "KTIME_MS=%.4f LAUNCHES=%ld\n", g_ktime_ms, g_klaunches); } } g_ktime_printer;
static hipError_t launch_inner(ShimFunction* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shm, hipStream_t s, void** params, void** extra);
static hipError_t launch(ShimFunction* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shm, hipStream_t s, void** params, void** extra) {
  if (!g_ktime) return launch_inner(f, gx, gy, gz, bx, by, bz, shm, s, params, extra);
  static CUevent e0 = nullptr, e1 = nullptr; if (!e0) { cuEventCreate(&e0, 0); cuEventCreate(&e1, 0); }
  cuEventRecord(e0, (CUstream)s); hipError_t r = launch_inner(f, gx, gy, gz, bx, by, bz, shm, s, params, extra); cuEventRecord(e1, (CUstream)s); cuEventSynchronize(e1);
  float ms = 0; if (cuEventElapsedTime(&ms, e0, e1) == CUDA_SUCCESS) { g_ktime_ms += ms; g_klaunches++; } return r;
}
static hipError_t launch_inner(ShimFunction* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                         unsigned shm, hipStream_t s, void** params, void** extra) {
  if (!f) return hipErrorInvalidResourceHandle;
  if (!f->f) { note_bad_function(f); t_last = hipErrorNotSupported; return hipErrorNotSupported; }
  if (f->dyn) shm += (unsigned)f->dyn_fixed;       // all LDS is one extern array: static part + the launch's dynamic bytes
  if (extra) {                       // HIP_LAUNCH_PARAM_{BUFFER_POINTER,BUFFER_SIZE,END} -> CU_LAUNCH_PARAM_*; the HIP buffer may carry hidden args: send only the explicit bytes
    void* buf = nullptr; for (int i = 0; extra[i] != (void*)0x03 && i < 8; i += 2) if (extra[i] == (void*)0x01) buf = extra[i + 1];
    size_t sz = f->argbytes; void* ex[5] = {(void*)0x01, buf, (void*)0x02, &sz, nullptr};
    return fin(cuLaunchKernel(f->f, gx, gy, gz, bx, by, bz, shm, (CUstream)s, nullptr, ex), "launch(extra)");
  }
  return fin(cuLaunchKernel(f->f, gx, gy, gz, bx, by, bz, shm, (CUstream)s, params, nullptr), "launch");
}
API(hipError_t, hipModuleLoadData)(hipModule_t* mod, const void* image) {
  ENSURE(); if (!mod || !image) return hipErrorInvalidValue;
  // we cannot know the image size: bundles carry their own sizes, an ELF's size is derived from its section table
  const unsigned char* b = (const unsigned char*)image; size_t size = 0;
  if (memcmp(b, "\x7f" "ELF", 4) == 0) { uint64_t shoff; memcpy(&shoff, b + 40, 8); uint16_t esz, num; memcpy(&esz, b + 58, 2); memcpy(&num, b + 60, 2); size = shoff + (size_t)esz * num; }
  else if (memcmp(b, "__CLANG_OFFLOAD_BUNDLE__", 24) == 0) {
    uint64_t n; memcpy(&n, b + 24, 8); size_t p = 32;
    for (uint64_t i = 0; i < n; i++) { uint64_t off, sz, idl; memcpy(&off, b + p, 8); memcpy(&sz, b + p + 8, 8); memcpy(&idl, b + p + 16, 8); p += 24 + idl; if (off + sz > size) size = off + sz; }
  } else { fprintf(stderr, "[hip-shim] hipModuleLoadData: unrecognised image\n"); return hipErrorInvalidValue; }
  std::string why; ShimModule* m = load_code_object(std::string((const char*)image, size), why);
  if (!m) { fprintf(stderr, "[hip-shim] module load failed: %s\n", why.c_str()); t_last = hipErrorNotSupported; return hipErrorNotSupported; }
  *mod = (hipModule_t)m; return hipSuccess;
}
API(hipError_t, hipModuleLoadDataEx)(hipModule_t* mod, const void* image, unsigned, hipJitOption*, void**) { return hipModuleLoadData(mod, image); }
API(hipError_t, hipModuleLoad)(hipModule_t* mod, const char* path) {
  ENSURE(); std::string blob = read_file(path ? path : ""); if (blob.empty()) return hipErrorFileNotFound;
  std::string why; ShimModule* m = load_code_object(blob, why);
  if (!m) { fprintf(stderr, "[hip-shim] hipModuleLoad(%s) failed: %s\n", path, why.c_str()); t_last = hipErrorNotSupported; return hipErrorNotSupported; }
  *mod = (hipModule_t)m; return hipSuccess;
}
API(hipError_t, hipModuleUnload)(hipModule_t m) { return hipSuccess; }
API(hipError_t, hipModuleGetFunction)(hipFunction_t* f, hipModule_t m, const char* name) {
  ENSURE(); if (!f || !m || !name) return hipErrorInvalidValue;
  ShimFunction* fn = get_function((ShimModule*)m, name); if (!fn) return hipErrorNotFound;
  *f = (hipFunction_t)fn; return hipSuccess;
}
API(hipError_t, hipModuleLaunchKernel)(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                       unsigned shm, hipStream_t s, void** params, void** extra) {
  ENSURE(); return launch((ShimFunction*)f, gx, gy, gz, bx, by, bz, shm, s, params, extra);
}

// compiled-in kernels (<<<>>>): fat binary registration + hipLaunchKernel
struct FatBin { const void* bundle = nullptr; ShimModule* mod = nullptr; std::string why; bool tried = false; };
struct HostFn { FatBin* fb; std::string dev_name; ShimFunction* fn = nullptr; };
static std::map<const void*, HostFn> g_host_fns;
extern "C" __attribute__((visibility("default"))) void** __hipRegisterFatBinary(const void* data) {
  struct Wrapper { int magic, version; const void* binary; void* dummy; };
  const Wrapper* w = (const Wrapper*)data; FatBin* fb = new FatBin; fb->bundle = w->binary; return (void**)fb;
}
extern "C" __attribute__((visibility("default"))) void __hipUnregisterFatBinary(void**) {}
extern "C" __attribute__((visibility("default"))) void __hipRegisterFunction(void** modules, const void* hostFn, char* devFn, const char*, unsigned, void*, void*, void*, void*, int*) {
  std::lock_guard<std::mutex> l(g_mu); g_host_fns[hostFn] = HostFn{(FatBin*)modules, devFn};
}
struct CallCfg { dim3 g, b; size_t shm; hipStream_t s; };
static thread_local std::vector<CallCfg> t_cfg;
extern "C" __attribute__((visibility("default"))) hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t shm, hipStream_t s) { t_cfg.push_back({g, b, shm, s}); return hipSuccess; }
extern "C" __attribute__((visibility("default"))) hipError_t __hipPopCallConfiguration(dim3* g, dim3* b, size_t* shm, hipStream_t* s) {
  if (t_cfg.empty()) return hipErrorInvalidValue; CallCfg c = t_cfg.back(); t_cfg.pop_back(); *g = c.g; *b = c.b; *shm = c.shm; *s = c.s; return hipSuccess;
}
static std::string ptx_name(const std::string& n) { std::string r = n; for (char& c : r) if (!(isalnum((unsigned char)c) || c == '_' || c == '$')) c = '_'; return r; }
struct HostVar { FatBin* fb; std::string name; };
static std::map<const void*, HostVar> g_host_vars;
extern "C" __attribute__((visibility("default"))) void __hipRegisterVar(void** modules, void* hostVar, char* deviceVar, const char* deviceName, int ext, size_t size, int constant, int global) {
  std::lock_guard<std::mutex> l(g_mu); g_host_vars[hostVar] = HostVar{(FatBin*)modules, deviceVar};
}
static ShimModule* fatbin_module(FatBin* fb) {
  std::lock_guard<std::mutex> l(g_mu);
  if (!fb->tried) {
    fb->tried = true;
    const unsigned char* b0 = (const unsigned char*)fb->bundle; uint64_t n; memcpy(&n, b0 + 24, 8); size_t p = 32, size = 0;
    for (uint64_t i = 0; i < n; i++) { uint64_t off, sz, idl; memcpy(&off, b0 + p, 8); memcpy(&sz, b0 + p + 8, 8); memcpy(&idl, b0 + p + 16, 8); p += 24 + idl; if (off + sz > size) size = off + sz; }
    fb->mod = load_code_object(std::string((const char*)b0, size), fb->why);
    if (!fb->mod) fprintf(stderr, "[hip-shim] could not load the embedded code object: %s\n", fb->why.c_str());
  }
  return fb->mod;
}
static hipError_t symbol_ptr(const void* sym, CUdeviceptr* dp, size_t* sz) {
  ENSURE(); HostVar* hv; { std::lock_guard<std::mutex> l(g_mu); auto it = g_host_vars.find(sym); if (it == g_host_vars.end()) return hipErrorInvalidSymbol; hv = &it->second; }
  ShimModule* m = fatbin_module(hv->fb); if (!m) return hipErrorNotSupported;
  size_t bytes = 0; CUresult r = cuModuleGetGlobal(dp, &bytes, m->m, ptx_name(hv->name).c_str()); if (r) return fin(r, "cuModuleGetGlobal"); if (sz) *sz = bytes; return hipSuccess;
}
API(hipError_t, hipMemcpyToSymbol)(const void* sym, const void* src, size_t n, size_t off, hipMemcpyKind) {
  CUdeviceptr d; size_t sz; hipError_t e = symbol_ptr(sym, &d, &sz); if (e) return e; if (off + n > sz) return hipErrorInvalidValue; return fin(cuMemcpyHtoD(d + off, src, n), "hipMemcpyToSymbol");
}
API(hipError_t, hipMemcpyFromSymbol)(void* dst, const void* sym, size_t n, size_t off, hipMemcpyKind) {
  CUdeviceptr d; size_t sz; hipError_t e = symbol_ptr(sym, &d, &sz); if (e) return e; if (off + n > sz) return hipErrorInvalidValue; return fin(cuMemcpyDtoH(dst, d + off, n), "hipMemcpyFromSymbol");
}
API(hipError_t, hipGetSymbolAddress)(void** dp, const void* sym) { CUdeviceptr d; size_t sz; hipError_t e = symbol_ptr(sym, &d, &sz); if (e) return e; *dp = (void*)d; return hipSuccess; }
API(hipError_t, hipGetSymbolSize)(size_t* sz, const void* sym) { CUdeviceptr d; return symbol_ptr(sym, &d, sz); }
API(hipError_t, hipModuleGetGlobal)(hipDeviceptr_t* dp, size_t* bytes, hipModule_t m, const char* name) {
  ENSURE(); CUdeviceptr d; size_t sz = 0; CUresult r = cuModuleGetGlobal(&d, &sz, ((ShimModule*)m)->m, ptx_name(name).c_str()); if (r) return fin(r, "hipModuleGetGlobal"); if (dp) *dp = (hipDeviceptr_t)d; if (bytes) *bytes = sz; return hipSuccess;
}
API(hipError_t, hipLaunchKernel)(const void* hostFn, dim3 g, dim3 b, void** args, size_t shm, hipStream_t s) {
  ENSURE();
  HostFn* h; { std::lock_guard<std::mutex> l(g_mu); auto it = g_host_fns.find(hostFn); if (it == g_host_fns.end()) return hipErrorInvalidDeviceFunction; h = &it->second; }
  if (!h->fn) {
    std::lock_guard<std::mutex> l(g_mu);
    FatBin* fb = h->fb;
    if (!fb->tried) {
      fb->tried = true;
      std::string blob; { // bundle size: derive from the entries
        const unsigned char* b0 = (const unsigned char*)fb->bundle; uint64_t n; memcpy(&n, b0 + 24, 8); size_t p = 32, size = 0;
        for (uint64_t i = 0; i < n; i++) { uint64_t off, sz, idl; memcpy(&off, b0 + p, 8); memcpy(&sz, b0 + p + 8, 8); memcpy(&idl, b0 + p + 16, 8); p += 24 + idl; if (off + sz > size) size = off + sz; }
        blob.assign((const char*)b0, size); }
      fb->mod = load_code_object(blob, fb->why);
      if (!fb->mod) fprintf(stderr, "[hip-shim] could not load the embedded code object: %s\n", fb->why.c_str());
    }
    if (!fb->mod) { t_last = hipErrorNotSupported; return hipErrorNotSupported; }
    h->fn = get_function(fb->mod, h->dev_name.c_str());
    if (!h->fn) { fprintf(stderr, "[hip-shim] kernel %s not found in the module\n", h->dev_name.c_str()); return hipErrorNotFound; }
  }
  return launch(h->fn, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned)shm, s, args, nullptr);
}
