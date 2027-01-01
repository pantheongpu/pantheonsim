// libcuda.so.1 on top of libamdhip64: the CUDA driver API entry points a runtime-free program (or a library
// that dlopens libcuda) needs. Same split as xv_rt.cpp: generated forwarders and stubs from the table
// (xv_gen_drv.inc), hand-written calls here. CU* handles are the HIP handles, passed through.
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <execinfo.h>
#include <signal.h>

#include <algorithm>
#include <mutex>

#include "xv_core.hpp"
#include "xv_types.h"

using namespace xv;

#define XV_TRACE(name) do { if (xv::trace_on()) xv::logf("%s", name); } while (0)

enum { CUDA_ERROR_NOT_SUPPORTED = 801, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_INVALID_IMAGE = 200, CUDA_ERROR_INVALID_PTX = 218 };

static CUresult xv_drv(hipError_t e);
static int xv_unsupported(const char* name) {
  note_unsupported(name);
  return CUDA_ERROR_NOT_SUPPORTED;
}
static hipStream_t xv_stream(CUstream s) {
  switch ((uintptr_t)s) {
    case XV_STREAM_LEGACY: return nullptr;
    case XV_STREAM_PER_THREAD: return hipStreamPerThread;
    default: return (hipStream_t)s;
  }
}


// Debug aid: XV_BACKTRACE=1 prints a native backtrace (frames of the CUDA program's own static runtime included) when the
// process dies on SIGSEGV/SIGABRT/SIGBUS. Used to find which runtime code path a driver answer sent the program into.
static void bt_handler(int sig) {
  void* fr[64];
  int n = backtrace(fr, 64);
  fprintf(stderr, "xvendor: fatal signal %d, backtrace:\n", sig);
  for (int i = 0; i < n; i++) {
    Dl_info d;
    if (dladdr(fr[i], &d) && d.dli_fname)
      fprintf(stderr, "  #%d %s+0x%lx (%s)\n", i, d.dli_fname, (unsigned long)((char*)fr[i] - (char*)d.dli_fbase), d.dli_sname ? d.dli_sname : "?");
    else
      fprintf(stderr, "  #%d %p\n", i, fr[i]);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}
static void on_exit_deinit();
__attribute__((constructor)) static void shim_init() {
  atexit(on_exit_deinit);   // registered after the program's static destructors, so it runs before them; see dark::g_deinit
  if (!getenv("XV_BACKTRACE")) return;
  signal(SIGSEGV, bt_handler);
  signal(SIGABRT, bt_handler);
  signal(SIGBUS, bt_handler);
}

// Refuse to run anything on a GPU other than the one the translator targets (XV_GPU_ARCH, default gfx1030): code
// built for gfx1030 on another RDNA2 part is not guaranteed to be safe, and a wedged card costs a root reset.
static bool arch_ok() {
  static int ok = -1;
  if (ok >= 0) return ok;
  hipDeviceProp_tR0600 h;
  const char* want = getenv("XV_GPU_ARCH") ? getenv("XV_GPU_ARCH") : "gfx1030";
  int dev = 0;
  (void)hipGetDevice(&dev);
  ok = hipGetDevicePropertiesR0600(&h, dev) == hipSuccess && strncmp(h.gcnArchName, want, strlen(want)) == 0;
  if (!ok) logf("refusing to translate for device %d: it is not %s (set XV_GPU_ARCH to override)", dev, want);
  return ok;
}

#include "xv_gen_drv.inc"

extern "C" CUresult cuDeviceGetUuid_v2(void* uuid, CUdevice dev);
extern "C" CUresult cuDeviceGetAttribute(int* value, int attr, CUdevice dev);
extern "C" CUresult cuDriverGetVersion(int* v);

static CUresult xv_drv(hipError_t e) { return e == hipSuccess ? 0 : xv_hip_to_cuda_err((int)e); }

extern "C" XV_EXPORT CUresult cuGetErrorName(CUresult e, const char** s) { XV_TRACE("cuGetErrorName");
  if (!s) return CUDA_ERROR_INVALID_VALUE;
  const char* n = xv_cu_err_name(e);   // CUDA_ERROR_* spelling from the CUresult enum
  if (!n) { *s = nullptr; return CUDA_ERROR_INVALID_VALUE; }
  *s = n;
  return 0;
}
extern "C" XV_EXPORT CUresult cuGetErrorString(CUresult e, const char** s) { XV_TRACE("cuGetErrorString");
  if (!s) return CUDA_ERROR_INVALID_VALUE;
  int h = xv_cuda_to_hip_err(e);
  if (h < 0) { *s = nullptr; return CUDA_ERROR_INVALID_VALUE; }
  *s = hipGetErrorString((hipError_t)h);
  return 0;
}

// Device attributes. Three kinds of answer:
//  * HIP has the attribute under another number (the attr rows of the table): HIP's value, with the same adjustments
//    cudaGetDeviceProperties makes where HIP's number would mislead a CUDA program (constant memory, unified addressing);
//  * HIP has no such attribute but its property struct has the field: the field;
//  * neither: the value in `kNoHip` (0 / -1 where CUDA's own answer is "not supported" on this device, never a made up
//    capability). A statically linked cudart asks for 111 attributes at init and fails if one errors, so the shared
//    runtime's "INVALID_VALUE for what HIP lacks" is not an option here (it asks the driver, not the shim's rt).
static void advertised_cc_drv(int* a, int* b) {
  *a = 7;
  *b = 5;
  if (const char* e = getenv("XV_CC")) sscanf(e, "%d.%d", a, b);
}
static bool attr_from_props(int attr, CUdevice dev, int* v) {
  hipDeviceProp_tR0600 p;
  if (hipGetDevicePropertiesR0600(&p, dev) != hipSuccess) return false;
  switch (attr) {
    case 35: *v = p.tccDriver; return true;
    case 37: *v = p.memoryBusWidth; return true;
    case 42: *v = p.maxTexture1DLayered[0]; return true;
    case 43: *v = p.maxTexture1DLayered[1]; return true;
    case 27: *v = p.maxTexture2DLayered[0]; return true;
    case 28: *v = p.maxTexture2DLayered[1]; return true;
    case 29: *v = p.maxTexture2DLayered[2]; return true;
    case 45: *v = p.maxTexture2DGather[0]; return true;
    case 46: *v = p.maxTexture2DGather[1]; return true;
    case 47: *v = p.maxTexture3DAlt[0]; return true;
    case 48: *v = p.maxTexture3DAlt[1]; return true;
    case 49: *v = p.maxTexture3DAlt[2]; return true;
    case 52: *v = p.maxTextureCubemap; return true;
    case 53: *v = p.maxTextureCubemapLayered[0]; return true;
    case 54: *v = p.maxTextureCubemapLayered[1]; return true;
    case 55: *v = p.maxSurface1D; return true;
    case 56: *v = p.maxSurface2D[0]; return true;
    case 57: *v = p.maxSurface2D[1]; return true;
    case 58: *v = p.maxSurface3D[0]; return true;
    case 59: *v = p.maxSurface3D[1]; return true;
    case 60: *v = p.maxSurface3D[2]; return true;
    case 61: *v = p.maxSurface1DLayered[0]; return true;
    case 62: *v = p.maxSurface1DLayered[1]; return true;
    case 63: *v = p.maxSurface2DLayered[0]; return true;
    case 64: *v = p.maxSurface2DLayered[1]; return true;
    case 65: *v = p.maxSurface2DLayered[2]; return true;
    case 66: *v = p.maxSurfaceCubemap; return true;
    case 67: *v = p.maxSurfaceCubemapLayered[0]; return true;
    case 68: *v = p.maxSurfaceCubemapLayered[1]; return true;
    case 70: *v = p.maxTexture2DLinear[0]; return true;
    case 71: *v = p.maxTexture2DLinear[1]; return true;
    case 72: *v = p.maxTexture2DLinear[2]; return true;
    case 73: *v = p.maxTexture2DMipmap[0]; return true;
    case 74: *v = p.maxTexture2DMipmap[1]; return true;
    case 77: *v = p.maxTexture1DMipmap; return true;
    case 97: *v = (int)p.sharedMemPerBlockOptin; return true;
    case 108: *v = p.persistingL2CacheMaxSize; return true;
    case 109: *v = p.accessPolicyMaxWindowSize; return true;
    case 111: *v = (int)p.reservedSharedMemPerBlock; return true;
    case 113: *v = p.hostRegisterReadOnlySupported; return true;
    case 114: *v = p.timelineSemaphoreInteropSupported; return true;
    case 116: *v = p.gpuDirectRDMASupported; return true;
    case 118: *v = p.gpuDirectRDMAWritesOrdering; return true;
    case 120: *v = p.clusterLaunch; return true;
    case 125: *v = p.ipcEventSupported; return true;
    default: return false;
  }
}
// attributes neither HIP nor its property struct has: CUDA's answer for "not available on this device"
static bool attr_not_available(int attr, int* v) {
  switch (attr) {
    case 112:   // sparse CUDA arrays
    case 117:   // GPUDirect RDMA flush-writes options (bit mask)
    case 121:   // deferred-mapping CUDA arrays
    case 129:   // reserved
    case 130:   // NUMA config
    case 133:   // MPS enabled
    case 139:   // GPU PCI device id (vendor/device pair) -- NVIDIA-specific
    case 140:   // GPU PCI subsystem id
    case 143:   // host NUMA multinode IPC
      *v = 0;
      return true;
    case 131: *v = -1; return true;   // NUMA id: none
    default: return false;
  }
}
static CUresult device_attr_impl(int* value, int attr, CUdevice dev);
extern "C" XV_EXPORT CUresult cuDeviceGetAttribute(int* value, int attr, CUdevice dev) {
  XV_TRACE("cuDeviceGetAttribute");
  CUresult r = device_attr_impl(value, attr, dev);
  if (getenv("XV_TRACE_ATTR")) logf("attr %d dev %d -> rc %d value %d", attr, dev, (int)r, value ? *value : -999);
  return r;
}
static CUresult device_attr_impl(int* value, int attr, CUdevice dev) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  if (attr == 75 || attr == 76) {
    int a, b;
    advertised_cc_drv(&a, &b);
    *value = attr == 75 ? a : b;
    return 0;
  }
  int h = xv_attr_cuda_to_hip(attr);
  if (h >= 0) {
    hipError_t e = hipDeviceGetAttribute(value, (hipDeviceAttribute_t)h, dev);
    if (e != hipSuccess) {
      // HIP declares the attribute but this ROCm/device does not answer it (measured: TccDriver): the property struct, else report
      if (attr_from_props(attr, dev, value)) return 0;
      static std::mutex m;
      static std::set<int> seen;
      std::lock_guard<std::mutex> g(m);
      if (seen.insert(attr).second) logf("cuDeviceGetAttribute: HIP refused attribute %d (%s)", attr, hipGetErrorString(e));
      return xv_drv(e);
    }
    if (attr == 9 && *value > 65536) *value = 65536;   // totalConstMem: HIP says INT_MAX; CUDA programs size against 64 KiB
    if (attr == 41) *value = 1;                         // unified addressing: one address space on 64-bit ROCm (HIP reports 0)
    if (attr == 39 && *value == 0) *value = 2048;       // as cudaGetDeviceProperties: sane floors where HIP reports 0
    if (attr == 106 && *value == 0) *value = 16;
    return 0;
  }
  if (attr_from_props(attr, dev, value)) return 0;
  if (attr_not_available(attr, value)) {
    static std::mutex m;
    static std::set<int> seen;
    std::lock_guard<std::mutex> g(m);
    if (seen.insert(attr).second && trace_on()) logf("cuDeviceGetAttribute: attribute %d has no HIP counterpart, answering the 'not available' value %d", attr, *value);
    return 0;
  }
  static std::mutex m;
  static std::set<int> seen;
  std::lock_guard<std::mutex> g(m);
  if (seen.insert(attr).second) logf("cuDeviceGetAttribute: CUDA attribute %d is unknown to the shim: CUDA_ERROR_INVALID_VALUE", attr);
  return CUDA_ERROR_INVALID_VALUE;
}

extern "C" XV_EXPORT CUresult cuMemAllocHost_v2(void** p, size_t n) { XV_TRACE("cuMemAllocHost_v2"); return xv_drv(hipHostMalloc(p, n, hipHostMallocDefault)); }
// The CUDA notion of "current context": none until the program (or its runtime) makes one current on this thread. HIP makes
// a context current implicitly on first use, which would make cuCtxGetCurrent answer non-NULL where CUDA says NULL; a static
// cudart branches on exactly that (the first context-local-storage lookup must fail with INVALID_CONTEXT, observed on the
// real driver, or the runtime takes an error-reporting detour), so the shim tracks its own per-thread value and also tells HIP.
static thread_local hipCtx_t t_cuda_ctx = nullptr;
// A reset primary context is destroyed: the handle stays what the thread's cuCtxGetCurrent reports, but the context is dead
// (a context-local-storage get answers CUDA_ERROR_INVALID_CONTEXT, observed on the real driver after cuDevicePrimaryCtxReset
// while cuCtxGetCurrent still returned non-NULL) until cuDevicePrimaryCtxRetain brings it back (observed: the get after the
// retain answers "not found", 400, not 201).
static std::mutex g_dead_mu;
static std::set<void*> g_dead;
static void ctx_kill(void* c) { std::lock_guard<std::mutex> g(g_dead_mu); g_dead.insert(c); }
static void ctx_revive(void* c) { std::lock_guard<std::mutex> g(g_dead_mu); g_dead.erase(c); }
static bool ctx_alive() {
  if (!t_cuda_ctx) return false;
  std::lock_guard<std::mutex> g(g_dead_mu);
  return !g_dead.count(t_cuda_ctx);
}
extern "C" XV_EXPORT CUresult cuDevicePrimaryCtxRetain(CUcontext* c, CUdevice dev) {
  XV_TRACE("cuDevicePrimaryCtxRetain");
  CUresult r = xv_drv(hipDevicePrimaryCtxRetain((hipCtx_t*)c, dev));
  if (!r && c) ctx_revive(*c);
  return r;
}
extern "C" XV_EXPORT CUresult cuCtxGetCurrent(CUcontext* c) {
  XV_TRACE("cuCtxGetCurrent");
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  *c = (CUcontext)t_cuda_ctx;
  return 0;
}
extern "C" XV_EXPORT CUresult cuCtxSetCurrent(CUcontext c) {
  XV_TRACE("cuCtxSetCurrent");
  if (c) {
    CUresult r = xv_drv(hipCtxSetCurrent((hipCtx_t)c));
    if (r) return r;
  }
  t_cuda_ctx = (hipCtx_t)c;
  return 0;
}

// Module loading: the image is PTX text, a fatbin, or a cubin. PTX/fatbin go through the translator (the whole
// module; the runtime shim's per-kernel fallback is not repeated here), cubin (SASS) cannot be run.
static CUresult load_image(CUmodule* mod, const void* image) {
  if (!mod || !image) return CUDA_ERROR_INVALID_VALUE;
  if (!arch_ok()) return 100;   // CUDA_ERROR_NO_DEVICE
  std::string ptx, err;
  uint32_t magic;
  memcpy(&magic, image, 4);
  if (magic == 0x466243B1 || magic == 0xBA55ED50) {
    int n_elf = 0;
    auto e = fatbin_ptx(image, &err, &n_elf);
    if (e.empty()) {
      logf("cuModuleLoadData: fatbin without PTX (%d SASS image(s)): %s", n_elf, err.c_str());
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    size_t best = 0;
    for (size_t i = 1; i < e.size(); i++)
      if (e[i].arch > e[best].arch) best = i;
    ptx = e[best].data;
  } else if (magic == 0x464c457f) {
    logf("cuModuleLoadData: ELF image (cubin/SASS) cannot run on this GPU");
    return CUDA_ERROR_NOT_SUPPORTED;
  } else
    ptx = (const char*)image;
  std::string co = translate_ptx(ptx, "", &err);
  if (co.empty()) {
    logf("cuModuleLoadData: translator: %s", err.c_str());
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  return xv_drv(hipModuleLoadData((hipModule_t*)mod, co.data()));
}
extern "C" XV_EXPORT CUresult cuModuleLoadData(CUmodule* m, const void* image) {
  XV_TRACE("cuModuleLoadData");
  return load_image(m, image);
}
extern "C" XV_EXPORT CUresult cuModuleLoadDataEx(CUmodule* m, const void* image, unsigned, void*, void**) {
  XV_TRACE("cuModuleLoadDataEx");
  return load_image(m, image);
}

// libcudart_static (the nvcc default) does not link libcuda: it dlopens it and asks cuGetProcAddress_v2 for every
// driver function. The answer is one of our own exports. cuGetExportTable (the hidden internal tables it also
// needs) is below.
extern "C" XV_EXPORT CUresult cuGetProcAddress_v2(const char* sym, void** pfn, int version, unsigned long long flags, int* status) {
  (void)flags;
  XV_TRACE("cuGetProcAddress_v2");
  if (!sym || !pfn) return CUDA_ERROR_INVALID_VALUE;
  Dl_info info;
  void* self = nullptr;
  if (dladdr((void*)&cuGetProcAddress_v2, &info)) self = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
  void* f = nullptr;
  if (self) {
    for (int v = 8; v >= 2 && !f; v--) {
      std::string n = std::string(sym) + "_v" + std::to_string(v);
      f = dlsym(self, n.c_str());
    }
    if (!f) f = dlsym(self, sym);
  }
  if (trace_on()) logf("cuGetProcAddress(%s, version %d) -> %s", sym, version, f ? "found" : "not found");
  *pfn = f;
  if (status) *status = f ? 0 /* SUCCESS */ : 1 /* SYMBOL_NOT_FOUND */;
  return f ? 0 : CUDA_ERROR_NOT_SUPPORTED;
}

// The hidden internal tables (UUID-keyed vtables) a statically linked cudart requires: see xv_dark.inc and EXPORT_TABLES.md.
#include "xv_dark.inc"
static void on_exit_deinit() { dark::g_deinit = true; }
#include "xv_drv_more.inc"
extern "C" XV_EXPORT CUresult cuGetExportTable(const void** table, const void* uuid) {
  return dark::get_export_table(table, (const dark::Uuid*)uuid);
}

extern "C" XV_EXPORT CUresult cuCtxSynchronize_v2(CUcontext) {
  XV_TRACE("cuCtxSynchronize_v2");
  return xv_drv(hipDeviceSynchronize());   // hipCtxSynchronize answers hipErrorNotSupported on ROCm 7.2
}
extern "C" XV_EXPORT CUresult cuCtxSynchronize(void) {
  XV_TRACE("cuCtxSynchronize");
  return xv_drv(hipDeviceSynchronize());
}

extern "C" XV_EXPORT CUresult cuDriverGetVersion(int* v) {
  XV_TRACE("cuDriverGetVersion");
  if (!v) return CUDA_ERROR_INVALID_VALUE;
  *v = 13020;
  return 0;
}
