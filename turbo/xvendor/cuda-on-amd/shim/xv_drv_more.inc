// xv_drv_more.inc -- driver calls a statically linked cudart makes (found with tools/etrace.cpp: 9 programs, ~55
// distinct driver calls) that were stubs in M1, plus the cuLibrary* module API the CUDA 13.2 runtime loads kernels
// through. Included by xv_drv.cpp after the generated forwarders.
//
// Handles stay HIP handles. A CUkernel (cuLibraryGetKernel) is the hipFunction_t itself, which is what
// cuLaunchKernel's generated forwarder takes (CUDA documents that a CUkernel can be passed as a CUfunction there).

// ------------------------------------------------------------------ small direct mappings
extern "C" XV_EXPORT CUresult cuModuleGetLoadingMode(int* mode) {
  XV_TRACE("cuModuleGetLoadingMode");
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  *mode = 2;   // CU_MODULE_LAZY_LOADING: the real driver says lazy; here kernels are translated at first use
  return 0;
}
extern "C" XV_EXPORT CUresult cuDeviceGetUuid_v2(void* uuid, CUdevice dev) {
  XV_TRACE("cuDeviceGetUuid_v2");
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  hipUUID u;
  hipError_t e = hipDeviceGetUuid(&u, dev);
  if (e != hipSuccess) return xv_drv(e);
  memcpy(uuid, u.bytes, 16);
  return 0;
}
extern "C" XV_EXPORT CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  XV_TRACE("cuDevicePrimaryCtxRelease_v2");
  if (dark::g_deinit) return dark::ERR_DEINITIALIZED;
  return xv_drv(hipDevicePrimaryCtxRelease(dev));
}
// CUDA accepts the call on an active primary context when the scheduling flags do not change (observed: cudaSetDeviceFlags(0) on
// an active context succeeds on the real driver; HIP answers "already in use"), and answers CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE
// (708) when they would change.
extern "C" XV_EXPORT CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned flags) {
  XV_TRACE("cuDevicePrimaryCtxSetFlags_v2");
  hipError_t e = hipDevicePrimaryCtxSetFlags(dev, flags);
  if (e == hipSuccess) return 0;
  unsigned cur = 0;
  int active = 0;
  if (hipDevicePrimaryCtxGetState(dev, &cur, &active) == hipSuccess && active) return ((cur ^ flags) & 7) == 0 ? 0 : 708;
  return xv_drv(e);
}
extern "C" XV_EXPORT CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned* flags, int* active) {
  XV_TRACE("cuDevicePrimaryCtxGetState");
  return xv_drv(hipDevicePrimaryCtxGetState(dev, flags, active));
}
// Reset: the runtime's per-context state (context-local storage) must see its destructors run, then the HIP context goes.
extern "C" XV_EXPORT CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  XV_TRACE("cuDevicePrimaryCtxReset_v2");
  hipCtx_t c = nullptr;
  if (hipDevicePrimaryCtxRetain(&c, dev) == hipSuccess && c) dark::cls_context_gone(c);
  hipError_t e = hipDevicePrimaryCtxReset(dev);
  if (e == hipErrorNotSupported) e = hipDeviceReset();   // measured on ROCm 7.2: see the note on cudaDeviceReset in M1.md
  if (c) ctx_kill(c);   // observed: the context is dead after the reset (see ctx_alive)
  return xv_drv(e);
}
extern "C" XV_EXPORT CUresult cuCtxGetDevice(CUdevice* dev) { XV_TRACE("cuCtxGetDevice"); return xv_drv(hipCtxGetDevice(dev)); }
extern "C" XV_EXPORT CUresult cuCtxGetDevice_v2(CUdevice* dev, CUcontext) { XV_TRACE("cuCtxGetDevice_v2"); return xv_drv(hipCtxGetDevice(dev)); }
// hipCtxGetFlags answers hipErrorNotSupported on ROCm 7.2 (measured); the flags of the primary context come from its state.
// CUDA always reports CU_CTX_MAP_HOST (8) (real driver: 8 after cudaSetDeviceFlags(0)).
extern "C" XV_EXPORT CUresult cuCtxGetFlags(unsigned* flags) {
  XV_TRACE("cuCtxGetFlags");
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  int dev = 0, active = 0;
  unsigned f = 0;
  if (hipCtxGetDevice(&dev) != hipSuccess) (void)hipGetDevice(&dev);
  if (hipDevicePrimaryCtxGetState(dev, &f, &active) != hipSuccess) return CUDA_ERROR_INVALID_VALUE;
  *flags = f | 8;
  return 0;
}
extern "C" XV_EXPORT CUresult cuCtxGetApiVersion(CUcontext, unsigned* v) {
  XV_TRACE("cuCtxGetApiVersion");
  if (!v) return CUDA_ERROR_INVALID_VALUE;
  *v = 13020;   // the same ABI generation cuDriverGetVersion reports
  return 0;
}
extern "C" XV_EXPORT CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest) {
  XV_TRACE("cuCtxGetStreamPriorityRange");
  return xv_drv(hipDeviceGetStreamPriorityRange(least, greatest));
}
extern "C" XV_EXPORT CUresult cuDeviceCanAccessPeer(int* can, CUdevice dev, CUdevice peer) { XV_TRACE("cuDeviceCanAccessPeer"); return xv_drv(hipDeviceCanAccessPeer(can, dev, peer)); }

extern "C" XV_EXPORT CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  XV_TRACE("cuMemcpyAsync");
  return xv_drv(hipMemcpyAsync((void*)dst, (const void*)src, n, hipMemcpyDefault, xv_stream(s)));   // CUDA's untyped copy: UVA decides the direction
}
extern "C" XV_EXPORT CUresult cuMemsetD8Async(CUdeviceptr p, unsigned char v, size_t n, CUstream s) { XV_TRACE("cuMemsetD8Async"); return xv_drv(hipMemsetD8Async((hipDeviceptr_t)p, v, n, xv_stream(s))); }
extern "C" XV_EXPORT CUresult cuMemsetD2D8_v2(CUdeviceptr p, size_t pitch, unsigned char v, size_t w, size_t h) { XV_TRACE("cuMemsetD2D8_v2"); return xv_drv(hipMemsetD2D8((hipDeviceptr_t)p, pitch, v, w, h)); }
extern "C" XV_EXPORT CUresult cuMemHostAlloc(void** pp, size_t n, unsigned flags) { XV_TRACE("cuMemHostAlloc"); return xv_drv(hipHostMalloc(pp, n, flags)); }   // Portable/DeviceMap/WriteCombined = 1/2/4 on both sides
extern "C" XV_EXPORT CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* d, void* h, unsigned flags) { XV_TRACE("cuMemHostGetDevicePointer_v2"); return xv_drv(hipHostGetDevicePointer((void**)d, h, flags)); }
extern "C" XV_EXPORT CUresult cuMemAllocPitch_v2(CUdeviceptr* d, size_t* pitch, size_t w, size_t h, unsigned elem) {
  XV_TRACE("cuMemAllocPitch_v2");
  (void)elem;   // HIP chooses its own pitch alignment (not CUDA's 512 bytes); programs must use the returned pitch
  return xv_drv(hipMallocPitch((void**)d, pitch, w, h));
}
extern "C" XV_EXPORT CUresult cuMemAllocManaged(CUdeviceptr* d, size_t n, unsigned flags) { XV_TRACE("cuMemAllocManaged"); return xv_drv(hipMallocManaged((void**)d, n, flags)); }
extern "C" XV_EXPORT CUresult cuStreamCreateWithPriority(CUstream* s, unsigned flags, int prio) { XV_TRACE("cuStreamCreateWithPriority"); return xv_drv(hipStreamCreateWithPriority((hipStream_t*)s, flags, prio)); }
extern "C" XV_EXPORT CUresult cuStreamGetFlags(CUstream s, unsigned* flags) { XV_TRACE("cuStreamGetFlags"); return xv_drv(hipStreamGetFlags(xv_stream(s), flags)); }

// 2-D copies between host and device memory (arrays are not supported). CUDA_MEMCPY2D with CUDA's memory type numbers.
struct XvMemcpy2D {
  size_t srcXInBytes, srcY;
  int srcMemoryType;
  const void* srcHost;
  CUdeviceptr srcDevice;
  void* srcArray;
  size_t srcPitch;
  size_t dstXInBytes, dstY;
  int dstMemoryType;
  void* dstHost;
  CUdeviceptr dstDevice;
  void* dstArray;
  size_t dstPitch;
  size_t WidthInBytes, Height;
};
static CUresult memcpy2d(const XvMemcpy2D* p, hipStream_t s, bool async) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  if (p->srcMemoryType == 3 || p->dstMemoryType == 3) return xv_unsupported("cuMemcpy2D with a CUarray");
  const char* src = p->srcMemoryType == 2 ? (const char*)p->srcDevice : (const char*)p->srcHost;   // 1 host, 2 device, 4 unified (host field)
  char* dst = p->dstMemoryType == 2 ? (char*)p->dstDevice : (char*)p->dstHost;
  if (p->srcMemoryType == 4) src = (const char*)(p->srcDevice ? p->srcDevice : (CUdeviceptr)p->srcHost);
  if (p->dstMemoryType == 4) dst = (char*)(p->dstDevice ? p->dstDevice : (CUdeviceptr)p->dstHost);
  src += p->srcY * p->srcPitch + p->srcXInBytes;
  dst += p->dstY * p->dstPitch + p->dstXInBytes;
  return xv_drv(async ? hipMemcpy2DAsync(dst, p->dstPitch, src, p->srcPitch, p->WidthInBytes, p->Height, hipMemcpyDefault, s)
                      : hipMemcpy2D(dst, p->dstPitch, src, p->srcPitch, p->WidthInBytes, p->Height, hipMemcpyDefault));
}
extern "C" XV_EXPORT CUresult cuMemcpy2D_v2(const XvMemcpy2D* p) { XV_TRACE("cuMemcpy2D_v2"); return memcpy2d(p, nullptr, false); }
extern "C" XV_EXPORT CUresult cuMemcpy2DUnaligned_v2(const XvMemcpy2D* p) { XV_TRACE("cuMemcpy2DUnaligned_v2"); return memcpy2d(p, nullptr, false); }
extern "C" XV_EXPORT CUresult cuMemcpy2DAsync_v2(const XvMemcpy2D* p, CUstream s) { XV_TRACE("cuMemcpy2DAsync_v2"); return memcpy2d(p, xv_stream(s), true); }

// ------------------------------------------------------------------ cuLibrary*: the CUDA 12+ module API
// cuLibraryLoadData(&lib, fatbin-wrapper | fatbin | PTX text, ...) keeps the PTX; cuLibraryGetKernel(&kernel, lib, name)
// translates lazily, one kernel at a time (ptx2gcn --kernel NAME), so a kernel the translator refuses fails only its own cuLibraryGetKernel: the same
// policy as the shared runtime's launch path in xv_rt.cpp) and returns the hipFunction_t.
namespace {
struct Lib {
  std::string text, err;
  bool whole_tried = false;
  hipModule_t whole = nullptr;
  std::string whole_err;
  bool split_done = false, split_ok = false;
  std::string pre;
  std::map<std::string, std::string> parts;
  std::map<std::string, hipModule_t> single;
};
std::mutex g_lib_mu;
std::set<Lib*> g_libs;

bool lib_load_co(const std::string& co, hipModule_t* m, std::string* err) {
  hipError_t e = hipModuleLoadData(m, co.data());
  if (e != hipSuccess) {
    *err = std::string("hipModuleLoadData rejected the translated code object: ") + hipGetErrorString(e);
    return false;
  }
  return true;
}
}  // namespace

extern "C" XV_EXPORT CUresult cuLibraryLoadData(void** out, const void* image, void*, void*, unsigned, void*, void*, unsigned) {
  XV_TRACE("cuLibraryLoadData");
  if (!out || !image) return CUDA_ERROR_INVALID_VALUE;
  Lib* l = new Lib;
  uint32_t magic;
  memcpy(&magic, image, 4);
  if (magic == 0x466243B1 || magic == 0xBA55ED50) {
    int n_elf = 0;
    std::string err;
    auto e = fatbin_ptx(image, &err, &n_elf);
    if (e.empty())
      l->err = err.empty() ? "the fatbin holds no PTX entry (" + std::to_string(n_elf) + " SASS image(s) only): nothing to translate" : "fatbin: " + err;
    else {
      size_t best = 0;
      for (size_t i = 1; i < e.size(); i++)
        if (e[i].arch > e[best].arch) best = i;
      l->text = e[best].data;
      if (trace_on()) logf("cuLibraryLoadData: %zu PTX entr%s, using sm_%u (%zu bytes), %d SASS image(s) ignored", e.size(), e.size() == 1 ? "y" : "ies", e[best].arch, l->text.size(), n_elf);
    }
  } else if (magic == 0x464c457f) {
    l->err = "ELF image (cubin/SASS) cannot run on this GPU";
  } else
    l->text = (const char*)image;
  {
    std::lock_guard<std::mutex> g(g_lib_mu);
    g_libs.insert(l);
  }
  *out = l;
  return 0;   // like the real lazy loader: image problems surface at cuLibraryGetKernel
}

static CUresult lib_kernel(hipFunction_t* fn, Lib* l, const char* name) {
  std::lock_guard<std::mutex> g(g_lib_mu);
  if (!g_libs.count(l)) return 400;   // CUDA_ERROR_INVALID_HANDLE
  auto fail = [&](CUresult c, const std::string& why) {
    logf("kernel %s cannot run: %s", name, why.c_str());
    return c;
  };
  if (!arch_ok()) return 100;
  if (l->text.empty()) return fail(209 /* NO_BINARY_FOR_GPU */, l->err.empty() ? "the library holds no PTX" : l->err);
  // The translator works per kernel (ptx2gcn --kernel NAME, xv_core.hpp translate_ptx): one kernel the
  // translator refuses fails only its own cuLibraryGetKernel, the rest of the library still loads.
  hipModule_t mod = nullptr;
  auto it = l->single.find(name);
  if (it != l->single.end()) mod = it->second;
  else {
    std::string err;
    std::string co = translate_ptx(l->text, name, &err);
    hipModule_t sm = nullptr;
    if (!co.empty() && lib_load_co(co, &sm, &err)) {
      l->single[name] = sm;
      mod = sm;
    } else
      return fail(CUDA_ERROR_NOT_SUPPORTED, "translator: " + err);
  }
  hipError_t e = hipModuleGetFunction(fn, mod, name);
  if (e != hipSuccess) return fail(500 /* CUDA_ERROR_NOT_FOUND */, std::string("hipModuleGetFunction: ") + hipGetErrorString(e));
  return 0;
}
extern "C" XV_EXPORT CUresult cuLibraryGetKernel(void** kernel, void* lib, const char* name) {
  XV_TRACE("cuLibraryGetKernel");
  if (!kernel || !lib || !name) return CUDA_ERROR_INVALID_VALUE;
  hipFunction_t f = nullptr;
  CUresult r = lib_kernel(&f, (Lib*)lib, name);
  if (r == 0) *kernel = f;
  return r;
}
extern "C" XV_EXPORT CUresult cuKernelGetFunction(CUfunction* f, void* kernel) {
  XV_TRACE("cuKernelGetFunction");
  if (!f || !kernel) return CUDA_ERROR_INVALID_VALUE;
  *f = (CUfunction)kernel;   // a CUkernel is the hipFunction_t already
  return 0;
}
extern "C" XV_EXPORT CUresult cuLibraryUnload(void* lib) {
  XV_TRACE("cuLibraryUnload");
  if (dark::g_deinit) return dark::ERR_DEINITIALIZED;
  Lib* l = (Lib*)lib;
  {
    std::lock_guard<std::mutex> g(g_lib_mu);
    if (!g_libs.erase(l)) return 400;
  }
  if (l->whole) (void)hipModuleUnload(l->whole);
  for (auto& kv : l->single) (void)hipModuleUnload(kv.second);
  delete l;
  return 0;
}
