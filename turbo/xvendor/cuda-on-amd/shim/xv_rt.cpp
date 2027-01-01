// libcudart.so.13 on top of libamdhip64: the CUDA runtime API and the __cuda* registration entry points that
// nvcc-generated host code calls. The simple forwarders and the unsupported stubs are generated from
// table/xv_table.tsv (xv_gen_rt.inc); this file holds the calls that need real mapping work (device properties,
// attributes, registration, launch, last-error semantics).
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <mutex>

#include "xv_core.hpp"
#include "xv_types.h"

using namespace xv;

#define XV_TRACE(name) do { if (xv::trace_on()) xv::logf("%s", name); } while (0)

static thread_local cudaError_t t_last = 0;

static cudaError_t xv_rt(hipError_t e);
static int xv_unsupported(const char* name) {
  note_unsupported(name);
  t_last = cudaErrorNotSupported;
  return cudaErrorNotSupported;
}
static hipStream_t xv_stream(cudaStream_t s) {
  switch ((uintptr_t)s) {
    case XV_STREAM_LEGACY: return nullptr;                 // the legacy default stream is HIP's null stream
    case XV_STREAM_PER_THREAD: return hipStreamPerThread;
    default: return (hipStream_t)s;
  }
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

#include "xv_gen_rt.inc"

static cudaError_t xv_rt(hipError_t e) {
  if (e == hipSuccess) return cudaSuccess;
  cudaError_t c = xv_hip_to_cuda_err((int)e);
  t_last = c;
  return c;
}
static cudaError_t xv_fail(cudaError_t c) {
  t_last = c;
  return c;
}

// ------------------------------------------------------------------ errors
extern "C" XV_EXPORT cudaError_t cudaGetLastError(void) { XV_TRACE("cudaGetLastError");
  cudaError_t e = t_last;
  t_last = 0;
  return e;
}
extern "C" XV_EXPORT cudaError_t cudaPeekAtLastError(void) { XV_TRACE("cudaPeekAtLastError"); return t_last; }
extern "C" XV_EXPORT const char* cudaGetErrorName(cudaError_t e) { XV_TRACE("cudaGetErrorName");
  const char* n = xv_cuda_err_name((int)e);
  return n ? n : "cudaErrorUnknown";
}
extern "C" XV_EXPORT const char* cudaGetErrorString(cudaError_t e) { XV_TRACE("cudaGetErrorString");
  int h = xv_cuda_to_hip_err((int)e);
  if (h < 0) return "unknown error";
  // HIP copies the CUDA texts except where it names itself; those two are patched (found by diffing 19 codes
  // against a native CUDA 13.2 run, results/errors_*.out)
  if (e == 35) return "CUDA driver version is insufficient for CUDA runtime version";
  if (e == 100) return "no CUDA-capable device is detected";
  return hipGetErrorString((hipError_t)h);
}

// ------------------------------------------------------------------ versions, memory
extern "C" XV_EXPORT cudaError_t cudaRuntimeGetVersion(int* v) { XV_TRACE("cudaRuntimeGetVersion");
  if (!v) return xv_fail(cudaErrorInvalidValue);
  *v = 13020;
  return cudaSuccess;
}
extern "C" XV_EXPORT cudaError_t cudaDriverGetVersion(int* v) { XV_TRACE("cudaDriverGetVersion");
  if (!v) return xv_fail(cudaErrorInvalidValue);
  *v = 13020;
  return cudaSuccess;
}
extern "C" XV_EXPORT cudaError_t cudaMallocHost(void** p, size_t size) {
  XV_TRACE("cudaMallocHost");
  return xv_rt(hipHostMalloc(p, size, hipHostMallocDefault));
}

// ------------------------------------------------------------------ device properties and attributes
// Compute capability: AMD has none. The default advertises 7.5 (what CUDA 13 can still compile for, no sm_80+
// features such as cp.async or bf16 tensor cores assumed); XV_CC=8.0 overrides. The AMD arch is never
// reported as major/minor because HIP's own numbers (gfx1030 -> 10.3) collide with real NVIDIA CCs.
static void advertised_cc(int* major, int* minor) {
  *major = 7;
  *minor = 5;
  if (const char* e = getenv("XV_CC")) sscanf(e, "%d.%d", major, minor);
}

extern "C" XV_EXPORT cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev) {
  XV_TRACE("cudaGetDeviceProperties");
  if (!p) return xv_fail(cudaErrorInvalidValue);
  hipDeviceProp_tR0600 h;
  hipError_t e = hipGetDevicePropertiesR0600(&h, dev);
  if (e != hipSuccess) return xv_rt(e);
  memset(p, 0, sizeof *p);
  memcpy(p->name, h.name, sizeof p->name);
  memcpy(&p->uuid, &h.uuid, sizeof p->uuid);
  memcpy(p->luid, h.luid, sizeof p->luid);
#define CP(f) p->f = h.f
#define CPA(f) memcpy(p->f, h.f, sizeof p->f)
  CP(luidDeviceNodeMask); CP(totalGlobalMem); CP(sharedMemPerBlock); CP(regsPerBlock); CP(warpSize); CP(memPitch);
  CP(maxThreadsPerBlock); CPA(maxThreadsDim); CPA(maxGridSize); CP(totalConstMem);
  advertised_cc(&p->major, &p->minor);
  CP(textureAlignment); CP(texturePitchAlignment); CP(multiProcessorCount); CP(integrated); CP(canMapHostMemory);
  CP(maxTexture1D); CP(maxTexture1DMipmap); CPA(maxTexture2D); CPA(maxTexture2DMipmap); CPA(maxTexture2DLinear);
  CPA(maxTexture2DGather); CPA(maxTexture3D); CPA(maxTexture3DAlt); CP(maxTextureCubemap); CPA(maxTexture1DLayered);
  CPA(maxTexture2DLayered); CPA(maxTextureCubemapLayered); CP(maxSurface1D); CPA(maxSurface2D); CPA(maxSurface3D);
  CPA(maxSurface1DLayered); CPA(maxSurface2DLayered); CP(maxSurfaceCubemap); CPA(maxSurfaceCubemapLayered);
  CP(surfaceAlignment); CP(concurrentKernels); CP(ECCEnabled); CP(pciBusID); CP(pciDeviceID); CP(pciDomainID);
  CP(tccDriver); CP(asyncEngineCount); CP(unifiedAddressing); CP(memoryBusWidth); CP(l2CacheSize);
  CP(persistingL2CacheMaxSize); CP(maxThreadsPerMultiProcessor); CP(streamPrioritiesSupported);
  CP(globalL1CacheSupported); CP(localL1CacheSupported); CP(sharedMemPerMultiprocessor); CP(regsPerMultiprocessor);
  CP(managedMemory); CP(isMultiGpuBoard); CP(multiGpuBoardGroupID); CP(hostNativeAtomicSupported);
  CP(pageableMemoryAccess); CP(concurrentManagedAccess); CP(computePreemptionSupported);
  CP(canUseHostPointerForRegisteredMem); CP(cooperativeLaunch); CP(sharedMemPerBlockOptin);
  CP(pageableMemoryAccessUsesHostPageTables); CP(directManagedMemAccessFromHost); CP(maxBlocksPerMultiProcessor);
  CP(accessPolicyMaxWindowSize); CP(reservedSharedMemPerBlock); CP(hostRegisterSupported);
  CP(hostRegisterReadOnlySupported); CP(timelineSemaphoreInteropSupported); CP(memoryPoolsSupported);
  CP(gpuDirectRDMASupported); CP(gpuDirectRDMAWritesOrdering); CP(ipcEventSupported); CP(clusterLaunch);
  CP(unifiedFunctionPointers);
  // Adjustments where HIP's value would mislead a CUDA program:
  //  - totalConstMem: HIP reports INT_MAX (AMD constant memory is ordinary read-only global memory); CUDA programs
  //    size __constant__ data against the 64 KiB architectural limit.
  //  - unifiedAddressing: HIP reports 0 on this stack, but host and device pointers share one address space on
  //    64-bit ROCm and hipMemcpyDefault works (tests/streams_events uses cudaMemcpyDefault).
  if (p->totalConstMem > 65536) p->totalConstMem = 65536;
  p->unifiedAddressing = 1;
  p->hostNumaId = -1;
  p->deviceNumaId = -1;
  // HIP reports a few fields as "unsupported" zeros on RDNA; keep sane floors where a program divides by them
  if (p->maxBlocksPerMultiProcessor == 0) p->maxBlocksPerMultiProcessor = 16;
  if (p->maxThreadsPerMultiProcessor == 0) p->maxThreadsPerMultiProcessor = 2048;
  return cudaSuccess;
}

extern "C" XV_EXPORT cudaError_t cudaDeviceGetAttribute(int* value, int attr, int dev) {
  XV_TRACE("cudaDeviceGetAttribute");
  if (!value) return xv_fail(cudaErrorInvalidValue);
  if (attr == 75 || attr == 76) {   // cudaDevAttrComputeCapabilityMajor / Minor
    int a, b;
    advertised_cc(&a, &b);
    *value = attr == 75 ? a : b;
    return cudaSuccess;
  }
  int h = xv_attr_cuda_to_hip(attr);
  if (h < 0) {
    static std::mutex m;
    static std::set<int> seen;
    std::lock_guard<std::mutex> g(m);
    if (seen.insert(attr).second) logf("cudaDeviceGetAttribute: CUDA attribute %d has no HIP counterpart in the table, cudaErrorInvalidValue", attr);
    return xv_fail(cudaErrorInvalidValue);
  }
  return xv_rt(hipDeviceGetAttribute(value, (hipDeviceAttribute_t)h, dev));
}

// ------------------------------------------------------------------ fatbin registration and kernel launch
namespace {
struct Mod;
struct Kern {
  std::string name;   // mangled device symbol, from __cudaRegisterFunction
  const void* host;
  Mod* mod;
  hipFunction_t fn = nullptr;
  hipModule_t hmod = nullptr;
  bool failed = false;
};
struct Var {
  std::string name;   // device symbol, from __cudaRegisterVar
  size_t size = 0;
  bool constant = false;
  struct Mod* mod = nullptr;
};
struct Mod {
  bool wide_tried = false;               // modules with __device__/__constant__ variables: one code object for all kernels
  hipModule_t wide = nullptr;
  std::string wide_err, wide_report;
  std::vector<FatEntry> ptx;
  std::string text;          // the PTX chosen for translation
  std::string err;
  void* handle_slot = nullptr;
  bool has_vars = false;
};

std::mutex g_mu;
std::map<const void*, Var> g_vars;
std::map<const void*, Kern*> g_by_host;
std::vector<Mod*> g_mods;

struct Cfg { xv_dim3 grid, block; size_t shmem; void* stream; };
thread_local std::vector<Cfg> t_cfg;

std::vector<hipModule_t> g_hmods;   // every code object loaded (the device printf ring lives in a module global of each)

bool load_co(const std::string& co, hipModule_t* m, std::string* err) {
  hipError_t e = hipModuleLoadData(m, co.data());
  if (e != hipSuccess) {
    *err = std::string("hipModuleLoadData rejected the translated code object: ") + hipGetErrorString(e);
    return false;
  }
  g_hmods.push_back(*m);
  return true;
}

// ---- device printf: the translated kernels append records to the module global `xv_printf_buf` (see ptxtrans/emit_llvm.py, _vprintf):
// u32 used-bytes counter at offset 0, records from offset 16: u32 size | u32 format length | u32 argument bytes | u32 threadIdx.x |
// format + NUL (padded to 8) | arguments (each aligned to its size). Drained after synchronisation and formatted with snprintf.
void printf_record(const char* rec) {
  uint32_t flen, alen;
  memcpy(&flen, rec + 4, 4);
  memcpy(&alen, rec + 8, 4);
  const char* fmt = rec + 16;
  const char* args = rec + 16 + ((flen + 1 + 7) & ~7u);
  const char* strs = args + ((alen + 7) & ~7u);   // 64-byte slots, one per %s, in order
  size_t off = 0, si = 0;
  std::string out;
  for (size_t i = 0; i < flen; i++) {
    if (fmt[i] != '%') { out += fmt[i]; continue; }
    if (i + 1 < flen && fmt[i + 1] == '%') { out += '%'; i++; continue; }
    size_t j = i + 1;
    std::string spec = "%";
    while (j < flen && strchr("-+ #0123456789.*", fmt[j])) {
      if (fmt[j] == '*') {            // an int argument: substitute its value
        off = (off + 3) & ~3u; int w; memcpy(&w, args + off, 4); off += 4;
        spec += std::to_string(w);
      } else spec += fmt[j];
      j++;
    }
    size_t lstart = j;
    while (j < flen && strchr("hlzjtL", fmt[j])) j++;
    if (j >= flen) break;
    char conv = fmt[j];
    std::string len(fmt + lstart, j - lstart);
    spec += len;
    spec += conv;
    char buf[1024];
    if (conv == 's') {
      off = (off + 7) & ~7u; off += 8;
      char tmp[64]; memcpy(tmp, strs + 64 * si, 64); tmp[63] = 0; si++;
      snprintf(buf, sizeof buf, spec.c_str(), tmp);
    } else if (strchr("fFeEgGaA", conv)) {
      off = (off + 7) & ~7u; double v; memcpy(&v, args + off, 8); off += 8;
      snprintf(buf, sizeof buf, spec.c_str(), v);
    } else if (conv == 'p' || len == "l" || len == "ll" || len == "z" || len == "j" || len == "t") {
      off = (off + 7) & ~7u; long long v; memcpy(&v, args + off, 8); off += 8;
      if (conv == 'p') snprintf(buf, sizeof buf, spec.c_str(), (void*)(intptr_t)v);
      else snprintf(buf, sizeof buf, spec.c_str(), v);
    } else {
      off = (off + 3) & ~3u; int v; memcpy(&v, args + off, 4); off += 4;
      snprintf(buf, sizeof buf, spec.c_str(), v);
    }
    out += buf;
    i = j;
  }
  fwrite(out.data(), 1, out.size(), stdout);
}

void xv_printf_drain() {
  static std::mutex pm;
  std::lock_guard<std::mutex> pg(pm);
  std::vector<hipModule_t> mods;
  { std::lock_guard<std::mutex> g(g_mu); mods = g_hmods; }
  for (hipModule_t m : mods) {
    hipDeviceptr_t p = nullptr;
    size_t sz = 0;
    if (hipModuleGetGlobal(&p, &sz, m, "xv_printf_buf") != hipSuccess || !p) continue;
    uint32_t used = 0;
    if (hipMemcpy(&used, p, 4, hipMemcpyDeviceToHost) != hipSuccess || used == 0) continue;
    if (used > sz - 16) {
      static bool told = false;
      if (!told) { told = true; fprintf(stderr, "xvendor: device printf ring full: records beyond %zu bytes are dropped (NVIDIA's own buffer is also finite)\n", sz - 16); }
      used = (uint32_t)(sz - 16);
    }
    std::vector<char> buf(used);
    if (hipMemcpy(buf.data(), (char*)p + 16, used, hipMemcpyDeviceToHost) != hipSuccess) continue;
    uint32_t zero = 0;
    (void)hipMemcpy(p, &zero, 4, hipMemcpyHostToDevice);
    for (size_t o = 0; o + 16 <= used;) {
      uint32_t rsz;
      memcpy(&rsz, buf.data() + o, 4);
      if (rsz < 16 || o + rsz > used) break;
      printf_record(buf.data() + o);
      o += rsz;
    }
  }
}

// The whole-module translation (every kernel that translates, one code object); done once per module.
bool wide_load(Mod* m) {
  if (!m->wide_tried) {
    m->wide_tried = true;
    std::string co = translate_ptx(m->text, "*", &m->wide_err, &m->wide_report);
    if (!co.empty() && !load_co(co, &m->wide, &m->wide_err)) m->wide = nullptr;
  }
  return m->wide != nullptr;
}

// Lazy, like CUDA's own lazy module loading: nothing is translated until a kernel of the module is first launched.
cudaError_t ensure_fn(Kern* k) {
  std::lock_guard<std::mutex> g(g_mu);
  if (k->fn) return cudaSuccess;
  if (k->failed) return cudaErrorNotSupported;
  Mod* m = k->mod;
  if (!arch_ok()) { k->failed = true; return cudaErrorNoDevice; }
  auto fail = [&](cudaError_t c, const std::string& why) {
    k->failed = true;
    logf("kernel %s cannot run: %s", k->name.c_str(), why.c_str());
    return c;
  };
  if (m->text.empty()) return fail(cudaErrorNoKernelImageForDevice, m->err.empty() ? "the fatbin holds no PTX (SASS only), nothing to translate" : m->err);
  if (m->has_vars) {
    // the module declares __device__/__constant__ variables: they must exist once, so all kernels that translate share one code object
    if (!wide_load(m)) return fail(cudaErrorNotSupported, "translator: " + m->wide_err);
    std::string line = "ok " + k->name;
    bool listed = false, ok = false;
    for (size_t pos = 0; pos < m->wide_report.size();) {
      size_t nl = m->wide_report.find('\n', pos);
      if (nl == std::string::npos) nl = m->wide_report.size();
      std::string l = m->wide_report.substr(pos, nl - pos);
      if (l.compare(0, line.size(), line) == 0 && l.size() == line.size()) listed = ok = true;
      else if (l.compare(0, 5 + k->name.size(), "fail " + k->name + " ") == 0) { listed = true; return fail(cudaErrorNotSupported, "translator: " + l.substr(6 + k->name.size())); }
      pos = nl + 1;
    }
    if (!listed || !ok) return fail(cudaErrorNotSupported, "translator: kernel not in the module report");
    hipError_t e = hipModuleGetFunction(&k->fn, m->wide, k->name.c_str());
    if (e != hipSuccess) return fail(cudaErrorInvalidDeviceFunction, std::string("hipModuleGetFunction: ") + hipGetErrorString(e));
    return cudaSuccess;
  }
  // one module per kernel: `ptx2gcn --kernel NAME` translates that entry (and the .funcs it calls) alone, so a kernel the
  // translator rejects only fails its own launches; a kernel that was translated keeps working whatever its neighbours need.
  std::string err;
  std::string co = translate_ptx(m->text, k->name, &err);
  hipModule_t mod = nullptr;
  if (co.empty()) return fail(cudaErrorNotSupported, "translator: " + err);
  if (!load_co(co, &mod, &err)) return fail(cudaErrorNotSupported, err);
  k->hmod = mod;
  hipError_t e = hipModuleGetFunction(&k->fn, mod, k->name.c_str());
  if (e != hipSuccess) return fail(cudaErrorInvalidDeviceFunction, std::string("hipModuleGetFunction: ") + hipGetErrorString(e));
  return cudaSuccess;
}

cudaError_t launch(Kern* k, xv_dim3 grid, xv_dim3 block, void** args, size_t shmem, void* stream, bool ptsz) {
  cudaError_t c = ensure_fn(k);
  if (c != cudaSuccess) return xv_fail(c);
  hipStream_t s = xv_stream((cudaStream_t)stream);
  if (ptsz && !stream) s = hipStreamPerThread;
  if (trace_on()) logf("launch %s grid=(%u,%u,%u) block=(%u,%u,%u) shmem=%zu", k->name.c_str(), grid.x, grid.y, grid.z, block.x, block.y, block.z, shmem);
  return xv_rt(hipModuleLaunchKernel(k->fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)shmem, s, args, nullptr));
}
}  // namespace

extern "C" XV_EXPORT cudaError_t cudaDeviceSynchronize() {
  XV_TRACE("cudaDeviceSynchronize");
  cudaError_t r = xv_rt(hipDeviceSynchronize());
  xv_printf_drain();
  return r;
}
extern "C" XV_EXPORT cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  XV_TRACE("cudaStreamSynchronize");
  cudaError_t r = xv_rt(hipStreamSynchronize(xv_stream(s)));
  xv_printf_drain();
  return r;
}
extern "C" XV_EXPORT cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
  XV_TRACE("cudaMemcpy");
  cudaError_t r = xv_rt(hipMemcpy(dst, src, n, (hipMemcpyKind)kind));    // a synchronous copy: the kernels before it are done, show their printf output
  xv_printf_drain();
  return r;
}
extern "C" XV_EXPORT cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  XV_TRACE("cudaEventSynchronize");
  cudaError_t r = xv_rt(hipEventSynchronize((hipEvent_t)e));
  xv_printf_drain();
  return r;
}
extern "C" XV_EXPORT cudaError_t cudaDeviceReset() {
  XV_TRACE("cudaDeviceReset");
  hipDeviceSynchronize();
  xv_printf_drain();
  return xv_rt(hipDeviceReset());
}

extern "C" XV_EXPORT void** __cudaRegisterFatBinary(void* wrapper) {
  XV_TRACE("__cudaRegisterFatBinary");
  static bool once = ([] { atexit([] { hipDeviceSynchronize(); xv_printf_drain(); fflush(stdout); }); return true; })();
  (void)once;
  Mod* m = new Mod;
  std::string err;
  int n_elf = 0;
  m->ptx = fatbin_ptx(wrapper, &err, &n_elf);
  if (m->ptx.empty()) m->err = err.empty() ? "fatbin holds no PTX entry (" + std::to_string(n_elf) + " SASS image(s) only)" : "fatbin: " + err;
  else {
    size_t best = 0;   // all PTX entries come from one source; the newest target is the one a CUDA 13 build wants
    for (size_t i = 1; i < m->ptx.size(); i++)
      if (m->ptx[i].arch > m->ptx[best].arch) best = i;
    m->text = m->ptx[best].data;
    if (trace_on()) logf("fatbin: %zu PTX entr%s, using sm_%u (%zu bytes), %d SASS image(s) ignored", m->ptx.size(), m->ptx.size() == 1 ? "y" : "ies", m->ptx[best].arch, m->text.size(), n_elf);
  }
  std::lock_guard<std::mutex> g(g_mu);
  g_mods.push_back(m);
  m->handle_slot = m;
  return &m->handle_slot;
}
extern "C" XV_EXPORT void __cudaRegisterFatBinaryEnd(void**) { XV_TRACE("__cudaRegisterFatBinaryEnd"); }
extern "C" XV_EXPORT void __cudaUnregisterFatBinary(void**) { XV_TRACE("__cudaUnregisterFatBinary"); }

extern "C" XV_EXPORT void __cudaRegisterFunction(void** handle, const char* host_fun, char* device_fun, const char* device_name,
                                                 int, void*, void*, void*, void*, int*) {
  XV_TRACE("__cudaRegisterFunction");
  Mod* m = (Mod*)*handle;
  Kern* k = new Kern;
  k->name = device_fun ? device_fun : device_name;
  k->host = host_fun;
  k->mod = m;
  std::lock_guard<std::mutex> g(g_mu);
  g_by_host[host_fun] = k;
}

// __device__/__constant__ variables: nvcc registers each at static-init time. A module with variables is translated as ONE code object
// (all kernels that translate) so each variable exists once; cudaMemcpyToSymbol & co. find it with hipModuleGetGlobal.
extern "C" XV_EXPORT void __cudaRegisterVar(void** handle, char* host_var, char* device_address, const char* device_name, int ext,
                                            size_t size, int constant, int global) {
  XV_TRACE("__cudaRegisterVar");
  (void)device_address; (void)ext; (void)global;
  Mod* m = (Mod*)*handle;
  std::lock_guard<std::mutex> g(g_mu);
  Var v;
  v.name = device_name;
  v.size = size;
  v.constant = constant != 0;
  v.mod = m;
  g_vars[host_var] = v;
  m->has_vars = true;
}

namespace {
// device address and size of a registered variable
cudaError_t symbol_addr(const void* sym, void** dptr, size_t* size) {
  Var v;
  {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_vars.find(sym);
    if (it == g_vars.end()) return xv_fail((cudaError_t)13 /* cudaErrorInvalidSymbol */);
    v = it->second;
  }
  std::lock_guard<std::mutex> g(g_mu);
  if (!arch_ok()) return xv_fail(cudaErrorNoDevice);
  if (!wide_load(v.mod)) {
    logf("variable %s: translator: %s", v.name.c_str(), v.mod->wide_err.c_str());
    return xv_fail(cudaErrorNotSupported);
  }
  hipDeviceptr_t p = nullptr;
  size_t sz = 0;
  hipError_t e = hipModuleGetGlobal(&p, &sz, v.mod->wide, v.name.c_str());
  if (e != hipSuccess) return xv_rt(e);
  if (dptr) *dptr = (void*)p;
  if (size) *size = sz;
  return cudaSuccess;
}
}  // namespace

extern "C" XV_EXPORT cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset, int kind) {
  XV_TRACE("cudaMemcpyToSymbol");
  void* d = nullptr; size_t sz = 0;
  cudaError_t c = symbol_addr(symbol, &d, &sz);
  if (c != cudaSuccess) return c;
  if (offset + count > sz) return xv_fail(cudaErrorInvalidValue);
  return xv_rt(hipMemcpy((char*)d + offset, src, count, (hipMemcpyKind)kind));
}
extern "C" XV_EXPORT cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
  XV_TRACE("cudaMemcpyFromSymbol");
  void* d = nullptr; size_t sz = 0;
  cudaError_t c = symbol_addr(symbol, &d, &sz);
  if (c != cudaSuccess) return c;
  if (offset + count > sz) return xv_fail(cudaErrorInvalidValue);
  return xv_rt(hipMemcpy(dst, (char*)d + offset, count, (hipMemcpyKind)kind));
}
extern "C" XV_EXPORT cudaError_t cudaGetSymbolAddress(void** dptr, const void* symbol) {
  XV_TRACE("cudaGetSymbolAddress");
  size_t sz = 0;
  return symbol_addr(symbol, dptr, &sz);
}
extern "C" XV_EXPORT cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol) {
  XV_TRACE("cudaGetSymbolSize");
  void* d = nullptr;
  return symbol_addr(symbol, &d, size);
}

extern "C" XV_EXPORT unsigned __cudaPushCallConfiguration(xv_dim3 grid, xv_dim3 block, size_t shmem, void* stream) { XV_TRACE("__cudaPushCallConfiguration");
  t_cfg.push_back({grid, block, shmem, stream});
  return 0;   // 0 = success; nvcc's stub treats non-zero as "skip the launch"
}
extern "C" XV_EXPORT cudaError_t __cudaPopCallConfiguration(xv_dim3* grid, xv_dim3* block, size_t* shmem, void* stream) { XV_TRACE("__cudaPopCallConfiguration");
  if (t_cfg.empty()) return xv_fail(1 /* cudaErrorInvalidValue */);
  Cfg c = t_cfg.back();
  t_cfg.pop_back();
  *grid = c.grid;
  *block = c.block;
  *shmem = c.shmem;
  *(void**)stream = c.stream;
  return cudaSuccess;
}

extern "C" XV_EXPORT cudaError_t __cudaGetKernel(cudaKernel_t* out, const void* host_fun) { XV_TRACE("__cudaGetKernel");
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_by_host.find(host_fun);
  if (it == g_by_host.end()) return xv_fail(cudaErrorInvalidDeviceFunction);
  *out = (cudaKernel_t)it->second;
  return cudaSuccess;
}
extern "C" XV_EXPORT cudaError_t __cudaLaunchKernel(cudaKernel_t k, xv_dim3 grid, xv_dim3 block, void** args, size_t shmem, cudaStream_t stream) { XV_TRACE("__cudaLaunchKernel");
  if (!k) return xv_fail(cudaErrorInvalidDeviceFunction);
  return launch((Kern*)k, grid, block, args, shmem, stream, false);
}
extern "C" XV_EXPORT cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t k, xv_dim3 grid, xv_dim3 block, void** args, size_t shmem, cudaStream_t stream) {
  if (!k) return xv_fail(cudaErrorInvalidDeviceFunction);
  return launch((Kern*)k, grid, block, args, shmem, stream, true);
}
extern "C" XV_EXPORT cudaError_t cudaLaunchKernel(const void* func, xv_dim3 grid, xv_dim3 block, void** args, size_t shmem, cudaStream_t stream) { XV_TRACE("cudaLaunchKernel");
  cudaKernel_t k;
  cudaError_t c = __cudaGetKernel(&k, func);
  if (c != cudaSuccess) return c;
  return launch((Kern*)k, grid, block, args, shmem, stream, false);
}
