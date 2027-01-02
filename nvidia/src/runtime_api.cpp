// libvgpucudart — VirtualGPU's implementation of the CUDA Runtime API.
//
// This is what unmodified nvcc-compiled applications link against. It replaces
// NVIDIA's libcudart: the same documented C ABI, backed by the VirtualGPU CPU
// engine instead of a GPU. It implements two documented interfaces:
//
//   1. The public CUDA Runtime API (cudaMalloc, cudaMemcpy, cudaLaunchKernel,
//      cudaGetDeviceProperties, ...), from docs.nvidia.com.
//   2. The nvcc host boilerplate ABI (__cudaRegisterFatBinary,
//      __cudaRegisterFunction, __cudaPushCallConfiguration, ...) that the
//      "<<<grid, block>>>" launch syntax lowers to, documented in the toolkit's
//      crt/host_runtime.h. These let a chevron launch route to cudaLaunchKernel.
//
// Building this file requires the CUDA toolkit's ABI headers (driver_types.h,
// vector_types.h) for the exact cudaDeviceProp / enum layout — they are used at
// build time only and not redistributed. The rest of VirtualGPU stays
// dependency-free; this shim is an optional target (see CMakeLists.txt).
//
// Everything is synchronous and deterministic, matching the engine.
// The vendor header is included so every entry point below is checked against
// NVIDIA's own declaration at compile time. Without it the shim's signatures
// were only as right as they looked, and several were not: cudaGraphInstantiate
// still had its CUDA 11 arity, and half the graph and capture calls took int
// where the API takes an enum or an opaque handle.
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <vector_types.h>

#include <chrono>
#include <condition_variable>

#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdlib>
#include <algorithm>
#include <type_traits>
#include <cctype>
#include <cstring>
#include <functional>
#include <dlfcn.h>
#include <link.h>
#include <atomic>
#include <sys/syscall.h>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "platform.hpp"
#include "vgpu/host_gpu_r28_load.hpp"   // (round 28 part R, patch 0074)
#include "vgpu/host_gpu_r28_prefill.hpp"   // (round 28 part AA, patch 0083)
#include "vgpu/host_gpu_r38_prefill.hpp"   // (round 38 part C, patch 0219)
#include "vgpu/host_gpu_r37_lane.hpp"   // (round 37 part J, patch 0204)
#include "vgpu/host_gpu_track.hpp"
#include "vgpu/host_gpu_r29_thin.hpp"   // (round 29 part C, patch 0093)
#include "vgpu/host_gpu_r30_load.hpp"   // (round 30 part E, patch 0104)
#include "vgpu/host_gpu_r30_firstfwd.hpp"   // (round 30 part H, patch 0107)
#include "vgpu/host_gpu_rt.hpp"
#include "vgpu/env_r37.hpp"   // (round 37 part M, patch 0207)
#include "vgpu/host_gpu_r28_multi2.hpp"   // (round 28 part Z, patch 0082)
#include "enum_value.hpp"
#include "func_attrs.hpp"
#include "device_limits.hpp"
#include "kept_args.hpp"
#include "vgpu/host_gpu_r28_lean.hpp"   // (round 28 part Y, patch 0081)
#include "vgpu/host_gpu_r38_smallbig.hpp"   // (round 38 part S, patch 0229)
#include "vgpu/host_gpu_r36_torchdec.hpp"   // (round 36 part M5, patch 0177: VGPU_HOST_GPU_LAUNCHREP)
#include "vgpu/host_gpu_r34_launchcost.hpp"   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST_PROF, VGPU_HOST_GPU_LAUNCHCOST)
#include "error_names.hpp"
#include "texture_formats.hpp"
#include "fatbin.hpp"
#include "ptx_link.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/exec/tc_fp8.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/exec/cluster.hpp"
#include "vgpu/exec/devrt.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/exec/tensormap.hpp"
// cudaDeviceProp is filled in by this shim and read by the application, so
// both sides must agree on its layout. The original failure was a stale
// /usr/include copy of the header winning over the toolkit's, which silently
// smashed the caller's stack -- so the guard checks that the header in use is
// the one that belongs to the CUDA runtime version it claims to be. Sizes are
// recorded per toolkit; an unrecognised version compiles (a newer toolkit is
// not automatically wrong) but says so, rather than refusing to build.
#if CUDART_VERSION >= 13000 && CUDART_VERSION < 14000
static_assert(sizeof(cudaDeviceProp) == 1008,
              "cudaDeviceProp is not the size CUDA 13 defines: the header in use is probably not "
              "the toolkit's");
#elif CUDART_VERSION >= 12000 && CUDART_VERSION < 13000
static_assert(sizeof(cudaDeviceProp) == 1032,
              "cudaDeviceProp is not the size CUDA 12 defines: the header in use is probably not "
              "the toolkit's");
#else
#warning "unrecognised CUDA runtime version: cudaDeviceProp layout is unchecked"
#endif
#include "vgpu/driver_version.hpp"
#include "vgpu/error.hpp"
#include "vgpu/faults.hpp"
#include "vgpu/cuda_attributes.hpp"
#include "vgpu/profiling.hpp"
#include "vgpu/telemetry.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vgpu/runtime/shim_memory.hpp"
#include "vgpu/topology.hpp"
#include "vgpu/host_gpu_r33_parseahead.hpp"   // (round 33 part B, patch 0122)
#include "vgpu/host_gpu_r36_newlen.hpp"   // (round 36 part R6, patch 0181)
#include "vgpu/host_gpu_r36_eventtime.hpp"   // (round 36 part U, patch 0157: VGPU_HOST_GPU_EVENTTIME)

static void late_start();   // VGPU_ASYNC_LAUNCH=late: held kernels start before a call that uses the device
namespace {

// The version this shim reports, taken from the toolkit it was built against
// rather than written down. The soname is already derived that way -- a build
// with a CUDA 12 nvcc produces libcudart.so.12 -- and a hardcoded number meant
// that build would call itself .so.12 and then report 13000, which is the kind
// of disagreement a caller has no way to make sense of.
constexpr int kRuntimeVersion = CUDART_VERSION;
// The driver is at least as new as the runtime it serves; reporting the same
// number is what a matched pair looks like.
// cudaDriverGetVersion reports the driver's version, not the runtime's: see
// vgpu::driver_version(). It used to return CUDART_VERSION, which is the
// toolkit this shim was built with and says nothing about the driver.

bool quiet() {
  const char* q = std::getenv("VGPU_QUIET");
  return q && q[0] == '1';
}
bool trace(const char* t) { return t && t[0] == '1'; }
bool trace() { return trace(std::getenv("VGPU_TRACE")); }

// `vgpu run --preload` (src/cli/run.cpp) names the driver's libraries and NVRTC in VGPU_PRELOAD_PRIVATE instead of LD_PRELOAD: they are
// loaded here, while the preloaded runtime starts, before the program's own code runs, and privately (RTLD_LOCAL). Loaded under their
// sonames, they are what every later request for one gets, as a preloaded library is; but their functions are not in the global scope,
// where a library's own exported variable of the same name (ThrustRTC's function pointers `cuInit`, `nvrtcVersion`, ... that it fills
// from dlsym) would bind to them, and the library would then write over their code (#597).
//
// The runtime still has to reach that driver: it initialises it (ensure_init), hands it each thread's primary context
// (bind_driver_context) and forwards calls to it. Those lookups used dlsym(RTLD_DEFAULT), which cannot see a privately
// loaded library, so under --preload the driver was never initialised, and a program that calls the driver without a cuInit
// of its own, counting on the runtime to have done it as on the card -- PyTorch 2.10's _cuda_init asks
// cuDevicePrimaryCtxGetState -- got CUDA_ERROR_NOT_INITIALIZED. The handle is kept here, and every lookup of a driver symbol
// goes through driver_dlsym, which asks it first. (A constant-initialised atomic: nothing has to construct it before the
// constructor below runs.)
std::atomic<void*> g_private_driver{nullptr};
__attribute__((constructor)) static void load_private_preloads() {
  const char* v = std::getenv("VGPU_PRELOAD_PRIVATE");
  if (!v || !*v) return;
  const std::string list = v;
  for (size_t at = 0; at < list.size();) {
    const size_t end = std::min(list.find(' ', at), list.size());
    const std::string path = list.substr(at, end - at);
    at = end + 1;
    if (path.empty()) continue;
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      if (!quiet()) std::fprintf(stderr, "[vgpu] --preload: cannot load %s: %s\n", path.c_str(), dlerror());
      continue;
    }
    // The simulator's driver, whatever the file is called: the library that defines its hand-over entry point.
    if (dlsym(h, "vgpu_driver_bind_primary_v1")) g_private_driver.store(h, std::memory_order_release);
  }
}
// A symbol of the driver shim: from the privately loaded driver when there is one, otherwise from the global scope (the
// program links libcuda, preloads it, or a library loaded it with RTLD_GLOBAL), or null when no driver is loaded.
void* driver_dlsym(const char* name) {
  if (void* h = g_private_driver.load(std::memory_order_acquire))
    if (void* p = dlsym(h, name)) return p;
  return dlsym(RTLD_DEFAULT, name);
}

// A fatbin registered by the host boilerplate. PTX is parsed into a runtime
// module lazily on first use for the active device.
// A fatbin nvcc's host code registered. Its PTX is taken out the first time
// something needs it, not at registration: a program like PyTorch registers
// hundreds of fatbins -- 1.3 GB of PTX in libtorch_cuda alone -- at load, and
// launches kernels from a few of them. The text is dropped again once the
// module is loaded; a second device reads it out of the fatbin once more.
struct RegisteredModule {
  const void* fatbin = nullptr;   // nvcc's wrapper, in the program's own image
  bool resolved = false;          // whether the fatbin has been looked at yet
  bool has_ptx = false;           // whether it holds code this device can use (SASS or PTX)
  std::string ptx;                // the PTX, while it is being loaded
  std::string cubin;              // the SASS this device runs, when the fatbin has it
  std::string unusable;           // when it has nothing this device runs: what it holds instead
  std::shared_ptr<const vgpu::hostgpu::CardSource> card;   // turbo mode: every image of the fatbin the host GPU could run (null otherwise)
  bool card_looked = false;
  uint64_t r36_digest = 0;                               // (round 36 part R6, patch 0181, VGPU_HOST_GPU_PARSEKEEP: the fatbin's, for the record)
  std::shared_ptr<vgpu::hostgpu::r36nl::Prep<vgpu::runtime::Device::PreparedModule>> r36_prep;   // being made ready on a worker, not yet taken
  std::shared_ptr<vgpu::runtime::Device::PreparedModule> r36_ready;                              // taken, to be loaded on the first device that asks
  std::unordered_map<int, uint64_t> module_per_device;  // device -> runtime module id
  std::unordered_map<int, uint32_t> prof_id;            // device -> the id a profiler knows it by
  // Round 30 part H (patch 0107, VGPU_HOST_GPU_FIRSTFWD): the module loaded one launched kernel at a time (vgpu/host_gpu_r30_firstfwd.hpp).
  int r30ff_state = 0;                                   // 0: not looked at; 1: split; 2: loaded whole
  vgpu::hostgpu::r30ff::Plan r30ff_plan;
  std::unordered_map<std::string, std::string> r30ff_cut;                  // kernel -> its cut (the simulator borrows the bytes)
  std::unordered_map<std::string, vgpu::cuda::CutCardCtx> r30ff_card;     // kernel -> what the card's images are read from
  std::unordered_map<int, std::unordered_map<std::string, uint64_t>> r30ff_mid;   // device -> kernel -> runtime module id
};

struct KernelInfo {
  RegisteredModule* mod = nullptr;
  // Modules registered earlier for the same host stub (a template kernel instantiated in several translation
  // units, each built for its own architectures, registers once per unit). mod is the newest; which one a
  // device uses is decided at the first lookup (find_kernel), when the module this device can run is known.
  std::vector<RegisteredModule*> alts;
  std::string entry_name;
  bool load_told = false;             // a profiler has been told what loading this kernel cost
  // What the program has set with cudaFuncSetAttribute, per device (func_attrs.hpp): a second device starts
  // from the defaults, as on the card.
  std::map<int, vgpu_funcattr::State> attrs{};
  // The function this kernel resolved to on each of the first few devices, and what it was resolved
  // against (resolved_function below). Finding it is a search of the module's entries by name.
  struct Resolved {
    uint64_t module_id = 0;     // 0: nothing cached
    uint64_t unload_epoch = 0;
    const vgpu::ptx::EntryFn* fn = nullptr;
  };
  Resolved resolved[4]{};
  vgpu::hostgpu::r34lc::ModuleNote r34lc_mid[4]{};   // (round 34 part T, patch 0140, VGPU_HOST_GPU_LAUNCHCOST: module_on_current's answer per device)
};

// A __device__ or __constant__ variable. The host handle nvcc passes to
// cudaMemcpyToSymbol is the address of a *host* shadow object, never a device
// pointer, so the only way to reach the device copy is to remember what that
// handle was registered as.
struct VarInfo {
  RegisteredModule* mod = nullptr;
  std::string device_name;
  size_t size = 0;
  bool is_constant = false;
};

// Whether the program allowed this kernel a non-portable cluster size on the current device
// (cudaFuncAttributeNonPortableClusterSizeAllowed).
bool nonportable_on_current(const KernelInfo& ki);

// A host buffer the runtime allocated or was handed, and the device that was
// current when that happened -- which is the device a cudaDeviceReset of that
// device releases it with. The core's type, because registrations are kept
// there, shared with the driver (Runtime::host_registrations).
using HostRange = vgpu::runtime::HostRange;

// What cudaMemAdvise was told about which bytes, so cudaMemRangeGetAttribute
// can answer. A value covers a range; a query over a range is answered only
// when every byte of it agrees, which is what CUDA reports.
//
// CUDA applies advice by page, so a hint about part of a page reaches the whole
// page. This records exactly the bytes it was given, which differs only for a
// range that is not page-aligned -- and differs by being more precise about
// what was asked for.
class RangeValues {
 public:
  void set(uint64_t begin, uint64_t end, int value) {
    clear(begin, end);
    if (begin < end) spans_[begin] = {end, value};
    merge();
  }
  void clear(uint64_t begin, uint64_t end) {
    if (begin >= end) return;
    // Split or trim every span that overlaps [begin, end).
    std::map<uint64_t, std::pair<uint64_t, int>> out;
    for (const auto& [b, ev] : spans_) {
      const auto [e, v] = ev;
      if (e <= begin || b >= end) { out[b] = {e, v}; continue; }
      if (b < begin) out[b] = {begin, v};
      if (e > end) out[end] = {e, v};
    }
    spans_.swap(out);
  }
  // The one value every byte of [begin, end) has, or false when the range is
  // not covered by a single value.
  bool uniform(uint64_t begin, uint64_t end, int* value) const {
    if (begin >= end) return false;
    uint64_t at = begin;
    int seen = 0;
    bool first = true;
    while (at < end) {
      auto it = spans_.upper_bound(at);
      if (it == spans_.begin()) return false;
      --it;
      const auto [span_end, v] = it->second;
      if (at < it->first || at >= span_end) return false;   // a gap
      if (first) { seen = v; first = false; }
      else if (v != seen) return false;
      at = span_end;
    }
    if (value) *value = seen;
    return true;
  }
  bool empty() const { return spans_.empty(); }

 private:
  // Joins neighbours that carry the same value, so a range advised in pieces
  // answers as one.
  void merge() {
    for (auto it = spans_.begin(); it != spans_.end();) {
      auto next = std::next(it);
      if (next != spans_.end() && it->second.first == next->first &&
          it->second.second == next->second.second) {
        it->second.first = next->second.first;
        spans_.erase(next);
      } else {
        ++it;
      }
    }
  }
  std::map<uint64_t, std::pair<uint64_t, int>> spans_;   // begin -> (end, value)
};

// The hints a managed allocation carries. Advice is a performance hint and
// changes nothing about what a program computes -- there is one physical copy
// of managed memory here -- but it is state a program sets and reads back.
struct ManagedAdvice {
  RangeValues read_mostly;        // 1 where set
  RangeValues preferred;          // the device id, or cudaCpuDeviceId
  RangeValues last_prefetch;      // the device id of the last prefetch
  std::map<int, RangeValues> accessed_by;   // by device id
};

// One stream-ordered memory pool.
//
// CUDA documents what is observable: what a pool has handed out
// (UsedMemCurrent), what it holds from the device (ReservedMemCurrent), the
// high-water marks of both, and a release threshold -- the bytes of freed-but-
// cached memory it keeps rather than giving back. The default threshold is 0,
// so by default a free goes straight back to the device and the pool caches
// nothing, exactly as the documentation says.
//
// Which cached block a request reuses is this engine's choice, not the API's:
// the first block at least as large as the request and no more than twice its
// size, so reuse never quietly wastes a multiple of what was asked for.
struct MemPool {
  int device = 0;
  bool is_default = false;
  bool destroyed = false;
  unsigned long long threshold = 0;   // cudaMemPoolAttrReleaseThreshold
  // The reuse policies. All three are on by default on a device, and here
  // every stream is already synchronous, so they change nothing that can be
  // observed; they are kept and reported because a program reads them back.
  int reuse_follow_event_deps = 1, reuse_allow_opportunistic = 1, reuse_allow_internal_deps = 1;
  uint64_t used = 0, used_high = 0, reserved = 0, reserved_high = 0;
  // The pool as a profiler is told of it (vgpu/profiling.hpp, measured on an
  // RTX 3060): the driver grows a pool in steps of 32 MiB and keeps what was
  // freed until the stream that freed it has been waited on, so this is a
  // second accounting beside the real one above, kept only for the records.
  uint64_t prof_size = 0;                            // the pool's size in those steps
  uint64_t prof_used = 0;                            // bytes handed out, as requested
  bool prof_created = false;                         // the creation has been told
  std::map<uint64_t, uint64_t> prof_request;         // pointer -> the size asked for
  std::map<uint64_t, uint64_t> live;                 // handed out: pointer -> size
  std::vector<std::pair<uint64_t, uint64_t>> cached; // freed and kept, oldest first
  uint64_t cached_bytes() const {
    uint64_t n = 0;
    for (const auto& [p, sz] : cached) n += sz;
    return n;
  }
};

struct State {
  // One lock for both CUDA libraries, since they share one machine
  // (shared_runtime.cpp).
  std::recursive_mutex& mu = vgpu::runtime::shared_api_mutex();
  vgpu::runtime::Runtime* rt = nullptr;   // the process's machine, not owned (shared_runtime.cpp)
  std::vector<std::unique_ptr<RegisteredModule>> modules;
  std::unordered_map<const void*, KernelInfo> kernels;  // host stub ptr -> kernel
  std::unordered_map<const void*, VarInfo> vars;        // host shadow ptr -> device symbol
  // __managed__ variables: the module they live in, their name there, and the
  // host pointer nvcc's host code reads them through. `storage` is the one
  // copy, made when the module first loads: host memory every device maps,
  // like cudaMallocManaged's.
  struct ManagedVar {
    RegisteredModule* mod = nullptr;
    void** host_ptr = nullptr;
    std::string name;
    size_t size = 0;
    void* storage = nullptr;
  };
  std::vector<ManagedVar> managed_vars;
  // cudaMallocHost / cudaHostAlloc results are kept with the driver's, in the
  // shared machine (pinned(), below). cudaFreeHost consults them before it
  // frees anything: it used to hand whatever it was given to free(), so a
  // malloc'd pointer, a device pointer or a second free took the process down
  // inside the allocator instead of returning cudaErrorInvalidValue.
  // Managed allocations, kept apart from the pinned ones because freeing one
  // has to unmap it from the device side as well.
  std::map<void*, HostRange> managed_allocs;
  // What cudaMemAdvise and cudaMemPrefetchAsync were told about them.
  std::map<void*, ManagedAdvice> managed_advice;
  // cudaDeviceSetLimit, per device, with the defaults CUDA documents or current
  // devices report. Two of them may not change once a kernel that uses them has
  // launched on the device, which is what the two flags record.
  struct DeviceLimits {
    size_t stack = 1024;
    size_t printf_fifo = vgpu::nv_limits::kUnset;   // the device's default until a program sets it (vgpu::nv_limits)
    size_t malloc_heap = 8u << 20;
    size_t sync_depth = 2;
    size_t pending_launches = 2048;
    size_t l2_fetch_granularity = 64;
    size_t persisting_l2 = vgpu::nv_limits::kUnset;
    bool heap_used = false;     // a kernel that calls malloc() or free() has launched
    bool printf_used = false;   // a kernel that calls printf() has launched
  };
  std::map<int, DeviceLimits> limits;
  // Which device system calls each kernel makes, found once from its code.
  struct KernelCalls {
    bool heap = false;
    bool printf = false;
    bool graph_launch = false;   // calls cudaGraphLaunch from the device
  };
  std::unordered_map<const vgpu::ptx::EntryFn*, KernelCalls> kernel_calls;
  // Enabled peer mappings as (accessing device, peer device). Direction
  // matters: enabling 0 -> 1 says nothing about 1 -> 0.
  std::set<std::pair<int, int>> peer_access;
  // Stream-ordered memory pools (cudaMallocAsync). A pool caches what is freed
  // to it and hands it out again, which is the whole reason the API exists: an
  // allocator that asks the driver once and reuses after that.
  //
  // Held in a deque so a pool's address is its handle and never moves. Each
  // device's default pool is made on first use; a program may also create its
  // own and make one of them the device's current pool.
  std::deque<MemPool> pools;
  // Per device, the streams that freed pool memory and have not been waited on
  // since (see MemPool::prof_size).
  std::map<int, std::set<uintptr_t>> pool_unsynced;
  std::map<int, MemPool*> default_pool;   // by device
  std::map<int, MemPool*> current_pool;
  // Set after `rt` is made, with release: sticky_error() reads the machine's fault without the lock once it is true.
  std::atomic<bool> initialized{false};
};

State& st() {
  static State s;
  return s;
}

// cudaHostRegister'd ranges. The memory is the caller's; only the record and
// the device mapping are ours. The record is the machine's, not this
// library's: cuMemHostRegister keeps the same one, since on the card memory
// either API registered is registered to both.
std::map<void*, HostRange>& registered(State& s) { return s.rt->host_registrations(); }
// cudaMallocHost and cudaHostAlloc results, and the driver's cuMemHostAlloc
// ones: one record, shared with the driver (Runtime::host_allocations).
std::map<void*, HostRange>& pinned(State& s) { return s.rt->host_allocations(); }

// The device cudaSetDevice selected, for the calling host thread only. CUDA
// documents the current device as per-thread state, with every new thread
// starting on device 0. This was a field of the process-wide State, so a worker
// thread that called cudaSetDevice(1) silently moved the main thread's next
// allocation and launch onto device 1 -- the usual one-thread-per-GPU pattern
// then raced on a single variable.
thread_local int t_current_device = 0;

bool nonportable_on_current(const KernelInfo& ki) {
  const auto it = ki.attrs.find(t_current_device);
  return it != ki.attrs.end() && it->second.non_portable != 0;
}

// The first mapped host range in `m` containing `p`, or m.end().
std::map<void*, HostRange>::iterator find_range(std::map<void*, HostRange>& m, const void* p) {
  auto it = m.upper_bound(const_cast<void*>(p));
  if (it == m.begin()) return m.end();
  --it;
  const bool inside = static_cast<const char*>(p) <
                      static_cast<const char*>(it->first) + std::max<size_t>(it->second.size, 1);
  return inside ? it : m.end();
}

// Whether [p, p + n) lies in a range registered with cudaHostRegisterReadOnly.
bool in_read_only_registration(State& s, const void* p, size_t n) {
  auto& m = registered(s);
  const char* const lo = static_cast<const char*>(p);
  // Registered ranges are disjoint, so the last one that starts below the end of [p, p + n) is
  // the only one that can reach into it.
  auto it = m.lower_bound(const_cast<char*>(lo + n));
  if (it == m.begin()) return false;
  --it;
  const char* const base = static_cast<const char*>(it->first);
  return base + std::max<size_t>(it->second.size, 1) > lo && (it->second.flags & cudaHostRegisterReadOnly) != 0;
}

// Pinned, managed and registered host memory are addressable by kernels on
// every device, at their host address -- that is what unified addressing
// promises, and what cudaPointerGetAttributes reports. Mapping only on the
// device that happened to be current made a managed buffer allocated with
// device 0 current an illegal address on device 1, and unmapping only on the
// current device left a freed buffer mapped on the others, where a kernel
// could still write into memory the allocator had taken back.
void map_host_everywhere(State& s, void* p, size_t n, bool read_only = false) {
  for (int d = 0; d < s.rt->device_count(); ++d)
    s.rt->device(d).memory().map_host(reinterpret_cast<uint64_t>(p), p, std::max<size_t>(n, 1),
                                      read_only);
}
void unmap_host_everywhere(State& s, void* p) {
  for (int d = 0; d < s.rt->device_count(); ++d)
    s.rt->device(d).memory().unmap_host(reinterpret_cast<uint64_t>(p));
}

// The driver shim keeps its own initialization flag, and a program that mixes
// the two APIs -- which is what every framework does -- reaches a driver entry
// point without ever calling cuInit itself. Real CUDA hides this because the
// runtime initializes the driver on first use; do the same. Resolved
// dynamically so libcudart keeps no link-time dependency on libcuda: if the
// driver shim is not loaded, there is nothing to initialize and nothing to do.
void init_driver_shim_if_loaded() {
  using CuInit = int (*)(unsigned int);
  if (auto fn = reinterpret_cast<CuInit>(driver_dlsym("cuInit"))) fn(0);
}

void ensure_init(State& s) {
  if (s.initialized) return;
  // One machine for both CUDA libraries (shared_runtime.cpp).
  s.rt = vgpu::runtime::shared_runtime();
  s.initialized.store(true, std::memory_order_release);
  init_driver_shim_if_loaded();
  // A program that only uses the runtime API never reaches cuInit, and a
  // profiler attached to it would otherwise never be invited in.
  vgpu::load_injection_library();
}

// Sticky last error, per the runtime API contract.
thread_local cudaError_t g_last_error = cudaSuccess;
// Set while cudaLaunchKernelEx is launching a kernel that asked for programmatic stream serialization,
// so that a capture records the launch with a programmatic edge.
thread_local bool t_launch_programmatic = false;

// The failure of a kernel launch, as opposed to any other call that was
// refused. On hardware a kernel runs after its launch has returned, so this is
// what cudaDeviceSynchronize exists to report -- and a launch that could not
// run at all (a sampling mode refused, a kernel with no PTX) must not look
// like work that finished. Here it is recorded when the launch returns, and
// kept until cudaGetLastError collects it, like the last error.
thread_local cudaError_t g_async_error = cudaSuccess;

// How many runtime entry points this thread is inside (guard_impl), so a launch can tell it is the outermost one: a launch
// made from inside another call holds the API lock for it, and must not hand its kernel to a thread that needs that lock.
thread_local int t_api_depth = 0;

// An asynchronous launch's failure that is not a sticky one (a kernel that ran past VGPU_MAX_STEPS, say): the launch had
// returned by then, so it is kept for the launching thread and reaches it at its next call, as a synchronous launch's would
// have reached it at the launch (g_last_error, g_async_error). Sticky faults need none of this: they are the context's.
std::mutex g_deferred_mu;
std::vector<std::pair<std::thread::id, cudaError_t>> g_deferred_errors;
std::atomic<size_t> g_deferred_count{0};
void take_deferred_launch_errors() {
  if (g_deferred_count.load(std::memory_order_relaxed) == 0) return;
  const std::thread::id me = std::this_thread::get_id();
  std::lock_guard<std::mutex> lock(g_deferred_mu);
  for (auto it = g_deferred_errors.begin(); it != g_deferred_errors.end();) {
    if (it->first == me) {
      g_async_error = it->second;
      g_last_error = it->second;
      it = g_deferred_errors.erase(it);
      g_deferred_count.fetch_sub(1, std::memory_order_relaxed);
    } else {
      ++it;
    }
  }
}

// A context a kernel has corrupted. CUDA documents an illegal address, an
// illegal instruction and a device-side assert as leaving the context unusable:
// every later call that needs the context fails the same way until the device
// is reset. This used to be forgotten on the next call -- cudaMalloc succeeded
// right after a kernel had written past its allocation -- so a program that did
// not check the launch carried on computing with whatever the dead kernel had
// left behind, which on hardware it could not have done. Per process, like the
// context it models, and kept in the machine both CUDA libraries share
// (Runtime::context_fault): a kernel the driver API launched kills the
// runtime's context too, as it does on the card, where the two are one.
//
// Asking initialises, as any call that needs the context does: the first
// runtime call a program makes may be the one that finds the driver API's
// kernel dead.
cudaError_t sticky_error() {
  State& s = st();
  // Once the machine exists its fault is an atomic: no lock to ask.
  if (s.initialized.load(std::memory_order_acquire)) return static_cast<cudaError_t>(s.rt->context_fault());
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
  } catch (const std::exception&) {
    return cudaSuccess;   // no machine, so no context to have died; the call itself will say why
  }
  return static_cast<cudaError_t>(s.rt->context_fault());
}
void set_sticky_error(State& s, cudaError_t code) { s.rt->set_context_fault(static_cast<int>(code)); }

// What a call that needs the context answers once a kernel has killed it: the
// fault, which becomes the thread's last error as any failed call's does. On an
// RTX 3060, after a failed device assert, stream and event calls, allocation,
// copies and launches all answer cudaErrorAssert; asking which device is
// current, or what a device is, still succeeds.
bool driver_binding_stale();
cudaError_t bind_driver_context();
cudaError_t dead_context() {
  // These are the calls that use the device without guard() (streams, events, synchronisation): like guard()'s calls
  // they make the primary context current on the driver's side when the thread has none (bind_driver_context).
  if (driver_binding_stale()) {
    State& s = st();
    if (s.initialized.load(std::memory_order_acquire) && !vgpu::profiling::silenced()) {
      late_start();   // before the lock, which the held kernel's worker needs
      std::lock_guard<std::recursive_mutex> lock(s.mu);
      // The driver calls the binding makes run with the lock held, so they must not wait for a held kernel; another
      // thread can queue one at any moment.
      ++t_api_depth;
      const cudaError_t bound = bind_driver_context();
      --t_api_depth;
      if (const cudaError_t b = bound; b != cudaSuccess) {
        g_last_error = b;
        return b;
      }
    }
  }
  const cudaError_t e = sticky_error();
  if (e != cudaSuccess) g_last_error = e;
  return e;
}

// Whether an error arose inside a running kernel rather than in the host call.
bool in_kernel(const char* api) {
  return std::strncmp(api, "cudaLaunch", 10) == 0 ||
         std::strncmp(api, "cudaGraphLaunch", 15) == 0;
}

// Only faults inside a kernel poison the context. The same codes from a host
// call -- a cudaMemcpy past the end of a buffer -- are argument errors, and a
// data race is this simulator's own finding, not a condition hardware has.
bool poisons_context(const char* api, vgpu::Err e) {
  using vgpu::Err;
  const bool kernel = in_kernel(api);
  switch (e) {
    case Err::InvalidPointer:
    case Err::UseAfterFree:
    case Err::OutOfBounds:
    case Err::MisalignedAccess:
    case Err::UninitializedRegister:
    case Err::Trap:
    case Err::IllegalInstruction:
    case Err::DeviceAssert:
    case Err::DeviceLost:
      return kernel;
    // Uncorrectable memory is fatal to the context whichever operation read
    // it, a kernel or a copy.
    case Err::EccUncorrectable:
      return true;
    default:
      return false;
  }
}

cudaError_t set_error(State& s, const vgpu::Error& e, const char* api) {
  using vgpu::Err;
  cudaError_t code;
  switch (e.code()) {
    case Err::OutOfMemory: code = cudaErrorMemoryAllocation; break;
    case Err::UnknownGpu: code = cudaErrorInvalidDevice; break;
    case Err::PtxParse: code = cudaErrorInvalidPtx; break;
    case Err::PtxVersion: code = cudaErrorUnsupportedPtxVersion; break;
    case Err::InvalidImage: code = cudaErrorInvalidKernelImage; break;
    case Err::UnsupportedPtx:
    case Err::Unsupported: code = cudaErrorNotSupported; break;
    case Err::NotFound: code = cudaErrorInvalidDeviceFunction; break;
    case Err::ExecLimit: code = cudaErrorLaunchTimeout; break;
    // A bad pointer is an illegal address only when a kernel dereferenced it.
    // Handed to a host call -- a stack address to cudaFree, a host buffer to a
    // copy whose kind says device, a peer copy with its devices swapped -- it
    // is an argument the call refuses, and the documented answer is
    // cudaErrorInvalidValue, which the driver shim already gave. Reporting 700
    // for those sent people hunting a kernel fault in programs whose kernels
    // were fine.
    case Err::InvalidPointer:
    case Err::UseAfterFree:
    case Err::OutOfBounds:
      code = in_kernel(api) ? cudaErrorIllegalAddress : cudaErrorInvalidValue;
      break;
    // A kernel's misaligned access has a code of its own on hardware (716).
    case Err::MisalignedAccess:
      code = in_kernel(api) ? cudaErrorMisalignedAddress : cudaErrorInvalidValue;
      break;
    case Err::UninitializedRegister: code = cudaErrorIllegalAddress; break;
    // "trap" is what an unreachable path compiles to, and "brkpt" with no
    // debugger attached ends a kernel the same way: an RTX 3060 reports both
    // as "unspecified launch failure" (719), not an illegal instruction.
    case Err::Trap: code = cudaErrorLaunchFailure; break;
    // A *.sync warp instruction run by a thread its member mask leaves out: an
    // RTX 3060 reports 715, as for an undefined opcode.
    case Err::IllegalInstruction: code = cudaErrorIllegalInstruction; break;
    case Err::DeviceAssert: code = cudaErrorAssert; break;
    case Err::EccUncorrectable: code = cudaErrorECCUncorrectable; break;
    // "unspecified launch failure": what programs report when their GPU falls
    // off the bus.
    case Err::DeviceLost: code = cudaErrorLaunchFailure; break;
    // A data race is this simulator's own finding rather than a CUDA condition.
    // "unspecified launch failure" is the closest real code, and it is at least
    // true that the launch did not produce a result anyone should use.
    case Err::DataRace: code = cudaErrorLaunchFailure; break;
    // A launch the device cannot run. An RTX 3060's CUDA 13.0 runtime answers cudaErrorInvalidValue for a block of too many threads
    // or a dimension past the limit (1025 x 1, 1 x 1025, z of 65, 2048 as 32x32x2), a zero dimension of the grid or the block, a
    // grid dimension past the limit (x of 2^31, y or z of 65536), dynamic shared memory past what the kernel may ask for (also
    // together with its static memory), and a block past __launch_bounds__ -- not cudaErrorInvalidConfiguration (9), which this
    // used to answer, and which the runtime keeps for a launch with no configuration. A block whose registers do not fit the
    // multiprocessor is cudaErrorLaunchOutOfResources (701), and any cluster launch on a part without clusters
    // cudaErrorInvalidClusterSize (912). The driver API's codes are the same (driver_api.cpp).
    case Err::LaunchConfig: code = cudaErrorInvalidValue; break;
    case Err::LaunchResources: code = cudaErrorLaunchOutOfResources; break;
    case Err::LaunchCluster: code = static_cast<cudaError_t>(912); break;   // cudaErrorInvalidClusterSize
    default: code = cudaErrorInvalidValue; break;
  }
  if (!quiet()) std::fprintf(stderr, "[vgpu] %s: %s\n", api, e.what());
  if (poisons_context(api, e.code())) {
    set_sticky_error(s, code);
    // A kernel's fault is not the launch's: on the card the launch returned
    // long before the kernel ran, and the fault surfaces at the next call that
    // touches the context -- a synchronize, a copy, the next launch. The
    // launch itself succeeds and leaves the last error alone; what reports it
    // is dead_context(), from every call after. (A copy that read
    // uncorrectable memory is the call that failed, and says so.)
    if (in_kernel(api)) return cudaSuccess;
  }
  g_last_error = code;
  return code;
}

vgpu::runtime::Device& current(State& s) { return s.rt->device(t_current_device); }

// The function of a registered kernel in module `mid` on `dev` (the device the module was loaded on, which is the
// calling thread's current one): what dev.get_function(mid, ki.entry_name) answers, remembered. get_function searches
// the module's entries by name, and a program with thousands of kernels loaded launches them over and over. What is
// remembered is good for as long as the module id is the same (ids are never reused: cudaDeviceReset gives the
// kernel a new module) and the device has unloaded no module since (Device::unload_epoch), and any other case asks
// the device again, which fails exactly as it did when the module is gone.
const vgpu::ptx::EntryFn* resolved_function(vgpu::runtime::Device& dev, KernelInfo& ki, uint64_t mid) {
  if (!dev.launch_cache()) return dev.get_function(mid, ki.entry_name);   // VGPU_LAUNCH_CACHE=0
  const unsigned slot = static_cast<unsigned>(t_current_device);
  const uint64_t epoch = dev.unload_epoch();
  if (slot < std::size(ki.resolved)) {
    const KernelInfo::Resolved& r = ki.resolved[slot];
    if (r.module_id == mid && r.unload_epoch == epoch) return r.fn;
  }
  const vgpu::ptx::EntryFn* fn = dev.get_function(mid, ki.entry_name);
  if (slot < std::size(ki.resolved)) ki.resolved[slot] = {mid, epoch, fn};
  return fn;
}

// The memory of whichever device owns this pointer. Device VA windows are
// disjoint, so the address alone identifies the owner; falling back to the
// current device keeps the error message about an unmapped address rather than
// about the wrong device.
vgpu::MemoryManager& owner_memory(State& s, const void* p) {
  const uint64_t addr = reinterpret_cast<uint64_t>(p);
  for (int d = 0; d < s.rt->device_count(); ++d)
    if (s.rt->device(d).memory().owns(addr)) return s.rt->device(d).memory();
  return current(s).memory();
}

// The PTX a registered fatbin holds for this machine's devices: the image the
// driver would JIT (pick_ptx), or, for a separately compiled (-rdc) build,
// its relocatable pieces put together. Empty where there is none.
std::string extract_registered_ptx_r33(State& s, const void* fatCubin);
std::string extract_registered_ptx(State& s, const void* fatCubin) {   // (round 33 part B, patch 0122: timed under VGPU_HOST_GPU_PARSEAHEAD_STATS)
  vgpu::hostgpu::r33pa::Timer t(vgpu::hostgpu::r33pa::kExtract);
  vgpu::hostgpu::r36nl::Span r36_s("extract");   // (round 36 part R6, patch 0181)
  std::string out = extract_registered_ptx_r33(s, fatCubin);
  t.bytes = out.size();
  return out;
}
std::string extract_registered_ptx_r33(State& s, const void* fatCubin) {
  std::string out;
  // fatCubin is a __fatBinC_Wrapper_t*; extract the best PTX image.
  // Drops the leading .version/.target/.address_size directives from a
  // linked-in piece, so the first piece's header describes the whole module.
  auto strip_ptx_header = [](const std::string& text) {
    size_t pos = 0;
    while (pos < text.size()) {
      const size_t eol = text.find('\n', pos);
      const size_t len = (eol == std::string::npos ? text.size() : eol) - pos;
      std::string line = text.substr(pos, len);
      size_t a = line.find_first_not_of(" \t");
      const bool blank = a == std::string::npos;
      const bool header = !blank && (line.compare(a, 8, ".version") == 0 ||
                                     line.compare(a, 7, ".target") == 0 ||
                                     line.compare(a, 13, ".address_size") == 0 ||
                                     line.compare(a, 2, "//") == 0);
      if (!blank && !header) break;
      if (eol == std::string::npos) return std::string{};
      pos = eol + 1;
    }
    return text.substr(pos);
  };
  // The PTX the driver would JIT for this device -- see pick_ptx for the
  // rule. (Every device of a simulated machine has one profile.)
  const vgpu::DeviceProfile& dev = s.rt->device(0).profile();
  const uint32_t cc = static_cast<uint32_t>(dev.cc_major * 10 + dev.cc_minor);
  // Only PTX this device can JIT: PTX is forward-compatible, so a fatbin whose PTX is for a newer architecture
  // has no code for this device, as on the real driver (cudaErrorNoKernelImageForDevice).
  auto pick_best = [cc](std::vector<vgpu::cuda::FatbinPtx>& v) -> std::string {
    if (v.empty()) return {};
    auto& best = v[vgpu::cuda::pick_ptx(v, cc)];
    if (!vgpu::cuda::ptx_runs_on(best, cc)) return {};
    return std::move(best.text);
  };
  // (round 28 part AE, VGPU_HOST_GPU_PARSE1: the images the card's fill decompressed when it came first, or these kept for the fill)
  std::vector<vgpu::cuda::FatbinPtx> ptxs;
  const bool p1 = vgpu::cuda::parse1_keeping();
  bool picked = false;   // (round 33 part B, patch 0122)
  if (!p1 || !vgpu::cuda::parse1_take_ptx_for_sim(fatCubin, cc, &ptxs)) {
    // (round 33 part B, patch 0122, VGPU_HOST_GPU_PARSEAHEAD in turbo mode: only the image pick_ptx picks is decompressed, the rest read to their
    // .target line; nothing is kept for the card's fill, which LOAD/LOADALL's workers have made ahead or which decompresses for itself)
    vgpu::cuda::FatbinPtx best;
    if (vgpu::hostgpu::r33pa::pick_on() && vgpu::hostgpu::turbo_selected() && vgpu::cuda::extract_ptx_picked(fatCubin, cc, &best)) {
      picked = true;
      ++vgpu::hostgpu::r33pa::stats().picked;
      if (vgpu::cuda::ptx_runs_on(best, cc)) out = std::move(best.text);
    } else {
      ptxs = vgpu::cuda::extract_ptx(fatCubin);
      if (p1 && !ptxs.empty()) vgpu::cuda::parse1_keep_ptx(fatCubin, ptxs);
    }
  }
  if (!picked) out = pick_best(ptxs);
  if (out.empty()) {
    // A separately compiled build (-rdc=true) leaves the primary fatbin
    // empty -- 16 bytes, just a header -- and puts the real device code in a
    // list of *relocatable* fatbins hanging off the wrapper's fourth field.
    // Device linking would normally consume them; with a PTX-only -code
    // there is nothing for nvlink to link, so the pieces arrive here still
    // separate and the runtime is expected to put them together.
    //
    // The wrapper is
    //   { int magic; int version; const void* data; void* filename_or_fatbins; }
    // and that last field is a filename in version 1 and a NULL-terminated
    // array of fatbin pointers in version 2 -- so the version has to be
    // checked before it is walked, or a char* gets dereferenced as an array.
    int version = 0;
    const void* const* relocatable = nullptr;
    const uint8_t* wp = static_cast<const uint8_t*>(fatCubin);
    if (wp) {
      std::memcpy(&version, wp + 4, 4);
      if (version >= 2) std::memcpy(&relocatable, wp + 16, 8);
    }
    std::string linked;
    size_t pieces = 0;
    // The bound only guards against a list that is not terminated. It was 64,
    // and a device-linked program has a piece per translation unit: AMReX's
    // have about 320, so every kernel past the 64th unit was "no kernel named"
    // (and cudaGetLastError's "invalid device function").
    for (size_t i = 0; relocatable && relocatable[i] && i < 4096; ++i) {
      try {
        auto part = vgpu::cuda::extract_ptx(relocatable[i]);
        std::string text = pick_best(part);
        if (text.empty()) continue;
        // Concatenated rather than merged: cross-piece references resolve
        // by name, exactly as they would after a link.
        //
        // Every piece carries its own .version/.target/.address_size header,
        // and only the first one's counts. The first relocatable fatbin is
        // the translation unit being registered; the rest are libraries
        // linked into it, compiled for whatever the toolkit's default
        // architecture happened to be. Letting the last header win made a
        // module built for sm_80 claim to target sm_121 and be refused on an
        // A100 -- with an error about the *device* being too old, which is
        // the opposite of what had happened.
        if (pieces > 0) {
          text = strip_ptx_header(text);
          vgpu::cuda::localize_ptx(text, pieces);
        }
        linked += text;
        linked += "\n";
        ++pieces;
      } catch (const std::exception&) {
        // A piece that will not parse is skipped rather than failing the
        // whole registration: the others may still hold the kernel.
      }
    }
    out = std::move(linked);
    if (trace() && pieces)
      std::fprintf(stderr, "[vgpu][trace] linked %zu relocatable PTX pieces (-rdc build)\n",
                   pieces);
    // Nothing is said here when there is no code for this device: a fatbin built for other architectures
    // (one translation unit of a library, say) is a normal thing to hold and never launch from, and
    // registered_ptx records what it holds for the launch that does need it to say.
  }
  return out;
}

// What a fatbin that has nothing for a device of compute capability `cc` does hold, for the error that says so:
// "SASS for sm_90, PTX for sm_90; this device is sm_80".
static std::string describe_fatbin_code(const void* fatbin, uint32_t cc) {
  std::string out;
  const auto add = [&](const char* what, std::vector<vgpu::cuda::FatbinPtx>& v) {
    std::vector<uint32_t> archs;
    for (const auto& e : v)
      if (std::find(archs.begin(), archs.end(), e.arch) == archs.end()) archs.push_back(e.arch);
    std::sort(archs.begin(), archs.end());
    for (uint32_t a : archs) out += (out.empty() ? "" : ", ") + std::string(what) + " sm_" + std::to_string(a);
  };
  try {
    auto elfs = vgpu::cuda::extract_elf(fatbin);
    add("SASS for", elfs);
    auto ptxs = vgpu::cuda::extract_ptx(fatbin);
    add("PTX for", ptxs);
  } catch (const std::exception&) {
  }
  return (out.empty() ? std::string("no device code") : out) + "; this device is sm_" + std::to_string(cc);
}

// Whether a registered fatbin has PTX to run, looking the first time asked.
// SASS for this device's architecture wins, as on the real driver
// (nvidia/docs/sass.md); PTX is the fallback.
bool registered_ptx(State& s, RegisteredModule& m) {
  if (!m.resolved) {
    uint32_t cc = ~0u;
    if (s.rt && s.rt->device_count() > 0) {
      const vgpu::DeviceProfile& p = s.rt->device(0).profile();
      cc = static_cast<uint32_t>(p.cc_major * 10 + p.cc_minor);
    }
    m.cubin = vgpu::cuda::pick_cubin(m.fatbin, cc);
    if (m.cubin.empty() && m.r36_prep) {   // (round 36 part R6, patch 0181)
      if (::getpid() == vgpu::hostgpu::r33pa::Pool::get().pid()) m.r36_ready = m.r36_prep->take();
      m.r36_prep.reset();
    }
    if (m.cubin.empty() && !m.r36_ready) m.ptx = extract_registered_ptx(s, m.fatbin);
    m.has_ptx = !m.cubin.empty() || !m.ptx.empty() || m.r36_ready;
    m.resolved = true;
    if (!m.has_ptx) m.unusable = describe_fatbin_code(m.fatbin, cc);
  }
  return m.has_ptx;
}

// Said when a launch names a stub nothing registered (pantheonsim #785). The registration is done by code nvcc put in
// the application, before this runtime is called, so the runtime can only say where the stub lives. A shared library
// built with -rdc=true device-links itself, and its link stub registers the library's kernels only once both of its
// objects (the library's and libcudadevrt's) have called it. libcudadevrt's call goes to a symbol named after
// libcudadevrt's module id, which every -rdc library and every executable that links one defines: the dynamic loader
// binds the library's call to the executable's copy, the library's stub is called once instead of twice, and its
// kernels are never registered. Linking the library with -Xlinker -Bsymbolic keeps the call inside it.
void unregistered_stub_hint(const void* func) {
  Dl_info info{};
  if (!func || !dladdr(func, &info) || !info.dli_fname) return;
  std::fprintf(stderr,
               "[vgpu] the stub lies in %s. If that is a shared library built with -rdc=true, its device-link "
               "registration never completed: its call for libcudadevrt was bound to another object's "
               "__cudaRegisterLinkedBinary_* symbol of the same name. Link the library with -Xlinker -Bsymbolic "
               "(pantheonsim #785)\n",
               info.dli_fname);
}

// The registered kernel for a host stub, with its module settled. When translation units built for different
// architectures each registered the stub (the same template kernel instantiated in a unit for sm_80 and another
// for sm_90 only), the module this device has code for is used: the newest registration that does, else the
// newest. On the real runtime a launch loads whichever of them has an image for the device. Decided once.
auto find_kernel(State& s, const void* stub) {
  auto it = s.kernels.find(stub);
  if (it == s.kernels.end() || it->second.alts.empty()) return it;
  KernelInfo& ki = it->second;
  if (!registered_ptx(s, *ki.mod)) {
    for (auto a = ki.alts.rbegin(); a != ki.alts.rend(); ++a) {
      if (registered_ptx(s, **a)) {
        if (trace())
          std::fprintf(stderr, "[vgpu][trace] stub %p: module %p has no code for this device, using %p\n",
                       stub, static_cast<void*>(ki.mod), static_cast<void*>(*a));
        ki.mod = *a;
        break;
      }
    }
  }
  ki.alts.clear();
  return it;
}

// A module's __managed__ variables, moved onto the one copy every device and
// the host share. The first load of the module makes that copy, from the
// variable's initial value in the module; each later one, on another device or
// after a reset, is pointed at it, so the host and every device see one
// variable. The host pointer nvcc's code reads it through is set here too.
void bind_managed_vars(State& s, RegisteredModule& m, int dev, uint64_t mid) {
  vgpu::runtime::Device& d = s.rt->device(dev);
  for (State::ManagedVar& v : s.managed_vars) {
    if (v.mod != &m) continue;
    uint64_t at = 0, size = 0;
    if (!d.global(mid, v.name, &at, &size)) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] __managed__ '%s' is registered but the module defines no such global\n",
                     v.name.c_str());
      continue;
    }
    // cudaDeviceReset releases it with the device's other managed memory;
    // the module loads again afresh, and so does the variable.
    if (v.storage && !s.managed_allocs.count(v.storage)) v.storage = nullptr;
    if (!v.storage) {
      const size_t n = std::max<size_t>(std::max<size_t>(v.size, size), 1);
      v.storage = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
      if (!v.storage) throw vgpu::Error::make(vgpu::Err::OutOfMemory, "__managed__ '", v.name, "'");
      d.memory().read(at, v.storage, size);   // the initial value
      map_host_everywhere(s, v.storage, n);
      s.managed_allocs[v.storage] = HostRange{n, dev};
    }
    d.rebind_global(mid, v.name, reinterpret_cast<uint64_t>(v.storage));
    if (v.host_ptr) *v.host_ptr = v.storage;
  }
}

// A module coming onto a device, as a profiler is told (measured on an RTX
// 3060): the runtime loads a program's code the first time any of it is
// needed, as one module with all its functions, and says so with the module's
// code. The code is given when it is a cubin this engine holds -- the SASS of
// the fatbin, the very image the card's driver would load -- and not at all
// when the module is PTX it compiles itself, because that is not an image
// there is to hand over. Each function of the module is listed beside it.
void announce_module_loaded(State& s, RegisteredModule& m, int dev, uint64_t mid) {
  const uint32_t id = vgpu::profiling::next_module_id(static_cast<uint32_t>(dev));
  m.prof_id[dev] = id;
  if (!vgpu::profiling::enabled() && !vgpu::profiling::hooked()) return;
  if (vgpu::profiling::silenced()) return;
  vgpu::profiling::ResourceInfo info;
  info.what = vgpu::profiling::Resource::ModuleLoaded;
  info.device = static_cast<uint32_t>(dev);
  info.module_id = id;
  info.cubin = m.cubin.empty() ? nullptr : m.cubin.data();
  info.cubin_size = m.cubin.size();
  vgpu::profiling::notify_resource(info);
  if (!vgpu::profiling::enabled()) return;
  // The functions of the module, in the order its source declares them: a
  // cubin lists its functions in the opposite order (measured), so that is
  // undone for one; PTX the engine reads is in declaration order already.
  std::vector<std::string> names = s.rt->device(dev).kernel_names(mid);
  if (!m.cubin.empty()) std::reverse(names.begin(), names.end());
  uint32_t index = 0;
  for (const std::string& name : names) {
    vgpu::profiling::Event e;
    e.kind = vgpu::profiling::EventKind::Function;
    e.start_ns = e.end_ns = vgpu::profiling::host_ns();
    e.device = static_cast<uint32_t>(dev);
    e.correlation = vgpu::profiling::work_correlation();
    e.module_id = id;
    e.function_index = index++;
    e.name = name;
    e.handle = vgpu::profiling::next_function_id();   // the function's id
    vgpu::profiling::record(std::move(e));
  }
}

// Round 30 part H (patch 0107, VGPU_HOST_GPU_FIRSTFWD, vgpu/host_gpu_r30_firstfwd.hpp): the module of `kernel` alone, a cut of the registered
// module's cubin, loaded (once per device and kernel) on device `dev`; 0 when the module is to be loaded whole.
uint64_t r30ff_module_on_current(State& s, RegisteredModule& m, int dev, const std::string& kernel) {
  namespace ff = vgpu::hostgpu::r30ff;
  if (m.r30ff_state == 2 || !ff::switch_on() || !vgpu::hostgpu::turbo_selected()) return 0;
  if (const auto d = m.r30ff_mid.find(dev); d != m.r30ff_mid.end())
    if (const auto it = d->second.find(kernel); it != d->second.end()) return it->second;
  ff::Stats& st = ff::stats();
  if (m.r30ff_state == 0) {
    if (!registered_ptx(s, m)) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    if (m.cubin.empty()) why = "PTX";
    else if (ff::cuts_refused().load(std::memory_order_relaxed)) why = "the driver refused a cut";   // (round 36, patch 0155)
    else if (vgpu::profiling::enabled() || vgpu::profiling::hooked()) why = "a profiler";
    else if (std::any_of(s.managed_vars.begin(), s.managed_vars.end(), [&](const State::ManagedVar& v) { return v.mod == &m; })) why = "a __managed__ variable";
    else {
      const auto& prof = s.rt->device(dev).profile();   // (patch 0182: whether an sm_100+ image is cut depends on the architecture and the driver)
      m.r30ff_plan = ff::plan(reinterpret_cast<const uint8_t*>(m.cubin.data()), m.cubin.size(), ff::merc_on(static_cast<int>(prof.cc_major * 10 + prof.cc_minor)));
      if (!m.r30ff_plan.ok) why = m.r30ff_plan.why;
    }
    ++st.planned;
    st.plan_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    if (!why.empty()) {
      m.r30ff_state = 2;
      m.r30ff_plan = ff::Plan();
      ++st.whole;
      if (!st.first_why[0])
        for (size_t i = 0; i < why.size() && i + 1 < sizeof st.first_why; ++i) st.first_why[i] = why[i] == ' ' ? '_' : why[i];
      return 0;
    }
    m.r30ff_state = 1;
    ++st.split;
    st.whole_bytes += m.cubin.size();
  }
  if (!m.r30ff_plan.kernel_ix.count(kernel)) return 0;
  if (ff::cuts_refused().load(std::memory_order_relaxed)) return 0;   // (round 36, patch 0155: this module's other kernels come from the whole one)
  auto ci = m.r30ff_cut.find(kernel);
  if (ci == m.r30ff_cut.end()) {
    const auto t0 = std::chrono::steady_clock::now();
    ci = m.r30ff_cut.emplace(kernel, ff::cut(reinterpret_cast<const uint8_t*>(m.cubin.data()), m.cubin.size(), m.r30ff_plan, kernel)).first;
    st.cut_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    ++st.cuts;
    st.cut_bytes += ci->second.size();
  }
  if (ci->second.empty()) return 0;
  vgpu::runtime::Device& d = s.rt->device(dev);
  vgpu::sass::borrow_next_image(true);   // (the cut lives as long as the process, as m.cubin does)
  const uint64_t mid = d.load_cubin(reinterpret_cast<const uint8_t*>(ci->second.data()), ci->second.size());
  vgpu::sass::borrow_next_image(false);
  vgpu::cuda::CutCardCtx& cc = m.r30ff_card[kernel];
  cc.fatbin = m.fatbin;
  cc.image = &ci->second;
  cc.sim_cc = static_cast<uint32_t>(d.profile().cc_major * 10 + d.profile().cc_minor);
  if (auto card = vgpu::cuda::card_source_for_cut(&cc)) d.set_card_source(mid, card);
  m.r30ff_mid[dev][kernel] = mid;
  return mid;
}

// Round 36 part R6 (patch 0181, docs/newlen-r36.md, VGPU_HOST_GPU_PARSEKEEP): a fatbin the program used kernels of the last time: its PTX is decompressed and
// its module made ready on a worker, which then parses those kernels. Only for the image extract_ptx_picked reads; anything else is loaded as before.
void r36nl_registered(State& s, RegisteredModule& m) {
  namespace nl = vgpu::hostgpu::r36nl;
  if (!nl::keep_on() || !vgpu::hostgpu::r33pa::pick_on() || !vgpu::hostgpu::turbo_selected() || !s.rt || s.rt->device_count() < 1) return;
  if (!vgpu::hostgpu::r28load::fatbin_digest(m.fatbin, &m.r36_digest)) return;
  if (!nl::keep().on() || nl::keep().names(m.r36_digest).empty()) return;
  auto prep = std::make_shared<nl::Prep<vgpu::runtime::Device::PreparedModule>>();
  const vgpu::runtime::Device* dev = &s.rt->device(0);
  const uint32_t cc = static_cast<uint32_t>(dev->profile().cc_major * 10 + dev->profile().cc_minor);
  const void* const fatbin = m.fatbin;
  const uint64_t digest = m.r36_digest;
  const bool queued = vgpu::hostgpu::r33pa::Pool::get().submit(0, [prep, dev, cc, fatbin, digest] {
    if (!prep->begin()) return;
    std::shared_ptr<vgpu::runtime::Device::PreparedModule> out;
    try {
      vgpu::cuda::FatbinPtx best;
      if (vgpu::cuda::extract_ptx_picked(fatbin, cc, &best) && vgpu::cuda::ptx_runs_on(best, cc) && !best.text.empty()) out = dev->prepare_module(best.text, digest);
    } catch (...) {   // (the launching thread loads it and meets the error itself)
    }
    ++(out ? nl::ahead_stats().prepared : nl::ahead_stats().prepared_failed);
    prep->done(std::move(out));
  });
  if (queued) m.r36_prep = std::move(prep);
}

// Loads (once) the runtime module for a registered fatbin on the current device. `kernel`: the kernel the caller wants of it (round 30 part H,
// patch 0107: with VGPU_HOST_GPU_FIRSTFWD that kernel's cut of the module may be loaded instead of the whole module).
uint64_t module_on_current(State& s, RegisteredModule& m, const std::string* kernel = nullptr) {
  int dev = t_current_device;
  if (kernel)
    if (const uint64_t cut = r30ff_module_on_current(s, m, dev, *kernel)) return cut;
  auto it = m.module_per_device.find(dev);
  if (it != m.module_per_device.end()) return it->second;
  if (!registered_ptx(s, m)) throw vgpu::Error::make(vgpu::Err::UnsupportedPtx, "no SASS or PTX in this fatbin");
  if (!m.card_looked) {
    m.card_looked = true;
    m.card = vgpu::cuda::card_source_from_registered_fatbin(m.fatbin);   // (round 18: read when the card first needs it)
  }
  if (!m.cubin.empty()) {
    vgpu::sass::borrow_next_image(true);   // (round 18: m.cubin lives as long as the process; unregistering a fatbin keeps it)
    const uint64_t mid = s.rt->device(dev).load_cubin(reinterpret_cast<const uint8_t*>(m.cubin.data()), m.cubin.size());
    vgpu::sass::borrow_next_image(false);
    if (m.card) s.rt->device(dev).set_card_source(mid, m.card);
    m.module_per_device[dev] = mid;
    bind_managed_vars(s, m, dev, mid);
    announce_module_loaded(s, m, dev, mid);
    return mid;
  }
  uint64_t mid = 0;
  if (m.r36_ready) {   // (round 36 part R6, patch 0181)
    mid = s.rt->device(dev).load_prepared(std::move(m.r36_ready));
    m.r36_ready.reset();
  } else {
  if (m.ptx.empty()) m.ptx = extract_registered_ptx(s, m.fatbin);
  mid = s.rt->device(dev).load_module(m.ptx);
  s.rt->device(dev).note_module_digest(mid, m.r36_digest);
  }
  if (m.card) s.rt->device(dev).set_card_source(mid, m.card);
  m.module_per_device[dev] = mid;
  std::string().swap(m.ptx);
  bind_managed_vars(s, m, dev, mid);
  announce_module_loaded(s, m, dev, mid);
  return mid;
}

// Each launch of a kernel of a module tells a profiler the module is being
// profiled -- NVIDIA's does, whether or not anything is profiling the module
// (measured) -- after the load that the launch may have caused. Launches by a
// graph do not.
void announce_module_profiled(RegisteredModule& m, int dev) {
  if (!vgpu::profiling::enabled() && !vgpu::profiling::hooked()) return;
  if (vgpu::profiling::silenced()) return;
  const auto it = m.prof_id.find(dev);
  if (it == m.prof_id.end()) return;
  vgpu::profiling::ResourceInfo info;
  info.what = vgpu::profiling::Resource::ModuleProfiled;
  info.device = static_cast<uint32_t>(dev);
  info.module_id = it->second;
  info.cubin = m.cubin.empty() ? nullptr : m.cubin.data();
  info.cubin_size = m.cubin.size();
  vgpu::profiling::notify_resource(info);
}

// The driver's context for this thread: the runtime's current device's
// primary context, as the real runtime leaves it, so a program's own driver
// calls work alongside runtime ones (vgpu_driver_bind_primary_v1 in
// driver_api.cpp). Once per thread, and again when it changes device; nothing
// to do when the driver shim is not loaded.
//
// The driver shim can be loaded after the runtime started: cudaGetDriverEntryPoint loads it for a program that does not
// link libcuda (driver_entry_point, below; #604). The lookup is made again after that (g_driver_loads), and a thread
// the runtime used while there was no driver to tell keeps its device in t_unbound_device, which the driver shim asks
// for when the thread first calls it (adopt_runtime_context in driver_api.cpp), so its driver calls find the primary
// context as they do on the card.
std::atomic<unsigned> g_driver_loads{0};
thread_local int t_unbound_device = -1;
thread_local int t_bound_device = -1;       // the device bind_driver_context last bound on this thread
thread_local unsigned t_bound_loads = 0;    // and g_driver_loads then
using DriverHasContext = int (*)();
std::atomic<DriverHasContext> g_driver_has_context{nullptr};   // vgpu_driver_thread_has_context_v1, once looked up
// Whether bind_driver_context has something to do on this thread, without the lock: a device it has not bound, a
// driver loaded (or a primary context reset) since, or a thread the program has left with no context
// (cuCtxSetCurrent(NULL), or destroying its own): an RTX 3060's next runtime call that uses the device makes the
// primary context current again then. A context of the program's own that is current stays current.
bool driver_binding_stale() {
  if (t_bound_device != t_current_device || t_bound_loads != g_driver_loads.load(std::memory_order_acquire)) return true;
  const DriverHasContext has = g_driver_has_context.load(std::memory_order_acquire);
  return has && !has();
}
// cudaErrorDeviceUninitialized when the thread's current context is one the program destroyed: an RTX 3060 (CUDA 13.0)
// keeps it current and fails the runtime's calls that use the device (cudaFree(0), cudaMalloc, cudaStreamCreate, ...).
cudaError_t bind_driver_context() {
  const unsigned loads = g_driver_loads.load(std::memory_order_acquire);
  using Bind = int (*)(int);
  static Bind fn = nullptr;   // (callers hold the API lock)
  static unsigned fn_loads = ~0u;
  if (fn_loads != loads) {
    fn = reinterpret_cast<Bind>(driver_dlsym("vgpu_driver_bind_primary_v1"));
    g_driver_has_context.store(reinterpret_cast<DriverHasContext>(driver_dlsym("vgpu_driver_thread_has_context_v1")),
                               std::memory_order_release);
    fn_loads = loads;
  }
  if (!driver_binding_stale()) return cudaSuccess;
  constexpr int kContextIsDestroyed = 709;   // CUDA_ERROR_CONTEXT_IS_DESTROYED
  if (fn && fn(t_current_device) == kContextIsDestroyed) return cudaErrorDeviceUninitialized;
  t_unbound_device = fn ? -1 : t_current_device;
  t_bound_device = t_current_device;
  t_bound_loads = loads;
  return cudaSuccess;
}

// The body of every API call: the lock, initialisation, the dead-context
// check, and errors thrown inside turned into codes. `needs_context` is false
// for the calls an RTX 3060 still answers after a kernel has killed the
// context -- which device is current, how many there are, what one is.
static void announce_context(bool silenced);
template <class F>
cudaError_t guard_impl(const char* api, bool needs_context, F&& body) {
  State& s = st();
  if (needs_context) late_start();   // before the lock, which the held kernel's worker needs
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  struct Depth {
    Depth() { ++t_api_depth; }
    ~Depth() { --t_api_depth; }
  } depth;
  take_deferred_launch_errors();   // an asynchronous launch of this thread that has failed since (one relaxed load otherwise)
  // A profiler's API trace, and the correlation the work this call issues
  // carries (vgpu/profiling.hpp).
  vgpu::profiling::ApiCall call(api);
  const cudaError_t rc = [&]() -> cudaError_t {
    try {
      ensure_init(s);
      // CUDA_VISIBLE_DEVICES showed this program no device, or a bad list:
      // every call answers it (runtime/visible_devices.hpp).
      if (const int shown = s.rt->visibility_error()) {
        g_last_error = static_cast<cudaError_t>(shown);
        return static_cast<cudaError_t>(shown);
      }
      // A profiler's own question (vgpu::profiling::Silence) is not the
      // program using the runtime: it binds no context and creates none.
      const bool silent = call.silenced();
      // Only a call that uses the device binds its context: an RTX 3060's cudaGetDeviceCount, cudaGetDevice and the
      // other queries (guard_query) do not make the primary context current or active (cudaSetDevice binds itself).
      if (!silent && needs_context)
        if (const cudaError_t b = bind_driver_context(); b != cudaSuccess) {
          g_last_error = b;
          return b;
        }
      // cudaSetDevice makes the context of the device it selects, which is not
      // the one that was current when it was called (see its body).
      if (std::strcmp(api, "cudaSetDevice") != 0) announce_context(silent);
      if (needs_context) {
        if (const cudaError_t sticky = static_cast<cudaError_t>(s.rt->context_fault())) {
          g_last_error = sticky;
          return sticky;
        }
      }
      const cudaError_t r = body(s);
      if (r != cudaSuccess && r != cudaErrorNotReady) g_last_error = r;   // a query's not-ready is not an error
      return r;
    } catch (const vgpu::Error& e) {
      return set_error(s, e, api);
    } catch (const std::exception& e) {
      if (!quiet()) std::fprintf(stderr, "[vgpu] %s: %s\n", api, e.what());
      g_last_error = cudaErrorUnknown;
      return cudaErrorUnknown;
    }
  }();
  call.set_result(rc);
  return rc;
}
template <class F>
cudaError_t guard(const char* api, F&& body) {
  return guard_impl(api, true, std::forward<F>(body));
}
template <class F>
cudaError_t guard_query(const char* api, F&& body) {
  return guard_impl(api, false, std::forward<F>(body));
}

// The stream a stream-ordered copy or fill was issued on, for the profiler's
// record of it. Work is synchronous here, so the stream orders nothing; it is
// still the stream the program named, and a timeline is drawn per stream.
struct StreamContext {
  bool async = false;
  cudaStream_t stream = nullptr;
};
thread_local StreamContext t_stream_ctx;
struct StreamContextScope {
  explicit StreamContextScope(cudaStream_t s) { t_stream_ctx = {true, s}; }
  ~StreamContextScope() { t_stream_ctx = {}; }
};

// Set while work that already has its place in a stream's order runs: a copy or fill the stream's lane worker runs
// (see "Stream lanes"), or the plain calls a stream-ordered entry point makes after it has waited for its own stream.
// The copies and fills underneath then do not wait again (async_order), on the lane they are running on, or on the
// legacy default stream's order that the plain calls would otherwise follow.
thread_local int t_ordered = 0;
struct OrderedScope {
  OrderedScope() { ++t_ordered; }
  ~OrderedScope() { --t_ordered; }
};

// A wait that returned (vgpu/profiling.hpp), on the device this thread has
// current.
struct SyncScope : vgpu::profiling::SyncScope {
  SyncScope(vgpu::profiling::SyncKind k, const void* stream_handle, const void* event_handle = nullptr)
      : vgpu::profiling::SyncScope(k, reinterpret_cast<uint64_t>(stream_handle),
                                   reinterpret_cast<uint64_t>(event_handle),
                                   static_cast<uint32_t>(t_current_device)) {}
};

// The first call that reaches a device creates its context, which a
// subscriber is told of -- and the first of all finishes driver initialisation.
// Which devices' primary contexts a profiler has been told of, and how many
// times each has been made (a cudaDeviceReset ends one and the next call makes
// another, which is a context of its own).
static std::atomic<uint32_t> g_announced_contexts{0};
static std::atomic<uint32_t> g_context_generation[32];

static void announce_context(bool silenced) {
  // A profiler asking what a device is has not made a context.
  if (silenced) return;
  vgpu::profiling::note_context_made();
  if (!vgpu::profiling::enabled() && !vgpu::profiling::hooked()) return;
  const uint32_t bit = 1u << (static_cast<unsigned>(t_current_device) & 31u);
  const uint32_t before = g_announced_contexts.fetch_or(bit);
  if (before & bit) return;
  vgpu::profiling::notify_resource(vgpu::profiling::Resource::ContextCreated, 0,
                                   static_cast<uint32_t>(t_current_device));
  if (vgpu::profiling::enabled()) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::Context;
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.start_ns = ev.end_ns = vgpu::profiling::now_ns();
    ev.correlation = vgpu::profiling::work_correlation();
    ev.sync_id = g_context_generation[static_cast<unsigned>(t_current_device) & 31u].load();
    vgpu::profiling::record(std::move(ev));
  }
}

// The name a subscriber is told a launch is of: the kernel's entry name, which
// is what NVIDIA's reports too (mangled).
static const char* launch_symbol(const void* func) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  const auto it = find_kernel(s, func);
  return it == s.kernels.end() ? nullptr : it->second.entry_name.c_str();
}

// The entry points a profiler can subscribe to by name, each with its
// arguments: one traced call from the program's side, whatever the body goes
// through underneath (cudaMemcpyAsync is a call of its own, not a cudaMemcpy).
// The argument pointers are for the callback API's parameter structures and
// are only taken when somebody listens.
// Driver initialisation finishes before the first runtime call a profiler is
// told of, as it does on NVIDIA's.
static void announce_driver_init() { vgpu::profiling::notify_init_finished(); }

// Notes the arguments of the call about to be made, as pointers to the
// parameters in declaration order (vgpu/profiling.hpp).
// Notes the arguments of the call about to be made for the profiler. The caller keeps `kept` (the bytes of the
// arguments, see kept_args.hpp) in its own frame for the whole call: the profiler reads them at the call's exit.
template <class... A>
void note_kept(const vgpu_traced::KeptArgs<A...>& kept) {
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked()) {
    announce_driver_init();
    vgpu::profiling::note_args(kept.argv(), kept.count(), kept.sizes());
  }
}

// What a profiler calls an entry point that CUDA 12 spells with a _v2: CUDA 13's
// headers (and callback ids) give the edge-data, location-taking and
// event-kind forms the plain spelling, and 12.x's keep both, so a shim built
// against 12.x reports (as NVIDIA's 12.8 does, measured) cudaGetDeviceProperties_v2
// and cudaEventElapsedTime_v2 under their own names.
#if CUDART_VERSION >= 13000
#define VGPU_CB_V2(plain) plain
#else
#define VGPU_CB_V2(plain) plain "_v2"
#endif

thread_local int t_traced_depth = 0;   // traced calls in progress on this thread
static bool reads_last_error(const char* api) {
  return std::strcmp(api, "cudaGetLastError") == 0 || std::strcmp(api, "cudaPeekAtLastError") == 0;
}

template <class Body, class... A>
cudaError_t traced_call(const char* api, Body body, A... a) {
  // The arguments are kept in this frame for the whole call (the profiler reads them again at its exit), and
  // only when somebody is listening at the call: a program nobody profiles does not copy them.
  vgpu_traced::LazyKept<A...> kept;
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked()) {
    kept.make(a...);
    note_kept(*kept);
  }
  vgpu::hostgpu::r36nl::Span r36_s(api);   // (round 36 part R6, patch 0181)
  vgpu::profiling::ApiCall call(api);
  // A block, not a lambda: a lambda capturing `a` by reference reloads each argument through the reference, and
  // UBSan's enum check then refuses the out-of-range enum values the bodies are there to refuse.
  cudaError_t rc;
  {
    struct Depth {
      Depth() { ++t_traced_depth; }
      ~Depth() { --t_traced_depth; }
    } depth;
    rc = body(a...);
  }
  // Every call that fails makes its error the thread's last error, as on an RTX 3060: cudaEventElapsedTime on an
  // event never recorded, cudaStreamEndCapture on a stream not capturing, cudaMemcpy2D with a pitch too small, and
  // the rest that do not go through guard(). A query's not-ready is not an error. Only the program's own call counts:
  // a call the simulator makes inside another (depth > 0) is not one the program made. cudaGetLastError and
  // cudaPeekAtLastError return the last error, which is not a failure of their own.
  if (rc != cudaSuccess && rc != cudaErrorNotReady && t_traced_depth == 0 && !reads_last_error(api)) g_last_error = rc;
  call.set_result(rc);
  return rc;
}

bool is_device_ptr(const void* p) {
  return vgpu::is_device_va(reinterpret_cast<uint64_t>(p));
}

// Memory a copy may call device memory: a device allocation, or host memory
// CUDA allocated itself -- managed (cudaMallocManaged) and pinned
// (cudaMallocHost, cudaHostAlloc). An RTX 3060 accepts those as the device side
// of cudaMemcpy in every direction, and refuses pageable memory there, and
// memory pinned after the fact with cudaHostRegister. NanoVDB copies from a
// managed buffer with cudaMemcpyDeviceToHost.
bool copyable_as_device(State& s, const void* p) {
  return is_device_ptr(p) || find_range(s.managed_allocs, p) != s.managed_allocs.end() ||
         find_range(pinned(s), p) != pinned(s).end();
}

// Whether [p, p + n) lies in one device allocation or in one page-locked host range (cudaMallocHost, cudaHostAlloc,
// and with `registered` cudaHostRegister): memory a copy or fill can be left to its stream for (async_defer). Pageable
// and managed memory cannot; nor can anything the call would refuse.
bool stream_ordered_span(State& s, const void* p, size_t n, bool registered_too) {
  if (!p) return false;
  if (is_device_ptr(p)) {
    uint64_t base = 0, size = 0;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    if (!owner_memory(s, p).find_allocation(a, &base, &size)) return false;
    return a >= base && a - base <= size && n <= size - (a - base);
  }
  for (auto* ranges : {&pinned(s), &registered(s)}) {
    if (ranges == &registered(s) && !registered_too) continue;
    const auto it = find_range(*ranges, p);
    if (it == ranges->end()) continue;
    const size_t off = static_cast<size_t>(static_cast<const char*>(p) - static_cast<const char*>(it->first));
    return off <= it->second.size && n <= it->second.size - off;
  }
  return false;
}

// The same for a copy of `n` bytes from the span at `src` to the span at `dst` (the spans may be longer than `n`, for
// a 2D or 3D copy), with the kind checked as cudaMemcpy checks it: a copy it would refuse is not queued, so the refusal
// is still the call's.
bool stream_ordered_copy(State& s, void* dst, size_t dst_span, const void* src, size_t src_span, cudaMemcpyKind kind) {
  switch (kind) {
    case cudaMemcpyHostToDevice:
    case cudaMemcpyDeviceToHost:
    case cudaMemcpyDeviceToDevice:
    case cudaMemcpyHostToHost:
      if ((kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) && !copyable_as_device(s, dst)) return false;
      if ((kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) && !copyable_as_device(s, src)) return false;
      break;
    case cudaMemcpyDefault:
      break;
    default:
      return false;
  }
  if (in_read_only_registration(s, dst, dst_span)) return false;
  return stream_ordered_span(s, dst, dst_span, true) && stream_ordered_span(s, src, src_span, true);
}

// Pending chevron launch configuration, pushed by __cudaPushCallConfiguration
// and consumed by __cudaPopCallConfiguration inside the generated launch stub.
struct PendingConfig {
  dim3 grid, block;
  size_t shared = 0;
  void* stream = nullptr;
  bool valid = false;
};
thread_local PendingConfig g_pending_config;

}  // namespace

#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

/* ===================================================================== */
/* nvcc host boilerplate ABI (chevron launches lower onto these)         */
/* ===================================================================== */

VGPU_EXPORT void** __cudaRegisterFatBinary(void* fatCubin) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    // (before ensure_init: the simulated device, and with it the driver's start, may be created there; the program's identity for the history is the fatbins registered by then)
    vgpu::hostgpu::note_program_image(fatCubin);
    ensure_init(s);
    auto rm = std::make_unique<RegisteredModule>();
    rm->fatbin = fatCubin;
    RegisteredModule* raw = rm.get();
    s.modules.push_back(std::move(rm));
    if (vgpu::hostgpu::r28load_wants(fatCubin)) {   // (round 28 part R: the program gave the card this fatbin's PTX last time; its text is prepared ahead)
      raw->card_looked = true;
      vgpu::hostgpu::r28load_ahead(raw->card = vgpu::cuda::card_source_from_registered_fatbin(fatCubin));
    }
    r36nl_registered(s, *raw);   // (round 36 part R6, patch 0181)
    if (trace()) {
      // What the wrapper says it is (magic, version; version 2 carries the relocatable fatbins of a -rdc build), so a
      // trace shows which registration belongs to which binary.
      int magic = 0, version = 0;
      if (fatCubin) {
        std::memcpy(&magic, fatCubin, 4);
        std::memcpy(&version, static_cast<const uint8_t*>(fatCubin) + 4, 4);
      }
      std::fprintf(stderr, "[vgpu][trace] __cudaRegisterFatBinary -> %p (wrapper %p, magic 0x%x, version %d)\n",
                   (void*)raw, fatCubin, static_cast<unsigned>(magic), version);
    }
    return reinterpret_cast<void**>(raw);
  } catch (const std::exception& e) {
    if (!quiet()) std::fprintf(stderr, "[vgpu] __cudaRegisterFatBinary: %s\n", e.what());
    return nullptr;
  }
}

// The end of a binary's registration: what the trace says it registered, so a binary that registered no kernel (a
// -rdc build whose entity callback never ran) is visible as such.
VGPU_EXPORT void __cudaRegisterFatBinaryEnd(void** fatCubinHandle) {
  if (!trace()) return;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  size_t kernels = 0;
  for (const auto& kv : s.kernels)
    if (reinterpret_cast<void**>(kv.second.mod) == fatCubinHandle) ++kernels;
  std::fprintf(stderr, "[vgpu][trace] __cudaRegisterFatBinaryEnd: %p holds %zu registered kernel stubs\n",
               (void*)fatCubinHandle, kernels);
}
VGPU_EXPORT void __cudaUnregisterFatBinary(void**) { vgpu::hostgpu::r28load_drain(); }   // (round 28 part R: no worker is left reading the fatbin)
// nvcc's host code calls this before its first use of a __managed__ variable
// (through __nv_init_managed_rt): the module has to be loaded for the variable
// to have its one address, which the host pointer is then set to.
VGPU_EXPORT char __cudaInitModule(void** fatCubinHandle) {
  return guard("__cudaInitModule", [&](State& s) {
    auto* mod = reinterpret_cast<RegisteredModule*>(fatCubinHandle);
    const bool has_managed = std::any_of(s.managed_vars.begin(), s.managed_vars.end(),
                                         [&](const State::ManagedVar& v) { return v.mod == mod; });
    if (mod && has_managed && registered_ptx(s, *mod)) module_on_current(s, *mod);
    return cudaSuccess;
  }) == cudaSuccess;
}

// A __managed__ variable: hostVarPtrAddress is the address of the pointer
// nvcc's host code dereferences for it, which points at the variable's one
// copy once the module is loaded (bind_managed_vars).
VGPU_EXPORT void __cudaRegisterManagedVar(void** fatCubinHandle, void** hostVarPtrAddress, char* /*deviceAddress*/,
                                          const char* deviceName, int /*ext*/, size_t size, int /*constant*/,
                                          int /*global*/) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  s.managed_vars.push_back(State::ManagedVar{reinterpret_cast<RegisteredModule*>(fatCubinHandle), hostVarPtrAddress,
                                             deviceName ? deviceName : "", size, nullptr});
  if (trace())
    std::fprintf(stderr, "[vgpu][trace] __cudaRegisterManagedVar: %p -> '%s' (%zu bytes)\n",
                 (void*)hostVarPtrAddress, deviceName ? deviceName : "?", size);
}

static std::atomic<uint64_t> g_r36lp_regs{0};   // __cudaRegisterFunction calls (a stub registered again names another kernel)
VGPU_EXPORT void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun,
                                        const char* deviceName, int thread_limit, void* tid,
                                        void* bid, void* bDim, void* gDim, int* wSize) {
  (void)deviceFun;
  (void)thread_limit;
  (void)tid;
  (void)bid;
  (void)bDim;
  (void)gDim;
  (void)wSize;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  auto* mod = reinterpret_cast<RegisteredModule*>(fatCubinHandle);
  ++g_r36lp_regs;   // (patch 0184)
  KernelInfo& slot = s.kernels[reinterpret_cast<const void*>(hostFun)];
  if (slot.mod && slot.mod != mod) {
    // The same stub registered by a second translation unit: keep the first as a candidate (see KernelInfo::alts).
    slot.alts.push_back(slot.mod);
  }
  slot.mod = mod;
  slot.entry_name = deviceName;
  if (trace())
    std::fprintf(stderr, "[vgpu][trace] __cudaRegisterFunction: stub %p -> '%s'\n", (void*)hostFun,
                 deviceName);
}

VGPU_EXPORT void __cudaRegisterVar(void** fatCubinHandle, char* hostVar, char* /*deviceAddress*/,
                                   const char* deviceName, int /*ext*/, size_t size,
                                   int constant, int /*global*/) {
  // Recorded now, because cudaMemcpyToSymbol has nothing else to go on: the
  // handle it receives is the address of a host shadow object, and only this
  // registration ties it to a name in the module.
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  auto* mod = reinterpret_cast<RegisteredModule*>(fatCubinHandle);
  s.vars[reinterpret_cast<const void*>(hostVar)] =
      VarInfo{mod, deviceName ? deviceName : "", size, constant != 0};
  if (trace())
    std::fprintf(stderr, "[vgpu][trace] __cudaRegisterVar: %p -> '%s' (%zu bytes%s)\n",
                 (void*)hostVar, deviceName ? deviceName : "?", size,
                 constant ? ", constant" : "");
}

namespace {
// Device address and size of a registered symbol, or an error.
cudaError_t symbol_address(State& s, const void* symbol, uint64_t* addr, size_t* size) {
  auto it = s.vars.find(symbol);
  if (it == s.vars.end()) {
    if (!quiet())
      std::fprintf(stderr,
                   "[vgpu] symbol %p is not a registered __device__ or __constant__ variable\n",
                   symbol);
    return cudaErrorInvalidSymbol;
  }
  VarInfo& v = it->second;
  if (!v.mod || !registered_ptx(s, *v.mod)) return cudaErrorInvalidSymbol;
  if (v.mod->r30ff_state == 1) {   // (round 30 part H, patch 0107: a variable the program reaches is the whole module's; from now on its kernels run from it)
    v.mod->r30ff_state = 2;
    v.mod->r30ff_mid.clear();
    vgpu::hostgpu::r34lc::module_answers_changed();   // (round 34 part T, patch 0140: the kernels' kept modules are found again)
    ++vgpu::hostgpu::r30ff::stats().sym_whole;
  }
  const uint64_t mid = module_on_current(s, *v.mod);
  const vgpu::exec::SymbolTable* syms = current(s).symbols(mid);
  if (!syms) return cudaErrorInvalidSymbol;
  auto sym = syms->find(v.device_name);
  if (sym == syms->end()) {
    if (!quiet())
      std::fprintf(stderr, "[vgpu] '%s' is registered but the module defines no such global\n",
                   v.device_name.c_str());
    return cudaErrorInvalidSymbol;
  }
  *addr = sym->second;
  *size = v.size;
  return cudaSuccess;
}
}  // namespace

// The same lookup for the other shims (CUPTI's current context, nvshmemx_cumodule_init, ...: driver_symbol.hpp), which cannot see
// the private handle.
VGPU_EXPORT void* vgpu_driver_dlsym_v1(const char* name) { return driver_dlsym(name); }
// cuDevicePrimaryCtxReset took the primary context out of the active state (driver_api.cpp). On an RTX 3060 the runtime's
// next call that uses the device makes it active again (and cuProfilerStart, CUDA_ERROR_CONTEXT_IS_DESTROYED before that
// call, succeeds after it): every thread hands the driver its context once more, as after a load of the driver.
VGPU_EXPORT void vgpu_runtime_primary_reset_v1() { g_driver_loads.fetch_add(1, std::memory_order_release); }

// The side of a symbol copy that is not the symbol: cudaMemcpyDeviceToDevice
// says it is device memory and it must be; cudaMemcpyHostToDevice (or
// ToHost) says host, but a device allocation there is still copied as one,
// as with cudaMemcpy. GPUJPEG's inverse DCT fills its constant table from
// device memory this way.
namespace {
cudaError_t symbol_peer(State& s, cudaMemcpyKind kind, cudaMemcpyKind host_kind, const void* p,
                        bool* device) {
  if (kind != host_kind && kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault)
    return cudaErrorInvalidValue;
  *device = is_device_ptr(p);
  if (kind == cudaMemcpyDeviceToDevice && !copyable_as_device(s, p)) return cudaErrorInvalidValue;
  return cudaSuccess;
}
}  // namespace

// The legacy stream while a blocking stream is capturing. Measured on an RTX 3060 (CUDA 13.0), in every capture mode:
// whatever the program does on the legacy stream -- a launch, a copy or fill (cudaMemcpy and cudaMemset too), an event
// record, a query or synchronization, a host function, a stream-ordered allocation, a graph launch, the stream's
// attributes -- is cudaErrorStreamCaptureImplicit, is not done, and invalidates every capture a blocking stream takes
// part in (cudaStreamIsCapturing and cudaStreamGetCaptureInfo answer it too, without invalidating). The legacy stream
// would have to wait for those streams, which cannot be captured that way. Not counted: a copy or fill of nothing, and
// what a call refuses first (a null result pointer, an unknown copy kind). Only the program's own calls are checked:
// the outermost runtime call (t_traced_depth 1 in its body), made from outside the simulator's own libraries (the
// gated entry points note their caller, VGPU_NOTE_CALLER), whose internal copies are no part of the program's order.
// The per-thread default stream is the legacy one here as everywhere in the capture code (its _ptsz entry points are
// the plain ones under another name).
thread_local const void* t_api_caller = nullptr;   // who made the runtime call in progress, when an entry point noted it
struct ApiCaller {
  const void* prev;
  explicit ApiCaller(const void* ra) : prev(t_api_caller) {
    if (t_traced_depth == 0 && !prev) t_api_caller = ra;   // the outermost entry point's (__cudaLaunchKernel's, not
  }                                                         // the cudaLaunchKernel it calls)
  ~ApiCaller() { t_api_caller = prev; }
  ApiCaller(const ApiCaller&) = delete;
  ApiCaller& operator=(const ApiCaller&) = delete;
};
#define VGPU_NOTE_CALLER() const ApiCaller vgpu_api_caller_(__builtin_return_address(0))
cudaError_t legacy_capture_gate(cudaStream_t stream, bool invalidate = true);
// The copy kinds cudaMemcpy knows; another is refused (cudaErrorInvalidMemcpyDirection) before the legacy stream's gate.
inline bool copy_kind_known(const cudaMemcpyKind& kind) {
  const int k = enum_value(kind);
  return k >= cudaMemcpyHostToHost && k <= cudaMemcpyDefault;
}

static void async_order(cudaStream_t stream);   // see "Stream lanes", with the events
static cudaError_t cudaMemcpyToSymbol_body(const void* symbol, const void* src, size_t count,
                                           size_t offset, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind))
    if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);   // behind queued host functions, as cudaMemcpy
  return guard("cudaMemcpyToSymbol", [&](State& s) -> cudaError_t {
    uint64_t addr = 0;
    size_t size = 0;
    const cudaError_t e = symbol_address(s, symbol, &addr, &size);
    if (e != cudaSuccess) return e;
    if (offset + count > size) return cudaErrorInvalidValue;
    if (count == 0) return cudaSuccess;  // whatever the other pointer is, as on hardware
    bool device = false;
    if (const cudaError_t k = symbol_peer(s, kind, cudaMemcpyHostToDevice, src, &device);
        k != cudaSuccess)
      return k;
    if (!device) {
      current(s).memory().write(addr + offset, src, count);
      return cudaSuccess;
    }
    std::vector<uint8_t> tmp(count);
    owner_memory(s, src).read(reinterpret_cast<uint64_t>(src), tmp.data(), count);
    current(s).memory().write(addr + offset, tmp.data(), count);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count,
                                           size_t offset, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyToSymbol", cudaMemcpyToSymbol_body, symbol, src, count, offset, kind);
}

static cudaError_t cudaMemcpyFromSymbol_body(void* dst, const void* symbol, size_t count,
                                             size_t offset, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind))
    if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);   // behind queued host functions, as cudaMemcpy
  return guard("cudaMemcpyFromSymbol", [&](State& s) -> cudaError_t {
    uint64_t addr = 0;
    size_t size = 0;
    const cudaError_t e = symbol_address(s, symbol, &addr, &size);
    if (e != cudaSuccess) return e;
    if (offset + count > size) return cudaErrorInvalidValue;
    if (count == 0) return cudaSuccess;  // whatever the other pointer is, as on hardware
    bool device = false;
    if (const cudaError_t k = symbol_peer(s, kind, cudaMemcpyDeviceToHost, dst, &device);
        k != cudaSuccess)
      return k;
    if (!device) {
      current(s).memory().read(addr + offset, dst, count);
      return cudaSuccess;
    }
    std::vector<uint8_t> tmp(count);
    current(s).memory().read(addr + offset, tmp.data(), count);
    owner_memory(s, dst).write(reinterpret_cast<uint64_t>(dst), tmp.data(), count);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count,
                                             size_t offset, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyFromSymbol", cudaMemcpyFromSymbol_body, dst, symbol, count, offset, kind);
}

// The capture hooks, defined with the graph machinery; declared here because
// the first async copies that use them come before it.
bool capture_active(cudaStream_t stream);
bool vgpu_record_copy_if_capturing(const cudaMemcpy3DParms& p, cudaStream_t stream,
                                   cudaError_t* rc);
bool vgpu_record_fill_if_capturing(const cudaMemsetParams& p, cudaStream_t stream,
                                   cudaError_t* rc);
namespace {
cudaMemcpy3DParms linear_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
}  // namespace

// On a capturing stream a symbol copy is a copy node to or from the symbol's
// address, as CUDA records it. Run now instead, it would be missing from every
// replay of the graph -- which is what these did.
namespace {
cudaError_t symbol_span(const void* symbol, size_t count, size_t offset, char** at) {
  return guard("cudaMemcpyToSymbolAsync", [&](State& s) -> cudaError_t {
    uint64_t addr = 0;
    size_t size = 0;
    const cudaError_t e = symbol_address(s, symbol, &addr, &size);
    if (e != cudaSuccess) return e;
    if (offset > size || count > size - offset) return cudaErrorInvalidValue;
    *at = reinterpret_cast<char*>(addr) + offset;
    return cudaSuccess;
  });
}
}  // namespace

// The stream lanes (defined with the events): see "Stream lanes" and async_defer.
static bool async_would_wait(cudaStream_t stream);
static bool async_defer(cudaStream_t stream, const std::function<bool(State&)>& memory_ok,
                        std::function<cudaError_t()> run);

static cudaError_t cudaMemcpyToSymbolAsync_body(const void* symbol, const void* src, size_t count,
                                                size_t offset, cudaMemcpyKind kind,
                                                cudaStream_t stream) {
  if (count != 0 && copy_kind_known(kind))
    if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (capture_active(stream)) {
    char* at = nullptr;
    if (const cudaError_t e = symbol_span(symbol, count, offset, &at); e != cudaSuccess) return e;
    cudaError_t rc = cudaSuccess;
    if (count == 0) return cudaSuccess;
    vgpu_record_copy_if_capturing(linear_copy(at, src, count, kind), stream, &rc);
    return rc;
  }
  // Behind a host function that has not finished: queued after it (#634), once the symbol and the range are known
  // to be good, so those refusals stay the call's.
  if (count != 0 && (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDefault) &&
      async_would_wait(stream)) {
    char* at = nullptr;
    if (const cudaError_t e = symbol_span(symbol, count, offset, &at); e != cudaSuccess) return e;
    if (async_defer(
            stream,
            [&](State& s) {
              return stream_ordered_span(s, src, count, true) && (kind != cudaMemcpyDeviceToDevice || copyable_as_device(s, src));
            },
            [=] {
              StreamContextScope in_stream(stream);
              return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
            }))
      return cudaSuccess;
  }
  async_order(stream);   // the stream's own order, not the legacy default stream's that cudaMemcpyToSymbol follows
  OrderedScope ordered;
  return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count,
                                                size_t offset, cudaMemcpyKind kind,
                                                cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyToSymbolAsync", cudaMemcpyToSymbolAsync_body, symbol, src, count, offset, kind, stream);
}
static cudaError_t cudaMemcpyFromSymbolAsync_body(void* dst, const void* symbol, size_t count,
                                                  size_t offset, cudaMemcpyKind kind,
                                                  cudaStream_t stream) {
  if (count != 0 && copy_kind_known(kind))
    if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (capture_active(stream)) {
    char* at = nullptr;
    if (const cudaError_t e = symbol_span(symbol, count, offset, &at); e != cudaSuccess) return e;
    cudaError_t rc = cudaSuccess;
    if (count == 0) return cudaSuccess;
    vgpu_record_copy_if_capturing(linear_copy(dst, at, count, kind), stream, &rc);
    return rc;
  }
  // Behind a host function that has not finished: queued after it (#634), as cudaMemcpyToSymbolAsync.
  if (count != 0 && (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDefault) &&
      async_would_wait(stream)) {
    char* at = nullptr;
    if (const cudaError_t e = symbol_span(symbol, count, offset, &at); e != cudaSuccess) return e;
    if (async_defer(
            stream,
            [&](State& s) {
              return stream_ordered_span(s, dst, count, true) && !in_read_only_registration(s, dst, count) &&
                     (kind != cudaMemcpyDeviceToDevice || copyable_as_device(s, dst));
            },
            [=] {
              StreamContextScope in_stream(stream);
              return cudaMemcpyFromSymbol(dst, symbol, count, offset, kind);
            }))
      return cudaSuccess;
  }
  async_order(stream);   // the stream's own order, not the legacy default stream's that cudaMemcpyFromSymbol follows
  OrderedScope ordered;
  return cudaMemcpyFromSymbol(dst, symbol, count, offset, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count,
                                                  size_t offset, cudaMemcpyKind kind,
                                                  cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyFromSymbolAsync", cudaMemcpyFromSymbolAsync_body, dst, symbol, count, offset, kind, stream);
}

static cudaError_t cudaGetSymbolAddress_traced(void** devPtr, const void* symbol) {
  return guard("cudaGetSymbolAddress", [&](State& s) -> cudaError_t {
    uint64_t addr = 0;
    size_t size = 0;
    const cudaError_t e = symbol_address(s, symbol, &addr, &size);
    if (e != cudaSuccess) return e;
    if (devPtr) *devPtr = reinterpret_cast<void*>(addr);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol) {
  return traced_call("cudaGetSymbolAddress", cudaGetSymbolAddress_traced, devPtr, symbol);
}

static cudaError_t cudaGetSymbolSize_traced(size_t* out, const void* symbol) {
  return guard("cudaGetSymbolSize", [&](State& s) -> cudaError_t {
    uint64_t addr = 0;
    size_t size = 0;
    const cudaError_t e = symbol_address(s, symbol, &addr, &size);
    if (e != cudaSuccess) return e;
    if (out) *out = size;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetSymbolSize(size_t* out, const void* symbol) {
  return traced_call("cudaGetSymbolSize", cudaGetSymbolSize_traced, out, symbol);
}

VGPU_EXPORT unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                                 void* stream) {
  g_pending_config = {gridDim, blockDim, sharedMem, stream, true};
  return 0;  // 0 == configuration accepted; the stub then runs the kernel body
}

VGPU_EXPORT cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem,
                                                   void* stream) {
  if (!g_pending_config.valid) return cudaErrorInvalidConfiguration;
  if (gridDim) *gridDim = g_pending_config.grid;
  if (blockDim) *blockDim = g_pending_config.block;
  if (sharedMem) *sharedMem = g_pending_config.shared;
  if (stream) *reinterpret_cast<void**>(stream) = g_pending_config.stream;
  g_pending_config.valid = false;
  return cudaSuccess;
}

/* ===================================================================== */
/* Launch                                                                */
/* ===================================================================== */

// CUDA 12.4+ chevron lowering: the stub calls __cudaGetKernel(&handle, hostFun)
// once, then __cudaLaunchKernel(handle, ...). We use the host stub pointer
// itself as the opaque kernel handle, so both map back to the registered entry.
typedef void* vgpu_cudaKernel_t;

VGPU_EXPORT cudaError_t __cudaGetKernel(vgpu_cudaKernel_t* kernel, const void* hostFun) {
  if (!kernel) return cudaErrorInvalidValue;
  *kernel = const_cast<void*>(hostFun);
  return cudaSuccess;
}

extern "C" cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);

// (round 37 part J, patch 0204, VGPU_HOST_GPU_LAUNCHLANE: with the launch lane, before anything else of the call; true: sent, `rc` its result)
static bool r37lane_quick(const void* func, const dim3& grid, const dim3& block, void** args, size_t shared, cudaStream_t stream, cudaError_t* rc);
static cudaError_t cudaLaunchKernel_ordinary(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream);
VGPU_EXPORT cudaError_t __cudaLaunchKernel(vgpu_cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                                          void** args, size_t sharedMem, cudaStream_t stream) {
  if (cudaError_t rc; r37lane_quick(kernel, gridDim, blockDim, args, sharedMem, stream, &rc)) return rc;
  VGPU_NOTE_CALLER();
  return cudaLaunchKernel_ordinary(kernel, gridDim, blockDim, args, sharedMem, stream);
}
VGPU_EXPORT cudaError_t __cudaLaunchKernel_ptsz(vgpu_cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                                               void** args, size_t sharedMem, cudaStream_t stream) {
  if (cudaError_t rc; r37lane_quick(kernel, gridDim, blockDim, args, sharedMem, stream, &rc)) return rc;
  VGPU_NOTE_CALLER();
  return cudaLaunchKernel_ordinary(kernel, gridDim, blockDim, args, sharedMem, stream);
}

// Defined with the CUDA Graph machinery below: records this launch instead of
// running it when its stream is capturing.
// Called by the operations that cannot be recorded. Marks any in-flight
// capture as unusable rather than letting it silently omit the work.
void vgpu_invalidate_capture(const char* what);
bool vgpu_record_memcpy_if_capturing(void* dst, const void* src, size_t bytes,
                                     cudaMemcpyKind kind, cudaStream_t stream);
bool vgpu_record_memset_if_capturing(void* dst, int value, size_t bytes, cudaStream_t stream);
// Whether a stream is capturing right now.
bool capture_active(cudaStream_t stream);
// Whether a stream is taking part in a capture that something has invalidated. Measured on an RTX 3060: from then
// on every launch, copy, fill, event record and wait on its streams fails with cudaErrorStreamCaptureInvalidated
// until cudaStreamEndCapture ends it.
bool capture_invalidated(cudaStream_t stream);
// Stream-ordered allocation, host functions and refused operations on a
// capturing stream; each returns false when the stream is not capturing.
bool capture_malloc(State& s, cudaStream_t stream, size_t size, int device, void** ptr,
                    cudaError_t* rc);
bool capture_free(cudaStream_t stream, void* ptr, cudaError_t* rc);
bool capture_host_fn(cudaStream_t stream, cudaHostFn_t fn, void* user);
bool capture_refuse(cudaStream_t stream, const char* what);
// The "potentially unsafe" calls (allocation, freeing, host registration, pool and graph
// management, synchronizing with a stream that is not capturing, ...): refused while the calling
// thread's capture mode forbids them, which also invalidates the capture. See capture_unsafe_gate.
cudaError_t capture_unsafe_gate(const char* api);
// cudaDeviceSynchronize and cudaProfilerStart/Stop fail while any stream anywhere is capturing,
// whatever the mode, and invalidate that capture.
cudaError_t capture_refuse_any(const char* api);
// The same for copies and fills with a shape (2D, 3D, pitched). When one returns
// true the operation belongs to the capture, and `*rc` is the call's result.
bool vgpu_record_copy_if_capturing(const cudaMemcpy3DParms& p, cudaStream_t stream,
                                   cudaError_t* rc);
bool vgpu_record_fill_if_capturing(const cudaMemsetParams& p, cudaStream_t stream,
                                   cudaError_t* rc);

bool vgpu_record_launch_if_capturing(const void* func, dim3 grid, dim3 block, void** args,
                                     size_t sharedMem, cudaStream_t stream,
                                     const std::vector<uint32_t>& param_sizes,
                                     bool cooperative = false,
                                     std::array<uint32_t, 3> cluster = {0, 0, 0});
bool vgpu_record_host_op_if_capturing(cudaStream_t stream, std::function<void()> op);
// Discards a capture in progress on a stream that is being destroyed.
void vgpu_drop_capture(cudaStream_t stream);

// Defined with the graph machinery. Frees an allocation that a graph's allocation
// node made, when a program frees it from outside the graph: `*handled` says
// whether the pointer was one of those at all, and the result is what cudaFree
// should return when it was.
cudaError_t free_graph_alloc(State& s, void* ptr, bool* handled);

// The values of every conditional handle (cudaGraphConditionalHandleCreate),
// which a kernel in a graph sets with cudaGraphSetConditional and a
// conditional node reads. A value is the handle's, not a launch's: without
// cudaGraphCondAssignDefault it carries over from one launch to the next, and
// across instantiations, as on an RTX 3060.
vgpu::exec::GraphConditionals g_graph_conditionals;

const vgpu::exec::devrt::Services& runtime_devrt_services();   // below, with the limits it reads
// cudaMalloc and cudaFree in a kernel draw on the device heap, as malloc and free do.
static bool device_heap_call(const std::string& callee) {
  const vgpu::exec::devrt::Fn f = vgpu::exec::devrt::lookup(callee);
  return f == vgpu::exec::devrt::Fn::Malloc || f == vgpu::exec::devrt::Fn::Free;
}

// Device-side graph launch (CUDA programming guide, "Device Graph Launch"). A
// graph runs in an execution environment, which holds its fire-and-forget
// children and the graphs it queued for tail launch; a host launch's
// environment sits in the stream's. A kernel's cudaGraphLaunch is checked and
// queued here (launch()), and the queued graphs run once the kernel is done:
// fire-and-forget and sibling launches straight after it (they run
// independently of the rest of the graph, so any point is a correct one, and
// this one is deterministic), tail launches once the graph and its children
// have finished. Everything here is under g_devgraph_mu, because a grid's
// blocks may call launch() from several host threads at once.
struct DeviceGraphEnv final : vgpu::exec::DeviceGraphLauncher {
  // The device graph running in this environment: what %current_graph_exec
  // reads, and what a tail self-launch names. Null for a host graph, which
  // may launch device graphs but reads 0 there, as on an RTX 3060.
  void* self = nullptr;
  // Where a sibling launch goes: the environment this one is a child of.
  // Null for the stream's own environment.
  DeviceGraphEnv* parent = nullptr;
  std::deque<void*> now;     // fire-and-forget (and siblings), to run next
  std::vector<void*> tails;  // tail launches, in the order queued
  int fire_and_forget = 0;   // this execution's, toward its limit of 120
  bool self_tail = false;    // a tail self-launch is queued
  int launch(uint64_t exec, uint64_t stream) override;
};
thread_local DeviceGraphEnv* t_graph_env = nullptr;   // the environment a graph's kernel runs in
static void run_launched_now(DeviceGraphEnv& env, cudaStream_t stream);
static void async_order(cudaStream_t stream);   // see the stream lanes, with the events

// ---- An asynchronous kernel launch ------------------------------------------------------------------------------------
// A kernel launched on a stream that can be waited on (below) returns before the kernel has run: everything the launch
// checks, and every refusal it can make, is done in the call as always, and then the kernel itself is queued on the
// stream's lane (see "Stream lanes") and run by the lane's worker thread, which takes the API lock for as long as the kernel
// runs. The launch returns once the worker has the lock (async_enqueue_kernel), so every later call that takes the lock
// (every runtime and driver entry that touches the machine) waits for the kernel exactly as it waited for it inside the
// launch; what a call does not take the lock for is what can see the kernel still pending: cudaEventQuery,
// cudaEventElapsedTime, cudaStreamQuery (cudaErrorNotReady), and an event recorded behind it. Sticky faults are the
// context's (set_error), so they reach the program as they always did, at its next call.
//
// Where it is NOT used (the launch runs inside the call, as before): the legacy and per-thread default streams, streams
// the runtime did not create, streams that are capturing, cooperative and cluster launches, graph launches, any launch
// while a profiler or a trace is listening, with VGPU_RACE, VGPU_MAX_STEPS or VGPU_STRICT set, while a managed
// allocation exists, when a CUDA library shim is loaded (their math runs on the calling thread and reads device memory with
// no lock), from inside another runtime call, and with VGPU_ASYNC_LAUNCH=0. By default only streams made with
// cudaStreamNonBlocking qualify; VGPU_ASYNC_LAUNCH=all adds every stream cudaStreamCreate made.
//
// VGPU_ASYNC_LAUNCH=late also takes the legacy default stream, and does not start the kernel: the worker holds it until
// something needs it (a call that uses the device, a wait, a query) or kLateHold has passed, so a host that reads what the
// kernel or a copy behind it writes, without synchronising, reads the old bytes every time rather than now and then. The
// time limit is for a host that spins on such a byte with no call in the loop.
struct PendingKernel {
  vgpu::runtime::Device* dev = nullptr;
  const vgpu::ptx::EntryFn* fn = nullptr;
  vgpu::exec::LaunchConfig cfg;
  vgpu::exec::LaunchEnv env;   // cfg.env points here
  std::vector<std::vector<uint8_t>> kargs;
  const vgpu::exec::SymbolTable* syms = nullptr;
  int device = 0;              // the launching thread's current device
  std::thread::id launcher;
  bool started = false;        // the worker has the API lock (g_event_mu)
  bool behind = false;         // queued behind pending lane work, and the launch did not wait for it to start (#634)
  uint64_t late = 0;           // VGPU_ASYNC_LAUNCH=late: its number, for the release of held kernels; else 0
};
static bool async_launch_stream_ok(cudaStream_t stream);
static int async_launch_mode();   // VGPU_ASYNC_LAUNCH: 0 off, 1 non-blocking streams, 2 all, 3 late
static bool async_libraries_loaded();
// (round 34 part T, patch 0140: set with async_libraries_loaded's own flag, when it has found a library shim loaded; read without a pass of the loader)
static std::atomic<bool>& r34lc_libraries_found() {
  static std::atomic<bool> f{false};
  return f;
}
static void async_enqueue_kernel(cudaStream_t stream, std::shared_ptr<PendingKernel> pk);
static void async_enqueue_kernel_behind(cudaStream_t stream, std::shared_ptr<PendingKernel> pk);
static bool async_would_wait(cudaStream_t stream);
static bool async_runtime_stream(cudaStream_t stream);
// `behind`: the stream has work pending behind a host function, and any stream the runtime made qualifies (#634).
static bool async_launch_eligible(State& s, const char* api, cudaStream_t stream, bool cooperative,
                                  const std::array<uint32_t, 3>& cluster, const vgpu::ptx::EntryFn& fn,
                                  const vgpu::exec::LaunchEnv& env, bool profiling, bool behind = false) {
  if (std::strcmp(api, "cudaLaunchKernel") != 0 || cooperative) return false;
  if (cluster[0] || cluster[1] || cluster[2] || fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0}) return false;
  if (t_api_depth != 1) return false;
  if (profiling || vgpu::profiling::hooked() || env.trace || env.race || env.max_steps || env.strict) return false;
  for (const auto& pd : fn.params)
    if (pd.local_mem) return false;
  if (!s.managed_allocs.empty() || !s.managed_vars.empty()) return false;
  // (round 34 part T, patch 0140, VGPU_HOST_GPU_LAUNCHCOST=1: the answers that make it no whatever the probes below say are asked first: a launch on
  // the default stream (async_launch_stream_ok's no; `behind` asks async_runtime_stream instead), and a library shim found loaded before (once loaded it
  // stays loaded). Neither the loader's pass for the driver's probe nor the stream table's lookup is then made a launch.)
  // (VGPU_ASYNC_LAUNCH=late is the exception: there the default stream's launches are held too, so its answer is not a no)
  if (vgpu::hostgpu::r34lc::cut_on() && ((!behind && async_launch_mode() != 3 && (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread)) ||
                                         r34lc_libraries_found().load(std::memory_order_relaxed))) {
    vgpu::hostgpu::r34lc::g_cut_counts.async_kept.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  using Probe = int (*)();
  // Looked up each time: the driver shim may be loaded after the first launch.
  // (round 28 part Y, patch 0081, VGPU_HOST_GPU_LEAN: the answer is kept while the loader has loaded and unloaded nothing since)
  static vgpu::hostgpu::r28lean::SymbolMemo r28lean_managed;
  bool r28lean_kept = false;
  const Probe driver_managed = reinterpret_cast<Probe>(
      vgpu::hostgpu::r28lean::lean_env_on() ? r28lean_managed.get(vgpu::hostgpu::r28lean::dl_stamp, [] { return driver_dlsym("vgpu_driver_has_managed_v1"); }, &r28lean_kept)
                                            : driver_dlsym("vgpu_driver_has_managed_v1"));
  ++(r28lean_kept ? vgpu::hostgpu::r28lean::counts().sym_kept : vgpu::hostgpu::r28lean::counts().sym_lookups);
  if (driver_managed && driver_managed()) return false;
  if (!(behind ? async_runtime_stream(stream) : async_launch_stream_ok(stream))) return false;
  return !async_libraries_loaded();
}

// The body of both launch entry points. `cooperative` is the only difference,
// and it changes one thing: whether the blocks are resident together and may
// wait on each other. See the scheduler note in interpreter.cpp.
// Round 34 part T (patch 0140, vgpu/host_gpu_r34_launchcost.hpp, VGPU_HOST_GPU_LAUNCHCOST=1): module_on_current's answer for a launch of this kernel,
// kept per device with the module it was found for, the device's unload epoch and the generation of the maps' answers (API lock held).
static uint64_t r34lc_module_on_current(State& s, KernelInfo& ki) {
  namespace lc = vgpu::hostgpu::r34lc;
  const int dev = t_current_device;
  if (!lc::cut_on() || dev < 0 || static_cast<size_t>(dev) >= std::size(ki.r34lc_mid)) return module_on_current(s, *ki.mod, &ki.entry_name);
  const uint64_t gen = lc::g_module_gen.load(std::memory_order_acquire), epoch = current(s).unload_epoch();
  lc::ModuleNote& n = ki.r34lc_mid[dev];
  if (n.holds(ki.mod, gen, epoch)) {
    lc::g_cut_counts.module_kept.fetch_add(1, std::memory_order_relaxed);
    return n.mid;
  }
  const uint64_t mid = module_on_current(s, *ki.mod, &ki.entry_name);
  n = lc::ModuleNote{ki.mod, gen, epoch, mid};   // (read before the call: a change made during it is a mismatch next time)
  lc::g_cut_counts.module_made.fetch_add(1, std::memory_order_relaxed);
  return mid;
}
static vgpu::hostgpu::r34lc::Exit r34lc_exit{&quiet};   // (patch 0140's exit lines)

// Round 36 part M5 (patch 0177, vgpu/host_gpu_r36_torchdec.hpp, VGPU_HOST_GPU_LAUNCHREP): the launch sites prepared before (API lock held).
using R36tdNote = vgpu::hostgpu::r36td::Note<KernelInfo, vgpu::ptx::EntryFn, vgpu::exec::SymbolTable>;
static vgpu::hostgpu::r36td::Notes<R36tdNote>& r36td_notes() {
  static auto* n = new vgpu::hostgpu::r36td::Notes<R36tdNote>;   // (never destroyed: a launch may come from a static destructor)
  return *n;
}
static bool r36td_capturing();   // (any stream capture going on; with the captures, below)
static bool r36td_plain(const char* api, cudaStream_t stream, bool behind, bool cooperative, const std::array<uint32_t, 3>& cluster, size_t shared,
                        const vgpu::exec::LaunchEnv& env) {
  vgpu::hostgpu::r36td::Plain p;
  p.default_stream = (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) && std::strcmp(api, "cudaLaunchKernel") == 0;
  p.in_api = t_api_depth != 1;
  p.behind = behind;
  p.cooperative = cooperative;
  p.cluster = cluster[0] || cluster[1] || cluster[2];
  p.profiling = vgpu::profiling::enabled() || vgpu::profiling::hooked();
  p.capturing = r36td_capturing();
  p.faults = vgpu::faults::enabled() || env.fail_alloc || env.fail_launch || env.fail_memcpy;
  p.env = env.trace || env.race || env.race_continue || env.max_steps || env.strict || env.sass_trace;
  p.dynamic_shared = shared;
  return vgpu::hostgpu::r36td::plain(p);
}
static vgpu::hostgpu::r36td::Site r36td_site(State& s, const void* func, const KernelInfo& ki) {
  return {func, ki.mod, t_current_device, vgpu::hostgpu::r34lc::g_module_gen.load(std::memory_order_acquire), current(s).unload_epoch()};
}
// True: the launch was sent. False: nothing was done.
static bool r36td_send(State& s, const void* func, const dim3& grid, const dim3& block, void** args, const vgpu::exec::LaunchEnv& env) {
  R36tdNote* const n = r36td_notes().find(func);
  if (!n || !n->info->alts.empty() || !(n->site == r36td_site(s, func, *n->info)) || !n->fill(args)) return false;
  vgpu::exec::LaunchConfig cfg;
  cfg.grid = {grid.x, grid.y, grid.z};
  cfg.block = {block.x, block.y, block.z};
  cfg.devrt = &runtime_devrt_services();
  cfg.env = &env;
  vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kArgs);
  return current(s).launch_repeat(*n->fn, cfg, n->args, n->syms);
}
// After an ordinary launch of a plain kernel: what the next one needs.
static void r36td_keep(State& s, const void* func, KernelInfo& ki, const vgpu::ptx::EntryFn& fn, const vgpu::exec::SymbolTable* syms) {
  const auto kc = s.kernel_calls.find(&fn);
  if (kc == s.kernel_calls.end() || kc->second.heap || kc->second.printf || kc->second.graph_launch || !ki.alts.empty()) return;
  if (fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0}) return;
  if (fn.name.size() >= 18 && fn.name[2] == '1' && fn.name[3] == '3') return;   // (r28fold_fusion_guarded's names: ggml's fused kernels keep the ordinary path)
  for (const auto& pd : fn.params)
    if (pd.local_mem) return;
  R36tdNote& n = r36td_notes().slot(func);
  const vgpu::hostgpu::r36td::Site now = r36td_site(s, func, ki);
  if (n.site == now && n.fn == &fn) return;
  n.site = now;
  n.info = &ki;
  n.fn = &fn;
  n.syms = syms;
  n.args.resize(fn.params.size());
  for (size_t i = 0; i < fn.params.size(); ++i) n.args[i].assign(fn.params[i].size, 0);
  vgpu::hostgpu::r36td::g_counts.kept.fetch_add(1, std::memory_order_relaxed);
}

// Round 36 part U7 (patch 0184, vgpu/host_gpu_r36_launchpath.hpp, VGPU_HOST_GPU_LAUNCHPATH): the launch sites (API lock held).
#include "runtime_r37_lane.inc"   // (round 37 part J, patch 0204, VGPU_HOST_GPU_LAUNCHLANE)
static vgpu::hostgpu::r36lp::Sites& r36lp_sites() {
  static auto* n = new vgpu::hostgpu::r36lp::Sites;   // (never destroyed: a launch may come from a static destructor)
  return *n;
}
static bool r36lp_names_site(const vgpu::hostgpu::r36lp::Site& n) {
  return n.device == t_current_device && n.gen == vgpu::hostgpu::r34lc::g_module_gen.load(std::memory_order_acquire) && n.regs == g_r36lp_regs;
}
// The environment holds none of the variables r36td_plain asks a launch for. (Kept while the calling thread's environment is the same.)
static bool r36lp_env_plain() {
  static thread_local uint64_t gen = 0;   // (patch 0207)
  static thread_local bool plain = false;
  const uint64_t now = vgpu::r37env::generation();
  if (now == gen) [[likely]] return plain;
  const vgpu::exec::LaunchEnv env = vgpu::exec::read_launch_env();
  gen = now;
  return plain = !(env.fail_alloc || env.fail_launch || env.fail_memcpy || env.trace || env.race || env.race_continue || env.max_steps || env.strict || env.sass_trace);
}
// The program's own cudaLaunchKernel, before anything else of it. True: `rc` is the call's result. False: nothing was done (or the router has answered
// for this launch, which the ordinary way takes over).
static bool r36lp_launch(const void* func, const dim3& grid, const dim3& block, void** args, size_t shared, cudaStream_t stream, cudaError_t* rc) {
  namespace lp = vgpu::hostgpu::r36lp;
  if (!lp::Sites::any.load(std::memory_order_relaxed)) return false;
  if (shared > lp::kMaxShared || !(stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) || t_api_depth != 0 || t_traced_depth != 0) return false;
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked() || r36td_capturing() || vgpu::faults::enabled()) return false;
  vgpu::hostgpu::r34lc::Scope r34lc_scope;
  async_order(stream);
  vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimEntry);
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimLock);
  const lp::Shape shape{grid.x, grid.y, grid.z, block.x, block.y, block.z, static_cast<uint32_t>(shared)};
  lp::Sites& sites = r36lp_sites();
  const uint64_t hash = lp::Sites::hash(func, shape);
  sites.ahead(hash);   // (read further down)
  if (!s.initialized.load(std::memory_order_relaxed) || !r36lp_env_plain()) return false;
  lp::Site* const n = sites.find(func, shape, hash);
  if (!n || !r36lp_names_site(*n) || (n->nargs && !args)) return false;
  lp::ahead(n->card.key, lp::kKeyLines);
  take_deferred_launch_errors();
  if (s.rt->visibility_error() || s.rt->context_fault()) return false;
  if (bind_driver_context() != cudaSuccess) return false;   // (asked again by the ordinary way, which reports it)
  vgpu::profiling::note_context_made();
  struct Depth {
    Depth() { ++t_api_depth; }
    ~Depth() { --t_api_depth; }
  } depth;
  try {
    vgpu::runtime::Device& dev = current(s);
    if (n->epoch != dev.unload_epoch()) return false;
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimLookup);
    if (dev.launch_site(*n, args) != lp::Sent::Yes) return false;
    if (vgpu::hostgpu::r37lane::on()) r37lane_open(dev, *n);   // (patch 0204)
    *rc = cudaSuccess;
  } catch (const vgpu::Error& e) {
    *rc = set_error(s, e, "cudaLaunchKernel");
  } catch (const std::exception& e) {
    if (!quiet()) std::fprintf(stderr, "[vgpu] cudaLaunchKernel: %s\n", e.what());
    *rc = g_last_error = cudaErrorUnknown;
  }
  return true;
}
// After an ordinary launch that was plain (r36td_plain): its site, when the card's side knows the kernel.
static void r36lp_keep(State& s, const void* func, KernelInfo& ki, const vgpu::ptx::EntryFn& fn, const vgpu::exec::LaunchConfig& cfg,
                       const std::vector<std::vector<uint8_t>>& args) {
  namespace lp = vgpu::hostgpu::r36lp;
  if (!ki.alts.empty() || args.size() > lp::kMaxArgs || args.size() != fn.params.size()) return;
  const auto kc = s.kernel_calls.find(&fn);
  if (kc == s.kernel_calls.end() || kc->second.heap || kc->second.printf || kc->second.graph_launch) return;
  if (fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0}) return;
  for (const auto& pd : fn.params)
    if (pd.local_mem) return;
  lp::CardSite card;
  if (!current(s).learn_site(fn, cfg, args, &card)) return;
  const lp::Shape shape{cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], static_cast<uint32_t>(cfg.shared_bytes)};
  lp::Site& n = r36lp_sites().slot(func, shape);
  n = lp::Site{};
  n.stub = func;
  n.shape = shape;
  n.device = t_current_device;
  n.nargs = static_cast<uint32_t>(args.size());
  n.gen = vgpu::hostgpu::r34lc::g_module_gen.load(std::memory_order_acquire);
  n.epoch = current(s).unload_epoch();
  n.regs = g_r36lp_regs;
  n.card = card;
  for (size_t i = 0; i < args.size(); ++i) n.size[i] = static_cast<uint16_t>(args[i].size());
  ++lp::g_counts.learned;
}

static cudaError_t launch_kernel_impl(const char* api, const void* func, dim3 gridDim,
                                      dim3 blockDim, void** args, size_t sharedMem,
                                      cudaStream_t stream, bool cooperative,
                                      std::array<uint32_t, 3> cluster = {0, 0, 0}) {
  vgpu::hostgpu::r34lc::Scope r34lc_scope;   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST_PROF's record of this launch)
  if ((stream == nullptr || stream == cudaStreamLegacy) && std::strcmp(api, "cudaGraphLaunch") != 0)
    if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // One pass over the environment for everything this launch reads (vgpu/exec/launch_env.hpp), handed on in the LaunchConfig.
  const vgpu::exec::LaunchEnv env = vgpu::exec::read_launch_env();
  // Behind a host function queued earlier on the stream: the launch is queued after it when it can be (#634), else
  // it waits for it here. `behind` is decided before the API lock is taken, since the wait cannot be made under it.
  bool behind = t_api_depth == 0 && std::strcmp(api, "cudaLaunchKernel") == 0 && !cooperative && !cluster[0] &&
                !cluster[1] && !cluster[2] && !vgpu::profiling::enabled() && !vgpu::profiling::hooked() &&
                async_would_wait(stream) && async_runtime_stream(stream);
  if (!behind) async_order(stream);
  bool must_wait = false;   // `behind`, but the kernel cannot be left pending: wait, and launch again
  std::shared_ptr<PendingKernel> pending;   // the kernel, when this launch runs it later
  vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimEntry);
  const auto body = [&](State& s) -> cudaError_t {
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimLock);
    // (round 36 part M5, patch 0177, VGPU_HOST_GPU_LAUNCHREP: a launch site prepared before goes to pass-through from here)
    // (part U7, patch 0184, VGPU_HOST_GPU_LAUNCHPATH: its sites instead, tried before this call, kept after it)
    const bool r36lp_on = vgpu::hostgpu::r36lp::on();
    const bool r36td_ok = (r36lp_on || vgpu::hostgpu::r36td::launchrep_on()) && vgpu::hostgpu::r34lc::cut_on() && r36td_plain(api, stream, behind, cooperative, cluster, r36lp_on && sharedMem <= vgpu::hostgpu::r36lp::kMaxShared ? 0 : sharedMem, env);
    if (r36td_ok && !r36lp_on && r36td_send(s, func, gridDim, blockDim, args, env)) return cudaSuccess;
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) {
      if (!quiet()) {
        std::fprintf(stderr, "[vgpu] cudaLaunchKernel: unregistered kernel stub %p\n", func);
        unregistered_stub_hint(func);
      }
      return cudaErrorInvalidDeviceFunction;
    }
    KernelInfo& ki = it->second;
    // A profiler wants the launch even when nothing else does; recording is a
    // relaxed load away when nobody is listening.
    const bool profiling = vgpu::profiling::enabled();
    const uint64_t t0 = profiling ? vgpu::profiling::now_ns() : 0;
    if (trace(env.trace))
      std::fprintf(stderr, "[vgpu][trace] launch %s grid %ux%ux%u block %ux%ux%u shared %zu\n",
                   ki.entry_name.c_str(), gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y,
                   blockDim.z, sharedMem);
    if (!ki.mod || !registered_ptx(s, *ki.mod)) {
      // What the real runtime says for a binary built only for other GPUs.
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaLaunchKernel: kernel '%s' has neither SASS this GPU runs nor PTX it can JIT (%s)\n",
                     ki.entry_name.c_str(), ki.mod ? ki.mod->unusable.c_str() : "no module");
      return cudaErrorNoKernelImageForDevice;
    }
    vgpu::hostgpu::r36nl::Span r36_s("shim_launch", &ki.entry_name);   // (round 36 part R6, patch 0181)
    const uint64_t load_start = profiling ? vgpu::profiling::host_ns() : 0;
    uint64_t mid = r34lc_module_on_current(s, ki);   // (round 34 part T, patch 0140: module_on_current, kept under VGPU_HOST_GPU_LAUNCHCOST)
    vgpu::runtime::Device& dev = current(s);
    const vgpu::ptx::EntryFn* fn = resolved_function(dev, ki, mid);
    if (behind && !async_launch_eligible(s, api, stream, cooperative, cluster, *fn, env, profiling, true)) {
      must_wait = true;   // before anything this launch does that a second pass would do again
      return cudaSuccess;
    }
    // The first launch of a kernel loads it (a lazily loaded function, on the card),
    // which a profiler is told as the cost of the launch that caused it.
    if (profiling && !ki.load_told) {
      ki.load_told = true;
      vgpu::profiling::Event ev;
      ev.kind = vgpu::profiling::EventKind::Overhead;
      ev.flags = uint32_t{5} << 16;   // CUPTI_ACTIVITY_OVERHEAD_LAZY_FUNCTION_LOADING
      ev.start_ns = load_start;
      ev.end_ns = vgpu::profiling::host_ns();
      ev.correlation = vgpu::profiling::work_correlation();
      ev.process_id = static_cast<uint32_t>(::getpid());
      ev.thread_id = vgpu::profiling::thread_id();
      vgpu::profiling::record(std::move(ev));
    }

    // Dynamic shared memory past what the kernel may ask for is refused: 48 KiB less its static shared memory
    // until cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize) raises (or lowers) it. An RTX 3060
    // refused 49153 bytes of a kernel that had not opted in, and 60001 of one that had asked for 60000
    // (func_attrs.hpp).
    {
      const auto at = ki.attrs.find(t_current_device);
      const vgpu_funcattr::State st = at == ki.attrs.end() ? vgpu_funcattr::State{} : at->second;
      const int limit = vgpu_funcattr::max_dynamic_shared(st, dev.profile(), fn->static_shared_size);
      if (sharedMem > static_cast<size_t>(limit))
        throw vgpu::Error::make(vgpu::Err::LaunchConfig, "kernel '", ki.entry_name, "' asks for ", sharedMem,
                                " bytes of dynamic shared memory; it may use ", limit,
                                " (cudaFuncAttributeMaxDynamicSharedMemorySize raises that, up to ",
                                vgpu_funcattr::max_settable_dynamic_shared(dev.profile(), fn->static_shared_size), ")");
    }

    // A kernel with parameters needs an argument array, and every slot in it
    // must be a real pointer: dereferencing what the caller passed is the one
    // place a bad argument turns into a crash instead of an error code.
    if (!fn->params.empty() && !args) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaLaunchKernel: kernel '%s' takes %zu parameters but the "
                             "argument array is NULL\n", ki.entry_name.c_str(), fn->params.size());
      return cudaErrorInvalidValue;
    }
    for (size_t i = 0; i < fn->params.size(); ++i) {
      if (!args[i]) {
        if (!quiet())
          std::fprintf(stderr, "[vgpu] cudaLaunchKernel: kernel '%s' argument %zu is NULL\n",
                       ki.entry_name.c_str(), i);
        return cudaErrorInvalidValue;
      }
    }
    // Under stream capture the launch is recorded for later replay, not run. (The sizes are only for that.)
    if (capture_active(stream)) {
      if (capture_invalidated(stream)) return cudaErrorStreamCaptureInvalidated;
      std::vector<uint32_t> param_sizes(fn->params.size());
      for (size_t i = 0; i < fn->params.size(); ++i) param_sizes[i] = fn->params[i].size;
      if (vgpu_record_launch_if_capturing(func, gridDim, blockDim, args, sharedMem, stream, param_sizes,
                                          cooperative, cluster))
        return cudaSuccess;
    }
    if (std::strcmp(api, "cudaGraphLaunch") != 0) announce_module_profiled(*ki.mod, t_current_device);

    if (vgpu::faults::should_fail(vgpu::faults::Op::Launch)) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] %s: failing this launch, as VGPU_FAIL_LAUNCH asked. This is "
                             "injected, not a real failure\n", api);
      return cudaErrorLaunchFailure;
    }

    // (round 28 part Y, patch 0081, VGPU_HOST_GPU_LEAN: the copy is made in a buffer the thread keeps, when no launch on this thread holds it)
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimLookup);
    vgpu::hostgpu::r28lean::ArgsLease r28lean_args;
    std::vector<std::vector<uint8_t>>& kargs = r28lean_args.get(fn->params.size(), vgpu::hostgpu::r28lean::lean_env_on());
    ++(r28lean_args.leased() ? vgpu::hostgpu::r28lean::counts().arg_leases : vgpu::hostgpu::r28lean::counts().arg_own);
    for (size_t i = 0; i < fn->params.size(); ++i) {
      kargs[i].resize(fn->params[i].size);
      std::memcpy(kargs[i].data(), args[i], fn->params[i].size);
    }
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kArgs);
    vgpu::exec::LaunchConfig cfg;
    cfg.grid = {gridDim.x, gridDim.y, gridDim.z};
    cfg.block = {blockDim.x, blockDim.y, blockDim.z};
    cfg.shared_bytes = static_cast<uint32_t>(sharedMem);
    cfg.cooperative = cooperative;
    cfg.cluster = cluster;
    cfg.devrt = &runtime_devrt_services();
    cfg.env = &env;
    {
      // The heap and printf limits stop being settable once a kernel that uses
      // them has launched on this device, which is decided by what the kernel's
      // code calls rather than by what one run of it happened to reach.
      auto& calls = s.kernel_calls;
      auto kc = calls.find(fn);
      if (kc == calls.end()) {
        State::KernelCalls found;
        if (fn->sass)   // SASS: what its call graph reaches
          for (const std::string& f : vgpu::sass::reachable(*fn->sass, fn->name)) {
            if (f == "malloc" || f == "free" || device_heap_call(f)) found.heap = true;
            if (f == "vprintf") found.printf = true;
            if (f == "cudaGraphLaunch") found.graph_launch = true;
          }
        for (const auto& ins : fn->body)
          if (const auto* c = std::get_if<vgpu::ptx::OpCall>(&ins.op)) {
            if (c->callee == "malloc" || c->callee == "free" || device_heap_call(c->callee)) found.heap = true;
            if (c->callee == "vprintf") found.printf = true;
          }
        // PTX: the device functions it calls too.
        std::set<const vgpu::ptx::EntryFn*> seen;
        std::vector<const vgpu::ptx::EntryFn*> todo{fn};
        while (!todo.empty() && !found.graph_launch) {
          const vgpu::ptx::EntryFn* f = todo.back();
          todo.pop_back();
          if (!seen.insert(f).second) continue;
          for (const auto& ins : f->body)
            if (const auto* c = std::get_if<vgpu::ptx::OpCall>(&ins.op)) {
              if (c->callee == "cudaGraphLaunch") found.graph_launch = true;
              if (c->target) todo.push_back(c->target);
            }
        }
        kc = calls.emplace(fn, found).first;
      }
      State::DeviceLimits& lim = s.limits[t_current_device];
      lim.heap_used = lim.heap_used || kc->second.heap;
      lim.printf_used = lim.printf_used || kc->second.printf;
      cfg.device_heap_bytes = lim.malloc_heap;
      cfg.stack_bytes = lim.stack;   // cudaLimitStackSize: each thread's alloca stack
      // A kernel that launches graphs from the device runs only in a graph.
      // Launched on its own, an RTX 3060 refused it with
      // cudaErrorNotSupported and did not run it; other kernels of its
      // module still ran.
      if (kc->second.graph_launch && std::strcmp(api, "cudaGraphLaunch") != 0) {
        if (!quiet())
          std::fprintf(stderr, "[vgpu] %s: kernel '%s' calls cudaGraphLaunch, so it can only be launched "
                               "in a graph\n", api, ki.entry_name.c_str());
        return cudaErrorNotSupported;
      }
    }
    if (cooperative) {
      // A cooperative launch promises every block is resident, so the grid has
      // to fit. Hardware refuses a grid that does not, and so does this: a
      // kernel whose blocks wait on blocks that were never started does not
      // produce a wrong answer, it hangs, and the error is far more useful.
      const vgpu::DeviceProfile& p = dev.profile();
      const uint64_t resident =
          uint64_t{p.limits.max_blocks_per_sm} * p.limits.multiprocessors;
      const uint64_t want = uint64_t{gridDim.x} * gridDim.y * gridDim.z;
      if (resident && want > resident) {
        if (!quiet())
          std::fprintf(stderr,
                       "[vgpu] %s: grid of %llu blocks exceeds what %s can hold resident "
                       "(%u blocks/SM x %u SMs = %llu). A cooperative launch requires every "
                       "block to be resident, so this cannot run here or on the real part.\n",
                       api, static_cast<unsigned long long>(want), p.id.c_str(),
                       p.limits.max_blocks_per_sm, p.limits.multiprocessors,
                       static_cast<unsigned long long>(resident));
        return cudaErrorCooperativeLaunchTooLarge;
      }
    }
    cfg.nonportable_cluster = nonportable_on_current(ki);
    // A graph's kernels can set its conditional handles; no other kernel can.
    if (std::strcmp(api, "cudaGraphLaunch") == 0) {
      cfg.conditionals = &g_graph_conditionals;
      // And launch device graphs, and ask which device graph they are in.
      cfg.graph_launcher = t_graph_env;
      cfg.current_graph_exec = t_graph_env ? reinterpret_cast<uint64_t>(t_graph_env->self) : 0;
    }
    if (behind || async_launch_eligible(s, api, stream, cooperative, cluster, *fn, env, profiling)) {
      dev.check_launch(*fn, cfg);   // the configuration's refusals are the launch's, as ever
      auto pk = std::make_shared<PendingKernel>();
      pk->dev = &dev;
      pk->fn = fn;
      pk->env = env;
      pk->cfg = cfg;
      pk->cfg.env = &pk->env;
      pk->kargs = std::move(kargs);
      pk->syms = dev.symbols(mid);
      pk->device = t_current_device;
      pk->launcher = std::this_thread::get_id();
      pending = std::move(pk);
      return cudaSuccess;
    }
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kShimCfg);
    dev.launch(*fn, cfg, kargs, dev.symbols(mid));
    vgpu::hostgpu::r34lc::stamp(vgpu::hostgpu::r34lc::kAfterTry);
    if (r36td_ok && r36lp_on) r36lp_keep(s, func, ki, *fn, cfg, kargs);
    else if (r36td_ok) r36td_keep(s, func, ki, *fn, dev.symbols(mid));
    if (profiling) {
      vgpu::profiling::Event ev;
      ev.kind = vgpu::profiling::EventKind::Kernel;
      ev.start_ns = t0;
      ev.end_ns = vgpu::profiling::now_ns();
      ev.device = static_cast<uint32_t>(t_current_device);
      ev.correlation = vgpu::profiling::work_correlation();
      ev.stream = reinterpret_cast<uint64_t>(stream);
      ev.name = ki.entry_name;
      ev.grid[0] = gridDim.x; ev.grid[1] = gridDim.y; ev.grid[2] = gridDim.z;
      ev.block[0] = blockDim.x; ev.block[1] = blockDim.y; ev.block[2] = blockDim.z;
      ev.shared_bytes = static_cast<uint32_t>(sharedMem);
      ev.static_shared_bytes = fn->static_shared_size;
      {
        const vgpu::DeviceProfile& p = dev.profile();
        const auto res = vgpu::exec::kernel_resources(*fn, p, p.limits.max_threads_per_block, 0);
        ev.registers_per_thread = res.usage.regs_per_thread;
        ev.local_bytes_per_thread = res.usage.local_bytes;
      }
      vgpu::profiling::record(std::move(ev));
    }
    return cudaSuccess;
  };
  cudaError_t rc = guard(api, body);
  if (must_wait) {
    async_order(stream);
    behind = false;
    rc = guard(api, body);
  }
  if (pending && rc == cudaSuccess) {
    if (behind || async_launch_mode() == 3) async_enqueue_kernel_behind(stream, std::move(pending));
    else async_enqueue_kernel(stream, std::move(pending));
  }
  // (A launch the device refuses for its configuration -- a block or grid past the limits, a zero dimension, too much shared memory, registers that
  // do not fit, a cluster the part cannot have -- is reported by the launch and by cudaGetLastError and by nothing after: an RTX 3060's
  // cudaDeviceSynchronize after each of those answers cudaSuccess, so they are not kept for the synchronize to report.)
  if (rc != cudaSuccess && rc != cudaErrorInvalidValue && rc != cudaErrorLaunchOutOfResources && rc != cudaErrorInvalidConfiguration &&
      rc != static_cast<cudaError_t>(912))
    g_async_error = rc;  // see g_async_error
  return rc;
}

static cudaError_t cudaLaunchKernel_body(const void* func, dim3 gridDim, dim3 blockDim, void** args,
                                         size_t sharedMem, cudaStream_t stream) {
  return launch_kernel_impl("cudaLaunchKernel", func, gridDim, blockDim, args, sharedMem, stream,
                            /*cooperative=*/false);
}

static bool r37lane_quick(const void* func, const dim3& grid, const dim3& block, void** args, size_t shared, cudaStream_t stream, cudaError_t* rc) {
  return r37lane_launch(func, grid, block, args, shared, stream, rc);
}
static cudaError_t cudaLaunchKernel_ordinary(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  if (vgpu::hostgpu::r36lp::on())   // (round 36 part U7, patch 0184)
    if (cudaError_t rc; r36lp_launch(func, gridDim, blockDim, args, sharedMem, stream, &rc)) return rc;
  if (vgpu::profiling::hooked()) vgpu::profiling::note_symbol(launch_symbol(func));
  return traced_call("cudaLaunchKernel", cudaLaunchKernel_body, func, gridDim, blockDim, args, sharedMem, stream);
}
VGPU_EXPORT cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args,
                                         size_t sharedMem, cudaStream_t stream) {
  if (cudaError_t rc; r37lane_quick(func, gridDim, blockDim, args, sharedMem, stream, &rc)) return rc;   // (patch 0204)
  VGPU_NOTE_CALLER();
  return cudaLaunchKernel_ordinary(func, gridDim, blockDim, args, sharedMem, stream);
}

// cg::this_grid().sync() is only defined for a kernel launched this way, and
// nothing in the PTX distinguishes the two -- the grid barrier is an atomic and
// a spin on ordinary global memory. So the promise has to come from the launch.
static cudaError_t cudaLaunchCooperativeKernel_body(const void* func, dim3 gridDim, dim3 blockDim,
                                                    void** args, size_t sharedMem,
                                                    cudaStream_t stream) {
  return launch_kernel_impl("cudaLaunchCooperativeKernel", func, gridDim, blockDim, args, sharedMem,
                            stream, /*cooperative=*/true);
}

VGPU_EXPORT cudaError_t cudaLaunchCooperativeKernel(const void* func, dim3 gridDim, dim3 blockDim,
                                                    void** args, size_t sharedMem,
                                                    cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  if (vgpu::profiling::hooked()) vgpu::profiling::note_symbol(launch_symbol(func));
  return traced_call("cudaLaunchCooperativeKernel", cudaLaunchCooperativeKernel_body, func, gridDim, blockDim, args, sharedMem, stream);
}

// The multi-device form needs peer grids on separate devices waiting on each
// other. Refused rather than run as if it were single-device, which would
// deadlock or silently compute the wrong thing.
//
// Deprecated in CUDA 12 and removed in 13, so it is only defined when the
// toolkit still declares it -- and its first parameter is cudaLaunchParams*,
// not void*. A mismatch here is a hard error rather than a subtle one, because
// the vendor header is included: C linkage makes two declarations of the same
// name with different types a conflict, which is exactly the check that caught
// this.
#if CUDART_VERSION < 13000
static cudaError_t cudaLaunchCooperativeKernelMultiDevice_traced(struct cudaLaunchParams* /*p0*/, unsigned int /*p1*/, unsigned int /*p2*/) {
  return cudaErrorNotSupported;
}

VGPU_EXPORT cudaError_t cudaLaunchCooperativeKernelMultiDevice(struct cudaLaunchParams* p0, unsigned int p1, unsigned int p2) {
  return traced_call("cudaLaunchCooperativeKernelMultiDevice", cudaLaunchCooperativeKernelMultiDevice_traced, p0, p1, p2);
}
#endif

/* ===================================================================== */
/* Device management                                                     */
/* ===================================================================== */

static cudaError_t cudaGetDeviceCount_body(int* count) {
  return guard_query("cudaGetDeviceCount", [&](State& s) {
    if (!count) return cudaErrorInvalidValue;
    *count = s.rt->device_count();
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetDeviceCount(int* count) {
  return traced_call("cudaGetDeviceCount", cudaGetDeviceCount_body, count);
}

static cudaError_t cudaSetDevice_body(int device) {
  return guard_query("cudaSetDevice", [&](State& s) {
    if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidDevice;
    t_current_device = device;
    (void)bind_driver_context();   // (with a destroyed context current the card's process corrupts its heap here)
    // The real runtime makes the device's context here (measured: its streams
    // and the context record are told within cudaSetDevice), not at the next
    // call that needs it.
    announce_context(vgpu::profiling::silenced());
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaSetDevice(int device) {
  return traced_call("cudaSetDevice", cudaSetDevice_body, device);
}

static cudaError_t cudaGetDevice_body(int* device) {
  return guard_query("cudaGetDevice", [&](State&) {
    if (!device) return cudaErrorInvalidValue;
    *device = t_current_device;
    return cudaSuccess;
  });
}
// (round 36 part U7, patch 0184, VGPU_HOST_GPU_LAUNCHPATH: PyTorch asks this many times a launch. Once the guarded call has answered this thread, the
// answer is the thread's own number, unless a launch of some thread failed since, which the guarded call takes over.)
static cudaError_t r36lp_get_device(int* device) {
  static thread_local bool t_answered = false;
  if (t_answered && device && g_deferred_count.load(std::memory_order_relaxed) == 0) {
    *device = t_current_device;
    return cudaSuccess;
  }
  const cudaError_t rc = cudaGetDevice_body(device);
  t_answered = rc == cudaSuccess;
  return rc;
}

VGPU_EXPORT cudaError_t cudaGetDevice(int* device) {
  if (vgpu::hostgpu::r36lp::on() && !vgpu::profiling::enabled() && !vgpu::profiling::hooked()) return r36lp_get_device(device);   // (patch 0184)
  return traced_call("cudaGetDevice", cudaGetDevice_body, device);
}

// cudaChooseDevice: "the device which has properties that best match *prop".
// The documentation does not say how matching is scored, so the rule here is
// the plain reading of it: only the fields the caller filled in (non-zero, or a
// non-empty name) count, a device scores one for each it satisfies -- the name
// by equality, the capability, memory sizes and counts by being at least what
// was asked, the warp size by equality, a capability flag by being set -- and
// the device with the most wins, the lowest ordinal on a tie. A cleared
// structure asks for nothing, so every device ties and the answer is 0.
static cudaError_t cudaChooseDevice_traced(int* device, const struct cudaDeviceProp* prop) {
  if (!device || !prop) return cudaErrorInvalidValue;
  int count = 0;
  if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess) return e;
  int best = 0, best_score = -1;
  for (int d = 0; d < count; ++d) {
    cudaDeviceProp have;
    if (const cudaError_t e = cudaGetDeviceProperties(&have, d); e != cudaSuccess) return e;
    int score = 0;
    auto at_least = [&](auto want, auto got) { if (want != 0 && got >= want) ++score; };
    auto equal = [&](auto want, auto got) { if (want != 0 && got == want) ++score; };
    if (prop->name[0] != '\0' && std::strncmp(prop->name, have.name, sizeof have.name) == 0) ++score;
    at_least(prop->major, have.major);
    at_least(prop->minor, have.minor);
    at_least(prop->totalGlobalMem, have.totalGlobalMem);
    at_least(prop->multiProcessorCount, have.multiProcessorCount);
    at_least(prop->sharedMemPerBlock, have.sharedMemPerBlock);
    at_least(prop->regsPerBlock, have.regsPerBlock);
    at_least(prop->maxThreadsPerBlock, have.maxThreadsPerBlock);
    at_least(prop->totalConstMem, have.totalConstMem);
    at_least(prop->l2CacheSize, have.l2CacheSize);
    equal(prop->warpSize, have.warpSize);
    at_least(prop->concurrentKernels, have.concurrentKernels);
    at_least(prop->canMapHostMemory, have.canMapHostMemory);
    at_least(prop->unifiedAddressing, have.unifiedAddressing);
    at_least(prop->managedMemory, have.managedMemory);
    if (score > best_score) {
      best_score = score;
      best = d;
    }
  }
  *device = best;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaChooseDevice(int* device, const struct cudaDeviceProp* prop) {
  return traced_call("cudaChooseDevice", cudaChooseDevice_traced, device, prop);
}

// cudaInitDevice: starts the runtime and the device's primary context without making the device current. Measured on
// an RTX 3060 (CUDA 13.0): the primary context is active afterwards and current on no thread; deviceFlags are applied
// (the primary context's flags, as cuDevicePrimaryCtxSetFlags's but MAP_HOST taken and not kept) only when `flags` has
// cudaInitDeviceFlagsAreValid, its other bits ignored, and then a value above 0xff or two scheduling modes are
// cudaErrorInvalidValue -- with the context active all the same, and current on the calling thread.
static cudaError_t cudaInitDevice_traced(int device, unsigned int deviceFlags, unsigned int flags) {
  return guard_query("cudaInitDevice", [&](State& s) {
    if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidDevice;
    const bool apply = flags & 1u;   // cudaInitDeviceFlagsAreValid
    const unsigned sched = deviceFlags & 7u;
    const bool ok = !apply || (deviceFlags <= 0xffu && (sched == 0 || sched == 1 || sched == 2 || sched == 4));
    using Activate = int (*)(int, int);
    if (const auto on = reinterpret_cast<Activate>(driver_dlsym("vgpu_driver_primary_activate_v1")))
      on(device, apply && ok ? static_cast<int>(deviceFlags) : -1);
    if (ok) return cudaSuccess;
    // Refused, the card's call leaves the device's primary context current too.
    const int was = t_current_device;
    t_current_device = device;
    (void)bind_driver_context();
    t_current_device = was;
    return cudaErrorInvalidValue;
  });
}

VGPU_EXPORT cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  return traced_call("cudaInitDevice", cudaInitDevice_traced, device, deviceFlags, flags);
}

// cudaSetDeviceFlags: the flags of the current device's primary context, as an RTX 3060 (CUDA 13.0) takes them -- the
// values cuDevicePrimaryCtxSetFlags takes, MAP_HOST allowed and not kept (a primary context always has it), on an
// active context too; the call then makes the primary context active and current, as cudaFree(0) does. A value above
// 0xff or two scheduling modes are cudaErrorInvalidValue, and then nothing is started.
static cudaError_t cudaSetDeviceFlags_traced(unsigned int flags) {
  return guard_query("cudaSetDeviceFlags", [&](State&) {
    const unsigned sched = flags & 7u;
    if (flags > 0xffu || !(sched == 0 || sched == 1 || sched == 2 || sched == 4)) return cudaErrorInvalidValue;
    using Activate = int (*)(int, int);
    if (const auto on = reinterpret_cast<Activate>(driver_dlsym("vgpu_driver_primary_activate_v1")))
      on(t_current_device, static_cast<int>(flags));
    return bind_driver_context();
  });
}

VGPU_EXPORT cudaError_t cudaSetDeviceFlags(unsigned int p0) {
  return traced_call("cudaSetDeviceFlags", cudaSetDeviceFlags_traced, p0);
}
// cudaGetDeviceFlags: the current context's flags, or the current device's primary context's with MAP_HOST when the
// thread has no live context (vgpu_driver_device_flags_v1), as an RTX 3060 (CUDA 13.0) answers; a null pointer is
// cudaErrorInvalidValue. Without the driver shim there are no flags to keep: MAP_HOST alone, as for a fresh device.
static cudaError_t cudaGetDeviceFlags_traced(unsigned int* flags) {
  return guard_query("cudaGetDeviceFlags", [&](State&) {
    if (!flags) return cudaErrorInvalidValue;
    unsigned f = 0x8u;   // cudaDeviceMapHost
    using Flags = int (*)(int, unsigned*);
    if (const auto get = reinterpret_cast<Flags>(driver_dlsym("vgpu_driver_device_flags_v1"))) {
      unsigned got = 0;
      if (get(t_current_device, &got) == 0) f = got;
    }
    *flags = f;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetDeviceFlags(unsigned int* flags) {
  return traced_call("cudaGetDeviceFlags", cudaGetDeviceFlags_traced, flags);
}

// Work is synchronous here, so there is nothing to wait for -- but a failed
// launch must still be observable through synchronization, which is how most
// programs check for errors. Returning the sticky error (and clearing it, as
// CUDA does) keeps a failed kernel from looking like success.
// Pool memory freed on a stream is complete once that stream (or the whole
// device) has been waited on (see MemPool::prof_size); defined with the pools.
static void pool_waited_for(int device, const void* stream, bool whole_device);
// Set while cudaStreamSynchronize waits on its one stream, so the wait it makes
// on the device underneath does not count as one on all of them.
thread_local bool t_waiting_on_one_stream = false;

// Asynchronous host functions and the events recorded behind them (defined with the events). They are
// called before the API lock is taken, so a wait for a host function that needs the host does not hold
// every other thread's runtime call.
static void async_wait_stream(cudaStream_t stream);   // stream synchronize: its lanes drain
static void late_release();                            // held kernels may start; does not wait
static void async_wait_device();                       // device synchronize: every lane drains
static void async_wait_event(cudaEvent_t e);           // event synchronize: the event completes
static void async_order(cudaStream_t stream);          // inline work on `stream`: earlier host work finished
static bool async_stream_busy(cudaStream_t stream);    // stream query
// A copy or fill issued on a stream that still has work queued behind a host function is queued too (see "Stream
// lanes"): true when `run` was queued, false when the caller does the work now. `memory_ok` says, under the API lock,
// whether every byte the work touches is memory that may be left to the stream (device or page-locked memory).
static bool async_defer(cudaStream_t stream, const std::function<bool(State&)>& memory_ok,
                        std::function<cudaError_t()> run);
static void async_wait_deferred();   // the copies, fills and kernels queued behind host functions have run

static cudaError_t cudaDeviceSynchronize_impl(void);
// Round 26 (enterprise turbo, patch 0064, docs/card-home-r26.md): launches turbo queued on the host GPU end at the program's wait for the device; a kernel
// that failed there is reported as a kernel's fault is (sticky, from this call on), as it is on a card.
// Round 30 part F (patch 0105, docs/torchk-r30.md): set while vgpu_turbo_stream_wait_sim_v1 waits: the simulator's own work on the stream ends, the
// launches queued on the host GPU go on (the cuDNN shim's wait before each call, with VGPU_HOST_GPU_LIBQ: the call's own path waits if it must).
thread_local bool t_r30_no_card_settle = false;
static void card_settle_current() {
  if (t_r30_no_card_settle) return;
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted) return;
  State& s = st();
  if (!s.initialized.load(std::memory_order_acquire)) return;
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    current(s).card_settle();
  } catch (const vgpu::Error& e) {
    (void)set_error(s, e, "cudaLaunchKernel (queued on the host GPU)");
  }
}
static cudaError_t cudaDeviceSynchronize_body(void) {
  // Measured on an RTX 3060: with any capture going on, in any mode and from any thread, the
  // call is cudaErrorStreamCaptureUnsupported and the capture is invalidated.
  if (const cudaError_t refused = capture_refuse_any("cudaDeviceSynchronize")) return refused;
  return cudaDeviceSynchronize_impl();
}
static cudaError_t cudaDeviceSynchronize_impl(void) {
  // Returns the recorded error but does NOT clear it. CUDA resets the recorded
  // error in exactly one place -- cudaGetLastError -- and clearing it here
  // broke the most common way anyone checks a kernel:
  //
  //     kernel<<<...>>>();
  //     cudaDeviceSynchronize();
  //     if (cudaGetLastError() != cudaSuccess) ...
  //
  // The sync consumed the error, the check found cudaSuccess, and a kernel
  // that had died on an illegal address reported success. Every launch here is
  // synchronous, so by the time this is called the error is already recorded;
  // there is nothing to wait for and nothing to consume.
  //
  // What it reports is the failure of launched work -- a sticky fault, or a
  // launch that failed without poisoning the context -- and nothing else. It
  // used to return the last error of any kind, so after a cudaMalloc refused
  // with out-of-memory, a synchronize with no kernel in sight reported
  // cudaErrorMemoryAllocation. A refused call is reported by that call and by
  // cudaGetLastError, not by synchronization.
  //
  // A kernel's fault is reported here first: its launch returned success, as
  // it does on the card, and this is the call that finds the context dead. It
  // becomes the last error, as every failed call's result does.
  SyncScope waited(vgpu::profiling::SyncKind::Context, nullptr);
  card_settle_current();   // (round 26; also cudaStreamSynchronize's wait)
  take_deferred_launch_errors();
  if (!t_waiting_on_one_stream) pool_waited_for(t_current_device, nullptr, true);
  if (const cudaError_t sticky = dead_context(); sticky != cudaSuccess) return sticky;
  return g_async_error;
}

VGPU_EXPORT cudaError_t cudaDeviceSynchronize(void) {
  async_wait_device();
  return traced_call("cudaDeviceSynchronize", cudaDeviceSynchronize_body);
}

static void forget_arrays_on(int device);

// The one way out of a corrupted context, as on hardware -- and, as documented,
// the end of everything the current device holds: cudaMalloc, pitched and array
// allocations, loaded modules and texture objects, the pinned, managed and
// registered host memory set up with it current, and its peer mappings. This
// used to clear the error and release nothing, so a test harness that reset
// between cases grew without bound, cudaMemGetInfo never recovered, and a
// pointer from before the reset still freed successfully afterwards.
//
// Not through guard(): a reset is exactly the call a sticky error must not
// refuse.
// The streams a device has made and not destroyed, in a fixed order.
static std::vector<void*> streams_of_device(int device);

static cudaError_t cudaDeviceReset_body(void) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  g_last_error = cudaSuccess;
  g_async_error = cudaSuccess;
  if (!s.initialized) return cudaSuccess;  // nothing was ever set up
  set_sticky_error(s, cudaSuccess);
  const int dev = t_current_device;
  // A subscriber is told the context is going, and then what it holds: the
  // modules loaded into it, and then its streams (an RTX 3060's order).
  if (vgpu::profiling::hooked() && !vgpu::profiling::silenced() &&
      (g_announced_contexts.load() & (1u << (static_cast<unsigned>(dev) & 31u)))) {
    vgpu::profiling::notify_resource(vgpu::profiling::Resource::ContextDestroyStarting, 0,
                                     static_cast<uint32_t>(dev));
    for (auto& m : s.modules) {
      const auto id = m->prof_id.find(dev);
      if (id == m->prof_id.end() || !m->module_per_device.count(dev)) continue;
      vgpu::profiling::ResourceInfo info;
      info.what = vgpu::profiling::Resource::ModuleUnloadStarting;
      info.device = static_cast<uint32_t>(dev);
      info.module_id = id->second;
      info.cubin = m->cubin.empty() ? nullptr : m->cubin.data();
      info.cubin_size = m->cubin.size();
      vgpu::profiling::notify_resource(info);
    }
    for (void* st : streams_of_device(dev))
      vgpu::profiling::notify_resource(vgpu::profiling::Resource::StreamDestroyStarting,
                                       reinterpret_cast<uint64_t>(st), static_cast<uint32_t>(dev));
  }
  g_announced_contexts.fetch_and(~(1u << (static_cast<unsigned>(dev) & 31u)));
  g_context_generation[static_cast<unsigned>(dev) & 31u].fetch_add(1);
  for (auto& m : s.modules) m->prof_id.erase(dev);
  vgpu::profiling::reset_module_ids(static_cast<uint32_t>(dev));
  auto release = [&](std::map<void*, HostRange>& m, bool ours) {
    for (auto it = m.begin(); it != m.end();) {
      if (it->second.device != dev) {
        ++it;
        continue;
      }
      unmap_host_everywhere(s, it->first);
      if (ours) vgpu::hostgpu::r38sb::host_freeing(it->first), std::free(it->first);  // registered memory belongs to the caller
      it = m.erase(it);
    }
  };
  release(pinned(s), true);
  release(s.managed_allocs, true);
  release(registered(s), false);
  std::erase_if(s.peer_access, [&](const std::pair<int, int>& p) {
    if (p.first != dev && p.second != dev) return false;
    s.rt->device(p.first).memory().set_peer(s.rt->device(p.second).memory(), false);
    return true;
  });
  // Registered fatbins load again on the next launch, as they would into a
  // freshly created context.
  for (auto& m : s.modules) {
    m->module_per_device.erase(dev);
    m->r30ff_mid.erase(dev);   // (round 30 part H, patch 0107: the kernels' cuts too)
  }
  vgpu::hostgpu::r34lc::module_answers_changed();   // (round 34 part T, patch 0140)
  forget_arrays_on(dev);
  s.limits.erase(dev);   // a fresh context starts from the default limits
  s.kernel_calls.clear();   // known by the kernels' addresses, which the reloaded modules' kernels can take
  try {
    s.rt->device(dev).reset();
  } catch (const std::exception& e) {
    if (!quiet()) std::fprintf(stderr, "[vgpu] cudaDeviceReset: %s\n", e.what());
  }
  // The driver's primary context of the device is no longer active, as after cuDevicePrimaryCtxReset: its driver calls
  // are CUDA_ERROR_CONTEXT_IS_DESTROYED until the runtime's next call that uses the device, which binds it again (an RTX
  // 3060, CUDA 13.0).
  using Deactivate = void (*)(int);
  if (const auto off = reinterpret_cast<Deactivate>(driver_dlsym("vgpu_driver_primary_deactivate_v1"))) off(dev);
  g_driver_loads.fetch_add(1, std::memory_order_release);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaDeviceReset(void) {
  async_wait_deferred();   // copies and kernels queued behind a host function first, as the card synchronises
  return traced_call("cudaDeviceReset", cudaDeviceReset_body);
}
static cudaError_t cudaThreadSynchronize_traced() { return cudaDeviceSynchronize(); }

VGPU_EXPORT cudaError_t cudaThreadSynchronize() {
  return traced_call("cudaThreadSynchronize", cudaThreadSynchronize_traced);
}

// CUDA 12 renamed this entry point when cudaDeviceProp changed shape, so a
// binary built against that toolkit calls cudaGetDeviceProperties_v2 while one
// built against CUDA 13 calls the plain name. The header's rename would also
// rewrite the definition below, leaving whichever name the build host happens
// to use -- so it is undone and both names are exported deliberately.
#ifdef cudaGetDeviceProperties
#undef cudaGetDeviceProperties
#endif
static cudaError_t cudaGetDeviceProperties_traced(cudaDeviceProp* prop, int device) {
  return guard_query("cudaGetDeviceProperties", [&](State& s) {
    if (!prop) return cudaErrorInvalidValue;
    if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidDevice;
    const vgpu::DeviceProfile& p = s.rt->device(device).profile();
    std::memset(prop, 0, sizeof *prop);
    std::snprintf(prop->name, sizeof prop->name, "%s", p.model.c_str());
    prop->totalGlobalMem = p.vram_bytes;
    const int physical = s.rt->device(device).physical();
    // Everything else CUDA says of the device is the table
    // cudaDeviceGetAttribute and cuDeviceGetAttribute answer from
    // (vgpu/cuda_attributes.hpp), so the three agree and the values are the
    // card's where the profile says. The attribute is named by its CUDA 13.2
    // enumerator.
    using namespace vgpu::cuda;
    const auto A = [&](int id) {
      int v = 0;
      device_attribute(p, physical, id, &v);
      return v;
    };
    prop->warpSize = A(kWarpSize);
    prop->major = A(kComputeCapabilityMajor);
    prop->minor = A(kComputeCapabilityMinor);
    prop->multiProcessorCount = A(kMultiprocessorCount);
    prop->maxThreadsPerBlock = A(kMaxThreadsPerBlock);
    prop->maxThreadsPerMultiProcessor = A(kMaxThreadsPerMultiprocessor);
    prop->regsPerMultiprocessor = A(kMaxRegistersPerMultiprocessor);
    prop->maxBlocksPerMultiProcessor = A(kMaxBlocksPerMultiprocessor);
    prop->sharedMemPerBlock = static_cast<size_t>(A(kMaxSharedMemoryPerBlock));
    prop->sharedMemPerBlockOptin = static_cast<size_t>(A(kMaxSharedMemoryPerBlockOptin));
    // The SM's whole shared memory, not the per-block opt-in: the two differ
    // by the reserved 1 KiB from compute capability 8.0, and occupancy
    // arithmetic that adds the reservation to a full-size block needs it.
    prop->sharedMemPerMultiprocessor = static_cast<size_t>(A(kMaxSharedMemoryPerMultiprocessor));
    prop->reservedSharedMemPerBlock = static_cast<size_t>(A(kReservedSharedMemoryPerBlock));
    prop->regsPerBlock = A(kMaxRegistersPerBlock);
    prop->maxThreadsDim[0] = A(kMaxBlockDimX);
    prop->maxThreadsDim[1] = A(kMaxBlockDimY);
    prop->maxThreadsDim[2] = A(kMaxBlockDimZ);
    prop->maxGridSize[0] = A(kMaxGridDimX);
    prop->maxGridSize[1] = A(kMaxGridDimY);
    prop->maxGridSize[2] = A(kMaxGridDimZ);
    prop->totalConstMem = static_cast<size_t>(A(kTotalConstantMemory));
    prop->memPitch = static_cast<size_t>(A(kMaxPitch));
    prop->textureAlignment = static_cast<size_t>(A(kTextureAlignment));
    prop->texturePitchAlignment = static_cast<size_t>(A(kTexturePitchAlignment));
    prop->surfaceAlignment = static_cast<size_t>(A(kSurfaceAlignment));
    prop->integrated = A(kIntegrated);
    prop->canMapHostMemory = A(kCanMapHostMemory);
    prop->concurrentKernels = A(kConcurrentKernels);
    prop->ECCEnabled = A(kEccEnabled);
    prop->tccDriver = A(kTccDriver);
    prop->asyncEngineCount = A(kAsyncEngineCount);
    prop->unifiedAddressing = A(kUnifiedAddressing);
    prop->memoryBusWidth = A(kGlobalMemoryBusWidth);
    prop->l2CacheSize = A(kL2CacheSize);
    prop->persistingL2CacheMaxSize = A(kMaxPersistingL2CacheSize);
    prop->accessPolicyMaxWindowSize = A(kMaxAccessPolicyWindowSize);
    prop->streamPrioritiesSupported = A(kStreamPrioritiesSupported);
    prop->globalL1CacheSupported = A(kGlobalL1CacheSupported);
    prop->localL1CacheSupported = A(kLocalL1CacheSupported);
    prop->managedMemory = A(kManagedMemory);
    prop->isMultiGpuBoard = A(kMultiGpuBoard);
    prop->multiGpuBoardGroupID = A(kMultiGpuBoardGroupId);
    prop->hostNativeAtomicSupported = A(kHostNativeAtomicSupported);
    prop->pageableMemoryAccess = A(kPageableMemoryAccess);
    prop->concurrentManagedAccess = A(kConcurrentManagedAccess);
    prop->computePreemptionSupported = A(kComputePreemptionSupported);
    prop->canUseHostPointerForRegisteredMem = A(kCanUseHostPointerForRegisteredMem);
    // The capabilities cudaDeviceGetAttribute reports, reported here too: the
    // CUDA samples read these fields, and reductionMultiBlockCG waived itself
    // on a cooperativeLaunch of 0 while the attribute said 1.
    prop->cooperativeLaunch = A(kCooperativeLaunch);
    prop->pageableMemoryAccessUsesHostPageTables = A(kPageableMemoryAccessUsesHostPageTables);
    prop->directManagedMemAccessFromHost = A(kDirectManagedMemAccessFromHost);
    prop->hostRegisterSupported = A(kHostRegisterSupported);
    prop->sparseCudaArraySupported = A(kSparseCudaArraySupported);
    prop->hostRegisterReadOnlySupported = A(kReadOnlyHostRegisterSupported);
    prop->timelineSemaphoreInteropSupported = A(kTimelineSemaphoreInteropSupported);
    prop->memoryPoolsSupported = A(kMemoryPoolsSupported);
    prop->gpuDirectRDMASupported = A(kGpuDirectRdmaSupported);
    prop->gpuDirectRDMAFlushWritesOptions = static_cast<unsigned int>(A(kGpuDirectRdmaFlushWritesOptions));
    prop->gpuDirectRDMAWritesOrdering = A(kGpuDirectRdmaWritesOrdering);
    prop->memoryPoolSupportedHandleTypes = static_cast<unsigned int>(A(kMempoolSupportedHandleTypes));
    prop->deferredMappingCudaArraySupported = A(kDeferredMappingCudaArraySupported);
    prop->ipcEventSupported = A(kIpcEventSupported);
    prop->clusterLaunch = A(kClusterLaunch);
    prop->unifiedFunctionPointers = A(kUnifiedFunctionPointers);
    prop->pciBusID = A(kPciBusId);
    prop->pciDeviceID = A(kPciDeviceId);
    prop->pciDomainID = A(kPciDomainId);
    prop->maxTexture1D = A(kMaximumTexture1dWidth);
    prop->maxTexture1DMipmap = A(kMaximumTexture1dMipmappedWidth);
    prop->maxTexture2D[0] = A(kMaximumTexture2dWidth);
    prop->maxTexture2D[1] = A(kMaximumTexture2dHeight);
    prop->maxTexture2DMipmap[0] = A(kMaximumTexture2dMipmappedWidth);
    prop->maxTexture2DMipmap[1] = A(kMaximumTexture2dMipmappedHeight);
    prop->maxTexture2DLinear[0] = A(kMaximumTexture2dLinearWidth);
    prop->maxTexture2DLinear[1] = A(kMaximumTexture2dLinearHeight);
    prop->maxTexture2DLinear[2] = A(kMaximumTexture2dLinearPitch);
    prop->maxTexture2DGather[0] = A(kMaximumTexture2dGatherWidth);
    prop->maxTexture2DGather[1] = A(kMaximumTexture2dGatherHeight);
    prop->maxTexture3D[0] = A(kMaximumTexture3dWidth);
    prop->maxTexture3D[1] = A(kMaximumTexture3dHeight);
    prop->maxTexture3D[2] = A(kMaximumTexture3dDepth);
    prop->maxTexture3DAlt[0] = A(kMaximumTexture3dWidthAlternate);
    prop->maxTexture3DAlt[1] = A(kMaximumTexture3dHeightAlternate);
    prop->maxTexture3DAlt[2] = A(kMaximumTexture3dDepthAlternate);
    prop->maxTextureCubemap = A(kMaximumTexturecubemapWidth);
    prop->maxTexture1DLayered[0] = A(kMaximumTexture1dLayeredWidth);
    prop->maxTexture1DLayered[1] = A(kMaximumTexture1dLayeredLayers);
    prop->maxTexture2DLayered[0] = A(kMaximumTexture2dLayeredWidth);
    prop->maxTexture2DLayered[1] = A(kMaximumTexture2dLayeredHeight);
    prop->maxTexture2DLayered[2] = A(kMaximumTexture2dLayeredLayers);
    prop->maxTextureCubemapLayered[0] = A(kMaximumTexturecubemapLayeredWidth);
    prop->maxTextureCubemapLayered[1] = A(kMaximumTexturecubemapLayeredLayers);
    prop->maxSurface1D = A(kMaximumSurface1dWidth);
    prop->maxSurface2D[0] = A(kMaximumSurface2dWidth);
    prop->maxSurface2D[1] = A(kMaximumSurface2dHeight);
    prop->maxSurface3D[0] = A(kMaximumSurface3dWidth);
    prop->maxSurface3D[1] = A(kMaximumSurface3dHeight);
    prop->maxSurface3D[2] = A(kMaximumSurface3dDepth);
    prop->maxSurface1DLayered[0] = A(kMaximumSurface1dLayeredWidth);
    prop->maxSurface1DLayered[1] = A(kMaximumSurface1dLayeredLayers);
    prop->maxSurface2DLayered[0] = A(kMaximumSurface2dLayeredWidth);
    prop->maxSurface2DLayered[1] = A(kMaximumSurface2dLayeredHeight);
    prop->maxSurface2DLayered[2] = A(kMaximumSurface2dLayeredLayers);
    prop->maxSurfaceCubemap = A(kMaximumSurfacecubemapWidth);
    prop->maxSurfaceCubemapLayered[0] = A(kMaximumSurfacecubemapLayeredWidth);
    prop->maxSurfaceCubemapLayered[1] = A(kMaximumSurfacecubemapLayeredLayers);
#if CUDART_VERSION < 13000
    // Fields CUDA 13 removed (cudaDeviceGetAttribute still answers them).
    prop->clockRate = A(kClockRate);
    prop->memoryClockRate = A(kMemoryClockRate);
    prop->computeMode = A(kComputeMode);
    prop->cooperativeMultiDeviceLaunch = A(kCooperativeMultiDeviceLaunch);
    prop->deviceOverlap = A(kGpuOverlap);
    prop->kernelExecTimeoutEnabled = A(kKernelExecTimeout);
    prop->maxTexture1DLinear = A(kMaximumTexture1dLinearWidth);
    prop->singleToDoublePrecisionPerfRatio = A(kSingleToDoublePrecisionPerfRatio);
#else
    // And the ones it added.
    prop->deviceNumaConfig = A(kNumaConfig);
    prop->deviceNumaId = A(kNumaId);
    prop->mpsEnabled = A(kMpsEnabled);
    prop->hostNumaId = A(kHostNumaId);
    prop->gpuPciDeviceID = static_cast<unsigned int>(A(kGpuPciDeviceId));
    prop->gpuPciSubsystemID = static_cast<unsigned int>(A(kGpuPciSubsystemId));
    prop->hostNumaMultinodeIpcSupported = A(kHostNumaMultinodeIpcSupported);
#endif
    // The UUID NVML and the driver report for the device (the "GPU-" one).
    std::memcpy(&prop->uuid, identity(p, physical).uuid, 16);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  return traced_call("cudaGetDeviceProperties", cudaGetDeviceProperties_traced, prop, device);
}
static cudaError_t cudaGetDeviceProperties_v2_traced(cudaDeviceProp* prop, int device) {
  return cudaGetDeviceProperties(prop, device);
}

VGPU_EXPORT cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp* prop, int device) {
  return traced_call(VGPU_CB_V2("cudaGetDeviceProperties"), cudaGetDeviceProperties_v2_traced, prop, device);
}

// A device attribute, by its number: the host's cudaDeviceGetAttribute and a kernel's (the device runtime
// answers through the same table, vgpu/exec/devrt.hpp) both ask here.
static cudaError_t device_attribute(State& s, int* value, int attr, int device) {
  {
    if (!value) return cudaErrorInvalidValue;
    if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidDevice;
    const vgpu::DeviceProfile& p = s.rt->device(device).profile();
    // cudaDeviceAttr's numbers are CUdevice_attribute's, and one table
    // answers both (vgpu/cuda_attributes.hpp). The value is read as the
    // integer the ABI passes: a caller built against a newer toolkit may pass
    // one this header does not enumerate, and loading it as the enum is
    // undefined.
    int id;
    static_assert(sizeof(attr) == sizeof(int), "cudaDeviceAttr is not int-sized");
    std::memcpy(&id, &attr, sizeof id);
    // An attribute this does not know is refused, as the card refuses one it
    // does not: a silent zero is how a scan came to launch no blocks.
    if (!vgpu::cuda::device_attribute(p, s.rt->device(device).physical(), id, value)) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaDeviceGetAttribute: attribute %d is not a CUDA device attribute\n", id);
      return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  }
}

static cudaError_t cudaDeviceGetAttribute_body(int* value, cudaDeviceAttr attr, int device) {
  // The number, not the enum: a caller may pass a value its header does not name.
  const int id = enum_value(attr);
  return guard_query("cudaDeviceGetAttribute", [&](State& s) { return device_attribute(s, value, id, device); });
}

VGPU_EXPORT cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  return traced_call("cudaDeviceGetAttribute", cudaDeviceGetAttribute_body, value, attr, device);
}

// cudaFuncGetAttributes: report the kernel's actual register footprint and
// local frame, which is what occupancy tools and tuning scripts read.
//
// Uses the toolkit's own cudaFuncAttributes: the layout is version-specific,
// and writing a hand-rolled copy produced garbage (numRegs in the tens of
// thousands) until this was switched to the real type.
static_assert(sizeof(cudaFuncAttributes) > 0, "cudaFuncAttributes must come from the toolkit");

// (round 36 part U7, patch 0184, VGPU_HOST_GPU_LAUNCHPATH: a kernel's constants are looked up among all loaded modules; PyTorch's reductions ask before
// each launch. An id is never reused, so the answer holds while no module was unloaded. API lock held.)
static uint64_t r36lp_const_bytes(vgpu::runtime::Device& dev, const KernelInfo& ki, uint64_t mid) {
  if (!vgpu::hostgpu::r36lp::on()) return dev.module_const_bytes(mid, ki.entry_name);
  struct Kept {
    const vgpu::runtime::Device* dev = nullptr;
    uint64_t mid = 0, epoch = 0, bytes = 0;
  };
  static auto* kept = new std::unordered_map<const KernelInfo*, Kept>;
  Kept& k = (*kept)[&ki];
  if (k.dev != &dev || k.mid != mid || k.epoch != dev.unload_epoch()) k = Kept{&dev, mid, dev.unload_epoch(), dev.module_const_bytes(mid, ki.entry_name)};
  return k.bytes;
}
static cudaError_t cudaFuncGetAttributes_body(cudaFuncAttributes* attr, const void* func) {
  return guard("cudaFuncGetAttributes", [&](State& s) -> cudaError_t {
    cudaFuncAttributes* a = attr;
    if (!a) return cudaErrorInvalidValue;
    // A null function is cudaErrorInvalidDeviceFunction and any other address the runtime does not know is
    // cudaErrorInvalidResourceHandle (measured on an RTX 3060, as for cudaFuncSetCacheConfig).
    // Saying nothing made this very hard to place: CUB asks about its own kernels before it launches any, so
    // the failure surfaced as "invalid device function" from a sort, with nothing said about which kernel
    // could not be described.
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaFuncGetAttributes: unregistered kernel stub %p\n", func);
      return func ? cudaErrorInvalidResourceHandle : cudaErrorInvalidDeviceFunction;
    }
    KernelInfo& ki = it->second;
    if (!ki.mod || !registered_ptx(s, *ki.mod)) {
      if (!quiet())
        std::fprintf(stderr,
                     "[vgpu] cudaFuncGetAttributes: kernel '%s' has no PTX in its fatbin\n",
                     ki.entry_name.c_str());
      return cudaErrorInvalidDeviceFunction;
    }
    uint64_t mid = module_on_current(s, *ki.mod, &ki.entry_name);
    vgpu::runtime::Device& dev = current(s);
    const vgpu::ptx::EntryFn* fn = resolved_function(dev, ki, mid);
    const vgpu::DeviceProfile& p = dev.profile();
    auto res = vgpu::exec::kernel_resources(*fn, p, p.limits.max_threads_per_block, 0);
    const auto st_it = ki.attrs.find(t_current_device);
    const vgpu_funcattr::State st = st_it == ki.attrs.end() ? vgpu_funcattr::State{} : st_it->second;
    std::memset(a, 0, sizeof *a);
    a->numRegs = static_cast<int>(res.usage.regs_per_thread);
    a->localSizeBytes = res.usage.local_bytes;
    a->sharedSizeBytes = fn->static_shared_size;
    a->constSizeBytes = static_cast<size_t>(r36lp_const_bytes(dev, ki, mid));
    a->maxThreadsPerBlock = vgpu_funcattr::max_threads(*fn, p, res.usage.regs_per_thread);
    // ptxVersion is the *virtual architecture* the function was compiled for,
    // not the PTX ISA version -- CUB multiplies it by ten and dispatches on the
    // result, so reporting 83 for "PTX ISA 8.3" produced 830, an architecture
    // no kernel was ever built for, and every CUB algorithm refused to run with
    // cudaErrorInvalidDeviceFunction. It comes from the module's own .target.
    const int arch = dev.module_arch(mid);
    a->ptxVersion = arch ? arch : p.cc_major * 10 + p.cc_minor;
    a->binaryVersion = p.cc_major * 10 + p.cc_minor;
    // What a launch may ask for, the carveout and the cluster figures: func_attrs.hpp has the rules and the
    // card they were measured on.
    a->maxDynamicSharedSizeBytes = vgpu_funcattr::max_dynamic_shared(st, p, fn->static_shared_size);
    a->preferredShmemCarveout = st.carveout;
    a->clusterDimMustBeSet = fn->explicit_cluster ? 1 : 0;
    a->requiredClusterWidth = vgpu_funcattr::cluster_dim(st, *fn, 0);
    a->requiredClusterHeight = vgpu_funcattr::cluster_dim(st, *fn, 1);
    a->requiredClusterDepth = vgpu_funcattr::cluster_dim(st, *fn, 2);
    a->clusterSchedulingPolicyPreference = st.scheduling_policy;
    a->nonPortableClusterSizeAllowed = st.non_portable;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
  return traced_call("cudaFuncGetAttributes", cudaFuncGetAttributes_body, attr, func);
}

// Real occupancy, from the same analysis the launch path uses.
static cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor_traced(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
  return guard("cudaOccupancyMaxActiveBlocksPerMultiprocessor", [&](State& s) -> cudaError_t {
    if (!numBlocks || blockSize <= 0) return cudaErrorInvalidValue;
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) {
      if (!quiet())
        std::fprintf(stderr,
                     "[vgpu] cudaOccupancyMaxActiveBlocksPerMultiprocessor: unregistered kernel "
                     "stub %p\n",
                     func);
      return cudaErrorInvalidDeviceFunction;
    }
    KernelInfo& ki = it->second;
    if (!ki.mod || !registered_ptx(s, *ki.mod)) {
      if (!quiet())
        std::fprintf(stderr,
                     "[vgpu] cudaOccupancyMaxActiveBlocksPerMultiprocessor: kernel '%s' has no "
                     "PTX in its fatbin\n",
                     ki.entry_name.c_str());
      return cudaErrorInvalidDeviceFunction;
    }
    uint64_t mid = module_on_current(s, *ki.mod, &ki.entry_name);
    vgpu::runtime::Device& dev = current(s);
    const vgpu::ptx::EntryFn* fn = resolved_function(dev, ki, mid);
    // More dynamic shared memory than the kernel may ask for is a launch that cannot happen: 0 blocks, with
    // cudaSuccess (an RTX 3060: 49153 bytes of a kernel that had not opted in, 65536 of one that had asked for
    // 60000).
    {
      const auto at = ki.attrs.find(t_current_device);
      const vgpu_funcattr::State st = at == ki.attrs.end() ? vgpu_funcattr::State{} : at->second;
      if (dynamicSMemSize > static_cast<size_t>(vgpu_funcattr::max_dynamic_shared(st, dev.profile(), fn->static_shared_size))) {
        *numBlocks = 0;
        return cudaSuccess;
      }
    }
    vgpu::hostgpu::Runtime::card_registers(dev.profile(), dev.ordinal(), dev.physical(), *fn);   // (round 36, patch 0179)
    auto res = vgpu::exec::kernel_resources(*fn, dev.profile(),
                                            static_cast<uint32_t>(blockSize),
                                            static_cast<uint32_t>(dynamicSMemSize));
    *numBlocks = static_cast<int>(res.occupancy.blocks_per_sm);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
  return traced_call("cudaOccupancyMaxActiveBlocksPerMultiprocessor", cudaOccupancyMaxActiveBlocksPerMultiprocessor_traced, numBlocks, func, blockSize, dynamicSMemSize);
}
static cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_traced(int* n, const void* f, int bs, size_t dyn, unsigned int /*p4*/) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(n, f, bs, dyn);
}

VGPU_EXPORT cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* n, const void* f, int bs, size_t dyn, unsigned int p4) {
  return traced_call("cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_traced, n, f, bs, dyn, p4);
}

// How many clusters can be active, and the largest cluster that can launch
// (vgpu/exec/cluster.hpp has the rules and what each answer rests on). A cluster
// lives in one GPC, so the first needs the profile's GPC layout (GpuLayout): where
// a profile has none the call is refused by name rather than answered from a layout
// made up for it, and where it has one the SMs are spread over the GPCs evenly, which
// NVIDIA does not publish, so the answer is said once to be derived.
static void cluster_note(const char* api, const vgpu::DeviceProfile& p, const vgpu::exec::ClusterAnswer& a) {
  using S = vgpu::exec::ClusterAnswer::Status;
  static std::atomic<bool> said_missing{false}, said_derived{false};
  if (quiet()) return;
  if (a.status == S::NotSupported && !said_missing.exchange(true))
    std::fprintf(stderr, "[vgpu] %s is not implemented for %s: %s\n", api, p.id.c_str(), a.why);
  if (a.status == S::Ok && a.uses_layout && !said_derived.exchange(true))
    std::fprintf(stderr,
                 "[vgpu] %s: %s has %u GPCs%s and %u TPCs (%s), spread evenly over the GPCs because NVIDIA "
                 "does not publish how many each has; the answer is derived from that and is not checked "
                 "against a card\n",
                 api, p.id.c_str(), p.layout.gpcs, p.layout.gpcs_alt ? " or another published count" : "", p.layout.tpcs,
                 p.layout.counts_derived ? "inferred from the figures of the same die or of a part with the same SM count" : "NVIDIA's figures for this part");
}

static cudaError_t cluster_occupancy_query(const char* api, bool active, int* out, const void* func,
                                           const cudaLaunchConfig_t* config) {
  using S = vgpu::exec::ClusterAnswer::Status;
  if (!out || !config) return cudaErrorInvalidValue;   // a null configuration crashes the card's runtime
  return guard(api, [&](State& s) -> cudaError_t {
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) {
      if (!quiet() && func) std::fprintf(stderr, "[vgpu] %s: unregistered kernel stub %p\n", api, func);
      return cudaErrorInvalidDeviceFunction;
    }
    KernelInfo& ki = it->second;
    vgpu::runtime::Device& dev = current(s);
    const vgpu::DeviceProfile& p = dev.profile();
    bool has_dim = false;
    std::array<uint32_t, 3> dim{0, 0, 0};
    for (unsigned i = 0; config->attrs && i < config->numAttrs; ++i) {
      if (config->attrs[i].id != cudaLaunchAttributeClusterDimension) continue;
      has_dim = true;
      dim = {config->attrs[i].val.clusterDim.x, config->attrs[i].val.clusterDim.y, config->attrs[i].val.clusterDim.z};
    }
    std::array<uint32_t, 3> required{0, 0, 0};
    uint32_t blocks_per_sm = 0;
    if (vgpu::exec::supports_clusters(p)) {
      if (!ki.mod || !registered_ptx(s, *ki.mod)) return cudaErrorInvalidDeviceFunction;
      const uint64_t mid = module_on_current(s, *ki.mod, &ki.entry_name);
      const vgpu::ptx::EntryFn* fn = resolved_function(dev, ki, mid);
      required = fn->req_cluster;
      const uint64_t threads = uint64_t{config->blockDim.x} * config->blockDim.y * config->blockDim.z;
      if (threads == 0 || threads > p.limits.max_threads_per_block) return cudaErrorInvalidValue;
      vgpu::hostgpu::Runtime::card_registers(p, dev.ordinal(), dev.physical(), *fn);   // (round 36, patch 0179)
      blocks_per_sm = vgpu::exec::kernel_resources(*fn, p, static_cast<uint32_t>(threads),
                                                   static_cast<uint32_t>(config->dynamicSmemBytes))
                          .occupancy.blocks_per_sm;
    }
    const vgpu::exec::ClusterAnswer a = vgpu::exec::cluster_occupancy(p, active, has_dim, dim, required,
                                                                       nonportable_on_current(ki), blocks_per_sm);
    cluster_note(api, p, a);
    switch (a.status) {
      case S::Ok: *out = static_cast<int>(a.value); return cudaSuccess;
      case S::InvalidValue: return cudaErrorInvalidValue;
      case S::InvalidClusterSize: return cudaErrorInvalidClusterSize;
      case S::NotSupported: return cudaErrorNotSupported;
    }
    return cudaErrorUnknown;
  });
}

static cudaError_t cudaOccupancyMaxActiveClusters_traced(int* numClusters, const void* func, const cudaLaunchConfig_t* config) {
  return cluster_occupancy_query("cudaOccupancyMaxActiveClusters", true, numClusters, func, config);
}

VGPU_EXPORT cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, const void* p1, const cudaLaunchConfig_t* p2) {
  return traced_call("cudaOccupancyMaxActiveClusters", cudaOccupancyMaxActiveClusters_traced, numClusters, p1, p2);
}
static cudaError_t cudaOccupancyMaxPotentialClusterSize_traced(int* clusterSize, const void* func, const cudaLaunchConfig_t* config) {
  return cluster_occupancy_query("cudaOccupancyMaxPotentialClusterSize", false, clusterSize, func, config);
}

VGPU_EXPORT cudaError_t cudaOccupancyMaxPotentialClusterSize(int* clusterSize, const void* p1, const cudaLaunchConfig_t* p2) {
  return traced_call("cudaOccupancyMaxPotentialClusterSize", cudaOccupancyMaxPotentialClusterSize_traced, clusterSize, p1, p2);
}

// cudaFuncGetName and cudaFuncGetParamInfo (CUDA 12.4): the kernel's name as
// it is in the module -- the mangled one -- and where each parameter sits in
// the kernel's parameter block. The block is laid out as a launch lays it out:
// each parameter at the next offset its alignment allows (the declared
// alignment, else its size up to 8 bytes), and a structure passed by value as
// the whole of its bytes.
#if CUDART_VERSION >= 12040
namespace {
cudaError_t kernel_function(State& s, const void* func, const char* api, const vgpu::ptx::EntryFn** fn) {
  auto it = find_kernel(s, func);
  if (it == s.kernels.end()) {
    if (!quiet()) std::fprintf(stderr, "[vgpu] %s: unregistered kernel stub %p\n", api, func);
    return cudaErrorInvalidDeviceFunction;
  }
  KernelInfo& ki = it->second;
  if (!ki.mod || !registered_ptx(s, *ki.mod)) {
    if (!quiet()) std::fprintf(stderr, "[vgpu] %s: kernel '%s' has no PTX in its fatbin\n", api, ki.entry_name.c_str());
    return cudaErrorInvalidDeviceFunction;
  }
  vgpu::runtime::Device& dev = current(s);
  *fn = resolved_function(dev, ki, module_on_current(s, *ki.mod, &ki.entry_name));
  return cudaSuccess;
}
}  // namespace

static cudaError_t cudaFuncGetName_traced(const char** name, const void* func) {
  return guard("cudaFuncGetName", [&](State& s) -> cudaError_t {
    if (!name) return cudaErrorInvalidValue;
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) return cudaErrorInvalidDeviceFunction;
    *name = it->second.entry_name.c_str();   // the registry's string, which outlives the call
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFuncGetName(const char** name, const void* func) {
  return traced_call("cudaFuncGetName", cudaFuncGetName_traced, name, func);
}

static cudaError_t cudaFuncGetParamInfo_traced(const void* func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  return guard("cudaFuncGetParamInfo", [&](State& s) -> cudaError_t {
    if (!paramOffset) return cudaErrorInvalidValue;
    const vgpu::ptx::EntryFn* fn = nullptr;
    if (const cudaError_t e = kernel_function(s, func, "cudaFuncGetParamInfo", &fn); e != cudaSuccess) return e;
    if (paramIndex >= fn->params.size()) return cudaErrorInvalidValue;
    uint64_t end = 0, offset = 0, size = 0;
    for (size_t i = 0; i <= paramIndex; ++i) {
      size = fn->params[i].size;
      const uint64_t align = fn->params[i].align ? fn->params[i].align : (size < 8 ? size : 8);
      offset = align ? (end + align - 1) / align * align : end;
      end = offset + size;
    }
    *paramOffset = static_cast<size_t>(offset);
    if (paramSize) *paramSize = static_cast<size_t>(size);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFuncGetParamInfo(const void* func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  return traced_call("cudaFuncGetParamInfo", cudaFuncGetParamInfo_traced, func, paramIndex, paramOffset, paramSize);
}
#endif

// Whether `device` can reach `peer`'s memory over a peer path: two devices whose profiles both have one
// (CudaClass::peer_access). Two RTX 3060s have none (measured), a data-centre pair does.
static bool peer_path(State& s, int device, int peer) {
  return device != peer && s.rt->device(device).profile().cuda.peer_access &&
         s.rt->device(peer).profile().cuda.peer_access &&
         !vgpu::topology::blocks_peer(static_cast<uint32_t>(device), static_cast<uint32_t>(peer));   // VGPU_TOPOLOGY p2p=0
}

// What one device can do with another's memory. The answers follow
// cudaDeviceCanAccessPeer: devices with a peer path between them reach each other, and atomics on a
// peer's memory are as atomic as on one's own; without one every attribute is 0 (an RTX 3060 pair, measured:
// attributes 1 to 5 are all 0, 0 and 6 and above are cudaErrorInvalidValue). A device is not asked about
// itself: an RTX 3060 answers that, like a device that does not exist, with cudaErrorInvalidDevice. There is
// no performance to rank.
static cudaError_t cudaDeviceGetP2PAttribute_traced(int* value, cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  const int attr_value = enum_value(attr);
  return guard("cudaDeviceGetP2PAttribute", [&](State& s) {
    if (!value) return cudaErrorInvalidValue;
    const int n = s.rt->device_count();
    if (srcDevice < 0 || srcDevice >= n || dstDevice < 0 || dstDevice >= n || srcDevice == dstDevice)
      return cudaErrorInvalidDevice;
    const bool path = peer_path(s, srcDevice, dstDevice);
    switch (attr_value) {
      case 1: *value = 0; break;                  // cudaDevP2PAttrPerformanceRank
      case 2: *value = path ? 1 : 0; break;       // AccessSupported
      case 3: *value = path ? 1 : 0; break;       // NativeAtomicSupported
      case 4: *value = 0; break;                  // CudaArrayAccessSupported
      case 5: *value = 0; break;                  // OnlyPartialNativeAtomicSupported (CUDA 13)
      default: return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  return traced_call("cudaDeviceGetP2PAttribute", cudaDeviceGetP2PAttribute_traced, value, attr, srcDevice, dstDevice);
}

static cudaError_t cudaDeviceCanAccessPeer_traced(int* can, int device, int peerDevice) {
  return guard("cudaDeviceCanAccessPeer", [&](State& s) {
    if (!can) return cudaErrorInvalidValue;
    if (device < 0 || device >= s.rt->device_count() || peerDevice < 0 ||
        peerDevice >= s.rt->device_count())
      return cudaErrorInvalidDevice;
    // Devices with a peer path reach each other; a device is not its own peer (cudaSuccess and 0, as an
    // RTX 3060 answers).
    *can = peer_path(s, device, peerDevice) ? 1 : 0;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceCanAccessPeer(int* can, int device, int peerDevice) {
  return traced_call("cudaDeviceCanAccessPeer", cudaDeviceCanAccessPeer_traced, can, device, peerDevice);
}
// Once enabled, a kernel on the current device reaches the peer's allocations
// (MemoryManager::set_peer), as on a card; before, an access there is an
// invalid pointer (a card faults too). Callers also act on the documented
// answers: enabling twice is
// cudaErrorPeerAccessAlreadyEnabled, which frameworks deliberately tolerate,
// and disabling what was never enabled is cudaErrorPeerAccessNotEnabled. Both
// used to succeed unconditionally, whatever the flags, and so did disabling a
// device that does not exist. Without a peer path (an RTX 3060 pair, measured) enabling is
// cudaErrorPeerAccessUnsupported, for the device itself as well; the flags are checked first
// (cudaErrorInvalidValue), a device that does not exist before them.
static cudaError_t cudaDeviceEnablePeerAccess_traced(int peerDevice, unsigned int flags) {
  return guard("cudaDeviceEnablePeerAccess", [&](State& s) -> cudaError_t {
    if (peerDevice < 0 || peerDevice >= s.rt->device_count()) return cudaErrorInvalidDevice;
    if (flags != 0) return cudaErrorInvalidValue;  // reserved, must be 0
    if (peerDevice == t_current_device) {
      // A device is not its own peer; cudaDeviceCanAccessPeer says so.
      return s.rt->device(peerDevice).profile().cuda.peer_access ? cudaErrorInvalidDevice : cudaErrorPeerAccessUnsupported;
    }
    if (!peer_path(s, t_current_device, peerDevice)) return cudaErrorPeerAccessUnsupported;
    if (!s.peer_access.emplace(t_current_device, peerDevice).second)
      return cudaErrorPeerAccessAlreadyEnabled;
    s.rt->device(t_current_device).memory().set_peer(s.rt->device(peerDevice).memory(), true);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
  return traced_call("cudaDeviceEnablePeerAccess", cudaDeviceEnablePeerAccess_traced, peerDevice, flags);
}
static cudaError_t cudaDeviceDisablePeerAccess_traced(int peerDevice) {
  return guard("cudaDeviceDisablePeerAccess", [&](State& s) -> cudaError_t {
    if (peerDevice < 0 || peerDevice >= s.rt->device_count()) return cudaErrorInvalidDevice;
    if (!s.peer_access.erase({t_current_device, peerDevice})) return cudaErrorPeerAccessNotEnabled;
    s.rt->device(t_current_device).memory().set_peer(s.rt->device(peerDevice).memory(), false);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
  return traced_call("cudaDeviceDisablePeerAccess", cudaDeviceDisablePeerAccess_traced, peerDevice);
}

// Copies between two virtual devices' memories. Device pointers are only
// meaningful on their own device, so each side is resolved against its own
// MemoryManager.
// The device an address of the unified space belongs to, or -1 for host memory.
static int device_of_address(const void* p) {
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  if (!vgpu::is_device_va(a)) return -1;
  return static_cast<int>((a - vgpu::kDeviceVaBase) / vgpu::kDeviceVaStride);
}

// A copy between the memories of two devices, as a profiler is told of it
// (measured on a pair of RTX 3060s, which have no peer-to-peer path): through
// the host, as two copies -- the source's device writes to the host (a
// device-to-host copy on the stream the call named, in the source's context),
// and the destination's reads from it (a host-to-device copy in the
// destination's context, on one of the driver's own streams there). With peer
// access enabled between the two it is a single peer-to-peer copy, derived
// from the documentation of the peer-copy record and not checked against a
// card (the machine this was measured on has no such pair).
static void profile_cross_device_copy(State& s, size_t count, int src_dev, int dst_dev, bool async,
                                      cudaStream_t stream, uint64_t t0, uint64_t t1) {
  if (!vgpu::profiling::enabled()) return;
  const uint32_t corr = vgpu::profiling::work_correlation();
  const bool direct = s.peer_access.count({dst_dev, src_dev}) || s.peer_access.count({src_dev, dst_dev});
  if (direct) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::Memcpy2;
    ev.start_ns = t0;
    ev.end_ns = t1;
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.src_device = static_cast<uint32_t>(src_dev);
    ev.dst_device = static_cast<uint32_t>(dst_dev);
    ev.correlation = corr;
    ev.bytes = count;
    ev.stream = reinterpret_cast<uint64_t>(stream);
    ev.async = async;
    ev.src_kind = ev.dst_kind = vgpu::profiling::MemKind::Device;
    vgpu::profiling::record(std::move(ev));
    return;
  }
  for (int half = 0; half < 2; ++half) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::Memcpy;
    ev.start_ns = t0 + (t1 - t0) * static_cast<uint64_t>(half) / 2;
    ev.end_ns = half ? t1 : t0 + (t1 - t0) / 2;
    ev.device = static_cast<uint32_t>(half ? dst_dev : src_dev);
    ev.correlation = corr;
    ev.bytes = count;
    ev.copy_kind = half ? 1 : 2;   // HtoD, then DtoH, as cudaMemcpyKind numbers them
    ev.async = async;
    ev.src_kind = ev.dst_kind = vgpu::profiling::MemKind::Device;
    if (half) ev.internal_stream = 3;
    else ev.stream = reinterpret_cast<uint64_t>(stream);
    vgpu::profiling::record(std::move(ev));
  }
}

// A copy between two devices with peer access enabled between them, counted for telemetry (the NVLink traffic
// counters, vgpu/nvlink_traffic.hpp). A copy without peer access goes through the host and is not NVLink traffic.
static void count_peer_copy(State& s, int src_dev, int dst_dev, size_t count) {
  if (count == 0 || src_dev < 0 || dst_dev < 0 || src_dev == dst_dev || src_dev >= s.rt->device_count() ||
      dst_dev >= s.rt->device_count())
    return;
  if (!s.peer_access.count({dst_dev, src_dev}) && !s.peer_access.count({src_dev, dst_dev})) return;
  s.rt->device(src_dev).note_peer_copy(s.rt->device(dst_dev).physical(), count);
}

static cudaError_t cudaMemcpyPeer_body(void* dst, int dstDevice, const void* src, int srcDevice,
                                       size_t count) {
  if (count != 0) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);   // behind queued host functions, as cudaMemcpy
  return guard("cudaMemcpyPeer", [&](State& s) {
    if (dstDevice < 0 || dstDevice >= s.rt->device_count() || srcDevice < 0 ||
        srcDevice >= s.rt->device_count())
      return cudaErrorInvalidDevice;
    if (count == 0) return cudaSuccess;
    const uint64_t t0 = vgpu::profiling::enabled() ? vgpu::profiling::now_ns() : 0;
    // (round 28 part Z, patch 0082: VGPU_HOST_GPU_MULTI2=1 makes a copy between two devices' cards card to card when the source is on its card)
    if (!vgpu::hostgpu::r28multi2_copy(s.rt->device(srcDevice).memory(), s.rt->device(dstDevice).memory(), reinterpret_cast<uint64_t>(dst),
                                       reinterpret_cast<uint64_t>(src), count) &&
        !s.rt->device(srcDevice).memory().copy_to(s.rt->device(dstDevice).memory(), reinterpret_cast<uint64_t>(dst),
                                                  reinterpret_cast<uint64_t>(src), count)) {
      std::vector<uint8_t> tmp(count);
      s.rt->device(srcDevice).memory().read(reinterpret_cast<uint64_t>(src), tmp.data(), count);
      s.rt->device(dstDevice).memory().write(reinterpret_cast<uint64_t>(dst), tmp.data(), count);
    }
    count_peer_copy(s, srcDevice, dstDevice, count);
    if (vgpu::profiling::enabled()) {
      if (srcDevice != dstDevice)
        profile_cross_device_copy(s, count, srcDevice, dstDevice, t_stream_ctx.async, t_stream_ctx.stream, t0,
                                  vgpu::profiling::now_ns());
      else {
        // The same device on both sides: an ordinary device-to-device copy.
        vgpu::profiling::Event ev;
        ev.kind = vgpu::profiling::EventKind::Memcpy;
        ev.start_ns = t0;
        ev.end_ns = vgpu::profiling::now_ns();
        ev.device = static_cast<uint32_t>(srcDevice);
        ev.correlation = vgpu::profiling::work_correlation();
        ev.bytes = count;
        ev.copy_kind = 3;
        ev.stream = reinterpret_cast<uint64_t>(t_stream_ctx.stream);
        ev.async = t_stream_ctx.async;
        ev.src_kind = ev.dst_kind = vgpu::profiling::MemKind::Device;
        vgpu::profiling::record(std::move(ev));
      }
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice,
                                       size_t count) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyPeer", cudaMemcpyPeer_body, dst, dstDevice, src, srcDevice, count);
}

static cudaError_t cudaMemGetInfo_body(size_t* free_b, size_t* total_b) {
  return guard("cudaMemGetInfo", [&](State& s) {
    // Either pointer, or both, may be NULL: an RTX 3060 answers cudaSuccess and fills the one it is given
    // (cuda-api-wrappers asks for the total alone).
    vgpu::MemoryManager& mm = current(s).memory();
    if (total_b) *total_b = static_cast<size_t>(mm.capacity());
    if (free_b) *free_b = static_cast<size_t>(mm.capacity() - mm.used());
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
  return traced_call("cudaMemGetInfo", cudaMemGetInfo_body, free_b, total_b);
}

/* ===================================================================== */
/* Memory                                                                */
/* ===================================================================== */

// A profiler's record of memory coming or going (vgpu/profiling.hpp). `pool`
// is the stream-ordered pool an allocation came from or went back to, when it
// did; `pool_used` is what that pool had handed out when the record was made
// (before a release, after an allocation).
static void profile_memory(uint8_t op, const void* ptr, uint64_t bytes, vgpu::profiling::MemKind kind,
                           int device, bool async = false, cudaStream_t stream = nullptr,
                           const MemPool* pool = nullptr, uint64_t pool_used = 0) {
  if (!vgpu::profiling::enabled()) return;
  vgpu::profiling::Event e;
  e.kind = vgpu::profiling::EventKind::Memory;
  e.op = op;
  e.start_ns = e.end_ns = vgpu::profiling::host_ns();
  e.device = static_cast<uint32_t>(device);
  e.correlation = vgpu::profiling::work_correlation();
  e.process_id = static_cast<uint32_t>(::getpid());
  e.address = reinterpret_cast<uint64_t>(ptr);
  e.bytes = bytes;
  e.src_kind = kind;
  e.async = async;
  e.stream = reinterpret_cast<uint64_t>(stream);
  if (pool) {
    e.pool_handle = reinterpret_cast<uint64_t>(pool);
    e.pool_size = pool->prof_size;
    e.pool_threshold = pool->threshold;
    e.pool_utilized = pool_used;
  }
  vgpu::profiling::record(std::move(e));
}

// The size of a device allocation, for the record of its release.
static uint64_t device_allocation_size(State& s, const void* ptr);

static cudaError_t cudaMalloc_body(void** ptr, size_t size) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMalloc")) return unsafe_;
  return guard("cudaMalloc", [&](State& s) {
    if (!ptr) return cudaErrorInvalidValue;
    // A zero-byte allocation succeeds and yields no pointer: an RTX 3060 (CUDA 13.0 runtime) answers
    // cudaSuccess with *ptr == NULL, and cudaFree(NULL) is the no-op that frees it. Programs lean on the
    // NULL (Gpufit allocates the buffers it does not use with size 0 and tests them against NULL).
    // It does not count as an allocation for VGPU_FAIL_ALLOC either.
    if (size == 0) {
      *ptr = nullptr;
      return cudaSuccess;
    }
    // Injected failure, if this occurrence was selected. Returns the documented
    // out-of-memory the API is allowed to return at any time, which is the
    // error most callers claim to handle and few ever execute.
    if (vgpu::faults::should_fail(vgpu::faults::Op::Alloc)) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaMalloc: failing this allocation, as VGPU_FAIL_ALLOC "
                             "asked. This is injected, not a real exhaustion\n");
      return cudaErrorMemoryAllocation;
    }
    *ptr = reinterpret_cast<void*>(current(s).memory().alloc(size));
    profile_memory(1, *ptr, size, vgpu::profiling::MemKind::Device, t_current_device);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMalloc(void** ptr, size_t size) {
  return traced_call("cudaMalloc", cudaMalloc_body, ptr, size);
}

static cudaError_t cudaFree_body(void* ptr) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaFree")) return unsafe_;
  return guard("cudaFree", [&](State& s) {
    if (!ptr) return cudaSuccess;  // cudaFree(NULL) is a documented no-op
    // Managed memory frees the same way as device memory from the caller's
    // side, but it is host memory underneath, so it has to leave the device's
    // map before it is released -- otherwise a later kernel could address a
    // pointer this process has given back to the allocator.
    auto mit = s.managed_allocs.find(ptr);
    if (mit != s.managed_allocs.end()) {
      profile_memory(2, ptr, mit->second.size, vgpu::profiling::MemKind::Managed, t_current_device);
      unmap_host_everywhere(s, ptr);
      s.managed_allocs.erase(mit);
      s.managed_advice.erase(ptr);   // its hints go with it
      std::free(ptr);
      return cudaSuccess;
    }
    // An allocation a graph made and did not free itself can be freed from
    // outside, which is what the API documents; one that a free node in its own
    // graph ends belongs to that graph, and freeing it here is refused.
    bool was_graph_alloc = false;
    if (const cudaError_t rc = free_graph_alloc(s, ptr, &was_graph_alloc); was_graph_alloc)
      return rc;
    // A block a kernel's malloc() handed out is the device heap's: the host
    // may not free it (the card returns InvalidValue and leaves it live).
    if (owner_memory(s, ptr).heap_contains(reinterpret_cast<uint64_t>(ptr))) return cudaErrorInvalidValue;
    const uint64_t bytes = device_allocation_size(s, ptr);
    owner_memory(s, ptr).free(reinterpret_cast<uint64_t>(ptr));
    profile_memory(2, ptr, bytes, vgpu::profiling::MemKind::Device, t_current_device);
    return cudaSuccess;
  });
}

static uint64_t device_allocation_size(State& s, const void* ptr) {
  uint64_t base = 0, size = 0;
  return owner_memory(s, ptr).find_allocation(reinterpret_cast<uint64_t>(ptr), &base, &size) ? size : 0;
}

VGPU_EXPORT cudaError_t cudaFree(void* ptr) {
  async_wait_deferred();   // copies and kernels queued behind a host function first, as the card synchronises
  return traced_call("cudaFree", cudaFree_body, ptr);
}

// What a profiler calls each end of a copy.
static vgpu::profiling::MemKind profiled_memory_kind(State& s, const void* p, bool device) {
  using vgpu::profiling::MemKind;
  if (device) return MemKind::Device;
  if (find_range(s.managed_allocs, p) != s.managed_allocs.end()) return MemKind::Managed;
  if (find_range(pinned(s), p) != pinned(s).end() ||
      find_range(registered(s), p) != registered(s).end())
    return MemKind::Pinned;
  return MemKind::Pageable;
}

constexpr size_t kD2dFrameBytes = 16384;

static cudaError_t cudaMemcpy_body(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);   // behind queued host functions (also for the Async forms)
  return guard("cudaMemcpy", [&](State& s) {
    if (vgpu::faults::should_fail(vgpu::faults::Op::Memcpy)) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaMemcpy: failing this copy, as VGPU_FAIL_MEMCPY asked. "
                             "This is injected, not a real failure\n");
      return cudaErrorInvalidValue;
    }
    // Nothing to copy is a success whatever the pointers and the kind say --
    // null, host, device, or the wrong direction: an RTX 3060 returns
    // cudaSuccess for every zero-byte cudaMemcpy. CUTLASS relies on it, copying
    // empty tensors (null pointers) as device-to-device when a
    // std::vector<HostTensor> reallocates.
    if (count == 0) return cudaSuccess;
    // A kind that is none of the five is cudaErrorInvalidMemcpyDirection (an RTX 3060, for cudaMemcpy, the
    // Async form, and the 2D and 3D copies that come here row by row), not an invalid value.
    if (static_cast<unsigned>(enum_value(kind)) > static_cast<unsigned>(cudaMemcpyDefault))
      return cudaErrorInvalidMemcpyDirection;
    auto _t0 = std::chrono::steady_clock::now();
    bool dd = is_device_ptr(dst), sd = is_device_ptr(src);
    // Under unified addressing a device pointer names its own device, so each
    // side is resolved against the device that owns it rather than against
    // whichever device happens to be current. Without this a
    // cudaMemcpyDeviceToDevice between two devices reads the current device's
    // memory at the same numeric address -- silently, and with the wrong bytes.
    vgpu::MemoryManager& dmm = dd ? owner_memory(s, dst) : current(s).memory();
    vgpu::MemoryManager& smm = sd ? owner_memory(s, src) : current(s).memory();
    // Under unified addressing the kind is checked, then the pointers decide.
    // A side the kind calls device memory must be memory CUDA owns (a device,
    // managed or pinned allocation), or the copy is refused; a side it calls
    // host memory may turn out to be a device
    // allocation, and is then copied as one. That is what the hardware does
    // (an RTX 3060: cudaMemcpyHostToDevice from a device pointer copies the
    // right bytes; cudaMemcpyDeviceToHost from a host pointer is an invalid
    // value). GPUJPEG's encoder passes device memory as "host" on purpose.
    if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToHost ||
        kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyHostToHost) {
      const bool dst_device = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice;
      const bool src_device = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
      if ((dst_device && !copyable_as_device(s, dst)) ||
          (src_device && !copyable_as_device(s, src)))
        return cudaErrorInvalidValue;
      kind = cudaMemcpyDefault;
    }
    if (kind == cudaMemcpyDefault) kind = dd && sd ? cudaMemcpyDeviceToDevice
                                          : dd      ? cudaMemcpyHostToDevice
                                          : sd      ? cudaMemcpyDeviceToHost
                                                    : cudaMemcpyHostToHost;
    // Memory registered read-only is not a destination for a copy: an RTX 3060 answers
    // cudaErrorInvalidValue and leaves it untouched.
    if ((kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyHostToHost) &&
        in_read_only_registration(s, dst, count))
      return cudaErrorInvalidValue;
    switch (kind) {
      case cudaMemcpyHostToDevice:
        if (vgpu::hostgpu::r29thin::write_direct(&dmm, reinterpret_cast<uint64_t>(dst), src, count)) break;   // (round 29 part C: on the card, in its order)
        if (vgpu::hostgpu::r30load::write(&dmm, reinterpret_cast<uint64_t>(dst), src, count)) break;   // (round 30 part E: a large copy straight to the card, or by several threads)
        dmm.write(reinterpret_cast<uint64_t>(dst), src, count);
        break;
      case cudaMemcpyDeviceToHost:
        if (vgpu::hostgpu::r28pf::read_direct(&smm, reinterpret_cast<uint64_t>(src), dst, count)) break;   // (round 28 part AA: the card's own bytes, one copy)
        smm.read(reinterpret_cast<uint64_t>(src), dst, count);
        break;
      case cudaMemcpyDeviceToDevice: {
        // (round 28 part Z, patch 0082: two devices' memory, VGPU_HOST_GPU_MULTI2=1: card to card when the source is on its card)
        if (&smm != &dmm && vgpu::hostgpu::r28multi2_copy(smm, dmm, reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), count)) break;
        if (&smm == &dmm && vgpu::hostgpu::r29thin::copy_direct(&dmm, reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), count)) break;   // (round 29 part C)
        if (vgpu::hostgpu::r36sk::process_on() && &smm == &dmm && &dmm == &current(s).memory() &&   // (round 36 part W7, patch 0186)
            vgpu::hostgpu::r36sk::copy_wanted(reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), count)) {
          vgpu::hostgpu::Lib2Call c;
          c.family = vgpu::hostgpu::kL2Sparse;
          c.op = vgpu::hostgpu::kL2SpKeep;
          c.sk.step = vgpu::hostgpu::r36sk::kCopy;
          c.must = true;   // (asked only while the card holds the source)
          c.regions.resize(2);
          c.regions[0].addr = reinterpret_cast<uint64_t>(src);
          c.regions[1].addr = reinterpret_cast<uint64_t>(dst);
          c.regions[0].col_bytes = c.regions[1].col_bytes = count;
          c.regions[1].read = false;
          c.regions[1].write = true;
          if (current(s).lib2_call(c) == 1) break;
        }
        // A large copy between ordinary allocations goes chunk to chunk (MemoryManager::copy_to), with no buffer.
        // Otherwise through a buffer, so an overlapping copy reads all of the source first. Small copies use the frame
        // (no allocation, no zero-fill: the read fills every byte); a large one allocates uninitialised.
        if (count > kD2dFrameBytes &&
            smm.copy_to(dmm, reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), count))
          break;
        uint8_t small[kD2dFrameBytes];
        std::unique_ptr<uint8_t[]> big;
        uint8_t* tmp = small;
        if (count > sizeof small) {
          big.reset(new uint8_t[count]);
          tmp = big.get();
        }
        smm.read(reinterpret_cast<uint64_t>(src), tmp, count);
        dmm.write(reinterpret_cast<uint64_t>(dst), tmp, count);
        break;
      }
      case cudaMemcpyHostToHost:
        std::memcpy(dst, src, count);
        break;
      default:
        return cudaErrorInvalidValue;
    }
    const auto _t1 = std::chrono::steady_clock::now();
    current(s).note_transfer(count, std::chrono::duration<double>(_t1 - _t0).count(),
                             std::chrono::duration_cast<std::chrono::nanoseconds>(_t1.time_since_epoch()).count());
    if (kind == cudaMemcpyDeviceToDevice && dd && sd) count_peer_copy(s, device_of_address(src), device_of_address(dst), count);
    if (vgpu::profiling::enabled() && kind == cudaMemcpyDeviceToDevice && dd && sd &&
        device_of_address(src) != device_of_address(dst)) {
      const uint64_t end_ns = vgpu::profiling::now_ns();
      profile_cross_device_copy(s, count, device_of_address(src), device_of_address(dst), t_stream_ctx.async,
                                t_stream_ctx.stream,
                                end_ns - static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                   _t1 - _t0).count()),
                                end_ns);
    } else if (vgpu::profiling::enabled()) {
      vgpu::profiling::Event ev;
      ev.kind = vgpu::profiling::EventKind::Memcpy;
      // The transfer's own clock, so a copy and the kernel beside it line up on
      // one timeline rather than two.
      ev.end_ns = vgpu::profiling::now_ns();
      ev.start_ns = ev.end_ns - static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        _t1 - _t0).count());
      ev.device = static_cast<uint32_t>(t_current_device);
      ev.correlation = vgpu::profiling::work_correlation();
      ev.bytes = count;
      ev.copy_kind = static_cast<uint32_t>(kind);
      ev.stream = reinterpret_cast<uint64_t>(t_stream_ctx.stream);
      ev.async = t_stream_ctx.async;
      ev.src_kind = profiled_memory_kind(s, src, sd);
      ev.dst_kind = profiled_memory_kind(s, dst, dd);
      vgpu::profiling::record(std::move(ev));
    }
    return cudaSuccess;
  });
}

// CPU turbo (patch 0024, docs/ergo-mt.md): a host-computed library call reads an operand where it lies in device memory instead of copying
// it out with cudaMemcpy. `use` is called once, with the pieces of [src, src + len) (MemoryManager::view_run), under the API lock a
// cudaMemcpy of the range would hold while it copied, so the allocation cannot be freed under the reader; it may read the pieces from
// other threads of its own but must not call the runtime. Returns false, `use` not called, wherever the view is declined (view_run) or
// the call would not have been served; the caller then makes the cudaMemcpy it would have made, and meets any error there. It stands in
// for a copy the caller makes silenced (vgpu::profiling::Silence), and like the copy it waits for the work queued before it.
bool vgpu_turbo_with_device_view_v1(const void* src, size_t len, void (*use)(void* ctx, const vgpu::MemoryManager::ViewPiece* pieces, size_t count), void* ctx) {
  if (!src || !len || !use || !is_device_ptr(src)) return false;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);
  bool used = false;
  const cudaError_t rc = guard("cudaMemcpy", [&](State& s) {
    std::vector<vgpu::MemoryManager::ViewPiece> pieces;
    if (owner_memory(s, src).view_run(reinterpret_cast<uint64_t>(src), len, &pieces)) {
      use(ctx, pieces.data(), pieces.size());
      used = true;
    }
    return cudaSuccess;
  });
  return rc == cudaSuccess && used;
}

VGPU_EXPORT cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy", cudaMemcpy_body, dst, src, count, kind);
}

static cudaError_t cudaMemcpyAsync_body(void* dst, const void* src, size_t count,
                                        cudaMemcpyKind kind, cudaStream_t stream) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (count != 0 && capture_invalidated(stream)) return cudaErrorStreamCaptureInvalidated;
  // A kind the card refuses is answered as cudaMemcpy answers it (nothing to copy is a success); the capture,
  // the queue and a call to cudaMemcpy would each load the out-of-range enum again (UBSan).
  if (!copy_kind_known(kind)) return count == 0 ? cudaSuccess : cudaErrorInvalidMemcpyDirection;
  if (vgpu_record_memcpy_if_capturing(dst, src, count, kind, stream)) return cudaSuccess;
  // Behind a host function that has not finished: queued after it, and the call returns (#634).
  if (async_defer(
          stream, [&](State& s) { return count == 0 || stream_ordered_copy(s, dst, count, src, count, kind); },
          [=] {
            StreamContextScope in_stream(stream);
            return cudaMemcpy(dst, src, count, kind);
          }))
    return cudaSuccess;
  StreamContextScope in_stream(stream);
  return cudaMemcpy(dst, src, count, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                        cudaMemcpyKind kind, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyAsync", cudaMemcpyAsync_body, dst, src, count, kind, stream);
}

// Pitched allocations. Image code -- NPP included -- allocates rows padded to
// an alignment and then copies rectangles rather than runs, so these are not
// optional for anything that handles pictures.
static cudaError_t cudaMallocPitch_body(void** ptr, size_t* pitch, size_t width, size_t height) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocPitch")) return unsafe_;
  return guard("cudaMallocPitch", [&](State& s) {
    if (!ptr || !pitch) return cudaErrorInvalidValue;
    if (width == 0 || height == 0) {
      *ptr = nullptr;
      *pitch = 0;
      return cudaSuccess;
    }
    // 512 bytes is the alignment CUDA documents for pitched allocations and the
    // one NPP's own allocators assume.
    *pitch = (width + 511) / 512 * 512;
    *ptr = reinterpret_cast<void*>(current(s).memory().alloc(*pitch * height));
    profile_memory(1, *ptr, *pitch * height, vgpu::profiling::MemKind::Device, t_current_device);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
  return traced_call("cudaMallocPitch", cudaMallocPitch_body, ptr, pitch, width, height);
}

// A pitched 3D box: height x depth rows of the pitch cudaMallocPitch picks for
// the width (in bytes), as the pitched pointer the 3D copies take.
static cudaError_t cudaMalloc3D_traced(cudaPitchedPtr* out, cudaExtent extent) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMalloc3D")) return unsafe_;
  if (!out) return cudaErrorInvalidValue;
  size_t pitch = 0;
  void* p = nullptr;
  const cudaError_t e = cudaMallocPitch(&p, &pitch, extent.width, extent.height * extent.depth);
  if (e != cudaSuccess) return e;
  out->ptr = p;
  out->pitch = pitch;
  out->xsize = extent.width;
  out->ysize = extent.height;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMalloc3D(cudaPitchedPtr* out, cudaExtent extent) {
  return traced_call("cudaMalloc3D", cudaMalloc3D_traced, out, extent);
}

// The pitches of a 2D copy, as an RTX 3060 checks them. A row wider than either pitch would overlap the next, and is
// cudaErrorInvalidPitchValue. A single row has no next: there a pitch of 0 is accepted (the copy is one run), and only
// a pitch that is set and narrower than the row is refused, as an invalid value.
static cudaError_t copy2d_pitch_error(size_t dpitch, size_t spitch, size_t width, size_t height) {
  if (height == 1)
    return (dpitch != 0 && width > dpitch) || (spitch != 0 && width > spitch) ? cudaErrorInvalidValue : cudaSuccess;
  return width > dpitch || width > spitch ? cudaErrorInvalidPitchValue : cudaSuccess;
}

static cudaError_t cudaMemcpy2D_body(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  if (!dst || !src) return cudaErrorInvalidValue;
  if (const cudaError_t e = copy2d_pitch_error(dpitch, spitch, width, height)) return e;
  // A rectangle is a run of rows; each row goes through the same path as a
  // linear copy, so the owning-device resolution applies to it too.
  for (size_t y = 0; y < height; ++y) {
    const cudaError_t e =
        cudaMemcpy(static_cast<char*>(dst) + y * dpitch,
                   static_cast<const char*>(src) + y * spitch, width, kind);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2D", cudaMemcpy2D_body, dst, dpitch, src, spitch, width, height, kind);
}
static cudaError_t cudaMemcpy2DAsync_body(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, cudaMemcpyKind kind,
                                          cudaStream_t stream) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // On a capturing stream: one copy node with the rectangle's shape, as CUDA
  // records it, rather than a copy done now and absent from every replay.
  if (width != 0 && height != 0 && capture_active(stream)) {
    if (!dst || !src) return cudaErrorInvalidValue;
    if (const cudaError_t e = copy2d_pitch_error(dpitch, spitch, width, height)) return e;
    cudaMemcpy3DParms p{};
    p.srcPtr = cudaPitchedPtr{const_cast<void*>(src), spitch, width, height};
    p.dstPtr = cudaPitchedPtr{dst, dpitch, width, height};
    p.extent = cudaExtent{width, height, 1};
    p.kind = kind;
    cudaError_t rc = cudaSuccess;
    vgpu_record_copy_if_capturing(p, stream, &rc);
    return rc;
  }
  if (width == 0 || height == 0) return cudaSuccess;
  // Behind a host function that has not finished: queued after it (#634). Each row is a copy on this stream.
  if (dst && src && copy2d_pitch_error(dpitch, spitch, width, height) == cudaSuccess &&
      async_defer(
          stream,
          [&](State& s) {
            return stream_ordered_copy(s, dst, (height - 1) * dpitch + width, src, (height - 1) * spitch + width, kind);
          },
          [=] {
            StreamContextScope in_stream(stream);
            return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
          }))
    return cudaSuccess;
  async_order(stream);   // the stream's own order, not the legacy default stream's that cudaMemcpy2D follows
  OrderedScope ordered;
  return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, cudaMemcpyKind kind,
                                          cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DAsync", cudaMemcpy2DAsync_body, dst, dpitch, src, spitch, width, height, kind, stream);
}


static cudaError_t cudaMemset_body(void* dst, int value, size_t count) {
  if (count != 0) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  async_order(t_stream_ctx.async ? t_stream_ctx.stream : nullptr);
  return guard("cudaMemset", [&](State& s) {
    if (count == 0) return cudaSuccess;  // even for a null pointer, as on hardware
    const uint64_t t0 = vgpu::profiling::enabled() ? vgpu::profiling::now_ns() : 0;
    // A fill is work for a profiler once it has been done.
    auto recorded = [&]() {
      if (!vgpu::profiling::enabled()) return;
      vgpu::profiling::Event ev;
      ev.kind = vgpu::profiling::EventKind::Memset;
      ev.start_ns = t0;
      ev.end_ns = vgpu::profiling::now_ns();
      ev.device = static_cast<uint32_t>(t_current_device);
      ev.correlation = vgpu::profiling::work_correlation();
      ev.stream = reinterpret_cast<uint64_t>(t_stream_ctx.stream);
      ev.async = t_stream_ctx.async;
      ev.bytes = count;
      ev.value = static_cast<uint32_t>(static_cast<uint8_t>(value));
      ev.dst_kind = profiled_memory_kind(s, dst, is_device_ptr(dst));
      vgpu::profiling::record(std::move(ev));
    };
    // Managed and pinned memory are filled like device memory, as an RTX 3060
    // fills them (NanoVDB zeroes a managed grid buffer this way); here they
    // are host addresses. cudaHostRegister'd memory is refused, as CUDA
    // refuses it: it is mapped for the device, and the core's fill now
    // reaches host mappings (HIP fills its pinned and signal memory that way),
    // so the refusal has to be said here. Pageable memory falls through to
    // the device fill, which refuses it.
    if (!is_device_ptr(dst)) {
      if (find_range(registered(s), dst) != registered(s).end()) return cudaErrorInvalidValue;
      for (auto* ranges : {&s.managed_allocs, &pinned(s)}) {
        auto it = find_range(*ranges, dst);
        if (it == ranges->end()) continue;
        const size_t off = static_cast<size_t>(static_cast<char*>(dst) - static_cast<char*>(it->first));
        if (count > it->second.size - off) return cudaErrorInvalidValue;
        std::memset(dst, value, count);
        recorded();
        return cudaSuccess;
      }
    }
    const uint8_t byte = static_cast<uint8_t>(value);
    vgpu::MemoryManager& mm = owner_memory(s, dst);
    if (!vgpu::hostgpu::r36cm::fill_direct(&mm, reinterpret_cast<uint64_t>(dst), &byte, 1, count))   // (round 36 part V7, patch 0185: on the card, in its order)
      mm.fill(reinterpret_cast<uint64_t>(dst), &byte, 1, count);
    recorded();
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemset(void* dst, int value, size_t count) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemset", cudaMemset_body, dst, value, count);
}
static cudaError_t cudaMemsetAsync_body(void* dst, int value, size_t count, cudaStream_t stream) {
  if (count != 0) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (count != 0 && capture_invalidated(stream)) return cudaErrorStreamCaptureInvalidated;
  if (vgpu_record_memset_if_capturing(dst, value, count, stream)) return cudaSuccess;
  // Behind a host function that has not finished: queued after it (#634). Registered memory is refused by the fill.
  if (async_defer(
          stream, [&](State& s) { return count == 0 || stream_ordered_span(s, dst, count, false); },
          [=] {
            StreamContextScope in_stream(stream);
            return cudaMemset(dst, value, count);
          }))
    return cudaSuccess;
  StreamContextScope in_stream(stream);
  return cudaMemset(dst, value, count);
}

VGPU_EXPORT cudaError_t cudaMemsetAsync(void* dst, int value, size_t count, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemsetAsync", cudaMemsetAsync_body, dst, value, count, stream);
}
static cudaError_t cudaMemset2D_body(void* dst, size_t pitch, int value, size_t width,
                                     size_t height) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  if (!dst) return cudaErrorInvalidValue;
  // Rows narrower than the pitch would overlap: an RTX 3060 refuses the fill (cudaErrorInvalidValue) and writes
  // nothing. A single row is a fill of its own, whatever the pitch says.
  if (height > 1 && width > pitch) return cudaErrorInvalidValue;
  for (size_t y = 0; y < height; ++y) {
    const cudaError_t e = cudaMemset(static_cast<char*>(dst) + y * pitch, value, width);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemset2D(void* dst, size_t pitch, int value, size_t width,
                                     size_t height) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemset2D", cudaMemset2D_body, dst, pitch, value, width, height);
}
static cudaError_t cudaMemset2DAsync_body(void* dst, size_t pitch, int value, size_t width,
                                          size_t height, cudaStream_t stream) {
  if (width != 0 && height != 0) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (width != 0 && height != 0 && capture_active(stream)) {
    if (!dst) return cudaErrorInvalidValue;
    if (height > 1 && width > pitch) return cudaErrorInvalidValue;
    cudaMemsetParams p{};
    p.dst = dst;
    p.pitch = pitch;
    p.value = static_cast<unsigned>(value);
    p.elementSize = 1;
    p.width = width;
    p.height = height;
    cudaError_t rc = cudaSuccess;
    vgpu_record_fill_if_capturing(p, stream, &rc);
    return rc;
  }
  if (width == 0 || height == 0) return cudaSuccess;
  // Behind a host function that has not finished: queued after it (#634).
  if (dst && (height == 1 || width <= pitch) &&
      async_defer(
          stream, [&](State& s) { return stream_ordered_span(s, dst, (height - 1) * pitch + width, false); },
          [=] {
            StreamContextScope in_stream(stream);
            return cudaMemset2D(dst, pitch, value, width, height);
          }))
    return cudaSuccess;
  async_order(stream);   // the stream's own order, not the legacy default stream's that cudaMemset2D follows
  OrderedScope ordered;
  return cudaMemset2D(dst, pitch, value, width, height);
}

VGPU_EXPORT cudaError_t cudaMemset2DAsync(void* dst, size_t pitch, int value, size_t width,
                                          size_t height, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemset2DAsync", cudaMemset2DAsync_body, dst, pitch, value, width, height, stream);
}

// cudaMemset3D: `extent.depth` slices of `extent.height` rows of `extent.width`
// bytes, rows `pitch` apart and slices `pitch * ysize` apart (the pitched
// pointer's own ysize, the height of each 2D slice in rows). A box that does
// not fit in its pitch or slice would write over its own neighbours, so it is
// refused before anything is written.
namespace {
cudaError_t check_box(const cudaPitchedPtr& p, const cudaExtent& e) {
  if (!p.ptr) return cudaErrorInvalidValue;
  if (e.width > p.pitch) return cudaErrorInvalidValue;
  if (e.depth > 1 && e.height > p.ysize) return cudaErrorInvalidValue;
  return cudaSuccess;
}
}  // namespace
static cudaError_t cudaMemset3D_traced(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent) {
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) return cudaSuccess;
  if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  if (const cudaError_t e = check_box(pitchedDevPtr, extent); e != cudaSuccess) return e;
  for (size_t z = 0; z < extent.depth; ++z) {
    char* slice = static_cast<char*>(pitchedDevPtr.ptr) + z * pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    const cudaError_t e = cudaMemset2D(slice, pitchedDevPtr.pitch, value, extent.width, extent.height);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemset3D(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemset3D", cudaMemset3D_traced, pitchedDevPtr, value, extent);
}
// Captured, each slice is a 2D memset node in the stream's chain.
static cudaError_t cudaMemset3DAsync_traced(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent, cudaStream_t stream) {
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) return cudaSuccess;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (const cudaError_t e = check_box(pitchedDevPtr, extent); e != cudaSuccess) return e;
  for (size_t z = 0; z < extent.depth; ++z) {
    char* slice = static_cast<char*>(pitchedDevPtr.ptr) + z * pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    const cudaError_t e =
        cudaMemset2DAsync(slice, pitchedDevPtr.pitch, value, extent.width, extent.height, stream);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemset3DAsync(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemset3DAsync", cudaMemset3DAsync_traced, pitchedDevPtr, value, extent, stream);
}


static cudaError_t cudaMallocHost_body(void** ptr, size_t size) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocHost")) return unsafe_;
  return guard("cudaMallocHost", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    if (size == 0) {   // as cudaMalloc: success and no pointer (an RTX 3060)
      *ptr = nullptr;
      return cudaSuccess;
    }
    const size_t n = size;
    void* p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    if (!p) return cudaErrorMemoryAllocation;
    pinned(s)[p] = HostRange{n, t_current_device};
    // Pinned memory is device-addressable under unified addressing, at its
    // host address; see cudaHostGetDevicePointer.
    map_host_everywhere(s, p, n);
    *ptr = p;
    vgpu::hostgpu::r38sb::host_made(p, n);   // (round 38 part S, patch 0229: VGPU_HOST_GPU_PINREAD)
    profile_memory(1, p, n, vgpu::profiling::MemKind::Pinned, t_current_device);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMallocHost(void** ptr, size_t size) {
  return traced_call("cudaMallocHost", cudaMallocHost_body, ptr, size);
}
// The flags are kept for cudaHostGetFlags. Every pinned buffer is mapped and
// portable here, whatever they say.
static cudaError_t cudaHostAlloc_body(void** ptr, size_t size, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaHostAlloc")) return unsafe_;
  // Portable, Mapped and WriteCombined are the flags there are; any other bit is an invalid value and allocates
  // nothing (an RTX 3060). A zero-byte request still succeeds first, whatever the flags.
  if (ptr && size != 0 &&
      (flags & ~static_cast<unsigned>(cudaHostAllocPortable | cudaHostAllocMapped | cudaHostAllocWriteCombined)))
    return cudaErrorInvalidValue;
  const cudaError_t e = cudaMallocHost(ptr, size);
  if (e != cudaSuccess || !*ptr) return e;   // a zero-byte request has no pointer to flag
  return guard("cudaHostAlloc", [&](State& s) {
    pinned(s)[*ptr].flags = flags;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
  return traced_call("cudaHostAlloc", cudaHostAlloc_body, ptr, size, flags);
}
static cudaError_t cudaFreeHost_body(void* ptr) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaFreeHost")) return unsafe_;
  return guard("cudaFreeHost", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaSuccess;
    // Only a base pointer this runtime handed out, and only once. Anything
    // else used to go straight to free(): a malloc'd pointer aborted inside
    // glibc, a device pointer segfaulted, and a second free corrupted the heap.
    auto it = pinned(s).find(ptr);
    if (it == pinned(s).end()) {
      if (!quiet())
        std::fprintf(stderr,
                     "[vgpu] cudaFreeHost: %p was not returned by cudaMallocHost or cudaHostAlloc, "
                     "or has already been freed\n",
                     ptr);
      return cudaErrorInvalidValue;
    }
    profile_memory(2, ptr, it->second.size, vgpu::profiling::MemKind::Pinned, t_current_device);
    unmap_host_everywhere(s, ptr);
    pinned(s).erase(it);
    vgpu::hostgpu::r38sb::host_freeing(ptr);   // (round 38 part S, patch 0229)
    std::free(ptr);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFreeHost(void* ptr) {
  async_wait_deferred();   // copies and kernels queued behind a host function first, as the card synchronises
  return traced_call("cudaFreeHost", cudaFreeHost_body, ptr);
}
static cudaError_t cudaMemcpyPeerAsync_body(void* dst, int dstDevice, const void* src,
                                            int srcDevice, size_t count, cudaStream_t stream) {
  if (count != 0) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // Captured, a peer copy is a copy node between the two devices' addresses:
  // each side's device is found from its address when the graph runs.
  if (count != 0 && capture_active(stream)) {
    if (!dst || !src) return cudaErrorInvalidValue;
    cudaError_t rc = cudaSuccess;
    vgpu_record_copy_if_capturing(linear_copy(dst, src, count, cudaMemcpyDefault), stream, &rc);
    return rc;
  }
  // Behind a host function that has not finished: queued after it (#634).
  if (async_defer(
          stream,
          [&](State& s) {
            return count == 0 || (is_device_ptr(dst) && is_device_ptr(src) && stream_ordered_span(s, dst, count, false) &&
                                  stream_ordered_span(s, src, count, false));
          },
          [=] {
            StreamContextScope on_stream(stream);
            return cudaMemcpyPeer(dst, dstDevice, src, srcDevice, count);
          }))
    return cudaSuccess;
  StreamContextScope on_stream(stream);   // the record of the copy names the stream it was issued on
  return cudaMemcpyPeer(dst, dstDevice, src, srcDevice, count);
}

VGPU_EXPORT cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src,
                                            int srcDevice, size_t count, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyPeerAsync", cudaMemcpyPeerAsync_body, dst, dstDevice, src, srcDevice, count, stream);
}

// A 3D copy between devices' linear, pitched memory: each row of the extent
// (width bytes) from its place in the source to its place in the destination,
// through the peer copy. With an array on either side it is the box
// cudaMemcpy3D copies -- the extent's width and the array side's x counting
// elements, as on the card -- since an array's memory names its own device
// the way a pointer does.
static cudaError_t cudaMemcpy3DPeer_traced(const cudaMemcpy3DPeerParms* p) {
  if (!p) return cudaErrorInvalidValue;
  if (p->extent.width && p->extent.height && p->extent.depth) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  if (p->srcArray || p->dstArray) {
    int count = 0;
    if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess) return e;
    if (p->srcDevice < 0 || p->srcDevice >= count || p->dstDevice < 0 || p->dstDevice >= count)
      return cudaErrorInvalidDevice;
    cudaMemcpy3DParms c{};
    c.srcArray = p->srcArray;
    c.srcPos = p->srcPos;
    c.srcPtr = p->srcPtr;
    c.dstArray = p->dstArray;
    c.dstPos = p->dstPos;
    c.dstPtr = p->dstPtr;
    c.extent = p->extent;
    c.kind = cudaMemcpyDeviceToDevice;
    return cudaMemcpy3D(&c);
  }
  const cudaPitchedPtr& sp = p->srcPtr;
  const cudaPitchedPtr& dp = p->dstPtr;
  if (!sp.ptr || !dp.ptr || p->extent.width > sp.pitch || p->extent.width > dp.pitch)
    return cudaErrorInvalidValue;
  const size_t src_slice = sp.pitch * sp.ysize, dst_slice = dp.pitch * dp.ysize;
  for (size_t z = 0; z < p->extent.depth; ++z)
    for (size_t y = 0; y < p->extent.height; ++y) {
      const char* s = static_cast<const char*>(sp.ptr) + (p->srcPos.z + z) * src_slice +
                      (p->srcPos.y + y) * sp.pitch + p->srcPos.x;
      char* d = static_cast<char*>(dp.ptr) + (p->dstPos.z + z) * dst_slice + (p->dstPos.y + y) * dp.pitch +
                p->dstPos.x;
      const cudaError_t e = cudaMemcpyPeer(d, p->dstDevice, s, p->srcDevice, p->extent.width);
      if (e != cudaSuccess) return e;
    }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemcpy3DPeer(const cudaMemcpy3DPeerParms* p) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy3DPeer", cudaMemcpy3DPeer_traced, p);
}
static cudaError_t cudaMemcpy3DPeerAsync_traced(const cudaMemcpy3DPeerParms* p, cudaStream_t stream) {
  if (p && p->extent.width && p->extent.height && p->extent.depth) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (p && capture_active(stream)) {
    cudaMemcpy3DParms c{};
    c.srcArray = p->srcArray;
    c.srcPos = p->srcPos;
    c.srcPtr = p->srcPtr;
    c.dstArray = p->dstArray;
    c.dstPos = p->dstPos;
    c.dstPtr = p->dstPtr;
    c.extent = p->extent;
    c.kind = cudaMemcpyDefault;
    cudaError_t rc = cudaSuccess;
    vgpu_record_copy_if_capturing(c, stream, &rc);
    return rc;
  }
  return cudaMemcpy3DPeer(p);
}

VGPU_EXPORT cudaError_t cudaMemcpy3DPeerAsync(const cudaMemcpy3DPeerParms* p, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy3DPeerAsync", cudaMemcpy3DPeerAsync_traced, p, stream);
}

/* ===================================================================== */
/* Streams and events (synchronous / wall-clock)                         */
/* ===================================================================== */

// ---- streams ----------------------------------------------------------------
//
// Every stream runs on the same synchronous engine, so what a stream is for here
// is identity: which one a capture is recording, and what a program is told
// when it asks about one. Every cudaStreamCreate used to return the same handle
// -- 0x1, which is cudaStreamLegacy -- so two streams compared equal, a capture
// begun on one captured the work sent to every other, and a kernel launched on
// a second stream during a capture never ran: it was recorded into the first
// stream's graph instead. A stream is a record now, and its address is its
// handle.
//
// The default streams have no record: 0 and cudaStreamLegacy are the legacy
// stream, and cudaStreamPerThread is each thread's own. A handle this runtime
// did not create may be a stream the driver API made, which this library cannot
// see, so it is answered the way every stream here behaves -- the defaults --
// rather than refused.
struct RtStream {
  unsigned flags = cudaStreamDefault;
  int priority = 0;
  int device = 0;
  unsigned long long id = 0;
  // Attributes a program set on the stream. Access-policy windows and memory
  // synchronisation domains are performance policy for hardware this does not
  // model, and a set attribute reads back as what was set, which is the
  // contract; the priority attribute is the stream's priority.
  std::map<int, cudaStreamAttrValue> attrs;
};

std::mutex g_stream_mu;
std::unordered_map<void*, std::unique_ptr<RtStream>> g_streams;
// Ids are never reused, and start well above any small integer so an id cannot
// be mistaken for the handle of a stream the driver API made.
std::atomic<unsigned long long> g_next_stream_id{1ull << 32};
constexpr unsigned long long kLegacyStreamId = 1;

bool is_default_stream(cudaStream_t s) {
  return s == nullptr || s == cudaStreamLegacy || s == cudaStreamPerThread;
}

// The record for a stream this runtime created, or nullptr. Caller holds
// g_stream_mu.
RtStream* stream_record(cudaStream_t s) {
  const auto it = g_streams.find(static_cast<void*>(s));
  return it == g_streams.end() ? nullptr : it->second.get();
}

// Each thread's per-thread default stream is its own stream, so it has its own
// id, taken the first time the thread asks.
unsigned long long per_thread_stream_id() {
  thread_local unsigned long long id = g_next_stream_id.fetch_add(1);
  return id;
}

// Priorities are clamped to the device's range, as CUDA documents. The range
// here is a single level, so every stream gets it.
int clamp_priority(int p) {
  int least = 0, greatest = 0;
  cudaDeviceGetStreamPriorityRange(&least, &greatest);
  return std::min(std::max(p, greatest), least);
}

static std::vector<void*> streams_of_device(int device) {
  std::vector<void*> out;
  {
    std::lock_guard<std::mutex> lock(g_stream_mu);
    for (const auto& kv : g_streams)
      if (kv.second->device == device) out.push_back(kv.first);
  }
  std::sort(out.begin(), out.end());
  return out;
}

cudaError_t create_stream(cudaStream_t* out, unsigned flags, int priority) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (!out) return cudaErrorInvalidValue;
  if (flags & ~static_cast<unsigned>(cudaStreamNonBlocking)) return cudaErrorInvalidValue;
  auto rec = std::make_unique<RtStream>();
  rec->flags = flags;
  rec->priority = clamp_priority(priority);
  rec->device = t_current_device;
  rec->id = g_next_stream_id.fetch_add(1);
  void* handle = rec.get();
  {
    std::lock_guard<std::mutex> lock(g_stream_mu);
    g_streams[handle] = std::move(rec);
  }
  *out = static_cast<cudaStream_t>(handle);
  if (vgpu::profiling::enabled()) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::Stream;
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.start_ns = ev.end_ns = vgpu::profiling::now_ns();
    ev.correlation = vgpu::profiling::work_correlation();
    ev.handle = reinterpret_cast<uint64_t>(handle);
    ev.flags = flags;
    ev.priority = priority;
    vgpu::profiling::record(std::move(ev));
  }
  vgpu::profiling::notify_resource(vgpu::profiling::Resource::StreamCreated,
                                   reinterpret_cast<uint64_t>(handle),
                                   static_cast<uint32_t>(t_current_device));
  return cudaSuccess;
}

static cudaError_t cudaStreamCreate_body(cudaStream_t* s) {
  return create_stream(s, cudaStreamDefault, 0);
}

VGPU_EXPORT cudaError_t cudaStreamCreate(cudaStream_t* s) {
  return traced_call("cudaStreamCreate", cudaStreamCreate_body, s);
}
static cudaError_t cudaStreamCreateWithFlags_body(cudaStream_t* s, unsigned int flags) {
  return create_stream(s, flags, 0);
}

VGPU_EXPORT cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags) {
  return traced_call("cudaStreamCreateWithFlags", cudaStreamCreateWithFlags_body, s, flags);
}

static cudaError_t cudaStreamGetFlags_traced(cudaStream_t stream, unsigned int* flags) {
  if (!flags) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  const RtStream* r = stream_record(stream);
  *flags = r ? r->flags : cudaStreamDefault;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned int* flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetFlags", cudaStreamGetFlags_traced, stream, flags);
}

static cudaError_t cudaStreamGetDevice_traced(cudaStream_t stream, int* device) {
  if (!device) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  const RtStream* r = stream_record(stream);
  // A stream belongs to the device that was current when it was made; the
  // default streams, and streams this runtime did not make, to the current one.
  *device = r ? r->device : t_current_device;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamGetDevice(cudaStream_t stream, int* device) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetDevice", cudaStreamGetDevice_traced, stream, device);
}

static cudaError_t cudaStreamGetId_traced(cudaStream_t stream, unsigned long long* id) {
  if (!id) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (stream == nullptr || stream == cudaStreamLegacy) {
    *id = kLegacyStreamId;
    return cudaSuccess;
  }
  if (stream == cudaStreamPerThread) {
    *id = per_thread_stream_id();
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(g_stream_mu);
  const RtStream* r = stream_record(stream);
  // A stream the driver API made is known here only by its handle, which is
  // unique among live streams and below every id this runtime hands out.
  *id = r ? r->id : reinterpret_cast<uintptr_t>(stream);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamGetId(cudaStream_t stream, unsigned long long* id) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetId", cudaStreamGetId_traced, stream, id);
}

namespace {
bool is_stream_attribute(cudaStreamAttrID a) {
  return a == cudaStreamAttributeAccessPolicyWindow ||
         a == cudaStreamAttributeSynchronizationPolicy ||
         a == cudaStreamAttributeMemSyncDomainMap || a == cudaStreamAttributeMemSyncDomain ||
         a == cudaStreamAttributePriority;
}
// Default streams keep their attributes in records of their own, made the first
// time something is set on them: one for the legacy stream, one per thread for
// the per-thread stream.
RtStream& attribute_record(cudaStream_t s) {  // caller holds g_stream_mu
  if (RtStream* r = stream_record(s)) return *r;
  if (s == cudaStreamPerThread) {
    thread_local RtStream per_thread;
    return per_thread;
  }
  static RtStream legacy;   // the legacy stream, and any stream made elsewhere
  return legacy;
}
}  // namespace

static cudaError_t cudaStreamGetAttribute_traced(cudaStream_t stream, cudaStreamAttrID attr, cudaStreamAttrValue* value) {
  if (!value || !is_stream_attribute(attr)) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  RtStream& r = attribute_record(stream);
  std::memset(value, 0, sizeof *value);
  if (attr == cudaStreamAttributePriority) {
    value->priority = r.priority;
    return cudaSuccess;
  }
  if (const auto it = r.attrs.find(static_cast<int>(attr)); it != r.attrs.end()) *value = it->second;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamGetAttribute(cudaStream_t stream, cudaStreamAttrID attr, cudaStreamAttrValue* value) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetAttribute", cudaStreamGetAttribute_traced, stream, attr, value);
}

static cudaError_t cudaStreamSetAttribute_traced(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
  if (!value || !is_stream_attribute(attr)) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (attr == cudaStreamAttributeAccessPolicyWindow) {
    // A window is at most accessPolicyMaxWindowSize bytes, which is 0 before compute capability 8.0: a T4 refuses a window of any size
    // (cudaErrorInvalidValue), an A10G one a byte over its maximum.
    const cudaError_t fits = guard("cudaStreamSetAttribute", [&](State& s) {
      const vgpu::DeviceProfile& p = s.rt->device(t_current_device).profile();
      return vgpu::nv_limits::window_fits(value->accessPolicyWindow.num_bytes, vgpu::nv_limits::max_access_window(p)) ? cudaSuccess
                                                                                                                      : cudaErrorInvalidValue;
    });
    if (fits != cudaSuccess) return fits;
  }
  {
    std::lock_guard<std::mutex> lock(g_stream_mu);
    RtStream& r = attribute_record(stream);
    if (attr == cudaStreamAttributePriority) r.priority = clamp_priority(value->priority);
    else r.attrs[static_cast<int>(attr)] = *value;
  }
  // A subscriber is told, naming no context (as NVIDIA's does), with the
  // attribute's id and the value the program passed.
  if (vgpu::profiling::hooked() && !vgpu::profiling::silenced()) {
    vgpu::profiling::ResourceInfo info;
    info.what = vgpu::profiling::Resource::StreamAttributeChanged;
    info.handle = reinterpret_cast<uint64_t>(stream);
    info.device = static_cast<uint32_t>(t_current_device);
    info.context = false;
    info.attribute = static_cast<int>(attr);
    info.attribute_value = value;
    vgpu::profiling::notify_resource(info);
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamSetAttribute", cudaStreamSetAttribute_traced, stream, attr, value);
}

static cudaError_t cudaStreamCopyAttributes_traced(cudaStream_t dst, cudaStream_t src) {
  if (const cudaError_t legacy_ = legacy_capture_gate(dst)) return legacy_;
  if (const cudaError_t legacy_ = legacy_capture_gate(src)) return legacy_;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  RtStream& from = attribute_record(src);
  RtStream& to = attribute_record(dst);
  if (&from == &to) return cudaSuccess;
  to.attrs = from.attrs;
  to.priority = from.priority;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamCopyAttributes(cudaStream_t dst, cudaStream_t src) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamCopyAttributes", cudaStreamCopyAttributes_traced, dst, src);
}

/* ---- entry points PyTorch and other frameworks link against ----
 *
 * A framework resolves these at load time, so a missing one stops the import
 * before any kernel runs. Everything here is either a faithful implementation
 * or an honest error: reporting success for something not actually done would
 * make a framework believe it had memory or a capability it does not have.
 */

// Resource limits. Each is kept per device and reads back as what was set,
// after the clamping CUDA documents the driver may do. The heap limit is real:
// it is the size of the heap a kernel's malloc() draws from. The stack and
// printf-buffer sizes are recorded and reported but bound nothing here -- a
// kernel's stack grows as far as it needs, and printf output is written as it
// happens rather than through a buffer that can fill -- so a program that fits
// the hardware's limits runs here too. The device-runtime limits describe
// dynamic parallelism, which is not implemented, and the L2 ones are
// performance hints CUDA itself says may be ignored.
namespace {
// The limit a caller passed, as the integer it is. A program built against a
// newer toolkit can pass a limit this one does not name, and switching on an
// enum holding a value outside its enumerators is undefined behaviour -- which
// UBSan reports -- so the bytes are read as an int and the unknown case is a
// clean cudaErrorUnsupportedLimit.
int limit_id(cudaLimit limit) {
  int id = 0;
  std::memcpy(&id, &limit, sizeof id < sizeof limit ? sizeof id : sizeof limit);
  return id;
}
}  // namespace

// Persisting L2 lines back to normal, and the limit back to the device's default (an A10G: 4325376 after a set, 1179648 after this). There
// is no cache to hold the lines. The card succeeds on every device, the T4 (no persisting L2) too.
static cudaError_t cudaCtxResetPersistingL2Cache_traced() {
  return guard("cudaCtxResetPersistingL2Cache", [&](State& s) {
    s.limits[t_current_device].persisting_l2 = vgpu::nv_limits::kUnset;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaCtxResetPersistingL2Cache() {
  return traced_call("cudaCtxResetPersistingL2Cache", cudaCtxResetPersistingL2Cache_traced);
}

static cudaError_t cudaDeviceSetLimit_traced(cudaLimit limit, size_t value) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaDeviceSetLimit")) return unsafe_;
  const int id = limit_id(limit);
  return guard("cudaDeviceSetLimit", [&](State& s) -> cudaError_t {
    State::DeviceLimits& lim = s.limits[t_current_device];
    switch (id) {
      case cudaLimitStackSize:
        lim.stack = (value + 15) / 16 * 16;   // rounded up to a whole element
        return cudaSuccess;
      case cudaLimitPrintfFifoSize:
        // Not after a kernel that calls printf() has launched, as documented.
        if (lim.printf_used) return cudaErrorInvalidValue;
        lim.printf_fifo = value;
        return cudaSuccess;
      case cudaLimitMallocHeapSize:
        // Not after a kernel that calls malloc() or free() has launched: the
        // heap it drew from is already laid out.
        if (lim.heap_used) return cudaErrorInvalidValue;
        lim.malloc_heap = value;
        return cudaSuccess;
      case cudaLimitDevRuntimeSyncDepth: {
        // Only below compute capability 9.0, and no deeper than 24 levels: a deeper request is cudaErrorInvalidValue and changes
        // nothing (a T4 and an A10G, driver 595.91; the driver API already said so).
        const vgpu::DeviceProfile& p = s.rt->device(t_current_device).profile();
        if (p.cc_major >= 9) return cudaErrorUnsupportedLimit;
        if (value > 24) return cudaErrorInvalidValue;
        lim.sync_depth = value;
        return cudaSuccess;
      }
      case cudaLimitDevRuntimePendingLaunchCount:
        lim.pending_launches = value;
        return cudaSuccess;
      case cudaLimitMaxL2FetchGranularity:
        if (value > 128) return cudaErrorInvalidValue;   // 0 to 128 bytes; more is refused, not clamped (T4, A10G)
        lim.l2_fetch_granularity = value;
        return cudaSuccess;
      case cudaLimitPersistingL2CacheSize: {
        // What the device reports it can set aside (persistingL2CacheMaxSize): more is cudaErrorInvalidValue and changes nothing,
        // less is rounded up to a sixteenth of the L2. A device with none (before compute capability 8.0) has no such limit.
        const vgpu::DeviceProfile& p = s.rt->device(t_current_device).profile();
        if (!vgpu::nv_limits::persisting_supported(p)) return cudaErrorUnsupportedLimit;
        size_t v = 0;
        if (vgpu::nv_limits::set_persisting(p, value, &v) != vgpu::nv_limits::Set::Ok) return cudaErrorInvalidValue;
        lim.persisting_l2 = v;
        return cudaSuccess;
      }
      default:
        return cudaErrorUnsupportedLimit;
    }
  });
}

VGPU_EXPORT cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) {
  return traced_call("cudaDeviceSetLimit", cudaDeviceSetLimit_traced, limit, value);
}

// A device limit, by its number: the host's cudaDeviceGetLimit and a kernel's
// (the device runtime reads the same limits, vgpu/exec/devrt.hpp).
static cudaError_t device_limit(State& s, size_t* value, int device, int id) {
  if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidDevice;
  const State::DeviceLimits& lim = s.limits[device];
  switch (id) {
    case cudaLimitStackSize: *value = lim.stack; return cudaSuccess;
    case cudaLimitPrintfFifoSize:
      *value = lim.printf_fifo != vgpu::nv_limits::kUnset ? lim.printf_fifo
                                                           : vgpu::nv_limits::default_printf_fifo(s.rt->device(device).profile());
      return cudaSuccess;
    case cudaLimitMallocHeapSize: *value = lim.malloc_heap; return cudaSuccess;
    case cudaLimitDevRuntimeSyncDepth: {
      const vgpu::DeviceProfile& p = s.rt->device(device).profile();
      if (p.cc_major >= 9) return cudaErrorUnsupportedLimit;
      *value = lim.sync_depth;
      return cudaSuccess;
    }
    case cudaLimitDevRuntimePendingLaunchCount: *value = lim.pending_launches; return cudaSuccess;
    case cudaLimitMaxL2FetchGranularity: *value = lim.l2_fetch_granularity; return cudaSuccess;
    case cudaLimitPersistingL2CacheSize: {
      const vgpu::DeviceProfile& p = s.rt->device(device).profile();
      if (!vgpu::nv_limits::persisting_supported(p)) return cudaErrorUnsupportedLimit;
      *value = lim.persisting_l2 != vgpu::nv_limits::kUnset ? lim.persisting_l2 : vgpu::nv_limits::default_persisting(p);
      return cudaSuccess;
    }
    default: return cudaErrorUnsupportedLimit;
  }
}

static cudaError_t cudaDeviceGetLimit_traced(size_t* value, cudaLimit limit) {
  if (!value) return cudaErrorInvalidValue;
  const int id = limit_id(limit);
  return guard("cudaDeviceGetLimit", [&](State& s) -> cudaError_t { return device_limit(s, value, t_current_device, id); });
}

VGPU_EXPORT cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit limit) {
  return traced_call("cudaDeviceGetLimit", cudaDeviceGetLimit_traced, value, limit);
}

// Streams are executed inline, so every priority is equally honoured. CUDA
// reports the range as [greatest, least] with lower meaning higher priority:
// 0 and -5 on an RTX 3060.
static cudaError_t cudaDeviceGetStreamPriorityRange_traced(int* least, int* greatest) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (least) *least = vgpu::cuda::kLeastStreamPriority;
  if (greatest) *greatest = vgpu::cuda::kGreatestStreamPriority;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
  return traced_call("cudaDeviceGetStreamPriorityRange", cudaDeviceGetStreamPriorityRange_traced, least, greatest);
}
static cudaError_t cudaStreamCreateWithPriority_body(cudaStream_t* s, unsigned int flags,
                                                     int priority) {
  return create_stream(s, flags, priority);
}

VGPU_EXPORT cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned int flags,
                                                     int priority) {
  return traced_call("cudaStreamCreateWithPriority", cudaStreamCreateWithPriority_body, s, flags, priority);
}

// ---- stream-ordered memory pools -------------------------------------------------
//
// Every stream here is synchronous, so the *ordering* half of the API needs
// nothing: an allocation is usable when it returns and a free is complete when
// it returns. What the API is really for is the caching, and that is modelled
// for real -- a pool holds what was freed to it, up to its release threshold,
// and hands it out again.

namespace {

MemPool& default_pool_for(State& s, int device) {
  auto it = s.default_pool.find(device);
  if (it != s.default_pool.end()) return *it->second;
  s.pools.push_back(MemPool{});
  MemPool& p = s.pools.back();
  p.device = device;
  p.is_default = true;
  s.default_pool[device] = &p;
  return p;
}

MemPool& pool_for(State& s, int device) {
  auto it = s.current_pool.find(device);
  return it != s.current_pool.end() ? *it->second : default_pool_for(s, device);
}

// A handle is the pool's address; this checks one before following it.
MemPool* from_handle(State& s, cudaMemPool_t h) {
  for (MemPool& p : s.pools)
    if (reinterpret_cast<cudaMemPool_t>(&p) == h && !p.destroyed) return &p;
  return nullptr;
}

// Gives cached blocks back to the device until no more than `keep` bytes are
// held, oldest first.
void release_cached(State& s, MemPool& p, uint64_t keep) {
  while (p.cached_bytes() > keep && !p.cached.empty()) {
    const auto [ptr, size] = p.cached.front();
    p.cached.erase(p.cached.begin());
    s.rt->device(p.device).memory().free(ptr);
    p.reserved -= size;
  }
}

// What a profiler is told of pools (see MemPool::prof_size): the driver's
// steps are 32 MiB.
constexpr uint64_t kPoolStep = 32ull << 20;
uint64_t pool_step_up(uint64_t n) { return (n + kPoolStep - 1) / kPoolStep * kPoolStep; }

// One pool record: created (1), destroyed (2) or trimmed (3).
void pool_event(const MemPool& p, uint8_t op, bool released = false) {
  if (!vgpu::profiling::enabled()) return;
  vgpu::profiling::Event e;
  e.kind = vgpu::profiling::EventKind::MemoryPool;
  e.op = op;
  e.start_ns = e.end_ns = vgpu::profiling::host_ns();
  e.device = static_cast<uint32_t>(p.device);
  e.correlation = vgpu::profiling::work_correlation();
  e.process_id = static_cast<uint32_t>(::getpid());
  e.pool_handle = reinterpret_cast<uint64_t>(&p);
  e.pool_size = p.prof_size;
  e.pool_threshold = p.threshold;
  e.pool_utilized = p.prof_used;
  e.pool_released = released;
  vgpu::profiling::record(std::move(e));
}

// A pool exists to the driver from its first use (the device's own) or its
// creation (a program's); it starts at one step.
void pool_ensure_created(MemPool& p) {
  if (p.prof_created) return;
  p.prof_created = true;
  p.prof_size = kPoolStep;
  pool_event(p, 1);
}

// Waits that complete freed pool memory: the stream's own (stream == nullptr
// is the device's: a wait on the whole device, or on an event). Every pool of
// the device is then trimmed to its release threshold and told to a profiler,
// which is what the driver does at such a wait (measured: also for pools
// that were not used since the last one).
void pool_waited(State& s, int device, uintptr_t stream, bool whole_device) {
  auto pending = s.pool_unsynced.find(device);
  if (pending == s.pool_unsynced.end() || pending->second.empty()) return;
  if (!whole_device) {
    if (!pending->second.count(stream)) return;
  }
  pending->second.clear();
  for (MemPool& p : s.pools) {
    if (p.device != device || p.destroyed || !p.prof_created) continue;
    p.prof_size = std::min(p.prof_size, pool_step_up(std::max<uint64_t>(p.threshold, p.prof_used)));
    pool_event(p, 3, false);
  }
}

cudaError_t pool_alloc(State& s, MemPool& p, size_t size, void** out, cudaStream_t stream = nullptr) {
  const auto profiled = [&](uint64_t ptr) {
    if (vgpu::profiling::enabled()) pool_ensure_created(p);   // told before it is used
    p.prof_request[ptr] = size ? size : 1;
    p.prof_used += size ? size : 1;
    if (!vgpu::profiling::enabled()) return;
    p.prof_size = std::max(p.prof_size, pool_step_up(p.prof_used));
    profile_memory(1, reinterpret_cast<void*>(ptr), size ? size : 1, vgpu::profiling::MemKind::Device,
                   p.device, true, stream, &p, p.prof_used);
  };
  // Reuse: the first cached block big enough, and no more than twice the size
  // asked for, so a small request cannot take a huge block out of circulation.
  for (size_t i = 0; i < p.cached.size(); ++i) {
    const auto [ptr, block] = p.cached[i];
    if (block >= size && block <= 2 * size) {
      p.cached.erase(p.cached.begin() + static_cast<long>(i));
      p.live[ptr] = block;
      p.used += block;
      p.used_high = std::max(p.used_high, p.used);
      *out = reinterpret_cast<void*>(ptr);
      profiled(ptr);
      return cudaSuccess;
    }
  }
  const uint64_t ptr = s.rt->device(p.device).memory().alloc(size ? size : 1);
  p.live[ptr] = size ? size : 1;
  p.used += p.live[ptr];
  p.reserved += p.live[ptr];
  p.used_high = std::max(p.used_high, p.used);
  p.reserved_high = std::max(p.reserved_high, p.reserved);
  *out = reinterpret_cast<void*>(ptr);
  profiled(ptr);
  return cudaSuccess;
}

// The pool a pointer came from, or null: what tells cudaFreeAsync whether it is
// freeing pool memory or an ordinary allocation.
MemPool* pool_of(State& s, uint64_t ptr) {
  for (MemPool& p : s.pools)
    if (p.live.count(ptr)) return &p;
  return nullptr;
}

void pool_free(State& s, MemPool& p, uint64_t ptr, cudaStream_t stream = nullptr) {
  const uint64_t size = p.live[ptr];
  if (vgpu::profiling::enabled()) {
    const auto req = p.prof_request.find(ptr);
    profile_memory(2, reinterpret_cast<void*>(ptr), req != p.prof_request.end() ? req->second : size,
                   vgpu::profiling::MemKind::Device, p.device, true, stream, &p, p.prof_used);
  }
  {
    const auto req = p.prof_request.find(ptr);
    if (req != p.prof_request.end()) {
      p.prof_used -= std::min(p.prof_used, req->second);
      p.prof_request.erase(req);
    }
    // Freed on this stream, and not yet waited for.
    s.pool_unsynced[p.device].insert(reinterpret_cast<uintptr_t>(stream));
  }
  p.live.erase(ptr);
  p.used -= size;
  p.cached.emplace_back(ptr, size);
  // The default threshold is 0, so by default this hands the memory straight
  // back to the device and the pool keeps nothing.
  release_cached(s, p, p.threshold);
}

}  // namespace

static void pool_waited_for(int device, const void* stream, bool whole_device) {
  if (!vgpu::profiling::enabled()) return;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  pool_waited(s, device, reinterpret_cast<uintptr_t>(stream), whole_device);
}

static cudaError_t cudaMallocAsync_body(void** ptr, size_t size, cudaStream_t stream) {
  return guard("cudaMallocAsync", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
    if (vgpu::faults::should_fail(vgpu::faults::Op::Alloc)) return cudaErrorMemoryAllocation;
    cudaError_t rc = cudaSuccess;
    if (capture_malloc(s, stream, size, t_current_device, ptr, &rc)) return rc;
    if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocAsync")) return unsafe_;
    if (size == 0) {   // as cudaMalloc: success and no pointer (an RTX 3060)
      *ptr = nullptr;
      return cudaSuccess;
    }
    return pool_alloc(s, pool_for(s, t_current_device), size, ptr, stream);
  });
}

VGPU_EXPORT cudaError_t cudaMallocAsync(void** ptr, size_t size, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMallocAsync", cudaMallocAsync_body, ptr, size, stream);
}

static cudaError_t cudaMallocFromPoolAsync_traced(void** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
  return guard("cudaMallocFromPoolAsync", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
    MemPool* p = from_handle(s, pool);
    if (!p) return cudaErrorInvalidValue;
    // Captured, the pool's properties -- its device -- set the node's; the
    // allocation belongs to the graph, not to the pool.
    cudaError_t rc = cudaSuccess;
    if (capture_malloc(s, stream, size, p->device, ptr, &rc)) return rc;
    if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocFromPoolAsync")) return unsafe_;
    return pool_alloc(s, *p, size, ptr, stream);
  });
}

VGPU_EXPORT cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMallocFromPoolAsync", cudaMallocFromPoolAsync_traced, ptr, size, pool, stream);
}

static cudaError_t cudaFreeAsync_body(void* ptr, cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // Behind a host function that has not finished, the free follows the copies and kernels queued after it, which may
  // still use the memory (#634): it is queued too, when it names an allocation it can free.
  if (ptr && async_defer(
                 stream,
                 [&](State& s) {
                   const uint64_t a = reinterpret_cast<uint64_t>(ptr);
                   uint64_t base = 0, size = 0;
                   return is_device_ptr(ptr) && (pool_of(s, a) != nullptr ||
                                                 (owner_memory(s, ptr).find_allocation(a, &base, &size) && base == a));
                 },
                 [=] { return cudaFreeAsync(ptr, stream); }))
    return cudaSuccess;
  return guard("cudaFreeAsync", [&](State& s) -> cudaError_t {
    cudaError_t rc = cudaSuccess;
    if (ptr && capture_free(stream, ptr, &rc)) return rc;
    // Measured on an RTX 3060: even a null pointer is refused where a free is unsafe.
    if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaFreeAsync")) return unsafe_;
    if (!ptr) return cudaSuccess;   // as cudaFree(nullptr) is
    if (MemPool* p = pool_of(s, reinterpret_cast<uint64_t>(ptr))) {
      pool_free(s, *p, reinterpret_cast<uint64_t>(ptr), stream);
      return cudaSuccess;
    }
    // Not pool memory: an ordinary allocation, which cudaFreeAsync also takes.
    return cudaFree(ptr);
  });
}

VGPU_EXPORT cudaError_t cudaFreeAsync(void* ptr, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaFreeAsync", cudaFreeAsync_body, ptr, stream);
}

static cudaError_t cudaDeviceGetDefaultMemPool_traced(cudaMemPool_t* pool, int device) {
  return guard("cudaDeviceGetDefaultMemPool", [&](State& s) -> cudaError_t {
    if (!pool || device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidValue;
    *pool = reinterpret_cast<cudaMemPool_t>(&default_pool_for(s, device));
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int device) {
  return traced_call("cudaDeviceGetDefaultMemPool", cudaDeviceGetDefaultMemPool_traced, pool, device);
}

static cudaError_t cudaDeviceGetMemPool_traced(cudaMemPool_t* pool, int device) {
  return guard("cudaDeviceGetMemPool", [&](State& s) -> cudaError_t {
    if (!pool || device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidValue;
    *pool = reinterpret_cast<cudaMemPool_t>(&pool_for(s, device));
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* pool, int device) {
  return traced_call("cudaDeviceGetMemPool", cudaDeviceGetMemPool_traced, pool, device);
}

static cudaError_t cudaDeviceSetMemPool_traced(int device, cudaMemPool_t pool) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaDeviceSetMemPool")) return unsafe_;
  return guard("cudaDeviceSetMemPool", [&](State& s) -> cudaError_t {
    if (device < 0 || device >= s.rt->device_count()) return cudaErrorInvalidValue;
    MemPool* p = from_handle(s, pool);
    if (!p) return cudaErrorInvalidValue;
    // A pool belongs to the device it was made for; pointing another device at
    // it would hand out addresses that device does not own.
    if (p->device != device) return cudaErrorInvalidValue;
    s.current_pool[device] = p;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t pool) {
  return traced_call("cudaDeviceSetMemPool", cudaDeviceSetMemPool_traced, device, pool);
}

static cudaError_t cudaMemPoolCreate_traced(cudaMemPool_t* pool, const cudaMemPoolProps* props) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolCreate")) return unsafe_;
  return guard("cudaMemPoolCreate", [&](State& s) -> cudaError_t {
    if (!pool || !props) return cudaErrorInvalidValue;
    // Measured on an RTX 3060 (driver 13.2): each of these is cudaErrorInvalidValue -- a device
    // that does not exist as well, not cudaErrorInvalidDevice -- and so is a handle type, because
    // cudaDevAttrMemoryPoolSupportedHandleTypes says that card (and this device) has none. A host
    // or host-NUMA location is accepted there and is not modelled here.
    if (props->allocType != cudaMemAllocationTypePinned) return cudaErrorInvalidValue;
    if (props->location.type != cudaMemLocationTypeDevice) return cudaErrorInvalidValue;
    if (props->location.id < 0 || props->location.id >= s.rt->device_count())
      return cudaErrorInvalidValue;
    if (enum_value(props->handleTypes) != cudaMemHandleTypeNone) return cudaErrorInvalidValue;
    if (props->reserved[0]) return cudaErrorInvalidValue;
    s.pools.push_back(MemPool{});
    MemPool& p = s.pools.back();
    p.device = props->location.id;
    *pool = reinterpret_cast<cudaMemPool_t>(&p);
    pool_ensure_created(p);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props) {
  return traced_call("cudaMemPoolCreate", cudaMemPoolCreate_traced, pool, props);
}

static cudaError_t cudaMemPoolDestroy_traced(cudaMemPool_t pool) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolDestroy")) return unsafe_;
  return guard("cudaMemPoolDestroy", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p || p->is_default) return cudaErrorInvalidValue;   // the default pool is the device's
    // Outstanding allocations outlive the pool on hardware only until they are
    // freed, and freeing them afterwards needs the pool. Refuse instead.
    if (!p->live.empty()) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaMemPoolDestroy: the pool still has %zu allocation(s); "
                             "free them with cudaFreeAsync first\n", p->live.size());
      return cudaErrorInvalidValue;
    }
    release_cached(s, *p, 0);
    if (p->prof_created) pool_event(*p, 2);
    p->destroyed = true;
    for (auto it = s.current_pool.begin(); it != s.current_pool.end();)
      it = it->second == p ? s.current_pool.erase(it) : std::next(it);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool) {
  return traced_call("cudaMemPoolDestroy", cudaMemPoolDestroy_traced, pool);
}

// Sharing a pool, or a pointer from one, with another process: the device reports no handle type
// it can do that with (cudaDevAttrMemoryPoolSupportedHandleTypes is 0), so there is nothing to
// export and a handle of any type is refused, with the codes an RTX 3060 gives for the same
// questions. It cannot export either: nothing here is made with handle types, so every pool is
// "not an exported pool". Measured: Export* are cudaErrorInvalidValue whatever the arguments;
// ImportFromShareableHandle checks the pointers and the flags (0 only) first, and then answers
// cudaErrorNotSupported for POSIX file descriptor, Win32, Win32 KMT and fabric handles, and
// cudaErrorInvalidValue for anything else; ImportPointer is cudaErrorInvalidValue.
static cudaError_t cudaMemPoolExportToShareableHandle_traced(void* shareableHandle, cudaMemPool_t memPool, cudaMemAllocationHandleType handleType, unsigned int flags);
VGPU_EXPORT cudaError_t cudaMemPoolExportToShareableHandle(void* shareableHandle, cudaMemPool_t memPool, cudaMemAllocationHandleType handleType, unsigned int flags) {
  return traced_call("cudaMemPoolExportToShareableHandle", cudaMemPoolExportToShareableHandle_traced, shareableHandle, memPool, handleType, flags);
}
static cudaError_t cudaMemPoolExportToShareableHandle_traced(void* shareableHandle, cudaMemPool_t memPool,
                                                           cudaMemAllocationHandleType handleType,
                                                           unsigned int flags) {
  (void)shareableHandle; (void)memPool; (void)handleType; (void)flags;
  return guard("cudaMemPoolExportToShareableHandle", [&](State&) -> cudaError_t { return cudaErrorInvalidValue; });
}
static cudaError_t cudaMemPoolImportFromShareableHandle_traced(cudaMemPool_t* memPool, void* shareableHandle, cudaMemAllocationHandleType handleType, unsigned int flags);
VGPU_EXPORT cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t* memPool, void* shareableHandle, cudaMemAllocationHandleType handleType, unsigned int flags) {
  return traced_call("cudaMemPoolImportFromShareableHandle", cudaMemPoolImportFromShareableHandle_traced, memPool, shareableHandle, handleType, flags);
}
static cudaError_t cudaMemPoolImportFromShareableHandle_traced(cudaMemPool_t* memPool, void* shareableHandle,
                                                             cudaMemAllocationHandleType handleType,
                                                             unsigned int flags) {
  const int type = enum_value(handleType);
  return guard("cudaMemPoolImportFromShareableHandle", [&](State&) -> cudaError_t {
    if (!memPool || !shareableHandle || flags != 0) return cudaErrorInvalidValue;
    switch (type) {
      case cudaMemHandleTypePosixFileDescriptor:
      case cudaMemHandleTypeWin32:
      case cudaMemHandleTypeWin32Kmt:
#if CUDART_VERSION >= 12040
      case cudaMemHandleTypeFabric:
#endif
        return vgpu::platform::native_linux() ? cudaErrorUnknown : cudaErrorNotSupported;
      default:
        return cudaErrorInvalidValue;
    }
  });
}
static cudaError_t cudaMemPoolExportPointer_traced(cudaMemPoolPtrExportData* exportData, void* ptr);
VGPU_EXPORT cudaError_t cudaMemPoolExportPointer(cudaMemPoolPtrExportData* exportData, void* ptr) {
  return traced_call("cudaMemPoolExportPointer", cudaMemPoolExportPointer_traced, exportData, ptr);
}
static cudaError_t cudaMemPoolExportPointer_traced(cudaMemPoolPtrExportData* exportData, void* ptr) {
  (void)exportData; (void)ptr;
  return guard("cudaMemPoolExportPointer", [&](State&) -> cudaError_t { return cudaErrorInvalidValue; });
}
static cudaError_t cudaMemPoolImportPointer_traced(void** ptr, cudaMemPool_t memPool, cudaMemPoolPtrExportData* exportData);
VGPU_EXPORT cudaError_t cudaMemPoolImportPointer(void** ptr, cudaMemPool_t memPool, cudaMemPoolPtrExportData* exportData) {
  return traced_call("cudaMemPoolImportPointer", cudaMemPoolImportPointer_traced, ptr, memPool, exportData);
}
static cudaError_t cudaMemPoolImportPointer_traced(void** ptr, cudaMemPool_t memPool,
                                                 cudaMemPoolPtrExportData* exportData) {
  (void)ptr; (void)memPool; (void)exportData;
  return guard("cudaMemPoolImportPointer", [&](State&) -> cudaError_t { return cudaErrorInvalidValue; });
}

static cudaError_t cudaMemPoolSetAttribute_traced(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolSetAttribute")) return unsafe_;
  return guard("cudaMemPoolSetAttribute", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p || !value) return cudaErrorInvalidValue;
    switch (attr) {
      case cudaMemPoolAttrReleaseThreshold:
        p->threshold = *static_cast<unsigned long long*>(value);
        // Lowering it takes effect now, as it does on a device at the next
        // synchronization -- and here every operation is already synchronous.
        release_cached(s, *p, p->threshold);
        return cudaSuccess;
      case cudaMemPoolReuseFollowEventDependencies:
        p->reuse_follow_event_deps = *static_cast<int*>(value);
        return cudaSuccess;
      case cudaMemPoolReuseAllowOpportunistic:
        p->reuse_allow_opportunistic = *static_cast<int*>(value);
        return cudaSuccess;
      case cudaMemPoolReuseAllowInternalDependencies:
        p->reuse_allow_internal_deps = *static_cast<int*>(value);
        return cudaSuccess;
      // The documented way to reset a high-water mark is to write 0 to it.
      case cudaMemPoolAttrReservedMemHigh:
        if (*static_cast<unsigned long long*>(value) != 0) return cudaErrorInvalidValue;
        p->reserved_high = p->reserved;
        return cudaSuccess;
      case cudaMemPoolAttrUsedMemHigh:
        if (*static_cast<unsigned long long*>(value) != 0) return cudaErrorInvalidValue;
        p->used_high = p->used;
        return cudaSuccess;
      default:
        return cudaErrorInvalidValue;   // the current totals are read-only
    }
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) {
  return traced_call("cudaMemPoolSetAttribute", cudaMemPoolSetAttribute_traced, pool, attr, value);
}

static cudaError_t cudaMemPoolGetAttribute_traced(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolGetAttribute")) return unsafe_;
  return guard("cudaMemPoolGetAttribute", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p || !value) return cudaErrorInvalidValue;
    switch (attr) {
      case cudaMemPoolReuseFollowEventDependencies:
        *static_cast<int*>(value) = p->reuse_follow_event_deps;
        return cudaSuccess;
      case cudaMemPoolReuseAllowOpportunistic:
        *static_cast<int*>(value) = p->reuse_allow_opportunistic;
        return cudaSuccess;
      case cudaMemPoolReuseAllowInternalDependencies:
        *static_cast<int*>(value) = p->reuse_allow_internal_deps;
        return cudaSuccess;
      case cudaMemPoolAttrReleaseThreshold:
        *static_cast<unsigned long long*>(value) = p->threshold;
        return cudaSuccess;
      case cudaMemPoolAttrReservedMemCurrent:
        *static_cast<unsigned long long*>(value) = p->reserved;
        return cudaSuccess;
      case cudaMemPoolAttrReservedMemHigh:
        *static_cast<unsigned long long*>(value) = p->reserved_high;
        return cudaSuccess;
      case cudaMemPoolAttrUsedMemCurrent:
        *static_cast<unsigned long long*>(value) = p->used;
        return cudaSuccess;
      case cudaMemPoolAttrUsedMemHigh:
        *static_cast<unsigned long long*>(value) = p->used_high;
        return cudaSuccess;
      default:
        return cudaErrorInvalidValue;
    }
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) {
  return traced_call("cudaMemPoolGetAttribute", cudaMemPoolGetAttribute_traced, pool, attr, value);
}

static cudaError_t cudaMemPoolSetAccess_traced(cudaMemPool_t pool, const cudaMemAccessDesc* desc, size_t count) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolSetAccess")) return unsafe_;
  return guard("cudaMemPoolSetAccess", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p || (!desc && count)) return cudaErrorInvalidValue;
    // Every device here reaches a pool's memory through the same address, and
    // the owning device always may, so the only request that means anything is
    // one for a device that exists.
    for (size_t i = 0; i < count; ++i)
      if (desc[i].location.type != cudaMemLocationTypeDevice ||
          desc[i].location.id < 0 || desc[i].location.id >= s.rt->device_count())
        return cudaErrorInvalidValue;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc* desc, size_t count) {
  return traced_call("cudaMemPoolSetAccess", cudaMemPoolSetAccess_traced, pool, desc, count);
}

static cudaError_t cudaMemPoolGetAccess_traced(enum cudaMemAccessFlags* flags, cudaMemPool_t pool, struct cudaMemLocation* location) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolGetAccess")) return unsafe_;
  return guard("cudaMemPoolGetAccess", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p || !flags || !location) return cudaErrorInvalidValue;
    if (location->type != cudaMemLocationTypeDevice) return cudaErrorInvalidValue;
    if (location->id < 0 || location->id >= s.rt->device_count()) return cudaErrorInvalidValue;
    *flags = cudaMemAccessFlagsProtReadWrite;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolGetAccess(enum cudaMemAccessFlags* flags, cudaMemPool_t pool, struct cudaMemLocation* location) {
  return traced_call("cudaMemPoolGetAccess", cudaMemPoolGetAccess_traced, flags, pool, location);
}

static cudaError_t cudaMemPoolTrimTo_traced(cudaMemPool_t pool, size_t keep) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemPoolTrimTo")) return unsafe_;
  return guard("cudaMemPoolTrimTo", [&](State& s) -> cudaError_t {
    MemPool* p = from_handle(s, pool);
    if (!p) return cudaErrorInvalidValue;
    release_cached(s, *p, keep);
    if (vgpu::profiling::enabled()) {
      pool_ensure_created(*p);
      // What an explicit trim gives back is what the waits have completed.
      const auto pending = s.pool_unsynced.find(p->device);
      const bool unsynced = pending != s.pool_unsynced.end() && !pending->second.empty();
      const uint64_t before = p->prof_size;
      if (!unsynced) p->prof_size = std::min(p->prof_size, pool_step_up(std::max<uint64_t>(keep, p->prof_used)));
      pool_event(*p, 3, p->prof_size < before);
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep) {
  return traced_call("cudaMemPoolTrimTo", cudaMemPoolTrimTo_traced, pool, keep);
}

// Page-locking changes nothing when the "device" shares the host's memory, but
// a registration is still state: it makes the range device-addressable, it is
// what cudaPointerGetAttributes reports, and the documented errors depend on
// it. These used to succeed for anything non-NULL, so registering twice,
// unregistering what was never registered, and asking what registered memory
// was all got answers no driver gives.
static cudaError_t cudaHostRegister_body(void* p, size_t size, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaHostRegister")) return unsafe_;
  return guard("cudaHostRegister", [&](State& s) -> cudaError_t {
    // Measured on an RTX 3060: a flag outside Portable, Mapped, IoMemory and ReadOnly is
    // cudaErrorInvalidValue.
    if (!p || size == 0 || (flags & ~0xFu)) return cudaErrorInvalidValue;
    // Read-only registration works, as cudaDevAttrHostRegisterReadOnlySupported says: the device
    // reads the range, and a kernel that writes it faults (cudaErrorLaunchFailure, on an RTX
    // 3060); a copy into it from the host side is cudaErrorInvalidValue (see cudaMemcpy).
    const char* lo = static_cast<const char*>(p);
    void* hi = static_cast<char*>(p) + size;
    // Any overlap with a registered range, or with memory CUDA already pins,
    // is "already registered". Ranges in each map are disjoint, so the one
    // starting last below `hi` is the only one that can reach past `lo`.
    auto overlaps = [&](const std::map<void*, HostRange>& m) {
      auto it = m.lower_bound(hi);
      if (it == m.begin()) return false;
      --it;
      return static_cast<const char*>(it->first) + std::max<size_t>(it->second.size, 1) > lo;
    };
    if (overlaps(registered(s)) || overlaps(pinned(s)) || overlaps(s.managed_allocs))
      return cudaErrorHostMemoryAlreadyRegistered;
    // Pinned or managed memory the driver allocated is mapped already.
    vgpu::MemoryManager& mem = s.rt->device(0).memory();
    if (mem.is_host_mapped(reinterpret_cast<uint64_t>(p)) ||
        mem.is_host_mapped(reinterpret_cast<uint64_t>(hi) - 1))
      return cudaErrorHostMemoryAlreadyRegistered;
    registered(s)[p] = HostRange{size, t_current_device, flags};
    map_host_everywhere(s, p, size, (flags & cudaHostRegisterReadOnly) != 0);
    vgpu::hostgpu::r38pf::registered(p, size, (flags & cudaHostRegisterReadOnly) != 0);   // (round 38 part C, patch 0219)
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaHostRegister(void* p, size_t size, unsigned int flags) {
  return traced_call("cudaHostRegister", cudaHostRegister_body, p, size, flags);
}
static cudaError_t cudaHostUnregister_body(void* p) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaHostUnregister")) return unsafe_;
  return guard("cudaHostUnregister", [&](State& s) -> cudaError_t {
    if (!p) return cudaErrorInvalidValue;
    auto it = registered(s).find(p);
    if (it == registered(s).end()) return cudaErrorHostMemoryNotRegistered;
    unmap_host_everywhere(s, p);
    registered(s).erase(it);
    vgpu::hostgpu::r38pf::unregistered(p);   // (round 38 part C, patch 0219)
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaHostUnregister(void* p) {
  async_wait_deferred();   // copies and kernels queued behind a host function first, as the card synchronises
  return traced_call("cudaHostUnregister", cudaHostUnregister_body, p);
}
// Under unified addressing, memory CUDA pins or registers is reachable from
// every device at its host address, and that is the device pointer -- the same
// one cudaPointerGetAttributes reports. This used to refuse even
// cudaHostAllocMapped memory, which exists to be asked this, while the
// attributes call named the host address as the device pointer; a kernel given
// that pointer then failed with an illegal address, because nothing had
// mapped it.
static cudaError_t cudaHostGetDevicePointer_traced(void** dev, void* host, unsigned int flags) {
  return guard("cudaHostGetDevicePointer", [&](State& s) -> cudaError_t {
    if (!dev || !host || flags != 0) return cudaErrorInvalidValue;
    if (find_range(pinned(s), host) == pinned(s).end() &&
        find_range(registered(s), host) == registered(s).end())
      return cudaErrorInvalidValue;
    *dev = host;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaHostGetDevicePointer(void** dev, void* host, unsigned int flags) {
  return traced_call("cudaHostGetDevicePointer", cudaHostGetDevicePointer_traced, dev, host, flags);
}
// The flags host memory was set up with, as an RTX 3060's runtime reports
// them: cudaHostAllocMapped always, since all of it is mapped, with
// cudaHostAllocPortable and cudaHostAllocWriteCombined as a pinned allocation
// asked for them, and cudaHostRegisterPortable as a registration did
// (whichever API registered it). A registration's IO-memory and read-only
// flags are not reported back.
static cudaError_t cudaHostGetFlags_traced(unsigned int* flags, void* host) {
  return guard("cudaHostGetFlags", [&](State& s) -> cudaError_t {
    if (!flags || !host) return cudaErrorInvalidValue;
    if (auto it = find_range(registered(s), host); it != registered(s).end()) {
      *flags = (it->second.flags & cudaHostRegisterPortable) | cudaHostAllocMapped;
      return cudaSuccess;
    }
    if (auto it = find_range(pinned(s), host); it != pinned(s).end()) {
      *flags = (it->second.flags & (cudaHostAllocPortable | cudaHostAllocWriteCombined)) | cudaHostAllocMapped;
      return cudaSuccess;
    }
    return cudaErrorInvalidValue;
  });
}

VGPU_EXPORT cudaError_t cudaHostGetFlags(unsigned int* flags, void* host) {
  return traced_call("cudaHostGetFlags", cudaHostGetFlags_traced, flags, host);
}

// Where a pointer lives. Frameworks branch on this to pick a copy path, so
// getting it wrong sends a device buffer through a host memcpy.
static cudaError_t cudaPointerGetAttributes_traced(cudaPointerAttributes* attr, const void* p) {
  return guard_query("cudaPointerGetAttributes", [&](State& st) {
    if (!attr) return cudaErrorInvalidValue;
    std::memset(attr, 0, sizeof *attr);
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    // Pinned, registered and managed allocations are host addresses, and
    // callers branch on the difference: a framework picks a zero-copy path for
    // a pinned buffer and a migration path for a managed one. Each is
    // addressable by kernels at the same address, as with UVA.
    auto host_kind = [&](std::map<void*, HostRange>& m, cudaMemoryType type) {
      auto it = find_range(m, p);
      if (it == m.end()) return false;
      attr->type = type;
      attr->device = it->second.device;
      attr->hostPointer = const_cast<void*>(p);
      attr->devicePointer = const_cast<void*>(p);
      return true;
    };
    if (host_kind(st.managed_allocs, cudaMemoryTypeManaged) ||
        host_kind(pinned(st), cudaMemoryTypeHost) ||
        host_kind(registered(st), cudaMemoryTypeHost))
      return cudaSuccess;
    if (vgpu::is_device_va(a)) {
      // An address in a device window is a device pointer only while something
      // is allocated there. This used to answer "device memory" for any address
      // past the base -- a freed pointer, a random one -- with a device ordinal
      // computed from it that no rack has, so an is-this-mine check accepted
      // memory that was gone. Any other address is memory CUDA does not know:
      // an RTX 3060 answers success and "unregistered" for a freed pointer, and
      // for one past the end of an allocation, as for any host address (it used
      // to be cudaErrorInvalidValue here, which also became the last error).
      const uint64_t ord = (a - vgpu::kDeviceVaBase) / vgpu::kDeviceVaStride;
      if (ord < static_cast<uint64_t>(st.rt->device_count()) &&
          st.rt->device(static_cast<int>(ord)).memory().find_allocation(a, nullptr, nullptr)) {
        attr->type = cudaMemoryTypeDevice;
        attr->device = static_cast<int>(ord);
        attr->devicePointer = const_cast<void*>(p);
        return cudaSuccess;
      }
      // Memory mapped with cuMemMap is device memory too; until a device is granted access there is no pointer to
      // reach it by, and devicePointer is documented as NULL then.
      if (vgpu::MemoryManager::VmmInfo v; ord < static_cast<uint64_t>(st.rt->device_count()) &&
                                          st.rt->device(static_cast<int>(ord)).memory().vmm_info(a, &v) && v.mapped_size) {
        attr->type = cudaMemoryTypeDevice;
        attr->device = static_cast<int>(ord);
        attr->devicePointer = v.accessible ? const_cast<void*>(p) : nullptr;
        return cudaSuccess;
      }
      if (!quiet())
        std::fprintf(stderr,
                     "[vgpu] cudaPointerGetAttributes: %p is in the device address range but "
                     "not inside any live allocation (freed, or never allocated); it is reported as "
                     "unregistered host memory, as the card does\n",
                     p);
    }
    // Plain host memory CUDA knows nothing about. It belongs to no device,
    // which CUDA says with cudaInvalidDeviceId (-2), not the current device:
    // NanoVDB's ptrToDevice tells host pointers from device ones by that.
    attr->type = cudaMemoryTypeUnregistered;
    attr->device = cudaInvalidDeviceId;
    attr->hostPointer = const_cast<void*>(p);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* p) {
  return traced_call("cudaPointerGetAttributes", cudaPointerGetAttributes_traced, attr, p);
}

static cudaError_t cudaDeviceGetPCIBusId_traced(char* buf, int len, int device) {
  return guard("cudaDeviceGetPCIBusId", [&](State& st) {
    if (!buf || len <= 0) return cudaErrorInvalidValue;
    if (device < 0 || device >= static_cast<int>(st.rt->device_count()))
      return cudaErrorInvalidDevice;
    // The address NVML reports for the device, so a framework that parses one
    // and compares against the other sees a consistent device. CUDA writes
    // the domain with four digits, NVML with eight.
    char text[32];
    vgpu::cuda::pci_bus_id(vgpu::cuda::identity(st.rt->device(device).profile(), st.rt->device(device).physical()),
                           text, sizeof text);
    const int n = std::snprintf(buf, static_cast<size_t>(len), "%s", text);
    return n < len ? cudaSuccess : cudaErrorInvalidValue;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetPCIBusId(char* buf, int len, int device) {
  return traced_call("cudaDeviceGetPCIBusId", cudaDeviceGetPCIBusId_traced, buf, len, device);
}

// The device a PCI bus id names: "[domain:]bus:device[.function]", each part
// hexadecimal, as the driver reads it (cuDeviceGetByPCIBusId). A well-formed
// id naming no device is cudaErrorInvalidDevice, a malformed one
// cudaErrorInvalidValue.
static cudaError_t cudaDeviceGetByPCIBusId_traced(int* device, const char* pciBusId) {
  return guard("cudaDeviceGetByPCIBusId", [&](State& st) -> cudaError_t {
    if (!device || !pciBusId) return cudaErrorInvalidValue;
    std::vector<std::string> parts(1);
    for (const char* c = pciBusId; *c; ++c) {
      if (*c == ':') parts.emplace_back();
      else parts.back() += *c;
    }
    if (parts.size() != 2 && parts.size() != 3) return cudaErrorInvalidValue;
    std::string fn = "0";
    if (const size_t dot = parts.back().find('.'); dot != std::string::npos) {
      fn = parts.back().substr(dot + 1);
      parts.back().resize(dot);
    }
    if (parts.size() == 2) parts.insert(parts.begin(), "0");
    parts.push_back(fn);
    unsigned long want[4];
    for (int i = 0; i < 4; ++i) {
      if (parts[static_cast<size_t>(i)].empty()) return cudaErrorInvalidValue;
      char* end = nullptr;
      want[i] = std::strtoul(parts[static_cast<size_t>(i)].c_str(), &end, 16);
      if (*end) return cudaErrorInvalidValue;
    }
    for (int d = 0; d < st.rt->device_count(); ++d) {
      const vgpu::cuda::Identity id =
          vgpu::cuda::identity(st.rt->device(d).profile(), st.rt->device(d).physical());
      if (want[0] == static_cast<unsigned long>(id.domain) && want[1] == static_cast<unsigned long>(id.bus) &&
          want[2] == static_cast<unsigned long>(id.device) && want[3] == static_cast<unsigned long>(id.function)) {
        *device = d;
        return cudaSuccess;
      }
    }
    return cudaErrorInvalidDevice;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  return traced_call("cudaDeviceGetByPCIBusId", cudaDeviceGetByPCIBusId_traced, device, pciBusId);
}

// Callbacks run immediately: the stream they are attached to has no work left
// outstanding by the time this is reached.
static cudaError_t cudaStreamAddCallback_traced(cudaStream_t stream, cudaStreamCallback_t cb, void* user, unsigned int /*p3*/) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // Not supported under stream capture, as documented -- cudaLaunchHostFunc is
  // the one that is -- so a capturing stream refuses it. The capture goes on without it, in every mode, as on an
  // RTX 3060 (CUDA 13.0); it was invalidated.
  if (capture_active(stream)) return cudaErrorStreamCaptureUnsupported;
  if (cb) cb(stream, cudaSuccess, user);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t cb, void* user, unsigned int p3) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamAddCallback", cudaStreamAddCallback_traced, stream, cb, user, p3);
}

// Every attribute of cudaFuncAttribute (0 to 15) is checked the way the card checks it (func_attrs.hpp): a number
// outside the enumeration is cudaErrorInvalidValue before the function is looked at, a null function is
// cudaErrorInvalidDeviceFunction and an unknown one cudaErrorInvalidResourceHandle, then the value is checked
// against the attribute. The state is the kernel's on the current device. An attribute is a plain int here: an
// out-of-range one must not be loaded as the enum (UBSan).
static cudaError_t cudaFuncSetAttribute_traced(const void* func, int attr, int value) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (attr < 0 || attr > 15) return cudaErrorInvalidValue;
  return guard("cudaFuncSetAttribute", [&](State& s) -> cudaError_t {
    auto it = find_kernel(s, func);
    if (it == s.kernels.end()) return func ? cudaErrorInvalidResourceHandle : cudaErrorInvalidDeviceFunction;
    KernelInfo& ki = it->second;
    // The limits depend on the kernel's static shared memory and the part: its code has to be there.
    if (!ki.mod || !registered_ptx(s, *ki.mod)) return cudaErrorInvalidDeviceFunction;
    const vgpu::ptx::EntryFn* fn = current(s).get_function(module_on_current(s, *ki.mod, &ki.entry_name), ki.entry_name);
    if (!vgpu_funcattr::set(ki.attrs[t_current_device], current(s).profile(), fn->static_shared_size, attr, value,
                            /*driver=*/false))
      return cudaErrorInvalidValue;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value) {
  return traced_call("cudaFuncSetAttribute", cudaFuncSetAttribute_traced, func, enum_value(attr), value);
}

// An L1-versus-shared-memory preference is a tuning hint with nothing to tune
// here, but it is checked the way the hardware checks it (an RTX 3060: a kernel
// is accepted, anything else is cudaErrorInvalidResourceHandle) and the
// device-wide one reads back what was set.
static cudaError_t cudaFuncSetCacheConfig_traced(const void* func, cudaFuncCache config) {
  if (static_cast<int>(config) < 0 || static_cast<int>(config) > 3) return cudaErrorInvalidValue;
  return guard("cudaFuncSetCacheConfig", [&](State& s) -> cudaError_t {
    return s.kernels.count(func) ? cudaSuccess : cudaErrorInvalidResourceHandle;
  });
}

VGPU_EXPORT cudaError_t cudaFuncSetCacheConfig(const void* func, cudaFuncCache config) {
  return traced_call("cudaFuncSetCacheConfig", cudaFuncSetCacheConfig_traced, func, config);
}

namespace {
std::mutex g_cache_config_mu;
std::map<int, cudaFuncCache> g_cache_config;  // per device; unset means PreferNone
}  // namespace

static cudaError_t cudaDeviceSetCacheConfig_traced(cudaFuncCache config) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaDeviceSetCacheConfig")) return unsafe_;
  if (static_cast<int>(config) < 0 || static_cast<int>(config) > 3) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_cache_config_mu);
  g_cache_config[t_current_device] = config;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache config) {
  return traced_call("cudaDeviceSetCacheConfig", cudaDeviceSetCacheConfig_traced, config);
}

static cudaError_t cudaDeviceGetCacheConfig_traced(cudaFuncCache* config) {
  if (!config) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_cache_config_mu);
  auto it = g_cache_config.find(t_current_device);
  *config = it == g_cache_config.end() ? cudaFuncCachePreferNone : it->second;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaDeviceGetCacheConfig(cudaFuncCache* config) {
  return traced_call("cudaDeviceGetCacheConfig", cudaDeviceGetCacheConfig_traced, config);
}

// Removed with CUDA 13.
#if CUDART_VERSION < 13000
// The cudaThread* calls are the pre-cudaDevice* names, deprecated since CUDA
// 4 and documented as the same operations; cudaThreadSynchronize already was.
static cudaError_t cudaThreadExit_traced() { return cudaDeviceReset(); }

VGPU_EXPORT cudaError_t cudaThreadExit() {
  return traced_call("cudaThreadExit", cudaThreadExit_traced);
}
static cudaError_t cudaThreadSetLimit_traced(cudaLimit limit, size_t value) {
  return cudaDeviceSetLimit(limit, value);
}

VGPU_EXPORT cudaError_t cudaThreadSetLimit(cudaLimit limit, size_t value) {
  return traced_call("cudaThreadSetLimit", cudaThreadSetLimit_traced, limit, value);
}
static cudaError_t cudaThreadGetLimit_traced(size_t* value, cudaLimit limit) {
  return cudaDeviceGetLimit(value, limit);
}

VGPU_EXPORT cudaError_t cudaThreadGetLimit(size_t* value, cudaLimit limit) {
  return traced_call("cudaThreadGetLimit", cudaThreadGetLimit_traced, value, limit);
}
static cudaError_t cudaThreadSetCacheConfig_traced(cudaFuncCache config) {
  return cudaDeviceSetCacheConfig(config);
}

VGPU_EXPORT cudaError_t cudaThreadSetCacheConfig(cudaFuncCache config) {
  return traced_call("cudaThreadSetCacheConfig", cudaThreadSetCacheConfig_traced, config);
}
static cudaError_t cudaThreadGetCacheConfig_traced(cudaFuncCache* config) {
  return cudaDeviceGetCacheConfig(config);
}

VGPU_EXPORT cudaError_t cudaThreadGetCacheConfig(cudaFuncCache* config) {
  return traced_call("cudaThreadGetCacheConfig", cudaThreadGetCacheConfig_traced, config);
}
#endif

// What a kernel's calls into the device runtime (cudaDeviceGetAttribute,
// cudaDeviceGetLimit, error strings...) ask of this library: the answers the
// host's own calls give, so a kernel sees what its host sees.
namespace {
struct RuntimeDevRt final : vgpu::exec::devrt::Services {
  int attribute(int device, int attr, int* value) const override {
    State& s = st();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    return device_attribute(s, value, attr, device);
  }
  int limit(int device, int id, uint64_t* value) const override {
    State& s = st();
    std::lock_guard<std::recursive_mutex> lock(s.mu);
    size_t v = 0;
    const cudaError_t e = device_limit(s, &v, device, id);
    if (e == cudaSuccess) *value = v;
    return e;
  }
  int cache_config(int device, int* value) const override {
    std::lock_guard<std::mutex> lock(g_cache_config_mu);
    const auto it = g_cache_config.find(device);
    *value = static_cast<int>(it == g_cache_config.end() ? cudaFuncCachePreferNone : it->second);
    return cudaSuccess;
  }
  int shared_mem_config(int, int* value) const override {
    *value = 1;   // cudaSharedMemBankSizeFourByte
    return cudaSuccess;
  }
  const char* error_name(int code) const override {
    const vgpu::cuda::ErrorInfo* e = vgpu::cuda::find_error(code);
    return e && e->runtime_name ? e->runtime_name : "unrecognized error code";
  }
  const char* error_string(int code) const override {
    const vgpu::cuda::ErrorInfo* e = vgpu::cuda::find_error(code);
    return e && e->runtime_name ? e->text : "unrecognized error code";
  }
};
}  // namespace

const vgpu::exec::devrt::Services& runtime_devrt_services() {
  static const RuntimeDevRt services;
  return services;
}

// The calling thread's capture mode, which decides which calls it may make while a capture is
// going on (capture_unsafe_gate). Each thread starts in Global mode. Measured on an RTX 3060: the
// value is kept as given, not validated -- 7 and -5 are stored and handed back by the next
// exchange, and behave as Global -- and a null pointer crashes the card's runtime, where this
// answers cudaErrorInvalidValue.
thread_local int t_capture_mode = cudaStreamCaptureModeGlobal;

static cudaError_t cudaThreadExchangeStreamCaptureMode_traced(cudaStreamCaptureMode* mode) {
  if (!mode) return cudaErrorInvalidValue;
  const int next = enum_value(*mode);
  std::memcpy(mode, &t_capture_mode, sizeof t_capture_mode);   // not cast: it may be no enumerator
  t_capture_mode = next;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode* mode) {
  return traced_call("cudaThreadExchangeStreamCaptureMode", cudaThreadExchangeStreamCaptureMode_traced, mode);
}

// ---- sharing memory between processes (IPC) ---------------------------------------
//
// A device pointer means nothing in another process, which is why these used to
// refuse. What can cross a process boundary is a file, and the memory backing
// already maps its slices MAP_SHARED -- so exporting an allocation moves it into
// a file of its own in the machine directory, mapped shared, still at the same
// device address (vgpu/memory.hpp). The importing process maps the same file at
// an address of its own. Both then read and write the same bytes, which is what
// the API promises, and a kernel in either process reaches them the way it
// reaches managed memory.
//
// The handle is 64 bytes, as CUDA's is, and carries only what the other process
// needs: the file's name inside the machine directory, its size, the device it
// belongs to, and the process that exported it.
namespace {

constexpr uint32_t kIpcMagic = 0x43504956;   // "VIPC"
constexpr uint32_t kIpcVersion = 1;

struct IpcMemPayload {
  uint32_t magic;
  uint32_t version;
  uint64_t size;
  uint32_t device;
  uint32_t pid;
  char id[40];       // file name, NUL-padded
};
static_assert(sizeof(IpcMemPayload) == CUDA_IPC_HANDLE_SIZE,
              "an IPC handle payload has to fit the handle CUDA defines");

struct IpcEventPayload {
  uint32_t magic;
  uint32_t version;
  uint32_t pid;
  uint32_t reserved;
  char unused[CUDA_IPC_HANDLE_SIZE - 16];
};
static_assert(sizeof(IpcEventPayload) == CUDA_IPC_HANDLE_SIZE, "same for an event handle");

std::string ipc_path(const char* id) { return vgpu::telemetry::default_path() + "/ipc-" + id; }

// Imported mappings, so close can undo exactly what open did.
std::mutex g_ipc_mu;
std::map<void*, int> g_ipc_open;   // pointer -> device it was mapped on

}  // namespace

static cudaError_t cudaIpcGetMemHandle_traced(cudaIpcMemHandle_t* handle, void* ptr) {
  return guard("cudaIpcGetMemHandle", [&](State& s) -> cudaError_t {
    if (!handle || !ptr) return cudaErrorInvalidValue;
    const auto addr = reinterpret_cast<uint64_t>(ptr);
    // Which device owns it, since the handle names it and the importer checks.
    int device = -1;
    for (int d = 0; d < s.rt->device_count(); ++d)
      if (s.rt->device(d).memory().owns(addr)) device = d;
    // cudaIpcGetMemHandle's documented errors do not include an
    // invalid-device-pointer, so a pointer that is not a device allocation is an
    // invalid value -- which is in that set.
    if (device < 0) return cudaErrorInvalidValue;
    static std::atomic<uint32_t> counter{0};
    char id[40] = {0};
    std::snprintf(id, sizeof id, "%x-%x", static_cast<unsigned>(::getpid()),
                  counter.fetch_add(1) + 1);
    IpcMemPayload p{};
    p.magic = kIpcMagic;
    p.version = kIpcVersion;
    p.device = static_cast<uint32_t>(device);
    p.pid = static_cast<uint32_t>(::getpid());
    std::memcpy(p.id, id, sizeof p.id);
    // Moves the allocation into the file and keeps this process's pointer
    // working; throws if `ptr` is not the base of a live allocation, which is
    // what CUDA refuses too.
    p.size = s.rt->device(device).memory().share(addr, ipc_path(id));
    std::memcpy(handle, &p, sizeof p);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* ptr) {
  return traced_call("cudaIpcGetMemHandle", cudaIpcGetMemHandle_traced, handle, ptr);
}

static cudaError_t cudaIpcOpenMemHandle_traced(void** ptr, cudaIpcMemHandle_t handle, unsigned int flags) {
  return guard("cudaIpcOpenMemHandle", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    // The only documented flag, and it is required.
    if (flags != cudaIpcMemLazyEnablePeerAccess) return cudaErrorInvalidValue;
    IpcMemPayload p{};
    std::memcpy(&p, &handle, sizeof p);
    if (p.magic != kIpcMagic || p.version != kIpcVersion || !p.size) return cudaErrorInvalidValue;
    // CUDA does not support opening a handle in the process that exported it,
    // and neither does this: the exporter already has the memory mapped.
    if (p.pid == static_cast<uint32_t>(::getpid())) {
      if (!quiet())
        std::fprintf(stderr, "[vgpu] cudaIpcOpenMemHandle: this handle was exported by this "
                             "process; a process cannot import its own memory\n");
      return cudaErrorInvalidValue;
    }
    char id[sizeof p.id + 1] = {0};
    std::memcpy(id, p.id, sizeof p.id);
    const int device = p.device < static_cast<uint32_t>(s.rt->device_count())
                           ? static_cast<int>(p.device) : t_current_device;
    const uint64_t va = s.rt->device(device).memory().adopt(ipc_path(id), p.size);
    *ptr = reinterpret_cast<void*>(va);
    // The memory belongs to the exporter's device, at an address of that
    // device's; cudaIpcMemLazyEnablePeerAccess makes it reachable from the
    // importer's devices too, so every other device maps the same bytes at
    // the same address (an importer whose current device differs from the
    // exporter's -- one GPU per process -- launches its kernels there).
    if (uint8_t* host = s.rt->device(device).memory().host_address(va, p.size))
      for (int d = 0; d < s.rt->device_count(); ++d)
        if (d != device) s.rt->device(d).memory().map_host(va, host, p.size);
    std::lock_guard<std::mutex> lock(g_ipc_mu);
    g_ipc_open[*ptr] = device;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaIpcOpenMemHandle(void** ptr, cudaIpcMemHandle_t handle, unsigned int flags) {
  return traced_call("cudaIpcOpenMemHandle", cudaIpcOpenMemHandle_traced, ptr, handle, flags);
}

static cudaError_t cudaIpcCloseMemHandle_traced(void* ptr) {
  return guard("cudaIpcCloseMemHandle", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    int device = -1;
    {
      std::lock_guard<std::mutex> lock(g_ipc_mu);
      auto it = g_ipc_open.find(ptr);
      if (it == g_ipc_open.end()) return cudaErrorInvalidValue;
      device = it->second;
      g_ipc_open.erase(it);
    }
    for (int d = 0; d < s.rt->device_count(); ++d)
      if (d != device) s.rt->device(d).memory().unmap_host(reinterpret_cast<uint64_t>(ptr));
    s.rt->device(device).memory().abandon(reinterpret_cast<uint64_t>(ptr));
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaIpcCloseMemHandle(void* ptr) {
  return traced_call("cudaIpcCloseMemHandle", cudaIpcCloseMemHandle_traced, ptr);
}



// Graphs are captured and replayed by running the work inline, so a captured
// graph has no node list to walk. Report an empty graph rather than a count a
// caller would then try to read nodes out of.

/* ===================================================================== */
/* Texture and surface objects                                           */
/*                                                                       */
/* A texture object is a handle over memory plus a description of how to */
/* read it. The kernel receives only the handle, so everything else has  */
/* to be recorded here for the launch to consult -- see                  */
/* include/vgpu/exec/texture.hpp.                                        */
/*                                                                       */
/* No texture cache is modelled: a fetch reads the same bytes an         */
/* ordinary load would, because VirtualGPU has no memory hierarchy to    */
/* model it against. Addressing and format conversion are implemented,   */
/* because those change results rather than timing.                      */
/* ===================================================================== */

namespace {

// A cudaArray here is device memory with its shape recorded alongside. Hardware
// stores arrays in an opaque, swizzled layout that only the texture units can
// address; nothing here depends on that layout, so a dense row-major buffer
// serves, and cudaMemcpy2DToArray is an ordinary strided copy.
// An array is dense row-major device memory here: row after row, then slice
// after slice (a 3D array's depth, a layered array's layers, a cubemap's six
// faces, a layered cubemap's 6 x layers faces), each row width x texel bytes.
struct ArrayRec {
  uint64_t base = 0;
  uint64_t bytes = 0;
  uint32_t width = 0, height = 0, depth = 0;   // as allocated: depth counts slices of any kind
  cudaChannelFormatDesc fmt{};
  uint32_t texel_bytes = 0;
  // For a block-compressed array, `width` and `height` count 4 x 4 blocks (and `texel_bytes` is a block's),
  // which is what the copies address; the array's size in texels is lw x lh.
  vgpu::cuda::TexFormat tf;
  uint32_t lw = 0, lh = 0;
  unsigned int flags = 0;                      // cudaArrayLayered, cudaArrayCubemap, ...
  int device = 0;
  bool blocky() const { return tf.block != vgpu::exec::BlockFormat::None; }
  uint64_t row_bytes() const { return uint64_t{width} * texel_bytes; }
  uint64_t slice_bytes() const { return row_bytes() * (height ? height : 1); }
  uint32_t slices() const { return depth ? depth : 1; }
};
std::unordered_map<uint64_t, ArrayRec> g_arrays;
uint64_t g_next_array = 1;

// A mipmapped array is a list of ordinary arrays, one per level, each
// max(1, size >> level) along every dimension; cudaGetMipmappedArrayLevel
// hands out the level's array handle.
struct MipmappedRec {
  std::vector<uint64_t> levels;   // array handles
  unsigned int flags = 0;
  int device = 0;
};
std::unordered_map<uint64_t, MipmappedRec> g_mipmapped;
uint64_t g_next_mipmapped = 1;

// A channel descriptor as the texture unit sees it, or false for one the card refuses.
bool format_of(const cudaChannelFormatDesc& f, vgpu::cuda::TexFormat* out) {
  return vgpu::cuda::texture_format_from_runtime(enum_value(f.f), f.x, f.y, f.z, f.w, out);
}
// What a sampled texel of this format takes in the descriptor's (virtual) layout.
uint32_t sampled_bytes(const vgpu::cuda::TexFormat& f) { return vgpu::cuda::sampled_texel_bytes(f); }
// Puts a format into a texture descriptor.
void apply_format(vgpu::exec::TextureDesc* d, const vgpu::cuda::TexFormat& f) {
  d->kind = f.kind;
  d->channels = f.channels;
  for (int i = 0; i < 4; ++i) d->channel_bits[i] = f.bits[i];
  d->block = f.block;
  d->packed_1010102 = f.packed_1010102;
  d->texel_bytes = sampled_bytes(f);
}

// `m` is the descriptor's integer (enum_value): a program may put any number there.
bool address_mode_of(int m, vgpu::exec::TexAddress* out) {
  switch (m) {
    case cudaAddressModeWrap: *out = vgpu::exec::TexAddress::Wrap; return true;
    case cudaAddressModeClamp: *out = vgpu::exec::TexAddress::Clamp; return true;
    case cudaAddressModeMirror: *out = vgpu::exec::TexAddress::Mirror; return true;
    case cudaAddressModeBorder: *out = vgpu::exec::TexAddress::Border; return true;
  }
  return false;
}

// Handles are ordinary integers on hardware too, and a kernel can only tell
// them apart by what the table says. Starting well above zero means a
// forgotten initialisation looks like the invalid handle it is.
uint64_t g_next_texobj = 0x1000;

// Fills in the parts of the descriptor that come from the resource, whichever kind it is. `format`
// receives the format the texels are in. The errors are the card's: a pointer that is null or not aligned
// to the texture alignment (512 bytes), or a pitch that is short of a row or not a multiple of 32, is
// cudaErrorInvalidValue; a channel descriptor that names no format is cudaErrorInvalidChannelDescriptor;
// an array that does not exist is cudaErrorInvalidResourceHandle.
cudaError_t fill_from_resource(const cudaResourceDesc* res, vgpu::exec::TextureDesc* d, vgpu::cuda::TexFormat* format) {
  switch (enum_value(res->resType)) {
    case cudaResourceTypeLinear: {
      vgpu::cuda::TexFormat f;
      if (!format_of(res->res.linear.desc, &f)) return cudaErrorInvalidChannelDescriptor;
      if (!res->res.linear.devPtr || reinterpret_cast<uint64_t>(res->res.linear.devPtr) % 512) return cudaErrorInvalidValue;
      if (f.block != vgpu::exec::BlockFormat::None) return cudaErrorNotSupported;   // block-compressed data in linear memory
      d->base = reinterpret_cast<uint64_t>(res->res.linear.devPtr);
      apply_format(d, f);
      d->width = static_cast<uint32_t>(res->res.linear.sizeInBytes / f.texel_bytes);
      d->height = 0;
      d->depth = 0;
      d->pitch_bytes = 0;
      *format = f;
      return cudaSuccess;
    }
    case cudaResourceTypePitch2D: {
      vgpu::cuda::TexFormat f;
      if (!format_of(res->res.pitch2D.desc, &f)) return cudaErrorInvalidChannelDescriptor;
      if (!res->res.pitch2D.devPtr || reinterpret_cast<uint64_t>(res->res.pitch2D.devPtr) % 512) return cudaErrorInvalidValue;
      if (f.block != vgpu::exec::BlockFormat::None) return cudaErrorNotSupported;
      if (res->res.pitch2D.pitchInBytes % 32 || res->res.pitch2D.pitchInBytes < res->res.pitch2D.width * f.texel_bytes)
        return cudaErrorInvalidValue;
      d->base = reinterpret_cast<uint64_t>(res->res.pitch2D.devPtr);
      apply_format(d, f);
      d->width = static_cast<uint32_t>(res->res.pitch2D.width);
      d->height = static_cast<uint32_t>(res->res.pitch2D.height);
      d->depth = 0;
      d->pitch_bytes = static_cast<uint32_t>(res->res.pitch2D.pitchInBytes);
      *format = f;
      return cudaSuccess;
    }
    case cudaResourceTypeArray:
    case cudaResourceTypeMipmappedArray: {
      const bool mip = enum_value(res->resType) == cudaResourceTypeMipmappedArray;
      const std::vector<uint64_t>* levels = nullptr;
      unsigned int flags = 0;
      uint64_t first = 0;
      if (mip) {
        auto it = g_mipmapped.find(reinterpret_cast<uint64_t>(res->res.mipmap.mipmap));
        if (it == g_mipmapped.end()) return cudaErrorInvalidResourceHandle;
        levels = &it->second.levels;
        if (levels->empty() || levels->size() > 17) return cudaErrorInvalidValue;
        flags = it->second.flags;
        first = levels->front();
      } else {
        first = reinterpret_cast<uint64_t>(res->res.array.array);
      }
      auto it = g_arrays.find(first);
      if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
      const ArrayRec& a = it->second;
      if (!mip) flags = a.flags;
      d->base = a.base;
      d->width = a.blocky() ? a.lw : a.width;
      d->height = a.blocky() ? a.lh : a.height;
      d->depth = a.depth;
      // Layered and cubemap (mipmapped) arrays: every level has all the layers (and faces), each of that
      // level's size; level 0's depth is the slice count.
      d->cubemap = flags & cudaArrayCubemap;
      if (flags & cudaArrayLayered) d->layers = d->cubemap ? a.depth / 6 : a.depth;
      if (d->cubemap || d->layers) d->depth = 0;
      d->pitch_bytes = a.width * a.texel_bytes;
      apply_format(d, a.tf);
      d->from_array = true;
      if (mip) {
        d->mip_levels = static_cast<uint32_t>(levels->size());
        for (size_t l = 0; l < levels->size(); ++l) d->level_base[l] = g_arrays.at((*levels)[l]).base;
      }
      *format = a.tf;
      return cudaSuccess;
    }
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

// The array records of one device, dropped by cudaDeviceReset along with the
// memory behind them.
static void forget_arrays_on(int device) {
  std::erase_if(g_arrays, [device](const auto& kv) { return kv.second.device == device; });
}

// The templated cudaCreateChannelDesc<T>() in the toolkit header is an inline
// that calls this, so it has to exist even though it computes nothing that
// needs a device.
VGPU_EXPORT cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w,
                                                        cudaChannelFormatKind f) {
  cudaChannelFormatDesc d;
  const vgpu_traced::KeptArgs<int, int, int, int, cudaChannelFormatKind> kept(x, y, z, w, f);
  note_kept(kept);
  vgpu::profiling::ApiCall call("cudaCreateChannelDesc");
  d.x = x;
  d.y = y;
  d.z = z;
  d.w = w;
  d.f = f;
  call.set_return_value(&d);
  return d;
}

static cudaError_t cudaMallocArray_traced(cudaArray_t* array, const cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocArray")) return unsafe_;
  return guard("cudaMallocArray", [&](State& s) -> cudaError_t {
    if (!array || !desc) return cudaErrorInvalidValue;
    (void)flags;  // cudaArraySurfaceLoadStore changes nothing about the storage here
    ArrayRec rec;
    rec.fmt = *desc;
    // Measured on an RTX 3060: a descriptor that names no format is cudaErrorInvalidChannelDescriptor, and a
    // block-compressed array cannot be a surface.
    if (!format_of(*desc, &rec.tf)) return cudaErrorInvalidChannelDescriptor;
    if (rec.blocky() && (flags & cudaArraySurfaceLoadStore)) return cudaErrorNotSupported;
    if (width == 0) return cudaErrorInvalidValue;
    rec.texel_bytes = rec.tf.texel_bytes;
    rec.lw = static_cast<uint32_t>(width);
    rec.lh = static_cast<uint32_t>(height);
    rec.width = rec.blocky() ? (rec.lw + 3) / 4 : rec.lw;
    rec.height = rec.blocky() ? (rec.lh + 3) / 4 : rec.lh;
    rec.depth = 0;
    rec.bytes = uint64_t{rec.width} * (rec.height ? rec.height : 1) * rec.texel_bytes;
    rec.device = t_current_device;
    rec.base = current(s).memory().alloc(rec.bytes);
    const uint64_t handle = g_next_array++;
    g_arrays[handle] = rec;
    *array = reinterpret_cast<cudaArray_t>(handle);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags) {
  return traced_call("cudaMallocArray", cudaMallocArray_traced, array, desc, width, height, flags);
}

// cudaMalloc3DArray: a 1D, 2D or 3D array, or with cudaArrayLayered a 1D or
// 2D layered one (extent.depth layers), or with cudaArrayCubemap a cubemap
// (width == height, depth 6) or a layered cubemap (depth 6 x layers).
static cudaError_t cudaMalloc3DArray_traced(cudaArray_t* array, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMalloc3DArray")) return unsafe_;
  return guard("cudaMalloc3DArray", [&](State& s) -> cudaError_t {
    if (!array || !desc) return cudaErrorInvalidValue;
    ArrayRec rec;
    rec.fmt = *desc;
    if (!format_of(*desc, &rec.tf)) return cudaErrorInvalidChannelDescriptor;
    if (rec.blocky() && (flags & cudaArraySurfaceLoadStore)) return cudaErrorNotSupported;
    rec.texel_bytes = rec.tf.texel_bytes;
    if (extent.width == 0) return cudaErrorInvalidValue;
    const bool layered = flags & cudaArrayLayered, cube = flags & cudaArrayCubemap;
    // Gather works on 2D arrays only; with a layered or cubemap flag the
    // hardware's runtime returns cudaErrorInvalidValue, and so does this.
    if ((flags & cudaArrayTextureGather) && (layered || cube || extent.depth)) return cudaErrorInvalidValue;
    if (cube) {
      if (extent.width != extent.height || extent.depth == 0 || extent.depth % 6 ||
          (!layered && extent.depth != 6))
        return cudaErrorInvalidValue;
    } else if (layered) {
      if (extent.depth == 0) return cudaErrorInvalidValue;
    } else if (extent.depth && !extent.height) {
      return cudaErrorInvalidValue;   // a 3D array has a height
    }
    rec.lw = static_cast<uint32_t>(extent.width);
    rec.lh = static_cast<uint32_t>(extent.height);
    rec.width = rec.blocky() ? (rec.lw + 3) / 4 : rec.lw;
    rec.height = rec.blocky() ? (rec.lh + 3) / 4 : rec.lh;
    rec.depth = static_cast<uint32_t>(extent.depth);
    rec.flags = flags;
    rec.bytes = rec.slice_bytes() * rec.slices();
    rec.device = t_current_device;
    rec.base = current(s).memory().alloc(rec.bytes);
    const uint64_t handle = g_next_array++;
    g_arrays[handle] = rec;
    *array = reinterpret_cast<cudaArray_t>(handle);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMalloc3DArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int flags) {
  return traced_call("cudaMalloc3DArray", cudaMalloc3DArray_traced, array, desc, extent, flags);
}

static cudaError_t cudaMallocMipmappedArray_traced(cudaMipmappedArray_t* out, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int numLevels, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocMipmappedArray")) return unsafe_;
  if (!out || !desc || numLevels == 0 || extent.width == 0) return cudaErrorInvalidValue;
  // The full chain from the extent is floor(log2(largest)) + 1 levels.
  const size_t largest = std::max({extent.width, extent.height, extent.depth});
  unsigned int full = 1;
  while ((size_t{1} << full) <= largest) ++full;
  if (numLevels > full) return cudaErrorInvalidValue;
  MipmappedRec rec;
  rec.flags = flags;
  rec.device = t_current_device;
  for (unsigned int l = 0; l < numLevels; ++l) {
    const bool layered = flags & (cudaArrayLayered | cudaArrayCubemap);
    cudaExtent e{std::max<size_t>(1, extent.width >> l),
                 extent.height ? std::max<size_t>(1, extent.height >> l) : 0,
                 layered ? extent.depth : (extent.depth ? std::max<size_t>(1, extent.depth >> l) : 0)};
    cudaArray_t a = nullptr;
    const cudaError_t err = cudaMalloc3DArray(&a, desc, e, flags);
    if (err != cudaSuccess) {
      for (uint64_t h : rec.levels) cudaFreeArray(reinterpret_cast<cudaArray_t>(h));
      return err;
    }
    rec.levels.push_back(reinterpret_cast<uint64_t>(a));
  }
  const uint64_t handle = g_next_mipmapped++;
  g_mipmapped[handle] = std::move(rec);
  *out = reinterpret_cast<cudaMipmappedArray_t>(handle);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t* out, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int numLevels, unsigned int flags) {
  return traced_call("cudaMallocMipmappedArray", cudaMallocMipmappedArray_traced, out, desc, extent, numLevels, flags);
}

static cudaError_t cudaGetMipmappedArrayLevel_traced(cudaArray_t* level, cudaMipmappedArray_const_t mm, unsigned int l) {
  auto it = g_mipmapped.find(reinterpret_cast<uint64_t>(mm));
  if (!level || it == g_mipmapped.end()) return cudaErrorInvalidResourceHandle;
  if (l >= it->second.levels.size()) return cudaErrorInvalidValue;
  *level = reinterpret_cast<cudaArray_t>(it->second.levels[l]);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t* level, cudaMipmappedArray_const_t mm, unsigned int l) {
  return traced_call("cudaGetMipmappedArrayLevel", cudaGetMipmappedArrayLevel_traced, level, mm, l);
}

static cudaError_t cudaFreeMipmappedArray_traced(cudaMipmappedArray_t mm) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaFreeMipmappedArray")) return unsafe_;
  auto it = g_mipmapped.find(reinterpret_cast<uint64_t>(mm));
  if (it == g_mipmapped.end()) return cudaErrorInvalidValue;
  for (uint64_t h : it->second.levels) cudaFreeArray(reinterpret_cast<cudaArray_t>(h));
  g_mipmapped.erase(it);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t mm) {
  return traced_call("cudaFreeMipmappedArray", cudaFreeMipmappedArray_traced, mm);
}

static cudaError_t cudaArrayGetInfo_traced(cudaChannelFormatDesc* desc, cudaExtent* extent, unsigned int* flags, cudaArray_t array) {
  return guard("cudaArrayGetInfo", [&](State&) -> cudaError_t {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(array));
    if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
    if (desc) *desc = it->second.fmt;
    if (extent) {
      const ArrayRec& a = it->second;
      *extent = a.blocky() ? cudaExtent{a.lw, a.lh, a.depth} : cudaExtent{a.width, a.height, a.depth};
    }
    if (flags) *flags = it->second.flags;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc* desc, cudaExtent* extent, unsigned int* flags, cudaArray_t array) {
  return traced_call("cudaArrayGetInfo", cudaArrayGetInfo_traced, desc, extent, flags, array);
}

// The pitch and ysize of a pitched end of a 3D copy of `rows` rows of `row` bytes in each of `depth` slices, as an
// RTX 3060 (CUDA 13.0) checks them, like copy2d_pitch_error for a 2D copy:
//   - more than one slice needs a ysize of at least the rows (0 is not "unset" here): cudaErrorInvalidPitchValue;
//   - more than one row or slice needs a pitch that holds the row from pos.x: cudaErrorInvalidPitchValue;
//   - a single row of a single slice has no next one, so a pitch of 0 is accepted, and only a pitch that is set and too
//     narrow is refused, as an invalid value (the 3D form of the one-row cudaMemcpy2D);
//   - a ysize that is set must hold the rows from pos.y: cudaErrorInvalidValue.
static cudaError_t copy3d_pitched_error(const cudaPitchedPtr& ptr, const cudaPos& pos, uint64_t row, uint64_t rows,
                                        uint64_t depth) {
  if (depth > 1 && ptr.ysize < rows) return cudaErrorInvalidPitchValue;
  if (rows > 1 || depth > 1) {
    if (pos.x + row > ptr.pitch) return cudaErrorInvalidPitchValue;
  } else if (ptr.pitch != 0 && pos.x + row > ptr.pitch) {
    return cudaErrorInvalidValue;
  }
  if (ptr.ysize != 0 && pos.y + rows > ptr.ysize) return cudaErrorInvalidValue;
  return cudaSuccess;
}

// cudaMemcpy3D: a box of rows between arrays and pitched memory, in any
// combination. With an array on either side the extent's width and that side's
// x position count elements; for pitched memory they count bytes. Each row goes
// through cudaMemcpy, which resolves host and device memory as for any copy.
static cudaError_t cudaMemcpy3D_traced(const cudaMemcpy3DParms* p) {
  if (!p) return cudaErrorInvalidValue;
  if (p->extent.width && p->extent.height && p->extent.depth && copy_kind_known(p->kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  if (p->srcArray && p->srcPtr.ptr) return cudaErrorInvalidValue;
  if (p->dstArray && p->dstPtr.ptr) return cudaErrorInvalidValue;
  const ArrayRec* sa = nullptr;
  const ArrayRec* da = nullptr;
  if (p->srcArray) {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(p->srcArray));
    if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
    sa = &it->second;
  }
  if (p->dstArray) {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(p->dstArray));
    if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
    da = &it->second;
  }
  if ((!sa && !p->srcPtr.ptr) || (!da && !p->dstPtr.ptr)) return cudaErrorInvalidValue;
  // Block-compressed arrays hold 4 x 4 blocks: the extent and the array's side of the positions are in
  // texels, and cover whole blocks.
  cudaExtent ext = p->extent;
  cudaPos spos = p->srcPos, dpos = p->dstPos;
  if ((sa && sa->blocky()) || (da && da->blocky())) {
    ext.width = (ext.width + 3) / 4;
    ext.height = ext.height ? (ext.height + 3) / 4 : 0;
    if (sa && sa->blocky()) spos.x /= 4, spos.y /= 4;
    if (da && da->blocky()) dpos.x /= 4, dpos.y /= 4;
  }
  if (sa && da && sa->texel_bytes != da->texel_bytes) return cudaErrorInvalidValue;
  const uint64_t elem = sa ? sa->texel_bytes : (da ? da->texel_bytes : 1);
  const uint64_t row = ext.width * elem;
  const uint64_t rows = ext.height;
  const uint64_t depth = ext.depth;
  // An extent with any side 0 copies nothing, arrays included, and its pitches are not checked (an RTX 3060's
  // answer to 8 x 0 x 1 or 8 x 1 x 0 is success, with nothing written).
  if (row == 0 || rows == 0 || depth == 0) return cudaSuccess;
  auto in_array = [](const ArrayRec& a, const cudaPos& pos, uint64_t w, uint64_t h, uint64_t d) {
    return pos.x + w <= a.width && pos.y + h <= (a.height ? a.height : 1) && pos.z + d <= a.slices();
  };
  if (sa && !in_array(*sa, spos, ext.width, rows, depth)) return cudaErrorInvalidValue;
  if (da && !in_array(*da, dpos, ext.width, rows, depth)) return cudaErrorInvalidValue;
  if (!sa)
    if (const cudaError_t e = copy3d_pitched_error(p->srcPtr, spos, row, rows, depth)) return e;
  if (!da)
    if (const cudaError_t e = copy3d_pitched_error(p->dstPtr, dpos, row, rows, depth)) return e;
  auto address = [&](const ArrayRec* a, const cudaPitchedPtr& ptr, const cudaPos& pos, uint64_t y,
                     uint64_t z) -> char* {
    if (a)
      return reinterpret_cast<char*>(a->base + (pos.z + z) * a->slice_bytes() +
                                     (pos.y + y) * a->row_bytes() + pos.x * a->texel_bytes);
    const uint64_t ysize = ptr.ysize ? ptr.ysize : rows;
    return static_cast<char*>(ptr.ptr) + ((pos.z + z) * ysize + pos.y + y) * ptr.pitch + pos.x;
  };
  for (uint64_t z = 0; z < depth; ++z)
    for (uint64_t y = 0; y < rows; ++y) {
      const cudaError_t e = cudaMemcpy(address(da, p->dstPtr, dpos, y, z),
                                       address(sa, p->srcPtr, spos, y, z), row, p->kind);
      if (e != cudaSuccess) return e;
    }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy3D", cudaMemcpy3D_traced, p);
}

static cudaError_t cudaMemcpy3DAsync_traced(const cudaMemcpy3DParms* p, cudaStream_t stream) {
  if (p && p->extent.width && p->extent.height && p->extent.depth && copy_kind_known(p->kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  // A copy captured into a graph records its shape, an array's end of it included (measured on an
  // RTX 3060: one memcpy node).
  if (p && capture_active(stream)) {
    cudaError_t rc = cudaSuccess;
    vgpu_record_copy_if_capturing(*p, stream, &rc);
    return rc;
  }
  // Behind a host function that has not finished: a copy between pitched pointers is queued after it (#634); one with
  // an array at either end waits for it here.
  if (p && !p->srcArray && !p->dstArray && p->srcPtr.ptr && p->dstPtr.ptr) {
    const cudaMemcpy3DParms c = *p;
    const uint64_t row = c.extent.width, rows = c.extent.height, depth = c.extent.depth;
    // The bytes from the box's first to its last, at the addresses cudaMemcpy3D copies.
    auto span = [&](const cudaPitchedPtr& ptr, const cudaPos& pos, const void** lo) -> uint64_t {
      const uint64_t ysize = ptr.ysize ? ptr.ysize : rows;
      *lo = static_cast<const char*>(ptr.ptr) + (pos.z * ysize + pos.y) * ptr.pitch + pos.x;
      return ((depth - 1) * ysize + (rows - 1)) * ptr.pitch + row;
    };
    const void* src_lo = nullptr;
    const void* dst_lo = nullptr;
    const uint64_t src_n = span(c.srcPtr, c.srcPos, &src_lo), dst_n = span(c.dstPtr, c.dstPos, &dst_lo);
    if (row != 0 && rows != 0 && depth != 0 &&
        copy3d_pitched_error(c.srcPtr, c.srcPos, row, rows, depth) == cudaSuccess &&
        copy3d_pitched_error(c.dstPtr, c.dstPos, row, rows, depth) == cudaSuccess &&
        async_defer(
            stream,
            [&](State& s) { return stream_ordered_copy(s, const_cast<void*>(dst_lo), dst_n, src_lo, src_n, c.kind); },
            [=] {
              StreamContextScope in_stream(stream);
              return cudaMemcpy3D(&c);
            }))
      return cudaSuccess;
  }
  async_order(stream);   // the stream's own order, not the legacy default stream's that cudaMemcpy3D follows
  OrderedScope ordered;
  return cudaMemcpy3D(p);
}

VGPU_EXPORT cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* p, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy3DAsync", cudaMemcpy3DAsync_traced, p, stream);
}

static cudaError_t cudaFreeArray_traced(cudaArray_t array) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaFreeArray")) return unsafe_;
  return guard("cudaFreeArray", [&](State& s) -> cudaError_t {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(array));
    if (it == g_arrays.end()) return cudaErrorInvalidValue;
    s.rt->device(it->second.device).memory().free(it->second.base);
    g_arrays.erase(it);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaFreeArray(cudaArray_t array) {
  return traced_call("cudaFreeArray", cudaFreeArray_traced, array);
}

static cudaError_t cudaGetChannelDesc_traced(cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  return guard("cudaGetChannelDesc", [&](State&) -> cudaError_t {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(array));
    if (!desc || it == g_arrays.end()) return cudaErrorInvalidValue;
    *desc = it->second.fmt;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  return traced_call("cudaGetChannelDesc", cudaGetChannelDesc_traced, desc, array);
}

// Copies into and out of an array. The array is dense row-major here, so these
// are strided copies; on hardware they also convert between the linear source
// and the array's swizzled layout, which is exactly the detail nothing outside
// the texture unit is allowed to depend on.
static cudaError_t cudaMemcpy2DToArray_traced(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  return guard("cudaMemcpy2DToArray", [&](State& s) -> cudaError_t {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(dst));
    if (it == g_arrays.end() || !src) return cudaErrorInvalidValue;
    const ArrayRec& a = it->second;
    const uint64_t dpitch = uint64_t{a.width} * a.texel_bytes;
    if (wOffset + width > dpitch || hOffset + height > (a.height ? a.height : 1))
      return cudaErrorInvalidValue;
    vgpu::MemoryManager& mem = s.rt->device(a.device).memory();
    for (size_t row = 0; row < height; ++row) {
      const uint64_t d = a.base + (hOffset + row) * dpitch + wOffset;
      const uint8_t* srow = static_cast<const uint8_t*>(src) + row * spitch;
      if (kind == cudaMemcpyDeviceToDevice) {
        // Device to device: stage the row rather than assuming the two live in
        // one address space, which they need not.
        std::vector<uint8_t> stage(width);
        mem.read(reinterpret_cast<uint64_t>(srow), stage.data(), width);
        mem.write(d, stage.data(), width);
      } else {
        mem.write(d, srow, width);
      }
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DToArray", cudaMemcpy2DToArray_traced, dst, wOffset, hOffset, src, spitch, width, height, kind);
}

static cudaError_t cudaMemcpy2DFromArray_traced(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  return guard("cudaMemcpy2DFromArray", [&](State& s) -> cudaError_t {
    auto it = g_arrays.find(reinterpret_cast<uint64_t>(src));
    if (it == g_arrays.end() || !dst) return cudaErrorInvalidValue;
    const ArrayRec& a = it->second;
    const uint64_t spitch = uint64_t{a.width} * a.texel_bytes;
    if (wOffset + width > spitch || hOffset + height > (a.height ? a.height : 1))
      return cudaErrorInvalidValue;
    vgpu::MemoryManager& mem = s.rt->device(a.device).memory();
    for (size_t row = 0; row < height; ++row) {
      const uint64_t srow = a.base + (hOffset + row) * spitch + wOffset;
      uint8_t* drow = static_cast<uint8_t*>(dst) + row * dpitch;
      if (kind == cudaMemcpyDeviceToDevice) {
        std::vector<uint8_t> stage(width);
        mem.read(srow, stage.data(), width);
        mem.write(reinterpret_cast<uint64_t>(drow), stage.data(), width);
      } else {
        mem.read(srow, drow, width);
      }
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DFromArray", cudaMemcpy2DFromArray_traced, dst, dpitch, src, wOffset, hOffset, width, height, kind);
}

// The deprecated 1D copies into and out of an array. They see the array as its
// rows laid end to end: wOffset (bytes) and hOffset (rows) name where to
// start, and a copy longer than the rest of the row carries on into the next,
// as an RTX 3060 carries it. Past the end of the array is INVALID_VALUE, and a
// kind that points the wrong way is INVALID_MEMCPY_DIRECTION.
namespace {
cudaError_t array_span(State&, cudaArray_const_t array, size_t wOffset, size_t hOffset, size_t count,
                       uint64_t* at) {
  auto it = g_arrays.find(reinterpret_cast<uint64_t>(array));
  if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
  const ArrayRec& a = it->second;
  const uint64_t start = uint64_t{hOffset} * a.row_bytes() + wOffset;
  if (start > a.bytes || count > a.bytes - start) return cudaErrorInvalidValue;
  *at = a.base + start;
  return cudaSuccess;
}
}  // namespace

static cudaError_t copy_to_array(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                 size_t count, cudaMemcpyKind kind) {
  uint64_t at = 0;
  const cudaError_t e = guard("cudaMemcpyToArray", [&](State& s) -> cudaError_t {
    if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault)
      return cudaErrorInvalidMemcpyDirection;
    if (const cudaError_t rc = array_span(s, dst, wOffset, hOffset, count, &at); rc != cudaSuccess) return rc;
    return !src && count ? cudaErrorInvalidValue : cudaSuccess;
  });
  if (e != cudaSuccess || count == 0) return e;
  return cudaMemcpy(reinterpret_cast<void*>(at), src, count, kind);
}

static cudaError_t copy_from_array(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset,
                                   size_t count, cudaMemcpyKind kind) {
  uint64_t at = 0;
  const cudaError_t e = guard("cudaMemcpyFromArray", [&](State& s) -> cudaError_t {
    if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault)
      return cudaErrorInvalidMemcpyDirection;
    if (!dst) return cudaErrorInvalidValue;
    return array_span(s, src, wOffset, hOffset, count, &at);
  });
  if (e != cudaSuccess || count == 0) return e;
  return cudaMemcpy(dst, reinterpret_cast<const void*>(at), count, kind);
}

static cudaError_t cudaMemcpyToArray_traced(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  return copy_to_array(dst, wOffset, hOffset, src, count, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyToArray", cudaMemcpyToArray_traced, dst, wOffset, hOffset, src, count, kind);
}
static cudaError_t cudaMemcpyFromArray_traced(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  return copy_from_array(dst, src, wOffset, hOffset, count, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyFromArray", cudaMemcpyFromArray_traced, dst, src, wOffset, hOffset, count, kind);
}

static cudaError_t cudaMemcpyArrayToArray_traced(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t count, cudaMemcpyKind kind) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  uint64_t to = 0, from = 0;
  const cudaError_t e = guard("cudaMemcpyArrayToArray", [&](State& s) -> cudaError_t {
    if (kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
    if (const cudaError_t rc = array_span(s, dst, wOffsetDst, hOffsetDst, count, &to); rc != cudaSuccess)
      return rc;
    return array_span(s, src, wOffsetSrc, hOffsetSrc, count, &from);
  });
  if (e != cudaSuccess || count == 0) return e;
  return cudaMemcpy(reinterpret_cast<void*>(to), reinterpret_cast<const void*>(from), count,
                    cudaMemcpyDeviceToDevice);
}

VGPU_EXPORT cudaError_t cudaMemcpyArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t count, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyArrayToArray", cudaMemcpyArrayToArray_traced, dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, count, kind);
}

// Streams are synchronous. Captured, a copy to or from an array is one memcpy node, as on an RTX 3060:
// the box of the array it covers and the pitched memory on its other side. The byte count of the 1D
// forms must be whole elements, inside one row or whole rows from column 0 (a count that
// starts mid-row and runs on into the next is not a box, and is recorded as a host-side copy instead).
static bool capture_array_box(cudaStream_t stream, cudaArray_t to, cudaArray_const_t from, size_t wOffset,
                              size_t hOffset, void* ptr, size_t pitch, size_t width_bytes, size_t height,
                              cudaMemcpyKind kind, const std::function<cudaError_t()>& fallback,
                              cudaError_t* rc) {
  if (!capture_active(stream)) return false;
  cudaArray_const_t array = to ? to : from;
  const auto it = g_arrays.find(reinterpret_cast<uint64_t>(array));
  if (it == g_arrays.end()) {
    *rc = cudaErrorInvalidResourceHandle;
    return true;
  }
  const ArrayRec& a = it->second;
  const uint64_t e = a.texel_bytes;
  *rc = cudaSuccess;
  if (!ptr || !e || wOffset % e || width_bytes % e) {
    *rc = cudaErrorInvalidValue;
    return true;
  }
  if (width_bytes == 0 || height == 0) return true;   // nothing to copy: no node
  uint64_t w = width_bytes / e, h = height;
  if (height == 1 && wOffset < a.row_bytes() && width_bytes > a.row_bytes() - wOffset) {
    if (wOffset != 0 || width_bytes % a.row_bytes() != 0) {
      // Starts mid-row and runs into the next: not a box. It runs when the graph does, as a
      // host-side copy.
      if (!vgpu_record_host_op_if_capturing(stream, [fallback] { (void)fallback(); })) *rc = cudaErrorInvalidValue;
      return true;
    }
    h = width_bytes / a.row_bytes();   // whole rows from column 0
    w = a.width;
    pitch = a.row_bytes();
  }
  cudaMemcpy3DParms p{};
  const cudaPitchedPtr pp{ptr, pitch, static_cast<size_t>(w * e), static_cast<size_t>(h)};
  if (to) {
    p.dstArray = to;
    p.dstPos = cudaPos{static_cast<size_t>(wOffset / e), hOffset, 0};
    p.srcPtr = pp;
  } else {
    p.srcArray = const_cast<cudaArray_t>(from);
    p.srcPos = cudaPos{static_cast<size_t>(wOffset / e), hOffset, 0};
    p.dstPtr = pp;
  }
  p.extent = cudaExtent{static_cast<size_t>(w), static_cast<size_t>(h), 1};
  p.kind = kind;
  vgpu_record_copy_if_capturing(p, stream, rc);
  return true;
}
static cudaError_t cudaMemcpyToArrayAsync_traced(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  cudaError_t rc = cudaSuccess;
  if (capture_array_box(stream, dst, nullptr, wOffset, hOffset, const_cast<void*>(src), count, count, 1, kind,
                        [=] { return copy_to_array(dst, wOffset, hOffset, src, count, kind); }, &rc))
    return rc;
  return copy_to_array(dst, wOffset, hOffset, src, count, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyToArrayAsync", cudaMemcpyToArrayAsync_traced, dst, wOffset, hOffset, src, count, kind, stream);
}
static cudaError_t cudaMemcpyFromArrayAsync_traced(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
  if (count != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  cudaError_t rc = cudaSuccess;
  if (capture_array_box(stream, nullptr, src, wOffset, hOffset, dst, count, count, 1, kind,
                        [=] { return copy_from_array(dst, src, wOffset, hOffset, count, kind); }, &rc))
    return rc;
  return copy_from_array(dst, src, wOffset, hOffset, count, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpyFromArrayAsync(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpyFromArrayAsync", cudaMemcpyFromArrayAsync_traced, dst, src, wOffset, hOffset, count, kind, stream);
}

// The 2D copies into and out of an array have asynchronous forms too. Streams
// are synchronous, so each is the plain copy; captured, each is one memcpy node (capture_array_box).
static cudaError_t cudaMemcpy2DToArrayAsync_traced(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  cudaError_t rc = cudaSuccess;
  if (height != 1 && spitch < width) return cudaErrorInvalidPitchValue;
  if (capture_array_box(stream, dst, nullptr, wOffset, hOffset, const_cast<void*>(src), spitch, width, height, kind,
                        [=] { return cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind); },
                        &rc))
    return rc;
  return cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DToArrayAsync", cudaMemcpy2DToArrayAsync_traced, dst, wOffset, hOffset, src, spitch, width, height, kind, stream);
}
static cudaError_t cudaMemcpy2DFromArrayAsync_traced(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  cudaError_t rc = cudaSuccess;
  if (height != 1 && dpitch < width) return cudaErrorInvalidPitchValue;
  if (capture_array_box(stream, nullptr, src, wOffset, hOffset, dst, dpitch, width, height, kind,
                        [=] { return cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width, height, kind); },
                        &rc))
    return rc;
  return cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width, height, kind);
}

VGPU_EXPORT cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DFromArrayAsync", cudaMemcpy2DFromArrayAsync_traced, dst, dpitch, src, wOffset, hOffset, width, height, kind, stream);
}

// An array to an array, `height` rows of `width` bytes, each starting at its
// own (wOffset, hOffset). The arrays are dense and row-major here, as in the
// other array copies; a row may not run past the end of either array's row,
// nor the copy past its last row.
static cudaError_t cudaMemcpy2DArrayToArray_traced(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, cudaMemcpyKind kind) {
  if (width != 0 && height != 0 && copy_kind_known(kind)) if (const cudaError_t legacy_ = legacy_capture_gate(nullptr)) return legacy_;
  return guard("cudaMemcpy2DArrayToArray", [&](State& s) -> cudaError_t {
    if (kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
    auto d = g_arrays.find(reinterpret_cast<uint64_t>(dst));
    auto f = g_arrays.find(reinterpret_cast<uint64_t>(src));
    if (d == g_arrays.end() || f == g_arrays.end()) return cudaErrorInvalidResourceHandle;
    const ArrayRec& to = d->second;
    const ArrayRec& from = f->second;
    auto rows = [](const ArrayRec& a) { return uint64_t{a.height ? a.height : 1}; };
    // Sums of size_t offsets and extents are checked against the array before
    // anything is added to an address.
    if (width > to.row_bytes() || wOffsetDst > to.row_bytes() - width || width > from.row_bytes() ||
        wOffsetSrc > from.row_bytes() - width)
      return cudaErrorInvalidValue;
    if (height > rows(to) || hOffsetDst > rows(to) - height || height > rows(from) ||
        hOffsetSrc > rows(from) - height)
      return cudaErrorInvalidValue;
    vgpu::MemoryManager& mem = s.rt->device(to.device).memory();
    vgpu::MemoryManager& src_mem = s.rt->device(from.device).memory();
    std::vector<uint8_t> stage(width);
    for (size_t row = 0; row < height; ++row) {
      src_mem.read(from.base + (hOffsetSrc + row) * from.row_bytes() + wOffsetSrc, stage.data(), width);
      mem.write(to.base + (hOffsetDst + row) * to.row_bytes() + wOffsetDst, stage.data(), width);
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, cudaMemcpyKind kind) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemcpy2DArrayToArray", cudaMemcpy2DArrayToArray_traced, dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, width, height, kind);
}

// What a texture or surface object was made from, kept so the Get*Desc calls
// can hand it back: the resource descriptor and, for a texture, the texture
// descriptor (all zeros when it was made with none). Keyed by the object's
// handle and held under the API lock, like the table it describes.
namespace {
struct ObjectDescs {
  cudaResourceDesc res;
  cudaTextureDesc tex;
  bool has_view = false;
  cudaResourceViewDesc view{};
};
std::unordered_map<uint64_t, ObjectDescs> g_object_descs;
}  // namespace

// A resource view: see vgpu::cuda::apply_view_format (texture_formats.hpp), shared with the driver.
cudaError_t apply_view(const cudaResourceViewDesc* v, const cudaResourceDesc* res, vgpu::exec::TextureDesc* d,
                       vgpu::cuda::TexFormat* format) {
  const bool array = enum_value(res->resType) == cudaResourceTypeArray ||
                     enum_value(res->resType) == cudaResourceTypeMipmappedArray;
  return static_cast<cudaError_t>(vgpu::cuda::apply_view_format(
      enum_value(v->format), v->width, v->height, v->depth, v->firstMipmapLevel, v->lastMipmapLevel,
      v->firstLayer, v->lastLayer, array, d, format));
}

static cudaError_t cudaCreateTextureObject_traced(cudaTextureObject_t* out, const cudaResourceDesc* res, const cudaTextureDesc* tex, const cudaResourceViewDesc* view) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaCreateTextureObject")) return unsafe_;
  return guard("cudaCreateTextureObject", [&](State& s) -> cudaError_t {
    if (!out || !res) return cudaErrorInvalidValue;
    vgpu::exec::TextureDesc d;
    d.object = vgpu::exec::TexKind::Texture;
    vgpu::cuda::TexFormat format;
    if (cudaError_t e = fill_from_resource(res, &d, &format); e != cudaSuccess) return e;
    // The read mode, filter and sRGB flag are checked against the resource's own format, not the view's
    // (measured on an RTX 3060: a uint2 array viewed as BC1 takes the element-type read, which a 32-bit
    // integer array allows, and refuses the normalized one with cudaErrorInvalidNormSetting, whatever the
    // view is); what a fetch returns is the view's format, though.
    const vgpu::cuda::TexFormat checked_format = format;
    bool normalized_read = false;
    if (tex) {
      for (int i = 0; i < 3; ++i)
        if (!address_mode_of(enum_value(tex->addressMode[i]), &d.address[i])) return cudaErrorInvalidValue;
      const int filter = enum_value(tex->filterMode), mipfilter = enum_value(tex->mipmapFilterMode);
      if ((filter != cudaFilterModePoint && filter != cudaFilterModeLinear) ||
          (mipfilter != cudaFilterModePoint && mipfilter != cudaFilterModeLinear))
        return cudaErrorInvalidValue;
      // Only a cubemap can be seamless.
      if (tex->seamlessCubemap && !d.cubemap) return cudaErrorInvalidValue;
      // The read mode, the filter and the sRGB flag against the format; the card's answers (see
      // texture_read_check). A read mode that is neither is the element type, as the card takes it.
      normalized_read = enum_value(tex->readMode) == cudaReadModeNormalizedFloat;
      if (const int bad = vgpu::cuda::texture_read_check(checked_format, normalized_read,
                                                         filter == cudaFilterModeLinear, tex->sRGB != 0))
        return static_cast<cudaError_t>(bad);
      // Linear filtering and sRGB decoding are done at the fetch, as the
      // texture unit does them. Anisotropy is kept as given (the card accepts any value): it
      // sharpens the blend between two levels of an explicit-level fetch (tex_mip_lod), and
      // acts on nothing else a fetch with no derivatives does.
      d.max_anisotropy = tex->maxAnisotropy;
      if (filter == cudaFilterModeLinear) d.filter = vgpu::exec::TexFilter::Linear;
      d.srgb = tex->sRGB != 0;
      // What border addressing returns outside the texture, converted to the
      // texture's format at the fetch.
      static_assert(sizeof d.border_bits == sizeof tex->borderColor);
      std::memcpy(d.border_bits, tex->borderColor, sizeof d.border_bits);
      d.normalized_coords = tex->normalizedCoords != 0;
      // Mip selection, held as the hardware does in 1/256ths of a level,
      // truncated toward zero.
      auto q = [](float v) { return static_cast<int32_t>(std::trunc(std::clamp(v, -1e6f, 1e6f) * 256)); };
      d.mip_filter = mipfilter == cudaFilterModeLinear ? vgpu::exec::TexFilter::Linear
                                                       : vgpu::exec::TexFilter::Point;
      d.mip_bias = q(tex->mipmapLevelBias);
      d.mip_bias_exact = std::isfinite(tex->mipmapLevelBias)
                             ? static_cast<double>(std::clamp(tex->mipmapLevelBias, -1e6f, 1e6f)) * 256 : 0.0;
      d.mip_min = q(tex->minMipmapLevelClamp);
      d.mip_max = q(tex->maxMipmapLevelClamp);
    } else if (const int bad = vgpu::cuda::texture_read_check(checked_format, false, false, false)) {
      return static_cast<cudaError_t>(bad);   // a format that only a normalized read can take, with no descriptor
    }
    // The view is checked after the read mode (the card's order: a bad view with a bad read mode answers the read
    // mode's error).
    if (view) {
      if (cudaError_t e = apply_view(view, res, &d, &format); e != cudaSuccess) return e;
    }
    d.read_as_normalized_float = normalized_read || format.norm_only || format.packed_1010102;
    const uint64_t handle = g_next_texobj++;
    current(s).textures()[handle] = d;
    ObjectDescs od{*res, tex ? *tex : cudaTextureDesc{}};
    if (view) {
      od.has_view = true;
      od.view = *view;
    }
    g_object_descs[handle] = od;
    *out = static_cast<cudaTextureObject_t>(handle);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaCreateTextureObject(cudaTextureObject_t* out, const cudaResourceDesc* res, const cudaTextureDesc* tex, const cudaResourceViewDesc* view) {
  return traced_call("cudaCreateTextureObject", cudaCreateTextureObject_traced, out, res, tex, view);
}

static cudaError_t cudaDestroyTextureObject_traced(cudaTextureObject_t obj) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaDestroyTextureObject")) return unsafe_;
  // An RTX 3060 (CUDA 13.0 runtime) answers cudaSuccess, and leaves the last error alone, for a handle that is no
  // object too: 0 (the value a program's handle member starts at, which MaCh3 destroys unconditionally: #618), one
  // never made, and one already destroyed. Inside a global-mode capture it is still refused, as above.
  return guard("cudaDestroyTextureObject", [&](State& s) -> cudaError_t {
    g_object_descs.erase(static_cast<uint64_t>(obj));
    current(s).textures().erase(static_cast<uint64_t>(obj));
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDestroyTextureObject(cudaTextureObject_t obj) {
  return traced_call("cudaDestroyTextureObject", cudaDestroyTextureObject_traced, obj);
}

static cudaError_t cudaCreateSurfaceObject_traced(cudaSurfaceObject_t* out, const cudaResourceDesc* res) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaCreateSurfaceObject")) return unsafe_;
  return guard("cudaCreateSurfaceObject", [&](State& s) -> cudaError_t {
    if (!out || !res) return cudaErrorInvalidValue;
    vgpu::exec::TextureDesc d;
    d.object = vgpu::exec::TexKind::Surface;
    vgpu::cuda::TexFormat format;
    if (cudaError_t e = fill_from_resource(res, &d, &format); e != cudaSuccess) return e;
    // A block-compressed array cannot be read or written as a surface (measured on an RTX 3060).
    if (format.block != vgpu::exec::BlockFormat::None) return cudaErrorInvalidValue;
    const uint64_t handle = g_next_texobj++;
    current(s).textures()[handle] = d;
    g_object_descs[handle] = ObjectDescs{*res, cudaTextureDesc{}};
    *out = static_cast<cudaSurfaceObject_t>(handle);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* out, const cudaResourceDesc* res) {
  return traced_call("cudaCreateSurfaceObject", cudaCreateSurfaceObject_traced, out, res);
}

static cudaError_t cudaDestroySurfaceObject_traced(cudaSurfaceObject_t obj) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaDestroySurfaceObject")) return unsafe_;
  return guard("cudaDestroySurfaceObject", [&](State& s) -> cudaError_t {
    g_object_descs.erase(static_cast<uint64_t>(obj));
    current(s).textures().erase(static_cast<uint64_t>(obj));
    return cudaSuccess;   // (whether there was one: see cudaDestroyTextureObject)
  });
}

VGPU_EXPORT cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t obj) {
  return traced_call("cudaDestroySurfaceObject", cudaDestroySurfaceObject_traced, obj);
}

// The descriptors an object was created with. A texture object made here never
// has a resource view -- cudaCreateTextureObject refuses one -- and the
// documented answer for an object with none is cudaErrorInvalidValue.
static cudaError_t cudaGetTextureObjectResourceDesc_traced(cudaResourceDesc* desc, cudaTextureObject_t obj) {
  return guard("cudaGetTextureObjectResourceDesc", [&](State& s) -> cudaError_t {
    if (!desc || !current(s).textures().count(static_cast<uint64_t>(obj))) return cudaErrorInvalidValue;
    const auto it = g_object_descs.find(static_cast<uint64_t>(obj));
    if (it == g_object_descs.end()) return cudaErrorInvalidValue;
    *desc = it->second.res;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc* desc, cudaTextureObject_t obj) {
  return traced_call("cudaGetTextureObjectResourceDesc", cudaGetTextureObjectResourceDesc_traced, desc, obj);
}
static cudaError_t cudaGetTextureObjectTextureDesc_traced(cudaTextureDesc* desc, cudaTextureObject_t obj) {
  return guard("cudaGetTextureObjectTextureDesc", [&](State& s) -> cudaError_t {
    if (!desc || !current(s).textures().count(static_cast<uint64_t>(obj))) return cudaErrorInvalidValue;
    const auto it = g_object_descs.find(static_cast<uint64_t>(obj));
    if (it == g_object_descs.end()) return cudaErrorInvalidValue;
    *desc = it->second.tex;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc* desc, cudaTextureObject_t obj) {
  return traced_call("cudaGetTextureObjectTextureDesc", cudaGetTextureObjectTextureDesc_traced, desc, obj);
}
static cudaError_t cudaGetTextureObjectResourceViewDesc_traced(cudaResourceViewDesc* desc, cudaTextureObject_t obj) {
  return guard("cudaGetTextureObjectResourceViewDesc", [&](State& s) -> cudaError_t {
    if (!desc || !current(s).textures().count(static_cast<uint64_t>(obj))) return cudaErrorInvalidValue;
    const auto it = g_object_descs.find(static_cast<uint64_t>(obj));
    if (it == g_object_descs.end() || !it->second.has_view) return cudaErrorInvalidValue;   // the documented answer for an object with none
    *desc = it->second.view;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetTextureObjectResourceViewDesc(cudaResourceViewDesc* desc, cudaTextureObject_t obj) {
  return traced_call("cudaGetTextureObjectResourceViewDesc", cudaGetTextureObjectResourceViewDesc_traced, desc, obj);
}
static cudaError_t cudaGetSurfaceObjectResourceDesc_traced(cudaResourceDesc* desc, cudaSurfaceObject_t obj) {
  return guard("cudaGetSurfaceObjectResourceDesc", [&](State& s) -> cudaError_t {
    if (!desc || !current(s).textures().count(static_cast<uint64_t>(obj))) return cudaErrorInvalidValue;
    const auto it = g_object_descs.find(static_cast<uint64_t>(obj));
    if (it == g_object_descs.end()) return cudaErrorInvalidValue;
    *desc = it->second.res;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaGetSurfaceObjectResourceDesc(cudaResourceDesc* desc, cudaSurfaceObject_t obj) {
  return traced_call("cudaGetSurfaceObjectResourceDesc", cudaGetSurfaceObjectResourceDesc_traced, desc, obj);
}

// Managed memory is one allocation the CPU and GPU both address. Device memory
// here lives in a separate virtual window that host code cannot dereference, so
// handing back a device pointer would fault the moment the host touched it.
static cudaError_t cudaMallocManaged_body(void** ptr, size_t size, unsigned int flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMallocManaged")) return unsafe_;
  return guard("cudaMallocManaged", [&](State& s) -> cudaError_t {
    if (!ptr) return cudaErrorInvalidValue;
    if (size == 0) {   // as cudaMalloc: success and no pointer (an RTX 3060)
      *ptr = nullptr;
      return cudaSuccess;
    }
    // Exactly one of cudaMemAttachGlobal and cudaMemAttachHost: an RTX 3060 refuses 0, both, and any other bit.
    if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost) return cudaErrorInvalidValue;
    if (vgpu::faults::should_fail(vgpu::faults::Op::Alloc)) return cudaErrorMemoryAllocation;
    const size_t n = size;
    void* p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    if (!p) return cudaErrorMemoryAllocation;
    // Real host memory, addressable by kernels at its own address. This is the
    // one place being a simulator makes something *easier*: on hardware
    // managed memory needs page migration between two physical memories, and
    // here there is only one.
    map_host_everywhere(s, p, n);
    s.managed_allocs[p] = HostRange{n, t_current_device};
    *ptr = p;
    profile_memory(1, p, n, vgpu::profiling::MemKind::Managed, t_current_device);
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMallocManaged(void** ptr, size_t size, unsigned int flags) {
  return traced_call("cudaMallocManaged", cudaMallocManaged_body, ptr, size, flags);
}

// Prefetching and advice describe where pages should live. There is one memory
// here, so neither moves anything -- but both are state a program sets and
// reads back through cudaMemRangeGetAttribute, and both refuse what a driver
// refuses: memory that is not managed, and a device that does not exist. They
// used to return success for any pointer at all, which told a caller its hint
// had been accepted for memory the API does not accept hints about.
//
// CUDA 13 changed both to take a cudaMemLocation where 12 took an int device,
// so each needs the signature of the toolkit in use. The vendor header is
// included, and C linkage makes a mismatch a hard error rather than a subtle
// one -- which is how the last one of these was caught.
namespace {

// The managed allocation holding [p, p+n), or null. Advice is only for managed
// memory, and only within one allocation.
std::pair<void* const, HostRange>* managed_range(State& s, const void* p, size_t n) {
  const auto addr = reinterpret_cast<uint64_t>(p);
  for (auto& entry : s.managed_allocs) {
    const auto base = reinterpret_cast<uint64_t>(entry.first);
    if (addr >= base && addr + n <= base + entry.second.size && n) return &entry;
  }
  return nullptr;
}

// Whether the current device pages managed memory on demand (cudaDevAttrConcurrentManagedAccess). One
// that does not (an RTX 3060 under WSL, measured) cannot prefetch, and refuses the advice that names a device.
bool pages_managed_memory(State& s) {
  return s.rt->device(t_current_device).profile().cuda.concurrent_managed_access;
}

cudaError_t advise(State& s, const void* p, size_t n, cudaMemoryAdvise kind, int device) {
  const bool paged = pages_managed_memory(s);
  if (!paged && device != cudaCpuDeviceId) {
    // Refused before the range is looked at: a preferred location that is a device (cudaErrorInvalidDevice),
    // and a device in the accessed-by list (cudaErrorInvalidDevice, or cudaErrorInvalidValue for a device
    // that does not exist).
    if (kind == cudaMemAdviseSetPreferredLocation) return cudaErrorInvalidDevice;
    if (kind == cudaMemAdviseSetAccessedBy || kind == cudaMemAdviseUnsetAccessedBy)
      return device >= 0 && device < s.rt->device_count() ? cudaErrorInvalidDevice : cudaErrorInvalidValue;
  }
  auto* range = managed_range(s, p, n);
  if (!range) return cudaErrorInvalidValue;
  if (!paged) {
    // Accepted and not kept: cudaMemRangeGetAttribute reads back the defaults (0 and the invalid device id).
    switch (kind) {
      case cudaMemAdviseSetReadMostly: case cudaMemAdviseUnsetReadMostly:
      case cudaMemAdviseSetPreferredLocation: case cudaMemAdviseUnsetPreferredLocation:
      case cudaMemAdviseSetAccessedBy: case cudaMemAdviseUnsetAccessedBy: return cudaSuccess;
      default: return cudaErrorInvalidValue;
    }
  }
  const bool needs_device = kind == cudaMemAdviseSetAccessedBy || kind == cudaMemAdviseUnsetAccessedBy ||
                            kind == cudaMemAdviseSetPreferredLocation ||
                            kind == cudaMemAdviseUnsetPreferredLocation;
  if (needs_device && device != cudaCpuDeviceId &&
      (device < 0 || device >= s.rt->device_count()))
    return cudaErrorInvalidDevice;
  ManagedAdvice& a = s.managed_advice[range->first];
  const auto begin = reinterpret_cast<uint64_t>(p);
  const uint64_t end = begin + n;
  switch (kind) {
    case cudaMemAdviseSetReadMostly: a.read_mostly.set(begin, end, 1); return cudaSuccess;
    case cudaMemAdviseUnsetReadMostly: a.read_mostly.clear(begin, end); return cudaSuccess;
    case cudaMemAdviseSetPreferredLocation: a.preferred.set(begin, end, device); return cudaSuccess;
    case cudaMemAdviseUnsetPreferredLocation: a.preferred.clear(begin, end); return cudaSuccess;
    case cudaMemAdviseSetAccessedBy: a.accessed_by[device].set(begin, end, 1); return cudaSuccess;
    case cudaMemAdviseUnsetAccessedBy: a.accessed_by[device].clear(begin, end); return cudaSuccess;
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t prefetch(State& s, const void* p, size_t n, int device) {
  auto* range = managed_range(s, p, n);
  if (!range) return cudaErrorInvalidValue;
  if (device != cudaCpuDeviceId && (device < 0 || device >= s.rt->device_count()))
    return cudaErrorInvalidDevice;
  // A device that does not page managed memory on demand cannot prefetch, to a device or to the host.
  if (!pages_managed_memory(s)) return cudaErrorInvalidDevice;
  const auto begin = reinterpret_cast<uint64_t>(p);
  s.managed_advice[range->first].last_prefetch.set(begin, begin + n, device);
  return cudaSuccess;
}

// One attribute of one range, as cudaMemRangeGetAttribute reports it: a value
// only when every byte of the range agrees, and the documented "no answer"
// otherwise -- 0 for read-mostly, an invalid device id for the locations.
cudaError_t range_attribute(State& s, void* data, size_t data_size, cudaMemRangeAttribute attr,
                            const void* p, size_t n) {
  if (!data || !data_size) return cudaErrorInvalidValue;
  auto* range = managed_range(s, p, n);
  if (!range) return cudaErrorInvalidValue;
  const ManagedAdvice& a = s.managed_advice[range->first];
  const auto begin = reinterpret_cast<uint64_t>(p);
  const uint64_t end = begin + n;
  switch (attr) {
    case cudaMemRangeAttributeReadMostly: {
      if (data_size != sizeof(int)) return cudaErrorInvalidValue;
      int v = 0;
      *static_cast<int*>(data) = a.read_mostly.uniform(begin, end, &v) ? 1 : 0;
      return cudaSuccess;
    }
    case cudaMemRangeAttributePreferredLocation: {
      if (data_size != sizeof(int)) return cudaErrorInvalidValue;
      int v = cudaInvalidDeviceId;
      if (!a.preferred.uniform(begin, end, &v)) v = cudaInvalidDeviceId;
      *static_cast<int*>(data) = v;
      return cudaSuccess;
    }
    case cudaMemRangeAttributeLastPrefetchLocation: {
      if (data_size != sizeof(int)) return cudaErrorInvalidValue;
      int v = cudaInvalidDeviceId;
      if (!a.last_prefetch.uniform(begin, end, &v)) v = cudaInvalidDeviceId;
      *static_cast<int*>(data) = v;
      return cudaSuccess;
    }
    case cudaMemRangeAttributeAccessedBy: {
      // An array of device ids, as many as fit; the rest are filled with the
      // invalid id, which is how a caller knows where the list ends.
      if (data_size % sizeof(int)) return cudaErrorInvalidValue;
      int* out = static_cast<int*>(data);
      const size_t slots = data_size / sizeof(int);
      size_t at = 0;
      for (const auto& [device, where] : a.accessed_by) {
        if (at == slots) break;
        int v = 0;
        if (where.uniform(begin, end, &v)) out[at++] = device;
      }
      for (; at < slots; ++at) out[at] = cudaInvalidDeviceId;
      return cudaSuccess;
    }
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

#if CUDART_VERSION >= 13000
static cudaError_t cudaMemPrefetchAsync_body(const void* p, size_t n, struct cudaMemLocation loc,
                                             unsigned int flags, cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  return guard("cudaMemPrefetchAsync", [&](State& s) -> cudaError_t {
    if (flags != 0) return cudaErrorInvalidValue;   // reserved, must be 0 (an RTX 3060 refuses others)
    if (loc.type != cudaMemLocationTypeDevice && loc.type != cudaMemLocationTypeHost)
      return cudaErrorInvalidValue;
    return prefetch(s, p, n, loc.type == cudaMemLocationTypeHost ? cudaCpuDeviceId : loc.id);
  });
}

VGPU_EXPORT cudaError_t cudaMemPrefetchAsync(const void* p, size_t n, struct cudaMemLocation loc,
                                             unsigned int flags, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemPrefetchAsync", cudaMemPrefetchAsync_body, p, n, loc, flags, stream);
}
static cudaError_t cudaMemAdvise_traced(const void* p, size_t n, cudaMemoryAdvise kind, struct cudaMemLocation loc) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemAdvise")) return unsafe_;
  return guard("cudaMemAdvise", [&](State& s) -> cudaError_t {
    if (loc.type != cudaMemLocationTypeDevice && loc.type != cudaMemLocationTypeHost)
      return cudaErrorInvalidValue;
    return advise(s, p, n, kind, loc.type == cudaMemLocationTypeHost ? cudaCpuDeviceId : loc.id);
  });
}

VGPU_EXPORT cudaError_t cudaMemAdvise(const void* p, size_t n, cudaMemoryAdvise kind, struct cudaMemLocation loc) {
  return traced_call("cudaMemAdvise", cudaMemAdvise_traced, p, n, kind, loc);
}
#else
static cudaError_t cudaMemPrefetchAsync_traced(const void* p, size_t n, int device, cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  return guard("cudaMemPrefetchAsync", [&](State& s) { return prefetch(s, p, n, device); });
}

VGPU_EXPORT cudaError_t cudaMemPrefetchAsync(const void* p, size_t n, int device, cudaStream_t p3) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemPrefetchAsync", cudaMemPrefetchAsync_traced, p, n, device, p3);
}
static cudaError_t cudaMemAdvise_traced(const void* p, size_t n, cudaMemoryAdvise kind, int device) {
  return guard("cudaMemAdvise", [&](State& s) { return advise(s, p, n, kind, device); });
}

VGPU_EXPORT cudaError_t cudaMemAdvise(const void* p, size_t n, cudaMemoryAdvise kind, int device) {
  return traced_call("cudaMemAdvise", cudaMemAdvise_traced, p, n, kind, device);
}
#endif

// CUDA 12.2 added the location-taking forms under _v2 names, and CUDA 13 gave
// them the plain ones (above). A program built against 12.2 to 12.9 that asks
// for a location -- a host location, a NUMA node -- calls these.
#if CUDART_VERSION >= 12020 && CUDART_VERSION < 13000
static cudaError_t cudaMemPrefetchAsync_v2_traced(const void* p, size_t n, struct cudaMemLocation loc, unsigned int flags, cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  return guard("cudaMemPrefetchAsync_v2", [&](State& s) -> cudaError_t {
    if (flags != 0) return cudaErrorInvalidValue;   // reserved, must be 0
    if (loc.type != cudaMemLocationTypeDevice && loc.type != cudaMemLocationTypeHost)
      return cudaErrorInvalidValue;
    return prefetch(s, p, n, loc.type == cudaMemLocationTypeHost ? cudaCpuDeviceId : loc.id);
  });
}

VGPU_EXPORT cudaError_t cudaMemPrefetchAsync_v2(const void* p, size_t n, struct cudaMemLocation loc, unsigned int flags, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaMemPrefetchAsync_v2", cudaMemPrefetchAsync_v2_traced, p, n, loc, flags, stream);
}
static cudaError_t cudaMemAdvise_v2_traced(const void* p, size_t n, cudaMemoryAdvise kind, struct cudaMemLocation loc) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaMemAdvise_v2")) return unsafe_;
  return guard("cudaMemAdvise_v2", [&](State& s) -> cudaError_t {
    if (loc.type != cudaMemLocationTypeDevice && loc.type != cudaMemLocationTypeHost)
      return cudaErrorInvalidValue;
    return advise(s, p, n, kind, loc.type == cudaMemLocationTypeHost ? cudaCpuDeviceId : loc.id);
  });
}

VGPU_EXPORT cudaError_t cudaMemAdvise_v2(const void* p, size_t n, cudaMemoryAdvise kind, struct cudaMemLocation loc) {
  return traced_call("cudaMemAdvise_v2", cudaMemAdvise_v2_traced, p, n, kind, loc);
}
#endif

// Which stream may touch a managed allocation. Nothing migrates here and every
// stream is synchronous, so there is nothing to attach; what is checked is
// what an RTX 3060 checks: the whole allocation, from its base (a length of 0
// or its full size), with cudaMemAttachGlobal, cudaMemAttachHost or
// cudaMemAttachSingle -- the last not to the legacy default stream, which is
// no single stream.
static cudaError_t cudaStreamAttachMemAsync_traced(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaStreamAttachMemAsync")) return unsafe_;
  return guard("cudaStreamAttachMemAsync", [&](State& s) -> cudaError_t {
    auto it = s.managed_allocs.find(devPtr);
    if (it == s.managed_allocs.end() || (length != 0 && length != it->second.size)) return cudaErrorInvalidValue;
    if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost && flags != cudaMemAttachSingle)
      return cudaErrorInvalidValue;
    if (flags == cudaMemAttachSingle && (stream == nullptr || stream == cudaStreamLegacy))
      return cudaErrorInvalidValue;
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamAttachMemAsync", cudaStreamAttachMemAsync_traced, stream, devPtr, length, flags);
}

static cudaError_t cudaMemRangeGetAttribute_traced(void* data, size_t data_size, cudaMemRangeAttribute attr, const void* p, size_t n) {
  return guard("cudaMemRangeGetAttribute",
               [&](State& s) { return range_attribute(s, data, data_size, attr, p, n); });
}

VGPU_EXPORT cudaError_t cudaMemRangeGetAttribute(void* data, size_t data_size, cudaMemRangeAttribute attr, const void* p, size_t n) {
  return traced_call("cudaMemRangeGetAttribute", cudaMemRangeGetAttribute_traced, data, data_size, attr, p, n);
}

static cudaError_t cudaMemRangeGetAttributes_traced(void** data, size_t* data_sizes, cudaMemRangeAttribute* attrs, size_t count, const void* p, size_t n) {
  return guard("cudaMemRangeGetAttributes", [&](State& s) -> cudaError_t {
    if (!data || !data_sizes || !attrs || !count) return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
      const cudaError_t rc = range_attribute(s, data[i], data_sizes[i], attrs[i], p, n);
      if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaMemRangeGetAttributes(void** data, size_t* data_sizes, cudaMemRangeAttribute* attrs, size_t count, const void* p, size_t n) {
  return traced_call("cudaMemRangeGetAttributes", cudaMemRangeGetAttributes_traced, data, data_sizes, attrs, count, p, n);
}


// The extended launch form carries an attribute list. Two of them change what
// the grid does -- a cluster shape and a cooperative launch -- and are honoured;
// the rest are inert here, for reasons given below.
static cudaError_t cudaLaunchKernelExC_traced(const cudaLaunchConfig_t* cfg, const void* func, void** args) {
  if (!cfg) return cudaErrorInvalidValue;
  // The attribute list is the whole point of the Ex form, and this used to
  // drop it. That was invisible until thread-block clusters existed: a kernel
  // launched with cudaLaunchAttributeClusterDimension ran with no cluster at
  // all, and every block read %cluster_ctarank as 0 and %cluster_nctarank as
  // 1. The launch succeeded and the answer was wrong, which is the failure
  // this engine is built to not have.
  //
  // The vendor struct is used rather than a hand-rolled one because its size
  // is not stable: sizeof(cudaLaunchAttribute) is 72 with this toolkit, and a
  // guess at the stride would walk the array wrong on any other version.
  if (cfg->numAttrs && !cfg->attrs) return cudaErrorInvalidValue;
  unsigned cluster[3] = {0, 0, 0};
  bool cooperative = false;
  bool programmatic = false;
  for (unsigned i = 0; i < cfg->numAttrs; ++i) {
    const cudaLaunchAttribute& a = cfg->attrs[i];
    if (a.id == cudaLaunchAttributeClusterDimension) {
      cluster[0] = a.val.clusterDim.x;
      cluster[1] = a.val.clusterDim.y;
      cluster[2] = a.val.clusterDim.z;
      // A cluster dimension of 0 is no cluster shape at all: cudaErrorInvalidClusterSize (an RTX 3060, for {0, 1, 1}).
      if (!cluster[0] || !cluster[1] || !cluster[2]) return static_cast<cudaError_t>(912);
    }
    // A cooperative launch is what cudaLaunchCooperativeKernel does, asked for
    // through the attribute list instead, and it is not inert: its blocks are
    // resident together and the kernel is handed the grid-barrier workspace
    // that grid.sync() needs. Dropping it -- which this did -- left
    // cooperative_groups without a workspace, so it trapped, and a correct
    // program failed.
    if (a.id == cudaLaunchAttributeCooperative) cooperative = a.val.cooperative != 0;
    // Programmatic stream serialization changes no result either, but a capture records it: the
    // launched kernel's edge from the kernel before is a programmatic one.
    if (a.id == cudaLaunchAttributeProgrammaticStreamSerialization)
      programmatic = a.val.programmaticStreamSerializationAllowed != 0;
    // Every other attribute is inert here for a reason that is already true
    // elsewhere in this shim: priority and memory-sync domains need a stream
    // scheduler, access policy windows need a cache model, and programmatic
    // events need asynchrony. None of them changes what a kernel computes.
  }
  struct Flag {
    explicit Flag(bool v) { t_launch_programmatic = v; }
    ~Flag() { t_launch_programmatic = false; }
  } programmatic_launch(programmatic);
  return launch_kernel_impl("cudaLaunchKernelEx", func, cfg->gridDim, cfg->blockDim, args,
                            cfg->dynamicSmemBytes, cfg->stream, cooperative,
                            {cluster[0], cluster[1], cluster[2]});
}

VGPU_EXPORT cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* cfg, const void* func, void** args) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaLaunchKernelExC", cudaLaunchKernelExC_traced, cfg, func, args);
}

// Profiler control: there is no external profiler attached, but the calls are runtime calls like any other. Measured on an RTX
// 3060 (CUDA 13.0): both fail while a capture is going on (the unsafe calls' rule); they start the runtime and make the device's
// primary context current on the calling thread, a thread the runtime has not used and one whose driver context was destroyed
// or cleared too (a later cuCtxGetCurrent finds it); a dead context's fault (700, 719) is what they answer, and is the last
// error; with no device (CUDA_VISIBLE_DEVICES empty) they answer cudaErrorNoDevice; otherwise cudaSuccess, Start twice and
// Stop with no Start too. They used to answer success always, touching nothing.
static cudaError_t profiler_control(const char* api) {
  if (const cudaError_t refused = capture_unsafe_gate(api)) return refused;
  return guard(api, [](State&) { return cudaSuccess; });
}
static cudaError_t cudaProfilerStart_traced() { return profiler_control("cudaProfilerStart"); }

VGPU_EXPORT cudaError_t cudaProfilerStart() {
  return traced_call("cudaProfilerStart", cudaProfilerStart_traced);
}
static cudaError_t cudaProfilerStop_traced() { return profiler_control("cudaProfilerStop"); }

VGPU_EXPORT cudaError_t cudaProfilerStop() {
  return traced_call("cudaProfilerStop", cudaProfilerStop_traced);
}

static cudaError_t cudaStreamGetPriority_traced(cudaStream_t stream, int* priority) {
  if (!priority) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  *priority = attribute_record(stream).priority;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamGetPriority(cudaStream_t stream, int* priority) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetPriority", cudaStreamGetPriority_traced, stream, priority);
}

// A host callback is enqueued behind the stream's work and the call returns. Kernels and copies run to
// completion inside their calls, so everything before it has already finished; the function itself runs on
// the stream's worker thread (see async_push), in order with the other host functions, event records and
// event waits queued on that stream. Work issued on the stream after it waits for it (async_order).
static void async_push_host(cudaStream_t stream, cudaHostFn_t fn, void* user);
static cudaError_t cudaLaunchHostFunc_traced(cudaStream_t stream, cudaHostFn_t fn, void* user) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (!fn) return cudaErrorInvalidValue;
  if (capture_host_fn(stream, fn, user)) return cudaSuccess;   // a host node, run on launch
  async_push_host(stream, fn, user);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* user) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaLaunchHostFunc", cudaLaunchHostFunc_traced, stream, fn, user);
}

// cudaStreamGetCaptureInfo_v2 is defined with the graph machinery below: what
// it reports is the capture's own graph and dependency set.
static cudaError_t cudaStreamDestroy_body(cudaStream_t stream) {
  if (const cudaError_t dead = dead_context()) return dead;
  // The default streams are not a program's to destroy.
  if (is_default_stream(stream)) return cudaErrorInvalidResourceHandle;
  vgpu::profiling::notify_resource(vgpu::profiling::Resource::StreamDestroyStarting,
                                   reinterpret_cast<uint64_t>(stream),
                                   static_cast<uint32_t>(t_current_device));
  {
    std::lock_guard<std::mutex> lock(g_stream_mu);
    // A handle this runtime did not make may be a driver-API stream, which the
    // driver destroys; there is nothing here to free for it.
    g_streams.erase(static_cast<void*>(stream));
  }
  // A capture in progress on it ends with it. Left behind, it would be
  // inherited by the next stream that happened to get the same address.
  vgpu_drop_capture(stream);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return traced_call("cudaStreamDestroy", cudaStreamDestroy_body, stream);
}
// Neither is permitted on a capturing stream, as documented: its work has not
// run and will not until the graph is launched. The capture is invalidated, as
// CUDA invalidates it, and the call says why.
static cudaError_t cudaStreamSynchronize_body(cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (capture_refuse(stream, "cudaStreamSynchronize")) return cudaErrorStreamCaptureUnsupported;
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaStreamSynchronize")) return unsafe_;
  SyncScope waited(vgpu::profiling::SyncKind::Stream, stream);
  pool_waited_for(t_current_device, stream, false);
  t_waiting_on_one_stream = true;
  const cudaError_t rc = traced_call("cudaDeviceSynchronize", cudaDeviceSynchronize_impl);
  t_waiting_on_one_stream = false;
  return rc;
}

VGPU_EXPORT cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  async_wait_stream(stream);
  return traced_call("cudaStreamSynchronize", cudaStreamSynchronize_body, stream);
}

// Round 30 part F (patch 0105): cudaStreamSynchronize without the wait for the launches turbo queued on the host GPU. A library shim's wait before its
// own host path (cuDNN's sync_handle) needs the simulator's work done; what the card holds comes back through the gate, which waits for the card itself.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_stream_wait_sim_v1(void* stream) {
  t_r30_no_card_settle = true;
  const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
  t_r30_no_card_settle = false;
  return static_cast<int>(e);
}
static cudaError_t cudaStreamQuery_body(cudaStream_t stream) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (capture_refuse(stream, "cudaStreamQuery")) return cudaErrorStreamCaptureUnsupported;
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaStreamQuery")) return unsafe_;
  // Not ready while a host function (or a record or wait queued behind one) has not finished.
  if (async_stream_busy(stream)) {
    late_release();   // a held kernel starts, so a polling loop ends
    return cudaErrorNotReady;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamQuery(cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamQuery", cudaStreamQuery_body, stream);
}

// cudaStreamWaitEvent is defined with the events it waits on.
// cudaStreamIsCapturing is defined with the CUDA Graph machinery below.

// Events keep the host clock at cudaEventRecord. Work is synchronous, so an
// event is complete the moment it is recorded, and the interval between two is
// the host time spent between them -- what a program timing a region with
// events measures on hardware too. This used to report 0 ms for every pair,
// recorded or not, so a benchmark divided by zero and a timing check could
// never fail. (The driver shim's cuEvent* already kept timestamps; this is the
// same record.) Handles are looked up, so a destroyed or made-up event is
// cudaErrorInvalidResourceHandle rather than a free() of something nobody
// allocated.
namespace {
struct RtEvent {
  bool timing = true;
  bool recorded = false;
  // Records queued behind a host function (or another queued record or wait) that the stream's worker has not
  // reached yet. While it is above zero the event is not complete: cudaEventQuery and cudaStreamQuery say
  // cudaErrorNotReady and cudaEventElapsedTime too. Guarded by g_event_mu.
  unsigned outstanding = 0;
  // A wait binds to the newest record of the event at the moment it is issued, as CUDA specifies: a later record of the
  // same event is not something the wait has to see complete. `issued` numbers every record (queued or not) and `pending`
  // holds the numbers of the queued ones that the stream's worker has not reached. Guarded by g_event_mu.
  uint64_t issued = 0;
  std::unordered_set<uint64_t> pending;
  std::chrono::steady_clock::time_point when{};
  // Last recorded on a capturing stream: which capture, and the position that
  // stream had reached. A cudaStreamWaitEvent on it depends on that position --
  // joining the capture, or bringing the waiting stream into it -- and it cannot
  // be queried, synchronized or timed (cudaErrorCapturedEvent, as documented)
  // until it is recorded again outside a capture.
  bool captured = false;
  unsigned long long capture_id = 0;
  std::vector<void*> capture_deps;   // the capture's nodes, as opaque pointers here
};
std::mutex g_event_mu;
// Shared, so a record or wait queued on a stream keeps the event's state after cudaEventDestroy took its handle out of this map:
// destroying an event right after cudaStreamWaitEvent is legal, and the wait still holds the stream back until the event's work is done.
std::unordered_map<cudaEvent_t, std::shared_ptr<RtEvent>> g_events;
}  // namespace
// The capture side of events, defined with the graph machinery at file scope --
// declared outside this anonymous namespace so the declarations and the
// definitions are the same functions. Each returns false, or leaves a wait as a
// plain wait, when the stream is not capturing.
bool capture_position(cudaStream_t stream, unsigned long long* id, std::vector<void*>* deps);
bool capture_event_node(cudaStream_t stream, bool record, cudaEvent_t e, unsigned long long* id,
                        std::vector<void*>* deps);
cudaError_t capture_wait(cudaStream_t stream, bool captured, unsigned long long id,
                         const std::vector<void*>& deps);
bool capture_refuse(cudaStream_t stream, const char* what);
namespace {

RtEvent* find_event(cudaEvent_t e) {  // caller holds g_event_mu
  auto it = g_events.find(e);
  return it == g_events.end() ? nullptr : it->second.get();
}
std::shared_ptr<RtEvent> find_event_ref(cudaEvent_t e) {  // caller holds g_event_mu
  auto it = g_events.find(e);
  return it == g_events.end() ? nullptr : it->second;
}
}  // namespace

// ---- Stream lanes: host functions, event records and event waits that happen after the call returns -------------------
// Kernels, copies and fills still run to completion inside their calls (the synchronous engine: ARCHITECTURE,
// TODO.md "UnifiedMemoryPerf"), so only what a stream queues that does NOT run inside its call can still be
// pending when the call returns: a host function, an event record or a stream wait queued behind one, and a wait on
// an event that is itself still pending. Each stream that has such work has a lane: a FIFO of items run in order by
// one worker thread that lives only while the lane is not empty. The worker never takes the API lock (a host
// function may not call the runtime, as documented), so a host function that waits for the host cannot deadlock
// with the thread that enqueued it. Everything here is guarded by g_event_mu, and the one condition variable wakes
// every waiter; programs that never queue a host function never create a lane and pay one relaxed atomic load.
//
// Ordering the rest of the API respects (async_order, before the call takes the API lock): a kernel, copy or fill
// on a stream first waits for the stream's pending lane work -- the launch blocks where a card would queue it, which
// keeps the order and loses only the overlap. The legacy default stream orders against every blocking stream and a
// blocking stream against the default stream, as documented, through "barrier" items that wait for the other lane
// to reach the position it had when the item was queued.
//
// Except where that wait could be for the calling thread itself (#634): a host function that waits for something the
// program does after it has queued more work on the stream. A card returns from cudaMemcpyAsync at once there and runs
// the copy after the host function; waiting in the call hangs. So a copy or fill on a stream with pending lane work
// is queued on the lane as well (async_defer, an Op item) when everything it touches is device or page-locked memory
// (pinned, registered), and a kernel launch is queued (a Kernel item) when it could be launched asynchronously at all
// (async_launch_eligible), on any stream the runtime made. The worker runs either under the API lock, as the call would
// have run it, in the lane's order, so it sees what the host function wrote and the host function does not see what it
// writes. What still waits in the call: work on the per-thread default stream, copies of pageable memory (a card copies
// those inside the call too: from device to pageable memory it returns once the copy is done), managed memory, arrays,
// with a profiler listening or a CUDA library loaded, and calls made from inside another runtime call. A failure of
// queued work reaches the issuing thread at its next call, as a failed asynchronous launch does. cudaFree,
// cudaFreeHost, cudaHostUnregister and cudaDeviceReset wait for queued work first (async_wait_deferred), as the card
// synchronises in them.
namespace {
struct LaneItem;
// A copy or fill queued on a lane: the plain call that does it, the device that was current, and who issued it.
struct DeferredOp {
  std::function<cudaError_t()> run;
  int device = 0;
  std::thread::id issuer;
};
// Copies, fills and kernels queued behind a host function that have not finished (async_wait_deferred).
std::atomic<int> g_deferred_pending{0};
// VGPU_ASYNC_LAUNCH=late. Kernels queued and not started (the fast path of late_start), the number of the last one
// launched, and (under g_event_mu) the number up to which they may start.
std::atomic<int> g_late_pending{0};
std::atomic<uint64_t> g_late_launched{0};
uint64_t g_late_released = 0;
constexpr std::chrono::milliseconds kLateHold{1000};
struct Lane {
  bool blocking = true;             // created without cudaStreamNonBlocking (the legacy default stream is one)
  bool legacy_default = false;      // the legacy default stream
  bool worker = false;              // a worker thread is draining q
  uint64_t pushed = 0, done = 0;    // items ever queued / finished
  std::deque<LaneItem> q;
};
struct LaneItem {
  enum Kind { Host, Record, Wait, Barrier, Kernel, Op } kind = Host;
  std::shared_ptr<PendingKernel> kernel;   // Kernel: see "An asynchronous kernel launch"
  std::shared_ptr<DeferredOp> op;          // Op: a copy or fill queued behind a host function (async_defer)
  cudaHostFn_t fn = nullptr;
  void* user = nullptr;
  cudaEvent_t ev = nullptr;
  uint64_t seq = 0;                        // Record: its number among the event's records; Wait: the record it waits for
  std::shared_ptr<RtEvent> ref;            // Record, Wait: the event's state, held from the queueing call (the handle may be destroyed first)
  std::vector<std::pair<Lane*, uint64_t>> deps;   // Barrier: lanes and the position each had to reach
};
std::condition_variable g_async_cv;
std::unordered_map<void*, std::unique_ptr<Lane>> g_lanes;
std::atomic<bool> g_async_used{false};   // a lane was ever created; before that every hook below returns at once
std::atomic<bool> g_host_used{false};    // a host function was ever queued (by either API): the driver API's hooks act only then
std::unordered_set<void*> g_drv_nonblocking;   // driver streams made with CU_STREAM_NON_BLOCKING (guarded by g_stream_mu)

// A lane is named by its stream, the default streams by the two special handles; the null stream is the legacy one.
void* lane_key(cudaStream_t s) { return s == cudaStreamLegacy ? nullptr : static_cast<void*>(s); }

// Whether the stream orders against the legacy default stream: false for a stream made non-blocking, and for the
// per-thread default stream; true for the rest, including a handle this runtime did not make.
bool stream_is_blocking(cudaStream_t s) {
  if (s == nullptr || s == cudaStreamLegacy) return true;
  if (s == cudaStreamPerThread) return false;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  const RtStream* r = stream_record(s);
  if (!r) return g_drv_nonblocking.count(static_cast<void*>(s)) == 0;   // a stream the driver API made
  return !(r->flags & cudaStreamNonBlocking);
}

Lane* find_lane(void* key) {   // caller holds g_event_mu
  const auto it = g_lanes.find(key);
  return it == g_lanes.end() ? nullptr : it->second.get();
}
bool lane_busy(const Lane* l) { return l && !l->q.empty(); }

// The lanes a wait or query on `key` means: its own, and for the legacy default stream every blocking stream's too.
std::vector<Lane*> sync_lanes(void* key, bool legacy) {
  std::vector<Lane*> out;
  if (Lane* l = find_lane(key)) out.push_back(l);
  if (legacy)
    for (auto& kv : g_lanes)
      if (kv.first != key && kv.second->blocking && kv.second->worker) out.push_back(kv.second.get());
  return out;
}
// The lanes work on `key` follows beyond its own: the default stream's for a blocking stream, every blocking
// stream's for the default stream.
std::vector<Lane*> dep_lanes(void* key, bool blocking, bool legacy) {
  std::vector<Lane*> out;
  if (legacy) {
    for (auto& kv : g_lanes)
      if (kv.first != key && kv.second->blocking && !kv.second->legacy_default) out.push_back(kv.second.get());
  } else if (blocking) {
    if (Lane* d = find_lane(nullptr)) out.push_back(d);
  }
  return out;
}

// Runs a queued kernel on the lane's worker thread: the API lock for as long as it runs (so nothing that takes the lock
// sees the machine mid-kernel), the launching thread's current device, and the error handling a synchronous launch has in
// guard_impl, with a failure that is not a sticky fault kept for the launching thread (take_deferred_launch_errors).
void run_pending_kernel(PendingKernel& k, std::unique_lock<std::mutex>& event_lock) {
  State& s = st();
  event_lock.unlock();
  {
    std::lock_guard<std::recursive_mutex> api_lock(s.mu);   // never taken while g_event_mu is held: that order is API, then event
    t_current_device = k.device;
    ++t_api_depth;   // the engine runs on this thread; a call it makes (the device runtime) is inside the lock already
    {
      std::lock_guard<std::mutex> lock(g_event_mu);
      k.started = true;
      if (k.late) g_late_pending.fetch_sub(1);
      g_async_cv.notify_all();
    }
    cudaError_t rc = cudaSuccess;
    try {
      k.dev->launch(*k.fn, k.cfg, k.kargs, k.syms);
    } catch (const vgpu::Error& e) {
      rc = set_error(s, e, "cudaLaunchKernel");
    } catch (const std::exception& e) {
      if (!quiet()) std::fprintf(stderr, "[vgpu] cudaLaunchKernel: %s\n", e.what());
      rc = cudaErrorUnknown;
    }
    --t_api_depth;
    if (rc != cudaSuccess && rc != cudaErrorInvalidValue && rc != cudaErrorLaunchOutOfResources && rc != cudaErrorInvalidConfiguration &&
        rc != static_cast<cudaError_t>(912)) {
      std::lock_guard<std::mutex> lock(g_deferred_mu);
      g_deferred_errors.emplace_back(k.launcher, rc);
      g_deferred_count.fetch_add(1, std::memory_order_relaxed);
    }
  }
  event_lock.lock();
}

// Runs a queued copy or fill on the lane's worker thread: the plain call, which takes the API lock itself, with the
// issuing thread's current device and without waiting again for the order it already has (t_ordered). A failure is
// kept for the issuing thread, as a queued kernel's is.
void run_deferred_op(DeferredOp& op, std::unique_lock<std::mutex>& event_lock) {
  event_lock.unlock();
  t_current_device = op.device;
  cudaError_t rc = cudaSuccess;
  {
    OrderedScope ordered;
    rc = op.run();
  }
  if (rc != cudaSuccess) {
    std::lock_guard<std::mutex> lock(g_deferred_mu);
    g_deferred_errors.emplace_back(op.issuer, rc);
    g_deferred_count.fetch_add(1, std::memory_order_relaxed);
  }
  event_lock.lock();
}

void lane_worker(Lane* l) {
  std::unique_lock<std::mutex> lk(g_event_mu);
  while (!l->q.empty()) {
    const LaneItem it = l->q.front();   // stays queued while it runs, so the lane reads busy
    switch (it.kind) {
      case LaneItem::Host:
        lk.unlock();
        it.fn(it.user);
        lk.lock();
        break;
      case LaneItem::Kernel:
        if (it.kernel->late) g_async_cv.wait_for(lk, kLateHold, [&] { return g_late_released >= it.kernel->late; });
        run_pending_kernel(*it.kernel, lk);
        if (it.kernel->behind) g_deferred_pending.fetch_sub(1);
        break;
      case LaneItem::Op:
        run_deferred_op(*it.op, lk);
        g_deferred_pending.fetch_sub(1);
        break;
      case LaneItem::Record:
        if (RtEvent* r = it.ref.get()) {
          r->when = std::chrono::steady_clock::now();
          if (r->outstanding) --r->outstanding;
          r->pending.erase(it.seq);
        }
        break;
      case LaneItem::Wait:
        g_async_cv.wait(lk, [&] { return !it.ref || it.ref->pending.count(it.seq) == 0; });
        break;
      case LaneItem::Barrier:
        g_async_cv.wait(lk, [&] {
          for (const auto& d : it.deps)
            if (d.first->done < d.second) return false;
          return true;
        });
        break;
    }
    l->q.pop_front();
    ++l->done;
    g_async_cv.notify_all();
  }
  l->worker = false;
  g_async_cv.notify_all();
}

// Queues `item` on the stream's lane (made on first use) behind a barrier on the lanes it implicitly follows,
// and starts the worker when none is running. Caller holds g_event_mu.
void lane_push(cudaStream_t stream, bool blocking, LaneItem item) {
  void* key = lane_key(stream);
  auto& slot = g_lanes[key];
  if (!slot) {
    slot = std::make_unique<Lane>();
    slot->legacy_default = key == nullptr;
    slot->blocking = blocking;
    g_async_used.store(true, std::memory_order_relaxed);
  }
  Lane* l = slot.get();
  LaneItem barrier;
  barrier.kind = LaneItem::Barrier;
  for (Lane* d : dep_lanes(key, blocking, key == nullptr))
    if (lane_busy(d)) barrier.deps.emplace_back(d, d->pushed);
  if (!barrier.deps.empty()) {
    l->q.push_back(std::move(barrier));
    ++l->pushed;
  }
  l->q.push_back(std::move(item));
  ++l->pushed;
  if (!l->worker) {
    l->worker = true;
    try {
      std::thread(lane_worker, l).detach();
    } catch (...) {
      // No thread to be had: run what is queued here, as the synchronous engine always did.
      l->worker = false;
      std::unique_lock<std::mutex> lk(g_event_mu, std::adopt_lock);
      lk.unlock();
      lane_worker(l);
      lk.lock();
      lk.release();
    }
  }
}

// Lets every held kernel launched so far start. Caller holds g_event_mu.
void late_release_locked() {
  const uint64_t last = g_late_launched.load();
  if (g_late_released == last) return;
  g_late_released = last;
  g_async_cv.notify_all();
}

// True when work on `stream` has to wait: its own lane or a lane it follows is not empty. Caller holds g_event_mu.
bool order_busy(cudaStream_t stream, bool blocking) {
  void* key = lane_key(stream);
  if (lane_busy(find_lane(key))) return true;
  for (Lane* d : dep_lanes(key, blocking, key == nullptr))
    if (lane_busy(d)) return true;
  return false;
}

// At exit, host functions still queued run to completion first, as a context's teardown waits for its streams.
struct AsyncDrainAtExit {
  ~AsyncDrainAtExit() {
    if (!g_async_used.load()) return;
    std::unique_lock<std::mutex> lk(g_event_mu);
    g_async_cv.wait(lk, [] {
      for (const auto& kv : g_lanes)
        if (kv.second->worker) return false;
      return true;
    });
  }
} g_async_drain_at_exit;
}  // namespace

static void async_push_host(cudaStream_t stream, cudaHostFn_t fn, void* user) {
  const bool blocking = stream_is_blocking(stream);
  g_host_used.store(true, std::memory_order_relaxed);
  LaneItem it;
  it.kind = LaneItem::Host;
  it.fn = fn;
  it.user = user;
  std::lock_guard<std::mutex> lock(g_event_mu);
  lane_push(stream, blocking, std::move(it));
}

// An asynchronous kernel launch (see "An asynchronous kernel launch"): queued behind nothing (the stream's lane and the lanes
// it follows have drained, which the wait below makes true under the lock the push needs), and the call returns once the
// worker holds the API lock.
static void async_enqueue_kernel(cudaStream_t stream, std::shared_ptr<PendingKernel> pk) {
  // Kernels still running when the program ends finish first (the lanes' own drain is a static destructor, which runs
  // after the machine is gone; an atexit handler registered here runs before it).
  static const bool registered = std::atexit([] { async_wait_device(); }) == 0;
  (void)registered;
  const bool blocking = stream_is_blocking(stream);
  std::unique_lock<std::mutex> lk(g_event_mu);
  g_async_cv.wait(lk, [&] { return !order_busy(stream, blocking); });
  LaneItem it;
  it.kind = LaneItem::Kernel;
  it.kernel = pk;
  lane_push(stream, blocking, std::move(it));
  g_async_cv.wait(lk, [&] { return pk->started; });
}

// A launch queued behind work still pending on its stream (#634): the call returns without waiting for the kernel to
// start, which the worker does only once the host function before it has finished.
static void async_enqueue_kernel_behind(cudaStream_t stream, std::shared_ptr<PendingKernel> pk) {
  static const bool registered = std::atexit([] { async_wait_device(); }) == 0;
  (void)registered;
  const bool blocking = stream_is_blocking(stream);
  pk->behind = true;
  std::lock_guard<std::mutex> lock(g_event_mu);
  g_deferred_pending.fetch_add(1);
  if (async_launch_mode() == 3) {
    pk->late = g_late_launched.fetch_add(1) + 1;
    g_late_pending.fetch_add(1);
  }
  LaneItem it;
  it.kind = LaneItem::Kernel;
  it.kernel = std::move(pk);
  lane_push(stream, blocking, std::move(it));
}

// Whether work on `stream` may be queued behind its pending lane work rather than wait for it in the call: the legacy
// default stream and the streams the runtime made. Not the per-thread default stream (the plain calls a program built
// with per-thread default streams makes order against the legacy one here, see VGPU_PT_ALIAS), not a stream the driver
// API made, and not one that is capturing (the callers record a capture before they get here).
static bool async_defer_stream_ok(cudaStream_t stream) {
  if (stream == cudaStreamPerThread) return false;
  if (stream != nullptr && stream != cudaStreamLegacy) {
    std::lock_guard<std::mutex> lock(g_stream_mu);
    if (!stream_record(stream)) return false;
  }
  return !capture_active(stream);
}

// A stream the runtime made (not a default stream, not one the driver API made), not capturing.
static bool async_runtime_stream(cudaStream_t stream) {
  if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) return false;
  return async_defer_stream_ok(stream);
}

// True when work on `stream` would wait for pending lane work: the cheap test before the launch decides (no lock
// held after it returns, so the answer can be stale, which only means the work is queued on a lane that has just
// drained and runs at once).
static bool async_would_wait(cudaStream_t stream) {
  if (!g_async_used.load(std::memory_order_relaxed) || t_ordered) return false;
  const bool blocking = stream_is_blocking(stream);
  std::lock_guard<std::mutex> lock(g_event_mu);
  return order_busy(stream, blocking);
}

static bool async_defer(cudaStream_t stream, const std::function<bool(State&)>& memory_ok,
                        std::function<cudaError_t()> run) {
  if (!g_async_used.load(std::memory_order_relaxed) || t_ordered || t_api_depth != 0) return false;
  if (vgpu::profiling::enabled() || vgpu::profiling::hooked()) return false;
  if (!async_would_wait(stream) || !async_defer_stream_ok(stream) || async_libraries_loaded()) return false;
  using Probe = int (*)();
  const Probe driver_managed = reinterpret_cast<Probe>(driver_dlsym("vgpu_driver_has_managed_v1"));
  if (driver_managed && driver_managed()) return false;
  // Pending work behind a host function: queued once outstanding copies and kernels finish at exit, as the launch's are.
  static const bool registered = std::atexit([] { async_wait_device(); }) == 0;
  (void)registered;
  const bool blocking = stream_is_blocking(stream);
  State& s = st();
  std::lock_guard<std::recursive_mutex> api_lock(s.mu);   // the API lock, then the event lock, as everywhere
  if (!s.initialized.load(std::memory_order_acquire)) return false;
  if (!s.managed_allocs.empty() || !s.managed_vars.empty()) return false;
  if (!memory_ok(s)) return false;
  auto op = std::make_shared<DeferredOp>();
  op->run = std::move(run);
  op->device = t_current_device;
  op->issuer = std::this_thread::get_id();
  std::lock_guard<std::mutex> lock(g_event_mu);
  g_deferred_pending.fetch_add(1);
  LaneItem it;
  it.kind = LaneItem::Op;
  it.op = std::move(op);
  lane_push(stream, blocking, std::move(it));
  return true;
}

static void async_wait_deferred() {
  if (g_deferred_pending.load() == 0 || t_ordered || t_api_depth != 0) return;
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [] { return g_deferred_pending.load() == 0; });
}

// Which streams get asynchronous launches: the ones the runtime made, not capturing (the launch checks that), and
// non-blocking unless VGPU_ASYNC_LAUNCH=all. late takes those and the legacy default stream. 0 turns it off.
static int async_launch_mode() {
  static const int mode = [] {
    const char* e = std::getenv("VGPU_ASYNC_LAUNCH");
    if (!e || !*e || !std::strcmp(e, "1")) return 1;
    if (!std::strcmp(e, "all")) return 2;
    if (!std::strcmp(e, "late")) return 3;
    return 0;
  }();
  return mode;
}
static bool async_launch_stream_ok(cudaStream_t stream) {
  const int mode = async_launch_mode();
  if (mode == 0 || stream == cudaStreamPerThread) return false;
  if (stream == nullptr || stream == cudaStreamLegacy) return mode == 3;
  std::lock_guard<std::mutex> lock(g_stream_mu);
  const RtStream* r = stream_record(stream);
  if (!r) return false;
  return mode >= 2 || (r->flags & cudaStreamNonBlocking);
}

// Releases the held kernels and returns once those that can start have the API lock, so the caller's call comes after
// them. One behind a host function or a stream wait is not waited for: that may be waiting for the caller. Not from a
// call made inside another (the thread may hold the lock) or on a lane's worker.
static void late_start() {
  if (g_late_pending.load(std::memory_order_relaxed) == 0 || t_api_depth != 0 || t_ordered) return;
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [] {
    for (const auto& kv : g_lanes)
      for (const LaneItem& it : kv.second->q) {
        if (it.kind == LaneItem::Host || it.kind == LaneItem::Wait ||
            (it.kind == LaneItem::Barrier && g_host_used.load()))
          break;
        if (it.kind == LaneItem::Kernel && it.kernel->late && !it.kernel->started) return false;
      }
    return true;
  });
}

// Whether a CUDA library shim (cuBLAS, cuDNN, cuFFT, ...) is loaded in the process. Their math runs on the calling thread
// and reads and writes device memory without the API lock, so while one is loaded a launch cannot be left pending: the
// next library call would read what the kernel has not written yet. Looked at again only when the set of loaded objects
// has changed.
static bool async_libraries_loaded() {
  static std::atomic<bool> found{false};   // once one is loaded it stays loaded
  struct Probe {
    bool hit = false;
  } probe;
  if (found.load(std::memory_order_relaxed)) return true;
  static const char* const kLibs[] = {"libcublas", "libnccl", "libcudnn", "libcufft", "libcusolver", "libcusparse", "libcurand",
                                      "libcustatevec", "libcudss", "libcufile", "libnvcomp", "libnvcuvid", "libnvidia-encode",
                                      "libnvshmem", "libcutensor", "libnpp", "libnvjpeg"};
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t size, void* data) -> int {
        auto* p = static_cast<Probe*>(data);
        (void)size;
        const char* name = info->dlpi_name;
        if (const char* slash = name ? std::strrchr(name, '/') : nullptr) name = slash + 1;
        if (!name) return 0;
        for (const char* lib : kLibs)
          if (!std::strncmp(name, lib, std::strlen(lib))) p->hit = true;
        return p->hit ? 1 : 0;
      },
      &probe);
  if (probe.hit) {
    found.store(true, std::memory_order_relaxed);
    r34lc_libraries_found().store(true, std::memory_order_relaxed);   // (round 34 part T, patch 0140)
  }
  return probe.hit;
}

// An event record that has to wait behind queued work is queued; returns false when the stream has nothing pending
// and the event is complete the moment it is recorded. Caller holds g_event_mu and gives `blocking` from
// stream_is_blocking, called before the lock was taken.
static bool async_record_locked(RtEvent* r, cudaEvent_t e, cudaStream_t stream, bool blocking) {
  const uint64_t seq = ++r->issued;   // the newest record of the event, whether it has to be queued or not
  if (!g_async_used.load(std::memory_order_relaxed) || !order_busy(stream, blocking)) return false;
  LaneItem it;
  it.kind = LaneItem::Record;
  it.ev = e;
  it.seq = seq;
  it.ref = find_event_ref(e);
  r->pending.insert(seq);
  ++r->outstanding;
  lane_push(stream, blocking, std::move(it));
  return true;
}

// cudaStreamWaitEvent on an event that is still pending queues a wait: the stream's later work follows the event.
static void async_wait_event_on_stream(cudaStream_t stream, cudaEvent_t e) {
  if (!g_async_used.load(std::memory_order_relaxed)) return;
  const bool blocking = stream_is_blocking(stream);
  std::lock_guard<std::mutex> lock(g_event_mu);
  std::shared_ptr<RtEvent> r = find_event_ref(e);
  if (!r || r->outstanding == 0) return;
  if (r->pending.count(r->issued) == 0) return;   // the newest record is complete: nothing to wait for
  LaneItem it;
  it.kind = LaneItem::Wait;
  it.ev = e;
  it.seq = r->issued;   // not the later records: they may sit behind work that itself waits on this stream
  it.ref = std::move(r);
  lane_push(stream, blocking, std::move(it));
}

static void late_release() {
  if (g_late_pending.load(std::memory_order_relaxed) == 0) return;
  std::lock_guard<std::mutex> lock(g_event_mu);
  late_release_locked();
}
static void async_wait_stream(cudaStream_t stream) {
  if (!g_async_used.load(std::memory_order_relaxed)) return;
  const bool legacy = lane_key(stream) == nullptr;
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [&] {
    for (const Lane* l : sync_lanes(lane_key(stream), legacy))
      if (lane_busy(l)) return false;
    return true;
  });
}
static void async_wait_device() {
  if (!g_async_used.load(std::memory_order_relaxed)) return;
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [] {
    for (const auto& kv : g_lanes)
      if (lane_busy(kv.second.get())) return false;
    return true;
  });
}
static void async_wait_event(cudaEvent_t e) {
  if (!g_async_used.load(std::memory_order_relaxed)) return;
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [&] {
    const RtEvent* r = find_event(e);
    return !r || r->outstanding == 0;
  });
}
static bool r37lane_async_used() { return g_async_used.load(std::memory_order_relaxed); }   // (patch 0204)
static void async_order(cudaStream_t stream) {
  if (!g_async_used.load(std::memory_order_relaxed) || t_ordered) return;
  const bool blocking = stream_is_blocking(stream);
  std::unique_lock<std::mutex> lk(g_event_mu);
  late_release_locked();
  g_async_cv.wait(lk, [&] { return !order_busy(stream, blocking); });
}
static bool async_stream_busy(cudaStream_t stream) {
  if (!g_async_used.load(std::memory_order_relaxed)) return false;
  const bool legacy = lane_key(stream) == nullptr;
  std::lock_guard<std::mutex> lock(g_event_mu);
  for (const Lane* l : sync_lanes(lane_key(stream), legacy))
    if (lane_busy(l)) return true;
  return false;
}

// ---- What the libraries that compute on the host ask the device: its tensor-core sum -----------------------------------------
// cuBLAS and cuBLASLt do their arithmetic on the host (nvidia/docs/cublas.md), but a half-precision or TF32 product on a card is a
// tensor core's sum, and that sum is the architecture's (docs/matrix-numerics.md). This says which one the profile of `device` has:
// the model (0 sequential f32 sum, 1 the Ampere rule, 2 the Hopper rule; VGPU_TC_EXACT applies), the products to a chunk (f16 and
// bf16, tf32) and the compute capability times ten. A device that does not exist answers 0.
extern "C" __attribute__((visibility("default"))) int vgpu_tensor_sum_v1(int device, unsigned* chunk, unsigned* chunk_tf32, int* cc) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    const vgpu::DeviceProfile& p = s.rt->device(device).profile();
    const auto model = vgpu::exec::tc86::sum_model(p);
    const vgpu::TensorSumRule* rule = vgpu::exec::tc86::rule_of(model);
    if (chunk) *chunk = rule ? rule->chunk : 0;
    if (chunk_tf32) *chunk_tf32 = rule ? rule->chunk_tf32 : 0;
    if (cc) *cc = p.cc_major * 10 + p.cc_minor;
    // (Volta is 0 here: its wmma sum is measured, but no cuBLAS product on a V100 has been, so the shims keep the host sum for it.)
    return model == vgpu::TensorSum::Ampere ? 1 : model == vgpu::TensorSum::Hopper ? 2 : 0;
  } catch (const std::exception&) {
    return 0;
  }
}

// Round 15 (enterprise turbo, docs/ergo-card.md): the cuBLAS shim asks whether the host GPU takes a 16-bit product. 1: done, C is written. 0: the shim computes it.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_card_gemm_v1(int device, int ta, int tb, int bf16, int m, int n, int k, const void* a, long long lda, const void* b,
                                                                              long long ldb, void* c, long long ldc, float alpha, float beta) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted) return 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    return s.rt->device(device).card_gemm(ta != 0, tb != 0, bf16 != 0, m, n, k, reinterpret_cast<uintptr_t>(a), lda, reinterpret_cast<uintptr_t>(b), ldb, reinterpret_cast<uintptr_t>(c), ldc,
                                          alpha, beta) ? 1 : 0;
  } catch (const std::exception&) {
    return 0;
  }
}

// Round 18 (enterprise turbo, docs/card-rule.md): a shim says how long its host path took for work it offered the host GPU, which did not take it (the card
// rule measures both sides on this machine, vgpu/host_gpu_rates.hpp). path: 0 cuBLAS matrix-vector, 1 cuBLAS wider, 2 cuBLASLt sums, 3 attention, 4 MXFP4.
extern "C" __attribute__((visibility("default"))) void vgpu_turbo_note_host_v1(int device, int path, long long rows, double work, double seconds) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted) return;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    s.rt->device(device).note_host(path, rows, work, seconds);
  } catch (const std::exception&) {
  }
}

// Round 17 (enterprise turbo, docs/ergo-cardops.md): the cuDNN and cuBLASLt shims ask whether the host GPU takes an attention operation or the sums of a 16-bit
// product (`op` is a vgpu::hostgpu::CardOp). 1: done, op->out is written. 0: the shim computes it.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_card_op_v1(int device, const void* op) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted || !op) return 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    return s.rt->device(device).card_op(*static_cast<const vgpu::hostgpu::CardOp*>(op)) ? 1 : 0;
  } catch (const std::exception&) {
    return 0;
  }
}

// Round 26 part D (enterprise turbo, docs/card-libs-r26.md): a library shim's call (`call` is a vgpu::hostgpu::LibCall) on the host GPU's own cuBLAS /
// cuBLASLt. 1: done. 0: the host computes it and then reports its time (vgpu_turbo_lib_done_v1). 2: verify, the host computes it and then has the two compared.
// -1: the host computes it, nothing to report.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_lib_call_v1(int device, const void* call) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted || !call) return -1;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    return s.rt->device(device).lib_call(*static_cast<const vgpu::hostgpu::LibCall*>(call));
  } catch (const std::exception&) {
    return -1;
  }
}
extern "C" __attribute__((visibility("default"))) void vgpu_turbo_lib_done_v1(int device, int code, int path, long long rows, double work, double seconds) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  if (!wanted) return;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    s.rt->device(device).lib_done(code, path, rows, work, seconds);
  } catch (const std::exception&) {
  }
}

#include "runtime_r28_libs2.inc"   // (round 28 part Q, docs/libs2-r28.md: vgpu_turbo_lib2_call_v1, vgpu_turbo_lib2_done_v1)

// The same and the cuBLAS split-K table the profile carries (numerics.cublas_splitk: 0 none, 1 t4, 2 a10g). It is only in force when the model is
// the Ampere rule (VGPU_TC_EXACT=0 turns the tensor-core sums and the slices off together).
extern "C" __attribute__((visibility("default"))) int vgpu_tensor_sum_v2(int device, unsigned* chunk, unsigned* chunk_tf32, int* cc, int* splitk) {
  const int model = vgpu_tensor_sum_v1(device, chunk, chunk_tf32, cc);
  if (splitk) {
    *splitk = 0;
    if (model == 1) {
      State& s = st();
      std::lock_guard<std::recursive_mutex> lock(s.mu);
      try {
        ensure_init(s);
        *splitk = static_cast<int>(s.rt->device(device).profile().numerics.cublas_splitk);
      } catch (const std::exception&) {
      }
    }
  }
  return model;
}

// The table of products recorded on a card that the profile carries (numerics.cublas_recorded: 0 none, 1 rtx3060, 2 t4, 3 a10g, 4 a100, 5 h100;
// nvidia/src/cublas_recorded.hpp). Like the split-K table it is only in force with a tensor-core sum model (VGPU_TC_EXACT=0 turns it off too).
extern "C" __attribute__((visibility("default"))) int vgpu_cublas_recorded_v1(int device) {
  unsigned chunk = 0, chunk_tf32 = 0;
  int cc = 0;
  if (vgpu_tensor_sum_v1(device, &chunk, &chunk_tf32, &cc) == 0) return 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    return static_cast<int>(s.rt->device(device).profile().numerics.cublas_recorded);
  } catch (const std::exception&) {
  }
  return 0;
}

// The smallest m*n*k at which the profile's cuBLAS takes its TF32 tensor-core kernel (numerics.cublas_tf32_min_mnk; 2^21 when the key is absent).
extern "C" __attribute__((visibility("default"))) long long vgpu_cublas_tf32_min_mnk_v1(int device) {
  long long v = int64_t(1) << 21;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    v = static_cast<long long>(s.rt->device(device).profile().numerics.cublas_tf32_min_mnk);
  } catch (const std::exception&) {
  }
  return v;
}

// Does the profile's cuBLAS round a TF32 tie to even (numerics.cublas_tf32_ties; away from zero when the key is absent)? 1 or 0.
extern "C" __attribute__((visibility("default"))) int vgpu_cublas_tf32_ties_even_v1(int device) {
  int v = 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    v = s.rt->device(device).profile().numerics.cublas_tf32_ties_even ? 1 : 0;
  } catch (const std::exception&) {
  }
  return v;
}

// Does the profile's cuDNN have an engine for a rotary embedding alone in its graph (numerics.cudnn_rope_alone; false when the key is absent)? 1 or 0.
extern "C" __attribute__((visibility("default"))) int vgpu_cudnn_rope_alone_v1(int device) {
  int v = 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    v = s.rt->device(device).profile().numerics.cudnn_rope_alone ? 1 : 0;
  } catch (const std::exception&) {
  }
  return v;
}

// The sum rule the profile of `device` names for the e4m3 forms of wgmma (numerics.tensor_sum_wgmma_fp8: hopper), which cuDNN's FP8 attention uses
// for both products on that card. 1 and the rule's numbers in the out parameters, or 0 for the sequential sum (the key absent, or VGPU_TC_EXACT=0).
extern "C" __attribute__((visibility("default"))) int vgpu_cudnn_wgmma_fp8_rule_v1(int device, unsigned* chunk, int* grid, int* out_bits) {
  int v = 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    if (const vgpu::Fp8SumRule* r = vgpu::exec::tc86::wgmma_fp8_rule(s.rt->device(device).profile())) {
      *chunk = r->chunk, *grid = r->grid, *out_bits = r->out_bits;
      v = 1;
    }
  } catch (const std::exception&) {
  }
  return v;
}

// The cuBLASLt rules the profile of `device` carries, as bits: 1 numerics.cublaslt_outer_vector_align, 2 numerics.cublaslt_hopper_scale_n_any, 4 numerics.cublaslt_outer_vector_refused, 8 numerics.cublaslt_fp8_out_align (0 when absent).
extern "C" __attribute__((visibility("default"))) int vgpu_cublaslt_rules_v1(int device) {
  int v = 0;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    const auto& n = s.rt->device(device).profile().numerics;
    v = (n.cublaslt_outer_vector_align ? 1 : 0) | (n.cublaslt_hopper_scale_n_any ? 2 : 0) | (n.cublaslt_outer_vector_refused ? 4 : 0) | (n.cublaslt_fp8_out_align ? 8 : 0);
  } catch (const std::exception&) {
  }
  return v;
}

// ---- What libcuda reaches by name, to order the driver API's work with the stream lanes (cuLaunchHostFunc, #487) -----------
// The driver API has no lanes of its own: a host function it queues is a lane item here, and its stream, event and
// synchronization calls ask these (dlsym, as for capture, driver_capture.inc). None is traced or profiled: they are not
// calls the program made. Every one of them acts only once a host function has been queued by either API
// (vgpu_async_host_used_v1), so a program that never queues one is not changed by them.
extern "C" __attribute__((visibility("default"))) int vgpu_async_host_used_v1(void) {
  return g_host_used.load(std::memory_order_relaxed) ? 1 : 0;
}
// Queues `fn` behind the stream's work; the call returns at once.
extern "C" __attribute__((visibility("default"))) void vgpu_async_host_fn_v1(void* stream, cudaHostFn_t fn, void* user) {
  async_push_host(reinterpret_cast<cudaStream_t>(stream), fn, user);
}
// Returns once the stream's earlier host work has finished (work issued on the stream follows it).
extern "C" __attribute__((visibility("default"))) void vgpu_async_order_v1(void* stream) {
  if (!g_host_used.load(std::memory_order_relaxed)) return;
  async_order(reinterpret_cast<cudaStream_t>(stream));
}
extern "C" __attribute__((visibility("default"))) int vgpu_async_stream_busy_v1(void* stream) {
  if (!g_host_used.load(std::memory_order_relaxed)) return 0;
  return async_stream_busy(reinterpret_cast<cudaStream_t>(stream)) ? 1 : 0;
}
extern "C" __attribute__((visibility("default"))) void vgpu_async_wait_stream_v1(void* stream) {
  if (!g_host_used.load(std::memory_order_relaxed)) return;
  async_wait_stream(reinterpret_cast<cudaStream_t>(stream));
}
extern "C" __attribute__((visibility("default"))) void vgpu_async_wait_device_v1(void) {
  if (g_host_used.load(std::memory_order_relaxed)) async_wait_device();
}
// VGPU_ASYNC_LAUNCH=late: a driver call follows the runtime's held kernels (the two share the API lock).
extern "C" __attribute__((visibility("default"))) void vgpu_async_late_start_v1(void) { late_start(); }
// The event record the driver API's cuEventRecord makes on the runtime event that stands for its event: queued behind
// the stream's pending work, else stamped now. Nothing else of cudaEventRecord (no capture, no profiler record: the
// driver call makes its own).
extern "C" __attribute__((visibility("default"))) void vgpu_async_event_record_v1(void* event, void* stream) {
  const cudaEvent_t e = reinterpret_cast<cudaEvent_t>(event);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool blocking = stream_is_blocking(s);
  std::lock_guard<std::mutex> lock(g_event_mu);
  RtEvent* r = find_event(e);
  if (!r) return;
  r->captured = false;
  r->capture_deps.clear();
  r->recorded = true;
  if (!async_record_locked(r, e, s, blocking)) r->when = std::chrono::steady_clock::now();
}
// 0: not a runtime event, never recorded, or last recorded in a capture (the driver's own answer stands); 1: complete,
// with the time it completed in nanoseconds of the steady clock (CLOCK_MONOTONIC); 2: recorded behind work that has
// not finished.
extern "C" __attribute__((visibility("default"))) int vgpu_async_event_state_v1(void* event, long long* when_ns) {
  std::lock_guard<std::mutex> lock(g_event_mu);
  const RtEvent* r = find_event(reinterpret_cast<cudaEvent_t>(event));
  if (!r || !r->recorded || r->captured) return 0;
  if (r->outstanding) return 2;
  if (when_ns) *when_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(r->when.time_since_epoch()).count();
  return 1;
}
extern "C" __attribute__((visibility("default"))) void vgpu_async_wait_event_v1(void* event) {
  async_wait_event(reinterpret_cast<cudaEvent_t>(event));
}
// cuStreamWaitEvent: the stream's later work follows an event that is still pending.
extern "C" __attribute__((visibility("default"))) void vgpu_async_stream_wait_event_v1(void* stream, void* event) {
  async_wait_event_on_stream(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<cudaEvent_t>(event));
}
// A stream the driver API made without CU_STREAM_NON_BLOCKING orders against the legacy default stream; one made with
// it does not (the runtime knows only its own streams' flags).
extern "C" __attribute__((visibility("default"))) void vgpu_async_stream_flags_v1(void* stream, int non_blocking, int created) {
  std::lock_guard<std::mutex> lock(g_stream_mu);
  if (created && non_blocking) g_drv_nonblocking.insert(stream);
  else g_drv_nonblocking.erase(stream);
}

static cudaError_t cudaEventCreateWithFlags_body(cudaEvent_t* e, unsigned int flags) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (!e) return cudaErrorInvalidValue;
  // Default, BlockingSync, DisableTiming and Interprocess are all there are, and an interprocess event cannot time:
  // anything else is an invalid value on an RTX 3060, and no event is made.
  if ((flags & ~static_cast<unsigned>(cudaEventBlockingSync | cudaEventDisableTiming | cudaEventInterprocess)) ||
      ((flags & cudaEventInterprocess) && !(flags & cudaEventDisableTiming)))
    return cudaErrorInvalidValue;
  auto rec = std::make_unique<RtEvent>();
  rec->timing = (flags & cudaEventDisableTiming) == 0;
  std::lock_guard<std::mutex> lock(g_event_mu);
  *e = reinterpret_cast<cudaEvent_t>(rec.get());
  g_events[*e] = std::move(rec);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int flags) {
  return traced_call("cudaEventCreateWithFlags", cudaEventCreateWithFlags_body, e, flags);
}
static cudaError_t cudaEventCreate_body(cudaEvent_t* e) {
  return cudaEventCreateWithFlags(e, cudaEventDefault);
}

VGPU_EXPORT cudaError_t cudaEventCreate(cudaEvent_t* e) {
  return traced_call("cudaEventCreate", cudaEventCreate_body, e);
}
// Round 36 part U (patch 0157, VGPU_HOST_GPU_EVENTTIME=1, vgpu/host_gpu_r36_eventtime.hpp): before an event that can be timed is stamped, the launches
// queued on the host GPU end, so that the time between two events holds the work between them. Called with no lock held (the wait takes the API lock).
static void event_card_wait(cudaEvent_t e, cudaStream_t stream) {
  if (!vgpu::hostgpu::r36et::on()) return;
  bool timing = false;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    const RtEvent* r = find_event(e);
    timing = r && r->timing;
  }
  if (!timing) return;
  unsigned long long id = 0;
  std::vector<void*> deps;
  if (vgpu::hostgpu::r36et::waits(true, timing, capture_position(stream, &id, &deps))) vgpu::hostgpu::r36et::wait([] { card_settle_current(); });
}
static cudaError_t cudaEventRecord_body(cudaEvent_t e, cudaStream_t stream) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (capture_invalidated(stream)) return cudaErrorStreamCaptureInvalidated;
  event_card_wait(e, stream);   // (patch 0157)
  const bool blocking = g_async_used.load(std::memory_order_relaxed) && stream_is_blocking(stream);
  std::lock_guard<std::mutex> lock(g_event_mu);
  RtEvent* r = find_event(e);
  if (!r) return cudaErrorInvalidResourceHandle;
  // On a capturing stream an event records where the capture has got to, for a
  // later wait to depend on; it is not a node, and nothing has run. (The event
  // lock is taken before the graph lock, the order kept everywhere.)
  unsigned long long id = 0;
  std::vector<void*> deps;
  if (capture_position(stream, &id, &deps)) {
    r->captured = true;
    r->capture_id = id;
    r->capture_deps = std::move(deps);
    return cudaSuccess;
  }
  r->captured = false;
  r->capture_deps.clear();
  r->recorded = true;
  // Behind a host function that has not finished the event is not complete: the stream's worker stamps it.
  if (!async_record_locked(r, e, stream, blocking)) r->when = std::chrono::steady_clock::now();
  // A profiler's record of the event being recorded on its stream.
  if (vgpu::profiling::enabled()) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::CudaEvent;
    ev.start_ns = ev.end_ns = vgpu::profiling::now_ns();
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.correlation = vgpu::profiling::work_correlation();
    ev.stream = reinterpret_cast<uint64_t>(stream);
    ev.handle = reinterpret_cast<uint64_t>(e);
    vgpu::profiling::record(std::move(ev));
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaEventRecord", cudaEventRecord_body, e, stream);
}

// cudaEventRecordExternal makes the record a node of its own when the stream
// is capturing -- the event is recorded each time the graph runs, which is how
// a graph is timed from outside. Without it, this is cudaEventRecord.
static cudaError_t cudaEventRecordWithFlags_traced(cudaEvent_t e, cudaStream_t stream, unsigned int flags) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (flags & ~static_cast<unsigned>(cudaEventRecordExternal)) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (!(flags & cudaEventRecordExternal)) return cudaEventRecord(e, stream);
  const bool blocking = g_async_used.load(std::memory_order_relaxed) && stream_is_blocking(stream);
  std::lock_guard<std::mutex> lock(g_event_mu);
  RtEvent* r = find_event(e);
  if (!r) return cudaErrorInvalidResourceHandle;
  unsigned long long id = 0;
  std::vector<void*> deps;
  if (capture_event_node(stream, /*record=*/true, e, &id, &deps)) {
    r->captured = true;   // a wait later in the capture depends on the node
    r->capture_id = id;
    r->capture_deps = std::move(deps);
    return cudaSuccess;
  }
  r->captured = false;
  r->capture_deps.clear();
  r->recorded = true;
  if (!async_record_locked(r, e, stream, blocking)) r->when = std::chrono::steady_clock::now();
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t stream, unsigned int flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaEventRecordWithFlags", cudaEventRecordWithFlags_traced, e, stream, flags);
}

// What an event-record node does when its graph runs, and what a wait node
// does: record the event now; and check it exists, since everything before a
// wait has already finished in a synchronous engine. Neither consults capture
// state -- they are the graph running, not a stream being captured.
cudaError_t record_event_now(cudaEvent_t e) {
  std::lock_guard<std::mutex> lock(g_event_mu);
  RtEvent* r = find_event(e);
  if (!r) return cudaErrorInvalidResourceHandle;
  r->captured = false;
  r->capture_deps.clear();
  r->recorded = true;
  r->when = std::chrono::steady_clock::now();
  return cudaSuccess;
}
cudaError_t wait_event_now(cudaEvent_t e) {
  std::lock_guard<std::mutex> lock(g_event_mu);
  return find_event(e) ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

// Outside a capture every operation has finished before its call returns, so a
// wait has nothing to wait for. Inside one it is how streams are joined: the
// waiting stream's next operation depends on where the event's stream had got
// to, and a stream not yet capturing joins the capture -- a fork. The rules on
// what may be waited on are CUDA's, each with the error it documents.
static cudaError_t cudaStreamWaitEvent_body(cudaStream_t stream, cudaEvent_t e, unsigned int flags) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (flags & ~static_cast<unsigned>(cudaEventWaitExternal)) return cudaErrorInvalidValue;
  if (capture_invalidated(stream)) return cudaErrorStreamCaptureInvalidated;
  SyncScope waited(vgpu::profiling::SyncKind::StreamWaitEvent, stream, e);
  bool captured = false;
  unsigned long long id = 0;
  std::vector<void*> deps;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    const RtEvent* r = find_event(e);
    if (!r) return cudaErrorInvalidResourceHandle;
    captured = r->captured;
    id = r->capture_id;
    deps = r->capture_deps;
  }
  // cudaEventWaitExternal: a wait node of its own in the capture, on an event
  // from outside it.
  if (flags & cudaEventWaitExternal) {
    capture_event_node(stream, /*record=*/false, e, nullptr, nullptr);
    return cudaSuccess;
  }
  const cudaError_t waited_rc = capture_wait(stream, captured, id, deps);
  // Outside a capture, a wait on an event that is still pending holds the stream's later work back.
  if (waited_rc == cudaSuccess && !captured && !capture_active(stream)) async_wait_event_on_stream(stream, e);
  return waited_rc;
}

VGPU_EXPORT cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t e, unsigned int flags) {
  return traced_call("cudaStreamWaitEvent", cudaStreamWaitEvent_body, stream, e, flags);
}

// An event handle carries no state beyond its origin. Every operation here
// finishes before the call that started it returns, so an event another process
// records is complete by the time its handle can be read -- which makes a
// cross-process wait on it satisfied, rather than skipped.
static cudaError_t cudaIpcGetEventHandle_traced(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
  if (!handle) return cudaErrorInvalidValue;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    if (!find_event(event)) return cudaErrorInvalidResourceHandle;
  }
  IpcEventPayload p{};
  p.magic = kIpcMagic;
  p.version = kIpcVersion;
  p.pid = static_cast<uint32_t>(::getpid());
  std::memcpy(handle, &p, sizeof p);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
  return traced_call("cudaIpcGetEventHandle", cudaIpcGetEventHandle_traced, handle, event);
}

static cudaError_t cudaIpcOpenEventHandle_traced(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
  if (!event) return cudaErrorInvalidValue;
  IpcEventPayload p{};
  std::memcpy(&p, &handle, sizeof p);
  if (p.magic != kIpcMagic || p.version != kIpcVersion) return cudaErrorInvalidValue;
  if (p.pid == static_cast<uint32_t>(::getpid())) return cudaErrorInvalidValue;
  // Already recorded: the work it stands for was complete before the exporting
  // process could hand the handle over.
  const cudaError_t rc = cudaEventCreateWithFlags(event, cudaEventDisableTiming);
  if (rc != cudaSuccess) return rc;
  std::lock_guard<std::mutex> lock(g_event_mu);
  if (RtEvent* r = find_event(*event)) {
    r->recorded = true;
    r->when = std::chrono::steady_clock::now();
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
  return traced_call("cudaIpcOpenEventHandle", cudaIpcOpenEventHandle_traced, event, handle);
}

bool capture_id_alive(unsigned long long id);

// What an event last recorded in a capture answers to a query, a wait for it or a time: while that
// capture goes on, cudaErrorCapturedEvent (which invalidates the capture, as any such call does); once
// it has ended, the event is gone and the answer is cudaErrorInvalidValue until it is recorded again --
// both measured on an RTX 3060 (driver 13.2), against the documented CapturedEvent alone.
// A wait for the event, or a query of it, also invalidates the capture in Relaxed mode, where the unsafe-call gate
// lets it through (an RTX 3060: cudaStreamEndCapture then answers cudaErrorStreamCaptureInvalidated); a time does not.
// Once the capture has been invalidated (by this kind of call or any other), the event is as good as gone: the
// next wait or query answers cudaErrorInvalidValue (an RTX 3060, Relaxed mode: cudaEventQuery 907, then
// cudaEventSynchronize 1). `was_invalidated` is the capture's state before this call's own unsafe-call gate ran.
void invalidate_capture_id(unsigned long long id, const char* why);
bool capture_id_invalidated(unsigned long long id);
static cudaError_t captured_event_answer(unsigned long long capture_id, const char* invalidating = nullptr,
                                         bool was_invalidated = false) {
  if (!capture_id_alive(capture_id) || was_invalidated) return cudaErrorInvalidValue;
  if (invalidating) invalidate_capture_id(capture_id, invalidating);
  return cudaErrorCapturedEvent;
}
// Whether `e` was last recorded in a capture that something has already invalidated.
static bool event_capture_invalidated(cudaEvent_t e) {
  unsigned long long id = 0;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    const RtEvent* r = find_event(e);
    if (!r || !r->captured) return false;
    id = r->capture_id;
  }
  return capture_id_invalidated(id);
}

static cudaError_t cudaEventSynchronize_body(cudaEvent_t e) {
  card_settle_current();   // (round 26)
  if (const cudaError_t dead = dead_context()) return dead;
  const bool was_invalidated = event_capture_invalidated(e);
  const cudaError_t unsafe_ = capture_unsafe_gate("cudaEventSynchronize");
  SyncScope waited(vgpu::profiling::SyncKind::Event, nullptr, e);
  pool_waited_for(t_current_device, nullptr, true);
  bool captured = false;
  unsigned long long id = 0;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    const RtEvent* r = find_event(e);
    if (!r) return unsafe_ ? unsafe_ : cudaErrorInvalidResourceHandle;
    captured = r->captured, id = r->capture_id;
  }
  if (captured) return captured_event_answer(id, "cudaEventSynchronize", was_invalidated);
  return unsafe_;
}

VGPU_EXPORT cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  async_wait_event(e);
  return traced_call("cudaEventSynchronize", cudaEventSynchronize_body, e);
}
static cudaError_t cudaEventQuery_body(cudaEvent_t e) {
  if (const cudaError_t dead = dead_context()) return dead;
  const bool was_invalidated = event_capture_invalidated(e);
  const cudaError_t unsafe_ = capture_unsafe_gate("cudaEventQuery");
  bool captured = false, pending = false;
  unsigned long long id = 0;
  {
    std::lock_guard<std::mutex> lock(g_event_mu);
    const RtEvent* r = find_event(e);
    if (!r) return unsafe_ ? unsafe_ : cudaErrorInvalidResourceHandle;
    captured = r->captured, id = r->capture_id;   // it stands for work not yet run
    pending = r->outstanding != 0;
  }
  if (captured) return captured_event_answer(id, "cudaEventQuery", was_invalidated);
  if (!unsafe_ && pending) {   // recorded behind a host function or a kernel that has not finished
    late_release();
    return cudaErrorNotReady;
  }
  return unsafe_;
}

VGPU_EXPORT cudaError_t cudaEventQuery(cudaEvent_t e) {
  return traced_call("cudaEventQuery", cudaEventQuery_body, e);
}
static cudaError_t cudaEventElapsedTime_traced(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (const cudaError_t dead = dead_context()) return dead;
  if (!ms) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_event_mu);
  const RtEvent* a = find_event(start);
  const RtEvent* b = find_event(end);
  // Documented: an event never recorded, or created with
  // cudaEventDisableTiming, is cudaErrorInvalidResourceHandle.
  // cudaErrorNotReady is for recorded work that has not finished: an event queued behind a host function.
  if (a && b && (a->captured || b->captured)) return captured_event_answer(a->captured ? a->capture_id : b->capture_id);
  if (!a || !b || !a->recorded || !b->recorded || !a->timing || !b->timing)
    return cudaErrorInvalidResourceHandle;
  // Recorded behind work that has not finished: the documented cudaErrorNotReady.
  if (a->outstanding || b->outstanding) return cudaErrorNotReady;
  *ms = std::chrono::duration<float, std::milli>(b->when - a->when).count();
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return traced_call("cudaEventElapsedTime", cudaEventElapsedTime_traced, ms, start, end);
}
// CUDA 12.8 added _v2 of the elapsed-time query for the event kinds it brought;
// for the events this engine makes it is the same query.
#if CUDART_VERSION >= 12080
static cudaError_t cudaEventElapsedTime_v2_traced(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return cudaEventElapsedTime(ms, start, end);
}

VGPU_EXPORT cudaError_t cudaEventElapsedTime_v2(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return traced_call(VGPU_CB_V2("cudaEventElapsedTime"), cudaEventElapsedTime_v2_traced, ms, start, end);
}
#endif
static cudaError_t cudaEventDestroy_body(cudaEvent_t e) {
  if (const cudaError_t dead = dead_context()) return dead;
  std::lock_guard<std::mutex> lock(g_event_mu);
  return g_events.erase(e) ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

VGPU_EXPORT cudaError_t cudaEventDestroy(cudaEvent_t e) {
  return traced_call("cudaEventDestroy", cudaEventDestroy_body, e);
}

/* ===================================================================== */
/* Errors and versions                                                   */
/* ===================================================================== */

// The last error, and nothing else: reading it clears it even when a kernel
// has killed the context, as on an RTX 3060 -- after a failed device assert,
// cudaDeviceSynchronize then cudaGetLastError report cudaErrorAssert, and the
// next cudaGetLastError reports success. The context is no less dead: the next
// call that needs it fails again and sets it again (dead_context). Nor does a
// kernel's fault reach the last error before such a call: right after the
// launch, these report success.
static cudaError_t cudaGetLastError_body(void) {
  take_deferred_launch_errors();
  cudaError_t e = g_last_error;
  g_last_error = cudaSuccess;
  g_async_error = cudaSuccess;
  return e;
}

VGPU_EXPORT cudaError_t cudaGetLastError(void) {
  return traced_call("cudaGetLastError", cudaGetLastError_body);
}
static cudaError_t cudaPeekAtLastError_body(void) {
  take_deferred_launch_errors();
  return g_last_error;
}

VGPU_EXPORT cudaError_t cudaPeekAtLastError(void) {
  return traced_call("cudaPeekAtLastError", cudaPeekAtLastError_body);
}

// Both name every code the runtime API declares, from the table shared with
// the driver shim (error_names.hpp). They used to name only the codes this
// shim returns, so a program printing the name of a real code it got from a
// library -- cudaErrorNoDevice, cudaErrorNotReady, cudaErrorPeerAccessAlreadyEnabled
// -- was told "cudaErrorUnknown", confidently wrong. A code no header declares
// gets the documented "unrecognized error code".
// A profiler lists both as calls, as NVIDIA's does (measured: a record for each),
// and a subscriber is shown the string they return.
VGPU_EXPORT const char* cudaGetErrorString(cudaError_t error) {
  const char* text = nullptr;
  const vgpu_traced::KeptArgs<cudaError_t> kept(error);
  note_kept(kept);
  vgpu::profiling::ApiCall call("cudaGetErrorString");
  const vgpu::cuda::ErrorInfo* e = vgpu::cuda::find_error(static_cast<int>(error));
  text = e && e->runtime_name ? e->text : "unrecognized error code";
  call.set_return_value(&text);
  return text;
}
VGPU_EXPORT const char* cudaGetErrorName(cudaError_t error) {
  const char* text = nullptr;
  const vgpu_traced::KeptArgs<cudaError_t> kept(error);
  note_kept(kept);
  vgpu::profiling::ApiCall call("cudaGetErrorName");
  const vgpu::cuda::ErrorInfo* e = vgpu::cuda::find_error(static_cast<int>(error));
  text = e && e->runtime_name ? e->runtime_name : "unrecognized error code";
  call.set_return_value(&text);
  return text;
}

static cudaError_t cudaDriverGetVersion_body(int* v) {
  if (v) *v = vgpu::driver_version();
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaDriverGetVersion(int* v) {
  return traced_call("cudaDriverGetVersion", cudaDriverGetVersion_body, v);
}
static cudaError_t cudaRuntimeGetVersion_body(int* v) {
  if (v) *v = kRuntimeVersion;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaRuntimeGetVersion(int* v) {
  return traced_call("cudaRuntimeGetVersion", cudaRuntimeGetVersion_body, v);
}

// Driver entry points: how a runtime program reaches a driver function without
// linking libcuda -- CUTLASS gets cuTensorMapEncodeTiled this way. The answer
// has to come from this simulator, not from whatever libcuda.so.1 the loader
// would find by name: on a machine with an NVIDIA driver installed that is the
// real one, and a tensor map encoded by it means nothing here.
//
// The tensor-map functions touch no device, so this library answers them
// itself. Everything else comes from the simulator's libcuda beside it -- but
// loading that into the program puts a second copy of the engine in the
// process, which a sanitizer build reports as an ODR violation, so it is done
// only for the entry points that need it.
namespace {
constexpr int kCuSuccess = 0, kCuInvalidValue = 1, kCuNotSupported = 801;

int tmap_result(const char* api, vgpu::exec::TmapResult r, const std::string& why) {
  if (r == vgpu::exec::TmapResult::Ok) return kCuSuccess;
  if (!quiet()) std::fprintf(stderr, "[vgpu] %s: %s\n", api, why.c_str());
  return r == vgpu::exec::TmapResult::Unsupported ? kCuNotSupported : kCuInvalidValue;
}
int rt_tensor_map_encode_tiled(void* tensorMap, unsigned dataType, unsigned rank, void* globalAddress,
                               const unsigned long long* globalDim, const unsigned long long* globalStrides,
                               const unsigned* boxDim, const unsigned* elementStrides, unsigned interleave,
                               unsigned swizzle, unsigned l2Promotion, unsigned oobFill) {
  std::string why;
  const auto r = vgpu::exec::encode_tiled(tensorMap, dataType, rank, globalAddress, globalDim,
                                          globalStrides, boxDim, elementStrides, interleave, swizzle,
                                          l2Promotion, oobFill, &why, vgpu::hostgpu::r39tm::on() && vgpu::hostgpu::turbo_selected() && vgpu::runtime::shared_runtime()->device(0).profile().cc_major == 12);   // (the card's form: round 39, patch 0246)
  return tmap_result("cuTensorMapEncodeTiled", r, why);
}
int rt_tensor_map_replace_address(void* tensorMap, void* globalAddress) {
  std::string why;
  return tmap_result("cuTensorMapReplaceAddress",
                     vgpu::exec::replace_address(tensorMap, globalAddress, &why), why);
}
int rt_tensor_map_encode_im2col(void* tensorMap, unsigned dataType, unsigned rank, void* globalAddress,
                                const unsigned long long* globalDim, const unsigned long long* globalStrides,
                                const int* lowerCorner, const int* upperCorner, unsigned channelsPerPixel,
                                unsigned pixelsPerColumn, const unsigned* elementStrides, unsigned interleave,
                                unsigned swizzle, unsigned l2Promotion, unsigned oobFill) {
  std::string why;
  const auto r = vgpu::exec::encode_im2col(tensorMap, dataType, rank, globalAddress, globalDim, globalStrides,
                                           lowerCorner, upperCorner, channelsPerPixel, pixelsPerColumn,
                                           elementStrides, interleave, swizzle, l2Promotion, oobFill, &why);
  return tmap_result("cuTensorMapEncodeIm2col", r, why);
}

using GetProcAddressFn = int (*)(const char*, void**, int, unsigned long long, int*);
GetProcAddressFn simulator_get_proc_address() {
  static GetProcAddressFn fn = []() -> GetProcAddressFn {
    // The driver `vgpu run --preload` loaded privately (load_private_preloads): the runtime has initialised it and handed
    // it its contexts as for a linked one. It stays private: loading it again with RTLD_GLOBAL, below, would put its
    // functions in the global scope after all, where a library loaded later binds its own `cuInit` variable to them (#597).
    if (void* h = g_private_driver.load(std::memory_order_acquire))
      return reinterpret_cast<GetProcAddressFn>(dlsym(h, "cuGetProcAddress_v2"));
    Dl_info self{};
    if (!dladdr(reinterpret_cast<void*>(&simulator_get_proc_address), &self) || !self.dli_fname)
      return nullptr;
    std::string dir = self.dli_fname;
    dir = dir.substr(0, dir.find_last_of('/') + 1);
    // Whether the runtime already sees the driver (the program links libcuda, or preloads it): then it has been
    // initialised and handed the runtime's contexts as usual, and there is nothing more to do here.
    const bool seen = driver_dlsym("vgpu_driver_bind_primary_v1") != nullptr;   // (a private one returned above)
    void* h = dlopen((dir + "libcuda.so.1").c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!h) return nullptr;
    if (seen) return reinterpret_cast<GetProcAddressFn>(dlsym(h, "cuGetProcAddress_v2"));
    // The driver as the runtime leaves it (#604). An RTX 3060's cudaGetDriverEntryPoint initialises the driver,
    // before any other runtime call too: the functions it gives work without a cuInit of the program's own. The
    // primary context is the runtime's to hand over: the threads it has used take it at their first driver call
    // (bind_driver_context), and the others start with none, as on the card.
    using CuInit = int (*)(unsigned int);
    if (auto init = reinterpret_cast<CuInit>(dlsym(h, "cuInit"))) init(0);
    g_driver_loads.fetch_add(1, std::memory_order_release);
    return reinterpret_cast<GetProcAddressFn>(dlsym(h, "cuGetProcAddress_v2"));
  }();
  return fn;
}

cudaError_t driver_entry_point(const char* symbol, void** funcPtr, int version,
                               unsigned long long flags,
                               cudaDriverEntryPointQueryResult* driverStatus) {
  if (!symbol || !funcPtr) return cudaErrorInvalidValue;
  if (version > vgpu::driver_version()) return cudaErrorInvalidValue;
  *funcPtr = nullptr;
  static const struct { const char* name; void* fn; } kLocal[] = {
      {"cuTensorMapEncodeTiled", reinterpret_cast<void*>(&rt_tensor_map_encode_tiled)},
      {"cuTensorMapReplaceAddress", reinterpret_cast<void*>(&rt_tensor_map_replace_address)},
      {"cuTensorMapEncodeIm2col", reinterpret_cast<void*>(&rt_tensor_map_encode_im2col)},
  };
  for (const auto& e : kLocal)
    if (std::strcmp(symbol, e.name) == 0) {
      *funcPtr = e.fn;
      if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
      return cudaSuccess;
    }
  GetProcAddressFn get = simulator_get_proc_address();
  if (!get) {
    std::fprintf(stderr, "[vgpu] cudaGetDriverEntryPoint: this simulator's libcuda.so.1 was not "
                         "found beside its libcudart\n");
    return cudaErrorNotSupported;
  }
  int status = 0;
  // The CUresult is not the question; the status says whether it was found.
  (void)get(symbol, funcPtr, version, flags, &status);
  if (!*funcPtr && status == 0) status = 1;   // CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
  if (driverStatus) *driverStatus = static_cast<cudaDriverEntryPointQueryResult>(status);
  return cudaSuccess;
}
}  // namespace

static cudaError_t cudaGetDriverEntryPoint_traced(const char* symbol, void** funcPtr, unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
  return driver_entry_point(symbol, funcPtr, CUDART_VERSION, flags, driverStatus);
}

// For the driver shim (adopt_runtime_context in driver_api.cpp): the device whose primary context this thread would
// have current had the driver been loaded when the runtime used it, or -1.
VGPU_EXPORT int vgpu_runtime_thread_device_v1() { return t_unbound_device; }

// For the driver shim (api() in driver_api.cpp): whether the runtime has started. A program that links only libcudart and loads libcuda itself
// (dlopen, so the driver is in no scope the runtime looks in, or loaded after the runtime started) has a driver nobody has initialised. On a
// card the runtime brought the driver up when it started, so the program's first driver call finds it initialised; the shim does the same
// when it is first called (#685).
VGPU_EXPORT int vgpu_runtime_started_v1() { return st().initialized.load(std::memory_order_acquire) ? 1 : 0; }

VGPU_EXPORT cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
  return traced_call("cudaGetDriverEntryPoint", cudaGetDriverEntryPoint_traced, symbol, funcPtr, flags, driverStatus);
}
#if CUDART_VERSION >= 12050
static cudaError_t cudaGetDriverEntryPointByVersion_traced(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
  return driver_entry_point(symbol, funcPtr, static_cast<int>(cudaVersion), flags, driverStatus);
}

VGPU_EXPORT cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
  return traced_call("cudaGetDriverEntryPointByVersion", cudaGetDriverEntryPointByVersion_traced, symbol, funcPtr, cudaVersion, flags, driverStatus);
}
#endif

/* ===================================================================== */
/* CUDA Graphs: real stream capture and replay                           */
/*                                                                       */
/* Capture must genuinely record instead of executing — workloads verify */
/* a replayed graph's output against a directly-launched reference, so a */
/* no-op stub would silently produce wrong results.                      */
/* ===================================================================== */

namespace {

// One operation inside a captured region. A graph is not only kernels: a
// framework captures copies and fills alongside them, and replaying with those
// missing produces confidently wrong results rather than an error.
struct RecordedLaunch {
  enum class Kind { Kernel, Memcpy, Memset, Host } kind = Kind::Kernel;
  // Kernel
  const void* func = nullptr;
  dim3 grid, block;
  size_t shared = 0;
  std::vector<std::vector<uint8_t>> arg_bytes;  // deep copy of parameter values
  std::vector<void*> arg_ptrs;                  // rebuilt to point at arg_bytes
  // How it was launched, which the replay has to repeat: a cooperative launch's
  // blocks are resident together and get the grid-barrier workspace grid.sync()
  // needs, and a cluster shape is what %cluster_* report. Dropping either would
  // run the kernel as something else.
  bool cooperative = false;
  std::array<uint32_t, 3> cluster{0, 0, 0};
  // Memcpy / Memset. Pointers are recorded, not the data behind them: a graph
  // reads whatever the buffers hold at replay time, which is what makes
  // replaying a captured step with new inputs meaningful.
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
  cudaMemcpyKind copy_kind = cudaMemcpyDefault;
  int fill_value = 0;
  // A copy or fill with a shape: `bytes` is one row, and there are `height`
  // rows `*_pitch` bytes apart in `depth` slices `*_slice` bytes apart. A
  // linear one is one row. A fill writes elements of `elem_size` bytes, each
  // the low `elem_size` bytes of `fill_value` -- a 4-byte fill of 2 writes 2
  // into every int, not the byte 2 into every byte.
  size_t height = 1, depth = 1;
  size_t dst_pitch = 0, src_pitch = 0, dst_slice = 0, src_slice = 0;
  unsigned elem_size = 1;
  // What the node was built or set with, which Get*Params hands back as given:
  // the shape above is how it runs, these are how it was asked for.
  // External semaphore signal and wait nodes: the semaphore handles and the parameters of each, as given
  // (cudaExternalSemaphoreSignalParams or WaitParams, whichever the node is, numExtSems of them).
  std::vector<cudaExternalSemaphore_t> ext_sems;
  std::vector<unsigned char> ext_params;
  cudaMemcpy3DParms copy_params{};
  bool array_copy = false;    // copy_params names a CUDA array: replayed as the cudaMemcpy3D it is
  cudaMemsetParams fill_params{};
  // Host: either the function a program handed cudaGraphAddHostNode, which
  // HostNodeGetParams has to hand back, or a vendor-library call that computes
  // on the CPU and left a closure behind. A closure is replayed by re-running
  // it, which re-reads device memory then -- so it sees what the graph's
  // kernels produced, exactly as the real library would.
  cudaHostFn_t host_fn = nullptr;
  void* host_user = nullptr;
  std::function<void()> host_op;
  // Event record and event wait nodes: which event.
  cudaEvent_t event = nullptr;
};

// A graph is a directed acyclic graph of nodes, which is what CUDA's own
// structure is and what the explicit API builds: a program adds nodes, says
// which depend on which, and the launch runs them in an order that respects
// that. Capture builds the same structure -- each recorded operation depends on
// the one before it, which is the order the stream would have run them in.
//
// A node's address is its handle, so nodes are held behind pointers and never
// move.
// What a profiler is told of graphs (vgpu/profiling.hpp), each as NVIDIA's
// driver does it (measured on an RTX 3060, see nvidia/docs/cupti.md): graphs,
// nodes and dependencies by handle, and no context except for executable graphs.
static void graph_event(vgpu::profiling::Resource what, const void* graph, const void* original_graph = nullptr,
                        const void* node = nullptr, const void* original_node = nullptr, int node_type = 0,
                        const void* dependency = nullptr, const void* exec = nullptr, bool context = false) {
  if (!vgpu::profiling::hooked() || vgpu::profiling::silenced()) return;
  vgpu::profiling::ResourceInfo info;
  info.what = what;
  info.device = static_cast<uint32_t>(t_current_device);
  info.context = context;
  info.graph = reinterpret_cast<uint64_t>(graph);
  info.original_graph = reinterpret_cast<uint64_t>(original_graph);
  info.node = reinterpret_cast<uint64_t>(node);
  info.original_node = reinterpret_cast<uint64_t>(original_node);
  info.node_type = node_type;
  info.dependency = reinterpret_cast<uint64_t>(dependency);
  info.graph_exec = reinterpret_cast<uint64_t>(exec);
  vgpu::profiling::notify_resource(info);
}

// What a dependency edge says besides "after": which part of the upstream node triggers it, which part
// of the downstream node waits, and what kind of edge it is (cudaGraphEdgeData). The default, all
// zeros, is the plain full-completion dependency every edge is unless it asks for more.
// cudaGraphEdgeData where the toolkit has it (CUDA 12.3 on), and the same eight bytes where it does not.
#if CUDART_VERSION >= 12030
using GraphEdgeABI = cudaGraphEdgeData;
#else
struct GraphEdgeABI {
  unsigned char from_port, to_port, type, reserved[5];
};
#endif
static_assert(sizeof(GraphEdgeABI) == 8, "an edge data is eight bytes");

struct EdgeData {
  uint8_t from_port = 0;   // cudaGraphKernelNodePort*: 0 full completion, 1 programmatic, 2 launch completion
  uint8_t to_port = 0;     // always 0: no node type defines another
  uint8_t type = 0;        // cudaGraphDependencyType*: 0 default, 1 programmatic
  bool is_default() const { return !from_port && !to_port && !type; }
  bool operator==(const EdgeData&) const = default;
};

struct GraphNodeRec {
  cudaGraphNodeType type = cudaGraphNodeTypeKernel;
  // A kernel node's launch attributes, by id, as cudaGraphKernelNodeSetAttribute gave them.
  std::map<int, std::array<unsigned char, sizeof(cudaLaunchAttributeValue)>> attrs;
  // The edges into this node that are not the default, by the node they come from; every other
  // dependency in `deps` is a default edge.
  std::map<const GraphNodeRec*, EdgeData> edge_from;
  RecordedLaunch work;                    // empty nodes carry none
  std::vector<GraphNodeRec*> deps;        // the nodes that must run first
  struct GraphRec* child = nullptr;       // a child-graph node's graph
  // Whether a launch runs this node. A disabled node keeps its place in the
  // dependency structure and does nothing, which is what CUDA documents: it is
  // an empty node in all but type, and its parameters are left alone. The flag
  // belongs to the instantiated graph, not to the graph it was built from.
  bool enabled = true;
  // A conditional node (CUDA 12.3): the handle whose value decides it, what
  // kind it is, and its body graphs, which its graph owns (GraphRec::children).
  // The handle's default, and whether each launch applies it, are copied here
  // when the node is made, so an instantiated graph carries its own.
  struct Conditional {
    uint64_t handle = 0;
    int kind = 0;   // cudaGraphCondTypeIf (0), cudaGraphCondTypeWhile (1), cudaGraphCondTypeSwitch (2)
    unsigned default_value = 0;
    bool assign_default = false;
    std::vector<struct GraphRec*> bodies;
    std::vector<cudaGraph_t> body_handles;   // what cudaConditionalNodeParams::phGraph_out points at
  } cond;
};

struct GraphRec {
  std::vector<std::unique_ptr<GraphNodeRec>> nodes;
  // Child graphs a node points at, cloned when the node was added so a later
  // change to the original graph cannot change this one -- which is what CUDA
  // documents.
  std::vector<std::unique_ptr<GraphRec>> children;
  // Set when something happened during capture that this implementation cannot
  // record. Kernel launches, copies, fills and host-computed library calls are
  // all captured; anything else would run immediately and be missing from every
  // replay, so the capture is no longer a faithful record of the work and must
  // not be used.
  bool invalidated = false;
  const char* invalidated_by = nullptr;
  // A conditional node's body: the graph that node is in. A handle made for an
  // enclosing graph can decide a conditional node in its body.
  GraphRec* parent = nullptr;
  // The number a profiler knows this graph by (vgpu::profiling::next_graph_id),
  // 0 for a graph it was never told of: a copy made to run, a body, a child.
  uint32_t prof_id = 0;
  // The id cudaGraphGetId (CUDA 13.2) gives a graph a profiler was never told of -- a child graph's copy, say --
  // taken from the same sequence the first time it is asked for.
  uint32_t lazy_id = 0;

  // The graph becomes one a profiler knows: numbered, and announced.
  void announce_created() {
    prof_id = vgpu::profiling::next_graph_id();
    vgpu::profiling::register_graph(reinterpret_cast<uint64_t>(this), prof_id);
    graph_event(vgpu::profiling::Resource::GraphCreated, this);
  }
  void number_node(const GraphNodeRec* n, size_t index) const {
    vgpu::profiling::register_graph_node(reinterpret_cast<uint64_t>(n), (uint64_t{prof_id} << 32) | index);
  }

  // Adds a node with the given predecessors. Returns its handle.
  GraphNodeRec* add(cudaGraphNodeType type, RecordedLaunch work,
                    const std::vector<GraphNodeRec*>& deps) {
    nodes.push_back(std::make_unique<GraphNodeRec>());
    GraphNodeRec* n = nodes.back().get();
    n->type = type;
    n->work = std::move(work);
    n->deps = deps;
    if (prof_id) {
      number_node(n, nodes.size() - 1);
      graph_event(vgpu::profiling::Resource::GraphNodeCreateStarting, this, nullptr, n, nullptr,
                  static_cast<int>(type));
      for (const GraphNodeRec* d : deps)
        graph_event(vgpu::profiling::Resource::GraphNodeDependencyCreated, this, nullptr, n, nullptr, 0, d);
      graph_event(vgpu::profiling::Resource::GraphNodeCreated, this, nullptr, n);
    }
    return n;
  }
  bool holds(const GraphNodeRec* n) const {
    for (const auto& up : nodes)
      if (up.get() == n) return true;
    return false;
  }
};

// Deep copy, with dependencies remapped onto the new nodes. `mapping` receives
// old -> new for every node, which is what cudaGraphNodeFindInClone answers
// from.
// `announce`: 0 for a copy a profiler is not told of; 1 for a clone the
// program asked for (cudaGraphClone: the nodes, then their dependencies, then
// the clone); 2 for the copy an instantiation makes (the nodes, then their
// dependencies). Events are as NVIDIA's driver orders them.
std::unique_ptr<GraphRec> clone_graph(const GraphRec& src,
                                      std::map<const GraphNodeRec*, GraphNodeRec*>* mapping,
                                      int announce = 0) {
  auto out = std::make_unique<GraphRec>();
  out->invalidated = src.invalidated;
  out->invalidated_by = src.invalidated_by;
  std::map<const GraphNodeRec*, GraphNodeRec*> local;
  for (const auto& up : src.nodes) {
    out->nodes.push_back(std::make_unique<GraphNodeRec>());
    GraphNodeRec* n = out->nodes.back().get();
    n->type = up->type;
    n->work = up->work;
    n->enabled = up->enabled;
    n->attrs = up->attrs;
    n->cond = up->cond;
    n->cond.bodies.clear();
    n->cond.body_handles.clear();
    local[up.get()] = n;
  }
  for (const auto& up : src.nodes) {
    GraphNodeRec* n = local[up.get()];
    for (const GraphNodeRec* d : up->deps) n->deps.push_back(local[d]);
    for (const auto& [from, edge] : up->edge_from) n->edge_from[local[from]] = edge;
    if (up->child) {
      out->children.push_back(clone_graph(*up->child, nullptr));
      n->child = out->children.back().get();
    }
    for (const GraphRec* body : up->cond.bodies) {
      out->children.push_back(clone_graph(*body, nullptr));
      GraphRec* b = out->children.back().get();
      b->parent = out.get();
      n->cond.bodies.push_back(b);
      n->cond.body_handles.push_back(static_cast<cudaGraph_t>(static_cast<void*>(b)));
    }
  }
  if (mapping) *mapping = local;
  if (announce) {
    using R = vgpu::profiling::Resource;
    out->announce_created();
    for (size_t i = 0; i < src.nodes.size(); ++i) {
      const GraphNodeRec* orig = src.nodes[i].get();
      GraphNodeRec* n = local[orig];
      out->number_node(n, i);
      graph_event(R::GraphNodeCreateStarting, out.get(), nullptr, n, nullptr, static_cast<int>(n->type));
      graph_event(R::GraphNodeCreated, out.get(), nullptr, n);
      graph_event(R::GraphNodeCloned, out.get(), &src, n, orig);
    }
    for (const auto& up : out->nodes)
      for (const GraphNodeRec* d : up->deps)
        graph_event(R::GraphNodeDependencyCreated, out.get(), nullptr, up.get(), nullptr, 0, d);
    if (announce == 1) graph_event(R::GraphCloned, out.get(), &src);
  }
  return out;
}

// Whether an edge may carry this data between nodes of these types. Measured on an RTX 3060 (compute
// capability 8.6), by cudaGraphAddDependencies, cudaGraphAddNode, cudaStreamUpdateCaptureDependencies
// and cudaStreamBeginCaptureToGraph alike: the destination port is 0; a non-zero source port needs
// a kernel upstream; with the default type only the launch-completion port (2) is allowed, and
// programmatic edges (type 1) are refused whatever the ports -- though a capture makes them, for a
// kernel launched with programmatic stream serialization. From compute capability 9.0, where
// programmatic dependent launch is, a programmatic edge between two kernels from the programmatic or
// launch-completion port is accepted: that is from the documentation, not checked on a card.
cudaError_t check_edge(const EdgeData& e, cudaGraphNodeType from, cudaGraphNodeType to, int cc_major) {
  if (e.to_port != 0 || e.from_port > 2 || e.type > 1) return cudaErrorInvalidValue;
  if (e.from_port == 0) return e.type == 0 ? cudaSuccess : cudaErrorInvalidValue;
  if (from != cudaGraphNodeTypeKernel) return cudaErrorInvalidValue;
  if (e.type == 0) return e.from_port == 2 ? cudaSuccess : cudaErrorInvalidValue;
  return cc_major >= 9 && to == cudaGraphNodeTypeKernel ? cudaSuccess : cudaErrorInvalidValue;
}
EdgeData edge_of(const GraphEdgeABI* data, size_t i) {
  EdgeData e;
  if (data) {
    e.from_port = data[i].from_port;
    e.to_port = data[i].to_port;
    e.type = data[i].type;
  }
  return e;
}
void put_edge(GraphEdgeABI* out, const EdgeData& e) {
  std::memset(out, 0, sizeof *out);
  out->from_port = e.from_port;
  out->to_port = e.to_port;
  out->type = e.type;
}
// The edge into `to` from `from`, the default when it carries nothing.
EdgeData edge_into(const GraphNodeRec& to, const GraphNodeRec* from) {
  const auto it = to.edge_from.find(from);
  return it == to.edge_from.end() ? EdgeData{} : it->second;
}
// The compute capability of the current device, which decides what edges are accepted.
int current_cc_major() {
  State& st_ = st();
  std::lock_guard<std::recursive_mutex> lock(st_.mu);
  try {
    ensure_init(st_);
    return current(st_).profile().cc_major;
  } catch (const std::exception&) {
    return 8;
  }
}

/* ---- memory a graph owns ------------------------------------------------------
 *
 * An allocation node allocates when the graph reaches it and a free node frees
 * it, so a graph that needs scratch space carries it instead of the program
 * holding it for the graph's whole life. CUDA documents one thing about the
 * address that shapes the whole implementation: it is fixed, across every
 * instantiation and every launch. So the address space is reserved when the node
 * is built and kept until the allocation is gone for good, and only the physical
 * memory behind it comes and goes -- which is exactly what the mapping API this
 * engine already has is for.
 *
 * That gives the accounting its meaning, and the two attribute pairs their
 * difference: `used` is what a graph is holding right now, between an allocation
 * node running and the free that ends it, and `reserved` is what the device has
 * actually handed over, which outlives a free because the memory is kept for the
 * next launch. cudaDeviceGraphMemTrim is what gives that back, and the address
 * survives it: the next launch maps new memory at the same place.
 */
struct GraphAlloc {
  uint64_t va = 0;              // the fixed address, reserved for its whole life
  uint64_t reserved_size = 0;   // rounded up to the mapping granularity
  size_t size = 0;              // what the program asked for
  int device = 0;
  void* owner = nullptr;        // handle of the graph whose node created it
  bool freed_in_owner = false;  // a free node in the owning graph ends it
  bool freed_elsewhere = false; // a free node in another graph ends it
  bool mapped = false;          // physical memory is behind the address
  bool in_use = false;          // allocated and not yet freed
  // The owning graph has been destroyed, so no launch can allocate here again
  // and the address itself can go -- which a trim does, or the free that ends
  // the allocation if the program is still holding it.
  bool owner_gone = false;
};

struct GraphMemStats {
  uint64_t used = 0, used_high = 0, reserved = 0, reserved_high = 0;
};

std::mutex g_graph_mem_mu;      // a leaf: nothing else is taken while it is held
std::map<uint64_t, GraphAlloc> g_graph_allocs;
std::map<int, GraphMemStats> g_graph_mem;
// Which graph an instantiated graph came from, and whether it was asked to free
// what a previous launch left allocated. Both are needed only by graphs that own
// memory: one graph that owns memory may have one instantiation at a time, and
// the auto-free flag is about its allocations.
std::map<void*, void*> g_exec_source;        // exec handle -> graph handle
std::set<void*> g_exec_auto_free;            // execs instantiated with the flag
std::unordered_map<void*, unsigned long long> g_exec_flags;   // the flags each exec was instantiated with

uint64_t round_up_to(uint64_t v, uint64_t to) { return (v + to - 1) / to * to; }

// Whether a graph holds an allocation or free node, which brings the
// restrictions CUDA documents with it: such a graph cannot be cloned, cannot be
// a child of another graph, and cannot have nodes or edges taken out of it.
// Every one of those would leave an allocation whose address nothing owns.
bool holds_graph_memory(const GraphRec& g) {
  for (const auto& up : g.nodes) {
    if (up->type == cudaGraphNodeTypeMemAlloc || up->type == cudaGraphNodeTypeMemFree) return true;
    if (up->child && holds_graph_memory(*up->child)) return true;
  }
  return false;
}

// Whether a graph holds a conditional node, which brings restrictions of its
// own, as CUDA documents them and an RTX 3060 enforces them: such a graph
// cannot be cloned or made a child of another (cudaErrorNotSupported), and it
// may have one instantiation at a time.
bool holds_conditional(const GraphRec& g) {
  for (const auto& up : g.nodes)
    if (!up->cond.bodies.empty() || (up->child && holds_conditional(*up->child))) return true;
  return false;
}

// Conditional handles (cudaGraphConditionalHandleCreate), by handle. Each is
// made for one graph and decides at most one conditional node, in that graph
// or a body nested in it; its value lives in g_graph_conditionals. Caller holds
// g_graph_mu.
struct CondHandle {
  const GraphRec* owner = nullptr;
  unsigned default_value = 0;
  bool assign_default = false;
  bool used = false;   // a conditional node decides by it
};
std::unordered_map<uint64_t, CondHandle> g_cond_handles;
// Handles are numbers to a kernel. An RTX 3060 numbers them from 1 in each
// graph and tells graphs apart by the launch; here they are unique in the
// process, so the number alone says whose it is. Zero is never one.
[[maybe_unused]] uint64_t g_next_cond_handle = 1;   // used from CUDA 12.3 (cudaGraphConditionalHandleCreate)

// `g` and every graph inside it: child graphs and conditional bodies.
void graph_tree(const GraphRec& g, std::set<const GraphRec*>* out) {
  out->insert(&g);
  for (const auto& c : g.children) graph_tree(*c, out);
}

// The nodes in an order that runs every node after everything it depends on.
// Empty when the dependencies contain a cycle, which is how adding one is
// refused.
//
// Of the nodes ready to run, the one added first runs first. Any order is a
// correct execution, but an RTX 3060 runs nodes nothing orders in the order
// they were added, and a program can come to depend on that without knowing:
// CUDA Samples' graphConditionalNodes, built against CUDA 13, passes its
// kernel as the conditional node's dependency with a count of 0 (the edge-data
// argument moved it), and on the card the kernel still sets the condition
// before the conditional node reads it. Taking the latest-added first ran the
// conditional node first, on the previous launch's value.
std::vector<GraphNodeRec*> topological_order(const GraphRec& g) {
  std::map<const GraphNodeRec*, size_t> remaining, index;
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    remaining[g.nodes[i].get()] = g.nodes[i]->deps.size();
    index[g.nodes[i].get()] = i;
  }
  std::vector<GraphNodeRec*> out;
  std::set<size_t> ready;   // by the order the nodes were added
  for (size_t i = 0; i < g.nodes.size(); ++i)
    if (g.nodes[i]->deps.empty()) ready.insert(i);
  while (!ready.empty()) {
    GraphNodeRec* n = g.nodes[*ready.begin()].get();
    ready.erase(ready.begin());
    out.push_back(n);
    for (const auto& up : g.nodes) {
      if (std::find(up->deps.begin(), up->deps.end(), n) == up->deps.end()) continue;
      if (--remaining[up.get()] == 0) ready.insert(index[up.get()]);
    }
  }
  if (out.size() != g.nodes.size()) return {};   // a cycle
  return out;
}

std::mutex g_graph_mu;
std::unordered_map<void*, std::unique_ptr<GraphRec>> g_graphs;      // graph handles
// A child graph a caller asked to look at: the node owns it, so this holds a
// handle for it without owning it. Destroying one through cudaGraphDestroy is
// refused, as CUDA refuses it -- the node's graph is the node's.
std::unordered_map<void*, GraphRec*> g_borrowed_graphs;

// What refers to a graph that is going away, and to everything inside it: the
// handles lent for its child graphs and bodies, and the conditional handles
// made for any of them. Caller holds g_graph_mu.
void forget_graph_tree(const GraphRec& g) {
  std::set<const GraphRec*> tree;
  graph_tree(g, &tree);
  std::erase_if(g_borrowed_graphs, [&](const auto& kv) { return &g != kv.second && tree.count(kv.second); });
  std::erase_if(g_cond_handles, [&](const auto& kv) { return tree.count(kv.second.owner) != 0; });
}
// Instantiated graphs. (round 38 part S, patch 0229: with a number that grows at every use that could change one, vgpu/host_gpu_r38_smallbig.hpp; peek does not count.)
vgpu::hostgpu::r38sb::ExecTable<std::unordered_map<void*, std::unique_ptr<GraphRec>>> g_graph_execs;
// Executable graphs instantiated for device launch, and the copy of each that
// was last uploaded (cudaGraphUpload, cudaGraphInstantiateFlagUpload, or a
// host launch): that copy is what a kernel's cudaGraphLaunch runs. On an RTX
// 3060 a device launch after cudaGraphExecUpdate ran the graph as it was until
// it was uploaded again, as the programming guide says it must be.
std::unordered_map<void*, std::unique_ptr<GraphRec>> g_device_graphs;   // null: not yet uploaded
// Capture sequences, and the streams taking part in them. A sequence owns the
// graph it builds until cudaStreamEndCapture hands it over. Every stream taking
// part -- the one that began it, and any that joined by waiting on an event
// recorded in it -- has its own position in it: the nodes its next operation
// depends on. That is what lets two streams build two branches of one graph and
// join them again, which is how a multi-stream program is captured.
struct Capture {
  // The graph being built: one the capture made and owns (`owned`), or, for
  // cudaStreamBeginCaptureToGraph, a program's own graph.
  GraphRec* graph = nullptr;
  std::unique_ptr<GraphRec> owned;
  unsigned long long id = 0;
  void* origin = nullptr;   // the stream that began it; only it can end it
  // The thread that began it and the mode it asked for: both decide which calls are unsafe while
  // it lasts (capture_unsafe_gate).
  std::thread::id thread;
  int mode = 0;             // cudaStreamCaptureMode, as given (not validated: see below)
};
struct StreamCapture {
  Capture* cap = nullptr;
  // Normally the one operation this stream captured last. A library splicing
  // its own nodes in sets it with cudaStreamUpdateCaptureDependencies, and a
  // wait on an event adds what that event captured.
  std::vector<GraphNodeRec*> deps;
  std::vector<cudaGraphNode_t> deps_out;   // what cudaStreamGetCaptureInfo hands out
  // The edges, other than the default, from `deps` into the next node this stream captures
  // (cudaStreamUpdateCaptureDependencies with edge data).
  std::map<const GraphNodeRec*, EdgeData> next_edges;
  std::vector<GraphEdgeABI> edges_out;   // what cudaStreamGetCaptureInfo hands out
};
std::unordered_map<void*, std::unique_ptr<Capture>> g_captures;   // by the stream that began each
// Whether g_captures has anything in it, kept beside it (set under g_graph_mu after each change) so that the
// gate every allocation, copy and launch passes through (capture_unsafe_gate) asks without the lock when no
// capture is going on, which is nearly always.
std::atomic<bool> g_captures_active{false};
void note_captures_changed() { g_captures_active.store(!g_captures.empty(), std::memory_order_release); }
std::unordered_map<void*, StreamCapture> g_stream_capture;        // every stream taking part

// The capture state of `stream`, or nullptr. Caller holds g_graph_mu.
StreamCapture* stream_capture(cudaStream_t stream) {
  const auto it = g_stream_capture.find(reinterpret_cast<void*>(stream));
  return it == g_stream_capture.end() ? nullptr : &it->second;
}

// The graph `stream` is capturing into, or nullptr when it is not capturing.
GraphRec* capture_target(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const StreamCapture* sc = stream_capture(stream);
  return sc ? sc->cap->graph : nullptr;
}

// Adds a captured operation: it depends on the stream's position, and becomes
// it. Caller holds g_graph_mu.
GraphNodeRec* capture_add(StreamCapture& sc, cudaGraphNodeType type, RecordedLaunch work) {
  GraphNodeRec* n = sc.cap->graph->add(type, std::move(work), sc.deps);
  // The edges the stream was told to use, and, for a kernel launched with programmatic stream
  // serialization, a programmatic edge from each kernel before it (measured on an RTX 3060, which
  // records those edges though it will not take them from cudaGraphAddDependencies).
  for (const GraphNodeRec* d : sc.deps) {
    EdgeData e;
    if (const auto it = sc.next_edges.find(d); it != sc.next_edges.end()) e = it->second;
    else if (t_launch_programmatic && type == cudaGraphNodeTypeKernel && d->type == cudaGraphNodeTypeKernel)
      e = EdgeData{1, 0, 1};   // cudaGraphKernelNodePortProgrammatic, cudaGraphDependencyTypeProgrammatic
    if (!e.is_default()) n->edge_from[d] = e;
  }
  sc.next_edges.clear();
  sc.deps.assign(1, n);
  return n;
}

// Records `work` on `stream` if it is capturing; says whether it was.
bool capture_record(cudaStream_t stream, cudaGraphNodeType type, RecordedLaunch work) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return false;
  capture_add(*sc, type, std::move(work));
  return true;
}

// Every stream taking part in `cap` leaves it. Caller holds g_graph_mu.
void leave_capture(const Capture* cap) {
  std::erase_if(g_stream_capture, [cap](const auto& kv) { return kv.second.cap == cap; });
}

// Every capture sequence gets its own id, as CUDA documents -- a library uses
// it to tell one capture from the next on the same stream. Zero is never one.
std::atomic<unsigned long long> g_next_capture_id{1};

}  // namespace

namespace {
// Defined with the graph-building calls; the capture hooks below use them too,
// so a captured copy and a built one are the same node.
cudaError_t fill_memcpy_work(RecordedLaunch* w, const cudaMemcpy3DParms* p);
cudaError_t fill_memset_work(RecordedLaunch* w, const cudaMemsetParams* p);
cudaMemcpy3DParms linear_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
GraphRec* graph_from(cudaGraph_t h);
bool owned_by_node(const GraphRec* g);
// Destroys a program's graph and what refers to it, as cudaGraphDestroy does.
// Caller holds g_graph_mu.
void destroy_graph(void* graph);
}  // namespace

// Records a copy or a fill during capture. Returns true when it was recorded,
// in which case the caller must not perform it now -- it belongs to the graph.
// A copy of any shape: one node, as CUDA makes it. `*rc` is what the caller
// should return when the copy was recorded -- a shape a node cannot carry fails
// the call rather than being run now and missing from every replay.
bool vgpu_record_copy_if_capturing(const cudaMemcpy3DParms& p, cudaStream_t stream,
                                   cudaError_t* rc) {
  if (!capture_active(stream)) return false;
  if (capture_invalidated(stream)) {
    *rc = cudaErrorStreamCaptureInvalidated;
    return true;
  }
  RecordedLaunch r;
  *rc = fill_memcpy_work(&r, &p);
  if (*rc == cudaSuccess) capture_record(stream, cudaGraphNodeTypeMemcpy, std::move(r));
  return true;
}

bool vgpu_record_fill_if_capturing(const cudaMemsetParams& p, cudaStream_t stream,
                                   cudaError_t* rc) {
  if (!capture_active(stream)) return false;
  if (capture_invalidated(stream)) {
    *rc = cudaErrorStreamCaptureInvalidated;
    return true;
  }
  RecordedLaunch r;
  *rc = fill_memset_work(&r, &p);
  if (*rc == cudaSuccess) capture_record(stream, cudaGraphNodeTypeMemset, std::move(r));
  return true;
}

bool capture_active(cudaStream_t stream) { return capture_target(stream) != nullptr; }
static bool r36td_capturing() { return g_captures_active.load(std::memory_order_acquire); }   // (round 36 part M5, patch 0177)

bool capture_invalidated(cudaStream_t stream) {
  if (!g_captures_active.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const StreamCapture* sc = stream_capture(stream);
  return sc && sc->cap->graph->invalidated;
}

bool vgpu_record_memcpy_if_capturing(void* dst, const void* src, size_t bytes,
                                     cudaMemcpyKind kind, cudaStream_t stream) {
  if (bytes == 0) return capture_target(stream) != nullptr;   // nothing to record or do
  cudaError_t rc = cudaSuccess;
  return vgpu_record_copy_if_capturing(linear_copy(dst, src, bytes, kind), stream, &rc);
}

bool vgpu_record_memset_if_capturing(void* dst, int value, size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return capture_target(stream) != nullptr;
  cudaMemsetParams p{};
  p.dst = dst;
  p.value = static_cast<unsigned>(value);
  p.elementSize = 1;
  p.width = bytes;
  p.height = 1;
  cudaError_t rc = cudaSuccess;
  return vgpu_record_fill_if_capturing(p, stream, &rc);
}

// For the library shims (cuFile, nvCOMP, NVSHMEM): the device allocation that
// holds `p`, on whichever simulated device owns it. False for host memory, a
// device-heap block and an address no allocation covers -- a shim that is
// handed one of those refuses it itself rather than letting a copy fail.
bool vgpu_device_allocation(const void* p, void** base, size_t* size) {
  bool found = false;
  guard_query("vgpu_device_allocation", [&](State& s) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    if (!vgpu::is_device_va(addr)) return cudaSuccess;
    vgpu::MemoryManager& mm = owner_memory(s, p);
    if (mm.heap_contains(addr)) return cudaSuccess;
    uint64_t b = 0, sz = 0;
    if (!mm.find_allocation(addr, &b, &sz)) return cudaSuccess;
    if (base) *base = reinterpret_cast<void*>(b);
    if (size) *size = static_cast<size_t>(sz);
    found = true;
    return cudaSuccess;
  });
  return found;
}

// For the library shims: removes the file behind memory this process shared
// with cudaIpcGetMemHandle, once every importer has opened it.
bool vgpu_ipc_unlink(const void* p) {
  bool done = false;
  guard_query("vgpu_ipc_unlink", [&](State& s) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    for (int d = 0; d < s.rt->device_count() && !done; ++d) done = s.rt->device(d).memory().unlink_shared(addr);
    return cudaSuccess;
  });
  return done;
}

// Records a host-computed library call during capture. Returns true when it was
// recorded, in which case the caller must not do the work now.
bool vgpu_record_host_op_if_capturing(cudaStream_t stream, std::function<void()> op) {
  if (!capture_active(stream)) return false;
  RecordedLaunch r;
  r.kind = RecordedLaunch::Kind::Host;
  r.host_op = std::move(op);
  return capture_record(stream, cudaGraphNodeTypeHost, std::move(r));
}

// For libcuda, which looks it up by name: a kernel launched through the driver
// API (cuLaunchKernel, as Triton and CUTLASS's Python launchers do) on a
// capturing stream is a kernel node of the graph, and `op` -- the launch,
// repeated -- is what a launch of the graph runs for it. Returns false when the
// stream is not capturing, and the caller launches now. The node reports its
// shape; the kernel itself is not one this runtime registered, so its
// parameters cannot be read back or changed through cudaGraphKernelNodeGetParams
// or SetParams.
// Whether the stream is capturing, which is exactly when vgpu_record_driver_launch_v1 will take a launch: asked
// first, so a launch that is not being captured does not build the closure it would be given.
extern "C" __attribute__((visibility("default"))) bool vgpu_stream_capture_active_v1(void* stream) {
  return capture_active(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" __attribute__((visibility("default"))) bool vgpu_record_driver_launch_v1(
    void* stream, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, size_t shared,
    const std::function<void()>* op) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (!op || !capture_active(s)) return false;
  RecordedLaunch r;
  r.grid = dim3(gx, gy, gz);
  r.block = dim3(bx, by, bz);
  r.shared = shared;
  r.host_op = *op;
  return capture_record(s, cudaGraphNodeTypeKernel, std::move(r));
}

// More of what libcuda hands to the runtime by name (the driver API has no capture of its own).
//
// vgpu_record_driver_node_v1: a stream-ordered copy, fill, host function or the like of the driver API
// on a capturing stream is a node of `node_type` (cudaGraphNodeType) whose launch is `op`. Returns false
// when the stream is not capturing, and the caller does the work now.
extern "C" __attribute__((visibility("default"))) bool vgpu_record_driver_node_v1(void* stream, int node_type,
                                                                                 const std::function<void()>* op) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (!op || !capture_active(s)) return false;
  RecordedLaunch r;
  r.kind = RecordedLaunch::Kind::Host;
  r.host_op = *op;
  return capture_record(s, static_cast<cudaGraphNodeType>(node_type), std::move(r));
}

// vgpu_capture_refuse_v1: the driver call `what` is not allowed on a capturing stream. Invalidates the
// capture and returns 1 if `stream` is capturing, else 0 and nothing happens.
extern "C" __attribute__((visibility("default"))) int vgpu_capture_refuse_v1(void* stream, const char* what) {
  return capture_refuse(reinterpret_cast<cudaStream_t>(stream), what ? what : "a driver call") ? 1 : 0;
}

// vgpu_capture_refuse_any_v1: the same for a call that synchronizes the whole context. Returns 1 if any
// capture was going on.
extern "C" __attribute__((visibility("default"))) int vgpu_capture_refuse_any_v1(const char* api) {
  return capture_refuse_any(api ? api : "a driver call") != cudaSuccess ? 1 : 0;
}

// vgpu_capture_unsafe_gate_v1: the "potentially unsafe" calls (see capture_unsafe_gate) for the driver's
// own spellings of them. 0 allowed; 1 refused, the capture invalidated.
extern "C" __attribute__((visibility("default"))) int vgpu_capture_unsafe_gate_v1(const char* api) {
  return capture_unsafe_gate(api ? api : "a driver call") != cudaSuccess ? 1 : 0;
}

// vgpu_host_address_v1: the host address behind a device pointer into memory that is also host memory -- shared
// with another process (cudaIpcGetMemHandle / cudaIpcOpenMemHandle), managed, or pinned and registered.
// nullptr for ordinary device memory. cuDNN's multi-GPU normalization asks, to tell which file-backed memory
// its peer statistics tensors are, and so which processes make up the group.
extern "C" __attribute__((visibility("default"))) void* vgpu_host_address_v1(const void* p, size_t len) {
  void* out = nullptr;
  guard("vgpu_host_address", [&](State& s) -> cudaError_t {
    const auto addr = reinterpret_cast<uint64_t>(p);
    for (int d = 0; d < s.rt->device_count() && !out; ++d)
      out = s.rt->device(d).memory().host_address(addr, len ? len : 1);
    return cudaSuccess;
  });
  return out;
}

void vgpu_drop_capture(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return;
  Capture* cap = sc->cap;
  if (cap->origin != reinterpret_cast<void*>(stream)) {   // a stream that joined just leaves
    g_stream_capture.erase(reinterpret_cast<void*>(stream));
    return;
  }
  if (cap->owned) g_borrowed_graphs.erase(cap->graph);   // the stream that began it takes it along
  leave_capture(cap);
  g_captures.erase(reinterpret_cast<void*>(stream));
  note_captures_changed();
}

// Marks any in-flight capture as unusable. Called by the operations that this
// implementation cannot record, so a capture that would silently omit work
// fails at cudaStreamEndCapture instead of replaying an incomplete graph.
void vgpu_invalidate_capture(const char* what) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  for (auto& entry : g_captures)
    if (entry.second && !entry.second->graph->invalidated) {
      entry.second->graph->invalidated = true;
      entry.second->graph->invalidated_by = what;
    }
}

// Records a launch during capture. Returns true if it was recorded (and must
// therefore NOT execute now).
bool vgpu_record_launch_if_capturing(const void* func, dim3 grid, dim3 block, void** args,
                                     size_t sharedMem, cudaStream_t stream,
                                     const std::vector<uint32_t>& param_sizes, bool cooperative,
                                     std::array<uint32_t, 3> cluster) {
  if (!capture_active(stream)) return false;
  RecordedLaunch rl;
  rl.func = func;
  rl.grid = grid;
  rl.block = block;
  rl.shared = sharedMem;
  rl.cooperative = cooperative;
  rl.cluster = cluster;
  rl.arg_bytes.resize(param_sizes.size());
  for (size_t i = 0; i < param_sizes.size(); ++i) {
    rl.arg_bytes[i].resize(param_sizes[i]);
    std::memcpy(rl.arg_bytes[i].data(), args[i], param_sizes[i]);
  }
  return capture_record(stream, cudaGraphNodeTypeKernel, std::move(rl));
}

static cudaError_t cudaStreamBeginCapture_body(cudaStream_t stream, cudaStreamCaptureMode mode) {
  // Measured on an RTX 3060: a mode that is none of the three is cudaErrorInvalidValue.
  const int mode_value = enum_value(mode);
  if (mode_value < cudaStreamCaptureModeGlobal || mode_value > cudaStreamCaptureModeRelaxed)
    return cudaErrorInvalidValue;
  // Kernel launches, copies and fills are all recorded, so a captured region
  // replays the work it actually contained. Anything still unrecordable marks
  // the capture invalid and cudaStreamEndCapture reports it, rather than
  // handing back a graph that silently omits work.
  // Not on the legacy stream, as documented: it synchronizes with every other
  // stream, so everything would become part of the capture.
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  if (stream == nullptr || stream == cudaStreamLegacy) return cudaErrorStreamCaptureUnsupported;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  if (stream_capture(stream)) return cudaErrorIllegalState;   // already capturing
  auto cap = std::make_unique<Capture>();
  cap->owned = std::make_unique<GraphRec>();
  cap->graph = cap->owned.get();
  cap->graph->announce_created();
  cap->id = g_next_capture_id.fetch_add(1);
  cap->origin = reinterpret_cast<void*>(stream);
  cap->thread = std::this_thread::get_id();
  cap->mode = mode_value;
  // The graph being captured into is a handle a program can use before the
  // capture ends: cudaStreamGetCaptureInfo hands it out, and a library adds its
  // own nodes to it. The capture owns it, so it is lent rather than given --
  // cudaGraphDestroy refuses it -- and it keeps its address when the capture
  // ends, so the handle is the same graph cudaStreamEndCapture returns.
  g_borrowed_graphs[cap->graph] = cap->graph;
  g_stream_capture[reinterpret_cast<void*>(stream)] = StreamCapture{cap.get(), {}, {}, {}, {}};
  g_captures[reinterpret_cast<void*>(stream)] = std::move(cap);
  note_captures_changed();
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamBeginCapture", cudaStreamBeginCapture_body, stream, mode);
}

static cudaError_t cudaStreamEndCapture_body(cudaStream_t stream, cudaGraph_t* pGraph) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return cudaErrorIllegalState;   // not capturing
  // Only the stream that began a capture ends it; one that joined it cannot.
  // Measured on an RTX 3060: the attempt also invalidates the capture, so its origin's cudaStreamEndCapture then
  // answers cudaErrorStreamCaptureInvalidated.
  if (sc->cap->origin != reinterpret_cast<void*>(stream)) {
    if (!sc->cap->graph->invalidated) {
      sc->cap->graph->invalidated = true;
      sc->cap->graph->invalidated_by = "cudaStreamEndCapture on a stream that joined the capture";
    }
    return cudaErrorStreamCaptureUnmatched;
  }
  Capture* cap = sc->cap;
  // A capture begun in Global or ThreadLocal mode can only be ended by the thread that began it.
  // Measured on an RTX 3060: the call answers cudaErrorStreamCaptureWrongThread, the capture is
  // over and the stream can capture again, and no graph comes back.
  if (cap->mode != cudaStreamCaptureModeRelaxed && cap->thread != std::this_thread::get_id()) {
    std::unique_ptr<GraphRec> dropped = std::move(cap->owned);
    GraphRec* const wrong = cap->graph;
    leave_capture(cap);
    g_captures.erase(reinterpret_cast<void*>(stream));
    note_captures_changed();
    if (dropped) g_borrowed_graphs.erase(wrong);
    if (pGraph) *pGraph = nullptr;
    return cudaErrorStreamCaptureWrongThread;
  }
  // Every stream that joined must have been joined back: whatever it did last
  // has to come before where the stream that began the capture is now. A fork
  // left dangling is work that would run after the graph was declared done.
  std::set<const GraphNodeRec*> before_end;
  {
    std::vector<const GraphNodeRec*> todo(sc->deps.begin(), sc->deps.end());
    while (!todo.empty()) {
      const GraphNodeRec* n = todo.back();
      todo.pop_back();
      if (!before_end.insert(n).second) continue;
      for (const GraphNodeRec* d : n->deps) todo.push_back(d);
    }
  }
  bool unjoined = false;
  for (const auto& [other, osc] : g_stream_capture) {
    if (osc.cap != cap || other == reinterpret_cast<void*>(stream)) continue;
    for (const GraphNodeRec* n : osc.deps)
      if (!before_end.count(n)) unjoined = true;
  }
  GraphRec* const graph = cap->graph;
  std::unique_ptr<GraphRec> owned = std::move(cap->owned);
  leave_capture(cap);
  g_captures.erase(reinterpret_cast<void*>(stream));
  note_captures_changed();
  if (owned) g_borrowed_graphs.erase(graph);   // no longer lent: returned, or dropped below
  const bool invalidated = graph->invalidated;
  const char* const invalidated_by = graph->invalidated_by;
  if ((unjoined || invalidated) && !owned) {
    // Captured into a program's own graph (cudaStreamBeginCaptureToGraph): a
    // capture that fails takes the graph with it. On an RTX 3060 the handle
    // is invalid afterwards (cudaGraphGetNodes says cudaErrorInvalidValue),
    // whether the graph was the program's or a conditional node's body. A
    // body here is emptied and no longer lent out -- the card goes on to
    // crash instantiating its parent, which nothing should rely on.
    if (g_graphs.count(graph)) {
      destroy_graph(graph);
    } else {
      forget_graph_tree(*graph);
      g_borrowed_graphs.erase(graph);
      graph->nodes.clear();
      graph->invalidated = false;
      graph->invalidated_by = nullptr;
    }
  }
  if (unjoined) {
    if (pGraph) *pGraph = nullptr;
    return cudaErrorStreamCaptureUnjoined;
  }
  if (invalidated) {
    // CUDA reports a capture that saw an unsupported operation this way, and
    // callers fall back to running the work directly. Handing back a graph that
    // silently omits the copies would give wrong answers on every replay.
    if (!quiet())
      std::fprintf(stderr,
                   "[vgpu] stream capture invalidated: %s cannot be part of a capture, or the "
                   "capture's mode does not allow it while it lasts.\n"
                   "       Run the work directly, or begin the capture in relaxed mode.\n",
                   invalidated_by ? invalidated_by : "an operation");
    if (pGraph) *pGraph = nullptr;
    return cudaErrorStreamCaptureInvalidated;
  }
  if (owned) g_graphs[graph] = std::move(owned);
  if (pGraph) *pGraph = static_cast<cudaGraph_t>(static_cast<void*>(graph));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamEndCapture", cudaStreamEndCapture_body, stream, pGraph);
}

#if CUDART_VERSION >= 12030
// Capture into a graph that already exists, after the nodes named: what CUDA
// Samples' graphConditionalNodes uses to fill a conditional node's body. The
// graph stays the program's -- the capture adds to it, and cudaStreamEndCapture
// hands back the same handle. Measured on an RTX 3060: the first node captured
// depends on the nodes named; cudaStreamGetCaptureInfo reports this graph;
// cudaGraphDestroy refuses it while the capture lasts (cudaErrorIllegalState);
// and a capture that fails destroys it.
static cudaError_t cudaStreamBeginCaptureToGraph_traced(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, cudaStreamCaptureMode mode) {
  const int mode_value = enum_value(mode);
  if (mode_value < cudaStreamCaptureModeGlobal || mode_value > cudaStreamCaptureModeRelaxed)
    return cudaErrorInvalidValue;
  if (stream == nullptr || stream == cudaStreamLegacy) return cudaErrorStreamCaptureUnsupported;
  if (numDependencies && !dependencies) return cudaErrorInvalidValue;
  const int cc = current_cc_major();
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> deps;
  std::map<const GraphNodeRec*, EdgeData> edges;
  for (size_t i = 0; i < numDependencies; ++i) {
    auto* n = reinterpret_cast<GraphNodeRec*>(dependencies[i]);
    if (!n || !g->holds(n)) return cudaErrorInvalidValue;
    // The edges into the first captured node: checked as cudaGraphAddDependencies checks them.
    const EdgeData e = edge_of(dependencyData, i);
    if (const cudaError_t rc = check_edge(e, n->type, cudaGraphNodeTypeKernel, cc); rc != cudaSuccess) return rc;
    if (!e.is_default()) edges[n] = e;
    deps.push_back(n);
  }
  if (stream_capture(stream)) return cudaErrorIllegalState;   // already capturing
  for (const auto& [origin, other] : g_captures)
    if (other->graph == g) return cudaErrorIllegalState;     // another capture is filling it
  auto cap = std::make_unique<Capture>();
  cap->graph = g;
  cap->id = g_next_capture_id.fetch_add(1);
  cap->origin = reinterpret_cast<void*>(stream);
  cap->thread = std::this_thread::get_id();
  cap->mode = mode_value;
  g_stream_capture[reinterpret_cast<void*>(stream)] = StreamCapture{cap.get(), std::move(deps), {}, std::move(edges), {}};
  g_captures[reinterpret_cast<void*>(stream)] = std::move(cap);
  note_captures_changed();
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, cudaStreamCaptureMode mode) {
  return traced_call("cudaStreamBeginCaptureToGraph", cudaStreamBeginCaptureToGraph_traced, stream, graph, dependencies, dependencyData, numDependencies, mode);
}
#endif

namespace {
// What a conditional node's body may hold, as CUDA documents it and an RTX
// 3060 enforces it at instantiation: kernels, empty nodes, child graphs, fills,
// copies and further conditional nodes, all the way down. A host node or an
// event node in a body is refused (cudaErrorInvalidValue), and so is an
// allocation node -- each is accepted when added, and refused only then.
bool conditional_bodies_ok(const GraphRec& g, bool in_body) {
  for (const auto& up : g.nodes) {
    const bool conditional = !up->cond.bodies.empty();
    if (in_body && !conditional) {
      switch (up->type) {
        case cudaGraphNodeTypeKernel:
        case cudaGraphNodeTypeEmpty:
        case cudaGraphNodeTypeGraph:
        case cudaGraphNodeTypeMemset:
        case cudaGraphNodeTypeMemcpy:
          break;
        default:
          return false;
      }
    }
    if (up->child && !conditional_bodies_ok(*up->child, in_body)) return false;
    for (const GraphRec* body : up->cond.bodies)
      if (!conditional_bodies_ok(*body, true)) return false;
  }
  return true;
}

// Instantiation's checks on conditional handles and nodes. Caller holds
// g_graph_mu. A handle made for this graph, or for a body in it, that decides
// no conditional node fails the instantiation (cudaErrorInvalidValue, and
// cudaGraphInstantiateConditionalHandleUnused from
// cudaGraphInstantiateWithParams), as on an RTX 3060.
cudaError_t check_conditionals(const GraphRec& g, cudaGraphInstantiateResult* result) {
  std::set<const GraphRec*> tree;
  graph_tree(g, &tree);
  for (const auto& [h, ch] : g_cond_handles)
    if (tree.count(ch.owner) && !ch.used) {
      *result = static_cast<cudaGraphInstantiateResult>(5);   // cudaGraphInstantiateConditionalHandleUnused (12.3)
      return cudaErrorInvalidValue;
    }
  if (!conditional_bodies_ok(g, false)) return cudaErrorInvalidValue;
  return cudaSuccess;
}

// Whether a kernel launches kernels (dynamic parallelism), which a graph for
// device launch may not hold: its code, or a device function it calls, calls
// the device runtime's launch.
bool kernel_launches_kernels(const void* func) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  if (!s.rt) return false;
  auto it = find_kernel(s, func);
  if (it == s.kernels.end() || !it->second.mod || !registered_ptx(s, *it->second.mod)) return false;
  const uint64_t mid = module_on_current(s, *it->second.mod, &it->second.entry_name);
  const vgpu::ptx::EntryFn* fn = current(s).get_function(mid, it->second.entry_name);
  if (!fn) return false;
  const auto launches = [](const std::string& callee) {
    const vgpu::exec::devrt::Fn f = vgpu::exec::devrt::lookup(callee);
    return f == vgpu::exec::devrt::Fn::LaunchDeviceV2 || f == vgpu::exec::devrt::Fn::GetParameterBufferV2 ||
           f == vgpu::exec::devrt::Fn::LaunchDevice || f == vgpu::exec::devrt::Fn::GetParameterBuffer;
  };
  if (fn->sass)
    for (const std::string& f : vgpu::sass::reachable(*fn->sass, fn->name))
      if (launches(f)) return true;
  std::set<const vgpu::ptx::EntryFn*> seen;
  std::vector<const vgpu::ptx::EntryFn*> todo{fn};
  while (!todo.empty()) {
    const vgpu::ptx::EntryFn* f = todo.back();
    todo.pop_back();
    if (!seen.insert(f).second) continue;
    for (const auto& ins : f->body)
      if (const auto* c = std::get_if<vgpu::ptx::OpCall>(&ins.op)) {
        if (launches(c->callee)) return true;
        if (c->target) todo.push_back(c->target);
      }
  }
  return false;
}

// What a graph for device launch may hold, as the programming guide lists it
// and an RTX 3060 enforces when it is instantiated (cudaErrorInvalidValue for
// each of these): kernel, copy and fill nodes and child graphs of the same,
// at least one node -- an empty graph, and an empty node anywhere, even in a
// child graph, are refused -- no kernel that launches kernels, and copies and
// fills only of device memory and pinned host memory: pageable and managed
// memory are refused, and so are CUDA arrays.
cudaError_t check_device_graph(cudaGraph_t graph) {
  std::vector<const void*> funcs, ptrs;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    const auto it = g_graphs.find(static_cast<void*>(graph));
    if (it == g_graphs.end()) return cudaSuccess;   // instantiate says what is wrong
    if (it->second->nodes.empty()) return cudaErrorInvalidValue;
    std::vector<const GraphRec*> todo{it->second.get()};
    while (!todo.empty()) {
      const GraphRec* g = todo.back();
      todo.pop_back();
      for (const auto& n : g->nodes) {
        const RecordedLaunch& rl = n->work;
        switch (n->type) {
          case cudaGraphNodeTypeKernel:
            funcs.push_back(rl.func);
            break;
          case cudaGraphNodeTypeMemcpy:
            if (rl.copy_params.srcArray || rl.copy_params.dstArray) return cudaErrorInvalidValue;
            ptrs.push_back(rl.src);
            ptrs.push_back(rl.dst);
            break;
          case cudaGraphNodeTypeMemset:
            ptrs.push_back(rl.dst);
            break;
          case cudaGraphNodeTypeGraph:
            if (n->child) todo.push_back(n->child);
            break;
          default:
            return cudaErrorInvalidValue;
        }
      }
    }
  }
  for (const void* f : funcs)
    if (kernel_launches_kernels(f)) return cudaErrorInvalidValue;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  for (const void* p : ptrs) {
    if (!p) return cudaErrorInvalidValue;
    if (is_device_ptr(p)) continue;
    if (s.initialized && (find_range(pinned(s), p) != pinned(s).end() ||
                          find_range(registered(s), p) != registered(s).end()))
      continue;
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

// ---- user objects (CUDA 12): reference-counted host objects whose destructor
// runs when the last reference goes. A graph can hold references, and an
// executable graph instantiated from it holds its own, so the object outlives
// a graph that was destroyed while a launch of it is still possible. PyTorch
// 2.14 uses them to keep a captured graph's host-side state alive.
struct UserObjectRec {
  cudaHostFn_t destroy;
  void* ptr;
  unsigned refs;
};
std::mutex g_uo_mu;
std::map<cudaUserObject_t, UserObjectRec> g_user_objects;
// What each graph and each executable graph holds: object -> references.
std::map<void*, std::map<cudaUserObject_t, unsigned>> g_graph_refs;
std::map<void*, std::map<cudaUserObject_t, unsigned>> g_exec_refs;

// Drops `count` references; runs the destructor, outside the lock, when none are left.
cudaError_t user_object_release(cudaUserObject_t obj, unsigned count) {
  cudaHostFn_t fn = nullptr;
  void* ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_uo_mu);
    auto it = g_user_objects.find(obj);
    if (it == g_user_objects.end() || count == 0 || count > it->second.refs) return cudaErrorInvalidValue;
    it->second.refs -= count;
    if (it->second.refs == 0) {
      fn = it->second.destroy;
      ptr = it->second.ptr;
      g_user_objects.erase(it);
    }
  }
  if (fn) {
    fn(ptr);
    delete reinterpret_cast<char*>(obj);   // the handle cudaUserObjectCreate made; nothing refers to it now
  }
  return cudaSuccess;
}
void user_objects_release_all(std::map<cudaUserObject_t, unsigned> held) {
  for (const auto& [obj, count] : held) user_object_release(obj, count);
}
// An executable graph takes its own references to what its graph holds.
// Caller holds g_graph_mu (g_uo_mu is always taken inside it, never the reverse).
void exec_retain_graph_objects(void* exec, void* graph) {
  const auto held = g_graph_refs.find(graph);
  if (held == g_graph_refs.end()) return;
  std::lock_guard<std::mutex> lock(g_uo_mu);
  for (const auto& [obj, count] : held->second) {
    auto it = g_user_objects.find(obj);
    if (it == g_user_objects.end()) continue;
    it->second.refs += count;
    g_exec_refs[exec][obj] += count;
  }
}

// The driver instantiates a graph by making a copy of it and then a second,
// lowered one that it launches from, which is numbered after the copy and told
// to a profiler node by node (without their completion). The copy is the
// executable graph's handle. This engine launches from the copy, so the second
// is only a record of what the driver does, kept until the executable graph is
// destroyed. Under g_graph_mu.
struct LoweredGraph {
  std::vector<char> handles;   // node i's handle is &handles[i]; the graph's, &handles.back()
  uint32_t id = 0;
  std::set<const GraphNodeRec*> removed;   // nodes of the executable graph the driver dropped when making it
};
std::unordered_map<void*, std::unique_ptr<LoweredGraph>> g_exec_lowered;   // by executable graph

// Tells a profiler of the executable graph `exec` made from `source`, and returns
// what it was told (to be kept in g_exec_lowered). The callbacks run with no lock
// of ours held: a subscriber that asks the driver for its context takes the
// driver's lock, and a launch holds that one while it takes g_graph_mu.
std::unique_ptr<LoweredGraph> announce_lowered(GraphRec& exec, void* source) {
  using R = vgpu::profiling::Resource;
  auto lowered = std::make_unique<LoweredGraph>();
  const size_t n = exec.nodes.size();
  lowered->handles.resize(n + 1);
  lowered->id = vgpu::profiling::next_graph_id();
  char* graph = &lowered->handles[n];
  vgpu::profiling::register_graph(reinterpret_cast<uint64_t>(graph), lowered->id);
  graph_event(R::GraphCreated, graph);
  for (size_t i = 0; i < n; ++i) {
    vgpu::profiling::register_graph_node(reinterpret_cast<uint64_t>(&lowered->handles[i]),
                                         (uint64_t{lowered->id} << 32) | i);
    graph_event(R::GraphNodeCreateStarting, graph, nullptr, &lowered->handles[i], nullptr,
                static_cast<int>(exec.nodes[i]->type));
  }
  for (size_t i = 0; i < n; ++i)
    for (const GraphNodeRec* d : exec.nodes[i]->deps)
      for (size_t j = 0; j < n; ++j)
        if (exec.nodes[j].get() == d)
          graph_event(R::GraphNodeDependencyCreated, graph, nullptr, &lowered->handles[i], nullptr, 0,
                      &lowered->handles[j]);
  graph_event(R::GraphExecCreateStarting, source, nullptr, nullptr, nullptr, 0, nullptr, &exec, true);
  // An empty node nothing depends on and that depends on nothing orders
  // nothing, and the driver drops it from the executable graph (measured: told
  // as that node being destroyed, before the executable graph is created).
  for (const auto& up : exec.nodes) {
    if (up->type != cudaGraphNodeTypeEmpty || !up->deps.empty()) continue;
    bool needed = false;
    for (const auto& other : exec.nodes)
      if (std::find(other->deps.begin(), other->deps.end(), up.get()) != other->deps.end()) needed = true;
    if (needed) continue;
    graph_event(R::GraphNodeDestroyStarting, &exec, nullptr, up.get());
    lowered->removed.insert(up.get());
  }
  graph_event(R::GraphExecCreated, source, nullptr, nullptr, nullptr, 0, nullptr, &exec, true);
  return lowered;
}

cudaError_t instantiate(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags,
                        cudaGraphInstantiateResult* result) {
  std::unique_lock<std::mutex> lock(g_graph_mu);
  *result = cudaGraphInstantiateError;
  auto it = g_graphs.find(static_cast<void*>(graph));
  if (it == g_graphs.end()) {
    // A conditional node's body is instantiated with the graph it is in; on
    // its own it is cudaErrorNotSupported, as on the card.
    const GraphRec* g = graph_from(graph);
    return g && (g->parent || owned_by_node(g)) ? cudaErrorNotSupported : cudaErrorInvalidValue;
  }
  if (topological_order(*it->second).empty() && !it->second->nodes.empty()) {
    *result = cudaGraphInstantiateInvalidStructure;
    return cudaErrorInvalidValue;                      // a cycle cannot be instantiated
  }
  if (holds_graph_memory(*it->second)) {
    // One instantiation at a time, as documented: two would each believe they
    // own the allocation, and the second to free it would free it twice.
    for (const auto& [exec_handle, source] : g_exec_source)
      if (source == static_cast<void*>(graph)) return cudaErrorInvalidValue;
  }
  if (holds_conditional(*it->second)) {
    // One at a time for a graph with conditional nodes too, and an RTX 3060
    // says so with cudaErrorNotSupported.
    for (const auto& [exec_handle, source] : g_exec_source)
      if (source == static_cast<void*>(graph)) return cudaErrorNotSupported;
  }
  if (const cudaError_t rc = check_conditionals(*it->second, result); rc != cudaSuccess) return rc;
  auto exec = clone_graph(*it->second, nullptr, 2);     // a snapshot, as CUDA takes
  void* handle = exec.get();
  GraphRec* made = exec.get();
  g_graph_execs[handle] = std::move(exec);
  g_exec_source[handle] = static_cast<void*>(graph);
  exec_retain_graph_objects(handle, static_cast<void*>(graph));
  g_exec_flags[handle] = flags;
  if (flags & cudaGraphInstantiateFlagAutoFreeOnLaunch) g_exec_auto_free.insert(handle);
  if (flags & cudaGraphInstantiateFlagDeviceLaunch) g_device_graphs[handle] = nullptr;
  // Nothing else knows the handle until this returns, so the profiler can be told
  // with the lock released.
  lock.unlock();
  auto lowered = announce_lowered(*made, static_cast<void*>(graph));
  lock.lock();
  g_exec_lowered[handle] = std::move(lowered);
  if (pExec) *pExec = static_cast<cudaGraphExec_t>(handle);
  *result = cudaGraphInstantiateSuccess;
  return cudaSuccess;
}
}  // namespace

namespace {
// The checks a graph for device launch adds (check_device_graph), and the
// flags that cannot go with it. Measured on an RTX 3060: with
// cudaGraphInstantiateFlagAutoFreeOnLaunch, cudaErrorInvalidValue.
cudaError_t instantiate_checked(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags,
                                cudaGraphInstantiateResult* result) {
  if (flags & cudaGraphInstantiateFlagDeviceLaunch) {
    *result = cudaGraphInstantiateError;
    if (flags & cudaGraphInstantiateFlagAutoFreeOnLaunch) return cudaErrorInvalidValue;
    if (const cudaError_t rc = check_device_graph(graph); rc != cudaSuccess) {
      *result = cudaGraphInstantiateNodeOperationNotSupported;
      return rc;
    }
  }
  return instantiate(pExec, graph, flags, result);
}
}  // namespace

// cudaGraphInstantiateFlagUpload belongs to cudaGraphInstantiateWithParams,
// which has a stream to upload on; here an RTX 3060 refuses it, with or
// without device launch (cudaErrorInvalidValue).
static cudaError_t cudaGraphInstantiate_traced(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaGraphInstantiate")) return unsafe_;
  if (flags & cudaGraphInstantiateFlagUpload) return cudaErrorInvalidValue;
  cudaGraphInstantiateResult result;
  return instantiate_checked(pExec, graph, flags, &result);
}

VGPU_EXPORT cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags) {
  return traced_call("cudaGraphInstantiate", cudaGraphInstantiate_traced, pExec, graph, flags);
}
static cudaError_t cudaGraphInstantiateWithFlags_traced(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaGraphInstantiateWithFlags")) return unsafe_;
  return cudaGraphInstantiate(pExec, graph, flags);
}

VGPU_EXPORT cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* pExec, cudaGraph_t graph, unsigned long long flags) {
  return traced_call("cudaGraphInstantiateWithFlags", cudaGraphInstantiateWithFlags_traced, pExec, graph, flags);
}
// The same, saying why an instantiation failed. The upload stream is not
// needed: a graph is uploaded by being instantiated here.
static cudaError_t cudaGraphInstantiateWithParams_traced(cudaGraphExec_t* pExec, cudaGraph_t graph, cudaGraphInstantiateParams* params) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaGraphInstantiateWithParams")) return unsafe_;
  if (!params) return cudaErrorInvalidValue;
  cudaGraphInstantiateResult result;
  cudaGraphExec_t exec = nullptr;
  const cudaError_t rc = instantiate_checked(&exec, graph, params->flags, &result);
  if (pExec && rc == cudaSuccess) *pExec = exec;
  params->result_out = result;
  params->errNode_out = nullptr;
  // Uploaded as part of instantiation, which is one of the ways the guide
  // gives to make a graph launchable from the device.
  if (rc == cudaSuccess && (params->flags & cudaGraphInstantiateFlagUpload)) cudaGraphUpload(exec, params->uploadStream);
  return rc;
}

VGPU_EXPORT cudaError_t cudaGraphInstantiateWithParams(cudaGraphExec_t* pExec, cudaGraph_t graph, cudaGraphInstantiateParams* params) {
  return traced_call("cudaGraphInstantiateWithParams", cudaGraphInstantiateWithParams_traced, pExec, graph, params);
}

// Runs one node's work. Nodes with no work of their own (empty ones) do
// nothing but order the nodes around them.
static cudaError_t run_graph_node(GraphNodeRec* n, cudaStream_t stream);

namespace {
// cudaGraphCondAssignDefault: a launch starts each such handle at its default
// -- once, as the launch begins. Measured on an RTX 3060: an IF node with a
// defaulted handle, inside the body of a WHILE node that ran three times, ran
// its body once; the default was not applied again for each iteration. A
// handle without the flag keeps whatever value it last had.
void assign_condition_defaults(const GraphRec& g) {
  for (const auto& up : g.nodes) {
    if (!up->cond.bodies.empty() && up->cond.assign_default) {
      std::lock_guard<std::mutex> lock(g_graph_conditionals.mu);
      g_graph_conditionals.values[up->cond.handle] = up->cond.default_value;
    }
    if (up->child) assign_condition_defaults(*up->child);
    for (const GraphRec* body : up->cond.bodies) assign_condition_defaults(*body);
  }
}

#if CUDART_VERSION >= 12030
uint32_t condition_value(uint64_t handle) {
  std::lock_guard<std::mutex> lock(g_graph_conditionals.mu);
  return g_graph_conditionals.values[handle];
}
#endif
}  // namespace

namespace {

// Puts physical memory behind a graph allocation's address, which is what its
// node does when a launch reaches it. The address was reserved when the node was
// built and does not change; on the second and later launches the memory is
// usually still mapped, because a free keeps it for the next launch.
cudaError_t graph_mem_alloc_run(uint64_t va) {
  return guard("cudaGraphLaunch", [&](State& s) -> cudaError_t {
    std::lock_guard<std::mutex> lock(g_graph_mem_mu);
    const auto it = g_graph_allocs.find(va);
    if (it == g_graph_allocs.end()) return cudaErrorInvalidValue;
    GraphAlloc& a = it->second;
    if (a.in_use) return cudaSuccess;   // a launch of a graph already holding it
    vgpu::MemoryManager& mm = s.rt->device(a.device).memory();
    if (!a.mapped) {
      const uint64_t handle = mm.create_handle(a.reserved_size);
      mm.map(a.va, a.reserved_size, 0, handle);
      mm.set_access(a.va, a.reserved_size, true, true);
      mm.release_handle(handle);   // the mapping holds it now
      a.mapped = true;
      GraphMemStats& st_ = g_graph_mem[a.device];
      st_.reserved += a.reserved_size;
      st_.reserved_high = std::max(st_.reserved_high, st_.reserved);
    }
    a.in_use = true;
    GraphMemStats& st_ = g_graph_mem[a.device];
    st_.used += a.size;
    st_.used_high = std::max(st_.used_high, st_.used);
    return cudaSuccess;
  });
}

// Ends a graph allocation's life as an allocation, which is what its free node
// does. The memory stays mapped, because the next launch of the same graph will
// allocate at the same address and CUDA documents that address as fixed; what
// gives it back is cudaDeviceGraphMemTrim.
cudaError_t graph_mem_free_run(uint64_t va) {
  std::lock_guard<std::mutex> lock(g_graph_mem_mu);
  const auto it = g_graph_allocs.find(va);
  if (it == g_graph_allocs.end()) return cudaErrorInvalidValue;
  GraphAlloc& a = it->second;
  if (!a.in_use) return cudaSuccess;
  a.in_use = false;
  GraphMemStats& st_ = g_graph_mem[a.device];
  st_.used -= std::min<uint64_t>(st_.used, a.size);
  return cudaSuccess;
}

}  // namespace

// Every node of a graph, in an order that respects its dependencies. With one
// synchronous engine any such order is a correct execution of the graph, and a
// program that depended on more than the order it asked for would be depending
// on something CUDA does not promise either.
//
// A kernel that faults ends the graph's work there: its context is dead, so
// nothing after it can run. The launch still succeeds, as on the card, and the
// fault is what the next call that needs the context reports.
// The launch this thread is running, for the records of its work: the copy of
// the executable graph being replayed, and the number a profiler knows it by.
// The work of the nodes of the graph itself (not of a body or child inside it)
// is tagged with the graph and the node's place in it.
struct GraphLaunch {
  const GraphRec* top = nullptr;
  uint32_t exec_id = 0;
};
static thread_local GraphLaunch t_graph_launch;

static cudaError_t run_graph(GraphRec& g, cudaStream_t stream) {
  const std::vector<GraphNodeRec*> order = topological_order(g);
  if (order.size() != g.nodes.size()) return cudaErrorInvalidValue;
  const bool tag = t_graph_launch.exec_id && &g == t_graph_launch.top;
  for (GraphNodeRec* n : order) {
    uint32_t index = 0;
    if (tag)
      for (size_t i = 0; i < g.nodes.size(); ++i)
        if (g.nodes[i].get() == n) index = static_cast<uint32_t>(i);
    std::optional<vgpu::profiling::GraphWork> work;
    std::optional<StreamContextScope> on_stream;
    if (tag) {
      work.emplace(t_graph_launch.exec_id, index);
      on_stream.emplace(stream);   // the copies and fills of a launch are asynchronous work on its stream
    }
    const cudaError_t rc = run_graph_node(n, stream);
    if (rc != cudaSuccess) return rc;
    if (sticky_error() != cudaSuccess) return cudaSuccess;
  }
  return cudaSuccess;
}

// A copy node: every row of every slice, each through the same path a linear
// copy takes, so the device each side belongs to is resolved per row.
static cudaError_t replay_copy(const RecordedLaunch& rl) {
  if (rl.array_copy) return cudaMemcpy3D(&rl.copy_params);
  for (size_t z = 0; z < rl.depth; ++z)
    for (size_t y = 0; y < rl.height; ++y) {
      const cudaError_t e = cudaMemcpy(
          static_cast<char*>(rl.dst) + z * rl.dst_slice + y * rl.dst_pitch,
          static_cast<const char*>(rl.src) + z * rl.src_slice + y * rl.src_pitch, rl.bytes,
          rl.copy_kind);
      if (e != cudaSuccess) return e;
    }
  return cudaSuccess;
}

// A fill node: each row set to repeated elements of the node's width.
static cudaError_t replay_fill(const RecordedLaunch& rl) {
  const uint64_t started = vgpu::profiling::enabled() ? vgpu::profiling::now_ns() : 0;
  const cudaError_t done = guard("cudaGraphLaunch", [&](State& s) -> cudaError_t {
    const uint32_t value = static_cast<uint32_t>(rl.fill_value);
    uint8_t pattern[4];
    for (unsigned i = 0; i < 4; ++i) pattern[i] = static_cast<uint8_t>(value >> (8 * i));
    for (size_t y = 0; y < rl.height; ++y) {
      void* row = static_cast<char*>(rl.dst) + y * rl.dst_pitch;
      // Managed and pinned memory are host addresses here, filled as
      // cudaMemset fills them (taskflow zeroes a managed buffer with a node).
      if (!is_device_ptr(row)) {
        bool host = false;
        for (auto* ranges : {&s.managed_allocs, &pinned(s)}) {
          auto it = find_range(*ranges, row);
          if (it == ranges->end()) continue;
          const size_t off = static_cast<size_t>(static_cast<char*>(row) - static_cast<char*>(it->first));
          if (rl.bytes > it->second.size - off) return cudaErrorInvalidValue;
          auto* out = static_cast<uint8_t*>(row);
          for (size_t i = 0; i < rl.bytes; i += rl.elem_size)
            std::memcpy(out + i, pattern, std::min<size_t>(rl.elem_size, rl.bytes - i));
          host = true;
          break;
        }
        if (host) continue;
      }
      owner_memory(s, row).fill(reinterpret_cast<uint64_t>(row), pattern, rl.elem_size, rl.bytes);
    }
    return cudaSuccess;
  });
  // A fill node is work for a profiler once it has run, as a fill is.
  if (done == cudaSuccess && vgpu::profiling::enabled()) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::Memset;
    ev.start_ns = started;
    ev.end_ns = vgpu::profiling::now_ns();
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.correlation = vgpu::profiling::work_correlation();
    ev.bytes = rl.bytes * rl.height;
    ev.value = static_cast<uint32_t>(static_cast<uint8_t>(rl.fill_value));
    ev.dst_kind = is_device_ptr(rl.dst) ? vgpu::profiling::MemKind::Device : vgpu::profiling::MemKind::Pageable;
    ev.stream = reinterpret_cast<uint64_t>(t_stream_ctx.stream);
    ev.async = t_stream_ctx.async;
    vgpu::profiling::record(std::move(ev));
  }
  return done;
}

#if CUDART_VERSION >= 12030
// A conditional node: its handle's value, read once the nodes before it have
// run, decides which body runs -- for IF, the first body when it is nonzero
// and the second (an ELSE, when there is one) when it is zero; for WHILE, the
// body again for as long as it is nonzero, read afresh after each run; for
// SWITCH, the body it numbers, and none when it is past the last.
static cudaError_t run_conditional(const GraphNodeRec& n, cudaStream_t stream) {
  const auto& c = n.cond;
  switch (c.kind) {
    case 0: {   // cudaGraphCondTypeIf
      const uint32_t v = condition_value(c.handle);
      GraphRec* body = v ? c.bodies[0] : c.bodies.size() > 1 ? c.bodies[1] : nullptr;
      return body ? run_graph(*body, stream) : cudaSuccess;
    }
    case 1:     // cudaGraphCondTypeWhile
      while (condition_value(c.handle) != 0) {
        const cudaError_t rc = run_graph(*c.bodies[0], stream);
        if (rc != cudaSuccess) return rc;
        if (sticky_error() != cudaSuccess) return cudaSuccess;   // a kernel in it faulted
      }
      return cudaSuccess;
    case 2: {   // cudaGraphCondTypeSwitch
      const uint32_t v = condition_value(c.handle);
      return v < c.bodies.size() ? run_graph(*c.bodies[v], stream) : cudaSuccess;
    }
    default:
      return cudaErrorInvalidValue;
  }
}
#endif

static cudaError_t run_graph_node(GraphNodeRec* n, cudaStream_t stream) {
  RecordedLaunch& rl = n->work;
  if (!n->enabled) return cudaSuccess;   // switched off: it still orders its neighbours
  // A copy or fill the driver API recorded (vgpu_record_driver_node_v1, vgpu_graph_add_closure_node_v1)
  // is a closure of that type.
  if (rl.host_op && (n->type == cudaGraphNodeTypeMemcpy || n->type == cudaGraphNodeTypeMemset)) {
    rl.host_op();
    return cudaSuccess;
  }
  switch (n->type) {
    case cudaGraphNodeTypeEmpty:
      return cudaSuccess;
    case cudaGraphNodeTypeMemcpy:
      return replay_copy(rl);
    case cudaGraphNodeTypeExtSemaphoreSignal:
    case cudaGraphNodeTypeExtSemaphoreWait:
      // A semaphore needs an external API to have come from, and none can be imported here
      // (cudaImportExternalSemaphore): a node that names one names a handle that is no semaphore. An RTX
      // 3060 crashes on a null one; this fails the launch instead.
      return rl.ext_sems.empty() ? cudaSuccess : cudaErrorInvalidResourceHandle;
    case cudaGraphNodeTypeMemset:
      return replay_fill(rl);
    case cudaGraphNodeTypeHost:
      // The function a program gave the node, or a captured library's closure.
      if (rl.host_fn) rl.host_fn(rl.host_user);
      else if (rl.host_op) rl.host_op();
      return cudaSuccess;
    case cudaGraphNodeTypeMemAlloc:
      return graph_mem_alloc_run(reinterpret_cast<uint64_t>(rl.dst));
    case cudaGraphNodeTypeMemFree:
      return graph_mem_free_run(reinterpret_cast<uint64_t>(rl.dst));
    case cudaGraphNodeTypeEventRecord:
      return record_event_now(rl.event);
    case cudaGraphNodeTypeWaitEvent:
      // Everything before this node has already finished -- one synchronous
      // engine, and a launch runs the nodes in dependency order -- so the wait
      // is satisfied rather than skipped. An event nothing has recorded is a
      // no-op here for the same reason CUDA documents it as one.
      return wait_event_now(rl.event);
    case cudaGraphNodeTypeGraph:
      return n->child ? run_graph(*n->child, stream) : cudaSuccess;
#if CUDART_VERSION >= 12030
    case cudaGraphNodeTypeConditional:
      return run_conditional(*n, stream);
#endif
    default: {
      // A kernel the driver API launched during capture (vgpu_record_driver_launch_v1):
      // the launch is a closure.
      if (rl.host_op) {
        rl.host_op();
        return cudaSuccess;
      }
      std::vector<void*> ptrs(rl.arg_bytes.size());
      for (size_t i = 0; i < rl.arg_bytes.size(); ++i) ptrs[i] = rl.arg_bytes[i].data();
      const cudaError_t rc = launch_kernel_impl("cudaGraphLaunch", rl.func, rl.grid, rl.block, ptrs.data(),
                                                rl.shared, stream, rl.cooperative, rl.cluster);
      // The graphs the kernel launched fire-and-forget run now that it is done.
      if (t_graph_env) run_launched_now(*t_graph_env, stream);
      return rc;
    }
  }
}

namespace {
std::mutex g_devgraph_mu;   // after g_graph_mu, when both are held
// Device graphs running or queued to run, by handle, counted: a device launch
// of one is refused (cudaErrorInvalidValue) -- the guide's "while a previous
// launch of the graph is running", which on an RTX 3060 includes a graph
// already queued: a second fire-and-forget or tail launch of the same graph
// from one kernel was refused.
std::map<void*, int> g_devgraph_busy;

void devgraph_release(void* exec) {
  std::lock_guard<std::mutex> lock(g_devgraph_mu);
  if (--g_devgraph_busy[exec] <= 0) g_devgraph_busy.erase(exec);
}

// The uploaded copy of a device graph, to run. Null once the graph is gone.
std::unique_ptr<GraphRec> uploaded_copy(void* exec) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const auto it = g_device_graphs.find(exec);
  return it != g_device_graphs.end() && it->second ? clone_graph(*it->second, nullptr) : nullptr;
}
}  // namespace

// What a kernel's cudaGraphLaunch(exec, stream) does at the moment it is
// called; the graph runs later (see DeviceGraphEnv). Every result below was
// measured on an RTX 3060 (sm_86, CUDA 13.0):
//   - only the three named graph streams are accepted; the stream 0, a stream
//     of the program's, cudaStreamPerThread, and the dynamic-parallelism names
//     cudaStreamTailLaunch and cudaStreamFireAndForget: cudaErrorInvalidValue;
//   - a null handle, or a device graph never uploaded: cudaErrorInvalidValue;
//   - a handle that is not a device graph (a graph instantiated without
//     cudaGraphInstantiateFlagDeviceLaunch): the kernel faults, illegal address;
//   - a graph already running or queued: cudaErrorInvalidValue, except that a
//     graph may queue itself once for tail launch (a second time is refused);
//   - more than 120 fire-and-forget launches in one execution of a graph, or
//     more than 255 queued tail launches: cudaErrorInvalidValue, the count
//     starting again with the next launch of the graph.
// A refused launch does not set the device-side last error.
int DeviceGraphEnv::launch(uint64_t exec, uint64_t stream) {
  constexpr int kInvalidValue = 1;
  const uint64_t mode = stream >> 56;
  if ((stream & ((uint64_t{1} << 56) - 1)) != 0 || mode < 1 || mode > 3) return kInvalidValue;
  void* const g = reinterpret_cast<void*>(exec);
  if (!g) return kInvalidValue;
  std::lock_guard<std::mutex> graphs(g_graph_mu);
  const auto dev = g_device_graphs.find(g);
  if (dev == g_device_graphs.end()) return -1;
  if (!dev->second) return kInvalidValue;
  std::lock_guard<std::mutex> lock(g_devgraph_mu);
  if (g_devgraph_busy.count(g)) {
    if (mode != 1 || g != self || self_tail) return kInvalidValue;
    self_tail = true;
  }
  if (mode == 1) {   // cudaStreamGraphTailLaunch
    if (tails.size() >= 255) return kInvalidValue;
    tails.push_back(g);
  } else {           // cudaStreamGraphFireAndForget, or AsSibling: into the parent's environment
    DeviceGraphEnv& into = mode == 3 && parent ? *parent : *this;
    if (into.fire_and_forget >= 120) return kInvalidValue;
    ++into.fire_and_forget;
    into.now.push_back(g);
  }
  ++g_devgraph_busy[g];
  return 0;
}

// Runs a device graph, launched from a kernel, in an environment of its own
// whose parent is `parent`; then the graphs it queued for tail launch, each
// replacing the one before in the parent environment. A tail graph's own tail
// launches run before the ones queued ahead of it: on an RTX 3060, graph A
// tail-launching B then C, and B tail-launching D then E, ran A B D E C.
static void run_device_graph(void* first, DeviceGraphEnv* parent, cudaStream_t stream) {
  std::deque<void*> todo{first};
  while (!todo.empty()) {
    void* const g = todo.front();
    todo.pop_front();
    DeviceGraphEnv env;
    env.self = g;
    env.parent = parent;
    if (sticky_error() == cudaSuccess) {
      if (std::unique_ptr<GraphRec> body = uploaded_copy(g)) {
        DeviceGraphEnv* const outer = t_graph_env;
        t_graph_env = &env;
        run_graph(*body, stream);
        t_graph_env = outer;
      }
    }
    devgraph_release(g);
    for (void* left : env.now) devgraph_release(left);   // only when a fault ended the graph early
    todo.insert(todo.begin(), env.tails.begin(), env.tails.end());
  }
}

static void run_launched_now(DeviceGraphEnv& env, cudaStream_t stream) {
  for (;;) {
    void* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(g_devgraph_mu);
      if (env.now.empty()) return;
      g = env.now.front();
      env.now.pop_front();
    }
    run_device_graph(g, &env, stream);
  }
}

#include "runtime_r26_graph.inc"   // (round 26, patch 0062: CUDA graphs built on the card in turbo mode)
#include "runtime_r38_graphseg.inc"   // (round 38 part C, patch 0219: a graph with library calls in it, in segments)

static cudaError_t cudaGraphLaunch_body(cudaGraphExec_t exec, cudaStream_t stream) {
  if (const cudaError_t dead = dead_context()) return dead;
  r26g_rt::Learning r26_learn;   // (round 26)
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  async_order(stream);
  // Round 26 (patch 0062): a plain graph's replay may be one graph launch on the card (under the API lock, as a launch is); if not, it runs node by node
  // below and the card notes what it ran.
  if (r26g_rt::offer(exec, stream, &r26_learn)) return cudaSuccess;
  if (const cudaError_t e = r26_learn.failed) return e;
  std::unique_ptr<GraphRec> replay;
  bool auto_free = false, r38_segments = false;
  void* source = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    auto it = g_graph_execs.peek(static_cast<void*>(exec));
    if (it == g_graph_execs.peek_end()) return cudaErrorInvalidValue;
    // Launched on a capturing stream, a graph is captured as a child-graph node:
    // it runs when the graph being captured runs, not now. A graph that owns
    // memory cannot be a child, as documented, so that one refuses.
    if (StreamCapture* sc = stream_capture(stream)) {
      if (holds_graph_memory(*it->second)) {
        GraphRec& g = *sc->cap->graph;
        if (!g.invalidated) {
          g.invalidated = true;
          g.invalidated_by = "cudaGraphLaunch of a graph that owns memory";
        }
        return cudaErrorNotSupported;
      }
      GraphRec& g = *sc->cap->graph;
      g.children.push_back(clone_graph(*it->second, nullptr));
      GraphNodeRec* n = capture_add(*sc, cudaGraphNodeTypeGraph, RecordedLaunch{});
      n->child = g.children.back().get();
      return cudaSuccess;
    }
    replay = clone_graph(*it->second, nullptr);   // run without holding the lock
    assign_condition_defaults(*replay);
    auto_free = g_exec_auto_free.count(static_cast<void*>(exec)) != 0;
    r38_segments = !r26_learn.on && r38seg::wanted(exec, *replay, auto_free);   // (round 38 part C, patch 0219)
    if (const auto src = g_exec_source.find(static_cast<void*>(exec)); src != g_exec_source.end())
      source = src->second;
  }
  // Instantiated with cudaGraphInstantiateFlagAutoFreeOnLaunch: what a previous
  // launch allocated and did not free is freed before this one runs, which is
  // what lets a graph with allocation nodes and no free nodes be relaunched.
  if (auto_free && source) {
    std::lock_guard<std::mutex> lock(g_graph_mem_mu);
    for (auto& [va, a] : g_graph_allocs) {
      if (a.owner != source || !a.in_use) continue;
      a.in_use = false;
      GraphMemStats& st_ = g_graph_mem[a.device];
      st_.used -= std::min<uint64_t>(st_.used, a.size);
    }
  }
  // A graph's kernels may launch device graphs, so the launch has an
  // environment, inside the stream's own: what they launch fire-and-forget
  // runs when each is done, and what they queue for tail launch once the
  // whole graph is -- all of it before the launch is complete, so the
  // stream's next work waits for it, as an RTX 3060's did. A device graph
  // launched from the host is uploaded by the launch, and is busy while it
  // runs: a kernel in it that launches it again fire-and-forget is refused
  // (cudaErrorInvalidValue on the card), while a tail self-launch is not.
  bool device_graph = false;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    if (const auto dev = g_device_graphs.find(static_cast<void*>(exec)); dev != g_device_graphs.end()) {
      device_graph = true;
      if (const auto it = g_graph_execs.peek(static_cast<void*>(exec)); it != g_graph_execs.peek_end())
        dev->second = clone_graph(*it->second, nullptr);
    }
  }
  DeviceGraphEnv stream_env, env;
  env.parent = &stream_env;
  if (device_graph) {
    env.self = static_cast<void*>(exec);
    std::lock_guard<std::mutex> lock(g_devgraph_mu);
    ++g_devgraph_busy[env.self];
  }
  DeviceGraphEnv* const outer = t_graph_env;
  t_graph_env = &env;
  // A launch is one record of its own, and the nodes' work is tagged with it
  // (vgpu::profiling::GraphWork): a profiler that wants the launch does not
  // also get each node.
  uint32_t exec_id = 0;
  vgpu::profiling::graph_id_of(reinterpret_cast<uint64_t>(exec), &exec_id);
  const uint64_t launch_start = vgpu::profiling::enabled() ? vgpu::profiling::now_ns() : 0;
  const GraphLaunch saved_launch = t_graph_launch;
  t_graph_launch = GraphLaunch{replay.get(), exec_id};
  const cudaError_t rc = r38_segments ? r38seg::run(exec, *replay, stream) : run_graph(*replay, stream);
  r26_learn.end(replay.get());   // (round 26)
  t_graph_launch = saved_launch;
  if (exec_id && vgpu::profiling::enabled()) {
    vgpu::profiling::Event ev;
    ev.kind = vgpu::profiling::EventKind::GraphTrace;
    ev.start_ns = launch_start;
    ev.end_ns = vgpu::profiling::now_ns();
    ev.device = static_cast<uint32_t>(t_current_device);
    ev.correlation = vgpu::profiling::work_correlation();
    ev.stream = reinterpret_cast<uint64_t>(stream);
    ev.graph_id = exec_id;
    vgpu::profiling::record(std::move(ev));
  }
  t_graph_env = outer;
  if (device_graph) devgraph_release(env.self);
  {
    std::lock_guard<std::mutex> lock(g_devgraph_mu);
    for (void* left : env.now) --g_devgraph_busy[left];
    std::erase_if(g_devgraph_busy, [](const auto& kv) { return kv.second <= 0; });
  }
  for (void* tail : env.tails) run_device_graph(tail, &stream_env, stream);
  run_launched_now(stream_env, stream);   // sibling launches
  return rc;
}

VGPU_EXPORT cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaGraphLaunch", cudaGraphLaunch_body, exec, stream);
}

/* ---- building a graph node by node -------------------------------------------
 *
 * The other way to make a graph: instead of capturing a stream, a program
 * creates an empty graph, adds nodes and says which depend on which. This is
 * how a framework that knows its own dependency structure builds one --
 * cuDNN's and TensorRT's graphs, and anything that reuses a graph with new
 * parameters through cudaGraphExecKernelNodeSetParams.
 *
 * A node's handle is its address. Nodes are owned by their graph and outlive
 * nothing: destroying the graph destroys them.
 */
namespace {

// The parameter sizes of a registered kernel stub, which a graph node needs to
// copy argument values the way a launch does. Returns false for a stub this
// process never registered, or one whose module has no PTX.
//
// This takes the runtime's own lock, so a caller must not already hold
// g_graph_mu: a launch inside a capture holds the runtime lock and then takes
// the graph lock, and the reverse order in the other direction is a deadlock
// between a thread building a graph and a thread launching a kernel. The rule
// for the whole file is the runtime's lock first, the graph lock second.
bool kernel_param_sizes(const void* func, std::vector<uint32_t>* out) {
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  if (!s.rt) return false;
  auto it = find_kernel(s, func);
  if (it == s.kernels.end() || !it->second.mod || !registered_ptx(s, *it->second.mod)) return false;
  const uint64_t mid = module_on_current(s, *it->second.mod, &it->second.entry_name);
  const vgpu::ptx::EntryFn* fn = current(s).get_function(mid, it->second.entry_name);
  if (!fn) return false;
  out->resize(fn->params.size());
  for (size_t i = 0; i < fn->params.size(); ++i) (*out)[i] = fn->params[i].size;
  return true;
}

// The graph a node belongs to: a graph a program owns, or one it has been lent
// -- a child graph's own graph, or the graph a stream is capturing into. Nodes
// of a lent graph are handles like any other, and a query that only looked at
// owned graphs refused them. Caller holds g_graph_mu.
GraphRec* owner_of(const GraphNodeRec* n) {
  if (!n) return nullptr;
  for (const auto& [handle, g] : g_graphs)
    if (g->holds(n)) return g.get();
  for (const auto& [handle, g] : g_borrowed_graphs)
    if (g->holds(n)) return g;
  return nullptr;
}

GraphRec* graph_from(cudaGraph_t h) {   // caller holds g_graph_mu
  if (const auto it = g_graphs.find(static_cast<void*>(h)); it != g_graphs.end())
    return it->second.get();
  const auto borrowed = g_borrowed_graphs.find(static_cast<void*>(h));
  return borrowed == g_borrowed_graphs.end() ? nullptr : borrowed->second;
}
// Whether a node of some graph owns `g`: a child graph's, or a conditional node's body.
bool owned_by_node(const GraphRec* g) {
  for (const auto& [h, owner] : g_graphs)
    for (const auto& c : owner->children)
      if (c.get() == g) return true;
  for (const auto& [h, lent] : g_borrowed_graphs)
    for (const auto& c : lent->children)
      if (c.get() == g) return true;
  return false;
}


// Checks the dependency list a caller passed: every node has to belong to this
// graph, which is what stops a dependency on another graph's node.
bool deps_ok(const GraphRec& g, const cudaGraphNode_t* deps, size_t count,
             std::vector<GraphNodeRec*>* out) {
  for (size_t i = 0; i < count; ++i) {
    auto* n = reinterpret_cast<GraphNodeRec*>(deps[i]);
    if (!n || !g.holds(n)) return false;
    out->push_back(n);
  }
  return true;
}

// Copies a kernel node's parameters out of the API's struct.
cudaError_t fill_kernel_work(RecordedLaunch* w, const cudaKernelNodeParams* p) {
  if (!p || !p->func) return cudaErrorInvalidValue;
  w->kind = RecordedLaunch::Kind::Kernel;
  w->func = p->func;
  w->grid = p->gridDim;
  w->block = p->blockDim;
  w->shared = p->sharedMemBytes;
  // The parameter values are copied, not the pointers: a graph launched later
  // has to use what the arguments were when the node was set up, which is the
  // same rule capture follows.
  std::vector<uint32_t> sizes;
  if (!kernel_param_sizes(p->func, &sizes)) return cudaErrorInvalidDeviceFunction;
  w->arg_bytes.assign(sizes.size(), {});
  for (size_t i = 0; i < sizes.size(); ++i) {
    w->arg_bytes[i].resize(sizes[i]);
    if (!p->kernelParams || !p->kernelParams[i]) return cudaErrorInvalidValue;
    std::memcpy(w->arg_bytes[i].data(), p->kernelParams[i], sizes[i]);
  }
  return cudaSuccess;
}

// A copy node's work from a 3D copy's parameters: the rows and slices of a
// pitched region, between two pointers. Positions are in bytes for pointers,
// as CUDA defines them, and fold into the start address. CUDA arrays are not
// carried by a node as the array handle: such a node replays as the cudaMemcpy3D it describes, with the
// same checks (a position and extent inside the array, element counts for an array's side and bytes
// for a pitched one, no array and pointer on one side), made when the node is made.
cudaError_t fill_memcpy_work(RecordedLaunch* w, const cudaMemcpy3DParms* p) {
  if (!p) return cudaErrorInvalidValue;
  if (p->srcArray || p->dstArray) {
    if ((p->srcArray && p->srcPtr.ptr) || (p->dstArray && p->dstPtr.ptr)) return cudaErrorInvalidValue;
    if ((!p->srcArray && !p->srcPtr.ptr) || (!p->dstArray && !p->dstPtr.ptr)) return cudaErrorInvalidValue;
    const ArrayRec* sa = nullptr;
    const ArrayRec* da = nullptr;
    if (p->srcArray) {
      const auto it = g_arrays.find(reinterpret_cast<uint64_t>(p->srcArray));
      if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
      sa = &it->second;
    }
    if (p->dstArray) {
      const auto it = g_arrays.find(reinterpret_cast<uint64_t>(p->dstArray));
      if (it == g_arrays.end()) return cudaErrorInvalidResourceHandle;
      da = &it->second;
    }
    if (sa && da && sa->texel_bytes != da->texel_bytes) return cudaErrorInvalidValue;
    const cudaExtent& e = p->extent;
    if (e.width == 0 || e.height == 0 || e.depth == 0) return cudaErrorInvalidValue;
    auto in_array = [&](const ArrayRec& a, const cudaPos& pos) {
      return pos.x + e.width <= a.width && pos.y + e.height <= (a.height ? a.height : 1) &&
             pos.z + e.depth <= a.slices();
    };
    if ((sa && !in_array(*sa, p->srcPos)) || (da && !in_array(*da, p->dstPos))) return cudaErrorInvalidValue;
    w->kind = RecordedLaunch::Kind::Memcpy;
    w->array_copy = true;
    w->copy_params = *p;
    return cudaSuccess;
  }
  if (p->srcPtr.ptr == nullptr || p->dstPtr.ptr == nullptr) return cudaErrorInvalidValue;
  const cudaExtent& e = p->extent;
  if (e.width == 0 || e.height == 0 || e.depth == 0) return cudaErrorInvalidValue;
  const bool shaped = e.height > 1 || e.depth > 1;
  // A row wider than the pitch would overlap the next one.
  if (shaped && (e.width > p->srcPtr.pitch || e.width > p->dstPtr.pitch))
    return cudaErrorInvalidValue;
  // Slices are ysize rows apart, so more than one needs to know how many.
  if (e.depth > 1 && (p->srcPtr.ysize == 0 || p->dstPtr.ysize == 0)) return cudaErrorInvalidValue;
  const size_t src_slice = p->srcPtr.pitch * p->srcPtr.ysize;
  const size_t dst_slice = p->dstPtr.pitch * p->dstPtr.ysize;
  w->kind = RecordedLaunch::Kind::Memcpy;
  w->src = static_cast<const char*>(p->srcPtr.ptr) + p->srcPos.z * src_slice +
           p->srcPos.y * p->srcPtr.pitch + p->srcPos.x;
  w->dst = static_cast<char*>(p->dstPtr.ptr) + p->dstPos.z * dst_slice +
           p->dstPos.y * p->dstPtr.pitch + p->dstPos.x;
  w->bytes = e.width;
  w->height = e.height;
  w->depth = e.depth;
  w->src_pitch = p->srcPtr.pitch;
  w->dst_pitch = p->dstPtr.pitch;
  w->src_slice = src_slice;
  w->dst_slice = dst_slice;
  w->copy_kind = p->kind;
  w->copy_params = *p;
  return cudaSuccess;
}

// The 3D-copy description of a linear copy, which is how CUDA reports one.
cudaMemcpy3DParms linear_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  cudaMemcpy3DParms p{};
  p.srcPtr = cudaPitchedPtr{const_cast<void*>(src), count, count, 1};
  p.dstPtr = cudaPitchedPtr{dst, count, count, 1};
  p.extent = cudaExtent{count, 1, 1};
  p.kind = kind;
  return p;
}

// A fill node's work: `height` rows of `width` elements, each `elementSize`
// bytes set to the value's low bytes -- which is what cuMemsetD16/D32 do, and
// what a 2- or 4-byte cudaMemsetParams asks for.
cudaError_t fill_memset_work(RecordedLaunch* w, const cudaMemsetParams* p) {
  if (!p || !p->dst) return cudaErrorInvalidValue;
  if (p->elementSize != 1 && p->elementSize != 2 && p->elementSize != 4)
    return cudaErrorInvalidValue;
  if (p->width == 0 || p->height == 0) return cudaErrorInvalidValue;
  const size_t row = static_cast<size_t>(p->width) * p->elementSize;
  if (p->height > 1 && p->pitch < row) return cudaErrorInvalidValue;   // rows would overlap
  w->kind = RecordedLaunch::Kind::Memset;
  w->dst = p->dst;
  w->fill_value = static_cast<int>(p->value);
  w->elem_size = p->elementSize;
  w->bytes = row;
  w->height = p->height;
  w->depth = 1;
  w->dst_pitch = p->pitch;
  w->fill_params = *p;
  return cudaSuccess;
}


// The node in an instantiated graph that answers for `original` in the graph it
// was instantiated from. Every cudaGraphExec*NodeSetParams call names the node
// in the original graph, because the executable graph's own nodes are not
// handles a program ever sees; the copy sits at the same position, which is what
// makes the correspondence well defined.
// A node of a child graph, at any depth, has its twin at the same position inside the executable graph's
// copy of that child. XLA moves child graphs into a graph and updates their nodes by their own handles.
GraphNodeRec* nested_twin(const GraphRec& graph, GraphRec& exec, const GraphNodeRec* original) {
  for (size_t i = 0; i < graph.nodes.size() && i < exec.nodes.size(); ++i) {
    if (graph.nodes[i].get() == original) return exec.nodes[i].get();
    if (graph.nodes[i]->child && exec.nodes[i]->child)
      if (GraphNodeRec* t = nested_twin(*graph.nodes[i]->child, *exec.nodes[i]->child, original)) return t;
  }
  return nullptr;
}

GraphNodeRec* exec_twin(GraphRec& exec, const GraphNodeRec* original) {  // holds g_graph_mu
  for (const auto& [handle, source] : g_exec_source)
    if (const auto e = g_graph_execs.find(handle); e != g_graph_execs.end() && e->second.get() == &exec)
      if (const auto g = g_graphs.find(source); g != g_graphs.end())
        if (GraphNodeRec* t = nested_twin(*g->second, exec, original)) return t;
  for (const auto& [handle, g] : g_graphs) {
    if (!g->holds(original)) continue;
    for (size_t i = 0; i < g->nodes.size(); ++i) {
      if (g->nodes[i].get() != original) continue;
      return i < exec.nodes.size() ? exec.nodes[i].get() : nullptr;
    }
  }
  return nullptr;
}

// Whether an event handle is one this process created. Checked before the graph
// lock is taken, never under it: the event lock comes first everywhere, because
// a launch records an event while running a node.
bool event_exists(cudaEvent_t e) {
  std::lock_guard<std::mutex> lock(g_event_mu);
  return find_event(e) != nullptr;
}

// Whether two graphs have the same shape: the same nodes, of the same types, in
// the same order, depending on the same positions. cudaGraphExecUpdate and
// cudaGraphExecChildGraphNodeSetParams both need it, and both document it as
// the condition for taking new parameters.
bool same_topology(const GraphRec& a, const GraphRec& b) {
  if (a.nodes.size() != b.nodes.size()) return false;
  std::map<const GraphNodeRec*, size_t> ia, ib;
  for (size_t i = 0; i < a.nodes.size(); ++i) ia[a.nodes[i].get()] = i;
  for (size_t i = 0; i < b.nodes.size(); ++i) ib[b.nodes[i].get()] = i;
  for (size_t i = 0; i < a.nodes.size(); ++i) {
    if (a.nodes[i]->type != b.nodes[i]->type) return false;
    if (a.nodes[i]->deps.size() != b.nodes[i]->deps.size()) return false;
    std::vector<size_t> da, db;
    for (const GraphNodeRec* d : a.nodes[i]->deps) da.push_back(ia[d]);
    for (const GraphNodeRec* d : b.nodes[i]->deps) db.push_back(ib[d]);
    std::sort(da.begin(), da.end());
    std::sort(db.begin(), db.end());
    if (da != db) return false;
    const bool child_a = a.nodes[i]->child != nullptr, child_b = b.nodes[i]->child != nullptr;
    if (child_a != child_b) return false;
    if (child_a && !same_topology(*a.nodes[i]->child, *b.nodes[i]->child)) return false;
  }
  return true;
}

// Takes new parameters for every node of a graph that already has the right
// shape, which is exactly what an update is: the work each node does changes,
// the structure does not. Child graphs are updated the same way, recursively,
// as cudaGraphExecChildGraphNodeSetParams documents.
void copy_params(GraphRec& dst, const GraphRec& src) {
  for (size_t i = 0; i < dst.nodes.size() && i < src.nodes.size(); ++i) {
    RecordedLaunch& d = dst.nodes[i]->work;
    const RecordedLaunch& s = src.nodes[i]->work;
    d.grid = s.grid;
    d.block = s.block;
    d.shared = s.shared;
    d.arg_bytes = s.arg_bytes;
    d.cooperative = s.cooperative;
    d.cluster = s.cluster;
    d.dst = s.dst;
    d.src = s.src;
    d.bytes = s.bytes;
    d.copy_kind = s.copy_kind;
    d.fill_value = s.fill_value;
    d.height = s.height;
    d.depth = s.depth;
    d.dst_pitch = s.dst_pitch;
    d.src_pitch = s.src_pitch;
    d.dst_slice = s.dst_slice;
    d.src_slice = s.src_slice;
    d.elem_size = s.elem_size;
    d.copy_params = s.copy_params;
    d.fill_params = s.fill_params;
    d.host_fn = s.host_fn;
    d.host_user = s.host_user;
    d.host_op = s.host_op;
    d.event = s.event;
    if (dst.nodes[i]->child && src.nodes[i]->child)
      copy_params(*dst.nodes[i]->child, *src.nodes[i]->child);
  }
}

// Whether every kernel node still runs the same kernel. Which kernel a node
// runs is part of a graph's shape, not one of its parameters, so an update that
// changes one is refused rather than applied.
const GraphNodeRec* changed_function(const GraphRec& have, const GraphRec& want) {
  for (size_t i = 0; i < have.nodes.size() && i < want.nodes.size(); ++i) {
    if (have.nodes[i]->type == cudaGraphNodeTypeKernel &&
        have.nodes[i]->work.func != want.nodes[i]->work.func)
      return want.nodes[i].get();
    if (have.nodes[i]->child && want.nodes[i]->child)
      if (const GraphNodeRec* n = changed_function(*have.nodes[i]->child, *want.nodes[i]->child))
        return n;
  }
  return nullptr;
}

// Whether `from` can already be reached from `to`: adding to -> from would then
// close a cycle, which CUDA refuses.
bool reaches(const GraphNodeRec* from, const GraphNodeRec* to) {
  if (from == to) return true;
  for (const GraphNodeRec* d : from->deps)
    if (reaches(d, to)) return true;
  return false;
}

}  // namespace

static cudaError_t cudaGraphCreate_traced(cudaGraph_t* pGraph, unsigned int flags) {
  if (!pGraph || flags != 0) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto g = std::make_unique<GraphRec>();
  void* handle = g.get();
  g->announce_created();
  g_graphs[handle] = std::move(g);
  *pGraph = static_cast<cudaGraph_t>(handle);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphCreate(cudaGraph_t* pGraph, unsigned int flags) {
  return traced_call("cudaGraphCreate", cudaGraphCreate_traced, pGraph, flags);
}

static cudaError_t cudaGraphAddKernelNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaKernelNodeParams* params) {
  // Before the graph lock, because copying the parameters needs the runtime's
  // lock and that one comes first everywhere (see kernel_param_sizes).
  RecordedLaunch w;
  if (const cudaError_t rc = fill_kernel_work(&w, params); rc != cudaSuccess) return rc;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !pNode) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeKernel, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaKernelNodeParams* params) {
  return traced_call("cudaGraphAddKernelNode", cudaGraphAddKernelNode_traced, pNode, graph, deps, numDeps, params);
}

static cudaError_t cudaGraphAddMemcpyNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaMemcpy3DParms* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !pNode) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  if (const cudaError_t rc = fill_memcpy_work(&w, params); rc != cudaSuccess) return rc;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeMemcpy, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaMemcpy3DParms* params) {
  return traced_call("cudaGraphAddMemcpyNode", cudaGraphAddMemcpyNode_traced, pNode, graph, deps, numDeps, params);
}

static cudaError_t cudaGraphAddMemcpyNode1D_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !pNode || !dst || !src) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  const cudaMemcpy3DParms p = linear_copy(dst, src, count, kind);
  if (const cudaError_t rc = fill_memcpy_work(&w, &p); rc != cudaSuccess) return rc;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeMemcpy, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  return traced_call("cudaGraphAddMemcpyNode1D", cudaGraphAddMemcpyNode1D_traced, pNode, graph, deps, numDeps, dst, src, count, kind);
}

static cudaError_t cudaGraphAddMemsetNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaMemsetParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !pNode) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  if (const cudaError_t rc = fill_memset_work(&w, params); rc != cudaSuccess) return rc;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeMemset, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaMemsetParams* params) {
  return traced_call("cudaGraphAddMemsetNode", cudaGraphAddMemsetNode_traced, pNode, graph, deps, numDeps, params);
}

static cudaError_t cudaGraphAddEmptyNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !pNode) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeEmpty, RecordedLaunch{}, pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps) {
  return traced_call("cudaGraphAddEmptyNode", cudaGraphAddEmptyNode_traced, pNode, graph, deps, numDeps);
}

// A child-graph node. The default (cudaGraphChildGraphOwnershipClone) takes the child's structure as it
// is now; Move (CUDA 13) takes the graph itself, which the node owns from then on: the handle
// the program holds stays valid as a view of it -- changes made through the handle are changes to the
// parent, cudaGraphDestroy refuses it, and it is gone when the parent is. Measured on an
// RTX 3060: a graph that is already some node's child can be neither cloned nor moved into another
// graph (cudaErrorNotSupported); moving a graph that owns memory is allowed, where cloning is not.
static cudaError_t add_child_graph_node(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                        size_t numDeps, cudaGraph_t childGraph, bool move) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  GraphRec* child = graph_from(childGraph);
  if (!g || !child || !pNode || g == child) return cudaErrorInvalidValue;
  if (owned_by_node(child)) return cudaErrorNotSupported;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  // A graph that owns memory cannot be cloned into another graph: the child is
  // taken by copy, and a copy of an allocation node would name an address the
  // original owns. CUDA documents the same restriction.
  if (!move && holds_graph_memory(*child)) return cudaErrorInvalidValue;
  // Nor can one with a conditional node; the card says cudaErrorNotSupported.
  if (holds_conditional(*child)) return cudaErrorNotSupported;
  if (move) {
    const auto it = g_graphs.find(static_cast<void*>(childGraph));
    if (it == g_graphs.end()) return cudaErrorNotSupported;   // a graph a capture is filling, say
    for (const auto& [origin, cap] : g_captures)
      if (cap->graph == child) return cudaErrorIllegalState;
    g->children.push_back(std::move(it->second));
    g_graphs.erase(it);
    g_borrowed_graphs[child] = child;
  } else {
    // Cloned now: CUDA takes the child's structure as it is at this moment.
    g->children.push_back(clone_graph(*child, nullptr));
  }
  GraphNodeRec* n = g->add(cudaGraphNodeTypeGraph, RecordedLaunch{}, pred);
  n->child = g->children.back().get();
  *pNode = reinterpret_cast<cudaGraphNode_t>(n);
  return cudaSuccess;
}

// For libcuda: cuGraphAddNode's child graph with CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE. Returns a cudaError_t.
extern "C" __attribute__((visibility("default"))) int vgpu_graph_add_moved_child_v1(
    void** node, void* graph, const void* const* deps, size_t num_deps, void* child) {
  return add_child_graph_node(reinterpret_cast<cudaGraphNode_t*>(node), static_cast<cudaGraph_t>(graph),
                              reinterpret_cast<const cudaGraphNode_t*>(const_cast<void**>(deps)), num_deps, static_cast<cudaGraph_t>(child), true);
}

static cudaError_t cudaGraphAddChildGraphNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaGraph_t childGraph) {
  return add_child_graph_node(pNode, graph, deps, numDeps, childGraph, false);
}

VGPU_EXPORT cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaGraph_t childGraph) {
  return traced_call("cudaGraphAddChildGraphNode", cudaGraphAddChildGraphNode_traced, pNode, graph, deps, numDeps, childGraph);
}

static cudaError_t graph_add_deps(cudaGraph_t graph, const cudaGraphNode_t* from,
                                 const cudaGraphNode_t* to, const GraphEdgeABI* edgeData,
                                 size_t numDeps) {
  const int cc = current_cc_major();
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || (numDeps && (!from || !to))) return cudaErrorInvalidValue;
  // All the edges are checked before any is added, so a list with one bad edge adds none (measured:
  // a call with a valid and an invalid edge leaves the graph as it was).
  std::vector<std::pair<GraphNodeRec*, GraphNodeRec*>> pairs;
  for (size_t i = 0; i < numDeps; ++i) {
    auto* f = reinterpret_cast<GraphNodeRec*>(from[i]);
    auto* t = reinterpret_cast<GraphNodeRec*>(to[i]);
    if (!f || !t || !g->holds(f) || !g->holds(t)) return cudaErrorInvalidValue;
    if (const cudaError_t e = check_edge(edge_of(edgeData, i), f->type, t->type, cc); e != cudaSuccess) return e;
    // `to` runs after `from`. A dependency that closes a cycle is refused,
    // because a graph with one could never be launched; so is one that is already there.
    if (reaches(f, t) || std::find(t->deps.begin(), t->deps.end(), f) != t->deps.end()) return cudaErrorInvalidValue;
    for (const auto& [pf, pt] : pairs)
      if (pf == f && pt == t) return cudaErrorInvalidValue;
    pairs.emplace_back(f, t);
  }
  for (size_t i = 0; i < pairs.size(); ++i) {
    auto* f = pairs[i].first;
    auto* t = pairs[i].second;
    t->deps.push_back(f);
    if (g->prof_id) graph_event(vgpu::profiling::Resource::GraphNodeDependencyCreated, g, nullptr, t, nullptr, 0, f);
    if (const EdgeData e = edge_of(edgeData, i); !e.is_default()) t->edge_from[f] = e;
  }
  return cudaSuccess;
}

// The data given for an edge to remove is not compared: measured on an RTX 3060, an edge goes
// whatever edge data names it, and one that is not there is cudaErrorInvalidValue.
static cudaError_t graph_remove_deps(cudaGraph_t graph, const cudaGraphNode_t* from,
                                    const cudaGraphNode_t* to, size_t numDeps) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || (numDeps && (!from || !to))) return cudaErrorInvalidValue;
  // Edges cannot be taken out of a graph that owns memory: the order an
  // allocation, its uses and its free run in is the whole reason it is safe.
  if (holds_graph_memory(*g)) return cudaErrorInvalidValue;
  for (size_t i = 0; i < numDeps; ++i) {
    auto* f = reinterpret_cast<GraphNodeRec*>(from[i]);
    auto* t = reinterpret_cast<GraphNodeRec*>(to[i]);
    if (!f || !t || !g->holds(f) || !g->holds(t)) return cudaErrorInvalidValue;
    const auto at = std::find(t->deps.begin(), t->deps.end(), f);
    if (at == t->deps.end()) return cudaErrorInvalidValue;   // not a dependency
    t->deps.erase(at);
    if (g->prof_id) graph_event(vgpu::profiling::Resource::GraphNodeDependencyDestroyStarting, g, nullptr, t, nullptr, 0, f);
    t->edge_from.erase(f);
  }
  return cudaSuccess;
}

static cudaError_t cudaGraphDestroyNode_traced(cudaGraphNode_t node) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  // The node's graph: a program's, or one lent out -- a conditional node's
  // body, or a graph being captured.
  GraphRec* g = nullptr;
  for (auto& [handle, owned] : g_graphs)
    if (owned->holds(n)) g = owned.get();
  for (auto& [handle, lent] : g_borrowed_graphs)
    if (!g && lent->holds(n)) g = lent;
  if (!g) return cudaErrorInvalidValue;
  // Nodes cannot be taken out of a graph that owns memory: removing the
  // allocation node or the free node would leave the other one alone.
  if (holds_graph_memory(*g)) return cudaErrorInvalidValue;
  for (auto& up : g->nodes) {
    up->deps.erase(std::remove(up->deps.begin(), up->deps.end(), n), up->deps.end());
    up->edge_from.erase(n);
  }
  for (auto& [s, sc] : g_stream_capture)
    if (sc.cap->graph == g) std::erase(sc.deps, n);
  // A conditional node's bodies go with it, and its handle decides nothing
  // now -- so instantiating the graph reports it unused, as on an RTX 3060.
  if (!n->cond.bodies.empty()) {
    if (const auto h = g_cond_handles.find(n->cond.handle); h != g_cond_handles.end()) h->second.used = false;
    for (GraphRec* body : n->cond.bodies) {
      forget_graph_tree(*body);
      g_borrowed_graphs.erase(body);
      std::erase_if(g->children, [&](const std::unique_ptr<GraphRec>& c) { return c.get() == body; });
    }
  }
  if (g->prof_id) {
    graph_event(vgpu::profiling::Resource::GraphNodeDestroyStarting, g, nullptr, n);
    vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(n));
  }
  std::erase_if(g->nodes, [&](const std::unique_ptr<GraphNodeRec>& up) { return up.get() == n; });
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphDestroyNode(cudaGraphNode_t node) {
  return traced_call("cudaGraphDestroyNode", cudaGraphDestroyNode_traced, node);
}

// ---- what a graph is, read back ----

static cudaError_t cudaGraphGetNodes_traced(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !numNodes) return cudaErrorInvalidValue;
  // With no array, the count is the answer; with one, it says how many fit.
  const size_t have = g->nodes.size();
  if (!nodes) {
    *numNodes = have;
    return cudaSuccess;
  }
  const size_t take = std::min(*numNodes, have);
  for (size_t i = 0; i < take; ++i)
    nodes[i] = reinterpret_cast<cudaGraphNode_t>(g->nodes[i].get());
  *numNodes = take;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
  return traced_call("cudaGraphGetNodes", cudaGraphGetNodes_traced, graph, nodes, numNodes);
}

static cudaError_t cudaGraphGetRootNodes_traced(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numRootNodes) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !numRootNodes) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> roots;
  for (const auto& up : g->nodes)
    if (up->deps.empty()) roots.push_back(up.get());
  if (!nodes) {
    *numRootNodes = roots.size();
    return cudaSuccess;
  }
  const size_t take = std::min(*numRootNodes, roots.size());
  for (size_t i = 0; i < take; ++i) nodes[i] = reinterpret_cast<cudaGraphNode_t>(roots[i]);
  *numRootNodes = take;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numRootNodes) {
  return traced_call("cudaGraphGetRootNodes", cudaGraphGetRootNodes_traced, graph, nodes, numRootNodes);
}

static cudaError_t graph_get_edges(cudaGraph_t graph, cudaGraphNode_t* from,
                                  cudaGraphNode_t* to, GraphEdgeABI* edgeData, size_t* numEdges) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g || !numEdges) return cudaErrorInvalidValue;
  std::vector<std::pair<GraphNodeRec*, GraphNodeRec*>> edges;
  for (const auto& up : g->nodes)
    for (GraphNodeRec* d : up->deps) edges.emplace_back(d, up.get());
  if (!from || !to) {
    *numEdges = edges.size();
    return cudaSuccess;
  }
  const size_t take = std::min(*numEdges, edges.size());
  for (size_t i = 0; i < take; ++i) {
    from[i] = reinterpret_cast<cudaGraphNode_t>(edges[i].first);
    to[i] = reinterpret_cast<cudaGraphNode_t>(edges[i].second);
    if (edgeData) put_edge(&edgeData[i], edge_into(*edges[i].second, edges[i].first));
  }
  *numEdges = take;
  return cudaSuccess;
}

static cudaError_t cudaGraphNodeGetType_traced(cudaGraphNode_t node, cudaGraphNodeType* type) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !type || !owner_of(n)) return cudaErrorInvalidValue;
  *type = n->type;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* type) {
  return traced_call("cudaGraphNodeGetType", cudaGraphNodeGetType_traced, node, type);
}

static cudaError_t node_get_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, GraphEdgeABI* edgeData,
                                 size_t* numDeps) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !numDeps) return cudaErrorInvalidValue;
  if (!deps) {
    *numDeps = n->deps.size();
    return cudaSuccess;
  }
  const size_t take = std::min(*numDeps, n->deps.size());
  for (size_t i = 0; i < take; ++i) {
    deps[i] = reinterpret_cast<cudaGraphNode_t>(n->deps[i]);
    if (edgeData) put_edge(&edgeData[i], edge_into(*n, n->deps[i]));
  }
  *numDeps = take;
  return cudaSuccess;
}

static cudaError_t node_get_dependents(cudaGraphNode_t node, cudaGraphNode_t* dependent,
                                      GraphEdgeABI* edgeData, size_t* numDependentNodes) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !numDependentNodes) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> after;
  if (GraphRec* g = owner_of(n))
    for (const auto& up : g->nodes)
      if (std::find(up->deps.begin(), up->deps.end(), n) != up->deps.end()) after.push_back(up.get());
  if (!dependent) {
    *numDependentNodes = after.size();
    return cudaSuccess;
  }
  const size_t take = std::min(*numDependentNodes, after.size());
  for (size_t i = 0; i < take; ++i) {
    dependent[i] = reinterpret_cast<cudaGraphNode_t>(after[i]);
    if (edgeData) put_edge(&edgeData[i], edge_into(*after[i], n));
  }
  *numDependentNodes = take;
  return cudaSuccess;
}


// A kernel node's launch attributes. Measured on an RTX 3060 (compute capability 8.6): a node that is
// not a kernel, or a missing value, is cudaErrorInvalidValue (the card crashes on a null value); the
// access policy window, cooperative, cluster scheduling policy preference, priority, memory
// synchronization domain, device-updatable and shared memory carveout attributes are taken and read back as
// set (zeros before); the cluster dimension is cudaErrorInvalidClusterSize; and the synchronization policy,
// the programmatic ones, the memory synchronization domain map, the preferred cluster dimension, the launch
// completion event and the NVLink scheduling hint are cudaErrorInvalidValue. From compute capability 9.0
// the cluster, programmatic and domain-map attributes are taken as well, from the documentation.
static bool kernel_attr_known(int id, int cc_major, cudaError_t* why) {
  switch (id) {
    case cudaLaunchAttributeAccessPolicyWindow:
    case cudaLaunchAttributeCooperative:
    case cudaLaunchAttributeClusterSchedulingPolicyPreference:
    case cudaLaunchAttributePriority:
    case cudaLaunchAttributeMemSyncDomain:
    case 13:   // cudaLaunchAttributeDeviceUpdatableKernelNode
    case 14:   // cudaLaunchAttributePreferredSharedMemoryCarveout
    case 16:
      return true;
    case cudaLaunchAttributeClusterDimension:
      if (cc_major >= 9) return true;
      *why = cudaErrorInvalidClusterSize;
      return false;
    case cudaLaunchAttributeProgrammaticStreamSerialization:
    case cudaLaunchAttributeMemSyncDomainMap:
      if (cc_major >= 9) return true;
      *why = cudaErrorInvalidValue;
      return false;
    default:
      *why = cudaErrorInvalidValue;
      return false;
  }
}
static cudaError_t cudaGraphKernelNodeSetAttribute_traced(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, const cudaKernelNodeAttrValue* value);
VGPU_EXPORT cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, const cudaKernelNodeAttrValue* value) {
  return traced_call("cudaGraphKernelNodeSetAttribute", cudaGraphKernelNodeSetAttribute_traced, hNode, attr, value);
}
static cudaError_t cudaGraphKernelNodeSetAttribute_traced(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr,
                                                        const cudaKernelNodeAttrValue* value) {
  const int id = enum_value(attr);
  const int cc = current_cc_major();
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(hNode);
  if (!n || !value || n->type != cudaGraphNodeTypeKernel || !owner_of(n)) return cudaErrorInvalidValue;
  cudaError_t why = cudaSuccess;
  if (!kernel_attr_known(id, cc, &why)) return why;
  std::memcpy(n->attrs[id].data(), value, sizeof *value);
  return cudaSuccess;
}
static cudaError_t cudaGraphKernelNodeGetAttribute_traced(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, cudaKernelNodeAttrValue* value_out);
VGPU_EXPORT cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr, cudaKernelNodeAttrValue* value_out) {
  return traced_call("cudaGraphKernelNodeGetAttribute", cudaGraphKernelNodeGetAttribute_traced, hNode, attr, value_out);
}
static cudaError_t cudaGraphKernelNodeGetAttribute_traced(cudaGraphNode_t hNode, cudaKernelNodeAttrID attr,
                                                        cudaKernelNodeAttrValue* value_out) {
  const int id = enum_value(attr);
  const int cc = current_cc_major();
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(hNode);
  if (!n || !value_out || n->type != cudaGraphNodeTypeKernel || !owner_of(n)) return cudaErrorInvalidValue;
  cudaError_t why = cudaSuccess;
  // Reading is more lenient than setting: the cluster dimension and the domain map read back as zeros
  // where they cannot be set.
  if (!kernel_attr_known(id, cc, &why) && id != cudaLaunchAttributeClusterDimension &&
      id != cudaLaunchAttributeMemSyncDomainMap)
    return cudaErrorInvalidValue;
  const auto it = n->attrs.find(id);
  if (it == n->attrs.end()) std::memset(value_out, 0, sizeof *value_out);
  else std::memcpy(value_out, it->second.data(), sizeof *value_out);
  return cudaSuccess;
}
static cudaError_t cudaGraphKernelNodeCopyAttributes_traced(cudaGraphNode_t hDst, cudaGraphNode_t hSrc);
VGPU_EXPORT cudaError_t cudaGraphKernelNodeCopyAttributes(cudaGraphNode_t hDst, cudaGraphNode_t hSrc) {
  return traced_call("cudaGraphKernelNodeCopyAttributes", cudaGraphKernelNodeCopyAttributes_traced, hDst, hSrc);
}
static cudaError_t cudaGraphKernelNodeCopyAttributes_traced(cudaGraphNode_t hDst, cudaGraphNode_t hSrc) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* dst = reinterpret_cast<GraphNodeRec*>(hDst);
  auto* src = reinterpret_cast<GraphNodeRec*>(hSrc);
  if (!dst || !src || dst->type != cudaGraphNodeTypeKernel || src->type != cudaGraphNodeTypeKernel) return cudaErrorInvalidValue;
  dst->attrs = src->attrs;
  return cudaSuccess;
}

static cudaError_t cudaGraphChildGraphNodeGetGraph_traced(cudaGraphNode_t node, cudaGraph_t* pGraph) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !pGraph || n->type != cudaGraphNodeTypeGraph || !n->child) return cudaErrorInvalidValue;
  // The node owns its child graph. What is handed out is a handle that can be
  // read like any other graph and not destroyed: the parent's node frees it.
  g_borrowed_graphs[n->child] = n->child;
  *pGraph = reinterpret_cast<cudaGraph_t>(n->child);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t node, cudaGraph_t* pGraph) {
  return traced_call("cudaGraphChildGraphNodeGetGraph", cudaGraphChildGraphNodeGetGraph_traced, node, pGraph);
}

// ---- parameters, read and changed ----

static cudaError_t cudaGraphKernelNodeGetParams_traced(cudaGraphNode_t node, cudaKernelNodeParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !params || n->type != cudaGraphNodeTypeKernel) return cudaErrorInvalidValue;
  params->func = const_cast<void*>(n->work.func);
  params->gridDim = n->work.grid;
  params->blockDim = n->work.block;
  params->sharedMemBytes = static_cast<unsigned>(n->work.shared);
  // The argument *values* live in the node; a caller reading them back gets
  // pointers into the node's own copies, which is what the driver does too.
  n->work.arg_ptrs.resize(n->work.arg_bytes.size());
  for (size_t i = 0; i < n->work.arg_bytes.size(); ++i)
    n->work.arg_ptrs[i] = n->work.arg_bytes[i].data();
  params->kernelParams = n->work.arg_ptrs.data();
  params->extra = nullptr;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node, cudaKernelNodeParams* params) {
  return traced_call("cudaGraphKernelNodeGetParams", cudaGraphKernelNodeGetParams_traced, node, params);
}

static cudaError_t cudaGraphKernelNodeSetParams_traced(cudaGraphNode_t node, const cudaKernelNodeParams* params) {
  RecordedLaunch w;   // the runtime's lock first, then the graph lock
  if (const cudaError_t rc = fill_kernel_work(&w, params); rc != cudaSuccess) return rc;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || n->type != cudaGraphNodeTypeKernel) return cudaErrorInvalidValue;
  // The kernel a node runs cannot change, only its arguments and shape.
  if (w.func != n->work.func) return cudaErrorInvalidValue;
  n->work = std::move(w);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const cudaKernelNodeParams* params) {
  return traced_call("cudaGraphKernelNodeSetParams", cudaGraphKernelNodeSetParams_traced, node, params);
}

static cudaError_t cudaGraphMemsetNodeGetParams_traced(cudaGraphNode_t node, cudaMemsetParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !params || n->type != cudaGraphNodeTypeMemset) return cudaErrorInvalidValue;
  *params = n->work.fill_params;   // as it was given: element size, width, pitch, rows
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphMemsetNodeGetParams(cudaGraphNode_t node, cudaMemsetParams* params) {
  return traced_call("cudaGraphMemsetNodeGetParams", cudaGraphMemsetNodeGetParams_traced, node, params);
}

static cudaError_t cudaGraphMemsetNodeSetParams_traced(cudaGraphNode_t node, const cudaMemsetParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || n->type != cudaGraphNodeTypeMemset) return cudaErrorInvalidValue;
  return fill_memset_work(&n->work, params);
}

VGPU_EXPORT cudaError_t cudaGraphMemsetNodeSetParams(cudaGraphNode_t node, const cudaMemsetParams* params) {
  return traced_call("cudaGraphMemsetNodeSetParams", cudaGraphMemsetNodeSetParams_traced, node, params);
}

static cudaError_t cudaGraphMemcpyNodeGetParams_traced(cudaGraphNode_t node, cudaMemcpy3DParms* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !params || n->type != cudaGraphNodeTypeMemcpy) return cudaErrorInvalidValue;
  *params = n->work.copy_params;   // as it was given, positions and pitches included
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphMemcpyNodeGetParams(cudaGraphNode_t node, cudaMemcpy3DParms* params) {
  return traced_call("cudaGraphMemcpyNodeGetParams", cudaGraphMemcpyNodeGetParams_traced, node, params);
}

static cudaError_t cudaGraphMemcpyNodeSetParams_traced(cudaGraphNode_t node, const cudaMemcpy3DParms* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || n->type != cudaGraphNodeTypeMemcpy) return cudaErrorInvalidValue;
  return fill_memcpy_work(&n->work, params);
}

VGPU_EXPORT cudaError_t cudaGraphMemcpyNodeSetParams(cudaGraphNode_t node, const cudaMemcpy3DParms* params) {
  return traced_call("cudaGraphMemcpyNodeSetParams", cudaGraphMemcpyNodeSetParams_traced, node, params);
}

static cudaError_t cudaGraphMemcpyNodeSetParams1D_traced(cudaGraphNode_t node, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !dst || !src || n->type != cudaGraphNodeTypeMemcpy) return cudaErrorInvalidValue;
  const cudaMemcpy3DParms p = linear_copy(dst, src, count, kind);
  return fill_memcpy_work(&n->work, &p);
}

VGPU_EXPORT cudaError_t cudaGraphMemcpyNodeSetParams1D(cudaGraphNode_t node, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  return traced_call("cudaGraphMemcpyNodeSetParams1D", cudaGraphMemcpyNodeSetParams1D_traced, node, dst, src, count, kind);
}

// ---- cloning, and updating an instantiated graph ----

static cudaError_t cudaGraphClone_traced(cudaGraph_t* pGraphClone, cudaGraph_t originalGraph) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* src = graph_from(originalGraph);
  if (!src || !pGraphClone) return cudaErrorInvalidValue;
  // A graph that owns memory cannot be cloned: the clone's allocation nodes
  // would name the original's addresses, and one of the two graphs would free
  // memory the other still uses. CUDA refuses it for the same reason.
  if (holds_graph_memory(*src)) return cudaErrorInvalidValue;
  if (holds_conditional(*src)) return cudaErrorNotSupported;   // as documented, and as the card says
  auto copy = clone_graph(*src, nullptr, 1);
  void* handle = copy.get();
  g_graphs[handle] = std::move(copy);
  *pGraphClone = static_cast<cudaGraph_t>(handle);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphClone(cudaGraph_t* pGraphClone, cudaGraph_t originalGraph) {
  return traced_call("cudaGraphClone", cudaGraphClone_traced, pGraphClone, originalGraph);
}

static cudaError_t cudaGraphNodeFindInClone_traced(cudaGraphNode_t* pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* clone = graph_from(clonedGraph);
  auto* original = reinterpret_cast<GraphNodeRec*>(originalNode);
  if (!clone || !original || !pNode) return cudaErrorInvalidValue;
  // A clone keeps its nodes in the order the original had them, so the node at
  // the same position is the same node.
  for (auto& [handle, g] : g_graphs) {
    if (!g->holds(original)) continue;
    for (size_t i = 0; i < g->nodes.size(); ++i)
      if (g->nodes[i].get() == original) {
        if (i >= clone->nodes.size()) return cudaErrorInvalidValue;
        *pNode = reinterpret_cast<cudaGraphNode_t>(clone->nodes[i].get());
        return cudaSuccess;
      }
  }
  return cudaErrorInvalidValue;
}

VGPU_EXPORT cudaError_t cudaGraphNodeFindInClone(cudaGraphNode_t* pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
  return traced_call("cudaGraphNodeFindInClone", cudaGraphNodeFindInClone_traced, pNode, originalNode, clonedGraph);
}

// An instantiated graph can take new parameters without being built again, as
// long as the shape it was built from has not changed. That is the whole point
// of the call: a framework re-uses one executable graph with new pointers.
static cudaError_t cudaGraphExecUpdate_traced(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo* info) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  if (info) std::memset(info, 0, sizeof *info);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  GraphRec* want = graph_from(graph);
  if (it == g_graph_execs.end() || !want) return cudaErrorInvalidValue;
  GraphRec& have = *it->second;
  // Conditional nodes are not updated in place here: their bodies would have
  // to be compared and taken over too. Refused, as an update of what an
  // implementation does not support is documented to be.
  if (holds_conditional(have) || holds_conditional(*want)) {
    if (info) info->result = cudaGraphExecUpdateErrorNotSupported;
    return cudaErrorGraphExecUpdateFailure;
  }
  // Same shape means the same nodes in the same order depending on the same
  // ones. Counting nodes and edges was not enough: a graph rewired between two
  // nodes has the same counts, and taking its parameters would have run the old
  // wiring with the new work and reported success.
  if (!same_topology(have, *want)) {
    if (info) info->result = cudaGraphExecUpdateErrorTopologyChanged;
    return cudaErrorGraphExecUpdateFailure;
  }
  if (const GraphNodeRec* n = changed_function(have, *want)) {
    if (info) {
      info->result = cudaGraphExecUpdateErrorFunctionChanged;
      info->errorNode = reinterpret_cast<cudaGraphNode_t>(const_cast<GraphNodeRec*>(n));
    }
    return cudaErrorGraphExecUpdateFailure;
  }
  copy_params(have, *want);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo* info) {
  return traced_call("cudaGraphExecUpdate", cudaGraphExecUpdate_traced, exec, graph, info);
}

static cudaError_t cudaGraphExecKernelNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaKernelNodeParams* params) {
  RecordedLaunch w;   // the runtime's lock first, then the graph lock
  if (const cudaError_t rc = fill_kernel_work(&w, params); rc != cudaSuccess) return rc;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  if (it == g_graph_execs.end()) return cudaErrorInvalidValue;
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (!original) return cudaErrorInvalidValue;
  // The node named is the one in the graph that was instantiated; the
  // executable graph holds its own copy at the same position.
  for (auto& [handle, g] : g_graphs) {
    if (!g->holds(original)) continue;
    for (size_t i = 0; i < g->nodes.size(); ++i) {
      if (g->nodes[i].get() != original) continue;
      if (i >= it->second->nodes.size()) return cudaErrorInvalidValue;
      GraphNodeRec* target = it->second->nodes[i].get();
      if (target->type != cudaGraphNodeTypeKernel) return cudaErrorInvalidValue;
      if (w.func != target->work.func) return cudaErrorInvalidValue;
      target->work = std::move(w);
      graph_event(vgpu::profiling::Resource::GraphNodeSetParams, nullptr, g.get(), target, original, 0, nullptr,
                  it->second.get());
      return cudaSuccess;
    }
  }
  return cudaErrorInvalidValue;
}

VGPU_EXPORT cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaKernelNodeParams* params) {
  return traced_call("cudaGraphExecKernelNodeSetParams", cudaGraphExecKernelNodeSetParams_traced, exec, node, params);
}


/* ---- host functions, events, and a node switched off -------------------------
 *
 * The node types a launch can run that the explicit API could not build. A host
 * node runs a function on the CPU when the graph reaches it, which is how a
 * program folds its own bookkeeping into a graph instead of breaking the graph
 * in half around it. An event record node records an event and an event wait
 * node waits for one, so a graph can be timed and can be joined with work
 * outside it.
 *
 * Switching a node off is the other half of reusing an instantiated graph: a
 * program that wants one step skipped this launch disables it rather than
 * rebuilding and re-instantiating the graph around it.
 */

static cudaError_t cudaGraphAddHostNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaHostNodeParams* params) {
  if (!pNode || !params || !params->fn) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  w.kind = RecordedLaunch::Kind::Host;
  w.host_fn = params->fn;
  w.host_user = params->userData;
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(cudaGraphNodeTypeHost, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, const cudaHostNodeParams* params) {
  return traced_call("cudaGraphAddHostNode", cudaGraphAddHostNode_traced, pNode, graph, deps, numDeps, params);
}

// For libcuda: a node of the explicit-graph driver API (cuGraphAddKernelNode, cuGraphAddMemcpyNode,
// cuGraphAddMemsetNode) is a node of that type whose launch is the closure `op`, which holds the driver's
// own parameters. `shape` is the launch shape of a kernel node (grid x y z, block x y z, shared bytes), or
// null. Returns a cudaError_t.
extern "C" __attribute__((visibility("default"))) int vgpu_graph_add_closure_node_v1(
    void* graph, int node_type, const void* const* deps, size_t num_deps, const std::function<void()>* op,
    const unsigned* shape, void** node) {
  if (!node || !op) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(static_cast<cudaGraph_t>(graph));
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, reinterpret_cast<const cudaGraphNode_t*>(const_cast<void**>(deps)), num_deps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  w.kind = RecordedLaunch::Kind::Host;
  w.host_op = *op;
  if (shape) {
    w.grid = dim3(shape[0], shape[1], shape[2]);
    w.block = dim3(shape[3], shape[4], shape[5]);
    w.shared = shape[6];
  }
  *node = g->add(static_cast<cudaGraphNodeType>(node_type), std::move(w), pred);
  return cudaSuccess;
}

// Replaces what a closure node runs (cuGraphKernelNodeSetParams and the like).
extern "C" __attribute__((visibility("default"))) int vgpu_graph_set_closure_v1(void* node, const std::function<void()>* op,
                                                                                const unsigned* shape) {
  if (!node || !op) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = static_cast<GraphNodeRec*>(node);
  if (!n->work.host_op) return cudaErrorInvalidValue;
  n->work.host_op = *op;
  if (shape) {
    n->work.grid = dim3(shape[0], shape[1], shape[2]);
    n->work.block = dim3(shape[3], shape[4], shape[5]);
    n->work.shared = shape[6];
  }
  return cudaSuccess;
}

// The same on an instantiated graph, for the node `node` of the graph it was made from.
extern "C" __attribute__((visibility("default"))) int vgpu_graph_exec_set_closure_v1(void* exec, void* node,
                                                                                      const std::function<void()>* op) {
  if (!exec || !node || !op) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(exec);
  if (it == g_graph_execs.end()) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, static_cast<GraphNodeRec*>(node));
  if (!target || !target->work.host_op) return cudaErrorInvalidValue;
  target->work.host_op = *op;
  return cudaSuccess;
}

static cudaError_t cudaGraphHostNodeGetParams_traced(cudaGraphNode_t node, cudaHostNodeParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !params || n->type != cudaGraphNodeTypeHost) return cudaErrorInvalidValue;
  params->fn = n->work.host_fn;
  params->userData = n->work.host_user;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphHostNodeGetParams(cudaGraphNode_t node, cudaHostNodeParams* params) {
  return traced_call("cudaGraphHostNodeGetParams", cudaGraphHostNodeGetParams_traced, node, params);
}

static cudaError_t cudaGraphHostNodeSetParams_traced(cudaGraphNode_t node, const cudaHostNodeParams* params) {
  if (!params || !params->fn) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || n->type != cudaGraphNodeTypeHost) return cudaErrorInvalidValue;
  n->work.host_fn = params->fn;
  n->work.host_user = params->userData;
  n->work.host_op = nullptr;   // a captured library's closure is replaced, not kept beside it
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphHostNodeSetParams(cudaGraphNode_t node, const cudaHostNodeParams* params) {
  return traced_call("cudaGraphHostNodeSetParams", cudaGraphHostNodeSetParams_traced, node, params);
}

static cudaError_t cudaGraphAddEventRecordNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaEvent_t event) {
  if (!pNode || !event) return cudaErrorInvalidValue;
  if (!event_exists(event)) return cudaErrorInvalidResourceHandle;   // before the graph lock
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  w.event = event;
  *pNode = reinterpret_cast<cudaGraphNode_t>(
      g->add(cudaGraphNodeTypeEventRecord, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddEventRecordNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaEvent_t event) {
  return traced_call("cudaGraphAddEventRecordNode", cudaGraphAddEventRecordNode_traced, pNode, graph, deps, numDeps, event);
}

static cudaError_t cudaGraphAddEventWaitNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaEvent_t event) {
  if (!pNode || !event) return cudaErrorInvalidValue;
  if (!event_exists(event)) return cudaErrorInvalidResourceHandle;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  w.event = event;
  *pNode = reinterpret_cast<cudaGraphNode_t>(
      g->add(cudaGraphNodeTypeWaitEvent, std::move(w), pred));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddEventWaitNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaEvent_t event) {
  return traced_call("cudaGraphAddEventWaitNode", cudaGraphAddEventWaitNode_traced, pNode, graph, deps, numDeps, event);
}

namespace {
// Both event node types answer the same two calls, one per type.
cudaError_t event_node_get(cudaGraphNode_t node, cudaEvent_t* out, cudaGraphNodeType want) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !out || n->type != want) return cudaErrorInvalidValue;
  *out = n->work.event;
  return cudaSuccess;
}
cudaError_t event_node_set(cudaGraphNode_t node, cudaEvent_t event, cudaGraphNodeType want) {
  if (!event) return cudaErrorInvalidValue;
  if (!event_exists(event)) return cudaErrorInvalidResourceHandle;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || n->type != want) return cudaErrorInvalidValue;
  n->work.event = event;
  return cudaSuccess;
}
}  // namespace

static cudaError_t cudaGraphEventRecordNodeGetEvent_traced(cudaGraphNode_t node, cudaEvent_t* out) {
  return event_node_get(node, out, cudaGraphNodeTypeEventRecord);
}

VGPU_EXPORT cudaError_t cudaGraphEventRecordNodeGetEvent(cudaGraphNode_t node, cudaEvent_t* out) {
  return traced_call("cudaGraphEventRecordNodeGetEvent", cudaGraphEventRecordNodeGetEvent_traced, node, out);
}
static cudaError_t cudaGraphEventRecordNodeSetEvent_traced(cudaGraphNode_t node, cudaEvent_t event) {
  return event_node_set(node, event, cudaGraphNodeTypeEventRecord);
}

VGPU_EXPORT cudaError_t cudaGraphEventRecordNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  return traced_call("cudaGraphEventRecordNodeSetEvent", cudaGraphEventRecordNodeSetEvent_traced, node, event);
}
static cudaError_t cudaGraphEventWaitNodeGetEvent_traced(cudaGraphNode_t node, cudaEvent_t* out) {
  return event_node_get(node, out, cudaGraphNodeTypeWaitEvent);
}

VGPU_EXPORT cudaError_t cudaGraphEventWaitNodeGetEvent(cudaGraphNode_t node, cudaEvent_t* out) {
  return traced_call("cudaGraphEventWaitNodeGetEvent", cudaGraphEventWaitNodeGetEvent_traced, node, out);
}
static cudaError_t cudaGraphEventWaitNodeSetEvent_traced(cudaGraphNode_t node, cudaEvent_t event) {
  return event_node_set(node, event, cudaGraphNodeTypeWaitEvent);
}

VGPU_EXPORT cudaError_t cudaGraphEventWaitNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  return traced_call("cudaGraphEventWaitNodeSetEvent", cudaGraphEventWaitNodeSetEvent_traced, node, event);
}

static cudaError_t cudaGraphNodeSetEnabled_traced(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int isEnabled) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  // Kernel, memset and memcpy nodes only, which is what CUDA documents: those
  // are the ones an empty node can stand in for without changing what the rest
  // of the graph sees.
  if (original->type != cudaGraphNodeTypeKernel && original->type != cudaGraphNodeTypeMemset &&
      original->type != cudaGraphNodeTypeMemcpy)
    return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target) return cudaErrorInvalidValue;
  target->enabled = isEnabled != 0;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphNodeSetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int isEnabled) {
  return traced_call("cudaGraphNodeSetEnabled", cudaGraphNodeSetEnabled_traced, exec, node, isEnabled);
}

static cudaError_t cudaGraphNodeGetEnabled_traced(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int* isEnabled) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original || !isEnabled) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target) return cudaErrorInvalidValue;
  *isEnabled = target->enabled ? 1u : 0u;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphNodeGetEnabled(cudaGraphExec_t exec, cudaGraphNode_t node, unsigned int* isEnabled) {
  return traced_call("cudaGraphNodeGetEnabled", cudaGraphNodeGetEnabled_traced, exec, node, isEnabled);
}

// New parameters for one node of an instantiated graph, without going back to
// the graph it came from. Each call names the node in the original graph and
// leaves that node alone, as documented: only the executable copy changes.
static cudaError_t cudaGraphExecMemsetNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemsetParams* params) {
  if (!params) return cudaErrorInvalidValue;
  // A 2D fill, before and after, is refused here as invalid rather than
  // unsupported: this call documents that both operands must be 1D.
  if (params->height > 1 || params->width == 0) return cudaErrorInvalidValue;
  RecordedLaunch w;
  if (fill_memset_work(&w, params) != cudaSuccess) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeMemset) return cudaErrorInvalidValue;
  if (target->work.height > 1) return cudaErrorInvalidValue;   // the original was 2D
  target->work = std::move(w);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecMemsetNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemsetParams* params) {
  return traced_call("cudaGraphExecMemsetNodeSetParams", cudaGraphExecMemsetNodeSetParams_traced, exec, node, params);
}

static cudaError_t cudaGraphExecMemcpyNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemcpy3DParms* params) {
  RecordedLaunch w;
  if (fill_memcpy_work(&w, params) != cudaSuccess) return cudaErrorInvalidValue;
  // Both the operands it was instantiated with and the new ones have to be 1D,
  // as this call documents; a shape changes on the graph, not here.
  if (w.height > 1 || w.depth > 1) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeMemcpy) return cudaErrorInvalidValue;
  if (target->work.height > 1 || target->work.depth > 1) return cudaErrorInvalidValue;
  target->work = std::move(w);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaMemcpy3DParms* params) {
  return traced_call("cudaGraphExecMemcpyNodeSetParams", cudaGraphExecMemcpyNodeSetParams_traced, exec, node, params);
}

static cudaError_t cudaGraphExecMemcpyNodeSetParams1D_traced(cudaGraphExec_t exec, cudaGraphNode_t node, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (!dst || !src || count == 0) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeMemcpy) return cudaErrorInvalidValue;
  if (target->work.height > 1 || target->work.depth > 1) return cudaErrorInvalidValue;
  const cudaMemcpy3DParms p = linear_copy(dst, src, count, kind);
  return fill_memcpy_work(&target->work, &p);
}

VGPU_EXPORT cudaError_t cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t exec, cudaGraphNode_t node, void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  return traced_call("cudaGraphExecMemcpyNodeSetParams1D", cudaGraphExecMemcpyNodeSetParams1D_traced, exec, node, dst, src, count, kind);
}


/* ---- external memory and semaphores ---------------------------------------------------------
 *
 * Memory and semaphores another API (Vulkan, Direct3D, NvSciBuf) made, imported by the handle that API
 * exports. Nothing here exports one, so no import can succeed: the card's answers are given. Measured
 * on an RTX 3060 (driver 13.2, under WSL, which has no opaque file descriptor interop):
 *   - a missing argument, a type that is none of the enumerators, a non-zero flags field and an
 *     external memory of size 0 are cudaErrorInvalidValue;
 *   - importing semaphores of the file descriptor, timeline, Win32, keyed-mutex and NvSci types, and
 *     memory of the opaque file descriptor type, is cudaErrorNotSupported (whatever the descriptor);
 *     external memory of any other type is cudaErrorInvalidValue;
 *   - signalling or waiting on a count of 0, or with a missing array, is cudaErrorInvalidValue.
 * The card crashes on a handle it did not make; a handle here that was never made is
 * cudaErrorInvalidResourceHandle. A graph can still hold external semaphore nodes (they are nodes with
 * parameters, and the card takes null handles in them): they launch only when they name no semaphore.
 * Nothing of this was checked against an import that works, which needs a Vulkan or Direct3D
 * allocation to import from.
 */
static void external_interop_note(const char* api) {
  static std::atomic<bool> said{false};
  if (!quiet() && !said.exchange(true))
    std::fprintf(stderr, "[vgpu] %s: nothing can be imported here -- external memory and semaphores come from "
                         "Vulkan, Direct3D or NvSciBuf, which this machine does not have\n", api);
}

static cudaError_t cudaImportExternalMemory_traced(cudaExternalMemory_t* extMem_out, const cudaExternalMemoryHandleDesc* memHandleDesc);
VGPU_EXPORT cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* extMem_out, const cudaExternalMemoryHandleDesc* memHandleDesc) {
  return traced_call("cudaImportExternalMemory", cudaImportExternalMemory_traced, extMem_out, memHandleDesc);
}
static cudaError_t cudaImportExternalMemory_traced(cudaExternalMemory_t* extMem_out,
                                                 const cudaExternalMemoryHandleDesc* memHandleDesc) {
  return guard("cudaImportExternalMemory", [&](State&) -> cudaError_t {
    if (!extMem_out || !memHandleDesc || memHandleDesc->size == 0) return cudaErrorInvalidValue;
    if (enum_value(memHandleDesc->type) != cudaExternalMemoryHandleTypeOpaqueFd) return cudaErrorInvalidValue;
    external_interop_note("cudaImportExternalMemory");
    return vgpu::platform::native_linux() ? cudaErrorUnknown : cudaErrorNotSupported;
  });
}
static cudaError_t cudaExternalMemoryGetMappedBuffer_traced(void** devPtr, cudaExternalMemory_t extMem, const cudaExternalMemoryBufferDesc* bufferDesc);
VGPU_EXPORT cudaError_t cudaExternalMemoryGetMappedBuffer(void** devPtr, cudaExternalMemory_t extMem, const cudaExternalMemoryBufferDesc* bufferDesc) {
  return traced_call("cudaExternalMemoryGetMappedBuffer", cudaExternalMemoryGetMappedBuffer_traced, devPtr, extMem, bufferDesc);
}
static cudaError_t cudaExternalMemoryGetMappedBuffer_traced(void** devPtr, cudaExternalMemory_t extMem,
                                                          const cudaExternalMemoryBufferDesc* bufferDesc) {
  return guard("cudaExternalMemoryGetMappedBuffer", [&](State&) -> cudaError_t {
    if (!devPtr || !extMem || !bufferDesc) return cudaErrorInvalidValue;
    return cudaErrorInvalidResourceHandle;   // none was imported
  });
}
static cudaError_t cudaExternalMemoryGetMappedMipmappedArray_traced(cudaMipmappedArray_t* mipmap, cudaExternalMemory_t extMem, const cudaExternalMemoryMipmappedArrayDesc* mipmapDesc);
VGPU_EXPORT cudaError_t cudaExternalMemoryGetMappedMipmappedArray(cudaMipmappedArray_t* mipmap, cudaExternalMemory_t extMem, const cudaExternalMemoryMipmappedArrayDesc* mipmapDesc) {
  return traced_call("cudaExternalMemoryGetMappedMipmappedArray", cudaExternalMemoryGetMappedMipmappedArray_traced, mipmap, extMem, mipmapDesc);
}
static cudaError_t cudaExternalMemoryGetMappedMipmappedArray_traced(cudaMipmappedArray_t* mipmap,
                                                                  cudaExternalMemory_t extMem,
                                                                  const cudaExternalMemoryMipmappedArrayDesc* mipmapDesc) {
  return guard("cudaExternalMemoryGetMappedMipmappedArray", [&](State&) -> cudaError_t {
    // The format is looked at before the handle, as the card does: a descriptor with no channels is
    // cudaErrorInvalidChannelDescriptor.
    if (mipmapDesc) {
      const cudaChannelFormatDesc& f = mipmapDesc->formatDesc;
      if (f.x + f.y + f.z + f.w == 0) return cudaErrorInvalidChannelDescriptor;
    }
    if (!mipmap || !extMem || !mipmapDesc) return cudaErrorInvalidValue;
    return cudaErrorInvalidResourceHandle;
  });
}
static cudaError_t cudaDestroyExternalMemory_traced(cudaExternalMemory_t extMem);
VGPU_EXPORT cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t extMem) {
  return traced_call("cudaDestroyExternalMemory", cudaDestroyExternalMemory_traced, extMem);
}
static cudaError_t cudaDestroyExternalMemory_traced(cudaExternalMemory_t extMem) {
  return guard("cudaDestroyExternalMemory", [&](State&) -> cudaError_t {
    return extMem ? cudaErrorInvalidResourceHandle : cudaErrorInvalidValue;
  });
}

static cudaError_t cudaImportExternalSemaphore_traced(cudaExternalSemaphore_t* extSem_out, const cudaExternalSemaphoreHandleDesc* semHandleDesc);
VGPU_EXPORT cudaError_t cudaImportExternalSemaphore(cudaExternalSemaphore_t* extSem_out, const cudaExternalSemaphoreHandleDesc* semHandleDesc) {
  return traced_call("cudaImportExternalSemaphore", cudaImportExternalSemaphore_traced, extSem_out, semHandleDesc);
}
static cudaError_t cudaImportExternalSemaphore_traced(cudaExternalSemaphore_t* extSem_out,
                                                    const cudaExternalSemaphoreHandleDesc* semHandleDesc) {
  return guard("cudaImportExternalSemaphore", [&](State&) -> cudaError_t {
    if (!extSem_out || !semHandleDesc) return cudaErrorInvalidValue;
    const int type = enum_value(semHandleDesc->type);
    // The enumerators are 1 (opaque file descriptor) to 10 (timeline semaphore, Win32).
    if (type < 1 || type > 10 || semHandleDesc->flags != 0) return cudaErrorInvalidValue;
    external_interop_note("cudaImportExternalSemaphore");
    return vgpu::platform::native_linux() ? cudaErrorUnknown : cudaErrorNotSupported;
  });
}
static cudaError_t external_semaphores_async(const char* api, const cudaExternalSemaphore_t* extSemArray,
                                             const void* paramsArray, unsigned int numExtSems, cudaStream_t stream) {
  (void)stream;
  return guard(api, [&](State&) -> cudaError_t {
    if (!extSemArray || !paramsArray || numExtSems == 0) return cudaErrorInvalidValue;
    return cudaErrorInvalidResourceHandle;   // none was imported
  });
}
static cudaError_t cudaSignalExternalSemaphoresAsync_traced(const cudaExternalSemaphore_t* extSemArray, const cudaExternalSemaphoreSignalParams* paramsArray, unsigned int numExtSems, cudaStream_t stream);
VGPU_EXPORT cudaError_t cudaSignalExternalSemaphoresAsync(const cudaExternalSemaphore_t* extSemArray, const cudaExternalSemaphoreSignalParams* paramsArray, unsigned int numExtSems, cudaStream_t stream) {
  return traced_call("cudaSignalExternalSemaphoresAsync", cudaSignalExternalSemaphoresAsync_traced, extSemArray, paramsArray, numExtSems, stream);
}
static cudaError_t cudaSignalExternalSemaphoresAsync_traced(const cudaExternalSemaphore_t* extSemArray,
                                                          const cudaExternalSemaphoreSignalParams* paramsArray,
                                                          unsigned int numExtSems, cudaStream_t stream) {
  // On a capturing stream the call would become a node; there is nothing it could name.
  (void)capture_active(stream);
  return external_semaphores_async("cudaSignalExternalSemaphoresAsync", extSemArray, paramsArray, numExtSems, stream);
}
static cudaError_t cudaWaitExternalSemaphoresAsync_traced(const cudaExternalSemaphore_t* extSemArray, const cudaExternalSemaphoreWaitParams* paramsArray, unsigned int numExtSems, cudaStream_t stream);
VGPU_EXPORT cudaError_t cudaWaitExternalSemaphoresAsync(const cudaExternalSemaphore_t* extSemArray, const cudaExternalSemaphoreWaitParams* paramsArray, unsigned int numExtSems, cudaStream_t stream) {
  return traced_call("cudaWaitExternalSemaphoresAsync", cudaWaitExternalSemaphoresAsync_traced, extSemArray, paramsArray, numExtSems, stream);
}
static cudaError_t cudaWaitExternalSemaphoresAsync_traced(const cudaExternalSemaphore_t* extSemArray,
                                                        const cudaExternalSemaphoreWaitParams* paramsArray,
                                                        unsigned int numExtSems, cudaStream_t stream) {
  (void)capture_active(stream);
  return external_semaphores_async("cudaWaitExternalSemaphoresAsync", extSemArray, paramsArray, numExtSems, stream);
}
static cudaError_t cudaDestroyExternalSemaphore_traced(cudaExternalSemaphore_t extSem);
VGPU_EXPORT cudaError_t cudaDestroyExternalSemaphore(cudaExternalSemaphore_t extSem) {
  return traced_call("cudaDestroyExternalSemaphore", cudaDestroyExternalSemaphore_traced, extSem);
}
static cudaError_t cudaDestroyExternalSemaphore_traced(cudaExternalSemaphore_t extSem) {
  return guard("cudaDestroyExternalSemaphore", [&](State&) -> cudaError_t {
    return extSem ? cudaErrorInvalidResourceHandle : cudaErrorInvalidValue;
  });
}

// GPUDirect RDMA is not there (cudaDevAttrGPUDirectRDMASupported is 0), which the card answers with
// cudaErrorNotSupported.
static cudaError_t cudaDeviceFlushGPUDirectRDMAWrites_traced(cudaFlushGPUDirectRDMAWritesTarget target, cudaFlushGPUDirectRDMAWritesScope scope);
VGPU_EXPORT cudaError_t cudaDeviceFlushGPUDirectRDMAWrites(cudaFlushGPUDirectRDMAWritesTarget target, cudaFlushGPUDirectRDMAWritesScope scope) {
  return traced_call("cudaDeviceFlushGPUDirectRDMAWrites", cudaDeviceFlushGPUDirectRDMAWrites_traced, target, scope);
}
static cudaError_t cudaDeviceFlushGPUDirectRDMAWrites_traced(cudaFlushGPUDirectRDMAWritesTarget target,
                                                           cudaFlushGPUDirectRDMAWritesScope scope) {
  (void)target; (void)scope;
  return guard("cudaDeviceFlushGPUDirectRDMAWrites", [&](State&) -> cudaError_t {
    return vgpu::platform::native_linux() ? cudaSuccess : cudaErrorNotSupported;
  });
}

// External semaphore nodes: the arrays are copied in, and handed back from the node's own storage as the
// card hands them back (the pointers differ from the caller's, the contents do not).
namespace {
template <class NodeParams, class Params>
cudaError_t add_ext_sem_node(cudaGraphNodeType type, cudaGraphNode_t* pNode, cudaGraph_t graph,
                             const cudaGraphNode_t* deps, size_t numDeps, const NodeParams* np) {
  if (!pNode || !np || (np->numExtSems && (!np->extSemArray || !np->paramsArray))) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  RecordedLaunch w;
  w.ext_sems.assign(np->extSemArray, np->extSemArray + np->numExtSems);
  w.ext_params.resize(sizeof(Params) * np->numExtSems);
  if (np->numExtSems) std::memcpy(w.ext_params.data(), np->paramsArray, w.ext_params.size());
  *pNode = reinterpret_cast<cudaGraphNode_t>(g->add(type, std::move(w), pred));
  return cudaSuccess;
}
template <class NodeParams, class Params>
cudaError_t get_ext_sem_node(cudaGraphNodeType type, cudaGraphNode_t node, NodeParams* out) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !out || n->type != type || !owner_of(n)) return cudaErrorInvalidValue;
  out->extSemArray = n->work.ext_sems.data();
  out->paramsArray = reinterpret_cast<const Params*>(n->work.ext_params.data());
  out->numExtSems = static_cast<unsigned>(n->work.ext_sems.size());
  return cudaSuccess;
}
template <class NodeParams, class Params>
cudaError_t set_ext_sem_node(cudaGraphNodeType type, GraphNodeRec* n, const NodeParams* np) {
  if (!n || !np || n->type != type || (np->numExtSems && (!np->extSemArray || !np->paramsArray)))
    return cudaErrorInvalidValue;
  n->work.ext_sems.assign(np->extSemArray, np->extSemArray + np->numExtSems);
  n->work.ext_params.resize(sizeof(Params) * np->numExtSems);
  if (np->numExtSems) std::memcpy(n->work.ext_params.data(), np->paramsArray, n->work.ext_params.size());
  return cudaSuccess;
}
}  // namespace
static cudaError_t cudaGraphAddExternalSemaphoresSignalNode_traced(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies, const cudaExternalSemaphoreSignalNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphAddExternalSemaphoresSignalNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies, const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  return traced_call("cudaGraphAddExternalSemaphoresSignalNode", cudaGraphAddExternalSemaphoresSignalNode_traced, pGraphNode, graph, pDependencies, numDependencies, nodeParams);
}
static cudaError_t cudaGraphAddExternalSemaphoresSignalNode_traced(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                                 const cudaGraphNode_t* pDependencies,
                                                                 size_t numDependencies,
                                                                 const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  return add_ext_sem_node<cudaExternalSemaphoreSignalNodeParams, cudaExternalSemaphoreSignalParams>(
      cudaGraphNodeTypeExtSemaphoreSignal, pGraphNode, graph, pDependencies, numDependencies, nodeParams);
}
static cudaError_t cudaGraphAddExternalSemaphoresWaitNode_traced(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies, const cudaExternalSemaphoreWaitNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphAddExternalSemaphoresWaitNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies, const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  return traced_call("cudaGraphAddExternalSemaphoresWaitNode", cudaGraphAddExternalSemaphoresWaitNode_traced, pGraphNode, graph, pDependencies, numDependencies, nodeParams);
}
static cudaError_t cudaGraphAddExternalSemaphoresWaitNode_traced(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                               const cudaGraphNode_t* pDependencies,
                                                               size_t numDependencies,
                                                               const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  return add_ext_sem_node<cudaExternalSemaphoreWaitNodeParams, cudaExternalSemaphoreWaitParams>(
      cudaGraphNodeTypeExtSemaphoreWait, pGraphNode, graph, pDependencies, numDependencies, nodeParams);
}
static cudaError_t cudaGraphExternalSemaphoresSignalNodeGetParams_traced(cudaGraphNode_t hNode, cudaExternalSemaphoreSignalNodeParams* params_out);
VGPU_EXPORT cudaError_t cudaGraphExternalSemaphoresSignalNodeGetParams(cudaGraphNode_t hNode, cudaExternalSemaphoreSignalNodeParams* params_out) {
  return traced_call("cudaGraphExternalSemaphoresSignalNodeGetParams", cudaGraphExternalSemaphoresSignalNodeGetParams_traced, hNode, params_out);
}
static cudaError_t cudaGraphExternalSemaphoresSignalNodeGetParams_traced(cudaGraphNode_t hNode,
                                                                       cudaExternalSemaphoreSignalNodeParams* params_out) {
  return get_ext_sem_node<cudaExternalSemaphoreSignalNodeParams, cudaExternalSemaphoreSignalParams>(
      cudaGraphNodeTypeExtSemaphoreSignal, hNode, params_out);
}
static cudaError_t cudaGraphExternalSemaphoresWaitNodeGetParams_traced(cudaGraphNode_t hNode, cudaExternalSemaphoreWaitNodeParams* params_out);
VGPU_EXPORT cudaError_t cudaGraphExternalSemaphoresWaitNodeGetParams(cudaGraphNode_t hNode, cudaExternalSemaphoreWaitNodeParams* params_out) {
  return traced_call("cudaGraphExternalSemaphoresWaitNodeGetParams", cudaGraphExternalSemaphoresWaitNodeGetParams_traced, hNode, params_out);
}
static cudaError_t cudaGraphExternalSemaphoresWaitNodeGetParams_traced(cudaGraphNode_t hNode,
                                                                     cudaExternalSemaphoreWaitNodeParams* params_out) {
  return get_ext_sem_node<cudaExternalSemaphoreWaitNodeParams, cudaExternalSemaphoreWaitParams>(
      cudaGraphNodeTypeExtSemaphoreWait, hNode, params_out);
}
static cudaError_t cudaGraphExternalSemaphoresSignalNodeSetParams_traced(cudaGraphNode_t hNode, const cudaExternalSemaphoreSignalNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphExternalSemaphoresSignalNodeSetParams(cudaGraphNode_t hNode, const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  return traced_call("cudaGraphExternalSemaphoresSignalNodeSetParams", cudaGraphExternalSemaphoresSignalNodeSetParams_traced, hNode, nodeParams);
}
static cudaError_t cudaGraphExternalSemaphoresSignalNodeSetParams_traced(cudaGraphNode_t hNode,
                                                                       const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(hNode);
  if (!n || !owner_of(n)) return cudaErrorInvalidValue;
  return set_ext_sem_node<cudaExternalSemaphoreSignalNodeParams, cudaExternalSemaphoreSignalParams>(
      cudaGraphNodeTypeExtSemaphoreSignal, n, nodeParams);
}
static cudaError_t cudaGraphExternalSemaphoresWaitNodeSetParams_traced(cudaGraphNode_t hNode, const cudaExternalSemaphoreWaitNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphExternalSemaphoresWaitNodeSetParams(cudaGraphNode_t hNode, const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  return traced_call("cudaGraphExternalSemaphoresWaitNodeSetParams", cudaGraphExternalSemaphoresWaitNodeSetParams_traced, hNode, nodeParams);
}
static cudaError_t cudaGraphExternalSemaphoresWaitNodeSetParams_traced(cudaGraphNode_t hNode,
                                                                     const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(hNode);
  if (!n || !owner_of(n)) return cudaErrorInvalidValue;
  return set_ext_sem_node<cudaExternalSemaphoreWaitNodeParams, cudaExternalSemaphoreWaitParams>(
      cudaGraphNodeTypeExtSemaphoreWait, n, nodeParams);
}
static cudaError_t cudaGraphExecExternalSemaphoresSignalNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaExternalSemaphoreSignalNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphExecExternalSemaphoresSignalNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  return traced_call("cudaGraphExecExternalSemaphoresSignalNodeSetParams", cudaGraphExecExternalSemaphoresSignalNodeSetParams_traced, exec, node, nodeParams);
}
static cudaError_t cudaGraphExecExternalSemaphoresSignalNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node,
                                                                           const cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  return set_ext_sem_node<cudaExternalSemaphoreSignalNodeParams, cudaExternalSemaphoreSignalParams>(
      cudaGraphNodeTypeExtSemaphoreSignal, exec_twin(*it->second, original), nodeParams);
}
static cudaError_t cudaGraphExecExternalSemaphoresWaitNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaExternalSemaphoreWaitNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphExecExternalSemaphoresWaitNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  return traced_call("cudaGraphExecExternalSemaphoresWaitNodeSetParams", cudaGraphExecExternalSemaphoresWaitNodeSetParams_traced, exec, node, nodeParams);
}
static cudaError_t cudaGraphExecExternalSemaphoresWaitNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node,
                                                                         const cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  return set_ext_sem_node<cudaExternalSemaphoreWaitNodeParams, cudaExternalSemaphoreWaitParams>(
      cudaGraphNodeTypeExtSemaphoreWait, exec_twin(*it->second, original), nodeParams);
}

static cudaError_t cudaGraphExecHostNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaHostNodeParams* params) {
  if (!params || !params->fn) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeHost) return cudaErrorInvalidValue;
  target->work.host_fn = params->fn;
  target->work.host_user = params->userData;
  target->work.host_op = nullptr;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecHostNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaHostNodeParams* params) {
  return traced_call("cudaGraphExecHostNodeSetParams", cudaGraphExecHostNodeSetParams_traced, exec, node, params);
}

static cudaError_t cudaGraphExecChildGraphNodeSetParams_traced(cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraph_t childGraph) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  GraphRec* want = graph_from(childGraph);
  if (it == g_graph_execs.end() || !original || !want) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeGraph || !target->child)
    return cudaErrorInvalidValue;
  // The new child has to have the shape the instantiated one has, in the same
  // insertion order: this call supplies parameters, not a different graph.
  if (!same_topology(*target->child, *want)) return cudaErrorInvalidValue;
  if (changed_function(*target->child, *want)) return cudaErrorInvalidValue;
  copy_params(*target->child, *want);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecChildGraphNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraph_t childGraph) {
  return traced_call("cudaGraphExecChildGraphNodeSetParams", cudaGraphExecChildGraphNodeSetParams_traced, exec, node, childGraph);
}

static cudaError_t cudaGraphExecEventRecordNodeSetEvent_traced(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  if (!event) return cudaErrorInvalidValue;
  if (!event_exists(event)) return cudaErrorInvalidResourceHandle;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeEventRecord) return cudaErrorInvalidValue;
  target->work.event = event;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecEventRecordNodeSetEvent(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  return traced_call("cudaGraphExecEventRecordNodeSetEvent", cudaGraphExecEventRecordNodeSetEvent_traced, exec, node, event);
}

static cudaError_t cudaGraphExecEventWaitNodeSetEvent_traced(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  if (!event) return cudaErrorInvalidValue;
  if (!event_exists(event)) return cudaErrorInvalidResourceHandle;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto it = g_graph_execs.find(static_cast<void*>(exec));
  auto* original = reinterpret_cast<GraphNodeRec*>(node);
  if (it == g_graph_execs.end() || !original) return cudaErrorInvalidValue;
  GraphNodeRec* target = exec_twin(*it->second, original);
  if (!target || target->type != cudaGraphNodeTypeWaitEvent) return cudaErrorInvalidValue;
  target->work.event = event;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecEventWaitNodeSetEvent(cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event) {
  return traced_call("cudaGraphExecEventWaitNodeSetEvent", cudaGraphExecEventWaitNodeSetEvent_traced, exec, node, event);
}

// Uploading an instantiated graph to the device ahead of its first launch is
// what this asks for, and there is no device to upload to: the nodes are
// already in this process's memory. It validates the handle and succeeds, so a
// program that uploads before launching behaves as it would on a card, and
// nothing about the launch is faster or slower for it.
//
// A graph instantiated for device launch is the exception: what a kernel's
// cudaGraphLaunch runs is the graph as it was last uploaded, so this keeps a
// copy of it (see g_device_graphs).
static cudaError_t cudaGraphUpload_traced(cudaGraphExec_t exec, cudaStream_t stream) {
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const auto it = g_graph_execs.find(static_cast<void*>(exec));
  if (it == g_graph_execs.end()) return cudaErrorInvalidValue;
  if (const auto dev = g_device_graphs.find(it->first); dev != g_device_graphs.end())
    dev->second = clone_graph(*it->second, nullptr);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t p1) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaGraphUpload", cudaGraphUpload_traced, exec, p1);
}

cudaError_t free_graph_alloc(State& s, void* ptr, bool* handled) {
  std::lock_guard<std::mutex> lock(g_graph_mem_mu);
  *handled = false;
  const auto it = g_graph_allocs.find(reinterpret_cast<uint64_t>(ptr));
  if (it == g_graph_allocs.end()) return cudaSuccess;
  *handled = true;
  GraphAlloc& a = it->second;
  // Freed by a node in the graph that owns it: that graph frees it, and a second
  // free from outside would be freeing an address the graph still allocates at.
  if (a.freed_in_owner) return cudaErrorInvalidValue;
  vgpu::MemoryManager& mm = s.rt->device(a.device).memory();
  GraphMemStats& st_ = g_graph_mem[a.device];
  if (a.in_use) st_.used -= std::min<uint64_t>(st_.used, a.size);
  a.in_use = false;
  if (a.mapped) {
    mm.unmap(a.va, a.reserved_size);
    a.mapped = false;
    st_.reserved -= std::min<uint64_t>(st_.reserved, a.reserved_size);
  }
  // The address stays while the node that allocates at it still exists: a later
  // launch of that graph allocates here again, which is the fixed address CUDA
  // documents. Once the graph is gone, nothing can, and the address goes too.
  if (a.owner_gone) {
    mm.address_free(a.va, a.reserved_size);
    g_graph_allocs.erase(it);
  }
  return cudaSuccess;
}

namespace {
// A graph allocation's fixed address, reserved on `device` (the current one
// when negative). The caller holds the runtime's lock and no graph lock -- the
// one order this file keeps.
cudaError_t reserve_graph_alloc(State& s, int device, size_t bytes, int* use_device,
                                uint64_t* va, uint64_t* reserved) {
  if (device >= 0) {
    if (device >= static_cast<int>(s.rt->device_count())) return cudaErrorInvalidDevice;
    *use_device = device;
  } else {
    *use_device = t_current_device;
  }
  vgpu::MemoryManager& mm = s.rt->device(*use_device).memory();
  *reserved = round_up_to(bytes, vgpu::MemoryManager::kVmmGranularity);
  *va = mm.reserve(*reserved, 0);
  return cudaSuccess;
}

// The allocation node, registered as owned by `owner` (a graph handle). The
// caller holds g_graph_mu.
GraphNodeRec* add_alloc_node(GraphRec& g, void* owner, const std::vector<GraphNodeRec*>& pred,
                             uint64_t va, uint64_t reserved, size_t bytes, int device) {
  RecordedLaunch w;
  w.dst = reinterpret_cast<void*>(va);
  w.bytes = bytes;
  GraphNodeRec* n = g.add(cudaGraphNodeTypeMemAlloc, std::move(w), pred);
  std::lock_guard<std::mutex> mem_lock(g_graph_mem_mu);
  GraphAlloc a;
  a.va = va;
  a.reserved_size = reserved;
  a.size = bytes;
  a.device = device;
  a.owner = owner;
  g_graph_allocs[va] = a;
  return n;
}

// The free node for a graph allocation, in the graph whose handle is `graph`.
// Refused -- nullptr, with *rc set -- for anything that is not a graph
// allocation, or one already freed by a node: an allocation is freed once, and
// in one graph, either the one that owns it or another, never both. Both rules
// are CUDA's, and both exist because a second free would be freeing an address
// nothing holds. The caller holds g_graph_mu.
GraphNodeRec* add_free_node(GraphRec& g, void* graph, const std::vector<GraphNodeRec*>& pred,
                            void* dptr, cudaError_t* rc) {
  {
    std::lock_guard<std::mutex> mem_lock(g_graph_mem_mu);
    const auto it = g_graph_allocs.find(reinterpret_cast<uint64_t>(dptr));
    if (it == g_graph_allocs.end() || it->second.freed_in_owner || it->second.freed_elsewhere) {
      *rc = cudaErrorInvalidValue;
      return nullptr;
    }
    if (it->second.owner == graph) it->second.freed_in_owner = true;
    else it->second.freed_elsewhere = true;
  }
  RecordedLaunch w;
  w.dst = dptr;
  *rc = cudaSuccess;
  return g.add(cudaGraphNodeTypeMemFree, std::move(w), pred);
}
}  // namespace

static cudaError_t cudaGraphAddMemAllocNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaMemAllocNodeParams* params) {
  if (!pNode || !params || params->bytesize == 0) return cudaErrorInvalidValue;
  // Sharing a graph allocation with another process would need a handle type the device does not
  // offer (cudaDevAttrMemoryPoolSupportedHandleTypes is 0): cudaErrorInvalidValue, as on an
  // RTX 3060.
  if (enum_value(params->poolProps.handleTypes) != cudaMemHandleTypeNone) return cudaErrorInvalidValue;
  const int device = params->poolProps.location.type == cudaMemLocationTypeDevice
                         ? params->poolProps.location.id
                         : -1;
  uint64_t va = 0, reserved_size = 0;
  int use_device = 0;
  // The address is reserved now, under the runtime's lock, before the graph lock
  // is taken: that is the one lock order this file keeps.
  const cudaError_t rc = guard("cudaGraphAddMemAllocNode", [&](State& s) -> cudaError_t {
    return reserve_graph_alloc(s, device, params->bytesize, &use_device, &va, &reserved_size);
  });
  if (rc != cudaSuccess) return rc;

  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  std::vector<GraphNodeRec*> pred;
  if (!g || !deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  GraphNodeRec* n = add_alloc_node(*g, static_cast<void*>(graph), pred, va, reserved_size,
                                   params->bytesize, use_device);
  params->dptr = reinterpret_cast<void*>(va);   // the address, now and for good
  *pNode = reinterpret_cast<cudaGraphNode_t>(n);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddMemAllocNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaMemAllocNodeParams* params) {
  return traced_call("cudaGraphAddMemAllocNode", cudaGraphAddMemAllocNode_traced, pNode, graph, deps, numDeps, params);
}

static cudaError_t cudaGraphMemAllocNodeGetParams_traced(cudaGraphNode_t node, cudaMemAllocNodeParams* params) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !params || n->type != cudaGraphNodeTypeMemAlloc) return cudaErrorInvalidValue;
  std::memset(params, 0, sizeof *params);
  params->bytesize = n->work.bytes;
  params->dptr = n->work.dst;
  params->poolProps.allocType = cudaMemAllocationTypePinned;
  params->poolProps.location.type = cudaMemLocationTypeDevice;
  {
    std::lock_guard<std::mutex> mem_lock(g_graph_mem_mu);
    const auto it = g_graph_allocs.find(reinterpret_cast<uint64_t>(n->work.dst));
    if (it != g_graph_allocs.end()) params->poolProps.location.id = it->second.device;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node, cudaMemAllocNodeParams* params) {
  return traced_call("cudaGraphMemAllocNodeGetParams", cudaGraphMemAllocNodeGetParams_traced, node, params);
}

static cudaError_t cudaGraphAddMemFreeNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, void* dptr) {
  if (!pNode || !dptr) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  std::vector<GraphNodeRec*> pred;
  if (!g || !deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  cudaError_t rc = cudaSuccess;
  GraphNodeRec* n = add_free_node(*g, static_cast<void*>(graph), pred, dptr, &rc);
  if (!n) return rc;
  *pNode = reinterpret_cast<cudaGraphNode_t>(n);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphAddMemFreeNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, void* dptr) {
  return traced_call("cudaGraphAddMemFreeNode", cudaGraphAddMemFreeNode_traced, pNode, graph, deps, numDeps, dptr);
}

// ---- stream-ordered allocation and host functions on a capturing stream ----
//
// What CUDA documents each becomes in the capture's graph: cudaMallocAsync an
// allocation node the graph owns, cudaFreeAsync a free node (of a graph
// allocation, and nothing else), cudaLaunchHostFunc a host node. Each used to
// happen the moment it was called instead, so a captured malloc/free pair freed
// the memory before the graph ever ran and every launch used freed memory, and
// a host function ran once, at capture, and never again.
bool capture_malloc(State& s, cudaStream_t stream, size_t size, int device, void** ptr,
                    cudaError_t* rc) {
  if (!capture_active(stream)) return false;
  if (size == 0) {
    *ptr = nullptr;   // nothing to own; no node
    *rc = cudaSuccess;
    return true;
  }
  int use_device = 0;
  uint64_t va = 0, reserved = 0;
  *rc = reserve_graph_alloc(s, device, size, &use_device, &va, &reserved);
  if (*rc != cudaSuccess) return true;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) {   // the capture ended while the address was reserved
    s.rt->device(use_device).memory().address_free(va, reserved);
    *rc = cudaErrorStreamCaptureInvalidated;
    return true;
  }
  GraphRec& g = *sc->cap->graph;
  GraphNodeRec* n = add_alloc_node(g, static_cast<void*>(&g), sc->deps, va, reserved, size,
                                   use_device);
  sc->deps.assign(1, n);
  *ptr = reinterpret_cast<void*>(va);
  *rc = cudaSuccess;
  return true;
}

bool capture_free(cudaStream_t stream, void* ptr, cudaError_t* rc) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return false;
  GraphRec& g = *sc->cap->graph;
  // Only a graph allocation can be freed by a node, as documented.
  GraphNodeRec* n = add_free_node(g, static_cast<void*>(&g), sc->deps, ptr, rc);
  if (n) sc->deps.assign(1, n);
  return true;
}

bool capture_host_fn(cudaStream_t stream, cudaHostFn_t fn, void* user) {
  RecordedLaunch r;
  r.kind = RecordedLaunch::Kind::Host;
  r.host_fn = fn;
  r.host_user = user;
  return capture_record(stream, cudaGraphNodeTypeHost, std::move(r));
}

// Where `stream`'s capture has got to, for an event recorded on it.
bool capture_position(cudaStream_t stream, unsigned long long* id, std::vector<void*>* deps) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return false;
  *id = sc->cap->id;
  deps->assign(sc->deps.begin(), sc->deps.end());
  return true;
}

// An event-record or event-wait node on a capturing stream, and where the
// stream is after it.
bool capture_event_node(cudaStream_t stream, bool record, cudaEvent_t e, unsigned long long* id,
                        std::vector<void*>* deps) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return false;
  RecordedLaunch w;
  w.event = e;
  capture_add(*sc, record ? cudaGraphNodeTypeEventRecord : cudaGraphNodeTypeWaitEvent,
              std::move(w));
  if (id) *id = sc->cap->id;
  if (deps) deps->assign(sc->deps.begin(), sc->deps.end());
  return true;
}

bool capture_id_alive(unsigned long long id) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  for (auto& [origin, c] : g_captures)
    if (c->id == id) return true;
  return false;
}

bool capture_id_invalidated(unsigned long long id) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  for (auto& [origin, c] : g_captures)
    if (c->id == id) return c->graph->invalidated;
  return false;
}

void invalidate_capture_id(unsigned long long id, const char* why) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  for (auto& [origin, c] : g_captures)
    if (c->id == id && !c->graph->invalidated) {
      c->graph->invalidated = true;
      c->graph->invalidated_by = why;
    }
}

cudaError_t capture_wait(cudaStream_t stream, bool captured, unsigned long long id,
                         const std::vector<void*>& deps) {
  // The legacy stream waits for every blocking stream too: while one is capturing (its capture invalidated or not)
  // the wait is cudaErrorStreamCaptureImplicit and invalidates that capture, whatever the event, as on an RTX 3060
  // (CUDA 13.0). (The streams' flags are looked up without g_graph_mu, which stream_is_blocking's lock does not nest
  // in.)
  if ((stream == nullptr || stream == cudaStreamLegacy) && g_captures_active.load(std::memory_order_acquire)) {
    std::vector<void*> keys;
    {
      std::lock_guard<std::mutex> lock(g_graph_mu);
      for (const auto& [key, sc] : g_stream_capture) keys.push_back(key);
    }
    std::erase_if(keys, [](void* k) { return !stream_is_blocking(static_cast<cudaStream_t>(k)); });
    if (!keys.empty()) {
      std::lock_guard<std::mutex> lock(g_graph_mu);
      for (void* k : keys)
        if (StreamCapture* sc = stream_capture(static_cast<cudaStream_t>(k)); sc && !sc->cap->graph->invalidated) {
          sc->cap->graph->invalidated = true;
          sc->cap->graph->invalidated_by = "a wait by the legacy stream, which a capturing blocking stream joins";
        }
      return cudaErrorStreamCaptureImplicit;
    }
  }
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  const auto invalidate = [&](const char* why) {
    GraphRec& g = *sc->cap->graph;
    if (!g.invalidated) {
      g.invalidated = true;
      g.invalidated_by = why;
    }
  };
  if (!captured) {
    if (!sc) return cudaSuccess;   // everything the event stood for has finished
    // A capture may depend only on work inside it; an event recorded outside is
    // a dependency across its boundary.
    invalidate("a wait on an event recorded outside the capture");
    return cudaErrorStreamCaptureIsolation;
  }
  Capture* cap = nullptr;
  for (auto& [origin, c] : g_captures)
    if (c->id == id) cap = c.get();
  if (!cap) return cudaErrorInvalidValue;   // the capture it was recorded in has ended (measured: not CapturedEvent)
  std::vector<GraphNodeRec*> pos;
  for (void* d : deps)
    if (auto* n = static_cast<GraphNodeRec*>(d); cap->graph->holds(n)) pos.push_back(n);
  // As an RTX 3060 (CUDA 13.0) does in every capture mode: a merge invalidates both captures and the legacy stream's
  // wait the event's; once the event's capture is invalidated, a wait on it from a stream outside the capture is an
  // invalid value (no fork) and from one of its own streams cudaErrorStreamCaptureInvalidated.
  const auto invalidate_events = [&](const char* why) {
    if (!cap->graph->invalidated) {
      cap->graph->invalidated = true;
      cap->graph->invalidated_by = why;
    }
  };
  if (sc) {
    if (sc->cap != cap) {
      invalidate("a wait that would merge two captures");
      invalidate_events("a wait that would merge two captures");
      return cudaErrorStreamCaptureMerge;
    }
    if (cap->graph->invalidated) return cudaErrorStreamCaptureInvalidated;
    for (GraphNodeRec* n : pos)   // a join
      if (std::find(sc->deps.begin(), sc->deps.end(), n) == sc->deps.end()) sc->deps.push_back(n);
    return cudaSuccess;
  }
  if (cap->graph->invalidated) return cudaErrorInvalidValue;
  // A fork: the stream joins the capture, starting where the event's stream was.
  // Not the legacy stream, which every other stream synchronizes with.
  if (stream == nullptr || stream == cudaStreamLegacy) {
    invalidate_events("a wait by the legacy stream on an event of the capture");
    return cudaErrorStreamCaptureImplicit;
  }
  g_stream_capture[reinterpret_cast<void*>(stream)] = StreamCapture{cap, std::move(pos), {}, {}, {}};
  return cudaSuccess;
}

// An operation CUDA does not allow on a capturing stream. The capture it was
// called on is invalidated, so cudaStreamEndCapture says so and names it, and
// the call itself reports it -- rather than doing it now, outside the graph.
bool capture_refuse(cudaStream_t stream, const char* what) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return false;
  GraphRec& g = *sc->cap->graph;
  if (!g.invalidated) {
    g.invalidated = true;
    g.invalidated_by = what;
  }
  return true;
}

// Which calls a thread may not make while a capture goes on, from the capture modes' contract:
//   Global      -- refused if this thread has a capture it did not begin Relaxed, or any other
//                  thread has one begun Global;
//   ThreadLocal -- refused only for this thread's own such capture;
//   Relaxed     -- never.
// The mode is the thread's (cudaThreadExchangeStreamCaptureMode), a capture's is the one it was
// begun with. A refused call answers cudaErrorStreamCaptureUnsupported and invalidates the
// captures that forbade it. Measured on an RTX 3060 (driver 13.2), the calls it applies to are the
// allocators and their frees (device, pitched, 3D, array, mipmapped, host, managed, stream-ordered
// on a stream that is not capturing), host registration, memory pools and their attributes and
// access, memory advice, stream attachment, graph instantiation and executable-graph
// destruction, cudaDeviceSetLimit and cudaDeviceSetCacheConfig, texture and surface objects,
// cudaProfilerStart and Stop, and a synchronization or query on a stream or event.
cudaError_t capture_unsafe_gate(const char* api) {
  if (!g_captures_active.load(std::memory_order_acquire)) return cudaSuccess;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  if (g_captures.empty()) return cudaSuccess;
  const int mode = t_capture_mode;
  if (mode == cudaStreamCaptureModeRelaxed) return cudaSuccess;
  const std::thread::id me = std::this_thread::get_id();
  bool refused = false;
  for (auto& [origin, cap] : g_captures) {
    if (cap->mode == cudaStreamCaptureModeRelaxed) continue;
    const bool mine = cap->thread == me;
    if (!mine && (mode == cudaStreamCaptureModeThreadLocal || cap->mode != cudaStreamCaptureModeGlobal))
      continue;
    refused = true;
    if (!cap->graph->invalidated) {
      cap->graph->invalidated = true;
      cap->graph->invalidated_by = api;
    }
  }
  if (!refused) return cudaSuccess;
  g_last_error = cudaErrorStreamCaptureUnsupported;
  return cudaErrorStreamCaptureUnsupported;
}

// Whether the code at `ra` is the simulator's own: libcudart itself, or a library of the simulator beside it (cuBLAS,
// cuSPARSE, ... make plain runtime calls of their own). Asked only while a blocking stream captures and the legacy
// stream is named, so the lookups cost nothing otherwise.
static bool called_from_simulator(const void* ra) {
  Dl_info at{}, self{};
  if (!ra || !dladdr(ra, &at) || !at.dli_fname) return false;
  if (!dladdr(reinterpret_cast<const void*>(&called_from_simulator), &self) || !self.dli_fname) return false;
  if (at.dli_fbase == self.dli_fbase) return true;
  if (!std::strstr(at.dli_fname, ".so")) return false;   // the program itself
  static std::mutex mu;
  static std::map<const void*, bool> seen;   // by load address
  std::lock_guard<std::mutex> lock(mu);
  if (const auto it = seen.find(at.dli_fbase); it != seen.end()) return it->second;
  const auto dir_of = [](const char* path) {
    char buf[PATH_MAX];
    std::string p = realpath(path, buf) ? buf : path;
    return p.substr(0, p.find_last_of('/') + 1);
  };
  const bool ours = dir_of(at.dli_fname) == dir_of(self.dli_fname);
  seen[at.dli_fbase] = ours;
  return ours;
}

cudaError_t legacy_capture_gate(cudaStream_t stream, bool invalidate) {
  if (!g_captures_active.load(std::memory_order_acquire)) return cudaSuccess;
  if (stream != nullptr && stream != cudaStreamLegacy) return cudaSuccess;
  if (t_traced_depth != 1 || !t_api_caller || called_from_simulator(t_api_caller)) return cudaSuccess;
  std::vector<void*> keys;
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    for (const auto& [key, sc] : g_stream_capture) keys.push_back(key);
  }
  // (The streams' flags are looked up without g_graph_mu, which stream_is_blocking's lock does not nest in.)
  std::erase_if(keys, [](void* k) { return !stream_is_blocking(static_cast<cudaStream_t>(k)); });
  if (keys.empty()) return cudaSuccess;
  if (invalidate) {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    for (void* k : keys)
      if (StreamCapture* sc = stream_capture(static_cast<cudaStream_t>(k)); sc && !sc->cap->graph->invalidated) {
        sc->cap->graph->invalidated = true;
        sc->cap->graph->invalidated_by = "an operation on the legacy stream, which a capturing blocking stream joins";
      }
  }
  return cudaErrorStreamCaptureImplicit;
}

// Whatever the mode, with any capture going on anywhere.
cudaError_t capture_refuse_any(const char* api) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  if (g_captures.empty()) return cudaSuccess;
  for (auto& [origin, cap] : g_captures)
    if (!cap->graph->invalidated) {
      cap->graph->invalidated = true;
      cap->graph->invalidated_by = api;
    }
  g_last_error = cudaErrorStreamCaptureUnsupported;
  return cudaErrorStreamCaptureUnsupported;
}

static cudaError_t cudaGraphMemFreeNodeGetParams_traced(cudaGraphNode_t node, void* dptr_out) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  auto* n = reinterpret_cast<GraphNodeRec*>(node);
  if (!n || !dptr_out || n->type != cudaGraphNodeTypeMemFree) return cudaErrorInvalidValue;
  *static_cast<void**>(dptr_out) = n->work.dst;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void* dptr_out) {
  return traced_call("cudaGraphMemFreeNodeGetParams", cudaGraphMemFreeNodeGetParams_traced, node, dptr_out);
}

// Gives back the memory behind graph allocations nothing is holding: those a
// free node has ended, and those whose node has never been reached. The
// addresses stay reserved, so a later launch allocates at the same place, which
// is the guarantee that makes a graph allocation usable at all.
static cudaError_t cudaDeviceGraphMemTrim_traced(int device) {
  return guard("cudaDeviceGraphMemTrim", [&](State& s) -> cudaError_t {
    if (device < 0 || device >= static_cast<int>(s.rt->device_count())) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(g_graph_mem_mu);
    vgpu::MemoryManager& mm = s.rt->device(device).memory();
    for (auto& [va, a] : g_graph_allocs) {
      if (a.device != device || a.in_use) continue;
      if (a.mapped) {
        mm.unmap(a.va, a.reserved_size);
        a.mapped = false;
        GraphMemStats& st_ = g_graph_mem[device];
        st_.reserved -= std::min<uint64_t>(st_.reserved, a.reserved_size);
      }
      // Nothing can allocate here again, so the address space goes back as well.
      if (a.owner_gone) mm.address_free(a.va, a.reserved_size);
    }
    std::erase_if(g_graph_allocs, [&](const auto& kv) {
      return kv.second.device == device && kv.second.owner_gone && !kv.second.in_use;
    });
    return cudaSuccess;
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGraphMemTrim(int device) {
  return traced_call("cudaDeviceGraphMemTrim", cudaDeviceGraphMemTrim_traced, device);
}

static cudaError_t cudaDeviceGetGraphMemAttribute_traced(int device, cudaGraphMemAttributeType attr, void* value) {
  if (!value) return cudaErrorInvalidValue;
  return guard("cudaDeviceGetGraphMemAttribute", [&](State& s) -> cudaError_t {
    if (device < 0 || device >= static_cast<int>(s.rt->device_count())) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(g_graph_mem_mu);
    const GraphMemStats& st_ = g_graph_mem[device];
    switch (attr) {
      case cudaGraphMemAttrUsedMemCurrent: *static_cast<uint64_t*>(value) = st_.used; return cudaSuccess;
      case cudaGraphMemAttrUsedMemHigh: *static_cast<uint64_t*>(value) = st_.used_high; return cudaSuccess;
      case cudaGraphMemAttrReservedMemCurrent:
        *static_cast<uint64_t*>(value) = st_.reserved;
        return cudaSuccess;
      case cudaGraphMemAttrReservedMemHigh:
        *static_cast<uint64_t*>(value) = st_.reserved_high;
        return cudaSuccess;
      default: return cudaErrorInvalidValue;
    }
  });
}

VGPU_EXPORT cudaError_t cudaDeviceGetGraphMemAttribute(int device, cudaGraphMemAttributeType attr, void* value) {
  return traced_call("cudaDeviceGetGraphMemAttribute", cudaDeviceGetGraphMemAttribute_traced, device, attr, value);
}

// A high-water mark is reset by writing zero to it, and nothing else can be
// written: the current totals are what they are.
static cudaError_t cudaDeviceSetGraphMemAttribute_traced(int device, cudaGraphMemAttributeType attr, void* value) {
  if (!value) return cudaErrorInvalidValue;
  return guard("cudaDeviceSetGraphMemAttribute", [&](State& s) -> cudaError_t {
    if (device < 0 || device >= static_cast<int>(s.rt->device_count())) return cudaErrorInvalidDevice;
    if (*static_cast<uint64_t*>(value) != 0) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(g_graph_mem_mu);
    GraphMemStats& st_ = g_graph_mem[device];
    switch (attr) {
      case cudaGraphMemAttrUsedMemHigh: st_.used_high = st_.used; return cudaSuccess;
      case cudaGraphMemAttrReservedMemHigh: st_.reserved_high = st_.reserved; return cudaSuccess;
      default: return cudaErrorInvalidValue;   // the current totals are not settable
    }
  });
}

VGPU_EXPORT cudaError_t cudaDeviceSetGraphMemAttribute(int device, cudaGraphMemAttributeType attr, void* value) {
  return traced_call("cudaDeviceSetGraphMemAttribute", cudaDeviceSetGraphMemAttribute_traced, device, attr, value);
}

// CUDA 13 added an edge-data argument to each of these (CUDA 12.3 to 12.9 had them as _v2 names): what an
// edge is besides "after" -- see EdgeData. The shim is built against one toolkit, so each is exported
// with that toolkit's own signature -- C linkage makes a mismatch a hard error rather than a
// crash in somebody's program.

static cudaError_t capture_info(cudaStream_t stream, cudaStreamCaptureStatus* status,
                                unsigned long long* id, cudaGraph_t* graph,
                                const cudaGraphNode_t** deps, const GraphEdgeABI** edgeData,
                                size_t* numDeps);
static cudaError_t update_capture_deps(cudaStream_t stream, cudaGraphNode_t* dependencies,
                                       const GraphEdgeABI* dependencyData, size_t numDependencies,
                                       unsigned int flags);

// The capture queries. A binary built against CUDA 12 headers calls
// cudaStreamGetCaptureInfo_v2 (the header maps the plain name to it), so that
// one is always exported. CUDA 13 made the plain name the edge-data form and
// gave cudaStreamUpdateCaptureDependencies an edge-data argument, so those are
// exported with whichever signature the toolkit this is built against declares.
// Without the CUDA 13 cudaStreamGetCaptureInfo, a program built with it could
// not resolve the symbol at all.
static cudaError_t cudaStreamGetCaptureInfo_v2_traced(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, size_t* numDeps) {
  return capture_info(stream, status, id, graph, deps, nullptr, numDeps);
}

VGPU_EXPORT cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, size_t* numDeps) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetCaptureInfo_v2", cudaStreamGetCaptureInfo_v2_traced, stream, status, id, graph, deps, numDeps);
}
#if CUDART_VERSION >= 13000
static cudaError_t cudaStreamGetCaptureInfo_traced(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, const cudaGraphEdgeData** edgeData, size_t* numDeps) {
  return capture_info(stream, status, id, graph, deps, edgeData, numDeps);
}

VGPU_EXPORT cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, const cudaGraphEdgeData** edgeData, size_t* numDeps) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetCaptureInfo", cudaStreamGetCaptureInfo_traced, stream, status, id, graph, deps, edgeData, numDeps);
}
static cudaError_t cudaStreamUpdateCaptureDependencies_traced(cudaStream_t stream, cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, unsigned int flags) {
  return update_capture_deps(stream, dependencies, dependencyData, numDependencies, flags);
}

VGPU_EXPORT cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, unsigned int flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamUpdateCaptureDependencies", cudaStreamUpdateCaptureDependencies_traced, stream, dependencies, dependencyData, numDependencies, flags);
}
#else
static cudaError_t cudaStreamUpdateCaptureDependencies_traced(cudaStream_t stream, cudaGraphNode_t* dependencies, size_t numDependencies, unsigned int flags) {
  return update_capture_deps(stream, dependencies, nullptr, numDependencies, flags);
}
#if CUDART_VERSION >= 12030
static cudaError_t cudaStreamGetCaptureInfo_v3_traced(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, const cudaGraphEdgeData** edgeData, size_t* numDeps);
VGPU_EXPORT cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id, cudaGraph_t* graph, const cudaGraphNode_t** deps, const cudaGraphEdgeData** edgeData, size_t* numDeps) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamGetCaptureInfo_v3", cudaStreamGetCaptureInfo_v3_traced, stream, status, id, graph, deps, edgeData, numDeps);
}
static cudaError_t cudaStreamGetCaptureInfo_v3_traced(cudaStream_t stream,
                                                    cudaStreamCaptureStatus* status,
                                                    unsigned long long* id, cudaGraph_t* graph,
                                                    const cudaGraphNode_t** deps,
                                                    const cudaGraphEdgeData** edgeData,
                                                    size_t* numDeps) {
  return capture_info(stream, status, id, graph, deps, edgeData, numDeps);
}
static cudaError_t cudaStreamUpdateCaptureDependencies_v2_traced(cudaStream_t stream, cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, unsigned int flags);
VGPU_EXPORT cudaError_t cudaStreamUpdateCaptureDependencies_v2(cudaStream_t stream, cudaGraphNode_t* dependencies, const cudaGraphEdgeData* dependencyData, size_t numDependencies, unsigned int flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamUpdateCaptureDependencies_v2", cudaStreamUpdateCaptureDependencies_v2_traced, stream, dependencies, dependencyData, numDependencies, flags);
}
static cudaError_t cudaStreamUpdateCaptureDependencies_v2_traced(cudaStream_t stream,
                                                               cudaGraphNode_t* dependencies,
                                                               const cudaGraphEdgeData* dependencyData,
                                                               size_t numDependencies,
                                                               unsigned int flags) {
  return update_capture_deps(stream, dependencies, dependencyData, numDependencies, flags);
}
#endif

// The CUDA 12 signature (no edge data) is exported whatever 12.x this is built against.
VGPU_EXPORT cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies, size_t numDependencies, unsigned int flags) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamUpdateCaptureDependencies", cudaStreamUpdateCaptureDependencies_traced, stream, dependencies, numDependencies, flags);
}
#endif

#if CUDART_VERSION >= 13000
static cudaError_t cudaGraphAddDependencies_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return graph_add_deps(graph, from, to, edgeData, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return traced_call("cudaGraphAddDependencies", cudaGraphAddDependencies_traced, graph, from, to, edgeData, numDeps);
}
static cudaError_t cudaGraphRemoveDependencies_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  (void)edgeData;
  return graph_remove_deps(graph, from, to, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return traced_call("cudaGraphRemoveDependencies", cudaGraphRemoveDependencies_traced, graph, from, to, edgeData, numDeps);
}
static cudaError_t cudaGraphGetEdges_traced(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, cudaGraphEdgeData* edgeData, size_t* numEdges) {
  return graph_get_edges(graph, from, to, edgeData, numEdges);
}

VGPU_EXPORT cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, cudaGraphEdgeData* edgeData, size_t* numEdges) {
  return traced_call("cudaGraphGetEdges", cudaGraphGetEdges_traced, graph, from, to, edgeData, numEdges);
}
static cudaError_t cudaGraphNodeGetDependencies_traced(cudaGraphNode_t node, cudaGraphNode_t* deps, cudaGraphEdgeData* edgeData, size_t* numDeps) {
  return node_get_deps(node, deps, edgeData, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, cudaGraphEdgeData* edgeData, size_t* numDeps) {
  return traced_call("cudaGraphNodeGetDependencies", cudaGraphNodeGetDependencies_traced, node, deps, edgeData, numDeps);
}
static cudaError_t cudaGraphNodeGetDependentNodes_traced(cudaGraphNode_t node, cudaGraphNode_t* dependent, cudaGraphEdgeData* edgeData, size_t* numDependentNodes) {
  return node_get_dependents(node, dependent, edgeData, numDependentNodes);
}

VGPU_EXPORT cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t* dependent, cudaGraphEdgeData* edgeData, size_t* numDependentNodes) {
  return traced_call("cudaGraphNodeGetDependentNodes", cudaGraphNodeGetDependentNodes_traced, node, dependent, edgeData, numDependentNodes);
}
#else
static cudaError_t cudaGraphAddDependencies_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t numDeps) {
  return graph_add_deps(graph, from, to, nullptr, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t numDeps) {
  return traced_call("cudaGraphAddDependencies", cudaGraphAddDependencies_traced, graph, from, to, numDeps);
}
static cudaError_t cudaGraphRemoveDependencies_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t numDeps) {
  return graph_remove_deps(graph, from, to, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t numDeps) {
  return traced_call("cudaGraphRemoveDependencies", cudaGraphRemoveDependencies_traced, graph, from, to, numDeps);
}
static cudaError_t cudaGraphGetEdges_traced(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, size_t* numEdges) {
  return graph_get_edges(graph, from, to, nullptr, numEdges);
}

VGPU_EXPORT cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, size_t* numEdges) {
  return traced_call("cudaGraphGetEdges", cudaGraphGetEdges_traced, graph, from, to, numEdges);
}
static cudaError_t cudaGraphNodeGetDependencies_traced(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* numDeps) {
  return node_get_deps(node, deps, nullptr, numDeps);
}

VGPU_EXPORT cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* numDeps) {
  return traced_call("cudaGraphNodeGetDependencies", cudaGraphNodeGetDependencies_traced, node, deps, numDeps);
}
static cudaError_t cudaGraphNodeGetDependentNodes_traced(cudaGraphNode_t node, cudaGraphNode_t* dependent, size_t* numDependentNodes) {
  return node_get_dependents(node, dependent, nullptr, numDependentNodes);
}
#if CUDART_VERSION >= 12030
// CUDA 12.3 to 12.9 name the edge-data forms with a _v2; CUDA 13 gave them the plain names.
static cudaError_t cudaGraphAddDependencies_v2_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps);
VGPU_EXPORT cudaError_t cudaGraphAddDependencies_v2(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return traced_call("cudaGraphAddDependencies_v2", cudaGraphAddDependencies_v2_traced, graph, from, to, edgeData, numDeps);
}
static cudaError_t cudaGraphAddDependencies_v2_traced(cudaGraph_t graph, const cudaGraphNode_t* from,
                                                   const cudaGraphNode_t* to,
                                                   const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return graph_add_deps(graph, from, to, edgeData, numDeps);
}
static cudaError_t cudaGraphRemoveDependencies_v2_traced(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps);
VGPU_EXPORT cudaError_t cudaGraphRemoveDependencies_v2(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const cudaGraphEdgeData* edgeData, size_t numDeps) {
  return traced_call("cudaGraphRemoveDependencies_v2", cudaGraphRemoveDependencies_v2_traced, graph, from, to, edgeData, numDeps);
}
static cudaError_t cudaGraphRemoveDependencies_v2_traced(cudaGraph_t graph, const cudaGraphNode_t* from,
                                                      const cudaGraphNode_t* to,
                                                      const cudaGraphEdgeData* edgeData, size_t numDeps) {
  (void)edgeData;
  return graph_remove_deps(graph, from, to, numDeps);
}
static cudaError_t cudaGraphGetEdges_v2_traced(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, cudaGraphEdgeData* edgeData, size_t* numEdges);
VGPU_EXPORT cudaError_t cudaGraphGetEdges_v2(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to, cudaGraphEdgeData* edgeData, size_t* numEdges) {
  return traced_call("cudaGraphGetEdges_v2", cudaGraphGetEdges_v2_traced, graph, from, to, edgeData, numEdges);
}
static cudaError_t cudaGraphGetEdges_v2_traced(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to,
                                            cudaGraphEdgeData* edgeData, size_t* numEdges) {
  return graph_get_edges(graph, from, to, edgeData, numEdges);
}
static cudaError_t cudaGraphNodeGetDependencies_v2_traced(cudaGraphNode_t node, cudaGraphNode_t* deps, cudaGraphEdgeData* edgeData, size_t* numDeps);
VGPU_EXPORT cudaError_t cudaGraphNodeGetDependencies_v2(cudaGraphNode_t node, cudaGraphNode_t* deps, cudaGraphEdgeData* edgeData, size_t* numDeps) {
  return traced_call("cudaGraphNodeGetDependencies_v2", cudaGraphNodeGetDependencies_v2_traced, node, deps, edgeData, numDeps);
}
static cudaError_t cudaGraphNodeGetDependencies_v2_traced(cudaGraphNode_t node, cudaGraphNode_t* deps,
                                                       cudaGraphEdgeData* edgeData, size_t* numDeps) {
  return node_get_deps(node, deps, edgeData, numDeps);
}
static cudaError_t cudaGraphNodeGetDependentNodes_v2_traced(cudaGraphNode_t node, cudaGraphNode_t* dependent, cudaGraphEdgeData* edgeData, size_t* numDependentNodes);
VGPU_EXPORT cudaError_t cudaGraphNodeGetDependentNodes_v2(cudaGraphNode_t node, cudaGraphNode_t* dependent, cudaGraphEdgeData* edgeData, size_t* numDependentNodes) {
  return traced_call("cudaGraphNodeGetDependentNodes_v2", cudaGraphNodeGetDependentNodes_v2_traced, node, dependent, edgeData, numDependentNodes);
}
static cudaError_t cudaGraphNodeGetDependentNodes_v2_traced(cudaGraphNode_t node, cudaGraphNode_t* dependent,
                                                         cudaGraphEdgeData* edgeData, size_t* numDependentNodes) {
  return node_get_dependents(node, dependent, edgeData, numDependentNodes);
}
#endif

// The CUDA 12 signature (no edge data) is exported whatever 12.x this is built against.
VGPU_EXPORT cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t* dependent, size_t* numDependentNodes) {
  return traced_call("cudaGraphNodeGetDependentNodes", cudaGraphNodeGetDependentNodes_traced, node, dependent, numDependentNodes);
}
#endif

#if CUDART_VERSION >= 12030
// A conditional handle for `graph`: a number a kernel passes to
// cudaGraphSetConditional, and a conditional node in this graph, or in a body
// nested in it, decides by. Its value starts at 0; with
// cudaGraphCondAssignDefault every launch sets it to `defaultLaunchValue` as it
// begins, and without, it keeps what it last held -- the default is not
// applied at all, as on an RTX 3060.
static cudaError_t cudaGraphConditionalHandleCreate_traced(cudaGraphConditionalHandle* pHandle_out, cudaGraph_t graph, unsigned int defaultLaunchValue, unsigned int flags) {
  if (!pHandle_out || (flags & ~static_cast<unsigned>(cudaGraphCondAssignDefault))) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  const uint64_t h = g_next_cond_handle++;
  g_cond_handles[h] = CondHandle{g, defaultLaunchValue, (flags & cudaGraphCondAssignDefault) != 0, false};
  {
    std::lock_guard<std::mutex> values(g_graph_conditionals.mu);
    g_graph_conditionals.values[h] = 0;
  }
  *pHandle_out = h;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* pHandle_out, cudaGraph_t graph, unsigned int defaultLaunchValue, unsigned int flags) {
  return traced_call("cudaGraphConditionalHandleCreate", cudaGraphConditionalHandleCreate_traced, pHandle_out, graph, defaultLaunchValue, flags);
}

// A conditional node: IF with one body (or two, the second an ELSE), WHILE with
// one, SWITCH with any number. Its bodies are empty graphs made with it, which
// the program fills -- node by node, or by capturing into them -- and which
// belong to the node: cudaGraphDestroy refuses one. What the card refuses here,
// each with cudaErrorInvalidValue: another size, another kind, a handle that
// does not exist, one already deciding a node, and one made for a graph this
// one is not inside.
static cudaError_t add_conditional_node(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                        size_t numDeps, cudaConditionalNodeParams* p) {
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::vector<GraphNodeRec*> pred;
  if (!deps_ok(*g, deps, numDeps, &pred)) return cudaErrorInvalidValue;
  const int kind = static_cast<int>(p->type);
  const bool size_ok = kind == 0 ? p->size == 1 || p->size == 2   // cudaGraphCondTypeIf
                       : kind == 1 ? p->size == 1                 // cudaGraphCondTypeWhile
                       : kind == 2 && p->size >= 1;               // cudaGraphCondTypeSwitch
  if (!size_ok) return cudaErrorInvalidValue;
  const auto h = g_cond_handles.find(p->handle);
  if (h == g_cond_handles.end() || h->second.used) return cudaErrorInvalidValue;
  bool inside = false;
  for (const GraphRec* at = g; at && !inside; at = at->parent) inside = at == h->second.owner;
  if (!inside) return cudaErrorInvalidValue;
  GraphNodeRec* n = g->add(cudaGraphNodeTypeConditional, RecordedLaunch{}, pred);
  n->cond.handle = p->handle;
  n->cond.kind = kind;
  n->cond.default_value = h->second.default_value;
  n->cond.assign_default = h->second.assign_default;
  for (unsigned i = 0; i < p->size; ++i) {
    g->children.push_back(std::make_unique<GraphRec>());
    GraphRec* body = g->children.back().get();
    body->parent = g;
    g_borrowed_graphs[body] = body;
    n->cond.bodies.push_back(body);
    n->cond.body_handles.push_back(static_cast<cudaGraph_t>(static_cast<void*>(body)));
  }
  h->second.used = true;
  p->phGraph_out = n->cond.body_handles.data();
  *pNode = reinterpret_cast<cudaGraphNode_t>(n);
  return cudaSuccess;
}
#endif

// A node of any kind through the one generic entry point: the parameter union
// is unpacked and handed to the per-kind call, which checks it as it checks
// its own. The reserved fields must be zero, as must a copy node's flags.
// External semaphores are not modelled, and a child graph can only be cloned
// into its parent, not moved.
#if CUDART_VERSION >= 12020
static cudaError_t graph_add_node_impl(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                       size_t numDeps, cudaGraphNodeParams* p);
static cudaError_t graph_add_node(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                  const GraphEdgeABI* edgeData, size_t numDeps, cudaGraphNodeParams* p) {
  if (!pNode || !p) return cudaErrorInvalidValue;
  // The edges are checked against the node type before anything is added: an edge the node cannot take
  // adds no node (measured).
  if (edgeData && numDeps) {
    if (!deps) return cudaErrorInvalidValue;
    const int cc = current_cc_major();
    std::lock_guard<std::mutex> lock(g_graph_mu);
    GraphRec* g = graph_from(graph);
    if (!g) return cudaErrorInvalidValue;
    const cudaGraphNodeType to = static_cast<cudaGraphNodeType>(enum_value(p->type));
    for (size_t i = 0; i < numDeps; ++i) {
      auto* f = reinterpret_cast<GraphNodeRec*>(deps[i]);
      if (!f || !g->holds(f)) return cudaErrorInvalidValue;
      if (const cudaError_t e = check_edge(edge_of(edgeData, i), f->type, to, cc); e != cudaSuccess) return e;
    }
  }
  const cudaError_t rc = graph_add_node_impl(pNode, graph, deps, numDeps, p);
  if (rc == cudaSuccess && edgeData && numDeps) {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    auto* n = reinterpret_cast<GraphNodeRec*>(*pNode);
    for (size_t i = 0; i < numDeps; ++i)
      if (const EdgeData e = edge_of(edgeData, i); !e.is_default())
        n->edge_from[reinterpret_cast<GraphNodeRec*>(deps[i])] = e;
  }
  return rc;
}
static cudaError_t graph_add_node_impl(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                       size_t numDeps, cudaGraphNodeParams* p) {
  if (p->reserved0[0] || p->reserved0[1] || p->reserved0[2] || p->reserved2)
    return cudaErrorInvalidValue;
  switch (p->type) {
    case cudaGraphNodeTypeKernel: {
      cudaKernelNodeParams k{};
      k.func = p->kernel.func;
      k.gridDim = p->kernel.gridDim;
      k.blockDim = p->kernel.blockDim;
      k.sharedMemBytes = p->kernel.sharedMemBytes;
      k.kernelParams = p->kernel.kernelParams;
      k.extra = p->kernel.extra;
      return cudaGraphAddKernelNode(pNode, graph, deps, numDeps, &k);
    }
    case cudaGraphNodeTypeMemcpy:
      // `reserved` is int[3] up to CUDA 13.0 and a single int (beside a context handle) in 13.2.
      if (p->memcpy.flags || [](const auto& m) {
            if constexpr (std::is_array_v<std::remove_reference_t<decltype(m.reserved)>>) {
              for (int v : m.reserved) if (v) return true;
              return false;
            } else {
              return m.reserved != 0;
            }
          }(p->memcpy))
        return cudaErrorInvalidValue;
      return cudaGraphAddMemcpyNode(pNode, graph, deps, numDeps, &p->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      cudaMemsetParams m{};
      m.dst = p->memset.dst;
      m.pitch = p->memset.pitch;
      m.value = p->memset.value;
      m.elementSize = p->memset.elementSize;
      m.width = p->memset.width;
      m.height = p->memset.height;
      return cudaGraphAddMemsetNode(pNode, graph, deps, numDeps, &m);
    }
    case cudaGraphNodeTypeHost: {
      const cudaHostNodeParams h{p->host.fn, p->host.userData};
      return cudaGraphAddHostNode(pNode, graph, deps, numDeps, &h);
    }
    case cudaGraphNodeTypeGraph:
#if CUDART_VERSION >= 13000
      // Any ownership but Clone and Move is invalid, once the graph itself is acceptable.
      if (p->graph.ownership != cudaGraphChildGraphOwnershipClone && p->graph.ownership != cudaGraphChildGraphOwnershipMove) {
        std::lock_guard<std::mutex> lock(g_graph_mu);
        if (const GraphRec* c = graph_from(p->graph.graph); c && owned_by_node(c)) return cudaErrorNotSupported;
        return cudaErrorInvalidValue;
      }
      return add_child_graph_node(pNode, graph, deps, numDeps, p->graph.graph,
                                  p->graph.ownership == cudaGraphChildGraphOwnershipMove);
#else
      return add_child_graph_node(pNode, graph, deps, numDeps, p->graph.graph, false);
#endif
    case cudaGraphNodeTypeEmpty:
      return cudaGraphAddEmptyNode(pNode, graph, deps, numDeps);
    case cudaGraphNodeTypeWaitEvent:
      return cudaGraphAddEventWaitNode(pNode, graph, deps, numDeps, p->eventWait.event);
    case cudaGraphNodeTypeEventRecord:
      return cudaGraphAddEventRecordNode(pNode, graph, deps, numDeps, p->eventRecord.event);
    case cudaGraphNodeTypeMemAlloc: {
      cudaMemAllocNodeParams a{};
      a.poolProps = p->alloc.poolProps;
      a.accessDescs = p->alloc.accessDescs;
      a.accessDescCount = p->alloc.accessDescCount;
      a.bytesize = p->alloc.bytesize;
      const cudaError_t e = cudaGraphAddMemAllocNode(pNode, graph, deps, numDeps, &a);
      if (e == cudaSuccess) p->alloc.dptr = a.dptr;   // the one output field
      return e;
    }
    case cudaGraphNodeTypeMemFree:
      return cudaGraphAddMemFreeNode(pNode, graph, deps, numDeps, p->free.dptr);
#if CUDART_VERSION >= 12030
    case cudaGraphNodeTypeConditional:
      return add_conditional_node(pNode, graph, deps, numDeps, &p->conditional);
#endif
    case cudaGraphNodeTypeExtSemaphoreSignal:
      return cudaGraphAddExternalSemaphoresSignalNode(
          pNode, graph, deps, numDeps, reinterpret_cast<const cudaExternalSemaphoreSignalNodeParams*>(&p->extSemSignal));
    case cudaGraphNodeTypeExtSemaphoreWait:
      return cudaGraphAddExternalSemaphoresWaitNode(
          pNode, graph, deps, numDeps, reinterpret_cast<const cudaExternalSemaphoreWaitNodeParams*>(&p->extSemWait));
    default:
      return cudaErrorInvalidValue;
  }
}
#endif
#if CUDART_VERSION >= 13000
static cudaError_t cudaGraphAddNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* nodeParams) {
  return graph_add_node(pNode, graph, deps, edgeData, numDeps, nodeParams);
}

VGPU_EXPORT cudaError_t cudaGraphAddNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* nodeParams) {
  return traced_call("cudaGraphAddNode", cudaGraphAddNode_traced, pNode, graph, deps, edgeData, numDeps, nodeParams);
}
#elif CUDART_VERSION >= 12020
static cudaError_t cudaGraphAddNode_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaGraphNodeParams* nodeParams) {
  return graph_add_node(pNode, graph, deps, nullptr, numDeps, nodeParams);
}
#if CUDART_VERSION >= 12030
static cudaError_t cudaGraphAddNode_v2_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* nodeParams);
VGPU_EXPORT cudaError_t cudaGraphAddNode_v2(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* nodeParams) {
  return traced_call("cudaGraphAddNode_v2", cudaGraphAddNode_v2_traced, pNode, graph, deps, edgeData, numDeps, nodeParams);
}
static cudaError_t cudaGraphAddNode_v2_traced(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                           const cudaGraphEdgeData* edgeData, size_t numDeps,
                                           cudaGraphNodeParams* nodeParams) {
  return graph_add_node(pNode, graph, deps, edgeData, numDeps, nodeParams);
}

VGPU_EXPORT cudaError_t cudaGraphAddNode(cudaGraphNode_t* pNode, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps, cudaGraphNodeParams* nodeParams) {
  return traced_call("cudaGraphAddNode", cudaGraphAddNode_traced, pNode, graph, deps, numDeps, nodeParams);
}
#endif
#endif


// ---- graph, graph exec and node ids (CUDA 13.2: cudaGraphGetId and the rest; the driver's cuGraphGetId ...) ----------
// The id of a graph is the number a profiler knows it by, which an RTX 3060 hands out the same way: one for each graph
// made (cudaGraphCreate, cudaGraphClone, a capture) and two for each instantiation, the second being the
// executable's lowered copy. An executable's id is the id of its first. A node's local id is its place in its graph
// (the number cudaGraphDebugDotPrint prints), and its tools id is the graph's id in the high half of 64 bits and
// that in the low half (measured: graph 1's first node 0x100000000, its second 0x100000001, and the first node of
// the child graph 9 0x900000000). These are the runtime's own hooks, always exported; the 13.2 toolkit's functions
// (runtime_132.inc) and the driver's call them.
namespace {
uint32_t graph_id_of(GraphRec& g) {
  if (g.prof_id) return g.prof_id;
  if (!g.lazy_id) g.lazy_id = vgpu::profiling::next_graph_id();
  return g.lazy_id;
}
// The graph holding a node, a child graph's own nodes and a graph an instantiation made included.
GraphRec* holder_of(const GraphNodeRec* n) {
  if (GraphRec* g = owner_of(n)) return g;
  std::function<GraphRec*(GraphRec&)> search = [&](GraphRec& g) -> GraphRec* {
    for (const auto& c : g.children) {
      if (c->holds(n)) return c.get();
      if (GraphRec* in = search(*c)) return in;
    }
    return nullptr;
  };
  for (auto& [h, g] : g_graphs)
    if (GraphRec* in = search(*g)) return in;
  for (auto& [h, g] : g_graph_execs)
    if (g->holds(n)) return g.get();
  for (auto& [h, g] : g_graph_execs)
    if (GraphRec* in = search(*g)) return in;
  return nullptr;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int vgpu_graph_id_v1(void* graph, unsigned int* id) {
  if (!id || !graph) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(static_cast<cudaGraph_t>(graph));
  if (!g) return cudaErrorInvalidValue;
  *id = graph_id_of(*g);
  return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int vgpu_graph_exec_id_v1(void* exec, unsigned int* id) {
  if (!id || !exec) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const auto it = g_graph_execs.find(exec);
  if (it == g_graph_execs.end()) return cudaErrorInvalidValue;
  *id = graph_id_of(*it->second);
  return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int vgpu_graph_node_ids_v1(void* node, unsigned int* local_id, unsigned long long* tools_id, void** graph) {
  if (!node) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const auto* n = static_cast<const GraphNodeRec*>(node);
  GraphRec* g = holder_of(n);
  if (!g) return cudaErrorInvalidValue;
  size_t index = 0;
  while (index < g->nodes.size() && g->nodes[index].get() != n) ++index;
  if (local_id) *local_id = static_cast<unsigned int>(index);
  if (tools_id) *tools_id = (uint64_t{graph_id_of(*g)} << 32) | index;
  if (graph) *graph = g;
  return cudaSuccess;
}

// The graph as a DOT drawing: one node per node, one edge per dependency. It
// used to print an empty graph, which is a picture of nothing.
static cudaError_t cudaGraphDebugDotPrint_traced(cudaGraph_t graph, const char* path, unsigned int /*p2*/) {
  if (!path) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  GraphRec* g = graph_from(graph);
  if (!g) return cudaErrorInvalidValue;
  std::FILE* f = std::fopen(path, "w");
  if (!f) return cudaErrorOperatingSystem;
  const auto label = [](cudaGraphNodeType t) {
    switch (t) {
      case cudaGraphNodeTypeKernel: return "KERNEL";
      case cudaGraphNodeTypeMemcpy: return "MEMCPY";
      case cudaGraphNodeTypeMemset: return "MEMSET";
      case cudaGraphNodeTypeHost: return "HOST";
      case cudaGraphNodeTypeGraph: return "GRAPH";
      case cudaGraphNodeTypeEmpty: return "EMPTY";
      case cudaGraphNodeTypeEventRecord: return "EVENT_RECORD";
      case cudaGraphNodeTypeWaitEvent: return "WAIT_EVENT";
#if CUDART_VERSION >= 12030
      case cudaGraphNodeTypeConditional: return "CONDITIONAL";
#endif
      default: return "NODE";
    }
  };
  std::map<const GraphNodeRec*, size_t> index;
  for (size_t i = 0; i < g->nodes.size(); ++i) index[g->nodes[i].get()] = i;
  std::fprintf(f, "digraph dot {\n");
  for (size_t i = 0; i < g->nodes.size(); ++i)
    std::fprintf(f, "  \"graph_%zu\" [label=\"%zu\\n%s\"]\n", i, i, label(g->nodes[i]->type));
  for (size_t i = 0; i < g->nodes.size(); ++i)
    for (const GraphNodeRec* d : g->nodes[i]->deps)
      std::fprintf(f, "  \"graph_%zu\" -> \"graph_%zu\"\n", index[d], i);
  std::fprintf(f, "}\n");
  std::fclose(f);
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char* path, unsigned int p2) {
  return traced_call("cudaGraphDebugDotPrint", cudaGraphDebugDotPrint_traced, graph, path, p2);
}

// ---- user objects and libraries (CUDA 12): see the table above ----

static cudaError_t cudaUserObjectCreate_traced(cudaUserObject_t* object_out, void* ptr, cudaHostFn_t destroy, unsigned int initialRefcount, unsigned int flags) {
  if (!object_out || !destroy || initialRefcount == 0 || (flags & ~cudaUserObjectNoDestructorSync))
    return cudaErrorInvalidValue;
  auto* handle = new char;   // a handle no other object can share
  const auto obj = reinterpret_cast<cudaUserObject_t>(handle);
  std::lock_guard<std::mutex> lock(g_uo_mu);
  g_user_objects[obj] = {destroy, ptr, initialRefcount};
  *object_out = obj;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaUserObjectCreate(cudaUserObject_t* object_out, void* ptr, cudaHostFn_t destroy, unsigned int initialRefcount, unsigned int flags) {
  return traced_call("cudaUserObjectCreate", cudaUserObjectCreate_traced, object_out, ptr, destroy, initialRefcount, flags);
}

static cudaError_t cudaUserObjectRetain_traced(cudaUserObject_t object, unsigned int count) {
  std::lock_guard<std::mutex> lock(g_uo_mu);
  auto it = g_user_objects.find(object);
  if (it == g_user_objects.end() || count == 0) return cudaErrorInvalidValue;
  it->second.refs += count;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaUserObjectRetain(cudaUserObject_t object, unsigned int count) {
  return traced_call("cudaUserObjectRetain", cudaUserObjectRetain_traced, object, count);
}

static cudaError_t cudaUserObjectRelease_traced(cudaUserObject_t object, unsigned int count) {
  return user_object_release(object, count);
}

VGPU_EXPORT cudaError_t cudaUserObjectRelease(cudaUserObject_t object, unsigned int count) {
  return traced_call("cudaUserObjectRelease", cudaUserObjectRelease_traced, object, count);
}

// The graph takes `count` references: new ones, or the caller's own with
// cudaGraphUserObjectMove.
static cudaError_t cudaGraphRetainUserObject_traced(cudaGraph_t graph, cudaUserObject_t object, unsigned int count, unsigned int flags) {
  if (!graph || count == 0 || (flags & ~static_cast<unsigned>(cudaGraphUserObjectMove))) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  if (!graph_from(graph)) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> uo_lock(g_uo_mu);
  auto it = g_user_objects.find(object);
  if (it == g_user_objects.end()) return cudaErrorInvalidValue;
  if (flags & cudaGraphUserObjectMove) {
    if (count > it->second.refs) return cudaErrorInvalidValue;   // the caller's references are the graph's now
  } else {
    it->second.refs += count;
  }
  g_graph_refs[static_cast<void*>(graph)][object] += count;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphRetainUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count, unsigned int flags) {
  return traced_call("cudaGraphRetainUserObject", cudaGraphRetainUserObject_traced, graph, object, count, flags);
}

static cudaError_t cudaGraphReleaseUserObject_traced(cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    auto g = g_graph_refs.find(static_cast<void*>(graph));
    if (g == g_graph_refs.end()) return cudaErrorInvalidValue;
    auto held = g->second.find(object);
    if (held == g->second.end() || count == 0 || count > held->second) return cudaErrorInvalidValue;
    if ((held->second -= count) == 0) g->second.erase(held);
  }
  return user_object_release(object, count);
}

VGPU_EXPORT cudaError_t cudaGraphReleaseUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  return traced_call("cudaGraphReleaseUserObject", cudaGraphReleaseUserObject_traced, graph, object, count);
}

// Toolkits before 12.8 declare none of these (no cudaLibrary_t, cudaJitOption, cudaLibraryOption or
// cudaKernelSetAttributeForDevice), so they are compiled only against 12.8 and later headers; a program
// built with an older toolkit cannot call them anyway.
#if CUDART_VERSION >= 12080
// The runtime's library API is the driver's, under the runtime's names: one
// simulated machine behind both (see shared_runtime.cpp).
namespace {
// The driver shim's entry point. Every framework has the driver loaded, and the
// runtime hands it its context (bind_driver_context); with none loaded there is
// nothing to forward to.
void* driver_symbol(const char* name) { return driver_dlsym(name); }
// CUresult and cudaError_t agree on every code these calls return.
cudaError_t from_driver(int r) { return static_cast<cudaError_t>(r); }
}  // namespace

static cudaError_t cudaLibraryLoadData_traced(cudaLibrary_t* library, const void* code, cudaJitOption* jitOptions, void** jitOptionsValues, unsigned int numJitOptions, cudaLibraryOption* libraryOptions, void** libraryOptionValues, unsigned int numLibraryOptions) {
  using Fn = int (*)(void**, const void*, void*, void**, unsigned, void*, void**, unsigned);
  auto fn = reinterpret_cast<Fn>(driver_symbol("cuLibraryLoadData"));
  if (!fn) return cudaErrorInitializationError;
  // through guard: the runtime starts, and the driver has this thread's context
  return guard("cudaLibraryLoadData", [&](State&) -> cudaError_t { return from_driver(fn(reinterpret_cast<void**>(library), code, jitOptions, jitOptionsValues, numJitOptions,
                        libraryOptions, libraryOptionValues, numLibraryOptions)); });
}

VGPU_EXPORT cudaError_t cudaLibraryLoadData(cudaLibrary_t* library, const void* code, cudaJitOption* jitOptions, void** jitOptionsValues, unsigned int numJitOptions, cudaLibraryOption* libraryOptions, void** libraryOptionValues, unsigned int numLibraryOptions) {
  return traced_call("cudaLibraryLoadData", cudaLibraryLoadData_traced, library, code, jitOptions, jitOptionsValues, numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
}

static cudaError_t cudaLibraryGetKernel_traced(cudaKernel_t* pKernel, cudaLibrary_t library, const char* name) {
  using Fn = int (*)(void**, void*, const char*);
  auto fn = reinterpret_cast<Fn>(driver_symbol("cuLibraryGetKernel"));
  if (!fn) return cudaErrorInitializationError;
  // through guard: the runtime starts, and the driver has this thread's context
  return guard("cudaLibraryGetKernel", [&](State&) -> cudaError_t { return from_driver(fn(reinterpret_cast<void**>(pKernel), library, name)); });
}

VGPU_EXPORT cudaError_t cudaLibraryGetKernel(cudaKernel_t* pKernel, cudaLibrary_t library, const char* name) {
  return traced_call("cudaLibraryGetKernel", cudaLibraryGetKernel_traced, pKernel, library, name);
}

static cudaError_t cudaLibraryUnload_traced(cudaLibrary_t library) {
  using Fn = int (*)(void*);
  auto fn = reinterpret_cast<Fn>(driver_symbol("cuLibraryUnload"));
  if (!fn) return cudaErrorInitializationError;
  // through guard: the runtime starts, and the driver has this thread's context
  return guard("cudaLibraryUnload", [&](State&) -> cudaError_t { return from_driver(fn(library)); });
}

VGPU_EXPORT cudaError_t cudaLibraryUnload(cudaLibrary_t library) {
  return traced_call("cudaLibraryUnload", cudaLibraryUnload_traced, library);
}

// cuKernelSetAttribute accepts and keeps nothing (a kernel handle's ceilings
// are not tracked), so this does too.
static cudaError_t cudaKernelSetAttributeForDevice_traced(cudaKernel_t kernel, cudaFuncAttribute attr, int value, int device) {
  using Fn = int (*)(int, int, void*, int);
  auto fn = reinterpret_cast<Fn>(driver_symbol("cuKernelSetAttribute"));
  if (!fn) return cudaErrorInitializationError;
  // through guard: the runtime starts, and the driver has this thread's context
  return guard("cudaKernelSetAttributeForDevice", [&](State&) -> cudaError_t { return from_driver(fn(static_cast<int>(attr), value, kernel, device)); });
}

VGPU_EXPORT cudaError_t cudaKernelSetAttributeForDevice(cudaKernel_t kernel, cudaFuncAttribute attr, int value, int device) {
  return traced_call("cudaKernelSetAttributeForDevice", cudaKernelSetAttributeForDevice_traced, kernel, attr, value, device);
}
#endif  // CUDART_VERSION >= 12080

// The graph's own records go with it (destroy_graph, below).
static cudaError_t cudaGraphDestroy_traced(cudaGraph_t graph) {
  std::unique_lock<std::mutex> lock(g_graph_mu);
  // A child graph belongs to the node that holds it; destroying it here would
  // free memory the node still points at.
  if (g_borrowed_graphs.count(static_cast<void*>(graph)) &&
      !g_graphs.count(static_cast<void*>(graph)))
    return cudaErrorInvalidValue;
  // A graph already destroyed, or never made, is not one (an RTX 3060: cudaErrorInvalidValue).
  if (!graph_from(graph) && !g_borrowed_graphs.count(static_cast<void*>(graph))) return cudaErrorInvalidValue;
  // Nor a graph a capture is adding to (cudaStreamBeginCaptureToGraph): an RTX
  // 3060 answers cudaErrorIllegalState until the capture ends.
  for (const auto& [origin, cap] : g_captures)
    if (cap->graph == static_cast<void*>(graph)) return cudaErrorIllegalState;
  destroy_graph(static_cast<void*>(graph));
  std::map<cudaUserObject_t, unsigned> held;
  if (auto it = g_graph_refs.find(static_cast<void*>(graph)); it != g_graph_refs.end()) {
    held = std::move(it->second);
    g_graph_refs.erase(it);
  }
  // Destructors run with the graph lock dropped: one may free other graphs.
  lock.unlock();
  user_objects_release_all(std::move(held));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  return traced_call("cudaGraphDestroy", cudaGraphDestroy_traced, graph);
}

namespace {
void destroy_graph(void* graph) {
  if (GraphRec* g = graph_from(static_cast<cudaGraph_t>(graph))) {
    if (g->prof_id) {
      graph_event(vgpu::profiling::Resource::GraphDestroyStarting, g);
      for (const auto& up : g->nodes) {
        graph_event(vgpu::profiling::Resource::GraphNodeDestroyStarting, g, nullptr, up.get());
        vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(up.get()));
      }
      vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(g));
    }
    forget_graph_tree(*g);
  }
  // Allocations this graph made outlive it, as CUDA documents: a program still
  // holding one frees it itself. What ends with the graph is the chance of ever
  // allocating at that address again, so the address can be given back -- by the
  // free that ends the allocation, or by the next trim.
  //
  // The graph's handle is its address, which the next graph created may well
  // be given. What still refers to this one -- its allocations, and the execs
  // instantiated from it, which keep auto-freeing on launch -- is moved to a
  // token no graph can have (graphs are aligned, the token odd). Left at the
  // address, a new graph there was taken for this one: its first
  // instantiation was refused as a second instantiation of a graph holding
  // memory (CUDA's graphMemoryFootprint sample, which destroys each graph
  // after instantiating it).
  //
  // Nor is an allocation's address done with while such an exec lives: it
  // allocates there on every launch. Only when the last of them goes too
  // (cudaGraphExecDestroy) can nothing allocate there again. CUDA's
  // graphMemoryNodes sample relaunches an exec whose graph it destroyed, after
  // freeing the allocation outside the graph, and that launch found no record
  // of the allocation.
  static uintptr_t tombstones = 0;
  void* const gone = reinterpret_cast<void*>((++tombstones << 1) | 1);
  bool instantiated = false;
  for (auto& [exec_handle, source] : g_exec_source)
    if (source == graph) {
      source = gone;
      instantiated = true;
    }
  {
    std::lock_guard<std::mutex> mem_lock(g_graph_mem_mu);
    for (auto& [va, a] : g_graph_allocs)
      if (a.owner == graph) {
        a.owner_gone = !instantiated;
        a.owner = gone;
      }
  }
  g_graphs.erase(graph);
}
}  // namespace
static cudaError_t cudaGraphExecDestroy_traced(cudaGraphExec_t exec) {
  if (const cudaError_t unsafe_ = capture_unsafe_gate("cudaGraphExecDestroy")) return unsafe_;
  std::unique_lock<std::mutex> lock(g_graph_mu);
  std::map<cudaUserObject_t, unsigned> held;
  if (auto it = g_exec_refs.find(static_cast<void*>(exec)); it != g_exec_refs.end()) {
    held = std::move(it->second);
    g_exec_refs.erase(it);
  }
  if (const auto ex = g_graph_execs.find(static_cast<void*>(exec)); ex != g_graph_execs.end() && ex->second->prof_id) {
    using R = vgpu::profiling::Resource;
    GraphRec& c = *ex->second;
    graph_event(R::GraphExecDestroyStarting, nullptr, nullptr, nullptr, nullptr, 0, nullptr, &c);
    graph_event(R::GraphDestroyStarting, &c);
    std::set<const GraphNodeRec*> dropped;
    const auto low = g_exec_lowered.find(static_cast<void*>(exec));
    if (low != g_exec_lowered.end()) {
      dropped = low->second->removed;
      LoweredGraph& l = *low->second;
      graph_event(R::GraphDestroyStarting, &l.handles.back());
      for (size_t i = 0; i + 1 < l.handles.size(); ++i) {
        graph_event(R::GraphNodeDestroyStarting, &l.handles.back(), nullptr, &l.handles[i]);
        vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(&l.handles[i]));
      }
      vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(&l.handles.back()));
      g_exec_lowered.erase(low);
    }
    for (const auto& up : c.nodes) {
      if (!dropped.count(up.get())) graph_event(R::GraphNodeDestroyStarting, &c, nullptr, up.get());
      vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(up.get()));
    }
    vgpu::profiling::forget_graph_object(reinterpret_cast<uint64_t>(&c));
  }
  g_graph_execs.erase(static_cast<void*>(exec));
  // The last exec of a destroyed graph: now nothing can allocate at that
  // graph's addresses again (see cudaGraphDestroy).
  if (const auto src = g_exec_source.find(static_cast<void*>(exec)); src != g_exec_source.end()) {
    void* const source = src->second;
    g_exec_source.erase(src);
    const bool last = std::none_of(g_exec_source.begin(), g_exec_source.end(),
                                   [&](const auto& kv) { return kv.second == source; });
    if (last && !g_graphs.count(source)) {
      std::lock_guard<std::mutex> mem_lock(g_graph_mem_mu);
      for (auto& [va, a] : g_graph_allocs)
        if (a.owner == source) a.owner_gone = true;
    }
  }
  g_exec_auto_free.erase(static_cast<void*>(exec));
  g_exec_flags.erase(static_cast<void*>(exec));
  g_device_graphs.erase(static_cast<void*>(exec));
  lock.unlock();
  r38seg::gone(static_cast<const void*>(exec));   // (round 38 part C, patch 0219)
  user_objects_release_all(std::move(held));
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
  return traced_call("cudaGraphExecDestroy", cudaGraphExecDestroy_traced, exec);
}
// The flags the executable graph was instantiated with.
static cudaError_t cudaGraphExecGetFlags_traced(cudaGraphExec_t exec, unsigned long long* flags) {
  if (!flags) return cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  const auto it = g_exec_flags.find(static_cast<void*>(exec));
  if (it == g_exec_flags.end()) return cudaErrorInvalidValue;
  *flags = it->second;
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaGraphExecGetFlags(cudaGraphExec_t exec, unsigned long long* flags) {
  return traced_call("cudaGraphExecGetFlags", cudaGraphExecGetFlags_traced, exec, flags);
}
#if CUDART_VERSION < 13000
// Deprecated (CUDA 7.5) and removed from CUDA 13's headers: on a device with double precision they do nothing.
// Measured with libcudart.so.12 (12.8) on an RTX 3060: both return cudaSuccess and leave the value alone,
// a null pointer included.
static cudaError_t cudaSetDoubleForDevice_traced(double*) { return cudaSuccess; }
VGPU_EXPORT cudaError_t cudaSetDoubleForDevice(double* d) {
  return traced_call("cudaSetDoubleForDevice", cudaSetDoubleForDevice_traced, d);
}
static cudaError_t cudaSetDoubleForHost_traced(double*) { return cudaSuccess; }
VGPU_EXPORT cudaError_t cudaSetDoubleForHost(double* d) {
  return traced_call("cudaSetDoubleForHost", cudaSetDoubleForHost_traced, d);
}
#endif
// What a library asks before it adds work to a stream that might be capturing:
// whether it is, which capture, the graph being built, and the nodes the next
// operation will depend on. With the graph and the dependencies a library can
// add its own nodes to the capture and then say they come next, which is what
// cudaStreamUpdateCaptureDependencies is for. This used to report an active
// capture with no graph and no dependencies, so a library that did that was
// handed a null graph.
static cudaError_t capture_info(cudaStream_t stream, cudaStreamCaptureStatus* status,
                                unsigned long long* id, cudaGraph_t* graph,
                                const cudaGraphNode_t** deps, const GraphEdgeABI** edgeData,
                                size_t* numDeps) {
  if (!status) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream, false)) return legacy_;
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) {
    *status = cudaStreamCaptureStatusNone;
    return cudaSuccess;   // the other outputs mean something only while capturing
  }
  GraphRec& g = *sc->cap->graph;
  *status = g.invalidated ? cudaStreamCaptureStatusInvalidated : cudaStreamCaptureStatusActive;
  if (id) *id = sc->cap->id;   // the same for every stream in the capture
  if (graph) *graph = static_cast<cudaGraph_t>(static_cast<void*>(&g));
  // This stream's own position. The array stays valid until the next call that
  // names this stream, which is what the API promises and why it is kept here.
  sc->deps_out.assign(sc->deps.size(), nullptr);
  sc->edges_out.assign(sc->deps.size(), GraphEdgeABI{});
  for (size_t i = 0; i < sc->deps.size(); ++i) {
    sc->deps_out[i] = reinterpret_cast<cudaGraphNode_t>(sc->deps[i]);
    if (const auto it = sc->next_edges.find(sc->deps[i]); it != sc->next_edges.end())
      put_edge(&sc->edges_out[i], it->second);
  }
  if (deps) *deps = sc->deps_out.empty() ? nullptr : sc->deps_out.data();
  if (edgeData) *edgeData = sc->edges_out.empty() ? nullptr : sc->edges_out.data();
  if (numDeps) *numDeps = sc->deps_out.size();
  return cudaSuccess;
}

// Replaces or extends the set of nodes the next captured operation depends on.
// The nodes have to be in the graph being captured: a dependency on anything
// else would join two graphs, which is not something a capture can do. The edge data, if
// given, is what the edges into that operation will carry; it is checked as
// cudaGraphAddDependencies checks it (the operation's type is not known yet, so a downstream node
// that could take the edge is assumed).
static cudaError_t update_capture_deps(cudaStream_t stream, cudaGraphNode_t* dependencies,
                                       const GraphEdgeABI* dependencyData, size_t numDependencies,
                                       unsigned int flags) {
  if (flags != cudaStreamAddCaptureDependencies && flags != cudaStreamSetCaptureDependencies)
    return cudaErrorInvalidValue;
  if (numDependencies && !dependencies) return cudaErrorInvalidValue;
  if (const cudaError_t legacy_ = legacy_capture_gate(stream)) return legacy_;
  const int cc = current_cc_major();
  std::lock_guard<std::mutex> lock(g_graph_mu);
  StreamCapture* sc = stream_capture(stream);
  if (!sc) return cudaErrorIllegalState;   // as documented
  const GraphRec& g = *sc->cap->graph;
  std::vector<GraphNodeRec*> named;
  for (size_t i = 0; i < numDependencies; ++i) {
    auto* n = reinterpret_cast<GraphNodeRec*>(dependencies[i]);
    if (!n || !g.holds(n)) return cudaErrorInvalidValue;
    if (const cudaError_t e = check_edge(edge_of(dependencyData, i), n->type, cudaGraphNodeTypeKernel, cc);
        e != cudaSuccess)
      return e;
    named.push_back(n);
  }
  if (flags == cudaStreamSetCaptureDependencies) {
    sc->deps.clear();
    sc->next_edges.clear();
  }
  for (size_t i = 0; i < named.size(); ++i) {
    GraphNodeRec* n = named[i];
    if (std::find(sc->deps.begin(), sc->deps.end(), n) == sc->deps.end()) sc->deps.push_back(n);
    if (const EdgeData e = edge_of(dependencyData, i); !e.is_default()) sc->next_edges[n] = e;
    else sc->next_edges.erase(n);
  }
  return cudaSuccess;
}

static cudaError_t cudaStreamIsCapturing_traced(cudaStream_t stream, cudaStreamCaptureStatus* status) {
  if (!status) return cudaErrorInvalidValue;   // measured on an RTX 3060, capturing or not
  if (const cudaError_t legacy_ = legacy_capture_gate(stream, false)) return legacy_;
  {
    // Measured on an RTX 3060: a capture that something invalidated reports so here too.
    std::lock_guard<std::mutex> lock(g_graph_mu);
    const StreamCapture* sc = stream_capture(stream);
    *status = !sc ? cudaStreamCaptureStatusNone
                  : sc->cap->graph->invalidated ? cudaStreamCaptureStatusInvalidated
                                                : cudaStreamCaptureStatusActive;
  }
  return cudaSuccess;
}

VGPU_EXPORT cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) {
  VGPU_NOTE_CALLER();
  return traced_call("cudaStreamIsCapturing", cudaStreamIsCapturing_traced, stream, status);
}

// The functions the toolkit declares and this library lacked (tests/lint/check_header_exports.py).
#include "runtime_sweep.inc"
// And the ones only the CUDA 13.2 header declares.
#include "runtime_132.inc"
// And the ones only the CUDA 13.3 and 13.4 headers declare.
#include "runtime_133.inc"

/* ===================================================================== */
/* Per-thread default stream                                             */
/* ===================================================================== */

// A program built with nvcc --default-stream per-thread (or with
// CUDA_API_PER_THREAD_DEFAULT_STREAM defined) calls these names instead:
// cudaMemcpy_ptds, cudaLaunchKernel_ptsz and the rest, where stream 0 is the
// calling thread's own default stream rather than the legacy one. Every
// stream here is synchronous, so the two defaults behave alike and each name
// is the plain function under another symbol. COLMAP builds this way.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattribute-alias"
#endif
#define VGPU_PT_ALIAS(name, target) \
  extern "C" __attribute__((visibility("default"))) void name() __attribute__((alias(#target)));
VGPU_PT_ALIAS(cudaMemcpy_ptds, cudaMemcpy)
VGPU_PT_ALIAS(cudaMemcpyToSymbol_ptds, cudaMemcpyToSymbol)
VGPU_PT_ALIAS(cudaMemcpyFromSymbol_ptds, cudaMemcpyFromSymbol)
VGPU_PT_ALIAS(cudaMemcpy2D_ptds, cudaMemcpy2D)
VGPU_PT_ALIAS(cudaMemcpy2DToArray_ptds, cudaMemcpy2DToArray)
VGPU_PT_ALIAS(cudaMemcpy2DFromArray_ptds, cudaMemcpy2DFromArray)
VGPU_PT_ALIAS(cudaMemcpy3D_ptds, cudaMemcpy3D)
VGPU_PT_ALIAS(cudaMemcpy3DPeer_ptds, cudaMemcpy3DPeer)
VGPU_PT_ALIAS(cudaMemset_ptds, cudaMemset)
VGPU_PT_ALIAS(cudaMemset2D_ptds, cudaMemset2D)
VGPU_PT_ALIAS(cudaMemset3D_ptds, cudaMemset3D)
VGPU_PT_ALIAS(cudaMemset3DAsync_ptsz, cudaMemset3DAsync)
VGPU_PT_ALIAS(cudaStreamBeginRecaptureToGraph_ptsz, cudaStreamBeginRecaptureToGraph)
VGPU_PT_ALIAS(cudaMemcpy2DToArrayAsync_ptsz, cudaMemcpy2DToArrayAsync)
VGPU_PT_ALIAS(cudaMemcpy2DFromArrayAsync_ptsz, cudaMemcpy2DFromArrayAsync)
VGPU_PT_ALIAS(cudaMemcpy2DArrayToArray_ptds, cudaMemcpy2DArrayToArray)
VGPU_PT_ALIAS(cudaMemcpyPeer_ptds, cudaMemcpyPeer)
VGPU_PT_ALIAS(cudaMemcpyToArray_ptds, cudaMemcpyToArray)
VGPU_PT_ALIAS(cudaMemcpyFromArray_ptds, cudaMemcpyFromArray)
VGPU_PT_ALIAS(cudaMemcpyArrayToArray_ptds, cudaMemcpyArrayToArray)
VGPU_PT_ALIAS(cudaMemcpyToArrayAsync_ptsz, cudaMemcpyToArrayAsync)
VGPU_PT_ALIAS(cudaMemcpyFromArrayAsync_ptsz, cudaMemcpyFromArrayAsync)
VGPU_PT_ALIAS(cudaStreamAttachMemAsync_ptsz, cudaStreamAttachMemAsync)
VGPU_PT_ALIAS(cudaMemcpyAsync_ptsz, cudaMemcpyAsync)
VGPU_PT_ALIAS(cudaMemcpyToSymbolAsync_ptsz, cudaMemcpyToSymbolAsync)
VGPU_PT_ALIAS(cudaMemcpyFromSymbolAsync_ptsz, cudaMemcpyFromSymbolAsync)
VGPU_PT_ALIAS(cudaMemcpy2DAsync_ptsz, cudaMemcpy2DAsync)
VGPU_PT_ALIAS(cudaMemcpy3DAsync_ptsz, cudaMemcpy3DAsync)
VGPU_PT_ALIAS(cudaMemcpy3DPeerAsync_ptsz, cudaMemcpy3DPeerAsync)
VGPU_PT_ALIAS(cudaMemsetAsync_ptsz, cudaMemsetAsync)
VGPU_PT_ALIAS(cudaMemset2DAsync_ptsz, cudaMemset2DAsync)
VGPU_PT_ALIAS(cudaStreamQuery_ptsz, cudaStreamQuery)
VGPU_PT_ALIAS(cudaStreamGetFlags_ptsz, cudaStreamGetFlags)
VGPU_PT_ALIAS(cudaStreamGetId_ptsz, cudaStreamGetId)
VGPU_PT_ALIAS(cudaStreamGetPriority_ptsz, cudaStreamGetPriority)
VGPU_PT_ALIAS(cudaEventRecord_ptsz, cudaEventRecord)
VGPU_PT_ALIAS(cudaEventRecordWithFlags_ptsz, cudaEventRecordWithFlags)
VGPU_PT_ALIAS(cudaStreamWaitEvent_ptsz, cudaStreamWaitEvent)
VGPU_PT_ALIAS(cudaStreamAddCallback_ptsz, cudaStreamAddCallback)
VGPU_PT_ALIAS(cudaStreamSynchronize_ptsz, cudaStreamSynchronize)
VGPU_PT_ALIAS(cudaLaunchKernel_ptsz, cudaLaunchKernel)
VGPU_PT_ALIAS(cudaLaunchKernelExC_ptsz, cudaLaunchKernelExC)
VGPU_PT_ALIAS(cudaLaunchHostFunc_ptsz, cudaLaunchHostFunc)
VGPU_PT_ALIAS(cudaMemPrefetchAsync_ptsz, cudaMemPrefetchAsync)
VGPU_PT_ALIAS(cudaGraphLaunch_ptsz, cudaGraphLaunch)
VGPU_PT_ALIAS(cudaGraphUpload_ptsz, cudaGraphUpload)
VGPU_PT_ALIAS(cudaStreamBeginCapture_ptsz, cudaStreamBeginCapture)
VGPU_PT_ALIAS(cudaStreamEndCapture_ptsz, cudaStreamEndCapture)
VGPU_PT_ALIAS(cudaStreamIsCapturing_ptsz, cudaStreamIsCapturing)
VGPU_PT_ALIAS(cudaStreamGetCaptureInfo_v2_ptsz, cudaStreamGetCaptureInfo_v2)
VGPU_PT_ALIAS(cudaMallocAsync_ptsz, cudaMallocAsync)
VGPU_PT_ALIAS(cudaFreeAsync_ptsz, cudaFreeAsync)
VGPU_PT_ALIAS(cudaMallocFromPoolAsync_ptsz, cudaMallocFromPoolAsync)
VGPU_PT_ALIAS(cudaLaunchCooperativeKernel_ptsz, cudaLaunchCooperativeKernel)
VGPU_PT_ALIAS(cudaMemcpyPeerAsync_ptsz, cudaMemcpyPeerAsync)
VGPU_PT_ALIAS(cudaStreamCopyAttributes_ptsz, cudaStreamCopyAttributes)
VGPU_PT_ALIAS(cudaStreamGetAttribute_ptsz, cudaStreamGetAttribute)
VGPU_PT_ALIAS(cudaStreamSetAttribute_ptsz, cudaStreamSetAttribute)
VGPU_PT_ALIAS(cudaStreamUpdateCaptureDependencies_ptsz, cudaStreamUpdateCaptureDependencies)
VGPU_PT_ALIAS(cudaGraphInstantiateWithParams_ptsz, cudaGraphInstantiateWithParams)
#if CUDART_VERSION >= 12050
VGPU_PT_ALIAS(cudaGetDriverEntryPointByVersion_ptsz, cudaGetDriverEntryPointByVersion)
#endif
VGPU_PT_ALIAS(cudaGetDriverEntryPoint_ptsz, cudaGetDriverEntryPoint)
// CUDA 12's headers spell these two with a _v2 (the plain name is the v1 parameter structure), and the shim's
// definitions are named by that macro, so the alias names the _v2 form there.
#if CUDART_VERSION >= 13000
VGPU_PT_ALIAS(cudaSignalExternalSemaphoresAsync_ptsz, cudaSignalExternalSemaphoresAsync)
#else
VGPU_PT_ALIAS(cudaSignalExternalSemaphoresAsync_v2_ptsz, cudaSignalExternalSemaphoresAsync_v2)
#endif
#if CUDART_VERSION >= 13000
VGPU_PT_ALIAS(cudaStreamGetCaptureInfo_ptsz, cudaStreamGetCaptureInfo)
#endif
VGPU_PT_ALIAS(cudaStreamGetDevice_ptsz, cudaStreamGetDevice)
#if CUDART_VERSION >= 13000
VGPU_PT_ALIAS(cudaWaitExternalSemaphoresAsync_ptsz, cudaWaitExternalSemaphoresAsync)
#else
VGPU_PT_ALIAS(cudaWaitExternalSemaphoresAsync_v2_ptsz, cudaWaitExternalSemaphoresAsync_v2)
#endif
#if CUDART_VERSION >= 12030
VGPU_PT_ALIAS(cudaStreamBeginCaptureToGraph_ptsz, cudaStreamBeginCaptureToGraph)
#endif
// CUDA 12.2 to 12.9 spell the location-taking prefetch and the capture queries with edge data under _v2 / _v3
// names (CUDA 13 gave them the plain names, aliased above), and a program built with the per-thread default stream
// calls their _ptsz forms.
#if CUDART_VERSION >= 12020 && CUDART_VERSION < 13000
VGPU_PT_ALIAS(cudaMemPrefetchAsync_v2_ptsz, cudaMemPrefetchAsync_v2)
#endif
#if CUDART_VERSION >= 12030 && CUDART_VERSION < 13000
VGPU_PT_ALIAS(cudaStreamGetCaptureInfo_v3_ptsz, cudaStreamGetCaptureInfo_v3)
VGPU_PT_ALIAS(cudaStreamUpdateCaptureDependencies_v2_ptsz, cudaStreamUpdateCaptureDependencies_v2)
#endif
#if CUDART_VERSION >= 12080
VGPU_PT_ALIAS(cudaMemcpyBatchAsync_ptsz, cudaMemcpyBatchAsync)
VGPU_PT_ALIAS(cudaMemcpy3DBatchAsync_ptsz, cudaMemcpy3DBatchAsync)
#endif
#if CUDART_VERSION >= 13000
VGPU_PT_ALIAS(cudaMemPrefetchBatchAsync_ptsz, cudaMemPrefetchBatchAsync)
VGPU_PT_ALIAS(cudaMemDiscardBatchAsync_ptsz, cudaMemDiscardBatchAsync)
VGPU_PT_ALIAS(cudaMemDiscardAndPrefetchBatchAsync_ptsz, cudaMemDiscardAndPrefetchBatchAsync)
#endif
#undef VGPU_PT_ALIAS
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
