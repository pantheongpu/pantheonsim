// Host-GPU mode, `exact` (docs/perf-design/09-host-gpu-spike.md): a launch whose kernel passes the eligibility scan and whose
// size rule says the card path wins runs on the machine's real GPU, on the simulator's own device memory.
// `turbo` (docs/perf-design/12-host-gpu-turbo.md) is the same machinery with a wider eligibility scan (kernels whose result is the card's, not the
// simulator's bits) and a verify that compares by tolerance; every safety check, the size rule and the residency protocol are shared.
//
// How, in this first form (write-through, no state between launches): the simulator's device memory stays the truth. For a launch
// every live allocation is copied to the card at the same virtual address (the driver's virtual-memory calls reserve the
// simulator's device window and back the granules in use), the kernel runs there from the module's own cubin, and what changed
// is copied back into the simulator. A launch that fails on the card changes nothing and runs in the simulator after all.
// The real driver is loaded next to the shim with dlopen (RTLD_DEEPBIND: its symbols are its own), from a thread that is given
// a deadline, because a reservation outside the card's address range can hang instead of failing (WSL2).
#include "vgpu/host_gpu_rt.hpp"
#include "vgpu/runtime/host_gpu_r28_fusion_cpu.hpp"   // (round 28 part T, patch 0076)

#include <dirent.h>
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <initializer_list>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <thread>
#include <unordered_map>

#include <atomic>
extern char** environ;

#include "vgpu/error.hpp"
#include "vgpu/exec/devrt.hpp"
#include "vgpu/exec/worker_pool.hpp"
#include "vgpu/exec/oll40_card.hpp"   // (turbo patch 0248)
#include "vgpu/host_gpu_env.hpp"
#include "vgpu/env_r37.hpp"   // (round 37 part M, patch 0207)
#include "vgpu/host_gpu_r36_queues.hpp"   // (round 36 part X7, patch 0187)
#include "vgpu/host_gpu_history.hpp"
#include "vgpu/host_gpu_idiom.hpp"
#include "vgpu/host_gpu_cards.hpp"
#include "vgpu/host_gpu_image.hpp"
#include "vgpu/host_gpu_ptxcard.hpp"
#include "vgpu/host_gpu_regcall.hpp"
#include "vgpu/host_gpu_r37_fwspeed.hpp"   // (round 37 part G, patch 0201)
#include "vgpu/host_gpu_rates.hpp"
#include "vgpu/host_gpu_rows.hpp"
#include "vgpu/host_gpu_r25.hpp"   // (round 25)
#include "vgpu/host_gpu_r26_all.hpp"   // (round 26 part C)
#include "vgpu/host_gpu_r26_libs.hpp"   // (round 26 part D)
#include "vgpu/host_gpu_r28_libs2.hpp"   // (round 28 part Q)
#include "vgpu/host_gpu_r36_nsnames.hpp"   // (round 36 part C7, patch 0195)
#include "vgpu/host_gpu_r37_libresolve.hpp"   // (round 37 part N, patch 0208)
#include "vgpu/host_gpu_r36_nskeys.hpp"  // (round 36 part E4)
#include "vgpu/host_gpu_r28_settle.hpp"   // (round 28 part W)
#include "vgpu/host_gpu_r28_torchk.hpp"   // (round 28 part X)
#include "vgpu/host_gpu_r36_torchhelp.hpp"   // (round 36 part Q6, patch 0180)
#include "vgpu/host_gpu_r36_frameworks.hpp"   // (round 36 part C7, patch 0192)
#include "vgpu/host_gpu_r30_libq.hpp"   // (round 30 part F, patch 0105)
#include "vgpu/host_gpu_r37_libstay.hpp"   // (round 37 part H, patch 0202)
#include "vgpu/host_gpu_r28_prefill.hpp"   // (round 28 part AA, patch 0083)
#include "vgpu/host_gpu_r28_prefill2.hpp"   // (round 28 part AE, patch 0084)
#include "vgpu/host_gpu_r29_thin.hpp"   // (round 29 part C, patch 0093)
#include "vgpu/host_gpu_r30_load.hpp"   // (round 30 part E, patch 0104)
#include "vgpu/host_gpu_r28_ergocard.hpp"   // (round 28 part AD, patch 0086)
#include "vgpu/host_gpu_r38_sibling.hpp"   // (round 38 part H, patch 0225)
#include "vgpu/host_gpu_r29_ergo2.hpp"   // (round 29 part D, patch 0094)
#include "vgpu/host_gpu_r30_launch.hpp"   // (round 30 part A, patch 0100)
#include "vgpu/host_gpu_r30_firstfwd.hpp"   // (round 30 part H, patch 0107)
#include "host_gpu_r29_ergo2_ptx.inc"   // (round 29 part D: kR29Ergo2Ptx, tools/card-ergo2/regen.sh)
#include "vgpu/host_gpu_r26_graph.hpp"   // (round 26, patch 0062)
#include "vgpu/host_gpu_r28_load.hpp"   // (round 28 part R, patch 0074: the card's PTX text prepared ahead of the first forward)
#include "vgpu/host_gpu_r30_ollbig.hpp"   // (round 30 part B, patch 0101: VGPU_HOST_GPU_LOADALL, VGPU_HOST_GPU_LIBSPAN)
#include "vgpu/host_gpu_r26_big.hpp"   // (round 26, part big)
#include "vgpu/host_gpu_r38_bigroute.hpp"   // (round 38 part A, patch 0217)
#include "vgpu/host_gpu_r38_notice.hpp"
#include "vgpu/host_gpu_r26_home.hpp"    // (round 26, patch 0064)
#include "vgpu/host_gpu_r27_jit.hpp"     // (round 27 part H, patch 0065)
#include "vgpu/host_gpu_r27_vars.hpp"    // (round 27 part H, patch 0065)
#include "vgpu/host_gpu_r27_route_table.hpp"   // (round 27 part J, patch 0067: the router and its table)
#include "vgpu/host_gpu_r33_tf32prewarm.hpp"   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM)
#include "vgpu/host_gpu_r28_bigcard.hpp"   // (round 28 part M, patch 0069)
#include "vgpu/host_gpu_r39_rpcmov.hpp"   // (round 39 part f, patch 0256)
#include "vgpu/host_gpu_r39_samecode.hpp"   // (round 39 part c, patch 0253)
#include "vgpu/host_gpu_r28_callabs.hpp"   // (round 28 part AC, patch 0085)
#include "vgpu/host_gpu_r29_verify.hpp"   // (round 29 part B, patch 0092)
#include "vgpu/host_gpu_r29_prefill4.hpp"   // (round 29 part B, patch 0092)
#include "vgpu/host_gpu_r30_simnames.hpp"   // (round 30 part I, patch 0108: VGPU_HOST_GPU_SIM_NAMES)
#include "vgpu/host_gpu_r32_allback.hpp"   // (round 32 part C, patch 0119: VGPU_HOST_GPU_ALLBACK)
#include "vgpu/host_gpu_r33_allback1.hpp"   // (round 33 part E, patch 0124: VGPU_HOST_GPU_ALLBACK_RECORD)
#include "vgpu/host_gpu_r28_passthru_graph.hpp"   // (round 28 part U, patch 0077: pass-through, copy nodes in card graphs)
#include "vgpu/host_gpu_r28_launchq.hpp"   // (round 28 part O, patch 0071)
#include "vgpu/host_gpu_r28_memtrack.hpp"   // (round 28 part P, patch 0072: lazy pulls, exact reads)
#include "vgpu/host_gpu_r28_cold.hpp"   // (round 28 part S, patch 0075: the card's PTX compiled a kernel at a time, in the background)
#include "vgpu/host_gpu_r34_kahead.hpp"   // (round 34 part Q, patch 0137: VGPU_HOST_GPU_SECONDRUN_AHEAD)
#include "vgpu/host_gpu_r28_route2.hpp"        // (round 28 part V, patch 0078: VGPU_HOST_GPU_ROUTE2, docs/route2-r28.md)
#include "vgpu/host_gpu_r38_routefile.hpp"     // (round 38 part T, patch 0231: VGPU_HOST_GPU_ROUTEFILE, docs/routefile-r38.md)
#include "vgpu/host_gpu_r28_multi2.hpp"   // (round 28 part Z, patch 0082: copies between two devices' cards, peer links)
#include "vgpu/host_gpu_r29_multi3.hpp"   // (round 29 part G, patch 0111: several cards on a fast link)
#include "vgpu/host_gpu_r32_wmapscan.hpp"   // (round 32 part D, patch 0120: VGPU_HOST_GPU_WMAPSCAN)
#include "vgpu/host_gpu_r36_unback.hpp"      // (round 36 part B7, patch 0194: VGPU_HOST_GPU_UNBACK)
#include "vgpu/host_gpu_r38_split.hpp"   // (round 38 part B, patch 0218)
#include "vgpu/host_gpu_r36_eventtime.hpp"   // (round 36 part U, patch 0157: VGPU_HOST_GPU_EVENTTIME)
#include "vgpu/host_gpu_r33_parseahead.hpp"   // (round 33 part B, patch 0122)
#include "vgpu/host_gpu_r36_newlen.hpp"   // (round 36 part R6, patch 0181)
#include "vgpu/host_gpu_r38_prefill.hpp"   // (round 38 part C, patch 0219)
#include "vgpu/host_gpu_r34_coldstart.hpp"   // (round 34 part S, patch 0139: VGPU_HOST_GPU_COLDSTART)
#include "vgpu/host_gpu_r35_settle.hpp"   // (round 35 part B, patch 0146: VGPU_HOST_GPU_SETTLESCAN, VGPU_HOST_GPU_SIMFLOOR)
#include "vgpu/host_gpu_r33_warmlock.hpp"   // (round 33 part F, patch 0125: VGPU_HOST_GPU_WARMLOCK)
#include "vgpu/host_gpu_r34_safewarm.hpp"   // (round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM)
#include "vgpu/host_gpu_r34_secondrun.hpp"   // (round 34 part F, patch 0132: VGPU_HOST_GPU_SECONDRUN)
#include "vgpu/host_gpu_r35_secondrun.hpp"   // (round 35 part F, patch 0150: SECONDRUN only on a card that finalizes, sm_100+)
#include "vgpu/host_gpu_r39_trialahead.hpp"   // (round 39 part a, patch 0257: VGPU_HOST_GPU_TRIALAHEAD)
#include "vgpu/host_gpu_r36_afterrun.hpp"   // (round 36 part Q, patch 0152: VGPU_HOST_GPU_AFTERRUN)
#include "vgpu/host_gpu_r34_launchcost.hpp"   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST_PROF)
#include "vgpu/host_gpu_r34_copyov.hpp"   // (round 34 part U, patch 0141: VGPU_HOST_GPU_PULLPIPE, VGPU_HOST_GPU_PUSHFILL)
#include "vgpu/host_gpu_r34_graphbound.hpp"   // (round 34 part V, patch 0142: VGPU_HOST_GPU_GRAPHBOUND)
#include "vgpu/host_gpu_r35_graphpred.hpp"   // (round 35 part D, patch 0148: VGPU_HOST_GPU_GRAPHPRED)
#include "vgpu/host_gpu_r36_router.hpp"   // (round 36 part L, patch 0161: ROUTE_EXITCOST, HOSTMEMO, GRAPHWHOLE)
#include "vgpu/host_gpu_r37_archtile.hpp"   // (round 37 part D, patch 0199: cub and thrust kernels of another architecture's build)
#include "vgpu/host_gpu_r36_torchfirst.hpp"   // (round 36 part L5, patch 0176: VGPU_HOST_GPU_TORCHFIRST)
#include "vgpu/host_gpu_r38_histroute.hpp"    // (round 38 part U, patch 0236: VGPU_HOST_GPU_HISTROUTE)
#include "vgpu/host_gpu_r39_rent.hpp"         // (round 39 part G, patch 0247: VGPU_HOST_GPU_ROUTE_RENT)
#include "vgpu/host_gpu_r36_torchdec.hpp"   // (round 36 part M5, patch 0177: VGPU_HOST_GPU_HELPKEEP, VGPU_HOST_GPU_LAUNCHREP)
#include "vgpu/host_gpu_r36_helper.hpp"   // (round 36 part V, patch 0158: VGPU_HOST_GPU_HELPER)
#include "vgpu/host_gpu_r36_cutguard.hpp"   // (round 36 part Z7, patch 0191: VGPU_HOST_GPU_CUTGUARD)
#include "vgpu/host_gpu_r37_drvpath.hpp"   // (round 37 part J, patch 0204: VGPU_HOST_GPU_DRVPATH)
#include "vgpu/host_gpu_r38_smallbig.hpp"  // (round 38 part S, patch 0229: VGPU_HOST_GPU_CARDSTORES, _CARDEDGES, _GRAPHSAME)
#include "vgpu/host_gpu_r37_lane.hpp"      // (... VGPU_HOST_GPU_LAUNCHLANE)
#include "vgpu/host_gpu_r38_latesite.hpp"   // (round 38 part D, patch 0220)
#include "vgpu/host_gpu_r38_readq.hpp"     // (round 38 part D, patch 0220: VGPU_HOST_GPU_READQ)
#include "vgpu/host_gpu_r36_cardregs.hpp"   // (round 36 part P6, patch 0179: VGPU_HOST_GPU_CARDREGS)
#include "vgpu/host_gpu_r38_notice.hpp"   // (round 38 part J, patch 0227: VGPU_HOST_GPU_NOTICE)
#include "vgpu/host_gpu_r35_heapwarm.hpp"   // (round 35 part E, patch 0149: VGPU_HOST_GPU_HEAPWARM)
// The member lists in the host_gpu_*_members.inc files name this file's own driver types; they are one translation unit with it.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif

namespace vgpu::exec {
bool ptx_host_kernel_known(const ptx::EntryFn& fn);   // round 18: src/exec/interpreter.cpp (patch 0031's host kernels)
}
#include "vgpu/host_gpu_resident.hpp"
#include "vgpu/host_gpu_source.hpp"
#include "vgpu/host_gpu_track.hpp"
#include "vgpu/sass/exec.hpp"

namespace vgpu::hostgpu {

std::atomic<uint64_t>& kernel_faults() {   // (round 37 part I, patch 0211)
  static std::atomic<uint64_t> n{0};
  return n;
}
void note_launch_error(const Error& e) {
  switch (e.code()) {
    case Err::InvalidPointer:
    case Err::UseAfterFree:
    case Err::OutOfBounds:
    case Err::MisalignedAccess:
    case Err::UninitializedRegister:
    case Err::DataRace:
    case Err::Trap:
    case Err::IllegalInstruction:
    case Err::DeviceAssert:
    case Err::ExecLimit:
    case Err::EccUncorrectable:
    case Err::DeviceLost:
    case Err::Internal:
      kernel_faults().fetch_add(1, std::memory_order_relaxed);
      break;
    default:
      break;
  }
}
namespace {

// The few driver types and calls used, declared here so that this file needs no CUDA header (the simulator builds without one).
using CUresult = int;
using CUdevice = int;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUdeviceptr = unsigned long long;
using CUhandle = unsigned long long;
using CUevent = struct CUevent_st*;   // (round 23: the pinned copies' events, host_gpu_rows_members.inc)
using CUstream = struct CUstream_st*;

struct CUmemLocation { int type; int id; };
struct CUmemAllocationProp {
  int type;
  int requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
};
struct CUmemAccessDesc { CUmemLocation location; int flags; };

constexpr uint64_t kGranule = 2ull << 20;
// Turbo mode (section 25): kernels run on the card while the program has memory mapped with cuMemMap (VGPU_HOST_GPU_VMM=0 keeps every launch in the simulator, the rule before).
constexpr bool kVmmDefault = false;
constexpr int kCudaErrorAssert = 710, kCudaErrorLaunchFailure = 719;   // CUDA_ERROR_ASSERT, CUDA_ERROR_LAUNCH_FAILED (cuda.h)
constexpr int kAttrMultiprocessors = 16, kAttrCcMajor = 75, kAttrCcMinor = 76;
constexpr int kFuncAttrMaxDynamicShared = 8;
// (cuda.h CUdevice_attribute and CUfunction_attribute)
constexpr int kAttrMaxThreads = 1, kAttrMaxBlockX = 2, kAttrMaxGridX = 5, kAttrMaxRegisters = 12, kAttrSharedOptin = 97, kAttrCooperative = 95;
constexpr unsigned kHostRegisterDeviceMap = 2;   // CU_MEMHOSTREGISTER_DEVICEMAP
constexpr int kFuncAttrMaxThreads = 0, kFuncAttrSharedSize = 1, kFuncAttrNumRegs = 4;

#include "host_gpu_r26_libs_ns.inc"   // (round 26 part D, docs/card-libs-r26.md: the driver in a namespace of its own)

struct Api {
  void* lib = nullptr;
  CUresult (*cuInit)(unsigned) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetCount)(int*) = nullptr;   // (turbo mode with several cards; not required: without it the card count is unknown and only slot 0 is served)
  CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuCtxSynchronize)() = nullptr;
  CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
  CUresult (*cuMemCreate)(CUhandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUhandle, unsigned long long) = nullptr;
  CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
  CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t) = nullptr;
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
  CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;
  CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
  CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
  CUresult (*cuModuleGetGlobal)(CUdeviceptr*, size_t*, CUmodule, const char*) = nullptr;   // (a module's __constant__ banks, Round sp66)
  CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
  CUresult (*cuFuncGetAttribute)(int*, int, CUfunction) = nullptr;   // (turbo mode's fit check; not required: without it nothing is sent in turbo mode)
  // (turbo mode's cooperative launches and mapped host memory; not required: without one of them those launches stay in the simulator)
  CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**) = nullptr;
  CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction, int, size_t) = nullptr;
  CUresult (*cuMemHostRegister)(void*, size_t, unsigned) = nullptr;
  CUresult (*cuMemHostUnregister)(void*) = nullptr;
  CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr*, void*, unsigned) = nullptr;
  CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;   // (round 17: the write map of the program's PTX kernels; not required: without it nothing is recorded)
  // (round 23: copies to the card through pinned staging; not required: without them the copies go as before)
  CUresult (*cuMemHostAlloc)(void**, size_t, unsigned) = nullptr;
  CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
  CUresult (*cuEventCreate)(CUevent*, unsigned) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventSynchronize)(CUevent) = nullptr;
  // (round 27, patch 0065: the PTX .version the driver takes; not required: without it nothing is lowered)
  CUresult (*cuDriverGetVersion)(int*) = nullptr;
  CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = nullptr;   // (round 36, patch 0163; not required)
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;   // (round 36, patch 0179; not required, and not in the helper's table)

  bool load(const char* path) {
    lib = r26_open_driver(path);   // (round 26: dlopen as before, or dlmopen in turbo mode with the card's libraries)
    if (!lib) return false;
    // The names the driver exports: cuda.h renames these calls to their _v2 versions with a macro, and the plain names are the
    // old 32-bit-size ones.
#define VGPU_HG_SYM(n) \
  if (!(n = reinterpret_cast<decltype(n)>(dlsym(lib, #n)))) return false;
#define VGPU_HG_SYM_V2(n) \
  if (!(n = reinterpret_cast<decltype(n)>(dlsym(lib, #n "_v2")))) return false;
    VGPU_HG_SYM(cuInit) VGPU_HG_SYM(cuDeviceGet) VGPU_HG_SYM(cuDeviceGetAttribute) VGPU_HG_SYM(cuDevicePrimaryCtxRetain)
    VGPU_HG_SYM(cuCtxSetCurrent) VGPU_HG_SYM(cuCtxSynchronize) VGPU_HG_SYM(cuMemAddressReserve) VGPU_HG_SYM(cuMemCreate)
    VGPU_HG_SYM(cuMemMap) VGPU_HG_SYM(cuMemSetAccess) VGPU_HG_SYM_V2(cuMemsetD8) VGPU_HG_SYM_V2(cuMemcpyHtoD) VGPU_HG_SYM_V2(cuMemcpyDtoH)
    VGPU_HG_SYM_V2(cuMemGetInfo) VGPU_HG_SYM(cuModuleLoadData) VGPU_HG_SYM(cuModuleGetFunction) VGPU_HG_SYM(cuFuncSetAttribute)
    VGPU_HG_SYM(cuLaunchKernel) VGPU_HG_SYM_V2(cuModuleGetGlobal) VGPU_HG_SYM_V2(cuMemcpyDtoD)
#undef VGPU_HG_SYM
#undef VGPU_HG_SYM_V2
    cuFuncGetAttribute = reinterpret_cast<decltype(cuFuncGetAttribute)>(dlsym(lib, "cuFuncGetAttribute"));
    cuDeviceGetCount = reinterpret_cast<decltype(cuDeviceGetCount)>(dlsym(lib, "cuDeviceGetCount"));
    cuLaunchCooperativeKernel = reinterpret_cast<decltype(cuLaunchCooperativeKernel)>(dlsym(lib, "cuLaunchCooperativeKernel"));
    cuOccupancyMaxActiveBlocksPerMultiprocessor = reinterpret_cast<decltype(cuOccupancyMaxActiveBlocksPerMultiprocessor)>(dlsym(lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor"));
    cuMemHostRegister = reinterpret_cast<decltype(cuMemHostRegister)>(dlsym(lib, "cuMemHostRegister_v2"));
    cuMemHostUnregister = reinterpret_cast<decltype(cuMemHostUnregister)>(dlsym(lib, "cuMemHostUnregister"));
    cuMemHostGetDevicePointer = reinterpret_cast<decltype(cuMemHostGetDevicePointer)>(dlsym(lib, "cuMemHostGetDevicePointer_v2"));
    cuMemAlloc = reinterpret_cast<decltype(cuMemAlloc)>(dlsym(lib, "cuMemAlloc_v2"));
    cuMemHostAlloc = reinterpret_cast<decltype(cuMemHostAlloc)>(dlsym(lib, "cuMemHostAlloc"));
    cuMemcpyHtoDAsync = reinterpret_cast<decltype(cuMemcpyHtoDAsync)>(dlsym(lib, "cuMemcpyHtoDAsync_v2"));
    cuEventCreate = reinterpret_cast<decltype(cuEventCreate)>(dlsym(lib, "cuEventCreate"));
    cuEventRecord = reinterpret_cast<decltype(cuEventRecord)>(dlsym(lib, "cuEventRecord"));
    cuEventSynchronize = reinterpret_cast<decltype(cuEventSynchronize)>(dlsym(lib, "cuEventSynchronize"));
    cuDriverGetVersion = reinterpret_cast<decltype(cuDriverGetVersion)>(dlsym(lib, "cuDriverGetVersion"));   // (round 27)
    cuModuleLoadDataEx = reinterpret_cast<decltype(cuModuleLoadDataEx)>(dlsym(lib, "cuModuleLoadDataEx"));   // (round 36, patch 0163)
    cuModuleUnload = reinterpret_cast<decltype(cuModuleUnload)>(dlsym(lib, "cuModuleUnload"));   // (round 36, patch 0179)
    return true;
  }
};

// VGPU_HOST_GPU_TRACE=<file> (spike, step A): the stream of allocations, frees, host copies and launches, for an offline model of the transfers
// a persistent card copy would still need (docs/perf-design/data/round13/residency_model.py). Events the mode itself causes are not recorded.
thread_local bool t_internal = false;
FILE* g_trace_file = nullptr;
std::mutex g_trace_mu;
void trace_hook(char op, uint64_t a, uint64_t b) {
  if (t_internal || !g_trace_file) return;
  std::lock_guard<std::mutex> g(g_trace_mu);
  std::fprintf(g_trace_file, "%c %llx %llx\n", op, static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
}
// Installed when the library loads, so the allocations and copies before the first launch are in the trace.
struct TraceInit {
  TraceInit() {
    const char* tf = std::getenv("VGPU_HOST_GPU_TRACE");
    if (!tf || !*tf) return;
    g_trace_file = std::fopen(tf, "w");
    if (!g_trace_file) return;
    std::setvbuf(g_trace_file, nullptr, _IOFBF, 1 << 20);
    set_mem_trace(trace_hook);
    std::atexit([] { std::lock_guard<std::mutex> g(g_trace_mu); std::fflush(g_trace_file); });
  }
} g_trace_init;
struct InternalScope {
  bool prev;
  InternalScope() : prev(t_internal) { t_internal = true; }
  ~InternalScope() { t_internal = prev; }
};

// What launch() learned of the launch this thread is about to hand to the simulator, for sample_plan and sample_decide (which the same thread calls next).
struct SampleHint {
  bool set = false;
  uint64_t blocks = 0, live = 0, instrs = 0;
  uint32_t threads_per_block = 0;
  bool back_edge = false;
  bool loop = false;
  double static_s = 0;       // the static estimate (static_sim_seconds)
  unsigned samples = 0;
  double age_s = 0;
  bool affordable = true;    // whether the kernel's loop and the static floor or the process's age allow the sample (log and always sample without asking)
  bool inside = false;       // sampled inside its blocks (Round sp61): `probe` is what the copy follows
  bool bounded = false;      // bounded blocks (Round sp75): a run of a block is stopped at a limit
  bool small = false;        // ... of a grid under kSampleMinBlocks with no followed loop (sample_bounded_small)
  double need_s = 0;         // ... for which a block must last long enough for the launch to last this (sample_need_seconds)
  double bound_turns = 1;    // SampleCandidate::bound_turns
  exec::BlockProbe probe;
};
thread_local SampleHint t_sample_hint;
// The sample of the launch this thread's simulator is about to run whole, for the log line note_simulated prints (what it said, what the launch took).
struct LastSample {
  bool set = false;
  SampleHint hint;
  Sample sample{};
  uint64_t ran = 0;
  double first_block_s = 0, wall_s = 0, fork_s = 0, estimate_s = 0;
  bool answered = false, would_send = false;
  exec::LaunchPart part;     // what the copy reported (the readings of a sample inside the blocks)
};
thread_local LastSample t_last_sample;
// The fields a sample inside the blocks adds to its host_gpu_sample line (Round sp61): the blocks read, the warps followed and not, the steps and turns
// left they read, the measured warp's steps and turns, and what that makes of a turn and a step. All 0 for a sample of whole blocks.
std::string inside_fields(const SampleHint& h, const exec::LaunchPart& p) {
  double steps = 0, turns = 0;
  const uint64_t n = std::min<uint64_t>(p.next, exec::LaunchPart::kReadings);
  for (uint64_t i = 0; i < n && h.inside; ++i) {
    steps += p.readings[i].steps;
    turns += p.readings[i].turns;
  }
  char b[560];
  std::snprintf(b, sizeof b, " inside=%d bound_turns=%.0f followed=%llu unfollowed=%llu read_steps=%.0f read_turns=%.0f measure_steps=%llu measure_turns=%.0f measure_s=%.6f left=%d per_turn=%.1f step_ns=%.3f small=%d unfinished=%d block_limit_s=%.6f",
                h.inside ? 1 : 0, h.inside ? h.bound_turns : 0.0, static_cast<unsigned long long>(h.inside ? p.warps_followed : 0), static_cast<unsigned long long>(h.inside ? p.warps_unfollowed : 0), steps, turns,
                static_cast<unsigned long long>(h.inside ? p.measure.steps : 0), h.inside ? p.measure.turns : 0.0, h.inside ? p.measure.seconds : 0.0, h.inside && p.measure.left ? 1 : 0,
                h.inside ? exec::steps_per_turn(p.measure) : 0.0, h.inside ? 1e9 * exec::seconds_per_step(p.measure) : 0.0, h.small ? 1 : 0, p.unfinished ? 1 : 0, p.block_limit_used_s);
  return b;
}
const std::chrono::steady_clock::time_point g_loaded = std::chrono::steady_clock::now();   // (the library's load: the process's age is counted from it)

bool quiet() {
  const char* q = std::getenv("VGPU_QUIET");
  return q && *q && *q != '0';
}
bool logging() {   // (read once: every launch asks several times, and a getenv is a scan of the environment)
  static const bool on = [] {
    const char* q = std::getenv("VGPU_HOST_GPU_LOG");
    return q && *q && *q != '0';
  }();
  return on;
}
// VGPU_HOST_GPU_LOG=2: also the SASS text of a kernel the exact set refuses for an SFU instruction (to read what the instruction is part of).
bool logging_code() {
  const char* q = std::getenv("VGPU_HOST_GPU_LOG");
  return q && std::string(q) == "2";
}

// ---- program history (docs/perf-design/12-host-gpu-turbo.md section 17; vgpu/host_gpu_history.hpp) ----
// The fatbins the program registered, hashed in registration order by note_program_image (the shim's __cudaRegisterFatBinary, before main): the program's identity, known
// before any module is loaded, which is when the driver would start. A program that loads its modules through the driver API after its device exists has no identity here
// and no history (it behaves as without one).
std::mutex g_prog_mu;
history::Hasher g_prog_hash;
size_t g_prog_images = 0, g_prog_bytes = 0;
bool g_prog_unkeyed = false;
std::string history_dir() {
  static const std::string dir = history::directory_from(std::getenv("VGPU_HOST_GPU_HISTORY"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
  return dir;
}
// The card's model without the driver (that is the point): the PCI vendor and device ids of the NVIDIA display devices (sysfs), and the kernel module's version line
// when /proc has it. [documented: sysfs ABI; measured only on the A10G rig] VGPU_HOST_GPU_HISTORY_CARD=<text> stands in for both (tests). Empty: the model cannot be
// read, and there is no history.
std::string card_model_text() {
  if (const char* v = std::getenv("VGPU_HOST_GPU_HISTORY_CARD"); v && *v) return v;
  std::vector<std::string> ids;
  if (DIR* d = ::opendir("/sys/bus/pci/devices")) {
    const auto word = [](const std::string& path) {
      std::string t;
      if (FILE* f = std::fopen(path.c_str(), "r")) {
        char b[32];
        if (std::fgets(b, sizeof b, f)) t = b;
        std::fclose(f);
      }
      while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
      return t;
    };
    while (const dirent* e = ::readdir(d)) {
      if (e->d_name[0] == '.') continue;
      const std::string base = std::string("/sys/bus/pci/devices/") + e->d_name + "/";
      if (word(base + "vendor") != "0x10de") continue;
      const std::string cls = word(base + "class");
      if (cls.compare(0, 4, "0x03") != 0) continue;
      ids.push_back("10de:" + word(base + "device"));
    }
    ::closedir(d);
  }
  if (ids.empty()) return "";
  std::sort(ids.begin(), ids.end());
  std::string t;
  for (const std::string& i : ids) t += i + ";";
  if (FILE* f = std::fopen("/proc/driver/nvidia/version", "r")) {
    char b[256];
    if (std::fgets(b, sizeof b, f)) t += b;
    std::fclose(f);
  }
  return t;
}
// What of the environment changes where a launch runs: every VGPU_HOST_GPU_* variable but the ones that only say where to write or what to print.
uint64_t decision_env_hash() {
  std::vector<std::string> v;
  const r37env::Walk walk;
  for (char** e = r37env::entries(); *e; ++e) {
    if (std::strncmp(*e, "VGPU_HOST_GPU_", 14) != 0) continue;
    if (!std::strncmp(*e, "VGPU_HOST_GPU_HISTORY", 21) || !std::strncmp(*e, "VGPU_HOST_GPU_LOG=", 18) || !std::strncmp(*e, "VGPU_HOST_GPU_PRESTART=", 23) ||
        !std::strncmp(*e, "VGPU_HOST_GPU_LIBCUDA=", 22) || !std::strncmp(*e, "VGPU_HOST_GPU_PROC_VERSION=", 27))
      continue;
    v.push_back(*e);
  }
  std::sort(v.begin(), v.end());
  history::Hasher h;
  for (const std::string& s : v) h.text(s + "\n");
  return h.h;
}
// Turbo mode runs every card launch on the null stream, one at a time, so the driver's work queues (CUDA_DEVICE_MAX_CONNECTIONS) are not used for concurrency, and creating and tearing them
// down is most of the driver's fixed cost: on an A10G (driver 595) a bfs process took 0.24 s with the variable unset, 0.155 s with 1 (0.175 with 2, 0.21 with 4, 0.28 with 8, 0.76 with 32), of
// which cuDevicePrimaryCtxRetain 95 ms against 47 ms [measured, docs section 17.3]. So the driver's start thread sets it to 1 for the driver, unless the user has set it (to any value, an
// empty one included), and takes it out again as soon as cuInit has returned: the driver reads it there and nowhere later [measured, section 27: removed right after cuInit, the start,
// the context and the end of the process cost what they cost with it kept, 0.178 s against 0.177 s; unset 0.27 s]. It is the driver's setting, not the program's: a child process the
// program starts (a real-GPU job, a launcher script) must keep the driver's own queue count, with which streams that wait on one another run concurrently and with 1 they do not
// [measured, section 27: 200 ms against 250 ms]. A child spawned while cuInit runs (the first 0.05 to 0.1 s of the driver's start) still inherits it [measured, section 27]. The variable
// is given its name from the start thread, and no thread of this library calls setenv, unsetenv or putenv once the process has more than one (patch 0035, vgpu/host_gpu_env.hpp).
// [measured, round 17, glibc 2.39: setenv of a new name reallocates the environment's array at every call, whatever a setenv and unsetenv at start-up left behind, and getenv takes no
// lock; the start thread's setenv killed 4 of 150 fresh PyTorch processes, whose main thread was in getenv on the freed array (docs/ergo-bigcard.md). The comment that stood here
// said "glibc's setenv reuses its own array when the new count fits", marked inferred; it does not.] So the constructor below, which runs while the library is loaded, plants both
// of the driver's variables under names nobody reads, and the threads that used to call setenv and unsetenv now flip one byte of the name (EnvSlot::show, EnvSlot::hide).
// Round 36 part X7 (patch 0187, docs/queues-r36.md): VGPU_HOST_GPU_QUEUES gives another count than 1 (vgpu/host_gpu_r36_queues.hpp).
bool cudnn_loaded() {
  bool found = false;
  dl_iterate_phdr([](dl_phdr_info* i, size_t, void* out) { return r36q::is_cudnn(i->dlpi_name) ? (*static_cast<bool*>(out) = true, 1) : 0; }, &found);
  return found;
}
std::mutex g_queue_mu;
int g_queue_users = 0;
bool g_queue_set = false;
EnvSlot g_queue_slot;   // cUDA_DEVICE_MAX_CONNECTIONS=1 <-> CUDA_DEVICE_MAX_CONNECTIONS=1
EnvSlot g_cache_slot;   // cUDA_CACHE_PATH=<history>/cuda-cache -> CUDA_CACHE_PATH=... (shown by hist_init when the directory could be made; never hidden again)
// (Round 36, patch 0189.) The environment of the driver's own C library (r26_ns_with_keys): copied before the driver's start thread is made, by the thread that asks for the
// start. The entries turbo flips for the driver are the program's own strings, so that show() and hide() reach it; every other string is a copy.
std::atomic<char**> g_r36ls_env{nullptr};
char** r36ls_take_env() {
  char** e = g_r36ls_env.load(std::memory_order_acquire);
  if (e) return e;
  char** n = r36ls::LiveEnv::copy(&environ, {g_queue_slot.entry(), g_cache_slot.entry()});
  return g_r36ls_env.compare_exchange_strong(e, n) ? n : e;   // (the loser's copy is small and stays)
}
void driver_queue_count_begin() {
  std::lock_guard<std::mutex> g(g_queue_mu);
  if (g_queue_users++ != 0) return;
  if (g_queue_slot.planted() && r36q::setting() == r36q::kAuto) {
    static_assert(r36q::kDefault < 10 && r36q::kAutoLibs < 10);   // (put: the same length as the planted "1")
    const int n = r36q::count(r36q::kAuto, cudnn_loaded());
    g_queue_slot.put(std::to_string(n));
  }
  g_queue_set = g_queue_slot.show();   // (false when the user or the program has set the variable: theirs stays)
  if (logging()) {
    const char* v = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    std::fprintf(stderr, "host_gpu: work queues asked of the driver: %s%s\n", v && *v ? v : "its own count", g_queue_set || !v ? "" : " (the user's)");
  }
}
void driver_queue_count_end() {
  std::lock_guard<std::mutex> g(g_queue_mu);
  if (--g_queue_users != 0 || !g_queue_set) return;
  g_queue_set = false;
  g_queue_slot.hide();   // (only our own entry: a program that has set the variable since replaced our entry and keeps what it set)
}
__attribute__((constructor)) void plant_driver_environment() {
  const char* m = std::getenv("VGPU_HOST_GPU");
  if (!m || std::string(m) != "turbo") return;
  if (const int n = r36q::count(r36q::setting(), false); n > 0) g_queue_slot.plant("CUDA_DEVICE_MAX_CONNECTIONS", std::to_string(n), true);
  // The driver's compile cache beside the history (hist_init). A static of this file must not be used here (the constructor may run before it is made), so the
  // directory is worked out from the environment again: the same function, the same answer.
  if (!std::getenv("CUDA_CACHE_PATH") && !std::getenv("CUDA_CACHE_DISABLE")) {
    const std::string dir = history::directory_from(std::getenv("VGPU_HOST_GPU_HISTORY"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
    if (!dir.empty()) g_cache_slot.plant("CUDA_CACHE_PATH", dir + "/cuda-cache");
  }
}
bool kernel_fault_code(int r) { return r == 700 || r == 715 || r == 716 || r == 717 || r == 718 || r == 719; }   // [documented] illegal address, instruction, misaligned, address space, pc, launch failure

// Round 15: the product kernels the card runs for the cuBLAS shim (tools/card-gemm/host_gpu_gemm.cu), as PTX text the driver compiles for the host's card.
#include "host_gpu_gemm_ptx.inc"

}  // namespace

// The index of the instruction at pc (decoded with pc = 16 * index), or -1.
static int64_t code_index(int64_t pc, size_t count) { return pc >= 0 && pc % 16 == 0 && static_cast<uint64_t>(pc) / 16 < count ? pc / 16 : -1; }

namespace {
// How many simulated devices have a runtime (turbo mode with several cards). With more than one, a launch on a card is not waited for (Impl::settle): the cards of the
// different devices then run at the same time. With one device a launch is waited for, as it always was.
std::atomic<int> g_runtimes{0};
#include "host_gpu_r37_libresolve.inc"   // (round 37 part N, patch 0208)
#include "host_gpu_r36_helper.inc"   // (round 36 part V, patch 0158: VGPU_HOST_GPU_HELPER)
}  // namespace

struct Runtime::Impl : CardGate {
  Api api;
  CUcontext ctx = nullptr;
  uint64_t window_base = 0;
  uint64_t mapped_end = 0;   // granules [window_base, mapped_end) are backed (Backing::run_end)
  Stats stats;
  Costs costs = Costs::short_launches();
  SimTimeTable sim_times;
  std::map<std::string, double> card_kernel_s;
  std::map<std::string, unsigned> slow_launches;   // per kernel: card launches in a row that did not pay off (offload_ends)
  std::map<std::string, double> card_real_s;   // the least time of a launch after the first (card_time_to_keep)
  double keep_card_time(const std::string& kernel, double measured_s, bool first, double sim_s) {
    const auto it = card_real_s.find(kernel);
    const double t = card_time_to_keep(measured_s, first, it == card_real_s.end() ? std::nullopt : std::optional<double>(it->second), sim_s, costs);
    if (!first && costs.kernel_prior_ratio > 0) card_real_s[kernel] = t;
    return t;
  }
  TrafficTable traffic;
  std::set<std::string> banned;   // kernels whose offloaded launch took longer than the simulator was expected to
  std::map<const void*, CUmodule> modules;   // by module_key
  // Why a launch stays in the simulator before the size rule is asked: a safety check (the launch's shape, the module, memory the card does not hold),
  // or the kernel's code.
  // `Image` (turbo mode): no image of the module runs on the card, or the one that does cannot be given what the simulator holds of the module.
  enum class Refused : uint8_t { No, Safety, Code, Image };
  struct Verdict {
    bool ok = false;
    uint64_t instrs = 0;
    bool runnable = false;   // everything but the instruction scan passed: the card could run it
    bool back_edge = false;  // the code has a loop (a branch to itself or an earlier instruction)
    bool loop = false;       // ... a real one: a cycle in its flow (code_has_loop)
    exec::BlockProbe probe;  // its top-level counted loops, for a sample inside its blocks (find_probe_loops); count 0: none
    Refused kind = Refused::No;
    TurboRefusal rr = TurboRefusal::None;   // Code: which class of instruction (in exact mode: what turbo mode would say with its defaults)
    const char* why = "";                       // the reason given on a later launch of the same kernel
    std::string why_text;                       // ... when it is made for this kernel (`why` then points here)
    bool printf = false;                        // it reaches vprintf (turbo mode): stdout is flushed before its launch on the card
    bool trap = false;                          // it can assert or trap (turbo mode, section 20): a card failure with 710 or 719 is the program's own failure
    bool trap_only = false;                     // class never only by BPT, and admitted otherwise: a cooperative launch runs it (grid.sync() traps only outside one)
  };
  // VGPU_HOST_GPU_LOG: what kept each kernel's launches in the simulator, with the simulator's seconds (one host_gpu_kept line per kernel and
  // reason at exit), for a census of what the mode still cannot send.
  struct Kept {
    uint64_t launches = 0;
    double sim_s = 0;
  };
  std::map<std::pair<std::string, std::string>, Kept> kept;

  // What a module holds besides code, for the reason a launch is refused: its variables by kind, its external functions, and which of them the
  // kernel itself reaches (sass::reachable: the call graph and the kernel's CALL relocations).
  static std::string module_detail(const sass::Module& m, const std::string& kernel) {
    std::set<std::string> held, reached;
    for (const sass::CubinSymbol& s : m.cubin.symbols) {
      if (s.function || s.name.empty() || s.name[0] == '.' || !m.symbol_va.count(s.name)) continue;
      const bool constant = s.section.rfind(".nv.constant", 0) == 0;
      held.insert(s.managed ? "__managed__" : s.name[0] == '$' ? "string literals" : constant ? "__constant__" : "__device__");
    }
    for (const std::string& e : m.cubin.externs)
      held.insert(extern_kind_name(extern_kind(e, exec::devrt::lookup(e) != exec::devrt::Fn::None)));
    if (m.device_launches) held.insert("device-side launch");
    for (const std::string& f : sass::reachable(m, kernel))
      if (std::find(m.cubin.externs.begin(), m.cubin.externs.end(), f) != m.cubin.externs.end() || exec::devrt::lookup(f) != exec::devrt::Fn::None)
        reached.insert(extern_kind_name(extern_kind(f, exec::devrt::lookup(f) != exec::devrt::Fn::None)));
    const auto join = [](const std::set<std::string>& s) {
      std::string o;
      for (const std::string& x : s) o += (o.empty() ? "" : ", ") + x;
      return o.empty() ? std::string("none") : o;
    };
    return "module holds " + join(held) + "; kernel reaches " + join(reached);
  }
  Mode mode = Mode::Exact;
  TurboSwitches sw;      // turbo mode's switches; the defaults in exact mode (where they only class the refusals for the summary)
  Tolerance tol;           // turbo mode's verify (VGPU_HOST_GPU_ATOL, VGPU_HOST_GPU_RTOL)
  struct KernelTol {
    TolReport rep;
    unsigned said = 0;     // launches outside tolerance already reported without VGPU_HOST_GPU_LOG
  };
  std::map<std::string, KernelTol> tol_by_kernel;

  // VGPU_HOST_GPU_TIMEOUT (seconds; turbo mode: 600 unless set, exact mode: none unless set). cuCtxSynchronize has no deadline, a kernel on the card
  // cannot be cancelled, and with a kernel still running the card's memory cannot be read back, so there is nothing to fall back to: when a launch has
  // been on the card for longer than the limit the process says so and ends, instead of hanging without a word. Exact mode had no such launch to fear
  // beyond the program's own (the card computes the simulator's bits, so it loops exactly when the simulator would); in turbo mode a loop that waits
  // on a value the card computes differently, or on a lock another thread never gives back, is the card's to run.
  struct Watchdog {
    std::mutex mu;
    std::condition_variable cv;
    double limit_s = 0;
    bool started = false, armed = false;
    std::chrono::steady_clock::time_point deadline{};
    std::string kernel;
    // (round 36 part U7, patch 0184: a launch known before, `k` kept for the process, armed at `now`. The thread runs since the first arm; it reads these three without
    // the lock's order, so the deadline is written before the flag.)
    std::atomic<int64_t> kept_deadline_ns{0};   // 0: not armed this way
    std::atomic<const std::string*> kept_kernel{nullptr};
    void arm_kept(const std::string* k, std::chrono::steady_clock::time_point now) {
      if (limit_s <= 0) return;
      if (!started) return arm(*k);
      kept_kernel.store(k, std::memory_order_relaxed);
      kept_deadline_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count() + static_cast<int64_t>(limit_s * 1e9), std::memory_order_release);
    }
    // (the thread, mu held: the later of the two arms is the launch on the card now)
    void take_kept() {
      const int64_t ns = kept_deadline_ns.load(std::memory_order_acquire);
      if (!ns) return;
      const std::chrono::steady_clock::time_point d{std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(ns))};
      if (armed && deadline >= d) return;
      deadline = d;
      armed = true;
      if (const std::string* const k = kept_kernel.load(std::memory_order_relaxed)) kernel = *k;
    }
    void arm(const std::string& k) {
      if (limit_s <= 0) return;
      std::lock_guard<std::mutex> g(mu);
      kernel = k;
      deadline = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(limit_s));
      armed = true;
      if (!started) {
        started = true;
        std::thread([this] { run(); }).detach();
        cv.notify_all();
      }
      // (round 26 part C: no wake-up per launch; the thread looks every poll() at most, so a launch is caught at most poll() late. A notify per arm and
      // disarm was 10 % of mini-Ergo's decode loop with every launch on the card: perf, docs/card-all-r26.md section 3.)
    }
    std::chrono::milliseconds poll() const { return std::chrono::milliseconds(static_cast<int64_t>(std::clamp(limit_s * 1000.0 / 8.0, 10.0, 1000.0))); }
    void disarm() {
      if (limit_s <= 0) return;
      std::lock_guard<std::mutex> g(mu);
      armed = false;
      kept_deadline_ns.store(0, std::memory_order_relaxed);   // (patch 0184)
    }
    void run() {
      std::unique_lock<std::mutex> lk(mu);
      for (;;) {
        take_kept();   // (patch 0184)
        if (!armed) {
          cv.wait_for(lk, poll());
          continue;
        }
        const auto until = deadline;
        cv.wait_until(lk, std::min(until, std::chrono::steady_clock::now() + poll()));
        take_kept();   // (patch 0184)
        if (armed && deadline == until && std::chrono::steady_clock::now() >= until) {
          std::fprintf(stderr,
                       "host_gpu: %s has been on the card for more than %g s (VGPU_HOST_GPU_TIMEOUT): a kernel on the card cannot be cancelled and its memory cannot be read back; the process ends. "
                       "A kernel that waits for blocks the card cannot hold at once (a persistent or spin-barrier kernel sized for a larger simulated profile) or for another stream "
                       "hangs this way; VGPU_HOST_GPU_FIT=0 keeps such kernels in the simulator (docs/perf-design/12-host-gpu-turbo.md section 15)\n",
                       kernel.c_str(), limit_s);
          std::fflush(nullptr);
          _exit(124);
        }
      }
    }
  } watchdog;
  std::map<std::pair<const void*, std::string>, Verdict> eligible;   // by module_key and kernel
  GateLock mu;   // shared: the gate's accesses that change nothing (before_access); exclusive: everything else
  uint64_t max_bytes = 2ull << 30;
  bool dead = false;
  uint32_t multiprocessors = 0;   // of the simulated profile (and the card: start() checks they agree)
  // The card copy outlives a launch (docs/perf-design/09-host-gpu-spike.md section 4) unless VGPU_HOST_GPU_WRITE_THROUGH=1.
  bool resident = true;
  bool side_said = false;
  OffloadPolicy policy;      // round 12: the size of a launch under which it stays in the simulator (VGPU_HOST_GPU_MIN_THREADS, _MIN_WORK)
  uint64_t policy_kept = 0, policy_cost_kept = 0;
  uint64_t policy_early = 0;   // round 18: of policy_kept, before the verdict (launch)
  bool early_policy = true;    // round 18: VGPU_HOST_GPU_EARLY_POLICY
  // Round 18: a kernel's size in the simulator's own code (instructions, and whether its flow has a loop), for the policy's test before the verdict.
  struct SimShape {
    bool known = false, loop = false;
    uint64_t instrs = 0;
  };
  std::map<std::pair<const void*, std::string>, SimShape> sim_shapes;
  SimShape sim_shape(const ptx::EntryFn& fn) {
    const auto key = std::make_pair(fn.sass->uid.key(), fn.name);
    if (const auto it = sim_shapes.find(key); it != sim_shapes.end()) return it->second;
    SimShape sh;
    const auto ci = fn.sass->code_index.find(".text." + fn.name);
    if (ci != fn.sass->code_index.end() && ci->second < fn.sass->code.size()) {
      const sass::Code& code = fn.sass->code[ci->second];
      sh.known = true;
      sh.instrs = code.count;
      std::vector<FlowInsn> flow(code.count);
      bool indirect = false;
      for (size_t i = 0; i < flow.size(); ++i) {   // (the flow of kernel_eligible, on this code)
        const sass::Instr& ins = code.instr(i);
        const bool always = ins.guard == sass::kPT;
        if (ins.op == sass::Op::BRA) {
          int64_t label = -1;
          bool other = false;
          for (const auto& o : ins.src) {
            if (o.kind == sass::Kind::Label) label = o.imm;
            else other = true;
          }
          if (const int64_t to = code_index(label, code.count); to < 0) flow[i].indirect = indirect = true;
          else flow[i].target = to;
          flow[i].falls_through = !always || other;
        } else if (ins.op == sass::Op::BRX || ins.op == sass::Op::CALL || ins.op == sass::Op::RET) {
          flow[i].indirect = indirect = true;
        } else if (ins.op == sass::Op::EXIT) {
          flow[i].falls_through = !always;
        }
      }
      sh.loop = indirect || (has_reachable_back_edge(flow) && code_has_loop(flow));
    }
    return sim_shapes.emplace(key, sh).first->second;
  }
  SideChanges side;          // section 29: changes of side that moved much memory (VGPU_HOST_GPU_ALT=0 turns the rule off)
  bool streak_rule = true;   // VGPU_HOST_GPU_STREAK=0: a launch in a card streak is judged like any other (the rule before Round sp65)
  MemoryManager* gate_mem = nullptr;
  using Res = Tracked;   // (vgpu/host_gpu_track.hpp)
  TrackedMap res;
  // Scratch for the copies between the card and the simulator, kept across launches: a fresh 16 to 32 MiB vector per launch is an mmap, a zero fill and a
  // page fault per page each time (4.7 s of system time in 1,400 launches of PolyBench LU, against 0.6 s with the write-through path).
  std::vector<uint8_t> pull_buf, push_buf, sim_buf;
  bool verify_card_ran = false;   // verify + resident: this launch ran on the card and the simulator runs it next, on memory that is the truth
  struct Last {
    bool in_set = false;
    double card_s = -1;
    uint32_t threads_per_block = 0;   // (for the trace's launch line: what the first-launch and sampling rules read)
    uint64_t instrs = 0;
    bool loop = false;
    std::string kept;   // why the launch stays in the simulator (the host_gpu_kept census, VGPU_HOST_GPU_LOG)
  } last;
  // The simulator time spent so far in launches of exact-set kernels that stayed in the simulator: the ski-rental account of should_offload_with_start (host_gpu.hpp).
  double eligible_sim_spent_s = 0;
  // VGPU_HOST_GPU_VERIFY=1 runs the launches the mode would offload on the card and then in the simulator, and compares the memory
  // (the simulator's result is the one the program gets); =all does it for every kernel the card can run, in or out of the exact set.
  int verify = 0;
  // VGPU_HOST_GPU_STATIC=1: a kernel the simulator has not run is estimated from its code and grid. NOT a lower bound (threads that leave early
  // execute less: PolyBench 3DCONV was 38x slower with it), so it is an experiment switch, off by default.
  bool static_estimate = false;
  // VGPU_HOST_GPU_NO_FIRST_LAUNCH=1: the first launch of a kernel is always the simulator's (the behaviour before the first-launch rule; for A/B runs).
  bool first_launch_off = false;
  // ---- a sampled launch (vgpu/host_gpu.hpp "The first blocks of a launch, timed") ----
  // VGPU_HOST_GPU_SAMPLE: 0 samples nothing (the rule before sp60b). `log` samples and decides but sends no launch for it, and prints one
  // host_gpu_sample line a sampled launch (what was measured, what would have been done, what the launch then took): a model of the rule with no card.
  // `always` samples whatever the process's age (sample_affordable is not asked), for tests and experiments; `log` does not ask it either and
  // prints what it would have said.
  // `whole` samples by whole blocks only, never inside them (the rule of Round sp60b, for A/B runs of Round sp61).
  enum class SampleMode : uint8_t { On, Off, Log, Always, Whole } sample_mode = SampleMode::On;
  size_t copies_running_at_exit = 0;   // sampled copies that had answered and not yet ended when the process came to its end (they were waited for)
  bool sample_block = true;       // bounded blocks (Round sp75); VGPU_HOST_GPU_SAMPLE_BLOCK=0: the copy runs whole blocks, however long (the rule before)
  uint64_t big_threads = kFirstBigThreads;   // VGPU_HOST_GPU_FIRST_BIG=<threads>; 0: the rule before #659 (a big launch is not sampled in a young process)
  bool sample_started = true;   // a launch is sampled with the driver up too (Round sp76; sample_allowed); VGPU_HOST_GPU_SAMPLE_STARTED=0: never once the start has begun (the rule before)
  double sample_spent_s = 0;      // what the samples of this process have cost
  double sample_dearest_s = 0;    // the dearest of them
  struct Decision;
  bool launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const double* forced_sim_s);
  // (returns why the launch is not sampled, for the census; null when it is)
  const char* consider_sample(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, const Decision& dec, uint64_t blocks, MemoryManager& mem);
  std::map<std::string, unsigned> nosample_said;   // VGPU_HOST_GPU_LOG: host_gpu_nosample lines printed per kernel (the first two launches of each)
  // VGPU_HOST_GPU_LOG: what the mode itself costs a program whose launches stay in the simulator (the host_gpu_overhead line; pantheonsim #662):
  // the seconds spent deciding the launches that stayed, of which in the scan of each kernel's code (kernel_eligible), and after them (note_simulated).
  double log_decide_s = 0, log_scan_s = 0, log_note_s = 0;
  uint64_t log_kept = 0;

  struct Pending {
    bool active = false, in_exact_set = false;
    std::string kernel;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    // The card's bytes of every range, copied back after the launch. Kept across launches by reset() (sp67): a fresh vector per range and launch was a zero
    // fill and a page fault per page of all live memory every launch of a verify run.
    std::vector<std::vector<uint8_t>> card;
    void reset() {
      active = in_exact_set = false;
      kernel.clear();
      ranges.clear();
    }
  } pending;
  std::vector<uint8_t> verify_chunk;                 // compare_with_card's scratch (one chunk)
  std::vector<std::vector<uint64_t>> verify_equal;   // ... and its chunks that agree, per range


  // ---- the gate (vgpu::CardGate): called by the memory manager on the slow path of any access to an allocation with a valid card copy ----
  static uint64_t chunk_len(const Res& a, uint64_t c) { return std::min<uint64_t>(kChunkSize, a.size - c * kChunkSize); }
  // The bytes of an allocation that only the card holds (its Where::Card chunks), in O(1): every chunk is whole but the last.
  static uint64_t card_only_len(const Res& a) {
    const uint64_t n = a.r.count(Where::Card);
    if (!n) return 0;
    const uint64_t last = a.r.chunks() - 1;
    return n * kChunkSize - (a.r.at(last) == Where::Card ? kChunkSize - chunk_len(a, last) : 0);
  }

  void update_slot(Res& a) {
    home_note_dirty(a);   // (round 26, patch 0064: an allocation with chunks to push is noted for the next launch's push)
    r28launchq_note(a);   // (round 28 part O, patch 0071: an allocation whose Residency changed since the last mark)
    const uint32_t v = static_cast<uint32_t>(a.r.card_valid());
    const uint32_t old = a.slot->exchange(v, std::memory_order_relaxed);
    if (old == 0 && v > 0) gate_mem->card_resident_count().fetch_add(1, std::memory_order_relaxed);
    if (old > 0 && v == 0) gate_mem->card_resident_count().fetch_sub(1, std::memory_order_relaxed);
  }

  // A launch on this card that nobody waited for (turbo mode with several simulated devices, `async_ok`): the launch was queued on the card's default stream and the
  // call returned, so that the cards of other devices run at the same time. Everything that reads or writes the card's memory afterwards (copies on the same stream)
  // is ordered after it by the driver (documented: the legacy default stream), so the data needs nothing; what is left is the error of a kernel that failed, the
  // watchdog, and the process's end. settle() waits for it. mu held by the caller, or no other thread using this card (exit).
  bool inflight = false;
  r36lp::LastName inflight_kernel;   // (round 36 part U7, patch 0184)
  void settle() {
    if (mu.lane_n) [[unlikely]] r37lane_fold_at_exit();   // (patch 0204: only the process's end gets here with no lock, which would have written them)
    if (!inflight) return;
    inflight = false;
    api.cuCtxSetCurrent(ctx);
    const auto r27_w0 = std::chrono::steady_clock::now();
    const CUresult r = api.cuCtxSynchronize();
    r27_wait(std::chrono::duration<double>(std::chrono::steady_clock::now() - r27_w0).count());   // (round 27 part J: the wait is the queued units')
    r37fw_waited(std::chrono::duration<double>(std::chrono::steady_clock::now() - r27_w0).count());   // (round 37 part G, patch 0201)
    watchdog.disarm();
    if (r26_settled(r)) return;   // (round 26: the write map of queued recorded launches; a queued kernel's assert or trap)
    if (r) {
      dead = true;
      kernel_faults().fetch_add(1, std::memory_order_relaxed);   // (round 37 part I, patch 0211: this may be thrown from a copy)
      throw Error(Err::Internal, "host_gpu: " + inflight_kernel + " failed on the card (error " + std::to_string(r) + ") after its launch had returned, and the card holds data the simulator does not, so the process ends "
                  "(several simulated devices queue their launches on the cards; VGPU_HOST_GPU_DEVICES=<one device> or VGPU_DEVICE_COUNT=1 waits for each launch)");
    }
  }

  // Copies chunks the card alone holds into the simulator's memory (not in a verify run, where the simulator's memory is the truth already).
  void pull_chunks(Res& a, const std::vector<uint64_t>& idx) {
    if (idx.empty() || verify) return;
    r28memtrack_before_pull(a, idx);   // (round 28 part P: a chunk left on the card is not read twice)
    r29thin_pulled(a, idx);   // (round 29 part C: a chunk VGPU_HOST_GPU_THIN wrote on the card, read back for the simulator, is written the old way next time)
    settle();
    // A sample's copy of the process never calls the driver (Round sp76: its process pulled these chunks before the fork, and the copy made
    // them its own; one that comes here all the same ends without an answer).
    if (exec::g_sample_copy.load(std::memory_order_relaxed)) throw Error(Err::Internal, "host_gpu: a sample's copy of the process does not call the driver");
    api.cuCtxSetCurrent(ctx);
    std::vector<uint8_t>& buf = pull_buf;
    const auto r34co_t0 = std::chrono::steady_clock::now();   // (round 34 part U, patch 0141: the pulls' time, host_gpu_copyov)
    std::vector<std::pair<uint64_t, uint64_t>> r37_todo = chunk_runs(idx);
    if (r37fw::parts().zero) {   // (round 37 part G, patch 0201: what the card finds zero and the simulator holds as zero is not copied)
      std::vector<std::pair<uint64_t, uint64_t>> left, part;
      for (const auto& [first, count] : r37_todo) {
        part.clear();
        const uint64_t off = first * kChunkSize, bytes = std::min<uint64_t>(count * kChunkSize, a.size - off);
        if (!r37fw_pull_runs(a.base, first, bytes, &part)) left.emplace_back(first, count);
        for (const auto& [o, n] : part) left.emplace_back(first + o / kChunkSize, (n + kChunkSize - 1) / kChunkSize);
      }
      r37_todo.swap(left);
    }
    for (const auto& [first, count] : r37_todo) {
      release_chunks(a, first, count);   // (round 25: no write fault per page of the marked chunks the pull overwrites)
      {
        const uint64_t off = first * kChunkSize, bytes = std::min<uint64_t>(count * kChunkSize, a.size - off);
        ++r34co_st.pulls;
        r34co_st.pull_bytes += bytes;
        if (r34co_pull(a.base + off, bytes)) {   // (patch 0141: VGPU_HOST_GPU_PULLPIPE)
          stats.pulled_bytes += bytes;
          continue;
        }
      }
      for (uint64_t c = first; c < first + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
        buf.resize(bytes);
        if (api.cuMemcpyDtoH(buf.data(), a.base + off, bytes)) {
          dead = true;
          throw Error(Err::Internal, "host_gpu: reading the card's memory back failed: data only the card held is lost");
        }
        gate_mem->write(a.base + off, buf.data(), bytes);
        stats.pulled_bytes += bytes;
        c += n_chunks;
      }
    }
    r34co_st.pull_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r34co_t0).count();
  }

  void before_access(uint64_t addr, uint64_t len, bool write) override {
    if (t_internal) return;   // the mode's own copies
    if (r26_map_due.load(std::memory_order_acquire)) r26_settle_for_access();   // (round 26: what queued recorded launches wrote is known first)
    if (r28memtrack_lazy) r28memtrack_check_lost();
    if ((r28memtrack_sw.exact || r36cm_exact_reads()) && !write && r28memtrack_exact_read(addr, len)) return;   // (round 28 part P: a small read takes its own bytes from the card)
    // (vgpu/host_gpu_track.hpp: the usual access changes nothing and takes only the shared lock)
    gate_access(mu, res, addr, len, write,
                [&](Res& a, const std::vector<uint64_t>& idx) { InternalScope internal; r26_thread_enter(); pull_chunks(a, idx); },
                [&](Res& a) { update_slot(a); });
  }

  void before_free(uint64_t base) override {
    if (t_internal) return;
    std::lock_guard<GateLock> g(mu);
    ++home_epoch;   // (patch 0064: an entry goes)
    for (auto it = base == UINT64_MAX ? res.begin() : res.find(base); it != res.end();) {
      Res& a = it->second;
      a.r = Residency(a.r.chunks());   // dropped: nothing of it is valid on the card any more
      update_slot(a);
      layout.forget();   // (round 15: the table lost an entry the layout may still list)
      if (base == UINT64_MAX) it = res.erase(it);
      else { res.erase(it); break; }
    }
  }

  // The simulator is about to run a launch of its own (mu held by the caller).
  // Round 15: with the write watch, every chunk the card holds a valid copy of (after the pull: equal to the simulator's) is marked and kept before the gate
  // lets go of its range (the slot goes to 0 after the mark, with mu held: no access can slip between the two).
  void reset_for_simulator() {
    R36CmSimPull r36cm_sim(r36cm_sim_pull);   // (round 36 part V7, patch 0185: these pulls bar a chunk)
    if (r28memtrack_reset()) return;   // (round 28 part P: what only the card holds stays there until it is touched)
    InternalScope internal;
    settle();   // (round 26: queued launches end, and their write map is read, before what the card alone holds is listed)
    card_ahead = false;   // (round 17: what the card held alone comes back below)
    const bool keep = !dead && keeping();
    std::vector<uint64_t> valid;
    for (auto& [b, a] : res) {
      if (a.slot->load(std::memory_order_relaxed) == 0) continue;
      valid.clear();
      if (keep)
        for (uint64_t c = 0; c < a.r.chunks(); ++c)
          if (a.r.at(c) != Where::Host) valid.push_back(c);
      if (keep && share_keep) unshare_keeps(a);   // (round 25: a chunk pulled now, or the simulator's, is marked again or not kept)
      pull_chunks(a, a.r.sim_launch());
      if (keep && !valid.empty()) keep_chunks(a, valid);
      update_slot(a);
    }
  }

  // The card's context is dead and what only it held is gone (a kernel asserted or trapped there, section 20): every chunk is the simulator's again, as stale as
  // it was, and nothing is pulled (the driver would refuse). A real GPU loses the same memory when its context dies; the program's next calls fail with the sticky error.
  void discard_card_data() {
    keeps.clear();
    for (auto& [b, a] : res) {
      if (a.slot->load(std::memory_order_relaxed) == 0) continue;
      (void)a.r.sim_launch();
      update_slot(a);
    }
  }

  // A sample is about to fork the process while the driver is up (Round sp76; mu held by the caller): every chunk the card alone holds comes
  // back and is then shared (Where::Both), so that the copy's blocks read the launch's real input and never ask the card for it. It is the
  // pull the simulator makes before it runs the launch itself (reset_for_simulator), made earlier; the card's copy stays valid, so a launch
  // the sample then sends pushes nothing it would not have pushed. Returns the bytes pulled.
  uint64_t pull_for_copy() {
    if (!resident || !gate_mem) return 0;
    r28memtrack_card_side();   // (round 28 part P: a chunk still on the card is the card's here, and comes back below)
    InternalScope internal;
    settle();   // (round 26)
    const uint64_t before = stats.pulled_bytes;
    for (auto& [b, a] : res) {
      if (a.r.count(Where::Card) == 0) continue;
      pull_chunks(a, a.r.sim_read(0, a.r.chunks() - 1));
      update_slot(a);
    }
    return stats.pulled_bytes - before;
  }

  // The tracked allocations are the live ones: new ones start Host (nothing of them is on the card), the ones that went are dropped (sync_tracked).
  void sync_tracking(MemoryManager& mem, const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
    ++home_epoch;   // (patch 0064: entries may come and go: the noted allocations are not vouched for)
    if (gate_mem != &mem) {
      gate_mem = &mem;
      mem.set_card_gate(this);
    }
    sync_tracked(res, mem, ranges);
    layout.forget();   // (a caller with its own list: the remembered one is not vouched for; synced_layout says it is known again)
  }
  // Round 15 (docs/ergo-card.md, part c): the same, asked of the memory manager only when its layout changed (LayoutCache, vgpu/host_gpu_resident.hpp).
  LayoutCache layout;
  const LayoutCache& synced_layout(MemoryManager& mem, bool with_vmm) {
    const uint64_t gen = mem.card_layout_generation();   // (read before the list)
    const uint64_t syncs = layout.syncs;
    const LayoutCache& l = layout.get(&mem, gen, with_vmm, [&] { return mem.card_ranges(with_vmm); },
                                      [&](const std::vector<std::pair<uint64_t, uint64_t>>& ranges) { sync_tracking(mem, ranges); });
    if (layout.syncs != syncs) {   // the table changed: a kept range that is not the table's any more is forgotten
      for (auto it = keeps.begin(); it != keeps.end();) {
        const auto r = res.find(it->first);
        if (r == res.end() || r->second.size != it->second.size || r->second.slot != it->second.slot) it = keeps.erase(it);
        else ++it;
      }
    }
    r38sp_judge(l);   // (round 38 part B, patch 0218)
    r38br_judge(l);   // (round 38 part A, patch 0217)
    return l;
  }

  // ---- round 15: chunks the card keeps while the simulator runs (vgpu/host_gpu_resident.hpp; docs/ergo-card.md, part b) ----
  // Turbo mode with the size policy on. A chunk the card holds a copy of does not become plain simulator memory when the simulator runs a launch: its host pages
  // are write-protected (WriteWatch) and it is remembered in `keeps`; the Residency says Host and the slot is 0 as before, so no access asks the gate. Before the
  // card is used again the kept chunks it needs are judged (keep_settle): unwritten ones are not pushed.
  WriteWatch watch;
  KeepMap keeps;
  bool keep_on = false;   // asked for (for_device); whether the machine can is watch.available()
  bool keep_said = false;
  bool keeping() {
    if (!keep_on || verify || !resident || mode != Mode::Turbo) return false;
    const bool ok = watch.available();
    if (!ok && !keep_said && logging()) std::fprintf(stderr, "host_gpu: no write watch (%s): the card keeps nothing across the simulator's launches\n", watch.why());
    keep_said = true;
    return ok;
  }
  // ---- round 17: the program's own PTX kernels on the card (vgpu/host_gpu_ptxcard.hpp; docs/ergo-ocard.md) ----
  // Turbo mode with the size policy on. A PTX module's variables are read at the simulator's addresses, a PTX kernel has an instruction estimate, and a launch
  // of a recorded module leaves only the chunks its stores named the card's alone (the write map). VGPU_HOST_GPU_PTX_CARD=0 is the rule before;
  // VGPU_HOST_GPU_PTX_RECORD=0 keeps the variables and the estimate and records nothing (every chunk is the card's after a launch, as before);
  // VGPU_HOST_GPU_PTX_STREAK=0 does not send the small launches that follow a recorded one; VGPU_HOST_GPU_PTX_CHECK=1 compares, after every recorded launch,
  // each chunk the map did not name with the simulator's copy (a test of the map: slow).
  bool ptxcard_on = false, ptx_record = true, ptx_streak = true, ptx_check = false;
  uint64_t ptx_check_every = 1, ptx_check_n = 0;   // (VGPU_HOST_GPU_PTX_CHECK=N: every Nth recorded launch; a store without a record stays a difference until it is found)
  const exec::SymbolTable* launch_syms = nullptr;   // the module's variables by name, of the launch being decided (try_launch)
  CUdeviceptr wmap = 0;                             // the write map on the card: one byte per 64 KiB of the device window
  bool wmap_failed = false;
  static constexpr uint64_t kWmapCells = kDeviceVaStride >> kWmapShift;
  std::vector<uint8_t> wmap_buf, check_card, check_sim;
  PtxCardHistory ptx_hist;
  bool card_ahead = false;   // a recorded launch left chunks the card's alone and the simulator has not run a launch since
  struct PtxCardStats {
    uint64_t modules = 0, unreadable = 0, relocated = 0, sites = 0, launches = 0, written_chunks = 0, map_bytes = 0, streak = 0, table_writes = 0, no_symbol = 0;
    uint64_t check_chunks = 0, check_missed = 0;
    double load_s = 0, map_s = 0;
  } pcs;
  bool ensure_wmap() {
    if (wmap) return true;
    if (wmap_failed || !api.cuMemAlloc) return false;
    if (api.cuMemAlloc(&wmap, kWmapCells) || api.cuMemsetD8(wmap, 0, kWmapCells)) {
      wmap = 0;
      wmap_failed = true;
      if (logging()) std::fprintf(stderr, "host_gpu: no room on the card for the write map: PTX launches are not recorded\n");
      return false;
    }
    return true;
  }
  struct ModuleCard;
  bool sync_ptx_table(ModuleCard& mc);
  bool read_wmap(uint64_t* written_bytes);
  bool read_wmap_r17(uint64_t* written_bytes);   // (round 17's read; read_wmap calls it unless VGPU_HOST_GPU_WMAPSCAN is on)
  bool r32wm_read(uint64_t* written_bytes);       // (round 32 part D, patch 0120)
  void check_wmap(const std::string& kernel);
  // (round 32 part D, patch 0120: VGPU_HOST_GPU_WMAPSCAN, the map read from its set cells; VGPU_HOST_GPU_WMAPSCAN_STATS=1 prints the line with it off)
  const bool r32wm_on = r32wm::on();
  const bool r32wm_stats = r32wm_on || r32wm::on_value(std::getenv("VGPU_HOST_GPU_WMAPSCAN_STATS"));
  std::vector<std::pair<uint64_t, uint64_t>> r32wm_ranges;
  std::vector<Res*> r32wm_res;
  std::vector<r32wm::Mark> r32wm_marks;
  void* r32wm_pin = nullptr;   // (the map's bytes come back into pinned memory, kWmapCells bytes, made once; wmap_buf when it cannot be made)
  bool r32wm_pin_failed = false;
  struct R32WmStats {
    uint64_t reads = 0, set_spans = 0, marks = 0;
    double s = 0;
  } r32wms;

  struct CardKeepStats {
    uint64_t marked = 0, settled = 0, still = 0, lapsed = 0, kept_pushes_saved_bytes = 0;
    uint64_t gemm_card = 0, gemm_small = 0, gemm_cost = 0, gemm_refused = 0, gemm_failed = 0;
    uint64_t gemm_pushed = 0, gemm_pulled = 0, gemm_first = 0;
    double gemm_s = 0, gemm_kernel_s = 0, gemm_decide_s = 0;
    double start_wait_s = 0, start_thread_s = 0, gemm_load_s = 0, mod_load_s = 0;
    double img_list_s = 0, img_read_s = 0, verdict_s = 0;   // round 23: the card image list (fill), its reading (analyze, variables), the verdicts
    uint64_t img_modules = 0, img_bytes = 0, verdicts = 0;   // round 23 (docs/card-rows.md): the one-time costs of a card, as the launching thread saw them
  } ks;
  std::vector<const uint8_t*> ptr_buf;
  Keep& keep_of(Res& a) {
    Keep& k = keeps[a.base];
    if (k.size != a.size || k.slot != a.slot || k.state.size() != a.r.chunks()) k.shape(a.size, a.slot, kChunkSize);
    return k;
  }
  // Chunks `idx` of `a` hold what the card holds (mu held, the gate still guards them): marked and remembered.
  void keep_chunks(Res& a, const std::vector<uint64_t>& idx) {
    Keep& k = keep_of(a);
    for (const auto& [first, count] : chunk_runs(idx)) {
      ptr_buf.resize(count);
      const int kind = gate_mem->card_chunk_ptrs(a.base, first, count, ptr_buf.data());
      if (!kind) continue;
      ks.marked += keep_mark(watch, k, first, first + count - 1, ptr_buf.data(), kChunkSize, kind == 1, share_keep);
    }
  }
  // Judges the kept chunks [first, last] of `a`; returns how many are still kept.
  uint64_t settle_span(Res& a, Keep& k, uint64_t first, uint64_t last) {
    if (!k.kept) return 0;
    ptr_buf.resize(last - first + 1);
    const uint64_t before = k.kept;
    uint64_t still = 0;
    if (!gate_mem->card_chunk_ptrs(a.base, first, last - first + 1, ptr_buf.data())) {
      for (uint64_t c = first; c <= last; ++c) k.lapse(c);
    } else {
      still = keep_settle(watch, k, first, last, ptr_buf.data(), kChunkSize);
    }
    ++ks.settled;
    ks.still += still;
    ks.lapsed += before - k.kept;
    return still;
  }
  // Before a launch of the program's on the card (mu held): every kept chunk that still holds what the card holds is shared again (Where::Both) and the gate
  // guards it from here; the others are the simulator's and are pushed. The slots go up BEFORE the pages are read, so that an access that starts after this
  // point meets the gate (which waits for mu) instead of writing a chunk that was just found unwritten.
  void settle_keeps_for_launch() {
    if (keeps.empty() || r30launch_skip_walk()) return;   // (round 30 part A, VGPU_HOST_GPU_LAUNCH: no entry kept and nothing marked since the last walk)
    const uint64_t r30_at = keep_marks_made().load(std::memory_order_relaxed);
    std::vector<uint64_t> raised;
    for (auto& [base, k] : keeps) {
      if (!k.kept) continue;
      const auto it = res.find(base);
      if (it == res.end()) continue;
      if (it->second.slot->exchange(1, std::memory_order_relaxed) == 0) {
        gate_mem->card_resident_count().fetch_add(1, std::memory_order_relaxed);
        raised.push_back(base);
      }
    }
    if (!raised.empty()) gate_mem->card_void_lookups(raised);
    const auto r35_t0 = std::chrono::steady_clock::now();   // (round 35 part B, patch 0146: the walk timed; SETTLESCAN judges every keep at once)
    if (r35st_scan) r35st_settle_all();
    for (auto& [base, k] : keeps) {
      if (r35st_scan ? !r35st_judged(base) : !k.kept) continue;
      const auto it = res.find(base);
      if (it == res.end()) continue;
      Res& a = it->second;
      if (!r35st_scan) settle_span(a, k, 0, k.state.size() - 1);
      for (uint64_t c = 0; c < k.state.size(); ++c)
        if (k.state[c] == Keep::kKept) {
          if (a.r.at(c) == Where::Host) {
            a.r.set(c, Where::Both);
            ks.kept_pushes_saved_bytes += chunk_len(a, c);
          }
          k.state[c] = share_keep && a.r.at(c) == Where::Both ? Keep::kShared : Keep::kLapsed;   // (the Residency holds it now; round 25: kShared, its pages still marked)
        }
      k.kept = 0;
      update_slot(a);
    }
    r35st_walk_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r35_t0).count();
    ++r35st_walks_timed;
    r30launch_walked(r30_at);
  }
  // Round 30 part B (patch 0101, VGPU_HOST_GPU_LIBSPAN, host_gpu_r30_ollbig.hpp): library calls whose operands were cut at allocations' ends.
  const bool r30libspan_sw = r30ollbig::libspan_on();
  uint64_t r30libspan_calls = 0, r30libspan_pieces = 0, r30libspan_regions = 0;
  Res* entry_of(uint64_t addr, uint64_t len) {
    auto it = res.upper_bound(addr);
    if (it == res.begin()) return nullptr;
    Res& a = std::prev(it)->second;
    return addr >= a.base && len <= a.size && addr - a.base <= a.size - len ? &a : nullptr;
  }
  CUmodule gemm_mod = nullptr;
  CUfunction gemm_fn[4] = {nullptr, nullptr, nullptr, nullptr};   // t_f16, t_bf16, n_f16, n_bf16
  bool gemm_on = false, gemm_broken = false;
  GemmCosts gemm_costs;
  // Round 18 (patch 0036, docs/card-rule.md): card or host by the times measured on this machine (vgpu/host_gpu_rates.hpp). gemm_rates for the cuBLAS products,
  // ops_rates for attention, cuBLASLt sums and the MXFP4 kind; each off with VGPU_HOST_GPU_RATES=0 and when a margin is set by hand (the checks force the card so).
  RateBook rates;
  bool gemm_rates = false, ops_rates = false;
  // Round 18 (iii): which of two paths gets a launch both could take. fp4_order_host: the MXFP4 decode kernel stays with patch 0030's host function (the card
  // gets neither the program's own image nor 0034's table form); ptxk_order_host: a PTX kernel patch 0031 runs as host code stays there instead of going to the
  // card under 0032. VGPU_HOST_GPU_FP4_ORDER and VGPU_HOST_GPU_PTXK_ORDER = host | card.
  bool fp4_order_host = false, ptxk_order_host = false;
  std::map<std::pair<const void*, std::string>, bool> ptxk_known;
  uint64_t order_kept_fp4 = 0, order_kept_ptxk = 0;
  bool card_gemm(MemoryManager& mem, const GemmCall& g);
#include "host_gpu_cardops_members.inc"   // (round 17, docs/ergo-cardops.md)
#include "host_gpu_rows_members.inc"      // (round 23, docs/card-rows.md)
#include "host_gpu_r25_members.inc"       // (round 25, docs/card-rows-r25.md)
#include "host_gpu_r26_all_members.inc"   // (round 26 part C, docs/card-all-r26.md)
#include "host_gpu_r26_libs_members.inc"   // (round 26 part D, docs/card-libs-r26.md)
#include "host_gpu_r26_graph_members.inc" // (round 26, docs/card-graph-r26.md)
#include "host_gpu_r28_load_members.inc" // (round 28 part R, patch 0074, docs/load-r28.md)
#include "host_gpu_r26_big_members.inc"   // (round 26, docs/card-big-r26.md)
#include "host_gpu_r26_home_members.inc"  // (round 26, patch 0064, docs/card-home-r26.md)
#include "host_gpu_r27_jit_members.inc"   // (round 27 part H, patch 0065, docs/card-eligible-r27.md)
#include "host_gpu_r27_vars_members.inc"  // (round 27 part H, patch 0065, docs/card-eligible-r27.md)
#include "host_gpu_r27_route_members.inc"  // (round 27 part J, patch 0067, docs/route-r27.md)
#include "host_gpu_r38_notice_members.inc"  // (round 38 part J, patch 0227, docs/notice-r38.md)
#include "host_gpu_r28_bigcard_members.inc"  // (round 28 part M, patch 0069, docs/bigcard-r28.md)
#include "host_gpu_r39_samecode_members.inc"   // (round 39 part c, patch 0253: VGPU_HOST_GPU_SAMECODE)
#include "host_gpu_r28_callabs_members.inc"  // (round 28 part AC, patch 0085, docs/qwen4call-r28.md)
#include "host_gpu_r28_launchq_members.inc"  // (round 28 part O, patch 0071, docs/launchq-r28.md)
#include "host_gpu_r28_memtrack_members.inc"   // (round 28 part P, patch 0072, docs/memtrack-r28.md)
#include "host_gpu_r39_fliplist_members.inc"   // (round 39 part b, patch 0242)
#include "host_gpu_r28_libs2_members.inc"  // (round 28 part Q, patch 0073, docs/libs2-r28.md)
#include "host_gpu_r28_cold_members.inc"   // (round 28 part S, patch 0075, docs/cold-r28.md)
#include "host_gpu_r39_trialahead_members.inc"   // (round 39 part a, patch 0257, docs/load1-r39.md)
#include "host_gpu_r28_fusion_members.inc"  // (round 28 part T, patch 0076, docs/fusion-r28.md)
#include "host_gpu_r28_passthru_members.inc"  // (round 28 part U, patch 0077, docs/passthru-r28.md)
#include "host_gpu_r28_fold_members.inc"  // (round 28 fold, docs/fold-r28.md: where 0076 and 0077 meet)
#include "host_gpu_r28_settle_members.inc"  // (round 28 part W, patch 0079, docs/settle-r28.md)
#include "host_gpu_r28_torchk_members.inc"  // (round 28 part X, patch 0080, docs/torchk-r28.md)
#include "host_gpu_r30_libq_members.inc"  // (round 30 part F, patch 0105, docs/torchk-r30.md)
#include "host_gpu_r28_prefill_members.inc"  // (round 28 part AA, patch 0083, docs/prefill120-r28.md)
#include "host_gpu_r38_prefill_members.inc"   // (round 38 part C, patch 0219, docs/prefill-r38.md)
#include "host_gpu_r28_prefill2_members.inc"  // (round 28 part AE, patch 0084, docs/prefill2-r28.md)
#include "host_gpu_r38_sibling_members.inc"  // (round 38 part H, patch 0225, docs/pttrain-r38.md)
#include "host_gpu_modkey_members.inc"  // (round 36 part C7, patch 0193, docs/modkey-r36.md)
#include "host_gpu_r36_cardregs_members.inc"  // (round 36 part P6, patch 0179, docs/granitetext-r36.md)
#include "host_gpu_r29_thin_members.inc"  // (round 29 part C, patch 0093, docs/thin-r29.md)
#include "host_gpu_r30_load_members.inc"  // (round 30 part E, patch 0104, docs/load-r30.md)
#include "host_gpu_r28_ergocard_members.inc"  // (round 28 part AD, patch 0086, docs/ergocard-r28.md)
#include "host_gpu_r29_verify_members.inc"  // (round 29 part B, patch 0092, docs/qwen4prefill-r29.md)
#include "host_gpu_r29_prefill4_members.inc"  // (round 29 part B, patch 0092)
#include "host_gpu_r29_ergo2_members.inc"  // (round 29 part D, patch 0094, docs/ergo2-r29.md)
#include "host_gpu_r30_launch_members.inc"  // (round 30 part A, patch 0100, docs/launch-r30.md)
#include "host_gpu_r29_multi3_members.inc"  // (round 29 part G, patch 0111, docs/multi3-r29.md)
#include "host_gpu_r36_newlen_members.inc"   // (round 36 part R6, patch 0181)
#include "host_gpu_r36_afterrun_members.inc"  // (round 36 part Q, patch 0152, docs/coldstart-r36.md)
#include "host_gpu_r34_coldstart_members.inc"  // (round 34 part S, patch 0139, docs/coldstart-r34.md)
#include "host_gpu_r32_allback_members.inc"  // (round 32 part C, patch 0119, docs/allback-r32.md)
#include "host_gpu_r33_allback1_members.inc"  // (round 33 part E, patch 0124, docs/allback1-r33.md)
#include "host_gpu_r34_kahead_members.inc"  // (round 34 part Q, patch 0137, docs/kcache-r34.md)
#include "host_gpu_r34_copyov_members.inc"  // (round 34 part U, patch 0141, docs/copyoverlap-r34.md)
#include "host_gpu_r36_torchdec_members.inc"  // (round 36 part M5, patch 0177, docs/torchdec-r36.md)
#include "host_gpu_r37_lane_members.inc"   // (round 37 part J, patch 0204, docs/qwen4bypass-r37.md)
#include "host_gpu_r36_launchpath_members.inc"   // (round 36 part U7, patch 0184, docs/launchpath-r36.md)
#include "host_gpu_r38_smallbig_members.inc"     // (round 38 part S, patch 0229, docs/smallbig-r38.md)
#include "host_gpu_r35_settle_members.inc"  // (round 35 part B, patch 0146, docs/qwen4b-r35.md)

  // The bytes of an allocation the simulator holds alone (its Where::Host chunks), in O(1), as card_only_len.
  static uint64_t host_only_len(const Res& a) {
    const uint64_t n = a.r.count(Where::Host);
    if (!n || !a.r.chunks()) return 0;
    const uint64_t last = a.r.chunks() - 1;
    return n * kChunkSize - (a.r.at(last) == Where::Host ? kChunkSize - chunk_len(a, last) : 0);
  }

  // ---- program history (section 17) ----
  // VGPU_HOST_GPU_HISTORY: what earlier runs of this program (hist_key: its fatbins, the simulated profile, the card model, the mode's switches) learned: that the
  // whole program is shorter in the simulator than the driver's start (the process then stays in the simulator, `hist_hold`, and gives up after hist_lim.budget_s of
  // simulator time, `hist_released`), and which kernels fail on the card (they are kept in the simulator from their first launch). Turbo mode with FIT=1 only; a missing,
  // stale or unreadable history is no history. It decides where a launch runs, never what it computes.
  bool hist_init_done = false, hist_on = false, hist_have = false, hist_hold = false, hist_released = false;
  std::string hist_dir, hist_key, hist_profile, hist_before;   // hist_before: what the record said at the start (the summary line)
  history::Record hist_rec;
  history::Limits hist_lim;
  std::map<std::string, history::Kernel> hist_kernels;   // this process's, by kernel
  uint64_t hist_kept = 0, hist_threads = 0;
  const r30sn::List r30sn_list = r30sn::parse(std::getenv("VGPU_HOST_GPU_SIM_NAMES"));   // (round 30 part I, patch 0108)
  uint64_t r30sn_kept = 0;
  double hist_loopfree_work = 0;   // threads x static instructions of the launches of kernels without a loop (the verdict was asked of them)   // launches kept in the simulator by the history (a hold, or a kernel known to fail)

  // Reads the history once (idempotent); true when the process is to hold the driver back. Called with the gate held.
  bool hist_init() {
    if (hist_init_done) return hist_hold;
    hist_init_done = true;
    if (mode != Mode::Turbo || !fit || verify) return false;
    hist_dir = history_dir();
    if (hist_dir.empty()) return false;
    // The driver's compile cache beside the history (section 17.2): the PTX a retargeted module is compiled from costs 3 s on a large module (HeCBench s3d, A10G) and 0.025 s when the cache
    // has it; the default cache is under $HOME, which an ephemeral runner loses, while the history directory is the one a runner is told to keep. Never over a setting of the user's.
    // (Planted at start-up, shown here: no setenv on a process that has threads, patch 0035.)
    if (g_cache_slot.planted() && !std::getenv("CUDA_CACHE_DISABLE")) {
      const std::string cache = hist_dir + "/cuda-cache";
      if (history::make_dirs(cache)) g_cache_slot.show();
    }
    if (!(costs.start_cost_s > 0)) return false;
    std::string prog;
    {
      std::lock_guard<std::mutex> g(g_prog_mu);
      if (g_prog_unkeyed || g_prog_images == 0) return false;
      history::Hasher h = g_prog_hash;
      h.word(g_prog_images);
      prog = history::hex16(h.h);
    }
    const std::string card = card_model_text();
    if (card.empty()) return false;
    history::Hasher k;
    k.text(prog);
    k.text(hist_profile);
    k.text(card);
    k.text("turbo-fit");
    k.word(decision_env_hash());
    k.word(history::kVersion);
    hist_key = history::hex16(k.h);
    hist_lim = history::limits_for_start_cost(costs.start_cost_s);
    hist_on = true;
    hist_have = history::load(hist_dir, hist_key, &hist_rec);
    const history::Decision d = history::decide_start(hist_have ? &hist_rec : nullptr);
    hist_hold = d.hold;
    hist_before = !hist_have ? "none" : hist_rec.verdict == history::Verdict::Tiny ? "tiny" : hist_rec.verdict == history::Verdict::Candidate ? "candidate" :
                  hist_rec.verdict == history::Verdict::Long ? "long" : "unknown";
    if (logging())
      std::fprintf(stderr, "host_gpu_history: key=%s record=%s runs=%llu: %s%s\n", hist_key.c_str(), hist_before.c_str(), static_cast<unsigned long long>(hist_have ? hist_rec.runs : 0),
                   d.why, d.start_driver ? "" : " (the driver does not start with the device)");
    if (r36h_waits(lib_path, slot)) {   // (round 36 part V, patch 0158: a helper waits with the driver up, so there is no start to repay)
      costs.start_cost_s = g_r36h_start_s;   // (patch 0206: more when the helper has given its context back)
      hist_hold = false;
      return false;
    }
    if (hist_hold && r38hr_gives_up()) return false;   // (round 38 part U, patch 0236)
    return !d.start_driver;
  }
  // Why this launch stays in the simulator on the history's word, or null. Called before the launch is decided; the budget counts the simulator's launches so far.
  const char* hist_keeps(const std::string& kernel, uint64_t threads) {
    hist_init();
    if (!hist_on) return nullptr;
    history::Kernel& hk = hist_kernels[kernel];
    ++hk.launches;
    hk.max_threads = std::max(hk.max_threads, threads);
    hist_threads += threads;
    if (history::known_faulted(hist_have ? &hist_rec : nullptr, kernel)) return "this kernel failed on the card in an earlier run";
    if (hist_hold && !hist_released && !r38hr_gives_up()) {
      const double left = hist_lim.budget_s - stats.sim_seconds;
      if (left > 0 && !history::kernel_outlasts(hist_have ? &hist_rec : nullptr, kernel, left, threads)) return "the program is known to be shorter in the simulator than the driver's start";
      hist_released = true;
      if (logging()) std::fprintf(stderr, "host_gpu_history: %s: the simulator has spent %.3f s of %.3f s%s; the driver starts\n", kernel.c_str(), stats.sim_seconds, hist_lim.budget_s,
                                  left > 0 ? " and this kernel is known to take longer than what is left, or this launch is much larger than the record's" : "");
    }
    return nullptr;
  }
  void hist_note_sim(const std::string& kernel, double s) {
    if (!hist_on) return;
    hist_kernels[kernel].sim_s += s;
  }
  void hist_note_card(const std::string& kernel, double kernel_s) {
    if (!hist_on) return;
    history::Kernel& k = hist_kernels[kernel];
    k.card_s += kernel_s;
    k.card_ok = true;
  }
  // A kernel that failed on the card: written at once (the process may not get to its exit), without counting the run.
  void hist_note_fault(const std::string& kernel, int code) {
    if (!hist_on || !kernel_fault_code(code)) return;
    hist_kernels[kernel].faulted = true;
    history::Record rec;
    if (!history::load(hist_dir, hist_key, &rec)) rec = hist_rec;
    history::note_fault(&rec, kernel);
    history::store(hist_dir, hist_key, rec);
  }
  // At exit: this run folded into the record as it is now on disk (another process may have written since this one read it).
  void hist_commit() {
    if (!hist_on || verify) return;
    if (r28route2) {   // (round 37 part I, patch 0211: a stopped run is not a short program; a kernel that failed on the card is in the record already)
      r28route2->see_stops();
      if (r28route2->stopped()) return;
    }
    history::Observed o;
    o.held = hist_hold;
    o.released = hist_released;
    o.sim_s = stats.sim_seconds;
    o.card_s = stats.card_seconds;
    o.threads = hist_threads;
    o.loopfree_work = hist_loopfree_work;
    for (const auto& [name, k] : hist_kernels) {
      history::Kernel c = k;
      c.name = name;
      o.launches += k.launches;
      o.kernels.push_back(c);
    }
    history::Record rec;
    if (!history::load(hist_dir, hist_key, &rec)) rec = history::Record{};
    rec.verdict = r38hr::dropped(r38hr_gave_up, rec.verdict);   // (round 38 part U, patch 0236)
    const history::Verdict r36h_was = rec.verdict;
    history::update(&rec, o, hist_lim);
    rec.verdict = r36h::kept_verdict(g_r36h_waited, r36h_was, rec.verdict);   // (patch 0206)
    r28launchq_hist(&rec, o);   // (round 28 part O, patch 0071: a run that never used the driver)
    history::store(hist_dir, hist_key, rec);
    if (logging())
      std::fprintf(stderr, "host_gpu_history: key=%s before=%s after=%s held=%d released=%d kept_launches=%llu sim_s=%.6f card_s=%.6f launches=%u threads=%llu loopfree_work=%.4g faulted_kernels=%zu\n", hist_key.c_str(),
                     hist_before.c_str(), rec.verdict == history::Verdict::Tiny ? "tiny" : rec.verdict == history::Verdict::Long ? "long" : rec.verdict == history::Verdict::Candidate ? "candidate" : "unknown",
                     hist_hold ? 1 : 0, hist_released ? 1 : 0, static_cast<unsigned long long>(hist_kept), o.sim_s, o.card_s, o.launches, static_cast<unsigned long long>(o.threads), o.loopfree_work,
                     static_cast<size_t>(std::count_if(rec.kernels.begin(), rec.kernels.end(), [](const history::Kernel& k) { return k.faulted; })));
  }

  // ---- start-up of the real driver: lazy ----
  // Loading the driver, cuInit, the primary context and the 1 TiB reservation cost 0.15 to 0.35 s (09 doc, section 5; 0.23 s on an A10G, Round sp42). Nothing happens
  // until try_launch has decided that a launch goes to the card (should_offload_with_start charges this cost in that decision): `await_start` is the only caller of
  // `begin_start` (a thread with a deadline: everything that can hang runs on one) and waits for it. A program that never decides on the card never loads the driver,
  // starts no thread and has nothing to wait for at exit. (Before sp43 the thread was started at the first launch of any exact-set kernel on 32 warps or more,
  // whether or not the launch went to the card, and `settle_start` made the process wait for it at exit.)
  struct StartShared {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false, ok = false;
    std::string why;
    double took_s = 0;   // (round 36 part L, patch 0161: the thread's time)
  };
  std::shared_ptr<StartShared> start_sh;     // set once the thread is launched
  std::chrono::steady_clock::time_point start_began{};
  bool start_failed = false;                 // the driver could not be used (said once); the mode is off for the rest of the process
  bool start_ready = false;                  // the driver is up: window_base and mapped_end are set
  int want_sm = 0;
  uint32_t want_mp = 0;
  uint64_t va_base = 0;
  std::string lib_path;
  // (round 34 part F, patch 0132: VGPU_HOST_GPU_SECONDRUN, vgpu/host_gpu_r34_secondrun.hpp) the Mercury cubins the driver loaded without finalizing them,
  // queued at exit for a helper that finalizes them into the driver's cache. r34sr_dir: <history>/secondrun, empty when the switch is off or the
  // driver's cache is not turbo's own; worked out at the first load.
  int r34sr_state = 0;   // 0 not asked, 1 on, -1 off
  std::string r34sr_dir;
  r34sr::Stats r34sr_st;
  std::vector<r34sr::Noted> r34sr_noted;
  r34sr::LibNotes r34sr_libs;   // (round 34 part K: the card cuBLAS's product shapes)
  bool r34sr_ready() {
    if (r34sr_state == 0) {
      // (round 35 part F, patch 0150, vgpu/host_gpu_r35_secondrun.hpp: below sm_100 the driver finalizes nothing, so nothing is noted and no
      // helper starts; the card not read yet: ask again later; VGPU_HOST_GPU_SECONDRUN=all: any card)
      if (mode == Mode::Turbo && r36ar::secondrun_on() && !r35sr::any_card()) {
        const r35sr::Card c = r35sr::card_finalizes(host_known, host_sm);
        if (c == r35sr::Card::kWait) return false;
        if (c == r35sr::Card::kNo) return r34sr_state = -1, false;
      }
      r34sr_state = -1;
      const std::string h = history_dir(), cache = h + "/cuda-cache";
      const char* cp = std::getenv("CUDA_CACHE_PATH");
      if (mode == Mode::Turbo && r36ar::secondrun_on() && !h.empty() && g_cache_slot.planted() && cp && cache == cp && !std::getenv("CUDA_CACHE_DISABLE")) {
        r34sr_state = 1;
        r34sr_dir = h + "/secondrun";
      }
    }
    return r34sr_state == 1;
  }
  void r34sr_note(const void* bytes, size_t n, double load_s) {
    if (r34sr_ready()) r34sr::note(r34sr_dir, bytes, n, load_s, r34sr_st, r34sr_noted);
  }
  // (round 34 part K) a card cuBLAS call, its libraries loaded (lib_call, mu held): each product's shape, once.
  void r34sr_note_lib(const LibCall& c) {
    if (c.kind != LibCall::kGemm || !r34sr_ready()) return;
    for (const LibGemm& g : c.gemms) {
      r34sr::LibShape x;
      x.math = c.math_mode, x.ta = g.ta, x.tb = g.tb, x.m = g.m, x.n = g.n, x.k = g.k, x.atype = g.atype, x.btype = g.btype, x.ctype = g.ctype;
      x.compute = g.compute, x.algo = g.algo, x.lda = g.lda, x.ldb = g.ldb, x.ldc = g.ldc, x.sa = g.sa, x.sb = g.sb, x.sc = g.sc;
      x.batch = g.pointers() ? 1 : g.batch, x.nptr = static_cast<int32_t>(g.pa.size());
      r34sr::note_lib(r34sr_dir, libs_dir, lib_ws_bytes, x, r34sr_st, r34sr_libs);
    }
  }
  // Several cards (turbo mode; docs/perf-design/12-host-gpu-turbo.md section 17): one Impl per simulated device slot, each with its own context, window,
  // residency, module cache and launch lock. `slot` is the device's window (va_base = kDeviceVaBase + slot * kDeviceVaStride); `card_dev` the real driver's device
  // it runs on, chosen by the start thread (pick_card); `multi` is false in exact mode, which serves slot 0 on the driver's device 0 as it always did.
  int slot = 0;
  bool multi = false;
  bool has_list = false;
  std::vector<int> card_list;      // VGPU_HOST_GPU_DEVICES
  std::string cvd;                 // CUDA_VISIBLE_DEVICES as the process had it (cvd_set: whether it was set)
  bool cvd_set = false;
  int card_dev = 0;
  bool no_card = false;            // the machine has no card for this slot (a device beyond the host's cards): it stays in the simulator, said once
  // Turbo mode's card (filled by the start thread before `done`): its architecture, SM count and launch limits. Until the driver is up the images are
  // chosen for the simulated profile's architecture (`want_sm`), which is the card's whenever the two agree; await_start redoes the verdicts when not.
  bool fit = true;            // VGPU_HOST_GPU_FIT (turbo mode): see vgpu/host_gpu_source.hpp parse_fit
  bool host_known = false;
  int host_sm = 0;
  uint32_t host_mp = 0;
  CardLimits limits;
  std::map<CUfunction, FuncAttrs> func_attrs;
  int image_sm() const { return host_known ? host_sm : want_sm; }

  void configure_start(const DeviceProfile& profile, uint64_t base, int slot_in = 0) {
    slot = slot_in;
    const char* path = std::getenv("VGPU_HOST_GPU_LIBCUDA");
    lib_path = path && *path ? path : "/usr/lib/x86_64-linux-gnu/libcuda.so.1";
    want_sm = profile.cc_major * 10 + profile.cc_minor;
    hist_profile = profile.id + "/" + std::to_string(want_sm) + "/" + std::to_string(profile.limits.multiprocessors);
    want_mp = profile.limits.multiprocessors;
    multiprocessors = want_mp;
    va_base = base;
  }

  // Starts the driver on a thread and returns at once (idempotent). The thread only touches `api` and `ctx`, which nobody reads before await_start.
  void begin_start() {
    if (start_sh || start_failed) return;
    auto sh = std::make_shared<StartShared>();
    start_sh = sh;
    r36el::note_driver_start();   // (patch 0173: the exit lines about the card's rules may be said)
    start_began = std::chrono::steady_clock::now();
    Impl* self = this;
    const std::string lib = lib_path;
    const int sm = want_sm;
    const uint32_t mp_want = want_mp;
    const uint64_t base = va_base;
    const bool exact_gate = mode != Mode::Turbo;   // (turbo mode takes the card as it is: each module is given the image the card runs, vgpu/host_gpu_source.hpp)
    const int nice_by = start_nice;
    if (mode == Mode::Turbo) r36lt_begin();   // (round 36 part H4, patch 0171)
    if (!exact_gate) r36ls_take_env();   // (round 36, patch 0189: on the program's thread, which is inside a call and so is not in setenv)
    std::thread([sh, self, lib, sm, mp_want, base, exact_gate, nice_by] {
      // Round 23 (docs/card-rows.md): the driver's start is 0.65 s of a CPU on the RTX PRO 6000 rig (most of it in the kernel driver's register reads),
      // taken from the simulator's workers while they run the program; at a lower priority it uses the CPUs they leave idle. VGPU_HOST_GPU_START_NICE.
      if (nice_by > 0) setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), nice_by);
      r26_thread_enter();   // (round 26: the driver's namespace's C library on this thread)
      bool ok = false;
      std::string why;
      struct QueueScope {   // the driver's queue count (turbo mode only), in the environment from before the driver is loaded to the return of cuInit
        bool on;
        explicit QueueScope(bool turbo) : on(turbo) { if (on) driver_queue_count_begin(); }
        void end() { if (on) { on = false; driver_queue_count_end(); } }
        ~QueueScope() { end(); }
      } queue_scope(!exact_gate);
      do {
        const bool helped = !exact_gate && r36h_connect(self->api, lib, self->slot);   // (round 36 part V, patch 0158: VGPU_HOST_GPU_HELPER)
        if (!helped && !self->api.load(lib.c_str())) { why = "cannot load the real driver " + lib; break; }
        r28launchq_wrap_api(self->api);   // (round 28 part O: VGPU_HOST_GPU_LAUNCHQ_PROF)
        r30launch_wrap_api(self->api);   // (round 30 part A: VGPU_HOST_GPU_LAUNCH, cuCtxSetCurrent only when the thread's context changes)
        const CUresult init_r = self->api.cuInit(0);
        queue_scope.end();   // (the driver has read its queue count at cuInit: section 27)
        if (init_r) { why = "cuInit failed"; break; }
        CUdevice d;
        int dev = 0;
        if (self->multi) {   // (turbo mode: the slot's own card; exact mode asks for the driver's device 0 as before)
          int count = 0;
          if (self->api.cuDeviceGetCount) self->api.cuDeviceGetCount(&count);
          else count = self->slot == 0 ? 1 : 0;
          const CardPick pick = pick_card(self->slot, self->has_list ? &self->card_list : nullptr, self->cvd_set ? self->cvd.c_str() : nullptr, count);
          if (pick.index < 0) {
            self->no_card = true;
            why = "simulated device " + std::to_string(self->slot) + " has no host card (" + card_why_text(pick.why) + "; the driver shows " + std::to_string(count) +
                  "), so it stays in the simulator";
            break;
          }
          dev = pick.index;
        }
        self->card_dev = dev;
        if (self->api.cuDeviceGet(&d, dev)) { why = "no device " + std::to_string(dev); break; }
        int mp = 0, cmaj = 0, cmin = 0;
        self->api.cuDeviceGetAttribute(&mp, kAttrMultiprocessors, d);
        self->api.cuDeviceGetAttribute(&cmaj, kAttrCcMajor, d);
        self->api.cuDeviceGetAttribute(&cmin, kAttrCcMinor, d);
        if (exact_gate && (cmaj * 10 + cmin != sm || static_cast<uint32_t>(mp) != mp_want)) {
          why = "the card (sm_" + std::to_string(cmaj * 10 + cmin) + ", " + std::to_string(mp) + " SMs) is not the simulated device (sm_" +
                std::to_string(sm) + ", " + std::to_string(mp_want) + " SMs)";
          break;
        }
        self->host_sm = cmaj * 10 + cmin;
        self->host_mp = static_cast<uint32_t>(mp);
        if (!exact_gate) {   // (the launch limits of the card, for the fit check; a limit the driver does not give stays 0 and the check refuses)
          CardLimits& L = self->limits;
          const auto get = [&](int attr) {
            int v = 0;
            return self->api.cuDeviceGetAttribute(&v, attr, d) == 0 && v > 0 ? static_cast<uint32_t>(v) : 0u;
          };
          L.max_threads_per_block = get(kAttrMaxThreads);
          for (int i = 0; i < 3; ++i) {
            L.max_block[i] = get(kAttrMaxBlockX + i);
            L.max_grid[i] = get(kAttrMaxGridX + i);
          }
          L.shared_optin = get(kAttrSharedOptin);
          L.regs_per_block = get(kAttrMaxRegisters);
          L.cooperative = get(kAttrCooperative) != 0;
        }
        if ((self->r38nt_ctx_error = self->api.cuDevicePrimaryCtxRetain(&self->ctx, d)) || self->api.cuCtxSetCurrent(self->ctx)) { why = "no context"; break; }
        if (!exact_gate) {
          size_t freeb = 0, total = 0;
          if (self->api.cuMemGetInfo(&freeb, &total) == 0) self->limits.memory_total = total, self->r38nt_used_at_start = total - freeb;
        }
        CUdeviceptr p = 0;
        const CUresult r = self->api.cuMemAddressReserve(&p, kDeviceVaStride, 0, base, 0);
        if (r || p != base) { why = "the card did not give the simulator's address window"; break; }
        if (!exact_gate) self->pipe_ready();   // (round 23: the pinned staging of the copies to the card, off the launching thread)
        ok = true;
        g_r36h_own = !helped && !exact_gate && self->slot == 0;   // (round 36 part V)
        if (!exact_gate && !helped) self->r34sw_at_start(true);   // (round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM=hold, the recorded warms before the start is done)
      } while (false);
      {
        std::lock_guard<std::mutex> g(sh->mu);
        sh->done = true;
        sh->ok = ok;
        sh->why = why;
        sh->took_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - self->start_began).count();   // (round 36 part L)
        sh->cv.notify_all();
      }
      if (ok && !exact_gate) self->r34sw_at_start(false);   // (round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM=queue, with sh->mu released)
    }).detach();
  }

  // Waits (to the 10 s deadline, counted from the start) for the driver. False: it cannot be used; the mode is off from now on.
  bool await_start() {
    if (start_ready) return true;
    if (start_failed) return false;
    begin_start();
    auto sh = start_sh;
    std::unique_lock<std::mutex> lk(sh->mu);
    const auto wait_t0 = std::chrono::steady_clock::now();
    const bool answered = sh->cv.wait_until(lk, start_began + std::chrono::seconds(10), [&] { return sh->done; });
    ks.start_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_t0).count();
    ks.start_thread_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_began).count();
    if (!answered) {
      if (!quiet()) std::fprintf(stderr, "host_gpu: the driver did not answer within 10 s (an address outside the card's range hangs on some systems); mode off\n");
      start_failed = dead = true;
      return false;
    }
    if (!sh->ok) {
      if (!r38nt_start_failed() && !quiet()) std::fprintf(stderr, "host_gpu: %s%s\n", sh->why.c_str(), no_card ? "" : "; mode off");
      start_failed = dead = true;
      return false;
    }
    window_base = va_base;
    mapped_end = va_base;
    backing.window_base = backing.run_end = va_base;
    start_ready = true;
    // (round 28 part O, patch 0071: this thread came through for_device before the driver's namespace existed when the start was not a prestart
    // (VGPU_HOST_GPU_PRESTART=0, a history hold), and its first call into the driver's PTX compiler then crashed in isspace: swa_decode's card operation)
    r26_thread_enter();
    if (mode == Mode::Turbo) {
      r38sp_begin();   // (round 38 part B, patch 0218: VGPU_HOST_GPU_SPLIT)
      host_known = true;
      multiprocessors = host_mp;   // (the first-launch rule's SM count is the card's)
      // The verdicts made before the driver was up chose images for the simulated profile's architecture: made again for the card's, when it is another.
      if (host_sm != want_sm) {
        eligible.clear();
        module_cards.clear();
        r27_kref.clear();   // (round 27: keyed by the module cards just dropped)
      }
      r34sw_merge();   // (round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM=hold, the shapes the start thread warmed marked seen; before r33pw_begin, which skips seen ones)
      r33pw_begin();   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM, the recorded TF32 shapes queued on the library's warm thread)
    }
    return true;
  }

  // At exit: a driver start that is still running must not race the process's teardown (the real driver's own exit handlers). Bounded by the same deadline.
  void settle_start() {
    if (!start_sh) return;
    std::unique_lock<std::mutex> lk(start_sh->mu);
    start_sh->cv.wait_until(lk, start_began + std::chrono::seconds(10), [&] { return start_sh->done; });
  }

  // The granules of [lo, hi) are backed by physical memory on the card (filled with zeros when first mapped).
  // Section 25: while the program holds address reservations the window is backed range by range (ensure_range) and not as one run up to the highest address, which
  // would back the reservations' unmapped space too; the bookkeeping is vgpu::hostgpu::Backing (host_gpu_track.hpp), which a unit test runs.
  Backing backing;
  bool ensure_mapped(uint64_t hi) {
    backing.window_base = window_base;
    if (!backing.ensure_run(hi, kGranule, [&](uint64_t lo, uint64_t to) { return back_gaps(lo, to); })) return false;
    mapped_end = backing.run_end;
    return true;
  }
  bool ensure_range(uint64_t lo, uint64_t hi) {
    backing.window_base = window_base;
    if (r36ub::process_on()) r36ub_tidy();   // (round 36 part B7, patch 0194)
    return backing.ensure_range(lo, hi, kGranule, [&](uint64_t l, uint64_t h) { return back_gaps(l, h); });
  }
  uint64_t backed_bytes() const { return backing.bytes(); }

  // Backs [lo, hi) (granule aligned, nothing of it backed yet) on the card.
  bool back_gaps(uint64_t lo, uint64_t hi) {
    if (!r37fill_clear(lo, hi)) return false;   // (round 37 part F, patch 0200)
    if (r36ub_can()) return r36ub_back(lo, hi);   // (round 36 part B7, patch 0194)
    const uint64_t size = hi - lo;
    size_t freeb = 0, total = 0;
    api.cuMemGetInfo(&freeb, &total);
    if (!window_fits(size, freeb)) return r38nt_unbacked(size, freeb, total), false;
    CUmemAllocationProp prop = {};
    prop.type = 1;   // CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = card_dev;
    CUhandle h;
    CUresult r = api.cuMemCreate(&h, size, &prop, 0);
    if (!r) r = api.cuMemMap(lo, size, 0, h, 0);
    CUmemAccessDesc ad = {};
    ad.location = prop.location;
    ad.flags = 3;   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    if (!r) r = api.cuMemSetAccess(lo, size, &ad, 1);
    if (!r) r29m3_on_backed(lo, size);   // (round 29 part G, patch 0111: VGPU_HOST_GPU_MULTI3, granted to the peer cards this window joined)
    if (r) {
      if (logging()) std::fprintf(stderr, "host_gpu: mapping 0x%llx + %llu MiB failed (%d)\n", static_cast<unsigned long long>(lo), static_cast<unsigned long long>(size >> 20), r);
      return false;
    }
    api.cuMemsetD8(lo, 0, size);
    return true;
  }
#include "host_gpu_r36_unback_members.inc"   // (round 36 part B7, patch 0194)
#include "host_gpu_r38_bigroute_members.inc"   // (round 38 part A, patch 0217)
#include "host_gpu_r38_split_members.inc"   // (round 38 part B, patch 0218)

  // VGPU_HOST_GPU_DIV=1: kernels whose only outside-the-set instructions are the IEEE division idiom (host_gpu.hpp division_idiom_only) are in the set. The
  // card's exhaustive division check (tools/probes/hostgpu_sfu_exhaustive.cu div) ran clean on an A10G (Round sp44); it stays a switch, off by default, because
  // no other card was run.
  bool div_idiom = false;
  // VGPU_HOST_GPU_SQRT=1: the same for the IEEE square root idiom (host_gpu_idiom.hpp; Round sp68), alone or with the division idiom. Off by default: the
  // card's sqrt.rn check passed on an A10G only (Round sp44), and the refinement is not exact for every reciprocal square root one ulp off (a few hundred
  // inputs in 2^31 fail, test_host_gpu_ref), so a card of another architecture has to pass the probe before it can be trusted with it.
  bool sqrt_idiom = false;
  // VGPU_HOST_GPU_WIDER=0: the safety rules before Round sp66, for A/B runs: any variable, external function or device-side launch in a module refuses all its
  // kernels, a live texture object and a graph's launch refuse every launch, and turbo mode's float atomics with a value, CAS and EXCH are an opt-in (VGPU_HOST_GPU_ATOMICS=1).
  bool wider = true;
  // Turbo mode (docs/perf-design/12-host-gpu-turbo.md section 23): a cooperative launch goes to the card as one (VGPU_HOST_GPU_COOP=0 keeps it in the
  // simulator), and so does a launch with an argument into mapped host memory, which the card is given at the same address (VGPU_HOST_GPU_HOSTMAP=0).
  bool coop = true;
  bool hostmap = true;
  bool vmm = false;   // VGPU_HOST_GPU_VMM (turbo mode, section 25): mappings of cuMemMap are part of the card copy
  std::map<uint64_t, uint64_t> pinned;   // host buffers registered with the driver, by address, with their length
  uint64_t pinned_unmaps = 0;            // MemoryManager::host_unmaps() when they were registered

  // Registers every host buffer the simulator has mapped with the driver, so that a pointer into one, in an argument or in memory, means the same
  // there. Registered with DEVICEMAP, a buffer's device pointer is its host pointer (measured, A10G, driver 595: checked here, for every buffer).
  // False: a buffer could not be given, and the launch stays in the simulator.
  bool pin_host_maps(MemoryManager& mem) {
    if (!api.cuMemHostRegister || !api.cuMemHostUnregister || !api.cuMemHostGetDevicePointer) return false;
    r38sb_unpin_all();   // (round 38 part S, patch 0229)
    if (const uint64_t n = mem.host_unmaps(); n != pinned_unmaps) {   // (a buffer freed and mapped again at its address is other memory)
      for (const auto& [base, len] : pinned) api.cuMemHostUnregister(reinterpret_cast<void*>(base));
      pinned.clear();
      pinned_unmaps = n;
    }
    for (const MemoryManager::HostSpan& sp : mem.host_spans()) {
      if (sp.base != reinterpret_cast<uint64_t>(sp.host) || sp.len == 0) return false;
      if (const auto it = pinned.find(sp.base); it != pinned.end()) {
        if (it->second == sp.len) continue;
        api.cuMemHostUnregister(sp.host);
        pinned.erase(it);
      }
      CUdeviceptr dev = 0;
      if (api.cuMemHostRegister(sp.host, sp.len, kHostRegisterDeviceMap)) return false;
      if (api.cuMemHostGetDevicePointer(&dev, sp.host, 0) || dev != sp.base) {
        api.cuMemHostUnregister(sp.host);
        return false;
      }
      pinned[sp.base] = sp.len;
    }
    return true;
  }

  struct Decision {
    bool ok = false;
    const char* why = "";
    Refused kind = Refused::No;
    TurboRefusal rr = TurboRefusal::None;
    uint64_t instrs = 0;
    bool runnable = false, back_edge = false, loop = false;
    bool printf = false;   // (Verdict::printf)
    bool trap = false;     // (Verdict::trap)
    bool host_args = false;   // an argument points into mapped host memory (turbo mode: the card is given it before the launch)
    const exec::BlockProbe* probe = nullptr;   // the kernel's followed loops (Verdict::probe; the table of verdicts keeps it), or null
  };

  // ---- a module's variables on the card (Round sp66; vgpu/host_gpu_image.hpp) ----
  // The card loads a cubin whose references to the module's variables are the simulator's addresses, so the card reads and writes the simulator's
  // copy, which the window mirrors like any allocation (pushed when the simulator wrote it, pulled when the card did); cudaMemcpyToSymbol,
  // cudaMemcpyFromSymbol and cudaGetSymbolAddress all name that copy already. A constant bank that holds __constant__ variables is read with
  // c[bank][offset], from the card's own bank, which no relocation names: before every launch of the module on the card it is copied from the
  // window (device to device, after the launch's push, when the window holds the truth). Kernels cannot write a constant bank, so nothing comes back.
  struct BankCopy {
    uint64_t sim_va = 0, size = 0;
    CUdeviceptr card = 0;
  };
  struct ModuleCard {
    std::string refuse;                 // set: no kernel of the module can go to the card, and why
    bool refuse_is_image = false;       // ... because of the image (turbo mode: none runs on the card, or it cannot be read), not the module's variables
    bool patched = false;               // the card loads `image`, not the module's own cubin
    CardImage image;
    std::vector<std::pair<std::string, uint64_t>> banks;   // constant banks with variables: section name, simulator address
    std::vector<BankCopy> copies;       // ... resolved on the card when the module is loaded there
    // Turbo mode: the image the card is given, chosen for the card's own architecture (vgpu/host_gpu_source.hpp pick_card_image).
    const sass::Module* view = nullptr;     // the module whose code the scan reads: the simulator's (exact mode, and a card image that is its own) or `analysis`
    std::shared_ptr<sass::Module> analysis; // the analysis-only module of a card cubin that is not the simulator's image
    bool is_ptx = false;                    // the card is given PTX, which the driver compiles
    std::string own;                        // the bytes the card loads when they are neither the simulator's image nor patched: the chosen candidate's
    bool use_own = false;
    std::string what;                       // "sm_86 cubin", "compute_75 PTX": for the log
    PtxScan ptx;                            // is_ptx: what the text scan found
    bool same_as_sim = true;
    int arch = 0, sim_arch = 0;             // (round 37 part D, patch 0199) what the card's image and the simulator's were compiled for
    bool retargeted = false;                // turbo: plain sm_90 PTX given to an older card with its target line rewritten (pick_retarget_image)
    bool counted_retarget = false;
    bool from_cut = false;                  // (round 36, patch 0155) the whole module, after the driver refused a cut of it
    bool guarded = false;                   // (patch 0191) from_cut, and it was the guard that refused the cut, not this process's driver
    bool load_failed = false;               // the driver did not load the image (said once; its kernels stay in the simulator)
    // Round 17 (vgpu/host_gpu_ptxcard.hpp): what the rewrite of this module's PTX needs, and what the card's module was given.
    PtxCardScan pc;
    bool recorded = false;                  // the card's text sets the write map at every store
    CUdeviceptr tab = 0;                    // the card's kPtxCardTable (0: the text has none)
    std::vector<uint64_t> tab_vals;         // ... as last written
  };
  std::map<const void*, ModuleCard> module_cards;
  uint64_t r37at_named = 0, r37at_shaped = 0;   // (round 37 part D, patch 0199: kernels refused as cub's or thrust's, and by the shape of their build)

  // The module a kernel is in, as the tables here know it: the images the card may be given (turbo mode, one per module), else the simulator's cubin.
  const void* module_key(const ptx::EntryFn& fn) const {
    if (mode == Mode::Turbo && fn.card) return fn.card->uid.key();   // (patch 0193)
    return fn.sass ? fn.sass->uid.key() : nullptr;
  }

  // The variables of a module on the card (Round sp66; vgpu/host_gpu_image.hpp). `sim`: the module the simulator runs, whose variables the card must
  // address where the simulator put them; `view`: the module whose cubin the card loads (the same, or the analysis of the card's own image, whose
  // variables must then be laid out as the simulator's are). `bytes`: the card's cubin.
  void module_variables(ModuleCard& mc, const sass::Module* sim, const sass::Module& view, const uint8_t* bytes, size_t n) {
    if (!view.managed.empty() || (sim && !sim->managed.empty())) {   // (host memory: the window does not hold it)
      mc.refuse = "the module has __managed__ variables";
      return;
    }
    std::set<std::string> sections;   // the sections that hold variables, by the table of them
    bool any_variable = false;
    for (const sass::CubinSymbol& sym : view.cubin.symbols) {
      if (sym.function || sym.name.empty() || sym.name[0] == '.') continue;
      any_variable = true;
      if (sim && sim->symbol_va.count(sym.name) && sim->section_va.count(sym.section)) sections.insert(sym.section);
    }
    if (&view != sim) {   // the card's image is not the simulator's: its variables are the simulator's only if the two modules lay them out alike
      if (any_variable && !sim) {
        mc.refuse = "module variables: the card image has variables and the simulator runs the module from PTX";
        return;
      }
      if (sim) {
        if (const std::string why = variable_layout_mismatch(view.cubin, sim->cubin); !why.empty()) {
          if (r27_vars) r27_vars_module(mc, *sim, view, bytes, n, why);   // (round 27: each variable at the simulator's one, or refused)
          else mc.refuse = "module variables: " + why;
          return;
        }
      }
    }
    if (sections.empty()) return;
    mc.image = card_image_at_sim_addresses(bytes, n, [&](const std::string& sec) -> std::optional<uint64_t> {
      if (!sections.count(sec)) return std::nullopt;
      return sim->section_va.at(sec);
    });
    if (!mc.image.ok) {
      mc.refuse = "module variables: " + mc.image.why;
      return;
    }
    mc.patched = true;
    for (const std::string& sec : sections)
      if (sec.rfind(".nv.constant", 0) == 0) mc.banks.emplace_back(sec, sim->section_va.at(sec));
  }

  // VGPU_HOST_GPU_PTX_DUMP=<directory>: the PTX of each module the card may be given, as the program has it (.orig.ptx) and as the card gets it (.card.ptx).
  static void dump_ptx(const char* dir, const std::string& text, const char* what) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (char ch : text) h = (h ^ static_cast<uint8_t>(ch)) * 0x100000001b3ull;
    char path[600];
    std::snprintf(path, sizeof path, "%s/%016llx.%s.ptx", dir, static_cast<unsigned long long>(h), what);
    if (FILE* f = std::fopen(path, "w")) {
      std::fwrite(text.data(), 1, text.size(), f);
      std::fclose(f);
    }
  }

#include "host_gpu_r39_rpcmov_members.inc"  // (round 39 part f, patch 0256)
#include "host_gpu_r36_cutguard_members.inc"   // (round 36 part Z7, patch 0191: VGPU_HOST_GPU_CUTGUARD)
  // Round 36 part S (patch 0155, docs/cutload-r36.md): the driver refused `mc`'s image and that image is a FIRSTFWD cut: `mc` is made again from the
  // module's whole image (in place: the launch holds references to it). False: not a cut, or the whole image cannot stand in for it.
  bool r36_whole_after_cut(const ptx::EntryFn& fn, ModuleCard& mc) {
    if (mode != Mode::Turbo || mc.is_ptx || !mc.same_as_sim || mc.from_cut || !fn.card || !fn.card->whole) return false;
    ++r30ff::stats().cut_refused;
    if (!fn.card->use_whole(image_sm())) return false;
    r27_kref.erase(&mc);
    mc = ModuleCard();
    r36_make_card(fn, mc);
    mc.from_cut = true;
    return mc.refuse.empty() && !mc.is_ptx && !r27_kref.count(&mc);   // (the kernels were judged on the cut, whose code is the whole image's)
  }

  // Round 36 part N (patch 0163, docs/cut120-r36.md): a FIRSTFWD cut of an sm_100+ cubin (Mercury sections) is loaded with the driver's error log. A cut its
  // finalizer rejects still loads (CUDA_SUCCESS, the SASS unfinalized) and fails the process's NEXT module load, whoever makes it (docs/cutfix-r32.md): a message
  // in the log counts as a refusal here, the leftover error is taken by a second load of the same bytes, and r36_whole_after_cut gives the card the whole module.
  bool r36_merc_cut(const ptx::EntryFn& fn, const ModuleCard& mc) const {
    return mode == Mode::Turbo && !mc.is_ptx && mc.same_as_sim && !mc.from_cut && fn.card && fn.card->whole && fn.sass && fn.sass->sm >= 100 && r30ff::merc_on(fn.sass->sm) && api.cuModuleLoadDataEx;   // (patch 0182: by the driver's version)
  }
  CUresult r36_merc_load(CUmodule* mod, const void* bytes) {
    char err[512] = {0};
    int opt[] = {5, 6};   // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    void* val[] = {err, reinterpret_cast<void*>(sizeof err)};
    const CUresult r = api.cuModuleLoadDataEx(mod, bytes, 2, opt, val);
    if (r || !err[0]) return r;
    CUmodule again = nullptr;
    (void)api.cuModuleLoadData(&again, bytes);
    if (logging()) std::fprintf(stderr, "host_gpu: the driver rejected a cut's Mercury code: %.300s\n", err);
    return CUresult{200};   // CUDA_ERROR_INVALID_IMAGE
  }

  ModuleCard& module_card(const ptx::EntryFn& fn) {
    const void* key = module_key(fn);
    if (const auto it = module_cards.find(key); it != module_cards.end()) return it->second;
    return r36_make_card(fn, module_cards[key]);
  }
  ModuleCard& r36_make_card(const ptx::EntryFn& fn, ModuleCard& mc) {
    r36nl::Span r36_s("make_card", &fn.name);   // (round 36 part R6, patch 0181)
    const sass::Module* sim = fn.sass.get();
    struct MadeTime {   // (round 23: ImageRent's measured rate)
      ImageRent& r;
      size_t n;
      std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
      ~MadeTime() { r.note_made(n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
    } made_time{image_rent, sim && mode == Mode::Turbo ? sim->image.size() : 0};
    if (mode != Mode::Turbo) {   // exact mode: the simulator's own image, as always
      mc.view = sim;
      if (!sim) {
        mc.refuse = "not a SASS module";
        return mc;
      }
      module_variables(mc, sim, *sim, sim->image.data(), sim->image.size());
      return mc;
    }
    // Turbo mode: the best image the card can run. A module with no image list (loaded before the mode was on, or from no fatbin) has the simulator's
    // own cubin as its only candidate.
    std::vector<CardCandidate> own_list;
    // (round 18: a registered fatbin's images are read here, the first time a kernel of the module is judged, and only those this card can run)
    const auto list_t0 = std::chrono::steady_clock::now();
    const std::vector<CardCandidate>* cands = fn.card ? &fn.card->list(image_sm()) : nullptr;
    ks.img_list_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - list_t0).count();
    ++ks.img_modules;
    if (cands && cands->empty() && fn.card->fill) cands = nullptr;   // (as card_source_from_fatbin's null for a fatbin with nothing in it)
    if (!cands && sim && !sim->image.empty()) {
      CardCandidate c;
      c.kind = CardCandidate::Cubin;
      c.arch = sim->sm;
      c.suffix = sim->cubin.arch_specific ? 'a' : 0;
      c.bytes.assign(reinterpret_cast<const char*>(sim->image.data()), sim->image.size());
      own_list.push_back(std::move(c));
      cands = &own_list;
    }
    const auto refuse_image = [&](std::string why) -> ModuleCard& {
      mc.refuse = std::move(why);
      mc.refuse_is_image = true;
      return mc;
    };
    if (!cands) return refuse_image("the module has no image the card can load");
    const int sm = image_sm();
    int pick = pick_card_image(*cands, sm);
    bool retarget = false;
    if (pick < 0 && (pick = pick_retarget_image(*cands, sm)) >= 0) retarget = true;   // (plain sm_90 PTX for an sm_80/86/87 card: the target line is rewritten, below)
    bool wide = false;   // (round 27, patch 0065: any PTX newer than the card, vgpu/host_gpu_r27_jit.hpp)
    if (pick < 0 && r27_wide && (pick = r27_pick_wide_retarget(*cands, sm)) >= 0) retarget = wide = true;
    if (pick < 0) return refuse_image("no image of the module runs on the card (sm_" + std::to_string(sm) + "): it holds " + describe_candidates(*cands));
    const CardCandidate& c = (*cands)[static_cast<size_t>(pick)];
    mc.arch = c.arch;   // (round 37 part D, patch 0199)
    mc.sim_arch = sim ? sim->sm : r37at::ptx_arch(fn.card ? fn.card->list(want_sm) : *cands, want_sm);
    if (c.kind == CardCandidate::Ptx) {
      mc.is_ptx = true;
      mc.what = "compute_" + std::to_string(c.arch) + (c.suffix ? std::string(1, c.suffix) : std::string()) + " PTX";
      // Round 17: the variables the card's text will read at the simulator's addresses are no reason to keep the module (ptx_card_rewrite, at function_for).
      std::set<std::string> at_sim;
      if (ptxcard_on) {
        mc.pc = r28load_scan(fn, c.bytes);   // (round 28 part R: a worker's result for the same text, or the call)
        if (mc.pc.ok) at_sim.insert(mc.pc.globals.begin(), mc.pc.globals.end());
        else ++pcs.unreadable;
        if (!mc.pc.ok && logging()) std::fprintf(stderr, "host_gpu: the card's PTX is not rewritten (%s): its variables and stores are as before\n", mc.pc.why.c_str());
        if (const char* dir = std::getenv("VGPU_HOST_GPU_PTX_DUMP"); dir && *dir) dump_ptx(dir, c.bytes, "orig");
      }
      mc.ptx = r28load_ptxscan(fn, c.bytes, sw.printf_off, retarget && !wide, sw.ptx_vars_unreferenced, sw.assert_off, ptxcard_on ? &at_sim : nullptr);
      if (wide && mc.ptx.refuse.empty())   // (round 27: the forms the card's architecture lacks, by the card's sm)
        if (std::string why = r27_retarget_refusal(c.bytes, sm); !why.empty()) mc.ptx.refuse = std::move(why), mc.ptx.never = true;
      mc.own = c.bytes;
      if (retarget) {
        mc.retargeted = true;
        mc.what += " retargeted to sm_" + std::to_string(sm);
        mc.own = wide ? r27_retarget_text(c.bytes, sm) : retarget_ptx_text(c.bytes, sm);
        if (mc.own.empty()) return refuse_image(wide ? "the PTX has no `.target sm_` line to retarget" : "the PTX has no plain `.target sm_90` line to retarget");
        if (!mc.ptx.refuse.empty()) {
          ++stats.retarget_refused;
          jit_stats.wide_refused += wide;
          return refuse_image(std::string("compute_") + std::to_string(c.arch) + (c.suffix ? std::string(1, c.suffix) : std::string()) + " PTX could be retargeted to sm_" + std::to_string(sm) + " but " + mc.ptx.refuse);
        }
        jit_stats.wide += wide;
      }
      mc.use_own = true;
      mc.same_as_sim = false;
      return mc;
    }
    mc.what = "sm_" + std::to_string(c.arch) + (c.suffix ? std::string(1, c.suffix) : std::string()) + " cubin";
    const bool same = sim && sim->image.size() == c.bytes.size() && std::memcmp(sim->image.data(), c.bytes.data(), c.bytes.size()) == 0;
    mc.same_as_sim = same;
    if (same) {
      mc.view = sim;
      module_variables(mc, sim, *sim, sim->image.data(), sim->image.size());
      return mc;
    }
    // Another image than the one the simulator runs: read its code without loading it (sass::analyze: no device memory), and give the card its own bytes.
    const auto read_t0 = std::chrono::steady_clock::now();
    struct ReadTime {
      CardKeepStats& k;
      std::chrono::steady_clock::time_point t0;
      size_t n;
      ~ReadTime() { k.img_read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); k.img_bytes += n; }
    } read_time{ks, read_t0, c.bytes.size()};
    try {
      mc.analysis = sass::analyze(reinterpret_cast<const uint8_t*>(c.bytes.data()), c.bytes.size());
    } catch (const Error& e) {
      return refuse_image("the card's image (" + mc.what + ") cannot be read: " + e.message());
    }
    mc.view = mc.analysis.get();
    mc.own = c.bytes;
    mc.use_own = true;
    module_variables(mc, sim, *mc.analysis, reinterpret_cast<const uint8_t*>(mc.own.data()), mc.own.size());
    return mc;
  }

  Decision kernel_eligible(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem) {
    Decision d;
    const auto unsafe = [&](const char* why) {
      d.why = why;
      d.kind = Refused::Safety;
      return d;
    };
    const bool turbo = mode == Mode::Turbo;
    if (!turbo && (!fn.sass || fn.sass->image.empty())) return unsafe("not a SASS module");
    const std::array<uint32_t, 3> no_cluster{0, 0, 0};
    if ((cfg.cooperative && !(turbo && coop)) || ((cfg.cluster != no_cluster || fn.req_cluster != no_cluster) && !(turbo && !cfg.cooperative && r39tm_cluster(cfg.cluster != no_cluster ? cfg.cluster : fn.req_cluster, cfg.grid)))) return unsafe("cooperative or cluster launch");   // (a cluster: round 39, patch 0246)
    // (Texture objects: a kernel reads one only through a texture or surface instruction, which neither the exact set nor any turbo class admits,
    // so a launch is no longer refused because the device has one; until Round sp66 one live texture object kept every launch off the card.)
    if (!wider && cfg.textures) return unsafe("texture objects");
    // (A graph's launch: every kernel of a graph is given the graph's conditional handles, but a kernel reaches them only by calling
    // cudaGraphSetConditional or launching a graph from the device, which keeps it in the simulator by what it calls (below); until Round sp66
    // every launch of a graph was refused.)
    if (!wider && cfg.conditionals) return unsafe("inside a graph with conditionals");
    if (cfg.warp_size && cfg.warp_size != 32) return unsafe("warp size");
    // (host_map_possible first: an inline range check, then the lookup. CUDA Samples LargeKernelParameter passes 32 KiB of parameters a launch,
    // 2,002 launches: the out-of-line lookup of every word cost it 6 % with the mode on and no launch sent, on the A10G rig.)
    for (const auto& a : args)
      for (size_t i = 0; i + 8 <= a.size(); i += 8) {
        uint64_t v;
        std::memcpy(&v, &a[i], 8);
        if (v && mem.host_map_possible(v) && mem.is_host_mapped(v)) {
          if (!(turbo && hostmap)) return unsafe("argument points into mapped host memory");
          d.host_args = true;
        }
        // Several cards: a card holds its own device's window and nothing of another simulated device's, so a pointer into another window (a peer pointer: documented
        // CUDA, it needs peer access, which card_blocker below already keeps off the card) would fault there, and a fault kills every context of the process (measured,
        // tools/multicard/va_probe.cu step 9). The simulator answers such a launch as it always did. Not in exact mode, which has the one device.
        // Round 26 part C (patch 0060): only while another simulated device has a runtime. With one, no other window holds memory a launch could reach
        // without peer access (which card_blocker keeps off the card), and the words this caught were integers: PyTorch's copy kernels pass pairs of
        // 32-bit strides (0x2100 and 0x10800 is 0x210000010800, "device 1"), which kept mini-Ergo's copies in the simulator, each pulling all the card held.
        if (multi && addr_in_other_window(v, slot, kDeviceVaBase, kDeviceVaStride, kDeviceVaWindows) && r26_other_windows_live(g_runtimes.load(std::memory_order_relaxed)))
          return unsafe("argument points into another simulated device's memory");
      }
    // Device memory that is not in the allocation table (VMM mappings, IPC, the kernel heap) is not on the card: a pointer to it, from an argument or from
    // memory, would read what the card never got. Not cached: a mapping can appear between two launches of one kernel.
    // (round 34 part E, patch 0131, VGPU_HOST_GPU_MULTIPOLICY: a peer link alone does not refuse the launch here; the kernel's own addresses are checked with
    // its verdict, at the two returns below, r34mp_gate)
    const char* r34_blocker = nullptr;
    if (const char* blocker = mem.card_blocker(turbo && vmm)) {
      if (turbo && r28multi2_peer_admits(r28multi2_process_switches(), blocker)) {
        r28multi2_note_peer_admitted();   // (round 28 part Z, patch 0082: VGPU_HOST_GPU_MULTI2_PEER=trust; a peer pointer in the arguments was refused above)
      } else if (turbo && r34mp::peer_link_checked(r34mp::process_switches(), blocker)) {
        r34_blocker = blocker;
      } else {
        return unsafe(blocker);
      }
    }
    // Turbo mode with its performance rules off (VGPU_HOST_GPU_FIT=1) decides on the card itself: the image the card runs is chosen for its own
    // architecture, so the card is started before the first verdict (with the rules, the driver starts only when a launch has been decided to go there).
    if (turbo && fit && !host_known && !await_start()) return unsafe("the host GPU could not be started");
    const auto key = std::make_pair(module_key(fn), fn.name);
    const auto decision_of = [&](const Verdict& v) {
      d.ok = v.ok || (v.trap_only && cfg.cooperative && coop);   // (the trap of grid.sync() is for a launch that is not cooperative)
      d.why = v.why;
      d.kind = v.kind;
      d.rr = v.rr;
      d.instrs = v.instrs;
      d.runnable = v.runnable;
      d.back_edge = v.back_edge;
      d.loop = v.loop;
      d.printf = v.printf;
      d.trap = v.trap;
      d.probe = v.probe.count ? &v.probe : nullptr;
      return d;
    };
    if (const auto it = eligible.find(key); it != eligible.end()) return r34mp_gate(decision_of(it->second), fn, r34_blocker);   // (patch 0131)
    const auto verdict_t0 = std::chrono::steady_clock::now();
    struct VerdictTime {
      CardKeepStats& k;
      std::chrono::steady_clock::time_point t0;
      ~VerdictTime() { k.verdict_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); ++k.verdicts; }
    } verdict_time{ks, verdict_t0};
    ModuleCard& mcard = module_card(fn);
    const sass::Module* const mv = mcard.view;   // (null: the module has no image to read)
    const bool say = logging() && !turbo;   // exact mode's log lines, as they always were; turbo mode says its own below
    Verdict v;
    bool ok = true;
    const char* why = "";
    std::vector<std::pair<uint64_t, uint64_t>> branches;
    // What the kernel needs of its module besides code (Round sp66): the module's variables at the simulator's addresses (module_card), and no
    // external function the card cannot run for it (vgpu/host_gpu.hpp extern_kind). Until Round sp66 any variable, external function or device-side
    // launch anywhere in the module kept all its kernels in the simulator.
    PtxScan no_scan;
    const PtxScan& pscan = mcard.is_ptx ? mcard.ptx : no_scan;
    bool image_refusal = mcard.refuse_is_image;   // (the reason is the image, not the module's variables or externs)
    if (mv && !mcard.is_ptx && !wider && (!mv->symbol_va.empty() || !mv->cubin.externs.empty() || mv->device_launches)) {   // (the rule before Round sp66, VGPU_HOST_GPU_WIDER=0)
      ok = false;
      v.why_text = "module variables, device calls or device-side launches: " + module_detail(*mv, fn.name);
      why = v.why_text.c_str();
    } else if (!mcard.refuse.empty()) {
      ok = false;
      v.why_text = mcard.refuse;
      why = v.why_text.c_str();
    } else if (turbo && r37at::refused(fn.name, mcard.sim_arch, mcard.arch)) {   // (round 37 part D, patch 0199)
      ok = false;
      image_refusal = true;
      ++r37at_named;
      v.why_text = "the program shapes this launch for the simulated card's image (sm_" + std::to_string(mcard.sim_arch) + "), and the card's was compiled for sm_" + std::to_string(mcard.arch);
      why = v.why_text.c_str();
    } else if (const std::string* r27 = r27_kernel_refused(&mcard, fn.name)) {   // (round 27: this kernel of the card's build reads a string the simulator's lacks)
      ok = false;
      v.why_text = *r27;
      why = v.why_text.c_str();
    } else if (const char* r38 = r38sb_unfit(&mcard, fn)) {   // (round 38 part H, patch 0225: a sibling, and the program's own kernel is no stub here)
      ok = false;
      why = r38;
    } else if (mcard.is_ptx) {   // (turbo mode: the card compiles the PTX itself; what its text holds was scanned when the image was chosen)
      if (!pscan.refuse.empty() && !pscan.never) {
        ok = false;
        v.why_text = pscan.refuse;
        why = v.why_text.c_str();
      }
      v.printf = pscan.printf && !verify;
      v.trap = pscan.trap;
      if (pscan.printf && verify) {
        ok = false;
        v.why_text = "the kernel calls vprintf (not under VGPU_HOST_GPU_VERIFY: it would print twice)";
        why = v.why_text.c_str();
      }
    } else {
      const sass::Module& m = *mv;
      for (const std::string& f : sass::reachable(m, fn.name)) {
        const bool devrt = exec::devrt::lookup(f) != exec::devrt::Fn::None;
        bool builtin = false;   // (a function the simulator runs in place of the cubin's code, whether the cubin has code for it or not)
        for (const auto& [addr, name] : m.builtins) builtin = builtin || name == f;
        if (!devrt && !builtin && std::find(m.cubin.externs.begin(), m.cubin.externs.end(), f) == m.cubin.externs.end()) continue;   // (a device function of the module)
        const ExternKind k = extern_kind(f, devrt);
        // (a verify run runs a launch on the card and then in the simulator: a kernel that prints would print twice, so it is not sent there)
        if (extern_admitted(k, mode, sw.printf_off, sw.assert_off) && !(verify && k == ExternKind::Printf)) {
          if (k == ExternKind::Printf) v.printf = true;
          if (k == ExternKind::Assert) v.trap = true;
          continue;
        }
        ok = false;
        v.why_text = std::string("the kernel calls ") + (k == ExternKind::Other ? f : extern_kind_name(k)) +
                     (k == ExternKind::Printf ? (!turbo ? " (turbo mode only)" : verify ? " (not under VGPU_HOST_GPU_VERIFY: it would print twice)" : " (VGPU_HOST_GPU_TURBO_OFF=printf)")
                      : k == ExternKind::Assert ? (!turbo ? " (turbo mode only)" : " (VGPU_HOST_GPU_TURBO_OFF=assert)") : "");
        why = v.why_text.c_str();
        break;
      }
    }
    std::map<std::string, size_t>::const_iterator ci;
    if (mv && !mcard.is_ptx && mcard.refuse.empty()) {
      ci = mv->code_index.find(".text." + fn.name);
      if (ok && ci == mv->code_index.end()) { ok = false; why = "no code section"; }
      // The card's image is another build of the module than the simulator's: a launch marshals the simulator's arguments for it, so every parameter must
      // be where the simulator's cubin has it.
      if (ok && !mcard.same_as_sim) {
        const auto kit = mv->kernel_index.find(fn.name);
        std::vector<size_t> sizes;
        for (const auto& a : args) sizes.push_back(a.size());
        const bool same = kit != mv->kernel_index.end() && kit->second < mv->cubin.kernels.size() && parameter_sizes_agree(mv->cubin.kernels[kit->second], sizes);
        if (!same) {
          ok = false;
          image_refusal = true;
          v.why_text = "the kernel's parameters in the card's image (" + mcard.what + ") are not the simulator's";
          why = v.why_text.c_str();
        }
      }
    }
    if (turbo && ok && mcard.sim_arch != mcard.arch) {   // (round 37 part D, patch 0199: a build whose shape goes by its architecture)
      const auto shape = [&](const sass::Module* m) -> const sass::CubinKernel* {
        if (!m) return nullptr;
        const auto it = m->kernel_index.find(fn.name);
        return it != m->kernel_index.end() && it->second < m->cubin.kernels.size() ? &m->cubin.kernels[it->second] : nullptr;
      };
      const sass::CubinKernel *ka = shape(fn.sass.get()), *kb = mcard.is_ptx ? nullptr : shape(mv);
      r37at::Build a{mcard.sim_arch, 0, 0}, b{mcard.arch, 0, 0};
      a.max_threads = ka ? ka->max_threads : fn.max_ntid[0] * std::max(1u, fn.max_ntid[1]) * std::max(1u, fn.max_ntid[2]);
      if (ka && kb) a.shared = ka->shared_bytes, b.shared = kb->shared_bytes;   // (PTX: its bound only)
      const int64_t bound = kb ? kb->max_threads : mcard.is_ptx ? r37at::ptx_bound(mcard.own, fn.name) : -1;
      b.max_threads = bound < 0 ? a.max_threads : static_cast<uint32_t>(bound);
      if (r37at::built_apart(a, b)) {
        ok = false;
        image_refusal = true;
        ++r37at_shaped;
        v.why_text = "the card's build of the kernel (sm_" + std::to_string(b.arch) + ": launch bound " + std::to_string(b.max_threads) + ", " + std::to_string(b.shared) +
                     " bytes shared) is not shaped as the simulated card's (sm_" + std::to_string(a.arch) + ": " + std::to_string(a.max_threads) + ", " + std::to_string(a.shared) + ")";
        why = v.why_text.c_str();
      }
    }
    const bool runnable_here = ok;
    if (!ok) {
      v.kind = turbo && image_refusal ? Refused::Image : Refused::Safety;
      v.why = why;   // (before the reason was kept, a later launch of such a kernel was said, and counted, as "not in the exact set")
    }
    ClassMask classes = 0, classes_but_trap = 0;
    bool indirect = false;   // a jump through a register, a call or a return, or a branch to nowhere in the code (the flow's `indirect`)
    std::string first_never, first_gated;   // the text of the first instruction of no class, and of the first one a switch refuses
    if (ok && mcard.is_ptx) {
      classes |= pscan.classes;   // (the PTX's own classes: TURBO_OFF and VGPU_HOST_GPU_ATOMICS=0 apply to it as to SASS)
      if (pscan.never) {
        classes |= class_bit(InsnClass::Never);
        first_never = pscan.refuse;
      }
      if (const ClassMask gated = sw.off | (sw.atomics ? 0 : class_bit(InsnClass::AtomFloat) | class_bit(InsnClass::AtomSwap)); (pscan.classes & gated) && first_gated.empty())
        first_gated = "PTX (class " + std::string((pscan.classes & gated & class_bit(InsnClass::AtomSwap)) ? "atomic-swap" : (pscan.classes & gated & class_bit(InsnClass::AtomFloat)) ? "atomic-float" : "switched off") + ")";
      ok = false;   // (PTX has no exact set: the verdict below is turbo mode's)
    }
    if (ok) {
      const sass::Module& m = *mv;
      const sass::Code& code = m.code[ci->second];
      v.instrs = code.count;
      // The classes of the code (vgpu/host_gpu.hpp turbo_class) and its branches. Nothing is printed here and exact mode decides nothing by it.
      // The code is the kernel's section and, since Round sp66, the sections of the device functions it calls (call_to_entry): each is classed the
      // same way, once.
      std::vector<const sass::Code*> todo{&code};
      std::set<const sass::Code*> seen{&code};
      while (!todo.empty()) {
        const sass::Code& sec = *todo.back();
        todo.pop_back();
        const bool own = &sec == &code;
        const uint64_t code_lo = sec.count ? sec.instr(0).pc : 0, code_hi = sec.count ? sec.instr(sec.count - 1).pc : 0;
        for (size_t i = 0; i < sec.count; ++i) {
          const sass::Instr& ins = sec.instr(i);
          if (own && ins.op == sass::Op::BRA) {
            int64_t label = -1;
            for (const auto& o : ins.src)
              if (o.kind == sass::Kind::Label) {
                branches.emplace_back(ins.pc, static_cast<uint64_t>(o.imm));
                label = o.imm;
              }
            indirect = indirect || code_index(label, code.count) < 0;
          }
          indirect = indirect || (own && (ins.op == sass::Op::BRX || ins.op == sass::Op::CALL || ins.op == sass::Op::RET));
          const bool trap_ok = turbo && !sw.assert_off;   // (BPT.TRAP and the bounded call through a register: section 20)
          InsnClass c = turbo_class(ins.mnemonic, ins.mods, trap_ok);
          if (turbo) c = r28bigcard_note(c, ins, (mcard.same_as_sim && !mcard.is_ptx && !mcard.use_own) || r39sc_code(c, fn.sass.get(), sec, mcard.is_ptx), fn.name);   // (round 28 part M, patch 0069; round 39 part c, patch 0253)
          if (turbo) c = r39rpc_note(c, ins, fn, mcard, sec);   // (round 39 part f, patch 0256)
          if (trap_ok && bpt_is_trap(ins.mnemonic, ins.mods)) v.trap = true;
          if (call_needs_scan(ins.op == sass::Op::CALL, c)) {   // (an unlisted CALL, one with a modifier the decoder cannot name, is followed like any other)
            // A call that leaves the section runs code this scan has to see. Three kinds are followed: a relative call inside the section; the absolute
            // call to vprintf, which the driver links when it loads the module (admitted above); and an absolute call to the first instruction of
            // another code section of the module, a device function kept out of line (a -rdc build), whose code is then classed too. A call through a
            // register, or to anywhere else, runs code nobody classed: never.
            const bool label = !ins.src.empty() && ins.src[0].kind == sass::Kind::Label;
            const bool rel = mods_have(ins.mods, "REL");
            const int64_t target = label ? ins.src[0].imm : -1;
            const auto b = label ? m.builtins.find(static_cast<uint64_t>(target)) : m.builtins.end();
            const bool to_printf = v.printf && !rel && b != m.builtins.end() && b->second == "vprintf";
            if (!to_printf && !call_stays_inside(rel, label, target, code_lo, code_hi)) {
              const sass::Code* callee = label && !rel && target >= 0 ? m.code_at(static_cast<uint64_t>(target)) : nullptr;
              if (callee && call_to_entry(rel, label, target, callee->base, callee->count)) {
                if (seen.insert(callee).second) todo.push_back(callee);
              } else if (trap_ok && !label && !rel && register_call_to_admitted_extern(m, sec, i, sw, &v.trap)) {
                // (a call through a register whose target is a slot of bank 4 that names __assertfail, or vprintf with printf admitted: section 20)
              } else if (trap_ok && !label && !rel && r28callabs_note(m, sec, i, sw, &v.trap, mcard.same_as_sim && !mcard.is_ptx && !mcard.use_own, fn.name)) {
                // (round 28 part AC, patch 0085: such a call right after another bounded one, on the simulator's own image)
              } else {
                c = InsnClass::Never;
              }
            }
          }
          classes |= class_bit(c);
          if (!(c == InsnClass::Never && ins.mnemonic == "BPT")) classes_but_trap |= class_bit(c);
          if (c == InsnClass::Never && first_never.empty()) first_never = sass::to_text(ins);
          const ClassMask gated = sw.off | (sw.atomics ? 0 : class_bit(InsnClass::AtomFloat) | class_bit(InsnClass::AtomSwap));
          if ((class_bit(c) & gated) && first_gated.empty()) first_gated = sass::to_text(ins);
        }
      }
      // The exact set's scan; the idioms (VGPU_HOST_GPU_DIV, VGPU_HOST_GPU_SQRT) are checked once, at the first instruction outside the set that one of them
      // could explain.
      bool idiom_checked = false, idiom_ok = false;
      // (turbo mode admits a kernel its classes admit, in the exact set or not: the scan could only change what exact mode says)
      const bool exact_needed = !turbo || turbo_refusal(classes, sw) != TurboRefusal::None;
      for (size_t i = 0; i < code.count && ok && exact_needed; ++i) {
        const sass::Instr& ins = code.instr(i);
        if (!exact_opcode_allowed(ins.mnemonic, ins.mods)) {
          if ((div_idiom || sqrt_idiom) && (ins.op == sass::Op::MUFU || ins.op == sass::Op::CALL || ins.op == sass::Op::RET)) {
            if (!idiom_checked) {
              idiom_checked = true;
              std::vector<sass::Instr> all;
              all.reserve(code.count);
              for (size_t k = 0; k < code.count; ++k) all.push_back(code.instr(k));
              const idiom::KernelVerdict kv = idiom::idioms_only(all, div_idiom, sqrt_idiom);
              idiom_ok = kv.ok;
              if (say && kv.ok && kv.sqrt_sites)
                std::fprintf(stderr, "host_gpu: %s: in the exact set by the square root idiom (%u site%s)\n", fn.name.c_str(), kv.sqrt_sites,
                             kv.sqrt_sites == 1 ? "" : "s");
              if (!idiom_ok && say) {
                std::fprintf(stderr, "host_gpu: %s: not the %s idiom: %s\n", fn.name.c_str(),
                             div_idiom && sqrt_idiom ? "division or square root" : div_idiom ? "division" : "square root", kv.why);
                if (div_idiom)
                  for (const CodeInsn& c : idiom::division_summary(all, std::vector<char>(all.size(), 0)))
                    if (c.kind != CodeInsn::Kind::Other) std::fprintf(stderr, "host_gpu:   pc 0x%llx kind %d src0 %d src1 %d target %lld\n", static_cast<unsigned long long>(c.pc), static_cast<int>(c.kind), c.src0, c.src1, static_cast<long long>(c.target));
              }
            }
            if (idiom_ok) continue;
          }
          ok = false;
          why = "instruction outside the exact set";
          if (say) std::fprintf(stderr, "host_gpu: %s refused: %s\n", fn.name.c_str(), sass::to_text(ins).c_str());
        }
      }
    }
    if (!ok && runnable_here && say) {   // what the refusal is made of: every MUFU form of the kernel, and whether it holds a call (the division and sqrt slow paths)
      std::map<std::string, unsigned> sfu;
      unsigned calls = 0, fchk = 0;
      const sass::Code& code = mv->code[ci->second];
      for (size_t i = 0; i < code.count; ++i) {
        const sass::Instr& ins = code.instr(i);
        if (ins.mnemonic == "MUFU") {
          std::string k;
          for (const std::string& md : ins.mods) k += (k.empty() ? "" : ".") + md;
          ++sfu[k.empty() ? "?" : k];
        }
        calls += ins.mnemonic == "CALL";
        fchk += ins.mnemonic == "FCHK";
      }
      std::string line;
      for (const auto& [k, n] : sfu) line += " MUFU." + k + "x" + std::to_string(n);
      std::fprintf(stderr, "host_gpu: %s: SFU forms:%s; %u FCHK, %u CALL\n", fn.name.c_str(), line.empty() ? " none" : line.c_str(), fchk, calls);
      if (logging_code() && !sfu.empty())
        for (size_t i = 0; i < code.count; ++i) std::fprintf(stderr, "host_gpu:   %s: %s\n", fn.name.c_str(), sass::to_text(code.instr(i)).c_str());
    }
    if (runnable_here) {
      const bool exact_ok = ok;
      v.rr = exact_ok ? TurboRefusal::None : turbo_refusal(classes, sw);
      v.trap_only = turbo && v.rr == TurboRefusal::Never && !mcard.is_ptx && turbo_refusal(classes_but_trap, sw) == TurboRefusal::None;
      if (turbo) ok = v.rr == TurboRefusal::None;   // (a kernel of the exact set, the division idiom included, is admitted whatever is switched off)
      if (!ok) {
        v.kind = Refused::Code;
        static const char* const kTurboWhy[] = {"", "an instruction the card cannot run for the simulator (class never)", "a class switched off with VGPU_HOST_GPU_TURBO_OFF",
                                                  "an atomic, kept out with VGPU_HOST_GPU_ATOMICS=0"};
        why = turbo ? kTurboWhy[static_cast<unsigned>(v.rr)] : why;
        v.why = turbo ? why : "kernel code not in the exact set (cached)";
      }
      if (turbo) {
        // One line per kernel, for the benchmark to list what turbo mode still cannot send: said like the summary (not under VGPU_QUIET alone).
        static const char* const kRefusalName[] = {"", "never", "off", "atomics"};
        if (!ok && (!quiet() || logging()))
          std::fprintf(stderr, "host_gpu_refused: kernel=%s class=%s insn=%s\n", fn.name.c_str(), kRefusalName[static_cast<unsigned>(v.rr)],
                       (v.rr == TurboRefusal::Never ? first_never : first_gated).c_str());
        if (logging()) {
          std::string held;
          for (unsigned c = 0; c < kInsnClasses; ++c)
            if (classes & (ClassMask{1} << c)) held += std::string(held.empty() ? "" : " ") + insn_class_name(static_cast<InsnClass>(c));
          std::fprintf(stderr, "host_gpu: %s: card image %s%s; classes: %s; %s\n", fn.name.c_str(), mcard.what.c_str(), mcard.same_as_sim ? "" : " (not the simulator's image)",
                       held.c_str(), ok ? (exact_ok ? "admitted (exact set)" : "admitted") : v.trap_only ? "never by a trap only: admitted in a cooperative launch" : why);
        }
      }
    }
    if (turbo && mcard.load_failed && ok) {   // (the driver refused the module's image: what it admitted stays in the simulator, as the kernels already scanned do)
      ok = false;
      v.kind = Refused::Image;
      v.why_text = "the driver did not load the card's image";
      v.why = v.why_text.c_str();
      why = v.why_text.c_str();
    }
    v.ok = ok;
    v.runnable = runnable_here;
    v.back_edge = has_back_edge(branches);
    if (runnable_here && !mcard.is_ptx) {
      const sass::Code& code = mv->code[ci->second];
      std::vector<FlowInsn> flow(v.back_edge ? code.count : 0);   // (no back edge: a loop is only an indirect jump, which the class scan saw)
      for (size_t i = 0; i < flow.size(); ++i) {
        const sass::Instr& ins = code.instr(i);
        const bool always = ins.guard == sass::kPT;
        if (ins.op == sass::Op::BRA) {
          int64_t label = -1;
          bool other = false;   // an operand besides the label: a condition
          for (const auto& o : ins.src) {
            if (o.kind == sass::Kind::Label) label = o.imm;
            else other = true;
          }
          if (const int64_t to = code_index(label, code.count); to < 0) flow[i].indirect = true;
          else flow[i].target = to;
          flow[i].falls_through = !always || other;
        } else if (ins.op == sass::Op::BRX || ins.op == sass::Op::CALL || ins.op == sass::Op::RET) {
          flow[i].indirect = true;
        } else if (ins.op == sass::Op::EXIT) {
          flow[i].falls_through = !always;
        }
      }
      const bool cycles = has_reachable_back_edge(flow);   // (the compilers end a kernel with a branch to itself: a back edge no loop runs)
      v.loop = indirect || (cycles && code_has_loop(flow));
      // The counted loops a sample inside the blocks follows (vgpu/host_gpu.hpp find_probe_loops).
      std::vector<LoopCodeInsn> lc(cycles ? code.count : 0);
      const unsigned urz = code.sm >= 100 ? 255u : 63u;
      const auto reg_of = [urz](const sass::Operand& o) { return o.kind == sass::Kind::Reg ? (o.reg == sass::kRZ ? -1 : static_cast<int>(o.reg))
                                                            : o.kind == sass::Kind::UReg ? (o.reg >= urz ? -1 : 256 + static_cast<int>(o.reg)) : -1; };
      const auto pred_of = [](const sass::Operand& o) { return o.kind == sass::Kind::Pred ? (o.reg >= 7 ? -1 : static_cast<int>(o.reg))
                                                          : o.kind == sass::Kind::UPred ? (o.reg >= 7 ? -1 : 8 + static_cast<int>(o.reg)) : -1; };
      const auto probe_of = [](const sass::Operand& o) {
        exec::ProbeOperand q;
        if (o.neg || o.abs || o.bnot) return q;
        if (o.kind == sass::Kind::Reg) {
          q.kind = exec::ProbeOperand::Reg;
          q.reg = o.reg;
        } else if (o.kind == sass::Kind::UReg) {
          q.kind = exec::ProbeOperand::UReg;
          q.reg = o.reg;
        } else if (o.kind == sass::Kind::Imm) {
          q.kind = exec::ProbeOperand::Imm;
          q.imm = o.imm;
        } else if (o.kind == sass::Kind::CBank) {
          q.kind = exec::ProbeOperand::CBank;
          q.reg = o.reg;
          q.imm = o.imm;
        }
        return q;
      };
      for (size_t i = 0; i < lc.size(); ++i) {
        const sass::Instr& ins = code.instr(i);
        LoopCodeInsn& c = lc[i];
        c.flow = flow[i];
        // (a branch on !P is decided by P as much: the distance to the bound is the same whichever way the branch reads it)
        if (ins.op == sass::Op::BRA && ins.guard < sass::kPT) c.branch_pred = (ins.guard_uniform ? 8 : 0) + ins.guard;
        for (const sass::Operand& o : ins.dst) {
          if (const int r = reg_of(o); r >= 0)
            for (unsigned k = 0; k < std::max<unsigned>(o.width, 1); ++k) c.writes.push_back(r + static_cast<int>(k));
          if (const int q = pred_of(o); q >= 0) c.pred_writes.push_back(q);
        }
        const bool add = ins.op == sass::Op::IADD3 || ins.op == sass::Op::VIADD || ins.op == sass::Op::IADD || ins.op == sass::Op::UIADD3;
        if (add && ins.guard == sass::kPT && !ins.dst.empty() && reg_of(ins.dst[0]) >= 0 && ins.dst[0].width <= 1) {
          int src = -1;
          unsigned regs = 0;
          int64_t imm = 0;
          bool plain = true;
          for (const sass::Operand& o : ins.src) {
            if (o.kind == sass::Kind::Pred || o.kind == sass::Kind::UPred) continue;   // (carry-in PT)
            if ((o.kind == sass::Kind::Reg || o.kind == sass::Kind::UReg) && reg_of(o) < 0) continue;   // RZ, URZ
            if (o.kind == sass::Kind::Imm) {
              imm += o.neg ? -o.imm : o.imm;
              continue;
            }
            if (reg_of(o) >= 0 && !o.neg && !o.bnot && !o.abs) {
              src = reg_of(o);
              ++regs;
              continue;
            }
            plain = false;
          }
          if (plain && regs == 1 && imm != 0 && ins.mods.empty()) {
            c.kind = LoopCodeInsn::Kind::AddImm;
            c.add_dst = reg_of(ins.dst[0]);
            c.add_src = src;
            c.add_imm = static_cast<int32_t>(static_cast<uint32_t>(imm));   // (the 32-bit constant the add adds, signed)
          }
        }
        if ((ins.op == sass::Op::ISETP || ins.op == sass::Op::UISETP) && ins.guard == sass::kPT && !mods_have(ins.mods, "EX")) {
          std::vector<const sass::Operand*> vals;
          for (const sass::Operand& o : ins.src)
            if (o.kind != sass::Kind::Pred && o.kind != sass::Kind::UPred) vals.push_back(&o);
          // (the predicate it combines with must be PT: a compare ANDed with another condition is not a counter alone)
          bool combine_pt = true;
          for (const sass::Operand& o : ins.src)
            if ((o.kind == sass::Kind::Pred || o.kind == sass::Kind::UPred) && (o.reg != sass::kPT || o.neg)) combine_pt = false;
          if (vals.size() == 2 && combine_pt) {
            c.kind = LoopCodeInsn::Kind::Compare;
            c.cmp_a = probe_of(*vals[0]);
            c.cmp_b = probe_of(*vals[1]);
            c.cmp_unsigned = mods_have(ins.mods, "U32");
            int k = 0;
            for (const sass::Operand& o : ins.dst)
              if (const int q = pred_of(o); q >= 0) (k++ == 0 ? c.cmp_pred : c.cmp_pred2) = q;
          }
        }
      }
      const std::vector<FoundLoop> found = find_probe_loops(lc);
      for (const FoundLoop& f : found) {
        if (v.probe.count >= exec::kProbeLoops) break;
        exec::ProbeLoop l = f.loop;
        l.lo = code.base + 16 * f.lo;
        l.hi = code.base + 16 * f.hi;
        v.probe.loops[v.probe.count++] = l;
      }
      v.probe.enter_s = kInBlockEnterSeconds;
      v.probe.measure_s = kInBlockMeasureSeconds;
      if (logging_code()) {   // what the probe would follow, and the code it reads it from
        for (unsigned k = 0; k < v.probe.count; ++k) {
          const exec::ProbeLoop& l = v.probe.loops[k];
          std::fprintf(stderr, "host_gpu: %s: followed loop [0x%llx, 0x%llx]: iv %c%u%+lld step %lld bound kind %u reg %u imm 0x%llx%s\n", fn.name.c_str(),
                       static_cast<unsigned long long>(l.lo - code.base), static_cast<unsigned long long>(l.hi - code.base), l.iv.kind == exec::ProbeOperand::UReg ? 'U' : 'R', l.iv.reg,
                       static_cast<long long>(l.iv_offset), static_cast<long long>(l.step), l.bound.kind, l.bound.reg, static_cast<unsigned long long>(l.bound.imm), l.is_unsigned ? " unsigned" : "");
        }
        if (v.loop)
          for (size_t i = 0; i < code.count; ++i) std::fprintf(stderr, "host_gpu:   %s: %04llx %s\n", fn.name.c_str(), static_cast<unsigned long long>(16 * i), sass::to_text(code.instr(i)).c_str());
      }
    }
    const bool why_is_text = !v.why_text.empty() && why == v.why_text.c_str();
    const bool v_why_is_text = !v.why_text.empty() && v.why == v.why_text.c_str();
    if (mcard.is_ptx && mcard.pc.ok)   // round 17: a PTX kernel's instruction estimate, for the size policy (a SASS image gave it above)
      if (const auto pc = mcard.pc.costs.find(fn.name); pc != mcard.pc.costs.end()) {
        v.instrs = pc->second.instrs;
        v.loop = pc->second.loop;
      }
    Verdict& stored = eligible[key] = v;
    if (v_why_is_text) stored.why = stored.why_text.c_str();   // (the reason's text lives in the table's copy: a pointer into `v` would dangle)
    decision_of(stored);   // (the table's copy: Decision::probe points into it)
    d.why = why_is_text ? stored.why_text.c_str() : why;   // the first launch says the reason in full
    return r34mp_gate(d, fn, r34_blocker);   // (patch 0131)
  }

  // What the driver says of a function on the card (cached): registers, static shared memory, the most threads the kernel can run.
  FuncAttrs attrs_of(CUfunction f) {
    if (const auto it = func_attrs.find(f); it != func_attrs.end()) return it->second;
    FuncAttrs a;
    int mt = 0, sh = 0, rg = 0;
    if (api.cuFuncGetAttribute && api.cuFuncGetAttribute(&mt, kFuncAttrMaxThreads, f) == 0 && api.cuFuncGetAttribute(&sh, kFuncAttrSharedSize, f) == 0 &&
        api.cuFuncGetAttribute(&rg, kFuncAttrNumRegs, f) == 0 && mt >= 0 && sh >= 0 && rg >= 0) {
      a.known = true;
      a.max_threads = static_cast<uint32_t>(mt);
      a.static_shared = static_cast<uint32_t>(sh);
      a.regs = static_cast<uint32_t>(rg);
    }
    func_attrs[f] = a;
    return a;
  }

  CUfunction function_for(const ptx::EntryFn& fn) {
    const sass::Module* m = fn.sass.get();
    const void* const key = module_key(fn);
    if (r28cold_on)   // (round 28 part S: a kernel of a PTX module compiled in the background has a card module of its own)
      if (CUfunction cold = nullptr; r28cold_function(fn, key, &cold)) return cold;
    if (CUfunction hit = home_fast ? home_function(fn, key) : nullptr) return hit;   // (patch 0064)
    CUmodule mod;
    if (const auto it = modules.find(key); it != modules.end()) mod = it->second;
    else {
      ModuleCard& mc = module_card(fn);
      if (mc.load_failed) return nullptr;   // (turbo mode: said once; the driver is not asked again for a module it has refused)
      const void* bytes = mc.patched ? static_cast<const void*>(mc.image.bytes.data()) : mc.use_own ? static_cast<const void*>(mc.own.c_str()) : static_cast<const void*>(m->image.data());
      // Round 17: the program's PTX with its variables read at the simulator's addresses and its stores recorded (vgpu/host_gpu_ptxcard.hpp).
      PtxCardText card_text;
      bool rewritten = false, record = false, plain = false;
      if (mode == Mode::Turbo && mc.is_ptx && mc.use_own && ptxcard_on && mc.pc.ok) {
        record = r39tm_record(mc.own);   // (round 38 part S, patch 0229)
        plain = r38sb_plain;
        card_text = r38sb_rewrite(mc.own, record, plain);   // (round 28 part R; round 38 part S, patch 0237)
        rewritten = card_text.ok;
        if (rewritten) {
          bytes = card_text.text.c_str();
          if (const char* dir = std::getenv("VGPU_HOST_GPU_PTX_DUMP"); dir && *dir) dump_ptx(dir, card_text.text, "card");
        }
      }
      r36nl::Span r36_l("driver_load", &fn.name);   // (round 36 part R6, patch 0181)
      const auto load_t0 = std::chrono::steady_clock::now();
      const bool z_cut = r36_merc_cut(fn, mc), z_no = z_cut && !r36cg_admits(bytes, mc.patched ? mc.image.bytes.size() : mc.use_own ? mc.own.size() : m->image.size());   // (patch 0191)
      CUresult load_r = z_no ? CUresult{200} : mc.is_ptx && ptxcard_on && mc.pc.ok && !mc.pc.globals.empty() && !rewritten ? CUresult{999}
                        : z_cut ? r36cg.again([&] { return r36_merc_load(&mod, bytes); })   // (round 36, patch 0163)
                                               : r27_load(&mod, bytes, mc.is_ptx && mc.use_own);   // (round 27)
      r36_l.end();
      const double mod_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
      ks.mod_load_s += mod_s;
      r38sb_loaded(mod_s, plain, true);   // (round 38 part S, patch 0237)
      if (!load_r && !mc.is_ptx && !rewritten)   // (round 34 part F, patch 0132)
        r34sr_note(bytes, mc.patched ? mc.image.bytes.size() : mc.use_own ? mc.own.size() : m ? m->image.size() : 0,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
      if (!load_r && rewritten && card_text.table) {   // the table the text reads its addresses from
        size_t tab_bytes = 0;
        if (api.cuModuleGetGlobal(&mc.tab, &tab_bytes, mod, kPtxCardTable) || tab_bytes != 8 * (1 + mc.pc.globals.size())) {
          mc.tab = 0;
          load_r = CUresult{998};
        }
      }
      if (!load_r && rewritten) {
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        mc.recorded = record && wmap != 0;
        mc.tab_vals.assign(mc.tab ? 1 + mc.pc.globals.size() : 0, ~0ull);
        ++pcs.modules;
        pcs.relocated += card_text.relocated;
        pcs.sites += card_text.recorded;
        pcs.load_s += load_s;
        if (logging())
          std::fprintf(stderr, "host_gpu: the card's %s loaded in %.3f s: %zu variables at the simulator's addresses (%zu uses), %zu stores recorded, %zu kernels\n", mc.what.c_str(), load_s,
                       mc.pc.globals.size(), card_text.relocated, card_text.recorded, mc.pc.costs.size());
      }
      if (load_r && r36_whole_after_cut(fn, mc)) return mc.guarded = z_no, function_for(fn);   // (round 36, patch 0155: once, mc.from_cut)
      if (!load_r && mc.from_cut) {
        ++r30ff::stats().cut_fallback;
        if (!mc.guarded) r30ff::cuts_refused().store(true, std::memory_order_relaxed);   // (patch 0191: r36cg_admits said no to this cut only, or stopped them itself)
      }
      if (const CUresult r = load_r) {
        if (logging() || (mode == Mode::Turbo && !quiet()))
          std::fprintf(stderr, "host_gpu: cuModuleLoadData failed (%d)%s%s\n", r, mc.patched ? " (the image with the simulator's addresses)" : "",
                       mc.what.empty() ? "" : (" for the card's " + mc.what).c_str());
        if (mode == Mode::Turbo) {   // the module's kernels stay in the simulator from now on, counted as image refusals
          mc.load_failed = true;
          for (auto& [ekey, verdict] : eligible)
            if (ekey.first == key && verdict.ok) {   // (the kernels of the module the scan admitted; a later verdict says it at its end, kernel_eligible)
              verdict.ok = false;
              verdict.kind = Refused::Image;
              verdict.why_text = "the driver did not load the card's image";
              verdict.why = verdict.why_text.c_str();
            }
        }
        return nullptr;
      }
      // Where the card put each constant bank that holds variables: from any variable of it the driver names, less the variable's offset in the
      // bank (the bank is the section, laid out as in the cubin). Every variable it names must agree; a bank none of whose variables it names
      // cannot be filled, and the module stays in the simulator.
      for (const auto& [sec, va] : mc.banks) {
        const sass::Module& vm = *mc.view;   // (the module whose cubin the card loaded)
        const sass::CubinSection* cs = vm.cubin.section(sec);
        CUdeviceptr base = 0;
        bool found = false, agree = cs != nullptr;
        for (const sass::CubinSymbol& sym : vm.cubin.symbols) {
          if (sym.function || sym.section != sec || sym.name.empty() || sym.name[0] == '.' || !agree) continue;
          CUdeviceptr p = 0;
          size_t bytes = 0;
          if (api.cuModuleGetGlobal(&p, &bytes, mod, sym.name.c_str())) continue;
          if (found && p - sym.value != base) agree = false;
          base = p - sym.value;
          found = true;
        }
        if (!found || !agree) {
          if (!quiet() || logging())
            std::fprintf(stderr, "host_gpu: the card's module does not say where its %s is: its kernels stay in the simulator\n", sec.c_str());
          mc.refuse = "module variables: the card's constant bank " + sec + " could not be found";
          for (auto& [ekey, verdict] : eligible)
            if (ekey.first == key) {
              verdict.ok = false;
              verdict.kind = Refused::Safety;
              verdict.why_text = mc.refuse;
              verdict.why = verdict.why_text.c_str();
            }
          return nullptr;
        }
        mc.copies.push_back({va, cs->size, base});
      }
      if (mc.retargeted && !mc.counted_retarget) {
        mc.counted_retarget = true;
        ++stats.retargeted;
        if (logging()) std::fprintf(stderr, "host_gpu: the driver compiled the card's %s\n", mc.what.c_str());
      }
      modules[key] = mod;
    }
    CUfunction f = nullptr;
    if (api.cuModuleGetFunction(&f, mod, fn.name.c_str())) return nullptr;
    if (home_fast) home_fns[&fn] = {key, fn.name, f};   // (patch 0064)
    return f;
  }
};

Runtime::Runtime() : impl_(new Impl) {}
Runtime::~Runtime() {
  if (impl_) impl_->r37lane_gone();   // (patch 0204)
  delete impl_;
}

namespace {
void print_summary(Runtime::Impl* im) {
  if (!im || im->start_failed) return;   // (a driver that could not be used already said "mode off")
  // VGPU_QUIET silences the prose, not a report that was asked for: VGPU_HOST_GPU_VERIFY and VGPU_HOST_GPU_LOG each exist to be read at the end of the run.
  if (quiet() && !im->verify && !logging()) return;
  im->r37lane_fold_at_exit();   // (patch 0204)
  im->r28memtrack_account();   // (round 28 part P: what the lazy chunks read back is in the bytes that came back)
  const Stats& s = im->stats;
  const bool turbo = im->mode == Mode::Turbo;
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  if (turbo)
    std::fprintf(stderr,
                 "host_gpu: %llu launches ran on the card, %llu in the simulator (%llu kernels not admitted by turbo mode, %llu too small, %llu unsupported launch shapes, %llu failed on the card)\n",
                 ull(s.offloaded), ull(s.simulated), ull(s.refused_kernel), ull(im->speed_keeps().total()), ull(s.refused_launch), ull(s.failed));   // (round 26: every speed rule's keeps)
  else
    std::fprintf(stderr,
                 "host_gpu: %llu launches ran on the card, %llu in the simulator (%llu kernels not in the exact set, %llu too small, %llu unsupported launch shapes, %llu failed on the card)\n",
                 ull(s.offloaded), ull(s.simulated), ull(s.refused_kernel), ull(s.refused_size), ull(s.refused_launch), ull(s.failed));
  std::fprintf(stderr, "host_gpu: %.1f MiB went to the card, %.1f MiB came back\n", s.pushed_bytes / 1048576.0, s.pulled_bytes / 1048576.0);
  if (im->verify)   // (the second line is for scripts: the card CI parses it, not the prose above)
    std::fprintf(stderr, "host_gpu_verify: in_set_identical=%llu in_set_different=%llu other_identical=%llu other_different=%llu\n", ull(s.same_exact_set),
                 ull(s.differ_exact_set), ull(s.same_other), ull(s.differ_other));
  if (im->verify && !turbo)
    std::fprintf(stderr, "host_gpu: verify: kernels in the exact set: %llu identical, %llu different; other kernels: %llu identical, %llu different\n",
                 ull(s.same_exact_set), ull(s.differ_exact_set), ull(s.same_other), ull(s.differ_other));
  // The two lines for scripts (tools/bench/hostgpu/run.py): always in turbo mode; in exact mode only with VGPU_HOST_GPU_LOG, so that exact mode's
  // summary is what it was. launches_card counts every launch that ran on the card, the ones a verify run repeats in the simulator included.
  if (turbo || logging()) {
    uint64_t kernels_outside = 0;
    for (const auto& [k, kt] : im->tol_by_kernel) kernels_outside += kt.rep.outside > 0;
    std::fprintf(stderr,
                 "host_gpu_turbo: mode=%s launches_card=%llu launches_sim=%llu card_s=%.6f sim_s=%.6f words_compared=%llu words_different=%llu words_outside=%llu words_subnormal=%llu kernels_outside=%llu max_abs=%.9g max_rel=%.9g bits_different=%llu\n",
                 turbo ? "turbo" : "exact", ull(s.card_runs), ull(s.simulated), s.card_seconds, s.sim_seconds, ull(s.tol.words), ull(s.tol.different), ull(s.tol.outside),
                 ull(s.tol.subnormal), ull(kernels_outside), s.tol.max_abs, s.tol.max_rel, ull(s.tol.bits));
    if (turbo)   // (a line of its own: the two above keep their fields for the scripts that read them)
      std::fprintf(stderr, "host_gpu_fit: policy=%s card_sm=%d card_sms=%u refused_image=%llu refused_fit=%llu retargeted=%llu retarget_refused=%llu\n", im->fit ? "fit" : "rules", im->host_known ? im->host_sm : 0,
                   im->host_known ? im->host_mp : 0u, ull(s.refused_image), ull(s.refused_fit), ull(s.retargeted), ull(s.retarget_refused));
    std::fprintf(stderr, "host_gpu_refusals: refused_never=%llu refused_atomics=%llu refused_off=%llu refused_exact=%llu refused_safety=%llu too_small=%llu failed=%llu\n",
                 ull(s.refused_never), ull(s.refused_atomics), ull(s.refused_off), ull(s.refused_exact), ull(s.refused_launch), ull(s.refused_size), ull(s.failed));
    if (im->r30sn_list.on())   // (round 30 part I, patch 0108)
      std::fprintf(stderr, "host_gpu_simnames: invert=%d names=%zu kept=%llu\n", im->r30sn_list.invert ? 1 : 0, im->r30sn_list.subs.size(), ull(im->r30sn_kept));
    std::fprintf(stderr, "host_gpu_sampled: sampled=%llu sent=%llu timeouts=%llu cost_s=%.6f after_driver=%llu copies_running_at_exit=%zu copies_left=%zu\n", ull(s.sampled),
                 ull(s.sample_sent), ull(s.sample_timeouts), s.sample_seconds, ull(s.sample_after_driver), im->copies_running_at_exit, sample_copies_reap(false));
    std::fprintf(stderr, "host_gpu_streak: sent=%llu card_only_mib=%.1f rule=%d\n", ull(s.streak_sent), s.streak_card_only_bytes / 1048576.0, im->streak_rule ? 1 : 0);
    if (turbo)
      std::fprintf(stderr, "host_gpu_side: changes=%llu moved_mib=%.1f rule=%d paying=%d\n", ull(im->side.changes), im->side.moved / 1048576.0, im->side.enabled ? 1 : 0, im->side.paying() ? 1 : 0);
    if (turbo)
      std::fprintf(stderr, "host_gpu_policy: min_threads=%llu min_work=%llu cost=%d kept=%llu kept_cost=%llu kept_early=%llu\n", ull(im->policy.min_threads), ull(im->policy.min_work), im->policy.cost ? 1 : 0, ull(im->policy_kept), ull(im->policy_cost_kept), ull(im->policy_early));
    if (turbo) im->r36cr_summary();   // (round 36 part P6, patch 0179: only with the switch on)
    if (turbo) im->r35st_print();   // (round 35 part B, patch 0146)
    if (turbo)
      std::fprintf(stderr,
                   "host_gpu_resident: keep=%d watch=%d vmm=%d layout_syncs=%llu layout_reuses=%llu marked=%llu settles=%llu still=%llu lapsed=%llu saved_push_mib=%.1f watch_arms=%llu watch_scans=%llu watch_regs=%zu\n",
                   im->keep_on ? 1 : 0, im->keep_on && im->watch.available() ? 1 : 0, im->vmm ? 1 : 0, ull(im->layout.syncs), ull(im->layout.reuses), ull(im->ks.marked), ull(im->ks.settled),
                   ull(im->ks.still), ull(im->ks.lapsed), im->ks.kept_pushes_saved_bytes / 1048576.0, ull(im->watch.arms()), ull(im->watch.scans()), im->watch.registrations());
    if (turbo)
      std::fprintf(stderr,
                   "host_gpu_gemm: on=%d card=%llu small=%llu cost=%llu refused=%llu failed=%llu pushed_mib=%.1f first_mib=%.1f pulled_mib=%.1f card_s=%.6f kernel_s=%.6f decide_s=%.6f\n",
                   im->gemm_on ? 1 : 0, ull(im->ks.gemm_card), ull(im->ks.gemm_small), ull(im->ks.gemm_cost), ull(im->ks.gemm_refused), ull(im->ks.gemm_failed), im->ks.gemm_pushed / 1048576.0,
                   im->ks.gemm_first / 1048576.0, im->ks.gemm_pulled / 1048576.0, im->ks.gemm_s, im->ks.gemm_kernel_s, im->ks.gemm_decide_s);
    if (turbo)
      std::fprintf(stderr, "host_gpu_pipe: on=%d ready=%d mib=%.1f blocks=%llu s=%.6f read_s=%.6f wait_s=%.6f\n", im->pipe.on ? 1 : 0, im->pipe.ok ? 1 : 0, im->pipe.bytes / 1048576.0, ull(im->pipe.blocks), im->pipe.s,
                   im->pipe.read_s, im->pipe.wait_s);
    if (turbo && (im->r34co_pull_on || im->r34co_fill_on || logging()))   // (round 34 part U, patch 0141)
      std::fprintf(stderr, "host_gpu_copyov: pullpipe=%d pushfill=%d pulls=%llu pull_mib=%.1f pull_s=%.6f piped_mib=%.1f piped_blocks=%llu pull_wait_s=%.6f fill_ranges=%llu fill_mib=%.1f fill_steps=%llu fill_s=%.6f view_refused=%llu\n",
                   im->r34co_pull_on ? 1 : 0, im->r34co_fill_on ? 1 : 0, ull(im->r34co_st.pulls), im->r34co_st.pull_bytes / 1048576.0, im->r34co_st.pull_s, im->r34co_st.piped_bytes / 1048576.0,
                   ull(im->r34co_st.piped_blocks), im->r34co_st.pull_wait_s, ull(im->r34co_st.fill_ranges), im->r34co_st.fill_bytes / 1048576.0, ull(im->r34co_st.fill_steps), im->r34co_st.fill_s,
                   ull(im->r34co_st.view_refused));
    if (turbo)
      std::fprintf(stderr, "host_gpu_rent: on=%d kept=%llu bought_early=%llu bought_paid=%llu modules=%zu ns_per_byte=%.3f made_mib=%.1f made_s=%.6f push_on=%d push_kept=%llu push_bought=%d push_spent_s=%.6f push_held_mib=%.1f push_kept_early=%llu fast_keeps=%llu\n",
                   im->image_rent_on ? 1 : 0, ull(im->image_rent.kept), ull(im->image_rent.bought_early), ull(im->image_rent.bought_paid), im->image_rent.mods.size(),
                   im->image_rent.s_per_byte * 1e9, im->image_rent.made_bytes / 1048576.0, im->image_rent.made_s, im->push_rent_on ? 1 : 0, ull(im->push_rent.kept),
                   im->push_rent.bought ? 1 : 0, im->push_rent.spent, im->push_rent.held_bytes / 1048576.0, ull(im->push_rent.kept_early), ull(im->fast_hits));
    if (turbo) im->r25_summary();   // (round 25)
    if (turbo && im->r28load_on) im->r28load_summary();   // (round 28 part R)
    if (turbo) im->r26_all_summary();   // (round 26 part C)
    if (turbo) im->r32allback_summary();   // (round 32 part C)
    if (turbo) im->r33allback1_summary();   // (round 33 part E)
    if (turbo) im->jit_summary();   // (round 27 part H)
    if (turbo) im->r28bigcard_summary();   // (round 28 part M)
    if (turbo) im->r39rpc_summary();   // (round 39 part f, patch 0256)
    if (turbo) im->r39sc_summary();   // (round 39 part c, patch 0253)
    if (turbo) im->r38sb_summary();   // (round 38 part H, patch 0225)
    if (turbo && im->r37at_named + im->r37at_shaped)   // (round 37 part D, patch 0199)
      std::fprintf(stderr, "host_gpu_archtile: refused_kernels=%llu named=%llu shaped=%llu\n", static_cast<unsigned long long>(im->r37at_named + im->r37at_shaped),
                   static_cast<unsigned long long>(im->r37at_named), static_cast<unsigned long long>(im->r37at_shaped));
    if (turbo) im->r28callabs_summary();   // (round 28 part AC)
    if (turbo) im->r27_summary();   // (round 27 part J)
    if (turbo) im->r28memtrack_summary();   // (round 28 part P)
    if (turbo && im->r28cold_on) im->r28cold_summary();   // (round 28 part S)
    if (turbo) im->r39ta_summary();   // (round 39 part a)
    if (turbo) im->r28passthru_summary();   // (round 28 part U)
    if (turbo) im->r36td_summary();   // (round 36 part M5)
    if (turbo) im->r36ub_summary();   // (round 36 part B7)
    if (turbo) im->r38sp_summary();   // (round 38 part B)
    if (turbo) im->r39fl_summary();   // (round 39 part b)
    if (turbo) im->libs_summary();   // (round 26 part D)
    if (turbo) im->r28libs2_summary();   // (round 28 part Q)
    if (turbo) im->r28settle_summary();   // (round 28 part W)
    if (turbo) im->r28torchk_summary();   // (round 28 part X)
    if (turbo) im->r30libq_summary();   // (round 30 part F)
    if (turbo) im->r28pf_summary();   // (round 28 part AA)
    if (turbo) im->r29thin_summary();   // (round 29 part C)
    if (turbo) im->r36lp_summary();
    if (turbo && r37dp::on()) {   // (round 37 part J, patch 0204)
      char b[160];
      r37dp::line(r37dp::g_counts, b, sizeof b);
      std::fprintf(stderr, "%s\n", b);
    }
    if (turbo) im->r37lane_summary();
    if (turbo) im->r30load_summary();   // (round 30 part E)
    if (turbo) im->r28pf2_summary();   // (round 28 part AE)
    if (turbo) im->r38pf_summary();   // (round 38 part C, patch 0219)
    if (turbo) im->r36nl_summary(), r36nl::ahead_summary();   // (round 36 part R6, patch 0181)
    if (turbo) im->r38sb_stores_summary();   // (round 38 part S, patch 0229)
    if (turbo) im->r28ergocard_summary();   // (round 28 part AD)
    if (turbo) im->r29v_summary();   // (round 29 part B)
    if (turbo) im->r29p4_summary();   // (round 29 part B)
    if (turbo) im->r29ergo2_summary();   // (round 29 part D)
    if (turbo && r36lt_gate().on)   // (round 36 part H4, patch 0171)
      std::fprintf(stderr, "host_gpu_latethreads: on=1 driver_wanted=%d modules_held=%llu\n", r36lt_gate().begun.load() ? 1 : 0, static_cast<unsigned long long>(r36lt_gate().held.load()));
    if (turbo) r30ff::summary();   // (round 30 part H, patch 0107)
    if (turbo) r36cv::summary(im->want_sm);   // (round 36 part S6, patch 0182)
    if (turbo && im->r36cg_open) im->r36cg.print(im->r36cg_name);   // (round 36 part Z7, patch 0191)
    if (turbo) r33pa::summary();   // (round 33 part B, patch 0122)
    if (turbo) r35hw::summary();   // (round 35 part E, patch 0149)
    if (turbo) r36et::summary();   // (round 36 part U, patch 0157)
    if (turbo) im->spread_summary();   // (round 26, part big)
    if (turbo) im->r38br_summary();   // (round 38 part A, patch 0217)
    if (turbo)   // (round 23: the card's one-time costs on the launching thread)
      std::fprintf(stderr, "host_gpu_start: started=%d wait_s=%.6f thread_s=%.6f gemm_load_s=%.6f mod_load_s=%.6f verdicts=%llu verdict_s=%.6f img_modules=%llu img_list_s=%.6f img_read_s=%.6f img_mib=%.1f\n",
                   im->start_ready ? 1 : 0, im->ks.start_wait_s, im->ks.start_thread_s, im->ks.gemm_load_s, im->ks.mod_load_s, ull(im->ks.verdicts), im->ks.verdict_s,
                   ull(im->ks.img_modules), im->ks.img_list_s, im->ks.img_read_s, im->ks.img_bytes / 1048576.0);
    if (turbo) {   // (round 18, patch 0036: the measured rule and the order switches)
      std::string cells;
      for (int p = 0; p < kRatePaths; ++p)
        for (int r = 0; r < kRateRows; ++r)
          for (int b = 0; b < kRateBuckets; ++b) {
            const RateCell& c = im->rates.cells[p][r][b];
            if (!c.host.n && !c.card.n) continue;
            char one[128];
            std::snprintf(one, sizeof one, " %s/r%d/2^%d:h%u=%.3g,c%u=%.3g", rate_path_name(static_cast<RatePath>(p)), r, b, c.host.n, c.host.n ? c.host.estimate() * std::ldexp(1.0, b) : 0.0,
                          c.card.n, c.card.n ? c.card.estimate() * std::ldexp(1.0, b) : 0.0);
            if (cells.size() < 1500) cells += one;
          }
      std::fprintf(stderr, "host_gpu_rates: gemm=%d ops=%d picks_host=%llu picks_card=%llu probes_host=%llu probes_card=%llu move_gbps=%.2f fp4_order=%s ptxk_order=%s kept_fp4=%llu kept_ptxk=%llu cells:%s\n",
                   im->gemm_rates ? 1 : 0, im->ops_rates ? 1 : 0, ull(im->rates.picks[0]), ull(im->rates.picks[1]), ull(im->rates.probes[0]), ull(im->rates.probes[1]), im->rates.move_per_s / 1e9,
                   im->fp4_order_host ? "host" : "card", im->ptxk_order_host ? "host" : "card", ull(im->order_kept_fp4), ull(im->order_kept_ptxk), cells.c_str());
    }
    if (turbo)
      std::fprintf(stderr,
                   "host_gpu_ptxcard: on=%d record=%d streak=%d modules=%llu unreadable=%llu relocated=%llu store_sites=%llu launches=%llu streak_sent=%llu written_mib=%.2f map_kib=%.1f map_s=%.6f "
                   "load_s=%.3f table_writes=%llu no_symbol=%llu check_chunks=%llu check_missed=%llu\n",
                   im->ptxcard_on ? 1 : 0, im->ptx_record && !im->wmap_failed ? 1 : 0, im->ptx_streak ? 1 : 0, ull(im->pcs.modules), ull(im->pcs.unreadable), ull(im->pcs.relocated), ull(im->pcs.sites),
                   ull(im->pcs.launches), ull(im->pcs.streak), im->pcs.written_chunks * (kChunkSize / 1048576.0), im->pcs.map_bytes / 1024.0, im->pcs.map_s, im->pcs.load_s, ull(im->pcs.table_writes),
                   ull(im->pcs.no_symbol), ull(im->pcs.check_chunks), ull(im->pcs.check_missed));
    if (turbo && im->r32wm_stats)   // (round 32 part D, patch 0120)
      std::fprintf(stderr, "host_gpu_wmapscan: on=%d reads=%llu read_s=%.6f set_spans=%llu marks=%llu\n", im->r32wm_on ? 1 : 0, ull(im->r32wms.reads), im->r32wms.s,
                   ull(im->r32wms.set_spans), ull(im->r32wms.marks));
    if (turbo) im->ops_summary();   // (round 17)
    if (turbo) im->r26_summary();   // (round 26)
    if (turbo) im->r28fusion_summary();   // (round 28 part T, patch 0076)
    if (turbo) im->home_summary();  // (patch 0064)
    if (turbo) im->r28launchq_summary();  // (round 28 part O)
    if (turbo) im->r30launch_summary();  // (round 30 part A)
    if (logging())
      std::fprintf(stderr, "host_gpu_overhead: kept_launches=%llu decide_s=%.6f scan_s=%.6f after_s=%.6f kernels=%zu\n", ull(im->log_kept), im->log_decide_s, im->log_scan_s, im->log_note_s,
                   im->eligible.size());
    if (logging())
      for (const auto& [kr, k] : im->kept)
        std::fprintf(stderr, "host_gpu_kept: kernel=%s launches=%llu sim_s=%.6f reason=%s\n", kr.first.c_str(), ull(k.launches), k.sim_s, kr.second.c_str());
    if (turbo && im->verify)
      for (const auto& [k, kt] : im->tol_by_kernel)
        if (kt.rep.outside)
          std::fprintf(stderr, "host_gpu_outside: kernel=%s words_compared=%llu words_different=%llu words_outside=%llu max_abs=%.9g max_rel=%.9g first=0x%llx:card=0x%08x:sim=0x%08x\n",
                       k.c_str(), ull(kt.rep.words), ull(kt.rep.different), ull(kt.rep.outside), kt.rep.max_abs, kt.rep.max_rel, ull(kt.rep.first_addr), kt.rep.first_card,
                       kt.rep.first_sim);
  }
}
Runtime::Impl* g_summary_impl = nullptr;
std::vector<Runtime::Impl*> g_other_impls, g_all_impls;   // the runtimes of the other simulated devices (turbo mode with several cards), in the order they were made
// One line for a simulated device beyond the first one the mode served: which card it ran on and what it did (the lines above are the first device's; a script
// that wants the process's totals adds these). Nothing when its driver could not be used or it never launched.
void print_card_line(Runtime::Impl* im) {
  if (!im || im->start_failed || !im->start_ready) return;
  if (quiet() && !im->verify && !logging()) return;
  const Stats& s = im->stats;
  std::fprintf(stderr, "host_gpu_card: device_slot=%d card=%d launches_card=%llu launches_sim=%llu card_s=%.6f sim_s=%.6f mib_to_card=%.1f mib_back=%.1f\n", im->slot, im->card_dev,
               static_cast<unsigned long long>(s.card_runs), static_cast<unsigned long long>(s.simulated), s.card_seconds, s.sim_seconds, s.pushed_bytes / 1048576.0,
               s.pulled_bytes / 1048576.0);
}
}  // namespace

namespace {
// What the environment says, read once for the process: every device's runtime is made from it.
struct SharedConfig {
  Mode mode = Mode::Off;   // Off: the mode is not on, or could not be started (said once)
  TurboSwitches sw;
  Tolerance tol;
  bool fit = true;
  double timeout_s = 0;
  bool wider = true;
  bool coop = true;
  bool hostmap = true;
  bool vmm = kVmmDefault;
  bool has_list = false;   // VGPU_HOST_GPU_DEVICES (turbo mode)
  std::vector<int> list;
  bool cvd_set = false;
  std::string cvd;
};
SharedConfig g_cfg;
}  // namespace

#include "host_gpu_r29_multi3.inc"   // (round 29 part G, patch 0111, docs/multi3-r29.md: peer paths, grants, peer pricing; 0082's copy hook calls it)
#include "host_gpu_r28_multi2.inc"   // (round 28 part Z, patch 0082, docs/multi2-r28.md: copies between two devices' cards)

Runtime* Runtime::for_device(const DeviceProfile& profile, int ordinal, int physical) {
  r26_thread_enter();   // (round 26: every thread that reaches the driver through here has the driver's namespace's C library set up)
  static std::once_flag once;
  static std::mutex made_mu;
  static std::map<int, Runtime*> made;   // by device slot (the window): the simulated devices the mode has been asked for
  std::call_once(once, [&] {
    const char* mode_text = std::getenv("VGPU_HOST_GPU");
    if (!mode_text_is_known(mode_text)) std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU=%s is not a mode (off, exact or turbo); mode off\n", mode_text);
    const Mode mode = mode_from_text(mode_text);
    if (mode == Mode::Off) return;
    if (!enterprise_turbo_allowed()) {   // (simple mode is the simulator alone)
      std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU=%s is not used in simple mode: run vgpu --mode turbo; mode off\n", mode_text);
      return;
    }
    // Said even under VGPU_QUIET: someone who asked for the mode and got none must be told why.
    for (const char* v : kIncompatibleVars)
      if (diagnostic_switched_on(v, std::getenv(v))) {
        std::fprintf(stderr, "host_gpu: %s is set and needs the simulator's launches; mode off\n", v);
        return;
      }
    if (profile.vendor != "nvidia") {
      if (!quiet()) std::fprintf(stderr, "host_gpu: only NVIDIA devices; mode off\n");
      return;
    }
    // Turbo mode's own switches. A value that cannot be read turns the mode off with a message (said even under VGPU_QUIET): someone who asked for a
    // tolerance or for a class to be off must not get a run under another.
    TurboSwitches sw;
    Tolerance tol;
    bool fit = true;
    double timeout_s = mode == Mode::Turbo ? 600 : 0;
    const char* wider_text = std::getenv("VGPU_HOST_GPU_WIDER");
    const bool wider = !(wider_text && std::string(wider_text) == "0");
    if (!wider) sw.atomics = false;
    if (mode == Mode::Turbo) {
      // (float atomics with a value, CAS and EXCH: admitted unless VGPU_HOST_GPU_ATOMICS=0, from Round sp66; the opt-in before)
      if (const char* v = std::getenv("VGPU_HOST_GPU_ATOMICS"); v && *v) sw.atomics = *v != '0';
      // (a PTX module that declares variables no instruction names: admitted from section 20; VGPU_HOST_GPU_PTX_VARIABLES=all refuses any variable again)
      if (const char* v = std::getenv("VGPU_HOST_GPU_PTX_VARIABLES"); v && std::string(v) == "all") sw.ptx_vars_unreferenced = false;
      if (!parse_fit(std::getenv("VGPU_HOST_GPU_FIT"), &fit)) {
        std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_FIT=%s is not 0 or 1; mode off\n", std::getenv("VGPU_HOST_GPU_FIT"));
        return;
      }
      std::string bad;
      if (!parse_turbo_off(std::getenv("VGPU_HOST_GPU_TURBO_OFF"), &sw.off, &bad, &sw.printf_off, &sw.assert_off)) {
        std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_TURBO_OFF: %s is not a class (mufu, tensor, half, call, atomics, red, extra, unlisted, printf, assert); mode off\n", bad.c_str());
        return;
      }
      const std::pair<const char*, double*> tolerances[] = {{"VGPU_HOST_GPU_ATOL", &tol.atol}, {"VGPU_HOST_GPU_RTOL", &tol.rtol}};
      for (const auto& [name, to] : tolerances)
        if (const char* v = std::getenv(name); v && *v && !parse_tolerance(v, to)) {
          std::fprintf(stderr, "host_gpu: %s=%s is not a number that is zero or more; mode off\n", name, v);
          return;
        }
      if (const char* v = std::getenv("VGPU_HOST_GPU_TOL_TYPE"); v && *v && !parse_reading(v, &tol.reading)) {
        std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_TOL_TYPE=%s is not auto, f32, f64 or f16; mode off\n", v);
        return;
      }
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_TIMEOUT"); v && *v && !parse_tolerance(v, &timeout_s)) {   // (the same form: seconds, zero or more; 0 is no limit)
      std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_TIMEOUT=%s is not a number of seconds that is zero or more; mode off\n", v);
      return;
    }
    if (mode == Mode::Turbo && fit) {   // (FIT=0 starts the driver lazily, as before; exact is untouched)
      std::string ver;
      const char* vp = std::getenv("VGPU_HOST_GPU_PROC_VERSION");   // (tests: a file standing in for /proc/version; /dev/dxg is then not looked at)
      if (FILE* f = std::fopen(vp && *vp ? vp : "/proc/version", "r")) {
        char b[512];
        size_t n = std::fread(b, 1, sizeof b - 1, f);
        ver.assign(b, n);
        std::fclose(f);
      }
      if (host_is_wsl(ver, !(vp && *vp) && access("/dev/dxg", F_OK) == 0)) {
        std::fprintf(stderr, "host_gpu: this host is WSL2, where the driver start does not return (a 10 s wait in every process); turbo mode with VGPU_HOST_GPU_FIT=1 is off here (VGPU_HOST_GPU_FIT=0 starts it lazily); mode off\n");
        return;
      }
    }
    // Several cards (turbo mode only; exact mode serves device 0 as it always did): which real devices the simulated ones use (vgpu/host_gpu_cards.hpp).
    if (mode == Mode::Turbo) {
      if (!parse_card_list(std::getenv("VGPU_HOST_GPU_DEVICES"), &g_cfg.list, &g_cfg.has_list)) {
        std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_DEVICES=%s is not a list of different device numbers (for example 0,1); mode off\n", std::getenv("VGPU_HOST_GPU_DEVICES"));
        return;
      }
      if (const char* c = std::getenv("CUDA_VISIBLE_DEVICES")) {
        g_cfg.cvd_set = true;
        g_cfg.cvd = c;
      }
    }
    g_cfg.mode = mode;
    g_cfg.sw = sw;
    g_cfg.tol = tol;
    g_cfg.fit = fit;
    g_cfg.timeout_s = timeout_s;
    g_cfg.wider = wider;
    g_cfg.coop = !(std::getenv("VGPU_HOST_GPU_COOP") && std::string(std::getenv("VGPU_HOST_GPU_COOP")) == "0");
    g_cfg.hostmap = !(std::getenv("VGPU_HOST_GPU_HOSTMAP") && std::string(std::getenv("VGPU_HOST_GPU_HOSTMAP")) == "0");
    if (const char* v = std::getenv("VGPU_HOST_GPU_VMM")) g_cfg.vmm = std::string(v) != "0";
    // Turbo mode does not return the simulator's bits: said once, when the mode comes on (not under VGPU_QUIET, which silences the prose).
    if (mode == Mode::Turbo && !quiet()) std::fprintf(stderr, "%s\n", turbo_notice());
  });
  if (g_cfg.mode == Mode::Off) return nullptr;
  // The device's slot is its window's (a simulated device the program reaches as ordinal 0 may sit in window 1 under CUDA_VISIBLE_DEVICES). Exact mode serves the
  // device in ordinal 0 on the driver's device 0 and window 0 as before.
  const int slot = served_slot(g_cfg.mode == Mode::Turbo, ordinal, physical, kDeviceVaWindows);
  if (slot < 0) return nullptr;
  // (round 34 part T, patch 0140, VGPU_HOST_GPU_LAUNCHCOST=1: a slot's runtime, once made, is never replaced or removed: kept without the lock)
  static r34lc::SlotNotes<Runtime, kDeviceVaWindows> r34lc_slots;
  const bool r34lc_on = r34lc::cut_on();
  if (r34lc_on)
    if (Runtime* const kept = r34lc_slots.get(slot)) {
      r34lc::g_cut_counts.slot_kept.fetch_add(1, std::memory_order_relaxed);
      return kept;
    }
  std::lock_guard<std::mutex> made_lock(made_mu);
  if (auto it = made.find(slot); it != made.end()) {
    if (r34lc_on) {
      r34lc_slots.put(slot, it->second);
      r34lc::g_cut_counts.slot_made.fetch_add(1, std::memory_order_relaxed);
    }
    return it->second;
  }
  {
    const Mode mode = g_cfg.mode;
    const SharedConfig& cfg = g_cfg;
    auto* r = new Runtime;
    r->impl_->mode = mode;
    r->impl_->sw = cfg.sw;
    r->impl_->tol = cfg.tol;
    r->impl_->watchdog.limit_s = cfg.timeout_s;
    r->impl_->wider = cfg.wider;
    r->impl_->coop = cfg.coop;
    r->impl_->hostmap = cfg.hostmap;
    r->impl_->vmm = cfg.vmm && cfg.mode == Mode::Turbo;
    r->impl_->fit = cfg.fit;
    r->impl_->multi = mode == Mode::Turbo;
    r->impl_->has_list = cfg.has_list;
    r->impl_->card_list = cfg.list;
    r->impl_->cvd_set = cfg.cvd_set;
    r->impl_->cvd = cfg.cvd;
    // The driver is not started here: see Impl::begin_start. The switches are read now so that they do not depend on whether it came up.
    r->impl_->configure_start(profile, mode == Mode::Turbo ? kDeviceVaBase + static_cast<uint64_t>(slot) * kDeviceVaStride : kDeviceVaBase, mode == Mode::Turbo ? slot : 0);
    if (const char* v = std::getenv("VGPU_HOST_GPU_VERIFY"); v && *v && *v != '0') r->impl_->verify = std::string(v) == "all" ? 2 : 1;
    if (const char* v = std::getenv("VGPU_HOST_GPU_WRITE_THROUGH"); v && *v && *v != '0') r->impl_->resident = false;
    if (const char* v = std::getenv("VGPU_HOST_GPU_STREAK"); v && std::string(v) == "0") r->impl_->streak_rule = false;
    if (const char* v = std::getenv("VGPU_HOST_GPU_ALT"); v && std::string(v) == "0") r->impl_->side.enabled = false;   // section 29
    if (const char* v = std::getenv("VGPU_HOST_GPU_ALT_MIB"); v && *v) {   // the thresholds (tests): total MiB, then MiB per change
      char* end = nullptr;
      r->impl_->side.min_bytes = std::strtoull(v, &end, 10) << 20;
      if (end && *end == ',') r->impl_->side.min_bytes_per_change = std::strtoull(end + 1, nullptr, 10) << 20;
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_NO_FIRST_LAUNCH"); v && *v && *v != '0') r->impl_->first_launch_off = true;
    if (const char* v = std::getenv("VGPU_HOST_GPU_DIV"); v && *v && *v != '0') r->impl_->div_idiom = true;
    if (const char* v = std::getenv("VGPU_HOST_GPU_SQRT"); v && *v && *v != '0') r->impl_->sqrt_idiom = true;
    if (const char* v = std::getenv("VGPU_HOST_GPU_SAMPLE"); v && *v)   // 0: no launch is sampled (the rule before sp60b); log: see SampleMode
      r->impl_->sample_mode = std::string(v) == "0" ? Impl::SampleMode::Off : std::string(v) == "log" ? Impl::SampleMode::Log :
                              std::string(v) == "always" ? Impl::SampleMode::Always : std::string(v) == "whole" ? Impl::SampleMode::Whole : Impl::SampleMode::On;
    if (const char* v = std::getenv("VGPU_HOST_GPU_SAMPLE_BLOCK"); v && std::string(v) == "0") r->impl_->sample_block = false;   // the copy runs whole blocks (the rule before Round sp75)
    if (const char* v = std::getenv("VGPU_HOST_GPU_SAMPLE_STARTED"); v && std::string(v) == "0") r->impl_->sample_started = false;   // no sample once the driver's start has begun (the rule before Round sp76)
    if (const char* v = std::getenv("VGPU_HOST_GPU_FIRST_BIG"); v && *v) r->impl_->big_threads = std::strtoull(v, nullptr, 10);
    for (const auto& [name, field] : {std::pair<const char*, uint64_t OffloadPolicy::*>{"VGPU_HOST_GPU_MIN_THREADS", &OffloadPolicy::min_threads},
                                      std::pair<const char*, uint64_t OffloadPolicy::*>{"VGPU_HOST_GPU_MIN_WORK", &OffloadPolicy::min_work}}) {
      if (const char* v = std::getenv(name); v && *v && !parse_policy_count(v, &(r->impl_->policy.*field)))
        std::fprintf(stderr, "host_gpu: %s=%s is not a count (digits only); the built-in value is kept\n", name, v);
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_POLICY_COST"); v && std::string(v) == "0") r->impl_->policy.cost = false;
    // Round 15 (docs/ergo-card.md). With the size policy on (what `vgpu-enterprise --mode turbo` sets) the card keeps chunks across the simulator's launches,
    // the cuBLAS shim's 16-bit products may run on the card, and memory mapped with cuMemMap is part of the card copy (section 25's switch: the alternation
    // that made it lose is what the policy's cost test refuses). Each has a switch for tests and for telling them apart: VGPU_HOST_GPU_KEEP, VGPU_HOST_GPU_GEMM,
    // VGPU_HOST_GPU_VMM (0 or 1). Without the policy (VGPU_HOST_GPU=turbo set by hand, the engine's own scripts) nothing changes unless a switch says 1.
    {
      const bool policy_on = r->impl_->mode == Mode::Turbo && r->impl_->policy.active();
      const auto sw = [&](const char* name, bool dflt) {
        const char* v = std::getenv(name);
        return v && *v ? std::string(v) != "0" : dflt;
      };
      r->impl_->keep_on = r->impl_->mode == Mode::Turbo && sw("VGPU_HOST_GPU_KEEP", policy_on);
      r->impl_->gemm_on = r->impl_->keep_on && sw("VGPU_HOST_GPU_GEMM", policy_on);
      // Round 17 (docs/ergo-ocard.md): the program's own PTX kernels, with the same default as the two above.
      r->impl_->ptxcard_on = r->impl_->mode == Mode::Turbo && sw("VGPU_HOST_GPU_PTX_CARD", policy_on);
      r->impl_->ptx_record = sw("VGPU_HOST_GPU_PTX_RECORD", true);
      r->impl_->ptx_streak = sw("VGPU_HOST_GPU_PTX_STREAK", true);
      r->impl_->ptx_check = sw("VGPU_HOST_GPU_PTX_CHECK", false);
      if (const char* n = std::getenv("VGPU_HOST_GPU_PTX_CHECK"); n && std::strtoull(n, nullptr, 10) > 1) r->impl_->ptx_check_every = std::strtoull(n, nullptr, 10);
      if (policy_on && !std::getenv("VGPU_HOST_GPU_VMM")) r->impl_->vmm = true;
      r->impl_->ops_configure(policy_on);   // (round 17, docs/ergo-cardops.md)
      if (const char* v = std::getenv("VGPU_HOST_GPU_GEMM_MIN_WORK"); v && *v) (void)parse_policy_count(v, &r->impl_->gemm_costs.min_work);
      {   // (round 18)
        const auto host_first = [](const char* name, bool dflt) {
          const char* v = std::getenv(name);
          return v && *v ? std::string(v) == "host" : dflt;
        };
        r->impl_->fp4_order_host = host_first("VGPU_HOST_GPU_FP4_ORDER", kFp4OrderHostDefault);
        r->impl_->ptxk_order_host = host_first("VGPU_HOST_GPU_PTXK_ORDER", kPtxkOrderHostDefault);
        const bool rates = sw("VGPU_HOST_GPU_RATES", true);
        r->impl_->early_policy = sw("VGPU_HOST_GPU_EARLY_POLICY", true);
        r->impl_->pipe.on = sw("VGPU_HOST_GPU_PIPE", true);   // (round 23)
        r->impl_->image_rent_on = sw("VGPU_HOST_GPU_IMAGE_RENT", true);
        r->impl_->push_rent_on = sw("VGPU_HOST_GPU_PUSH_RENT", true);
        r->impl_->share_keep = sw("VGPU_HOST_GPU_SHARE_KEEP", true);   // (round 25)
        r->impl_->r28load_init();   // (round 28 part R)
        r->impl_->all_on = policy_on && r26_all_switch(std::getenv("VGPU_HOST_GPU_ALL"), kAllDefault);   // (round 26 part C)
        r->impl_->r33allback1_start(profile.id);   // (round 33 part E: the back-off from launch 1, before the router and the first allocation)
        r->impl_->jit_init();   // (round 27 part H)
        r->impl_->r27_init(profile.id);   // (round 27 part J: the router, docs/route-r27.md)
        r->impl_->r28memtrack_init();   // (round 28 part P: VGPU_HOST_GPU_MEMTRACK)
        r->impl_->r28cold_init();   // (round 28 part S)
        r->impl_->r28pf_init();   // (round 28 part AA: VGPU_HOST_GPU_PREFILL120)
        r->impl_->r38rq_init();   // (round 38 part D, patch 0220: VGPU_HOST_GPU_READQ)
        r->impl_->r29thin_init();   // (round 29 part C: VGPU_HOST_GPU_THIN)
        r->impl_->r30load_init();   // (round 30 part E: VGPU_HOST_GPU_WLOAD)
        r->impl_->r28pf2_init();   // (round 28 part AE: VGPU_HOST_GPU_GRAPHSHAPE, VGPU_HOST_GPU_PARSE1)
        r->impl_->r36nl_init();   // (round 36 part R6, patch 0181)
        r->impl_->r38pf_init();   // (round 38 part C, patch 0219)
        r->impl_->home_fast = sw("VGPU_HOST_GPU_HOME_FAST", true);     // (patch 0064)
        r->impl_->pull_release = sw("VGPU_HOST_GPU_PULL_RELEASE", true);
        r->impl_->fast_on = sw("VGPU_HOST_GPU_FAST_KEEP", true);
        if (const char* v = std::getenv("VGPU_HOST_GPU_START_NICE"); v && *v) r->impl_->start_nice = std::clamp(std::atoi(v), 0, 19);
        if (const char* v = std::getenv("VGPU_HOST_GPU_PIPE_THREADS"); v && *v) r->impl_->pipe_threads = std::max(1, std::atoi(v));
        r->impl_->gemm_rates = rates && !std::getenv("VGPU_HOST_GPU_GEMM_MARGIN");
        r->impl_->ops_rates = rates && !std::getenv("VGPU_HOST_GPU_OPS_MARGIN");
      }
      if (const char* v = std::getenv("VGPU_HOST_GPU_GEMM_MARGIN"); v && *v) {
        char* end = nullptr;
        const double m = std::strtod(v, &end);
        if (end != v && m >= 0) r->impl_->gemm_costs.margin = m;
      }
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_SHORT"); v && std::string(v) == "0") r->impl_->costs = Costs{};   // the size rule before #660: a fixed 100 us card prior, 200 us floor
    if (const char* v = std::getenv("VGPU_HOST_GPU_STATIC"); v && *v && *v != '0') r->impl_->static_estimate = true;
    if (const char* v = std::getenv("VGPU_HOST_GPU_START_COST"); v && *v) {   // seconds; 0: do not charge the driver start (the rule before sp43)
      char* end = nullptr;
      const double sc = std::strtod(v, &end);
      if (end != v && sc >= 0) r->impl_->costs.start_cost_s = sc;
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_START_LAUNCHES"); v && *v) {   // 0: the account alone buys the start (the rule before the integration of sp64-sp68)
      char* end = nullptr;
      const double n = std::strtod(v, &end);
      if (end != v && n >= 0) r->impl_->costs.start_launches = n;
    }
    if (const char* v = std::getenv("VGPU_HOST_GPU_START_REPEATS"); v && *v) {   // 0: the share is start_launches' whatever the kernel's history (the rule before Round sp69)
      char* end = nullptr;
      const double n = std::strtod(v, &end);
      if (end != v && n >= 0) r->impl_->costs.start_repeats = n;
    }
    if (const char* mb = std::getenv("VGPU_HOST_GPU_MAX_MIB")) r->impl_->max_bytes = std::strtoull(mb, nullptr, 10) << 20;
    if (r->impl_->mode == Mode::Turbo && !r36lt_gate().waits()) r35hw::start();   // (round 35 part E, patch 0149: the main heap's free top faulted in by a helper)
    if (!g_summary_impl) {   // (the first device's runtime prints the summary lines scripts read; the others add one line each: print_card_line)
      g_summary_impl = r->impl_;
      std::atexit([] {
        r28load_drain();   // (round 28 part R: no worker reads a fatbin under the teardown)
        r33pa::drain();   // (round 33 part B, patch 0122: no worker parses under the teardown)
        g_summary_impl->copies_running_at_exit = sample_copies_reap(true);   // (no child is left behind, whatever the summary prints)
        for (Runtime::Impl* im : g_all_impls) im->r37lane_gone();   // (patch 0204: a thread that still launches goes the site's way)
        for (Runtime::Impl* im : g_all_impls) try { im->settle(); } catch (...) {}   // (a launch no one waited for: its kernel ends before the process does)
        for (Runtime::Impl* im : g_other_impls) im->settle_start();
        g_summary_impl->settle_start();
        for (Runtime::Impl* im : g_all_impls) im->r39ta_stop();   // (round 39 part a, patch 0257: no helper outlives the run)
        for (Runtime::Impl* im : g_all_impls) im->r28cold_settle();   // (round 28 part S: no compile runs under the driver's teardown)
        print_summary(g_summary_impl);
        if (!g_other_impls.empty()) print_card_line(g_summary_impl);   // (with several devices the first has a line of its own too, so that the lines add up to the process)
        for (Runtime::Impl* im : g_other_impls) print_card_line(im);
        g_summary_impl->hist_commit();
        Runtime::Impl::r36ar_finish(g_all_impls);   // (round 36 part Q, patch 0152: the shapes COLDSTART's helpers left, before SECONDRUN's step)
        {   // (round 34 part F, patch 0132: every device's noted images to one queue, one helper; after the summary, so its lines are the run's)
          Runtime::Impl* first = nullptr;
          for (Runtime::Impl* im : g_all_impls)
            if (im->r34sr_state == 1) {
              if (!first) first = im;
              else {
                for (r34sr::Noted& x : im->r34sr_noted) first->r34sr_noted.push_back(std::move(x));
                for (auto& x : im->r34sr_libs.recs) first->r34sr_libs.recs.push_back(std::move(x));   // (round 34 part K; a shape two devices met is written once)
                first->r34sr_st.lib_shapes += im->r34sr_st.lib_shapes, first->r34sr_st.lib_already += im->r34sr_st.lib_already;
                first->r34sr_st.lib_note_s += im->r34sr_st.lib_note_s;
                first->r34sr_st.mercury += im->r34sr_st.mercury, first->r34sr_st.noted += im->r34sr_st.noted, first->r34sr_st.already += im->r34sr_st.already;
                first->r34sr_st.finalized += im->r34sr_st.finalized;
                first->r34sr_st.noted_mib += im->r34sr_st.noted_mib, first->r34sr_st.note_s += im->r34sr_st.note_s;
              }
            }
          if (first) {
            r34sr::finish(first->r34sr_dir, history_dir() + "/cuda-cache", first->lib_path, first->card_dev, first->r34sr_noted, first->r34sr_st, &first->r34sr_libs);
            r34sr::print(first->r34sr_st);
          }
        }
        r36h_at_exit();   // (round 36 part V, patch 0158)
      });
    } else {
      g_other_impls.push_back(r->impl_);
    }
    g_all_impls.push_back(r->impl_);
    made[slot] = r;
    if (mode == Mode::Turbo) r28multi2_register(slot, r->impl_);   // (round 28 part Z, patch 0082)
    g_runtimes.fetch_add(1, std::memory_order_relaxed);
    return r;
  }
}

#include "host_gpu_r28_load_rt.inc"
#include "host_gpu_r36_newlen_rt.inc"   // (round 36 part R6, patch 0181)   // (round 28 part R, patch 0074: the process's record and workers)

void note_program_image(const void* wrapper) {
  if (history_dir().empty() || !wrapper) return;
  std::lock_guard<std::mutex> g(g_prog_mu);
  if (g_prog_unkeyed) return;
  // __fatBinC_Wrapper_t { int magic = 0x466243B1; int version; const void* data; ... } and the container it points at (nvidia/src/fatbin.cpp): 0xBA55ED50, version,
  // header_size (u16), size (u64) of the body that follows the header.
  uint32_t magic = 0;
  std::memcpy(&magic, wrapper, 4);
  const unsigned char* inner = nullptr;
  if (magic == 0x466243B1) std::memcpy(&inner, static_cast<const unsigned char*>(wrapper) + 8, sizeof inner);
  uint16_t hs = 0;
  uint64_t body = 0;
  if (inner) {
    std::memcpy(&magic, inner, 4);
    std::memcpy(&hs, inner + 6, 2);
    std::memcpy(&body, inner + 8, 8);
  }
  const uint64_t total = uint64_t{hs} + body;
  if (!inner || magic != 0xBA55ED50 || hs < 16 || total > history::kMaxImageBytes || g_prog_bytes + total > (history::kMaxImageBytes * 2ull)) {
    g_prog_unkeyed = true;   // no identity: the program behaves as without a history
    return;
  }
  // (round 18, patch 0036: a sampled digest, vgpu/host_gpu_rates.hpp image_sample_digest, in place of the history's one chain over every word,
  // which was 0.23 s of a PyTorch process. The program's key changes with it: a history kept by an older build is not found, and is made again.)
  g_prog_hash.word(image_sample_digest(inner, static_cast<size_t>(total)));
  g_prog_hash.word(total);
  g_prog_bytes += static_cast<size_t>(total);
  ++g_prog_images;
}

bool Runtime::turbo() const { return impl_->mode == Mode::Turbo; }

bool Runtime::card_in_use() const {   // (patch 0248)
  if (impl_->mode != Mode::Turbo) return false;
  std::lock_guard<GateLock> g(impl_->mu);
  bool done = false, ok = false;
  if (impl_->start_sh && !impl_->start_ready && !impl_->start_failed) {   // (the start may have ended and nobody asked yet)
    std::lock_guard<std::mutex> lk(impl_->start_sh->mu);
    done = impl_->start_sh->done, ok = impl_->start_sh->ok;
  }
  return exec::card_possible(impl_->start_sh != nullptr, done, ok, impl_->start_failed);
}

void Runtime::prestart(const DeviceProfile& profile, int ordinal, int physical) {
  if (!turbo_selected()) return;   // (turbo mode starts every simulated device's card; slot 0 alone in exact mode, which never prestarts)
  const char* off = std::getenv("VGPU_HOST_GPU_PRESTART");
  if (off && std::string(off) == "0") return;
  Runtime* rt = for_device(profile, ordinal, physical);
  if (!rt || rt->impl_->mode != Mode::Turbo || !rt->impl_->fit) return;
  std::lock_guard<GateLock> g(rt->impl_->mu);
  if (rt->impl_->hist_init()) return;   // section 17: the history says the driver is not needed yet (a launch that needs it starts it then)
  if (rt->impl_->r28route2_no_prestart()) return;   // (round 28 part V, patch 0078: this run is planned on the host alone; the same rule)
  rt->impl_->begin_start();   // (idempotent; the thread only touches `api` and `ctx`, which nobody reads before await_start)
}

void Runtime::card_registers(const DeviceProfile& profile, int ordinal, int physical, const ptx::EntryFn& fn) {   // (round 36 part P6, patch 0179)
  if (!r36cr::on() || fn.sass || !fn.card || profile.vendor != "nvidia" || !turbo_selected()) return;
  Runtime* rt = for_device(profile, ordinal, physical);
  if (!rt || rt->impl_->mode != Mode::Turbo) return;
  Impl& im = *rt->impl_;
  std::lock_guard<GateLock> g(im.mu);
  if (im.dead) return;
  InternalScope internal;
  const auto key = std::make_pair(im.module_key(fn), fn.name);
  auto it = im.r36cr_known.find(key);
  if (it == im.r36cr_known.end()) it = im.r36cr_known.emplace(key, im.r36cr_ask(fn)).first;
  (void)r36cr::take(fn, it->second);   // (0, no answer: the estimate stays)
}

bool Runtime::host_paths_gated() const { return impl_->all_on && !impl_->verify && !impl_->dead; }   // (round 26 part C)

void Runtime::before_simulated(MemoryManager& mem) {
  if (mem.card_resident_count().load(std::memory_order_relaxed) <= 0) {
    impl_->verify_card_ran = false;
    if (impl_->side.last != SideChanges::Last::None) {   // (nothing is pulled; the launch is the simulator's: the next card launch is a change of side)
      std::lock_guard<GateLock> g(impl_->mu);
      impl_->side.on_sim(0);
      impl_->r32allback_check();   // (round 32 part C)
    }
    return;
  }
  std::lock_guard<GateLock> g(impl_->mu);
  if (impl_->verify_card_ran) {
    // Verifying: this launch already ran on the card and the simulator runs it now, on its own memory, which is the truth. The card's copy is given up
    // (nothing is pulled). Until Round sp59 it was kept valid, which was wrong twice over: the simulator then ran its launch through the gate's slow
    // path, where an atomic of one host thread could lose the update of another (HeCBench atomicAggregate printed FAIL under VERIFY with 4 host threads
    // and PASS with 1), and the next launch on the card started from the card's own earlier results instead of the simulator's, so in turbo mode the
    // differences of one launch carried into the next. The price was that a verify run pushed all live memory before every launch; since sp67 the
    // compare in note_simulated gives the card back the chunks whose bytes agree (keep_verified_chunks), and only the others are pushed again.
    impl_->verify_card_ran = false;
    for (auto& [b, a] : impl_->res) {
      if (a.slot->load(std::memory_order_relaxed) == 0) continue;
      if (impl_->r29v_keeps(a) && a.r.count(Where::Card) == 0) continue;   // (patch 0092: not the launch's: the card's copy is still the simulator's bytes)
      a.r = Residency(a.r.chunks());
      impl_->update_slot(a);
    }
    return;
  }
  const uint64_t pulled_before = impl_->stats.pulled_bytes;
  const double r36_t0 = impl_->r34gb_armed && impl_->r27_log ? impl_->r27_now() : -1, r36_p0 = impl_->r34co_st.pull_s;   // (round 36 part L: what a trial's node pays to bring memory back)
  impl_->r39sg_leave();   // (round 39 part b, patch 0242: what a refused launch costs a split program)
  impl_->reset_for_simulator();
  impl_->r39sg_left();
  if (r36_t0 >= 0)
    std::fprintf(stderr, "host_gpu_graph_back: at_s=%.6f took_s=%.6f in_pulls_s=%.6f pulled=%llu\n", r36_t0 - impl_->r34gb_t0, impl_->r27_now() - r36_t0, impl_->r34co_st.pull_s - r36_p0,
                 static_cast<unsigned long long>(impl_->stats.pulled_bytes - pulled_before));
  impl_->side.on_sim(impl_->stats.pulled_bytes - pulled_before);
  impl_->r32allback_check();   // (round 32 part C)
}

void Runtime::note_simulated(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, double sim_seconds, const MemoryManager* mem,
                             const std::vector<std::vector<uint8_t>>* args) {
  std::lock_guard<GateLock> g(impl_->mu);
  impl_->fp4_after(mem);   // (round 17: a launch the card computed as well is compared)
  impl_->push_rent.note_spent(sim_seconds);   // (round 23)
  if (impl_->rent_key) {   // (round 23: a launch ImageRent kept, credited to its module)
    impl_->image_rent.note_spent(impl_->rent_key, sim_seconds);
    impl_->rent_key = nullptr;
  }
  if (impl_->fp4_note_work > 0) {   // (round 18: an MXFP4 launch the card was offered and did not take: its time on the host side, patch 0030 or the simulator)
    impl_->rates.note_host(RatePath::Fp4, 1, impl_->fp4_note_work, sim_seconds);
    impl_->fp4_note_work = 0;
  }
  impl_->stats.sim_seconds += sim_seconds;
  // (round 23: a launch fast_keep kept has its entries at hand; no other path has run since: try_launch clears fast_last)
  const Impl::FastKeep* const fk = impl_->fast_last_fn == &fn ? impl_->fast_last : nullptr;
  impl_->fast_last = nullptr;
  if (fk && fk->hk) fk->hk->sim_s += sim_seconds;
  else impl_->hist_note_sim(fn.name, sim_seconds);
  if (impl_->start_failed) return;   // the driver could not be used: nothing to learn for
  InternalScope internal;
  struct NoteClock {   // (VGPU_HOST_GPU_LOG: the host_gpu_overhead line)
    double& sum;
    const bool on;
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~NoteClock() { if (on) sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  } note_clock{impl_->log_note_s, logging()};
  if (g_trace_file) {
    std::string bases;
    if (mem && args)
      for (const auto& a : *args)
        for (size_t i = 0; i + 8 <= a.size(); i += 8) {
          uint64_t v, b, sz;
          std::memcpy(&v, &a[i], 8);
          if (v && mem->find_allocation(v, &b, &sz)) {
            char t[24];
            std::snprintf(t, sizeof t, " %llx", static_cast<unsigned long long>(b));
            bases += t;
          }
        }
    std::lock_guard<std::mutex> tg(g_trace_mu);
    // L kernel blocks sim_s in_set card_s threads_per_block static_instrs loop |argument-allocation-bases (the three fields before the bar since Round sp65)
    std::fprintf(g_trace_file, "L %s %llu %.9f %d %.9f %u %llu %d |%s\n", fn.name.c_str(), static_cast<unsigned long long>(uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2]),
                 sim_seconds, impl_->last.in_set ? 1 : 0, impl_->last.card_s, impl_->last.threads_per_block, static_cast<unsigned long long>(impl_->last.instrs),
                 impl_->last.loop ? 1 : 0, bases.c_str());
  }
  Impl::Pending& p = impl_->pending;
  if (p.active && mem && p.kernel == fn.name) {
    const bool turbo = impl_->mode == Mode::Turbo;
    bool same = true;
    uint64_t bad_chunks = 0;
    TolReport rep;   // turbo mode: the differing chunks word by word (vgpu/host_gpu_tol.hpp); equal chunks only add to the count of words
    compare_with_card(
        *mem, p.ranges, p.card, impl_->verify_chunk, impl_->verify_equal,
        [&](size_t, uint64_t addr, uint64_t n) {
          if (turbo) rep.words += tol_word_count(addr, n);
        },
        [&](size_t, uint64_t addr, const uint8_t* card, const uint8_t* sim, uint64_t n) {
          same = false;
          ++bad_chunks;
          if (turbo) compare_words(card, sim, addr, n, impl_->tol, rep);
        });
    // The chunks that agree are a valid card copy again: the next launch on the card pushes only the others (vgpu/host_gpu_track.hpp keep_verified_chunks,
    // docs/perf-design/10-host-gpu-hooks.md section 8). This is an exclusive section of the gate's lock (held since the top of this function).
    if (impl_->resident && impl_->gate_mem == mem)
      keep_verified_chunks(impl_->res, *impl_->gate_mem, p.ranges, impl_->verify_equal, [&](Tracked& a) { impl_->update_slot(a); });
    impl_->r29v_after(   // (patch 0092: what the simulator wrote outside the launch's own allocations, compared after its run)
        *mem,
        [&](uint64_t addr, uint64_t n) {
          if (turbo) rep.words += tol_word_count(addr, n);
        },
        [&](uint64_t addr, const uint8_t* card, const uint8_t* sim, uint64_t n) {
          same = false;
          ++bad_chunks;
          if (turbo) compare_words(card, sim, addr, n, impl_->tol, rep);
        });
    Stats& st = impl_->stats;
    ++(p.in_exact_set ? (same ? st.same_exact_set : st.differ_exact_set) : (same ? st.same_other : st.differ_other));
    if (turbo) {
      st.tol.add(rep);
      Impl::KernelTol& kt = impl_->tol_by_kernel[fn.name];
      kt.rep.add(rep);
      // Every launch with VGPU_HOST_GPU_LOG; without it, the first three launches of a kernel that have a word outside tolerance.
      constexpr unsigned kSaidWithoutLog = 3;
      const bool say_outside = rep.outside && kt.said < kSaidWithoutLog;
      if (say_outside) ++kt.said;
      if (logging() || say_outside) {
        char first[96] = "";
        if (rep.has_first)
          std::snprintf(first, sizeof first, ", first outside at 0x%llx: card 0x%08x sim 0x%08x", static_cast<unsigned long long>(rep.first_addr), rep.first_card, rep.first_sim);
        std::fprintf(stderr, "host_gpu: verify %s (%s): %llu words compared, %llu different, %llu outside tolerance, %llu zero or denormal on both sides; largest difference %.9g, relative %.9g%s%s\n",
                     fn.name.c_str(), p.in_exact_set ? "admitted" : "not admitted", static_cast<unsigned long long>(rep.words), static_cast<unsigned long long>(rep.different),
                     static_cast<unsigned long long>(rep.outside), static_cast<unsigned long long>(rep.subnormal), rep.max_abs, rep.max_rel, first,
                     say_outside && !logging() && kt.said == kSaidWithoutLog ? " (later launches of this kernel are not listed; VGPU_HOST_GPU_LOG=1 lists all)" : "");
      }
    } else if (logging() || (!same && p.in_exact_set)) {
      std::fprintf(stderr, "host_gpu: verify %s (%s): %s%s\n", fn.name.c_str(), p.in_exact_set ? "in the exact set" : "outside the exact set",
                   same ? "identical" : "DIFFERENT, 64 KiB chunks: ", same ? "" : std::to_string(bad_chunks).c_str());
    }
    p.reset();
  }
  if (t_last_sample.set) {   // this launch was sampled and the simulator kept it: what the sample said against what the launch took
    const LastSample& l = t_last_sample;
    if (logging() || impl_->sample_mode == Impl::SampleMode::Log)
      std::fprintf(stderr,
                   "host_gpu_sample: kernel=%s blocks=%llu threads_per_block=%u instrs=%llu back_edge=%d loop=%d whole_samples=%u live_bytes=%llu static_s=%.6f age_s=%.6f affordable=%d answered=%d ran=%llu first_block_s=%.6f timed_s=%.6f cost_s=%.6f fork_s=%.6f threads=%u estimate_s=%.6f would_send=%d launch_s=%.6f%s\n",
                   fn.name.c_str(), static_cast<unsigned long long>(l.hint.blocks), l.hint.threads_per_block, static_cast<unsigned long long>(l.hint.instrs),
                   l.hint.back_edge ? 1 : 0, l.hint.loop ? 1 : 0, l.hint.samples, static_cast<unsigned long long>(l.hint.live), l.hint.static_s, l.hint.age_s, l.hint.affordable ? 1 : 0, l.answered ? 1 : 0,
                   static_cast<unsigned long long>(l.ran), l.first_block_s, l.sample.seconds, l.wall_s, l.fork_s, l.sample.threads, l.estimate_s, l.would_send ? 1 : 0,
                   sim_seconds, inside_fields(l.hint, l.part).c_str());
    t_last_sample = {};
  }
  if (logging()) {
    Impl::Kept& k = impl_->kept[{fn.name, impl_->last.kept.empty() ? std::string("not asked") : impl_->last.kept}];
    ++k.launches;
    k.sim_s += sim_seconds;
  }
  if (impl_->r27) impl_->r27->note_sim(sim_seconds + r39rt::moved_s(impl_->side.moved, &impl_->r39_moved, impl_->rates.move_per_s));   // (round 39 part G, patch 0247)
  if (fk) SimTimeTable::record_at(fk->times, uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2], sim_seconds);
  else impl_->sim_times.record(fn.name, uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2], sim_seconds);
  if (impl_->last.in_set) impl_->eligible_sim_spent_s += sim_seconds;   // an exact-set kernel that the card could have run
}

// Round 15 (docs/ergo-card.md, part b): a 16-bit product of the cuBLAS shim on the card. True: C holds the result in the simulator's memory. False: nothing was
// changed and the shim computes it on the host.
bool Runtime::card_gemm(MemoryManager& mem, const GemmCall& g) {
  Impl& im = *impl_;
  if (!im.gemm_on || im.dead || im.gemm_broken) return false;
  if (im.r27_cpu()) return false;   // (round 27 part J: the CPU side's unit)
  if (im.libs_take_gemm() && !im.r27_libs_step_aside(mem)) return false;   // (round 26: the card's cuBLAS takes the shim's products, vgpu_turbo_lib_call_v1; round 27: not while the card holds the memory card-first)
  if (static_cast<double>(g.m) * g.n * g.k < static_cast<double>(im.gemm_costs.min_work) && !im.all_held(mem)) {   // (before the lock: a decode step makes hundreds of small products; round 26: not while the card holds the memory)
    ++im.ks.gemm_small;
    return false;
  }
  std::lock_guard<GateLock> lock(im.mu);
  const auto t0 = std::chrono::steady_clock::now();
  const bool sent = im.card_gemm(mem, g);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  (sent ? im.ks.gemm_s : im.ks.gemm_decide_s) += s;
  return sent;
}

// Round 18 (patch 0036): a library shim's host path took `seconds` for work it was offered to the card for (path: vgpu/host_gpu_rates.hpp RatePath).
void Runtime::note_host(int path, int64_t rows, double work, double seconds) {
  Impl& im = *impl_;
  if (path < 0 || path >= kRatePaths || !(im.gemm_rates || im.ops_rates) || im.dead) return;
  std::lock_guard<GateLock> lock(im.mu);
  im.rates.note_host(static_cast<RatePath>(path), rows, work, seconds);
}

// Patch 0064 (docs/card-home-r26.md): the program's own wait for the device waits for the launches queued on the card (patch 0062) and reads their map.
void Runtime::settle_queue() {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  if (!home_sync_settles(im.inflight, im.r26_map_due.load(std::memory_order_acquire))) return;
  InternalScope internal;
  ++im.hs.program_settles;
  im.settle();
}

// Round 37 part G (patch 0201, docs/fwspeed-r37.md): an event that can be timed, on the card.
int64_t Runtime::card_stamp(int64_t ticket, bool* spinning) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  *spinning = im.r37fw_spinning;
  return im.r37fw_stamp(ticket);
}
void Runtime::card_unstamp(int64_t ticket) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.r37fw_unstamp(ticket);
}
bool Runtime::card_elapsed(int64_t a, int64_t b, float* ms) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  return im.r37fw_elapsed(a, b, ms);
}

// Patch 0193 (docs/modkey-r36.md): the program unloaded a module.
void Runtime::module_unloaded(const void* card_key, const void* sass_key) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.modkey_unloaded(card_key, sass_key);
}

bool Runtime::Impl::card_gemm(MemoryManager& mem, const GemmCall& g) {
  Impl& im = *this;
  InternalScope internal;
  const auto refuse = [&](const char* why) {
    ++im.ks.gemm_refused;
    if (logging()) std::fprintf(stderr, "host_gpu: gemm %dx%dx%d stays on the host: %s\n", g.m, g.n, g.k, why);
    return false;
  };
  if (im.dead || im.verify || !im.resident || im.mode != Mode::Turbo) return refuse("the mode is off");
  const GemmExtents ex = gemm_extents(g);
  if (!ex.ok) return refuse("its shape");
  if (!im.keeping()) return refuse("no write watch on this machine");
  if (im.start_failed) return refuse("the driver did not start");
  if (const char* blocker = mem.card_blocker(im.vmm)) return refuse(blocker);
  if (ranges_overlap(g.c, ex.c_bytes, g.a, ex.a_bytes) || ranges_overlap(g.c, ex.c_bytes, g.b, ex.b_bytes)) return refuse("the result overlaps an operand");
  if (im.all_on && mem.card_resident_count().load(std::memory_order_relaxed) > 0) {   // (round 26 part C: the card holds the memory; host_gpu_r26_all_members.inc)
    if (im.gemm_card_held(mem, g, ex)) return true;
    if (im.dead) return refuse("the card failed");
  }
  const LayoutCache& lay = im.synced_layout(mem, im.vmm);
  // A launch of the program's left chunks under the gate (the card's alone, or shared): made the simulator's and kept, as before a launch the simulator runs.
  if (mem.card_resident_count().load(std::memory_order_relaxed) > 0) {
    im.settle();
    im.reset_for_simulator();
  }
  struct Operand {
    Res* a;
    Keep* k;
    uint64_t addr, bytes, first, last;
    bool read;
  };
  Operand ops[3] = {{im.entry_of(g.a, ex.a_bytes), nullptr, g.a, ex.a_bytes, 0, 0, true},
                    {im.entry_of(g.b, ex.b_bytes), nullptr, g.b, ex.b_bytes, 0, 0, true},
                    {im.entry_of(g.c, ex.c_bytes), nullptr, g.c, ex.c_bytes, 0, 0, g.beta != 0.0f}};
  for (Operand& o : ops) {
    if (!o.a) return refuse("an operand is not inside one device allocation");
    o.k = &im.keep_of(*o.a);
    o.first = (o.addr - o.a->base) / kChunkSize;
    o.last = (o.addr + o.bytes - 1 - o.a->base) / kChunkSize;
  }
  // What the card lacks of the operands it reads: chunks never given to it, and chunks written since.
  uint64_t push_first = 0, push_again = 0;
  for (Operand& o : ops) {
    if (!o.read) continue;
    im.settle_span(*o.a, *o.k, o.first, o.last);
    for (uint64_t c = o.first; c <= o.last; ++c) {
      if (o.k->state[c] == Keep::kKept) continue;
      (o.k->state[c] == Keep::kNever ? push_first : push_again) += chunk_len(*o.a, c);
    }
  }
  const RatePath rpath = g.n == 1 ? RatePath::Gemv : RatePath::Wide;
  const double rwork = static_cast<double>(g.m) * g.n * g.k;
  if (im.gemm_rates ? im.rates.choose(rpath, g.n, rwork, push_again, push_first) != RatePick::Card : !gemm_pays(g, push_again, push_first, ex.c_bytes, im.gemm_costs)) {
    ++im.ks.gemm_cost;
    if (logging())
      std::fprintf(stderr, "host_gpu: gemm %dx%dx%d stays on the host: %.2f MiB to push again, %.2f MiB for the first time, %.2f MiB back\n", g.m, g.n, g.k, push_again / 1048576.0,
                   push_first / 1048576.0, ex.c_bytes / 1048576.0);
    return false;
  }
  if (!im.await_start()) return refuse("the driver did not start");
  im.settle();
  im.api.cuCtxSetCurrent(im.ctx);
  if (!im.gemm_mod) {
    const auto load_t0 = std::chrono::steady_clock::now();
    const CUresult load_r = im.api.cuModuleLoadData(&im.gemm_mod, kCardGemmPtx);
    im.ks.gemm_load_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
    if (const CUresult r = load_r) {
      im.gemm_broken = true;
      if (logging() || !quiet()) std::fprintf(stderr, "host_gpu: the driver did not compile the product kernels (error %d): cuBLAS products stay on the host\n", r);
      return refuse("the driver did not compile the kernels");
    }
    static const char* const names[4] = {"vgpu_card_gemm_t_f16", "vgpu_card_gemm_t_bf16", "vgpu_card_gemm_n_f16", "vgpu_card_gemm_n_bf16"};
    for (int i = 0; i < 4; ++i)
      if (im.api.cuModuleGetFunction(&im.gemm_fn[i], im.gemm_mod, names[i])) {
        im.gemm_broken = true;
        return refuse("a product kernel is missing");
      }
  }
  // The card's memory behind the operands (as a launch backs it: the window up to the highest address, or range by range under reservations).
  const uint64_t base = mem.va_base();
  if (!im.r38br_big() && im.spread_take(lay, base, im.vmm && (mem.reserved_ranges() != 0 || r36ub::process_on()))) {   // (round 26, docs/card-big-r26.md: the window does not fit the card, the product goes to the card that holds its matrix)
    Res* const oa[3] = {ops[0].a, ops[1].a, ops[2].a};
    Keep* const ok[3] = {ops[0].k, ops[1].k, ops[2].k};
    const uint64_t of[3] = {ops[0].first, ops[1].first, ops[2].first}, ol[3] = {ops[0].last, ops[1].last, ops[2].last};
    return im.spread_gemm(mem, g, ex, oa, ok, of, ol, rpath, rwork, push_again, push_first);
  }
  const bool sparse_window = im.vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
  if (!sparse_window && lay.hi > base && im.limits.memory_total && lay.hi - base > im.limits.memory_total) return refuse("the live memory does not fit the card");
  bool backed = true;
  if (sparse_window) {
    const R38Room r38_room(im, ops);   // (round 38 part A, patch 0217)
    for (const Operand& o : ops)
      if (o.a->base < base || !im.ensure_range(o.a->base, o.a->base + o.a->size)) backed = false;
  } else {
    backed = lay.hi >= base && im.ensure_mapped(lay.hi);
  }
  if (!backed) return refuse("the card could not back the operands");
  // Push. Each chunk is marked BEFORE its bytes are read (keep_mark's order): a write that lands in between is remembered and the chunk goes again next time.
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t pushed_before = im.ks.gemm_pushed;
  std::vector<uint64_t> need;
  for (Operand& o : ops) {
    if (!o.read) continue;
    need.clear();
    for (uint64_t c = o.first; c <= o.last; ++c)
      if (o.k->state[c] != Keep::kKept) need.push_back(c);
    for (const auto& [first, count] : chunk_runs(need)) {
      im.ptr_buf.resize(count);
      const int kind = mem.card_chunk_ptrs(o.a->base, first, count, im.ptr_buf.data());
      for (uint64_t c = first; c < first + count; ++c)
        if (o.k->state[c] == Keep::kNever) im.ks.gemm_first += chunk_len(*o.a, c);
      if (kind) im.ks.marked += keep_mark(im.watch, *o.k, first, first + count - 1, im.ptr_buf.data(), kChunkSize, kind == 1);
      for (uint64_t c = first; c < first + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, o.a->size - off);
        if (!im.push_range(mem, o.a->base + off, bytes)) {
          im.push_finish();
          im.gemm_broken = true;
          im.keeps.clear();   // (what the card holds is not known any more)
          ++im.ks.gemm_failed;
          return refuse("copying to the card failed");
        }
        im.stats.pushed_bytes += bytes;
        im.ks.gemm_pushed += bytes;
        c += n_chunks;
      }
    }
  }
  if (!im.push_finish()) {   // (round 23: the last pinned blocks)
    im.gemm_broken = true;
    im.keeps.clear();
    ++im.ks.gemm_failed;
    return refuse("copying to the card failed");
  }
  // The launch.
  CUdeviceptr pa = g.a, pb = g.b, pc = g.c;
  int m = g.m, n = g.n, k = g.k, tb = g.tb ? 1 : 0;
  long long lda = g.lda, ldb = g.ldb, ldc = g.ldc;
  float alpha = g.alpha, beta = g.beta;
  void* params[] = {&pa, &pb, &pc, &m, &n, &k, &lda, &ldb, &ldc, &tb, &alpha, &beta};
  const unsigned gy = static_cast<unsigned>((g.n + 7) / 8);
  // (the kernels' shapes, tools/card-gemm/host_gpu_gemm.cu: A^T one block of 128 threads per row; A one block of 256 threads per 16 rows; 8 columns of C a block)
  const unsigned gx = g.ta ? static_cast<unsigned>(g.m) : static_cast<unsigned>((g.m + 15) / 16);
  const auto k0 = std::chrono::steady_clock::now();
  CUresult r = im.api.cuLaunchKernel(im.gemm_fn[(g.ta ? 0 : 2) + (g.bf16 ? 1 : 0)], gx, gy, 1, g.ta ? 128 : 256, 1, 1, 0, nullptr, params, nullptr);
  if (!r) r = im.api.cuCtxSynchronize();
  std::vector<uint8_t>& out = im.pull_buf;
  out.resize(ex.c_bytes);
  if (!r) r = im.api.cuMemcpyDtoH(out.data(), g.c, ex.c_bytes);
  const double kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
  im.ks.gemm_kernel_s += kernel_s;
  if (!r) {   // (round 18: the measured rule's samples; the copy to the card is timed apart, it depends on what the card holds)
    im.rates.note_card(rpath, g.n, rwork, kernel_s);
    im.rates.move_note(static_cast<double>(im.ks.gemm_pushed - pushed_before), std::chrono::duration<double>(k0 - t0).count());
  }
  if (r) {
    // Nothing of the simulator's memory was changed. The card's context may be gone (a fault is sticky): the mode ends, as after any kernel that fails there.
    im.gemm_broken = true;
    im.keeps.clear();
    im.dead = true;
    ++im.ks.gemm_failed;
    ++im.stats.failed;
    if (!quiet()) std::fprintf(stderr, "host_gpu: a cuBLAS product failed on the card (error %d): mode off, the host computes it\n", r);
    return false;
  }
  // The result comes back now: the next thing that reads it is a launch of the simulator's, which reads without the gate.
  im.release_chunks(*ops[2].a, ops[2].first, ops[2].last - ops[2].first + 1);   // (round 25: lapsed below in any case)
  if (g.ldc == g.m) {
    mem.write(g.c, out.data(), ex.c_bytes);
  } else {
    for (int j = 0; j < g.n; ++j) {
      const uint64_t off = static_cast<uint64_t>(j) * static_cast<uint64_t>(g.ldc) * 2;
      mem.write(g.c + off, out.data() + off, static_cast<uint64_t>(g.m) * 2);
    }
  }
  for (uint64_t c = ops[2].first; c <= ops[2].last; ++c) ops[2].k->lapse(c);   // (the card's bytes around the result were not kept current)
  im.stats.pulled_bytes += ex.c_bytes;
  im.ks.gemm_pulled += ex.c_bytes;
  ++im.ks.gemm_card;
  im.stats.card_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (logging())
    std::fprintf(stderr, "host_gpu: gemm %dx%dx%d%s%s on the card: %.2f MiB pushed again, %.2f MiB for the first time, %.3f ms\n", g.m, g.n, g.k, g.ta ? " A^T" : "", g.bf16 ? " bf16" : " f16",
                 push_again / 1048576.0, push_first / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
  return true;
}

// ---- round 17: the program's own PTX kernels (vgpu/host_gpu_ptxcard.hpp) ------------------------------------------------------------------------------

// The card's table of a rewritten module: entry 0 the write map, then the simulator's address of each variable the text reads through it. Written when it
// differs from what the card has. False: a variable's address is not known (the launch stays in the simulator), or the copy failed.
bool Runtime::Impl::sync_ptx_table(ModuleCard& mc) {
  if (home_fast && home_table_same(mc)) return true;   // (patch 0064: no vector made per launch to find the table unchanged)
  std::vector<uint64_t> vals(1 + mc.pc.globals.size(), 0);
  vals[0] = wmap;
  for (size_t i = 0; i < mc.pc.globals.size(); ++i) {
    if (!launch_syms) return false;
    const auto it = launch_syms->find(mc.pc.globals[i]);
    if (it == launch_syms->end() || it->second < window_base || it->second >= window_base + kDeviceVaStride) return false;
    vals[1 + i] = it->second;
  }
  if (vals == mc.tab_vals) return true;
  if (api.cuMemcpyHtoD(mc.tab, vals.data(), 8 * vals.size())) return false;
  mc.tab_vals = std::move(vals);
  ++pcs.table_writes;
  return true;
}

// After a launch of a recorded module: the chunks its stores named become the card's alone; the map's bytes that were set are cleared for the next launch.
// False: the map could not be read (the caller then takes every chunk for written, as before round 17).
bool Runtime::Impl::read_wmap(uint64_t* written_bytes) {
  if (!r32wm_stats) return read_wmap_r17(written_bytes);
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = r32wm_on ? r32wm_read(written_bytes) : read_wmap_r17(written_bytes);   // (round 32 part D, patch 0120)
  ++r32wms.reads;
  r32wms.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return ok;
}
bool Runtime::Impl::read_wmap_r17(uint64_t* written_bytes) {
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  ranges.reserve(res.size());
  for (const auto& [b, a] : res) ranges.emplace_back(a.base, a.size);
  // (first the copies, then the marks: a map that cannot be read changes nothing)
  const std::vector<std::pair<uint64_t, uint64_t>> spans = wmap_spans(ranges, window_base, kWmapCells, 4096);
  uint64_t total = 0;
  for (const auto& sp : spans) total += sp.second;
  wmap_buf.resize(total);
  uint64_t off = 0;
  for (const auto& [first, count] : spans) {
    if (api.cuMemcpyDtoH(wmap_buf.data() + off, wmap + first, count)) return false;
    off += count;
  }
  pcs.map_bytes += total;
  off = 0;
  for (const auto& [first, count] : spans) {
    const uint8_t* const map = wmap_buf.data() + off;
    off += count;
    bool any = false;
    for (uint64_t i = 0; i < count && !any; ++i) any = map[i] != 0;
    if (!any) continue;
    const uint64_t lo = window_base + (first << kWmapShift), hi = lo + (count << kWmapShift);
    auto it = res.lower_bound(lo);
    if (it != res.begin()) --it;
    for (; it != res.end() && it->second.base < hi; ++it) {
      Res& a = it->second;
      for (uint64_t c : wmap_written_chunks(a.base, a.size, window_base, map, first, count, kChunkSize)) {
        if (c >= a.r.chunks()) break;
        a.r.set(c, Where::Card);
        *written_bytes += chunk_len(a, c);
        ++pcs.written_chunks;
      }
    }
    api.cuMemsetD8(wmap + first, 0, count);
  }
  return true;
}

// (round 32 part D, patch 0120, vgpu/host_gpu_r32_wmapscan.hpp) read_wmap_r17's copies, marks and clears, with the marks found from the set cells of each span
// (r32wm::marks_by_cell: the same chunks in the same order as wmap_written_chunks over every allocation) instead of every allocation's cells.
bool Runtime::Impl::r32wm_read(uint64_t* written_bytes) {
  r32wm_ranges.clear();
  r32wm_res.clear();
  for (auto& [b, a] : res) {
    r32wm_ranges.emplace_back(a.base, a.size);
    r32wm_res.push_back(&a);
  }
  const std::vector<std::pair<uint64_t, uint64_t>> spans = wmap_spans(r32wm_ranges, window_base, kWmapCells, 4096);
  uint64_t total = 0;
  for (const auto& sp : spans) total += sp.second;
  if (!r32wm_pin && !r32wm_pin_failed && (!api.cuMemHostAlloc || api.cuMemHostAlloc(&r32wm_pin, kWmapCells, 0))) {
    r32wm_pin = nullptr;
    r32wm_pin_failed = true;
  }
  uint8_t* buf = static_cast<uint8_t*>(r32wm_pin);
  if (!buf || total > kWmapCells) {
    wmap_buf.resize(total);
    buf = wmap_buf.data();
  }
  uint64_t off = 0;
  for (const auto& [first, count] : spans) {
    if (api.cuMemcpyDtoH(buf + off, wmap + first, count)) return false;
    off += count;
  }
  pcs.map_bytes += total;
  off = 0;
  for (const auto& [first, count] : spans) {
    const uint8_t* const map = buf + off;
    off += count;
    if (!r32wm::marks_by_cell(r32wm_ranges, window_base, map, first, count, kChunkSize, r32wm_marks)) continue;
    ++r32wms.set_spans;
    r32wms.marks += r32wm_marks.size();
    uint32_t skip = ~0u;   // (read_wmap_r17: a chunk past the Residency's count ends that allocation's marks)
    for (const r32wm::Mark& m : r32wm_marks) {
      if (m.range == skip) continue;
      Res& a = *r32wm_res[m.range];
      if (m.chunk >= a.r.chunks()) {
        skip = m.range;
        continue;
      }
      a.r.set(m.chunk, Where::Card);
      *written_bytes += chunk_len(a, m.chunk);
      ++pcs.written_chunks;
    }
    api.cuMemsetD8(wmap + first, 0, count);
  }
  return true;
}

// VGPU_HOST_GPU_PTX_CHECK=1: every chunk the map did not name must still be what the simulator holds. A chunk that is not was written without a record: it is
// said, counted (host_gpu_ptxcard: check_missed) and made the card's, so the run goes on with the right bytes.
void Runtime::Impl::check_wmap(const std::string& kernel) {
  for (auto& [b, a] : res) {
    for (uint64_t c = 0; c < a.r.chunks(); ++c) {
      if (a.r.at(c) != Where::Both) continue;
      uint64_t n = 1;
      while (c + n < a.r.chunks() && n < 256 && a.r.at(c + n) == Where::Both) ++n;
      const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n * kChunkSize, a.size - off);
      check_card.resize(bytes);
      check_sim.resize(bytes);
      if (api.cuMemcpyDtoH(check_card.data(), a.base + off, bytes)) return;
      gate_mem->read(a.base + off, check_sim.data(), bytes);
      for (uint64_t k = 0; k < n; ++k) {
        const uint64_t at = k * kChunkSize, len = std::min<uint64_t>(kChunkSize, bytes - at);
        ++pcs.check_chunks;
        if (std::memcmp(check_card.data() + at, check_sim.data() + at, len) == 0) continue;
        ++pcs.check_missed;
        if (pcs.check_missed <= 20)
          std::fprintf(stderr, "host_gpu: PTX CHECK: %s wrote chunk %llu of 0x%llx without a record\n", kernel.c_str(), static_cast<unsigned long long>(c + k), static_cast<unsigned long long>(a.base));
        a.r.set(c + k, Where::Card);
      }
      c += n - 1;
    }
  }
}
#include "host_gpu_cardops.inc"   // (round 17, docs/ergo-cardops.md: attention, product sums and the MXFP4 decode kernel on the card)
#include "host_gpu_r26_libs.inc"   // (round 26 part D, docs/card-libs-r26.md: the library shims' calls on the card's cuBLAS / cuBLASLt)
#include "host_gpu_r28_libs2.inc"   // (round 28 part Q, docs/libs2-r28.md: the same for cuDNN, cuFFT, cuSOLVER and cuSPARSE)

bool Runtime::keeps_at_once(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
  std::lock_guard<GateLock> g(impl_->mu);
  impl_->r36tf_ask();   // (round 36 part T7, patch 0183: the first launch's policy is known before it is asked for)
  // (round 27 part J: under the router's card or mix window the launch may go to the card, so its checks are made; else such a launch goes to the
  // card only under today's rules)
  const bool keep = !impl_->r27_may_card() && !(impl_->r27 && impl_->r27->rent_due()) /* round 39 part G: the next unit is the card's */ && impl_->fast_would_keep(fn, cfg, args) != nullptr;
  impl_->r27_kao = keep;
  return keep;
}

// Round 36 part M5 (patch 0177, VGPU_HOST_GPU_LAUNCHREP): try_launch's first steps for a launch the shim has prepared before. True: pass-through sent it.
// False: the ordinary path has the launch; what the router answered, if it was asked, is kept for it.
bool Runtime::try_repeat(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const exec::SymbolTable* syms) {
  Impl& im = *impl_;
  if (im.mode != Mode::Turbo || im.r26_keep_in_sim()) return false;
  std::lock_guard<GateLock> g(im.mu);
  r34lc::stamp(r34lc::kGateLock);
  if (!im.r28passthru_state.on || im.r32allback_host) return false;   // (the router has not been asked)
  Impl::R28LaunchqEntry r28launchq_entry(im);
  Impl::R28ErgocardLaunch r28ergocard_entry(im, fn);
  im.r38rk_mem = &mem;   // (round 38 part T, patch 0230)
  const bool cpu_side = im.r38sp_route(mem) || im.r27_launch(fn, cfg, args);   // (r38sp_route: round 38 part B, patch 0218)
  r34lc::stamp(r34lc::kRoute);
  if (!cpu_side && !im.r28fold_fusion_guarded(fn, cfg, args) && im.r28passthru_try(fn, cfg, args, mem, syms)) {
    r36td::g_counts.sent.fetch_add(1, std::memory_order_relaxed);
    r34lc::stamp(r34lc::kPtPost);
    r34lc::where(r34lc::kWherePt);
    return true;
  }
  im.r36td_answer.put(cpu_side);
  r36td::g_counts.left.fetch_add(1, std::memory_order_relaxed);
  return false;
}

// Round 36 part U7, patch 0184 (vgpu/host_gpu_r36_launchpath.hpp, VGPU_HOST_GPU_LAUNCHPATH).
bool Runtime::learn_site(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, r36lp::CardSite* c) {
  Impl& im = *impl_;
  if (im.mode != Mode::Turbo) return false;
  std::lock_guard<GateLock> g(im.mu);
  return im.r36lp_learn(fn, cfg, args, c);
}
r36lp::Sent Runtime::try_site(r36lp::Site& s, void** args, MemoryManager& mem) {
  Impl& im = *impl_;
  if (im.mode != Mode::Turbo || im.r26_keep_in_sim()) return r36lp::Sent::No;
  std::lock_guard<GateLock> g(im.mu);
  r34lc::stamp(r34lc::kGateLock);
  Impl::R28LaunchqEntry r28launchq_entry(im);
  return im.r36lp_try(s, args, mem);
}

bool Runtime::try_launch(const ptx::EntryFn& fn_in, const exec::LaunchConfig& cfg_in, const std::vector<std::vector<uint8_t>>& args,
                         MemoryManager& mem, const exec::SymbolTable* syms) {
  Impl& im = *impl_;
  if (im.r26_keep_in_sim()) return false;   // (round 26: a graph verify's replay runs in the simulator)
  std::lock_guard<GateLock> g(im.mu);   // one offloaded launch at a time: the card path shares the reserved window
  r34lc::stamp(r34lc::kGateLock);   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST_PROF)
  r36nl::Span r36_s("try_launch", &fn_in.name);   // (round 36 part R6, patch 0181)
  Impl::R28LaunchqEntry r28launchq_entry(im);   // (round 28 part O)
  Impl::R28ErgocardLaunch r28ergocard_entry(im, fn_in);   // (round 28 part AD: the census of why a launch stayed in the simulator)
  if (im.r37fw_spin(fn_in, cfg_in, args, mem)) return true;   // (round 37 part G, patch 0201: XLA's delay kernel, queued)
  im.r34ka_seen(fn_in);   // (round 34 part Q, patch 0137: the module, remembered once for the exit's images ahead)
  if (im.r38sp_route(mem)) return false;   // (round 38 part B, patch 0218)
  im.r36tf_unit(fn_in, cfg_in, args, mem);   // (round 36 part T7, patch 0183)
  im.r38rk_mem = &mem;   // (round 38 part T, patch 0230)
  if (im.r36td_route(fn_in, cfg_in, args)) return false;   // (round 36 part M5: r27_launch, or the answer the short path already has)
  // (round 27 part J: the router's policy for this unit; true: the CPU side)
  if (im.r32allback_cpu_launch()) return false;   // (round 32 part C: VGPU_HOST_GPU_ALLBACK=cpu, all-card backed off to the CPU side)
  r34lc::stamp(r34lc::kRoute);
  // Round 38 part H (patch 0225): a kernel the card's build has only as a stub goes on as the sibling that works there. The router above had the program's kernel, and so has
  // the simulator when the card does not take the launch.
  const Impl::R38Sb* const r38_sb = im.r38sb_of(fn_in, cfg_in.shared_bytes);
  std::optional<exec::LaunchConfig> r38_cfg;
  if (r38_sb) {
    r38_cfg = cfg_in;
    r38_cfg->shared_bytes = r38_sb->shared;
    ++im.r38sb_launches;
  }
  const ptx::EntryFn& fn = r38_sb ? *r38_sb->fn : fn_in;
  const exec::LaunchConfig& cfg = r38_sb ? *r38_cfg : cfg_in;
  // (round 28 part U: a known kernel of a program whose launches all go to the card; the fold: not a launch 0076 gives a copy of its input)
  if (!im.r28fold_fusion_guarded(fn, cfg, args) && im.r28passthru_try(fn, cfg, args, mem, syms)) {
    r34lc::stamp(r34lc::kPtPost);
    im.r38sb_sent += r38_sb != nullptr;
    r34lc::where(r34lc::kWherePt);
    return true;
  }
  r34lc::stamp(r34lc::kPtChecks);   // (pass-through's checks that did not take the launch)
  im.launch_syms = syms;
  im.fp4_note_work = 0;
  im.fast_last = nullptr;
  if (im.fast_keep(fn, cfg, args)) return false;   // (round 23: the early policy's keep again, host_gpu_rows_members.inc)
  im.early_kept_now = false;
  // Round 18 (iii): a launch two paths could take, given to the one the order says (the host's path is then the simulator's: patches 0030 and 0031).
  if (im.ptxk_order_host && !fn.sass) {
    const auto key = std::make_pair(im.module_key(fn), fn.name);
    auto it = im.ptxk_known.find(key);
    if (it == im.ptxk_known.end()) it = im.ptxk_known.emplace(key, exec::ptx_host_kernel_known(fn)).first;
    if (im.r28ergocard_keep_ptxk(it->second)) {   // (round 28 part AD: not under VGPU_HOST_GPU_ERGOCARD with ALL)
      ++im.order_kept_ptxk;
      ++im.stats.simulated;
      return false;
    }
  }
  if (im.r28ergocard_keep_fp4(fn, args.size())) {   // (round 28 part AD: not under VGPU_HOST_GPU_ERGOCARD with ALL)
    ++im.order_kept_fp4;
    ++im.stats.simulated;
    return false;
  }
  if (im.fp4_before(fn, cfg, args, mem)) return true;   // (round 17: the MXFP4 decode kernel, once the card is trusted with it)
  t_sample_hint = {};
  t_last_sample = {};
  const bool was_dead = im.dead;
  const uint64_t failed_before = im.stats.failed;
  const auto decide_t0 = std::chrono::steady_clock::now();
  const bool sent = im.launch(fn, cfg, args, mem, nullptr);
  im.r28passthru_after(fn, cfg, args, mem, sent);   // (round 28 part U)
  if (!sent && im.early_kept_now) im.fast_note(fn, args);
  if (sent) im.r27_sent();   // (round 27 part J)
  if (r38_sb) sent ? void(++im.r38sb_sent) : void(t_sample_hint = {});   // (patch 0225: a sample would be taken of the program's kernel, which the card refuses)
  if (sent) im.fp4_native(fn);   // (round 18: the card ran the program's own image of an MXFP4 kernel; 0034's table form need not learn it)
  if (!sent && logging()) {
    im.log_decide_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - decide_t0).count();
    ++im.log_kept;
  }
  if (!sent && logging() && im.last.kept.empty())   // (the census: refusals said their reason in launch(); what is left is the size rule's)
    im.last.kept = was_dead ? "mode off" : im.stats.failed != failed_before ? "failed on the card" : im.verify_card_ran ? "verify" : "size rule";
  r34lc::stamp(r34lc::kOrdinary);   // (round 34 part T, patch 0140)
  if (sent) r34lc::where(r34lc::kWhereOrdinary);
  return sent;
}

// The decision for a launch and, if it goes, the card path (mu held). `forced_sim_s`: a sampled launch that sample_decide sends to the card: nothing
// is decided, and the value is the simulator's time its sample gave.
bool Runtime::Impl::launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                           const double* forced_sim_s) {
  Impl& im = *this;
  const bool forced = forced_sim_s != nullptr;
  InternalScope internal;
  // (a forced launch was counted as the simulator's when it was first decided; sample_decide takes that count back if the card runs it)
  struct KeepCount {
    uint64_t& v;
    const uint64_t was;
    const bool on;
    ~KeepCount() { if (on) v = was; }
  } keep_simulated{im.stats.simulated, im.stats.simulated, forced};
  im.last = {};
  im.rent_key = nullptr;   // (round 23)
  if (im.dead) return false;
  im.pending.reset();
  // A grid or block with a zero dimension is the simulator's to refuse, with its own error (cudaErrorInvalidValue, as the A10G answers with the CUDA 13.0 runtime): on the card the launch fails,
  // and with memory resident there that ended the mode with an internal error. PolyBench LU's last lu_kernel1 has such a grid; sp65's rule was the
  // first to send it (as verify runs did before).
  if (launch_shape_empty(cfg.grid.data(), cfg.block.data())) {
    ++im.stats.refused_launch;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "safety: a grid or block dimension is 0";   // (the census of Round sp66: not the size rule's)
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: a grid or block dimension is 0\n", fn.name.c_str());
    }
    return false;
  }
  // Program history (section 17): a kernel that failed on the card in an earlier run, or a program known to be shorter in the simulator than the driver's start. Asked before the kernel's
  // verdict, which in turbo mode with FIT=1 starts the driver itself (the image the card runs is chosen on the card's architecture).
  if (!forced && !im.verify) {
    if (const char* h = im.hist_keeps(fn.name, uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2] * cfg.block[0] * cfg.block[1] * cfg.block[2])) {
      ++im.hist_kept;
      ++im.stats.simulated;
      if (logging()) {
        im.last.kept = std::string("history: ") + h;
        std::fprintf(stderr, "host_gpu: %s stays in the simulator: history: %s\n", fn.name.c_str(), h);
      }
      return false;
    }
  }
  // Round 30 part I (patch 0108, vgpu/host_gpu_r30_simnames.hpp): a kernel VGPU_HOST_GPU_SIM_NAMES names stays in the simulator (a verify run's too).
  if (!forced && r30sn::keeps(im.r30sn_list, fn.name)) {
    ++im.r30sn_kept;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "named: VGPU_HOST_GPU_SIM_NAMES";
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: VGPU_HOST_GPU_SIM_NAMES\n", fn.name.c_str());
    }
    return false;
  }
  // Round 18 (patch 0036, docs/card-rule.md section 2): a small launch of a module whose card image was never needed stays in the simulator before the
  // verdict is made. The verdict reads the card's image of the module (extraction, decompression, analysis, the variables' relocation: 0.5 s of CPU on the
  // launching thread for PyTorch's modules on the RTX PRO 6000, every launch of which the size policy then kept). The test is the policy's own, on the
  // simulator's code of the kernel (its instructions counted twice, as the card's build may be longer, and its loop as the flow below finds it), so it
  // keeps only what the policy would keep after the verdict. With the module's card image not built no PTX record can be ahead (below). The history's
  // tally of loop-free work counts the simulator's instructions for these launches. VGPU_HOST_GPU_EARLY_POLICY=0: the verdict first, as before.
  if (im.early_policy && im.mode == Mode::Turbo && !forced && !im.verify && im.size_rules() && fn.sass && !im.module_cards.count(im.module_key(fn)) &&
      !im.eligible.count(std::make_pair(im.module_key(fn), fn.name))) {
    const uint64_t threads = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2] * cfg.block[0] * cfg.block[1] * cfg.block[2];
    const Impl::SimShape sh = im.sim_shape(fn);
    if (sh.known && !im.policy.admits(threads, 2 * sh.instrs, sh.loop) &&
        !im.r35st_floor_passes(fn.name, uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2])) {   // (patch 0146: VGPU_HOST_GPU_SIMFLOOR)
      if (im.hist_on) {
        if (!sh.loop) im.hist_loopfree_work += static_cast<double>(threads) * static_cast<double>(sh.instrs);
        im.hist_kernels[fn.name].loop = sh.loop;
      }
      ++im.policy_kept;
      ++im.policy_early;
      ++im.stats.simulated;
      im.early_kept_now = true;
      if (logging()) {
        im.last.kept = "policy: under VGPU_HOST_GPU_MIN_THREADS / VGPU_HOST_GPU_MIN_WORK";
        std::fprintf(stderr, "host_gpu: %s stays in the simulator: policy (%llu threads, %llu instructions in the simulator's code%s)\n", fn.name.c_str(),
                     static_cast<unsigned long long>(threads), static_cast<unsigned long long>(sh.instrs), sh.loop ? ", a loop" : "");
      }
      return false;
    }
    // Round 23 (docs/card-rows.md): nor while the bytes the launch would push keep it in the simulator whatever its verdict: the policy's cost test with
    // these bytes (fewer than the policy charges after the verdict, and the instructions counted twice) and PushRent both keep it. moe_ergo grouped's
    // k_swiglu: its module's card text was read (7 to 10 ms) for a launch that PushRent then kept, in a program of 0.044 s.
    if (sh.known && im.push_rent_on && !im.push_rent.bought && im.resident && im.keeping() && !im.card_ahead && im.policy.cost) {
      uint64_t pending = 0;
      for (const auto& [b, a] : im.res) pending += Impl::host_only_len(a);
      const uint64_t blocks0 = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2];
      const uint32_t tpb0 = cfg.block[0] * cfg.block[1] * cfg.block[2];
      if (pending && !policy_pays(blocks0, tpb0, 2 * sh.instrs, pending, im.start_sh != nullptr, im.costs) &&
          !im.push_rent.pays(pending, im.rates.move_per_s, static_sim_seconds(blocks0, tpb0, 2 * sh.instrs, im.costs))) {
        ++im.push_rent.kept_early;
        ++im.stats.simulated;
        if (logging()) {
          im.last.kept = "rent: the first push is not paid for yet (before the verdict)";
          std::fprintf(stderr, "host_gpu: %s stays in the simulator before its verdict: rent or buy (%.1f MiB to push at %.2f GB/s, %.3f s simulated so far)\n", fn.name.c_str(),
                       pending / 1048576.0, im.rates.move_per_s / 1e9, im.push_rent.spent);
        }
        return false;
      }
    }
    // Round 23 (patch 0050, docs/card-rows.md): the module's card image is made only once the simulator has spent on it what making it costs (ImageRent).
    if (sh.known && im.image_rent_on && !fn.sass->image.empty() &&
        !im.image_rent.buy(im.module_key(fn), fn.sass->image.size(), static_sim_seconds(uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2], cfg.block[0] * cfg.block[1] * cfg.block[2], sh.instrs, im.costs))) {
      if (im.hist_on) {
        if (!sh.loop) im.hist_loopfree_work += static_cast<double>(threads) * static_cast<double>(sh.instrs);
        im.hist_kernels[fn.name].loop = sh.loop;
      }
      im.rent_key = im.module_key(fn);
      ++im.stats.simulated;
      if (logging()) {
        im.last.kept = "rent: the module's card image is not paid for yet";
        std::fprintf(stderr, "host_gpu: %s stays in the simulator: its module's card image costs %.3f ms, %.3f ms simulated so far\n", fn.name.c_str(),
                     im.image_rent.cost(fn.sass->image.size()) * 1e3, im.image_rent.mods[im.module_key(fn)].spent * 1e3);
      }
      return false;
    }
  }
  const auto scan_t0 = std::chrono::steady_clock::now();
  r36nl::Span r36_e("eligible", &fn.name);   // (round 36 part R6, patch 0181)
  Impl::Decision dec = im.kernel_eligible(fn, cfg, args, mem);
  r36_e.end();
  if (logging()) im.log_scan_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - scan_t0).count();
  const char* const why = dec.why;
  const uint64_t static_instrs = dec.instrs;
  const bool runnable = dec.runnable, back_edge = dec.back_edge;
  const bool in_exact_set = dec.ok;   // (in turbo mode: admitted by its classes)
  if (im.hist_on) {
    const bool loop = dec.loop;   // (a real cycle in the flow: back_edge is true of every SASS kernel, which ends in a branch to itself)
    if (!loop) im.hist_loopfree_work += static_cast<double>(cfg.grid[0]) * cfg.grid[1] * cfg.grid[2] * cfg.block[0] * cfg.block[1] * cfg.block[2] * static_cast<double>(dec.instrs);
    im.hist_kernels[fn.name].loop = loop;
  }
  im.last.in_set = in_exact_set;
  im.last.threads_per_block = cfg.block[0] * cfg.block[1] * cfg.block[2];
  im.last.instrs = static_instrs;
  im.last.loop = dec.loop;
  const uint64_t blocks = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2];
  // (The driver is not started here, whatever the kernel: only a launch that has been decided to go to the card starts it, below, at await_start.)
  if (!in_exact_set && !(im.verify == 2 && runnable)) {
    if (dec.kind == Impl::Refused::Code) {
      ++im.stats.refused_kernel;
      ++(dec.rr == TurboRefusal::Never ? im.stats.refused_never : dec.rr == TurboRefusal::Off ? im.stats.refused_off : dec.rr == TurboRefusal::Atomics ? im.stats.refused_atomics : im.stats.refused_exact);
      im.r28route2_refused(fn.name);   // (round 28 part V, patch 0078: the card policy is ruled out for a program with a refused kernel)
    } else if (dec.kind == Impl::Refused::Image) {
      ++im.stats.refused_image;
    } else {
      ++im.stats.refused_launch;
    }
    im.r36tf_refused();   // (round 36 part T7, patch 0183)
    ++im.stats.simulated;
    if (logging()) {
      static const char* const kClassName[] = {"exact", "never", "off", "atomics"};
      im.last.kept = dec.kind == Impl::Refused::Code ? std::string("class ") + kClassName[static_cast<unsigned>(dec.rr)] :
                     dec.kind == Impl::Refused::Image ? std::string("image: ") + why : std::string("safety: ") + why;
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: %s\n", fn.name.c_str(), why);
    }
    return false;
  }
  // Round 17: a kernel of a PTX module the card's text of which records its stores. While the card holds chunks the simulator does not (a recorded launch
  // wrote them and no launch of the simulator's came since), keeping this launch pulls them back and pushes what it writes at the next card launch: it is sent
  // whatever its size (the policy's two tests are for launches that find the memory on the simulator's side).
  Impl::ModuleCard* pmc = nullptr;
  if (im.mode == Mode::Turbo && im.ptxcard_on)
    if (const auto mit = im.module_cards.find(im.module_key(fn)); mit != im.module_cards.end() && mit->second.is_ptx && mit->second.pc.ok) pmc = &mit->second;
  const bool ptx_recording = pmc && im.ptx_record && im.resident && !im.wmap_failed && !im.verify && !im.r28passthru_live() && (pmc->recorded || !im.r38sb_st.plain_modules);   // (round 28 part U: no write map in the state)
  im.r39sg_side();   // (round 39 part b, patch 0242)
  im.r28memtrack_card_side();   // (round 28 part P: chunks nobody touched while the simulator ran are the card's again, not pushed)
  bool ahead = false;
  if (ptx_recording && im.ptx_streak && im.card_ahead && !forced) {
    if (im.home_fast && im.r26_map_due.load(std::memory_order_relaxed)) {
      ahead = true;   // (patch 0064: queued recorded launches whose map is unread hold what they wrote: ahead without counting)
    } else {
      uint64_t card_only = 0;
      for (const auto& [b, a] : im.res) card_only += a.r.count(Where::Card);
      ahead = card_only != 0 || im.r26_map_due.load(std::memory_order_relaxed);
    }
    im.card_ahead = ahead;
  }
  // Round 12: the size policy. A small launch stays in the simulator before anything about the card is looked at (not asked of a sampled launch, nor of a verify run).
  if (im.mode == Mode::Turbo && !forced && !im.verify && im.size_rules() && !ahead &&
      !im.policy.admits(blocks * uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2], static_instrs, dec.loop) &&
      !im.r35st_floor_passes(fn.name, blocks)) {   // (patch 0146: VGPU_HOST_GPU_SIMFLOOR)
    ++im.policy_kept;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "policy: under VGPU_HOST_GPU_MIN_THREADS / VGPU_HOST_GPU_MIN_WORK";
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: policy (%llu threads, %llu instructions)\n", fn.name.c_str(),
                   static_cast<unsigned long long>(blocks * uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2]), static_cast<unsigned long long>(static_instrs));
    }
    return false;
  }
  // Turbo mode with VGPU_HOST_GPU_FIT=1 (the default): no performance rule is asked. The kernel passed the checks above and goes to the card when it fits
  // it (below); what the simulator would have taken is not looked for, nor the size of the launch, the start cost, the sample of its first blocks or
  // the bans of kernels the card path did not repay.
  const bool turbo = im.mode == Mode::Turbo;
  // Section 29: a program that has changed side often enough, at a cost, is judged by the size rules from here on (SideChanges).
  // (Round 12: with the policy on, its two tests stand in for the side-change rule, which hands the launch to the size rules and their samples.)
  const bool fit_send = turbo && im.fit && !forced && (im.policy.active() || !(im.side.paying() && !im.verify));
  if (turbo && im.fit && !forced && !fit_send && !im.side_said && logging()) {
    im.side_said = true;
    std::fprintf(stderr, "host_gpu: %llu changes of side moved %.1f MiB: the size rules decide from here on (section 29)\n", static_cast<unsigned long long>(im.side.changes), im.side.moved / 1048576.0);
  }
  // What the simulator took before for this kernel, else a lower bound from the code and the grid.
  std::optional<double> sim_s = forced ? std::optional<double>(*forced_sim_s) : fit_send ? std::optional<double>(0.0) : im.sim_times.predict(fn.name, blocks);
  if (!sim_s && im.static_estimate) sim_s = static_sim_seconds(blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], static_instrs, im.costs);
  if (!sim_s && im.verify) sim_s = 0;   // verifying: every launch runs on both, whatever the rule would say
  bool first_launch_rule = false;
  if (!sim_s && !im.verify && im.sim_times.samples(fn.name) == 0 && im.card_kernel_s.count(fn.name) == 0 && !im.first_launch_off) {
    // Nothing is known of this kernel: the conservative first-launch rule (host_gpu.hpp) may send this one launch to the card.
    uint64_t live = 0;
    for (const auto& r : mem.card_ranges(turbo && im.vmm)) live += r.second;
    const FirstLaunch fl{blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], static_instrs, back_edge, im.multiprocessors, live};
    if (first_launch_offload(fl, im.costs, im.start_sh != nullptr, im.eligible_sim_spent_s)) {
      sim_s = static_sim_seconds(blocks, fl.threads_per_block, static_instrs, im.costs);
      first_launch_rule = true;
    }
  }
  if (!sim_s) {   // the first launches of a kernel are the simulator's: they teach the estimate (VGPU_HOST_GPU_STATIC=1 is the exception, and is not sound)
    const char* const unsampled = im.consider_sample(fn, cfg, args, dec, blocks, mem);   // ... unless the time of its first blocks sends this one to the card (sample_plan, sample_decide)
    if (logging()) im.last.kept = unsampled ? std::string("size rule: no estimate, not sampled: ") + unsampled : std::string("size rule: no estimate, the sample kept it");
    ++im.stats.simulated;
    return false;
  }
  // (round 15: the list and its sums are the remembered ones while the memory manager's layout is the same; the table is synced with it only then)
  std::vector<std::pair<uint64_t, uint64_t>> ranges_now;
  if (!im.resident) ranges_now = mem.card_ranges(turbo && im.vmm);
  const LayoutCache* const lay = im.resident ? &im.synced_layout(mem, turbo && im.vmm) : nullptr;
  const bool keeping = lay && im.keeping();   // (round 15: chunks kept across the simulator's launches; they are judged below, once the launch is the card's)
  const std::vector<std::pair<uint64_t, uint64_t>>& ranges = lay ? lay->ranges : ranges_now;
  // Section 25: with address reservations held, the card backs each range and not the window up to the highest one (ranges inside a reservation sit far apart).
  const bool sparse_window = turbo && im.vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
  uint64_t total = 0, hi = 0;
  if (lay) {
    total = lay->total;
    hi = lay->hi;
  } else {
    for (const auto& r : ranges) {
      total += r.second;
      hi = std::max(hi, r.first + r.second);
    }
  }
  uint64_t push_bytes = total, card_only_bytes = 0;
  const bool steady = im.steady_now(&card_only_bytes);   // (round 26 part C: nothing changed since the last launch on the card)
  // Patch 0064: a launch that goes to the card whatever these sums say (turbo fit, sent because the card holds the memory, not verifying, not logging)
  // does not walk every allocation for them: they only feed the size rules and the log. (The push below walks the noted allocations.)
  const bool home_skip_sums = (im.home_fast && fit_send && ahead && !im.verify && !logging()) || im.r28launchq_skip_sums(fit_send);   // (round 28 part O)
  if (im.resident && !home_skip_sums) {   // only the chunks the simulator wrote since the card last had them; what the host reads later is paid when it reads
    push_bytes = 0;
    if (!steady)
    for (const auto& [b, a] : im.res) {
      push_bytes += Impl::host_only_len(a);
      card_only_bytes += Impl::card_only_len(a);
    }
  }
  Estimate e;
  e.sim_s = *sim_s;
  e.push_bytes = push_bytes;
  e.pull_bytes = im.resident ? 0 : total;   // write-through: an upper bound, only what changed is written back, but the card's copy is read in full
  if (const auto it = im.card_kernel_s.find(fn.name); it != im.card_kernel_s.end()) e.card_kernel_s = it->second;
  // Round 12, the policy's second test: the bytes this launch would push against the simulator's lower-bound time (policy_pays, vgpu/host_gpu.hpp).
  // (Round 17: a recorded PTX kernel is charged what its last card launch moved, not every tracked byte: ptx_hist.)
  const uint64_t policy_bytes = ptx_recording && keeping ? im.ptx_hist.charge(fn.name) : keeping ? std::max(push_bytes, total) : push_bytes;
  // Round 23 (patch 0050, docs/card-rows.md): a recorded PTX kernel's push is bought once the simulator has spent on the process what it costs (PushRent).
  if (fit_send && !im.verify && im.size_rules() && im.push_rent_on && ptx_recording && keeping && !ahead && push_bytes &&
      !im.push_rent.buy(push_bytes, im.rates.move_per_s, static_sim_seconds(blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], static_instrs, im.costs))) {
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "rent: the first push is not paid for yet";
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: rent or buy (%.1f MiB to push at %.2f GB/s, %.3f s simulated so far)\n", fn.name.c_str(), push_bytes / 1048576.0,
                   im.rates.move_per_s / 1e9, im.push_rent.spent);
    }
    return false;
  }
  if (fit_send && !im.verify && im.size_rules() && im.policy.cost && !ahead &&
      im.r34mp_policy_keeps(fn.name, blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], static_instrs, policy_bytes, push_bytes)) {   // (patch 0111: policy_pays, or (b) peer pricing; patch 0131: MULTIPOLICY's)
    ++im.policy_cost_kept;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "policy: the bytes to move cost more than the simulator's time";
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: policy (%.1f MiB to push, %llu instructions)\n", fn.name.c_str(), push_bytes / 1048576.0, static_cast<unsigned long long>(static_instrs));
    }
    return false;
  }
  if (keeping && !im.keeps.empty()) {
    // Round 15: the kept chunks that were not written since they were marked are the card's and the simulator's again, and are not pushed. Done after the
    // policy's cost test (which prices every tracked byte coming back, whatever is kept), so a launch that test keeps costs no pass over the pages.
    im.settle_keeps_for_launch();
    if (!home_skip_sums) {   // (patch 0064)
      push_bytes = card_only_bytes = 0;
      for (const auto& [b, a] : im.res) {
        push_bytes += Impl::host_only_len(a);
        card_only_bytes += Impl::card_only_len(a);
      }
      e.push_bytes = push_bytes;
    }
  }
  if (!forced && !im.verify && !fit_send && im.banned.count(fn.name)) {
    ++im.stats.refused_size;
    ++im.stats.simulated;
    if (logging()) im.last.kept = "size rule: the kernel is banned (a card launch of it did not pay)";
    return false;
  }
  const uint64_t kept_before = im.sim_times.samples(fn.name);   // this kernel's launches the simulator has run so far (start_share_launches, host_gpu.hpp)
  const bool by_size = forced || im.verify || fit_send || should_offload_with_start(e, im.costs, im.start_sh != nullptr, im.eligible_sim_spent_s, kept_before);
  // Round sp65: while the card holds chunks the simulator does not, keeping this launch would pull them back first, and sending it moves only what
  // the simulator holds alone (streak_offload). `ref_s` is what the simulator side was expected to cost: the bans below weigh the card path against it.
  bool streak = false;
  if (!by_size && im.resident && im.streak_rule && total <= im.max_bytes) {
    const StreakLaunch sl{e.sim_s, card_only_bytes, push_bytes, e.card_kernel_s};
    streak = streak_offload(sl, im.costs, im.start_sh != nullptr);
  }
  // Whichever rule sends it, a launch while the card holds chunks the simulator does not is weighed by the bans against the pull it saves too
  // (ban_reference_seconds, vgpu/host_gpu.hpp).
  const double ref_s = ban_reference_seconds(StreakLaunch{e.sim_s, card_only_bytes, push_bytes, e.card_kernel_s}, im.costs, im.resident && im.streak_rule);
  if ((!fit_send && total > im.max_bytes) || (!by_size && !streak)) {
    ++im.stats.refused_size;
    ++im.stats.simulated;
    if (logging())
      im.last.kept = total > im.max_bytes ? "size rule: live memory over VGPU_HOST_GPU_MAX_MIB"
                     : !should_offload(e, im.costs) ? "size rule: the estimate does not beat the card path" : "size rule: the estimate does not repay the driver start";
    if (logging()) std::fprintf(stderr, "host_gpu: %s stays in the simulator (sim %.3f ms, card path %.3f ms%s, %.1f MiB, %.1f MiB only on the card)\n", fn.name.c_str(), e.sim_s * 1e3, card_path_seconds(e, im.costs) * 1e3, im.start_sh ? "" : " without the driver start", total / 1048576.0, card_only_bytes / 1048576.0);
    return false;
  }

  // Which rule buys the driver start (VGPU_HOST_GPU_LOG): said once, by the launch that starts it.
  if (!im.start_sh && !im.start_failed && logging()) {
    Estimate cold = e;
    cold.start_s = std::max(im.costs.start_cost_s, 0.0);
    std::fprintf(stderr, "host_gpu: %s starts the driver: %s (sim %.3f ms, card path with the start %.3f ms, %.3f s of eligible launches simulated so far, %llu of this kernel)\n",
                 fn.name.c_str(), forced ? "sampled" : im.verify ? "verify" : first_launch_rule ? "first-launch rule" : "size rule", e.sim_s * 1e3,
                 card_path_seconds(cold, im.costs) * 1e3, im.eligible_sim_spent_s, static_cast<unsigned long long>(kept_before));
  }
  // The card path. Anything that goes wrong before the kernel has run leaves the simulator's memory as it was.
  const bool was_started = im.start_ready;
  if (!im.await_start()) {   // the driver is unusable (said once on stderr): this launch and all later ones are the simulator's
    ++im.stats.simulated;
    return false;
  }
  if (turbo && !was_started && im.host_sm != im.want_sm) {
    // Turbo mode with its performance rules on decided on the images for the simulated profile's architecture; the card is another one, so the verdicts
    // were made again when it came up (await_start), and this launch is decided afresh by them.
    dec = im.kernel_eligible(fn, cfg, args, mem);
    if (!dec.ok) {
      ++(dec.kind == Impl::Refused::Image ? im.stats.refused_image : dec.kind == Impl::Refused::Code ? im.stats.refused_kernel : im.stats.refused_launch);
      ++im.stats.simulated;
      if (logging()) {
        im.last.kept = dec.kind == Impl::Refused::Image ? std::string("image: ") + dec.why : std::string("card verdict: ") + dec.why;
        std::fprintf(stderr, "host_gpu: %s stays in the simulator: %s\n", fn.name.c_str(), dec.why);
      }
      return false;
    }
  }
  // Round 28 part S (patch 0075, docs/cold-r28.md): the kernel's card module is compiled on a worker; until it is there the simulator runs the launch.
  if (im.r28cold_on && turbo)
    if (const r28cold::Answer cold = im.r28cold_ready(fn, forced || im.verify != 0, static_sim_seconds(blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], static_instrs, im.costs), ahead || card_only_bytes != 0); cold == r28cold::Answer::Wait || cold == r28cold::Answer::Failed) {
      ++im.stats.simulated;
      if (logging()) {
        im.last.kept = cold == r28cold::Answer::Wait ? "cold: the card's module is being compiled" : "image: the driver did not load the card's image";
        std::fprintf(stderr, "host_gpu: %s stays in the simulator: %s\n", fn.name.c_str(), im.last.kept.c_str());
      }
      return false;
    }
  // (round 36 part V, patch 0158: what the helper cannot do for the program, the driver's printf, a trap's report, the program's own memory: its own driver)
  if (r36h_remote() && (dec.printf || (dec.trap && !r36hl_on()) || dec.host_args) && !g_r36h->leave("kernel")) {
    ++im.stats.simulated;
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  im.api.cuCtxSetCurrent(im.ctx);
  const uint64_t base = mem.va_base();
  // The launch does not fit the card: it stays in the simulator, and the mode goes on (a launch the card refuses ends it).
  const auto fit_refuse = [&](FitRefusal why_not) {
    if (why_not == FitRefusal::Memory && !im.spread_active()) im.r38nt_refused(sparse_window || hi <= base ? total : hi - base);   // (patch 0227)
    ++im.stats.refused_fit;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = std::string("fit: ") + fit_refusal_text(why_not);
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: does not fit the card: %s\n", fn.name.c_str(), fit_refusal_text(why_not));
    }
    return false;
  };
  if (turbo && (im.spread_active() || im.r38br_big())) return fit_refuse(FitRefusal::Memory);   // (round 26: the window is spread over several cards, docs/card-big-r26.md)
  if (turbo && !sparse_window && hi > base && im.limits.memory_total && hi - base > im.limits.memory_total) return fit_refuse(FitRefusal::Memory);
  if (sparse_window && im.limits.memory_total && total > im.limits.memory_total) return fit_refuse(FitRefusal::Memory);
  bool backed = true;
  if (sparse_window && lay && im.home_fast && im.home_backed_syncs == lay->syncs + 1) {
    // (patch 0064: every range of this layout was backed by an earlier launch; the backing only grows)
  } else if (sparse_window) {
    for (const auto& [rb, rs] : ranges)
      if (rb < base || !im.ensure_range(rb, rb + rs)) { backed = false; break; }
    if (backed && lay) im.home_backed_syncs = lay->syncs + 1;
  } else {
    backed = !(hi && (hi < base || !im.ensure_mapped(hi)));
  }
  if (!backed) {   // (no device allocation, as in a zero-copy program: nothing to back)
    if (logging()) std::fprintf(stderr, "host_gpu: %s: could not back the simulator's window up to 0x%llx on the card\n", fn.name.c_str(), static_cast<unsigned long long>(hi));
    ++im.stats.failed;
    ++im.stats.simulated;
    return false;
  }
  r36nl::Span r36_f("function_for", &fn.name);   // (round 36 part R6, patch 0181)
  CUfunction f = im.function_for(fn);
  r36_f.end();
  if (!f) {
    if (logging()) std::fprintf(stderr, "host_gpu: %s: the real driver did not load the module or find the kernel\n", fn.name.c_str());
    ++im.stats.failed;
    ++im.stats.simulated;
    return false;
  }
  // Round 17: the card's table of the module's variables, as the simulator has them now (they are where the module's load put them unless one was rebound).
  if (const auto mit = im.module_cards.find(im.module_key(fn)); mit != im.module_cards.end() && mit->second.tab && !im.sync_ptx_table(mit->second)) {
    ++im.pcs.no_symbol;
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = "safety: a module variable's address is not known for this launch";
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: a module variable's address is not known for this launch\n", fn.name.c_str());
    }
    return false;
  }
  // Round 28 part T (patch 0076, docs/fusion-r28.md): a ggml-cuda fused kernel launched with its output on its input runs on a copy of that input made
  // on the card (r28fusion_copy, below); one that cannot have the copy stays in the simulator, which makes its own.
  if (const char* const r28f_why = im.r28fusion_begin(fn, cfg, args)) {
    ++im.stats.simulated;
    if (logging()) {
      im.last.kept = r28f_why;
      std::fprintf(stderr, "host_gpu: %s stays in the simulator: %s\n", fn.name.c_str(), r28f_why);
    }
    return false;
  }
  if (turbo) {   // the card's own limits, against this launch's shape and this kernel's registers and shared memory
    r36nl::Span r36_a("card_fit", &fn.name);   // (round 36 part R6, patch 0181)
    const FitRefusal fr = fits_card(im.limits, im.attrs_of(f), cfg.grid.data(), cfg.block.data(), cfg.shared_bytes, sparse_window ? im.backed_bytes() : hi > base ? hi - base : 0);
    r36_a.end();
    if (fr != FitRefusal::None) return fit_refuse(fr);
    if (cfg.shared_bytes > 48 * 1024 && im.api.cuFuncSetAttribute(f, kFuncAttrMaxDynamicShared, static_cast<int>(cfg.shared_bytes))) return fit_refuse(FitRefusal::SharedAttribute);
    if (cfg.cooperative) {
      int per_sm = 0;
      if (!im.limits.cooperative || !im.api.cuLaunchCooperativeKernel || !im.api.cuOccupancyMaxActiveBlocksPerMultiprocessor ||
          im.api.cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, f, static_cast<int>(cfg.block[0] * cfg.block[1] * cfg.block[2]), cfg.shared_bytes) ||
          !coop_fits(blocks, static_cast<uint32_t>(std::max(per_sm, 0)), im.host_mp))
        return fit_refuse(FitRefusal::Cooperative);
    }
    if (dec.host_args && !im.pin_host_maps(mem)) return fit_refuse(FitRefusal::HostMemory);
  }
  r36nl::Span r36_p("push", &fn.name);   // (round 36 part R6, patch 0181)
  const uint64_t pushed_before = im.stats.pushed_bytes;
  const double r29r3_t0 = im.r29r3_push_begin();   // (round 29 part A, patch 0091: the first push of each allocation is a one-time cost)
  bool card_only_data = false;   // chunks only the card holds, from earlier launches: lost if the card fails now
  // (patch 0064: asked only when something fails, instead of counted on every launch; queued launches whose map is unread may hold some)
  const auto card_holds_data = [&] {
    if (im.r26_map_due.load(std::memory_order_relaxed) || im.inflight) return true;
    for (const auto& [b, a] : im.res)
      if (a.r.count(Where::Card) > 0) return true;
    return false;
  };
  im.home_touched.clear();
  if (im.resident) {
    // Patch 0064: the allocations noted since the last push (home_push_list), the ones with nothing to push skipped (card_prepare would change nothing).
    for (Res* ap : im.home_push_list()) {
      Res& a = *ap;
      if (a.r.count(Where::Host) == 0) continue;
      im.home_touched.push_back(&a);
      const uint64_t r29r3_before = im.stats.pushed_bytes;
      for (const auto& [first, count] : chunk_runs(a.r.host_chunks()))
        for (uint64_t c = first; c < first + count;) {
          const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
          const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
          if (!im.push_range(mem, a.base + off, bytes)) {
            im.push_finish();
            im.dead = true;
            ++im.stats.failed;
            ++im.stats.simulated;
            card_only_data = card_holds_data();   // (patch 0064)
            if (card_only_data) throw Error(Err::Internal, "host_gpu: copying to the card failed while it holds data the simulator does not");
            im.reset_for_simulator();
            return false;
          }
          im.stats.pushed_bytes += bytes;
          c += n_chunks;
        }
      im.r29r3_alloc_pushed(a.base, im.stats.pushed_bytes - r29r3_before);
      a.r.card_prepare();   // the pushed chunks are Both now
    }
    if (!im.push_finish()) {   // (round 23: the last pinned blocks; a failure is the copy's, as above)
      im.dead = true;
      ++im.stats.failed;
      ++im.stats.simulated;
      card_only_data = card_holds_data();   // (patch 0064)
      if (card_only_data) throw Error(Err::Internal, "host_gpu: copying to the card failed while it holds data the simulator does not");
      im.reset_for_simulator();
      return false;
    }
  } else {
    for (const auto& [rb, rs] : ranges)
      for (uint64_t at = 0; at < rs;) {
        const uint64_t n = std::min<uint64_t>(rs - at, 32ull << 20);
        if (!im.push_range(mem, rb + at, n)) { im.push_finish(); im.dead = true; ++im.stats.failed; ++im.stats.simulated; return false; }
        im.stats.pushed_bytes += n;
        at += n;
      }
    if (!im.push_finish()) { im.dead = true; ++im.stats.failed; ++im.stats.simulated; return false; }
  }
  im.r29r3_push_end(r29r3_t0, im.stats.pushed_bytes - pushed_before);
  im.r39sg_returned();   // (round 39 part b, patch 0242)
  r36_p.end();
  // The module's constant banks with __constant__ variables, from the window, which holds the simulator's bytes now (module_card).
  if (const auto mc = im.module_cards.find(im.module_key(fn)); mc != im.module_cards.end())
    for (const Impl::BankCopy& b : mc->second.copies)
      if (im.api.cuMemcpyDtoD(b.card, b.sim_va, b.size)) {
        im.dead = true;
        ++im.stats.failed;
        ++im.stats.simulated;
        card_only_data = card_holds_data();   // (patch 0064)
        if (card_only_data) throw Error(Err::Internal, "host_gpu: copying a constant bank on the card failed while it holds data the simulator does not");
        if (im.resident) im.reset_for_simulator();
        return false;
      }
  // A kernel that prints: what the program printed before the launch is out before the card's lines, which the driver prints at the synchronisation below.
  if (dec.printf) std::fflush(stdout);
  if (cfg.shared_bytes > 48 * 1024) im.api.cuFuncSetAttribute(f, kFuncAttrMaxDynamicShared, static_cast<int>(cfg.shared_bytes));
  // (patch 0064: the driver reads the arguments' bytes during the call and keeps nothing of them, so they are passed from `args` without a copy)
  std::vector<void*>& params = im.home_params;
  params.clear();
  for (const auto& a : args) params.push_back(const_cast<uint8_t*>(a.data()));
  std::vector<std::vector<uint8_t>> host_before;   // a verify run: the mapped host memory as the simulator will run on it, which the card changes in place
  if (im.verify && dec.host_args)
    for (const auto& [base, len] : im.pinned) host_before.emplace_back(reinterpret_cast<uint8_t*>(base), reinterpret_cast<uint8_t*>(base) + len);
  const auto k0 = std::chrono::steady_clock::now();
  // Several simulated devices (g_runtimes > 1; the usual one-device program never takes this path): the launch is queued and not waited for, so that the cards of
  // different devices run at the same time. Not with a kernel that prints (the driver prints at the synchronisation), not in a verify run or with the write-through
  // path (they read the card's memory straight after), and not with the performance rules (VGPU_HOST_GPU_FIT=0), which time the card path.
  // Round 26 (patch 0062): with one device too, unless the kernel is given mapped host memory (r26g::queue_launch; VGPU_HOST_GPU_BATCH=0 as before).
  // (round 29 part C, VGPU_HOST_GPU_THIN=1: a kernel that can print is queued too; the driver prints its lines at the next synchronisation, as CUDA does)
  const bool queue = r26g::queue_launch({im.r26_batch, turbo, fit_send, im.resident, im.verify != 0, dec.printf && !im.r29thin_print_queued(), dec.host_args, g_runtimes.load(std::memory_order_relaxed) > 1});
  im.watchdog.arm(fn.name);
  r36nl::Span r36_c("driver_launch", &fn.name);
  CUresult r = im.r28fusion_copy(params);   // (patch 0076: the overlapped input's copy, queued ahead of the kernel)
  if (r36h_remote()) g_r36h->next_launch(&args, !im.resident || !card_holds_data(), dec.trap);   // (round 36 part V, patch 0158: what a launch lost with the helper needs)
  if (!r) r = cfg.cooperative ? im.api.cuLaunchCooperativeKernel(f, cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], cfg.shared_bytes, nullptr, params.data())
                               : cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} ? im.r39tm_launch(f, cfg, params.data())   // (patch 0246)
                               : im.api.cuLaunchKernel(f, cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], cfg.shared_bytes, nullptr, params.data(), nullptr);
  r36_c.end();
  if (!r && !queue) r = im.api.cuCtxSynchronize();
  if (!queue || r) im.watchdog.disarm();
  if (queue && !r) {   // (the watchdog stays armed until settle: a queued kernel that never ends is still caught)
    im.inflight = true;
    im.inflight_kernel = fn.name;
  }
  const double kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
  if (r) {   // a failed kernel poisons the context (an illegal address): the mode ends, the simulator takes this launch
    im.dead = true;
    ++im.stats.failed;
    ++im.stats.simulated;
    // A kernel that can assert or trap (section 20), and the card says it did (710 CUDA_ERROR_ASSERT after the driver printed the assertion text to stderr, 719
    // CUDA_ERROR_LAUNCH_FAILED for a trap) [measured, A10G]: the program's own failure, which the card has already had and the simulator may not reproduce on the
    // data it holds. The launch fails with the error the simulator gives for the same event (Err::DeviceAssert, Err::Trap: 710 and 719 to the program, the context
    // dead after it), whether or not the card holds data the simulator lacks: a real GPU loses it the same way.
    if (dec.trap && (r == kCudaErrorAssert || r == kCudaErrorLaunchFailure)) {
      if (im.resident) im.discard_card_data();
      if (!quiet()) std::fprintf(stderr, "host_gpu: %s %s on the card (error %d); the launch fails as it does in the simulator\n", fn.name.c_str(), r == kCudaErrorAssert ? "asserted" : "trapped", r);
      if (r == kCudaErrorAssert) throw Error(Err::DeviceAssert, "device-side assertion failed in " + fn.name + " on the card (VGPU_HOST_GPU=turbo; the card printed the assertion text above)");
      throw Error(Err::Trap, "kernel " + fn.name + " trapped on the card (VGPU_HOST_GPU=turbo)");
    }
    if (im.resident) {
      card_only_data = card_holds_data();   // (patch 0064)
      if (card_only_data) throw Error(Err::Internal, "host_gpu: " + fn.name + " failed on the card, which holds data from earlier launches that the simulator does not, so the simulator cannot take the launch over and the process ends. "
                         "In turbo mode this is the price of sending every launch: VGPU_HOST_GPU_FIT=0 (the size rules) or VGPU_HOST_GPU_TURBO_OFF=<class> keeps such a kernel in the simulator "
                         "(docs/perf-design/12-host-gpu-turbo.md section 15, known limits)");
      im.reset_for_simulator();
    }
    if (!quiet()) std::fprintf(stderr, "host_gpu: %s failed on the card (error %d); mode off, the simulator runs it\n", fn.name.c_str(), r);
    if (!quiet() && vgpu::hostgpu::r36fw::on())   // (round 36 part C7, patch 0192)
      std::fprintf(stderr, "host_gpu: that launch: grid %u %u %u, block %u %u %u, dynamic shared %llu, static shared %u, %zu parameters\n", cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2],
                   static_cast<unsigned long long>(cfg.shared_bytes), im.attrs_of(f).static_shared, params.size());
    im.hist_note_fault(fn.name, r);
    return false;
  }
  im.last.card_s = kernel_s;
  im.r26_note(fn, cfg, f, args, queue, dec.trap, dec.printf, dec.host_args);   // (round 26: queued launches counted, a graph replay's launches noted)
  im.r28passthru_note(fn, f, queue, dec.printf, dec.trap, dec.host_args);   // (round 28 part U)
  ++im.stats.card_runs;
  im.side.on_card(im.stats.pushed_bytes - pushed_before);
  im.r32allback_check();   // (round 32 part C)
  // (the seconds of the card path, for the machine-readable summary: whatever way this function is left from here on)
  struct CardTime {
    Stats& st;
    std::chrono::steady_clock::time_point from;
    ~CardTime() { st.card_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); }
  } card_time{im.stats, t0};
  bool launch_recorded = false, deferred_map = false;
  uint64_t launch_written = 0;
  im.r29v_begin(args, mem);   // (round 29 part B, patch 0092: a verify run with VGPU_HOST_GPU_VERIFY_NARROW, the launch's own allocations)
  if (im.resident) {   // the kernel may have written any live chunk: every one is the card's now ...
    // ... unless its module records its stores (round 17): then the chunks the write map names are the card's, and the others are as they were (on both sides).
    if (const auto mit = im.module_cards.find(im.module_key(fn)); mit != im.module_cards.end() && mit->second.recorded && !im.verify && !queue && !im.r28passthru_live()) {
      const auto m0 = std::chrono::steady_clock::now();
      launch_recorded = im.read_wmap(&launch_written);
      im.pcs.map_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
      if (launch_recorded) {
        ++im.pcs.launches;
        im.ptx_hist.note(fn.name, ptx_charged_push(im.stats.pushed_bytes - pushed_before, &im.ptx_first_push_done), launch_written);   // (round 23)
        if (im.ptx_check && ++im.ptx_check_n % im.ptx_check_every == 0) im.check_wmap(fn.name);
      }
    } else if (queue && im.r26_batch && mit != im.module_cards.end() && mit->second.recorded && !im.verify && !im.r28passthru_live()) {
      launch_recorded = deferred_map = im.r26_defer_map();   // (round 26: the map is read at settle, with the next queued launches' marks)
    }
    std::vector<uint64_t> newly;
    if (deferred_map && im.home_fast) {
      // (patch 0064: a queued recorded launch changes no chunk's state now; only the allocations its push made Both can have a new slot)
      for (Res* ap : im.home_touched) {
        Res& a = *ap;
        const bool was = a.slot->load(std::memory_order_relaxed) > 0;
        im.update_slot(a);
        if (!was) newly.push_back(a.base);
      }
    } else if (!launch_recorded && !steady && im.r28launchq_marks(newly)) {
      // (round 28 part O, patch 0071: the allocations that changed since the last mark, when they are all known; the others are the card's already)
    } else {
      if (!steady || !im.steady_now(nullptr))   // (round 26 part C: unchanged since the last launch, every chunk the card's already)
      for (auto& [b, a] : im.res) {
        const bool was = a.slot->load(std::memory_order_relaxed) > 0;
        if (!launch_recorded && !im.r29v_keeps(a)) a.r.card_launched();   // (patch 0092: a narrow verify run leaves the others as they were)
        im.update_slot(a);
        if (!was) newly.push_back(a.base);
      }
    }
    mem.card_void_lookups(newly);
    im.steady_hits += steady;
    if (!launch_recorded && !steady && !im.r28launchq_listed) {
      im.steady_mark();
      im.r28launchq_full_marked();   // (round 28 part O)
    }
    im.card_ahead = launch_recorded;
    if (ahead) ++im.pcs.streak;
  }
  if (im.verify) {   // keep the card's bytes; the simulator runs the launch next and note_simulated compares
    if (logging()) std::fprintf(stderr, "host_gpu: %s on the card (verify): kernel %.3f ms\n", fn.name.c_str(), kernel_s * 1e3);
    im.pending.reset();   // (not `= {}`: reset keeps sp67's per-range buffers across launches)
    im.pending.active = true;
    im.pending.in_exact_set = in_exact_set;
    im.pending.kernel = fn.name;
    const std::vector<std::pair<uint64_t, uint64_t>>& vranges = im.r29v_active ? im.r29v_pick(ranges) : ranges;   // (patch 0092: the launch's own allocations)
    im.pending.ranges = vranges;
    im.pending.card.resize(vranges.size());
    for (size_t i = 0; i < vranges.size(); ++i) {
      const auto [rb, rs] = vranges[i];
      std::vector<uint8_t>& to = im.pending.card[i];
      to.resize(rs);   // (the buffer of the last launch's range i: no new memory when the ranges did not grow)
      for (uint64_t at = 0; at < rs; at += (32ull << 20))
        if (im.api.cuMemcpyDtoH(to.data() + at, rb + at, std::min<uint64_t>(rs - at, 32ull << 20))) { im.pending.reset(); return false; }
    }
    size_t held = 0;
    for (const auto& [base, len] : im.pinned) {   // (the card's bytes of the host memory are compared too; the simulator then gets its own)
      if (held == host_before.size()) break;
      uint8_t* const h = reinterpret_cast<uint8_t*>(base);
      im.pending.ranges.emplace_back(base, len);
      im.pending.card.emplace_back(h, h + len);
      std::memcpy(h, host_before[held++].data(), len);
    }
    im.verify_card_ran = true;
    ++im.stats.simulated;
    return false;
  }
  if (im.resident) {   // nothing comes back now: the simulator's memory is stale where the card wrote, and the gate pulls it when it is read
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool first_card_launch = im.card_kernel_s.count(fn.name) == 0;
    if (!fit_send && !first_card_launch && offload_ends(im.slow_launches[fn.name], offload_paid_off(total_s, ref_s), im.costs)) {
      im.banned.insert(fn.name);
      if (logging()) std::fprintf(stderr, "host_gpu: %s took %.3f ms on the card path against an estimate of %.3f ms in the simulator: offloading it ends\n", fn.name.c_str(), total_s * 1e3, ref_s * 1e3);
    }
    if (!fit_send && im.traffic.record(fn.name, push_bytes, total, total_s, ref_s, !first_card_launch) && im.banned.insert(fn.name).second && logging())
      std::fprintf(stderr, "host_gpu: %s pushed %.1f MiB of %.1f MiB live on each of its last %u launches: offloading it ends (traffic)\n", fn.name.c_str(),
                   push_bytes / 1048576.0, total / 1048576.0, kTrafficLaunches);
    im.card_kernel_s[fn.name] = im.keep_card_time(fn.name, kernel_s, first_card_launch, e.sim_s);
    im.hist_note_card(fn.name, kernel_s);
    ++im.stats.offloaded;
    im.sim_times.note_offload(fn.name);
    if (first_launch_rule && logging()) std::fprintf(stderr, "host_gpu: %s: first launch decided by the static rule (loop, %llu blocks)\n", fn.name.c_str(), static_cast<unsigned long long>(blocks));
    if (forced && logging()) std::fprintf(stderr, "host_gpu: %s: sent by the time of its first blocks (%.3f s in the simulator, at least)\n", fn.name.c_str(), *forced_sim_s);
    if (streak) {
      ++im.stats.streak_sent;
      im.stats.streak_card_only_bytes += card_only_bytes;
      if (logging())
        std::fprintf(stderr, "host_gpu: %s: sent because the card holds the memory (sim %.3f ms + %.2f MiB to pull back, against %.3f ms on the card path)\n", fn.name.c_str(),
                     e.sim_s * 1e3, card_only_bytes / 1048576.0, total_s * 1e3);
    }
    if (logging())
      std::fprintf(stderr, "host_gpu: %s on the card (resident): kernel %.3f ms, total %.3f ms (sim estimate %.3f ms), %.2f MiB pushed%s\n", fn.name.c_str(), kernel_s * 1e3,
                   total_s * 1e3, e.sim_s * 1e3, (im.stats.pushed_bytes - pushed_before) / 1048576.0,
                   launch_recorded ? (", " + std::to_string(launch_written >> 10) + " KiB written" + (ahead ? " (streak)" : "")).c_str() : "");
    return true;
  }
  // Back into the simulator: only the 64 KiB chunks whose bytes differ.
  std::vector<uint8_t>& buf = im.push_buf;
  std::vector<uint8_t>& sim_bytes = im.sim_buf;
  for (const auto& [rb, rs] : ranges)
    for (uint64_t at = 0; at < rs;) {
      const uint64_t n = std::min<uint64_t>(rs - at, 32ull << 20);
      buf.resize(n);
      sim_bytes.resize(n);
      if (im.api.cuMemcpyDtoH(buf.data(), rb + at, n)) {
        // The kernel has run: the simulator can no longer run it again on its own memory, which is half written back.
        im.dead = true;
        throw Error(Err::Internal, "host_gpu: reading the card's memory back failed after the kernel ran");
      }
      im.stats.pulled_bytes += n;
      mem.read(rb + at, sim_bytes.data(), n);
      for (uint64_t c = 0; c < n; c += kChunkSize) {
        const uint64_t m = std::min<uint64_t>(kChunkSize, n - c);
        if (std::memcmp(buf.data() + c, sim_bytes.data() + c, m) != 0) mem.write(rb + at + c, buf.data() + c, m);
      }
      at += n;
    }
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // The first launch of a kernel on the card also pays the module's load: not held against the estimate.
  if (!fit_send && im.card_kernel_s.count(fn.name) && offload_ends(im.slow_launches[fn.name], offload_paid_off(total_s, e.sim_s), im.costs)) {
    im.banned.insert(fn.name);
    if (logging()) std::fprintf(stderr, "host_gpu: %s took %.3f ms on the card path against an estimate of %.3f ms in the simulator: offloading it ends\n", fn.name.c_str(), total_s * 1e3, e.sim_s * 1e3);
  }
  im.card_kernel_s[fn.name] = im.keep_card_time(fn.name, kernel_s, !im.card_kernel_s.count(fn.name), e.sim_s);
  im.hist_note_card(fn.name, kernel_s);
  ++im.stats.offloaded;
  im.sim_times.note_offload(fn.name);
  if (logging())
    std::fprintf(stderr, "host_gpu: %s on the card: kernel %.3f ms, total %.3f ms (sim estimate %.3f ms), %.1f MiB each way\n", fn.name.c_str(), kernel_s * 1e3,
                 total_s * 1e3, e.sim_s * 1e3, total / 1048576.0);
  return true;
}


// ---- a sampled launch (vgpu/host_gpu.hpp "The first blocks of a launch, timed") ---------------------------------------------------------

// Called by launch() for a launch that goes to the simulator because nothing is known of its kernel (mu held): leaves a hint for sample_plan.
// Not once the driver has been started: the process is forked for a sample, and a process that holds the real driver's context is not forked
// (the first-launch and history rules, which then find the start paid, are what is left).
// Since Round sp76 that is the rule of VGPU_HOST_GPU_SAMPLE_STARTED=0 only: with the driver up the launch is sampled as before the start, held
// against a card path with no start in it (sample_allowed, vgpu/host_gpu.hpp; what makes the fork safe is in sample_plan and sample_copy_begin).
const char* Runtime::Impl::consider_sample(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, const Decision& dec,
                                            uint64_t blocks, MemoryManager& mem) {
  // (what keeps a launch from being sampled before the rule is asked: said for the kernel's first two launches, as the rule's own refusals are)
  const auto early = [&](const char* why) {
    if (logging() && nosample_said[fn.name]++ < 2)
      std::fprintf(stderr, "host_gpu_nosample: kernel=%s blocks=%llu threads_per_block=%u instrs=%llu loop=%d reason=%s\n", fn.name.c_str(), static_cast<unsigned long long>(blocks),
                   cfg.block[0] * cfg.block[1] * cfg.block[2], static_cast<unsigned long long>(dec.instrs), dec.loop ? 1 : 0, why);
    return why;
  };
  if (sample_mode == SampleMode::Off) return early("sampling is off");
  if (verify || !dec.ok) return early("not a candidate");
  if (!sample_allowed(start_sh != nullptr, start_ready, start_failed, sample_started)) return early("the driver has been started");
  const bool driver_up = start_ready;
  if (banned.count(fn.name)) return early("the kernel is banned");
  uint64_t live = 0;
  for (const auto& r : mem.card_ranges(mode == Mode::Turbo && vmm)) live += r.second;
  if (live > max_bytes) return early("live memory over VGPU_HOST_GPU_MAX_MIB");
  const double card_path_s = sample_card_path_seconds(live, costs, driver_up);
  SampleCandidate c;
  c.driver_up = driver_up;
  c.blocks = blocks;
  c.loop = dec.loop;
  c.live_bytes = live;
  c.whole_s = sim_times.peek(fn.name, blocks);
  c.age_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_loaded).count();
  c.spent_s = sample_spent_s;
  c.expected_s = std::max(sample_dearest_s, kSampleCostGuessSeconds + kSampleSecondsPerLiveByte * static_cast<double>(live));
  c.threads = blocks * cfg.block[0] * cfg.block[1] * cfg.block[2];
  c.big_threads = big_threads;
  c.static_s = static_sim_seconds(blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], dec.instrs, costs);
  c.followed = dec.probe != nullptr && sample_mode != SampleMode::Whole;
  c.bounded = sample_block && sample_mode != SampleMode::Whole;   // (`whole` is the rule of sp60b: no small grid is sampled)
  if (c.followed) {   // the turns of the followed loops as the launch's arguments bound them (an immediate bound, or a parameter's word)
    const sass::CubinKernel* k = nullptr;
    if (fn.sass)
      if (const auto kit = fn.sass->kernel_index.find(fn.name); kit != fn.sass->kernel_index.end() && kit->second < fn.sass->cubin.kernels.size())
        k = &fn.sass->cubin.kernels[kit->second];
    for (unsigned i = 0; i < dec.probe->count; ++i) {
      const exec::ProbeLoop& l = dec.probe->loops[i];
      std::optional<int64_t> b;
      if (l.bound.kind == exec::ProbeOperand::Imm) b = static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(l.bound.imm)));
      if (l.bound.kind == exec::ProbeOperand::CBank && l.bound.reg == 0 && k && k->params.size() == args.size())
        for (size_t p = 0; p < k->params.size(); ++p) {
          const uint64_t at = k->param_base + k->params[p].offset;
          const uint64_t off = static_cast<uint64_t>(l.bound.imm);
          if (off < at || off + 4 > at + args[p].size()) continue;
          uint32_t v = 0;
          std::memcpy(&v, args[p].data() + (off - at), 4);
          b = l.is_unsigned ? static_cast<int64_t>(v) : static_cast<int64_t>(static_cast<int32_t>(v));
          break;
        }
      if (b) c.bound_turns = std::max(c.bound_turns, bound_turns(*b, l.step));
    }
  }
  const bool affordable = c.loop && (sample_floor_estimate(c) >= sample_floor(c) || sample_big_launch(c) || sample_affordable(c.age_s, c.spent_s, sample_expected_seconds(c)));
  if (sample_mode != SampleMode::On && sample_mode != SampleMode::Whole) {   // (log, always: neither the loop, nor the floor, nor the process's age is asked)
    c.age_s = 1e18;
    c.loop = true;
  }
  if (const NoSample why = sample_refusal(c, costs, card_path_s); why != NoSample::None) {
    if (logging() && nosample_said[fn.name]++ < 2)
      std::fprintf(stderr, "host_gpu_nosample: kernel=%s blocks=%llu threads_per_block=%u instrs=%llu loop=%d followed=%d bound_turns=%.0f live_bytes=%llu static_s=%.6f floor_s=%.6f whole_s=%.6f age_s=%.6f reason=%s\n",
                   fn.name.c_str(), static_cast<unsigned long long>(blocks), cfg.block[0] * cfg.block[1] * cfg.block[2], static_cast<unsigned long long>(dec.instrs), dec.loop ? 1 : 0,
                   c.followed ? 1 : 0, c.bound_turns, static_cast<unsigned long long>(live), sample_static_estimate(c), sample_floor(c), c.whole_s.value_or(-1), c.age_s, no_sample_text(why));
    return no_sample_text(why);
  }
  SampleHint h;
  h.affordable = affordable;
  h.set = true;
  h.blocks = blocks;
  h.live = live;
  h.instrs = dec.instrs;
  h.threads_per_block = cfg.block[0] * cfg.block[1] * cfg.block[2];
  h.back_edge = dec.back_edge;
  h.loop = dec.loop;
  h.static_s = c.static_s;
  h.samples = sim_times.samples(fn.name);
  h.age_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_loaded).count();
  h.inside = sample_inside(c);
  h.bounded = sample_block && !h.inside;
  h.small = sample_bounded_small(c);
  if (h.small) h.need_s = sample_need_seconds(live, live, costs, driver_up);
  h.bound_turns = c.bound_turns;
  if (h.inside) h.probe = *dec.probe;
  t_sample_hint = h;
  return nullptr;
}

bool Runtime::sample_plan(const ptx::EntryFn&, SamplePlan* plan) {
  if (!t_sample_hint.set) return false;
  {
    // Whether the process may be forked is asked again here, at the fork, under the lock that guards the start (sample_allowed: until Round
    // sp76, and with VGPU_HOST_GPU_SAMPLE_STARTED=0, never once the start has begun).
    std::lock_guard<GateLock> g(impl_->mu);
    if (!sample_allowed(impl_->start_sh != nullptr, impl_->start_ready, impl_->start_failed, impl_->sample_started)) {
      t_sample_hint = {};
      return false;
    }
    // With the driver up: what only the card holds comes back before the fork, so the copy has the launch's input and no reason to call the driver.
    if (impl_->start_ready) {
      const auto t0 = std::chrono::steady_clock::now();
      const uint64_t pulled = impl_->pull_for_copy();
      if (logging() && pulled)
        std::fprintf(stderr, "host_gpu: %.2f MiB only the card held pulled before a sample (%.3f ms)\n", pulled / 1048576.0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
  }
  const bool inside = t_sample_hint.inside;
  const bool small = t_sample_hint.small;   // bounded whole blocks of a small grid (Round sp75)
  plan->limit = inside ? inblock_blocks(t_sample_hint.blocks) : small ? bounded_blocks(t_sample_hint.blocks) : sample_blocks(t_sample_hint.blocks);
  plan->stride = inside ? inblock_stride(t_sample_hint.blocks) : small ? bounded_stride(t_sample_hint.blocks) : sample_stride(t_sample_hint.blocks);
  plan->budget_s = inside ? kInBlockBudgetSeconds : kSampleBudgetSeconds;
  plan->timeout_s = small ? bounded_timeout_seconds(t_sample_hint.live) : sample_timeout_seconds(t_sample_hint.live);
  if (t_sample_hint.bounded) {
    plan->block_limit_s = kSampleBlockSeconds;
    plan->block_cap_s = small ? kSampleBlockCapSeconds : kSampleBlockSeconds;
    plan->need_s = small ? t_sample_hint.need_s : 0;
  }
  plan->probe = inside ? &t_sample_hint.probe : nullptr;
  return plan->limit != 0;
}

// (round 36 part L, patch 0161: VGPU_HOST_GPU_HOSTMEMO)
bool Runtime::r36_host_only() const {
  std::lock_guard<GateLock> g(impl_->mu);
  return impl_->mode == Mode::Turbo && !impl_->verify && impl_->r36rt_host_only();
}

bool Runtime::driver_start_begun() const {
  std::lock_guard<GateLock> g(impl_->mu);
  return impl_->start_sh != nullptr;
}

// In the copy (one thread, its own memory): no lock is taken, for a lock another thread of the process held when it was forked is held for ever
// here. An odd generation says that such a thread was changing the gate's table at that moment.
bool Runtime::sample_copy_begin() {
  Impl& im = *impl_;
  if (im.mu.generation() & 1) return false;
  for (auto& [b, a] : im.res) {
    if (a.slot->load(std::memory_order_relaxed) == 0) continue;
    if (a.r.count(Where::Card) != 0) return false;   // (a launch of another thread went to the card between the pull and the fork)
    a.r.sim_launch();
    im.update_slot(a);
  }
  return true;
}

bool Runtime::sample_decide(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                            const SampleRun& run) {
  Impl& im = *impl_;
  const SampleHint hint = t_sample_hint;
  t_sample_hint = {};
  if (!hint.set) return false;
  std::lock_guard<GateLock> g(im.mu);
  im.launch_syms = nullptr;   // (round 17: a sampled launch does not say its module's variables; a module that needs them stays in the simulator)
  ++im.stats.sampled;
  if (run.driver_started_at_fork) ++im.stats.sample_after_driver;
  im.stats.sample_seconds += run.wall_s;
  im.sample_spent_s += run.wall_s;
  im.sample_dearest_s = std::max(im.sample_dearest_s, run.wall_s);
  if (!run.answered) ++im.stats.sample_timeouts;
  // The measure is of each sampled block's second run (the first pays what the launch pays once).
  Sample smp;
  smp.timed = run.answered ? run.part.next : 0;
  smp.total = hint.blocks;
  smp.threads = std::max(1u, run.part.threads);
  smp.seconds = smp.timed ? std::max(run.part.timed_s, 1e-9) : 0;
  std::optional<double> whole;
  if (!hint.inside) {
    whole = sampled_launch_seconds(smp);
  } else if (run.answered) {   // progress inside the blocks: the blocks read, the measured turn (Round sp61)
    std::vector<exec::BlockReading> read(run.part.readings, run.part.readings + std::min<uint64_t>(run.part.next, exec::LaunchPart::kReadings));
    whole = inblock_launch_seconds(read, run.part.measure, hint.blocks, smp.threads);
  }
  // What the card would have to be sent: the chunks it does not hold (all of the live memory before its first launch).
  uint64_t live = 0, push = 0;
  const auto ranges = mem.card_ranges(im.mode == Mode::Turbo && im.vmm);
  for (const auto& r : ranges) live += r.second;
  push = live;
  if (im.resident && im.start_ready) {
    im.sync_tracking(mem, ranges);
    push = 0;
    for (const auto& [b, a] : im.res)
      for (uint64_t c : a.r.host_chunks()) push += Impl::chunk_len(a, c);
  }
  std::optional<double> card_kernel;
  if (const auto it = im.card_kernel_s.find(fn.name); it != im.card_kernel_s.end()) card_kernel = it->second;
  const bool want = whole && sampled_offload(*whole, push, live, im.costs, im.start_sh != nullptr, card_kernel);
  LastSample& l = t_last_sample;
  l = {};
  l.set = true;
  l.hint = hint;
  l.sample = smp;
  l.ran = run.part.next;   // (a copy that did not answer: how it ended, see sample_in_copy)
  l.first_block_s = run.part.first_block_s;
  l.wall_s = run.wall_s;
  l.fork_s = run.fork_s;
  l.estimate_s = whole.value_or(0);
  l.answered = run.answered;
  l.would_send = want;
  l.part = run.part;
  if (logging())   // (said at the decision, before the launch runs: host_gpu_sample comes when the simulator has finished it)
    std::fprintf(stderr, "host_gpu: %s sampled%s%s: answered=%d ran=%llu%s estimate %.3f ms against a card path of %.3f ms %s: %s\n", fn.name.c_str(), hint.inside ? " inside its blocks" : "",
                 run.driver_started_at_fork ? " with the driver up" : "",
                 run.answered ? 1 : 0, static_cast<unsigned long long>(run.part.next), run.part.unfinished ? " (the last block stopped at the limit: at least)" : "", whole.value_or(0) * 1e3,
                 card_path_seconds(sampled_estimate(whole.value_or(0), push, live, im.costs, im.start_sh != nullptr, card_kernel), im.costs) * 1e3,
                 im.start_sh ? "without a start" : "with the start", want ? "sent" : "kept");
  if (logging() && !want)
    im.last.kept = !run.answered ? "size rule: no estimate, the sampling copy did not answer" : !whole ? "size rule: no estimate, the sample gave none"
                                                                                               : "size rule: the sampled estimate does not repay the card path and the driver start";
  if (im.sample_mode == Impl::SampleMode::Log || !want || im.dead) return false;
  const double sim_s = *whole;
  if (!im.launch(fn, cfg, args, mem, &sim_s)) {   // the card could not (said by launch()): the simulator runs the launch
    if (logging() && im.last.kept.empty()) im.last.kept = "failed on the card (sent by its sample)";
    return false;
  }
  ++im.stats.sample_sent;
  if (im.stats.simulated) --im.stats.simulated;   // (counted when the launch was first left to the simulator)
  im.sim_times.record_extrapolated(fn.name, hint.blocks, sim_s);
  if (logging())
    std::fprintf(stderr,
                 "host_gpu_sample: kernel=%s blocks=%llu threads_per_block=%u instrs=%llu back_edge=%d loop=%d whole_samples=%u live_bytes=%llu static_s=%.6f age_s=%.6f affordable=%d answered=1 ran=%llu first_block_s=%.6f timed_s=%.6f cost_s=%.6f fork_s=%.6f threads=%u estimate_s=%.6f would_send=1 launch_s=-1%s\n",
                 fn.name.c_str(), static_cast<unsigned long long>(hint.blocks), hint.threads_per_block, static_cast<unsigned long long>(hint.instrs), hint.back_edge ? 1 : 0, hint.loop ? 1 : 0,
                 hint.samples, static_cast<unsigned long long>(hint.live), hint.static_s, hint.age_s, hint.affordable ? 1 : 0, static_cast<unsigned long long>(run.part.next),
                 run.part.first_block_s, smp.seconds, run.wall_s, run.fork_s, smp.threads, sim_s, inside_fields(hint, run.part).c_str());
  t_last_sample = {};
  return true;
}

#include "host_gpu_r26_graph.inc"   // (round 26, docs/card-graph-r26.md: CUDA graphs built on the card)
#include "host_gpu_r28_prefill.inc"   // (round 28 part AA, patch 0083: a device-to-host copy answered by the card)
#include "host_gpu_r38_smallbig.inc"  // (round 38 part S, patch 0229: VGPU_HOST_GPU_PINREAD)
#include "host_gpu_r38_prefill.inc"   // (round 38 part C, patch 0219: graphs in segments, registered buffers)
#include "host_gpu_r29_thin.inc"   // (round 29 part C, patch 0093: copies into memory the card holds, on the card)
#include "host_gpu_r30_load.inc"   // (round 30 part E, patch 0104: a weight load straight to the card, read by several threads)

}  // namespace vgpu::hostgpu

namespace vgpu::hostgpu {
// Whether turbo mode will actually run: the shim keeps every image of a fatbin only then, so that a mode that ends up off (a diagnostic that needs the simulator, a bad value,
// a WSL host with FIT=1) copies nothing. The same checks as Runtime::for_device, without its messages.
bool turbo_selected() {
  static const bool on = [] {
    if (mode_from_text(std::getenv("VGPU_HOST_GPU")) != Mode::Turbo || !enterprise_turbo_allowed()) return false;   // (enterprise hook)
    for (const char* v : kIncompatibleVars)
      if (diagnostic_switched_on(v, std::getenv(v))) return false;
    bool fit = true;
    if (!parse_fit(std::getenv("VGPU_HOST_GPU_FIT"), &fit)) return false;
    ClassMask off = 0;
    bool printf_off = false, assert_off = false;
    if (!parse_turbo_off(std::getenv("VGPU_HOST_GPU_TURBO_OFF"), &off, nullptr, &printf_off, &assert_off)) return false;
    if (fit) {
      std::string ver;
      const char* vp = std::getenv("VGPU_HOST_GPU_PROC_VERSION");
      if (FILE* f = std::fopen(vp && *vp ? vp : "/proc/version", "r")) {
        char b[512];
        const size_t n = std::fread(b, 1, sizeof b - 1, f);
        ver.assign(b, n);
        std::fclose(f);
      }
      if (host_is_wsl(ver, !(vp && *vp) && access("/dev/dxg", F_OK) == 0)) return false;
    }
    return true;
  }();
  return on;
}
}  // namespace vgpu::hostgpu
