// Round 37 part G (patch 0201, docs/fwspeed-r37.md): JAX, TensorFlow and CuPy under VGPU_HOST_GPU_FRAMEWORKS=1, faster. On with that switch only;
// VGPU_HOST_GPU_FWSPEED=0 takes all of it out, or names the parts to keep, a list of:
//   spin    XLA's delay kernel (is_delay_kernel, below) is queued on the card and not waited for, as the driver does it. The program sets the flag it
//           spins on after its launch returned: a launch that is waited for runs into the kernel's own time limit (8 s in the simulator, 0.12 s on the card).
//   stamp   an event that can be timed is recorded on the card too, and cuEventElapsedTime of two such events is the card driver's answer for them.
//           XLA's autotuner times its candidates that way.
//   zero    a pull of a large range first asks the card which 64 KiB chunks are zero in every byte; those the simulator holds as zero already are not copied.
//   first   a program of theirs with no record starts as VGPU_HOST_GPU_TORCHFIRST starts a PyTorch one (patches 0176 and 0183: the same rule and admission).
//   adjoint a cuBLAS product of real matrices with CUBLAS_OP_C (TensorFlow's batched products) goes to the card as the same product with CUBLAS_OP_T.
//   copy    the driver API's copies into and inside device memory (cuMemcpyHtoD, cuMemcpyDtoD: XLA's and TensorFlow's) are made on the card when it holds
//           the memory, as the runtime API's are (patch 0093, VGPU_HOST_GPU_THIN).
//   fill    a fill of memory the card holds is made on the card (patch 0185's part `fill`, VGPU_HOST_GPU_CARDMEM, without its other parts).
//   solver  cusolverDnSpotrf, Dpotrf (CuPy's Cholesky) and the real cusolverDnXsyevd (its eigh) are offered to the card's cuSOLVER as cusolverDnXpotrf and
//           cusolverDnXsyevBatched are.
//   tf32    a program of theirs has VGPU_HOST_GPU_LIBS_SAME_TF32 (patch 0114): TensorFlow's reduced-precision products are the card library's at any size.
//   wheels  cuBLAS is also looked for in the wheel beside TensorFlow or JAX, after the usual places: a machine without a CUDA toolkit has it only there.
//   plan    a cuFFT call made on the card no longer lists every element's offset on the host first.
//   graph   a cuDNN plan replayed inside a CUDA graph is queued behind the launches as one outside a graph is, and its convolution is prepared once.
// No driver and no runtime in this header (tests/unit/test_turbo_fwspeed_r37.cpp).
#pragma once

#include <link.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_frameworks.hpp"

namespace vgpu::hostgpu::r37fw {

struct Parts {
  bool spin = false, stamp = false, zero = false, graph = false, first = false, adjoint = false, copy = false, fill = false, solver = false, plan = false, tf32 = false, wheels = false;
  bool any() const { return spin || stamp || zero || graph || first || adjoint || copy || fill || solver || plan || tf32 || wheels; }
};
inline Parts parse(bool frameworks, const char* v) {
  if (!frameworks) return {};
  if (!v || !*v || !std::strcmp(v, "1") || !std::strcmp(v, "all")) return {true, true, true, true, true, true, true, true, true, true, true, true};
  const std::string list = std::string(",") + v + ",";
  const auto has = [&](const char* n) { return list.find(std::string(",") + n + ",") != std::string::npos; };
  return {has("spin"), has("stamp"), has("zero"), has("graph"), has("first"), has("adjoint"), has("copy"), has("fill"), has("solver"), has("plan"), has("tf32"), has("wheels")};
}
inline Parts parts_with(const char* (*get)(const char*)) { return parse(r36fw::on(get), r28_env_with("VGPU_HOST_GPU_FWSPEED", get)); }
inline const Parts& parts() {
  static const Parts p = parse(r36fw::on(), r28_env("VGPU_HOST_GPU_FWSPEED"));
  return p;
}

// The file name of a mapped object is TensorFlow's, JAX's or CuPy's own library.
inline bool is_framework(const char* path) {
  if (!path) return false;
  const char* s = std::strrchr(path, '/');
  s = s ? s + 1 : path;
  return !std::strcmp(s, "libtensorflow_framework.so.2") || !std::strcmp(s, "xla_cuda_plugin.so") || (!std::strncmp(s, "_jax.", 5) && std::strstr(path, "/jaxlib/")) ||
         (!std::strncmp(s, "runtime.", 8) && std::strstr(path, "/cupy_backends/cuda/api/"));
}
inline bool framework_loaded() {
  return ::dl_iterate_phdr([](dl_phdr_info* i, size_t, void*) { return is_framework(i->dlpi_name) ? 1 : 0; }, nullptr) != 0;
}

// stream_executor::gpu::(anonymous)::DelayKernel(volatile GpuSemaphoreState*, GpuSemaphoreState), as JAX's and TensorFlow's wheels have it.
inline constexpr const char* kDelayKernel = "_ZN15stream_executor3gpu12_GLOBAL__N_111DelayKernelEPVNS_17GpuSemaphoreStateES2_";

// XLA's delay kernel and nothing else: its mangled name in full, one thread, its two parameters (a pointer and a small enumeration), the pointer inside host
// memory the program mapped (`spans`: base and length), and a loop in its code. A program's own kernel that spins on a flag is none.
inline bool is_delay_kernel(const std::string& name, const uint32_t* grid, const uint32_t* block, const std::vector<std::vector<uint8_t>>& args, bool loop,
                            const std::vector<std::pair<uint64_t, uint64_t>>& spans) {
  if (name != kDelayKernel || !loop || args.size() != 2 || args[0].size() != 8 || args[1].empty() || args[1].size() > 4) return false;
  for (int i = 0; i < 3; ++i)
    if (grid[i] != 1 || block[i] != 1) return false;
  uint64_t p = 0;
  std::memcpy(&p, args[0].data(), 8);
  for (const auto& [base, len] : spans)
    if (p >= base && len >= args[1].size() && p - base <= len - args[1].size()) return true;
  return false;
}

inline constexpr uint64_t kChunk = 64 * 1024;            // (the coherence unit, host_gpu_resident.hpp)
inline constexpr uint64_t kScanMin = 64ull << 20;        // the smallest range worth asking the card about

// A chunk of the simulator's memory (MemoryManager::card_chunk_ptrs) that is zero without being read: never touched, or the tag of a chunk set to 0 as a whole.
inline bool zero_chunk(const uint8_t* p) { return reinterpret_cast<uintptr_t>(p) <= 1; }

// Which runs of chunks a pull must copy: every chunk but the ones the card found zero (`card[c]` == 0) that are zero in the simulator too (`host_zero[c]`).
inline std::vector<std::pair<uint64_t, uint64_t>> copy_runs(const std::vector<uint8_t>& card, const std::vector<uint8_t>& host_zero) {
  std::vector<std::pair<uint64_t, uint64_t>> runs;
  for (uint64_t c = 0; c < card.size(); ++c) {
    if (!card[c] && c < host_zero.size() && host_zero[c]) continue;
    if (!runs.empty() && runs.back().first + runs.back().second == c) ++runs.back().second;
    else runs.emplace_back(c, 1);
  }
  return runs;
}

// One block of 256 threads a chunk: each ORs its 256 bytes, and one that saw a bit sets the chunk's byte of the map (all the same value).
inline constexpr const char* kZeroScanPtx = R"VGPUPTX(
.version 7.0
.target sm_60
.address_size 64
.visible .entry vgpu_zero_scan(.param .u64 src, .param .u64 map)
{
  .reg .b32 %r<16>; .reg .b64 %d<12>; .reg .pred %p<3>;
  ld.param.u64 %d1, [src]; ld.param.u64 %d2, [map];
  cvta.to.global.u64 %d1, %d1; cvta.to.global.u64 %d2, %d2;
  mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;
  cvt.u64.u32 %d3, %r1; shl.b64 %d4, %d3, 16; add.s64 %d5, %d1, %d4;
  mul.wide.u32 %d6, %r2, 16; add.s64 %d7, %d5, %d6;
  mov.u32 %r3, 0; mov.u32 %r4, 0;
loop:
  ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%d7];
  or.b32 %r3, %r3, %r5; or.b32 %r3, %r3, %r6; or.b32 %r3, %r3, %r7; or.b32 %r3, %r3, %r8;
  add.s64 %d7, %d7, 4096; add.u32 %r4, %r4, 1;
  setp.lt.u32 %p1, %r4, 16;
  @%p1 bra loop;
  setp.eq.u32 %p2, %r3, 0;
  @%p2 bra done;
  add.s64 %d8, %d2, %d3; mov.u32 %r9, 1; st.global.u8 [%d8], %r9;
done:
  ret;
}
)VGPUPTX";

}  // namespace vgpu::hostgpu::r37fw
