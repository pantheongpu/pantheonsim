// A kernel on one device reaching another device's memory through the DRIVER API, from PTX text, so it needs no nvcc
// (nvidia/tests/e2e/peer_kernel.cu is the runtime-API form and is skipped where nvcc is missing; pantheonsim #787, D7).
// Two h100 devices (VGPU_DEVICE_COUNT=2).
//   group_ok_       cuCtxEnablePeerAccess, then a kernel on device 1 sums, stores into and atomically adds to device 0's memory.
//   group_without_  the same read without enabling peer access: the kernel faults (CUDA_ERROR_ILLEGAL_ADDRESS), as on a card.
//   group_disabled_ enabled and disabled again: the same fault.
//   group_vmm_enabled_ / group_vmm_noenable_
//                   a physical allocation made on device 1 (cuMemCreate), mapped, cuMemSetAccess for device 0 only; a kernel on
//                   device 0 reads it, with peer access enabled (device 0 to 1) and without. CUDA's documentation has the
//                   cuMemSetAccess grant make the memory reachable from the granted device; what the simulator does without
//                   cuCtxEnablePeerAccess is printed, and is the open question on #787 (the test accepts either answer).
// One process per group (a fault ends the context): the filter argument picks the group.
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vtest.hpp"

namespace {

const char* kPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry sum_k(.param .u64 in, .param .u32 n, .param .u64 out)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [in];
  ld.param.u32 %r1, [n];
  ld.param.u64 %rd2, [out];
  mov.u32 %r2, 0;
  mov.u32 %r3, 0;
LOOP:
  setp.ge.u32 %p1, %r3, %r1;
  @%p1 bra DONE;
  ld.global.u32 %r4, [%rd1];
  add.u32 %r2, %r2, %r4;
  add.u64 %rd1, %rd1, 4;
  add.u32 %r3, %r3, 1;
  bra LOOP;
DONE:
  st.global.u32 [%rd2], %r2;
  ret;
}
.visible .entry write_k(.param .u64 buf, .param .u64 counter)
{
  .reg .b32 %r<5>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [buf];
  ld.param.u64 %rd2, [counter];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd3, %r1, 4;
  add.u64 %rd4, %rd1, %rd3;
  mad.lo.u32 %r2, %r1, 3, 1;
  st.global.u32 [%rd4], %r2;
  atom.global.add.u32 %r3, [%rd2], 1;
  ret;
}
)";

constexpr uint32_t kN = 1000;      // words summed
constexpr uint32_t kThreads = 32;  // threads of the store/atomic kernel

struct Dev {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  CUmodule mod = nullptr;
  CUfunction sum = nullptr, wr = nullptr;
  void init(int ordinal) {
    cuDeviceGet(&dev, ordinal);
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);
    cuModuleLoadData(&mod, kPtx);
    cuModuleGetFunction(&sum, mod, "sum_k");
    cuModuleGetFunction(&wr, mod, "write_k");
  }
};

struct Pair {
  Dev d0, d1;
  Pair() {
    cuInit(0);
    int n = 0;
    cuDeviceGetCount(&n);
    if (n < 2) throw vtest::Failure("needs two devices (VGPU_DEVICE_COUNT=2)");
    d0.init(0);
    d1.init(1);
  }
  // sum_k on `d` over `in`, result into `out` (memory of d's own device); the launch's own result, then the sync's.
  CUresult run_sum(Dev& d, CUdeviceptr in, CUdeviceptr out) {
    cuCtxSetCurrent(d.ctx);
    uint32_t n = kN;
    void* params[] = {&in, &n, &out};
    if (CUresult rc = cuLaunchKernel(d.sum, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr); rc != CUDA_SUCCESS) return rc;
    return cuCtxSynchronize();
  }
};

void fill(Pair& p, CUdeviceptr dst) {   // dst: memory of device 0 (current context switched to it)
  cuCtxSetCurrent(p.d0.ctx);
  std::vector<uint32_t> h(kN);
  for (uint32_t i = 0; i < kN; ++i) h[i] = i;
  cuMemcpyHtoD(dst, h.data(), kN * 4);
}

uint32_t read_word(Dev& d, CUdeviceptr p, uint32_t idx = 0) {
  cuCtxSetCurrent(d.ctx);
  uint32_t v = 0xdeadbeef;
  cuMemcpyDtoH(&v, p + idx * 4, 4);
  return v;
}

constexpr uint32_t kSum = kN * (kN - 1) / 2;   // 499500

// Device 0's buffer, counter and error word; device 1's result word.
struct Bufs {
  CUdeviceptr buf = 0, counter = 0, res1 = 0;
  Bufs(Pair& p) {
    cuCtxSetCurrent(p.d0.ctx);
    cuMemAlloc(&buf, kN * 4);
    cuMemAlloc(&counter, 4);
    cuMemsetD32(counter, 0, 1);
    cuCtxSetCurrent(p.d1.ctx);
    cuMemAlloc(&res1, 4);
    cuMemsetD32(res1, 0, 1);
    fill(p, buf);
  }
};

}  // namespace

VTEST(group_ok_can_access_peer_and_enable) {
  Pair p;
  int can = 0;
  VCHECK_EQ(cuDeviceCanAccessPeer(&can, p.d1.dev, p.d0.dev), CUDA_SUCCESS);
  VCHECK_EQ(can, 1);
  cuCtxSetCurrent(p.d1.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d0.ctx, 0), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d0.ctx, 0), CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED);
  VCHECK_EQ(cuCtxDisablePeerAccess(p.d0.ctx), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxDisablePeerAccess(p.d0.ctx), CUDA_ERROR_PEER_ACCESS_NOT_ENABLED);
}

VTEST(group_ok_kernel_reads_writes_and_adds_through_cuCtxEnablePeerAccess) {
  Pair p;
  Bufs b(p);
  cuCtxSetCurrent(p.d1.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d0.ctx, 0), CUDA_SUCCESS);
  VCHECK_EQ(p.run_sum(p.d1, b.buf, b.res1), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d1, b.res1), kSum);
  // A store and an atomic from device 1 into device 0's memory.
  CUdeviceptr buf = b.buf, counter = b.counter;
  void* params[] = {&buf, &counter};
  cuCtxSetCurrent(p.d1.ctx);
  VCHECK_EQ(cuLaunchKernel(p.d1.wr, 1, 1, 1, kThreads, 1, 1, 0, nullptr, params, nullptr), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, b.counter), kThreads);
  for (uint32_t i = 0; i < kThreads; ++i) VCHECK_EQ(read_word(p.d0, b.buf, i), 3 * i + 1);
  VCHECK_EQ(read_word(p.d0, b.buf, kThreads), kThreads);   // the word after the stores is untouched
}

VTEST(group_without_the_read_faults_without_peer_access) {
  Pair p;
  Bufs b(p);
  VCHECK_EQ(p.run_sum(p.d1, b.buf, b.res1), CUDA_ERROR_ILLEGAL_ADDRESS);
}

VTEST(group_disabled_the_read_faults_after_peer_access_is_disabled) {
  Pair p;
  Bufs b(p);
  cuCtxSetCurrent(p.d1.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d0.ctx, 0), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxDisablePeerAccess(p.d0.ctx), CUDA_SUCCESS);
  VCHECK_EQ(p.run_sum(p.d1, b.buf, b.res1), CUDA_ERROR_ILLEGAL_ADDRESS);
}

namespace {

// A 2 MiB physical allocation on device 1, mapped into a range reserved with device 1's context current (so it sits in
// device 1's address window), filled with 0..kN-1 by device 1 and then granted to device 0 only. Returns the mapping's
// address; the kernel under test runs on device 0.
CUdeviceptr vmm_on_device1(Pair& p, size_t* size_out) {
  CUmemAllocationProp prop;
  std::memset(&prop, 0, sizeof prop);
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 1;
  size_t gran = 0;
  cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  cuCtxSetCurrent(p.d1.ctx);
  CUmemGenericAllocationHandle h = 0;
  if (cuMemCreate(&h, gran, &prop, 0) != CUDA_SUCCESS) throw vtest::Failure("cuMemCreate on device 1 failed");
  CUdeviceptr va = 0;
  if (cuMemAddressReserve(&va, gran, 0, 0, 0) != CUDA_SUCCESS) throw vtest::Failure("cuMemAddressReserve failed");
  if (cuMemMap(va, gran, 0, h, 0) != CUDA_SUCCESS) throw vtest::Failure("cuMemMap failed");
  CUmemAccessDesc both[2];
  std::memset(both, 0, sizeof both);
  for (int i = 0; i < 2; ++i) {
    both[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    both[i].location.id = i;
    both[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  if (cuMemSetAccess(va, gran, both, 2) != CUDA_SUCCESS) throw vtest::Failure("cuMemSetAccess (both) failed");
  std::vector<uint32_t> h32(kN);
  for (uint32_t i = 0; i < kN; ++i) h32[i] = i;
  if (cuMemcpyHtoD(va, h32.data(), kN * 4) != CUDA_SUCCESS) throw vtest::Failure("filling the mapping failed");
  // Now device 0 only.
  if (cuMemSetAccess(va, gran, both, 1) != CUDA_SUCCESS) throw vtest::Failure("cuMemSetAccess (device 0) failed");
  *size_out = gran;
  return va;
}

}  // namespace

VTEST(group_vmm_enabled_device0_reads_device1_mapping_with_peer_access) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran);
  cuCtxSetCurrent(p.d0.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d1.ctx, 0), CUDA_SUCCESS);
  CUdeviceptr res0 = 0;
  cuMemAlloc(&res0, 4);
  cuMemsetD32(res0, 0, 1);
  const CUresult rc = p.run_sum(p.d0, va, res0);
  std::printf("NOTE vmm, peer access enabled: kernel on device 0 reads device 1's mapping: rc=%d sum=%u\n", (int)rc,
              rc == CUDA_SUCCESS ? read_word(p.d0, res0) : 0u);
  VCHECK_EQ(rc, CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kSum);
}

VTEST(group_vmm_noenable_device0_reads_device1_mapping_without_peer_access) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran);
  cuCtxSetCurrent(p.d0.ctx);
  CUdeviceptr res0 = 0;
  cuMemAlloc(&res0, 4);
  cuMemsetD32(res0, 0, 1);
  const CUresult rc = p.run_sum(p.d0, va, res0);
  std::printf("NOTE vmm, peer access NOT enabled: kernel on device 0 reads device 1's mapping: rc=%d (0 success, 700 illegal address)\n",
              (int)rc);
  VCHECK(rc == CUDA_SUCCESS || rc == CUDA_ERROR_ILLEGAL_ADDRESS);
  if (rc == CUDA_SUCCESS) VCHECK_EQ(read_word(p.d0, res0), kSum);
}

VTEST_MAIN
