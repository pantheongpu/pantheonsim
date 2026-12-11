// A kernel on one device reaching another device's memory through the DRIVER API, from PTX text, so it needs no nvcc
// (nvidia/tests/e2e/peer_kernel.cu is the runtime-API form and is skipped where nvcc is missing; pantheonsim #787, D7).
// Two h100 devices (VGPU_DEVICE_COUNT=2).
//   group_ok_       cuCtxEnablePeerAccess, then a kernel on device 1 sums, stores into and atomically adds to device 0's memory.
//   group_without_  the same read without enabling peer access: the kernel faults (CUDA_ERROR_ILLEGAL_ADDRESS), as on a card.
//   group_disabled_ enabled and disabled again: the same fault.
//   group_vmm_*     a physical allocation made on device 1 (cuMemCreate), mapped, cuMemSetAccess per device (access is per location,
//                   from the CUDA driver API documentation): a grant to device 0 makes the mapping reachable from its kernel with or
//                   without cuCtxEnablePeerAccess; a mapping only device 1 was granted faults a device 0 kernel (illegal address);
//                   read-only for device 0 faults its store; a mapping both devices were granted behaves as before (regression);
//                   cuMemGetAccess answers per location. Documented behaviour, not measured on a card.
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

enum class Grant { kBothRW, kDevice0Only, kDevice1Only, kDevice0Read };

// A 2 MiB physical allocation on device 1, mapped into a range reserved with device 1's context current (so it sits in
// device 1's address window), filled with 0..kN-1 by device 1 and then granted as `g` says. Returns the mapping's address; the
// kernel under test runs on device 0. Per the CUDA driver API documentation a cuMemSetAccess call sets the flags "for each
// location specified in desc", so a device that is to lose access is named with PROT_NONE.
CUdeviceptr vmm_on_device1(Pair& p, size_t* size_out, Grant g) {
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
  auto set = [&](CUmemAccess_flags f0, CUmemAccess_flags f1) {
    CUmemAccessDesc d[2];
    std::memset(d, 0, sizeof d);
    for (int i = 0; i < 2; ++i) {
      d[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      d[i].location.id = i;
      d[i].flags = i == 0 ? f0 : f1;
    }
    return cuMemSetAccess(va, gran, d, 2);
  };
  if (set(CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ACCESS_FLAGS_PROT_READWRITE) != CUDA_SUCCESS)
    throw vtest::Failure("cuMemSetAccess (both) failed");
  std::vector<uint32_t> h32(kN);
  for (uint32_t i = 0; i < kN; ++i) h32[i] = i;
  if (cuMemcpyHtoD(va, h32.data(), kN * 4) != CUDA_SUCCESS) throw vtest::Failure("filling the mapping failed");
  CUresult rc = CUDA_SUCCESS;
  switch (g) {
    case Grant::kBothRW: break;
    case Grant::kDevice0Only: rc = set(CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ACCESS_FLAGS_PROT_NONE); break;
    case Grant::kDevice1Only: rc = set(CU_MEM_ACCESS_FLAGS_PROT_NONE, CU_MEM_ACCESS_FLAGS_PROT_READWRITE); break;
    case Grant::kDevice0Read: rc = set(CU_MEM_ACCESS_FLAGS_PROT_READ, CU_MEM_ACCESS_FLAGS_PROT_READWRITE); break;
  }
  if (rc != CUDA_SUCCESS) throw vtest::Failure("the final cuMemSetAccess failed");
  *size_out = gran;
  return va;
}

CUdeviceptr result_word_on_device0(Pair& p) {
  cuCtxSetCurrent(p.d0.ctx);
  CUdeviceptr r = 0;
  cuMemAlloc(&r, 4);
  cuMemsetD32(r, 0, 1);
  return r;
}

}  // namespace

// Granted to device 0 only, peer access enabled: device 0 reads it.
VTEST(group_vmm_enabled_device0_reads_device1_mapping_with_peer_access) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice0Only);
  cuCtxSetCurrent(p.d0.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d1.ctx, 0), CUDA_SUCCESS);
  const CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kSum);
}

// The grant is what makes the mapping reachable from device 0 (CUDA programming guide, virtual memory management): no
// cuCtxEnablePeerAccess. Documented, not measured on a card.
VTEST(group_vmm_noenable_device0_reads_device1_mapping_granted_without_peer_access) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice0Only);
  const CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kSum);
}

// The failing scenario of #787: only device 1 was granted, so device 0's kernel faults, with peer access enabled and without.
VTEST(group_vmm_ungranted_enabled_device0_faults_when_only_device1_was_granted) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice1Only);
  cuCtxSetCurrent(p.d0.ctx);
  VCHECK_EQ(cuCtxEnablePeerAccess(p.d1.ctx, 0), CUDA_SUCCESS);
  const CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_ERROR_ILLEGAL_ADDRESS);
}

VTEST(group_vmm_ungranted_noenable_device0_faults_when_only_device1_was_granted) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice1Only);
  const CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_ERROR_ILLEGAL_ADDRESS);
}

// Read-only for device 0: its read works, its store faults.
VTEST(group_vmm_readonly_read_ok) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice0Read);
  const CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kSum);
}

VTEST(group_vmm_readonly_store_faults) {
  Pair p;
  size_t gran = 0;
  CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice0Read);
  CUdeviceptr counter = result_word_on_device0(p);
  cuCtxSetCurrent(p.d0.ctx);
  void* params[] = {&va, &counter};
  VCHECK_EQ(cuLaunchKernel(p.d0.wr, 1, 1, 1, kThreads, 1, 1, 0, nullptr, params, nullptr), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxSynchronize(), CUDA_ERROR_ILLEGAL_ADDRESS);
}

// Regression: a mapping every device was granted behaves as it did, from either device, with no peer access enabled.
VTEST(group_vmm_all_granted_both_devices_read_and_write) {
  Pair p;
  size_t gran = 0;
  CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kBothRW);
  CUdeviceptr res0 = result_word_on_device0(p);
  VCHECK_EQ(p.run_sum(p.d0, va, res0), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kSum);
  CUdeviceptr res1 = 0;
  cuCtxSetCurrent(p.d1.ctx);
  cuMemAlloc(&res1, 4);
  cuMemsetD32(res1, 0, 1);
  VCHECK_EQ(p.run_sum(p.d1, va, res1), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d1, res1), kSum);
  void* params[] = {&va, &res0};
  cuCtxSetCurrent(p.d0.ctx);
  VCHECK_EQ(cuMemsetD32(res0, 0, 1), CUDA_SUCCESS);   // the sum run left kSum in it
  VCHECK_EQ(cuLaunchKernel(p.d0.wr, 1, 1, 1, kThreads, 1, 1, 0, nullptr, params, nullptr), CUDA_SUCCESS);
  VCHECK_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
  VCHECK_EQ(read_word(p.d0, res0), kThreads);   // the counter: every thread added one
}

// cuMemGetAccess answers per location.
VTEST(group_vmm_getaccess_per_location) {
  Pair p;
  size_t gran = 0;
  const CUdeviceptr va = vmm_on_device1(p, &gran, Grant::kDevice0Read);
  CUmemLocation loc;
  std::memset(&loc, 0, sizeof loc);
  loc.type = CU_MEM_LOCATION_TYPE_DEVICE;
  unsigned long long f = 99;
  loc.id = 0;
  VCHECK_EQ(cuMemGetAccess(&f, &loc, va), CUDA_SUCCESS);
  VCHECK_EQ(f, (unsigned long long)CU_MEM_ACCESS_FLAGS_PROT_READ);
  loc.id = 1;
  VCHECK_EQ(cuMemGetAccess(&f, &loc, va), CUDA_SUCCESS);
  VCHECK_EQ(f, (unsigned long long)CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  // Revoke device 1 by name: device 0 keeps its read access (a device not named keeps what it had).
  CUmemAccessDesc d;
  std::memset(&d, 0, sizeof d);
  d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  d.location.id = 1;
  d.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  VCHECK_EQ(cuMemSetAccess(va, gran, &d, 1), CUDA_SUCCESS);
  loc.id = 1;
  VCHECK_EQ(cuMemGetAccess(&f, &loc, va), CUDA_SUCCESS);
  VCHECK_EQ(f, (unsigned long long)CU_MEM_ACCESS_FLAGS_PROT_NONE);
  loc.id = 0;
  VCHECK_EQ(cuMemGetAccess(&f, &loc, va), CUDA_SUCCESS);
  VCHECK_EQ(f, (unsigned long long)CU_MEM_ACCESS_FLAGS_PROT_READ);
}

VTEST_MAIN
