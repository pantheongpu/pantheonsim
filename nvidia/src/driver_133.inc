// The driver functions only the CUDA 13.3, 13.4 and 13.5 cuda.h declare (found by diffing the declarations of those headers against
// 13.2's, 2026-12-08; nvidia/tests/data/newer_cuda_exports.txt lists them with the header each first appears in). Included by
// driver_api.cpp after driver_132.inc, whose helpers they use. None of them was run against NVIDIA's driver, so none is
// "measured": the source is the header's declaration (cuda.h of the cuda-driver-dev 13.3, 13.4 and 13.5 packages, which gives the
// parameter list and says nothing of results) and what these answer is a refusal, stated once on stderr, never a plausible answer.
// Each is exported so that a program or a library that names it resolves (an unresolved name fails the load of a program linked
// with -z now), and so that cuGetProcAddress at 13030 and later finds it (driver_proc_versions.inc). Parameters that are
// structures of those headers are declared as pointers: the shim is built with no toolkit, and a pointer is all a refusal reads.
// cuStreamBeginRecaptureToGraph, cuGraphAddNode_v3 and cuGraphNodeSetParams_v2 are in driver_graph.cpp with the rest of the graph calls.

static CUresult cuLogicalEndpointAddDevice_impl(unsigned int, CUdevice);
VGPU_EXPORT CUresult cuLogicalEndpointAddDevice(unsigned int a0, CUdevice a1) { return traced("cuLogicalEndpointAddDevice", cuLogicalEndpointAddDevice_impl, a0, a1); }
static CUresult cuLogicalEndpointAddDevice_impl(unsigned int, CUdevice) {
  return api("cuLogicalEndpointAddDevice", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointAddDevice", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointBindAddr_impl(unsigned int, CUdevice, unsigned long long, void*, unsigned long long, unsigned long long);
VGPU_EXPORT CUresult cuLogicalEndpointBindAddr(unsigned int a0, CUdevice a1, unsigned long long a2, void* a3, unsigned long long a4, unsigned long long a5) { return traced("cuLogicalEndpointBindAddr", cuLogicalEndpointBindAddr_impl, a0, a1, a2, a3, a4, a5); }
static CUresult cuLogicalEndpointBindAddr_impl(unsigned int, CUdevice, unsigned long long, void*, unsigned long long, unsigned long long) {
  return api("cuLogicalEndpointBindAddr", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointBindAddr", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointBindMem_impl(unsigned int, CUdevice, unsigned long long, unsigned long long, unsigned long long, unsigned long long, unsigned long long);
VGPU_EXPORT CUresult cuLogicalEndpointBindMem(unsigned int a0, CUdevice a1, unsigned long long a2, unsigned long long a3, unsigned long long a4, unsigned long long a5, unsigned long long a6) { return traced("cuLogicalEndpointBindMem", cuLogicalEndpointBindMem_impl, a0, a1, a2, a3, a4, a5, a6); }
static CUresult cuLogicalEndpointBindMem_impl(unsigned int, CUdevice, unsigned long long, unsigned long long, unsigned long long, unsigned long long, unsigned long long) {
  return api("cuLogicalEndpointBindMem", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointBindMem", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointCreate_impl(unsigned int, const void*);
VGPU_EXPORT CUresult cuLogicalEndpointCreate(unsigned int a0, const void* a1) { return traced("cuLogicalEndpointCreate", cuLogicalEndpointCreate_impl, a0, a1); }
static CUresult cuLogicalEndpointCreate_impl(unsigned int, const void*) {
  return api("cuLogicalEndpointCreate", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointCreate", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointDestroy_impl(unsigned int);
VGPU_EXPORT CUresult cuLogicalEndpointDestroy(unsigned int a0) { return traced("cuLogicalEndpointDestroy", cuLogicalEndpointDestroy_impl, a0); }
static CUresult cuLogicalEndpointDestroy_impl(unsigned int) {
  return api("cuLogicalEndpointDestroy", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointDestroy", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointExport_impl(void*, unsigned int, int);
VGPU_EXPORT CUresult cuLogicalEndpointExport(void* a0, unsigned int a1, int a2) { return traced("cuLogicalEndpointExport", cuLogicalEndpointExport_impl, a0, a1, a2); }
static CUresult cuLogicalEndpointExport_impl(void*, unsigned int, int) {
  return api("cuLogicalEndpointExport", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointExport", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointGetLimits_impl(unsigned long long*, unsigned long long*, const void*);
VGPU_EXPORT CUresult cuLogicalEndpointGetLimits(unsigned long long* a0, unsigned long long* a1, const void* a2) { return traced("cuLogicalEndpointGetLimits", cuLogicalEndpointGetLimits_impl, a0, a1, a2); }
static CUresult cuLogicalEndpointGetLimits_impl(unsigned long long*, unsigned long long*, const void*) {
  return api("cuLogicalEndpointGetLimits", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointGetLimits", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointIdRelease_impl(unsigned int, unsigned int);
VGPU_EXPORT CUresult cuLogicalEndpointIdRelease(unsigned int a0, unsigned int a1) { return traced("cuLogicalEndpointIdRelease", cuLogicalEndpointIdRelease_impl, a0, a1); }
static CUresult cuLogicalEndpointIdRelease_impl(unsigned int, unsigned int) {
  return api("cuLogicalEndpointIdRelease", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointIdRelease", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointIdReserve_impl(unsigned int*, unsigned int);
VGPU_EXPORT CUresult cuLogicalEndpointIdReserve(unsigned int* a0, unsigned int a1) { return traced("cuLogicalEndpointIdReserve", cuLogicalEndpointIdReserve_impl, a0, a1); }
static CUresult cuLogicalEndpointIdReserve_impl(unsigned int*, unsigned int) {
  return api("cuLogicalEndpointIdReserve", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointIdReserve", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointImport_impl(unsigned int, const void*, int);
VGPU_EXPORT CUresult cuLogicalEndpointImport(unsigned int a0, const void* a1, int a2) { return traced("cuLogicalEndpointImport", cuLogicalEndpointImport_impl, a0, a1, a2); }
static CUresult cuLogicalEndpointImport_impl(unsigned int, const void*, int) {
  return api("cuLogicalEndpointImport", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointImport", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointQuery_impl(unsigned int, unsigned int, int*);
VGPU_EXPORT CUresult cuLogicalEndpointQuery(unsigned int a0, unsigned int a1, int* a2) { return traced("cuLogicalEndpointQuery", cuLogicalEndpointQuery_impl, a0, a1, a2); }
static CUresult cuLogicalEndpointQuery_impl(unsigned int, unsigned int, int*) {
  return api("cuLogicalEndpointQuery", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointQuery", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuLogicalEndpointUnbind_impl(unsigned int, CUdevice, unsigned long long, unsigned long long);
VGPU_EXPORT CUresult cuLogicalEndpointUnbind(unsigned int a0, CUdevice a1, unsigned long long a2, unsigned long long a3) { return traced("cuLogicalEndpointUnbind", cuLogicalEndpointUnbind_impl, a0, a1, a2, a3); }
static CUresult cuLogicalEndpointUnbind_impl(unsigned int, CUdevice, unsigned long long, unsigned long long) {
  return api("cuLogicalEndpointUnbind", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuLogicalEndpointUnbind", "logical endpoints (multi-node memory bindings) are not simulated (declared from CUDA 13.3)");
  });
}

static CUresult cuCheckpointOperationComplete_impl(void*);
VGPU_EXPORT CUresult cuCheckpointOperationComplete(void* a0) { return traced("cuCheckpointOperationComplete", cuCheckpointOperationComplete_impl, a0); }
static CUresult cuCheckpointOperationComplete_impl(void*) {
  return api("cuCheckpointOperationComplete", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuCheckpointOperationComplete", "checkpoint and restore operations are not simulated (declared from CUDA 13.4)");
  });
}

static CUresult cuDeviceGetCliqueCount_impl(size_t*, CUdevice);
VGPU_EXPORT CUresult cuDeviceGetCliqueCount(size_t* a0, CUdevice a1) { return traced("cuDeviceGetCliqueCount", cuDeviceGetCliqueCount_impl, a0, a1); }
static CUresult cuDeviceGetCliqueCount_impl(size_t*, CUdevice) {
  return api("cuDeviceGetCliqueCount", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuDeviceGetCliqueCount", "this simulator models no NVLink or fabric cliques (declared from CUDA 13.4)");
  });
}

static CUresult cuDeviceGetCliqueInfo_impl(void*, size_t*, CUdevice);
VGPU_EXPORT CUresult cuDeviceGetCliqueInfo(void* a0, size_t* a1, CUdevice a2) { return traced("cuDeviceGetCliqueInfo", cuDeviceGetCliqueInfo_impl, a0, a1, a2); }
static CUresult cuDeviceGetCliqueInfo_impl(void*, size_t*, CUdevice) {
  return api("cuDeviceGetCliqueInfo", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuDeviceGetCliqueInfo", "this simulator models no NVLink or fabric cliques (declared from CUDA 13.4)");
  });
}

static CUresult cuDeviceGetFabricClusterUuid_impl(void*, CUdevice);
VGPU_EXPORT CUresult cuDeviceGetFabricClusterUuid(void* a0, CUdevice a1) { return traced("cuDeviceGetFabricClusterUuid", cuDeviceGetFabricClusterUuid_impl, a0, a1); }
static CUresult cuDeviceGetFabricClusterUuid_impl(void*, CUdevice) {
  return api("cuDeviceGetFabricClusterUuid", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuDeviceGetFabricClusterUuid", "this simulator models no NVLink or fabric cliques (declared from CUDA 13.4)");
  });
}

static CUresult cuMemGetLocationInfo_impl(CUdeviceptr, size_t, size_t, size_t, void*);
VGPU_EXPORT CUresult cuMemGetLocationInfo(CUdeviceptr a0, size_t a1, size_t a2, size_t a3, void* a4) { return traced("cuMemGetLocationInfo", cuMemGetLocationInfo_impl, a0, a1, a2, a3, a4); }
static CUresult cuMemGetLocationInfo_impl(CUdeviceptr, size_t, size_t, size_t, void*) {
  return api("cuMemGetLocationInfo", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuMemGetLocationInfo", "the location of a range's pages is not tracked (declared from CUDA 13.4)");
  });
}

static CUresult cuFabricCpyBatchAsync_impl(size_t, void*, unsigned long long, CUstream);
VGPU_EXPORT CUresult cuFabricCpyBatchAsync(size_t a0, void* a1, unsigned long long a2, CUstream a3) { return traced("cuFabricCpyBatchAsync", cuFabricCpyBatchAsync_impl, a0, a1, a2, a3); }
static CUresult cuFabricCpyBatchAsync_impl(size_t, void*, unsigned long long, CUstream) {
  return api("cuFabricCpyBatchAsync", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuFabricCpyBatchAsync", "fabric (multi-node NVLink) copies are not simulated (declared from CUDA 13.5)");
  });
}

static CUresult cuTensorMapSetAllocationClass_impl(void*, int, int*);
VGPU_EXPORT CUresult cuTensorMapSetAllocationClass(void* a0, int a1, int* a2) { return traced("cuTensorMapSetAllocationClass", cuTensorMapSetAllocationClass_impl, a0, a1, a2); }
static CUresult cuTensorMapSetAllocationClass_impl(void*, int, int*) {
  return api("cuTensorMapSetAllocationClass", true, false, [&](ShimState&) -> CUresult {
    return sweep_refuse("cuTensorMapSetAllocationClass", "tensor map allocation classes are not simulated (declared from CUDA 13.5)");
  });
}
// The per-thread-default-stream spelling the 13.5 typedef header gives it (PFN_cuFabricCpyBatchAsync_v13050_ptsz): a refusal that
// ignores its stream is the same under either default.
VGPU_EXPORT CUresult cuFabricCpyBatchAsync_ptsz(size_t a0, void* a1, unsigned long long a2, CUstream a3) { return cuFabricCpyBatchAsync(a0, a1, a2, a3); }
