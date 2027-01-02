// The entry points CUDA 13.1 to 13.5 added or renamed that a program built with those toolkits imports (see
// nvidia/docs/newer-cuda.md, nvidia/tests/data/newer_cuda_exports.txt). No toolkit header is included: the prototypes are
// spelled here, from the headers of the NVIDIA apt packages (2026-12-08), so this builds and runs under any toolkit.
// Checked: every name resolves, each refusal answers NOT_SUPPORTED, the two graph forwards give the earlier forms' answers,
// cuGetProcAddress at the version of the toolkit that added an ABI finds it, the versioned nvJitLink names of every 13.x
// header are there and agree with the plain ones, and NVRTC's bundled-header calls say none are bundled.
// Nothing here was measured against NVIDIA's libraries: the expected answers are the shim's documented ones.
#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>

extern "C" {
int cuInit(unsigned int);
int cuGetErrorName(int, const char**);
const char* cudaGetErrorName(int);
int cuGetProcAddress_v2(const char*, void**, int, unsigned long long, int*);
int cuGraphAddNode_v3(void**, void*, const void*, const void*, size_t, void*);
int cuGraphNodeSetParams_v2(void*, void*);
int cuLogicalEndpointCreate(unsigned int, const void*);
int cuLogicalEndpointIdReserve(unsigned int*, unsigned int);
int cuDeviceGetCliqueCount(size_t*, int);
int cuMemGetLocationInfo(unsigned long long, size_t, size_t, size_t, void*);
int cuStreamBeginRecaptureToGraph(void*, int, void*, void*, void*);
int cuFabricCpyBatchAsync(size_t, void*, unsigned long long, void*);
int cuTensorMapSetAllocationClass(void*, int, int*);
int cudaStreamBeginRecaptureToGraph(void*, int, void*, void*);
int cudaMemGetLocationInfo(void*, size_t, size_t, size_t, void*);
int __nvJitLinkCreate_13_1(void**, unsigned, const char* const*);
int nvJitLinkCreate(void**, unsigned, const char**);
int nvJitLinkDestroy(void**);
int nvJitLinkGetLinkedLTOIRSize(void*, size_t*);
int __nvJitLinkGetLinkedLTOIRSize_13_5(void*, size_t*);
int __nvJitLinkGetLinkedLTOIR_13_3(void*, void*);
int nvrtcGetBundledHeadersInfo(void*, const char**);
int nvrtcInstallBundledHeaders(const char*, unsigned, const char**);
int nvrtcRemoveBundledHeaders(const char*, const char**);
}

static int failures = 0;
#define CHECK_EQ(a, b)                                                                                             \
  do {                                                                                                             \
    const long long va = (long long)(a), vb = (long long)(b);                                                      \
    if (va != vb) {                                                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s is %lld, expected %lld\n", __FILE__, __LINE__, #a, va, vb);             \
      ++failures;                                                                                                  \
    }                                                                                                              \
  } while (0)
#define CHECK(c) CHECK_EQ(!!(c), 1)

static void* sym(const std::string& n) { return dlsym(RTLD_DEFAULT, n.c_str()); }

int main() {
  constexpr int kNotSupported = 801;   // CUDA_ERROR_NOT_SUPPORTED, and cudaErrorNotSupported
  CHECK_EQ(cuInit(0), 0);

  // The error codes the 13.2 to 13.4 headers added, by name (error_names.hpp): 47, 227, 917, 918 and 919.
  struct Code { int value; const char* driver; const char* runtime; };
  for (const Code& c : {Code{47, "CUDA_ERROR_MULTICAST_RESOURCE_FULL", nullptr}, Code{227, "CUDA_ERROR_INSUFFICIENT_LOADER_VERSION", "cudaErrorInsufficientLoaderVersion"},
                        Code{917, "CUDA_ERROR_STREAM_DETACHED", "cudaErrorStreamDetached"}, Code{918, "CUDA_ERROR_GRAPH_RECAPTURE_FAILURE", "cudaErrorGraphRecaptureFailure"},
                        Code{919, "CUDA_ERROR_FABRIC_NOT_READY", "cudaErrorFabricNotReady"}}) {
    const char* name = nullptr;
    CHECK_EQ(cuGetErrorName(c.value, &name), 0);
    CHECK(name && std::string(name) == c.driver);
    if (c.runtime) CHECK(std::string(cudaGetErrorName(c.value)) == c.runtime);
  }

  // Driver functions of 13.3 to 13.5: refused, not unresolved.
  CHECK_EQ(cuLogicalEndpointCreate(1, nullptr), kNotSupported);
  unsigned int base = 0;
  CHECK_EQ(cuLogicalEndpointIdReserve(&base, 1), kNotSupported);
  size_t count = 0;
  CHECK_EQ(cuDeviceGetCliqueCount(&count, 0), kNotSupported);
  CHECK_EQ(cuMemGetLocationInfo(0, 0, 0, 0, nullptr), kNotSupported);
  CHECK_EQ(cuStreamBeginRecaptureToGraph(nullptr, 0, nullptr, nullptr, nullptr), kNotSupported);
  CHECK_EQ(cuFabricCpyBatchAsync(0, nullptr, 0, nullptr), kNotSupported);
  int out = 0;
  CHECK_EQ(cuTensorMapSetAllocationClass(nullptr, 0, &out), kNotSupported);
  for (const char* n : {"cuLogicalEndpointAddDevice", "cuLogicalEndpointBindAddr", "cuLogicalEndpointBindMem",
                        "cuLogicalEndpointDestroy", "cuLogicalEndpointExport", "cuLogicalEndpointGetLimits",
                        "cuLogicalEndpointIdRelease", "cuLogicalEndpointImport", "cuLogicalEndpointQuery",
                        "cuLogicalEndpointUnbind", "cuCheckpointOperationComplete", "cuDeviceGetCliqueInfo",
                        "cuDeviceGetFabricClusterUuid", "cuStreamBeginRecaptureToGraph_ptsz", "cuFabricCpyBatchAsync_ptsz"})
    if (!sym(n)) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; }

  // The graph forwards give the earlier forms' answers: a null parameter block is invalid, as for cuGraphAddNode_v2.
  void* node = nullptr;
  CHECK_EQ(cuGraphAddNode_v3(&node, nullptr, nullptr, nullptr, 0, nullptr), 1);   // CUDA_ERROR_INVALID_VALUE
  CHECK_EQ(cuGraphNodeSetParams_v2(nullptr, nullptr), 1);

  // cuGetProcAddress at the version of the toolkit that gave an ABI finds it (driver_proc_versions.inc).
  struct Case { const char* name; int version; const char* want; };
  const Case cases[] = {
      {"cuGraphAddNode", 13040, "cuGraphAddNode_v3"},
      {"cuGraphAddNode", 12030, "cuGraphAddNode_v2"},
      {"cuGraphNodeSetParams", 13040, "cuGraphNodeSetParams_v2"},
      {"cuGraphNodeSetParams", 12020, "cuGraphNodeSetParams"},
      {"cuMemGetLocationInfo", 13040, "cuMemGetLocationInfo"},
      {"cuStreamBeginRecaptureToGraph", 13030, "cuStreamBeginRecaptureToGraph"},
      {"cuLogicalEndpointCreate", 13030, "cuLogicalEndpointCreate"},
      {"cuTensorMapSetAllocationClass", 13050, "cuTensorMapSetAllocationClass"},
  };
  for (const Case& c : cases) {
    void* fn = nullptr;
    int status = -1;
    CHECK_EQ(cuGetProcAddress_v2(c.name, &fn, c.version, 0, &status), 0);
    if (status != 0 || !fn || fn != sym(c.want)) {
      std::fprintf(stderr, "FAIL: cuGetProcAddress(%s, %d) did not give %s (status %d)\n", c.name, c.version, c.want, status);
      ++failures;
    }
  }

  // Runtime.
  CHECK_EQ(cudaStreamBeginRecaptureToGraph(nullptr, 0, nullptr, nullptr), kNotSupported);
  CHECK_EQ(cudaMemGetLocationInfo(nullptr, 0, 0, 0, nullptr), kNotSupported);
  CHECK(sym("cudaStreamBeginRecaptureToGraph_ptsz") != nullptr);

  // nvJitLink: the versioned names of every 13.x header (13.1 to 13.5) and the 12.x and 13.0 ones before them.
  for (const char* ver : {"12_0", "13_0", "13_1", "13_2", "13_3", "13_4", "13_5"})
    for (const char* fn : {"Create", "Destroy", "AddData", "AddFile", "Complete", "GetLinkedCubinSize", "GetLinkedCubin",
                           "GetLinkedPtxSize", "GetLinkedPtx", "GetErrorLogSize", "GetErrorLog", "GetInfoLogSize", "GetInfoLog"}) {
      const std::string n = std::string("__nvJitLink") + fn + "_" + ver;
      if (!sym(n)) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n.c_str()); ++failures; }
    }
  for (const char* ver : {"13_3", "13_4", "13_5"})
    for (const char* fn : {"GetLinkedLTOIRSize", "GetLinkedLTOIR"}) {
      const std::string n = std::string("__nvJitLink") + fn + "_" + ver;
      if (!sym(n)) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n.c_str()); ++failures; }
    }
  {
    void* h = nullptr;
    const char* const opts[] = {"-arch=sm_80"};
    CHECK_EQ(__nvJitLinkCreate_13_1(&h, 1, opts), 0);
    size_t size = 0;
    CHECK_EQ(nvJitLinkGetLinkedLTOIRSize(h, &size), 18);          // NVJITLINK_ERROR_LTO_NOT_ENABLED
    CHECK_EQ(__nvJitLinkGetLinkedLTOIRSize_13_5(h, &size), 18);   // the versioned name is the same function
    CHECK_EQ(__nvJitLinkGetLinkedLTOIR_13_3(h, &size), 18);
    CHECK_EQ(nvJitLinkGetLinkedLTOIRSize(nullptr, &size), 10);    // NVJITLINK_ERROR_NULL_INPUT
    CHECK_EQ(nvJitLinkDestroy(&h), 0);
    void* hl = nullptr;
    const char* lto[] = {"-arch=sm_80", "-lto"};
    CHECK_EQ(nvJitLinkCreate(&hl, 2, lto), 0);
    CHECK_EQ(nvJitLinkGetLinkedLTOIRSize(hl, &size), 6);          // NVJITLINK_ERROR_INTERNAL: none is produced
    CHECK_EQ(nvJitLinkDestroy(&hl), 0);
  }

  // NVRTC's bundled headers: none, as documented for that case.
  struct Info { int available; size_t compressed; size_t uncompressed; int major; int minor; unsigned files; } info;
  std::memset(&info, 0xff, sizeof info);
  const char* log = nullptr;
  CHECK_EQ(nvrtcGetBundledHeadersInfo(&info, &log), 0);
  CHECK_EQ(info.available, 0);
  CHECK_EQ(info.files, 0);
  CHECK_EQ(nvrtcGetBundledHeadersInfo(nullptr, &log), 3);   // NVRTC_ERROR_INVALID_INPUT
  CHECK_EQ(nvrtcInstallBundledHeaders(nullptr, 0, &log), 3);
  CHECK_EQ(nvrtcInstallBundledHeaders("/nonexistent/vgpu-bundled", 4, &log), 3);   // a flag that is not defined
  CHECK_EQ(nvrtcInstallBundledHeaders("/nonexistent/vgpu-bundled", 0, &log), 7);   // NVRTC_ERROR_BUILTIN_OPERATION_FAILURE
  CHECK(log != nullptr && std::strlen(log) > 0);
  CHECK_EQ(nvrtcRemoveBundledHeaders("/nonexistent/vgpu-bundled", nullptr), 7);
  CHECK_EQ(nvrtcRemoveBundledHeaders(nullptr, &log), 3);

  // cublasLt (linked only where it is built): the two stream forms resolve and check their arguments as the plain ones do.
  if (void* f = sym("cublasLtMatmulAlgoCheckForStream")) {
    using Fn = int (*)(void*, void*, void*, void*, void*, void*, const void*, void*, void*);
    CHECK_EQ(reinterpret_cast<Fn>(f)(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), 7);   // CUBLAS_STATUS_INVALID_VALUE
    CHECK(sym("cublasLtMatmulAlgoGetHeuristicForStream") != nullptr);
  }

  // cuSOLVER, cuSPARSE, CUPTI and NVML (newer_cuda/): every name resolves, and refuses with the library's own code.
#ifdef VGPU_TEST_CUSOLVER
  for (const char* n : {
           "cusolverDnXhetrf",
           "cusolverDnXhetrf_bufferSize",
           "cusolverDnXhetrs",
           "cusolverDnXhetrs_bufferSize",
           "cusolverDnXpolar",
           "cusolverDnXpolar_bufferSize",
           "cusolverDnXstedc",
           "cusolverDnXstedc_bufferSize",
           "cusolverDnXsygvStridedBatched",
           "cusolverDnXsygvStridedBatched_bufferSize",
           "cusolverDnXsytrf",
           "cusolverDnXsytrf_bufferSize",
       }) {
    auto f = reinterpret_cast<int (*)()>(sym(n));
    if (!f) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; continue; }
    CHECK_EQ(f(), 9);
  }
#endif
#ifdef VGPU_TEST_CUSPARSE
  for (const char* n : {
           "cusparseSpGEAM",
           "cusparseSpGEAM_bufferSize",
           "cusparseSpGEAM_createDescr",
           "cusparseSpGEAM_destroyDescr",
           "cusparseSpGEAM_nnz",
           "cusparseSpMVDescrGetParam",
           "cusparseSpMVDescrSetParam",
           "cusparseSpMVGeneric",
           "cusparseSpMVGeneric_bufferSize",
           "cusparseSpMVGeneric_preprocess",
           "cusparseSpMV_createDescr",
           "cusparseSpMV_destroyDescr",
           "cusparseSpMatConvert",
           "cusparseSpMatConvertDescrCreate",
           "cusparseSpMatConvertDescrDestroy",
           "cusparseSpMatConvert_analysis",
           "cusparseSpMatConvert_bufferSize",
           "cusparseSpMatGetPointers",
           "cusparseSpMatGetSizes",
           "cusparseSpMatSetPointers",
       }) {
    auto f = reinterpret_cast<int (*)()>(sym(n));
    if (!f) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; continue; }
    CHECK_EQ(f(), 10);
  }
#endif
#ifdef VGPU_TEST_CUPTI
  for (const char* n : {
           "cuptiActivityEnableDriverApi_v2",
           "cuptiActivityEnableRuntimeApi_v2",
           "cuptiActivityGetNextRecord_v2",
           "cuptiActivityGetNumDroppedRecords_v2",
           "cuptiActivityPopExternalCorrelationId_v2",
           "cuptiActivityPushExternalCorrelationId_v2",
           "cuptiClockControlGetStatus",
           "cuptiClockControlLock",
           "cuptiClockControlUnlock",
           "cuptiGetCudaEventId",
           "cuptiProfilerHostSetDevicePartitionInfo",
           "cuptiRangeProfilerGetDevicePartitionInfo",
       }) {
    auto f = reinterpret_cast<int (*)()>(sym(n));
    if (!f) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; continue; }
    CHECK_EQ(f(), 27);
  }
#endif
#ifdef VGPU_TEST_CUPTI
  {
    auto f = reinterpret_cast<int (*)(void*, unsigned long long*)>(sym("cuptiGetTimestamp_v2"));
    unsigned long long now = 0;
    CHECK(f);
    if (f) { CHECK_EQ(f(nullptr, &now), 0); CHECK(now != 0); }
  }
#endif
#ifdef VGPU_TEST_NVML
  {
    auto init = reinterpret_cast<int (*)()>(sym("nvmlInit_v2"));
    auto handle = reinterpret_cast<int (*)(unsigned, void**)>(sym("nvmlDeviceGetHandleByIndex_v2"));
    void* device = nullptr;
    CHECK(init && handle);
    if (init && handle) {
      CHECK_EQ(init(), 0);
      CHECK_EQ(handle(0, &device), 0);
    }
    for (const char* n : {
             "nvmlDeviceGetAccountingStats_v2",
             "nvmlDeviceGetAdaptiveTgpModeInfo_v1",
             "nvmlDeviceGetBBXTimeData_v1",
             "nvmlDeviceGetBankRemapperStatus_v1",
             "nvmlDeviceGetGpuFabricInfo_v4",
             "nvmlDeviceGetGpuFabricInfo_v5",
             "nvmlDeviceGetGpuUptime_v1",
             "nvmlDeviceGetMemoryLimits_v1",
             "nvmlDeviceGetNvLinkInfo_v3",
             "nvmlDeviceGetNvLinkTelemetrySamples_v1",
             "nvmlDeviceGetNvlinkNvlePrivateInfo_v1",
             "nvmlDeviceGetNvlinkRemapTableInfo_v1",
             "nvmlDeviceGetRemappedRows_v2",
             "nvmlDeviceLockNvlinkRemapTable_v1",
             "nvmlDevicePerfMetricsGetSamples_v1",
             "nvmlDeviceSetAdaptiveTgpMode_v1",
             "nvmlDeviceSetMemoryLimits_v1",
             "nvmlDeviceSetNvlinkBwModeAsync_v1",
             "nvmlDeviceSetNvlinkNvleReady_v1",
             "nvmlDeviceSetupNvlinkNvleEncryptionKey_v1",
         }) {
      auto f = reinterpret_cast<int (*)(void*)>(sym(n));
      if (!f) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; continue; }
      CHECK_EQ(f(device), 3);   // NVML_ERROR_NOT_SUPPORTED
      CHECK_EQ(f(nullptr), 2);   // NVML_ERROR_INVALID_ARGUMENT
    }
    for (const char* n : {
             "nvmlEventSetGetContextCount_v1",
             "nvmlEventSetGetContextData_v1",
             "nvmlEventSetGetContextInfo_v1",
             "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1",
             "nvmlEventSetRegisterGpuOperationalEvents_v1",
             "nvmlEventSetWait_v3",
             "nvmlSystemGetCPER_v1",
             "nvmlSystemGetConfComputeSettings_v2",
         }) {
      auto f = reinterpret_cast<int (*)()>(sym(n));
      if (!f) { std::fprintf(stderr, "FAIL: %s does not resolve\n", n); ++failures; continue; }
      CHECK_EQ(f(), 3);
    }
  }
#endif
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: the CUDA 13.1 to 13.5 entry points resolve and answer as documented\n");
  return 0;
}
