// The runtime functions only the CUDA 13.3 and 13.4 cuda_runtime_api.h declare: cudaStreamBeginRecaptureToGraph (13.3) and
// cudaMemGetLocationInfo (13.4), found by diffing the declarations of those headers against 13.2's (2026-12-08, from the
// cuda-cudart-dev packages; nvidia/tests/data/newer_cuda_exports.txt). Included by runtime_api.cpp after runtime_132.inc.
// Neither was run against NVIDIA's runtime or a card: the header gives the parameter lists and nothing of the results, so each
// is a refusal (cudaErrorNotSupported, said once on stderr), the way the driver's cuStreamBeginRecaptureToGraph and
// cuMemGetLocationInfo answer. (The header's cudaFabricOpErrorStatusCount and cudaFabricOpErrorStatusGet are device-side
// functions, in cuda_device_runtime_api.h, and are not exports of the runtime library.)
//
// A toolkit older than the header that declares a function has no types for it, so there the parameter is a void*; with the
// header, the declared type, since a definition of a declared C function cannot differ from it.
#if CUDART_VERSION >= 13030
using VgRecaptureData = struct cudaGraphRecaptureCallbackData*;
#else
using VgRecaptureData = void*;
#endif
#if CUDART_VERSION >= 13040
using VgMemLocation = struct cudaMemLocation*;
#else
using VgMemLocation = void*;
#endif

static cudaError_t cudaStreamBeginRecaptureToGraph_traced(cudaStream_t, enum cudaStreamCaptureMode, cudaGraph_t, VgRecaptureData) {
  return refuse("cudaStreamBeginRecaptureToGraph", "re-capturing into an existing graph is not simulated");
}
VGPU_EXPORT cudaError_t cudaStreamBeginRecaptureToGraph(cudaStream_t stream, enum cudaStreamCaptureMode mode, cudaGraph_t graph, VgRecaptureData callbackData) {
  return traced_call("cudaStreamBeginRecaptureToGraph", cudaStreamBeginRecaptureToGraph_traced, stream, mode, graph, callbackData);
}

static cudaError_t cudaMemGetLocationInfo_traced(void*, size_t, size_t, size_t, VgMemLocation) {
  return refuse("cudaMemGetLocationInfo", "the location of a range's pages is not tracked");
}
VGPU_EXPORT cudaError_t cudaMemGetLocationInfo(void* devPtr, size_t size, size_t summaryGranularity, size_t samplingGranularity, VgMemLocation locationOut) {
  return traced_call("cudaMemGetLocationInfo", cudaMemGetLocationInfo_traced, devPtr, size, summaryGranularity, samplingGranularity, locationOut);
}
