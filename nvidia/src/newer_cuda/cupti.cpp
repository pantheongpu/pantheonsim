// CUPTI entry points the CUDA 13.3 to 13.5 headers declare and this shim does not implement (nvidia/docs/newer-cuda.md).
// They exist so that a program built with those toolkits loads, and each one refuses. No toolkit header is included, so this
// builds under any toolkit: the parameters are not read, and the status is returned as the int the enum is passed as.
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

namespace {
int refuse(const char* fn) {
  static std::mutex mu;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> lock(mu);
  const char* q = std::getenv("VGPU_QUIET");
  if (seen.insert(fn).second && !(q && q[0] == '1'))
    std::fprintf(stderr, "[vgpu] %s is not implemented by VirtualGPU; returning CUPTI_ERROR_NOT_SUPPORTED.\n", fn);
  return 27;  // CUPTI_ERROR_NOT_SUPPORTED
}
}  // namespace

// Same clock as the form without a subscriber, so this one answers.
extern "C" int cuptiGetTimestamp(unsigned long long* timestamp);
VGPU_EXPORT int cuptiGetTimestamp_v2(void*, unsigned long long* timestamp) { return cuptiGetTimestamp(timestamp); }

VGPU_EXPORT int cuptiActivityEnableDriverApi_v2(void) { return refuse("cuptiActivityEnableDriverApi_v2"); }
VGPU_EXPORT int cuptiActivityEnableRuntimeApi_v2(void) { return refuse("cuptiActivityEnableRuntimeApi_v2"); }
VGPU_EXPORT int cuptiActivityGetNextRecord_v2(void) { return refuse("cuptiActivityGetNextRecord_v2"); }
VGPU_EXPORT int cuptiActivityGetNumDroppedRecords_v2(void) { return refuse("cuptiActivityGetNumDroppedRecords_v2"); }
VGPU_EXPORT int cuptiActivityPopExternalCorrelationId_v2(void) { return refuse("cuptiActivityPopExternalCorrelationId_v2"); }
VGPU_EXPORT int cuptiActivityPushExternalCorrelationId_v2(void) { return refuse("cuptiActivityPushExternalCorrelationId_v2"); }
VGPU_EXPORT int cuptiClockControlGetStatus(void) { return refuse("cuptiClockControlGetStatus"); }
VGPU_EXPORT int cuptiClockControlLock(void) { return refuse("cuptiClockControlLock"); }
VGPU_EXPORT int cuptiClockControlUnlock(void) { return refuse("cuptiClockControlUnlock"); }
VGPU_EXPORT int cuptiGetCudaEventId(void) { return refuse("cuptiGetCudaEventId"); }
VGPU_EXPORT int cuptiProfilerHostSetDevicePartitionInfo(void) { return refuse("cuptiProfilerHostSetDevicePartitionInfo"); }
VGPU_EXPORT int cuptiRangeProfilerGetDevicePartitionInfo(void) { return refuse("cuptiRangeProfilerGetDevicePartitionInfo"); }
