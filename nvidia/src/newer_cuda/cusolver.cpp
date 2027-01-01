// cuSOLVER entry points the CUDA 13.3 to 13.5 headers declare and this shim does not implement (nvidia/docs/newer-cuda.md).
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
    std::fprintf(stderr, "[vgpu] %s is not implemented by VirtualGPU; returning CUSOLVER_STATUS_NOT_SUPPORTED.\n", fn);
  return 9;  // CUSOLVER_STATUS_NOT_SUPPORTED
}
}  // namespace

VGPU_EXPORT int cusolverDnXhetrf(void) { return refuse("cusolverDnXhetrf"); }
VGPU_EXPORT int cusolverDnXhetrf_bufferSize(void) { return refuse("cusolverDnXhetrf_bufferSize"); }
VGPU_EXPORT int cusolverDnXhetrs(void) { return refuse("cusolverDnXhetrs"); }
VGPU_EXPORT int cusolverDnXhetrs_bufferSize(void) { return refuse("cusolverDnXhetrs_bufferSize"); }
VGPU_EXPORT int cusolverDnXpolar(void) { return refuse("cusolverDnXpolar"); }
VGPU_EXPORT int cusolverDnXpolar_bufferSize(void) { return refuse("cusolverDnXpolar_bufferSize"); }
VGPU_EXPORT int cusolverDnXstedc(void) { return refuse("cusolverDnXstedc"); }
VGPU_EXPORT int cusolverDnXstedc_bufferSize(void) { return refuse("cusolverDnXstedc_bufferSize"); }
VGPU_EXPORT int cusolverDnXsygvStridedBatched(void) { return refuse("cusolverDnXsygvStridedBatched"); }
VGPU_EXPORT int cusolverDnXsygvStridedBatched_bufferSize(void) { return refuse("cusolverDnXsygvStridedBatched_bufferSize"); }
VGPU_EXPORT int cusolverDnXsytrf(void) { return refuse("cusolverDnXsytrf"); }
VGPU_EXPORT int cusolverDnXsytrf_bufferSize(void) { return refuse("cusolverDnXsytrf_bufferSize"); }
