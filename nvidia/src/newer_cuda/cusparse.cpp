// cuSPARSE entry points the CUDA 13.3 to 13.5 headers declare and this shim does not implement (nvidia/docs/newer-cuda.md).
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
    std::fprintf(stderr, "[vgpu] %s is not implemented by VirtualGPU; returning CUSPARSE_STATUS_NOT_SUPPORTED.\n", fn);
  return 10;  // CUSPARSE_STATUS_NOT_SUPPORTED
}
}  // namespace

VGPU_EXPORT int cusparseSpGEAM(void) { return refuse("cusparseSpGEAM"); }
VGPU_EXPORT int cusparseSpGEAM_bufferSize(void) { return refuse("cusparseSpGEAM_bufferSize"); }
VGPU_EXPORT int cusparseSpGEAM_createDescr(void) { return refuse("cusparseSpGEAM_createDescr"); }
VGPU_EXPORT int cusparseSpGEAM_destroyDescr(void) { return refuse("cusparseSpGEAM_destroyDescr"); }
VGPU_EXPORT int cusparseSpGEAM_nnz(void) { return refuse("cusparseSpGEAM_nnz"); }
VGPU_EXPORT int cusparseSpMVDescrGetParam(void) { return refuse("cusparseSpMVDescrGetParam"); }
VGPU_EXPORT int cusparseSpMVDescrSetParam(void) { return refuse("cusparseSpMVDescrSetParam"); }
VGPU_EXPORT int cusparseSpMVGeneric(void) { return refuse("cusparseSpMVGeneric"); }
VGPU_EXPORT int cusparseSpMVGeneric_bufferSize(void) { return refuse("cusparseSpMVGeneric_bufferSize"); }
VGPU_EXPORT int cusparseSpMVGeneric_preprocess(void) { return refuse("cusparseSpMVGeneric_preprocess"); }
VGPU_EXPORT int cusparseSpMV_createDescr(void) { return refuse("cusparseSpMV_createDescr"); }
VGPU_EXPORT int cusparseSpMV_destroyDescr(void) { return refuse("cusparseSpMV_destroyDescr"); }
VGPU_EXPORT int cusparseSpMatConvert(void) { return refuse("cusparseSpMatConvert"); }
VGPU_EXPORT int cusparseSpMatConvertDescrCreate(void) { return refuse("cusparseSpMatConvertDescrCreate"); }
VGPU_EXPORT int cusparseSpMatConvertDescrDestroy(void) { return refuse("cusparseSpMatConvertDescrDestroy"); }
VGPU_EXPORT int cusparseSpMatConvert_analysis(void) { return refuse("cusparseSpMatConvert_analysis"); }
VGPU_EXPORT int cusparseSpMatConvert_bufferSize(void) { return refuse("cusparseSpMatConvert_bufferSize"); }
VGPU_EXPORT int cusparseSpMatGetPointers(void) { return refuse("cusparseSpMatGetPointers"); }
VGPU_EXPORT int cusparseSpMatGetSizes(void) { return refuse("cusparseSpMatGetSizes"); }
VGPU_EXPORT int cusparseSpMatSetPointers(void) { return refuse("cusparseSpMatSetPointers"); }
