// cublasGetStatusName / cublasGetStatusString: texts of libcublas.so.13.3.0.5 (captured on the A10G). Included by xv_blas.cpp and xv_blaslt.cpp.
extern "C" XV_EXPORT const char* XVNAME(int s) {
  switch (s) {
    case 0: return "CUBLAS_STATUS_SUCCESS"; case 1: return "CUBLAS_STATUS_NOT_INITIALIZED"; case 3: return "CUBLAS_STATUS_ALLOC_FAILED";
    case 7: return "CUBLAS_STATUS_INVALID_VALUE"; case 8: return "CUBLAS_STATUS_ARCH_MISMATCH"; case 11: return "CUBLAS_STATUS_MAPPING_ERROR";
    case 13: return "CUBLAS_STATUS_EXECUTION_FAILED"; case 14: return "CUBLAS_STATUS_INTERNAL_ERROR"; case 15: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case 16: return "CUBLAS_STATUS_LICENSE_ERROR"; default: return "unrecognized status";
  }
}
extern "C" XV_EXPORT const char* XVSTRING(int s) {
  switch (s) {   // the texts of libcublas.so.13.3.0.5, captured on the A10G (results/blas_api_a10g.txt)
    case 0: return "success"; case 1: return "the library was not initialized"; case 3: return "the resource allocation failed";
    case 7: return "an unsupported value or parameter was passed to the function"; case 8: return "the function requires an architectural feature absent from the device";
    case 11: return "an access to GPU memory space failed"; case 13: return "the function failed to launch on the GPU"; case 14: return "an internal operation failed";
    case 15: return "the requested functionality is not supported"; case 16: return "the license check failed";
    default: return "unrecognized status";
  }
}

