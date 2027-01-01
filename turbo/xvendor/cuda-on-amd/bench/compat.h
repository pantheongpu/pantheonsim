/* compat.h -- force-included (nvcc -include) into the Rodinia and PolyBench builds. The only thing it does is map the CUDA runtime
 * calls that CUDA 12+ removed to their replacements; kernels and host logic are untouched. (Re-created 2026-11-18: the original on the
 * first A10G was not committed.) */
#ifndef XV_COMPAT_H
#define XV_COMPAT_H
#define cudaThreadSynchronize cudaDeviceSynchronize
#define cudaThreadExit cudaDeviceReset
#endif
