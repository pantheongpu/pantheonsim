// Our own declarations of the CUDA types the forwarder exposes. No NVIDIA header is included: the shim is
// compiled against the HIP headers only (the two sets define the same C++ names, e.g. dim3), and the few
// CUDA structs whose layout matters are checked against a real CUDA 13.2 build (see static_asserts).
#pragma once
#include <cstddef>
#include <cstdint>

typedef int cudaError_t;
typedef int CUresult;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUctx_st* CUcontext;
typedef struct CUkern_st* cudaKernel_t;       // CUDA 13: nvcc's launch code asks for a kernel handle by host address
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;

// plain struct: passed by value in two integer registers, the same as the real dim3 (12 bytes, trivially copyable)
struct xv_dim3 { unsigned int x, y, z; };

enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2,
                      cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };

enum {
  cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInvalidDeviceFunction = 98,
  cudaErrorNoDevice = 100, cudaErrorInvalidDevice = 101, cudaErrorInvalidKernelImage = 200, cudaErrorInvalidPtx = 218,
  cudaErrorNoKernelImageForDevice = 209, cudaErrorInvalidResourceHandle = 400, cudaErrorNotReady = 600,
  cudaErrorNotSupported = 801, cudaErrorUnknown = 999
};

// the legacy / per-thread default stream handles are small integers, not pointers
#define XV_STREAM_LEGACY 1
#define XV_STREAM_PER_THREAD 2

typedef struct { char bytes[16]; } cudaUUID_t;

struct cudaDeviceProp {
#include "xv_devprop.inc"
};
static_assert(sizeof(cudaDeviceProp) == 1008, "cudaDeviceProp layout differs from CUDA 13.2 (sizeof measured on an A10G)");
static_assert(offsetof(cudaDeviceProp, uuid) == 256, "cudaDeviceProp.uuid: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, luid) == 272, "cudaDeviceProp.luid: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, totalGlobalMem) == 288, "cudaDeviceProp.totalGlobalMem: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, sharedMemPerBlock) == 296, "cudaDeviceProp.sharedMemPerBlock: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, regsPerBlock) == 304, "cudaDeviceProp.regsPerBlock: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, warpSize) == 308, "cudaDeviceProp.warpSize: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, memPitch) == 312, "cudaDeviceProp.memPitch: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, maxThreadsPerBlock) == 320, "cudaDeviceProp.maxThreadsPerBlock: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, maxThreadsDim) == 324, "cudaDeviceProp.maxThreadsDim: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, maxGridSize) == 336, "cudaDeviceProp.maxGridSize: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, totalConstMem) == 352, "cudaDeviceProp.totalConstMem: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, major) == 360, "cudaDeviceProp.major: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, minor) == 364, "cudaDeviceProp.minor: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, multiProcessorCount) == 384, "cudaDeviceProp.multiProcessorCount: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, pciBusID) == 568, "cudaDeviceProp.pciBusID: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, l2CacheSize) == 596, "cudaDeviceProp.l2CacheSize: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, maxThreadsPerMultiProcessor) == 604, "cudaDeviceProp.maxThreadsPerMultiProcessor: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, sharedMemPerMultiprocessor) == 624, "cudaDeviceProp.sharedMemPerMultiprocessor: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, managedMemory) == 636, "cudaDeviceProp.managedMemory: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, cooperativeLaunch) == 668, "cudaDeviceProp.cooperativeLaunch: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, sharedMemPerBlockOptin) == 672, "cudaDeviceProp.sharedMemPerBlockOptin: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, hostNumaMultinodeIpcSupported) == 780, "cudaDeviceProp.hostNumaMultinodeIpcSupported: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
static_assert(offsetof(cudaDeviceProp, reserved) == 784, "cudaDeviceProp.reserved: layout differs from CUDA 13.2 (offsets measured with layout.cu on an A10G)");
