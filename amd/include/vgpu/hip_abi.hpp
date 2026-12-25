// The structures a program built by hipcc hands the runtime, laid out as the
// HIP headers lay them out -- not as VirtualGPU's own vgpu_hip.h does, which is
// a subset for programs written against it. A binary compiled against the real
// headers reads fields at the real offsets, so these have to match them field
// for field. test_amd_hip_abi checks that against the headers themselves
// wherever ROCm is installed.
//
// The device-property structure and the architecture flags inside it are
// carried over from AMD's hip_runtime_api.h, which is distributed under the
// MIT licence below; the comments are VirtualGPU's own.
//
// Copyright (c) 2015 - 2023 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vgpu::amd::abi {

// A launch's grid or block size, as hipcc's chevron syntax passes it.
struct Dim3 {
  uint32_t x, y, z;
};

// What __hipRegisterFatBinary is handed: the binary points to an embedded
// bundle for HIPF or MessagePack kpack metadata for HIPK. HIPK uses the
// reserved word as its code-object index within the referenced archive.
struct FatbinWrapper {
  uint32_t magic;     // "HIPF"
  uint32_t version;   // 1
  const void* binary;
  const void* unused; // HIPK: integer code-object index
};
inline constexpr uint32_t kFatbinMagic = 0x48495046;
inline constexpr uint32_t kKpackMagic = 0x4b504948;

struct Uuid {
  char bytes[16];
};

// hipLaunchKernelExC's configuration and its attributes: an id padded to
// eight bytes, then a 64-byte union of the values.
struct AccessPolicyWindow {
  void* base_ptr;
  int hit_prop;
  float hit_ratio;
  int miss_prop;
  size_t num_bytes;
};
union LaunchAttributeValue {
  char pad[64];
  AccessPolicyWindow access_policy_window;
  int cooperative;
  int priority;
  int sync_policy;
};
enum LaunchAttributeId : int {
  kLaunchAttributeAccessPolicyWindow = 1,
  kLaunchAttributeCooperative = 2,
  kLaunchAttributeSynchronizationPolicy = 3,
  kLaunchAttributePriority = 8,
  kLaunchAttributeMemSyncDomainMap = 9,
  kLaunchAttributeMemSyncDomain = 10,
};
struct LaunchAttribute {
  int id;
  char pad[4];
  LaunchAttributeValue value;
};
struct LaunchConfig {
  Dim3 grid;
  Dim3 block;
  size_t dynamic_shared;
  void* stream;
  LaunchAttribute* attrs;
  unsigned int num_attrs;
};

// One device's part of a launch across several (hipLaunchCooperativeKernel-
// MultiDevice, hipExtLaunchMultiKernelMultiDevice), by host function ...
struct LaunchParams {
  void* func;
  Dim3 grid;
  Dim3 block;
  void** args;
  size_t shared;
  void* stream;
};
// ... and by module function (hipModuleLaunchCooperativeKernelMultiDevice).
struct FunctionLaunchParams {
  void* function;
  unsigned int grid_x, grid_y, grid_z;
  unsigned int block_x, block_y, block_z;
  unsigned int shared;
  void* stream;
  void** params;
};

struct DeviceArch {
  unsigned hasGlobalInt32Atomics : 1;
  unsigned hasGlobalFloatAtomicExch : 1;
  unsigned hasSharedInt32Atomics : 1;
  unsigned hasSharedFloatAtomicExch : 1;
  unsigned hasFloatAtomicAdd : 1;
  unsigned hasGlobalInt64Atomics : 1;
  unsigned hasSharedInt64Atomics : 1;
  unsigned hasDoubles : 1;
  unsigned hasWarpVote : 1;
  unsigned hasWarpBallot : 1;
  unsigned hasWarpShuffle : 1;
  unsigned hasFunnelShift : 1;
  unsigned hasThreadFenceSystem : 1;
  unsigned hasSyncThreadsExt : 1;
  unsigned hasSurfaceFuncs : 1;
  unsigned has3dGrid : 1;
  unsigned hasDynamicParallelism : 1;
};

// hipDeviceProp_tR0600: what hipGetDeviceProperties fills in from ROCm 6.0 on.
struct DevicePropR0600 {
  char name[256];
  Uuid uuid;
  char luid[8];
  unsigned int luidDeviceNodeMask;
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  size_t memPitch;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int deviceOverlap;
  int multiProcessorCount;
  int kernelExecTimeoutEnabled;
  int integrated;
  int canMapHostMemory;
  int computeMode;
  int maxTexture1D;
  int maxTexture1DMipmap;
  int maxTexture1DLinear;
  int maxTexture2D[2];
  int maxTexture2DMipmap[2];
  int maxTexture2DLinear[3];
  int maxTexture2DGather[2];
  int maxTexture3D[3];
  int maxTexture3DAlt[3];
  int maxTextureCubemap;
  int maxTexture1DLayered[2];
  int maxTexture2DLayered[3];
  int maxTextureCubemapLayered[2];
  int maxSurface1D;
  int maxSurface2D[2];
  int maxSurface3D[3];
  int maxSurface1DLayered[2];
  int maxSurface2DLayered[3];
  int maxSurfaceCubemap;
  int maxSurfaceCubemapLayered[2];
  size_t surfaceAlignment;
  int concurrentKernels;
  int ECCEnabled;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  int tccDriver;
  int asyncEngineCount;
  int unifiedAddressing;
  int memoryClockRate;
  int memoryBusWidth;
  int l2CacheSize;
  int persistingL2CacheMaxSize;
  int maxThreadsPerMultiProcessor;
  int streamPrioritiesSupported;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int managedMemory;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int hostNativeAtomicSupported;
  int singleToDoublePrecisionPerfRatio;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int computePreemptionSupported;
  int canUseHostPointerForRegisteredMem;
  int cooperativeLaunch;
  int cooperativeMultiDeviceLaunch;
  size_t sharedMemPerBlockOptin;
  int pageableMemoryAccessUsesHostPageTables;
  int directManagedMemAccessFromHost;
  int maxBlocksPerMultiProcessor;
  int accessPolicyMaxWindowSize;
  size_t reservedSharedMemPerBlock;
  int hostRegisterSupported;
  int sparseHipArraySupported;
  int hostRegisterReadOnlySupported;
  int timelineSemaphoreInteropSupported;
  int memoryPoolsSupported;
  int gpuDirectRDMASupported;
  unsigned int gpuDirectRDMAFlushWritesOptions;
  int gpuDirectRDMAWritesOrdering;
  unsigned int
      memoryPoolSupportedHandleTypes;
  int deferredMappingHipArraySupported;
  int ipcEventSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  int reserved[63];
  int hipReserved[32];
  char gcnArchName[256];
  size_t maxSharedMemoryPerMultiProcessor;
  int clockInstructionRate;
  DeviceArch arch;
  unsigned int* hdpMemFlushCntl;
  unsigned int* hdpRegFlushCntl;
  int cooperativeMultiDeviceUnmatchedFunc;
  int cooperativeMultiDeviceUnmatchedGridDim;
  int cooperativeMultiDeviceUnmatchedBlockDim;
  int cooperativeMultiDeviceUnmatchedSharedMem;
  int isLargeBar;
  int asicRevision;
};

// The device properties in their older layout, hipDeviceProp_tR0000: what
// hipGetDeviceProperties (the name without a suffix, and
// hipGetDevicePropertiesR0000) fills in every current release, for a program
// built to that ABI -- one built with the headers as they are calls
// hipGetDevicePropertiesR0600 instead. Carried over from hip_deprecated.h,
// under the licence above.
struct DevicePropR0000 {
  char name[256];
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  int memoryClockRate;
  int memoryBusWidth;
  size_t totalConstMem;
  int major;
  int minor;
  int multiProcessorCount;
  int l2CacheSize;
  int maxThreadsPerMultiProcessor;
  int computeMode;
  int clockInstructionRate;
  DeviceArch arch;
  int concurrentKernels;
  int pciDomainID;
  int pciBusID;
  int pciDeviceID;
  size_t maxSharedMemoryPerMultiProcessor;
  int isMultiGpuBoard;
  int canMapHostMemory;
  int gcnArch;
  char gcnArchName[256];
  int integrated;
  int cooperativeLaunch;
  int cooperativeMultiDeviceLaunch;
  int maxTexture1DLinear;
  int maxTexture1D;
  int maxTexture2D[2];
  int maxTexture3D[3];
  unsigned int* hdpMemFlushCntl;
  unsigned int* hdpRegFlushCntl;
  size_t memPitch;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int kernelExecTimeoutEnabled;
  int ECCEnabled;
  int tccDriver;
  int cooperativeMultiDeviceUnmatchedFunc;
  int cooperativeMultiDeviceUnmatchedGridDim;
  int cooperativeMultiDeviceUnmatchedBlockDim;
  int cooperativeMultiDeviceUnmatchedSharedMem;
  int isLargeBar;
  int asicRevision;
  int managedMemory;
  int directManagedMemAccessFromHost;
  int concurrentManagedAccess;
  int pageableMemoryAccess;
  int pageableMemoryAccessUsesHostPageTables;
};

// hipPointerAttribute_t: what hipPointerGetAttributes says of an address.
// Its type is hipMemoryType's number.
struct PointerAttribute {
  int type;
  int device;
  void* devicePointer;
  void* hostPointer;
  int isManaged;
  unsigned allocationFlags;
};
enum MemoryType : int { kMemoryUnregistered = 0, kMemoryHost = 1, kMemoryDevice = 2, kMemoryManaged = 3 };

// hipFuncAttributes: what hipFuncGetAttributes says of a kernel.
struct FuncAttributes {
  int binaryVersion;
  int cacheModeCA;
  size_t constSizeBytes;
  size_t localSizeBytes;
  int maxDynamicSharedSizeBytes;
  int maxThreadsPerBlock;
  int numRegs;
  int preferredShmemCarveout;
  int ptxVersion;
  size_t sharedSizeBytes;
};

// hipPointer_attribute: which one fact hipPointerGetAttribute is asked for.
enum PointerAttributeKind : int {
  kPointerContext = 1,
  kPointerMemoryType = 2,
  kPointerDevicePointer = 3,
  kPointerHostPointer = 4,
  kPointerSyncMemops = 6,
  kPointerBufferId = 7,
  kPointerIsManaged = 8,
  kPointerDeviceOrdinal = 9,
  kPointerRangeStartAddr = 11,
  kPointerRangeSize = 12,
  kPointerMapped = 13,
};

// Virtual memory and pools: a place (a device, by its ordinal), memory made
// there, a device's access to it, and a pool's properties.
struct MemLocation {
  int type;
  int id;
};
struct MemAllocationProp {
  int type;
  int requestedHandleType;
  MemLocation location;
  void* win32HandleMetaData;
  unsigned char compressionType, gpuDirectRDMACapable;
  unsigned short usage;
};
struct MemAccessDesc {
  MemLocation location;
  int flags;   // hipMemAccessFlags: 0 none, 1 read, 3 read and write
};

// The shapes of HIP's 2D and 3D copies and fills. Widths and offsets along a
// row are bytes, for linear memory; heights and depths are rows and slices.
struct PitchedPtr {
  void* ptr;
  size_t pitch;   // bytes from one row to the next
  size_t xsize;   // the row's width, as allocated (never checked)
  size_t ysize;   // rows to a slice
};
struct Extent {
  size_t width, height, depth;
};
struct Pos {
  size_t x, y, z;
};
// hipMemcpy3D's parameters: each side an array or a pitched pointer.
struct Memcpy3DParms {
  void* srcArray;
  Pos srcPos;
  PitchedPtr srcPtr;
  void* dstArray;
  Pos dstPos;
  PitchedPtr dstPtr;
  Extent extent;
  int kind;
};
// hipMemcpy3DPeer's: the same, and the device on each side.
struct Memcpy3DPeerParms {
  void* srcArray;
  Pos srcPos;
  PitchedPtr srcPtr;
  int srcDevice;
  void* dstArray;
  Pos dstPos;
  PitchedPtr dstPtr;
  int dstDevice;
  Extent extent;
};
// hipMemoryType, which names where a driver-style copy's side is.
enum MemoryTypeKind : int {
  kMemTypeHost = 1,
  kMemTypeDevice = 2,
  kMemTypeManaged = 3,
  kMemTypeArray = 10,
  kMemTypeUnified = 11,
};
// hip_Memcpy2D (hipMemcpyParam2D, hipDrvMemcpy2DUnaligned): the side's memory
// type says which of its pointer fields is read.
struct Memcpy2D {
  size_t srcXInBytes, srcY;
  int srcMemoryType;
  const void* srcHost;
  void* srcDevice;
  void* srcArray;
  size_t srcPitch;
  size_t dstXInBytes, dstY;
  int dstMemoryType;
  void* dstHost;
  void* dstDevice;
  void* dstArray;
  size_t dstPitch;
  size_t WidthInBytes, Height;
};
// HIP_MEMCPY3D (hipDrvMemcpy3D): a slice is Height rows unless a side says
// otherwise.
struct Memcpy3D {
  size_t srcXInBytes, srcY, srcZ, srcLOD;
  int srcMemoryType;
  const void* srcHost;
  void* srcDevice;
  void* srcArray;
  size_t srcPitch, srcHeight;
  size_t dstXInBytes, dstY, dstZ, dstLOD;
  int dstMemoryType;
  void* dstHost;
  void* dstDevice;
  void* dstArray;
  size_t dstPitch, dstHeight;
  size_t WidthInBytes, Height, Depth;
};
// hipMemcpy3DBatchAsync's operations: each operand a pointer (with its row
// length and slice height) or an array.
struct Memcpy3DOperand {
  int type;   // hipMemcpyOperandTypePointer (1) or Array (2)
  union {
    struct {
      void* ptr;
      size_t rowLength;
      size_t layerHeight;
      MemLocation locHint;
    } ptr;
    struct {
      void* array;
      size_t x, y, z;
    } array;
  } op;
};
struct Memcpy3DBatchOp {
  Memcpy3DOperand src;
  Memcpy3DOperand dst;
  Extent extent;
  int srcAccessOrder;
  unsigned int flags;
};
struct MemPoolProps {
  int allocType;
  int handleTypes;
  MemLocation location;
  void* win32SecurityAttributes;
  size_t maxSize;
  unsigned char reserved[56];
};
// hipMemPoolAttr.
enum MemPoolAttr : int {
  kPoolReuseFollowEventDependencies = 1,
  kPoolReuseAllowOpportunistic = 2,
  kPoolReuseAllowInternalDependencies = 3,
  kPoolReleaseThreshold = 4,
  kPoolReservedMemCurrent = 5,
  kPoolReservedMemHigh = 6,
  kPoolUsedMemCurrent = 7,
  kPoolUsedMemHigh = 8,
};

// ---- Graphs: what each kind of node is made from --------------------------------
//
// hipGraphNodeType.
enum GraphNodeType : int {
  kNodeKernel = 0,
  kNodeMemcpy = 1,
  kNodeMemset = 2,
  kNodeHost = 3,
  kNodeGraph = 4,
  kNodeEmpty = 5,
  kNodeWaitEvent = 6,
  kNodeEventRecord = 7,
  kNodeExtSemaphoreSignal = 8,
  kNodeExtSemaphoreWait = 9,
  kNodeMemAlloc = 10,
  kNodeMemFree = 11,
  kNodeMemcpyFromSymbol = 12,
  kNodeMemcpyToSymbol = 13,
  kNodeBatchMemOp = 14,
};
// hipKernelNodeParams.
struct KernelNodeParams {
  Dim3 blockDim;
  void** extra;
  void* func;
  Dim3 gridDim;
  void** kernelParams;
  unsigned int sharedMemBytes;
};
// hipMemsetParams: width in elements, pitch in bytes.
struct MemsetParams {
  void* dst;
  unsigned int elementSize;
  size_t height;
  size_t pitch;
  unsigned int value;
  size_t width;
};
// hipHostNodeParams.
struct HostNodeParams {
  void (*fn)(void*);
  void* userData;
};
// hipMemAllocNodeParams: dptr is written when the node is added.
struct MemAllocNodeParams {
  MemPoolProps poolProps;
  const MemAccessDesc* accessDescs;
  size_t accessDescCount;
  size_t bytesize;
  void* dptr;
};
// hipMemcpyNodeParams.
struct MemcpyNodeParams {
  int flags;
  int reserved[3];
  Memcpy3DParms copyParams;
};
// hipGraphNodeParams: a type and, by it, one of the node parameter structs.
struct GraphNodeParams {
  int type;
  int reserved0[3];
  union {
    long long reserved1[29];
    KernelNodeParams kernel;
    MemcpyNodeParams memcpy;
    MemsetParams memset;
    HostNodeParams host;
    void* graph;    // hipChildGraphNodeParams
    void* event;    // hipEventWaitNodeParams, hipEventRecordNodeParams
    MemAllocNodeParams alloc;
    void* free;     // hipMemFreeNodeParams
  };
  long long reserved2;
};
// hipGraphInstantiateParams.
struct GraphInstantiateParams {
  void* errNode_out;
  unsigned long long flags;
  int result_out;
  void* uploadStream;
};
// hipBatchMemOpNodeParams: its operations are hipStreamBatchMemOpParams, 48
// bytes each.
struct BatchMemOpNodeParams {
  void* ctx;
  unsigned int count;
  void* paramArray;
  unsigned int flags;
};
// hipExternalSemaphoreSignalNodeParams and hipExternalSemaphoreWaitNodeParams.
struct ExtSemaphoreNodeParams {
  void** extSemArray;
  const void* paramsArray;
  unsigned int numExtSems;
};

// hipIpcMemHandle_t: 64 bytes a process hands another.
struct IpcMemHandle {
  char reserved[64];
};

// hipDeviceAttribute_t: what hipDeviceGetAttribute is asked for, by the
// numbers hip_runtime_api.h gives them (the ones answered here; run_hip_abi.sh
// checks each against the header). Each is answered from the same device
// properties hipGetDeviceProperties returns.
enum class DeviceAttribute : int {
  kEccEnabled = 0,
  kAsyncEngineCount = 2,
  kCanMapHostMemory = 3,
  kCanUseHostPointerForRegisteredMem = 4,
  kClockRate = 5,
  kComputeMode = 6,
  kComputePreemptionSupported = 7,
  kConcurrentKernels = 8,
  kConcurrentManagedAccess = 9,
  kCooperativeLaunch = 10,
  kCooperativeMultiDeviceLaunch = 11,
  kDeviceOverlap = 12,
  kDirectManagedMemAccessFromHost = 13,
  kGlobalL1CacheSupported = 14,
  kHostNativeAtomicSupported = 15,
  kIntegrated = 16,
  kIsMultiGpuBoard = 17,
  kKernelExecTimeout = 18,
  kL2CacheSize = 19,
  kLocalL1CacheSupported = 20,
  kComputeCapabilityMajor = 23,
  kManagedMemory = 24,
  kMaxBlocksPerMultiProcessor = 25,
  kMaxBlockDimX = 26,
  kMaxBlockDimY = 27,
  kMaxBlockDimZ = 28,
  kMaxGridDimX = 29,
  kMaxGridDimY = 30,
  kMaxGridDimZ = 31,
  kMaxThreadsPerBlock = 56,
  kMaxThreadsPerMultiProcessor = 57,
  kMaxPitch = 58,
  kMemoryBusWidth = 59,
  kMemoryClockRate = 60,
  kComputeCapabilityMinor = 61,
  kMultiGpuBoardGroupID = 62,
  kMultiprocessorCount = 63,
  kPageableMemoryAccess = 65,
  kPageableMemoryAccessUsesHostPageTables = 66,
  kPciBusId = 67,
  kPciDeviceId = 68,
  kPciDomainID = 69,
  kPersistingL2CacheMaxSize = 70,
  kMaxRegistersPerBlock = 71,
  kMaxRegistersPerMultiprocessor = 72,
  kReservedSharedMemPerBlock = 73,
  kMaxSharedMemoryPerBlock = 74,
  kSharedMemPerBlockOptin = 75,
  kSharedMemPerMultiprocessor = 76,
  kSingleToDoublePrecisionPerfRatio = 77,
  kStreamPrioritiesSupported = 78,
  kSurfaceAlignment = 79,
  kTccDriver = 80,
  kTextureAlignment = 81,
  kTexturePitchAlignment = 82,
  kTotalConstantMemory = 83,
  kTotalGlobalMem = 84,
  kUnifiedAddressing = 85,
  kWarpSize = 87,
  kMemoryPoolsSupported = 88,
  kHostRegisterSupported = 90,
  kClockInstructionRate = 10000,
  kMaxSharedMemoryPerMultiprocessor = 10002,
  kCooperativeMultiDeviceUnmatchedFunc = 10007,
  kCooperativeMultiDeviceUnmatchedGridDim = 10008,
  kCooperativeMultiDeviceUnmatchedBlockDim = 10009,
  kCooperativeMultiDeviceUnmatchedSharedMem = 10010,
  kIsLargeBar = 10011,
  kAsicRevision = 10012,
  kPhysicalMultiProcessorCount = 10015,
  kCanUseStreamWaitValue = 10013,
  kImageSupport = 10014,
  kFineGrainSupport = 10016,
  // Answered from the properties' own fields.
  kAccessPolicyMaxWindowSize = 1,
  kLuid = 21,
  kLuidDeviceNodeMask = 22,
  kMaxSurface1D = 32,
  kMaxSurface1DLayered = 33,
  kMaxSurface2D = 34,
  kMaxSurface2DLayered = 35,
  kMaxSurface3D = 36,
  kMaxSurfaceCubemap = 37,
  kMaxSurfaceCubemapLayered = 38,
  kMaxTexture1DWidth = 39,
  kMaxTexture1DLayered = 40,
  kMaxTexture1DLinear = 41,
  kMaxTexture1DMipmap = 42,
  kMaxTexture2DWidth = 43,
  kMaxTexture2DHeight = 44,
  kMaxTexture2DGather = 45,
  kMaxTexture2DLayered = 46,
  kMaxTexture2DLinear = 47,
  kMaxTexture2DMipmap = 48,
  kMaxTexture3DWidth = 49,
  kMaxTexture3DHeight = 50,
  kMaxTexture3DDepth = 51,
  kMaxTexture3DAlt = 52,
  kMaxTextureCubemap = 53,
  kMaxTextureCubemapLayered = 54,
  kVirtualMemoryManagementSupported = 89,
  kMemoryPoolSupportedHandleTypes = 91,
  kHdpMemFlushCntl = 10005,   // a pointer, written over the int and the one after it
  kHdpRegFlushCntl = 10006,
  kWallClockRate = 10017,     // kHz
  kNumberOfXccs = 10018,
  kMaxAvailableVgprsPerThread = 10019,
  kPciChipId = 10020,
};

}  // namespace vgpu::amd::abi
