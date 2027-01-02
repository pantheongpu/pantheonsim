// NVML entry points the CUDA 13.3 to 13.5 headers declare and this shim does not implement (nvidia/docs/newer-cuda.md).
// They exist so that a program built with those toolkits loads, and each one refuses. No toolkit header is included, so this
// builds under any toolkit: the parameters are not read, and the status is returned as the int the enum is passed as.
#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

// In nvml_api.cpp: NVML's own checks (initialised, a real handle) come before NOT_SUPPORTED.
extern "C" int vgpu_nvml_refuse_device(void* device);
extern "C" int vgpu_nvml_refuse_system(void);

VGPU_EXPORT int nvmlDeviceGetAccountingStats_v2(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetAdaptiveTgpModeInfo_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetBBXTimeData_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetBankRemapperStatus_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetGpuFabricInfo_v4(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetGpuFabricInfo_v5(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetGpuUptime_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetMemoryLimits_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetNvLinkInfo_v3(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetNvLinkTelemetrySamples_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetNvlinkNvlePrivateInfo_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetNvlinkRemapTableInfo_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceGetRemappedRows_v2(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceLockNvlinkRemapTable_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDevicePerfMetricsGetSamples_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceSetAdaptiveTgpMode_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceSetMemoryLimits_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceSetNvlinkBwModeAsync_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceSetNvlinkNvleReady_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlDeviceSetupNvlinkNvleEncryptionKey_v1(void* device) { return vgpu_nvml_refuse_device(device); }
VGPU_EXPORT int nvmlEventSetGetContextCount_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlEventSetGetContextData_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlEventSetGetContextInfo_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlEventSetRegisterGpuOperationalEvents_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlEventSetWait_v3(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlSystemGetCPER_v1(void) { return vgpu_nvml_refuse_system(); }
VGPU_EXPORT int nvmlSystemGetConfComputeSettings_v2(void) { return vgpu_nvml_refuse_system(); }
