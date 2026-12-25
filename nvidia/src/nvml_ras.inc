// NVML: ECC, page retirement, row remapping, accounting, encoder, samples. See nvml_common.inc.
//
// ECC counts, retired pages, remapped rows and PCIe counters come from the
// machine's reliability state (vgpu/ras.hpp), which `vgpu fault` and faults
// delivered to running kernels write, so every number here is zero until
// something is injected. Processes and memory come from the telemetry sample.
// Measurements named below are the RTX 3060's, through NVIDIA's NVML 13.0 (WSL
// driver 596.36); datacenter answers follow the nvml.h documentation.

namespace {

#if defined(VGPU_NVML_12_4)  // as its callers are
vgpu::ras::State read_ras(const vgpu::telemetry::DeviceSample& d) {
  try {
    return vgpu::ras::read(d.uuid);
  } catch (const std::exception&) {
    return vgpu::ras::State{};
  }
}
#endif

unsigned long long ras_now_us() {
  return static_cast<unsigned long long>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

// ---- retired pages ----------------------------------------------------------
//
// The reliability state counts retired pages by cause but does not name them. A
// page needs an address and a time, so the pages are named here, once, when NVML
// first sees them: an address derived from the device's UUID (a 4 KiB-aligned
// address inside its memory, different for every page and stable for the life of
// the card) and the time they were first seen, kept in the device's persistent
// settings so a later process lists the same pages. The time is therefore when
// NVML noticed the retirement, not when it happened: the simulator does not
// timestamp an injection per page.
struct RetiredPage {
  unsigned long long address, timestamp;
  int cause;   // 0 multiple single-bit errors, 1 double-bit error
};

}  // namespace

/* ---- row remapping (HBM cards) ---- */

// How many banks have each degree of remapping headroom. A part's bank count is
// not in any datasheet this project uses, so there is no histogram to give.
#if defined(VGPU_NVML_13_0)
// TPC and channel repair: the card (Ampere) answers nothing pending, and nothing
// here ever needs repair. Turing has no such repair.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetRepairStatus(nvmlDevice_t device, nvmlRepairStatus_t* status) {
  NVML_DEV(device);
  NVML_ARG(status);
  NVML_VERSION(status, nvmlRepairStatus_v1);
  if (d->cc_major < 8) return NVML_ERROR_NOT_SUPPORTED;
  status->bChannelRepairPending = 0;
  status->bTpcRepairPending = 0;
  return NVML_SUCCESS;
}
#endif
#if defined(VGPU_NVML_13_2)
// Hopper and newer: set once a row remap has failed, which is memory the GPU can
// no longer repair.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetUnrepairableMemoryFlag_v1(nvmlDevice_t device,
                                                                nvmlUnrepairableMemoryStatus_v1_t* status) {
  NVML_DEV(device);
  NVML_ARG(status);
  if (d->cc_major < 9) return NVML_ERROR_NOT_SUPPORTED;
  status->bUnrepairableMemory = read_ras(*d).lifetime.rows_failure ? 1 : 0;
  return NVML_SUCCESS;
}
#endif

/* ---- ECC ---- */

#if defined(VGPU_NVML_12_4)
// SRAM ECC error status (Ampere and newer): the counts of the on-chip memories,
// aggregate and since the driver loaded. The card answers all zeros, a GeForce
// with no ECC included. Detected single-bit errors are the corrected count and
// double-bit errors the uncorrectable SEC-DED one; the per-unit buckets are not
// tracked and stay zero.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetSramEccErrorStatus(nvmlDevice_t device, nvmlEccSramErrorStatus_t* status) {
  NVML_DEV(device);
  NVML_ARG(status);
  NVML_VERSION(status, nvmlEccSramErrorStatus_v1);
  if (d->cc_major < 8) return NVML_ERROR_NOT_SUPPORTED;
  const vgpu::ras::State st = read_ras(*d);
  const int sram = static_cast<int>(vgpu::ras::Location::Sram);
  std::memset(status, 0, sizeof *status);
  status->version = nvmlEccSramErrorStatus_v1;
  status->aggregateCor = st.lifetime.ecc[0][sram];
  status->aggregateUncSecDed = st.lifetime.ecc[1][sram];
  status->volatileCor = st.since_load.ecc[0][sram];
  status->volatileUncSecDed = st.since_load.ecc[1][sram];
  return NVML_SUCCESS;
}
#endif
#if defined(VGPU_NVML_13_0)
// Blackwell only, and only with ECC on; the unique errors are not tracked, so
// the list is empty.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetSramUniqueUncorrectedEccErrorCounts(
    nvmlDevice_t device, nvmlEccSramUniqueUncorrectedErrorCounts_t* counts) {
  NVML_DEV(device);
  NVML_ARG(counts);
  NVML_VERSION(counts, nvmlEccSramUniqueUncorrectedErrorCounts_v1);
  if (d->cc_major < 10 || !d->ecc_enabled) return NVML_ERROR_NOT_SUPPORTED;
  counts->entryCount = 0;
  return NVML_SUCCESS;
}
#endif

/* ---- processes ---- */

namespace {
// The v1 process records: the process id and its memory, nothing else.
nvmlReturn_t processes_v1(nvmlDevice_t device, bool compute, unsigned int* infoCount, nvmlProcessInfo_v1_t* infos) {
  NVML_DEV(device);
  NVML_ARG(infoCount);
  const unsigned have = compute ? d->proc_count : 0;
  if (!infos || *infoCount < have) {
    *infoCount = have;
    return have ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
  }
  for (unsigned i = 0; i < have; ++i) {
    infos[i].pid = d->procs[i].pid;
    infos[i].usedGpuMemory = d->procs[i].used_bytes;
  }
  *infoCount = have;
  return NVML_SUCCESS;
}
}  // namespace
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                              nvmlProcessInfo_v1_t* infos) {
  return processes_v1(device, true, infoCount, infos);
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                               nvmlProcessInfo_v1_t* infos) {
  return processes_v1(device, false, infoCount, infos);
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetMPSComputeRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                                 nvmlProcessInfo_v1_t* infos) {
  return processes_v1(device, false, infoCount, infos);
}
#if defined(VGPU_NVML_12_4)
// Process details (Hopper and newer; the card, Ampere, says NOT_SUPPORTED): the
// compute processes (mode 0) with their memory, no instance ids, no protected
// memory; graphics (1) and MPS (2) have none.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetRunningProcessDetailList(nvmlDevice_t device, nvmlProcessDetailList_t* plist) {
  NVML_DEV(device);
  NVML_ARG(plist);
  NVML_VERSION(plist, nvmlProcessDetailList_v1);
  if (plist->mode > 2) return NVML_ERROR_INVALID_ARGUMENT;
  if (d->cc_major < 9) return NVML_ERROR_NOT_SUPPORTED;
  const unsigned have = plist->mode == 0 ? d->proc_count : 0;
  if (!plist->procArray || plist->numProcArrayEntries < have) {
    plist->numProcArrayEntries = have;
    return have ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
  }
  for (unsigned i = 0; i < have; ++i) {
    nvmlProcessDetail_v1_t& p = plist->procArray[i];
    std::memset(&p, 0, sizeof p);
    p.pid = d->procs[i].pid;
    p.usedGpuMemory = d->procs[i].used_bytes;
    p.gpuInstanceId = 0xFFFFFFFFu;
    p.computeInstanceId = 0xFFFFFFFFu;
  }
  plist->numProcArrayEntries = have;
  return NVML_SUCCESS;
}
// Per-process utilization: VirtualGPU measures the device's utilization and has no
// per-process share of it, so there are never samples to return -- the answer
// nvmlDeviceGetProcessUtilization gives. The card answers INSUFFICIENT_SIZE for
// the NULL array the caller sizes with first.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetProcessesUtilizationInfo(nvmlDevice_t device,
                                                               nvmlProcessesUtilizationInfo_t* info) {
  NVML_DEV(device);
  NVML_ARG(info);
  NVML_VERSION(info, nvmlProcessesUtilizationInfo_v1);
  info->processSamplesCount = 0;
  return info->procUtilArray ? NVML_ERROR_NOT_FOUND : NVML_ERROR_INSUFFICIENT_SIZE;
}
#endif

/* ---- video engines, frame buffer capture, utilization ---- */

namespace {
// Engines present, from the profile: NVENC and NVDEC; the JPEG engine arrived
// with Ampere and the optical flow accelerator with Turing.
bool has_encoder(const vgpu::telemetry::DeviceSample& d) { return nvml_facts(d).nvenc; }
bool has_decoder(const vgpu::telemetry::DeviceSample& d) { return nvml_facts(d).nvdec; }
bool has_jpeg(const vgpu::telemetry::DeviceSample& d) { return d.cc_major >= 8; }
bool has_ofa(const vgpu::telemetry::DeviceSample& d) {
  return d.cc_major > 7 || (d.cc_major == 7 && d.cc_minor >= 5);
}
}  // namespace

// The sampling period of the engine utilization queries: 200 ms, as measured.
// An engine nobody drives reads 0; none of the simulated programs encodes. The
// card answers 0 for all four engines; this used to be NOT_SUPPORTED for the
// encoder and decoder, which the card shows was wrong.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                         unsigned int* samplingPeriodUs) {
  NVML_DEV(device);
  if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_encoder(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *utilization = 0;
  *samplingPeriodUs = 200000;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetDecoderUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                         unsigned int* samplingPeriodUs) {
  NVML_DEV(device);
  if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_decoder(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *utilization = 0;
  *samplingPeriodUs = 200000;
  return NVML_SUCCESS;
}
#if defined(VGPU_NVML_12_4)
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetJpgUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                     unsigned int* samplingPeriodUs) {
  NVML_DEV(device);
  if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_jpeg(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *utilization = 0;
  *samplingPeriodUs = 200000;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetOfaUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                     unsigned int* samplingPeriodUs) {
  NVML_DEV(device);
  if (!utilization || !samplingPeriodUs) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_ofa(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *utilization = 0;
  *samplingPeriodUs = 200000;
  return NVML_SUCCESS;
}
#endif
// How many more encode sessions the GPU takes, in percent of one engine: 100 for a
// free codec. Measured on the card: H264 and HEVC 100, AV1 NOT_SUPPORTED (Ada and
// newer have AV1 encoders), any other type INVALID_ARGUMENT.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderCapacity(nvmlDevice_t device, nvmlEncoderType_t encoderQueryType,
                                                      unsigned int* encoderCapacity) {
  NVML_DEV(device);
  NVML_ARG(encoderCapacity);
  const int t = static_cast<int>(encoderQueryType);
  if (t < 0 || t > 2) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_encoder(*d) || (t == 2 && !(d->cc_major > 8 || (d->cc_major == 8 && d->cc_minor >= 9))))
    return NVML_ERROR_NOT_SUPPORTED;
  *encoderCapacity = 100;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderStats(nvmlDevice_t device, unsigned int* sessionCount,
                                                   unsigned int* averageFps, unsigned int* averageLatency) {
  NVML_DEV(device);
  if (!sessionCount || !averageFps || !averageLatency) return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_encoder(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *sessionCount = *averageFps = *averageLatency = 0;
  return NVML_SUCCESS;
}
// No program encodes here: no sessions, as the card (nothing encoding) answers.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderSessions(nvmlDevice_t device, unsigned int* sessionCount,
                                                      nvmlEncoderSessionInfo_t* sessionInfos) {
  NVML_DEV(device);
  NVML_ARG(sessionCount);
  (void)sessionInfos;
  if (!has_encoder(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *sessionCount = 0;
  return NVML_SUCCESS;
}
// NvFBC (frame buffer capture) is a GeForce and workstation feature: nothing
// captures here (sessions and statistics are zero, as on the card); a datacenter
// board does not offer it.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetFBCStats(nvmlDevice_t device, nvmlFBCStats_t* fbcStats) {
  NVML_DEV(device);
  NVML_ARG(fbcStats);
  if (!consumer(*d)) return NVML_ERROR_NOT_SUPPORTED;
  std::memset(fbcStats, 0, sizeof *fbcStats);
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetFBCSessions(nvmlDevice_t device, unsigned int* sessionCount,
                                                  nvmlFBCSessionInfo_t* sessionInfo) {
  NVML_DEV(device);
  NVML_ARG(sessionCount);
  (void)sessionInfo;
  if (!consumer(*d)) return NVML_ERROR_NOT_SUPPORTED;
  *sessionCount = 0;
  return NVML_SUCCESS;
}

/* ---- samples ----
 *
 * The driver keeps a buffer of recent readings at a high rate. The telemetry
 * keeps the latest reading only, so a query finds one sample, the current value,
 * stamped now, and none if the caller has already seen a sample from this
 * microsecond.
 */
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetSamples(nvmlDevice_t device, nvmlSamplingType_t type,
                                              unsigned long long lastSeenTimeStamp, nvmlValueType_t* sampleValType,
                                              unsigned int* sampleCount, nvmlSample_t* samples) {
  NVML_DEV(device);
  if (!sampleValType || !sampleCount) return NVML_ERROR_INVALID_ARGUMENT;
  const int t = static_cast<int>(type);
  if (t < 0 || t >= 10) return NVML_ERROR_INVALID_ARGUMENT;
  if (samples && *sampleCount == 0) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned value = 0;
  switch (t) {
    case 0: value = d->power_mw; break;                                                // total power
    case 1: value = d->utilization_gpu; break;
    case 2: value = d->utilization_mem; break;
    case 3: if (!has_encoder(*d)) return NVML_ERROR_NOT_SUPPORTED; break;
    case 4: if (!has_decoder(*d)) return NVML_ERROR_NOT_SUPPORTED; break;
    case 5: value = d->sm_clock_mhz; break;                                            // processor clock
    case 6: value = d->mem_clock_mhz; break;
    case 7: return NVML_ERROR_NOT_SUPPORTED;                                           // a Grace Hopper module's power
    case 8: if (!has_jpeg(*d)) return NVML_ERROR_NOT_SUPPORTED; break;
    default: if (!has_ofa(*d)) return NVML_ERROR_NOT_SUPPORTED; break;
  }
  const unsigned long long now = ras_now_us();
  *sampleValType = NVML_VALUE_TYPE_UNSIGNED_INT;
  if (lastSeenTimeStamp >= now) {
    *sampleCount = 0;
    return NVML_ERROR_NOT_FOUND;
  }
  if (samples) {
    samples[0].timeStamp = now;
    samples[0].sampleValue.uiVal = value;
  }
  *sampleCount = 1;
  return NVML_SUCCESS;
}
