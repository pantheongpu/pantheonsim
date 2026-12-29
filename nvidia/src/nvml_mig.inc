// MIG entry points of libvgpunvml (included by nvml_api.cpp). The profiles and
// the state are vgpu/mig.hpp's; a MIG device handle answers the ordinary
// device queries through sample() there.
//
// A card whose partitioning is not simulated (mig_gpu says NOT_SUPPORTED)
// answers as the RTX 3060 did through NVIDIA's NVML 13.0 (WSL, getters only):
// arguments are checked first; a profile enumeration is NOT_SUPPORTED up to
// kMigLastProfile and INVALID_ARGUMENT above it; in a placements, capacity,
// instances or create call only profile 0 is NOT_SUPPORTED; no instance and no
// MIG device is found.
//
// Handles: a tag, the GPU's index, the GPU instance ID and the compute
// instance ID, packed; an ordinary device handle is index + 1, far below.

namespace {

nvmlReturn_t mig_error(vgpu::mig::Status s) {
  switch (s) {
    case vgpu::mig::Status::Ok: return NVML_SUCCESS;
    case vgpu::mig::Status::NotSupported:
    case vgpu::mig::Status::NotEnabled: return NVML_ERROR_NOT_SUPPORTED;
    case vgpu::mig::Status::NotFound: return NVML_ERROR_NOT_FOUND;
    case vgpu::mig::Status::NoRoom: return static_cast<nvmlReturn_t>(23);  // INSUFFICIENT_RESOURCES
    case vgpu::mig::Status::InUse: return NVML_ERROR_IN_USE;
    case vgpu::mig::Status::Invalid: break;
  }
  return NVML_ERROR_INVALID_ARGUMENT;
}

nvmlGpuInstance_t gi_handle(unsigned gpu, unsigned gi) {
  return reinterpret_cast<nvmlGpuInstance_t>(kGiTag | (uintptr_t{gpu} << 16) | (gi << 8));
}
nvmlComputeInstance_t ci_handle(unsigned gpu, unsigned gi, unsigned ci) {
  return reinterpret_cast<nvmlComputeInstance_t>(kCiTag | (uintptr_t{gpu} << 16) | (gi << 8) | ci);
}

// A GPU handle's device, its profile id and its MIG state. The profile id is
// empty on a card without MIG.
struct MigGpu {
  unsigned index = 0;
  const vgpu::telemetry::DeviceSample* d = nullptr;
  std::string id;
  vgpu::mig::State state;
};
nvmlReturn_t mig_gpu(nvmlDevice_t device, MigGpu* out) {
  refresh();
  if (!index_of(device, &out->index)) return bad(device);
  out->d = &g_snap.devices[out->index];
  out->id = vgpu::mig::device_id_for_name(out->d->name);
  if (out->id.empty()) return NVML_ERROR_NOT_SUPPORTED;
  out->state = vgpu::mig::load(out->d->uuid);
  return NVML_SUCCESS;
}

// The GPU instance a handle names, with its GPU and profile.
struct Gi {
  MigGpu gpu;
  vgpu::mig::GpuInstance instance;
  const vgpu::mig::GpuProfile* profile = nullptr;
};
nvmlReturn_t mig_gi(uintptr_t handle, uintptr_t tag, Gi* out) {
  if ((handle & kTagMask) != tag) return NVML_ERROR_INVALID_ARGUMENT;
  if (nvmlReturn_t r = mig_gpu(handle_for((handle >> 16) & 0xFF), &out->gpu)) return r;
  for (const auto& g : out->gpu.state.gpu)
    if (g.id == ((handle >> 8) & 0xFF)) {
      out->instance = g;
      out->profile = vgpu::mig::find_profile(out->gpu.id, g.profile);
      return out->profile ? NVML_SUCCESS : NVML_ERROR_NOT_FOUND;
    }
  return NVML_ERROR_NOT_FOUND;
}

bool mig_busy(const vgpu::telemetry::DeviceSample& d, unsigned gi, int ci) {
  for (uint32_t i = 0; i < d.proc_count && i < vgpu::telemetry::kMaxProcs; ++i)
    if (d.procs[i].mig_gi == gi + 1 && (ci < 0 || d.procs[i].mig_ci == static_cast<unsigned>(ci) + 1)) return true;
  return false;
}

const vgpu::mig::GpuProfile* by_nvml_profile(const std::string& id, unsigned nvml) {
  for (const auto& p : vgpu::mig::profiles(id))
    if (p.nvml == nvml) return &p;
  return nullptr;
}

// NVML_GPU_INSTANCE_PROFILE_COUNT is 0x11 in CUDA 13.2's nvml.h, and the card
// answers NOT_SUPPORTED for 0x11 itself: its driver knows one more.
constexpr unsigned int kMigLastProfile = 0x11;
nvmlReturn_t no_mig_enumeration(unsigned int profile) {
  return profile <= kMigLastProfile ? NVML_ERROR_NOT_SUPPORTED : NVML_ERROR_INVALID_ARGUMENT;
}
nvmlReturn_t no_mig_profile(unsigned int profile) {
  return profile == 0 ? NVML_ERROR_NOT_SUPPORTED : NVML_ERROR_INVALID_ARGUMENT;
}
#ifdef nvmlGpuInstanceProfileInfo_v2
// The card takes the v2 and the v3 version word (the two structs have one size)
// and calls any other INVALID_ARGUMENT.
bool mig_info_version(unsigned int v) {
  constexpr unsigned int size = sizeof(nvmlGpuInstanceProfileInfo_v2_t);
  return v == (size | (2u << 24)) || v == (size | (3u << 24));
}
#endif

template <class Info>
void fill_gi_info(const vgpu::mig::GpuProfile& p, Info* info) {
  info->id = p.id;
  info->isP2pSupported = 0;
  info->sliceCount = p.slices;
  info->instanceCount = p.instances;
  info->multiprocessorCount = p.sms;
  info->copyEngineCount = p.ce;
  info->decoderCount = p.dec;
  info->encoderCount = p.enc;
  info->jpegCount = p.jpeg;
  info->ofaCount = p.ofa;
  info->memorySizeMB = p.memory_mib;
}
template <class Info>
void fill_ci_info(const vgpu::mig::GpuProfile& p, unsigned slices, Info* info) {
  info->id = vgpu::mig::compute_profile_id(slices);
  info->sliceCount = slices;
  info->instanceCount = p.slices / slices;
  info->multiprocessorCount = vgpu::mig::compute_sms(p, slices);
  info->sharedCopyEngineCount = p.ce;
  info->sharedDecoderCount = p.dec;
  info->sharedEncoderCount = p.enc;
  info->sharedJpegCount = p.jpeg;
  info->sharedOfaCount = p.ofa;
}
unsigned ci_room(const vgpu::mig::GpuProfile& p, const vgpu::mig::GpuInstance& g, unsigned slices) {
  unsigned used = 0;
  for (const auto& c : g.compute) used += c.slices;
  return used < p.slices ? (p.slices - used) / slices : 0;
}

// A MIG device handle's device and instance.
bool mig_device(nvmlDevice_t device, unsigned* gpu, unsigned* gi, unsigned* ci) {
  const uintptr_t v = reinterpret_cast<uintptr_t>(device);
  if ((v & kTagMask) != kMigTag) return false;
  *gpu = (v >> 16) & 0xFF;
  *gi = (v >> 8) & 0xFF;
  *ci = v & 0xFF;
  return true;
}

// GetGpuInstanceId / GetComputeInstanceId of a device that is not a MIG device:
// NOT_SUPPORTED on a partitionable card, INVALID_ARGUMENT on the others.
nvmlReturn_t physical_instance_id(nvmlDevice_t device, const unsigned int* id) {
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED) return NVML_ERROR_INVALID_ARGUMENT;
  if (r) return r;
  return id ? NVML_ERROR_NOT_SUPPORTED : NVML_ERROR_INVALID_ARGUMENT;
}

}  // namespace

VGPU_EXPORT nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t device, unsigned int* current, unsigned int* pending) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !current || !pending ? NVML_ERROR_INVALID_ARGUMENT : NVML_ERROR_NOT_SUPPORTED;
  if (r) return r;
  if (!current || !pending) return NVML_ERROR_INVALID_ARGUMENT;
  *current = *pending = g.state.enabled ? NVML_DEVICE_MIG_ENABLE : NVML_DEVICE_MIG_DISABLE;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceSetMigMode(nvmlDevice_t device, unsigned int mode, nvmlReturn_t* activation) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return mode > NVML_DEVICE_MIG_ENABLE || !activation ? NVML_ERROR_INVALID_ARGUMENT : NVML_ERROR_NOT_SUPPORTED;
  if (r) return r;
  if (mode > NVML_DEVICE_MIG_ENABLE || !activation) return NVML_ERROR_INVALID_ARGUMENT;
  if (g.d->proc_count) return NVML_ERROR_IN_USE;
  *activation = mig_error(vgpu::mig::set_mode(g.id, g.d->uuid, mode == NVML_DEVICE_MIG_ENABLE));
  return *activation;
}

VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceProfileInfo(nvmlDevice_t device, unsigned int profile,
                                                             nvmlGpuInstanceProfileInfo_t* info) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !info ? NVML_ERROR_INVALID_ARGUMENT : no_mig_enumeration(profile);
  if (r) return r;
  if (!info) return NVML_ERROR_INVALID_ARGUMENT;
  const auto* p = by_nvml_profile(g.id, profile);
  if (!p) return NVML_ERROR_NOT_SUPPORTED;
  fill_gi_info(*p, info);
  return NVML_SUCCESS;
}
#ifdef nvmlGpuInstanceProfileInfo_v2
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceProfileInfoV(nvmlDevice_t device, unsigned int profile,
                                                              nvmlGpuInstanceProfileInfo_v2_t* info) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !info || !mig_info_version(info->version) ? NVML_ERROR_INVALID_ARGUMENT : no_mig_enumeration(profile);
  if (r) return r;
  if (!info) return NVML_ERROR_INVALID_ARGUMENT;
  if (info->version != nvmlGpuInstanceProfileInfo_v2) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  const auto* p = by_nvml_profile(g.id, profile);
  if (!p) return NVML_ERROR_NOT_SUPPORTED;
  fill_gi_info(*p, info);
  std::snprintf(info->name, sizeof info->name, "MIG %s", p->name);
  return NVML_SUCCESS;
}
#endif
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstancePossiblePlacements_v2(nvmlDevice_t device, unsigned int profileId,
                                                                       nvmlGpuInstancePlacement_t* placements,
                                                                       unsigned int* count) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !count ? NVML_ERROR_INVALID_ARGUMENT : no_mig_profile(profileId);
  if (r) return r;
  const auto* p = vgpu::mig::find_profile(g.id, profileId);
  if (!p || !count) return NVML_ERROR_INVALID_ARGUMENT;
  const std::vector<unsigned> at = vgpu::mig::free_placements(g.id, vgpu::mig::State{}, *p);
  if (placements)
    for (size_t i = 0; i < at.size(); ++i) placements[i] = {at[i], p->memory_slices};
  *count = static_cast<unsigned>(at.size());
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceRemainingCapacity(nvmlDevice_t device, unsigned int profileId,
                                                                   unsigned int* count) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !count ? NVML_ERROR_INVALID_ARGUMENT : no_mig_profile(profileId);
  if (r) return r;
  const auto* p = vgpu::mig::find_profile(g.id, profileId);
  if (!p || !count) return NVML_ERROR_INVALID_ARGUMENT;
  *count = vgpu::mig::remaining(g.id, g.state, *p);
  return NVML_SUCCESS;
}

namespace {
nvmlReturn_t create_gi(nvmlDevice_t device, unsigned profileId, int start, nvmlGpuInstance_t* out) {
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !out ? NVML_ERROR_INVALID_ARGUMENT : no_mig_profile(profileId);
  if (r) return r;
  if (!out) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned gi = 0;
  const auto s = vgpu::mig::create_gpu_instance(g.id, g.d->uuid, profileId, start, &gi);
  if (s == vgpu::mig::Status::Ok) *out = gi_handle(g.index, gi);
  return mig_error(s);
}
}  // namespace
VGPU_EXPORT nvmlReturn_t nvmlDeviceCreateGpuInstance(nvmlDevice_t device, unsigned int profileId,
                                                     nvmlGpuInstance_t* gpuInstance) {
  REQUIRE_INIT();
  return create_gi(device, profileId, -1, gpuInstance);
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceCreateGpuInstanceWithPlacement(nvmlDevice_t device, unsigned int profileId,
                                                                  const nvmlGpuInstancePlacement_t* placement,
                                                                  nvmlGpuInstance_t* gpuInstance) {
  REQUIRE_INIT();
  if (!placement) return NVML_ERROR_INVALID_ARGUMENT;
  return create_gi(device, profileId, static_cast<int>(placement->start), gpuInstance);
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceDestroy(nvmlGpuInstance_t gpuInstance) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  return mig_error(vgpu::mig::destroy_gpu_instance(g.gpu.d->uuid, g.instance.id));
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstances(nvmlDevice_t device, unsigned int profileId,
                                                   nvmlGpuInstance_t* gpuInstances, unsigned int* count) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !gpuInstances || !count ? NVML_ERROR_INVALID_ARGUMENT : no_mig_profile(profileId);
  if (r) return r;
  if (!gpuInstances || !count) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned n = 0;
  for (const auto& i : g.state.gpu)
    if (i.profile == profileId) gpuInstances[n++] = gi_handle(g.index, i.id);
  *count = n;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceById(nvmlDevice_t device, unsigned int id,
                                                      nvmlGpuInstance_t* gpuInstance) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !gpuInstance ? NVML_ERROR_INVALID_ARGUMENT : NVML_ERROR_NOT_FOUND;
  if (r) return r;
  if (!gpuInstance) return NVML_ERROR_INVALID_ARGUMENT;
  for (const auto& i : g.state.gpu)
    if (i.id == id) {
      *gpuInstance = gi_handle(g.index, id);
      return NVML_SUCCESS;
    }
  return NVML_ERROR_NOT_FOUND;
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetInfo(nvmlGpuInstance_t gpuInstance, nvmlGpuInstanceInfo_t* info) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  if (!info) return NVML_ERROR_INVALID_ARGUMENT;
  info->device = handle_for(g.gpu.index);
  info->id = g.instance.id;
  info->profileId = g.instance.profile;
  info->placement = {g.instance.start, g.profile->memory_slices};
  return NVML_SUCCESS;
}

VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstanceProfileInfo(nvmlGpuInstance_t gpuInstance,
                                                                      unsigned int profile, unsigned int engProfile,
                                                                      nvmlComputeInstanceProfileInfo_t* info) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  if (!info || engProfile != 0) return NVML_ERROR_INVALID_ARGUMENT;
  const unsigned slices = vgpu::mig::compute_profile_slices(profile);
  if (!slices || slices > g.profile->slices) return NVML_ERROR_NOT_SUPPORTED;
  fill_ci_info(*g.profile, slices, info);
  return NVML_SUCCESS;
}
#ifdef nvmlComputeInstanceProfileInfo_v2
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstanceProfileInfoV(nvmlGpuInstance_t gpuInstance,
                                                                       unsigned int profile, unsigned int engProfile,
                                                                       nvmlComputeInstanceProfileInfo_v2_t* info) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  if (!info || engProfile != 0) return NVML_ERROR_INVALID_ARGUMENT;
  if (info->version != nvmlComputeInstanceProfileInfo_v2) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  const unsigned slices = vgpu::mig::compute_profile_slices(profile);
  if (!slices || slices > g.profile->slices) return NVML_ERROR_NOT_SUPPORTED;
  fill_ci_info(*g.profile, slices, info);
  std::snprintf(info->name, sizeof info->name, "MIG %s", vgpu::mig::compute_name(*g.profile, slices).c_str());
  return NVML_SUCCESS;
}
#endif
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstanceRemainingCapacity(nvmlGpuInstance_t gpuInstance,
                                                                            unsigned int profileId,
                                                                            unsigned int* count) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  const unsigned slices = vgpu::mig::compute_profile_slices(profileId);
  if (!count || !slices || slices > g.profile->slices) return NVML_ERROR_INVALID_ARGUMENT;
  *count = ci_room(*g.profile, g.instance, slices);
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceCreateComputeInstance(nvmlGpuInstance_t gpuInstance, unsigned int profileId,
                                                              nvmlComputeInstance_t* computeInstance) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  const unsigned slices = vgpu::mig::compute_profile_slices(profileId);
  if (!computeInstance || !slices) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned ci = 0;
  const auto s = vgpu::mig::create_compute_instance(g.gpu.id, g.gpu.d->uuid, g.instance.id, slices, &ci);
  if (s == vgpu::mig::Status::Ok) *computeInstance = ci_handle(g.gpu.index, g.instance.id, ci);
  return mig_error(s);
}
VGPU_EXPORT nvmlReturn_t nvmlComputeInstanceDestroy(nvmlComputeInstance_t computeInstance) {
  REQUIRE_INIT();
  const uintptr_t v = reinterpret_cast<uintptr_t>(computeInstance);
  Gi g;
  if (nvmlReturn_t r = mig_gi(v, kCiTag, &g)) return r;
  if (mig_busy(*g.gpu.d, g.instance.id, static_cast<int>(v & 0xFF))) return NVML_ERROR_IN_USE;
  return mig_error(vgpu::mig::destroy_compute_instance(g.gpu.d->uuid, g.instance.id, v & 0xFF));
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstances(nvmlGpuInstance_t gpuInstance, unsigned int profileId,
                                                            nvmlComputeInstance_t* computeInstances,
                                                            unsigned int* count) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  if (!computeInstances || !count) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned n = 0;
  for (const auto& c : g.instance.compute)
    if (c.slices == vgpu::mig::compute_profile_slices(profileId))
      computeInstances[n++] = ci_handle(g.gpu.index, g.instance.id, c.id);
  *count = n;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstanceById(nvmlGpuInstance_t gpuInstance, unsigned int id,
                                                               nvmlComputeInstance_t* computeInstance) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  if (!computeInstance) return NVML_ERROR_INVALID_ARGUMENT;
  for (const auto& c : g.instance.compute)
    if (c.id == id) {
      *computeInstance = ci_handle(g.gpu.index, g.instance.id, id);
      return NVML_SUCCESS;
    }
  return NVML_ERROR_NOT_FOUND;
}
VGPU_EXPORT nvmlReturn_t nvmlComputeInstanceGetInfo_v2(nvmlComputeInstance_t computeInstance,
                                                       nvmlComputeInstanceInfo_t* info) {
  REQUIRE_INIT();
  const uintptr_t v = reinterpret_cast<uintptr_t>(computeInstance);
  Gi g;
  if (nvmlReturn_t r = mig_gi(v, kCiTag, &g)) return r;
  if (!info) return NVML_ERROR_INVALID_ARGUMENT;
  for (const auto& c : g.instance.compute)
    if (c.id == (v & 0xFF)) {
      info->device = handle_for(g.gpu.index);
      info->gpuInstance = gi_handle(g.gpu.index, g.instance.id);
      info->id = c.id;
      info->profileId = vgpu::mig::compute_profile_id(c.slices);
      info->placement = {c.start, c.slices};
      return NVML_SUCCESS;
    }
  return NVML_ERROR_NOT_FOUND;
}

VGPU_EXPORT nvmlReturn_t nvmlDeviceIsMigDeviceHandle(nvmlDevice_t device, unsigned int* isMig) {
  REQUIRE_INIT();
  if (!isMig) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned int idx, gi, ci;
  if (mig_device(device, &idx, &gi, &ci)) {
    *isMig = 1;
    return NVML_SUCCESS;
  }
  if (!index_of(device, &idx)) return bad(device);
  *isMig = 0;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t device, unsigned int* count) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED) {
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    *count = 0;
    return NVML_SUCCESS;
  }
  if (r) return r;
  if (!count) return NVML_ERROR_INVALID_ARGUMENT;
  *count = vgpu::mig::kComputeSlices;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetMigDeviceHandleByIndex(nvmlDevice_t device, unsigned int index,
                                                             nvmlDevice_t* migDevice) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r == NVML_ERROR_NOT_SUPPORTED)
    return !migDevice ? NVML_ERROR_INVALID_ARGUMENT : NVML_ERROR_NOT_FOUND;
  if (r) return r;
  if (!migDevice) return NVML_ERROR_INVALID_ARGUMENT;
  const auto all = vgpu::mig::devices(g.id, g.d->uuid);
  if (index >= all.size()) return NVML_ERROR_NOT_FOUND;
  *migDevice = mig_handle(g.index, all[index].gi, all[index].ci);
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetDeviceHandleFromMigDeviceHandle(nvmlDevice_t migDevice, nvmlDevice_t* device) {
  REQUIRE_INIT();
  unsigned int idx, gi, ci;
  if (!device || !mig_device(migDevice, &idx, &gi, &ci)) return NVML_ERROR_INVALID_ARGUMENT;
  *device = handle_for(idx);
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceId(nvmlDevice_t device, unsigned int* id) {
  REQUIRE_INIT();
  unsigned int idx, gi, ci;
  if (!mig_device(device, &idx, &gi, &ci)) return physical_instance_id(device, id);
  if (!id) return NVML_ERROR_INVALID_ARGUMENT;
  *id = gi;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetComputeInstanceId(nvmlDevice_t device, unsigned int* id) {
  REQUIRE_INIT();
  unsigned int idx, gi, ci;
  if (!mig_device(device, &idx, &gi, &ci)) return physical_instance_id(device, id);
  if (!id) return NVML_ERROR_INVALID_ARGUMENT;
  *id = ci;
  return NVML_SUCCESS;
}
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetAttributes_v2(nvmlDevice_t device, nvmlDeviceAttributes_t* a) {
  REQUIRE_INIT();
  unsigned int idx, gi, ci;
  if (!mig_device(device, &idx, &gi, &ci)) return NVML_ERROR_NOT_SUPPORTED;
  if (!a) return NVML_ERROR_INVALID_ARGUMENT;
  Gi g;
  if (nvmlReturn_t r = mig_gi(kGiTag | (uintptr_t{idx} << 16) | (gi << 8), kGiTag, &g)) return r;
  for (const auto& c : g.instance.compute)
    if (c.id == ci) {
      const auto& p = *g.profile;
      *a = {};
      a->multiprocessorCount = vgpu::mig::compute_sms(p, c.slices);
      a->sharedCopyEngineCount = p.ce;
      a->sharedDecoderCount = p.dec;
      a->sharedEncoderCount = p.enc;
      a->sharedJpegCount = p.jpeg;
      a->sharedOfaCount = p.ofa;
      a->gpuInstanceSliceCount = p.slices;
      a->computeInstanceSliceCount = c.slices;
      a->memorySizeMB = p.memory_mib;
      return NVML_SUCCESS;
    }
  return NVML_ERROR_NOT_FOUND;
}

// ---- The entry points nvidia-smi and mig-parted do not use -------------------

#if VGPU_NVML_13_0
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceProfileInfoByIdV(nvmlDevice_t device, unsigned int profileId,
                                                                  nvmlGpuInstanceProfileInfo_v2_t* info) {
  REQUIRE_INIT();
  MigGpu g;
  const nvmlReturn_t r = mig_gpu(device, &g);
  if (r && r != NVML_ERROR_NOT_SUPPORTED) return r;
  if (!info || !mig_info_version(info->version)) return NVML_ERROR_INVALID_ARGUMENT;
  if (r) return r;
  const auto* p = vgpu::mig::find_profile(g.id, profileId);
  if (!p) return NVML_ERROR_NOT_SUPPORTED;
  fill_gi_info(*p, info);
  std::snprintf(info->name, sizeof info->name, "MIG %s", p->name);
  return NVML_SUCCESS;
}
#endif
// Both spellings: the header's own unversioned name is an alias of _v2.
VGPU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstancePossiblePlacements(nvmlDevice_t device, unsigned int profileId,
                                                                    nvmlGpuInstancePlacement_t* placements,
                                                                    unsigned int* count) {
  return nvmlDeviceGetGpuInstancePossiblePlacements_v2(device, profileId, placements, count);
}
VGPU_EXPORT nvmlReturn_t nvmlComputeInstanceGetInfo(nvmlComputeInstance_t computeInstance,
                                                    nvmlComputeInstanceInfo_t* info) {
  return nvmlComputeInstanceGetInfo_v2(computeInstance, info);
}
// Choosing where a compute instance goes is not simulated: a real GPU instance
// answers NOT_SUPPORTED, anything else is an invalid handle.
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceGetComputeInstancePossiblePlacements(nvmlGpuInstance_t gpuInstance,
                                                                             unsigned int,
                                                                             nvmlComputeInstancePlacement_t*,
                                                                             unsigned int*) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  return NVML_ERROR_NOT_SUPPORTED;
}
VGPU_EXPORT nvmlReturn_t nvmlGpuInstanceCreateComputeInstanceWithPlacement(
    nvmlGpuInstance_t gpuInstance, unsigned int, const nvmlComputeInstancePlacement_t*, nvmlComputeInstance_t*) {
  REQUIRE_INIT();
  Gi g;
  if (nvmlReturn_t r = mig_gi(reinterpret_cast<uintptr_t>(gpuInstance), kGiTag, &g)) return r;
  return NVML_ERROR_NOT_SUPPORTED;
}
