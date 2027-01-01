// Round 30 part L (patch 0110, docs/amdcard-r30.md): turbo's GPU offload for simulated AMD (HIP) programs, on a real AMD card.
//
// VGPU_HOST_GPU_AMD=1 (off when not set; read directly, not through r28_env, so VGPU_HOST_GPU_DEFAULTS never turns it on) sends a HIP launch of a
// simulated program to a real AMD card of the same instruction set: the program's own code object is loaded there by ROCm's HIP (hipModuleLoadData),
// the simulator's device memory is put on the card at the same virtual addresses (HIP's virtual-memory calls reserve the simulator's device window),
// the kernel runs, and what the card holds afterwards is copied back. Write-through: the simulator's memory stays the truth between launches, and a
// launch the card cannot take runs in the simulator as before. Only under vgpu-enterprise --mode turbo (VGPU_ENTERPRISE_MODE=turbo).
//
// This header holds the rules that need no card (unit tested by tests/unit/test_turbo_amdcard_r30.cpp); the card side is
// amd/src/amdcard_r30.inc, included by the shim's hip_api.cpp.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vgpu::amdcard {

// A switch that is on: set, not empty, not "0".
inline bool switch_on(const char* v) { return v && *v && !(v[0] == '0' && !v[1]); }

// The base processor of a target or isa string: "amdgcn-amd-amdhsa--gfx1030:xnack-" and "gfx1030:sramecc+" give "gfx1030".
inline std::string base_isa(const std::string& t) {
  std::string s = t;
  if (const auto p = s.rfind("--"); p != std::string::npos) s = s.substr(p + 2);
  if (const auto p = s.find(':'); p != std::string::npos) s = s.substr(0, p);
  return s;
}

// The processors a generic target runs on (LLVM AMDGPUUsage, "Generic processors"): the RDNA ones and CDNA3/4's gfx9-4-generic (round 32 ran
// on an MI350X, gfx950).
inline bool generic_covers(const std::string& generic, const std::string& card) {
  static const char* const k103[] = {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"};
  static const char* const k101[] = {"gfx1010", "gfx1011", "gfx1012", "gfx1013"};
  static const char* const k11[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"};
  static const char* const k12[] = {"gfx1200", "gfx1201"};
  static const char* const k94[] = {"gfx940", "gfx941", "gfx942", "gfx950"};
  const auto in = [&](const char* const* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
      if (card == b[i]) return true;
    return false;
  };
  if (generic == "gfx10-3-generic") return in(k103, 7);
  if (generic == "gfx10-1-generic") return in(k101, 4);
  if (generic == "gfx11-generic") return in(k11, 8);
  if (generic == "gfx12-generic") return in(k12, 2);
  if (generic == "gfx9-4-generic") return in(k94, 4);
  return false;
}

// Whether a code object built for `object_isa` runs as it is on a card whose gcnArchName is `card_arch`: the same processor, or a generic target
// that covers it. A code object for another processor (gfx942 on an RX 6800, gfx1030 on an RX 6700 XT's gfx1031) is never translated: refused.
// A kernel descriptor symbol (<kernel>.kd): the loader's, never copied as a module variable.
inline bool kernel_descriptor(const std::string& name) {
  return name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0;
}

inline bool isa_runs_on(const std::string& object_isa, const std::string& card_arch) {
  const std::string o = base_isa(object_isa), c = base_isa(card_arch);
  if (o.empty() || c.empty()) return false;
  return o == c || generic_covers(o, c);
}

// (Round 37 part U, docs/amdverify-r37.md) The processor the ELF header names (e_flags, EF_AMDGPU_MACH; LLVM AMDGPUUsage), for a code object whose metadata has no
// target: none of hipBLASLt's has one, so every matrix product of PyTorch was refused as `arch`. Empty for a value this table does not have.
inline std::string isa_of_mach(uint32_t mach) {
  switch (mach) {
    case 0x30: return "gfx908";
    case 0x3f: return "gfx90a";
    case 0x4c: return "gfx942";
    case 0x4f: return "gfx950";
    case 0x5f: return "gfx9-4-generic";
    case 0x36: return "gfx1030";
    case 0x37: return "gfx1031";
    case 0x38: return "gfx1032";
    case 0x39: return "gfx1033";
    case 0x3e: return "gfx1034";
    case 0x3d: return "gfx1035";
    case 0x45: return "gfx1036";
    case 0x53: return "gfx10-3-generic";
    case 0x41: return "gfx1100";
    case 0x46: return "gfx1101";
    case 0x47: return "gfx1102";
    case 0x44: return "gfx1103";
    case 0x54: return "gfx11-generic";
    case 0x48: return "gfx1200";
    case 0x4e: return "gfx1201";
    case 0x59: return "gfx12-generic";
    default: return {};
  }
}

// Why a launch stays in the simulator. None: it goes to the card.
enum class Refusal : uint8_t {
  None,
  Arch,          // the code object is not for the card's processor
  HsaPacket,     // an HSA dispatch packet (its kernarg segment is the caller's, hidden arguments and all)
  Cooperative,   // a cooperative launch (grid barrier)
  Hostcall,      // the kernel takes the hostcall or printf buffer (device printf, malloc through hostcall)
  Heap,          // the kernel takes the device heap (hidden_heap_v1)
  Multigrid,     // the kernel takes the multi-grid sync argument
  GridItems,     // a grid in work-items that is not whole work-groups (hipExtModuleLaunchKernel)
  Peers,         // the device reaches a peer's memory
  Linked,        // a module made by hipLinkComplete (its kernels are other modules')
  HostMemory,    // the device has host memory mapped (managed or registered buffers live outside its window)
  Profiler,      // a profiler is attached (it is told what the simulator counted)
  NoImage,       // the shim did not keep the module's code object (loaded before the card path was on)
  CardLoad,      // the card's HIP did not load the module or find the kernel
  Memory,        // the card could not back the memory the launch needs
  CardError,     // the card's HIP failed the launch or a copy
  Gate,          // (round 33 part G, VGPU_HOST_GPU_AMD_GATE=1) the simulator is estimated faster than the card's start, copies and launch
  Hung,          // (round 36 part O) the card did not answer within the time limit, at this launch or an earlier one
  Count
};

inline const char* refusal_name(Refusal r) {
  switch (r) {
    case Refusal::None: return "card";
    case Refusal::Arch: return "arch";
    case Refusal::HsaPacket: return "hsa_packet";
    case Refusal::Cooperative: return "cooperative";
    case Refusal::Hostcall: return "hostcall";
    case Refusal::Heap: return "heap";
    case Refusal::Multigrid: return "multigrid";
    case Refusal::GridItems: return "grid_items";
    case Refusal::Peers: return "peers";
    case Refusal::Linked: return "linked";
    case Refusal::HostMemory: return "host_memory";
    case Refusal::Profiler: return "profiler";
    case Refusal::NoImage: return "no_image";
    case Refusal::CardLoad: return "card_load";
    case Refusal::Memory: return "memory";
    case Refusal::CardError: return "card_error";
    case Refusal::Gate: return "gate";
    case Refusal::Hung: return "hung";
    case Refusal::Count: break;
  }
  return "?";
}

// What the launch-shape rules look at, without the shim's types.
struct LaunchShape {
  bool hsa_packet = false, cooperative = false, grid_items = false, peers = false, linked = false, host_memory = false, profiler = false;
  bool admit_hostcall = false;             // (round 37 part V, VGPU_HOST_GPU_AMD_ADMIT) the card's HIP serves the kernel's hostcalls
  std::vector<std::string> hidden_kinds;   // the kernel's hidden argument kinds, from its metadata
};

// The first rule a launch fails, in a fixed order (the arch is checked by the caller, which knows the card).
inline Refusal shape_refusal(const LaunchShape& s) {
  if (s.hsa_packet) return Refusal::HsaPacket;
  if (s.cooperative) return Refusal::Cooperative;
  if (s.grid_items) return Refusal::GridItems;
  if (s.peers) return Refusal::Peers;
  if (s.linked) return Refusal::Linked;
  if (s.profiler) return Refusal::Profiler;
  if (s.host_memory) return Refusal::HostMemory;
  for (const std::string& k : s.hidden_kinds) {
    if (k == "hidden_hostcall_buffer" && s.admit_hostcall) continue;
    if (k == "hidden_hostcall_buffer" || k == "hidden_printf_buffer") return Refusal::Hostcall;
    if (k == "hidden_heap_v1") return Refusal::Heap;
    if (k == "hidden_multigrid_sync_arg") return Refusal::Multigrid;
  }
  return Refusal::None;
}

// The bytes of the program's own arguments in a kernarg segment: up to the end of the last argument that is not hidden. The card's HIP fills the
// hidden ones itself. `all` is the segment's size, used when the metadata names no argument.
struct ArgSpan {
  uint32_t offset = 0, size = 0;
  bool hidden = false;
};
inline uint32_t explicit_bytes(const std::vector<ArgSpan>& args, uint32_t all) {
  if (args.empty()) return all;
  uint32_t n = 0;
  for (const ArgSpan& a : args)
    if (!a.hidden && a.offset + a.size > n) n = a.offset + a.size;
  return n;
}

// The 2 MiB granule end that covers `hi`, from the window's base (the card maps whole granules).
inline uint64_t granule_end(uint64_t hi, uint64_t granule) { return (hi + granule - 1) / granule * granule; }

// (round 36 part T) How much of a copy of `len` bytes at `at` stays inside one mapped piece of the window [base, end): all of it outside the window.
inline uint64_t piece_len(uint64_t at, uint64_t len, uint64_t base, uint64_t end, uint64_t chunk) {
  if (at < base || at >= end) return len;
  const uint64_t left = chunk - (at - base) % chunk;
  return len < left ? len : left;
}

}  // namespace vgpu::amdcard

#include "vgpu/amdcard_r36_watch.hpp"   // (round 36 part O: the time limit of the card's calls)
#include "vgpu/amdcard_r33.hpp"   // (round 33 part G: delta copies and the size gate; included here so hip_api.cpp needs no new patch)
#include "vgpu/amdcard_r37.hpp"   // (round 37 part V: ADMIT, RESIDENT, QUEUE)
