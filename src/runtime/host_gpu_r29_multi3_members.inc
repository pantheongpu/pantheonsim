// ---- round 29 part G (patch 0111, docs/multi3-r29.md): Impl members for several cards on a fast link --------------------------------------------
// Included inside struct Runtime::Impl. The rules are vgpu/host_gpu_r29_multi3.hpp; the process-wide side (the pair table, the grants of 0082's copy
// hook, the summary line) is src/runtime/host_gpu_r29_multi3.inc. With VGPU_HOST_GPU_MULTI3 off: r29m3_on_backed returns at its first test and
// r29m3_policy_keeps is policy_pays as before.

// Every range back_gaps backed on this card, in order ([lo, size)): a window granted to a peer card later is granted range by range, as it was mapped.
std::vector<std::pair<uint64_t, uint64_t>> r29m3_backed;
uint64_t r29m3_granted = 0;   // the machine cards (driver device numbers) this window is granted to, besides its own
bool r29m3_endpoint = false;  // an end of a copy between two carded devices with the switch on: (b)'s peer pricing (written under this device's gate lock)

// cuMemSetAccess of [lo, lo + size) for this card and every card of `mask`. False: the driver refused (the range keeps its own card's access).
bool r29m3_grant(uint64_t lo, uint64_t size, uint64_t mask);

// back_gaps, after the range is mapped and granted to its own card: recorded, and granted to the peer cards this window already joined.
void r29m3_on_backed(uint64_t lo, uint64_t size) {
  if (!r29multi3_process_switches().on) return;
  r29m3_backed.emplace_back(lo, size);
  if (r29m3_granted) r29m3_grant(lo, size, r29m3_granted);
}

// The policy's cost test (try_launch): true keeps the launch in the simulator. Off, or a device that was never an end of a copy between two carded
// devices: policy_pays with every tracked byte, as before. Else (b): what this launch pushes now, paid once (r29multi3_policy).
bool r29m3_policy_keeps(uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes);

// (round 34 part E, patch 0131, docs/multipol-r34.md; src/runtime/host_gpu_r34_multipol.inc) VGPU_HOST_GPU_MULTIPOLICY: the address check of each kernel
// launched behind a peer link (by module view and name; under the gate lock), the endpoint's rent, and the members that use them.
std::map<std::pair<const void*, std::string>, r34mp::PeerVerdict> r34mp_peer;
r34mp::Rent r34mp_rent;
Decision r34mp_gate(Decision d, const ptx::EntryFn& fn, const char* blocker);
bool r34mp_peer_safe(const ptx::EntryFn& fn);
bool r34mp_policy_keeps(const std::string& kernel, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes);

// (round 34 part N, patch 0135, docs/qwen4speed-r34.md; vgpu/host_gpu_r34_krent.hpp) VGPU_HOST_GPU_KRENT: each kernel's account of the simulator's time
// of its launches the cost test kept (by name; under this device's gate lock), and the second pricing called by r34mp_policy_keeps.
std::map<std::string, r34mp::Rent> r34kr_rent;
std::map<std::string, r34krent::Guard> r34kr_guard;   // (round 36 part S: VGPU_HOST_GPU_KRENT_GUARD, docs/keepwalk-r36.md)
bool r34kr_keeps(const std::string& kernel, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes);
