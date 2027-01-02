// Round 28 part Z (patch 0082, docs/multi2-r28.md): more than one host card. The rules of vgpu/host_gpu_r28_multi2.hpp: the switches, when a copy
// between two devices is made card to card and which destination chunks are pushed first, when a peer link stops keeping launches in the simulator,
// and the slot of a window. No driver, no card (the card side is step 16 of nvidia/tests/e2e/run_host_gpu_multi_stub.sh, with the stand-in driver).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_multi2.hpp"
#include "vgpu/host_gpu_track.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
R28Multi2Switches with(std::map<std::string, std::string> e) {
  e.emplace("VGPU_HOST_GPU_DEFAULTS", "0");   // (round 34: these cases pin the old defaults; MULTIPOLICY, a default now, turns the copy path on: test_turbo_multipol_r34)
  g_env = std::move(e);
  return r28multi2_switches(env);
}
constexpr Where H = Where::Host, C = Where::Card, B = Where::Both;
}  // namespace

VTEST(the_switches_are_off_unless_asked_for) {
  const R28Multi2Switches s = with({});
  VCHECK(!s.on && !s.peer_trust && !s.memo && s.min_bytes == 0);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI2", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI2", ""}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI2", "1"}}).on);
  // The trust switch needs the copy switch, and only "trust" turns it on.
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI2_PEER", "trust"}}).peer_trust);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI2", "1"}, {"VGPU_HOST_GPU_MULTI2_PEER", "trust"}}).peer_trust);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI2", "1"}, {"VGPU_HOST_GPU_MULTI2_PEER", "1"}}).peer_trust);
  VCHECK(with({{"VGPU_MEMO", "1"}}).memo);
  VCHECK(!with({{"VGPU_MEMO", "0"}}).memo);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI2_MIN_BYTES", "4096"}}).min_bytes == 4096);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI2_MIN_BYTES", "4k"}}).min_bytes == 0);   // (not a count: the default)
}

VTEST(a_source_chunk_only_the_simulator_holds_keeps_the_copy_in_the_simulator) {
  VCHECK(r28multi2_plan({C, H}, {H}, true, true, 0).why == R28M2Why::SrcHost);
  VCHECK(r28multi2_plan({H}, {C}, true, true, 5).why == R28M2Why::SrcHost);
  VCHECK(r28multi2_plan({}, {H}, true, true, 0).why == R28M2Why::SrcRange);
  VCHECK(r28multi2_plan({C}, {}, true, true, 0).why == R28M2Why::DstRange);
}

VTEST(a_source_on_both_sides_goes_card_to_card_only_when_the_destination_card_holds_something) {
  // Both: the simulator's copy pulls nothing; the card's copy pays only when the destination's next user is its card (it holds chunks already).
  VCHECK(r28multi2_plan({B, B}, {H}, true, true, 0).why == R28M2Why::NothingOnCard);
  VCHECK(r28multi2_plan({B, B}, {H}, true, true, 1).why == R28M2Why::Card);
  // A chunk only the card holds: the simulator's copy would pull it, so the card copies.
  VCHECK(r28multi2_plan({B, C}, {H}, true, true, 0).why == R28M2Why::Card);
}

VTEST(a_destination_chunk_covered_in_part_with_a_stale_card_copy_is_pushed_first) {
  R28M2Plan p = r28multi2_plan({C}, {H}, false, false, 0);
  VCHECK(p.why == R28M2Why::Card && p.push_first && !p.push_last);   // (one chunk: first and last are the same, pushed once)
  p = r28multi2_plan({C}, {H, H, H}, false, false, 0);
  VCHECK(p.push_first && p.push_last);
  p = r28multi2_plan({C}, {H, H, H}, true, false, 0);
  VCHECK(!p.push_first && p.push_last);
  p = r28multi2_plan({C}, {H, H}, true, true, 0);   // (covered whole: overwritten, nothing to push)
  VCHECK(!p.push_first && !p.push_last);
  p = r28multi2_plan({C}, {C, B}, false, false, 2);   // (the card copy is current: nothing to push)
  VCHECK(!p.push_first && !p.push_last);
}

VTEST(the_destination_span_as_the_runtime_takes_it) {
  // 64 ints of a 256-byte allocation, 16 bytes copied at its start: the one chunk is covered in part (the program's copy2 step).
  const ChunkSpan sp = chunk_span(0x1000, 256, 0x1000, 16);
  VCHECK(sp.any && sp.first == 0 && sp.last == 0 && !sp.first_whole);
  const R28M2Plan p = r28multi2_plan({C}, {H}, sp.first_whole, sp.last_whole, 0);
  VCHECK(p.why == R28M2Why::Card && p.push_first);
  // The whole allocation: covered whole, though its one chunk is shorter than 64 KiB.
  const ChunkSpan all = chunk_span(0x1000, 256, 0x1000, 256);
  VCHECK(all.first_whole && all.last_whole);
}

VTEST(only_the_peer_link_answer_is_let_through_and_only_under_trust) {
  const R28Multi2Switches trust = with({{"VGPU_HOST_GPU_MULTI2", "1"}, {"VGPU_HOST_GPU_MULTI2_PEER", "trust"}});
  const R28Multi2Switches on = with({{"VGPU_HOST_GPU_MULTI2", "1"}});
  // (the text MemoryManager::card_blocker gives for a peer link, src/core/memory.cpp)
  const char* peer = "peer access links this device's memory with another device's, which the card copy would lack";
  VCHECK(r28multi2_peer_admits(trust, peer));
  VCHECK(!r28multi2_peer_admits(on, peer));
  VCHECK(!r28multi2_peer_admits(with({}), peer));
  VCHECK(!r28multi2_peer_admits(trust, nullptr));
  VCHECK(!r28multi2_peer_admits(trust, "the device heap (kernel malloc) holds device memory the card copy would lack"));
  VCHECK(!r28multi2_peer_admits(trust, "memory shared with another process (IPC) is outside the card copy"));
  VCHECK(!r28multi2_peer_admits(trust, "virtual memory mappings (cuMemMap) hold device memory the card copy would lack"));
}

VTEST(a_window_names_its_slot_and_locks_go_in_slot_order) {
  VCHECK(r28multi2_slot_of(vgpu::kDeviceVaBase) == 0);
  VCHECK(r28multi2_slot_of(vgpu::kDeviceVaBase + 3 * vgpu::kDeviceVaStride) == 3);
  VCHECK(r28multi2_slot_of(vgpu::kDeviceVaBase + vgpu::kDeviceVaWindows * vgpu::kDeviceVaStride) == -1);
  VCHECK(r28multi2_slot_of(vgpu::kDeviceVaBase + 4096) == -1);   // (not a window's base)
  VCHECK(r28multi2_slot_of(0) == -1);
  VCHECK(r28multi2_lock_first(0, 1) && !r28multi2_lock_first(1, 0));
}

VTEST(every_reason_has_a_name_for_the_summary_line) {
  for (unsigned i = 0; i < static_cast<unsigned>(R28M2Why::Count); ++i) VCHECK(std::string(r28multi2_why_name(static_cast<R28M2Why>(i))) != "?");
}

VTEST_MAIN
