// Round 29 part G (patch 0111, docs/multi3-r29.md): several host cards on a fast link. The rules of vgpu/host_gpu_r29_multi3.hpp: the switches (and that
// VGPU_HOST_GPU_MULTI3 turns on 0082's copy path), the peer path of a pair, the "no peer path" copy rule on top of 0082's plan, the peer pricing of the
// policy's cost test, the grant masks. No driver, no card (the card side is step 17 of nvidia/tests/e2e/run_host_gpu_multi_stub.sh, with the stand-in).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r29_multi3.hpp"
#include "vgpu/host_gpu_track.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
R29Multi3Switches with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r29multi3_switches(env);
}
R28Multi2Switches with2(std::map<std::string, std::string> e) {
  e.emplace("VGPU_HOST_GPU_DEFAULTS", "0");   // (round 34: these cases pin the old defaults; MULTIPOLICY, a default now, turns the copy path on: test_turbo_multipol_r34)
  g_env = std::move(e);
  return r28multi2_switches(env);
}
constexpr Where H = Where::Host, C = Where::Card, B = Where::Both;
}  // namespace

VTEST(the_switch_is_off_unless_asked_for_and_turns_on_the_copy_path) {
  const R29Multi3Switches s = with({});
  VCHECK(!s.on && s.p2p_override == -1 && s.grant && s.price);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3", "0"}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3", "1"}}).on);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_P2P", "0"}}).p2p_override == 0);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_P2P", "1"}}).p2p_override == 1);
  VCHECK(with({{"VGPU_HOST_GPU_MULTI3_P2P", "yes"}}).p2p_override == -1);   // (not 0 or 1: the driver is asked)
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3_GRANT", "0"}}).grant);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTI3_PRICE", "0"}}).price);
  // 0082's switches: MULTI3 alone turns its copy path on; the trust switch is still its own.
  VCHECK(!with2({}).on);
  VCHECK(with2({{"VGPU_HOST_GPU_MULTI3", "1"}}).on);
  VCHECK(!with2({{"VGPU_HOST_GPU_MULTI3", "1"}}).peer_trust);
  VCHECK(with2({{"VGPU_HOST_GPU_MULTI3", "1"}, {"VGPU_HOST_GPU_MULTI2_PEER", "trust"}}).peer_trust);
  VCHECK(!with2({{"VGPU_HOST_GPU_MULTI3", "0"}}).on);
}

VTEST(a_pair_has_a_peer_path_only_when_both_directions_say_so_or_the_override_does) {
  VCHECK(r29multi3_pair_p2p(-1, 1, 1));
  VCHECK(!r29multi3_pair_p2p(-1, 1, 0));
  VCHECK(!r29multi3_pair_p2p(-1, 0, 1));
  VCHECK(!r29multi3_pair_p2p(-1, -1, -1));   // (the driver does not export cuDeviceCanAccessPeer)
  VCHECK(r29multi3_pair_p2p(1, 0, 0));
  VCHECK(!r29multi3_pair_p2p(0, 1, 1));
}

VTEST(with_no_peer_path_a_destination_holding_nothing_on_its_card_gets_the_simulators_copy) {
  bool sim = true;
  // A source only the card holds, a destination with nothing on its card: 0082 copies card to card; with no peer path it is the simulator's.
  VCHECK(r28multi2_plan({C}, {H}, true, true, 0).why == R28M2Why::Card);
  VCHECK(r29multi3_plan({C}, {H}, true, true, 0, false, &sim).why == R28M2Why::NothingOnCard && sim);
  // ... with a peer path it is 0082's card copy, edge pushes and all.
  R28M2Plan p = r29multi3_plan({C}, {H}, false, true, 0, true, &sim);
  VCHECK(p.why == R28M2Why::Card && p.push_first && !sim);
  // A destination its card already uses (its next user is the card): the card copy, peer path or not (on two L4s: 2.24x for all_reduce).
  p = r29multi3_plan({C, C}, {H, H}, true, false, 3, false, &sim);
  VCHECK(p.why == R28M2Why::Card && p.push_last && !sim);
  // 0082's other answers are unchanged, and are not counted as (c).
  VCHECK(r29multi3_plan({C, H}, {H}, true, true, 0, false, &sim).why == R28M2Why::SrcHost && !sim);
  VCHECK(r29multi3_plan({B, B}, {H}, true, true, 0, true, &sim).why == R28M2Why::NothingOnCard && !sim);
  VCHECK(r29multi3_plan({}, {H}, true, true, 0, false, &sim).why == R28M2Why::SrcRange && !sim);
  VCHECK(r29multi3_plan({C}, {H}, true, true, 0, false, nullptr).why == R28M2Why::NothingOnCard);
}

VTEST(peer_pricing_charges_the_push_once_and_no_pull) {
  const Costs c;   // the defaults: 12 GB/s pushed, 10 GB/s pulled, margin 2, 100 M warp instructions a second
  // 1024 blocks of 256 threads, 2000 instructions: 0.164 s in the simulator by the static bound. 1 GiB tracked, 64 MiB to push now.
  const uint64_t blocks = 1024, instrs = 2000, tracked = 1ull << 30, push = 64ull << 20;
  const uint32_t tpb = 256;
  VCHECK(!policy_pays(blocks, tpb, instrs, tracked, true, c));                 // 0082's case: every tracked byte pushed and pulled back
  VCHECK(r29multi3_policy_pays(blocks, tpb, instrs, push, true, c));           // the copies keep the bytes on the cards
  R29M3PolicyVerdict v = r29multi3_policy(false, blocks, tpb, instrs, tracked, push, true, c);
  VCHECK(v.keep && !v.admitted_by_price);                                      // not an end of a peer copy: as before
  v = r29multi3_policy(true, blocks, tpb, instrs, tracked, push, true, c);
  VCHECK(!v.keep && v.admitted_by_price);
  // The driver start is still charged: 0.25 s more makes the card path lose.
  VCHECK(!r29multi3_policy_pays(blocks, tpb, instrs, push, false, c));
  v = r29multi3_policy(true, blocks, tpb, instrs, tracked, push, false, c);
  VCHECK(v.keep && !v.admitted_by_price);
  // A launch the old test sends anyway is not counted as the price's.
  v = r29multi3_policy(true, blocks, tpb, instrs * 100, tracked, push, true, c);
  VCHECK(!v.keep && !v.admitted_by_price);
  // The floor holds: a launch under min_sim_s stays whatever it pushes.
  VCHECK(!r29multi3_policy_pays(1, 32, 10, 0, true, c));
}

VTEST(the_grant_masks_hold_machine_cards) {
  uint64_t m = 0;
  VCHECK(!r29multi3_mask_has(m, 1));
  m = r29multi3_mask_add(m, 1);
  m = r29multi3_mask_add(m, 5);
  m = r29multi3_mask_add(m, 64);    // (out of range: ignored)
  m = r29multi3_mask_add(m, -1);
  VCHECK(r29multi3_mask_has(m, 1) && r29multi3_mask_has(m, 5) && !r29multi3_mask_has(m, 0) && !r29multi3_mask_has(m, 64));
  const std::vector<int> cards = r29multi3_mask_cards(m);
  VCHECK(cards.size() == 2 && cards[0] == 1 && cards[1] == 5);
}

VTEST_MAIN
