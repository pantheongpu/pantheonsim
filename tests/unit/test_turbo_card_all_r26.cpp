// Round 26 part C (patch 0060, docs/card-all-r26.md): with a card in turbo mode every kernel the card can run goes to the card. The switch, which rules it
// takes away, the launch split and the speed keeps the summary's "too small" counts. No driver, no card (the stand-in driver's step is in
// nvidia/tests/e2e/run_host_gpu_stub.sh, step 65).
#include <cstdint>
#include <thread>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_cards.hpp"
#include "vgpu/host_gpu_r26_all.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(the_switch_reads_like_the_other_host_gpu_switches) {
  VCHECK(r26_all_switch(nullptr, true));
  VCHECK(!r26_all_switch(nullptr, false));
  VCHECK(r26_all_switch("", true));
  VCHECK(!r26_all_switch("", false));
  VCHECK(r26_all_switch("1", false));
  VCHECK(r26_all_switch("00", false));
  VCHECK(!r26_all_switch("0", true));
}

VTEST(with_all_on_no_speed_rule_is_asked_and_the_policy_stays_active) {
  // The wrapper's policy (src/mode.cpp): active, so the kept chunks, products, operations and PTX kernels on the card stay on.
  OffloadPolicy p;
  p.min_threads = 16384;
  p.min_work = 67108864;
  VCHECK(p.active());
  VCHECK(!r26_size_rules(p.active(), true));
  VCHECK(r26_size_rules(p.active(), false));
  // No policy (VGPU_HOST_GPU=turbo by hand): no size rule either way.
  OffloadPolicy none;
  none.min_threads = none.min_work = 0;
  VCHECK(!r26_size_rules(none.active(), false));
  VCHECK(!r26_size_rules(none.active(), true));
  // A launch of 32 threads and 100 instructions: the policy keeps it, the switch does not ask.
  VCHECK(!p.admits(32, 100, false));
  VCHECK(!kAllDefault);   // (off until part B makes the launch cheap: docs/card-all-r26.md)
}

VTEST(the_split_puts_host_paths_inside_the_simulated_count) {
  const LaunchSplit s = r26_split(10, 7, 3);
  VCHECK(s.card == 10 && s.host_path == 3 && s.interpreter == 4);
  // A host path of a launch the runtime never saw (a second simulated device, a card-less run) cannot make the interpreter's count negative.
  const LaunchSplit t = r26_split(0, 2, 5);
  VCHECK(t.host_path == 2 && t.interpreter == 0);
}

VTEST(the_host_path_counter_counts_every_thread) {
  const uint64_t before = r26_host_path_launches().load();
  std::vector<std::thread> ts;
  for (int i = 0; i < 4; ++i) ts.emplace_back([] { for (int k = 0; k < 1000; ++k) r26_note_host_path(); });
  for (auto& t : ts) t.join();
  VCHECK(r26_host_path_launches().load() - before == 4000);
}

VTEST(too_small_counts_every_speed_rule) {
  // mini-Ergo h2048 decode on the RTX PRO 6000 before this round: 19,511 early policy keeps, which the summary's "too small" (refused_size) read as 0.
  SpeedKeeps k;
  k.policy = 19511;
  VCHECK(k.total() == 19511);
  k.size_rule = 1;
  k.policy_cost = 2;
  k.image_rent = 3;
  k.push_rent = 4;
  k.push_rent_early = 5;
  VCHECK(k.total() == 19526);
}

VTEST(a_word_in_another_window_is_a_pointer_only_with_another_runtime) {
  // PyTorch's direct_copy_kernel: two 32-bit strides, 0x2100 and 0x10800, read as one word: "device 1's window".
  const uint64_t w = 0x210000010800ull;
  VCHECK(addr_in_other_window(w, 0, 0x2000'0000'0000ull, 0x100'0000'0000ull, 16));
  VCHECK(!r26_other_windows_live(1));
  VCHECK(r26_other_windows_live(2));
}

VTEST_MAIN
