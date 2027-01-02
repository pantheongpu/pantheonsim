// Round 35 part F (patch 0150, docs/secondrun-r35.md): VGPU_HOST_GPU_SECONDRUN counts only on a card whose driver finalizes code (sm_100 and
// later); below it 0132 notes nothing and starts no helper. The rule, and that an unknown card waits rather than deciding. No driver, no card.
#include "vgpu/host_gpu_r35_secondrun.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(older_cards_have_nothing_to_finalize) {
  for (int sm : {70, 75, 80, 86, 87, 89, 90}) VCHECK(r35sr::card_finalizes(true, sm) == r35sr::Card::kNo);
}

VTEST(blackwell_and_later_finalize) {
  for (int sm : {100, 103, 110, 120, 121}) VCHECK(r35sr::card_finalizes(true, sm) == r35sr::Card::kYes);
}

VTEST(an_unknown_card_waits) {
  VCHECK(r35sr::card_finalizes(false, 0) == r35sr::Card::kWait);
  VCHECK(r35sr::card_finalizes(false, 120) == r35sr::Card::kWait);
}

VTEST(all_skips_the_gate_and_only_all) {
  VCHECK(r35sr::any_card_value("all"));
  VCHECK(!r35sr::any_card_value("1") && !r35sr::any_card_value("on") && !r35sr::any_card_value("") && !r35sr::any_card_value(nullptr));
}

VTEST_MAIN
