// Round 28 part M (patch 0069, docs/bigcard-r28.md): the card-local sm_90-and-later forms are admitted (class Extra) only with VGPU_HOST_GPU_BIGCARD=1 and
// only when the card runs the simulator's own image; the forms that read a tensor map, a cluster, tensor memory, or leave the section stay Never.
// The rules only: no driver, no card (the stand-in driver's step is in nvidia/tests/e2e/run_host_gpu_stub.sh, step 69).
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_bigcard.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using C = InsnClass;

namespace {
C cls(const std::string& m, std::vector<std::string> mods, bool same, bool on) { return r28bigcard_class(turbo_class(m, mods), m, mods, same, on); }
}  // namespace

VTEST(off_by_default_and_without_the_switch_nothing_changes) {
  for (const char* m : {"ENDCOLLECTIVE", "ELECT", "SYNCS", "ARRIVES", "USETMAXREG", "UBLKCP", "UBLKRED", "UTMACMDFLUSH"}) {
    VCHECK(turbo_class(m, {}) == C::Never);
    VCHECK(cls(m, {}, true, false) == C::Never);
  }
}

VTEST(card_local_forms_admitted_on_the_simulators_own_image) {
  VCHECK(cls("ENDCOLLECTIVE", {}, true, true) == C::Extra);
  VCHECK(cls("ELECT", {"PT"}, true, true) == C::Extra);
  VCHECK(cls("SYNCS", {"CCTL", "IVALL"}, true, true) == C::Extra);
  VCHECK(cls("SYNCS", {"EXCH", "64"}, true, true) == C::Extra);
  VCHECK(cls("SYNCS", {"PHASECHK", "TRANS64", "TRYWAIT"}, true, true) == C::Extra);
  VCHECK(cls("ARRIVES", {"LDGSTSBAR", "64"}, true, true) == C::Extra);
  VCHECK(cls("USETMAXREG", {"DEALLOC", "CTAPOOL"}, true, true) == C::Extra);
  VCHECK(cls("UBLKCP", {"S", "G"}, true, true) == C::Extra);
  VCHECK(cls("UBLKRED", {"G", "S", "ADD", "F16"}, true, true) == C::Extra);
  VCHECK(cls("UTMACMDFLUSH", {}, true, true) == C::Extra);
}

VTEST(another_image_keeps_them_never) {
  // (a retargeted PTX, another build's cubin: the card does not run the code the simulator decoded)
  for (const char* m : {"ENDCOLLECTIVE", "ELECT", "SYNCS", "UBLKCP"}) VCHECK(cls(m, {}, false, true) == C::Never);
}

VTEST(tensor_maps_clusters_tensor_memory_and_jumps_stay_never) {
  for (const char* m : {"UTMALDG", "UTMASTG", "UTMAREDG", "UTMAPF", "UCGABAR", "HGMMA", "WARPGROUP", "LDGMC", "STSM", "STAS", "REDAS",
                        "UGETNEXTWORKID", "RPCMOV", "LDTM", "STTM", "UTCMMA", "UTCBAR", "UTCCP", "UTCSHIFT", "UTCATOMSWS", "JMP", "TEX", "BPT"})
    VCHECK(cls(m, {}, true, true) == C::Never);
  // a cluster-scoped or multicast form of an admitted mnemonic, and a modifier the decoder could not name
  VCHECK(cls("SYNCS", {"ARRIVE", "TRANS64", "CLUSTER"}, true, true) == C::Never);
  VCHECK(cls("UBLKCP", {"S", "G", "MULTICAST"}, true, true) == C::Never);
  VCHECK(cls("ELECT", {"(9)"}, true, true) == C::Never);
  // classes other than Never are never changed
  VCHECK(r28bigcard_class(C::Exact, "ENDCOLLECTIVE", {}, true, true) == C::Exact);
  VCHECK(r28bigcard_class(C::AtomSwap, "SYNCS", {}, true, true) == C::AtomSwap);
}

VTEST(the_switch_reads_one_exactly) {
  ::unsetenv("VGPU_HOST_GPU_ALL");
  ::unsetenv("VGPU_HOST_GPU_DEFAULTS");
  ::setenv("VGPU_HOST_GPU_BIGCARD", "1", 1);
  VCHECK(r28bigcard_env_on());
  ::setenv("VGPU_HOST_GPU_BIGCARD", "0", 1);
  VCHECK(!r28bigcard_env_on());
  ::setenv("VGPU_HOST_GPU_BIGCARD", "11", 1);
  VCHECK(!r28bigcard_env_on());
  ::unsetenv("VGPU_HOST_GPU_BIGCARD");
  VCHECK(!r28bigcard_env_on());
}

// (round 31 part A, patch 0112) read through r28_env: on when not set while VGPU_HOST_GPU_ALL is on; a set value and VGPU_HOST_GPU_DEFAULTS=0 win.
VTEST(the_switch_is_on_with_all) {
  ::unsetenv("VGPU_HOST_GPU_BIGCARD");
  ::unsetenv("VGPU_HOST_GPU_DEFAULTS");
  ::setenv("VGPU_HOST_GPU_ALL", "1", 1);
  VCHECK(r28bigcard_env_on());
  ::setenv("VGPU_HOST_GPU_BIGCARD", "0", 1);
  VCHECK(!r28bigcard_env_on());
  ::unsetenv("VGPU_HOST_GPU_BIGCARD");
  ::setenv("VGPU_HOST_GPU_DEFAULTS", "0", 1);
  VCHECK(!r28bigcard_env_on());
  ::unsetenv("VGPU_HOST_GPU_DEFAULTS");
  ::setenv("VGPU_HOST_GPU_ALL", "0", 1);
  VCHECK(!r28bigcard_env_on());
  ::unsetenv("VGPU_HOST_GPU_ALL");
  VCHECK(!r28bigcard_env_on());
}

VTEST_MAIN
