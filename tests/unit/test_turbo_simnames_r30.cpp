// Round 30 part I (patch 0108, docs/moe35-r30.md): VGPU_HOST_GPU_SIM_NAMES (vgpu/host_gpu_r30_simnames.hpp), the list of kernels kept in the
// simulator by name. No driver, no card (the card side is step 59d of nvidia/tests/e2e/run_host_gpu_stub.sh, with the stand-in driver).
#include "vgpu/host_gpu_r30_simnames.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(unset_or_empty_keeps_nothing) {
  VCHECK(!r30sn::parse(nullptr).on());
  VCHECK(!r30sn::parse("").on());
  VCHECK(!r30sn::parse(",,").on());
  VCHECK(!r30sn::keeps(r30sn::parse(nullptr), "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3"));
}

VTEST(a_name_in_the_list_is_kept_by_substring) {
  const r30sn::List l = r30sn::parse("rms_norm,topk_moe");
  VCHECK(l.on() && !l.invert && l.subs.size() == 2);
  VCHECK(r30sn::keeps(l, "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_"));
  VCHECK(r30sn::keeps(l, "_Z13topk_moe_cudaILi256ELb0EEvPKfPfPiS2_iiff15topk_moe_config"));
  VCHECK(!r30sn::keeps(l, "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3"));
}

VTEST(a_bang_keeps_everything_but_the_list) {
  const r30sn::List l = r30sn::parse("!mul_mat_vec_q,");
  VCHECK(l.on() && l.invert && l.subs.size() == 1);
  VCHECK(!r30sn::keeps(l, "_Z13mul_mat_vec_qIL9ggml_type14ELi2ELb0ELb0ELb0EEvPKvS2_"));
  VCHECK(r30sn::keeps(l, "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3"));
  VCHECK(r30sn::parse("!").on() && r30sn::keeps(r30sn::parse("!"), "anything"));
}

VTEST_MAIN
