// test_turbo_oll40.cpp's cases of mul_mat_vec_q on v0.40.21's sm_75 PTX (patch 0248, docs/cpuollama-r39.md): the Q4_K and Q6_K forms with 64 threads a block,
// and of flash_attn_ext_f16<128, 128, 2, 4>, which has 8-deep products there.
#define VGPU_PTX_SM sm75
#define VGPU_O40_MMVQ_SM75
#include "test_turbo_oll40.cpp"
