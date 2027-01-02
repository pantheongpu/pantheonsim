// Turbo (patch 0047, docs/qwen4-fp8b.md): the builds of w8a8_block_dynamic_fp8_matmul_batched_kernel the host code takes. finegrained-fp8
// (the `kernels` snapshot d46ff509 that transformers fbdb715c loads as version 4; build/torch-cuda/batched.py), Triton 3.8.0, sm_90,
// BLOCK_SIZE_M 1 (DECODE_BLOCK_SIZE_M), BLOCK_SIZE_N = BLOCK_SIZE_K = 128, float32 block scales, int64 expert ids: the autotuner's twelve
// configurations. Canonical prints (ptxk::canonical_print) by test_turbo_fp8_batched's print mode (VGPU_FP8B_PRINT=<file.ptx>) over the PTX in
// the Triton cache of a Qwen4-35B-A3B-FP8 generate() run; that run's two specialisations (gate/up: N 1024, K 2048; down: N 2048, K 512, whose
// stride_bs_n 4 is not a multiple of 16) compile to the same PTX per configuration (24 cache entries, 12 distinct files).
constexpr Variant kVariants[] = {
    // print                    warps     num_stages
    {0x4222856cdb6938e1ull, 2},    // 2
    {0xf7a198009b3450a0ull, 2},    // 3
    {0x7b9d9edef7909f0cull, 2},    // 4
    {0x4e22cb04f296a347ull, 4},    // 2
    {0x165635727c590db0ull, 4},    // 3
    {0x2c872a765e8464c6ull, 4},    // 4
    {0xb7a2137946e78c0eull, 8},    // 2
    {0x9c8c84fd9ebc4963ull, 8},    // 3
    {0x707f84625beb568full, 8},    // 4
    {0xae358bac28df44d4ull, 16},   // 2
    {0x2a37211c1486b997ull, 16},   // 3
    {0xee1b509075cfa78cull, 16},   // 4
    // sm_120a, the same source and Triton (patch 0233, docs/cpubig-r38.md): the PTX in the Triton cache of the same model on the RTX PRO 6000's profile
    {0x1cc635fcd6e3bff2ull, 2, true},       // 2
    {0xf69d45c9a3a09fa7ull, 2, true},       // 3
    {0x8f3b479eee93dee0ull, 2, true},       // 4
    {0x0e2b41d5dcd1a394ull, 4, true},       // 2
    {0xb1da93d4ce2742bcull, 4, true},       // 3
    {0x2ecd0c9a83e2d65aull, 4, true},       // 4
    {0xdb14e14757970e21ull, 8, true},       // 2
    {0xed60423619a3c196ull, 8, true},       // 3
    {0x10cee2fdf5336164ull, 8, true},       // 4
    {0x177388084fcc753dull, 16, true},      // 2
    {0x29842c3616089ed3ull, 16, true},      // 3
    {0x2eb4520de8e8369cull, 16, true},      // 4
};
