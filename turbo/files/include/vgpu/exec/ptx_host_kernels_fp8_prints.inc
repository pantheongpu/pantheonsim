// Turbo (patch 0046, docs/qwen4-fp8.md): the builds of w8a8_block_dynamic_fp8_matmul_grouped_kernel the host code takes. finegrained-fp8
// snapshot d46ff509 (build/torch-cuda/grouped.py), Triton 3.8.0, sm_90, BLOCK_SIZE_M 16, NUM_EXPERTS_BIT_LENGTH 9 (256 experts): the
// autotuner's twelve configurations. Canonical prints (ptxk::canonical_print) by test_turbo_fp8_grouped's print mode
// (VGPU_FP8G_PRINT=<file.ptx>) over the PTX in the Triton cache of a Qwen4-35B-A3B-FP8 run; the divisibility specialisations of that run
// (S 8 and 272, the down and gate/up strides) compile to the same PTX per configuration.
constexpr Variant kVariants[] = {
    // print                    warps  block_m  bitlen     num_stages
    {0x52320eb1a27ee190ull, 2, 16, 9},    // 2
    {0x17ab0cd3bb268e3bull, 2, 16, 9},    // 3
    {0x70e53de7bd7beeb9ull, 2, 16, 9},    // 4
    {0x5f0b712c2cd819f1ull, 4, 16, 9},    // 2
    {0x4f23bccdfc6957eeull, 4, 16, 9},    // 3
    {0x144961681402e500ull, 4, 16, 9},    // 4
    {0xd86ac62d0f3153b7ull, 8, 16, 9},    // 2
    {0x1a034c1dd1779fddull, 8, 16, 9},    // 3
    {0x89327e8d0661a58aull, 8, 16, 9},    // 4
    {0x620cd1bee40919bfull, 16, 16, 9},   // 2
    {0xff524bcdb34f145full, 16, 16, 9},   // 3
    {0x14097d0db46467cfull, 16, 16, 9},   // 4
    // sm_120a, the same source and Triton (patch 0233, docs/cpubig-r38.md): the PTX in the Triton cache of the same model on the RTX PRO 6000's profile
    {0x6431541b7a5a4efcull, 2, 16, 9, true},   // 2
    {0x06fd86228d9566ccull, 2, 16, 9, true},   // 3
    {0x024217d1b2c8148dull, 2, 16, 9, true},   // 4
    {0x4dbd526c9bbabd2dull, 4, 16, 9, true},   // 2
    {0x40bb020df3cbe2d9ull, 4, 16, 9, true},   // 3
    {0xb4243e91d7e74028ull, 4, 16, 9, true},   // 4
    {0x3b340f8e543900c6ull, 8, 16, 9, true},   // 2
    {0xaf796a6f2091ee6bull, 8, 16, 9, true},   // 3
    {0x1feea14ebe39d0feull, 8, 16, 9, true},   // 4
    {0xeb837e29bd5f5810ull, 16, 16, 9, true},   // 2
    {0xd65eb9e34fccd848ull, 16, 16, 9, true},   // 3
    {0x258872d7bda70fdbull, 16, 16, 9, true},   // 4
};
