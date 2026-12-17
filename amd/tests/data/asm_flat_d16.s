// The half-register flat accesses (flat_store_short_d16_hi, flat_store_byte_d16_hi, flat_load_short_d16_hi,
// flat_load_ubyte_d16_hi) where the flat address is in LDS or in the work-item's private memory, not the
// device's. A compiler emits them for a bfloat16 or half kept in the high half of a register (scaluq's
// ProbabilisticGate test, on a simulated MI300X, stored a half through a pointer to a local). Built for gfx942 by
// build.sh, with clang's assembler.
//
// flat_d16(int* out): one lane; out gets six words, in the order the test lists. Each case starts from a word
// whose other bytes are known, so what the access left alone is checked as well as what it wrote.
  .amdgcn_target "amdgcn-amd-amdhsa--gfx942"
  .text
  .globl flat_d16
  .p2align 8
  .type flat_d16,@function
flat_d16:
  s_load_dwordx2 s[4:5], s[0:1], 0x0          // s[4:5] = out
  s_waitcnt lgkmcnt(0)
  s_mov_b64 exec, 1                            // one lane
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0x12345678                // the register the stores take their half of
  // LDS, through the shared aperture: four words, each with a pattern around the access.
  s_mov_b64 s[16:17], src_shared_base
  v_mov_b32_e32 v1, 0xaaaaaaaa
  v_mov_b32_e32 v2, 0xbbbbbbbb
  v_mov_b32_e32 v3, 0xbeefcafe
  v_mov_b32_e32 v4, 0x000000fe
  ds_write_b32 v10, v1
  ds_write_b32 v10, v2 offset:4
  ds_write_b32 v10, v3 offset:8
  ds_write_b32 v10, v4 offset:12
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, s17
  flat_store_short_d16_hi v[24:25], v11        // the high half, 0x1234, to bytes 0 and 1
  flat_store_byte_d16_hi v[24:25], v11 offset:4   // the high half's low byte, 0x34, to byte 4
  v_mov_b32_e32 v5, 0xdeadbeef
  v_mov_b32_e32 v6, 0xdeadbeef
  flat_load_short_d16_hi v5, v[24:25] offset:8     // 0xcafe into the high half, the low one cleared
  flat_load_ubyte_d16_hi v6, v[24:25] offset:12    // 0xfe into the high half, the low one cleared
  s_waitcnt vmcnt(0) lgkmcnt(0)
  ds_read_b32 v7, v10
  ds_read_b32 v8, v10 offset:4
  s_waitcnt lgkmcnt(0)
  global_store_dword v10, v7, s[4:5] offset:0      // 0xaaaa1234
  global_store_dword v10, v8, s[4:5] offset:4      // 0xbbbbbb34
  global_store_dword v10, v5, s[4:5] offset:8      // 0xcafe0000
  global_store_dword v10, v6, s[4:5] offset:12     // 0x00fe0000
  // Private memory, through its flat aperture, read back as scratch.
  s_mov_b64 s[18:19], src_private_base
  v_mov_b32_e32 v26, 16
  v_mov_b32_e32 v27, s19
  v_mov_b32_e32 v12, 0xaaaaaaaa
  flat_store_dword v[26:27], v12
  s_waitcnt vmcnt(0) lgkmcnt(0)
  flat_store_short_d16_hi v[26:27], v11            // 0x1234 into the low half of the word
  s_waitcnt vmcnt(0) lgkmcnt(0)
  scratch_load_dword v13, off, off offset:16
  v_mov_b32_e32 v28, 24
  v_mov_b32_e32 v14, 0xbeefcafe
  v_mov_b32_e32 v29, s19
  flat_store_dword v[28:29], v14
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mov_b32_e32 v15, 0xdeadbeef
  flat_load_short_d16_hi v15, v[28:29]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  global_store_dword v10, v13, s[4:5] offset:16    // 0xaaaa1234
  global_store_dword v10, v15, s[4:5] offset:20    // 0xcafe0000
  s_endpgm
.Lflat_d16_end:
  .size flat_d16, .Lflat_d16_end-flat_d16

  .p2align 6
  .amdhsa_kernel flat_d16
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_group_segment_fixed_size 64
    .amdhsa_private_segment_fixed_size 64
    .amdhsa_enable_private_segment 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 24
    .amdhsa_accum_offset 32
  .end_amdhsa_kernel

  .amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: flat_d16
    .symbol: flat_d16.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 64
    .private_segment_fixed_size: 64
    .wavefront_size: 64
    .sgpr_count: 24
    .vgpr_count: 32
    .max_flat_workgroup_size: 64
    .args:
      - .size: 8
        .offset: 0
        .value_kind: global_buffer
        .address_space: global
...
  .end_amdgpu_metadata
