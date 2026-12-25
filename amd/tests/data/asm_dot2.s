// v_dot2_f32_f16 and v_dot2c_f32_f16 of gfx1030 (test_amd_gcn_dot2): the two forms, and the VOP3P one with a negated addend, on the operands
// of tools/numerics/amd/gfx1030.dot2.txt.
//
// One kernel, dot2: 64 work-items a group. Work-item t reads a, b, c (two packed halves, two packed halves, a float) at in + 16 t and
// writes at out + 16 t: [0] v_dot2_f32_f16 v10, a, b, c; [1] v_dot2c_f32_f16 with v10 = c; [2] v_dot2_f32_f16 a, b, -(c with its sign flipped).
//
// Assembled for gfx1030 (wave32) by build.sh (clang's assembler). The object was run on an RX 6800 and an RX 6700 XT (ROCm 7.2), which gave
// the same dwords on every row: the columns of gfx1030.dot2.txt (slot 2 is the first one's).
  .text
  .globl dot2
  .p2align 8
  .type dot2,@function
dot2:
  s_load_dwordx2 s[4:5], s[0:1], 0x0          // s[4:5] = in
  s_load_dwordx2 s[8:9], s[0:1], 0x8          // s[8:9] = out
  s_lshl_b32 s3, s2, 6                         // the group's first work-item (64 a group)
  v_add_nc_u32_e32 v0, s3, v0                  // t
  v_lshlrev_b32_e32 v1, 4, v0                  // 16 t
  s_waitcnt lgkmcnt(0)
  global_load_dwordx4 v[2:5], v1, s[4:5]       // a, b, c, (unused)
  s_waitcnt vmcnt(0)
  v_dot2_f32_f16 v10, v2, v3, v4
  v_mov_b32_e32 v11, v4
  v_dot2c_f32_f16_e32 v11, v2, v3
  v_xor_b32_e32 v14, 0x80000000, v4
  v_dot2_f32_f16 v12, v2, v3, v14 neg_lo:[0,0,1]
  v_mov_b32_e32 v13, 0
  global_store_dwordx4 v1, v[10:13], s[8:9]
  s_waitcnt vmcnt(0)
  s_endpgm
  .p2align 6
  .amdhsa_kernel dot2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
    .amdhsa_ieee_mode 1
    .amdhsa_dx10_clamp 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_wavefront_size32 1
  .end_amdhsa_kernel

  .amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - { .name: dot2, .symbol: dot2.kd, .kernarg_segment_size: 16, .kernarg_segment_align: 8, .group_segment_fixed_size: 0,
      .private_segment_fixed_size: 0, .wavefront_size: 32, .sgpr_count: 16, .vgpr_count: 16, .max_flat_workgroup_size: 64,
      .args: [ { .size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global },
               { .size: 8, .offset: 8, .value_kind: global_buffer, .address_space: global } ] }
...
  .end_amdgpu_metadata
