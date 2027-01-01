	.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
	.amdhsa_code_object_version 6
	.text
	.globl	k_rawshfl                       ; -- Begin function k_rawshfl
	.p2align	8
	.type	k_rawshfl,@function
k_rawshfl:                              ; @k_rawshfl
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s1, s[4:5], 0x24
	s_load_dwordx4 s[12:15], s[4:5], 0x0
	s_load_dword s0, s[4:5], 0x10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s1, s1, 0xffff
	v_mad_u64_u32 v[7:8], null, s6, s1, v[0:1]
	v_mov_b32_e32 v8, 0
	s_mov_b32 s1, 0
	s_lshl_b64 s[0:1], s[0:1], 2
	v_lshlrev_b64 v[0:1], 2, v[7:8]
	v_add_co_u32 v0, vcc, v0, s12
	v_add_co_ci_u32_e64 v1, null, s13, v1, vcc
	v_add_co_u32 v2, vcc, v0, s0
	v_add_co_ci_u32_e64 v3, null, s1, v1, vcc
	v_add_co_u32 v4, vcc, v2, s0
	v_add_co_ci_u32_e64 v5, null, s1, v3, vcc
	global_load_dword v4, v[4:5], off
	global_load_dword v2, v[2:3], off
	global_load_dword v3, v[0:1], off
	v_mbcnt_lo_u32_b32 v0, -1, 0
	v_mbcnt_hi_u32_b32 v5, -1, v0
	v_and_b32_e32 v9, 31, v5
	s_waitcnt vmcnt(2)
	v_bfe_u32 v6, v4, 8, 5
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v2, 31, v2
	v_bfi_b32 v0, v6, 0, v4
	v_and_b32_e32 v1, v5, v6
	v_and_b32_e32 v4, 32, v5
	v_sub_nc_u32_e32 v10, v9, v2
	v_xor_b32_e32 v12, v9, v2
	v_and_or_b32 v11, v0, 31, v1
	v_lshrrev_b64 v[0:1], v4, exec
	v_add_nc_u32_e32 v1, v9, v2
	v_bfi_b32 v2, v6, v5, v2
	v_cmp_ge_i32_e32 vcc, v10, v11
	v_cmp_le_u32_e64 s[4:5], v12, v11
	v_cmp_le_u32_e64 s[0:1], v1, v11
	v_cmp_le_u32_e64 s[2:3], v2, v11
	v_cndmask_b32_e32 v5, v9, v10, vcc
	v_cndmask_b32_e64 v6, v9, v12, s[4:5]
	v_cndmask_b32_e64 v1, v9, v1, s[0:1]
	v_cndmask_b32_e64 v2, v9, v2, s[2:3]
	v_and_or_b32 v9, v5, 31, v4
	v_bfe_u32 v5, v0, v5, 1
	v_and_or_b32 v10, v1, 31, v4
	v_bfe_u32 v1, v0, v1, 1
	v_or_b32_e32 v11, v6, v4
	v_or_b32_e32 v4, v2, v4
	v_bfe_u32 v6, v0, v6, 1
	v_cmp_eq_u32_e64 s[6:7], 0, v5
	v_bfe_u32 v0, v0, v2, 1
	v_lshlrev_b32_e32 v2, 2, v9
	v_lshlrev_b32_e32 v5, 2, v10
	v_cmp_eq_u32_e64 s[8:9], 0, v1
	v_lshlrev_b32_e32 v1, 2, v11
	v_lshlrev_b32_e32 v9, 2, v4
	v_cmp_eq_u32_e64 s[10:11], 0, v6
	s_and_b64 s[6:7], vcc, s[6:7]
	v_cmp_eq_u32_e64 s[12:13], 0, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v4, v2, v3
	v_cndmask_b32_e64 v10, 0, 1, s[6:7]
	ds_bpermute_b32 v6, v5, v3
	s_and_b64 s[6:7], s[0:1], s[8:9]
	ds_bpermute_b32 v0, v1, v3
	ds_bpermute_b32 v2, v9, v3
	v_cndmask_b32_e64 v5, 0, 1, s[6:7]
	s_and_b64 s[6:7], s[4:5], s[10:11]
	s_and_b64 s[8:9], s[2:3], s[12:13]
	v_cndmask_b32_e64 v1, 0, 1, s[6:7]
	v_cndmask_b32_e64 v3, 0, 1, s[8:9]
	v_cmp_ne_u32_e64 s[6:7], 0, v10
	v_cmp_ne_u32_e64 s[8:9], 0, v5
	v_cmp_ne_u32_e64 s[10:11], 0, v1
	v_cmp_ne_u32_e64 s[12:13], 0, v3
	s_or_b64 s[6:7], s[8:9], s[6:7]
	s_or_b64 s[6:7], s[6:7], s[10:11]
	s_or_b64 s[6:7], s[6:7], s[12:13]
	s_cmp_eq_u64 s[6:7], 0
	s_cbranch_scc1 .LBB0_2
; %bb.1:
	s_getpc_b64 s[6:7]
	s_add_u32 s6, s6, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s7, s7, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v1, 1
	s_load_dwordx2 s[6:7], s[6:7], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v8, v1, s[6:7]
.LBB0_2:
	v_lshlrev_b64 v[8:9], 5, v[7:8]
	v_cndmask_b32_e64 v5, 0, 1, vcc
	v_cndmask_b32_e64 v7, 0, 1, s[0:1]
	v_cndmask_b32_e64 v1, 0, 1, s[4:5]
	v_cndmask_b32_e64 v3, 0, 1, s[2:3]
	v_add_co_u32 v8, vcc, v8, s14
	v_add_co_ci_u32_e64 v9, null, s15, v9, vcc
	s_waitcnt lgkmcnt(2)
	global_store_dwordx4 v[8:9], v[4:7], off
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[8:9], v[0:3], off offset:16
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_rawshfl
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
		.amdhsa_next_free_sgpr 16
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	k_rawshfl, .Lfunc_end0-k_rawshfl
                                        ; -- End function
	.set k_rawshfl.num_vgpr, 13
	.set k_rawshfl.num_agpr, 0
	.set k_rawshfl.numbered_sgpr, 16
	.set k_rawshfl.num_named_barrier, 0
	.set k_rawshfl.private_seg_size, 0
	.set k_rawshfl.uses_vcc, 1
	.set k_rawshfl.uses_flat_scratch, 0
	.set k_rawshfl.has_dyn_sized_stack, 0
	.set k_rawshfl.has_recursion, 0
	.set k_rawshfl.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 656
; TotalNumSgprs: 18
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 18
; NumVGPRsForWavesPerEU: 13
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.globl	k_rawvote                       ; -- Begin function k_rawvote
	.p2align	8
	.type	k_rawvote,@function
k_rawvote:                              ; @k_rawvote
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[3:4], null, s6, s0, v[0:1]
	v_mov_b32_e32 v4, 0
	s_load_dword s0, s[4:5], 0x14
	v_lshlrev_b64 v[0:1], 2, v[3:4]
	v_add_co_u32 v0, vcc, v0, s8
	v_add_co_ci_u32_e64 v1, null, s9, v1, vcc
	global_load_dword v1, v[0:1], off
	v_mbcnt_lo_u32_b32 v0, -1, 0
	s_waitcnt lgkmcnt(0)
	s_sub_i32 s1, 32, s0
	s_lshr_b32 s2, -1, s1
	s_cmp_lt_u32 s1, 32
	v_mbcnt_hi_u32_b32 v0, -1, v0
	s_cselect_b32 s1, s2, 0
	s_sub_i32 s0, 0, s0
	v_and_b32_e32 v5, 31, v0
	v_and_b32_e32 v2, s0, v5
	v_lshlrev_b32_e64 v2, v2, s1
	v_bfe_u32 v5, v2, v5, 1
	v_cmp_eq_u32_e32 vcc, 0, v5
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v6, 0x8000, v1
	v_bfe_u32 v1, v1, 15, 1
	v_cmp_ne_u32_e64 s[0:1], 0, v6
	v_cmp_eq_u32_e64 s[2:3], 0, v6
	v_cmp_ne_u32_e64 s[4:5], 0, v1
	s_cbranch_vccz .LBB1_2
; %bb.1:
	s_getpc_b64 s[6:7]
	s_add_u32 s6, s6, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s7, s7, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v1, 1
	s_load_dwordx2 s[6:7], s[6:7], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v4, v1, s[6:7]
.LBB1_2:                                ; %xv.c272
	v_and_b32_e32 v9, 32, v0
	s_xor_b64 s[6:7], exec, s[2:3]
	s_xor_b64 s[4:5], s[4:5], exec
	v_cndmask_b32_e64 v10, 0, 1, s[0:1]
	v_lshlrev_b64 v[3:4], 4, v[3:4]
	v_lshrrev_b64 v[5:6], v9, exec
	v_lshrrev_b64 v[0:1], v9, s[2:3]
	v_lshrrev_b64 v[6:7], v9, s[6:7]
	v_lshrrev_b64 v[7:8], v9, s[4:5]
	v_cmp_ne_u32_e32 vcc, 0, v10
	v_and_b32_e32 v1, v2, v0
	v_and_b32_e32 v0, v2, v5
	v_and_b32_e32 v5, v2, v6
	v_and_b32_e32 v6, v2, v7
	v_cmp_eq_u32_e64 s[0:1], 0, v1
	v_cmp_eq_u32_e64 s[2:3], v1, v0
	v_cmp_eq_u32_e64 s[4:5], 0, v5
	v_cndmask_b32_e64 v5, 2, 0, s[0:1]
	s_or_b64 s[0:1], s[0:1], s[2:3]
	v_cndmask_b32_e64 v0, 0, 1, s[4:5]
	v_cmp_eq_u32_e64 s[4:5], 0, v6
	v_cndmask_b32_e64 v8, 0, 4, s[0:1]
	v_or_b32_e32 v0, v5, v0
	v_lshrrev_b64 v[5:6], v9, vcc
	v_cndmask_b32_e64 v7, 0, 8, s[4:5]
	v_add_co_u32 v6, vcc, v3, s10
	v_or3_b32 v0, v0, v8, v7
	v_add_co_ci_u32_e64 v7, null, s11, v4, vcc
	v_mov_b32_e32 v3, v5
	global_store_dwordx4 v[6:7], v[0:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_rawvote
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 280
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 11
		.amdhsa_next_free_sgpr 12
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end1:
	.size	k_rawvote, .Lfunc_end1-k_rawvote
                                        ; -- End function
	.set k_rawvote.num_vgpr, 11
	.set k_rawvote.num_agpr, 0
	.set k_rawvote.numbered_sgpr, 12
	.set k_rawvote.num_named_barrier, 0
	.set k_rawvote.private_seg_size, 0
	.set k_rawvote.uses_vcc, 1
	.set k_rawvote.uses_flat_scratch, 0
	.set k_rawvote.has_dyn_sized_stack, 0
	.set k_rawvote.has_recursion, 0
	.set k_rawvote.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 444
; TotalNumSgprs: 14
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 11
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.p2alignl 6, 3214868480
	.fill 48, 4, 3214868480
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.text
	.type	__xv_warp_violation,@object     ; @__xv_warp_violation
	.section	.bss,"aw",@nobits
	.globl	__xv_warp_violation
	.p2align	2, 0x0
__xv_warp_violation:
	.long	0                               ; 0x0
	.size	__xv_warp_violation, 4

	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .name:           arg.k_rawshfl_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_rawshfl_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_rawshfl_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_rawshfl_param_3
        .offset:         20
        .size:           4
        .value_kind:     by_value
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_rawshfl
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         k_rawshfl.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_rawvote_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_rawvote_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_rawvote_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_rawvote_param_3
        .offset:         20
        .size:           4
        .value_kind:     by_value
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_rawvote
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_rawvote.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1030
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
