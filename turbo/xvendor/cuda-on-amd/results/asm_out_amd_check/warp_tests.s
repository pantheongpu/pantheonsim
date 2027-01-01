	.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
	.amdhsa_code_object_version 6
	.text
	.globl	k_special                       ; -- Begin function k_special
	.p2align	8
	.type	k_special,@function
k_special:                              ; @k_special
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dwordx2 s[0:1], s[4:5], 0x24
	s_load_dwordx2 s[2:3], s[4:5], 0x8
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_mov_b32_e32 v3, exec_lo
	v_lshlrev_b32_e64 v7, v4, 1
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s7, s0, 16
	s_and_b32 s0, s0, 0xffff
	v_mad_u32_u24 v1, v2, s7, v1
	s_and_b32 s1, s1, 0xffff
	v_lshlrev_b32_e64 v2, v4, 2
	v_mad_u64_u32 v[5:6], null, v1, s0, v[0:1]
	s_mul_i32 s0, s6, s0
	v_mov_b32_e32 v1, 0
	s_mul_i32 s0, s0, s7
	v_bfm_b32 v6, v4, 0
	s_mul_i32 s0, s0, s1
	v_add_lshl_u32 v0, v5, s0, 3
	v_and_b32_e32 v5, 31, v5
	v_lshlrev_b64 v[8:9], 2, v[0:1]
	v_add_nc_u32_e32 v0, -1, v2
	v_sub_nc_u32_e32 v1, 0, v2
	v_sub_nc_u32_e32 v2, 0, v7
	v_add_co_u32 v8, vcc_lo, v8, s2
	v_add_co_ci_u32_e64 v9, null, s3, v9, vcc_lo
	global_store_dwordx4 v[8:9], v[4:7], off
	global_store_dwordx4 v[8:9], v[0:3], off offset:16
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_special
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 10
		.amdhsa_next_free_sgpr 8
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
	.size	k_special, .Lfunc_end0-k_special
                                        ; -- End function
	.set k_special.num_vgpr, 10
	.set k_special.num_agpr, 0
	.set k_special.numbered_sgpr, 8
	.set k_special.num_named_barrier, 0
	.set k_special.private_seg_size, 0
	.set k_special.uses_vcc, 1
	.set k_special.uses_flat_scratch, 0
	.set k_special.has_dyn_sized_stack, 0
	.set k_special.has_recursion, 0
	.set k_special.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 180
; TotalNumSgprs: 10
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 10
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
	.text
	.globl	k_warpid                        ; -- Begin function k_warpid
	.p2align	8
	.type	k_warpid,@function
k_warpid:                               ; @k_warpid
; %bb.0:                                ; %entry
	s_load_dwordx2 s[0:1], s[4:5], 0x24
	v_mov_b32_e32 v8, 48
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s2, s0, 16
	s_and_b32 s3, s0, 0xffff
	v_mad_u32_u24 v3, v2, s2, v1
	s_and_b32 s0, s1, 0xffff
	s_mul_i32 s2, s3, s2
	s_mul_i32 s6, s6, s0
	s_load_dwordx2 s[0:1], s[4:5], 0x8
	v_mad_u64_u32 v[3:4], null, v3, s3, v[0:1]
	v_mul_lo_u32 v6, s2, v2
	v_mov_b32_e32 v2, 0
	v_mul_u32_u24_e32 v7, s3, v1
	v_mad_u64_u32 v[4:5], null, s6, s2, v[3:4]
	v_mov_b32_e32 v5, v2
	v_add3_u32 v0, v7, v0, v6
	v_lshrrev_b32_e32 v9, 5, v3
	v_lshrrev_b32_e32 v10, 5, v0
	v_lshl_add_u32 v1, v4, 1, v4
	v_add_nc_u32_e32 v4, 1, v1
	v_lshlrev_b64 v[6:7], 2, v[1:2]
	v_add_nc_u32_e32 v1, 2, v1
	v_lshlrev_b64 v[3:4], 2, v[4:5]
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v5, vcc_lo, v6, s0
	v_add_co_ci_u32_e64 v6, null, s1, v7, vcc_lo
	v_add_co_u32 v2, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v3, null, s1, v4, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
	global_store_dword v[5:6], v10, off
	global_store_dword v[2:3], v9, off
	global_store_dword v[0:1], v8, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_warpid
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 11
		.amdhsa_next_free_sgpr 7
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
	.size	k_warpid, .Lfunc_end1-k_warpid
                                        ; -- End function
	.set k_warpid.num_vgpr, 11
	.set k_warpid.num_agpr, 0
	.set k_warpid.numbered_sgpr, 7
	.set k_warpid.num_named_barrier, 0
	.set k_warpid.private_seg_size, 0
	.set k_warpid.uses_vcc, 1
	.set k_warpid.uses_flat_scratch, 0
	.set k_warpid.has_dyn_sized_stack, 0
	.set k_warpid.has_recursion, 0
	.set k_warpid.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 232
; TotalNumSgprs: 9
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 9
; NumVGPRsForWavesPerEU: 11
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
	.text
	.globl	k_shfl_sweep                    ; -- Begin function k_shfl_sweep
	.p2align	8
	.type	k_shfl_sweep,@function
k_shfl_sweep:                           ; @k_shfl_sweep
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mov_b32_e32 v2, 0
	s_load_dword s4, s[4:5], 0x14
	v_mov_b32_e32 v7, 1
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	s_mul_i32 s6, s6, s7
	v_add_nc_u32_e32 v1, s6, v0
	s_mulk_i32 s6, 0xa0
	v_mad_u32_u24 v0, 0xa0, v0, s6
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	s_sub_i32 s0, 0, s4
	s_mov_b32 s4, 0
	s_and_b32 s0, s0, 31
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	s_xor_b32 s1, s0, 31
	s_not_b32 s5, s0
	v_and_b32_e32 v5, s0, v4
	v_or_b32_e32 v6, s1, v5
	s_branch .LBB2_2
.LBB2_1:                                ; %xv.c1683
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v1, 0x7f, v1
	s_add_i32 s4, s4, 8
	s_cmp_lg_u32 s4, 40
	v_lshlrev_b64 v[9:10], 2, v[1:2]
	v_add_co_u32 v9, vcc_lo, v9, s2
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc_lo
	s_waitcnt lgkmcnt(0)
	global_store_dword v[9:10], v8, off
	s_cbranch_scc0 .LBB2_66
.LBB2_2:                                ; %_L__BB2_1
                                        ; =>This Inner Loop Header: Depth=1
	s_and_b32 s6, s4, 24
	v_subrev_nc_u32_e32 v1, s6, v4
	v_cmp_ge_i32_e32 vcc_lo, v1, v5
	v_cndmask_b32_e32 v1, v4, v1, vcc_lo
	v_lshlrev_b32_e32 v8, 2, v1
	v_bfe_u32 v1, exec_lo, v1, 1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v1
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v9, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_4
; %bb.3:                                ; %xv.v82
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_4:                                ; %xv.c82
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v1, s6, v4
	v_cmp_le_i32_e32 vcc_lo, v1, v6
	v_cndmask_b32_e32 v10, v4, v1, vcc_lo
	v_lshlrev_b32_e32 v1, 2, v10
	v_bfe_u32 v12, exec_lo, v10, 1
	v_and_b32_e32 v8, 0x7c, v1
	v_add_nc_u32_e32 v1, s4, v0
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v8, v8, v3
	v_lshlrev_b64 v[10:11], 2, v[1:2]
	s_and_b32 vcc_lo, vcc_lo, s0
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_cbranch_vccz .LBB2_6
; %bb.5:                                ; %xv.v131
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_6:                                ; %xv.c131
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s6, v4
	v_add_nc_u32_e32 v10, 40, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_8
; %bb.7:                                ; %xv.v182
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_8:                                ; %xv.c182
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s6, s5, v5
	v_add_nc_u32_e32 v10, 0x50, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_10
; %bb.9:                                ; %xv.v234
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_10:                               ; %xv.c234
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 1
	v_add_nc_u32_e32 v10, 0x78, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_12
; %bb.11:                               ; %xv.v287
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_12:                               ; %xv.c287
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 1, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_14
; %bb.13:                               ; %xv.v338
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_14:                               ; %xv.c338
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 41, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_16
; %bb.15:                               ; %xv.v389
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_16:                               ; %xv.c389
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x51, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_18
; %bb.17:                               ; %xv.v441
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_18:                               ; %xv.c441
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 2
	v_add_nc_u32_e32 v10, 0x79, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_20
; %bb.19:                               ; %xv.v494
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_20:                               ; %xv.c494
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 2, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_22
; %bb.21:                               ; %xv.v545
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_22:                               ; %xv.c545
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 42, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_24
; %bb.23:                               ; %xv.v596
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_24:                               ; %xv.c596
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x52, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_26
; %bb.25:                               ; %xv.v648
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_26:                               ; %xv.c648
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 3
	v_add_nc_u32_e32 v10, 0x7a, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_28
; %bb.27:                               ; %xv.v701
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_28:                               ; %xv.c701
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 3, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_30
; %bb.29:                               ; %xv.v752
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_30:                               ; %xv.c752
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 43, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_32
; %bb.31:                               ; %xv.v803
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_32:                               ; %xv.c803
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x53, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_34
; %bb.33:                               ; %xv.v855
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_34:                               ; %xv.c855
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 4
	v_add_nc_u32_e32 v10, 0x7b, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_36
; %bb.35:                               ; %xv.v908
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_36:                               ; %xv.c908
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 4, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_38
; %bb.37:                               ; %xv.v959
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_38:                               ; %xv.c959
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 44, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_40
; %bb.39:                               ; %xv.v1010
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_40:                               ; %xv.c1010
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x54, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_42
; %bb.41:                               ; %xv.v1062
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_42:                               ; %xv.c1062
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 5
	v_add_nc_u32_e32 v10, 0x7c, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_44
; %bb.43:                               ; %xv.v1115
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_44:                               ; %xv.c1115
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 5, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_46
; %bb.45:                               ; %xv.v1166
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_46:                               ; %xv.c1166
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 45, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_48
; %bb.47:                               ; %xv.v1217
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_48:                               ; %xv.c1217
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x55, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_50
; %bb.49:                               ; %xv.v1269
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_50:                               ; %xv.c1269
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s7, s6, 6
	v_add_nc_u32_e32 v10, 0x7d, v1
	v_subrev_nc_u32_e32 v9, s7, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_52
; %bb.51:                               ; %xv.v1322
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_52:                               ; %xv.c1322
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s7, v4
	v_add_nc_u32_e32 v10, 6, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_54
; %bb.53:                               ; %xv.v1373
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_54:                               ; %xv.c1373
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s7, v4
	v_add_nc_u32_e32 v10, 46, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_56
; %bb.55:                               ; %xv.v1424
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_56:                               ; %xv.c1424
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s7, s5, v5
	v_add_nc_u32_e32 v10, 0x56, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_58
; %bb.57:                               ; %xv.v1476
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_58:                               ; %xv.c1476
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_or_b32 s6, s6, 7
	v_add_nc_u32_e32 v10, 0x7e, v1
	v_subrev_nc_u32_e32 v9, s6, v4
	v_mov_b32_e32 v11, v2
	v_cmp_ge_i32_e32 vcc_lo, v9, v5
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v8, off
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s0, 0, v12
	ds_bpermute_b32 v9, v9, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_60
; %bb.59:                               ; %xv.v1529
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_60:                               ; %xv.c1529
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_add_nc_u32_e32 v8, s6, v4
	v_add_nc_u32_e32 v10, 7, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(0)
	global_store_dword v[10:11], v9, off
	ds_bpermute_b32 v8, v8, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_62
; %bb.61:                               ; %xv.v1580
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_62:                               ; %xv.c1580
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_xor_b32_e32 v9, s6, v4
	v_add_nc_u32_e32 v10, 47, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_i32_e32 vcc_lo, v9, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v9, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v9, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v9, v9, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v8, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_64
; %bb.63:                               ; %xv.v1631
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
.LBB2_64:                               ; %xv.c1631
                                        ;   in Loop: Header=BB2_2 Depth=1
	v_and_or_b32 v8, s6, s5, v5
	v_add_nc_u32_e32 v10, 0x57, v1
	v_mov_b32_e32 v11, v2
	v_cmp_le_u32_e32 vcc_lo, v8, v6
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_cndmask_b32_e32 v12, v4, v8, vcc_lo
	v_add_co_u32 v10, s1, v10, s2
	v_lshlrev_b32_e32 v8, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_add_co_ci_u32_e64 v11, null, s3, v11, s1
	ds_bpermute_b32 v8, v8, v3
	v_cmp_eq_u32_e64 s0, 0, v12
	s_waitcnt lgkmcnt(1)
	global_store_dword v[10:11], v9, off
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB2_1
; %bb.65:                               ; %xv.v1683
                                        ;   in Loop: Header=BB2_2 Depth=1
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v7, s[0:1]
	s_branch .LBB2_1
.LBB2_66:                               ; %k_shfl_sweep_after334
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_shfl_sweep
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end2:
	.size	k_shfl_sweep, .Lfunc_end2-k_shfl_sweep
                                        ; -- End function
	.set k_shfl_sweep.num_vgpr, 13
	.set k_shfl_sweep.num_agpr, 0
	.set k_shfl_sweep.numbered_sgpr, 8
	.set k_shfl_sweep.num_named_barrier, 0
	.set k_shfl_sweep.private_seg_size, 0
	.set k_shfl_sweep.uses_vcc, 1
	.set k_shfl_sweep.uses_flat_scratch, 0
	.set k_shfl_sweep.has_dyn_sized_stack, 0
	.set k_shfl_sweep.has_recursion, 0
	.set k_shfl_sweep.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4640
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	.globl	k_shfl_f32                      ; -- Begin function k_shfl_f32
	.p2align	8
	.type	k_shfl_f32,@function
k_shfl_f32:                             ; @k_shfl_f32
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s0, v[0:1]
	v_mov_b32_e32 v5, 0
	s_load_dword s6, s[4:5], 0x14
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	v_add_co_u32 v0, vcc_lo, v0, s8
	v_add_co_ci_u32_e64 v1, null, s9, v1, vcc_lo
	global_load_dword v0, v[0:1], off
	v_mbcnt_lo_u32_b32 v1, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s5, s6, 31
	s_lshl_b32 s7, s5, 2
	v_add_nc_u32_e32 v2, -3, v1
	v_or_b32_e32 v3, 15, v1
	v_add_nc_u32_e32 v6, 5, v1
	v_xor_b32_e32 v7, 7, v1
	v_mov_b32_e32 v9, s7
	v_cmp_lt_i32_e32 vcc_lo, -1, v2
	v_cmp_le_i32_e64 s0, v6, v3
	v_cmp_gt_i32_e64 s1, 32, v7
	v_cndmask_b32_e32 v2, v1, v2, vcc_lo
	v_cndmask_b32_e64 v3, v1, v6, s0
	v_cndmask_b32_e64 v1, v1, v7, s1
	v_lshlrev_b32_e32 v6, 2, v2
	v_bfe_u32 v2, exec_lo, v2, 1
	v_lshlrev_b32_e32 v7, 2, v3
	v_bfe_u32 v3, exec_lo, v3, 1
	v_lshlrev_b32_e32 v8, 2, v1
	v_bfe_u32 v1, exec_lo, v1, 1
	v_and_b32_e32 v6, 0x7c, v6
	v_cmp_eq_u32_e64 s2, 0, v2
	v_and_b32_e32 v2, 0x7c, v7
	v_cmp_eq_u32_e64 s3, 0, v3
	v_cmp_eq_u32_e64 s4, 0, v1
	s_and_b32 s2, vcc_lo, s2
	s_and_b32 s0, s0, s3
	v_cndmask_b32_e64 v7, 0, 1, s2
	v_cndmask_b32_e64 v10, 0, 1, s0
	s_and_b32 s0, s1, s4
	s_lshr_b32 s2, exec_lo, s6
	v_cmp_ne_u32_e32 vcc_lo, 0, v7
	s_and_b32 s2, s2, 1
	v_cmp_eq_u32_e64 s2, s2, 0
	s_waitcnt vmcnt(0)
	v_and_or_b32 v0, 0x7fffff, v0, 0.5
	v_add_f32_e32 v0, 0x3e800000, v0
	v_cmp_gt_u32_e64 s5, 0x7f800001, v0
	v_cndmask_b32_e64 v3, 0x7fffffff, v0, s5
	ds_bpermute_b32 v0, v6, v3
	ds_bpermute_b32 v1, v2, v3
	ds_bpermute_b32 v2, v8, v3
	ds_bpermute_b32 v3, v9, v3
	v_cndmask_b32_e64 v6, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v10
	v_cmp_ne_u32_e64 s1, 0, v6
	s_or_b32 s0, s0, vcc_lo
	s_or_b32 s0, s0, s1
	s_or_b32 s0, s0, s2
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB3_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v6, s[0:1]
.LBB3_2:
	v_lshlrev_b32_e32 v4, 2, v4
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v4, vcc_lo, v4, s10
	v_add_co_ci_u32_e64 v5, null, s11, v5, vcc_lo
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[4:5], v[0:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_shfl_f32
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
		.amdhsa_wavefront_size32 1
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
.Lfunc_end3:
	.size	k_shfl_f32, .Lfunc_end3-k_shfl_f32
                                        ; -- End function
	.set k_shfl_f32.num_vgpr, 11
	.set k_shfl_f32.num_agpr, 0
	.set k_shfl_f32.numbered_sgpr, 12
	.set k_shfl_f32.num_named_barrier, 0
	.set k_shfl_f32.private_seg_size, 0
	.set k_shfl_f32.uses_vcc, 1
	.set k_shfl_f32.uses_flat_scratch, 0
	.set k_shfl_f32.has_dyn_sized_stack, 0
	.set k_shfl_f32.has_recursion, 0
	.set k_shfl_f32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 500
; TotalNumSgprs: 14
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_warp_reduce                   ; -- Begin function k_warp_reduce
	.p2align	8
	.type	k_warp_reduce,@function
k_warp_reduce:                          ; @k_warp_reduce
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	v_mov_b32_e32 v1, 0
	s_mov_b32 s0, 0x3e000000
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s8
	v_add_co_ci_u32_e64 v3, null, s9, v3, vcc_lo
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_nc_u32_e32 v4, 16, v3
	v_add_nc_u32_e32 v8, 8, v3
	v_add_nc_u32_e32 v10, 4, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cndmask_b32_e32 v4, v3, v4, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v4
	v_bfe_u32 v4, exec_lo, v4, 1
	v_and_b32_e32 v6, 0x7c, v6
	v_cmp_eq_u32_e64 s4, 0, v4
	s_and_b32 s4, vcc_lo, s4
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v5, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	v_fmaak_f32 v5, s0, v5, 0xc5800000
	v_and_b32_e32 v7, 0x7fffffff, v5
	v_cmp_gt_u32_e64 s0, 0x7f800001, v7
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s0
	v_cmp_gt_i32_e64 s0, 32, v8
	ds_bpermute_b32 v7, v6, v5
	v_cndmask_b32_e64 v8, v3, v8, s0
	ds_bpermute_b32 v6, v6, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v5, v7, v5
	v_lshlrev_b32_e32 v7, 2, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v6, v2
	v_and_b32_e32 v9, 0x7fffffff, v5
	v_and_b32_e32 v7, 0x7c, v7
	v_cmp_gt_u32_e64 s1, 0x7f800001, v9
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s1
	v_cmp_gt_i32_e64 s1, 32, v10
	ds_bpermute_b32 v9, v7, v5
	v_cndmask_b32_e64 v10, v3, v10, s1
	ds_bpermute_b32 v7, v7, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v5, v9, v5
	v_lshlrev_b32_e32 v9, 2, v10
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v7, v2
	v_and_b32_e32 v11, 0x7fffffff, v5
	v_and_b32_e32 v6, 0x7c, v9
	v_cmp_gt_u32_e64 s2, 0x7f800001, v11
	v_add_nc_u32_e32 v11, 2, v3
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s2
	v_cmp_gt_i32_e64 s2, 32, v11
	ds_bpermute_b32 v9, v6, v5
	v_cndmask_b32_e64 v7, v3, v11, s2
	ds_bpermute_b32 v6, v6, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v5, v9, v5
	v_lshlrev_b32_e32 v9, 2, v7
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v6, v2
	v_add_nc_u32_e32 v6, 1, v3
	v_bfe_u32 v7, exec_lo, v7, 1
	v_and_b32_e32 v11, 0x7fffffff, v5
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s7, 0, v7
	v_cmp_gt_u32_e64 s3, 0x7f800001, v11
	v_cndmask_b32_e64 v7, 0, 1, s4
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s3
	v_cmp_gt_i32_e64 s3, 32, v6
	ds_bpermute_b32 v11, v9, v5
	ds_bpermute_b32 v9, v9, v2
	v_cndmask_b32_e64 v3, v3, v6, s3
	v_bfe_u32 v6, exec_lo, v8, 1
	v_bfe_u32 v8, exec_lo, v10, 1
	v_lshlrev_b32_e32 v10, 2, v3
	v_cmp_eq_u32_e64 s5, 0, v6
	v_bfe_u32 v3, exec_lo, v3, 1
	v_cmp_eq_u32_e64 s6, 0, v8
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v8, 0, 1, s0
	s_and_b32 s1, s1, s6
	v_cmp_ne_u32_e64 s0, 0, v7
	v_cmp_ne_u32_e64 s4, 0, v8
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v11, v5
	v_and_b32_e32 v5, 0x7c, v10
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v9, v2
	v_and_b32_e32 v6, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v6
	v_cndmask_b32_e64 v6, 0, 1, s1
	s_and_b32 s1, s2, s7
	s_or_b32 s2, s4, s0
	v_cndmask_b32_e64 v7, 0, 1, s1
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v3
	ds_bpermute_b32 v3, v5, v2
	ds_bpermute_b32 v5, v5, v4
	s_and_b32 s1, s3, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	v_cndmask_b32_e64 v8, 0, 1, s1
	v_cmp_ne_u32_e64 s1, 0, v7
	s_or_b32 s2, s2, vcc_lo
	v_cmp_ne_u32_e64 s0, 0, v8
	s_or_b32 s1, s2, s1
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB4_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v1, v6, s[0:1]
.LBB4_2:
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v5, v4
	v_lshlrev_b32_e32 v0, 1, v0
	v_add_nc_u32_e32 v2, v3, v2
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v5
	v_cndmask_b32_e32 v3, 0x7fffffff, v4, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s10
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo
	global_store_dwordx2 v[0:1], v[2:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_warp_reduce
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 12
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
.Lfunc_end4:
	.size	k_warp_reduce, .Lfunc_end4-k_warp_reduce
                                        ; -- End function
	.set k_warp_reduce.num_vgpr, 12
	.set k_warp_reduce.num_agpr, 0
	.set k_warp_reduce.numbered_sgpr, 12
	.set k_warp_reduce.num_named_barrier, 0
	.set k_warp_reduce.private_seg_size, 0
	.set k_warp_reduce.uses_vcc, 1
	.set k_warp_reduce.uses_flat_scratch, 0
	.set k_warp_reduce.has_dyn_sized_stack, 0
	.set k_warp_reduce.has_recursion, 0
	.set k_warp_reduce.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 876
; TotalNumSgprs: 14
; NumVgprs: 12
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 12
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
	.globl	k_warp_butterfly                ; -- Begin function k_warp_butterfly
	.p2align	8
	.type	k_warp_butterfly,@function
k_warp_butterfly:                       ; @k_warp_butterfly
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s8
	v_add_co_ci_u32_e64 v3, null, s9, v3, vcc_lo
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_xor_b32_e32 v4, 16, v3
	v_xor_b32_e32 v6, 8, v3
	v_xor_b32_e32 v9, 4, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cmp_gt_i32_e64 s0, 32, v6
	v_cmp_gt_i32_e64 s1, 32, v9
	v_cndmask_b32_e32 v4, v3, v4, vcc_lo
	v_cndmask_b32_e64 v6, v3, v6, s0
	v_cndmask_b32_e64 v9, v3, v9, s1
	v_lshlrev_b32_e32 v5, 2, v4
	v_lshlrev_b32_e32 v7, 2, v6
	v_lshlrev_b32_e32 v10, 2, v9
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v5, v2
	s_waitcnt lgkmcnt(0)
	v_max_u32_e32 v8, v5, v2
	v_add_nc_u32_e32 v2, v5, v2
	ds_bpermute_b32 v5, v7, v8
	ds_bpermute_b32 v7, v7, v2
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v5, v5, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v7, v2
	ds_bpermute_b32 v7, v10, v5
	ds_bpermute_b32 v8, v10, v2
	v_xor_b32_e32 v10, 2, v3
	v_cmp_gt_i32_e64 s2, 32, v10
	v_cndmask_b32_e64 v10, v3, v10, s2
	v_lshlrev_b32_e32 v11, 2, v10
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v5, v7, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v7, v8, v2
	v_xor_b32_e32 v2, 1, v3
	ds_bpermute_b32 v8, v11, v5
	ds_bpermute_b32 v11, v11, v7
	v_cmp_gt_i32_e64 s3, 32, v2
	v_cndmask_b32_e64 v2, v3, v2, s3
	v_bfe_u32 v3, exec_lo, v4, 1
	v_bfe_u32 v4, exec_lo, v6, 1
	v_bfe_u32 v6, exec_lo, v9, 1
	v_bfe_u32 v9, exec_lo, v10, 1
	v_bfe_u32 v12, exec_lo, v2, 1
	v_cmp_eq_u32_e64 s4, 0, v3
	v_cmp_eq_u32_e64 s5, 0, v4
	v_lshlrev_b32_e32 v10, 2, v2
	v_cmp_eq_u32_e64 s6, 0, v6
	v_cmp_eq_u32_e64 s7, 0, v9
	s_and_b32 s4, vcc_lo, s4
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v4, 0, 1, s4
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v2, v8, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v11, v7
	v_cndmask_b32_e64 v6, 0, 1, s0
	v_cmp_eq_u32_e32 vcc_lo, 0, v12
	v_cmp_ne_u32_e64 s0, 0, v4
	ds_bpermute_b32 v4, v10, v2
	ds_bpermute_b32 v5, v10, v3
	s_and_b32 s1, s1, s6
	v_cmp_ne_u32_e64 s4, 0, v6
	v_cndmask_b32_e64 v6, 0, 1, s1
	s_and_b32 s1, s2, s7
	v_cndmask_b32_e64 v7, 0, 1, s1
	s_and_b32 s1, s3, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	v_cndmask_b32_e64 v8, 0, 1, s1
	s_or_b32 s2, s4, s0
	v_cmp_ne_u32_e64 s1, 0, v7
	s_or_b32 s2, s2, vcc_lo
	v_cmp_ne_u32_e64 s0, 0, v8
	s_or_b32 s1, s2, s1
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB5_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v1, v6, s[0:1]
.LBB5_2:
	v_lshlrev_b32_e32 v0, 1, v0
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v2, v4, v2
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v0, vcc_lo, v0, s10
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo
	global_store_dwordx2 v[0:1], v[2:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_warp_butterfly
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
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
.Lfunc_end5:
	.size	k_warp_butterfly, .Lfunc_end5-k_warp_butterfly
                                        ; -- End function
	.set k_warp_butterfly.num_vgpr, 13
	.set k_warp_butterfly.num_agpr, 0
	.set k_warp_butterfly.numbered_sgpr, 12
	.set k_warp_butterfly.num_named_barrier, 0
	.set k_warp_butterfly.private_seg_size, 0
	.set k_warp_butterfly.uses_vcc, 1
	.set k_warp_butterfly.uses_flat_scratch, 0
	.set k_warp_butterfly.has_dyn_sized_stack, 0
	.set k_warp_butterfly.has_recursion, 0
	.set k_warp_butterfly.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 628
; TotalNumSgprs: 14
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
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
	.globl	k_warp_scan                     ; -- Begin function k_warp_scan
	.p2align	8
	.type	k_warp_scan,@function
k_warp_scan:                            ; @k_warp_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[12:15], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	s_mov_b32 s0, 0x3e000000
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_cmp_lt_u32_e64 s6, 7, v0
	v_add_co_u32 v3, vcc_lo, v3, s12
	v_add_co_ci_u32_e64 v4, null, s13, v4, vcc_lo
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_add_nc_u32_e32 v5, -1, v4
	v_add_nc_u32_e32 v10, -2, v4
	v_add_nc_u32_e32 v15, -16, v4
	v_cmp_lt_i32_e64 s1, -1, v5
	v_cmp_lt_i32_e64 s2, -1, v10
	v_cndmask_b32_e64 v5, v4, v5, s1
	v_cndmask_b32_e64 v10, v4, v10, s2
	v_lshlrev_b32_e32 v7, 2, v5
	v_lshlrev_b32_e32 v12, 2, v10
	v_bfe_u32 v5, exec_lo, v5, 1
	v_bfe_u32 v10, exec_lo, v10, 1
	v_and_b32_e32 v7, 0x7c, v7
	v_cmp_eq_u32_e64 s7, 0, v5
	v_cmp_eq_u32_e64 s8, 0, v10
	s_and_b32 s1, s1, s7
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v6, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	ds_bpermute_b32 v9, v7, v3
	v_fmaak_f32 v6, s0, v6, 0xc5800000
	v_and_b32_e32 v8, 0x7fffffff, v6
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_cndmask_b32_e32 v6, 0x7fffffff, v6, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	ds_bpermute_b32 v8, v7, v6
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v9, v9, 0, vcc_lo
	v_add_nc_u32_e32 v3, v9, v3
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v8, v6
	v_and_b32_e32 v11, 0x7fffffff, v8
	v_cmp_gt_u32_e64 s0, 0x7f800001, v11
	v_and_b32_e32 v11, 0x7c, v12
	v_cndmask_b32_e64 v8, 0x7fffffff, v8, s0
	v_cmp_lt_u32_e64 s0, 1, v0
	v_cndmask_b32_e32 v6, v8, v6, vcc_lo
	ds_bpermute_b32 v8, v11, v3
	ds_bpermute_b32 v9, v11, v6
	v_add_nc_u32_e32 v11, -4, v4
	v_cmp_lt_i32_e64 s3, -1, v11
	v_cndmask_b32_e64 v11, v4, v11, s3
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v8, 0, v8, s0
	v_lshlrev_b32_e32 v12, 2, v11
	v_bfe_u32 v11, exec_lo, v11, 1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v9, v6, v9
	v_add_nc_u32_e32 v3, v8, v3
	v_and_b32_e32 v12, 0x7c, v12
	v_cmp_eq_u32_e64 s9, 0, v11
	v_and_b32_e32 v8, 0x7fffffff, v9
	ds_bpermute_b32 v13, v12, v3
	s_and_b32 s3, s3, s9
	v_cmp_gt_u32_e64 s4, 0x7f800001, v8
	v_cndmask_b32_e64 v8, 0x7fffffff, v9, s4
	v_cndmask_b32_e64 v6, v6, v8, s0
	v_add_nc_u32_e32 v8, -8, v4
	v_cmp_lt_u32_e64 s0, 3, v0
	ds_bpermute_b32 v9, v12, v6
	v_cmp_lt_i32_e64 s4, -1, v8
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v13, 0, v13, s0
	v_cndmask_b32_e64 v8, v4, v8, s4
	v_add_nc_u32_e32 v3, v13, v3
	v_lshlrev_b32_e32 v12, 2, v8
	v_bfe_u32 v8, exec_lo, v8, 1
	v_and_b32_e32 v12, 0x7c, v12
	v_cmp_eq_u32_e64 s10, 0, v8
	v_cndmask_b32_e64 v8, 0, 1, s1
	s_and_b32 s1, s2, s8
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v9, v6, v9
	ds_bpermute_b32 v13, v12, v3
	v_cndmask_b32_e64 v10, 0, 1, s1
	v_cmp_ne_u32_e64 s2, 0, v8
	v_and_b32_e32 v14, 0x7fffffff, v9
	v_cmp_gt_u32_e64 s5, 0x7f800001, v14
	v_cndmask_b32_e64 v9, 0x7fffffff, v9, s5
	v_cmp_lt_i32_e64 s5, -1, v15
	v_cndmask_b32_e64 v6, v6, v9, s0
	v_cndmask_b32_e64 v4, v4, v15, s5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v13, 0, v13, s6
	v_cmp_lt_u32_e64 s0, 15, v0
	ds_bpermute_b32 v12, v12, v6
	v_lshlrev_b32_e32 v9, 2, v4
	v_add_nc_u32_e32 v3, v13, v3
	v_bfe_u32 v4, exec_lo, v4, 1
	v_and_b32_e32 v9, 0x7c, v9
	v_cmp_eq_u32_e64 s1, 0, v4
	ds_bpermute_b32 v13, v9, v3
	s_and_b32 s1, s5, s1
	v_cndmask_b32_e64 v8, 0, 1, s1
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v12, v6, v12
	v_and_b32_e32 v5, 0x7fffffff, v12
	v_cmp_gt_u32_e64 s11, 0x7f800001, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v0, 0, v13, s0
	v_cndmask_b32_e64 v5, 0x7fffffff, v12, s11
	v_add_nc_u32_e32 v0, v0, v3
	v_cndmask_b32_e64 v5, v6, v5, s6
	ds_bpermute_b32 v3, v7, v0
	v_cndmask_b32_e64 v6, 0, 1, s3
	s_and_b32 s3, s4, s10
	v_cmp_ne_u32_e64 s6, 0, v10
	ds_bpermute_b32 v4, v9, v5
	v_cndmask_b32_e64 v7, 0, 1, s3
	v_cmp_ne_u32_e64 s1, 0, v6
	s_or_b32 s4, s6, s2
	v_cmp_ne_u32_e64 s2, 0, v8
	v_cmp_ne_u32_e64 s3, 0, v7
	s_or_b32 s1, s4, s1
	s_or_b32 s1, s1, s3
	s_or_b32 s1, s1, s2
	s_cmp_eq_u32 s1, 0
	s_cbranch_scc1 .LBB6_2
; %bb.1:
	s_getpc_b64 s[2:3]
	s_add_u32 s2, s2, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s3, s3, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 1
	s_load_dwordx2 s[2:3], s[2:3], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v6, s[2:3]
.LBB6_2:
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v5, v4
	v_lshlrev_b32_e32 v1, 2, v1
	v_and_b32_e32 v8, 0x7fffffff, v4
	v_lshlrev_b64 v[6:7], 2, v[1:2]
	v_cndmask_b32_e64 v2, v3, 0, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_cndmask_b32_e32 v1, 0x7fffffff, v4, vcc_lo
	v_add_co_u32 v3, vcc_lo, v6, s14
	v_add_co_ci_u32_e64 v4, null, s15, v7, vcc_lo
	v_cndmask_b32_e64 v1, v5, v1, s0
	v_cmp_gt_i32_e64 vcc_lo, exec_lo, -1
	v_readlane_b32 s0, v0, 31
	global_store_dwordx3 v[3:4], v[0:2], off
	s_cbranch_vccz .LBB6_4
; %bb.3:                                ; %xv.v661
	s_getpc_b64 s[2:3]
	s_add_u32 s2, s2, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s3, s3, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v0, 0
	s_load_dwordx2 s[2:3], s[2:3], 0x0
	v_mov_b32_e32 v1, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v1, s[2:3]
.LBB6_4:                                ; %xv.c661
	v_mov_b32_e32 v0, s0
	global_store_dword v[3:4], v0, off offset:12
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_warp_scan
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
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
.Lfunc_end6:
	.size	k_warp_scan, .Lfunc_end6-k_warp_scan
                                        ; -- End function
	.set k_warp_scan.num_vgpr, 16
	.set k_warp_scan.num_agpr, 0
	.set k_warp_scan.numbered_sgpr, 16
	.set k_warp_scan.num_named_barrier, 0
	.set k_warp_scan.private_seg_size, 0
	.set k_warp_scan.uses_vcc, 1
	.set k_warp_scan.uses_flat_scratch, 0
	.set k_warp_scan.has_dyn_sized_stack, 0
	.set k_warp_scan.has_recursion, 0
	.set k_warp_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1108
; TotalNumSgprs: 18
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 18
; NumVGPRsForWavesPerEU: 16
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
	.globl	k_compact_warp                  ; -- Begin function k_compact_warp
	.p2align	8
	.type	k_compact_warp,@function
k_compact_warp:                         ; @k_compact_warp
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s7, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshrrev_b32_e32 v1, 5, v1
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	global_load_dword v4, v[3:4], off
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, 0x24924925, v4
	v_sub_nc_u32_e32 v5, v4, v3
	v_lshrrev_b32_e32 v5, 1, v5
	v_add_nc_u32_e32 v3, v5, v3
	v_lshrrev_b32_e32 v3, 2, v3
	v_mad_u64_u32 v[5:6], null, v3, -7, v[4:5]
	v_lshl_add_u32 v3, v1, 5, v1
	v_cmp_gt_u32_e32 vcc_lo, s4, v5
	s_and_saveexec_b32 s1, vcc_lo
	s_cbranch_execz .LBB7_2
; %bb.1:                                ; %k_compact_warp_after661
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_bfe_u32 v1, vcc_lo, 0, v1
	v_bcnt_u32_b32 v1, v1, 0
	v_add3_u32 v1, v3, v1, 1
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v1, s0, v1, s2
	v_add_co_ci_u32_e64 v2, null, s3, v2, s0
	global_store_dword v[1:2], v4, off
.LBB7_2:                                ; %_L__BB7_2
	s_or_b32 exec_lo, exec_lo, s1
	v_and_b32_e32 v0, 31, v0
	s_mov_b32 s1, exec_lo
	v_cmpx_eq_u32_e32 0, v0
	s_cbranch_execz .LBB7_4
; %bb.3:                                ; %k_compact_warp_after674
	v_mov_b32_e32 v4, 0
	s_bcnt1_i32_b32 s0, vcc_lo
	v_mov_b32_e32 v2, s0
	v_lshlrev_b64 v[0:1], 2, v[3:4]
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	global_store_dword v[0:1], v2, off
.LBB7_4:                                ; %_L__BB7_4
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_compact_warp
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end7:
	.size	k_compact_warp, .Lfunc_end7-k_compact_warp
                                        ; -- End function
	.set k_compact_warp.num_vgpr, 7
	.set k_compact_warp.num_agpr, 0
	.set k_compact_warp.numbered_sgpr, 8
	.set k_compact_warp.num_named_barrier, 0
	.set k_compact_warp.private_seg_size, 0
	.set k_compact_warp.uses_vcc, 1
	.set k_compact_warp.uses_flat_scratch, 0
	.set k_compact_warp.has_dyn_sized_stack, 0
	.set k_compact_warp.has_recursion, 0
	.set k_compact_warp.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 280
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 7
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
	.globl	k_compact_block                 ; -- Begin function k_compact_block
	.p2align	8
	.type	k_compact_block,@function
k_compact_block:                        ; @k_compact_block
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mov_b32_e32 v2, 0
	s_load_dword s4, s[4:5], 0x14
	v_and_b32_e32 v5, 31, v0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s8, s7, 0xffff
	s_mul_i32 s7, s6, s8
	v_add_nc_u32_e32 v1, s7, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	s_mov_b32 s1, exec_lo
	global_load_dword v1, v[3:4], off
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, 0xcccccccd, v1
	v_lshrrev_b32_e32 v3, 2, v3
	v_mad_u64_u32 v[3:4], null, v3, -5, v[1:2]
	v_lshrrev_b32_e32 v4, 5, v0
	v_cmp_gt_u32_e32 vcc_lo, s4, v3
	v_cmpx_eq_u32_e32 0, v5
; %bb.1:                                ; %k_compact_block_after724
	s_bcnt1_i32_b32 s0, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v4
	v_mov_b32_e32 v5, s0
	ds_write_b32 v3, v5
; %bb.2:                                ; %_L__BB8_2
	s_or_b32 exec_lo, exec_lo, s1
	s_mov_b32 s1, exec_lo
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	v_cmpx_lt_u32_e32 31, v0
	s_cbranch_execz .LBB8_11
; %bb.3:                                ; %k_compact_block_after736
	v_add_nc_u32_e32 v3, -1, v4
	v_mov_b32_e32 v2, 0
	v_cmp_lt_u32_e64 s0, 2, v3
	v_mov_b32_e32 v3, 0
	s_and_saveexec_b32 s4, s0
	s_cbranch_execz .LBB8_7
; %bb.4:                                ; %k_compact_block_after743
	v_and_b32_e32 v3, 28, v4
	v_mov_b32_e32 v2, 0
	s_mov_b32 s5, 0
	s_mov_b32 s9, 0
	v_sub_nc_u32_e32 v4, 0, v3
.LBB8_5:                                ; %_L__BB8_5
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v7, s9
	v_add_nc_u32_e32 v4, 4, v4
	s_add_i32 s9, s9, 16
	ds_read2_b32 v[5:6], v7 offset1:1
	ds_read2_b32 v[7:8], v7 offset0:2 offset1:3
	v_cmp_eq_u32_e64 s0, 0, v4
	s_or_b32 s5, s0, s5
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v5, v2
	v_add_nc_u32_e32 v2, v2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v2, v7
	v_add_nc_u32_e32 v2, v2, v8
	s_andn2_b32 exec_lo, exec_lo, s5
	s_cbranch_execnz .LBB8_5
; %bb.6:                                ; %_L__BB8_6.loopexit
	s_or_b32 exec_lo, exec_lo, s5
	v_lshlrev_b32_e32 v3, 2, v3
.LBB8_7:                                ; %Flow5
	s_or_b32 exec_lo, exec_lo, s4
	v_bfe_u32 v4, v0, 5, 2
	s_mov_b32 s5, 0
	s_mov_b32 s4, exec_lo
	v_cmpx_ne_u32_e32 0, v4
	s_cbranch_execz .LBB8_10
.LBB8_8:                                ; %_L__BB8_8
                                        ; =>This Inner Loop Header: Depth=1
	ds_read_b32 v5, v3
	v_add_nc_u32_e32 v4, -1, v4
	v_add_nc_u32_e32 v3, 4, v3
	v_cmp_eq_u32_e64 s0, 0, v4
	s_or_b32 s5, s0, s5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v5, v2
	s_andn2_b32 exec_lo, exec_lo, s5
	s_cbranch_execnz .LBB8_8
; %bb.9:                                ; %Flow
	s_or_b32 exec_lo, exec_lo, s5
.LBB8_10:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s4
.LBB8_11:                               ; %Flow6
	s_or_b32 exec_lo, exec_lo, s1
	s_and_saveexec_b32 s1, vcc_lo
	s_cbranch_execz .LBB8_13
; %bb.12:                               ; %k_compact_block_after786
	v_mbcnt_lo_u32_b32 v3, -1, 0
	s_add_i32 s0, s7, s6
	v_mov_b32_e32 v4, 0
	s_add_i32 s0, s0, 1
	v_bfe_u32 v3, vcc_lo, 0, v3
	v_bcnt_u32_b32 v3, v3, 0
	v_add3_u32 v3, s0, v3, v2
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_co_u32 v3, s0, v3, s2
	v_add_co_ci_u32_e64 v4, null, s3, v4, s0
	global_store_dword v[3:4], v1, off
.LBB8_13:                               ; %_L__BB8_11
	s_or_b32 exec_lo, exec_lo, s1
	s_add_i32 s8, s8, -1
	s_mov_b32 s1, exec_lo
	v_cmpx_eq_u32_e64 s8, v0
	s_cbranch_execz .LBB8_15
; %bb.14:                               ; %k_compact_block_after801
	s_bcnt1_i32_b32 s4, vcc_lo
	s_add_i32 s0, s7, s6
	s_mov_b32 s1, 0
	v_add_nc_u32_e32 v0, s4, v2
	s_lshl_b64 s[0:1], s[0:1], 2
	v_mov_b32_e32 v1, 0
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, s3
	global_store_dword v1, v0, s[0:1]
.LBB8_15:                               ; %_L__BB8_13
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_compact_block
		.amdhsa_group_segment_fixed_size 128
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 10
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
.Lfunc_end8:
	.size	k_compact_block, .Lfunc_end8-k_compact_block
                                        ; -- End function
	.set k_compact_block.num_vgpr, 9
	.set k_compact_block.num_agpr, 0
	.set k_compact_block.numbered_sgpr, 10
	.set k_compact_block.num_named_barrier, 0
	.set k_compact_block.private_seg_size, 0
	.set k_compact_block.uses_vcc, 1
	.set k_compact_block.uses_flat_scratch, 0
	.set k_compact_block.has_dyn_sized_stack, 0
	.set k_compact_block.has_recursion, 0
	.set k_compact_block.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 548
; TotalNumSgprs: 12
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 128 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 12
; NumVGPRsForWavesPerEU: 9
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
	.globl	k_vote                          ; -- Begin function k_vote
	.p2align	8
	.type	k_vote,@function
k_vote:                                 ; @k_vote
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s7, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 1, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s2
	global_load_dword v2, v[2:3], off
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v2, 0x9e3779b1, v2
	v_cmp_lt_u32_sdwa s0, v2, s4 src0_sel:BYTE_3 src1_sel:DWORD
	s_cmp_eq_u32 s0, exec_lo
	v_mov_b32_e32 v3, s0
	s_cselect_b32 s1, -1, 0
	s_cmp_eq_u32 s0, 0
	v_cndmask_b32_e64 v2, 0, 1, s1
	s_cselect_b32 s4, 0, 2
	s_cmp_eq_u32 s0, -1
	s_cselect_b32 s1, 4, 0
	s_cmp_eq_u32 exec_lo, -1
	s_cselect_b32 s5, 8, 0
	s_or_b32 s1, s1, s4
	v_or_b32_e32 v2, s1, v2
	v_or_b32_e32 v2, s5, v2
	global_store_dwordx2 v[0:1], v[2:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_vote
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 4
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end9:
	.size	k_vote, .Lfunc_end9-k_vote
                                        ; -- End function
	.set k_vote.num_vgpr, 4
	.set k_vote.num_agpr, 0
	.set k_vote.numbered_sgpr, 8
	.set k_vote.num_named_barrier, 0
	.set k_vote.private_seg_size, 0
	.set k_vote.uses_vcc, 1
	.set k_vote.uses_flat_scratch, 0
	.set k_vote.has_dyn_sized_stack, 0
	.set k_vote.has_recursion, 0
	.set k_vote.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 204
; TotalNumSgprs: 10
; NumVgprs: 4
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 4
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
	.globl	k_vote_half                     ; -- Begin function k_vote_half
	.p2align	8
	.type	k_vote_half,@function
k_vote_half:                            ; @k_vote_half
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	v_mbcnt_lo_u32_b32 v5, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s7, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 16, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	global_load_dword v3, v[3:4], off
	v_mov_b32_e32 v4, 0xffff
	v_cndmask_b32_e32 v0, 0xffff0000, v4, vcc_lo
	v_bfe_u32 v4, v0, v5, 1
	v_cmp_eq_u32_e32 vcc_lo, 0, v4
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v3, 0x9e3779b1, v3
	v_cmp_lt_u32_sdwa s1, v3, s4 src0_sel:BYTE_3 src1_sel:DWORD
	s_cbranch_vccz .LBB10_2
; %bb.1:
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 1
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v3, s[4:5]
.LBB10_2:
	v_and_b32_e32 v3, s1, v0
	s_xor_b32 s0, exec_lo, s1
	v_lshl_add_u32 v1, v1, 1, v1
	v_and_b32_e32 v4, s0, v0
	v_cndmask_b32_e64 v6, 0, 1, s1
	v_cmp_eq_u32_e64 s0, 0, v3
	v_cndmask_b32_e64 v7, 0, 1, vcc_lo
	v_lshlrev_b64 v[2:3], 2, v[1:2]
	v_cndmask_b32_e64 v5, 2, 0, s0
	v_cmp_eq_u32_e64 s0, 0, v4
	v_add_co_u32 v2, vcc_lo, v2, s2
	v_add_co_ci_u32_e64 v3, null, s3, v3, vcc_lo
	v_cndmask_b32_e64 v4, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v6
	v_cmp_ne_u32_e32 vcc_lo, 0, v7
	v_or_b32_e32 v4, v5, v4
	global_store_dword v[2:3], v4, off
	s_cbranch_vccz .LBB10_4
; %bb.3:                                ; %xv.v111
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v2, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v3, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v3, s[4:5]
.LBB10_4:                               ; %xv.c111
	v_add_nc_u32_e32 v2, 1, v1
	v_mov_b32_e32 v3, 0
	v_and_b32_e32 v6, s0, v0
	v_lshlrev_b64 v[4:5], 2, v[2:3]
	v_add_nc_u32_e32 v2, 2, v1
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	v_add_co_u32 v2, vcc_lo, v4, s2
	v_add_co_ci_u32_e64 v3, null, s3, v5, vcc_lo
	v_mov_b32_e32 v4, s0
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	global_store_dword v[2:3], v6, off
	global_store_dword v[0:1], v4, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_vote_half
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end10:
	.size	k_vote_half, .Lfunc_end10-k_vote_half
                                        ; -- End function
	.set k_vote_half.num_vgpr, 8
	.set k_vote_half.num_agpr, 0
	.set k_vote_half.numbered_sgpr, 8
	.set k_vote_half.num_named_barrier, 0
	.set k_vote_half.private_seg_size, 0
	.set k_vote_half.uses_vcc, 1
	.set k_vote_half.uses_flat_scratch, 0
	.set k_vote_half.has_dyn_sized_stack, 0
	.set k_vote_half.has_recursion, 0
	.set k_vote_half.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 456
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 8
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
	.globl	k_div_a                         ; -- Begin function k_div_a
	.p2align	8
	.type	k_div_a,@function
k_div_a:                                ; @k_div_a
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v5, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 1, v0
	v_cmp_eq_u32_e64 s0, 0, v0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
	v_lshlrev_b32_e64 v0, v5, 1
	global_load_dword v4, v[3:4], off
                                        ; implicit-def: $vgpr3
	s_and_saveexec_b32 s1, s0
	s_xor_b32 s5, exec_lo, s1
	s_cbranch_execz .LBB11_4
; %bb.1:                                ; %_L__BB11_1
	v_add_nc_u32_e32 v3, -2, v5
	v_and_b32_e32 v0, s0, v0
	v_cmp_lt_i32_e64 s1, -1, v3
	v_cmp_eq_u32_e64 s4, 0, v0
	v_cndmask_b32_e64 v3, v5, v3, s1
	v_lshlrev_b32_e64 v5, v3, 1
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v6, s0, v5
	v_and_b32_e32 v5, exec_lo, v5
	v_and_b32_e32 v3, 0x7c, v3
	s_and_b32 s0, s0, exec_lo
	v_cmp_eq_u32_e64 s2, 0, v6
	v_cmp_eq_u32_e64 s3, 0, v5
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v3, v4
	s_or_b32 s2, s2, s3
	s_and_b32 s1, s1, s2
	v_readlane_b32 s2, v4, 6
	s_or_b32 s1, s4, s1
	s_bitcmp0_b32 s0, 6
	v_cndmask_b32_e64 v3, 0, 1, s1
	s_cselect_b32 s0, -1, 0
	s_or_b32 s0, s4, s0
	v_cndmask_b32_e64 v5, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v3
	v_cmp_ne_u32_e64 s1, 0, v5
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB11_3
; %bb.2:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v4, s[0:1]
.LBB11_3:
	s_mul_i32 s2, s2, 5
                                        ; implicit-def: $vgpr5
                                        ; implicit-def: $vgpr4
	s_waitcnt lgkmcnt(0)
	v_xad_u32 v3, 0x5a5a5a5a, v0, s2
                                        ; implicit-def: $vgpr0
.LBB11_4:                               ; %Flow
	s_andn2_saveexec_b32 s6, s5
	s_cbranch_execz .LBB11_8
; %bb.5:                                ; %_L__BB11_2
	v_add_nc_u32_e32 v3, 2, v5
	v_xor_b32_e32 v6, 4, v5
	v_and_b32_e32 v0, vcc_lo, v0
	v_cmp_gt_i32_e64 s0, 32, v3
	v_cmp_gt_i32_e64 s1, 32, v6
	v_cmp_eq_u32_e64 s5, 0, v0
	v_cndmask_b32_e64 v3, v5, v3, s0
	v_cndmask_b32_e64 v5, v5, v6, s1
	v_lshlrev_b32_e64 v6, v3, 1
	v_lshlrev_b32_e64 v7, v5, 1
	v_lshlrev_b32_e32 v3, 2, v3
	v_lshlrev_b32_e32 v5, 2, v5
	v_and_b32_e32 v8, vcc_lo, v6
	v_and_b32_e32 v6, exec_lo, v6
	v_and_b32_e32 v9, vcc_lo, v7
	v_and_b32_e32 v7, exec_lo, v7
	v_and_b32_e32 v10, 0x7c, v3
	v_cmp_eq_u32_e32 vcc_lo, 0, v8
	v_cmp_eq_u32_e64 s2, 0, v6
	v_cmp_eq_u32_e64 s3, 0, v9
	v_cmp_eq_u32_e64 s4, 0, v7
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v3, v5, v4
	ds_bpermute_b32 v0, v10, v4
	s_or_b32 s2, vcc_lo, s2
	s_or_b32 s3, s3, s4
	s_and_b32 s0, s0, s2
	s_and_b32 s1, s1, s3
	s_or_b32 s0, s5, s0
	v_cndmask_b32_e64 v4, 0, 1, s0
	s_or_b32 s0, s5, s1
	v_cndmask_b32_e64 v5, 0, 1, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
	v_cmp_ne_u32_e64 s0, 0, v5
	s_or_b32 s0, s0, vcc_lo
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB11_7
; %bb.6:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v4, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v5, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v4, v5, s[0:1]
.LBB11_7:
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v3, 3, v[0:1]
.LBB11_8:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s6
	v_add_co_u32 v0, vcc_lo, v1, s10
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_a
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
		.amdhsa_wavefront_size32 1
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
.Lfunc_end11:
	.size	k_div_a, .Lfunc_end11-k_div_a
                                        ; -- End function
	.set k_div_a.num_vgpr, 11
	.set k_div_a.num_agpr, 0
	.set k_div_a.numbered_sgpr, 12
	.set k_div_a.num_named_barrier, 0
	.set k_div_a.private_seg_size, 0
	.set k_div_a.uses_vcc, 1
	.set k_div_a.uses_flat_scratch, 0
	.set k_div_a.has_dyn_sized_stack, 0
	.set k_div_a.has_recursion, 0
	.set k_div_a.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 668
; TotalNumSgprs: 14
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_div_b                         ; -- Begin function k_div_b
	.p2align	8
	.type	k_div_b,@function
k_div_b:                                ; @k_div_b
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc_lo
	global_load_dword v3, v[3:4], off
	v_and_b32_e32 v4, 16, v0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
                                        ; implicit-def: $vgpr4
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB12_2
; %bb.1:                                ; %_L__BB12_1
	s_bcnt1_i32_b32 s1, exec_lo
                                        ; implicit-def: $vgpr0
	s_waitcnt vmcnt(0)
	v_and_or_b32 v4, 0xff00, v3, s1
                                        ; implicit-def: $vgpr3
.LBB12_2:                               ; %Flow4
	s_andn2_saveexec_b32 s4, s0
	s_cbranch_execz .LBB12_10
; %bb.3:                                ; %_L__BB12_2
	v_mbcnt_lo_u32_b32 v4, -1, 0
	s_mov_b32 s5, exec_lo
	v_xor_b32_e32 v5, 1, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_cndmask_b32_e32 v7, v4, v5, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v7
	v_bfe_u32 v7, s5, v7, 1
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v6, v5, v3
	v_lshlrev_b32_e64 v5, v4, 1
	v_cmp_eq_u32_e64 s0, 0, v7
	v_and_b32_e32 v8, s5, v5
	s_and_b32 s0, vcc_lo, s0
	v_cmp_eq_u32_e64 s1, 0, v8
	s_or_b32 vcc_lo, s1, s0
	s_cbranch_vccz .LBB12_5
; %bb.4:                                ; %xv.v72
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v7, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v8, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v7, v8, s[0:1]
.LBB12_5:                               ; %xv.c72
	v_and_b32_e32 v7, 3, v0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v6, v3
	s_mov_b32 s6, exec_lo
	v_cmpx_eq_u32_e32 0, v7
	s_cbranch_execz .LBB12_9
; %bb.6:                                ; %k_div_b_after1020
	v_xor_b32_e32 v3, 4, v4
	v_xor_b32_e32 v7, 8, v4
	v_and_b32_e32 v5, exec_lo, v5
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cmp_gt_i32_e64 s0, 32, v7
	v_cmp_eq_u32_e64 s3, 0, v5
	v_cndmask_b32_e32 v3, v4, v3, vcc_lo
	v_cndmask_b32_e64 v4, v4, v7, s0
	v_lshlrev_b32_e32 v6, 2, v3
	v_bfe_u32 v3, exec_lo, v3, 1
	v_bfe_u32 v7, exec_lo, v4, 1
	ds_bpermute_b32 v6, v6, v0
	v_cmp_eq_u32_e64 s1, 0, v3
	v_lshlrev_b32_e32 v3, 2, v4
	v_cmp_eq_u32_e64 s2, 0, v7
	s_and_b32 s1, vcc_lo, s1
	s_and_b32 s0, s0, s2
	s_or_b32 s1, s3, s1
	s_or_b32 s0, s3, s0
	v_cndmask_b32_e64 v4, 0, 1, s1
	v_cndmask_b32_e64 v5, 0, 1, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
	v_cmp_ne_u32_e64 s0, 0, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v6, v0
	s_or_b32 s0, s0, vcc_lo
	s_cmp_eq_u32 s0, 0
	ds_bpermute_b32 v3, v3, v0
	s_cbranch_scc1 .LBB12_8
; %bb.7:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v4, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v5, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v4, v5, s[0:1]
.LBB12_8:
	s_waitcnt lgkmcnt(0)
	v_mul_lo_u32 v3, v3, 7
	v_xor_b32_e32 v0, v3, v0
.LBB12_9:                               ; %Flow
	s_or_b32 exec_lo, exec_lo, s6
	s_bcnt1_i32_b32 s0, s5
	v_lshl_add_u32 v4, s0, 16, v0
.LBB12_10:                              ; %Flow5
	s_or_b32 exec_lo, exec_lo, s4
	v_add_co_u32 v0, vcc_lo, v1, s10
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc_lo
	global_store_dword v[0:1], v4, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_b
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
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
.Lfunc_end12:
	.size	k_div_b, .Lfunc_end12-k_div_b
                                        ; -- End function
	.set k_div_b.num_vgpr, 9
	.set k_div_b.num_agpr, 0
	.set k_div_b.numbered_sgpr, 12
	.set k_div_b.num_named_barrier, 0
	.set k_div_b.private_seg_size, 0
	.set k_div_b.uses_vcc, 1
	.set k_div_b.uses_flat_scratch, 0
	.set k_div_b.has_dyn_sized_stack, 0
	.set k_div_b.has_recursion, 0
	.set k_div_b.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 560
; TotalNumSgprs: 14
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 9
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
	.globl	k_div_ub                        ; -- Begin function k_div_ub
	.p2align	8
	.type	k_div_ub,@function
k_div_ub:                               ; @k_div_ub
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_and_b32_e32 v5, 28, v0
	v_cmp_gt_u32_e32 vcc_lo, 20, v5
                                        ; implicit-def: $vgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[3:4], null, s6, s4, v[0:1]
	v_mov_b32_e32 v4, 0
	v_lshlrev_b64 v[1:2], 2, v[3:4]
	s_and_saveexec_b32 s4, vcc_lo
	s_xor_b32 s4, exec_lo, s4
	s_cbranch_execz .LBB13_3
; %bb.1:                                ; %k_div_ub_after1078
	v_lshlrev_b64 v[1:2], 2, v[3:4]
	v_and_b32_e32 v0, 31, v0
	v_mbcnt_lo_u32_b32 v6, -1, 0
	v_xor_b32_e32 v0, 16, v0
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v3, v[3:4], off
	v_lshlrev_b32_e32 v4, 2, v0
	v_lshlrev_b32_e64 v0, v0, 1
	v_lshl_or_b32 v0, 1, v6, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v4, v3
	v_and_b32_e32 v3, exec_lo, v0
	v_cmp_ne_u32_e32 vcc_lo, v3, v0
	s_cbranch_vccz .LBB13_3
; %bb.2:                                ; %xv.v77
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v0, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v3, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v3, s[0:1]
.LBB13_3:                               ; %Flow4
	s_andn2_saveexec_b32 s0, s4
	s_cbranch_execz .LBB13_5
; %bb.4:                                ; %entry._L__BB13_2_crit_edge
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v5, 0
.LBB13_5:                               ; %_L__BB13_2
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
	s_waitcnt lgkmcnt(0)
	global_store_dword v[0:1], v5, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_ub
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end13:
	.size	k_div_ub, .Lfunc_end13-k_div_ub
                                        ; -- End function
	.set k_div_ub.num_vgpr, 7
	.set k_div_ub.num_agpr, 0
	.set k_div_ub.numbered_sgpr, 8
	.set k_div_ub.num_named_barrier, 0
	.set k_div_ub.private_seg_size, 0
	.set k_div_ub.uses_vcc, 1
	.set k_div_ub.uses_flat_scratch, 0
	.set k_div_ub.has_dyn_sized_stack, 0
	.set k_div_ub.has_recursion, 0
	.set k_div_ub.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 264
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 7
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
	.globl	k_div_c                         ; -- Begin function k_div_c
	.p2align	8
	.type	k_div_c,@function
k_div_c:                                ; @k_div_c
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_mov_b32_e32 v5, 1
                                        ; implicit-def: $sgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	s_mov_b32 s4, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	s_mov_b32 s1, 0
	global_load_dword v6, v[2:3], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v2, 8, v6
	v_mul_hi_u32 v3, 0xcccccccd, v2
	v_lshrrev_b32_e32 v3, 2, v3
	v_mad_i32_i24 v3, v3, -5, v2
	s_inst_prefetch 0x1
	s_branch .LBB14_3
	.p2align	6
.LBB14_1:                               ; %xv.c100
                                        ;   in Loop: Header=BB14_3 Depth=1
	v_mul_lo_u32 v7, v2, 31
	s_bcnt1_i32_b32 s0, s0
	s_add_i32 s4, s4, 1
	s_andn2_b32 s5, s5, exec_lo
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v6, s0, v7, v6
.LBB14_2:                               ; %Flow
                                        ;   in Loop: Header=BB14_3 Depth=1
	s_or_b32 exec_lo, exec_lo, s6
	s_and_b32 s0, exec_lo, s5
	s_or_b32 s1, s0, s1
	s_andn2_b32 exec_lo, exec_lo, s1
	s_cbranch_execz .LBB14_6
.LBB14_3:                               ; %_L__BB14_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v2, v6
	v_cmp_lt_u32_e64 s0, s4, v3
	s_or_b32 s5, s5, exec_lo
	s_mov_b32 s6, exec_lo
                                        ; implicit-def: $vgpr6
	v_cmpx_ne_u32_e64 s4, v3
	s_xor_b32 s6, exec_lo, s6
	s_cbranch_execz .LBB14_2
; %bb.4:                                ; %_L__BB14_3
                                        ;   in Loop: Header=BB14_3 Depth=1
	s_ff1_i32_b32 s7, s0
	s_min_u32 s7, s7, 32
	s_and_b32 s8, s7, 31
	s_lshl_b32 s7, 1, s7
	s_lshl_b32 s8, s8, 2
	v_lshl_or_b32 v7, 1, v4, s7
	v_mov_b32_e32 v6, s8
	s_and_b32 s7, exec_lo, s7
	s_cmp_eq_u32 s7, 0
	v_and_b32_e32 v8, s0, v7
	ds_bpermute_b32 v6, v6, v2
	s_cselect_b32 s7, -1, 0
	v_cmp_ne_u32_e32 vcc_lo, v8, v7
	s_or_b32 vcc_lo, vcc_lo, s7
	s_cbranch_vccz .LBB14_1
; %bb.5:                                ; %xv.v100
                                        ;   in Loop: Header=BB14_3 Depth=1
	s_getpc_b64 s[8:9]
	s_add_u32 s8, s8, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s9, s9, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[8:9], s[8:9], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v1, v5, s[8:9]
	s_branch .LBB14_1
.LBB14_6:                               ; %k_div_c_after1148
	s_inst_prefetch 0x2
	s_or_b32 exec_lo, exec_lo, s1
	v_lshlrev_b32_e32 v0, 1, v0
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	global_store_dwordx2 v[0:1], v[2:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_c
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 10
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
.Lfunc_end14:
	.size	k_div_c, .Lfunc_end14-k_div_c
                                        ; -- End function
	.set k_div_c.num_vgpr, 9
	.set k_div_c.num_agpr, 0
	.set k_div_c.numbered_sgpr, 10
	.set k_div_c.num_named_barrier, 0
	.set k_div_c.private_seg_size, 0
	.set k_div_c.uses_vcc, 1
	.set k_div_c.uses_flat_scratch, 0
	.set k_div_c.has_dyn_sized_stack, 0
	.set k_div_c.has_recursion, 0
	.set k_div_c.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 444
; TotalNumSgprs: 12
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 12
; NumVGPRsForWavesPerEU: 9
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
	.globl	k_div_exit                      ; -- Begin function k_div_exit
	.p2align	8
	.type	k_div_exit,@function
k_div_exit:                             ; @k_div_exit
; %bb.0:                                ; %entry
	s_load_dword s0, s[4:5], 0x14
	v_and_b32_e32 v1, 31, v0
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_u32_e32 vcc_lo, s0, v1
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB15_4
; %bb.1:                                ; %k_div_exit_after1177
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	s_and_b32 s0, exec_lo, 1
	v_cmp_eq_u32_e64 vcc_lo, s0, 0
	global_load_dword v2, v[2:3], off
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 3, v2
	v_readlane_b32 s4, v2, 0
	v_cmp_ne_u32_e64 s0, 0, v3
	v_cmp_eq_u32_e64 s1, 0, v3
	s_cbranch_vccz .LBB15_3
; %bb.2:                                ; %xv.v125
	s_getpc_b64 s[6:7]
	s_add_u32 s6, s6, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s7, s7, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v2, 1
	s_load_dwordx2 s[6:7], s[6:7], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v1, v2, s[6:7]
.LBB15_3:                               ; %xv.c125
	v_lshlrev_b32_e32 v0, 2, v0
	s_cmp_eq_u32 s0, exec_lo
	v_mov_b32_e32 v2, exec_lo
	s_cselect_b32 s5, -1, 0
	s_cmp_eq_u32 s1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_cndmask_b32_e64 v3, 0, 1, s5
	s_cselect_b32 s1, 0, 2
	v_mov_b32_e32 v4, s4
	v_or_b32_e32 v3, s1, v3
	v_add_co_u32 v5, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v6, null, s3, v1, vcc_lo
	v_mov_b32_e32 v1, s0
	global_store_dwordx4 v[5:6], v[1:4], off
.LBB15_4:                               ; %_L__BB15_2
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_exit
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end15:
	.size	k_div_exit, .Lfunc_end15-k_div_exit
                                        ; -- End function
	.set k_div_exit.num_vgpr, 7
	.set k_div_exit.num_agpr, 0
	.set k_div_exit.numbered_sgpr, 8
	.set k_div_exit.num_named_barrier, 0
	.set k_div_exit.private_seg_size, 0
	.set k_div_exit.uses_vcc, 1
	.set k_div_exit.uses_flat_scratch, 0
	.set k_div_exit.has_dyn_sized_stack, 0
	.set k_div_exit.has_recursion, 0
	.set k_div_exit.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 276
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 7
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
	.globl	k_match                         ; -- Begin function k_match
	.p2align	8
	.type	k_match,@function
k_match:                                ; @k_match
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[16:19], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	v_mov_b32_e32 v1, 0
	s_load_dword s0, s[4:5], 0x14
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshl_add_u32 v0, v0, 1, v0
	v_add_co_u32 v2, vcc_lo, v2, s16
	v_add_co_ci_u32_e64 v3, null, s17, v3, vcc_lo
	global_load_dword v2, v[2:3], off
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_u32_e32 v3, s0
	s_sub_i32 s1, 0, s0
	s_bitcmp1_b32 exec_lo, 1
	s_cselect_b32 s15, -1, 0
	v_rcp_iflag_f32_e32 v3, v3
	v_mul_f32_e32 v3, 0x4f7ffffe, v3
	v_cvt_u32_f32_e32 v3, v3
	v_mul_lo_u32 v4, s1, v3
	v_mul_hi_u32 v4, v3, v4
	v_add_nc_u32_e32 v3, v3, v4
	v_lshlrev_b64 v[4:5], 2, v[0:1]
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, v2, v3
	v_mul_lo_u32 v3, v3, s0
	v_sub_nc_u32_e32 v2, v2, v3
	v_subrev_nc_u32_e32 v3, s0, v2
	v_cmp_le_u32_e32 vcc_lo, s0, v2
	v_cndmask_b32_e32 v2, v2, v3, vcc_lo
	v_subrev_nc_u32_e32 v3, s0, v2
	v_cmp_le_u32_e32 vcc_lo, s0, v2
	v_cndmask_b32_e32 v6, v2, v3, vcc_lo
	v_mov_b32_e32 v3, v1
	v_add_nc_u32_e32 v2, 1, v0
	v_add_nc_u32_e32 v0, 2, v0
	v_readlane_b32 s1, v6, 1
	v_readlane_b32 s0, v6, 0
	v_readlane_b32 s2, v6, 2
	v_readlane_b32 s3, v6, 3
	v_readlane_b32 s4, v6, 4
	v_cmp_eq_u32_e32 vcc_lo, s1, v6
	v_readlane_b32 s5, v6, 5
	v_readlane_b32 s6, v6, 6
	v_readlane_b32 s7, v6, 7
	v_readlane_b32 s8, v6, 8
	v_readlane_b32 s9, v6, 9
	v_readlane_b32 s10, v6, 10
	v_readlane_b32 s11, v6, 11
	v_readlane_b32 s12, v6, 12
	v_readlane_b32 s13, v6, 13
	v_readlane_b32 s14, v6, 14
	v_readlane_b32 s16, v6, 15
	v_cmp_eq_u32_e64 s0, s0, v6
	s_and_b32 s15, s15, vcc_lo
	s_bitcmp1_b32 exec_lo, 0
	v_cmp_eq_u32_e64 s1, s2, v6
	v_cmp_eq_u32_e64 s2, s3, v6
	v_cmp_eq_u32_e64 s3, s4, v6
	v_cmp_eq_u32_e64 s4, s5, v6
	v_cmp_eq_u32_e64 s5, s6, v6
	v_cmp_eq_u32_e64 s6, s7, v6
	v_cmp_eq_u32_e64 s7, s8, v6
	v_cmp_eq_u32_e64 s8, s9, v6
	v_cmp_eq_u32_e64 s9, s10, v6
	v_cmp_eq_u32_e64 s10, s11, v6
	v_cmp_eq_u32_e64 s11, s12, v6
	v_cmp_eq_u32_e64 s12, s13, v6
	v_cmp_eq_u32_e64 s13, s14, v6
	v_cmp_eq_u32_e64 s14, s16, v6
	s_cselect_b32 s16, -1, 0
	v_cndmask_b32_e64 v7, 0, 2, s15
	s_and_b32 s0, s0, s16
	s_bitcmp1_b32 exec_lo, 2
	v_cndmask_b32_e64 v8, 0, 1, s0
	s_cselect_b32 s15, -1, 0
	v_readlane_b32 s17, v6, 16
	s_and_b32 s1, s15, s1
	s_bitcmp1_b32 exec_lo, 3
	v_or_b32_e32 v7, v7, v8
	s_cselect_b32 s15, -1, 0
	v_cndmask_b32_e64 v8, 0, 4, s1
	s_and_b32 s1, s15, s2
	s_bitcmp1_b32 exec_lo, 4
	v_cndmask_b32_e64 v9, 0, 8, s1
	s_cselect_b32 s2, -1, 0
	v_readlane_b32 s20, v6, 17
	s_and_b32 s2, s2, s3
	s_bitcmp1_b32 exec_lo, 5
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s3, -1, 0
	v_cndmask_b32_e64 v8, 0, 16, s2
	s_and_b32 s2, s3, s4
	s_bitcmp1_b32 exec_lo, 6
	v_cndmask_b32_e64 v9, 0, 32, s2
	s_cselect_b32 s3, -1, 0
	v_cmp_eq_u32_e32 vcc_lo, s17, v6
	s_and_b32 s3, s3, s5
	s_bitcmp1_b32 exec_lo, 7
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s4, -1, 0
	v_cndmask_b32_e64 v8, 0, 64, s3
	s_and_b32 s3, s4, s6
	s_bitcmp1_b32 exec_lo, 8
	v_cndmask_b32_e64 v9, 0, 0x80, s3
	s_cselect_b32 s4, -1, 0
	v_readlane_b32 s21, v6, 18
	s_and_b32 s4, s4, s7
	s_bitcmp1_b32 exec_lo, 9
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s5, -1, 0
	v_cndmask_b32_e64 v8, 0, 0x100, s4
	s_and_b32 s4, s5, s8
	s_bitcmp1_b32 exec_lo, 10
	v_cndmask_b32_e64 v9, 0, 0x200, s4
	s_cselect_b32 s5, -1, 0
	v_cmp_eq_u32_e64 s0, s20, v6
	s_and_b32 s5, s5, s9
	s_bitcmp1_b32 exec_lo, 11
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s6, -1, 0
	v_cndmask_b32_e64 v8, 0, 0x400, s5
	s_and_b32 s5, s6, s10
	s_bitcmp1_b32 exec_lo, 12
	v_cndmask_b32_e64 v9, 0, 0x800, s5
	s_cselect_b32 s6, -1, 0
	v_readlane_b32 s22, v6, 19
	s_and_b32 s6, s6, s11
	s_bitcmp1_b32 exec_lo, 13
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s7, -1, 0
	v_cndmask_b32_e64 v8, 0, 0x1000, s6
	s_and_b32 s6, s7, s12
	s_bitcmp1_b32 exec_lo, 14
	v_cndmask_b32_e64 v9, 0, 0x2000, s6
	s_cselect_b32 s7, -1, 0
	v_cmp_eq_u32_e64 s1, s21, v6
	s_and_b32 s7, s7, s13
	s_bitcmp1_b32 exec_lo, 15
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s8, -1, 0
	v_cndmask_b32_e64 v8, 0, 0x4000, s7
	s_and_b32 s7, s8, s14
	s_bitcmp1_b32 exec_lo, 16
	v_cndmask_b32_e64 v9, 0, 0x8000, s7
	s_cselect_b32 s8, -1, 0
	v_readlane_b32 s23, v6, 20
	s_and_b32 s8, s8, vcc_lo
	s_bitcmp1_b32 exec_lo, 17
	v_or3_b32 v7, v7, v8, v9
	s_cselect_b32 s9, -1, 0
	v_cmp_eq_u32_e64 s2, s22, v6
	s_and_b32 s0, s9, s0
	s_bitcmp1_b32 exec_lo, 18
	v_cndmask_b32_e64 v9, 0, 0x20000, s0
	s_cselect_b32 s0, -1, 0
	v_cndmask_b32_e64 v8, 0, 0x10000, s8
	s_and_b32 s0, s0, s1
	s_bitcmp1_b32 exec_lo, 19
	v_readlane_b32 s24, v6, 21
	s_cselect_b32 s1, -1, 0
	v_cmp_eq_u32_e64 s3, s23, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x40000, s0
	s_and_b32 s0, s1, s2
	s_bitcmp1_b32 exec_lo, 20
	v_readlane_b32 s25, v6, 22
	s_cselect_b32 s1, -1, 0
	v_cmp_eq_u32_e64 s4, s24, v6
	v_cndmask_b32_e64 v9, 0, 0x80000, s0
	s_and_b32 s1, s1, s3
	s_bitcmp1_b32 exec_lo, 21
	v_readlane_b32 s26, v6, 23
	s_cselect_b32 s2, -1, 0
	v_cmp_eq_u32_e64 s5, s25, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x100000, s1
	s_and_b32 s1, s2, s4
	s_bitcmp1_b32 exec_lo, 22
	v_readlane_b32 s27, v6, 24
	s_cselect_b32 s2, -1, 0
	v_cmp_eq_u32_e64 s6, s26, v6
	v_cndmask_b32_e64 v9, 0, 0x200000, s1
	s_and_b32 s2, s2, s5
	s_bitcmp1_b32 exec_lo, 23
	v_readlane_b32 s28, v6, 25
	s_cselect_b32 s3, -1, 0
	v_cmp_eq_u32_e64 s7, s27, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x400000, s2
	s_and_b32 s2, s3, s6
	s_bitcmp1_b32 exec_lo, 24
	v_readlane_b32 s29, v6, 26
	s_cselect_b32 s3, -1, 0
	v_cmp_eq_u32_e32 vcc_lo, s28, v6
	v_cndmask_b32_e64 v9, 0, 0x800000, s2
	s_and_b32 s3, s3, s7
	s_bitcmp1_b32 exec_lo, 25
	v_readlane_b32 s30, v6, 27
	s_cselect_b32 s4, -1, 0
	v_cmp_eq_u32_e64 s0, s29, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x1000000, s3
	s_and_b32 s3, s4, vcc_lo
	s_bitcmp1_b32 exec_lo, 26
	v_cndmask_b32_e64 v9, 0, 0x2000000, s3
	s_cselect_b32 s3, -1, 0
	v_readlane_b32 s31, v6, 28
	v_cmp_eq_u32_e64 s1, s30, v6
	s_and_b32 s0, s3, s0
	s_bitcmp1_b32 exec_lo, 27
	v_readlane_b32 s33, v6, 29
	s_cselect_b32 s3, -1, 0
	v_cmp_eq_u32_e64 s2, s31, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x4000000, s0
	s_and_b32 s0, s3, s1
	s_bitcmp1_b32 exec_lo, 28
	v_readlane_b32 s34, v6, 30
	s_cselect_b32 s1, -1, 0
	v_cmp_eq_u32_e32 vcc_lo, s33, v6
	v_cndmask_b32_e64 v9, 0, 0x8000000, s0
	s_and_b32 s1, s1, s2
	s_bitcmp1_b32 exec_lo, 29
	v_readlane_b32 s35, v6, 31
	s_cselect_b32 s2, -1, 0
	v_cmp_eq_u32_e64 s0, s34, v6
	v_or3_b32 v7, v7, v8, v9
	v_cndmask_b32_e64 v8, 0, 0x10000000, s1
	s_and_b32 s1, s2, vcc_lo
	s_bitcmp1_b32 exec_lo, 30
	v_cndmask_b32_e64 v9, 0, 0x20000000, s1
	s_cselect_b32 s1, -1, 0
	v_cmp_eq_u32_e32 vcc_lo, s35, v6
	s_and_b32 s0, s1, s0
	s_cmp_lt_i32 exec_lo, 0
	v_or3_b32 v6, v7, v8, v9
	s_cselect_b32 s1, -1, 0
	v_cndmask_b32_e64 v7, 0, 2.0, s0
	s_and_b32 s0, s1, vcc_lo
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_cndmask_b32_e64 v8, 0, 0x80000000, s0
	v_add_co_u32 v4, vcc_lo, v4, s18
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_ci_u32_e64 v5, null, s19, v5, vcc_lo
	v_or3_b32 v6, v6, v7, v8
	v_add_co_u32 v2, s0, v2, s18
	v_add_co_ci_u32_e64 v3, null, s19, v3, s0
	v_cmp_eq_u32_e32 vcc_lo, exec_lo, v6
	v_cndmask_b32_e64 v7, 0, 1, vcc_lo
	v_cndmask_b32_e64 v8, 0, exec_lo, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s18
	v_add_co_ci_u32_e64 v1, null, s19, v1, vcc_lo
	global_store_dword v[4:5], v6, off
	global_store_dword v[2:3], v8, off
	global_store_dword v[0:1], v7, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_match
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 10
		.amdhsa_next_free_sgpr 36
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
.Lfunc_end16:
	.size	k_match, .Lfunc_end16-k_match
                                        ; -- End function
	.set k_match.num_vgpr, 10
	.set k_match.num_agpr, 0
	.set k_match.numbered_sgpr, 36
	.set k_match.num_named_barrier, 0
	.set k_match.private_seg_size, 0
	.set k_match.uses_vcc, 1
	.set k_match.uses_flat_scratch, 0
	.set k_match.has_dyn_sized_stack, 0
	.set k_match.has_recursion, 0
	.set k_match.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1672
; TotalNumSgprs: 38
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 38
; NumVGPRsForWavesPerEU: 10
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
	.globl	k_redux                         ; -- Begin function k_redux
	.p2align	8
	.type	k_redux,@function
k_redux:                                ; @k_redux
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	s_and_b32 s4, exec_lo, 2
	v_mov_b32_e32 v5, v1
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_mul_lo_u32 v0, v0, 10
	v_mov_b32_e32 v14, v1
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	s_and_b32 s1, exec_lo, 1
	v_add_nc_u32_e32 v4, 4, v0
	s_cmp_eq_u32 s1, 0
	global_load_dword v9, v[2:3], off
	v_mov_b32_e32 v3, v1
	v_lshlrev_b64 v[6:7], 2, v[0:1]
	v_lshlrev_b64 v[12:13], 2, v[4:5]
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v2, 1, v9
	v_readlane_b32 s5, v9, 0
	v_readlane_b32 s0, v9, 1
	v_sub_nc_u32_e32 v8, 0, v2
	s_cselect_b32 s8, -1, s5
	s_cselect_b32 s9, 0x7fffffff, s5
	s_cselect_b32 s10, 0x80000000, s5
	v_add_nc_u32_e32 v2, 2, v0
	v_readlane_b32 s6, v8, 0
	v_readlane_b32 s7, v8, 1
	v_readlane_b32 s15, v8, 2
	v_readlane_b32 s21, v8, 3
	v_readlane_b32 s25, v8, 5
	s_cselect_b32 s6, 0x7fffffff, s6
	v_readlane_b32 s29, v8, 7
	s_min_i32 s7, s6, s7
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s31, v8, 9
	s_cselect_b32 s6, s6, s7
	s_max_i32 s7, s10, s0
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s36, v8, 11
	s_cselect_b32 s7, s10, s7
	s_min_i32 s10, s9, s0
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s39, v8, 13
	s_cselect_b32 s13, s9, s10
	s_bfe_i32 s11, exec_lo, 0x10000
	v_readlane_b32 s10, v9, 2
	s_and_b32 s5, s11, s5
	v_readlane_b32 s9, v9, 3
	s_max_u32 s12, s5, s0
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s43, v8, 15
	s_cselect_b32 s14, s5, s12
	s_min_u32 s12, s8, s0
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s49, v8, 17
	s_cselect_b32 s16, s8, s12
	s_and_b32 s8, exec_lo, 4
	s_and_b32 s12, exec_lo, 8
	s_max_u32 s17, s14, s10
	s_min_i32 s18, s13, s10
	s_max_i32 s19, s7, s10
	s_min_i32 s15, s6, s15
	s_min_u32 s20, s16, s10
	s_cmp_eq_u32 s8, 0
	v_readlane_b32 s59, v8, 19
	s_cselect_b32 s6, s6, s15
	s_cselect_b32 s16, s16, s20
	s_cselect_b32 s14, s14, s17
	s_cselect_b32 s13, s13, s18
	s_cselect_b32 s7, s7, s19
	s_min_i32 s15, s6, s21
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s19, v8, 4
	s_cselect_b32 s17, s6, s15
	s_max_i32 s6, s7, s9
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s63, v8, 21
	s_cselect_b32 s18, s7, s6
	s_min_i32 s7, s13, s9
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s6, v9, 4
	s_cselect_b32 s13, s13, s7
	s_max_u32 s15, s14, s9
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s7, v9, 5
	s_cselect_b32 s14, s14, s15
	s_min_u32 s15, s16, s9
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s71, v8, 23
	s_cselect_b32 s20, s16, s15
	s_and_b32 s15, exec_lo, 16
	s_and_b32 s16, exec_lo, 32
	s_max_u32 s21, s14, s6
	s_min_i32 s22, s13, s6
	s_max_i32 s23, s18, s6
	s_min_i32 s19, s17, s19
	s_min_u32 s24, s20, s6
	s_cmp_eq_u32 s15, 0
	v_readlane_b32 s77, v8, 25
	s_cselect_b32 s21, s14, s21
	s_cselect_b32 s14, s13, s22
	s_cselect_b32 s13, s17, s19
	s_cselect_b32 s20, s20, s24
	s_cselect_b32 s17, s18, s23
	s_min_i32 s18, s13, s25
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s24, v8, 6
	s_cselect_b32 s18, s13, s18
	s_max_i32 s13, s17, s7
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s83, v8, 27
	s_cselect_b32 s17, s17, s13
	s_min_i32 s19, s14, s7
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s13, v9, 6
	s_cselect_b32 s19, s14, s19
	s_max_u32 s22, s21, s7
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s14, v9, 7
	s_cselect_b32 s23, s21, s22
	s_min_u32 s21, s20, s7
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s89, v8, 29
	s_cselect_b32 s20, s20, s21
	s_and_b32 s21, exec_lo, 64
	s_and_b32 s22, exec_lo, 0x80
	s_max_u32 s25, s23, s13
	s_min_i32 s26, s19, s13
	s_max_i32 s27, s17, s13
	s_min_i32 s24, s18, s24
	s_min_u32 s28, s20, s13
	s_cmp_eq_u32 s21, 0
	v_lshlrev_b64 v[10:11], 2, v[2:3]
	s_cselect_b32 s18, s18, s24
	s_cselect_b32 s20, s20, s28
	s_cselect_b32 s23, s23, s25
	s_cselect_b32 s19, s19, s26
	s_cselect_b32 s17, s17, s27
	s_min_i32 s24, s18, s29
	s_cmp_eq_u32 s22, 0
	v_readlane_b32 s27, v8, 8
	s_cselect_b32 s24, s18, s24
	s_max_i32 s18, s17, s14
	s_cmp_eq_u32 s22, 0
	v_add_co_u32 v2, vcc_lo, v6, s2
	s_cselect_b32 s25, s17, s18
	s_min_i32 s18, s19, s14
	s_cmp_eq_u32 s22, 0
	v_readlane_b32 s17, v9, 8
	s_cselect_b32 s19, s19, s18
	s_max_u32 s26, s23, s14
	s_cmp_eq_u32 s22, 0
	v_readlane_b32 s18, v9, 9
	s_cselect_b32 s23, s23, s26
	s_min_u32 s26, s20, s14
	s_cmp_eq_u32 s22, 0
	v_add_co_ci_u32_e64 v3, null, s3, v7, vcc_lo
	s_cselect_b32 s20, s20, s26
	s_and_b32 s34, exec_lo, 0x100
	s_and_b32 s35, exec_lo, 0x200
	s_max_u32 s26, s23, s17
	s_min_i32 s28, s19, s17
	s_max_i32 s29, s25, s17
	s_min_i32 s27, s24, s27
	s_min_u32 s30, s20, s17
	s_cmp_eq_u32 s34, 0
	v_add_co_u32 v4, vcc_lo, v10, s2
	s_cselect_b32 s30, s20, s30
	s_cselect_b32 s20, s19, s28
	s_cselect_b32 s19, s24, s27
	s_cselect_b32 s23, s23, s26
	s_cselect_b32 s24, s25, s29
	s_min_i32 s25, s19, s31
	s_cmp_eq_u32 s35, 0
	v_readlane_b32 s28, v8, 10
	s_cselect_b32 s25, s19, s25
	s_max_i32 s19, s24, s18
	s_cmp_eq_u32 s35, 0
	v_add_co_ci_u32_e64 v5, null, s3, v11, vcc_lo
	s_cselect_b32 s24, s24, s19
	s_min_i32 s26, s20, s18
	s_cmp_eq_u32 s35, 0
	v_readlane_b32 s19, v9, 10
	s_cselect_b32 s26, s20, s26
	s_max_u32 s27, s23, s18
	s_cmp_eq_u32 s35, 0
	v_readlane_b32 s20, v9, 11
	s_cselect_b32 s23, s23, s27
	s_min_u32 s27, s30, s18
	s_cmp_eq_u32 s35, 0
	v_add_co_u32 v6, vcc_lo, v12, s2
	s_cselect_b32 s27, s30, s27
	s_and_b32 s46, exec_lo, 0x400
	s_and_b32 s47, exec_lo, 0x800
	s_max_u32 s29, s23, s19
	s_min_i32 s30, s26, s19
	s_max_i32 s31, s24, s19
	s_min_i32 s28, s25, s28
	s_min_u32 s33, s27, s19
	s_cmp_eq_u32 s46, 0
	v_or_b32_e32 v12, 0xf0f0000, v9
	s_cselect_b32 s29, s23, s29
	s_cselect_b32 s23, s25, s28
	s_cselect_b32 s27, s27, s33
	s_cselect_b32 s26, s26, s30
	s_cselect_b32 s24, s24, s31
	s_min_i32 s25, s23, s36
	s_cmp_eq_u32 s47, 0
	v_readlane_b32 s33, v8, 12
	s_cselect_b32 s28, s23, s25
	s_max_i32 s25, s24, s20
	s_cmp_eq_u32 s47, 0
	v_readlane_b32 s23, v9, 12
	s_cselect_b32 s30, s24, s25
	s_min_i32 s25, s26, s20
	s_cmp_eq_u32 s47, 0
	v_readlane_b32 s24, v9, 13
	s_cselect_b32 s26, s26, s25
	s_max_u32 s31, s29, s20
	s_cmp_eq_u32 s47, 0
	v_readlane_b32 s25, v9, 14
	s_cselect_b32 s29, s29, s31
	s_min_u32 s31, s27, s20
	s_cmp_eq_u32 s47, 0
	v_and_b32_e32 v10, 0xf0f0, v9
	s_cselect_b32 s27, s27, s31
	s_and_b32 s50, exec_lo, 0x1000
	s_and_b32 s51, exec_lo, 0x2000
	s_max_u32 s31, s29, s23
	s_min_i32 s36, s26, s23
	s_max_i32 s37, s30, s23
	s_min_i32 s33, s28, s33
	s_min_u32 s38, s27, s23
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s94, v12, 14
	s_cselect_b32 s28, s28, s33
	s_cselect_b32 s27, s27, s38
	s_cselect_b32 s38, s29, s31
	s_cselect_b32 s26, s26, s36
	s_cselect_b32 s31, s30, s37
	s_min_i32 s30, s28, s39
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s39, v8, 14
	s_cselect_b32 s28, s28, s30
	s_max_i32 s33, s31, s24
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s29, v9, 15
	s_cselect_b32 s36, s31, s33
	s_min_i32 s33, s26, s24
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s30, v9, 16
	s_cselect_b32 s26, s26, s33
	s_max_u32 s37, s38, s24
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s31, v9, 17
	s_cselect_b32 s37, s38, s37
	s_min_u32 s38, s27, s24
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s33, v9, 18
	s_cselect_b32 s27, s27, s38
	s_and_b32 s52, exec_lo, 0x4000
	s_and_b32 s53, exec_lo, 0x8000
	s_max_u32 s38, s37, s25
	s_min_i32 s40, s26, s25
	s_max_i32 s41, s36, s25
	s_min_i32 s39, s28, s39
	s_min_u32 s42, s27, s25
	s_cmp_eq_u32 s52, 0
	v_readlane_b32 s95, v12, 13
	s_cselect_b32 s28, s28, s39
	s_cselect_b32 s27, s27, s42
	s_cselect_b32 s37, s37, s38
	s_cselect_b32 s26, s26, s40
	s_cselect_b32 s36, s36, s41
	s_min_i32 s38, s28, s43
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s43, v8, 16
	s_cselect_b32 s28, s28, s38
	s_max_i32 s38, s36, s29
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s39, v9, 19
	s_cselect_b32 s36, s36, s38
	s_min_i32 s38, s26, s29
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s40, v9, 20
	s_cselect_b32 s26, s26, s38
	s_max_u32 s38, s37, s29
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s41, v9, 21
	s_cselect_b32 s37, s37, s38
	s_min_u32 s38, s27, s29
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s42, v9, 22
	s_cselect_b32 s27, s27, s38
	s_and_b32 s56, exec_lo, 0x10000
	s_and_b32 s57, exec_lo, 0x20000
	s_max_u32 s38, s37, s30
	s_min_i32 s44, s26, s30
	s_max_i32 s45, s36, s30
	s_min_i32 s43, s28, s43
	s_min_u32 s48, s27, s30
	s_cmp_eq_u32 s56, 0
	v_readlane_b32 s96, v12, 7
	s_cselect_b32 s37, s37, s38
	s_cselect_b32 s38, s26, s44
	s_cselect_b32 s26, s28, s43
	s_cselect_b32 s48, s27, s48
	s_cselect_b32 s27, s36, s45
	s_min_i32 s28, s26, s49
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s49, v8, 18
	s_cselect_b32 s36, s26, s28
	s_max_i32 s28, s27, s31
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s44, v9, 23
	s_cselect_b32 s43, s27, s28
	s_min_i32 s28, s38, s31
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s26, v9, 24
	s_cselect_b32 s38, s38, s28
	s_max_u32 s45, s37, s31
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s27, v9, 25
	s_cselect_b32 s37, s37, s45
	s_min_u32 s45, s48, s31
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s28, v9, 26
	s_cselect_b32 s45, s48, s45
	s_and_b32 s65, exec_lo, 0x40000
	s_and_b32 s67, exec_lo, 0x80000
	s_max_u32 s48, s37, s33
	s_min_i32 s54, s38, s33
	s_max_i32 s55, s43, s33
	s_min_i32 s49, s36, s49
	s_min_u32 s58, s45, s33
	s_cmp_eq_u32 s65, 0
	v_readlane_b32 s97, v12, 4
	s_cselect_b32 s48, s37, s48
	s_cselect_b32 s37, s36, s49
	s_cselect_b32 s45, s45, s58
	s_cselect_b32 s54, s38, s54
	s_cselect_b32 s38, s43, s55
	s_min_i32 s43, s37, s59
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s59, v8, 20
	s_cselect_b32 s49, s37, s43
	s_max_i32 s43, s38, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s36, v9, 27
	s_cselect_b32 s55, s38, s43
	s_min_i32 s43, s54, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s37, v9, 28
	s_cselect_b32 s54, s54, s43
	s_max_u32 s58, s48, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s38, v9, 29
	s_cselect_b32 s48, s48, s58
	s_min_u32 s58, s45, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s43, v9, 30
	s_cselect_b32 s45, s45, s58
	s_and_b32 s69, exec_lo, 0x100000
	s_and_b32 s68, exec_lo, 0x200000
	s_max_u32 s58, s48, s40
	s_min_i32 s60, s54, s40
	s_max_i32 s61, s55, s40
	s_min_i32 s59, s49, s59
	s_min_u32 s62, s45, s40
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s98, v12, 2
	s_cselect_b32 s49, s49, s59
	s_cselect_b32 s62, s45, s62
	s_cselect_b32 s48, s48, s58
	s_cselect_b32 s54, s54, s60
	s_cselect_b32 s55, s55, s61
	s_min_i32 s58, s49, s63
	s_cmp_eq_u32 s68, 0
	v_readlane_b32 s60, v8, 22
	s_cselect_b32 s49, s49, s58
	s_max_i32 s58, s55, s41
	s_cmp_eq_u32 s68, 0
	v_readlane_b32 s45, v9, 31
	s_cselect_b32 s55, s55, s58
	s_min_i32 s58, s54, s41
	s_cmp_eq_u32 s68, 0
	v_readlane_b32 s59, v12, 31
	s_cselect_b32 s54, s54, s58
	s_max_u32 s58, s48, s41
	s_cmp_eq_u32 s68, 0
	v_add_co_ci_u32_e64 v7, null, s3, v13, vcc_lo
	s_cselect_b32 s48, s48, s58
	s_min_u32 s58, s62, s41
	s_cmp_eq_u32 s68, 0
	v_add_nc_u32_e32 v13, 6, v0
	s_cselect_b32 s58, s62, s58
	s_and_b32 s66, exec_lo, 0x400000
	s_and_b32 s64, exec_lo, 0x800000
	s_max_u32 s61, s48, s42
	s_min_i32 s62, s54, s42
	s_max_i32 s63, s55, s42
	s_min_i32 s60, s49, s60
	s_min_u32 s70, s58, s42
	s_cmp_eq_u32 s66, 0
	v_add_nc_u32_e32 v0, 8, v0
	s_cselect_b32 s49, s49, s60
	s_cselect_b32 s58, s58, s70
	s_cselect_b32 s48, s48, s61
	s_cselect_b32 s54, s54, s62
	s_cselect_b32 s55, s55, s63
	s_min_i32 s60, s49, s71
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s71, v8, 24
	s_cselect_b32 s49, s49, s60
	s_max_i32 s60, s55, s44
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s61, v12, 30
	s_cselect_b32 s55, s55, s60
	s_min_i32 s60, s54, s44
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s62, v12, 29
	s_cselect_b32 s54, s54, s60
	s_max_u32 s60, s48, s44
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s63, v12, 28
	s_cselect_b32 s48, s48, s60
	s_min_u32 s60, s58, s44
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s70, v12, 27
	s_cselect_b32 s58, s58, s60
	s_and_b32 s72, exec_lo, 0x1000000
	s_and_b32 s73, exec_lo, 0x2000000
	s_max_u32 s60, s48, s26
	s_min_i32 s74, s54, s26
	s_max_i32 s75, s55, s26
	s_min_i32 s71, s49, s71
	s_min_u32 s76, s58, s26
	s_cmp_eq_u32 s72, 0
	v_lshlrev_b64 v[14:15], 2, v[13:14]
	s_cselect_b32 s49, s49, s71
	s_cselect_b32 s58, s58, s76
	s_cselect_b32 s48, s48, s60
	s_cselect_b32 s54, s54, s74
	s_cselect_b32 s55, s55, s75
	s_min_i32 s60, s49, s77
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s77, v8, 26
	s_cselect_b32 s49, s49, s60
	s_max_i32 s60, s55, s27
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s71, v12, 26
	s_cselect_b32 s55, s55, s60
	s_min_i32 s60, s54, s27
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s74, v12, 25
	s_cselect_b32 s54, s54, s60
	s_max_u32 s60, s48, s27
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s75, v12, 24
	s_cselect_b32 s48, s48, s60
	s_min_u32 s60, s58, s27
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s76, v12, 23
	s_cselect_b32 s58, s58, s60
	s_and_b32 s78, exec_lo, 0x4000000
	s_and_b32 s60, exec_lo, 0x8000000
	s_max_u32 s79, s48, s28
	s_min_i32 s80, s54, s28
	s_max_i32 s81, s55, s28
	s_min_i32 s77, s49, s77
	s_min_u32 s82, s58, s28
	s_cmp_eq_u32 s78, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_cselect_b32 s49, s49, s77
	s_cselect_b32 s58, s58, s82
	s_cselect_b32 s48, s48, s79
	s_cselect_b32 s54, s54, s80
	s_cselect_b32 s55, s55, s81
	s_min_i32 s77, s49, s83
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s83, v8, 28
	s_cselect_b32 s49, s49, s77
	s_max_i32 s77, s55, s36
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s79, v12, 22
	s_cselect_b32 s55, s55, s77
	s_min_i32 s77, s54, s36
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s80, v12, 21
	s_cselect_b32 s54, s54, s77
	s_max_u32 s77, s48, s36
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s81, v12, 20
	s_cselect_b32 s48, s48, s77
	s_min_u32 s77, s58, s36
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s82, v12, 19
	s_cselect_b32 s58, s58, s77
	s_and_b32 s77, exec_lo, 0x10000000
	s_and_b32 s84, exec_lo, 0x20000000
	s_max_u32 s85, s48, s37
	s_min_i32 s86, s54, s37
	s_max_i32 s87, s55, s37
	s_min_i32 s83, s49, s83
	s_min_u32 s88, s58, s37
	s_cmp_eq_u32 s77, 0
	v_add_co_u32 v14, vcc_lo, v14, s2
	s_cselect_b32 s49, s49, s83
	s_cselect_b32 s58, s58, s88
	s_cselect_b32 s48, s48, s85
	s_cselect_b32 s54, s54, s86
	s_cselect_b32 s55, s55, s87
	s_min_i32 s83, s49, s89
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s89, v8, 30
	s_cselect_b32 s49, s49, s83
	s_max_i32 s83, s55, s38
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s85, v12, 18
	s_cselect_b32 s55, s55, s83
	s_min_i32 s83, s54, s38
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s86, v12, 17
	s_cselect_b32 s54, s54, s83
	s_max_u32 s83, s48, s38
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s87, v12, 16
	s_cselect_b32 s48, s48, s83
	s_min_u32 s83, s58, s38
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s88, v12, 15
	s_cselect_b32 s58, s58, s83
	s_and_b32 s83, exec_lo, 2.0
	s_max_u32 s90, s48, s43
	s_min_i32 s91, s54, s43
	s_max_i32 s92, s55, s43
	s_min_i32 s89, s49, s89
	s_min_u32 s93, s58, s43
	s_cmp_eq_u32 s83, 0
	v_add_co_ci_u32_e64 v15, null, s3, v15, vcc_lo
	s_cselect_b32 s58, s58, s93
	v_readlane_b32 s93, v8, 31
	s_cselect_b32 s90, s48, s90
	s_cselect_b32 s48, s49, s89
	s_cselect_b32 s91, s54, s91
	s_cselect_b32 s49, s55, s92
	s_min_i32 s54, s48, s93
	s_cmp_lt_i32 exec_lo, 0
	v_readlane_b32 s89, v12, 12
	s_cselect_b32 s48, s54, s48
	s_max_i32 s55, s49, s45
	s_cmp_lt_i32 exec_lo, 0
	v_readlane_b32 s92, v12, 11
	s_cselect_b32 s54, s59, -1
	s_cselect_b32 s49, s55, s49
	s_min_i32 s55, s91, s45
	s_cmp_lt_i32 exec_lo, 0
	v_readlane_b32 s93, v12, 10
	s_cselect_b32 s55, s55, s91
	s_max_u32 s59, s90, s45
	s_cmp_lt_i32 exec_lo, 0
	v_mov_b32_e32 v9, s55
	s_cselect_b32 s55, s59, s90
	s_min_u32 s59, s58, s45
	s_cmp_lt_i32 exec_lo, 0
	v_mov_b32_e32 v8, s55
	s_cselect_b32 s58, s59, s58
	s_cmp_eq_u32 s83, 0
	v_mov_b32_e32 v11, s58
	s_cselect_b32 s55, -1, s61
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s91, v12, 9
	s_cselect_b32 s58, -1, s62
	s_cmp_eq_u32 s77, 0
	v_readlane_b32 s90, v12, 8
	s_cselect_b32 s59, -1, s63
	s_cmp_eq_u32 s60, 0
	v_readlane_b32 s83, v12, 6
	s_cselect_b32 s60, -1, s70
	s_cmp_eq_u32 s78, 0
	v_readlane_b32 s84, v12, 5
	s_cselect_b32 s61, -1, s71
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s77, v12, 3
	s_cselect_b32 s62, -1, s74
	s_cmp_eq_u32 s72, 0
	v_readlane_b32 s70, v12, 1
	s_cselect_b32 s63, -1, s75
	s_cmp_eq_u32 s64, 0
	v_readlane_b32 s71, v12, 0
	s_cselect_b32 s64, -1, s76
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s72, v10, 0
	s_cselect_b32 s66, -1, s79
	s_cmp_eq_u32 s68, 0
	v_readlane_b32 s73, v10, 1
	s_cselect_b32 s68, -1, s80
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s74, v10, 2
	s_cselect_b32 s69, -1, s81
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s75, v10, 3
	s_cselect_b32 s67, -1, s82
	s_cmp_eq_u32 s65, 0
	v_readlane_b32 s76, v10, 4
	s_cselect_b32 s65, -1, s85
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s78, v10, 5
	s_cselect_b32 s57, -1, s86
	s_cmp_eq_u32 s56, 0
	v_readlane_b32 s79, v10, 6
	s_cselect_b32 s56, -1, s87
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s80, v10, 7
	s_cselect_b32 s53, -1, s88
	s_cmp_eq_u32 s52, 0
	v_readlane_b32 s81, v10, 8
	s_cselect_b32 s52, -1, s94
	s_cmp_eq_u32 s51, 0
	v_readlane_b32 s82, v10, 9
	s_cselect_b32 s51, -1, s95
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s85, v10, 10
	s_cselect_b32 s50, -1, s89
	s_cmp_eq_u32 s47, 0
	v_readlane_b32 s86, v10, 11
	s_cselect_b32 s47, -1, s92
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s87, v10, 12
	s_cselect_b32 s46, -1, s93
	s_cmp_eq_u32 s35, 0
	v_readlane_b32 s88, v10, 13
	s_cselect_b32 s91, -1, s91
	s_cmp_eq_u32 s34, 0
	v_readlane_b32 s89, v10, 14
	s_cselect_b32 s90, -1, s90
	s_cmp_eq_u32 s22, 0
	v_readlane_b32 s35, v10, 15
	s_cselect_b32 s92, -1, s96
	s_cmp_eq_u32 s21, 0
	v_readlane_b32 s34, v10, 16
	s_cselect_b32 s83, -1, s83
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s22, v10, 17
	s_cselect_b32 s84, -1, s84
	s_cmp_eq_u32 s15, 0
	v_readlane_b32 s21, v10, 18
	s_cselect_b32 s93, -1, s97
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s16, v10, 19
	s_cselect_b32 s77, -1, s77
	s_cmp_eq_u32 s8, 0
	v_readlane_b32 s15, v10, 20
	s_cselect_b32 s94, -1, s98
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s12, v10, 21
	s_cselect_b32 s70, -1, s70
	s_cmp_eq_u32 s1, 0
	v_readlane_b32 s8, v10, 22
	s_cselect_b32 s71, -1, s71
	s_and_b32 s11, s11, s72
	s_bfe_i32 s72, exec_lo, 0x10001
	s_and_b32 s70, s70, s71
	s_bfe_i32 s71, exec_lo, 0x10002
	s_and_b32 s0, s72, s0
	s_and_b32 s72, s72, s73
	s_bfe_i32 s73, exec_lo, 0x10003
	s_and_b32 s10, s71, s10
	s_or_b32 s11, s72, s11
	s_add_i32 s72, s5, s0
	s_and_b32 s71, s71, s74
	s_bfe_i32 s74, exec_lo, 0x10004
	s_and_b32 s9, s73, s9
	s_xor_b32 s0, s5, s0
	s_add_i32 s72, s72, s10
	s_and_b32 s73, s73, s75
	s_bfe_i32 s75, exec_lo, 0x10005
	s_and_b32 s6, s74, s6
	s_and_b32 s70, s70, s94
	s_or_b32 s11, s11, s71
	s_xor_b32 s0, s0, s10
	s_add_i32 s72, s72, s9
	s_and_b32 s74, s74, s76
	s_bfe_i32 s76, exec_lo, 0x10006
	s_and_b32 s7, s75, s7
	s_and_b32 s70, s70, s77
	s_or_b32 s11, s11, s73
	s_xor_b32 s0, s0, s9
	s_add_i32 s72, s72, s6
	s_and_b32 s75, s75, s78
	s_bfe_i32 s78, exec_lo, 0x10007
	s_and_b32 s13, s76, s13
	s_and_b32 s70, s70, s93
	s_or_b32 s11, s11, s74
	s_xor_b32 s0, s0, s6
	s_add_i32 s72, s72, s7
	s_and_b32 s76, s76, s79
	s_bfe_i32 s79, exec_lo, 0x10008
	s_and_b32 s14, s78, s14
	s_and_b32 s70, s70, s84
	s_or_b32 s11, s11, s75
	s_xor_b32 s0, s0, s7
	s_add_i32 s7, s72, s13
	s_and_b32 s78, s78, s80
	s_bfe_i32 s80, exec_lo, 0x10009
	s_and_b32 s17, s79, s17
	s_and_b32 s70, s70, s83
	s_or_b32 s11, s11, s76
	s_add_i32 s7, s7, s14
	s_xor_b32 s0, s0, s13
	s_and_b32 s79, s79, s81
	s_bfe_i32 s81, exec_lo, 0x1000a
	s_and_b32 s18, s80, s18
	s_and_b32 s70, s70, s92
	s_or_b32 s11, s11, s78
	s_add_i32 s7, s7, s17
	s_xor_b32 s0, s0, s14
	s_and_b32 s80, s80, s82
	s_bfe_i32 s82, exec_lo, 0x1000b
	s_and_b32 s19, s81, s19
	s_and_b32 s13, s70, s90
	s_or_b32 s11, s11, s79
	s_add_i32 s7, s7, s18
	s_xor_b32 s0, s0, s17
	s_and_b32 s81, s81, s85
	s_bfe_i32 s85, exec_lo, 0x1000c
	s_and_b32 s20, s82, s20
	s_and_b32 s13, s13, s91
	s_or_b32 s11, s11, s80
	s_add_i32 s7, s7, s19
	s_xor_b32 s0, s0, s18
	s_and_b32 s82, s82, s86
	s_bfe_i32 s86, exec_lo, 0x1000d
	s_and_b32 s23, s85, s23
	s_and_b32 s13, s13, s46
	s_or_b32 s11, s11, s81
	s_add_i32 s7, s7, s20
	s_xor_b32 s0, s0, s19
	s_and_b32 s85, s85, s87
	s_bfe_i32 s87, exec_lo, 0x1000e
	s_and_b32 s24, s86, s24
	s_and_b32 s13, s13, s47
	s_or_b32 s11, s11, s82
	s_add_i32 s7, s7, s23
	s_xor_b32 s0, s0, s20
	s_and_b32 s86, s86, s88
	s_bfe_i32 s88, exec_lo, 0x1000f
	s_and_b32 s25, s87, s25
	s_and_b32 s13, s13, s50
	s_or_b32 s11, s11, s85
	s_add_i32 s7, s7, s24
	s_xor_b32 s0, s0, s23
	s_and_b32 s87, s87, s89
	s_bfe_i32 s89, exec_lo, 0x10010
	s_and_b32 s29, s88, s29
	s_and_b32 s13, s13, s51
	s_or_b32 s11, s11, s86
	s_add_i32 s7, s7, s25
	s_xor_b32 s0, s0, s24
	s_and_b32 s35, s88, s35
	s_bfe_i32 s88, exec_lo, 0x10011
	s_and_b32 s30, s89, s30
	s_and_b32 s13, s13, s52
	s_or_b32 s11, s11, s87
	s_add_i32 s7, s7, s29
	s_xor_b32 s0, s0, s25
	s_and_b32 s34, s89, s34
	s_bfe_i32 s89, exec_lo, 0x10012
	s_and_b32 s31, s88, s31
	s_and_b32 s13, s13, s53
	s_or_b32 s11, s11, s35
	s_add_i32 s7, s7, s30
	s_xor_b32 s0, s0, s29
	s_and_b32 s22, s88, s22
	s_bfe_i32 s88, exec_lo, 0x10013
	s_and_b32 s33, s89, s33
	s_and_b32 s13, s13, s56
	s_or_b32 s11, s11, s34
	s_add_i32 s7, s7, s31
	s_xor_b32 s0, s0, s30
	s_and_b32 s21, s89, s21
	s_bfe_i32 s89, exec_lo, 0x10014
	s_and_b32 s39, s88, s39
	s_and_b32 s13, s13, s57
	s_or_b32 s11, s11, s22
	s_add_i32 s7, s7, s33
	s_xor_b32 s0, s0, s31
	s_and_b32 s16, s88, s16
	s_bfe_i32 s88, exec_lo, 0x10015
	s_and_b32 s40, s89, s40
	s_and_b32 s13, s13, s65
	s_or_b32 s11, s11, s21
	s_add_i32 s7, s7, s39
	s_xor_b32 s0, s0, s33
	s_and_b32 s15, s89, s15
	s_bfe_i32 s89, exec_lo, 0x10016
	s_and_b32 s41, s88, s41
	s_and_b32 s13, s13, s67
	s_or_b32 s11, s11, s16
	s_add_i32 s7, s7, s40
	v_readlane_b32 s4, v10, 23
	s_xor_b32 s0, s0, s39
	s_and_b32 s12, s88, s12
	s_bfe_i32 s88, exec_lo, 0x10017
	s_and_b32 s42, s89, s42
	s_and_b32 s13, s13, s69
	s_or_b32 s11, s11, s15
	s_add_i32 s7, s7, s41
	v_readlane_b32 s1, v10, 24
	s_xor_b32 s0, s0, s40
	s_and_b32 s8, s89, s8
	s_and_b32 s44, s88, s44
	s_bfe_i32 s93, exec_lo, 0x10018
	s_and_b32 s13, s13, s68
	s_or_b32 s11, s11, s12
	s_add_i32 s7, s7, s42
	v_readlane_b32 s89, v10, 25
	s_xor_b32 s0, s0, s41
	s_and_b32 s4, s88, s4
	s_bfe_i32 s73, exec_lo, 0x10019
	s_and_b32 s26, s93, s26
	s_and_b32 s13, s13, s66
	s_or_b32 s8, s11, s8
	s_add_i32 s7, s7, s44
	v_readlane_b32 s88, v10, 26
	s_xor_b32 s0, s0, s42
	s_bfe_i32 s9, exec_lo, 0x1001a
	s_and_b32 s27, s73, s27
	s_and_b32 s12, s13, s64
	s_add_i32 s7, s7, s26
	s_or_b32 s4, s8, s4
	s_and_b32 s1, s93, s1
	v_readlane_b32 s94, v10, 27
	s_xor_b32 s0, s0, s44
	s_bfe_i32 s84, exec_lo, 0x1001b
	s_and_b32 s28, s9, s28
	s_and_b32 s11, s12, s63
	s_add_i32 s7, s7, s27
	s_or_b32 s1, s4, s1
	s_and_b32 s4, s73, s89
	v_readlane_b32 s5, v10, 28
	s_xor_b32 s0, s0, s26
	s_bfe_i32 s74, exec_lo, 0x1001c
	s_and_b32 s36, s84, s36
	s_and_b32 s11, s11, s62
	s_add_i32 s7, s7, s28
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s9, s88
	v_readlane_b32 s77, v10, 29
	s_xor_b32 s0, s0, s27
	s_bfe_i32 s6, exec_lo, 0x1001d
	s_and_b32 s37, s74, s37
	s_and_b32 s11, s11, s61
	s_add_i32 s7, s7, s36
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s84, s94
	v_readlane_b32 s71, v10, 30
	s_xor_b32 s0, s0, s28
	s_bfe_i32 s83, exec_lo, 0x1001e
	s_and_b32 s38, s6, s38
	s_and_b32 s11, s11, s60
	s_add_i32 s7, s7, s37
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s74, s5
	v_readlane_b32 s10, v10, 31
	s_xor_b32 s0, s0, s36
	s_ashr_i32 s75, exec_lo, 31
	s_and_b32 s43, s83, s43
	s_and_b32 s11, s11, s59
	s_add_i32 s7, s7, s38
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s6, s77
	s_xor_b32 s0, s0, s37
	s_and_b32 s45, s75, s45
	s_and_b32 s11, s11, s58
	s_add_i32 s7, s7, s43
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s83, s71
	s_xor_b32 s0, s0, s38
	s_and_b32 s11, s11, s55
	s_add_i32 s7, s7, s45
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s75, s10
	s_xor_b32 s0, s0, s43
	s_and_b32 s11, s11, s54
	v_mov_b32_e32 v10, s7
	s_or_b32 s1, s1, s4
	s_xor_b32 s0, s0, s45
	v_mov_b32_e32 v12, s11
	v_mov_b32_e32 v13, s1
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_mov_b32_e32 v16, s0
	v_mov_b32_e32 v17, s7
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	v_mov_b32_e32 v18, s49
	v_mov_b32_e32 v19, s48
	global_store_dwordx2 v[2:3], v[10:11], off
	global_store_dwordx2 v[4:5], v[8:9], off
	global_store_dwordx2 v[6:7], v[12:13], off
	global_store_dwordx2 v[14:15], v[16:17], off
	global_store_dwordx2 v[0:1], v[18:19], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_redux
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 20
		.amdhsa_next_free_sgpr 99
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
.Lfunc_end17:
	.size	k_redux, .Lfunc_end17-k_redux
                                        ; -- End function
	.set k_redux.num_vgpr, 20
	.set k_redux.num_agpr, 0
	.set k_redux.numbered_sgpr, 99
	.set k_redux.num_named_barrier, 0
	.set k_redux.private_seg_size, 0
	.set k_redux.uses_vcc, 1
	.set k_redux.uses_flat_scratch, 0
	.set k_redux.has_dyn_sized_stack, 0
	.set k_redux.has_recursion, 0
	.set k_redux.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4492
; TotalNumSgprs: 101
; NumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 101
; NumVGPRsForWavesPerEU: 20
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
	.globl	k_syncwarp                      ; -- Begin function k_syncwarp
	.p2align	8
	.type	k_syncwarp,@function
k_syncwarp:                             ; @k_syncwarp
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_add_nc_u32_e32 v5, 1, v0
	v_lshlrev_b32_e32 v6, 2, v0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v3, v[3:4], off
	v_and_b32_e32 v4, 0x3e0, v0
	v_and_or_b32 v5, v5, 31, v4
	v_lshlrev_b32_e32 v5, 2, v5
	s_waitcnt vmcnt(0)
	ds_write_b32 v6, v3
	; wave barrier
	ds_read_b32 v5, v5
	v_add_nc_u32_e32 v3, -1, v0
	v_and_b32_e32 v0, 31, v0
	; wave barrier
	v_and_or_b32 v7, v3, 31, v4
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v5, 3, v[0:1]
	v_lshlrev_b32_e32 v0, 2, v7
	ds_write_b32 v6, v3
	; wave barrier
	ds_read_b32 v0, v0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v5
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_syncwarp
		.amdhsa_group_segment_fixed_size 4096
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end18:
	.size	k_syncwarp, .Lfunc_end18-k_syncwarp
                                        ; -- End function
	.set k_syncwarp.num_vgpr, 8
	.set k_syncwarp.num_agpr, 0
	.set k_syncwarp.numbered_sgpr, 8
	.set k_syncwarp.num_named_barrier, 0
	.set k_syncwarp.private_seg_size, 0
	.set k_syncwarp.uses_vcc, 1
	.set k_syncwarp.uses_flat_scratch, 0
	.set k_syncwarp.has_dyn_sized_stack, 0
	.set k_syncwarp.has_recursion, 0
	.set k_syncwarp.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 208
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 4096 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 8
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
	.globl	k_shfl64                        ; -- Begin function k_shfl64
	.p2align	8
	.type	k_shfl64,@function
k_shfl64:                               ; @k_shfl64
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[12:15], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v8, -1, 0
	v_add_nc_u32_e32 v6, 16, v8
	v_xor_b32_e32 v16, 3, v8
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s0, v[0:1]
	v_mov_b32_e32 v5, 0
	v_lshlrev_b64 v[0:1], 3, v[4:5]
	v_lshlrev_b64 v[2:3], 2, v[4:5]
	v_add_co_u32 v0, vcc_lo, v0, s12
	v_add_co_ci_u32_e64 v1, null, s13, v1, vcc_lo
	v_sub_co_u32 v2, vcc_lo, v0, v2
	v_sub_co_ci_u32_e64 v3, null, v1, v3, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	global_load_dword v2, v[2:3], off
	global_load_dwordx2 v[0:1], v[0:1], off
	v_cndmask_b32_e32 v9, v8, v6, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v9
	v_bfe_u32 v9, exec_lo, v9, 1
	v_and_b32_e32 v10, 0x7c, v6
	v_cmp_eq_u32_e64 s5, 0, v9
	s_and_b32 s5, vcc_lo, s5
	s_waitcnt vmcnt(1)
	v_bfe_u32 v2, v2, 5, 16
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v11, 0x7f4a7c15, v1
	v_mul_lo_u32 v12, 0x9e3779b9, v0
	v_mad_u64_u32 v[0:1], null, 0x7f4a7c15, v0, 0
	v_cvt_f64_u32_e32 v[2:3], v2
	v_add3_u32 v11, v1, v12, v11
	ds_bpermute_b32 v12, v10, v11
	v_fma_f64 v[2:3], v[2:3], 0.5, 0xc08f4000
	ds_bpermute_b32 v7, v10, v3
	ds_bpermute_b32 v6, v10, v2
	ds_bpermute_b32 v10, v10, v0
	v_add_co_u32 v0, s1, 0, v0
	s_waitcnt lgkmcnt(1)
	v_add_f64 v[1:2], v[2:3], v[6:7]
	v_add_nc_u32_e32 v3, 8, v8
	v_add_co_ci_u32_e64 v6, null, v12, v11, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v10, s1, v0, v10
	v_cmp_gt_i32_e64 s0, 32, v3
	v_add_co_ci_u32_e64 v11, null, 0, v6, s1
	v_add_nc_u32_e32 v0, 4, v8
	v_cndmask_b32_e64 v13, v8, v3, s0
	v_cmp_gt_i32_e64 s1, 32, v0
	v_lshlrev_b32_e32 v3, 2, v13
	v_cndmask_b32_e64 v14, v8, v0, s1
	v_and_b32_e32 v3, 0x7c, v3
	v_lshlrev_b32_e32 v15, 2, v14
	ds_bpermute_b32 v7, v3, v2
	ds_bpermute_b32 v6, v3, v1
	ds_bpermute_b32 v12, v3, v11
	ds_bpermute_b32 v3, v3, v10
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[0:1], v[1:2], v[6:7]
	v_add_co_u32 v2, s2, 0, v10
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v6, null, v12, v11, s2
	v_and_b32_e32 v7, 0x7c, v15
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v10, s2, v2, v3
	v_add_co_ci_u32_e64 v6, null, 0, v6, s2
	v_add_nc_u32_e32 v15, 2, v8
	ds_bpermute_b32 v12, v7, v10
	v_add_co_u32 v10, s3, 0, v10
	ds_bpermute_b32 v11, v7, v6
	v_cmp_gt_i32_e64 s2, 32, v15
	ds_bpermute_b32 v3, v7, v1
	ds_bpermute_b32 v2, v7, v0
	v_cndmask_b32_e64 v7, v8, v15, s2
	v_lshlrev_b32_e32 v15, 2, v7
	v_bfe_u32 v7, exec_lo, v7, 1
	s_waitcnt lgkmcnt(2)
	v_add_co_ci_u32_e64 v6, null, v11, v6, s3
	v_add_co_u32 v10, s3, v10, v12
	v_and_b32_e32 v11, 0x7c, v15
	v_add_co_ci_u32_e64 v6, null, 0, v6, s3
	v_add_nc_u32_e32 v12, 1, v8
	v_cmp_eq_u32_e64 s8, 0, v7
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[0:1], v[0:1], v[2:3]
	ds_bpermute_b32 v2, v11, v6
	ds_bpermute_b32 v15, v11, v10
	v_cmp_gt_i32_e64 s3, 32, v12
	v_add_co_u32 v10, s4, 0, v10
	v_cndmask_b32_e64 v7, 0, 1, s5
	s_and_b32 s2, s2, s8
	v_cndmask_b32_e64 v12, v8, v12, s3
	v_lshlrev_b32_e32 v3, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	v_and_b32_e32 v17, 0x7c, v3
	v_cmp_eq_u32_e64 s9, 0, v12
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v6, null, v2, v6, s4
	ds_bpermute_b32 v3, v11, v1
	ds_bpermute_b32 v2, v11, v0
	s_waitcnt lgkmcnt(2)
	v_add_co_u32 v10, s4, v10, v15
	v_add_co_ci_u32_e64 v6, null, 0, v6, s4
	v_cmp_gt_i32_e64 s4, 32, v16
	v_bfe_u32 v11, exec_lo, v13, 1
	v_bfe_u32 v13, exec_lo, v14, 1
	ds_bpermute_b32 v14, v17, v6
	v_cndmask_b32_e64 v8, v8, v16, s4
	ds_bpermute_b32 v16, v17, v10
	v_cmp_eq_u32_e64 s6, 0, v11
	v_cmp_eq_u32_e64 s7, 0, v13
	v_lshlrev_b32_e32 v15, 2, v8
	v_bfe_u32 v8, exec_lo, v8, 1
	s_and_b32 s0, s0, s6
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_add_co_u32 v0, vcc_lo, 0, v10
	v_cmp_eq_u32_e64 s10, 0, v8
	v_cndmask_b32_e64 v8, 0, 1, s0
	s_and_b32 s0, s1, s7
	v_cndmask_b32_e64 v10, 0, 1, s2
	s_and_b32 s2, s3, s9
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v1, null, v14, v6, vcc_lo
	v_cndmask_b32_e64 v6, 0, 1, s0
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, v0, v16
	v_add_co_ci_u32_e64 v1, null, 0, v1, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v7
	v_cmp_ne_u32_e64 s0, 0, v8
	v_cmp_ne_u32_e64 s1, 0, v6
	ds_bpermute_b32 v6, v15, v0
	ds_bpermute_b32 v7, v15, v1
	v_cndmask_b32_e64 v11, 0, 1, s2
	s_and_b32 s2, s4, s10
	ds_bpermute_b32 v9, v17, v3
	ds_bpermute_b32 v8, v17, v2
	v_cndmask_b32_e64 v12, 0, 1, s2
	v_cmp_ne_u32_e64 s2, 0, v10
	s_or_b32 s0, s0, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v11
	s_or_b32 s1, s0, s1
	v_cmp_ne_u32_e64 s0, 0, v12
	s_or_b32 s1, s1, s2
	s_or_b32 s1, s1, vcc_lo
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB19_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v10, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v10, s[0:1]
.LBB19_2:
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[2:3], v[2:3], v[8:9]
	v_mul_lo_u32 v4, v4, 6
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v4, vcc_lo, v4, s14
	v_add_co_ci_u32_e64 v5, null, s15, v5, vcc_lo
	global_store_dwordx4 v[4:5], v[0:3], off
	global_store_dwordx2 v[4:5], v[6:7], off offset:16
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_shfl64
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 18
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
.Lfunc_end19:
	.size	k_shfl64, .Lfunc_end19-k_shfl64
                                        ; -- End function
	.set k_shfl64.num_vgpr, 18
	.set k_shfl64.num_agpr, 0
	.set k_shfl64.numbered_sgpr, 16
	.set k_shfl64.num_named_barrier, 0
	.set k_shfl64.private_seg_size, 0
	.set k_shfl64.uses_vcc, 1
	.set k_shfl64.uses_flat_scratch, 0
	.set k_shfl64.has_dyn_sized_stack, 0
	.set k_shfl64.has_recursion, 0
	.set k_shfl64.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1128
; TotalNumSgprs: 18
; NumVgprs: 18
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 18
; NumVGPRsForWavesPerEU: 18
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
	.globl	k_bits                          ; -- Begin function k_bits
	.p2align	8
	.type	k_bits,@function
k_bits:                                 ; @k_bits
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 3, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	v_add_co_u32 v8, vcc_lo, v0, s2
	global_load_dword v10, v[2:3], off
	v_add_co_ci_u32_e64 v9, null, s3, v1, vcc_lo
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v2, 48, v10
	v_ffbl_b32_e32 v0, v10
	v_ffbh_u32_e32 v1, v10
	v_bcnt_u32_b32 v3, v10, 0
	v_cmp_ne_u32_e32 vcc_lo, 0, v2
	v_add_nc_u32_e32 v0, 1, v0
	v_bfrev_b32_e32 v2, v10
	v_min_u32_e32 v1, 32, v1
	s_ff1_i32_b32 s1, vcc_lo
	s_brev_b32 s0, vcc_lo
	s_add_i32 s1, s1, 1
	s_flbit_i32_b32 s2, vcc_lo
	s_cmp_lg_u32 vcc_lo, 0
	v_mov_b32_e32 v6, s0
	s_cselect_b32 s0, s1, 0
	s_min_u32 s1, s2, 32
	s_bcnt1_i32_b32 s2, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v10
	v_mov_b32_e32 v4, s0
	v_mov_b32_e32 v5, s1
	v_mov_b32_e32 v7, s2
	v_cndmask_b32_e32 v0, 0, v0, vcc_lo
	global_store_dwordx4 v[8:9], v[4:7], off
	global_store_dwordx4 v[8:9], v[0:3], off offset:16
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_bits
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 11
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end20:
	.size	k_bits, .Lfunc_end20-k_bits
                                        ; -- End function
	.set k_bits.num_vgpr, 11
	.set k_bits.num_agpr, 0
	.set k_bits.numbered_sgpr, 8
	.set k_bits.num_named_barrier, 0
	.set k_bits.private_seg_size, 0
	.set k_bits.uses_vcc, 1
	.set k_bits.uses_flat_scratch, 0
	.set k_bits.has_dyn_sized_stack, 0
	.set k_bits.has_recursion, 0
	.set k_bits.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 220
; TotalNumSgprs: 10
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	.globl	k_div_d                         ; -- Begin function k_div_d
	.p2align	8
	.type	k_div_d,@function
k_div_d:                                ; @k_div_d
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
                                        ; implicit-def: $sgpr25
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	s_mov_b32 s4, 0
                                        ; implicit-def: $sgpr6
	v_lshlrev_b64 v[2:3], 2, v[1:2]
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
                                        ; implicit-def: $sgpr1
	global_load_dword v2, v[2:3], off
	v_and_b32_e32 v3, 1, v0
	v_and_b32_e32 v0, 31, v0
	v_cmp_eq_u32_e32 vcc_lo, 1, v3
	v_cmp_eq_u32_e64 s0, 10, v0
                                        ; implicit-def: $vgpr3
	s_or_b32 s0, s0, vcc_lo
	v_cndmask_b32_e64 v0, 0, 1, s0
	s_xor_b32 s5, s0, -1
                                        ; implicit-def: $sgpr0
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
	v_mbcnt_lo_u32_b32 v0, -1, 0
	v_bfe_u32 v0, vcc_lo, v0, 1
	s_and_saveexec_b32 s7, s5
	s_xor_b32 s5, exec_lo, s7
	s_cbranch_execz .LBB21_2
; %bb.1:                                ; %_L__BB21_1
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 1, v2
	s_andn2_b32 s4, exec_lo, vcc_lo
	v_readlane_b32 s8, v2, 0
	s_bfe_i32 s7, s4, 0x10000
	s_bitcmp1_b32 s4, 0
	v_readlane_b32 s0, v3, 0
	v_readlane_b32 s1, v3, 1
	s_cselect_b32 s10, -1, 0
	v_readlane_b32 s11, v3, 2
	s_and_b32 s9, s10, exec_lo
	v_cmp_eq_u32_e64 s0, s0, v3
	s_cselect_b32 s55, s8, -1
	s_bfe_i32 s9, s4, 0x10001
	v_cmp_eq_u32_e64 s1, s1, v3
	s_and_b32 s57, s4, 2
	s_and_b32 s25, s0, s10
	s_bitcmp1_b32 s4, 1
	v_cmp_eq_u32_e64 s0, s11, v3
	s_cselect_b32 s10, -1, 0
	s_and_b32 s59, s4, 4
	s_and_b32 s1, s1, s10
	s_bfe_i32 s10, s4, 0x10002
	v_readlane_b32 s11, v3, 3
	s_bitcmp1_b32 s4, 2
	v_readlane_b32 vcc_hi, v2, 1
	s_cselect_b32 s12, -1, 0
	s_and_b32 s61, s4, 8
	s_and_b32 s26, s12, s0
	v_cmp_eq_u32_e64 s0, s11, v3
	s_bfe_i32 s11, s4, 0x10003
	v_readlane_b32 s12, v3, 4
	s_bitcmp1_b32 s4, 3
	v_cndmask_b32_e64 v4, 0, 1, s25
	s_cselect_b32 s13, -1, 0
	s_and_b32 s64, s4, 16
	s_and_b32 s28, s13, s0
	v_cmp_eq_u32_e64 s0, s12, v3
	s_bfe_i32 s12, s4, 0x10004
	v_readlane_b32 s13, v3, 5
	s_bitcmp1_b32 s4, 4
	v_cndmask_b32_e64 v5, 0, 2, s1
	s_cselect_b32 s14, -1, 0
	s_and_b32 s67, s4, 32
	s_and_b32 s29, s14, s0
	v_cmp_eq_u32_e64 s0, s13, v3
	s_bfe_i32 s13, s4, 0x10005
	v_readlane_b32 s14, v3, 6
	s_bitcmp1_b32 s4, 5
	v_cndmask_b32_e64 v6, 0, 4, s26
	s_cselect_b32 s15, -1, 0
	s_and_b32 s72, s4, 64
	s_and_b32 s31, s15, s0
	v_cmp_eq_u32_e64 s0, s14, v3
	s_bfe_i32 s14, s4, 0x10006
	v_readlane_b32 s15, v3, 7
	s_bitcmp1_b32 s4, 6
	v_readlane_b32 s26, v2, 19
	s_cselect_b32 s16, -1, 0
	s_and_b32 s73, s4, 0x80
	s_and_b32 s33, s16, s0
	v_cmp_eq_u32_e64 s0, s15, v3
	s_bfe_i32 s15, s4, 0x10007
	v_readlane_b32 s16, v3, 8
	s_bitcmp1_b32 s4, 7
	v_or_b32_e32 v4, v5, v4
	s_cselect_b32 s17, -1, 0
	s_and_b32 s76, s4, 0x100
	s_and_b32 s35, s17, s0
	v_cmp_eq_u32_e64 s0, s16, v3
	s_bfe_i32 s16, s4, 0x10008
	v_readlane_b32 s17, v3, 9
	s_bitcmp1_b32 s4, 8
	v_cndmask_b32_e64 v5, 0, 8, s28
	s_cselect_b32 s18, -1, 0
	s_and_b32 s78, s4, 0x200
	s_and_b32 s36, s18, s0
	v_cmp_eq_u32_e64 s0, s17, v3
	s_bfe_i32 s17, s4, 0x10009
	v_readlane_b32 s18, v3, 10
	s_bitcmp1_b32 s4, 9
	v_readlane_b32 s28, v2, 20
	s_cselect_b32 s19, -1, 0
	s_and_b32 s80, s4, 0x400
	s_and_b32 s38, s19, s0
	v_cmp_eq_u32_e64 s0, s18, v3
	s_bfe_i32 s18, s4, 0x1000a
	v_readlane_b32 s19, v3, 11
	s_bitcmp1_b32 s4, 10
	v_or3_b32 v4, v4, v6, v5
	s_cselect_b32 s20, -1, 0
	s_and_b32 s81, s4, 0x800
	s_and_b32 s39, s20, s0
	v_cmp_eq_u32_e64 s0, s19, v3
	s_bfe_i32 s19, s4, 0x1000b
	v_readlane_b32 s20, v3, 12
	s_bitcmp1_b32 s4, 11
	v_cndmask_b32_e64 v5, 0, 16, s29
	s_cselect_b32 s21, -1, 0
	s_and_b32 s82, s4, 0x1000
	s_and_b32 s41, s21, s0
	v_cmp_eq_u32_e64 s0, s20, v3
	s_bfe_i32 s20, s4, 0x1000c
	v_readlane_b32 s21, v3, 13
	s_bitcmp1_b32 s4, 12
	v_readlane_b32 s29, v2, 21
	s_cselect_b32 s22, -1, 0
	s_and_b32 s83, s4, 0x2000
	s_and_b32 s42, s22, s0
	v_cmp_eq_u32_e64 s0, s21, v3
	s_bfe_i32 s21, s4, 0x1000d
	v_readlane_b32 s22, v3, 14
	s_bitcmp1_b32 s4, 13
	v_cndmask_b32_e64 v6, 0, 32, s31
	s_cselect_b32 s23, -1, 0
	s_and_b32 s84, s4, 0x4000
	s_and_b32 s44, s23, s0
	v_cmp_eq_u32_e64 s0, s22, v3
	s_bfe_i32 s22, s4, 0x1000e
	v_readlane_b32 s23, v3, 15
	s_bitcmp1_b32 s4, 14
	v_readlane_b32 s31, v2, 22
	s_cselect_b32 s24, -1, 0
	s_and_b32 s85, s4, 0x8000
	s_and_b32 s46, s24, s0
	v_cmp_eq_u32_e64 s0, s23, v3
	s_bfe_i32 s23, s4, 0x1000f
	v_readlane_b32 s24, v3, 16
	s_bitcmp1_b32 s4, 15
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s27, -1, 0
	s_and_b32 s86, s4, 0x10000
	s_and_b32 s49, s27, s0
	v_cmp_eq_u32_e64 s0, s24, v3
	s_bfe_i32 s24, s4, 0x10010
	v_readlane_b32 s27, v3, 17
	s_bitcmp1_b32 s4, 16
	v_cndmask_b32_e64 v5, 0, 64, s33
	s_cselect_b32 s30, -1, 0
	s_and_b32 s87, s4, 0x20000
	s_and_b32 s45, s30, s0
	v_cmp_eq_u32_e64 s0, s27, v3
	s_bfe_i32 s27, s4, 0x10011
	v_readlane_b32 s30, v3, 18
	s_bitcmp1_b32 s4, 17
	v_readlane_b32 s33, v2, 23
	s_cselect_b32 s34, -1, 0
	s_and_b32 s88, s4, 0x40000
	s_and_b32 s48, s34, s0
	v_cmp_eq_u32_e64 s0, s30, v3
	s_bfe_i32 s30, s4, 0x10012
	v_readlane_b32 s34, v3, 19
	s_bitcmp1_b32 s4, 18
	v_cndmask_b32_e64 v6, 0, 0x80, s35
	s_cselect_b32 s37, -1, 0
	s_and_b32 s89, s4, 0x80000
	s_and_b32 s50, s37, s0
	v_cmp_eq_u32_e64 s0, s34, v3
	s_bfe_i32 s34, s4, 0x10013
	v_readlane_b32 s37, v3, 20
	s_bitcmp1_b32 s4, 19
	v_readlane_b32 s35, v2, 24
	s_cselect_b32 s40, -1, 0
	s_and_b32 s90, s4, 0x100000
	s_and_b32 s52, s40, s0
	v_cmp_eq_u32_e64 s0, s37, v3
	s_bfe_i32 s37, s4, 0x10014
	v_readlane_b32 s40, v3, 21
	s_bitcmp1_b32 s4, 20
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s43, -1, 0
	s_and_b32 s91, s4, 0x200000
	s_and_b32 s54, s43, s0
	v_cmp_eq_u32_e64 s0, s40, v3
	s_bfe_i32 s40, s4, 0x10015
	v_readlane_b32 s43, v3, 22
	s_bitcmp1_b32 s4, 21
	v_cndmask_b32_e64 v5, 0, 0x100, s36
	s_cselect_b32 s47, -1, 0
	s_and_b32 s92, s4, 0x400000
	s_and_b32 s58, s47, s0
	v_cmp_eq_u32_e64 s0, s43, v3
	s_bfe_i32 s43, s4, 0x10016
	v_readlane_b32 s47, v3, 23
	s_bitcmp1_b32 s4, 22
	v_readlane_b32 s36, v2, 25
	s_cselect_b32 s51, -1, 0
	s_and_b32 s93, s4, 0x800000
	s_and_b32 s60, s51, s0
	v_cmp_eq_u32_e64 s0, s47, v3
	s_bfe_i32 s47, s4, 0x10017
	v_readlane_b32 s51, v3, 24
	s_bitcmp1_b32 s4, 23
	v_cndmask_b32_e64 v6, 0, 0x200, s38
	s_cselect_b32 s53, -1, 0
	s_and_b32 s94, s4, 0x1000000
	s_and_b32 s63, s53, s0
	v_cmp_eq_u32_e64 s0, s51, v3
	s_bfe_i32 s51, s4, 0x10018
	v_readlane_b32 s53, v3, 25
	s_bitcmp1_b32 s4, 24
	v_readlane_b32 s38, v2, 26
	s_cselect_b32 s56, -1, 0
	s_and_b32 s95, s4, 0x2000000
	s_and_b32 s65, s56, s0
	v_cmp_eq_u32_e64 s0, s53, v3
	s_bfe_i32 s53, s4, 0x10019
	v_readlane_b32 s56, v3, 26
	s_bitcmp1_b32 s4, 25
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s62, -1, 0
	s_and_b32 s96, s4, 0x4000000
	s_and_b32 s68, s62, s0
	v_cmp_eq_u32_e64 s0, s56, v3
	s_bfe_i32 s56, s4, 0x1001a
	v_readlane_b32 s62, v3, 27
	s_bitcmp1_b32 s4, 26
	v_cndmask_b32_e64 v5, 0, 0x400, s39
	s_cselect_b32 s66, -1, 0
	s_and_b32 s97, s4, 0x8000000
	s_and_b32 s70, s66, s0
	v_cmp_eq_u32_e64 s0, s62, v3
	s_bfe_i32 s62, s4, 0x1001b
	v_readlane_b32 s66, v3, 28
	s_bitcmp1_b32 s4, 27
	v_readlane_b32 s39, v2, 27
	s_cselect_b32 s69, -1, 0
	s_and_b32 s98, s4, 0x10000000
	s_and_b32 s74, s69, s0
	v_cmp_eq_u32_e64 s0, s66, v3
	s_bfe_i32 s66, s4, 0x1001c
	v_readlane_b32 s69, v3, 29
	s_bitcmp1_b32 s4, 28
	v_cndmask_b32_e64 v6, 0, 0x800, s41
	s_cselect_b32 s71, -1, 0
	s_and_b32 s99, s4, 0x20000000
	s_and_b32 s75, s71, s0
	v_cmp_eq_u32_e64 s0, s69, v3
	s_bfe_i32 s69, s4, 0x1001d
	v_readlane_b32 s71, v3, 30
	s_bitcmp1_b32 s4, 29
	v_readlane_b32 s41, v2, 28
	s_cselect_b32 s77, -1, 0
	s_and_b32 s104, s4, 2.0
	s_and_b32 s79, s77, s0
	v_cmp_eq_u32_e64 s0, s71, v3
	s_bfe_i32 s71, s4, 0x1001e
	s_bitcmp1_b32 s4, 30
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s77, -1, 0
	v_cndmask_b32_e64 v5, 0, 0x1000, s42
	s_and_b32 s77, s77, s0
	s_min_u32 s0, s55, vcc_hi
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s42, v2, 29
	s_cselect_b32 s0, s55, s0
	v_readlane_b32 s55, v2, 2
	v_cndmask_b32_e64 v6, 0, 0x2000, s44
	v_readlane_b32 s44, v2, 30
	s_mov_b32 s6, exec_lo
	s_min_u32 s57, s0, s55
	s_cmp_eq_u32 s59, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s57
	v_readlane_b32 s57, v2, 3
	v_cndmask_b32_e64 v5, 0, 0x4000, s46
	v_readlane_b32 s46, v2, 31
	v_cndmask_b32_e64 v6, 0, 0x8000, s49
	s_min_u32 s59, s0, s57
	s_cmp_eq_u32 s61, 0
	s_cselect_b32 s0, s0, s59
	v_readlane_b32 s59, v2, 4
	s_min_u32 s61, s0, s59
	s_cmp_eq_u32 s64, 0
	s_cselect_b32 s0, s0, s61
	v_readlane_b32 s61, v2, 5
	s_min_u32 s64, s0, s61
	s_cmp_eq_u32 s67, 0
	s_cselect_b32 s0, s0, s64
	v_readlane_b32 s64, v2, 6
	s_min_u32 s67, s0, s64
	s_cmp_eq_u32 s72, 0
	s_cselect_b32 s0, s0, s67
	v_readlane_b32 s67, v2, 7
	s_min_u32 s72, s0, s67
	s_cmp_eq_u32 s73, 0
	s_cselect_b32 s0, s0, s72
	v_readlane_b32 s72, v2, 8
	s_min_u32 s73, s0, s72
	s_cmp_eq_u32 s76, 0
	s_cselect_b32 s0, s0, s73
	v_readlane_b32 s73, v2, 9
	s_min_u32 s76, s0, s73
	s_cmp_eq_u32 s78, 0
	s_cselect_b32 s0, s0, s76
	v_readlane_b32 s76, v2, 10
	s_min_u32 s78, s0, s76
	s_cmp_eq_u32 s80, 0
	s_cselect_b32 s0, s0, s78
	v_readlane_b32 s78, v2, 11
	s_min_u32 s80, s0, s78
	s_cmp_eq_u32 s81, 0
	s_cselect_b32 s0, s0, s80
	v_readlane_b32 s80, v2, 12
	s_min_u32 s81, s0, s80
	s_cmp_eq_u32 s82, 0
	s_cselect_b32 s0, s0, s81
	v_readlane_b32 s81, v2, 13
	s_min_u32 s82, s0, s81
	s_cmp_eq_u32 s83, 0
	s_cselect_b32 s0, s0, s82
	v_readlane_b32 s82, v2, 14
	s_min_u32 s83, s0, s82
	s_cmp_eq_u32 s84, 0
	s_cselect_b32 s0, s0, s83
	v_readlane_b32 s83, v2, 15
	s_min_u32 s84, s0, s83
	s_cmp_eq_u32 s85, 0
	s_cselect_b32 s0, s0, s84
	v_readlane_b32 s84, v2, 16
	s_min_u32 s85, s0, s84
	s_cmp_eq_u32 s86, 0
	v_readlane_b32 s86, v2, 18
	s_cselect_b32 s0, s0, s85
	v_readlane_b32 s85, v2, 17
	v_bfe_u32 v2, v2, 1, 1
	s_min_u32 s25, s0, s85
	s_cmp_eq_u32 s87, 0
	s_cselect_b32 s0, s0, s25
	s_min_u32 s1, s0, s86
	s_cmp_eq_u32 s88, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s26
	s_cmp_eq_u32 s89, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s28
	s_cmp_eq_u32 s90, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s29
	s_cmp_eq_u32 s91, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s31
	s_cmp_eq_u32 s92, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s33
	s_cmp_eq_u32 s93, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s35
	s_cmp_eq_u32 s94, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s36
	s_cmp_eq_u32 s95, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s38
	s_cmp_eq_u32 s96, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s39
	s_cmp_eq_u32 s97, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s41
	s_cmp_eq_u32 s98, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s42
	s_cmp_eq_u32 s99, 0
	s_cselect_b32 s0, s0, s1
	s_min_u32 s1, s0, s44
	s_cmp_eq_u32 s104, 0
	s_cselect_b32 s25, s0, s1
	v_readlane_b32 s0, v3, 31
	s_min_u32 s49, s25, s46
	s_cmp_lt_i32 s4, 0
	v_cmp_ne_u32_e64 s1, 0, v0
	s_cselect_b32 s87, -1, 0
	v_cmp_eq_u32_e64 s0, s0, v3
	s_and_b32 s88, s87, exec_lo
	s_cselect_b32 s25, s49, s25
	v_cndmask_b32_e64 v3, 0, 0x10000, s45
	v_or3_b32 v0, v4, v5, v6
	s_and_b32 s0, s87, s0
	s_cmp_lg_u32 s1, 0
	v_cndmask_b32_e64 v4, 0, 0x20000, s48
	s_cselect_b32 s45, -1, 0
	s_and_b32 s1, s7, s8
	s_and_b32 s7, s9, vcc_hi
	s_ashr_i32 s4, s4, 31
	s_xor_b32 s1, s7, s1
	s_and_b32 s7, s10, s55
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s11, s57
	v_cndmask_b32_e64 v3, 0, 0x40000, s50
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s12, s59
	v_cndmask_b32_e64 v4, 0, 0x80000, s52
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s13, s61
	s_and_b32 s4, s4, s46
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s14, s64
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s15, s67
	v_cndmask_b32_e64 v3, 0, 0x100000, s54
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s16, s72
	v_cndmask_b32_e64 v4, 0, 0x200000, s58
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s17, s73
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s18, s76
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s19, s78
	v_cndmask_b32_e64 v3, 0, 0x400000, s60
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s20, s80
	v_cndmask_b32_e64 v4, 0, 0x800000, s63
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s21, s81
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s22, s82
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s23, s83
	v_cndmask_b32_e64 v3, 0, 0x1000000, s65
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s24, s84
	v_cndmask_b32_e64 v4, 0, 0x2000000, s68
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s27, s85
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s30, s86
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s34, s26
	v_cndmask_b32_e64 v3, 0, 0x4000000, s70
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s37, s28
	v_cndmask_b32_e64 v4, 0, 0x8000000, s74
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s40, s29
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s43, s31
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s47, s33
	v_cndmask_b32_e64 v3, 0, 0x10000000, s75
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s51, s35
	v_cndmask_b32_e64 v4, 0, 0x20000000, s79
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s53, s36
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s56, s38
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s62, s39
	v_cndmask_b32_e64 v3, 0, 2.0, s77
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s66, s41
	v_cndmask_b32_e64 v4, 0, 0x80000000, s0
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s69, s42
	v_cmp_ne_u32_e64 s0, 0, v2
	s_xor_b32 s1, s1, s7
	s_and_b32 s7, s71, s44
	v_or3_b32 v3, v0, v3, v4
	s_xor_b32 s1, s1, s7
	s_andn2_b32 s0, s0, vcc_lo
	s_xor_b32 s1, s1, s4
	s_and_b32 s4, s45, exec_lo
                                        ; implicit-def: $vgpr2
                                        ; implicit-def: $vgpr0
.LBB21_2:                               ; %Flow
	s_or_saveexec_b32 s5, s5
	v_mov_b32_e32 v4, s25
	v_mov_b32_e32 v5, s6
	v_mov_b32_e32 v6, s0
	v_mov_b32_e32 v7, s1
	s_xor_b32 exec_lo, exec_lo, s5
	s_cbranch_execz .LBB21_4
; %bb.3:                                ; %_L__BB21_2
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, 0xaaaaaaab, v2
	s_and_b32 s6, exec_lo, vcc_lo
	v_readlane_b32 s99, v2, 1
	s_bfe_i32 s7, s6, 0x10000
	s_bitcmp1_b32 s6, 0
	s_cselect_b32 s9, -1, 0
	s_bfe_i32 s8, s6, 0x10001
	v_lshrrev_b32_e32 v3, 1, v3
	s_and_b32 s39, s6, 2
	v_mad_u64_u32 v[3:4], null, v3, -3, v[2:3]
	v_readlane_b32 s0, v3, 0
	v_readlane_b32 s1, v3, 1
	v_readlane_b32 s10, v3, 2
	v_readlane_b32 s11, v3, 3
	v_readlane_b32 s12, v3, 4
	v_cmp_eq_u32_e64 s0, s0, v3
	v_cmp_eq_u32_e64 s1, s1, v3
	v_readlane_b32 s13, v3, 5
	v_readlane_b32 s14, v3, 6
	v_readlane_b32 s15, v3, 7
	s_and_b32 s56, s0, s9
	s_bitcmp1_b32 s6, 1
	v_cmp_eq_u32_e64 s0, s10, v3
	s_cselect_b32 s10, -1, 0
	s_bfe_i32 s9, s6, 0x10002
	s_and_b32 s58, s6, 4
	s_and_b32 s57, s1, s10
	s_bitcmp1_b32 s6, 2
	v_cmp_eq_u32_e64 s1, s11, v3
	s_cselect_b32 s11, -1, 0
	s_bfe_i32 s10, s6, 0x10003
	s_and_b32 s55, s6, 8
	s_and_b32 s52, s11, s0
	s_bitcmp1_b32 s6, 3
	v_cmp_eq_u32_e64 s0, s12, v3
	s_cselect_b32 s12, -1, 0
	s_bfe_i32 s11, s6, 0x10004
	s_and_b32 s54, s6, 16
	s_and_b32 s53, s12, s1
	s_bitcmp1_b32 s6, 4
	v_cmp_eq_u32_e64 s1, s13, v3
	s_cselect_b32 s13, -1, 0
	s_bfe_i32 s12, s6, 0x10005
	s_and_b32 s51, s6, 32
	s_and_b32 s45, s13, s0
	s_bitcmp1_b32 s6, 5
	v_cmp_eq_u32_e64 s0, s14, v3
	s_cselect_b32 s14, -1, 0
	s_bfe_i32 s13, s6, 0x10006
	s_and_b32 s47, s6, 64
	s_and_b32 s46, s14, s1
	s_bitcmp1_b32 s6, 6
	v_readlane_b32 s16, v3, 8
	v_cmp_eq_u32_e64 s1, s15, v3
	s_cselect_b32 s15, -1, 0
	s_bfe_i32 s14, s6, 0x10007
	s_and_b32 s44, s6, 0x80
	s_and_b32 s40, s15, s0
	s_bitcmp1_b32 s6, 7
	v_readlane_b32 s17, v3, 9
	v_cmp_eq_u32_e64 s0, s16, v3
	s_cselect_b32 s16, -1, 0
	s_bfe_i32 s15, s6, 0x10008
	s_and_b32 s42, s6, 0x100
	s_and_b32 s41, s16, s1
	s_bitcmp1_b32 s6, 8
	v_cmp_eq_u32_e64 s1, s17, v3
	s_cselect_b32 s17, -1, 0
	s_bfe_i32 s16, s6, 0x10009
	s_and_b32 s48, s6, 0x200
	s_and_b32 s43, s17, s0
	v_readlane_b32 s0, v3, 10
	s_bitcmp1_b32 s6, 9
	v_readlane_b32 s19, v3, 11
	s_cselect_b32 s18, -1, 0
	s_bfe_i32 s17, s6, 0x1000a
	s_and_b32 s49, s6, 0x400
	s_and_b32 s1, s18, s1
	v_cmp_eq_u32_e64 s0, s0, v3
	s_bitcmp1_b32 s6, 10
	v_readlane_b32 s20, v3, 12
	s_cselect_b32 s18, -1, 0
	s_and_b32 s59, s6, 0x800
	s_and_b32 s50, s18, s0
	s_bfe_i32 s18, s6, 0x1000b
	v_cmp_eq_u32_e64 s0, s19, v3
	s_bitcmp1_b32 s6, 11
	v_readlane_b32 s21, v3, 13
	s_cselect_b32 s19, -1, 0
	s_and_b32 s62, s6, 0x1000
	s_and_b32 s60, s19, s0
	s_bfe_i32 s19, s6, 0x1000c
	v_cmp_eq_u32_e64 s0, s20, v3
	s_bitcmp1_b32 s6, 12
	v_readlane_b32 s22, v3, 14
	s_cselect_b32 s20, -1, 0
	s_and_b32 s63, s6, 0x2000
	s_and_b32 s61, s20, s0
	s_bfe_i32 s20, s6, 0x1000d
	v_cmp_eq_u32_e64 s0, s21, v3
	s_bitcmp1_b32 s6, 13
	v_readlane_b32 s23, v3, 15
	s_cselect_b32 s21, -1, 0
	s_and_b32 s66, s6, 0x4000
	s_and_b32 s64, s21, s0
	s_bfe_i32 s21, s6, 0x1000e
	v_cmp_eq_u32_e64 s0, s22, v3
	s_bitcmp1_b32 s6, 14
	v_readlane_b32 s24, v3, 16
	s_cselect_b32 s22, -1, 0
	s_and_b32 s67, s6, 0x8000
	s_and_b32 s65, s22, s0
	s_bfe_i32 s22, s6, 0x1000f
	v_cmp_eq_u32_e64 s0, s23, v3
	s_bitcmp1_b32 s6, 15
	v_readlane_b32 s25, v3, 17
	s_cselect_b32 s23, -1, 0
	s_and_b32 s70, s6, 0x10000
	s_and_b32 s68, s23, s0
	s_bfe_i32 s23, s6, 0x10010
	v_cmp_eq_u32_e64 s0, s24, v3
	s_bitcmp1_b32 s6, 16
	v_readlane_b32 s26, v3, 18
	s_cselect_b32 s24, -1, 0
	s_and_b32 s71, s6, 0x20000
	s_and_b32 s69, s24, s0
	s_bfe_i32 s24, s6, 0x10011
	v_cmp_eq_u32_e64 s0, s25, v3
	s_bitcmp1_b32 s6, 17
	v_readlane_b32 s27, v3, 19
	s_cselect_b32 s25, -1, 0
	s_and_b32 s74, s6, 0x40000
	s_and_b32 s72, s25, s0
	s_bfe_i32 s25, s6, 0x10012
	v_cmp_eq_u32_e64 s0, s26, v3
	s_bitcmp1_b32 s6, 18
	v_readlane_b32 s28, v3, 20
	s_cselect_b32 s26, -1, 0
	s_and_b32 s75, s6, 0x80000
	s_and_b32 s73, s26, s0
	s_bfe_i32 s26, s6, 0x10013
	v_cmp_eq_u32_e64 s0, s27, v3
	s_bitcmp1_b32 s6, 19
	v_readlane_b32 s29, v3, 21
	s_cselect_b32 s27, -1, 0
	s_and_b32 s78, s6, 0x100000
	s_and_b32 s76, s27, s0
	s_bfe_i32 s27, s6, 0x10014
	v_cmp_eq_u32_e64 s0, s28, v3
	s_bitcmp1_b32 s6, 20
	v_readlane_b32 s30, v3, 22
	s_cselect_b32 s28, -1, 0
	s_and_b32 s79, s6, 0x200000
	s_and_b32 s77, s28, s0
	s_bfe_i32 s28, s6, 0x10015
	v_cmp_eq_u32_e64 s0, s29, v3
	s_bitcmp1_b32 s6, 21
	v_readlane_b32 s31, v3, 23
	s_cselect_b32 s29, -1, 0
	s_and_b32 s82, s6, 0x400000
	s_and_b32 s80, s29, s0
	s_bfe_i32 s29, s6, 0x10016
	v_cmp_eq_u32_e64 s0, s30, v3
	s_bitcmp1_b32 s6, 22
	v_readlane_b32 s33, v3, 24
	s_cselect_b32 s30, -1, 0
	s_and_b32 s83, s6, 0x800000
	s_and_b32 s81, s30, s0
	s_bfe_i32 s30, s6, 0x10017
	v_cmp_eq_u32_e64 s0, s31, v3
	s_bitcmp1_b32 s6, 23
	v_readlane_b32 s34, v3, 25
	s_cselect_b32 s31, -1, 0
	s_and_b32 s86, s6, 0x1000000
	s_and_b32 s84, s31, s0
	s_bfe_i32 s31, s6, 0x10018
	v_cmp_eq_u32_e64 s0, s33, v3
	s_bitcmp1_b32 s6, 24
	v_readlane_b32 s35, v3, 26
	s_cselect_b32 s33, -1, 0
	s_and_b32 s88, s6, 0x2000000
	s_and_b32 s85, s33, s0
	s_bfe_i32 s33, s6, 0x10019
	v_cmp_eq_u32_e64 s0, s34, v3
	s_bitcmp1_b32 s6, 25
	v_readlane_b32 s36, v3, 27
	s_cselect_b32 s34, -1, 0
	s_and_b32 s91, s6, 0x4000000
	s_and_b32 s89, s34, s0
	s_bfe_i32 s34, s6, 0x1001a
	v_cmp_eq_u32_e64 s0, s35, v3
	s_bitcmp1_b32 s6, 26
	v_readlane_b32 s37, v3, 28
	s_cselect_b32 s35, -1, 0
	s_and_b32 s92, s6, 0x8000000
	s_and_b32 s90, s35, s0
	s_bfe_i32 s35, s6, 0x1001b
	v_cmp_eq_u32_e64 s0, s36, v3
	s_bitcmp1_b32 s6, 27
	v_readlane_b32 s87, v3, 29
	s_cselect_b32 s36, -1, 0
	s_and_b32 s95, s6, 0x10000000
	s_and_b32 s93, s36, s0
	s_bfe_i32 s36, s6, 0x1001c
	v_cmp_eq_u32_e64 s0, s37, v3
	s_bitcmp1_b32 s6, 28
	v_cndmask_b32_e64 v4, 0, 1, s56
	s_cselect_b32 s37, -1, 0
	s_bfe_i32 s38, s6, 0x1001d
	s_and_b32 s94, s37, s0
	s_and_b32 s96, s6, 0x20000000
	v_cmp_eq_u32_e64 s0, s87, v3
	v_readlane_b32 s87, v3, 30
	s_bitcmp1_b32 s6, 29
	v_readlane_b32 s56, v2, 3
	s_cselect_b32 s37, -1, 0
	s_and_b32 s98, s6, 2.0
	s_and_b32 s97, s37, s0
	s_bfe_i32 s37, s6, 0x1001e
	v_cmp_eq_u32_e64 s0, s87, v3
	s_bitcmp1_b32 s6, 30
	v_cndmask_b32_e64 v5, 0, 2, s57
	s_cselect_b32 s87, -1, 0
	v_cndmask_b32_e64 v6, 0, 8, s53
	s_and_b32 s87, s87, s0
	v_readlane_b32 s0, v2, 0
	v_or_b32_e32 v4, v5, v4
	v_cndmask_b32_e64 v5, 0, 4, s52
	v_readlane_b32 s52, v2, 5
	s_and_b32 s0, s7, s0
	s_max_u32 s99, s0, s99
	s_cmp_eq_u32 s39, 0
	v_readlane_b32 s39, v2, 2
	s_cselect_b32 s0, s0, s99
	v_or3_b32 v4, v4, v5, v6
	v_cndmask_b32_e64 v5, 0, 16, s45
	v_readlane_b32 s45, v2, 7
	s_max_u32 s39, s0, s39
	s_cmp_eq_u32 s58, 0
	v_cndmask_b32_e64 v6, 0, 32, s46
	s_cselect_b32 s0, s0, s39
	s_max_u32 s39, s0, s56
	v_readlane_b32 s56, v2, 4
	s_cmp_eq_u32 s55, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s39
	v_cndmask_b32_e64 v5, 0, 64, s40
	s_max_u32 s39, s0, s56
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s40, v2, 9
	s_cselect_b32 s0, s0, s39
	v_cndmask_b32_e64 v6, 0, 0x80, s41
	s_max_u32 s39, s0, s52
	v_readlane_b32 s52, v2, 6
	s_cmp_eq_u32 s51, 0
	s_cselect_b32 s0, s0, s39
	v_or3_b32 v4, v4, v5, v6
	s_max_u32 s39, s0, s52
	s_cmp_eq_u32 s47, 0
	v_cndmask_b32_e64 v6, 0, 0x200, s1
	s_cselect_b32 s0, s0, s39
	v_cndmask_b32_e64 v5, 0, 0x100, s43
	s_max_u32 s39, s0, s45
	v_readlane_b32 s45, v2, 8
	s_cmp_eq_u32 s44, 0
	s_cselect_b32 s0, s0, s39
	v_or3_b32 v4, v4, v5, v6
	s_max_u32 s39, s0, s45
	s_cmp_eq_u32 s42, 0
	v_cndmask_b32_e64 v5, 0, 0x400, s50
	s_cselect_b32 s0, s0, s39
	v_cndmask_b32_e64 v6, 0, 0x800, s60
	s_max_u32 s39, s0, s40
	v_readlane_b32 s40, v2, 10
	s_cmp_eq_u32 s48, 0
	s_cselect_b32 s0, s0, s39
	v_or3_b32 v4, v4, v5, v6
	s_max_u32 s39, s0, s40
	v_readlane_b32 s40, v2, 11
	s_cmp_eq_u32 s49, 0
	v_cndmask_b32_e64 v5, 0, 0x1000, s61
	s_cselect_b32 s0, s0, s39
	v_readlane_b32 s39, v2, 12
	s_max_u32 s1, s0, s40
	s_cmp_eq_u32 s59, 0
	v_cndmask_b32_e64 v6, 0, 0x2000, s64
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 13
	s_cmp_eq_u32 s62, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x4000, s65
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 14
	s_cmp_eq_u32 s63, 0
	v_cndmask_b32_e64 v6, 0, 0x8000, s68
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 15
	s_cmp_eq_u32 s66, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x10000, s69
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 16
	s_cmp_eq_u32 s67, 0
	v_cndmask_b32_e64 v6, 0, 0x20000, s72
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 17
	s_cmp_eq_u32 s70, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x40000, s73
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 18
	s_cmp_eq_u32 s71, 0
	v_cndmask_b32_e64 v6, 0, 0x80000, s76
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 19
	s_cmp_eq_u32 s74, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x100000, s77
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 20
	s_cmp_eq_u32 s75, 0
	v_cndmask_b32_e64 v6, 0, 0x200000, s80
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 21
	s_cmp_eq_u32 s78, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x400000, s81
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 22
	s_cmp_eq_u32 s79, 0
	v_cndmask_b32_e64 v6, 0, 0x800000, s84
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 23
	s_cmp_eq_u32 s82, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x1000000, s85
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 24
	s_cmp_eq_u32 s83, 0
	v_cndmask_b32_e64 v6, 0, 0x2000000, s89
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 25
	s_cmp_eq_u32 s86, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x4000000, s90
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 26
	s_cmp_eq_u32 s88, 0
	v_cndmask_b32_e64 v6, 0, 0x8000000, s93
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 27
	s_cmp_eq_u32 s91, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_cndmask_b32_e64 v5, 0, 0x10000000, s94
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 28
	s_cmp_eq_u32 s92, 0
	v_cndmask_b32_e64 v6, 0, 0x20000000, s97
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 29
	s_cmp_eq_u32 s95, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s0, s0, s1
	v_bfe_u32 v5, v2, 3, 1
	s_max_u32 s1, s0, s39
	v_readlane_b32 s39, v2, 30
	s_cmp_eq_u32 s96, 0
	s_cselect_b32 s0, s0, s1
	s_max_u32 s1, s0, s39
	s_cmp_eq_u32 s98, 0
	v_readlane_b32 s39, v2, 31
	s_cselect_b32 s40, s0, s1
	v_readlane_b32 s0, v3, 31
	v_cmp_eq_u32_e64 s1, 0, v0
	v_lshrrev_b32_e32 v0, 4, v2
	s_max_u32 s39, s40, s39
	s_cmp_lt_i32 s6, 0
	v_cmp_eq_u32_e64 s0, s0, v3
	s_cselect_b32 s41, -1, 0
	v_cndmask_b32_e64 v3, 0, 2.0, s87
	s_and_b32 s42, s41, exec_lo
	s_cselect_b32 s39, s39, s40
	s_and_b32 s40, s41, s0
	v_readlane_b32 s0, v0, 0
	s_cmp_lg_u32 s1, 0
	v_readlane_b32 s1, v0, 1
	v_readlane_b32 s42, v0, 2
	s_cselect_b32 s41, -1, 0
	s_and_b32 s0, s7, s0
	v_readlane_b32 s7, v0, 3
	s_and_b32 s1, s8, s1
	v_readlane_b32 s8, v0, 4
	s_add_i32 s0, s1, s0
	s_and_b32 s1, s9, s42
	s_ashr_i32 s6, s6, 31
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s10, s7
	v_readlane_b32 s7, v0, 5
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s11, s8
	v_readlane_b32 s8, v0, 6
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s12, s7
	v_readlane_b32 s7, v0, 7
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s13, s8
	v_readlane_b32 s8, v0, 8
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s14, s7
	v_readlane_b32 s7, v0, 9
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s15, s8
	v_readlane_b32 s8, v0, 10
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s16, s7
	v_readlane_b32 s7, v0, 11
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s17, s8
	v_readlane_b32 s8, v0, 12
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s18, s7
	v_readlane_b32 s7, v0, 13
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s19, s8
	v_readlane_b32 s8, v0, 14
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s20, s7
	v_readlane_b32 s7, v0, 15
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s21, s8
	v_readlane_b32 s8, v0, 16
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s22, s7
	v_readlane_b32 s7, v0, 17
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s23, s8
	v_readlane_b32 s8, v0, 18
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s24, s7
	v_readlane_b32 s7, v0, 19
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s25, s8
	v_readlane_b32 s8, v0, 20
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s26, s7
	v_readlane_b32 s7, v0, 21
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s27, s8
	v_readlane_b32 s8, v0, 22
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s28, s7
	v_readlane_b32 s7, v0, 23
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s29, s8
	v_readlane_b32 s8, v0, 24
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s30, s7
	v_readlane_b32 s7, v0, 25
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s31, s8
	v_readlane_b32 s8, v0, 26
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s33, s7
	v_readlane_b32 s7, v0, 27
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s34, s8
	v_readlane_b32 s8, v0, 28
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s35, s7
	v_readlane_b32 s7, v0, 29
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s36, s8
	v_readlane_b32 s8, v0, 30
	s_add_i32 s0, s0, s1
	s_and_b32 s1, s38, s7
	v_readlane_b32 s7, v0, 31
	v_bfe_u32 v0, v2, 2, 1
	s_add_i32 s1, s0, s1
	v_cmp_ne_u32_e64 s0, 0, v5
	s_and_b32 s8, s37, s8
	s_and_b32 s6, s6, s7
	s_add_i32 s8, s1, s8
	v_cmp_ne_u32_e64 s1, 0, v0
	s_xor_b32 s7, s0, exec_lo
	s_add_i32 s6, s8, s6
	s_and_b32 s7, s7, vcc_lo
	v_cndmask_b32_e64 v0, 0, 0x80000000, s40
	s_and_b32 s1, s1, vcc_lo
	s_cmp_eq_u32 s7, 0
	v_mov_b32_e32 v6, s1
	s_cselect_b32 s7, -1, 0
	s_and_b32 s0, s0, vcc_lo
	v_cndmask_b32_e64 v2, 0, 1, s7
	s_cmp_eq_u32 s0, 0
	v_or3_b32 v3, v4, v3, v0
	s_cselect_b32 s0, 0, 2
	v_mov_b32_e32 v4, s39
	v_or_b32_e32 v5, s0, v2
	v_mov_b32_e32 v7, s6
	s_andn2_b32 s0, s4, exec_lo
	s_and_b32 s1, s41, exec_lo
	s_or_b32 s4, s0, s1
.LBB21_4:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s5
	s_and_saveexec_b32 s0, s4
	s_cbranch_execz .LBB21_6
; %bb.5:                                ; %_L__BB21_3.sink.split
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v0, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v2, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v2, s[4:5]
.LBB21_6:                               ; %_L__BB21_3
	s_or_b32 exec_lo, exec_lo, s0
	v_lshl_add_u32 v0, v1, 2, v1
	v_mov_b32_e32 v1, 0
	v_add_nc_u32_e32 v8, 1, v0
	v_mov_b32_e32 v9, v1
	v_add_nc_u32_e32 v10, 2, v0
	v_mov_b32_e32 v11, v1
	v_lshlrev_b64 v[12:13], 2, v[0:1]
	v_add_nc_u32_e32 v14, 3, v0
	v_mov_b32_e32 v15, v1
	v_lshlrev_b64 v[8:9], 2, v[8:9]
	v_add_nc_u32_e32 v0, 4, v0
	v_lshlrev_b64 v[10:11], 2, v[10:11]
	v_add_co_u32 v12, vcc_lo, v12, s2
	v_lshlrev_b64 v[14:15], 2, v[14:15]
	v_add_co_ci_u32_e64 v13, null, s3, v13, vcc_lo
	v_add_co_u32 v8, vcc_lo, v8, s2
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_ci_u32_e64 v9, null, s3, v9, vcc_lo
	v_add_co_u32 v10, vcc_lo, v10, s2
	v_add_co_ci_u32_e64 v11, null, s3, v11, vcc_lo
	v_add_co_u32 v14, vcc_lo, v14, s2
	v_add_co_ci_u32_e64 v15, null, s3, v15, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	global_store_dword v[12:13], v3, off
	global_store_dword v[8:9], v7, off
	global_store_dword v[10:11], v6, off
	global_store_dword v[14:15], v5, off
	global_store_dword v[0:1], v4, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_d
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
		.amdhsa_next_free_sgpr 105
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
.Lfunc_end21:
	.size	k_div_d, .Lfunc_end21-k_div_d
                                        ; -- End function
	.set k_div_d.num_vgpr, 16
	.set k_div_d.num_agpr, 0
	.set k_div_d.numbered_sgpr, 105
	.set k_div_d.num_named_barrier, 0
	.set k_div_d.private_seg_size, 0
	.set k_div_d.uses_vcc, 1
	.set k_div_d.uses_flat_scratch, 0
	.set k_div_d.has_dyn_sized_stack, 0
	.set k_div_d.has_recursion, 0
	.set k_div_d.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 6356
; TotalNumSgprs: 107
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 107
; NumVGPRsForWavesPerEU: 16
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
	.globl	k_syncwarp_div                  ; -- Begin function k_syncwarp_div
	.p2align	8
	.type	k_syncwarp_div,@function
k_syncwarp_div:                         ; @k_syncwarp_div
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_lshlrev_b32_e32 v5, 2, v0
	v_mbcnt_lo_u32_b32 v6, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v4, v[3:4], off
	v_and_b32_e32 v3, 1, v0
	v_and_b32_e32 v0, 0xf80, v5
	v_cmp_ne_u32_e32 vcc_lo, 0, v3
	v_cmp_eq_u32_e64 s0, 0, v3
                                        ; implicit-def: $vgpr3
	v_bfe_u32 v6, vcc_lo, v6, 1
	s_and_saveexec_b32 s1, s0
	s_xor_b32 s0, exec_lo, s1
	s_cbranch_execz .LBB22_4
; %bb.1:                                ; %_L__BB22_1
	s_waitcnt vmcnt(0)
	v_add_nc_u32_e32 v3, 1, v4
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	ds_write_b32 v5, v3
	s_cbranch_vccz .LBB22_3
; %bb.2:                                ; %xv.v141
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v4, s[4:5]
.LBB22_3:                               ; %xv.c141
	v_xor_b32_e32 v3, 16, v5
	; wave barrier
                                        ; implicit-def: $vgpr5
                                        ; implicit-def: $vgpr4
                                        ; implicit-def: $vgpr6
	ds_read_b32 v0, v0
	ds_read_b32 v3, v3
	s_waitcnt lgkmcnt(0)
	v_xor_b32_e32 v3, v3, v0
                                        ; implicit-def: $vgpr0
.LBB22_4:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB22_12
; %bb.5:                                ; %_L__BB22_2
	v_cmp_eq_u32_e32 vcc_lo, 0, v6
	s_waitcnt vmcnt(0)
	ds_write_b32 v5, v4
	s_cbranch_vccz .LBB22_7
; %bb.6:                                ; %xv.v74
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v4, s[4:5]
.LBB22_7:                               ; %xv.c74
	v_xor_b32_e32 v3, 8, v5
	; wave barrier
	v_cndmask_b32_e64 v6, 0, 1, vcc_lo
	ds_read_b32 v3, v3
	ds_read_b32 v0, v0 offset:4
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	s_cbranch_vccz .LBB22_9
; %bb.8:                                ; %xv.v100
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v4, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v7, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v4, v7, s[4:5]
.LBB22_9:                               ; %xv.c100
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v3, 3, v[0:1]
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	; wave barrier
	ds_write_b32 v5, v3
	s_cbranch_vccz .LBB22_11
; %bb.10:                               ; %xv.v113
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v0, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v4, s[4:5]
.LBB22_11:                              ; %xv.c113
	v_xor_b32_e32 v0, 24, v5
	; wave barrier
	ds_read_b32 v0, v0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v3
.LBB22_12:                              ; %Flow7
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_syncwarp_div
		.amdhsa_group_segment_fixed_size 4096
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 8
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end22:
	.size	k_syncwarp_div, .Lfunc_end22-k_syncwarp_div
                                        ; -- End function
	.set k_syncwarp_div.num_vgpr, 8
	.set k_syncwarp_div.num_agpr, 0
	.set k_syncwarp_div.numbered_sgpr, 8
	.set k_syncwarp_div.num_named_barrier, 0
	.set k_syncwarp_div.private_seg_size, 0
	.set k_syncwarp_div.uses_vcc, 1
	.set k_syncwarp_div.uses_flat_scratch, 0
	.set k_syncwarp_div.has_dyn_sized_stack, 0
	.set k_syncwarp_div.has_recursion, 0
	.set k_syncwarp_div.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 520
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 4096 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 8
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
	.globl	k_div_join                      ; -- Begin function k_div_join
	.p2align	8
	.type	k_div_join,@function
k_div_join:                             ; @k_div_join
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 31, v0
	s_mov_b32 s0, exec_lo
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc_lo
	global_load_dword v4, v[3:4], off
                                        ; implicit-def: $vgpr3
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 3, v4
	v_cmpx_ne_u32_e32 0, v5
	s_xor_b32 s0, exec_lo, s0
; %bb.1:                                ; %k_div_join_after1775
	v_lshrrev_b32_e32 v3, 3, v4
	v_cmp_eq_u32_e32 vcc_lo, 1, v5
	v_lshlrev_b32_e32 v4, 5, v3
	v_xor_b32_e32 v3, v4, v3
	v_mul_u32_u24_e32 v4, 0x4d, v0
	v_cndmask_b32_e32 v3, v4, v3, vcc_lo
                                        ; implicit-def: $vgpr4
; %bb.2:                                ; %Flow
	s_andn2_saveexec_b32 s0, s0
; %bb.3:                                ; %_L__BB23_2
	v_lshl_add_u32 v3, v4, 1, v4
	v_or_b32_e32 v3, 1, v3
; %bb.4:                                ; %_L__BB23_3
	s_or_b32 exec_lo, exec_lo, s0
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_xor_b32_e32 v5, 16, v4
	v_xor_b32_e32 v7, 8, v4
	v_add_nc_u32_e32 v11, -1, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_cmp_gt_i32_e64 s0, 32, v7
	v_cmp_lt_i32_e64 s4, -1, v11
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	v_cndmask_b32_e64 v7, v4, v7, s0
	v_lshlrev_b32_e32 v6, 2, v5
	v_lshlrev_b32_e32 v8, 2, v7
	v_bfe_u32 v5, exec_lo, v5, 1
	v_bfe_u32 v7, exec_lo, v7, 1
	ds_bpermute_b32 v6, v6, v3
	v_cmp_eq_u32_e64 s5, 0, v5
	v_cmp_eq_u32_e64 s6, 0, v7
	s_and_b32 s5, vcc_lo, s5
	s_and_b32 s0, s0, s6
	v_cndmask_b32_e64 v7, 0, 1, s5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	ds_bpermute_b32 v6, v8, v3
	v_xor_b32_e32 v8, 4, v4
	v_cmp_gt_i32_e64 s1, 32, v8
	v_cndmask_b32_e64 v8, v4, v8, s1
	v_lshlrev_b32_e32 v9, 2, v8
	v_bfe_u32 v8, exec_lo, v8, 1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	v_cmp_eq_u32_e64 s7, 0, v8
	v_cndmask_b32_e64 v8, 0, 1, s0
	ds_bpermute_b32 v6, v9, v3
	v_xor_b32_e32 v9, 2, v4
	s_and_b32 s0, s1, s7
	v_cmp_ne_u32_e64 s1, 0, v8
	v_cmp_gt_i32_e64 s2, 32, v9
	v_cndmask_b32_e64 v9, v4, v9, s2
	v_lshlrev_b32_e32 v10, 2, v9
	v_bfe_u32 v9, exec_lo, v9, 1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	v_cmp_eq_u32_e64 s8, 0, v9
	v_cndmask_b32_e64 v9, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v7
	ds_bpermute_b32 v6, v10, v3
	v_xor_b32_e32 v10, 1, v4
	s_and_b32 s2, s2, s8
	v_cmp_ne_u32_e64 s5, 0, v9
	s_or_b32 s1, s1, s0
	v_cmp_gt_i32_e64 s3, 32, v10
	v_cndmask_b32_e64 v10, v4, v10, s3
	v_cndmask_b32_e64 v4, v4, v11, s4
	v_lshlrev_b32_e32 v12, 2, v10
	v_lshlrev_b32_e32 v11, 2, v4
	v_bfe_u32 v10, exec_lo, v10, 1
	v_bfe_u32 v4, exec_lo, v4, 1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	v_and_b32_e32 v5, 0x7c, v11
	v_cmp_eq_u32_e64 s9, 0, v10
	v_cmp_eq_u32_e32 vcc_lo, 0, v4
	ds_bpermute_b32 v6, v12, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	ds_bpermute_b32 v4, v5, v3
	v_cndmask_b32_e64 v5, 0, 1, s2
	s_and_b32 s2, s3, s9
	v_cndmask_b32_e64 v6, 0, 1, s2
	s_and_b32 s2, s4, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e64 v7, 0, 1, s2
	s_or_b32 s2, s1, s5
	v_cmp_ne_u32_e64 s0, 0, v6
	s_or_b32 s2, s2, vcc_lo
	v_cmp_ne_u32_e64 s1, 0, v7
	s_or_b32 s0, s2, s0
	s_or_b32 s0, s0, s1
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB23_6
; %bb.5:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v5, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v6, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v6, s[0:1]
.LBB23_6:
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v0, 0, v4, vcc_lo
	v_xor_b32_e32 v3, v0, v3
	v_add_co_u32 v0, vcc_lo, v1, s10
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_join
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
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
.Lfunc_end23:
	.size	k_div_join, .Lfunc_end23-k_div_join
                                        ; -- End function
	.set k_div_join.num_vgpr, 13
	.set k_div_join.num_agpr, 0
	.set k_div_join.numbered_sgpr, 12
	.set k_div_join.num_named_barrier, 0
	.set k_div_join.private_seg_size, 0
	.set k_div_join.uses_vcc, 1
	.set k_div_join.uses_flat_scratch, 0
	.set k_div_join.has_dyn_sized_stack, 0
	.set k_div_join.has_recursion, 0
	.set k_div_join.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 716
; TotalNumSgprs: 14
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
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
	.globl	k_div_loop                      ; -- Begin function k_div_loop
	.p2align	8
	.type	k_div_loop,@function
k_div_loop:                             ; @k_div_loop
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	v_cmp_eq_u32_e64 s1, 31, v0
	global_load_dword v8, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_nc_u32_e32 v4, 1, v3
	v_cmp_gt_i32_e64 s0, 32, v4
	v_cndmask_b32_e64 v4, v3, v4, s0
	v_lshlrev_b32_e32 v3, 2, v4
	v_and_b32_e32 v6, 0x7c, v3
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v7, 9, v8
	v_mul_hi_u32 v5, 0xaaaaaaab, v7
	v_lshrrev_b32_e32 v9, 2, v5
	v_mov_b32_e32 v5, 1
	v_mad_i32_i24 v7, v9, -6, v7
	v_mov_b32_e32 v9, 0
	s_inst_prefetch 0x1
	s_branch .LBB24_3
	.p2align	6
.LBB24_1:                               ; %xv.c100
                                        ;   in Loop: Header=BB24_3 Depth=1
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v9, v9, 0, s1
	s_mov_b32 s4, 0
	v_xor_b32_e32 v8, v9, v8
	v_add_nc_u32_e32 v9, 1, v0
.LBB24_2:                               ; %Flow
                                        ;   in Loop: Header=BB24_3 Depth=1
	s_and_b32 vcc_lo, exec_lo, s4
	s_cbranch_vccnz .LBB24_6
.LBB24_3:                               ; %_L__BB24_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v0, v9
	v_mov_b32_e32 v3, v8
	s_mov_b32 s4, -1
                                        ; implicit-def: $vgpr8
                                        ; implicit-def: $vgpr9
	v_cmp_lt_u32_e32 vcc_lo, v0, v7
	s_cbranch_vccz .LBB24_2
; %bb.4:                                ; %_L__BB24_3
                                        ;   in Loop: Header=BB24_3 Depth=1
	v_mad_u64_u32 v[8:9], null, v3, 3, v[0:1]
	v_bfe_u32 v10, exec_lo, v4, 1
	v_cndmask_b32_e32 v8, v3, v8, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v10
	ds_bpermute_b32 v9, v6, v8
	s_and_b32 vcc_lo, s0, vcc_lo
	s_cbranch_vccz .LBB24_1
; %bb.5:                                ; %xv.v100
                                        ;   in Loop: Header=BB24_3 Depth=1
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v5, s[4:5]
	s_branch .LBB24_1
.LBB24_6:                               ; %k_div_loop_after1867
	s_inst_prefetch 0x2
	v_lshlrev_b32_e32 v1, 1, v1
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v4, v0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v1, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v2, null, s3, v2, vcc_lo
	global_store_dwordx2 v[1:2], v[3:4], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_loop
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 11
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end24:
	.size	k_div_loop, .Lfunc_end24-k_div_loop
                                        ; -- End function
	.set k_div_loop.num_vgpr, 11
	.set k_div_loop.num_agpr, 0
	.set k_div_loop.numbered_sgpr, 8
	.set k_div_loop.num_named_barrier, 0
	.set k_div_loop.private_seg_size, 0
	.set k_div_loop.uses_vcc, 1
	.set k_div_loop.uses_flat_scratch, 0
	.set k_div_loop.has_dyn_sized_stack, 0
	.set k_div_loop.has_recursion, 0
	.set k_div_loop.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 380
; TotalNumSgprs: 10
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	.globl	k_block_reduce                  ; -- Begin function k_block_reduce
	.p2align	8
	.type	k_block_reduce,@function
k_block_reduce:                         ; @k_block_reduce
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v7, -1, 0
	v_add_nc_u32_e32 v6, 8, v7
	v_add_nc_u32_e32 v11, 4, v7
	v_add_nc_u32_e32 v13, 2, v7
	s_waitcnt lgkmcnt(0)
	s_and_b32 s12, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s12, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s8
	v_add_co_ci_u32_e64 v4, null, s9, v4, vcc_lo
	global_load_dword v1, v[3:4], off
	v_add_nc_u32_e32 v4, 16, v7
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cndmask_b32_e32 v8, v7, v4, vcc_lo
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 0x3ff, v1
	v_cvt_f32_u32_e32 v3, v3
	v_fmaak_f32 v4, 0.5, v3, 0xc2c80000
	v_lshlrev_b32_e32 v3, 2, v8
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_and_b32_e32 v3, 0x7c, v3
	v_cmp_gt_u32_e64 s0, 0x7f800001, v5
	ds_bpermute_b32 v9, v3, v1
	v_cndmask_b32_e64 v4, 0x7fffffff, v4, s0
	v_cmp_gt_i32_e64 s0, 32, v6
	ds_bpermute_b32 v5, v3, v4
	v_cndmask_b32_e64 v10, v7, v6, s0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v9, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v5, v5, v4
	v_lshlrev_b32_e32 v4, 2, v10
	v_lshlrev_b32_e64 v10, v10, 1
	v_and_b32_e32 v6, 0x7fffffff, v5
	v_and_b32_e32 v4, 0x7c, v4
	v_and_b32_e32 v18, exec_lo, v10
	v_cmp_gt_u32_e64 s1, 0x7f800001, v6
	ds_bpermute_b32 v12, v4, v1
	v_cmp_eq_u32_e64 s5, 0, v18
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s1
	v_cmp_gt_i32_e64 s1, 32, v11
	ds_bpermute_b32 v6, v4, v5
	v_cndmask_b32_e64 v11, v7, v11, s1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v12, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v6, v5
	v_lshlrev_b32_e32 v5, 2, v11
	v_lshlrev_b32_e64 v11, v11, 1
	v_and_b32_e32 v9, 0x7fffffff, v6
	v_and_b32_e32 v5, 0x7c, v5
	v_and_b32_e32 v19, exec_lo, v11
	v_cmp_gt_u32_e64 s2, 0x7f800001, v9
	v_cmp_eq_u32_e64 s7, 0, v19
	v_cndmask_b32_e64 v6, 0x7fffffff, v6, s2
	v_cmp_gt_i32_e64 s2, 32, v13
	s_and_b32 s7, s1, s7
	ds_bpermute_b32 v9, v5, v6
	v_cndmask_b32_e64 v12, v7, v13, s2
	ds_bpermute_b32 v13, v5, v1
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v9, v9, v6
	v_lshlrev_b32_e32 v6, 2, v12
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v1, v13, v1
	v_lshlrev_b32_e64 v12, v12, 1
	v_and_b32_e32 v14, 0x7fffffff, v9
	v_and_b32_e32 v6, 0x7c, v6
	v_and_b32_e32 v20, exec_lo, v12
	v_cmp_gt_u32_e64 s3, 0x7f800001, v14
	ds_bpermute_b32 v13, v6, v1
	v_cmp_eq_u32_e64 s8, 0, v20
	v_cndmask_b32_e64 v14, 0x7fffffff, v9, s3
	v_add_nc_u32_e32 v9, 1, v7
	ds_bpermute_b32 v15, v6, v14
	v_cmp_gt_i32_e64 s3, 32, v9
	v_cndmask_b32_e64 v7, v7, v9, s3
	v_lshlrev_b32_e64 v9, v8, 1
	v_lshlrev_b32_e32 v16, 2, v7
	v_and_b32_e32 v17, exec_lo, v9
	v_lshlrev_b32_e64 v8, v7, 1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v13, v1
	v_and_b32_e32 v7, 0x7c, v16
	v_cmp_eq_u32_e64 s4, 0, v17
	v_and_b32_e32 v16, exec_lo, v8
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v14, v15, v14
	s_and_b32 s4, vcc_lo, s4
	v_cndmask_b32_e64 v17, 0, 1, s4
	v_and_b32_e32 v15, 0x7fffffff, v14
	s_and_b32 s4, s0, s5
	v_cndmask_b32_e64 v18, 0, 1, s4
	v_cmp_ne_u32_e64 s5, 0, v17
	v_cmp_gt_u32_e64 s4, 0x7f800001, v15
	v_cndmask_b32_e64 v15, 0, 1, s7
	s_and_b32 s7, s2, s8
	v_cmp_ne_u32_e64 s9, 0, v18
	v_cndmask_b32_e64 v17, 0, 1, s7
	v_cndmask_b32_e64 v13, 0x7fffffff, v14, s4
	v_cmp_eq_u32_e64 s4, 0, v16
	ds_bpermute_b32 v14, v7, v1
	s_or_b32 s8, s9, s5
	v_cmp_ne_u32_e64 s7, 0, v17
	ds_bpermute_b32 v16, v7, v13
	s_and_b32 s4, s3, s4
	v_cndmask_b32_e64 v18, 0, 1, s4
	v_cmp_ne_u32_e64 s4, 0, v15
	v_cmp_ne_u32_e64 s5, 0, v18
	s_or_b32 s4, s8, s4
	s_or_b32 s4, s4, s7
	s_or_b32 s4, s4, s5
	s_cmp_eq_u32 s4, 0
	s_cbranch_scc1 .LBB25_2
; %bb.1:
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v15, 1
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v15, s[4:5]
.LBB25_2:
	v_and_b32_e32 v15, 31, v0
	s_mov_b32 s5, exec_lo
	v_cmpx_eq_u32_e32 0, v15
	s_cbranch_execz .LBB25_4
; %bb.3:                                ; %k_block_reduce_after1947
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v2, v16, v13
	v_add_nc_u32_e32 v1, v14, v1
	v_lshrrev_b32_e32 v14, 3, v0
	v_and_b32_e32 v13, 0x7fffffff, v2
	v_cmp_gt_u32_e64 s4, 0x7f800001, v13
	v_cndmask_b32_e64 v2, 0x7fffffff, v2, s4
	ds_write2_b32 v14, v2, v1 offset1:32
.LBB25_4:                               ; %_L__BB25_2
	s_or_b32 exec_lo, exec_lo, s5
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v1, 0
	s_add_i32 s12, s12, 31
	s_mov_b32 s5, exec_lo
	s_lshr_b32 s4, s12, 5
	s_waitcnt lgkmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	v_cmpx_gt_u32_e64 s4, v0
; %bb.5:                                ; %k_block_reduce_after1964
	v_lshlrev_b32_e32 v1, 2, v15
	ds_read2_b32 v[1:2], v1 offset1:32
; %bb.6:                                ; %_L__BB25_4
	s_or_b32 exec_lo, exec_lo, s5
	s_mov_b32 s9, exec_lo
	v_cmpx_gt_u32_e32 32, v0
	s_cbranch_execz .LBB25_10
; %bb.7:                                ; %k_block_reduce_after1976
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v13, v3, v1
	ds_bpermute_b32 v3, v3, v2
	v_and_b32_e32 v8, exec_lo, v8
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v1, v13
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v3, v2
	v_and_b32_e32 v13, 0x7fffffff, v1
	ds_bpermute_b32 v3, v4, v2
	v_cmp_gt_u32_e64 s4, 0x7f800001, v13
	v_cndmask_b32_e64 v1, 0x7fffffff, v1, s4
	ds_bpermute_b32 v13, v4, v1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v3, v2
	ds_bpermute_b32 v3, v5, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v13, v1
	v_and_b32_e32 v13, 0x7fffffff, v1
	v_cmp_gt_u32_e64 s4, 0x7f800001, v13
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v3, v2
	v_cndmask_b32_e64 v1, 0x7fffffff, v1, s4
	ds_bpermute_b32 v3, v6, v2
	ds_bpermute_b32 v4, v5, v1
	v_and_b32_e32 v5, exec_lo, v9
	v_and_b32_e32 v9, exec_lo, v11
	v_cmp_eq_u32_e64 s7, 0, v9
	s_and_b32 s1, s1, s7
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v4, v1
	v_and_b32_e32 v4, 0x7fffffff, v1
	v_cmp_gt_u32_e64 s4, 0x7f800001, v4
	v_cndmask_b32_e64 v1, 0x7fffffff, v1, s4
	v_cmp_eq_u32_e64 s4, 0, v5
	ds_bpermute_b32 v4, v6, v1
	v_and_b32_e32 v6, exec_lo, v10
	s_and_b32 s4, vcc_lo, s4
	v_and_b32_e32 v10, exec_lo, v12
	v_cmp_eq_u32_e64 s5, 0, v6
	v_cndmask_b32_e64 v6, 0, 1, s4
	v_cmp_eq_u32_e64 s8, 0, v10
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v9, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v6
	v_cmp_ne_u32_e64 s4, 0, v9
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v4, v1
	v_add_nc_u32_e32 v1, v3, v2
	v_and_b32_e32 v5, 0x7fffffff, v4
	ds_bpermute_b32 v3, v7, v1
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v5
	v_cndmask_b32_e64 v5, 0, 1, s1
	s_and_b32 s1, s2, s8
	s_or_b32 s2, s4, s0
	v_cndmask_b32_e64 v6, 0, 1, s1
	v_cndmask_b32_e32 v2, 0x7fffffff, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v8
	ds_bpermute_b32 v4, v7, v2
	s_and_b32 s1, s3, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e64 v7, 0, 1, s1
	v_cmp_ne_u32_e64 s1, 0, v6
	s_or_b32 s2, s2, vcc_lo
	v_cmp_ne_u32_e64 s0, 0, v7
	s_or_b32 s1, s2, s1
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB25_9
; %bb.8:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v5, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v6, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v6, s[0:1]
.LBB25_9:
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v4, v2
	v_add_nc_u32_e32 v2, v3, v1
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v5
	v_cndmask_b32_e32 v1, 0x7fffffff, v4, vcc_lo
.LBB25_10:                              ; %Flow
	s_or_b32 exec_lo, exec_lo, s9
	s_mov_b32 s1, 0
	s_mov_b32 s0, exec_lo
	v_cmpx_eq_u32_e32 0, v0
	s_cbranch_execz .LBB25_12
; %bb.11:                               ; %k_block_reduce_after2018
	s_lshl_b32 s0, s6, 1
	v_mov_b32_e32 v3, 0
	s_lshl_b64 s[0:1], s[0:1], 2
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v0, v2
	s_add_u32 s0, s0, s10
	s_addc_u32 s1, s1, s11
	global_store_dwordx2 v3, v[0:1], s[0:1]
.LBB25_12:                              ; %_L__BB25_8
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_block_reduce
		.amdhsa_group_segment_fixed_size 256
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 21
		.amdhsa_next_free_sgpr 13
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
.Lfunc_end25:
	.size	k_block_reduce, .Lfunc_end25-k_block_reduce
                                        ; -- End function
	.set k_block_reduce.num_vgpr, 21
	.set k_block_reduce.num_agpr, 0
	.set k_block_reduce.numbered_sgpr, 13
	.set k_block_reduce.num_named_barrier, 0
	.set k_block_reduce.private_seg_size, 0
	.set k_block_reduce.uses_vcc, 1
	.set k_block_reduce.uses_flat_scratch, 0
	.set k_block_reduce.has_dyn_sized_stack, 0
	.set k_block_reduce.has_recursion, 0
	.set k_block_reduce.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1568
; TotalNumSgprs: 15
; NumVgprs: 21
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 256 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 15
; NumVGPRsForWavesPerEU: 21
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
	.globl	k_block_scan                    ; -- Begin function k_block_scan
	.p2align	8
	.type	k_block_scan,@function
k_block_scan:                           ; @k_block_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[12:15], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v8, -1, 0
	v_and_b32_e32 v10, 31, v0
	v_add_nc_u32_e32 v7, -2, v8
	v_cmp_eq_u32_e64 s3, 0, v10
	v_cmp_gt_u32_e64 s5, 2, v10
	v_cmp_gt_u32_e64 s8, 8, v10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[2:3], null, s6, s0, v[0:1]
	v_mov_b32_e32 v3, 0
	v_cmp_lt_i32_e64 s0, -1, v7
	v_cmp_gt_u32_e64 s6, 4, v10
	v_cndmask_b32_e64 v12, v8, v7, s0
	v_lshlrev_b64 v[1:2], 2, v[2:3]
	v_lshlrev_b32_e32 v7, 2, v12
	v_lshlrev_b32_e64 v12, v12, 1
	v_add_co_u32 v4, vcc_lo, v1, s12
	v_add_co_ci_u32_e64 v5, null, s13, v2, vcc_lo
	v_and_b32_e32 v19, exec_lo, v12
	global_load_dword v6, v[4:5], off
	v_add_nc_u32_e32 v4, -1, v8
	v_cmp_eq_u32_e64 s9, 0, v19
	v_cmp_lt_i32_e32 vcc_lo, -1, v4
	v_cndmask_b32_e32 v9, v8, v4, vcc_lo
	v_lshlrev_b32_e32 v4, 2, v9
	v_and_b32_e32 v4, 0x7c, v4
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v4, v6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v5, 0, s3
	v_and_b32_e32 v5, 0x7c, v7
	v_add_nc_u32_e32 v7, v11, v6
	v_add_nc_u32_e32 v11, -4, v8
	ds_bpermute_b32 v6, v5, v7
	v_cmp_lt_i32_e64 s1, -1, v11
	v_cndmask_b32_e64 v13, v8, v11, s1
	v_lshlrev_b32_e32 v11, 2, v13
	v_lshlrev_b32_e64 v13, v13, 1
	v_and_b32_e32 v20, exec_lo, v13
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v14, v6, 0, s5
	v_and_b32_e32 v6, 0x7c, v11
	v_cmp_eq_u32_e64 s10, 0, v20
	v_add_nc_u32_e32 v11, v14, v7
	v_add_nc_u32_e32 v14, -8, v8
	s_and_b32 s10, s1, s10
	ds_bpermute_b32 v7, v6, v11
	v_cmp_lt_i32_e64 s2, -1, v14
	v_cndmask_b32_e64 v14, v8, v14, s2
	v_lshlrev_b32_e32 v15, 2, v14
	v_lshlrev_b32_e64 v14, v14, 1
	v_and_b32_e32 v21, exec_lo, v14
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v16, v7, 0, s6
	v_and_b32_e32 v7, 0x7c, v15
	v_add_nc_u32_e32 v15, v16, v11
	v_add_nc_u32_e32 v11, -16, v8
	ds_bpermute_b32 v16, v7, v15
	v_cmp_lt_i32_e64 s4, -1, v11
	v_cndmask_b32_e64 v8, v8, v11, s4
	v_lshlrev_b32_e64 v11, v9, 1
	v_lshlrev_b32_e32 v17, 2, v8
	v_and_b32_e32 v18, exec_lo, v11
	v_lshlrev_b32_e64 v9, v8, 1
	v_and_b32_e32 v8, 0x7c, v17
	v_cmp_eq_u32_e64 s7, 0, v18
	v_and_b32_e32 v17, exec_lo, v9
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v16, v16, 0, s8
	s_and_b32 s7, vcc_lo, s7
	v_cndmask_b32_e64 v18, 0, 1, s7
	s_and_b32 s7, s0, s9
	v_add_nc_u32_e32 v15, v16, v15
	v_cndmask_b32_e64 v19, 0, 1, s7
	v_cmp_eq_u32_e64 s7, 0, v21
	v_cmp_eq_u32_e64 s9, 0, v17
	v_cndmask_b32_e64 v17, 0, 1, s10
	ds_bpermute_b32 v16, v8, v15
	v_cmp_ne_u32_e64 s11, 0, v18
	s_and_b32 s7, s2, s7
	v_cmp_ne_u32_e64 s12, 0, v19
	v_cndmask_b32_e64 v18, 0, 1, s7
	s_and_b32 s7, s4, s9
	v_cndmask_b32_e64 v19, 0, 1, s7
	v_cmp_ne_u32_e64 s7, 0, v17
	v_cmp_ne_u32_e64 s9, 0, v18
	s_or_b32 s11, s12, s11
	v_cmp_ne_u32_e64 s10, 0, v19
	s_or_b32 s7, s11, s7
	s_or_b32 s7, s7, s9
	s_or_b32 s7, s7, s10
	s_cmp_eq_u32 s7, 0
	s_cbranch_scc1 .LBB26_2
; %bb.1:
	s_getpc_b64 s[10:11]
	s_add_u32 s10, s10, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s11, s11, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v17, 1
	s_load_dwordx2 s[10:11], s[10:11], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v17, s[10:11]
.LBB26_2:
	v_cmp_gt_u32_e64 s7, 16, v10
	v_cmp_eq_u32_e64 s9, 31, v10
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v3, v16, 0, s7
	v_lshrrev_b32_e32 v16, 3, v0
	v_add_nc_u32_e32 v3, v3, v15
	v_and_b32_e32 v10, 0x7c, v16
	s_and_saveexec_b32 s10, s9
; %bb.3:                                ; %k_block_scan_after2089
	ds_write_b32 v10, v3
; %bb.4:                                ; %_L__BB26_2
	s_or_b32 exec_lo, exec_lo, s10
	s_mov_b32 s10, exec_lo
	s_waitcnt lgkmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	v_cmpx_gt_u32_e32 32, v0
	s_cbranch_execz .LBB26_8
; %bb.5:                                ; %k_block_scan_after2097
	v_lshlrev_b32_e32 v0, 2, v0
	ds_read_b32 v15, v0
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v4, v4, v15
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s3
	v_add_nc_u32_e32 v4, v4, v15
	ds_bpermute_b32 v5, v5, v4
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v5, v5, 0, s5
	v_add_nc_u32_e32 v4, v5, v4
	ds_bpermute_b32 v5, v6, v4
	v_and_b32_e32 v6, exec_lo, v11
	v_and_b32_e32 v11, exec_lo, v13
	v_cmp_eq_u32_e64 s3, 0, v6
	v_and_b32_e32 v6, exec_lo, v9
	s_and_b32 s3, vcc_lo, s3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v5, v5, 0, s6
	v_cmp_eq_u32_e64 s6, 0, v11
	v_add_nc_u32_e32 v4, v5, v4
	s_and_b32 s1, s1, s6
	ds_bpermute_b32 v5, v7, v4
	v_and_b32_e32 v7, exec_lo, v12
	v_and_b32_e32 v12, exec_lo, v14
	v_cmp_eq_u32_e64 s5, 0, v7
	v_cmp_eq_u32_e32 vcc_lo, 0, v12
	v_cndmask_b32_e64 v7, 0, 1, s3
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v9, 0, 1, s0
	v_cmp_eq_u32_e64 s0, 0, v6
	v_cndmask_b32_e64 v6, 0, 1, s1
	s_and_b32 s1, s2, vcc_lo
	v_cmp_ne_u32_e64 s3, 0, v7
	v_cndmask_b32_e64 v7, 0, 1, s1
	s_and_b32 s0, s4, s0
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v5, v5, 0, s8
	v_cmp_ne_u32_e64 s5, 0, v9
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	v_add_nc_u32_e32 v4, v5, v4
	s_or_b32 s2, s5, s3
	s_or_b32 s2, s2, vcc_lo
	ds_bpermute_b32 v5, v8, v4
	v_cndmask_b32_e64 v8, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v7
	v_cmp_ne_u32_e64 s1, 0, v8
	s_or_b32 s0, s2, s0
	s_or_b32 s0, s0, s1
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB26_7
; %bb.6:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v7, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v6, v7, s[0:1]
.LBB26_7:
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v5, v5, 0, s7
	v_sub_nc_u32_e32 v4, v4, v15
	v_add_nc_u32_e32 v4, v4, v5
	ds_write_b32 v0, v4
.LBB26_8:                               ; %Flow
	s_or_b32 exec_lo, exec_lo, s10
	s_waitcnt lgkmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	ds_read_b32 v0, v10
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v3
	v_add_co_u32 v0, vcc_lo, v1, s14
	v_add_co_ci_u32_e64 v1, null, s15, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_block_scan
		.amdhsa_group_segment_fixed_size 128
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 22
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
.Lfunc_end26:
	.size	k_block_scan, .Lfunc_end26-k_block_scan
                                        ; -- End function
	.set k_block_scan.num_vgpr, 22
	.set k_block_scan.num_agpr, 0
	.set k_block_scan.numbered_sgpr, 16
	.set k_block_scan.num_named_barrier, 0
	.set k_block_scan.private_seg_size, 0
	.set k_block_scan.uses_vcc, 1
	.set k_block_scan.uses_flat_scratch, 0
	.set k_block_scan.has_dyn_sized_stack, 0
	.set k_block_scan.has_recursion, 0
	.set k_block_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1180
; TotalNumSgprs: 18
; NumVgprs: 22
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 128 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 18
; NumVGPRsForWavesPerEU: 22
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
	.globl	k_shfl_half                     ; -- Begin function k_shfl_half
	.p2align	8
	.type	k_shfl_half,@function
k_shfl_half:                            ; @k_shfl_half
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v7, -1, 0
	v_and_b32_e32 v8, 16, v0
	v_and_b32_e32 v3, 16, v7
	v_xor_b32_e32 v9, 5, v7
	v_or_b32_e32 v10, 15, v3
	v_lshlrev_b32_e64 v12, v3, 8
	v_lshlrev_b32_e32 v11, 2, v3
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s0, v[0:1]
	v_mov_b32_e32 v5, 0
	v_add_nc_u32_e32 v0, 1, v7
	v_cmp_le_i32_e64 s0, v9, v10
	v_lshlrev_b64 v[1:2], 2, v[4:5]
	v_cndmask_b32_e64 v9, v7, v9, s0
	v_lshlrev_b32_e64 v14, v9, 1
	v_add_co_u32 v1, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v2, null, s9, v2, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v8
	v_lshlrev_b32_e32 v9, 2, v9
	global_load_dword v6, v[1:2], off
	v_mov_b32_e32 v1, 0xffff
	v_lshlrev_b32_e64 v2, v7, 1
	v_cndmask_b32_e32 v1, 0xffff0000, v1, vcc_lo
	v_cmp_le_i32_e32 vcc_lo, v0, v10
	v_and_b32_e32 v10, exec_lo, v12
	v_and_b32_e32 v13, v2, v1
	v_cndmask_b32_e32 v0, v7, v0, vcc_lo
	v_or_b32_e32 v2, v12, v2
	v_and_b32_e32 v15, v14, v1
	v_and_b32_e32 v14, exec_lo, v14
	v_cmp_eq_u32_e64 s1, 0, v13
	v_lshlrev_b32_e64 v12, v0, 1
	v_lshlrev_b32_e32 v0, 2, v0
	v_cmp_eq_u32_e64 s4, 0, v15
	v_cmp_eq_u32_e64 s5, 0, v14
	v_cmp_eq_u32_e64 s6, 0, v10
	v_and_b32_e32 v13, v12, v1
	v_and_b32_e32 v12, exec_lo, v12
	v_and_b32_e32 v1, v2, v1
	v_and_b32_e32 v0, 0x7c, v0
	v_cmp_eq_u32_e64 s2, 0, v13
	v_cmp_eq_u32_e64 s3, 0, v12
	v_cmp_ne_u32_e64 s7, v1, v2
	s_or_b32 s2, s2, s3
	s_or_b32 s3, s4, s5
	s_and_b32 s2, vcc_lo, s2
	s_and_b32 s0, s0, s3
	s_or_b32 s2, s1, s2
	s_or_b32 s0, s1, s0
	s_mov_b32 s3, 0
	v_cndmask_b32_e64 v10, 0, 1, s0
	s_or_b32 s0, s6, s7
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v6
	ds_bpermute_b32 v1, v9, v6
	ds_bpermute_b32 v2, v11, v6 offset:12
	v_cndmask_b32_e64 v9, 0, 1, s2
	v_cndmask_b32_e64 v11, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v10
	v_cmp_ne_u32_e32 vcc_lo, 0, v9
	v_cmp_ne_u32_e64 s1, 0, v11
	s_or_b32 s0, s0, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v8
	s_or_b32 s0, s0, s1
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB27_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v8, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v8, s[0:1]
.LBB27_2:
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s4, exec_lo, s0
	s_cbranch_execz .LBB27_4
; %bb.3:                                ; %_L__BB27_1
	v_add_nc_u32_e32 v5, -2, v7
	v_cmp_gt_u32_e64 s2, 16, v7
	v_cmp_ge_i32_e32 vcc_lo, v5, v3
	v_cndmask_b32_e32 v3, v7, v5, vcc_lo
                                        ; implicit-def: $vgpr7
	v_bfe_u32 v5, exec_lo, v3, 1
	v_cmp_gt_u32_e64 s0, 16, v3
	v_lshlrev_b32_e32 v8, 2, v3
	v_cmp_eq_u32_e64 s1, 0, v5
	v_and_b32_e32 v3, 0x7c, v8
	s_or_b32 s0, s0, s1
	ds_bpermute_b32 v3, v3, v6
	s_and_b32 s0, vcc_lo, s0
                                        ; implicit-def: $vgpr6
	s_or_b32 s0, s2, s0
	v_cndmask_b32_e64 v5, 0, 1, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v5
	s_cmp_lg_u32 vcc_lo, 0
	s_cselect_b32 s0, -1, 0
	s_and_b32 s3, s0, exec_lo
.LBB27_4:                               ; %Flow
	s_andn2_saveexec_b32 s4, s4
	s_cbranch_execz .LBB27_6
; %bb.5:                                ; %_L__BB27_2
	s_waitcnt lgkmcnt(0)
	v_xor_b32_e32 v3, 1, v7
	v_cmp_lt_u32_e64 s2, 15, v7
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cndmask_b32_e32 v3, v7, v3, vcc_lo
	v_bfe_u32 v5, exec_lo, v3, 1
	v_cmp_lt_u32_e64 s0, 15, v3
	v_lshlrev_b32_e32 v3, 2, v3
	v_cmp_eq_u32_e64 s1, 0, v5
	ds_bpermute_b32 v3, v3, v6
	s_or_b32 s0, s0, s1
	s_and_b32 s0, vcc_lo, s0
	s_or_b32 s0, s2, s0
	v_cndmask_b32_e64 v5, 0, 1, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v5
	s_cmp_lg_u32 vcc_lo, 0
	s_cselect_b32 s0, -1, 0
	s_andn2_b32 s1, s3, exec_lo
	s_and_b32 s0, s0, exec_lo
	s_or_b32 s3, s1, s0
.LBB27_6:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s4
	s_and_saveexec_b32 s0, s3
	s_cbranch_execz .LBB27_8
; %bb.7:                                ; %_L__BB27_3.sink.split
	s_getpc_b64 s[2:3]
	s_add_u32 s2, s2, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s3, s3, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v5, 0
	s_load_dwordx2 s[2:3], s[2:3], 0x0
	v_mov_b32_e32 v6, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v6, s[2:3]
.LBB27_8:                               ; %_L__BB27_3
	s_or_b32 exec_lo, exec_lo, s0
	v_lshlrev_b32_e32 v4, 2, v4
	v_mov_b32_e32 v5, 0
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v4, vcc_lo, v4, s10
	v_add_co_ci_u32_e64 v5, null, s11, v5, vcc_lo
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[4:5], v[0:3], off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_shfl_half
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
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
.Lfunc_end27:
	.size	k_shfl_half, .Lfunc_end27-k_shfl_half
                                        ; -- End function
	.set k_shfl_half.num_vgpr, 16
	.set k_shfl_half.num_agpr, 0
	.set k_shfl_half.numbered_sgpr, 12
	.set k_shfl_half.num_named_barrier, 0
	.set k_shfl_half.private_seg_size, 0
	.set k_shfl_half.uses_vcc, 1
	.set k_shfl_half.uses_flat_scratch, 0
	.set k_shfl_half.has_dyn_sized_stack, 0
	.set k_shfl_half.has_recursion, 0
	.set k_shfl_half.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 792
; TotalNumSgprs: 14
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 16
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
	.globl	k_lin_scan                      ; -- Begin function k_lin_scan
	.p2align	8
	.type	k_lin_scan,@function
k_lin_scan:                             ; @k_lin_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dwordx2 s[0:1], s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v5, -1, 0
	v_sub_co_u32 v11, s3, v5, 4
	v_add_nc_u32_e32 v14, -16, v5
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s2, s0, 16
	s_and_b32 s0, s0, 0xffff
	v_mad_u32_u24 v1, v2, s2, v1
	s_and_b32 s1, s1, 0xffff
	v_mad_u64_u32 v[0:1], null, v1, s0, v[0:1]
	s_mul_i32 s0, s6, s0
	s_mul_i32 s0, s0, s2
	v_sub_co_u32 v9, s2, v5, 2
	v_mad_u64_u32 v[1:2], null, s0, s1, v[0:1]
	v_mov_b32_e32 v2, 0
	v_sub_co_u32 v7, s1, v5, 1
	v_cmp_lt_i32_e64 s0, -1, v9
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_cndmask_b32_e64 v9, v5, v9, s0
	v_add_co_u32 v3, vcc_lo, v3, s8
	v_add_co_ci_u32_e64 v4, null, s9, v4, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, -1, v7
	v_lshlrev_b32_e32 v10, 2, v9
	v_bfe_u32 v9, exec_lo, v9, 1
	global_load_dword v6, v[3:4], off
	v_cndmask_b32_e32 v8, v5, v7, vcc_lo
	v_and_b32_e32 v10, 0x7c, v10
	v_cmp_eq_u32_e64 s6, 0, v9
	v_lshlrev_b32_e32 v7, 2, v8
	v_bfe_u32 v8, exec_lo, v8, 1
	s_and_b32 s0, s0, s6
	v_and_b32_e32 v7, 0x7c, v7
	v_cmp_eq_u32_e64 s5, 0, v8
	s_and_b32 s5, vcc_lo, s5
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v7, v7, v6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v7, v7, 0, s1
	v_cmp_lt_i32_e64 s1, -1, v11
	v_add_nc_u32_e32 v7, v7, v6
	v_cndmask_b32_e64 v11, v5, v11, s1
	ds_bpermute_b32 v10, v10, v7
	v_lshlrev_b32_e32 v12, 2, v11
	v_bfe_u32 v11, exec_lo, v11, 1
	v_and_b32_e32 v12, 0x7c, v12
	v_cmp_eq_u32_e64 s7, 0, v11
	s_and_b32 s6, s1, s7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v10, v10, 0, s2
	v_add_nc_u32_e32 v7, v10, v7
	ds_bpermute_b32 v10, v12, v7
	v_sub_co_u32 v12, s8, v5, 8
	v_cmp_lt_i32_e64 s2, -1, v12
	v_cndmask_b32_e64 v12, v5, v12, s2
	v_lshlrev_b32_e32 v13, 2, v12
	v_bfe_u32 v12, exec_lo, v12, 1
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v10, v10, 0, s3
	v_and_b32_e32 v13, 0x7c, v13
	v_cmp_lt_i32_e64 s3, -1, v14
	v_cmp_eq_u32_e32 vcc_lo, 0, v12
	v_add_nc_u32_e32 v10, v10, v7
	v_lshlrev_b32_e64 v7, v5, 1
	v_cndmask_b32_e64 v14, v5, v14, s3
	s_and_b32 s2, s2, vcc_lo
	ds_bpermute_b32 v13, v13, v10
	v_and_b32_e32 v15, exec_lo, v7
	v_lshlrev_b32_e32 v9, 2, v14
	v_bfe_u32 v14, exec_lo, v14, 1
	v_cmp_eq_u32_e64 s4, 0, v15
	v_and_b32_e32 v9, 0x7c, v9
	s_or_b32 s5, s4, s5
	s_or_b32 s0, s4, s0
	v_cndmask_b32_e64 v8, 0, 1, s5
	v_cndmask_b32_e64 v11, 0, 1, s0
	v_cmp_eq_u32_e64 s5, 0, v14
	s_or_b32 s6, s4, s6
	s_or_b32 s2, s4, s2
	v_cmp_ne_u32_e64 s0, 0, v8
	v_cmp_ne_u32_e64 s1, 0, v11
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v13, v13, 0, s8
	s_and_b32 s3, s3, s5
	v_cndmask_b32_e64 v11, 0, 1, s2
	s_or_b32 s2, s4, s3
	s_or_b32 s1, s1, s0
	v_add_nc_u32_e32 v8, v13, v10
	v_cndmask_b32_e64 v10, 0, 1, s6
	v_cndmask_b32_e64 v12, 0, 1, s2
	v_cmp_ne_u32_e64 s2, 0, v11
	ds_bpermute_b32 v9, v9, v8
	v_cmp_ne_u32_e32 vcc_lo, 0, v10
	v_cmp_ne_u32_e64 s0, 0, v12
	s_or_b32 s1, s1, vcc_lo
	s_or_b32 s1, s1, s2
	s_or_b32 s0, s1, s0
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB28_2
; %bb.1:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 1
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v6, s[0:1]
	global_load_dword v6, v[3:4], off
.LBB28_2:
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 1, v6
	v_and_b32_e32 v2, exec_lo, v7
	v_cmp_ne_u32_e64 s0, 0, v3
	v_cmp_eq_u32_e32 vcc_lo, 0, v2
	s_cbranch_vccz .LBB28_4
; %bb.3:                                ; %xv.v318
	s_getpc_b64 s[2:3]
	s_add_u32 s2, s2, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s3, s3, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v2, 0
	s_load_dwordx2 s[2:3], s[2:3], 0x0
	v_mov_b32_e32 v3, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v2, v3, s[2:3]
.LBB28_4:                               ; %xv.c318
	v_lshl_add_u32 v1, v1, 1, v1
	v_mov_b32_e32 v2, 0
	v_cmp_lt_u32_e32 vcc_lo, 15, v5
	s_and_b32 s0, s0, exec_lo
	v_add_nc_u32_e32 v3, 1, v1
	v_mov_b32_e32 v4, v2
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v9, 0, v9, vcc_lo
	v_lshlrev_b64 v[6:7], 2, v[1:2]
	v_add_nc_u32_e32 v1, 2, v1
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_nc_u32_e32 v8, v9, v8
	v_and_b32_e32 v9, 31, v0
	v_add_co_u32 v6, vcc_lo, v6, s10
	v_add_co_ci_u32_e64 v7, null, s11, v7, vcc_lo
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	v_add_co_u32 v2, vcc_lo, v3, s10
	v_add_co_ci_u32_e64 v3, null, s11, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, v9, v5
	v_mov_b32_e32 v4, s0
	v_cndmask_b32_e64 v5, 0, 1, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s10
	v_add_co_ci_u32_e64 v1, null, s11, v1, vcc_lo
	global_store_dword v[6:7], v8, off
	global_store_dword v[2:3], v4, off
	global_store_dword v[0:1], v5, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_lin_scan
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 16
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
.Lfunc_end28:
	.size	k_lin_scan, .Lfunc_end28-k_lin_scan
                                        ; -- End function
	.set k_lin_scan.num_vgpr, 16
	.set k_lin_scan.num_agpr, 0
	.set k_lin_scan.numbered_sgpr, 12
	.set k_lin_scan.num_named_barrier, 0
	.set k_lin_scan.private_seg_size, 0
	.set k_lin_scan.uses_vcc, 1
	.set k_lin_scan.uses_flat_scratch, 0
	.set k_lin_scan.has_dyn_sized_stack, 0
	.set k_lin_scan.has_recursion, 0
	.set k_lin_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 924
; TotalNumSgprs: 14
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 16
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
	.text
	.globl	k_div_warp                      ; -- Begin function k_div_warp
	.p2align	8
	.type	k_div_warp,@function
k_div_warp:                             ; @k_div_warp
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
                                        ; implicit-def: $vgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc_lo
	global_load_dword v3, v[3:4], off
	v_and_b32_e32 v4, 32, v0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
	v_mbcnt_lo_u32_b32 v4, -1, 0
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s8, exec_lo, s0
	s_cbranch_execz .LBB29_4
; %bb.1:                                ; %_L__BB29_1
	v_add_nc_u32_e32 v5, -1, v4
	v_add_nc_u32_e32 v7, -2, v4
	v_and_b32_e32 v0, 31, v0
	v_add_nc_u32_e32 v9, -4, v4
	v_cmp_lt_i32_e32 vcc_lo, -1, v5
	v_cmp_lt_i32_e64 s0, -1, v7
	v_cmp_ne_u32_e64 s1, 0, v0
	v_cmp_lt_u32_e64 s2, 1, v0
	v_cmp_lt_u32_e64 s3, 3, v0
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	v_cndmask_b32_e64 v7, v4, v7, s0
	v_cmp_lt_u32_e64 s7, 7, v0
	v_lshlrev_b32_e32 v6, 2, v5
	v_lshlrev_b32_e32 v8, 2, v7
	v_bfe_u32 v5, exec_lo, v5, 1
	v_bfe_u32 v7, exec_lo, v7, 1
	v_and_b32_e32 v6, 0x7c, v6
	v_and_b32_e32 v8, 0x7c, v8
	v_cmp_eq_u32_e64 s4, 0, v5
	v_cmp_eq_u32_e64 s5, 0, v7
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v6, v6, v3
	s_and_b32 s4, vcc_lo, s4
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v7, 0, 1, s4
	v_cmp_ne_u32_e64 s4, 0, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v6, 0, v6, s1
	v_cmp_lt_i32_e64 s1, -1, v9
	v_add_nc_u32_e32 v6, v6, v3
	v_cndmask_b32_e64 v9, v4, v9, s1
	ds_bpermute_b32 v8, v8, v6
	v_lshlrev_b32_e32 v10, 2, v9
	v_bfe_u32 v9, exec_lo, v9, 1
	v_and_b32_e32 v10, 0x7c, v10
	v_cmp_eq_u32_e64 s6, 0, v9
	s_and_b32 s1, s1, s6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v8, 0, v8, s2
	v_add_nc_u32_e32 v6, v8, v6
	ds_bpermute_b32 v8, v10, v6
	v_add_nc_u32_e32 v10, -8, v4
	v_cmp_lt_i32_e64 s2, -1, v10
	v_cndmask_b32_e64 v10, v4, v10, s2
	v_lshlrev_b32_e32 v11, 2, v10
	v_bfe_u32 v10, exec_lo, v10, 1
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v8, 0, v8, s3
	v_and_b32_e32 v11, 0x7c, v11
	v_cmp_eq_u32_e32 vcc_lo, 0, v10
	v_add_nc_u32_e32 v6, v8, v6
	ds_bpermute_b32 v8, v11, v6
	v_add_nc_u32_e32 v11, -16, v4
	v_cmp_lt_i32_e64 s3, -1, v11
	v_cndmask_b32_e64 v4, v4, v11, s3
	v_lshlrev_b32_e32 v11, 2, v4
	v_bfe_u32 v12, exec_lo, v4, 1
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, 0, v8, s7
	v_and_b32_e32 v5, 0x7c, v11
	v_cndmask_b32_e64 v8, 0, 1, s0
	v_cmp_eq_u32_e64 s0, 0, v12
	v_add_nc_u32_e32 v4, v4, v6
	v_cndmask_b32_e64 v6, 0, 1, s1
	s_and_b32 s1, s2, vcc_lo
	s_and_b32 s0, s3, s0
	v_cndmask_b32_e64 v7, 0, 1, s1
	ds_bpermute_b32 v5, v5, v4
	v_cmp_ne_u32_e64 s5, 0, v8
	v_cndmask_b32_e64 v8, 0, 1, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v6
	v_cmp_ne_u32_e64 s0, 0, v7
	s_or_b32 s2, s5, s4
	v_cmp_ne_u32_e64 s1, 0, v8
	s_or_b32 s2, s2, vcc_lo
	s_or_b32 s0, s2, s0
	s_or_b32 s0, s0, s1
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB29_3
; %bb.2:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v6, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v7, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v6, v7, s[0:1]
.LBB29_3:                               ; %xv.c737
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_and_b32_e32 v3, 1, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v0, 0, v5, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v3
                                        ; implicit-def: $vgpr3
	v_add_nc_u32_e32 v0, v0, v4
                                        ; implicit-def: $vgpr4
	v_xor_b32_e32 v5, vcc_lo, v0
.LBB29_4:                               ; %Flow
	s_andn2_saveexec_b32 s7, s8
	s_cbranch_execz .LBB29_8
; %bb.5:                                ; %_L__BB29_2
	v_xor_b32_e32 v0, 16, v4
	v_xor_b32_e32 v6, 8, v4
	v_xor_b32_e32 v8, 4, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v0
	v_cmp_gt_i32_e64 s0, 32, v6
	v_cmp_gt_i32_e64 s1, 32, v8
	v_cndmask_b32_e32 v0, v4, v0, vcc_lo
	v_cndmask_b32_e64 v6, v4, v6, s0
	v_cndmask_b32_e64 v8, v4, v8, s1
	v_lshlrev_b32_e32 v5, 2, v0
	v_lshlrev_b32_e32 v7, 2, v6
	v_lshlrev_b32_e32 v9, 2, v8
	v_bfe_u32 v0, exec_lo, v0, 1
	v_bfe_u32 v6, exec_lo, v6, 1
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v5, v3
	v_bfe_u32 v8, exec_lo, v8, 1
	v_cmp_eq_u32_e64 s4, 0, v0
	v_cmp_eq_u32_e64 s5, 0, v6
	v_cmp_eq_u32_e64 s6, 0, v8
	s_and_b32 s4, vcc_lo, s4
	s_and_b32 s0, s0, s5
	v_cndmask_b32_e64 v6, 0, 1, s4
	v_cndmask_b32_e64 v8, 0, 1, s0
	s_and_b32 s1, s1, s6
	v_cmp_ne_u32_e64 s4, 0, v6
	v_cmp_ne_u32_e64 s5, 0, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v5, v5, v3
	ds_bpermute_b32 v7, v7, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v5, v7, v5
	ds_bpermute_b32 v7, v9, v5
	v_xor_b32_e32 v9, 2, v4
	v_cmp_gt_i32_e64 s2, 32, v9
	v_cndmask_b32_e64 v9, v4, v9, s2
	v_lshlrev_b32_e32 v10, 2, v9
	v_bfe_u32 v9, exec_lo, v9, 1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v5, v7, v5
	v_cmp_eq_u32_e32 vcc_lo, 0, v9
	ds_bpermute_b32 v7, v10, v5
	v_xor_b32_e32 v10, 1, v4
	v_cmp_gt_i32_e64 s3, 32, v10
	v_cndmask_b32_e64 v4, v4, v10, s3
	v_lshlrev_b32_e32 v10, 2, v4
	v_bfe_u32 v4, exec_lo, v4, 1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v7, v5
	v_cndmask_b32_e64 v5, 0, 1, s1
	v_cmp_eq_u32_e64 s0, 0, v4
	s_and_b32 s1, s2, vcc_lo
	s_or_b32 s2, s5, s4
	ds_bpermute_b32 v4, v10, v0
	v_cndmask_b32_e64 v6, 0, 1, s1
	s_and_b32 s0, s3, s0
	v_cmp_ne_u32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e64 v7, 0, 1, s0
	v_cmp_ne_u32_e64 s0, 0, v6
	s_or_b32 s2, s2, vcc_lo
	v_cmp_ne_u32_e64 s1, 0, v7
	s_or_b32 s0, s2, s0
	s_or_b32 s0, s0, s1
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB29_7
; %bb.6:
	s_getpc_b64 s[0:1]
	s_add_u32 s0, s0, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s1, s1, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v5, 0
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	v_mov_b32_e32 v6, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v5, v6, s[0:1]
.LBB29_7:                               ; %xv.c453
	v_readlane_b32 s1, v3, 0
	v_readlane_b32 s2, v3, 1
	s_bfe_i32 s3, exec_lo, 0x10000
	s_and_b32 s4, exec_lo, 2
	s_bcnt1_i32_b32 s0, exec_lo
	s_and_b32 s1, s3, s1
	v_readlane_b32 s3, v3, 2
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 3
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 4
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 4
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 8
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 5
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 16
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 6
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 32
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 7
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 64
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 8
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x80
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 9
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x100
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 10
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x200
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 11
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x400
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 12
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x800
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 13
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x1000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 14
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x2000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 15
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x4000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 16
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x8000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 17
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x10000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 18
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x20000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 19
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x40000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 20
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x80000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 21
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x100000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 22
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x200000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 23
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x400000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 24
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x800000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 25
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x1000000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 26
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x2000000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 27
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x4000000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_readlane_b32 s2, v3, 28
	s_cselect_b32 s1, s1, s3
	s_and_b32 s3, exec_lo, 0x8000000
	s_max_u32 s4, s1, s4
	s_cmp_eq_u32 s3, 0
	v_readlane_b32 s3, v3, 29
	s_cselect_b32 s1, s1, s4
	s_and_b32 s4, exec_lo, 0x10000000
	s_max_u32 s2, s1, s2
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s4, v3, 30
	s_cselect_b32 s1, s1, s2
	s_and_b32 s2, exec_lo, 0x20000000
	s_max_u32 s3, s1, s3
	s_cmp_eq_u32 s2, 0
	v_and_b32_e32 v5, 7, v3
	s_cselect_b32 s1, s1, s3
	s_and_b32 s2, exec_lo, 2.0
	s_max_u32 s3, s1, s4
	v_readlane_b32 s4, v3, 31
	s_cmp_eq_u32 s2, 0
	v_cmp_eq_u32_e32 vcc_lo, 0, v5
	s_cselect_b32 s1, s1, s3
	s_max_u32 s2, s1, s4
	s_cmp_lt_i32 exec_lo, 0
	s_cselect_b32 s1, s2, s1
	s_cmp_lg_u32 vcc_lo, 0
	s_cselect_b32 s2, -1, 0
	s_cmp_lg_u32 s2, 0
	s_addc_u32 s0, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v5, v4, v0, s0
.LBB29_8:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s7
	v_cmp_gt_i32_e64 vcc_lo, exec_lo, -1
	v_readlane_b32 s0, v5, 31
	; wave barrier
	s_cbranch_vccz .LBB29_10
; %bb.9:                                ; %xv.v789
	s_getpc_b64 s[2:3]
	s_add_u32 s2, s2, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s3, s3, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v0, 0
	s_load_dwordx2 s[2:3], s[2:3], 0x0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v3, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v0, v3, s[2:3]
.LBB29_10:                              ; %xv.c789
	v_add_co_u32 v0, vcc_lo, v1, s10
	s_waitcnt vmcnt(0)
	v_add_nc_u32_e32 v3, s0, v5
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_div_warp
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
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
.Lfunc_end29:
	.size	k_div_warp, .Lfunc_end29-k_div_warp
                                        ; -- End function
	.set k_div_warp.num_vgpr, 13
	.set k_div_warp.num_agpr, 0
	.set k_div_warp.numbered_sgpr, 12
	.set k_div_warp.num_named_barrier, 0
	.set k_div_warp.private_seg_size, 0
	.set k_div_warp.uses_vcc, 1
	.set k_div_warp.uses_flat_scratch, 0
	.set k_div_warp.has_dyn_sized_stack, 0
	.set k_div_warp.has_recursion, 0
	.set k_div_warp.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2116
; TotalNumSgprs: 14
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 14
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
	.globl	k_info_div_full                 ; -- Begin function k_info_div_full
	.p2align	8
	.type	k_info_div_full,@function
k_info_div_full:                        ; @k_info_div_full
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v4, v[3:4], off
	v_and_b32_e32 v3, 1, v0
	v_cmp_eq_u32_e32 vcc_lo, 1, v3
                                        ; implicit-def: $vgpr3
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s1, exec_lo, s0
	s_cbranch_execz .LBB30_4
; %bb.1:                                ; %_L__BB30_1
	v_mbcnt_lo_u32_b32 v0, -1, 0
	v_xor_b32_e32 v3, 1, v0
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cndmask_b32_e32 v3, v0, v3, vcc_lo
	v_lshlrev_b32_e32 v0, 2, v3
	v_bfe_u32 v3, exec_lo, v3, 1
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4
	v_cmp_eq_u32_e64 s0, 0, v3
	s_and_b32 vcc_lo, vcc_lo, s0
	s_cbranch_vccz .LBB30_3
; %bb.2:                                ; %xv.v122
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v4, s[4:5]
.LBB30_3:                               ; %xv.c122
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, 7, v0
                                        ; implicit-def: $vgpr0
                                        ; implicit-def: $vgpr4
.LBB30_4:                               ; %Flow
	s_andn2_saveexec_b32 s0, s1
	s_cbranch_execz .LBB30_8
; %bb.5:                                ; %_L__BB30_2
	v_and_b32_e32 v3, 30, v0
	v_lshlrev_b32_e32 v0, 2, v3
	v_lshrrev_b32_e64 v3, v3, exec_lo
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4 offset:4
	v_and_b32_e32 v3, 2, v3
	v_cmp_eq_u32_e32 vcc_lo, 0, v3
	s_cbranch_vccz .LBB30_7
; %bb.6:                                ; %xv.v81
	s_getpc_b64 s[4:5]
	s_add_u32 s4, s4, __xv_warp_violation@gotpcrel32@lo+4
	s_addc_u32 s5, s5, __xv_warp_violation@gotpcrel32@hi+12
	v_mov_b32_e32 v3, 0
	s_load_dwordx2 s[4:5], s[4:5], 0x0
	v_mov_b32_e32 v4, 1
	s_waitcnt lgkmcnt(0)
	global_store_dword v3, v4, s[4:5]
.LBB30_7:                               ; %xv.c81
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u32 v3, v0, 1, v0
.LBB30_8:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
	global_store_dword v[0:1], v3, off
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_info_div_full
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 5
		.amdhsa_next_free_sgpr 8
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
.Lfunc_end30:
	.size	k_info_div_full, .Lfunc_end30-k_info_div_full
                                        ; -- End function
	.set k_info_div_full.num_vgpr, 5
	.set k_info_div_full.num_agpr, 0
	.set k_info_div_full.numbered_sgpr, 8
	.set k_info_div_full.num_named_barrier, 0
	.set k_info_div_full.private_seg_size, 0
	.set k_info_div_full.uses_vcc, 1
	.set k_info_div_full.uses_flat_scratch, 0
	.set k_info_div_full.has_dyn_sized_stack, 0
	.set k_info_div_full.has_recursion, 0
	.set k_info_div_full.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 352
; TotalNumSgprs: 10
; NumVgprs: 5
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 5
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
      - .name:           arg.k_special_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_special_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_special_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_special_param_3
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
    .name:           k_special
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_special.kd
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_warpid_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warpid_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warpid_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_warpid_param_3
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
    .name:           k_warpid
    .private_segment_fixed_size: 0
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         k_warpid.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_shfl_sweep_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_sweep_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_sweep_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_shfl_sweep_param_3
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
    .name:           k_shfl_sweep
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl_sweep.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_shfl_f32_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_f32_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_f32_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_shfl_f32_param_3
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
    .name:           k_shfl_f32
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_shfl_f32.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_warp_reduce_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_reduce_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_reduce_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_warp_reduce_param_3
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
    .name:           k_warp_reduce
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_warp_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     12
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_warp_butterfly_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_butterfly_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_butterfly_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_warp_butterfly_param_3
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
    .name:           k_warp_butterfly
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_warp_butterfly.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_warp_scan_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_scan_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_warp_scan_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_warp_scan_param_3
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
    .name:           k_warp_scan
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         k_warp_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_compact_warp_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_compact_warp_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_compact_warp_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_compact_warp_param_3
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
    .name:           k_compact_warp
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_compact_warp.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_compact_block_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_compact_block_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_compact_block_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_compact_block_param_3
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
    .group_segment_fixed_size: 128
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_compact_block
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         k_compact_block.kd
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_vote_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_vote_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_vote_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_vote_param_3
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
    .name:           k_vote
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_vote.kd
    .uses_dynamic_stack: false
    .vgpr_count:     4
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_vote_half_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_vote_half_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_vote_half_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_vote_half_param_3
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
    .name:           k_vote_half
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_vote_half.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_a_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_a_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_a_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_a_param_3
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
    .name:           k_div_a
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_div_a.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_b_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_b_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_b_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_b_param_3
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
    .name:           k_div_b
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_div_b.kd
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_ub_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_ub_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_ub_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_ub_param_3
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
    .name:           k_div_ub
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_ub.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_c_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_c_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_c_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_c_param_3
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
    .name:           k_div_c
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         k_div_c.kd
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_exit_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_exit_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_exit_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_exit_param_3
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
    .name:           k_div_exit
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_exit.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_match_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_match_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_match_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_match_param_3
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
    .name:           k_match
    .private_segment_fixed_size: 0
    .sgpr_count:     38
    .sgpr_spill_count: 0
    .symbol:         k_match.kd
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_redux_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_redux_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_redux_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_redux_param_3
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
    .name:           k_redux
    .private_segment_fixed_size: 0
    .sgpr_count:     101
    .sgpr_spill_count: 0
    .symbol:         k_redux.kd
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_syncwarp_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_param_3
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
    .group_segment_fixed_size: 4096
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_syncwarp
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_syncwarp.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_shfl64_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl64_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl64_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_shfl64_param_3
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
    .name:           k_shfl64
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         k_shfl64.kd
    .uses_dynamic_stack: false
    .vgpr_count:     18
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_bits_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_bits_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_bits_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_bits_param_3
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
    .name:           k_bits
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_bits.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_d_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_d_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_d_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_d_param_3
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
    .name:           k_div_d
    .private_segment_fixed_size: 0
    .sgpr_count:     107
    .sgpr_spill_count: 0
    .symbol:         k_div_d.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_syncwarp_div_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_div_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_div_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_syncwarp_div_param_3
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
    .group_segment_fixed_size: 4096
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_syncwarp_div
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_syncwarp_div.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_join_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_join_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_join_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_join_param_3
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
    .name:           k_div_join
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_div_join.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_loop_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_loop_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_loop_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_loop_param_3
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
    .name:           k_div_loop
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_loop.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_block_reduce_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_block_reduce_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_block_reduce_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_block_reduce_param_3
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
    .group_segment_fixed_size: 256
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_block_reduce
    .private_segment_fixed_size: 0
    .sgpr_count:     15
    .sgpr_spill_count: 0
    .symbol:         k_block_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     21
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_block_scan_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_block_scan_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_block_scan_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_block_scan_param_3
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
    .group_segment_fixed_size: 128
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 1024
    .name:           k_block_scan
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         k_block_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     22
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_shfl_half_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_half_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_shfl_half_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_shfl_half_param_3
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
    .name:           k_shfl_half
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_shfl_half.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_lin_scan_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_lin_scan_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_lin_scan_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_lin_scan_param_3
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
    .name:           k_lin_scan
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_lin_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_div_warp_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_warp_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_div_warp_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_div_warp_param_3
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
    .name:           k_div_warp
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_div_warp.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .name:           arg.k_info_div_full_param_0
        .offset:         0
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_info_div_full_param_1
        .offset:         8
        .size:           8
        .value_kind:     by_value
      - .name:           arg.k_info_div_full_param_2
        .offset:         16
        .size:           4
        .value_kind:     by_value
      - .name:           arg.k_info_div_full_param_3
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
    .name:           k_info_div_full
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_info_div_full.kd
    .uses_dynamic_stack: false
    .vgpr_count:     5
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1030
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
