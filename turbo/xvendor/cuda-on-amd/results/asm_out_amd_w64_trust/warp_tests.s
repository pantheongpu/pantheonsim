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
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mov_b32_e32 v6, 0
	v_mbcnt_hi_u32_b32 v4, -1, v3
	v_lshlrev_b32_e64 v9, v4, 2
	v_and_b32_e32 v10, 32, v4
	v_lshlrev_b32_e64 v3, v4, 1
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s7, s0, 16
	s_and_b32 s0, s0, 0xffff
	v_mad_u32_u24 v1, v2, s7, v1
	s_and_b32 s1, s1, 0xffff
	v_mad_u64_u32 v[1:2], null, v1, s0, v[0:1]
	s_mul_i32 s0, s6, s0
	v_and_b32_e32 v0, 31, v4
	s_mul_i32 s0, s0, s7
	v_add_nc_u32_e32 v4, -1, v9
	s_mul_i32 s0, s0, s1
	v_bfm_b32 v2, v0, 0
	v_add_lshl_u32 v5, v1, s0, 3
	v_and_b32_e32 v1, 31, v1
	v_lshlrev_b64 v[7:8], 2, v[5:6]
	v_sub_nc_u32_e32 v5, 0, v9
	v_lshrrev_b64 v[9:10], v10, exec
	v_sub_nc_u32_e32 v6, 0, v3
	v_add_co_u32 v10, vcc, v7, s2
	v_add_co_ci_u32_e64 v11, null, s3, v8, vcc
	v_mov_b32_e32 v7, v9
	global_store_dwordx4 v[10:11], v[0:3], off
	global_store_dwordx4 v[10:11], v[4:7], off offset:16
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 12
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
	.set k_special.num_vgpr, 12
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
; codeLenInByte = 204
; TotalNumSgprs: 10
; NumVgprs: 12
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 12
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
	v_add_co_u32 v5, vcc, v6, s0
	v_add_co_ci_u32_e64 v6, null, s1, v7, vcc
	v_add_co_u32 v2, vcc, v3, s0
	v_add_co_ci_u32_e64 v3, null, s1, v4, vcc
	v_add_co_u32 v0, vcc, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc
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
		.amdhsa_wavefront_size32 0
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
; VGPRBlocks: 2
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
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	s_mul_i32 s6, s6, s7
	v_add_nc_u32_e32 v1, s6, v0
	s_mulk_i32 s6, 0xa0
	v_mad_u32_u24 v0, 0xa0, v0, s6
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	s_sub_i32 s0, 0, s4
	s_and_b32 s1, s0, 31
	global_load_dword v3, v[3:4], off
	v_mbcnt_hi_u32_b32 v4, -1, v1
	s_xor_b32 s0, s1, 31
	v_and_b32_e32 v5, s1, v4
	v_and_b32_e32 v6, 31, v4
	v_and_b32_e32 v7, 32, v4
	s_not_b32 s1, s1
	v_or_b32_e32 v8, s0, v5
	s_mov_b32 s0, 0
.LBB2_1:                                ; %_L__BB2_1
                                        ; =>This Inner Loop Header: Depth=1
	v_add_nc_u32_e32 v1, s0, v0
	v_mov_b32_e32 v10, v2
	v_mov_b32_e32 v12, v2
	v_mov_b32_e32 v14, v2
	v_mov_b32_e32 v16, v2
	v_add_nc_u32_e32 v9, 40, v1
	v_add_nc_u32_e32 v11, 0x50, v1
	v_lshlrev_b64 v[23:24], 2, v[1:2]
	v_add_nc_u32_e32 v13, 0x78, v1
	v_add_nc_u32_e32 v15, 1, v1
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_mov_b32_e32 v18, v2
	v_add_nc_u32_e32 v17, 41, v1
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_add_co_u32 v23, vcc, v23, s2
	v_mov_b32_e32 v20, v2
	v_add_nc_u32_e32 v19, 0x51, v1
	v_lshlrev_b64 v[15:16], 2, v[15:16]
	v_add_co_ci_u32_e64 v24, null, s3, v24, vcc
	v_add_co_u32 v9, vcc, v9, s2
	v_mov_b32_e32 v22, v2
	v_add_nc_u32_e32 v21, 0x79, v1
	v_lshlrev_b64 v[17:18], 2, v[17:18]
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc
	v_add_co_u32 v11, vcc, v11, s2
	v_mov_b32_e32 v26, v2
	v_add_nc_u32_e32 v25, 2, v1
	v_lshlrev_b64 v[19:20], 2, v[19:20]
	v_add_co_ci_u32_e64 v12, null, s3, v12, vcc
	v_add_co_u32 v13, vcc, v13, s2
	v_lshlrev_b64 v[21:22], 2, v[21:22]
	v_add_co_ci_u32_e64 v14, null, s3, v14, vcc
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_add_co_u32 v17, vcc, v17, s2
	v_lshlrev_b64 v[25:26], 2, v[25:26]
	s_and_b32 s4, s0, 24
	v_add_co_ci_u32_e64 v18, null, s3, v18, vcc
	v_add_co_u32 v19, vcc, v19, s2
	v_subrev_nc_u32_e32 v27, s4, v6
	v_add_co_ci_u32_e64 v20, null, s3, v20, vcc
	v_add_co_u32 v21, vcc, v21, s2
	v_add_co_ci_u32_e64 v22, null, s3, v22, vcc
	v_add_co_u32 v25, vcc, v25, s2
	v_add_co_ci_u32_e64 v26, null, s3, v26, vcc
	v_cmp_lt_i32_e32 vcc, v27, v5
	s_or_b32 s5, s4, 1
	s_or_b32 s6, s4, 6
	s_add_i32 s0, s0, 8
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[23:24], v27, off
	v_mov_b32_e32 v24, v2
	v_add_nc_u32_e32 v23, 42, v1
	v_add_nc_u32_e32 v27, s4, v6
	v_lshlrev_b64 v[23:24], 2, v[23:24]
	v_add_co_u32 v23, vcc, v23, s2
	v_add_co_ci_u32_e64 v24, null, s3, v24, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[9:10], v27, off
	v_mov_b32_e32 v10, v2
	v_add_nc_u32_e32 v9, 0x52, v1
	v_xor_b32_e32 v27, s4, v6
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_add_co_u32 v9, vcc, v9, s2
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[11:12], v27, off
	v_mov_b32_e32 v12, v2
	v_add_nc_u32_e32 v11, 0x7a, v1
	v_and_or_b32 v27, s4, s1, v5
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_add_co_u32 v11, vcc, v11, s2
	v_add_co_ci_u32_e64 v12, null, s3, v12, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[13:14], v27, off
	v_mov_b32_e32 v14, v2
	v_add_nc_u32_e32 v13, 3, v1
	v_subrev_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_add_co_u32 v13, vcc, v13, s2
	v_add_co_ci_u32_e64 v14, null, s3, v14, vcc
	v_cmp_lt_i32_e32 vcc, v27, v5
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v27, off
	v_mov_b32_e32 v16, v2
	v_add_nc_u32_e32 v15, 43, v1
	v_add_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[15:16], 2, v[15:16]
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[17:18], v27, off
	v_mov_b32_e32 v18, v2
	v_add_nc_u32_e32 v17, 0x53, v1
	v_xor_b32_e32 v27, s5, v6
	v_lshlrev_b64 v[17:18], 2, v[17:18]
	v_add_co_u32 v17, vcc, v17, s2
	v_add_co_ci_u32_e64 v18, null, s3, v18, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[19:20], v27, off
	v_mov_b32_e32 v20, v2
	v_add_nc_u32_e32 v19, 0x7b, v1
	v_and_or_b32 v27, s5, s1, v5
	s_or_b32 s5, s4, 2
	v_lshlrev_b64 v[19:20], 2, v[19:20]
	v_add_co_u32 v19, vcc, v19, s2
	v_add_co_ci_u32_e64 v20, null, s3, v20, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[21:22], v27, off
	v_mov_b32_e32 v22, v2
	v_add_nc_u32_e32 v21, 4, v1
	v_subrev_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[21:22], 2, v[21:22]
	v_add_co_u32 v21, vcc, v21, s2
	v_add_co_ci_u32_e64 v22, null, s3, v22, vcc
	v_cmp_lt_i32_e32 vcc, v27, v5
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[25:26], v27, off
	v_mov_b32_e32 v26, v2
	v_add_nc_u32_e32 v25, 44, v1
	v_add_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[25:26], 2, v[25:26]
	v_add_co_u32 v25, vcc, v25, s2
	v_add_co_ci_u32_e64 v26, null, s3, v26, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[23:24], v27, off
	v_mov_b32_e32 v24, v2
	v_add_nc_u32_e32 v23, 0x54, v1
	v_xor_b32_e32 v27, s5, v6
	v_lshlrev_b64 v[23:24], 2, v[23:24]
	v_add_co_u32 v23, vcc, v23, s2
	v_add_co_ci_u32_e64 v24, null, s3, v24, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[9:10], v27, off
	v_mov_b32_e32 v10, v2
	v_add_nc_u32_e32 v9, 0x7c, v1
	v_and_or_b32 v27, s5, s1, v5
	s_or_b32 s5, s4, 3
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_add_co_u32 v9, vcc, v9, s2
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[11:12], v27, off
	v_mov_b32_e32 v12, v2
	v_add_nc_u32_e32 v11, 5, v1
	v_subrev_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_add_co_u32 v11, vcc, v11, s2
	v_add_co_ci_u32_e64 v12, null, s3, v12, vcc
	v_cmp_lt_i32_e32 vcc, v27, v5
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[13:14], v27, off
	v_mov_b32_e32 v14, v2
	v_add_nc_u32_e32 v13, 45, v1
	v_add_nc_u32_e32 v27, s5, v6
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_add_co_u32 v13, vcc, v13, s2
	v_add_co_ci_u32_e64 v14, null, s3, v14, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v4, vcc
	v_and_or_b32 v27, v27, 31, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v27, off
	v_mov_b32_e32 v16, v2
	v_add_nc_u32_e32 v15, 0x55, v1
	v_xor_b32_e32 v27, s5, v6
	v_lshlrev_b64 v[15:16], 2, v[15:16]
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	v_cndmask_b32_e32 v27, v27, v6, vcc
	v_or_b32_e32 v27, v27, v7
	v_lshlrev_b32_e32 v27, 2, v27
	ds_bpermute_b32 v27, v27, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[17:18], v27, off
	v_and_or_b32 v18, s5, s1, v5
	s_or_b32 s5, s4, 4
	v_mov_b32_e32 v17, v2
	v_cmp_gt_u32_e32 vcc, v18, v8
	v_cndmask_b32_e32 v18, v18, v6, vcc
	v_or_b32_e32 v18, v18, v7
	v_lshlrev_b32_e32 v18, 2, v18
	ds_bpermute_b32 v18, v18, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[19:20], v18, off
	v_subrev_nc_u32_e32 v19, s5, v6
	v_add_nc_u32_e32 v20, s5, v6
	v_mov_b32_e32 v18, v2
	v_cmp_lt_i32_e32 vcc, v19, v5
	v_cndmask_b32_e32 v19, v19, v4, vcc
	v_cmp_gt_u32_e32 vcc, v20, v8
	v_and_or_b32 v19, v19, 31, v7
	v_cndmask_b32_e32 v20, v20, v4, vcc
	v_lshlrev_b32_e32 v19, 2, v19
	v_and_or_b32 v20, v20, 31, v7
	ds_bpermute_b32 v19, v19, v3
	v_lshlrev_b32_e32 v20, 2, v20
	ds_bpermute_b32 v20, v20, v3
	s_waitcnt lgkmcnt(1)
	global_store_dword v[21:22], v19, off
	v_xor_b32_e32 v21, s5, v6
	v_mov_b32_e32 v19, v2
	v_mov_b32_e32 v22, v2
	v_cmp_gt_u32_e32 vcc, v21, v8
	s_waitcnt lgkmcnt(0)
	global_store_dword v[25:26], v20, off
	v_mov_b32_e32 v20, v2
	v_and_or_b32 v25, s6, s1, v5
	v_cndmask_b32_e32 v21, v21, v6, vcc
	v_or_b32_e32 v21, v21, v7
	v_lshlrev_b32_e32 v21, 2, v21
	ds_bpermute_b32 v21, v21, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[23:24], v21, off
	v_and_or_b32 v21, s5, s1, v5
	s_or_b32 s5, s4, 5
	v_add_nc_u32_e32 v23, s6, v6
	v_xor_b32_e32 v24, s6, v6
	s_or_b32 s4, s4, 7
	v_cmp_gt_u32_e32 vcc, v21, v8
	v_subrev_nc_u32_e32 v26, s4, v6
	v_add_nc_u32_e32 v27, s4, v6
	v_xor_b32_e32 v28, s4, v6
	s_cmp_lg_u32 s0, 40
	v_cndmask_b32_e32 v21, v21, v6, vcc
	v_or_b32_e32 v21, v21, v7
	v_lshlrev_b32_e32 v21, 2, v21
	ds_bpermute_b32 v21, v21, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[9:10], v21, off
	v_subrev_nc_u32_e32 v9, s5, v6
	v_add_nc_u32_e32 v21, 0x7e, v1
	v_mov_b32_e32 v10, v2
	v_cmp_lt_i32_e32 vcc, v9, v5
	v_cndmask_b32_e32 v9, v9, v4, vcc
	v_and_or_b32 v9, v9, 31, v7
	v_lshlrev_b32_e32 v9, 2, v9
	ds_bpermute_b32 v9, v9, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[11:12], v9, off
	v_add_nc_u32_e32 v9, s5, v6
	v_subrev_nc_u32_e32 v11, s6, v6
	v_mov_b32_e32 v12, v2
	v_cmp_gt_u32_e32 vcc, v9, v8
	v_cndmask_b32_e32 v9, v9, v4, vcc
	v_and_or_b32 v9, v9, 31, v7
	v_lshlrev_b32_e32 v9, 2, v9
	ds_bpermute_b32 v9, v9, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[13:14], v9, off
	v_xor_b32_e32 v9, s5, v6
	v_add_nc_u32_e32 v13, 0x7f, v1
	v_mov_b32_e32 v14, v2
	v_cmp_gt_u32_e32 vcc, v9, v8
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_cndmask_b32_e32 v9, v9, v6, vcc
	v_or_b32_e32 v9, v9, v7
	v_lshlrev_b32_e32 v9, 2, v9
	ds_bpermute_b32 v9, v9, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v9, off
	v_add_nc_u32_e32 v16, 0x7d, v1
	v_and_or_b32 v9, s5, s1, v5
	v_lshlrev_b64 v[15:16], 2, v[16:17]
	v_add_nc_u32_e32 v17, 6, v1
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_cmp_gt_u32_e32 vcc, v9, v8
	v_cndmask_b32_e32 v9, v9, v6, vcc
	v_or_b32_e32 v9, v9, v7
	v_lshlrev_b32_e32 v9, 2, v9
	ds_bpermute_b32 v9, v9, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v9, off
	v_lshlrev_b64 v[15:16], 2, v[17:18]
	v_add_nc_u32_e32 v18, 46, v1
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_cmp_lt_i32_e32 vcc, v11, v5
	v_cndmask_b32_e32 v9, v11, v4, vcc
	v_add_nc_u32_e32 v11, 47, v1
	v_and_or_b32 v9, v9, 31, v7
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_lshlrev_b32_e32 v9, 2, v9
	ds_bpermute_b32 v9, v9, v3
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v9, off
	v_lshlrev_b64 v[15:16], 2, v[18:19]
	v_add_nc_u32_e32 v19, 0x56, v1
	v_add_nc_u32_e32 v9, 7, v1
	v_add_nc_u32_e32 v1, 0x57, v1
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_cmp_gt_u32_e32 vcc, v23, v8
	v_lshlrev_b64 v[17:18], 2, v[19:20]
	v_lshlrev_b64 v[19:20], 2, v[21:22]
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_cndmask_b32_e32 v23, v23, v4, vcc
	v_add_co_u32 v17, vcc, v17, s2
	v_add_co_ci_u32_e64 v18, null, s3, v18, vcc
	v_and_or_b32 v21, v23, 31, v7
	v_add_co_u32 v19, vcc, v19, s2
	v_add_co_ci_u32_e64 v20, null, s3, v20, vcc
	v_lshlrev_b32_e32 v21, 2, v21
	v_add_co_u32 v9, vcc, v9, s2
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc
	ds_bpermute_b32 v21, v21, v3
	v_add_co_u32 v11, vcc, v11, s2
	v_add_co_ci_u32_e64 v12, null, s3, v12, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dword v[15:16], v21, off
	v_lshlrev_b64 v[15:16], 2, v[1:2]
	v_and_or_b32 v1, s4, s1, v5
	v_add_co_u32 v15, vcc, v15, s2
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc
	v_add_co_u32 v13, vcc, v13, s2
	v_add_co_ci_u32_e64 v14, null, s3, v14, vcc
	v_cmp_gt_u32_e32 vcc, v24, v8
	v_cndmask_b32_e32 v21, v24, v6, vcc
	v_cmp_gt_u32_e32 vcc, v25, v8
	v_or_b32_e32 v21, v21, v7
	v_cndmask_b32_e32 v22, v25, v6, vcc
	v_cmp_lt_i32_e32 vcc, v26, v5
	v_lshlrev_b32_e32 v21, 2, v21
	v_or_b32_e32 v22, v22, v7
	v_cndmask_b32_e32 v23, v26, v4, vcc
	v_cmp_gt_u32_e32 vcc, v27, v8
	ds_bpermute_b32 v21, v21, v3
	v_lshlrev_b32_e32 v22, 2, v22
	v_and_or_b32 v23, v23, 31, v7
	v_cndmask_b32_e32 v24, v27, v4, vcc
	v_cmp_gt_u32_e32 vcc, v28, v8
	ds_bpermute_b32 v22, v22, v3
	v_lshlrev_b32_e32 v23, 2, v23
	v_and_or_b32 v24, v24, 31, v7
	v_cndmask_b32_e32 v25, v28, v6, vcc
	v_cmp_gt_u32_e32 vcc, v1, v8
	ds_bpermute_b32 v23, v23, v3
	v_lshlrev_b32_e32 v24, 2, v24
	v_or_b32_e32 v25, v25, v7
	v_cndmask_b32_e32 v1, v1, v6, vcc
	ds_bpermute_b32 v24, v24, v3
	v_lshlrev_b32_e32 v25, 2, v25
	v_or_b32_e32 v1, v1, v7
	ds_bpermute_b32 v25, v25, v3
	v_lshlrev_b32_e32 v1, 2, v1
	ds_bpermute_b32 v1, v1, v3
	s_waitcnt lgkmcnt(5)
	global_store_dword v[17:18], v21, off
	s_waitcnt lgkmcnt(4)
	global_store_dword v[19:20], v22, off
	s_waitcnt lgkmcnt(3)
	global_store_dword v[9:10], v23, off
	s_waitcnt lgkmcnt(2)
	global_store_dword v[11:12], v24, off
	s_waitcnt lgkmcnt(1)
	global_store_dword v[15:16], v25, off
	s_waitcnt lgkmcnt(0)
	global_store_dword v[13:14], v1, off
	s_cbranch_scc1 .LBB2_1
; %bb.2:                                ; %k_shfl_sweep_after334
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 29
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
	.set k_shfl_sweep.num_vgpr, 29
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
; codeLenInByte = 2660
; TotalNumSgprs: 10
; NumVgprs: 29
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 29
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
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s7, v[0:1]
	v_mov_b32_e32 v5, 0
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	v_lshlrev_b32_e32 v4, 2, v4
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v0, vcc, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc
	global_load_dword v0, v[0:1], off
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_mbcnt_hi_u32_b32 v1, -1, v1
	v_and_b32_e32 v2, 31, v1
	v_add_nc_u32_e32 v3, 29, v1
	v_and_or_b32 v7, v1, 16, 15
	v_and_b32_e32 v6, 32, v1
	v_lshlrev_b32_e32 v9, 2, v1
	v_add_nc_u32_e32 v8, 5, v2
	v_cmp_lt_u32_e32 vcc, 2, v2
	v_cndmask_b32_e32 v2, v1, v3, vcc
	v_cmp_gt_u32_e32 vcc, v8, v7
	v_and_b32_e32 v3, 0xfc, v9
	v_and_or_b32 v2, v2, 31, v6
	v_cndmask_b32_e32 v1, v8, v1, vcc
	v_xor_b32_e32 v3, 28, v3
	v_lshlrev_b32_e32 v2, 2, v2
	v_and_or_b32 v1, v1, 31, v6
	v_and_or_b32 v6, s4, 31, v6
	v_lshlrev_b32_e32 v1, 2, v1
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt vmcnt(0)
	v_and_or_b32 v0, 0x7fffff, v0, 0.5
	v_add_f32_e32 v0, 0x3e800000, v0
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v0
	v_cndmask_b32_e32 v7, 0x7fffffff, v0, vcc
	v_add_co_u32 v4, vcc, v4, s2
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc
	ds_bpermute_b32 v0, v2, v7
	ds_bpermute_b32 v1, v1, v7
	ds_bpermute_b32 v2, v3, v7
	ds_bpermute_b32 v3, v6, v7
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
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
.Lfunc_end3:
	.size	k_shfl_f32, .Lfunc_end3-k_shfl_f32
                                        ; -- End function
	.set k_shfl_f32.num_vgpr, 10
	.set k_shfl_f32.num_agpr, 0
	.set k_shfl_f32.numbered_sgpr, 8
	.set k_shfl_f32.num_named_barrier, 0
	.set k_shfl_f32.private_seg_size, 0
	.set k_shfl_f32.uses_vcc, 1
	.set k_shfl_f32.uses_flat_scratch, 0
	.set k_shfl_f32.has_dyn_sized_stack, 0
	.set k_shfl_f32.has_recursion, 0
	.set k_shfl_f32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 308
; TotalNumSgprs: 10
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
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
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.globl	k_warp_reduce                   ; -- Begin function k_warp_reduce
	.p2align	8
	.type	k_warp_reduce,@function
k_warp_reduce:                          ; @k_warp_reduce
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 1, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v2, vcc, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc
	s_mov_b32 s0, 0x3e000000
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_or_b32_e32 v5, 16, v3
	v_and_b32_e32 v6, 32, v3
	v_and_b32_e32 v8, 31, v3
	v_add_nc_u32_e32 v9, 8, v3
	v_add_nc_u32_e32 v10, 4, v3
	v_and_or_b32 v5, v5, 31, v6
	v_lshlrev_b32_e32 v5, 2, v5
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v4, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	v_fmaak_f32 v4, s0, v4, 0xc5800000
	v_and_b32_e32 v7, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v7
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc
	v_cmp_gt_u32_e32 vcc, 24, v8
	ds_bpermute_b32 v7, v5, v4
	v_cndmask_b32_e32 v9, v3, v9, vcc
	ds_bpermute_b32 v5, v5, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v7, v4
	v_and_or_b32 v7, v9, 31, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v5, v2
	v_and_b32_e32 v9, 0x7fffffff, v4
	v_lshlrev_b32_e32 v7, 2, v7
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v9
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc
	v_cmp_gt_u32_e32 vcc, 28, v8
	ds_bpermute_b32 v9, v7, v4
	v_cndmask_b32_e32 v10, v3, v10, vcc
	ds_bpermute_b32 v7, v7, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v9, v4
	v_and_or_b32 v9, v10, 31, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v7, v2
	v_and_b32_e32 v10, 0x7fffffff, v4
	v_lshlrev_b32_e32 v9, 2, v9
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v10
	v_add_nc_u32_e32 v10, 2, v3
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc
	v_cmp_gt_u32_e32 vcc, 30, v8
	ds_bpermute_b32 v5, v9, v4
	v_cndmask_b32_e32 v10, v3, v10, vcc
	ds_bpermute_b32 v9, v9, v2
	v_add_nc_u32_e32 v3, 1, v3
	v_and_b32_e32 v3, 31, v3
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v5, v4
	v_and_or_b32 v5, v10, 31, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v9, v2
	v_and_b32_e32 v7, 0x7fffffff, v4
	v_lshlrev_b32_e32 v5, 2, v5
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v7
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc
	v_cmp_ne_u32_e32 vcc, 31, v8
	ds_bpermute_b32 v7, v5, v4
	v_cndmask_b32_e32 v3, 31, v3, vcc
	ds_bpermute_b32 v5, v5, v2
	v_or_b32_e32 v3, v3, v6
	v_lshlrev_b32_e32 v3, 2, v3
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v7, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v5, v2
	v_and_b32_e32 v6, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v6
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc
	ds_bpermute_b32 v6, v3, v4
	ds_bpermute_b32 v3, v3, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v6, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v3, v2
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v5
	v_cndmask_b32_e32 v3, 0x7fffffff, v4, vcc
	v_add_co_u32 v0, vcc, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end4:
	.size	k_warp_reduce, .Lfunc_end4-k_warp_reduce
                                        ; -- End function
	.set k_warp_reduce.num_vgpr, 11
	.set k_warp_reduce.num_agpr, 0
	.set k_warp_reduce.numbered_sgpr, 8
	.set k_warp_reduce.num_named_barrier, 0
	.set k_warp_reduce.private_seg_size, 0
	.set k_warp_reduce.uses_vcc, 1
	.set k_warp_reduce.uses_flat_scratch, 0
	.set k_warp_reduce.has_dyn_sized_stack, 0
	.set k_warp_reduce.has_recursion, 0
	.set k_warp_reduce.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 584
; TotalNumSgprs: 10
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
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
	.globl	k_warp_butterfly                ; -- Begin function k_warp_butterfly
	.p2align	8
	.type	k_warp_butterfly,@function
k_warp_butterfly:                       ; @k_warp_butterfly
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshlrev_b32_e32 v0, 1, v0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_u32 v2, vcc, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc
	v_add_co_u32 v0, vcc, v0, s2
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0xfc, v3
	v_xor_b32_e32 v4, 64, v3
	v_xor_b32_e32 v5, 32, v3
	v_xor_b32_e32 v7, 16, v3
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v4, v4, v2
	s_waitcnt lgkmcnt(0)
	v_max_u32_e32 v6, v4, v2
	v_add_nc_u32_e32 v2, v4, v2
	ds_bpermute_b32 v4, v5, v6
	ds_bpermute_b32 v5, v5, v2
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v4, v4, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v5, v2
	ds_bpermute_b32 v5, v7, v4
	ds_bpermute_b32 v6, v7, v2
	v_xor_b32_e32 v7, 8, v3
	v_xor_b32_e32 v3, 4, v3
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v4, v5, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v6, v2
	ds_bpermute_b32 v5, v7, v4
	ds_bpermute_b32 v6, v7, v2
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v4, v5, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v5, v6, v2
	ds_bpermute_b32 v2, v3, v4
	ds_bpermute_b32 v3, v3, v5
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v2, v2, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v3, v5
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end5:
	.size	k_warp_butterfly, .Lfunc_end5-k_warp_butterfly
                                        ; -- End function
	.set k_warp_butterfly.num_vgpr, 8
	.set k_warp_butterfly.num_agpr, 0
	.set k_warp_butterfly.numbered_sgpr, 8
	.set k_warp_butterfly.num_named_barrier, 0
	.set k_warp_butterfly.private_seg_size, 0
	.set k_warp_butterfly.uses_vcc, 1
	.set k_warp_butterfly.uses_flat_scratch, 0
	.set k_warp_butterfly.has_dyn_sized_stack, 0
	.set k_warp_butterfly.has_recursion, 0
	.set k_warp_butterfly.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 316
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_warp_scan                     ; -- Begin function k_warp_scan
	.p2align	8
	.type	k_warp_scan,@function
k_warp_scan:                            ; @k_warp_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	s_mov_b32 s0, 0x3e000000
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshlrev_b32_e32 v1, 2, v1
	v_add_co_u32 v3, vcc, v3, s8
	v_add_co_ci_u32_e64 v4, null, s9, v4, vcc
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_mbcnt_hi_u32_b32 v4, -1, v4
	v_and_b32_e32 v5, 31, v4
	v_and_b32_e32 v7, 32, v4
	v_add_nc_u32_e32 v11, 30, v4
	v_sub_nc_u32_e64 v8, v5, 1 clamp
	v_or_b32_e32 v8, v8, v7
	v_lshlrev_b32_e32 v8, 2, v8
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v6, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	ds_bpermute_b32 v10, v8, v3
	v_fmaak_f32 v6, s0, v6, 0xc5800000
	v_and_b32_e32 v9, 0x7fffffff, v6
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v9
	v_cndmask_b32_e32 v6, 0x7fffffff, v6, vcc
	v_cmp_lt_u32_e32 vcc, 1, v5
	ds_bpermute_b32 v9, v8, v6
	v_cndmask_b32_e32 v11, v4, v11, vcc
	v_cmp_eq_u32_e32 vcc, 0, v0
	v_and_or_b32 v11, v11, 31, v7
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v10, v10, 0, vcc
	v_lshlrev_b32_e32 v11, 2, v11
	v_add_nc_u32_e32 v3, v10, v3
	ds_bpermute_b32 v10, v11, v3
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v9, v9, v6
	v_and_b32_e32 v12, 0x7fffffff, v9
	v_cmp_gt_u32_e64 s[0:1], 0x7f800001, v12
	v_cndmask_b32_e64 v9, 0x7fffffff, v9, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 3, v5
	v_cndmask_b32_e32 v6, v9, v6, vcc
	ds_bpermute_b32 v9, v11, v6
	v_add_nc_u32_e32 v11, 28, v4
	v_cndmask_b32_e64 v11, v4, v11, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 1, v0
	v_and_or_b32 v11, v11, 31, v7
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v10, 0, v10, s[0:1]
	v_lshlrev_b32_e32 v11, 2, v11
	v_add_nc_u32_e32 v3, v10, v3
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v9, v6, v9
	ds_bpermute_b32 v10, v11, v3
	v_and_b32_e32 v12, 0x7fffffff, v9
	v_cmp_gt_u32_e64 s[2:3], 0x7f800001, v12
	v_cndmask_b32_e64 v9, 0x7fffffff, v9, s[2:3]
	v_cndmask_b32_e64 v6, v6, v9, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 7, v5
	ds_bpermute_b32 v9, v11, v6
	v_add_nc_u32_e32 v11, 24, v4
	v_cndmask_b32_e64 v5, v4, v11, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 3, v0
	v_and_or_b32 v5, v5, 31, v7
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v10, 0, v10, s[0:1]
	v_lshlrev_b32_e32 v5, 2, v5
	v_add_nc_u32_e32 v3, v10, v3
	v_and_b32_e32 v10, 16, v4
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v9, v6, v9
	v_add_nc_u32_e32 v4, v10, v4
	v_and_b32_e32 v11, 0x7fffffff, v9
	v_and_or_b32 v4, v4, 31, v7
	v_cmp_gt_u32_e64 s[2:3], 0x7f800001, v11
	v_lshlrev_b32_e32 v4, 2, v4
	v_cndmask_b32_e64 v9, 0x7fffffff, v9, s[2:3]
	v_cndmask_b32_e64 v6, v6, v9, s[0:1]
	ds_bpermute_b32 v9, v5, v3
	v_cmp_lt_u32_e64 s[0:1], 7, v0
	ds_bpermute_b32 v5, v5, v6
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v9, 0, v9, s[0:1]
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v5, v6, v5
	v_add_nc_u32_e32 v3, v9, v3
	v_and_b32_e32 v9, 0x7fffffff, v5
	ds_bpermute_b32 v10, v4, v3
	v_cmp_gt_u32_e64 s[2:3], 0x7f800001, v9
	v_cndmask_b32_e64 v5, 0x7fffffff, v5, s[2:3]
	v_cndmask_b32_e64 v6, v6, v5, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 15, v0
	ds_bpermute_b32 v4, v4, v6
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v0, 0, v10, s[0:1]
	v_add_nc_u32_e32 v0, v0, v3
	v_lshlrev_b32_e32 v3, 2, v7
	ds_bpermute_b32 v8, v8, v0
	ds_bpermute_b32 v3, v3, v0 offset:124
	s_waitcnt lgkmcnt(2)
	v_add_f32_e32 v4, v6, v4
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_cmp_gt_u32_e64 s[2:3], 0x7f800001, v5
	v_cndmask_b32_e64 v7, 0x7fffffff, v4, s[2:3]
	v_lshlrev_b64 v[4:5], 2, v[1:2]
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v2, v8, 0, vcc
	v_cndmask_b32_e64 v1, v6, v7, s[0:1]
	v_add_co_u32 v4, vcc, v4, s10
	v_add_co_ci_u32_e64 v5, null, s11, v5, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[4:5], v[0:3], off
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end6:
	.size	k_warp_scan, .Lfunc_end6-k_warp_scan
                                        ; -- End function
	.set k_warp_scan.num_vgpr, 13
	.set k_warp_scan.num_agpr, 0
	.set k_warp_scan.numbered_sgpr, 12
	.set k_warp_scan.num_named_barrier, 0
	.set k_warp_scan.private_seg_size, 0
	.set k_warp_scan.uses_vcc, 1
	.set k_warp_scan.uses_flat_scratch, 0
	.set k_warp_scan.has_dyn_sized_stack, 0
	.set k_warp_scan.has_recursion, 0
	.set k_warp_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 788
; TotalNumSgprs: 14
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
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
	.globl	k_compact_warp                  ; -- Begin function k_compact_warp
	.p2align	8
	.type	k_compact_warp,@function
k_compact_warp:                         ; @k_compact_warp
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	v_mbcnt_lo_u32_b32 v6, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s7, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshrrev_b32_e32 v1, 5, v1
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	global_load_dword v5, v[3:4], off
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, 0x24924925, v5
	v_sub_nc_u32_e32 v4, v5, v3
	v_lshrrev_b32_e32 v4, 1, v4
	v_add_nc_u32_e32 v3, v4, v3
	v_lshrrev_b32_e32 v3, 2, v3
	v_mad_u64_u32 v[3:4], null, v3, -7, v[5:6]
	v_mbcnt_hi_u32_b32 v6, -1, v6
	v_cmp_gt_u32_e32 vcc, s4, v3
	v_and_b32_e32 v3, 32, v6
	v_lshrrev_b64 v[3:4], v3, vcc
	v_lshl_add_u32 v4, v1, 5, v1
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB7_2
; %bb.1:                                ; %k_compact_warp_after661
	v_and_b32_e32 v1, 31, v6
	v_bfe_u32 v1, v3, 0, v1
	v_bcnt_u32_b32 v1, v1, 0
	v_add3_u32 v1, v4, v1, 1
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v1, vcc, v1, s2
	v_add_co_ci_u32_e64 v2, null, s3, v2, vcc
	global_store_dword v[1:2], v5, off
.LBB7_2:                                ; %_L__BB7_2
	s_or_b64 exec, exec, s[0:1]
	v_and_b32_e32 v0, 31, v0
	s_mov_b64 s[0:1], exec
	v_cmpx_eq_u32_e32 0, v0
	s_cbranch_execz .LBB7_4
; %bb.3:                                ; %k_compact_warp_after674
	v_mov_b32_e32 v5, 0
	v_bcnt_u32_b32 v2, v3, 0
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	v_add_co_u32 v0, vcc, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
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
		.amdhsa_wavefront_size32 0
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
; codeLenInByte = 304
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	v_mbcnt_lo_u32_b32 v5, -1, 0
	v_and_b32_e32 v7, 31, v0
	v_lshrrev_b32_e32 v6, 5, v0
	v_mbcnt_hi_u32_b32 v5, -1, v5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s12, s7, 0xffff
	s_mul_i32 s7, s6, s12
	v_add_nc_u32_e32 v1, s7, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	global_load_dword v1, v[3:4], off
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, 0xcccccccd, v1
	v_lshrrev_b32_e32 v3, 2, v3
	v_mad_u64_u32 v[3:4], null, v3, -5, v[1:2]
	v_cmp_gt_u32_e32 vcc, s4, v3
	v_and_b32_e32 v3, 32, v5
	s_mov_b64 s[4:5], exec
	v_lshrrev_b64 v[3:4], v3, vcc
	v_cmpx_eq_u32_e32 0, v7
; %bb.1:                                ; %k_compact_block_after724
	v_lshlrev_b32_e32 v4, 2, v6
	v_bcnt_u32_b32 v7, v3, 0
	ds_write_b32 v4, v7
; %bb.2:                                ; %_L__BB8_2
	s_or_b64 exec, exec, s[4:5]
	s_mov_b64 s[4:5], exec
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	v_cmpx_lt_u32_e32 31, v0
	s_cbranch_execz .LBB8_12
; %bb.3:                                ; %k_compact_block_after736
	v_add_nc_u32_e32 v4, -1, v6
	v_mov_b32_e32 v2, 0
	v_cmp_lt_u32_e64 s[0:1], 2, v4
	v_mov_b32_e32 v4, 0
	s_and_saveexec_b64 s[8:9], s[0:1]
	s_cbranch_execz .LBB8_7
; %bb.4:                                ; %k_compact_block_after743
	v_and_b32_e32 v4, 28, v6
	v_mov_b32_e32 v2, 0
	s_mov_b32 s13, 0
	s_mov_b64 s[10:11], 0
	v_sub_nc_u32_e32 v6, 0, v4
.LBB8_5:                                ; %_L__BB8_5
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v9, s13
	v_add_nc_u32_e32 v6, 4, v6
	s_add_i32 s13, s13, 16
	ds_read2_b32 v[7:8], v9 offset1:1
	ds_read2_b32 v[9:10], v9 offset0:2 offset1:3
	v_cmp_eq_u32_e64 s[0:1], 0, v6
	s_or_b64 s[10:11], s[0:1], s[10:11]
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v7, v2
	v_add_nc_u32_e32 v2, v2, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v2, v9
	v_add_nc_u32_e32 v2, v2, v10
	s_andn2_b64 exec, exec, s[10:11]
	s_cbranch_execnz .LBB8_5
; %bb.6:                                ; %_L__BB8_6.loopexit
	s_or_b64 exec, exec, s[10:11]
	v_lshlrev_b32_e32 v4, 2, v4
.LBB8_7:                                ; %Flow5
	s_or_b64 exec, exec, s[8:9]
	v_bfe_u32 v6, v0, 5, 2
	s_mov_b64 s[8:9], exec
	v_cmpx_ne_u32_e32 0, v6
	s_cbranch_execz .LBB8_11
; %bb.8:                                ; %k_compact_block_after766
	s_mov_b64 s[10:11], 0
.LBB8_9:                                ; %_L__BB8_8
                                        ; =>This Inner Loop Header: Depth=1
	ds_read_b32 v7, v4
	v_add_nc_u32_e32 v6, -1, v6
	v_add_nc_u32_e32 v4, 4, v4
	v_cmp_eq_u32_e64 s[0:1], 0, v6
	s_or_b64 s[10:11], s[0:1], s[10:11]
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v7, v2
	s_andn2_b64 exec, exec, s[10:11]
	s_cbranch_execnz .LBB8_9
; %bb.10:                               ; %Flow
	s_or_b64 exec, exec, s[10:11]
.LBB8_11:                               ; %Flow4
	s_or_b64 exec, exec, s[8:9]
.LBB8_12:                               ; %Flow6
	s_or_b64 exec, exec, s[4:5]
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB8_14
; %bb.13:                               ; %k_compact_block_after786
	v_and_b32_e32 v4, 31, v5
	s_add_i32 s4, s7, s6
	v_mov_b32_e32 v5, 0
	s_add_i32 s4, s4, 1
	v_bfe_u32 v4, v3, 0, v4
	v_bcnt_u32_b32 v4, v4, 0
	v_add3_u32 v4, s4, v4, v2
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v4, vcc, v4, s2
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc
	global_store_dword v[4:5], v1, off
.LBB8_14:                               ; %_L__BB8_11
	s_or_b64 exec, exec, s[0:1]
	s_add_i32 s12, s12, -1
	s_mov_b64 s[0:1], exec
	v_cmpx_eq_u32_e64 s12, v0
	s_cbranch_execz .LBB8_16
; %bb.15:                               ; %k_compact_block_after801
	s_add_i32 s0, s7, s6
	s_mov_b32 s1, 0
	v_bcnt_u32_b32 v0, v3, v2
	s_lshl_b64 s[0:1], s[0:1], 2
	v_mov_b32_e32 v1, 0
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, s3
	global_store_dword v1, v0, s[0:1]
.LBB8_16:                               ; %_L__BB8_13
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 11
		.amdhsa_next_free_sgpr 14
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
	.set k_compact_block.num_vgpr, 11
	.set k_compact_block.num_agpr, 0
	.set k_compact_block.numbered_sgpr, 14
	.set k_compact_block.num_named_barrier, 0
	.set k_compact_block.private_seg_size, 0
	.set k_compact_block.uses_vcc, 1
	.set k_compact_block.uses_flat_scratch, 0
	.set k_compact_block.has_dyn_sized_stack, 0
	.set k_compact_block.has_recursion, 0
	.set k_compact_block.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 572
; TotalNumSgprs: 16
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 128 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 16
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
	v_add_co_u32 v2, vcc, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_and_b32_e32 v4, 32, v3
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v2, 0x9e3779b1, v2
	v_cmp_lt_u32_sdwa s[0:1], v2, s4 src0_sel:BYTE_3 src1_sel:DWORD
	v_lshrrev_b64 v[2:3], v4, exec
	v_lshrrev_b64 v[3:4], v4, s[0:1]
	v_cmp_eq_u32_e32 vcc, v3, v2
	v_cndmask_b32_e64 v4, 0, 1, vcc
	v_cmp_eq_u32_e32 vcc, 0, v3
	v_cndmask_b32_e64 v5, 2, 0, vcc
	v_cmp_eq_u32_e32 vcc, -1, v2
	v_or_b32_e32 v4, v5, v4
	v_cndmask_b32_e64 v2, 0, 8, vcc
	v_cmp_eq_u32_e32 vcc, -1, v3
	v_cndmask_b32_e64 v6, 0, 4, vcc
	v_add_co_u32 v0, vcc, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
	v_or3_b32 v2, v4, v6, v2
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end9:
	.size	k_vote, .Lfunc_end9-k_vote
                                        ; -- End function
	.set k_vote.num_vgpr, 7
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
; codeLenInByte = 244
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_vote_half                     ; -- Begin function k_vote_half
	.p2align	8
	.type	k_vote_half,@function
k_vote_half:                            ; @k_vote_half
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_load_dword s4, s[4:5], 0x14
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s7, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 16, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshl_add_u32 v1, v1, 1, v1
	v_lshlrev_b64 v[6:7], 2, v[1:2]
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	v_cmp_eq_u32_e32 vcc, 0, v0
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_mbcnt_hi_u32_b32 v4, -1, v4
	v_and_b32_e32 v8, 32, v4
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v5, 0x9e3779b1, v3
	v_mov_b32_e32 v3, 0xffff
	v_cndmask_b32_e32 v10, 0xffff0000, v3, vcc
	v_lshrrev_b64 v[3:4], v8, exec
	v_cmp_lt_u32_sdwa s[0:1], v5, s4 src0_sel:BYTE_3 src1_sel:DWORD
	v_mov_b32_e32 v5, v2
	v_add_nc_u32_e32 v4, 1, v1
	v_add_nc_u32_e32 v1, 2, v1
	v_lshrrev_b64 v[8:9], v8, s[0:1]
	v_and_b32_e32 v9, v10, v3
	v_lshlrev_b64 v[3:4], 2, v[4:5]
	v_add_co_u32 v5, vcc, v6, s2
	v_add_co_ci_u32_e64 v6, null, s3, v7, vcc
	v_and_b32_e32 v10, v10, v8
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	v_cmp_eq_u32_e32 vcc, v10, v9
	v_cndmask_b32_e64 v7, 0, 1, vcc
	v_cmp_eq_u32_e32 vcc, 0, v10
	v_cndmask_b32_e64 v9, 2, 0, vcc
	v_add_co_u32 v2, vcc, v3, s2
	v_add_co_ci_u32_e64 v3, null, s3, v4, vcc
	v_or_b32_e32 v4, v9, v7
	v_add_co_u32 v0, vcc, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
	global_store_dword v[5:6], v4, off
	global_store_dword v[2:3], v10, off
	global_store_dword v[0:1], v8, off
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end10:
	.size	k_vote_half, .Lfunc_end10-k_vote_half
                                        ; -- End function
	.set k_vote_half.num_vgpr, 11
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
; codeLenInByte = 324
; TotalNumSgprs: 10
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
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
	.globl	k_div_a                         ; -- Begin function k_div_a
	.p2align	8
	.type	k_div_a,@function
k_div_a:                                ; @k_div_a
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 1, v0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	v_cmp_eq_u32_e32 vcc, 1, v0
	global_load_dword v4, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v5, -1, v3
                                        ; implicit-def: $vgpr3
	v_and_b32_e32 v0, 32, v5
	v_and_b32_e32 v6, 30, v5
	s_and_saveexec_b64 s[0:1], vcc
	s_xor_b64 s[0:1], exec, s[0:1]
	s_cbranch_execz .LBB11_2
; %bb.1:                                ; %_L__BB11_2
	v_add_nc_u32_e32 v3, 2, v5
	v_cmp_eq_u32_e32 vcc, 30, v6
                                        ; implicit-def: $vgpr6
	v_cndmask_b32_e32 v3, v3, v5, vcc
	v_lshlrev_b32_e32 v5, 2, v5
	v_and_or_b32 v0, v3, 31, v0
	v_and_b32_e32 v3, 0xfc, v5
                                        ; implicit-def: $vgpr5
	v_lshlrev_b32_e32 v0, 2, v0
	v_xor_b32_e32 v3, 16, v3
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4
	ds_bpermute_b32 v3, v3, v4
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v3, 3, v[0:1]
                                        ; implicit-def: $vgpr0
                                        ; implicit-def: $vgpr4
.LBB11_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
	s_cbranch_execz .LBB11_4
; %bb.3:                                ; %_L__BB11_1
	v_add_nc_u32_e32 v3, 30, v5
	v_cmp_eq_u32_e32 vcc, 0, v6
	v_cndmask_b32_e32 v3, v3, v5, vcc
	v_and_or_b32 v3, v3, 31, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_lshlrev_b32_e32 v3, 2, v3
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4 offset:24
	ds_bpermute_b32 v3, v3, v4
	s_waitcnt lgkmcnt(1)
	v_lshl_add_u32 v0, v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_xad_u32 v3, 0x5a5a5a5a, v3, v0
.LBB11_4:                               ; %_L__BB11_3
	s_or_b64 exec, exec, s[0:1]
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end11:
	.size	k_div_a, .Lfunc_end11-k_div_a
                                        ; -- End function
	.set k_div_a.num_vgpr, 7
	.set k_div_a.num_agpr, 0
	.set k_div_a.numbered_sgpr, 8
	.set k_div_a.num_named_barrier, 0
	.set k_div_a.private_seg_size, 0
	.set k_div_a.uses_vcc, 1
	.set k_div_a.uses_flat_scratch, 0
	.set k_div_a.has_dyn_sized_stack, 0
	.set k_div_a.has_recursion, 0
	.set k_div_a.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 308
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_div_b                         ; -- Begin function k_div_b
	.p2align	8
	.type	k_div_b,@function
k_div_b:                                ; @k_div_b
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_and_b32_e32 v5, 16, v0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	v_cmp_ne_u32_e32 vcc, 0, v5
                                        ; implicit-def: $vgpr5
	global_load_dword v4, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v6, -1, v3
	v_and_b32_e32 v3, 32, v6
	s_and_saveexec_b64 s[0:1], vcc
	s_xor_b64 s[0:1], exec, s[0:1]
	s_cbranch_execz .LBB12_2
; %bb.1:                                ; %_L__BB12_1
	v_lshrrev_b64 v[5:6], v3, exec
                                        ; implicit-def: $vgpr3
                                        ; implicit-def: $vgpr6
	v_bcnt_u32_b32 v0, v5, 0
	s_waitcnt vmcnt(0)
	v_and_or_b32 v5, 0xff00, v4, v0
                                        ; implicit-def: $vgpr4
                                        ; implicit-def: $vgpr0
.LBB12_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
	s_cbranch_execz .LBB12_6
; %bb.3:                                ; %_L__BB12_2
	v_lshlrev_b32_e32 v5, 2, v6
	v_and_b32_e32 v7, 3, v0
	s_mov_b64 s[4:5], exec
	s_mov_b64 s[6:7], exec
	v_and_b32_e32 v5, 0xfc, v5
	v_xor_b32_e32 v6, 4, v5
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v6, v6, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v6, v4
	v_cmpx_eq_u32_e32 0, v7
	s_cbranch_execz .LBB12_5
; %bb.4:                                ; %k_div_b_after1020
	v_xor_b32_e32 v4, 16, v5
	ds_bpermute_b32 v4, v4, v0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v4, v0
	v_xor_b32_e32 v4, 32, v5
	ds_bpermute_b32 v4, v4, v0
	s_waitcnt lgkmcnt(0)
	v_mul_lo_u32 v4, v4, 7
	v_xor_b32_e32 v0, v4, v0
.LBB12_5:                               ; %_L__BB12_4
	s_or_b64 exec, exec, s[6:7]
	v_lshrrev_b64 v[3:4], v3, s[4:5]
	v_bcnt_u32_b32 v3, v3, 0
	v_lshl_add_u32 v5, v3, 16, v0
.LBB12_6:                               ; %Flow4
	s_or_b64 exec, exec, s[0:1]
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
	global_store_dword v[0:1], v5, off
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end12:
	.size	k_div_b, .Lfunc_end12-k_div_b
                                        ; -- End function
	.set k_div_b.num_vgpr, 8
	.set k_div_b.num_agpr, 0
	.set k_div_b.numbered_sgpr, 8
	.set k_div_b.num_named_barrier, 0
	.set k_div_b.private_seg_size, 0
	.set k_div_b.uses_vcc, 1
	.set k_div_b.uses_flat_scratch, 0
	.set k_div_b.has_dyn_sized_stack, 0
	.set k_div_b.has_recursion, 0
	.set k_div_b.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 320
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_div_ub                        ; -- Begin function k_div_ub
	.p2align	8
	.type	k_div_ub,@function
k_div_ub:                               ; @k_div_ub
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_and_b32_e32 v5, 28, v0
	v_cmp_gt_u32_e32 vcc, 20, v5
                                        ; implicit-def: $vgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[3:4], null, s6, s4, v[0:1]
	v_mov_b32_e32 v4, 0
	v_lshlrev_b64 v[1:2], 2, v[3:4]
	s_and_saveexec_b64 s[4:5], vcc
	s_xor_b64 s[4:5], exec, s[4:5]
	s_cbranch_execz .LBB13_2
; %bb.1:                                ; %k_div_ub_after1078
	v_lshlrev_b64 v[1:2], 2, v[3:4]
	v_and_b32_e32 v0, 31, v0
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_mbcnt_hi_u32_b32 v4, -1, v4
	v_and_or_b32 v0, v4, 32, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_xor_b32_e32 v0, 64, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v0, v3
.LBB13_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[4:5]
	s_cbranch_execz .LBB13_4
; %bb.3:                                ; %entry._L__BB13_2_crit_edge
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v5, 0
.LBB13_4:                               ; %_L__BB13_2
	s_or_b64 exec, exec, s[0:1]
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 6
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
	.set k_div_ub.num_vgpr, 6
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
; codeLenInByte = 204
; TotalNumSgprs: 10
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 6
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
	v_mbcnt_lo_u32_b32 v3, -1, 0
	s_mov_b32 s10, 0
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_and_b32_e32 v3, 32, v3
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	s_mov_b64 s[4:5], 0
                                        ; implicit-def: $sgpr6_sgpr7
	v_lshlrev_b64 v[1:2], 2, v[0:1]
	v_add_co_u32 v1, vcc, v1, s0
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc
	global_load_dword v4, v[1:2], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v1, 8, v4
	v_mul_hi_u32 v2, 0xcccccccd, v1
	v_lshrrev_b32_e32 v2, 2, v2
	v_mad_i32_i24 v2, v2, -5, v1
	s_inst_prefetch 0x1
	s_branch .LBB14_2
	.p2align	6
.LBB14_1:                               ; %Flow
                                        ;   in Loop: Header=BB14_2 Depth=1
	s_or_b64 exec, exec, s[8:9]
	s_and_b64 s[0:1], exec, s[6:7]
	s_or_b64 s[4:5], s[0:1], s[4:5]
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execz .LBB14_4
.LBB14_2:                               ; %_L__BB14_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v1, v4
	v_cmp_lt_u32_e32 vcc, s10, v2
	s_or_b64 s[6:7], s[6:7], exec
	s_mov_b64 s[8:9], exec
                                        ; implicit-def: $vgpr4
	v_cmpx_ne_u32_e64 s10, v2
	s_cbranch_execz .LBB14_1
; %bb.3:                                ; %_L__BB14_3
                                        ;   in Loop: Header=BB14_2 Depth=1
	v_lshrrev_b64 v[4:5], v3, vcc
	v_mul_lo_u32 v6, v1, 31
	s_add_i32 s10, s10, 1
	s_andn2_b64 s[6:7], s[6:7], exec
	v_ffbl_b32_e32 v5, v4
	v_bcnt_u32_b32 v4, v4, 0
	v_min_u32_e32 v5, 32, v5
	v_and_or_b32 v5, v5, 31, v3
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v5, v5, v1
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v4, v5, v6, v4
	s_branch .LBB14_1
.LBB14_4:                               ; %k_div_c_after1148
	s_inst_prefetch 0x2
	s_or_b64 exec, exec, s[4:5]
	v_lshlrev_b32_e32 v3, 1, v0
	v_mov_b32_e32 v4, 0
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_co_u32 v3, vcc, v3, s2
	v_add_co_ci_u32_e64 v4, null, s3, v4, vcc
	global_store_dwordx2 v[3:4], v[1:2], off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 11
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
	.set k_div_c.num_vgpr, 7
	.set k_div_c.num_agpr, 0
	.set k_div_c.numbered_sgpr, 11
	.set k_div_c.num_named_barrier, 0
	.set k_div_c.private_seg_size, 0
	.set k_div_c.uses_vcc, 1
	.set k_div_c.uses_flat_scratch, 0
	.set k_div_c.has_dyn_sized_stack, 0
	.set k_div_c.has_recursion, 0
	.set k_div_c.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 368
; TotalNumSgprs: 13
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 13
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
	.globl	k_div_exit                      ; -- Begin function k_div_exit
	.p2align	8
	.type	k_div_exit,@function
k_div_exit:                             ; @k_div_exit
; %bb.0:                                ; %entry
	s_load_dword s0, s[4:5], 0x14
	v_and_b32_e32 v1, 31, v0
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_u32_e32 vcc, s0, v1
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB15_2
; %bb.1:                                ; %k_div_exit_after1177
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s4, v[0:1]
	v_mov_b32_e32 v5, 0
	v_lshlrev_b64 v[0:1], 2, v[4:5]
	v_lshlrev_b32_e32 v4, 2, v4
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_add_co_u32 v0, vcc, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc
	global_load_dword v0, v[0:1], off
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_mbcnt_hi_u32_b32 v1, -1, v1
	v_and_b32_e32 v6, 32, v1
	v_lshlrev_b32_e32 v7, 2, v6
	v_lshrrev_b64 v[2:3], v6, exec
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v1, 3, v0
	ds_bpermute_b32 v3, v7, v0
	v_cmp_ne_u32_e32 vcc, 0, v1
	v_cmp_eq_u32_e64 s[0:1], 0, v1
	v_lshrrev_b64 v[0:1], v6, vcc
	v_lshrrev_b64 v[6:7], v6, s[0:1]
	v_mov_b32_e32 v1, v2
	v_cmp_eq_u32_e32 vcc, v0, v2
	v_cndmask_b32_e64 v7, 0, 1, vcc
	v_cmp_eq_u32_e32 vcc, 0, v6
	v_cndmask_b32_e64 v6, 2, 0, vcc
	v_add_co_u32 v4, vcc, v4, s2
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc
	v_or_b32_e32 v2, v6, v7
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[4:5], v[0:3], off
.LBB15_2:                               ; %_L__BB15_2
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end15:
	.size	k_div_exit, .Lfunc_end15-k_div_exit
                                        ; -- End function
	.set k_div_exit.num_vgpr, 8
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
; codeLenInByte = 256
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_match                         ; -- Begin function k_match
	.p2align	8
	.type	k_match,@function
k_match:                                ; @k_match
; %bb.0:                                ; %entry
	s_clause 0x2
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[88:91], s[4:5], 0x0
	s_load_dword s20, s[4:5], 0x14
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_cvt_f32_u32_e32 v6, s20
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	v_mov_b32_e32 v1, 0
	s_sub_i32 s0, 0, s20
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_lshl_add_u32 v0, v0, 1, v0
	v_add_co_u32 v2, vcc, v2, s88
	v_add_co_ci_u32_e64 v3, null, s89, v3, vcc
	global_load_dword v5, v[2:3], off
	v_mbcnt_lo_u32_b32 v2, -1, 0
	v_mbcnt_hi_u32_b32 v2, -1, v2
	v_and_b32_e32 v4, 32, v2
	v_lshrrev_b64 v[2:3], v4, exec
	v_rcp_iflag_f32_e32 v3, v6
	v_and_b32_e32 v7, 2, v2
	v_and_b32_e32 v13, 0x80, v2
	v_and_b32_e32 v14, 0x100, v2
	v_and_b32_e32 v6, 1, v2
	v_and_b32_e32 v8, 4, v2
	v_mul_f32_e32 v3, 0x4f7ffffe, v3
	v_and_b32_e32 v9, 8, v2
	v_and_b32_e32 v10, 16, v2
	v_and_b32_e32 v11, 32, v2
	v_and_b32_e32 v12, 64, v2
	v_cvt_u32_f32_e32 v3, v3
	v_and_b32_e32 v15, 0x200, v2
	v_cmp_ne_u32_e64 s[14:15], 0, v13
	v_and_b32_e32 v13, 0x10000000, v2
	v_cmp_ne_u32_e64 s[18:19], 0, v14
	v_mul_lo_u32 v18, s0, v3
	v_cmp_ne_u32_e64 s[0:1], 0, v7
	v_and_b32_e32 v7, 0x200000, v2
	v_and_b32_e32 v14, 0x20000000, v2
	v_cmp_eq_u32_e32 vcc, 1, v6
	v_and_b32_e32 v6, 0x100000, v2
	v_cmp_ne_u32_e64 s[2:3], 0, v8
	v_cmp_ne_u32_e64 s[40:41], 0, v7
	v_mul_hi_u32 v18, v3, v18
	v_and_b32_e32 v8, 0x400000, v2
	v_cmp_ne_u32_e64 s[4:5], 0, v9
	v_and_b32_e32 v9, 0x1000000, v2
	v_cmp_ne_u32_e64 s[8:9], 0, v10
	v_and_b32_e32 v10, 0x2000000, v2
	v_cmp_ne_u32_e64 s[10:11], 0, v11
	v_and_b32_e32 v11, 0x4000000, v2
	v_add_nc_u32_e32 v3, v3, v18
	v_cmp_ne_u32_e64 s[12:13], 0, v12
	v_and_b32_e32 v12, 0x8000000, v2
	v_cmp_ne_u32_e64 s[30:31], 0, v15
	v_and_b32_e32 v15, 2.0, v2
	v_cmp_ne_u32_e64 s[22:23], 0, v13
	v_and_b32_e32 v20, 0x2000, v2
	v_and_b32_e32 v21, 0x4000, v2
	v_and_b32_e32 v22, 0x8000, v2
	v_and_b32_e32 v23, 0x10000, v2
	v_and_b32_e32 v18, 0x800000, v2
	v_cmp_ne_u32_e64 s[44:45], 0, v6
	v_cmp_ne_u32_e64 s[38:39], 0, v8
	v_cmp_ne_u32_e64 s[34:35], 0, v9
	v_cmp_ne_u32_e64 s[28:29], 0, v10
	v_cmp_ne_u32_e64 s[24:25], 0, v11
	v_cmp_ne_u32_e64 s[26:27], 0, v12
	v_and_b32_e32 v16, 0x400, v2
	v_and_b32_e32 v17, 0x800, v2
	v_and_b32_e32 v26, 0x80000, v2
	v_and_b32_e32 v19, 0x1000, v2
	v_and_b32_e32 v24, 0x20000, v2
	v_and_b32_e32 v25, 0x40000, v2
	v_cmp_ne_u32_e64 s[58:59], 0, v20
	v_cmp_ne_u32_e64 s[54:55], 0, v21
	v_cmp_ne_u32_e64 s[52:53], 0, v22
	v_cmp_ne_u32_e64 s[48:49], 0, v23
	v_cmp_ne_u32_e64 s[36:37], 0, v18
	v_cmp_ne_u32_e64 s[62:63], 0, v16
	v_cmp_ne_u32_e64 s[60:61], 0, v17
	v_cmp_ne_u32_e64 s[42:43], 0, v26
	v_cmp_ne_u32_e64 s[56:57], 0, v19
	v_cmp_ne_u32_e64 s[50:51], 0, v24
	v_cmp_ne_u32_e64 s[46:47], 0, v25
	v_cmp_gt_i32_e64 s[6:7], 0, v2
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v3, v5, v3
	v_mul_lo_u32 v3, v3, s20
	v_sub_nc_u32_e32 v3, v5, v3
	v_subrev_nc_u32_e32 v5, s20, v3
	v_cmp_le_u32_e64 s[16:17], s20, v3
	v_cndmask_b32_e64 v3, v3, v5, s[16:17]
	v_subrev_nc_u32_e32 v5, s20, v3
	v_cmp_le_u32_e64 s[16:17], s20, v3
	v_cmp_ne_u32_e64 s[20:21], 0, v14
	v_cndmask_b32_e64 v7, v3, v5, s[16:17]
	v_cmp_ne_u32_e64 s[16:17], 0, v15
	v_readlane_b32 s33, v7, 0
	v_readlane_b32 s65, v7, 1
	v_readlane_b32 s76, v7, 8
	v_readlane_b32 s77, v7, 9
	v_readlane_b32 s67, v7, 2
	v_readlane_b32 s69, v7, 3
	v_readlane_b32 s71, v7, 4
	v_readlane_b32 s73, v7, 5
	v_readlane_b32 s74, v7, 6
	v_readlane_b32 s75, v7, 7
	v_readlane_b32 s64, v7, 32
	v_readlane_b32 s66, v7, 33
	v_readlane_b32 s78, v7, 10
	v_mov_b32_e32 v3, s33
	v_mov_b32_e32 v5, s65
	v_mov_b32_e32 v13, s76
	v_mov_b32_e32 v14, s77
	v_cmp_eq_u32_e64 s[76:77], 0, v4
	v_readlane_b32 s68, v7, 34
	v_readlane_b32 s84, v7, 37
	v_readlane_b32 s85, v7, 38
	v_readlane_b32 s86, v7, 39
	v_readlane_b32 s87, v7, 40
	v_readlane_b32 s81, v7, 13
	v_mov_b32_e32 v6, s67
	v_mov_b32_e32 v8, s69
	v_readlane_b32 s67, v7, 15
	v_mov_b32_e32 v9, s71
	v_readlane_b32 s69, v7, 16
	v_mov_b32_e32 v10, s73
	v_readlane_b32 s71, v7, 17
	v_mov_b32_e32 v11, s74
	v_readlane_b32 s73, v7, 18
	v_mov_b32_e32 v12, s75
	v_readlane_b32 s70, v7, 35
	v_readlane_b32 s79, v7, 11
	v_readlane_b32 s80, v7, 12
	v_mov_b32_e32 v15, s78
	v_readlane_b32 s78, v7, 22
	v_cndmask_b32_e64 v3, s64, v3, s[76:77]
	v_cndmask_b32_e64 v5, s66, v5, s[76:77]
	v_readlane_b32 s72, v7, 36
	v_readlane_b32 s88, v7, 41
	v_readlane_b32 s89, v7, 42
	v_readlane_b32 s33, v7, 45
	v_readlane_b32 s65, v7, 14
	v_readlane_b32 s74, v7, 19
	v_readlane_b32 s75, v7, 20
	v_readlane_b32 s82, v7, 21
	v_readlane_b32 s83, v7, 23
	v_readlane_b32 s95, v7, 24
	v_mov_b32_e32 v18, s81
	v_readlane_b32 s96, v7, 25
	v_mov_b32_e32 v20, s67
	v_mov_b32_e32 v21, s69
	v_mov_b32_e32 v22, s71
	v_mov_b32_e32 v23, s73
	v_cndmask_b32_e64 v6, s68, v6, s[76:77]
	v_cndmask_b32_e64 v10, s84, v10, s[76:77]
	v_cndmask_b32_e64 v11, s85, v11, s[76:77]
	v_cndmask_b32_e64 v12, s86, v12, s[76:77]
	v_cndmask_b32_e64 v13, s87, v13, s[76:77]
	v_readlane_b32 s84, v7, 47
	v_readlane_b32 s85, v7, 48
	v_readlane_b32 s86, v7, 49
	v_readlane_b32 s87, v7, 50
	v_mov_b32_e32 v16, s79
	v_mov_b32_e32 v17, s80
	v_mov_b32_e32 v26, s78
	v_cmp_eq_u32_e64 s[78:79], v7, v3
	v_cndmask_b32_e64 v8, s70, v8, s[76:77]
	v_cmp_eq_u32_e64 s[80:81], v7, v5
	v_readlane_b32 s92, v7, 43
	v_readlane_b32 s93, v7, 44
	v_readlane_b32 s94, v7, 46
	v_mov_b32_e32 v19, s65
	v_readlane_b32 s65, v7, 26
	v_readlane_b32 s67, v7, 27
	v_readlane_b32 s69, v7, 28
	v_readlane_b32 s97, v7, 29
	v_readlane_b32 s98, v7, 30
	v_mov_b32_e32 v24, s74
	v_mov_b32_e32 v25, s75
	v_readlane_b32 s99, v7, 31
	v_mov_b32_e32 v4, s82
	v_mov_b32_e32 v3, s83
	v_mov_b32_e32 v5, s95
	v_cndmask_b32_e64 v9, s72, v9, s[76:77]
	v_cmp_eq_u32_e64 s[82:83], v7, v6
	v_mov_b32_e32 v6, s96
	v_cndmask_b32_e64 v14, s88, v14, s[76:77]
	v_cndmask_b32_e64 v15, s89, v15, s[76:77]
	v_readlane_b32 s88, v7, 51
	v_cndmask_b32_e64 v18, s33, v18, s[76:77]
	v_readlane_b32 s33, v7, 52
	v_readlane_b32 s89, v7, 53
	v_cndmask_b32_e64 v20, s84, v20, s[76:77]
	v_readlane_b32 s84, v7, 54
	v_cndmask_b32_e64 v21, s85, v21, s[76:77]
	v_readlane_b32 s85, v7, 55
	v_cndmask_b32_e64 v22, s86, v22, s[76:77]
	v_readlane_b32 s86, v7, 56
	v_cndmask_b32_e64 v23, s87, v23, s[76:77]
	v_readlane_b32 s87, v7, 57
	v_cmp_eq_u32_e64 s[74:75], v7, v8
	s_and_b64 s[78:79], s[78:79], vcc
	s_and_b64 s[80:81], s[80:81], s[0:1]
	v_mov_b32_e32 v8, s65
	v_cmp_eq_u32_e64 s[70:71], v7, v9
	v_mov_b32_e32 v9, s67
	v_cmp_eq_u32_e64 s[72:73], v7, v10
	v_mov_b32_e32 v10, s69
	v_cmp_eq_u32_e64 s[68:69], v7, v11
	v_mov_b32_e32 v11, s97
	v_cmp_eq_u32_e64 s[66:67], v7, v12
	v_mov_b32_e32 v12, s98
	v_cmp_eq_u32_e64 s[64:65], v7, v13
	v_mov_b32_e32 v13, s99
	v_cndmask_b32_e64 v16, s92, v16, s[76:77]
	v_cndmask_b32_e64 v17, s93, v17, s[76:77]
	v_cndmask_b32_e64 v19, s94, v19, s[76:77]
	v_cndmask_b32_e64 v24, s88, v24, s[76:77]
	v_readlane_b32 s88, v7, 58
	v_cndmask_b32_e64 v25, s33, v25, s[76:77]
	v_readlane_b32 s33, v7, 59
	v_cndmask_b32_e64 v27, s89, v4, s[76:77]
	v_readlane_b32 s89, v7, 60
	v_cndmask_b32_e64 v26, s84, v26, s[76:77]
	v_readlane_b32 s92, v7, 61
	v_cndmask_b32_e64 v28, s85, v3, s[76:77]
	v_readlane_b32 s93, v7, 62
	v_cndmask_b32_e64 v29, s86, v5, s[76:77]
	v_readlane_b32 s94, v7, 63
	v_cndmask_b32_e64 v30, s87, v6, s[76:77]
	v_cmp_eq_u32_e64 s[84:85], v7, v14
	v_cmp_eq_u32_e64 s[86:87], v7, v15
	v_cndmask_b32_e64 v14, 0, 1, s[78:79]
	v_cndmask_b32_e64 v15, 0, 2, s[80:81]
	s_and_b64 s[82:83], s[2:3], s[82:83]
	s_and_b64 s[74:75], s[4:5], s[74:75]
	v_cndmask_b32_e64 v8, s88, v8, s[76:77]
	v_cndmask_b32_e64 v9, s33, v9, s[76:77]
	v_cndmask_b32_e64 v10, s89, v10, s[76:77]
	v_cndmask_b32_e64 v11, s92, v11, s[76:77]
	v_cndmask_b32_e64 v12, s93, v12, s[76:77]
	v_cndmask_b32_e64 v13, s94, v13, s[76:77]
	v_cmp_eq_u32_e64 s[76:77], v7, v16
	v_cmp_eq_u32_e64 s[88:89], v7, v17
	v_cndmask_b32_e64 v16, 0, 4, s[82:83]
	v_cndmask_b32_e64 v17, 0, 8, s[74:75]
	v_or_b32_e32 v14, v15, v14
	s_and_b64 s[70:71], s[8:9], s[70:71]
	s_and_b64 s[72:73], s[10:11], s[72:73]
	v_cmp_eq_u32_e32 vcc, v7, v18
	v_cmp_eq_u32_e64 s[78:79], v7, v19
	v_cndmask_b32_e64 v18, 0, 16, s[70:71]
	v_cndmask_b32_e64 v19, 0, 32, s[72:73]
	s_and_b64 s[66:67], s[14:15], s[66:67]
	v_cmp_eq_u32_e64 s[14:15], v7, v9
	v_or3_b32 v9, v14, v16, v17
	s_and_b64 s[68:69], s[12:13], s[68:69]
	v_cmp_eq_u32_e64 s[0:1], v7, v20
	v_cndmask_b32_e64 v20, 0, 64, s[68:69]
	v_cmp_eq_u32_e64 s[68:69], v7, v8
	v_cndmask_b32_e64 v8, 0, 0x80, s[66:67]
	v_or3_b32 v9, v9, v18, v19
	s_and_b64 s[64:65], s[18:19], s[64:65]
	s_and_b64 s[84:85], s[30:31], s[84:85]
	v_cmp_eq_u32_e64 s[80:81], v7, v21
	v_cmp_eq_u32_e64 s[2:3], v7, v22
	v_cmp_eq_u32_e64 s[82:83], v7, v23
	v_cmp_eq_u32_e64 s[4:5], v7, v24
	v_cmp_eq_u32_e64 s[74:75], v7, v25
	v_cmp_eq_u32_e64 s[8:9], v7, v27
	v_cmp_eq_u32_e64 s[70:71], v7, v26
	v_cmp_eq_u32_e64 s[10:11], v7, v28
	v_cmp_eq_u32_e64 s[72:73], v7, v29
	v_cmp_eq_u32_e64 s[12:13], v7, v30
	v_cmp_eq_u32_e64 s[66:67], v7, v10
	v_cmp_eq_u32_e64 s[18:19], v7, v11
	v_cndmask_b32_e64 v10, 0, 0x100, s[64:65]
	v_cmp_eq_u32_e64 s[64:65], v7, v12
	v_cmp_eq_u32_e64 s[30:31], v7, v13
	v_cndmask_b32_e64 v7, 0, 0x200, s[84:85]
	v_or3_b32 v8, v9, v20, v8
	s_and_b64 s[62:63], s[62:63], s[86:87]
	s_and_b64 s[60:61], s[60:61], s[76:77]
	v_cndmask_b32_e64 v9, 0, 0x400, s[62:63]
	v_cndmask_b32_e64 v11, 0, 0x800, s[60:61]
	v_or3_b32 v7, v8, v10, v7
	s_and_b64 s[56:57], s[56:57], s[88:89]
	s_and_b64 s[54:55], s[54:55], s[78:79]
	v_cndmask_b32_e64 v8, 0, 0x1000, s[56:57]
	s_and_b64 s[56:57], s[58:59], vcc
	v_or3_b32 v7, v7, v9, v11
	v_cndmask_b32_e64 v10, 0, 0x2000, s[56:57]
	s_and_b64 s[0:1], s[52:53], s[0:1]
	v_cndmask_b32_e64 v9, 0, 0x4000, s[54:55]
	v_cndmask_b32_e64 v11, 0, 0x8000, s[0:1]
	s_and_b64 s[0:1], s[48:49], s[80:81]
	v_or3_b32 v7, v7, v8, v10
	v_cndmask_b32_e64 v8, 0, 0x10000, s[0:1]
	s_and_b64 s[0:1], s[50:51], s[2:3]
	v_lshlrev_b64 v[5:6], 2, v[0:1]
	v_cndmask_b32_e64 v10, 0, 0x20000, s[0:1]
	v_or3_b32 v7, v7, v9, v11
	s_and_b64 s[0:1], s[46:47], s[82:83]
	v_mov_b32_e32 v4, v1
	v_cndmask_b32_e64 v9, 0, 0x40000, s[0:1]
	s_and_b64 s[0:1], s[42:43], s[4:5]
	v_or3_b32 v7, v7, v8, v10
	v_cndmask_b32_e64 v11, 0, 0x80000, s[0:1]
	s_and_b64 s[0:1], s[44:45], s[74:75]
	v_add_nc_u32_e32 v3, 1, v0
	v_cndmask_b32_e64 v8, 0, 0x100000, s[0:1]
	s_and_b64 s[0:1], s[40:41], s[8:9]
	v_or3_b32 v7, v7, v9, v11
	v_cndmask_b32_e64 v10, 0, 0x200000, s[0:1]
	s_and_b64 s[0:1], s[38:39], s[70:71]
	v_add_nc_u32_e32 v0, 2, v0
	v_cndmask_b32_e64 v9, 0, 0x400000, s[0:1]
	s_and_b64 s[0:1], s[36:37], s[10:11]
	v_or3_b32 v7, v7, v8, v10
	v_cndmask_b32_e64 v11, 0, 0x800000, s[0:1]
	s_and_b64 s[0:1], s[34:35], s[72:73]
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_cndmask_b32_e64 v8, 0, 0x1000000, s[0:1]
	s_and_b64 s[0:1], s[28:29], s[12:13]
	v_or3_b32 v7, v7, v9, v11
	v_cndmask_b32_e64 v10, 0, 0x2000000, s[0:1]
	s_and_b64 s[0:1], s[24:25], s[68:69]
	v_add_co_u32 v5, vcc, v5, s90
	v_cndmask_b32_e64 v9, 0, 0x4000000, s[0:1]
	s_and_b64 s[0:1], s[26:27], s[14:15]
	v_or3_b32 v7, v7, v8, v10
	v_cndmask_b32_e64 v11, 0, 0x8000000, s[0:1]
	s_and_b64 s[0:1], s[22:23], s[66:67]
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_cndmask_b32_e64 v8, 0, 0x10000000, s[0:1]
	s_and_b64 s[0:1], s[20:21], s[18:19]
	v_or3_b32 v7, v7, v9, v11
	v_cndmask_b32_e64 v10, 0, 0x20000000, s[0:1]
	s_and_b64 s[0:1], s[16:17], s[64:65]
	v_add_co_ci_u32_e64 v6, null, s91, v6, vcc
	v_cndmask_b32_e64 v9, 0, 2.0, s[0:1]
	s_and_b64 s[0:1], s[6:7], s[30:31]
	v_or3_b32 v7, v7, v8, v10
	v_cndmask_b32_e64 v11, 0, 0x80000000, s[0:1]
	v_add_co_u32 v3, s[0:1], v3, s90
	v_add_co_ci_u32_e64 v4, null, s91, v4, s[0:1]
	v_or3_b32 v7, v7, v9, v11
	v_cmp_eq_u32_e32 vcc, v7, v2
	v_cndmask_b32_e32 v2, 0, v2, vcc
	v_cndmask_b32_e64 v8, 0, 1, vcc
	v_add_co_u32 v0, vcc, v0, s90
	v_add_co_ci_u32_e64 v1, null, s91, v1, vcc
	global_store_dword v[5:6], v7, off
	global_store_dword v[3:4], v2, off
	global_store_dword v[0:1], v8, off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 31
		.amdhsa_next_free_sgpr 100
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
	.set k_match.num_vgpr, 31
	.set k_match.num_agpr, 0
	.set k_match.numbered_sgpr, 100
	.set k_match.num_named_barrier, 0
	.set k_match.private_seg_size, 0
	.set k_match.uses_vcc, 1
	.set k_match.uses_flat_scratch, 0
	.set k_match.has_dyn_sized_stack, 0
	.set k_match.has_recursion, 0
	.set k_match.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2584
; TotalNumSgprs: 102
; NumVgprs: 31
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 31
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
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[64:67], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v6, v1
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	v_mul_lo_u32 v0, v0, 10
	v_add_co_u32 v2, vcc, v2, s64
	v_add_co_ci_u32_e64 v3, null, s65, v3, vcc
	v_add_nc_u32_e32 v5, 2, v0
	global_load_dword v11, v[2:3], off
	v_mbcnt_lo_u32_b32 v2, -1, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_mbcnt_hi_u32_b32 v2, -1, v2
	v_and_b32_e32 v7, 32, v2
	v_lshrrev_b64 v[2:3], v7, exec
	v_lshlrev_b64 v[3:4], 2, v[0:1]
	v_bfe_i32 v8, v2, 0, 1
	v_add_co_u32 v3, vcc, v3, s66
	v_add_co_ci_u32_e64 v4, null, s67, v4, vcc
	v_add_co_u32 v5, vcc, v5, s66
	v_add_co_ci_u32_e64 v6, null, s67, v6, vcc
	v_cmp_eq_u32_e32 vcc, 0, v7
	v_bfe_i32 v40, v2, 1, 1
	v_bfe_i32 v39, v2, 2, 1
	v_bfe_i32 v38, v2, 3, 1
	v_and_b32_e32 v41, 1, v2
	v_and_b32_e32 v47, 2, v2
	v_bfe_i32 v27, v2, 4, 1
	v_bfe_i32 v19, v2, 5, 1
	v_and_b32_e32 v45, 4, v2
	v_and_b32_e32 v44, 8, v2
	v_bfe_i32 v16, v2, 6, 1
	v_bfe_i32 v15, v2, 7, 1
	v_and_b32_e32 v42, 16, v2
	v_and_b32_e32 v58, 32, v2
	v_and_b32_e32 v46, 64, v2
	v_bfe_i32 v14, v2, 8, 1
	v_bfe_i32 v12, v2, 9, 1
	v_and_b32_e32 v43, 0x80, v2
	v_and_b32_e32 v49, 0x100, v2
	v_and_b32_e32 v48, 0x200, v2
	v_bfe_i32 v13, v2, 10, 1
	v_bfe_i32 v17, v2, 11, 1
	v_and_b32_e32 v10, 0x400, v2
	v_and_b32_e32 v50, 0x800, v2
	v_cmp_eq_u32_e64 s[62:63], 0, v48
	v_and_b32_e32 v51, 0x1000, v2
	v_bfe_i32 v22, v2, 12, 1
	v_cmp_eq_u32_e64 s[64:65], 0, v10
	v_bfe_i32 v18, v2, 13, 1
	v_and_b32_e32 v52, 0x2000, v2
	v_and_b32_e32 v53, 0x4000, v2
	v_bfe_i32 v23, v2, 14, 1
	v_bfe_i32 v20, v2, 15, 1
	v_and_b32_e32 v54, 0x8000, v2
	v_and_b32_e32 v55, 0x10000, v2
	v_bfe_i32 v25, v2, 16, 1
	v_bfe_i32 v21, v2, 17, 1
	v_and_b32_e32 v56, 0x20000, v2
	v_and_b32_e32 v57, 0x40000, v2
	v_bfe_i32 v28, v2, 18, 1
	v_bfe_i32 v24, v2, 19, 1
	v_and_b32_e32 v9, 0x80000, v2
	v_and_b32_e32 v59, 0x100000, v2
	v_bfe_i32 v30, v2, 20, 1
	v_bfe_i32 v26, v2, 21, 1
	v_and_b32_e32 v60, 0x200000, v2
	v_and_b32_e32 v61, 0x400000, v2
	v_bfe_i32 v32, v2, 22, 1
	v_bfe_i32 v29, v2, 23, 1
	v_and_b32_e32 v62, 0x800000, v2
	v_and_b32_e32 v66, 0x1000000, v2
	v_bfe_i32 v33, v2, 24, 1
	v_bfe_i32 v31, v2, 25, 1
	v_and_b32_e32 v64, 0x2000000, v2
	v_and_b32_e32 v65, 0x4000000, v2
	v_bfe_i32 v34, v2, 26, 1
	v_bfe_i32 v35, v2, 27, 1
	v_and_b32_e32 v63, 0x8000000, v2
	v_and_b32_e32 v69, 0x10000000, v2
	v_bfe_i32 v36, v2, 28, 1
	v_bfe_i32 v37, v2, 29, 1
	s_waitcnt vmcnt(0)
	v_readlane_b32 s24, v11, 0
	v_and_b32_e32 v74, 0xf0f0, v11
	v_readlane_b32 s31, v11, 1
	v_readlane_b32 s25, v11, 32
	v_readlane_b32 s39, v11, 33
	v_mov_b32_e32 v67, s24
	v_readlane_b32 s24, v74, 0
	v_mov_b32_e32 v68, s31
	v_readlane_b32 s31, v74, 32
	v_readlane_b32 s55, v74, 1
	v_readlane_b32 s57, v74, 2
	v_readlane_b32 s59, v74, 3
	v_mov_b32_e32 v71, s24
	v_readlane_b32 s56, v74, 33
	v_readlane_b32 s58, v74, 34
	v_readlane_b32 s60, v74, 35
	v_cndmask_b32_e32 v70, s25, v67, vcc
	v_mov_b32_e32 v7, s55
	v_mov_b32_e32 v67, s57
	v_mov_b32_e32 v72, s59
	v_cndmask_b32_e32 v71, s31, v71, vcc
	v_readlane_b32 s61, v74, 4
	v_cndmask_b32_e32 v7, s56, v7, vcc
	v_cndmask_b32_e32 v67, s58, v67, vcc
	v_cndmask_b32_e32 v72, s60, v72, vcc
	v_and_b32_e32 v71, v8, v71
	v_readlane_b32 s25, v74, 5
	v_readlane_b32 s42, v11, 2
	v_readlane_b32 s43, v11, 3
	v_readlane_b32 s24, v74, 36
	v_readlane_b32 s31, v74, 37
	v_and_b32_e32 v67, v39, v67
	v_and_b32_e32 v75, v38, v72
	v_and_or_b32 v7, v40, v7, v71
	v_mov_b32_e32 v71, s61
	v_mov_b32_e32 v76, s25
	v_cndmask_b32_e32 v73, s39, v68, vcc
	v_and_b32_e32 v72, v8, v70
	v_or3_b32 v7, v7, v67, v75
	v_mov_b32_e32 v8, s42
	v_cndmask_b32_e32 v67, s24, v71, vcc
	v_cndmask_b32_e32 v68, s31, v76, vcc
	v_cmp_eq_u32_e64 s[24:25], 0, v47
	v_mov_b32_e32 v47, s43
	v_cmp_eq_u32_e64 s[42:43], 0, v41
	v_readlane_b32 s30, v11, 34
	v_max_u32_e32 v75, v72, v73
	v_and_b32_e32 v67, v27, v67
	v_and_b32_e32 v68, v19, v68
	v_cndmask_b32_e64 v41, v70, 0x7fffffff, s[42:43]
	v_readlane_b32 s31, v74, 6
	v_cndmask_b32_e32 v71, s30, v8, vcc
	v_cndmask_b32_e64 v8, v75, v72, s[24:25]
	v_or3_b32 v7, v7, v67, v68
	v_min_i32_e32 v67, v41, v73
	v_readlane_b32 s38, v11, 35
	v_readlane_b32 s55, v74, 7
	v_max_u32_e32 v68, v8, v71
	v_readlane_b32 s51, v11, 4
	v_cndmask_b32_e64 v41, v67, v41, s[24:25]
	v_mov_b32_e32 v67, s31
	v_cmp_eq_u32_e64 s[30:31], 0, v45
	v_readlane_b32 s39, v74, 38
	v_readlane_b32 s56, v74, 39
	v_mov_b32_e32 v45, s55
	v_cndmask_b32_e32 v47, s38, v47, vcc
	v_cndmask_b32_e64 v8, v68, v8, s[30:31]
	v_min_i32_e32 v68, v41, v71
	v_readlane_b32 s49, v11, 36
	v_cndmask_b32_e32 v67, s39, v67, vcc
	v_cndmask_b32_e32 v45, s56, v45, vcc
	v_cmp_eq_u32_e64 s[38:39], 0, v44
	v_cndmask_b32_e64 v41, v68, v41, s[30:31]
	v_max_u32_e32 v68, v8, v47
	v_mov_b32_e32 v44, s51
	v_readlane_b32 s48, v11, 5
	v_and_b32_e32 v67, v16, v67
	v_and_b32_e32 v75, v15, v45
	v_cndmask_b32_e64 v8, v68, v8, s[38:39]
	v_min_i32_e32 v68, v41, v47
	v_cndmask_b32_e32 v45, s49, v44, vcc
	v_readlane_b32 s40, v11, 37
	v_readlane_b32 s41, v11, 6
	v_or3_b32 v7, v7, v67, v75
	v_mov_b32_e32 v44, s48
	v_cndmask_b32_e64 v41, v68, v41, s[38:39]
	v_max_u32_e32 v67, v8, v45
	v_cmp_eq_u32_e64 s[48:49], 0, v42
	v_mov_b32_e32 v68, s41
	v_readlane_b32 s41, v74, 8
	v_cndmask_b32_e32 v44, s40, v44, vcc
	v_min_i32_e32 v42, v41, v45
	v_cndmask_b32_e64 v8, v67, v8, s[48:49]
	v_readlane_b32 s50, v11, 38
	v_readlane_b32 s55, v74, 9
	v_mov_b32_e32 v75, s41
	v_cndmask_b32_e64 v41, v42, v41, s[48:49]
	v_max_u32_e32 v67, v8, v44
	v_cmp_eq_u32_e64 s[40:41], 0, v58
	v_readlane_b32 s54, v11, 7
	v_readlane_b32 s51, v74, 40
	v_readlane_b32 s56, v74, 41
	v_mov_b32_e32 v58, s55
	v_cndmask_b32_e64 v8, v67, v8, s[40:41]
	v_min_i32_e32 v67, v41, v44
	v_cndmask_b32_e32 v42, s50, v68, vcc
	v_readlane_b32 s53, v11, 39
	v_cndmask_b32_e32 v68, s51, v75, vcc
	v_cndmask_b32_e32 v58, s56, v58, vcc
	v_cndmask_b32_e64 v41, v67, v41, s[40:41]
	v_max_u32_e32 v67, v8, v42
	v_cmp_eq_u32_e64 s[50:51], 0, v46
	v_mov_b32_e32 v46, s54
	v_readlane_b32 s52, v11, 8
	v_and_b32_e32 v68, v14, v68
	v_and_b32_e32 v58, v12, v58
	v_cndmask_b32_e64 v8, v67, v8, s[50:51]
	v_min_i32_e32 v67, v41, v42
	v_cndmask_b32_e32 v46, s53, v46, vcc
	v_readlane_b32 s46, v11, 40
	v_or3_b32 v7, v7, v68, v58
	v_mov_b32_e32 v58, s52
	v_cndmask_b32_e64 v67, v67, v41, s[50:51]
	v_max_u32_e32 v68, v8, v46
	v_cmp_eq_u32_e64 s[58:59], 0, v43
	v_readlane_b32 s47, v11, 9
	v_cndmask_b32_e32 v41, s46, v58, vcc
	v_min_i32_e32 v43, v67, v46
	v_readlane_b32 s45, v11, 41
	v_cndmask_b32_e64 v8, v68, v8, s[58:59]
	v_mov_b32_e32 v75, s47
	v_readlane_b32 s47, v74, 10
	v_readlane_b32 s52, v74, 11
	v_cndmask_b32_e64 v67, v43, v67, s[58:59]
	v_max_u32_e32 v58, v8, v41
	v_cmp_eq_u32_e64 s[56:57], 0, v49
	v_readlane_b32 s44, v11, 10
	v_readlane_b32 s46, v74, 42
	v_readlane_b32 s53, v74, 43
	v_mov_b32_e32 v68, s47
	v_mov_b32_e32 v49, s52
	v_cndmask_b32_e64 v8, v58, v8, s[56:57]
	v_min_i32_e32 v58, v67, v41
	v_cndmask_b32_e32 v43, s45, v75, vcc
	v_readlane_b32 s37, v11, 42
	v_cndmask_b32_e32 v68, s46, v68, vcc
	v_cndmask_b32_e32 v49, s53, v49, vcc
	v_cndmask_b32_e64 v58, v58, v67, s[56:57]
	v_max_u32_e32 v67, v8, v43
	v_mov_b32_e32 v48, s44
	v_readlane_b32 s36, v11, 11
	v_and_b32_e32 v68, v13, v68
	v_and_b32_e32 v49, v17, v49
	v_cndmask_b32_e64 v8, v67, v8, s[62:63]
	v_min_i32_e32 v67, v58, v43
	v_cndmask_b32_e32 v48, s37, v48, vcc
	v_readlane_b32 s34, v11, 43
	v_or3_b32 v7, v7, v68, v49
	v_mov_b32_e32 v49, s36
	v_cndmask_b32_e64 v58, v67, v58, s[62:63]
	v_max_u32_e32 v67, v8, v48
	v_readlane_b32 s35, v11, 12
	v_readlane_b32 s23, v11, 44
	v_cndmask_b32_e32 v49, s34, v49, vcc
	v_min_i32_e32 v10, v58, v48
	v_cndmask_b32_e64 v8, v67, v8, s[64:65]
	v_mov_b32_e32 v68, s35
	v_readlane_b32 s35, v74, 12
	v_readlane_b32 s34, v74, 13
	v_cndmask_b32_e64 v10, v10, v58, s[64:65]
	v_max_u32_e32 v67, v8, v49
	v_cmp_eq_u32_e64 s[60:61], 0, v50
	v_readlane_b32 s16, v11, 13
	v_readlane_b32 s36, v74, 44
	v_readlane_b32 s37, v74, 45
	v_mov_b32_e32 v58, s35
	v_mov_b32_e32 v75, s34
	v_cndmask_b32_e64 v8, v67, v8, s[60:61]
	v_min_i32_e32 v67, v10, v49
	v_cndmask_b32_e32 v50, s23, v68, vcc
	v_readlane_b32 s12, v11, 45
	v_cndmask_b32_e32 v58, s36, v58, vcc
	v_cndmask_b32_e32 v68, s37, v75, vcc
	v_cndmask_b32_e64 v10, v67, v10, s[60:61]
	v_max_u32_e32 v67, v8, v50
	v_cmp_eq_u32_e64 s[52:53], 0, v51
	v_mov_b32_e32 v51, s16
	v_readlane_b32 s15, v11, 14
	v_and_b32_e32 v58, v22, v58
	v_and_b32_e32 v68, v18, v68
	v_cndmask_b32_e64 v8, v67, v8, s[52:53]
	v_cndmask_b32_e32 v51, s12, v51, vcc
	v_min_i32_e32 v67, v10, v50
	v_readlane_b32 s9, v11, 46
	v_readlane_b32 s23, v74, 14
	v_readlane_b32 s16, v74, 15
	v_or3_b32 v7, v7, v58, v68
	v_mov_b32_e32 v58, s15
	v_max_u32_e32 v68, v8, v51
	v_cndmask_b32_e64 v10, v67, v10, s[52:53]
	v_cmp_eq_u32_e64 s[54:55], 0, v52
	v_readlane_b32 s17, v11, 15
	v_readlane_b32 s34, v74, 46
	v_readlane_b32 s12, v74, 47
	v_mov_b32_e32 v67, s23
	v_mov_b32_e32 v75, s16
	v_cndmask_b32_e64 v8, v68, v8, s[54:55]
	v_min_i32_e32 v68, v10, v51
	v_cndmask_b32_e32 v52, s9, v58, vcc
	v_readlane_b32 s18, v11, 47
	v_cndmask_b32_e32 v58, s34, v67, vcc
	v_cndmask_b32_e32 v67, s12, v75, vcc
	v_cndmask_b32_e64 v10, v68, v10, s[54:55]
	v_max_u32_e32 v68, v8, v52
	v_cmp_eq_u32_e64 s[44:45], 0, v53
	v_mov_b32_e32 v53, s17
	v_readlane_b32 s33, v11, 16
	v_and_b32_e32 v58, v23, v58
	v_and_b32_e32 v67, v20, v67
	v_cndmask_b32_e64 v8, v68, v8, s[44:45]
	v_cndmask_b32_e32 v53, s18, v53, vcc
	v_min_i32_e32 v68, v10, v52
	v_readlane_b32 s26, v11, 48
	v_readlane_b32 s9, v74, 16
	v_readlane_b32 s15, v74, 17
	v_or3_b32 v7, v7, v58, v67
	v_mov_b32_e32 v58, s33
	v_max_u32_e32 v67, v8, v53
	v_cndmask_b32_e64 v10, v68, v10, s[44:45]
	v_cmp_eq_u32_e64 s[46:47], 0, v54
	v_readlane_b32 s29, v11, 17
	v_readlane_b32 s12, v74, 48
	v_readlane_b32 s16, v74, 49
	v_mov_b32_e32 v68, s9
	v_mov_b32_e32 v75, s15
	v_cndmask_b32_e64 v8, v67, v8, s[46:47]
	v_min_i32_e32 v67, v10, v53
	v_cndmask_b32_e32 v54, s26, v58, vcc
	v_readlane_b32 s27, v11, 49
	v_cndmask_b32_e32 v58, s12, v68, vcc
	v_cndmask_b32_e32 v68, s16, v75, vcc
	v_cndmask_b32_e64 v10, v67, v10, s[46:47]
	v_max_u32_e32 v67, v8, v54
	v_cmp_eq_u32_e64 s[34:35], 0, v55
	v_mov_b32_e32 v55, s29
	v_readlane_b32 s28, v11, 18
	v_and_b32_e32 v58, v25, v58
	v_and_b32_e32 v68, v21, v68
	v_cndmask_b32_e64 v8, v67, v8, s[34:35]
	v_cndmask_b32_e32 v55, s27, v55, vcc
	v_min_i32_e32 v67, v10, v54
	v_readlane_b32 s21, v11, 50
	v_readlane_b32 s9, v74, 18
	v_readlane_b32 s15, v74, 19
	v_or3_b32 v7, v7, v58, v68
	v_mov_b32_e32 v58, s28
	v_max_u32_e32 v68, v8, v55
	v_cndmask_b32_e64 v10, v67, v10, s[34:35]
	v_cmp_eq_u32_e64 s[36:37], 0, v56
	v_readlane_b32 s22, v11, 19
	v_readlane_b32 s12, v74, 50
	v_readlane_b32 s16, v74, 51
	v_mov_b32_e32 v67, s9
	v_mov_b32_e32 v75, s15
	v_cndmask_b32_e64 v8, v68, v8, s[36:37]
	v_min_i32_e32 v68, v10, v55
	v_cndmask_b32_e32 v56, s21, v58, vcc
	v_readlane_b32 s19, v11, 51
	v_cndmask_b32_e32 v58, s12, v67, vcc
	v_cndmask_b32_e32 v67, s16, v75, vcc
	v_cndmask_b32_e64 v10, v68, v10, s[36:37]
	v_max_u32_e32 v68, v8, v56
	v_cmp_eq_u32_e64 s[28:29], 0, v57
	v_mov_b32_e32 v57, s22
	v_readlane_b32 s20, v11, 20
	v_and_b32_e32 v58, v28, v58
	v_and_b32_e32 v67, v24, v67
	v_cndmask_b32_e64 v8, v68, v8, s[28:29]
	v_cndmask_b32_e32 v57, s19, v57, vcc
	v_min_i32_e32 v68, v10, v56
	v_readlane_b32 s13, v11, 52
	v_readlane_b32 s9, v74, 20
	v_readlane_b32 s15, v74, 21
	v_or3_b32 v7, v7, v58, v67
	v_mov_b32_e32 v58, s20
	v_max_u32_e32 v67, v8, v57
	v_cndmask_b32_e64 v10, v68, v10, s[28:29]
	v_cmp_eq_u32_e64 s[26:27], 0, v9
	v_readlane_b32 s14, v11, 21
	v_readlane_b32 s12, v74, 52
	v_readlane_b32 s16, v74, 53
	v_mov_b32_e32 v68, s9
	v_mov_b32_e32 v9, s15
	v_cndmask_b32_e64 v8, v67, v8, s[26:27]
	v_min_i32_e32 v67, v10, v57
	v_cndmask_b32_e32 v58, s13, v58, vcc
	v_readlane_b32 s10, v11, 53
	v_cndmask_b32_e32 v68, s12, v68, vcc
	v_cndmask_b32_e32 v9, s16, v9, vcc
	v_cndmask_b32_e64 v10, v67, v10, s[26:27]
	v_max_u32_e32 v67, v8, v58
	v_cmp_eq_u32_e64 s[20:21], 0, v59
	v_mov_b32_e32 v59, s14
	v_readlane_b32 s11, v11, 22
	v_and_b32_e32 v68, v30, v68
	v_and_b32_e32 v9, v26, v9
	v_cndmask_b32_e64 v8, v67, v8, s[20:21]
	v_cndmask_b32_e32 v59, s10, v59, vcc
	v_min_i32_e32 v67, v10, v58
	v_readlane_b32 s7, v11, 54
	v_readlane_b32 s9, v74, 22
	v_readlane_b32 s13, v74, 23
	v_or3_b32 v7, v7, v68, v9
	v_mov_b32_e32 v9, s11
	v_max_u32_e32 v68, v8, v59
	v_cndmask_b32_e64 v10, v67, v10, s[20:21]
	v_cmp_eq_u32_e64 s[22:23], 0, v60
	v_readlane_b32 s8, v11, 23
	v_readlane_b32 s12, v74, 54
	v_readlane_b32 s10, v74, 55
	v_mov_b32_e32 v67, s9
	v_mov_b32_e32 v75, s13
	v_cndmask_b32_e64 v8, v68, v8, s[22:23]
	v_min_i32_e32 v68, v10, v59
	v_cndmask_b32_e32 v60, s7, v9, vcc
	v_readlane_b32 s5, v11, 55
	v_cndmask_b32_e32 v9, s12, v67, vcc
	v_cndmask_b32_e32 v67, s10, v75, vcc
	v_cndmask_b32_e64 v10, v68, v10, s[22:23]
	v_max_u32_e32 v68, v8, v60
	v_cmp_eq_u32_e64 s[16:17], 0, v61
	v_mov_b32_e32 v61, s8
	v_readlane_b32 s6, v11, 24
	v_and_b32_e32 v9, v32, v9
	v_and_b32_e32 v67, v29, v67
	v_cndmask_b32_e64 v8, v68, v8, s[16:17]
	v_cndmask_b32_e32 v61, s5, v61, vcc
	v_min_i32_e32 v68, v10, v60
	v_readlane_b32 s3, v11, 56
	v_readlane_b32 s7, v74, 24
	v_readlane_b32 s9, v74, 25
	v_or3_b32 v7, v7, v9, v67
	v_mov_b32_e32 v9, s6
	v_max_u32_e32 v67, v8, v61
	v_cndmask_b32_e64 v10, v68, v10, s[16:17]
	v_cmp_eq_u32_e64 s[18:19], 0, v62
	v_readlane_b32 s4, v11, 25
	v_readlane_b32 s8, v74, 56
	v_readlane_b32 s5, v74, 57
	v_mov_b32_e32 v68, s7
	v_mov_b32_e32 v75, s9
	v_cndmask_b32_e64 v8, v67, v8, s[18:19]
	v_min_i32_e32 v67, v10, v61
	v_cndmask_b32_e32 v62, s3, v9, vcc
	v_readlane_b32 s1, v11, 57
	v_cndmask_b32_e32 v9, s8, v68, vcc
	v_cndmask_b32_e32 v68, s5, v75, vcc
	v_cndmask_b32_e64 v10, v67, v10, s[18:19]
	v_max_u32_e32 v75, v8, v62
	v_cmp_eq_u32_e64 s[12:13], 0, v66
	v_mov_b32_e32 v66, s4
	v_readlane_b32 s2, v11, 26
	v_and_b32_e32 v9, v33, v9
	v_and_b32_e32 v68, v31, v68
	v_cndmask_b32_e64 v8, v75, v8, s[12:13]
	v_cndmask_b32_e32 v67, s1, v66, vcc
	v_min_i32_e32 v66, v10, v62
	v_readlane_b32 s0, v11, 58
	v_readlane_b32 s3, v74, 26
	v_readlane_b32 s5, v74, 27
	v_or3_b32 v7, v7, v9, v68
	v_mov_b32_e32 v9, s2
	v_max_u32_e32 v68, v8, v67
	v_cndmask_b32_e64 v10, v66, v10, s[12:13]
	v_cmp_eq_u32_e64 s[14:15], 0, v64
	v_readlane_b32 s68, v11, 27
	v_readlane_b32 s4, v74, 58
	v_readlane_b32 s1, v74, 59
	v_mov_b32_e32 v66, s3
	v_mov_b32_e32 v64, s5
	v_cndmask_b32_e64 v8, v68, v8, s[14:15]
	v_min_i32_e32 v75, v10, v67
	v_cndmask_b32_e32 v68, s0, v9, vcc
	v_readlane_b32 s69, v11, 59
	v_cndmask_b32_e32 v9, s4, v66, vcc
	v_cndmask_b32_e32 v64, s1, v64, vcc
	v_cndmask_b32_e64 v10, v75, v10, s[14:15]
	v_max_u32_e32 v66, v8, v68
	v_cmp_eq_u32_e64 s[6:7], 0, v65
	v_mov_b32_e32 v65, s68
	v_readlane_b32 s70, v11, 28
	v_and_b32_e32 v9, v34, v9
	v_and_b32_e32 v75, v35, v64
	v_cndmask_b32_e64 v8, v66, v8, s[6:7]
	v_cndmask_b32_e32 v64, s69, v65, vcc
	v_min_i32_e32 v65, v10, v68
	v_readlane_b32 s71, v11, 60
	v_readlane_b32 s0, v74, 28
	v_readlane_b32 s4, v74, 29
	v_or3_b32 v7, v7, v9, v75
	v_mov_b32_e32 v9, s70
	v_max_u32_e32 v66, v8, v64
	v_cndmask_b32_e64 v10, v65, v10, s[6:7]
	v_cmp_eq_u32_e64 s[2:3], 0, v63
	v_readlane_b32 s72, v11, 29
	v_readlane_b32 s1, v74, 60
	v_readlane_b32 s5, v74, 61
	v_mov_b32_e32 v75, s0
	v_mov_b32_e32 v63, s4
	v_cndmask_b32_e64 v8, v66, v8, s[2:3]
	v_min_i32_e32 v66, v10, v64
	v_cndmask_b32_e32 v65, s71, v9, vcc
	v_readlane_b32 s73, v11, 61
	v_cndmask_b32_e32 v9, s1, v75, vcc
	v_cndmask_b32_e32 v63, s5, v63, vcc
	v_cndmask_b32_e64 v10, v66, v10, s[2:3]
	v_max_u32_e32 v66, v8, v65
	v_cmp_eq_u32_e64 s[10:11], 0, v69
	v_mov_b32_e32 v69, s72
	v_readlane_b32 s0, v11, 30
	v_and_b32_e32 v9, v36, v9
	v_and_b32_e32 v63, v37, v63
	v_cndmask_b32_e64 v8, v66, v8, s[10:11]
	v_min_i32_e32 v66, v10, v65
	v_cndmask_b32_e32 v69, s73, v69, vcc
	v_and_b32_e32 v75, 0x20000000, v2
	v_readlane_b32 s1, v11, 62
	v_or3_b32 v9, v7, v9, v63
	v_mov_b32_e32 v7, s0
	v_cndmask_b32_e64 v10, v66, v10, s[10:11]
	v_max_u32_e32 v66, v8, v69
	v_cmp_eq_u32_e64 s[8:9], 0, v75
	v_readlane_b32 s0, v11, 31
	v_cndmask_b32_e32 v63, s1, v7, vcc
	v_min_i32_e32 v7, v10, v69
	v_readlane_b32 s1, v11, 63
	v_cndmask_b32_e64 v8, v66, v8, s[8:9]
	v_and_b32_e32 v66, 2.0, v2
	v_readlane_b32 s71, v74, 62
	v_cndmask_b32_e64 v7, v7, v10, s[8:9]
	v_readlane_b32 s72, v74, 63
	v_max_u32_e32 v10, v8, v63
	v_cmp_eq_u32_e64 s[4:5], 0, v66
	v_mov_b32_e32 v66, s0
	v_and_b32_e32 v40, v40, v73
	v_and_b32_e32 v39, v39, v71
	v_and_b32_e32 v38, v38, v47
	v_cndmask_b32_e64 v8, v10, v8, s[4:5]
	v_min_i32_e32 v10, v7, v63
	v_cndmask_b32_e32 v66, s1, v66, vcc
	v_cmp_lt_i32_e64 s[0:1], -1, v2
	v_bfe_i32 v2, v2, 30, 1
	v_and_b32_e32 v27, v27, v45
	v_cndmask_b32_e64 v10, v10, v7, s[4:5]
	v_max_u32_e32 v7, v8, v66
	v_and_b32_e32 v19, v19, v44
	v_and_b32_e32 v16, v16, v42
	v_and_b32_e32 v15, v15, v46
	v_and_b32_e32 v14, v14, v41
	v_cndmask_b32_e64 v7, v7, v8, s[0:1]
	v_min_i32_e32 v8, v10, v66
	v_and_b32_e32 v12, v12, v43
	v_and_b32_e32 v13, v13, v48
	v_and_b32_e32 v17, v17, v49
	v_and_b32_e32 v22, v22, v50
	v_cndmask_b32_e64 v8, v8, v10, s[0:1]
	v_or_b32_e32 v10, 0xf0f0000, v11
	v_lshrrev_b32_e32 v11, 1, v11
	v_and_b32_e32 v18, v18, v51
	v_and_b32_e32 v23, v23, v52
	v_and_b32_e32 v20, v20, v53
	v_readlane_b32 s33, v10, 0
	v_readlane_b32 s68, v10, 32
	v_readlane_b32 s69, v10, 33
	v_readlane_b32 s70, v10, 63
	v_sub_nc_u32_e32 v11, 0, v11
	v_mov_b32_e32 v75, s33
	v_readlane_b32 s33, v10, 1
	v_and_b32_e32 v21, v21, v55
	v_cndmask_b32_e32 v75, s68, v75, vcc
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 2
	v_readlane_b32 s68, v10, 34
	v_cndmask_b32_e64 v75, v75, -1, s[42:43]
	v_cndmask_b32_e32 v76, s69, v76, vcc
	v_readlane_b32 s69, v74, 31
	v_cndmask_b32_e64 v76, v76, -1, s[24:25]
	v_and_b32_e32 v75, v76, v75
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 3
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 35
	v_cndmask_b32_e64 v76, v76, -1, s[30:31]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 4
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 36
	v_cndmask_b32_e64 v76, v76, -1, s[38:39]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 5
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 37
	v_cndmask_b32_e64 v76, v76, -1, s[48:49]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 6
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 38
	v_cndmask_b32_e64 v76, v76, -1, s[40:41]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 7
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 39
	v_cndmask_b32_e64 v76, v76, -1, s[50:51]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 8
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 40
	v_cndmask_b32_e64 v76, v76, -1, s[58:59]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 9
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 41
	v_cndmask_b32_e64 v76, v76, -1, s[56:57]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 10
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 42
	v_cndmask_b32_e64 v76, v76, -1, s[62:63]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 11
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 43
	v_cndmask_b32_e64 v76, v76, -1, s[64:65]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 12
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 44
	v_cndmask_b32_e64 v76, v76, -1, s[60:61]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 13
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 45
	v_cndmask_b32_e64 v76, v76, -1, s[52:53]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 14
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 46
	v_cndmask_b32_e64 v76, v76, -1, s[54:55]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 15
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 47
	v_cndmask_b32_e64 v76, v76, -1, s[44:45]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 16
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 48
	v_cndmask_b32_e64 v76, v76, -1, s[46:47]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 17
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 49
	v_cndmask_b32_e64 v76, v76, -1, s[34:35]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 18
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 50
	v_cndmask_b32_e64 v76, v76, -1, s[36:37]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 19
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 51
	v_cndmask_b32_e64 v76, v76, -1, s[28:29]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 20
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 52
	v_cndmask_b32_e64 v76, v76, -1, s[26:27]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 21
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 53
	v_cndmask_b32_e64 v76, v76, -1, s[20:21]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 22
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 54
	v_cndmask_b32_e64 v76, v76, -1, s[22:23]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 23
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 55
	v_cndmask_b32_e64 v76, v76, -1, s[16:17]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 24
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 56
	v_cndmask_b32_e64 v76, v76, -1, s[18:19]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 25
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 57
	v_cndmask_b32_e64 v76, v76, -1, s[12:13]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 26
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 58
	v_cndmask_b32_e64 v76, v76, -1, s[14:15]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 27
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 59
	v_cndmask_b32_e64 v76, v76, -1, s[6:7]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 28
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 60
	v_cndmask_b32_e64 v76, v76, -1, s[2:3]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 29
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 61
	v_cndmask_b32_e64 v76, v76, -1, s[10:11]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 30
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v10, 62
	v_cndmask_b32_e64 v76, v76, -1, s[8:9]
	v_and_b32_e32 v75, v75, v76
	v_mov_b32_e32 v76, s33
	v_readlane_b32 s33, v10, 31
	v_cndmask_b32_e32 v76, s68, v76, vcc
	v_readlane_b32 s68, v74, 30
	v_mov_b32_e32 v74, s69
	v_cndmask_b32_e64 v76, v76, -1, s[4:5]
	v_mov_b32_e32 v10, s68
	v_cndmask_b32_e32 v74, s72, v74, vcc
	v_readlane_b32 s68, v11, 32
	v_and_b32_e32 v75, v75, v76
	v_cndmask_b32_e32 v10, s71, v10, vcc
	v_cndmask_b32_e64 v74, v74, 0, s[0:1]
	v_and_b32_e32 v10, v2, v10
	v_and_b32_e32 v2, v2, v63
	v_or3_b32 v10, v9, v10, v74
	v_mov_b32_e32 v9, s33
	v_cndmask_b32_e64 v74, v70, -1, s[42:43]
	v_cndmask_b32_e64 v70, v70, 0x80000000, s[42:43]
	v_readlane_b32 s33, v11, 0
	v_cndmask_b32_e32 v9, s70, v9, vcc
	v_cndmask_b32_e64 v9, v9, -1, s[0:1]
	v_and_b32_e32 v9, v75, v9
	v_min_u32_e32 v75, v74, v73
	v_max_i32_e32 v73, v70, v73
	v_cndmask_b32_e64 v74, v75, v74, s[24:25]
	v_cndmask_b32_e64 v70, v73, v70, s[24:25]
	v_mov_b32_e32 v73, s33
	v_readlane_b32 s33, v11, 1
	v_min_u32_e32 v75, v74, v71
	v_max_i32_e32 v71, v70, v71
	v_cndmask_b32_e32 v73, s68, v73, vcc
	v_readlane_b32 s68, v11, 33
	v_cndmask_b32_e64 v74, v75, v74, s[30:31]
	v_cndmask_b32_e64 v70, v71, v70, s[30:31]
	v_cndmask_b32_e64 v73, v73, 0x7fffffff, s[42:43]
	v_readlane_b32 s42, v11, 34
	v_min_u32_e32 v75, v74, v47
	v_cndmask_b32_e64 v74, v75, v74, s[38:39]
	v_min_u32_e32 v75, v74, v45
	v_cndmask_b32_e64 v74, v75, v74, s[48:49]
	v_min_u32_e32 v75, v74, v44
	v_cndmask_b32_e64 v74, v75, v74, s[40:41]
	v_min_u32_e32 v75, v74, v42
	v_cndmask_b32_e64 v74, v75, v74, s[50:51]
	v_min_u32_e32 v75, v74, v46
	v_cndmask_b32_e64 v74, v75, v74, s[58:59]
	v_min_u32_e32 v75, v74, v41
	v_cndmask_b32_e64 v74, v75, v74, s[56:57]
	v_min_u32_e32 v75, v74, v43
	v_cndmask_b32_e64 v74, v75, v74, s[62:63]
	v_min_u32_e32 v75, v74, v48
	v_cndmask_b32_e64 v74, v75, v74, s[64:65]
	v_min_u32_e32 v75, v74, v49
	v_cndmask_b32_e64 v74, v75, v74, s[60:61]
	v_min_u32_e32 v75, v74, v50
	v_cndmask_b32_e64 v74, v75, v74, s[52:53]
	v_min_u32_e32 v75, v74, v51
	v_cndmask_b32_e64 v74, v75, v74, s[54:55]
	v_min_u32_e32 v75, v74, v52
	v_cndmask_b32_e64 v74, v75, v74, s[44:45]
	v_min_u32_e32 v75, v74, v53
	v_cndmask_b32_e64 v74, v75, v74, s[46:47]
	v_min_u32_e32 v75, v74, v54
	v_cndmask_b32_e64 v74, v75, v74, s[34:35]
	v_min_u32_e32 v75, v74, v55
	v_cndmask_b32_e64 v74, v75, v74, s[36:37]
	v_min_u32_e32 v75, v74, v56
	v_cndmask_b32_e64 v74, v75, v74, s[28:29]
	v_min_u32_e32 v75, v74, v57
	v_cndmask_b32_e64 v74, v75, v74, s[26:27]
	v_min_u32_e32 v75, v74, v58
	v_cndmask_b32_e64 v74, v75, v74, s[20:21]
	v_min_u32_e32 v75, v74, v59
	v_cndmask_b32_e64 v74, v75, v74, s[22:23]
	v_min_u32_e32 v75, v74, v60
	v_cndmask_b32_e64 v74, v75, v74, s[16:17]
	v_add_nc_u32_e32 v75, v72, v40
	v_xor_b32_e32 v40, v72, v40
	v_min_u32_e32 v72, v74, v61
	v_add3_u32 v75, v75, v39, v38
	v_xor3_b32 v38, v40, v39, v38
	v_cndmask_b32_e64 v72, v72, v74, s[18:19]
	v_mov_b32_e32 v74, s33
	v_readlane_b32 s33, v11, 2
	v_cndmask_b32_e32 v74, s68, v74, vcc
	v_min_i32_e32 v71, v73, v74
	v_mov_b32_e32 v74, s33
	v_cndmask_b32_e64 v71, v71, v73, s[24:25]
	v_min_u32_e32 v73, v72, v62
	v_cndmask_b32_e32 v74, s42, v74, vcc
	v_readlane_b32 s24, v11, 3
	v_readlane_b32 s25, v11, 35
	v_cndmask_b32_e64 v72, v73, v72, s[12:13]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 4
	v_cndmask_b32_e64 v71, v73, v71, s[30:31]
	v_max_i32_e32 v73, v70, v47
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 36
	v_min_u32_e32 v47, v72, v67
	v_cndmask_b32_e64 v70, v73, v70, s[38:39]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 5
	v_cndmask_b32_e64 v47, v47, v72, s[14:15]
	v_cndmask_b32_e64 v71, v73, v71, s[38:39]
	v_max_i32_e32 v73, v70, v45
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 37
	v_min_u32_e32 v39, v47, v68
	v_cndmask_b32_e64 v70, v73, v70, s[48:49]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 6
	v_cndmask_b32_e64 v39, v39, v47, s[6:7]
	v_cndmask_b32_e64 v71, v73, v71, s[48:49]
	v_max_i32_e32 v73, v70, v44
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 38
	v_min_u32_e32 v44, v39, v64
	v_cndmask_b32_e64 v70, v73, v70, s[40:41]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 7
	v_cndmask_b32_e64 v39, v44, v39, s[2:3]
	v_cndmask_b32_e64 v71, v73, v71, s[40:41]
	v_max_i32_e32 v73, v70, v42
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 39
	v_cndmask_b32_e64 v70, v73, v70, s[50:51]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 8
	v_cndmask_b32_e64 v71, v73, v71, s[50:51]
	v_max_i32_e32 v73, v70, v46
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 40
	v_cndmask_b32_e64 v70, v73, v70, s[58:59]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 9
	v_cndmask_b32_e64 v71, v73, v71, s[58:59]
	v_max_i32_e32 v73, v70, v41
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 41
	v_cndmask_b32_e64 v41, v66, 0, s[0:1]
	v_cndmask_b32_e64 v70, v73, v70, s[56:57]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 10
	v_cndmask_b32_e64 v71, v73, v71, s[56:57]
	v_max_i32_e32 v73, v70, v43
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 42
	v_cndmask_b32_e64 v70, v73, v70, s[62:63]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 11
	v_cndmask_b32_e64 v71, v73, v71, s[62:63]
	v_max_i32_e32 v73, v70, v48
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 43
	v_cndmask_b32_e64 v70, v73, v70, s[64:65]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 12
	v_cndmask_b32_e64 v71, v73, v71, s[64:65]
	v_max_i32_e32 v73, v70, v49
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 44
	v_cndmask_b32_e64 v70, v73, v70, s[60:61]
	v_min_i32_e32 v73, v71, v74
	v_mov_b32_e32 v74, s24
	v_readlane_b32 s24, v11, 13
	v_cndmask_b32_e64 v71, v73, v71, s[60:61]
	v_max_i32_e32 v73, v70, v50
	v_cndmask_b32_e32 v74, s25, v74, vcc
	v_readlane_b32 s25, v11, 45
	v_cndmask_b32_e64 v70, v73, v70, s[52:53]
	v_min_i32_e32 v72, v71, v74
	v_mov_b32_e32 v73, s24
	v_readlane_b32 s24, v11, 14
	v_cndmask_b32_e64 v40, v72, v71, s[52:53]
	v_max_i32_e32 v71, v70, v51
	v_cndmask_b32_e32 v72, s25, v73, vcc
	v_readlane_b32 s25, v11, 46
	v_cndmask_b32_e64 v45, v71, v70, s[54:55]
	v_min_i32_e32 v47, v40, v72
	v_mov_b32_e32 v70, s24
	v_readlane_b32 s24, v11, 15
	v_add3_u32 v71, v75, v27, v19
	v_xor3_b32 v19, v38, v27, v19
	v_cndmask_b32_e64 v40, v47, v40, s[54:55]
	v_max_i32_e32 v47, v45, v52
	v_cndmask_b32_e32 v70, s25, v70, vcc
	v_readlane_b32 s25, v11, 47
	v_min_u32_e32 v27, v39, v65
	v_cndmask_b32_e64 v44, v47, v45, s[44:45]
	v_min_i32_e32 v45, v40, v70
	v_mov_b32_e32 v47, s24
	v_readlane_b32 s24, v11, 16
	v_cndmask_b32_e64 v27, v27, v39, s[10:11]
	v_cndmask_b32_e64 v38, v45, v40, s[44:45]
	v_max_i32_e32 v40, v44, v53
	v_cndmask_b32_e32 v45, s25, v47, vcc
	v_readlane_b32 s25, v11, 48
	v_mov_b32_e32 v42, s24
	v_readlane_b32 s24, v11, 17
	v_cndmask_b32_e64 v39, v40, v44, s[46:47]
	v_min_i32_e32 v40, v38, v45
	v_add3_u32 v45, v71, v16, v15
	v_cndmask_b32_e32 v42, s25, v42, vcc
	v_readlane_b32 s25, v11, 49
	v_xor3_b32 v15, v19, v16, v15
	v_cndmask_b32_e64 v38, v40, v38, s[46:47]
	v_max_i32_e32 v40, v39, v54
	v_min_u32_e32 v44, v27, v69
	v_cndmask_b32_e64 v39, v40, v39, s[34:35]
	v_min_i32_e32 v40, v38, v42
	v_mov_b32_e32 v42, s24
	v_readlane_b32 s24, v11, 18
	v_cndmask_b32_e64 v27, v44, v27, s[8:9]
	v_max_i32_e32 v19, v39, v55
	v_cndmask_b32_e64 v16, v40, v38, s[34:35]
	v_cndmask_b32_e32 v38, s25, v42, vcc
	v_readlane_b32 s25, v11, 50
	v_add3_u32 v40, v45, v14, v12
	v_cndmask_b32_e64 v19, v19, v39, s[36:37]
	v_mov_b32_e32 v39, s24
	v_min_i32_e32 v38, v16, v38
	v_readlane_b32 s24, v11, 19
	v_add3_u32 v40, v40, v13, v17
	v_xor3_b32 v12, v15, v14, v12
	v_cndmask_b32_e32 v39, s25, v39, vcc
	v_cndmask_b32_e64 v16, v38, v16, s[36:37]
	v_max_i32_e32 v38, v19, v56
	v_readlane_b32 s25, v11, 51
	v_add3_u32 v14, v40, v22, v18
	v_xor3_b32 v12, v12, v13, v17
	v_min_u32_e32 v44, v27, v63
	v_cndmask_b32_e64 v19, v38, v19, s[28:29]
	v_min_i32_e32 v38, v16, v39
	v_mov_b32_e32 v39, s24
	v_readlane_b32 s24, v11, 20
	v_add3_u32 v13, v14, v23, v20
	v_xor3_b32 v12, v12, v22, v18
	v_cndmask_b32_e64 v16, v38, v16, s[28:29]
	v_max_i32_e32 v38, v19, v57
	v_cndmask_b32_e32 v39, s25, v39, vcc
	v_readlane_b32 s25, v11, 52
	v_xor3_b32 v12, v12, v23, v20
	v_and_b32_e32 v22, v24, v57
	v_cndmask_b32_e64 v19, v38, v19, s[26:27]
	v_min_i32_e32 v38, v16, v39
	v_mov_b32_e32 v39, s24
	v_readlane_b32 s24, v11, 21
	v_and_b32_e32 v23, v26, v59
	v_max_i32_e32 v15, v19, v58
	v_cndmask_b32_e64 v16, v38, v16, s[26:27]
	v_cndmask_b32_e32 v38, s25, v39, vcc
	v_readlane_b32 s25, v11, 53
	v_cndmask_b32_e64 v27, v44, v27, s[4:5]
	v_cndmask_b32_e64 v15, v15, v19, s[20:21]
	v_min_i32_e32 v19, v16, v38
	v_mov_b32_e32 v38, s24
	v_max_i32_e32 v14, v15, v59
	v_cndmask_b32_e64 v16, v19, v16, s[20:21]
	v_cndmask_b32_e32 v17, s25, v38, vcc
	v_readlane_b32 s20, v11, 22
	v_cndmask_b32_e64 v14, v14, v15, s[22:23]
	v_readlane_b32 s21, v11, 54
	v_and_b32_e32 v19, v25, v54
	v_min_i32_e32 v15, v16, v17
	v_mov_b32_e32 v17, s20
	v_max_i32_e32 v18, v14, v60
	v_readlane_b32 s20, v11, 23
	v_add3_u32 v13, v13, v19, v21
	v_cndmask_b32_e64 v15, v15, v16, s[22:23]
	v_cndmask_b32_e32 v16, s21, v17, vcc
	v_cndmask_b32_e64 v14, v18, v14, s[16:17]
	v_readlane_b32 s21, v11, 55
	v_mov_b32_e32 v18, s20
	v_and_b32_e32 v17, v28, v56
	v_min_i32_e32 v16, v15, v16
	v_max_i32_e32 v20, v14, v61
	v_xor3_b32 v12, v12, v19, v21
	v_and_b32_e32 v21, v29, v61
	v_add3_u32 v13, v13, v17, v22
	v_cndmask_b32_e64 v15, v16, v15, s[16:17]
	v_cndmask_b32_e32 v16, s21, v18, vcc
	v_readlane_b32 s16, v11, 24
	v_cndmask_b32_e64 v14, v20, v14, s[18:19]
	v_readlane_b32 s17, v11, 56
	v_and_b32_e32 v18, v30, v58
	v_min_i32_e32 v16, v15, v16
	v_mov_b32_e32 v20, s16
	v_max_i32_e32 v19, v14, v62
	v_readlane_b32 s16, v11, 25
	v_add3_u32 v13, v13, v18, v23
	v_cndmask_b32_e64 v15, v16, v15, s[18:19]
	v_cndmask_b32_e32 v16, s17, v20, vcc
	v_cndmask_b32_e64 v14, v19, v14, s[12:13]
	v_readlane_b32 s17, v11, 57
	v_mov_b32_e32 v19, s16
	v_and_b32_e32 v20, v32, v60
	v_min_i32_e32 v16, v15, v16
	v_xor3_b32 v12, v12, v17, v22
	v_max_i32_e32 v17, v14, v67
	v_and_b32_e32 v22, v31, v67
	v_add3_u32 v13, v13, v20, v21
	v_cndmask_b32_e64 v15, v16, v15, s[12:13]
	v_cndmask_b32_e32 v16, s17, v19, vcc
	v_readlane_b32 s12, v11, 26
	v_and_b32_e32 v19, v33, v62
	v_cndmask_b32_e64 v14, v17, v14, s[14:15]
	v_readlane_b32 s13, v11, 58
	v_min_i32_e32 v16, v15, v16
	v_mov_b32_e32 v17, s12
	v_xor3_b32 v12, v12, v18, v23
	v_add3_u32 v13, v13, v19, v22
	v_max_i32_e32 v18, v14, v68
	v_cndmask_b32_e64 v15, v16, v15, s[14:15]
	v_cndmask_b32_e32 v16, s13, v17, vcc
	v_and_b32_e32 v17, v34, v68
	v_and_b32_e32 v23, v35, v64
	v_readlane_b32 s12, v11, 27
	v_xor3_b32 v12, v12, v20, v21
	v_cndmask_b32_e64 v14, v18, v14, s[6:7]
	v_min_i32_e32 v16, v15, v16
	v_add3_u32 v13, v13, v17, v23
	v_and_b32_e32 v18, v36, v65
	v_and_b32_e32 v20, v37, v69
	v_readlane_b32 s13, v11, 59
	v_mov_b32_e32 v21, s12
	v_xor3_b32 v12, v12, v19, v22
	v_cndmask_b32_e64 v15, v16, v15, s[6:7]
	v_add3_u32 v16, v13, v18, v20
	v_max_i32_e32 v13, v14, v64
	v_cndmask_b32_e32 v19, s13, v21, vcc
	v_readlane_b32 s6, v11, 28
	v_readlane_b32 s7, v11, 60
	v_xor3_b32 v17, v12, v17, v23
	v_cndmask_b32_e64 v21, v13, v14, s[2:3]
	v_min_i32_e32 v14, v15, v19
	v_mov_b32_e32 v19, s6
	v_min_u32_e32 v12, v27, v66
	v_xor3_b32 v17, v17, v18, v20
	v_cndmask_b32_e64 v22, v14, v15, s[2:3]
	v_add_nc_u32_e32 v14, 4, v0
	v_mov_b32_e32 v15, v1
	v_cndmask_b32_e32 v19, s7, v19, vcc
	v_readlane_b32 s2, v11, 29
	v_cndmask_b32_e64 v13, v12, v27, s[0:1]
	v_max_i32_e32 v12, v21, v65
	v_lshlrev_b64 v[14:15], 2, v[14:15]
	v_min_i32_e32 v19, v22, v19
	v_readlane_b32 s3, v11, 61
	v_mov_b32_e32 v23, s2
	v_cndmask_b32_e64 v21, v12, v21, s[10:11]
	v_add3_u32 v12, v16, v2, v41
	v_cndmask_b32_e64 v19, v19, v22, s[10:11]
	v_cndmask_b32_e32 v22, s3, v23, vcc
	v_add_co_u32 v14, s[2:3], v14, s66
	v_max_i32_e32 v16, v21, v69
	v_add_co_ci_u32_e64 v15, null, s67, v15, s[2:3]
	v_readlane_b32 s2, v11, 30
	v_min_i32_e32 v18, v19, v22
	v_cndmask_b32_e64 v20, v16, v21, s[8:9]
	v_readlane_b32 s3, v11, 62
	v_xor3_b32 v16, v17, v2, v41
	v_mov_b32_e32 v21, s2
	v_cndmask_b32_e64 v19, v18, v19, s[8:9]
	v_max_i32_e32 v2, v20, v63
	v_readlane_b32 s2, v11, 31
	v_add_nc_u32_e32 v17, 6, v0
	v_cndmask_b32_e32 v21, s3, v21, vcc
	v_mov_b32_e32 v18, v1
	v_cndmask_b32_e64 v2, v2, v20, s[4:5]
	v_readlane_b32 s3, v11, 63
	v_mov_b32_e32 v11, s2
	v_min_i32_e32 v20, v19, v21
	v_add_nc_u32_e32 v0, 8, v0
	v_lshlrev_b64 v[17:18], 2, v[17:18]
	v_max_i32_e32 v21, v2, v66
	v_cndmask_b32_e32 v11, s3, v11, vcc
	v_cndmask_b32_e64 v22, v20, v19, s[4:5]
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_cndmask_b32_e64 v21, v21, v2, s[0:1]
	v_add_co_u32 v19, vcc, v17, s66
	v_min_i32_e32 v2, v22, v11
	v_add_co_ci_u32_e64 v20, null, s67, v18, vcc
	v_add_co_u32 v0, vcc, v0, s66
	v_mov_b32_e32 v17, v12
	v_add_co_ci_u32_e64 v1, null, s67, v1, vcc
	v_cndmask_b32_e64 v22, v2, v22, s[0:1]
	global_store_dwordx2 v[3:4], v[12:13], off
	global_store_dwordx2 v[5:6], v[7:8], off
	global_store_dwordx2 v[14:15], v[9:10], off
	global_store_dwordx2 v[19:20], v[16:17], off
	global_store_dwordx2 v[0:1], v[21:22], off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 77
		.amdhsa_next_free_sgpr 74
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
	.set k_redux.num_vgpr, 77
	.set k_redux.num_agpr, 0
	.set k_redux.numbered_sgpr, 74
	.set k_redux.num_named_barrier, 0
	.set k_redux.private_seg_size, 0
	.set k_redux.uses_vcc, 1
	.set k_redux.uses_flat_scratch, 0
	.set k_redux.has_dyn_sized_stack, 0
	.set k_redux.has_recursion, 0
	.set k_redux.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 7052
; TotalNumSgprs: 76
; NumVgprs: 77
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 19
; NumSGPRsForWavesPerEU: 76
; NumVGPRsForWavesPerEU: 77
; Occupancy: 6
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
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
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
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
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
		.amdhsa_wavefront_size32 0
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
; VGPRBlocks: 1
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
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v6, -1, 0
	v_mbcnt_hi_u32_b32 v10, -1, v6
	v_or_b32_e32 v6, 16, v10
	v_and_b32_e32 v11, 32, v10
	v_and_b32_e32 v13, 31, v10
	v_and_or_b32 v6, v6, 31, v11
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s4, v[0:1]
	v_mov_b32_e32 v5, 0
	v_lshlrev_b32_e32 v12, 2, v6
	v_lshlrev_b64 v[0:1], 3, v[4:5]
	v_lshlrev_b64 v[2:3], 2, v[4:5]
	v_mul_lo_u32 v4, v4, 6
	v_add_co_u32 v0, vcc, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc
	v_cmp_gt_u32_e64 s[0:1], 30, v13
	v_sub_co_u32 v2, vcc, v0, v2
	v_sub_co_ci_u32_e64 v3, null, v1, v3, vcc
	v_cmp_gt_u32_e32 vcc, 24, v13
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	global_load_dword v2, v[2:3], off
	global_load_dwordx2 v[0:1], v[0:1], off
	s_waitcnt vmcnt(1)
	v_bfe_u32 v2, v2, 5, 16
	s_waitcnt vmcnt(0)
	v_mad_u64_u32 v[8:9], null, 0x7f4a7c15, v0, 0
	v_mul_lo_u32 v15, 0x7f4a7c15, v1
	v_mul_lo_u32 v16, 0x9e3779b9, v0
	v_cvt_f64_u32_e32 v[2:3], v2
	v_fma_f64 v[2:3], v[2:3], 0.5, 0xc08f4000
	ds_bpermute_b32 v7, v12, v3
	ds_bpermute_b32 v6, v12, v2
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[2:3], v[2:3], v[6:7]
	v_add_nc_u32_e32 v6, 8, v10
	v_cndmask_b32_e32 v6, v10, v6, vcc
	v_cmp_gt_u32_e32 vcc, 28, v13
	v_and_or_b32 v6, v6, 31, v11
	v_lshlrev_b32_e32 v14, 2, v6
	ds_bpermute_b32 v7, v14, v3
	ds_bpermute_b32 v6, v14, v2
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[0:1], v[2:3], v[6:7]
	ds_bpermute_b32 v2, v12, v8
	v_add3_u32 v6, v9, v16, v15
	v_add_nc_u32_e32 v3, 4, v10
	ds_bpermute_b32 v7, v12, v6
	v_cndmask_b32_e32 v3, v10, v3, vcc
	v_and_or_b32 v3, v3, 31, v11
	v_lshlrev_b32_e32 v9, 2, v3
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v8, vcc, v8, v2
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc
	ds_bpermute_b32 v3, v9, v1
	ds_bpermute_b32 v2, v9, v0
	ds_bpermute_b32 v12, v14, v8
	v_add_co_u32 v8, vcc, v8, 0
	s_waitcnt lgkmcnt(3)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc
	ds_bpermute_b32 v7, v14, v6
	v_add_nc_u32_e32 v14, 2, v10
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[0:1], v[0:1], v[2:3]
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v2, vcc, v8, v12
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc
	v_cndmask_b32_e64 v3, v10, v14, s[0:1]
	ds_bpermute_b32 v8, v9, v2
	v_add_co_u32 v12, vcc, v2, 0
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc
	v_and_or_b32 v2, v3, 31, v11
	v_add_nc_u32_e32 v14, 1, v10
	ds_bpermute_b32 v7, v9, v6
	v_lshlrev_b32_e32 v9, 2, v2
	ds_bpermute_b32 v3, v9, v1
	ds_bpermute_b32 v2, v9, v0
	s_waitcnt lgkmcnt(3)
	v_add_co_u32 v8, vcc, v12, v8
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc
	v_and_b32_e32 v12, 31, v14
	ds_bpermute_b32 v14, v9, v8
	v_add_co_u32 v8, vcc, v8, 0
	s_waitcnt lgkmcnt(3)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc
	v_cmp_ne_u32_e32 vcc, 31, v13
	ds_bpermute_b32 v9, v9, v6
	v_cndmask_b32_e32 v7, 31, v12, vcc
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_or_b32_e32 v0, v7, v11
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v1, vcc, v8, v14
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc
	ds_bpermute_b32 v8, v0, v1
	v_add_co_u32 v1, vcc, v1, 0
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v9, null, v6, v9, vcc
	ds_bpermute_b32 v11, v0, v9
	ds_bpermute_b32 v7, v0, v3
	ds_bpermute_b32 v6, v0, v2
	v_lshlrev_b32_e32 v0, 2, v10
	v_and_b32_e32 v0, 0xfc, v0
	s_waitcnt lgkmcnt(3)
	v_add_co_u32 v8, vcc, v1, v8
	v_add_co_ci_u32_e64 v1, null, 0, v9, vcc
	v_xor_b32_e32 v9, 12, v0
	v_add_co_u32 v0, vcc, v8, 0
	s_waitcnt lgkmcnt(2)
	v_add_co_ci_u32_e64 v1, null, v1, v11, vcc
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[2:3], v[2:3], v[6:7]
	ds_bpermute_b32 v6, v9, v8
	v_add_co_u32 v4, vcc, v4, s2
	ds_bpermute_b32 v7, v9, v1
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc
	global_store_dwordx4 v[4:5], v[0:3], off
	s_waitcnt lgkmcnt(0)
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 17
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
.Lfunc_end19:
	.size	k_shfl64, .Lfunc_end19-k_shfl64
                                        ; -- End function
	.set k_shfl64.num_vgpr, 17
	.set k_shfl64.num_agpr, 0
	.set k_shfl64.numbered_sgpr, 8
	.set k_shfl64.num_named_barrier, 0
	.set k_shfl64.private_seg_size, 0
	.set k_shfl64.uses_vcc, 1
	.set k_shfl64.uses_flat_scratch, 0
	.set k_shfl64.has_dyn_sized_stack, 0
	.set k_shfl64.has_recursion, 0
	.set k_shfl64.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 836
; TotalNumSgprs: 10
; NumVgprs: 17
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 17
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
	v_add_co_u32 v2, vcc, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc
	global_load_dword v10, v[2:3], off
	v_mbcnt_lo_u32_b32 v2, -1, 0
	v_mbcnt_hi_u32_b32 v2, -1, v2
	v_and_b32_e32 v2, 32, v2
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 48, v10
	v_cmp_ne_u32_e32 vcc, 0, v3
	v_bcnt_u32_b32 v3, v10, 0
	v_lshrrev_b64 v[4:5], v2, vcc
	v_add_co_u32 v8, vcc, v0, s2
	v_add_co_ci_u32_e64 v9, null, s3, v1, vcc
	v_ffbl_b32_e32 v0, v10
	v_ffbl_b32_e32 v5, v4
	v_cmp_ne_u32_e32 vcc, 0, v4
	v_ffbh_u32_e32 v11, v4
	v_ffbh_u32_e32 v1, v10
	v_add_nc_u32_e32 v0, 1, v0
	v_add_nc_u32_e32 v12, 1, v5
	v_bfrev_b32_e32 v6, v4
	v_bcnt_u32_b32 v7, v4, 0
	v_min_u32_e32 v5, 32, v11
	v_bfrev_b32_e32 v2, v10
	v_cndmask_b32_e32 v4, 0, v12, vcc
	v_cmp_ne_u32_e32 vcc, 0, v10
	v_min_u32_e32 v1, 32, v1
	v_cndmask_b32_e32 v0, 0, v0, vcc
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end20:
	.size	k_bits, .Lfunc_end20-k_bits
                                        ; -- End function
	.set k_bits.num_vgpr, 13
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
; codeLenInByte = 236
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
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
	.globl	k_div_d                         ; -- Begin function k_div_d
	.p2align	8
	.type	k_div_d,@function
k_div_d:                                ; @k_div_d
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[60:63], s[4:5], 0x0
                                        ; implicit-def: $vgpr6
                                        ; implicit-def: $vgpr4
                                        ; implicit-def: $vgpr8
                                        ; implicit-def: $vgpr7
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[2:3], 2, v[1:2]
	v_add_co_u32 v2, vcc, v2, s60
	v_add_co_ci_u32_e64 v3, null, s61, v3, vcc
	global_load_dword v2, v[2:3], off
	v_and_b32_e32 v3, 1, v0
	v_and_b32_e32 v0, 31, v0
	v_cmp_eq_u32_e32 vcc, 1, v3
	v_cmp_eq_u32_e64 s[0:1], 10, v0
	v_mbcnt_lo_u32_b32 v0, -1, 0
	s_or_b64 s[0:1], s[0:1], vcc
	v_mbcnt_hi_u32_b32 v0, -1, v0
	v_cndmask_b32_e64 v3, 0, 1, s[0:1]
	s_xor_b64 s[0:1], s[0:1], -1
	v_and_b32_e32 v0, 32, v0
	v_cmp_ne_u32_e32 vcc, 0, v3
                                        ; implicit-def: $vgpr3
	s_and_saveexec_b64 s[2:3], s[0:1]
	s_xor_b64 s[60:61], exec, s[2:3]
	s_cbranch_execz .LBB21_2
; %bb.1:                                ; %_L__BB21_1
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 1, v2
	v_lshrrev_b64 v[6:7], v0, vcc
	v_lshrrev_b64 v[3:4], v0, exec
	v_readlane_b32 s11, v2, 32
	v_readlane_b32 s12, v2, 2
	v_readlane_b32 s0, v5, 0
	v_readlane_b32 s2, v5, 1
	v_readlane_b32 s3, v5, 32
	v_not_b32_e32 v4, v6
	v_readlane_b32 s4, v5, 33
	v_mov_b32_e32 v7, s0
	v_cmp_eq_u32_e64 s[0:1], 0, v0
	v_mov_b32_e32 v9, s2
	v_and_b32_e32 v6, v3, v4
	v_readlane_b32 s2, v2, 0
	v_readlane_b32 s9, v5, 2
	v_cndmask_b32_e64 v8, s3, v7, s[0:1]
	v_readlane_b32 s3, v2, 1
	v_cndmask_b32_e64 v7, s4, v9, s[0:1]
	v_and_b32_e32 v9, 1, v6
	v_mov_b32_e32 v11, s2
	v_cmp_eq_u32_e64 s[6:7], v5, v8
	v_readlane_b32 s2, v2, 33
	v_mov_b32_e32 v8, s3
	v_cmp_eq_u32_e64 s[4:5], v5, v7
	v_cndmask_b32_e64 v7, s11, v11, s[0:1]
	v_and_b32_e32 v10, 2, v6
	v_mov_b32_e32 v12, s9
	v_cndmask_b32_e64 v8, s2, v8, s[0:1]
	v_cmp_eq_u32_e64 s[2:3], 1, v9
	v_readlane_b32 s9, v2, 34
	v_mov_b32_e32 v9, s12
	v_readlane_b32 s8, v5, 34
	v_readlane_b32 s10, v5, 3
	v_cndmask_b32_e64 v11, -1, v7, s[2:3]
	s_and_b64 s[6:7], s[6:7], s[2:3]
	v_cndmask_b32_e64 v9, s9, v9, s[0:1]
	v_cndmask_b32_e64 v15, 0, 1, s[6:7]
	v_readlane_b32 s9, v2, 3
	v_min_u32_e32 v14, v11, v8
	v_cmp_ne_u32_e64 s[6:7], 0, v10
	v_and_b32_e32 v13, 4, v6
	v_cndmask_b32_e64 v12, s8, v12, s[0:1]
	v_readlane_b32 s8, v2, 35
	v_readlane_b32 s11, v5, 35
	v_cndmask_b32_e64 v10, v11, v14, s[6:7]
	v_mov_b32_e32 v11, s9
	v_mov_b32_e32 v14, s10
	s_and_b64 s[4:5], s[6:7], s[4:5]
	v_readlane_b32 s14, v5, 4
	v_min_u32_e32 v16, v10, v9
	v_cndmask_b32_e64 v11, s8, v11, s[0:1]
	v_cmp_ne_u32_e64 s[8:9], 0, v13
	v_cndmask_b32_e64 v17, 0, 2, s[4:5]
	v_cmp_eq_u32_e64 s[4:5], v5, v12
	v_and_b32_e32 v18, 8, v6
	v_readlane_b32 s15, v2, 4
	v_cndmask_b32_e64 v13, v10, v16, s[8:9]
	v_cndmask_b32_e64 v10, s11, v14, s[0:1]
	v_readlane_b32 s16, v5, 36
	s_and_b64 s[4:5], s[8:9], s[4:5]
	v_cmp_ne_u32_e64 s[10:11], 0, v18
	v_min_u32_e32 v14, v13, v11
	v_cmp_eq_u32_e64 s[12:13], v5, v10
	v_mov_b32_e32 v10, s14
	v_cndmask_b32_e64 v16, 0, 4, s[4:5]
	v_readlane_b32 s4, v5, 5
	v_or_b32_e32 v12, v17, v15
	v_readlane_b32 s14, v2, 36
	v_mov_b32_e32 v15, s15
	v_and_b32_e32 v17, 16, v6
	v_cndmask_b32_e64 v18, s16, v10, s[0:1]
	v_cndmask_b32_e64 v13, v13, v14, s[10:11]
	v_mov_b32_e32 v14, s4
	s_and_b64 s[4:5], s[10:11], s[12:13]
	v_cndmask_b32_e64 v10, s14, v15, s[0:1]
	v_cndmask_b32_e64 v15, 0, 8, s[4:5]
	v_cmp_ne_u32_e64 s[4:5], 0, v17
	v_cmp_eq_u32_e64 s[12:13], v5, v18
	v_readlane_b32 s14, v5, 37
	v_readlane_b32 s16, v2, 5
	v_min_u32_e32 v19, v13, v10
	v_or3_b32 v15, v12, v16, v15
	s_and_b64 s[12:13], s[4:5], s[12:13]
	v_cndmask_b32_e64 v14, s14, v14, s[0:1]
	v_readlane_b32 s18, v2, 37
	v_mov_b32_e32 v12, s16
	v_cndmask_b32_e64 v16, 0, 16, s[12:13]
	v_readlane_b32 s12, v2, 6
	v_and_b32_e32 v17, 32, v6
	v_cmp_eq_u32_e64 s[14:15], v5, v14
	v_cndmask_b32_e64 v14, v13, v19, s[4:5]
	v_cndmask_b32_e64 v12, s18, v12, s[0:1]
	v_readlane_b32 s13, v2, 38
	v_mov_b32_e32 v13, s12
	v_readlane_b32 s17, v5, 6
	v_readlane_b32 s16, v5, 38
	v_min_u32_e32 v20, v14, v12
	v_readlane_b32 s19, v5, 7
	v_cndmask_b32_e64 v13, s13, v13, s[0:1]
	v_cmp_ne_u32_e64 s[12:13], 0, v17
	v_mov_b32_e32 v18, s17
	v_and_b32_e32 v19, 64, v6
	v_readlane_b32 s18, v2, 7
	v_readlane_b32 s17, v5, 39
	v_cndmask_b32_e64 v17, v14, v20, s[12:13]
	v_cndmask_b32_e64 v18, s16, v18, s[0:1]
	s_and_b64 s[14:15], s[12:13], s[14:15]
	v_mov_b32_e32 v20, s19
	v_readlane_b32 s16, v2, 39
	v_mov_b32_e32 v14, s18
	v_min_u32_e32 v21, v17, v13
	v_cndmask_b32_e64 v22, 0, 32, s[14:15]
	v_cmp_ne_u32_e64 s[14:15], 0, v19
	v_readlane_b32 s22, v5, 8
	v_cmp_eq_u32_e64 s[18:19], v5, v18
	v_and_b32_e32 v23, 0x80, v6
	v_cndmask_b32_e64 v14, s16, v14, s[0:1]
	v_cndmask_b32_e64 v17, v17, v21, s[14:15]
	v_cndmask_b32_e64 v19, s17, v20, s[0:1]
	v_or3_b32 v16, v15, v16, v22
	v_readlane_b32 s23, v2, 8
	v_readlane_b32 s24, v5, 40
	v_mov_b32_e32 v15, s22
	s_and_b64 s[18:19], s[14:15], s[18:19]
	v_min_u32_e32 v18, v17, v14
	v_cmp_ne_u32_e64 s[16:17], 0, v23
	v_cmp_eq_u32_e64 s[20:21], v5, v19
	v_cndmask_b32_e64 v20, 0, 64, s[18:19]
	v_readlane_b32 s18, v5, 9
	v_readlane_b32 s22, v2, 40
	v_mov_b32_e32 v19, s23
	v_and_b32_e32 v21, 0x100, v6
	v_cndmask_b32_e64 v22, s24, v15, s[0:1]
	v_cndmask_b32_e64 v17, v17, v18, s[16:17]
	v_mov_b32_e32 v18, s18
	s_and_b64 s[18:19], s[16:17], s[20:21]
	v_cndmask_b32_e64 v15, s22, v19, s[0:1]
	v_cndmask_b32_e64 v19, 0, 0x80, s[18:19]
	v_cmp_ne_u32_e64 s[18:19], 0, v21
	v_cmp_eq_u32_e64 s[20:21], v5, v22
	v_readlane_b32 s22, v5, 41
	v_readlane_b32 s24, v2, 9
	v_min_u32_e32 v23, v17, v15
	v_or3_b32 v19, v16, v20, v19
	s_and_b64 s[20:21], s[18:19], s[20:21]
	v_cndmask_b32_e64 v18, s22, v18, s[0:1]
	v_readlane_b32 s26, v2, 41
	v_mov_b32_e32 v16, s24
	v_cndmask_b32_e64 v20, 0, 0x100, s[20:21]
	v_readlane_b32 s20, v2, 10
	v_and_b32_e32 v21, 0x200, v6
	v_cmp_eq_u32_e64 s[22:23], v5, v18
	v_cndmask_b32_e64 v18, v17, v23, s[18:19]
	v_cndmask_b32_e64 v16, s26, v16, s[0:1]
	v_readlane_b32 s21, v2, 42
	v_mov_b32_e32 v17, s20
	v_readlane_b32 s25, v5, 10
	v_readlane_b32 s24, v5, 42
	v_min_u32_e32 v24, v18, v16
	v_readlane_b32 s27, v5, 11
	v_cndmask_b32_e64 v17, s21, v17, s[0:1]
	v_cmp_ne_u32_e64 s[20:21], 0, v21
	v_mov_b32_e32 v22, s25
	v_and_b32_e32 v23, 0x400, v6
	v_readlane_b32 s26, v2, 11
	v_readlane_b32 s25, v5, 43
	v_cndmask_b32_e64 v21, v18, v24, s[20:21]
	v_cndmask_b32_e64 v22, s24, v22, s[0:1]
	s_and_b64 s[22:23], s[20:21], s[22:23]
	v_mov_b32_e32 v24, s27
	v_readlane_b32 s24, v2, 43
	v_mov_b32_e32 v18, s26
	v_min_u32_e32 v25, v21, v17
	v_cndmask_b32_e64 v26, 0, 0x200, s[22:23]
	v_cmp_ne_u32_e64 s[22:23], 0, v23
	v_readlane_b32 s30, v5, 12
	v_cmp_eq_u32_e64 s[26:27], v5, v22
	v_and_b32_e32 v27, 0x800, v6
	v_cndmask_b32_e64 v18, s24, v18, s[0:1]
	v_cndmask_b32_e64 v21, v21, v25, s[22:23]
	v_cndmask_b32_e64 v23, s25, v24, s[0:1]
	v_or3_b32 v20, v19, v20, v26
	v_readlane_b32 s31, v2, 12
	v_readlane_b32 s33, v5, 44
	v_mov_b32_e32 v19, s30
	s_and_b64 s[26:27], s[22:23], s[26:27]
	v_min_u32_e32 v22, v21, v18
	v_cmp_ne_u32_e64 s[24:25], 0, v27
	v_cmp_eq_u32_e64 s[28:29], v5, v23
	v_cndmask_b32_e64 v24, 0, 0x400, s[26:27]
	v_readlane_b32 s26, v5, 13
	v_readlane_b32 s30, v2, 44
	v_mov_b32_e32 v23, s31
	v_and_b32_e32 v25, 0x1000, v6
	v_cndmask_b32_e64 v26, s33, v19, s[0:1]
	v_cndmask_b32_e64 v21, v21, v22, s[24:25]
	v_mov_b32_e32 v22, s26
	s_and_b64 s[26:27], s[24:25], s[28:29]
	v_cndmask_b32_e64 v19, s30, v23, s[0:1]
	v_cndmask_b32_e64 v23, 0, 0x800, s[26:27]
	v_cmp_ne_u32_e64 s[26:27], 0, v25
	v_cmp_eq_u32_e64 s[28:29], v5, v26
	v_readlane_b32 s30, v5, 45
	v_readlane_b32 s33, v2, 13
	v_min_u32_e32 v27, v21, v19
	v_or3_b32 v23, v20, v24, v23
	s_and_b64 s[28:29], s[26:27], s[28:29]
	v_cndmask_b32_e64 v22, s30, v22, s[0:1]
	v_readlane_b32 s35, v2, 45
	v_mov_b32_e32 v20, s33
	v_cndmask_b32_e64 v24, 0, 0x1000, s[28:29]
	v_readlane_b32 s28, v2, 14
	v_and_b32_e32 v25, 0x2000, v6
	v_readlane_b32 s34, v5, 14
	v_cmp_eq_u32_e64 s[30:31], v5, v22
	v_cndmask_b32_e64 v22, v21, v27, s[26:27]
	v_cndmask_b32_e64 v21, s35, v20, s[0:1]
	v_readlane_b32 s29, v2, 46
	v_mov_b32_e32 v20, s28
	v_readlane_b32 s33, v5, 46
	v_readlane_b32 s36, v5, 15
	v_mov_b32_e32 v26, s34
	v_min_u32_e32 v28, v22, v21
	v_cndmask_b32_e64 v20, s29, v20, s[0:1]
	v_readlane_b32 s35, v2, 15
	v_cmp_ne_u32_e64 s[28:29], 0, v25
	v_and_b32_e32 v27, 0x4000, v6
	v_readlane_b32 s34, v5, 47
	v_cndmask_b32_e64 v26, s33, v26, s[0:1]
	v_readlane_b32 s33, v2, 47
	v_cndmask_b32_e64 v25, v22, v28, s[28:29]
	v_mov_b32_e32 v28, s36
	v_mov_b32_e32 v22, s35
	s_and_b64 s[30:31], s[28:29], s[30:31]
	v_readlane_b32 s40, v2, 16
	v_min_u32_e32 v29, v25, v20
	v_cndmask_b32_e64 v30, 0, 0x2000, s[30:31]
	v_cndmask_b32_e64 v22, s33, v22, s[0:1]
	v_cmp_ne_u32_e64 s[30:31], 0, v27
	v_cndmask_b32_e64 v27, s34, v28, s[0:1]
	v_readlane_b32 s33, v5, 16
	v_and_b32_e32 v31, 0x8000, v6
	v_cmp_eq_u32_e64 s[36:37], v5, v26
	v_cndmask_b32_e64 v25, v25, v29, s[30:31]
	v_or3_b32 v26, v23, v24, v30
	v_cmp_eq_u32_e64 s[38:39], v5, v27
	v_readlane_b32 s41, v5, 48
	v_mov_b32_e32 v23, s33
	v_readlane_b32 s33, v2, 48
	v_mov_b32_e32 v27, s40
	v_cmp_ne_u32_e64 s[34:35], 0, v31
	v_min_u32_e32 v24, v25, v22
	v_readlane_b32 s40, v5, 17
	v_cndmask_b32_e64 v30, s41, v23, s[0:1]
	v_cndmask_b32_e64 v23, s33, v27, s[0:1]
	v_readlane_b32 s33, v2, 17
	s_and_b64 s[36:37], s[30:31], s[36:37]
	v_and_b32_e32 v29, 0x10000, v6
	v_cndmask_b32_e64 v28, 0, 0x4000, s[36:37]
	s_and_b64 s[36:37], s[34:35], s[38:39]
	v_cndmask_b32_e64 v25, v25, v24, s[34:35]
	v_cndmask_b32_e64 v27, 0, 0x8000, s[36:37]
	v_readlane_b32 s36, v2, 49
	v_mov_b32_e32 v24, s33
	v_readlane_b32 s33, v5, 49
	v_mov_b32_e32 v32, s40
	v_min_u32_e32 v31, v25, v23
	v_cmp_eq_u32_e64 s[40:41], v5, v30
	v_cndmask_b32_e64 v24, s36, v24, s[0:1]
	v_cmp_ne_u32_e64 s[36:37], 0, v29
	v_cndmask_b32_e64 v30, s33, v32, s[0:1]
	v_readlane_b32 s33, v5, 18
	v_and_b32_e32 v29, 0x20000, v6
	v_or3_b32 v26, v26, v28, v27
	v_cndmask_b32_e64 v25, v25, v31, s[36:37]
	v_readlane_b32 s44, v5, 50
	v_readlane_b32 s45, v5, 19
	v_mov_b32_e32 v28, s33
	v_cmp_ne_u32_e64 s[38:39], 0, v29
	v_cmp_eq_u32_e64 s[42:43], v5, v30
	v_min_u32_e32 v27, v25, v24
	v_readlane_b32 s33, v5, 51
	v_mov_b32_e32 v31, s45
	v_cndmask_b32_e64 v28, s44, v28, s[0:1]
	v_readlane_b32 s44, v2, 18
	s_and_b64 s[40:41], s[36:37], s[40:41]
	v_cndmask_b32_e64 v27, v25, v27, s[38:39]
	v_cndmask_b32_e64 v29, 0, 0x10000, s[40:41]
	s_and_b64 s[40:41], s[38:39], s[42:43]
	v_mov_b32_e32 v25, s44
	v_cndmask_b32_e64 v32, 0, 0x20000, s[40:41]
	v_readlane_b32 s40, v2, 50
	v_cndmask_b32_e64 v31, s33, v31, s[0:1]
	v_readlane_b32 s33, v2, 19
	v_and_b32_e32 v30, 0x40000, v6
	v_or3_b32 v29, v26, v29, v32
	v_cndmask_b32_e64 v25, s40, v25, s[0:1]
	v_readlane_b32 s40, v2, 51
	v_mov_b32_e32 v26, s33
	v_cmp_eq_u32_e64 s[42:43], v5, v28
	v_and_b32_e32 v33, 0x80000, v6
	v_min_u32_e32 v28, v27, v25
	v_readlane_b32 s33, v5, 20
	v_cndmask_b32_e64 v26, s40, v26, s[0:1]
	v_cmp_ne_u32_e64 s[40:41], 0, v30
	v_readlane_b32 s44, v2, 20
	v_cmp_eq_u32_e64 s[46:47], v5, v31
	v_readlane_b32 s45, v5, 52
	v_readlane_b32 s48, v2, 52
	v_cndmask_b32_e64 v28, v27, v28, s[40:41]
	s_and_b64 s[42:43], s[40:41], s[42:43]
	v_mov_b32_e32 v27, s44
	v_mov_b32_e32 v30, s33
	v_cndmask_b32_e64 v32, 0, 0x40000, s[42:43]
	v_min_u32_e32 v31, v28, v26
	v_cmp_ne_u32_e64 s[42:43], 0, v33
	v_cndmask_b32_e64 v27, s48, v27, s[0:1]
	v_readlane_b32 s33, v5, 21
	v_readlane_b32 s48, v2, 21
	v_cndmask_b32_e64 v30, s45, v30, s[0:1]
	v_cndmask_b32_e64 v31, v28, v31, s[42:43]
	v_and_b32_e32 v28, 0x100000, v6
	s_and_b64 s[46:47], s[42:43], s[46:47]
	v_readlane_b32 s50, v2, 53
	v_cndmask_b32_e64 v34, 0, 0x80000, s[46:47]
	v_min_u32_e32 v33, v31, v27
	v_cmp_ne_u32_e64 s[44:45], 0, v28
	v_mov_b32_e32 v28, s48
	v_readlane_b32 s46, v5, 53
	v_cmp_eq_u32_e64 s[48:49], v5, v30
	v_mov_b32_e32 v30, s33
	v_cndmask_b32_e64 v31, v31, v33, s[44:45]
	v_and_b32_e32 v33, 0x200000, v6
	v_cndmask_b32_e64 v28, s50, v28, s[0:1]
	v_readlane_b32 s33, v2, 22
	v_cndmask_b32_e64 v30, s46, v30, s[0:1]
	v_or3_b32 v29, v29, v32, v34
	v_cmp_ne_u32_e64 s[46:47], 0, v33
	v_min_u32_e32 v32, v31, v28
	v_readlane_b32 s52, v2, 54
	v_cmp_eq_u32_e64 s[50:51], v5, v30
	v_mov_b32_e32 v33, s33
	s_and_b64 s[48:49], s[44:45], s[48:49]
	v_cndmask_b32_e64 v31, v31, v32, s[46:47]
	v_cndmask_b32_e64 v30, 0, 0x100000, s[48:49]
	s_and_b64 s[48:49], s[46:47], s[50:51]
	v_readlane_b32 s33, v5, 22
	v_cndmask_b32_e64 v32, 0, 0x200000, s[48:49]
	v_cndmask_b32_e64 v33, s52, v33, s[0:1]
	v_and_b32_e32 v34, 0x400000, v6
	v_readlane_b32 s51, v2, 23
	v_readlane_b32 s50, v5, 54
	v_or3_b32 v29, v29, v30, v32
	v_mov_b32_e32 v30, s33
	v_min_u32_e32 v32, v31, v33
	v_cmp_ne_u32_e64 s[48:49], 0, v34
	v_readlane_b32 s33, v2, 55
	v_mov_b32_e32 v34, s51
	v_cndmask_b32_e64 v30, s50, v30, s[0:1]
	v_readlane_b32 s54, v5, 55
	v_cndmask_b32_e64 v31, v31, v32, s[48:49]
	v_and_b32_e32 v32, 0x800000, v6
	v_cndmask_b32_e64 v34, s33, v34, s[0:1]
	v_readlane_b32 s33, v5, 23
	v_cmp_eq_u32_e64 s[52:53], v5, v30
	v_cndmask_b32_e64 v7, 0, v7, s[2:3]
	v_cmp_ne_u32_e64 s[50:51], 0, v32
	v_min_u32_e32 v30, v31, v34
	v_mov_b32_e32 v32, s33
	s_and_b64 s[52:53], s[48:49], s[52:53]
	v_readlane_b32 s33, v2, 24
	v_cndmask_b32_e64 v8, 0, v8, s[6:7]
	v_cndmask_b32_e64 v30, v31, v30, s[50:51]
	v_cndmask_b32_e64 v32, s54, v32, s[0:1]
	v_readlane_b32 s2, v2, 26
	v_readlane_b32 s56, v5, 57
	v_xor_b32_e32 v7, v8, v7
	v_cndmask_b32_e64 v8, 0, v9, s[8:9]
	v_cmp_eq_u32_e64 s[54:55], v5, v32
	v_cndmask_b32_e64 v32, 0, 0x400000, s[52:53]
	v_cndmask_b32_e64 v9, 0, v11, s[10:11]
	v_readlane_b32 s3, v2, 58
	v_mov_b32_e32 v11, s2
	s_and_b64 s[52:53], s[50:51], s[54:55]
	v_readlane_b32 s54, v2, 57
	v_cndmask_b32_e64 v31, 0, 0x800000, s[52:53]
	v_readlane_b32 s52, v2, 56
	v_xor3_b32 v7, v7, v8, v9
	v_and_b32_e32 v9, 0x4000000, v6
	v_readlane_b32 s6, v5, 26
	v_or3_b32 v29, v29, v32, v31
	v_mov_b32_e32 v31, s33
	v_and_b32_e32 v32, 0x1000000, v6
	v_readlane_b32 s33, v2, 25
	v_cndmask_b32_e64 v8, s3, v11, s[0:1]
	v_readlane_b32 s7, v5, 58
	v_cndmask_b32_e64 v31, s52, v31, s[0:1]
	v_cmp_ne_u32_e64 s[52:53], 0, v32
	v_mov_b32_e32 v32, s33
	v_readlane_b32 s33, v5, 25
	v_cmp_ne_u32_e64 s[2:3], 0, v9
	v_min_u32_e32 v35, v30, v31
	v_mov_b32_e32 v9, s6
	v_cndmask_b32_e64 v32, s54, v32, s[0:1]
	v_readlane_b32 s58, v5, 56
	v_readlane_b32 s6, v2, 27
	v_cndmask_b32_e64 v30, v30, v35, s[52:53]
	v_and_b32_e32 v35, 0x2000000, v6
	v_cndmask_b32_e64 v9, s7, v9, s[0:1]
	v_readlane_b32 s7, v2, 59
	v_readlane_b32 s10, v5, 27
	v_min_u32_e32 v36, v30, v32
	v_cmp_ne_u32_e64 s[54:55], 0, v35
	v_mov_b32_e32 v35, s33
	v_readlane_b32 s33, v5, 24
	v_cmp_eq_u32_e64 s[8:9], v5, v9
	v_mov_b32_e32 v9, s6
	v_cndmask_b32_e64 v30, v30, v36, s[54:55]
	v_cndmask_b32_e64 v35, s56, v35, s[0:1]
	v_readlane_b32 s11, v5, 59
	v_cndmask_b32_e64 v10, 0, v10, s[4:5]
	v_cndmask_b32_e64 v9, s7, v9, s[0:1]
	v_min_u32_e32 v11, v30, v8
	v_cmp_eq_u32_e64 s[56:57], v5, v35
	v_mov_b32_e32 v35, s33
	v_cndmask_b32_e64 v12, 0, v12, s[12:13]
	v_readlane_b32 s5, v2, 28
	v_cndmask_b32_e64 v11, v30, v11, s[2:3]
	v_and_b32_e32 v30, 0x8000000, v6
	v_cndmask_b32_e64 v35, s58, v35, s[0:1]
	s_and_b64 s[56:57], s[54:55], s[56:57]
	v_readlane_b32 s4, v5, 28
	v_cndmask_b32_e64 v36, 0, 0x2000000, s[56:57]
	v_cmp_ne_u32_e64 s[6:7], 0, v30
	v_cmp_eq_u32_e64 s[58:59], v5, v35
	v_mov_b32_e32 v30, s10
	v_xor3_b32 v7, v7, v10, v12
	v_cndmask_b32_e64 v10, 0, v13, s[14:15]
	v_readlane_b32 s13, v2, 60
	s_and_b64 s[58:59], s[52:53], s[58:59]
	v_cndmask_b32_e64 v30, s11, v30, s[0:1]
	v_cndmask_b32_e64 v35, 0, 0x1000000, s[58:59]
	v_mov_b32_e32 v12, s5
	v_cndmask_b32_e64 v13, 0, v14, s[16:17]
	v_readlane_b32 s12, v5, 60
	v_cmp_eq_u32_e64 s[10:11], v5, v30
	v_or3_b32 v29, v29, v35, v36
	v_min_u32_e32 v35, v11, v9
	v_mov_b32_e32 v14, s4
	v_and_b32_e32 v30, 0x10000000, v6
	v_cndmask_b32_e64 v12, s13, v12, s[0:1]
	v_xor3_b32 v7, v7, v10, v13
	v_cndmask_b32_e64 v11, v11, v35, s[6:7]
	s_and_b64 s[4:5], s[2:3], s[8:9]
	s_and_b64 s[8:9], s[6:7], s[10:11]
	v_cndmask_b32_e64 v15, 0, v15, s[18:19]
	v_cndmask_b32_e64 v16, 0, v16, s[20:21]
	v_readlane_b32 s11, v5, 29
	v_cndmask_b32_e64 v13, s12, v14, s[0:1]
	v_readlane_b32 s10, v2, 29
	v_cndmask_b32_e64 v10, 0, 0x4000000, s[4:5]
	v_min_u32_e32 v14, v11, v12
	v_cmp_ne_u32_e64 s[4:5], 0, v30
	v_readlane_b32 s12, v5, 61
	v_xor3_b32 v7, v7, v15, v16
	v_mov_b32_e32 v15, s11
	v_cndmask_b32_e64 v30, 0, 0x8000000, s[8:9]
	v_cmp_eq_u32_e64 s[8:9], v5, v13
	v_readlane_b32 s13, v2, 61
	v_mov_b32_e32 v13, s10
	v_cndmask_b32_e64 v16, 0, v17, s[22:23]
	v_cndmask_b32_e64 v17, 0, v18, s[24:25]
	v_and_b32_e32 v18, 0x20000000, v6
	v_cndmask_b32_e64 v11, v11, v14, s[4:5]
	v_cndmask_b32_e64 v14, s12, v15, s[0:1]
	v_cndmask_b32_e64 v13, s13, v13, s[0:1]
	v_xor3_b32 v7, v7, v16, v17
	v_cndmask_b32_e64 v15, 0, v19, s[26:27]
	v_cndmask_b32_e64 v16, 0, v21, s[28:29]
	v_cmp_ne_u32_e64 s[10:11], 0, v18
	v_cmp_eq_u32_e64 s[12:13], v5, v14
	v_min_u32_e32 v17, v11, v13
	v_cndmask_b32_e64 v14, 0, v20, s[30:31]
	v_xor3_b32 v7, v7, v15, v16
	v_cndmask_b32_e64 v15, 0, v22, s[34:35]
	s_and_b64 s[8:9], s[4:5], s[8:9]
	v_or3_b32 v10, v29, v10, v30
	v_cndmask_b32_e64 v16, 0, 0x10000000, s[8:9]
	s_and_b64 s[8:9], s[10:11], s[12:13]
	v_cndmask_b32_e64 v11, v11, v17, s[10:11]
	v_cndmask_b32_e64 v17, 0, 0x20000000, s[8:9]
	v_xor3_b32 v7, v7, v14, v15
	v_cndmask_b32_e64 v14, 0, v23, s[36:37]
	v_cndmask_b32_e64 v15, 0, v24, s[38:39]
	v_readlane_b32 s8, v2, 30
	v_or3_b32 v16, v10, v16, v17
	v_readlane_b32 s9, v5, 30
	v_cndmask_b32_e64 v10, 0, v25, s[40:41]
	v_xor3_b32 v7, v7, v14, v15
	v_cndmask_b32_e64 v15, 0, v26, s[42:43]
	v_readlane_b32 s12, v2, 62
	v_mov_b32_e32 v14, s8
	v_readlane_b32 s8, v5, 62
	v_mov_b32_e32 v17, s9
	v_xor3_b32 v7, v7, v10, v15
	v_cndmask_b32_e64 v10, 0, v27, s[44:45]
	v_cndmask_b32_e64 v15, 0, v28, s[46:47]
	v_and_b32_e32 v18, 2.0, v6
	v_cndmask_b32_e64 v14, s12, v14, s[0:1]
	v_cndmask_b32_e64 v17, s8, v17, s[0:1]
	v_readlane_b32 s14, v5, 31
	v_xor3_b32 v7, v7, v10, v15
	v_cndmask_b32_e64 v10, 0, v33, s[48:49]
	v_cndmask_b32_e64 v15, 0, v34, s[50:51]
	v_readlane_b32 s16, v2, 31
	v_min_u32_e32 v19, v11, v14
	v_cmp_ne_u32_e64 s[8:9], 0, v18
	v_cmp_eq_u32_e64 s[12:13], v5, v17
	v_readlane_b32 s15, v5, 63
	v_mov_b32_e32 v17, s14
	v_xor3_b32 v7, v7, v10, v15
	v_readlane_b32 s14, v2, 63
	v_mov_b32_e32 v15, s16
	v_cndmask_b32_e64 v10, 0, v31, s[52:53]
	v_cndmask_b32_e64 v18, 0, v32, s[54:55]
	v_cndmask_b32_e64 v11, v11, v19, s[8:9]
	v_cndmask_b32_e64 v17, s15, v17, s[0:1]
	v_cndmask_b32_e64 v15, s14, v15, s[0:1]
	v_cndmask_b32_e64 v8, 0, v8, s[2:3]
	v_xor3_b32 v7, v7, v10, v18
	v_cndmask_b32_e64 v9, 0, v9, s[6:7]
	v_bfe_u32 v2, v2, 1, 1
	v_min_u32_e32 v10, v11, v15
	v_cmp_gt_i32_e64 s[0:1], 0, v6
	v_cmp_eq_u32_e64 s[2:3], v5, v17
	v_xor3_b32 v5, v7, v8, v9
	v_cndmask_b32_e64 v7, 0, v12, s[4:5]
	v_ashrrev_i32_e32 v9, 31, v6
	v_cmp_ne_u32_e64 s[4:5], 0, v2
	v_cndmask_b32_e64 v8, 0, v13, s[10:11]
	s_and_b64 s[12:13], s[8:9], s[12:13]
	v_cndmask_b32_e64 v6, v11, v10, s[0:1]
	s_and_b64 s[0:1], s[0:1], s[2:3]
	v_and_b32_e32 v11, v9, v15
	v_lshrrev_b64 v[9:10], v0, s[4:5]
	v_cndmask_b32_e64 v19, 0, 2.0, s[12:13]
	v_cndmask_b32_e64 v2, 0, 0x80000000, s[0:1]
	v_xor3_b32 v5, v5, v7, v8
	v_cndmask_b32_e64 v8, 0, v14, s[8:9]
                                        ; implicit-def: $vgpr0
	v_and_b32_e32 v4, v9, v4
	v_or3_b32 v7, v16, v19, v2
                                        ; implicit-def: $vgpr2
	v_xor3_b32 v8, v5, v8, v11
.LBB21_2:                               ; %Flow
	s_andn2_saveexec_b64 s[48:49], s[60:61]
	s_cbranch_execz .LBB21_4
; %bb.3:                                ; %_L__BB21_2
	s_waitcnt vmcnt(0)
	v_mul_hi_u32 v5, 0xaaaaaaab, v2
	s_and_b64 s[0:1], exec, vcc
	v_lshrrev_b32_e32 v6, 4, v2
	v_lshrrev_b64 v[3:4], v0, s[0:1]
	v_readlane_b32 s0, v6, 0
	v_lshrrev_b32_e32 v4, 1, v5
	v_readlane_b32 s1, v6, 1
	v_readlane_b32 s2, v6, 32
	v_readlane_b32 s3, v6, 33
	v_mov_b32_e32 v8, s0
	v_mad_u64_u32 v[4:5], null, v4, -3, v[2:3]
	v_mov_b32_e32 v9, s1
	v_and_b32_e32 v5, 1, v3
	v_and_b32_e32 v7, 2, v3
	v_readlane_b32 s8, v6, 2
	v_readlane_b32 s9, v6, 3
	v_and_b32_e32 v16, 0x800, v3
	v_readlane_b32 s0, v4, 0
	v_readlane_b32 s5, v4, 1
	v_readlane_b32 s4, v4, 32
	v_readlane_b32 s6, v4, 33
	v_readlane_b32 s7, v4, 2
	v_mov_b32_e32 v10, s0
	v_cmp_eq_u32_e64 s[0:1], 0, v0
	v_mov_b32_e32 v11, s5
	v_cmp_eq_u32_e64 s[18:19], 1, v5
	v_mov_b32_e32 v12, s7
	v_readlane_b32 s11, v4, 3
	v_cndmask_b32_e64 v10, s4, v10, s[0:1]
	v_cndmask_b32_e64 v11, s6, v11, s[0:1]
	v_cndmask_b32_e64 v8, s2, v8, s[0:1]
	v_cndmask_b32_e64 v5, s3, v9, s[0:1]
	v_cmp_ne_u32_e64 s[6:7], 0, v7
	v_cmp_eq_u32_e64 s[2:3], v4, v10
	v_cmp_eq_u32_e64 s[4:5], v4, v11
	v_readlane_b32 s10, v4, 34
	v_mov_b32_e32 v9, s11
	v_cndmask_b32_e64 v21, 0, v5, s[6:7]
	s_and_b64 s[2:3], s[2:3], s[18:19]
	v_cndmask_b32_e64 v20, 0, v8, s[18:19]
	v_cndmask_b32_e64 v5, 0, 1, s[2:3]
	s_and_b64 s[2:3], s[6:7], s[4:5]
	v_and_b32_e32 v8, 4, v3
	v_cndmask_b32_e64 v7, 0, 2, s[2:3]
	v_readlane_b32 s2, v4, 35
	v_cndmask_b32_e64 v10, s10, v12, s[0:1]
	v_readlane_b32 s3, v6, 34
	v_mov_b32_e32 v11, s9
	v_or_b32_e32 v5, v7, v5
	v_mov_b32_e32 v7, s8
	v_cndmask_b32_e64 v9, s2, v9, s[0:1]
	v_readlane_b32 s2, v6, 35
	v_and_b32_e32 v12, 8, v3
	v_cmp_ne_u32_e64 s[10:11], 0, v8
	v_cmp_eq_u32_e64 s[4:5], v4, v10
	v_cndmask_b32_e64 v7, s3, v7, s[0:1]
	v_cndmask_b32_e64 v8, s2, v11, s[0:1]
	v_cmp_ne_u32_e64 s[2:3], 0, v12
	v_cmp_eq_u32_e64 s[8:9], v4, v9
	v_readlane_b32 s12, v4, 4
	s_and_b64 s[4:5], s[10:11], s[4:5]
	v_cndmask_b32_e64 v22, 0, v7, s[10:11]
	v_cndmask_b32_e64 v7, 0, 4, s[4:5]
	s_and_b64 s[4:5], s[2:3], s[8:9]
	v_cndmask_b32_e64 v23, 0, v8, s[2:3]
	v_cndmask_b32_e64 v8, 0, 8, s[4:5]
	v_readlane_b32 s4, v4, 36
	v_mov_b32_e32 v9, s12
	v_readlane_b32 s5, v4, 5
	v_readlane_b32 s8, v6, 4
	v_or3_b32 v5, v5, v7, v8
	v_readlane_b32 s9, v6, 36
	v_cndmask_b32_e64 v7, s4, v9, s[0:1]
	v_readlane_b32 s4, v4, 37
	v_mov_b32_e32 v8, s5
	v_readlane_b32 s5, v6, 5
	v_and_b32_e32 v9, 16, v3
	v_mov_b32_e32 v10, s8
	v_and_b32_e32 v12, 32, v3
	v_cndmask_b32_e64 v8, s4, v8, s[0:1]
	v_readlane_b32 s4, v6, 37
	v_mov_b32_e32 v11, s5
	v_cndmask_b32_e64 v10, s9, v10, s[0:1]
	v_cmp_ne_u32_e64 s[14:15], 0, v9
	v_cmp_eq_u32_e64 s[8:9], v4, v7
	v_cmp_eq_u32_e64 s[12:13], v4, v8
	v_cndmask_b32_e64 v7, s4, v11, s[0:1]
	v_cmp_ne_u32_e64 s[4:5], 0, v12
	v_readlane_b32 s16, v4, 6
	s_and_b64 s[8:9], s[14:15], s[8:9]
	v_cndmask_b32_e64 v18, 0, v10, s[14:15]
	v_cndmask_b32_e64 v8, 0, 16, s[8:9]
	s_and_b64 s[8:9], s[4:5], s[12:13]
	v_cndmask_b32_e64 v19, 0, v7, s[4:5]
	v_cndmask_b32_e64 v7, 0, 32, s[8:9]
	v_readlane_b32 s8, v4, 38
	v_mov_b32_e32 v9, s16
	v_readlane_b32 s9, v4, 7
	v_readlane_b32 s12, v6, 6
	v_or3_b32 v5, v5, v8, v7
	v_readlane_b32 s13, v6, 38
	v_cndmask_b32_e64 v7, s8, v9, s[0:1]
	v_readlane_b32 s8, v4, 39
	v_mov_b32_e32 v8, s9
	v_readlane_b32 s9, v6, 7
	v_and_b32_e32 v9, 64, v3
	v_mov_b32_e32 v10, s12
	v_and_b32_e32 v12, 0x80, v3
	v_cndmask_b32_e64 v8, s8, v8, s[0:1]
	v_readlane_b32 s8, v6, 39
	v_mov_b32_e32 v11, s9
	v_cndmask_b32_e64 v10, s13, v10, s[0:1]
	v_cmp_ne_u32_e64 s[20:21], 0, v9
	v_cmp_eq_u32_e64 s[12:13], v4, v7
	v_cmp_eq_u32_e64 s[16:17], v4, v8
	v_cndmask_b32_e64 v7, s8, v11, s[0:1]
	v_cmp_ne_u32_e64 s[8:9], 0, v12
	v_readlane_b32 s22, v4, 8
	s_and_b64 s[12:13], s[20:21], s[12:13]
	v_cndmask_b32_e64 v14, 0, v10, s[20:21]
	v_cndmask_b32_e64 v8, 0, 64, s[12:13]
	s_and_b64 s[12:13], s[8:9], s[16:17]
	v_cndmask_b32_e64 v15, 0, v7, s[8:9]
	v_cndmask_b32_e64 v7, 0, 0x80, s[12:13]
	v_readlane_b32 s12, v4, 40
	v_mov_b32_e32 v9, s22
	v_readlane_b32 s13, v4, 9
	v_readlane_b32 s16, v6, 8
	v_or3_b32 v5, v5, v8, v7
	v_readlane_b32 s17, v6, 40
	v_cndmask_b32_e64 v7, s12, v9, s[0:1]
	v_readlane_b32 s12, v4, 41
	v_mov_b32_e32 v8, s13
	v_readlane_b32 s13, v6, 9
	v_and_b32_e32 v9, 0x100, v3
	v_mov_b32_e32 v10, s16
	v_and_b32_e32 v12, 0x200, v3
	v_cndmask_b32_e64 v8, s12, v8, s[0:1]
	v_readlane_b32 s12, v6, 41
	v_mov_b32_e32 v11, s13
	v_cndmask_b32_e64 v10, s17, v10, s[0:1]
	v_cmp_ne_u32_e64 s[24:25], 0, v9
	v_cmp_eq_u32_e64 s[16:17], v4, v7
	v_cmp_eq_u32_e64 s[22:23], v4, v8
	v_cndmask_b32_e64 v7, s12, v11, s[0:1]
	v_cmp_ne_u32_e64 s[12:13], 0, v12
	v_readlane_b32 s26, v4, 10
	s_and_b64 s[16:17], s[24:25], s[16:17]
	v_readlane_b32 s30, v4, 12
	v_cndmask_b32_e64 v8, 0, 0x100, s[16:17]
	s_and_b64 s[16:17], s[12:13], s[22:23]
	v_cndmask_b32_e64 v11, 0, v7, s[12:13]
	v_cndmask_b32_e64 v7, 0, 0x200, s[16:17]
	v_readlane_b32 s16, v4, 42
	v_mov_b32_e32 v9, s26
	v_readlane_b32 s17, v4, 11
	v_readlane_b32 s22, v6, 10
	v_or3_b32 v8, v5, v8, v7
	v_readlane_b32 s23, v6, 42
	v_cndmask_b32_e64 v5, s16, v9, s[0:1]
	v_readlane_b32 s16, v4, 43
	v_mov_b32_e32 v7, s17
	v_readlane_b32 s17, v6, 11
	v_and_b32_e32 v9, 0x400, v3
	v_mov_b32_e32 v12, s22
	v_and_b32_e32 v24, 0x2000, v3
	v_cndmask_b32_e64 v7, s16, v7, s[0:1]
	v_readlane_b32 s16, v6, 43
	v_mov_b32_e32 v13, s17
	v_cndmask_b32_e64 v12, s23, v12, s[0:1]
	v_cmp_ne_u32_e64 s[28:29], 0, v9
	v_cmp_eq_u32_e64 s[22:23], v4, v5
	v_cmp_eq_u32_e64 s[26:27], v4, v7
	v_cndmask_b32_e64 v9, s16, v13, s[0:1]
	v_cmp_ne_u32_e64 s[16:17], 0, v16
	v_cndmask_b32_e64 v5, 0, v12, s[28:29]
	s_and_b64 s[22:23], s[28:29], s[22:23]
	v_mov_b32_e32 v13, s30
	v_cndmask_b32_e64 v12, 0, 0x400, s[22:23]
	s_and_b64 s[22:23], s[16:17], s[26:27]
	v_cndmask_b32_e64 v7, 0, v9, s[16:17]
	v_cndmask_b32_e64 v9, 0, 0x800, s[22:23]
	v_readlane_b32 s22, v4, 44
	v_readlane_b32 s23, v4, 13
	v_readlane_b32 s26, v6, 12
	v_readlane_b32 s27, v6, 44
	v_or3_b32 v12, v8, v12, v9
	v_cndmask_b32_e64 v8, s22, v13, s[0:1]
	v_readlane_b32 s22, v4, 45
	v_mov_b32_e32 v9, s23
	v_readlane_b32 s23, v6, 13
	v_and_b32_e32 v13, 0x1000, v3
	v_mov_b32_e32 v16, s26
	v_readlane_b32 s33, v4, 14
	v_cndmask_b32_e64 v9, s22, v9, s[0:1]
	v_readlane_b32 s22, v6, 45
	v_mov_b32_e32 v17, s23
	v_cndmask_b32_e64 v16, s27, v16, s[0:1]
	v_cmp_ne_u32_e64 s[30:31], 0, v13
	v_cmp_eq_u32_e64 s[26:27], v4, v8
	v_cmp_eq_u32_e64 s[34:35], v4, v9
	v_cndmask_b32_e64 v13, s22, v17, s[0:1]
	v_cmp_ne_u32_e64 s[22:23], 0, v24
	v_cndmask_b32_e64 v8, 0, v16, s[30:31]
	s_and_b64 s[26:27], s[30:31], s[26:27]
	v_mov_b32_e32 v17, s33
	v_cndmask_b32_e64 v16, 0, 0x1000, s[26:27]
	s_and_b64 s[26:27], s[22:23], s[34:35]
	v_cndmask_b32_e64 v9, 0, v13, s[22:23]
	v_cndmask_b32_e64 v13, 0, 0x2000, s[26:27]
	v_readlane_b32 s26, v4, 46
	v_readlane_b32 s27, v6, 14
	v_readlane_b32 s34, v4, 47
	v_and_b32_e32 v26, 0x8000, v3
	v_or3_b32 v16, v12, v16, v13
	v_cndmask_b32_e64 v12, s26, v17, s[0:1]
	v_readlane_b32 s26, v4, 15
	v_mov_b32_e32 v13, s27
	v_readlane_b32 s27, v6, 15
	v_and_b32_e32 v17, 0x4000, v3
	v_readlane_b32 s33, v6, 46
	v_mov_b32_e32 v24, s26
	v_readlane_b32 s26, v6, 47
	v_mov_b32_e32 v25, s27
	v_cmp_eq_u32_e64 s[36:37], v4, v12
	v_cndmask_b32_e64 v13, s33, v13, s[0:1]
	v_cndmask_b32_e64 v24, s34, v24, s[0:1]
	v_cmp_ne_u32_e64 s[34:35], 0, v17
	v_cndmask_b32_e64 v17, s26, v25, s[0:1]
	v_cmp_ne_u32_e64 s[26:27], 0, v26
	v_readlane_b32 s33, v4, 16
	v_cmp_eq_u32_e64 s[38:39], v4, v24
	s_and_b64 s[36:37], s[34:35], s[36:37]
	v_cndmask_b32_e64 v12, 0, v13, s[34:35]
	v_cndmask_b32_e64 v24, 0, 0x4000, s[36:37]
	v_cndmask_b32_e64 v13, 0, v17, s[26:27]
	s_and_b64 s[36:37], s[26:27], s[38:39]
	v_mov_b32_e32 v25, s33
	v_cndmask_b32_e64 v17, 0, 0x8000, s[36:37]
	v_readlane_b32 s36, v6, 16
	v_readlane_b32 s37, v4, 48
	v_readlane_b32 s38, v4, 49
	v_readlane_b32 s33, v6, 48
	v_or3_b32 v24, v16, v24, v17
	v_mov_b32_e32 v16, s36
	v_readlane_b32 s36, v4, 17
	v_cndmask_b32_e64 v25, s37, v25, s[0:1]
	v_readlane_b32 s37, v6, 17
	v_and_b32_e32 v17, 0x10000, v3
	v_and_b32_e32 v28, 0x20000, v3
	v_mov_b32_e32 v26, s36
	v_cndmask_b32_e64 v16, s33, v16, s[0:1]
	v_readlane_b32 s33, v6, 49
	v_mov_b32_e32 v27, s37
	v_cmp_eq_u32_e64 s[40:41], v4, v25
	v_cndmask_b32_e64 v26, s38, v26, s[0:1]
	v_cmp_ne_u32_e64 s[38:39], 0, v17
	v_cmp_ne_u32_e64 s[36:37], 0, v28
	v_cndmask_b32_e64 v17, s33, v27, s[0:1]
	v_readlane_b32 s33, v6, 18
	v_cmp_eq_u32_e64 s[42:43], v4, v26
	s_and_b64 s[40:41], s[38:39], s[40:41]
	v_and_b32_e32 v30, 0x80000, v3
	v_cndmask_b32_e64 v25, 0, 0x10000, s[40:41]
	v_mov_b32_e32 v27, s33
	s_and_b64 s[40:41], s[36:37], s[42:43]
	v_readlane_b32 s33, v6, 19
	v_cndmask_b32_e64 v26, 0, 0x20000, s[40:41]
	v_readlane_b32 s40, v6, 50
	v_readlane_b32 s43, v6, 51
	v_readlane_b32 s42, v4, 18
	v_add_nc_u32_e32 v20, v21, v20
	v_or3_b32 v26, v24, v25, v26
	v_cndmask_b32_e64 v25, s40, v27, s[0:1]
	v_readlane_b32 s40, v4, 19
	v_and_b32_e32 v24, 0x40000, v3
	v_mov_b32_e32 v27, s33
	v_readlane_b32 s33, v4, 51
	v_add3_u32 v22, v20, v22, v23
	v_mov_b32_e32 v28, s40
	v_cmp_ne_u32_e64 s[40:41], 0, v24
	v_cndmask_b32_e64 v24, s43, v27, s[0:1]
	v_readlane_b32 s43, v2, 0
	v_add3_u32 v18, v22, v18, v19
	v_cndmask_b32_e64 v27, s33, v28, s[0:1]
	v_readlane_b32 s33, v4, 50
	v_mov_b32_e32 v28, s42
	v_readlane_b32 s42, v2, 32
	v_mov_b32_e32 v29, s43
	v_readlane_b32 s43, v2, 1
	v_cmp_eq_u32_e64 s[44:45], v4, v27
	v_cndmask_b32_e64 v28, s33, v28, s[0:1]
	v_readlane_b32 s33, v2, 33
	v_cndmask_b32_e64 v27, s42, v29, s[0:1]
	v_mov_b32_e32 v29, s43
	v_cmp_ne_u32_e64 s[42:43], 0, v30
	v_cmp_eq_u32_e64 s[46:47], v4, v28
	v_add3_u32 v14, v18, v14, v15
	v_cndmask_b32_e64 v27, 0, v27, s[18:19]
	v_cndmask_b32_e64 v28, s33, v29, s[0:1]
	v_readlane_b32 s33, v2, 2
	s_and_b64 s[18:19], s[40:41], s[46:47]
	v_readlane_b32 s46, v2, 34
	v_cndmask_b32_e64 v29, 0, 0x40000, s[18:19]
	v_max_u32_e32 v28, v27, v28
	v_mov_b32_e32 v30, s33
	s_and_b64 s[18:19], s[42:43], s[44:45]
	v_readlane_b32 s33, v4, 20
	v_cndmask_b32_e64 v31, 0, 0x80000, s[18:19]
	v_readlane_b32 s18, v6, 20
	v_cndmask_b32_e64 v27, v27, v28, s[6:7]
	v_cndmask_b32_e64 v28, s46, v30, s[0:1]
	v_readlane_b32 s6, v2, 3
	v_or3_b32 v29, v26, v29, v31
	v_readlane_b32 s7, v6, 52
	v_mov_b32_e32 v26, s18
	v_max_u32_e32 v28, v27, v28
	v_readlane_b32 s18, v2, 35
	v_mov_b32_e32 v30, s6
	v_and_b32_e32 v31, 0x100000, v3
	v_cndmask_b32_e64 v32, s7, v26, s[0:1]
	v_cndmask_b32_e64 v26, v27, v28, s[10:11]
	v_readlane_b32 s10, v2, 4
	v_cndmask_b32_e64 v27, s18, v30, s[0:1]
	v_readlane_b32 s18, v2, 36
	v_readlane_b32 s19, v6, 21
	v_cmp_ne_u32_e64 s[6:7], 0, v31
	v_mov_b32_e32 v30, s10
	v_max_u32_e32 v27, v26, v27
	v_readlane_b32 s10, v4, 21
	v_mov_b32_e32 v28, s19
	v_readlane_b32 s19, v4, 53
	v_mov_b32_e32 v31, s33
	v_cndmask_b32_e64 v26, v26, v27, s[2:3]
	v_cndmask_b32_e64 v27, s18, v30, s[0:1]
	v_readlane_b32 s2, v2, 5
	v_mov_b32_e32 v30, s10
	v_readlane_b32 s3, v4, 52
	v_readlane_b32 s10, v2, 37
	v_max_u32_e32 v27, v26, v27
	v_mov_b32_e32 v33, s2
	v_readlane_b32 s11, v6, 53
	v_cndmask_b32_e64 v30, s19, v30, s[0:1]
	v_cndmask_b32_e64 v31, s3, v31, s[0:1]
	v_cndmask_b32_e64 v34, v26, v27, s[14:15]
	v_cndmask_b32_e64 v26, s10, v33, s[0:1]
	v_and_b32_e32 v27, 0x200000, v3
	v_readlane_b32 s2, v2, 6
	v_cndmask_b32_e64 v28, s11, v28, s[0:1]
	v_cmp_eq_u32_e64 s[10:11], v4, v30
	v_cmp_eq_u32_e64 s[14:15], v4, v31
	v_max_u32_e32 v30, v34, v26
	v_readlane_b32 s18, v2, 38
	v_mov_b32_e32 v31, s2
	v_cmp_ne_u32_e64 s[2:3], 0, v27
	v_cndmask_b32_e64 v27, 0, v32, s[6:7]
	v_readlane_b32 s19, v2, 52
	v_cndmask_b32_e64 v10, 0, v10, s[24:25]
	v_cndmask_b32_e64 v16, 0, v16, s[38:39]
	v_cndmask_b32_e64 v26, 0, v28, s[2:3]
	v_cndmask_b32_e64 v28, v34, v30, s[4:5]
	v_cndmask_b32_e64 v30, s18, v31, s[0:1]
	s_and_b64 s[4:5], s[6:7], s[14:15]
	v_readlane_b32 s14, v2, 7
	v_cndmask_b32_e64 v31, 0, 0x100000, s[4:5]
	s_and_b64 s[4:5], s[2:3], s[10:11]
	v_max_u32_e32 v30, v28, v30
	v_cndmask_b32_e64 v32, 0, 0x200000, s[4:5]
	v_readlane_b32 s4, v2, 39
	v_mov_b32_e32 v33, s14
	v_readlane_b32 s5, v6, 22
	v_cndmask_b32_e64 v28, v28, v30, s[20:21]
	v_or3_b32 v29, v29, v31, v32
	v_readlane_b32 s10, v6, 54
	v_cndmask_b32_e64 v30, s4, v33, s[0:1]
	v_readlane_b32 s4, v2, 8
	v_mov_b32_e32 v21, s5
	v_readlane_b32 s5, v2, 40
	v_readlane_b32 s11, v2, 42
	v_max_u32_e32 v30, v28, v30
	v_mov_b32_e32 v31, s4
	v_readlane_b32 s4, v6, 23
	v_cndmask_b32_e64 v21, s10, v21, s[0:1]
	v_readlane_b32 s10, v2, 10
	v_cndmask_b32_e64 v20, v28, v30, s[8:9]
	v_cndmask_b32_e64 v23, s5, v31, s[0:1]
	v_readlane_b32 s5, v2, 9
	v_and_b32_e32 v28, 0x400000, v3
	v_readlane_b32 s8, v6, 55
	v_mov_b32_e32 v30, s4
	v_max_u32_e32 v23, v20, v23
	v_readlane_b32 s9, v2, 41
	v_mov_b32_e32 v31, s5
	v_cmp_ne_u32_e64 s[4:5], 0, v28
	v_cndmask_b32_e64 v28, s8, v30, s[0:1]
	v_readlane_b32 s8, v4, 23
	v_cndmask_b32_e64 v20, v20, v23, s[24:25]
	v_cndmask_b32_e64 v23, s9, v31, s[0:1]
	v_readlane_b32 s9, v4, 55
	v_mov_b32_e32 v31, s10
	v_mov_b32_e32 v30, s8
	v_readlane_b32 s8, v4, 22
	v_max_u32_e32 v23, v20, v23
	v_readlane_b32 s14, v2, 43
	v_readlane_b32 s15, v2, 47
	v_cndmask_b32_e64 v30, s9, v30, s[0:1]
	v_readlane_b32 s9, v4, 54
	v_mov_b32_e32 v32, s8
	v_cndmask_b32_e64 v23, v20, v23, s[12:13]
	v_cndmask_b32_e64 v20, s11, v31, s[0:1]
	v_and_b32_e32 v31, 0x800000, v3
	v_readlane_b32 s8, v2, 11
	v_cndmask_b32_e64 v32, s9, v32, s[0:1]
	v_cmp_eq_u32_e64 s[10:11], v4, v30
	v_max_u32_e32 v30, v23, v20
	v_readlane_b32 s18, v2, 48
	v_mov_b32_e32 v33, s8
	v_cmp_ne_u32_e64 s[8:9], 0, v31
	v_cmp_eq_u32_e64 s[12:13], v4, v32
	v_cndmask_b32_e64 v23, v23, v30, s[28:29]
	v_add3_u32 v10, v14, v10, v11
	v_cndmask_b32_e64 v21, 0, v21, s[4:5]
	v_cndmask_b32_e64 v20, 0, v28, s[8:9]
	v_cndmask_b32_e64 v28, s14, v33, s[0:1]
	v_readlane_b32 s14, v2, 12
	s_and_b64 s[12:13], s[4:5], s[12:13]
	s_and_b64 s[10:11], s[8:9], s[10:11]
	v_cndmask_b32_e64 v30, 0, 0x400000, s[12:13]
	v_max_u32_e32 v28, v23, v28
	v_readlane_b32 s12, v2, 44
	v_mov_b32_e32 v31, s14
	v_cndmask_b32_e64 v32, 0, 0x800000, s[10:11]
	v_readlane_b32 s10, v6, 24
	v_cndmask_b32_e64 v23, v23, v28, s[16:17]
	v_readlane_b32 s11, v2, 13
	v_cndmask_b32_e64 v28, s12, v31, s[0:1]
	v_or3_b32 v29, v29, v30, v32
	v_mov_b32_e32 v30, s10
	v_readlane_b32 s10, v2, 45
	v_mov_b32_e32 v31, s11
	v_max_u32_e32 v28, v23, v28
	v_readlane_b32 s12, v6, 56
	v_readlane_b32 s11, v6, 25
	v_readlane_b32 s13, v2, 46
	v_readlane_b32 s14, v2, 15
	v_cndmask_b32_e64 v22, v23, v28, s[30:31]
	v_cndmask_b32_e64 v23, s10, v31, s[0:1]
	v_readlane_b32 s10, v2, 14
	v_cndmask_b32_e64 v19, s12, v30, s[0:1]
	v_and_b32_e32 v28, 0x1000000, v3
	v_readlane_b32 s12, v6, 57
	v_mov_b32_e32 v30, s11
	v_max_u32_e32 v23, v22, v23
	v_mov_b32_e32 v31, s10
	v_cmp_ne_u32_e64 s[10:11], 0, v28
	v_add3_u32 v5, v10, v5, v7
	v_cndmask_b32_e64 v28, s12, v30, s[0:1]
	v_readlane_b32 s12, v4, 25
	v_cndmask_b32_e64 v22, v22, v23, s[22:23]
	v_cndmask_b32_e64 v23, s13, v31, s[0:1]
	v_readlane_b32 s13, v4, 57
	v_mov_b32_e32 v31, s14
	v_mov_b32_e32 v30, s12
	v_readlane_b32 s12, v4, 24
	v_max_u32_e32 v23, v22, v23
	v_readlane_b32 s22, v2, 53
	v_cndmask_b32_e64 v19, 0, v19, s[10:11]
	v_cndmask_b32_e64 v30, s13, v30, s[0:1]
	v_readlane_b32 s13, v4, 56
	v_mov_b32_e32 v32, s12
	v_cndmask_b32_e64 v22, v22, v23, s[34:35]
	v_cndmask_b32_e64 v23, s15, v31, s[0:1]
	v_readlane_b32 s12, v2, 16
	v_cmp_eq_u32_e64 s[14:15], v4, v30
	v_cndmask_b32_e64 v32, s13, v32, s[0:1]
	v_and_b32_e32 v31, 0x2000000, v3
	v_max_u32_e32 v23, v22, v23
	v_mov_b32_e32 v30, s12
	v_add3_u32 v5, v5, v8, v9
	v_cmp_eq_u32_e64 s[16:17], v4, v32
	v_cmp_ne_u32_e64 s[12:13], 0, v31
	v_cndmask_b32_e64 v22, v22, v23, s[26:27]
	v_cndmask_b32_e64 v23, s18, v30, s[0:1]
	v_readlane_b32 s18, v2, 17
	s_and_b64 s[16:17], s[10:11], s[16:17]
	s_and_b64 s[14:15], s[12:13], s[14:15]
	v_cndmask_b32_e64 v30, 0, 0x1000000, s[16:17]
	v_max_u32_e32 v23, v22, v23
	v_readlane_b32 s16, v2, 49
	v_mov_b32_e32 v31, s18
	v_cndmask_b32_e64 v32, 0, 0x2000000, s[14:15]
	v_readlane_b32 s14, v6, 26
	v_cndmask_b32_e64 v22, v22, v23, s[38:39]
	v_readlane_b32 s15, v2, 18
	v_cndmask_b32_e64 v23, s16, v31, s[0:1]
	v_or3_b32 v29, v29, v30, v32
	v_mov_b32_e32 v30, s14
	v_readlane_b32 s14, v2, 50
	v_mov_b32_e32 v31, s15
	v_max_u32_e32 v23, v22, v23
	v_readlane_b32 s16, v6, 58
	v_readlane_b32 s15, v6, 27
	v_readlane_b32 s17, v2, 51
	v_readlane_b32 s18, v2, 20
	v_cndmask_b32_e64 v18, v22, v23, s[36:37]
	v_cndmask_b32_e64 v22, s14, v31, s[0:1]
	v_readlane_b32 s14, v2, 19
	v_cndmask_b32_e64 v15, s16, v30, s[0:1]
	v_and_b32_e32 v23, 0x4000000, v3
	v_readlane_b32 s16, v6, 59
	v_mov_b32_e32 v30, s15
	v_max_u32_e32 v22, v18, v22
	v_mov_b32_e32 v31, s14
	v_cmp_ne_u32_e64 s[14:15], 0, v23
	v_cndmask_b32_e64 v17, 0, v17, s[36:37]
	v_cndmask_b32_e64 v23, s16, v30, s[0:1]
	v_readlane_b32 s16, v4, 27
	v_cndmask_b32_e64 v18, v18, v22, s[40:41]
	v_cndmask_b32_e64 v22, s17, v31, s[0:1]
	v_readlane_b32 s17, v4, 59
	v_mov_b32_e32 v31, s18
	v_mov_b32_e32 v30, s16
	v_readlane_b32 s16, v4, 26
	v_max_u32_e32 v22, v18, v22
	v_add3_u32 v5, v5, v12, v13
	v_cndmask_b32_e64 v24, 0, v24, s[42:43]
	v_cndmask_b32_e64 v30, s17, v30, s[0:1]
	v_readlane_b32 s17, v4, 58
	v_mov_b32_e32 v32, s16
	v_cndmask_b32_e64 v18, v18, v22, s[42:43]
	v_cndmask_b32_e64 v22, s19, v31, s[0:1]
	v_readlane_b32 s16, v2, 21
	v_cmp_eq_u32_e64 s[18:19], v4, v30
	v_cndmask_b32_e64 v32, s17, v32, s[0:1]
	v_and_b32_e32 v31, 0x8000000, v3
	v_max_u32_e32 v22, v18, v22
	v_mov_b32_e32 v30, s16
	v_cndmask_b32_e64 v25, 0, v25, s[40:41]
	v_cmp_eq_u32_e64 s[20:21], v4, v32
	v_cmp_ne_u32_e64 s[16:17], 0, v31
	v_cndmask_b32_e64 v18, v18, v22, s[6:7]
	v_cndmask_b32_e64 v22, s22, v30, s[0:1]
	v_readlane_b32 s22, v2, 22
	s_and_b64 s[6:7], s[14:15], s[20:21]
	v_readlane_b32 s20, v2, 54
	v_cndmask_b32_e64 v30, 0, 0x4000000, s[6:7]
	v_max_u32_e32 v22, v18, v22
	v_mov_b32_e32 v31, s22
	s_and_b64 s[6:7], s[16:17], s[18:19]
	v_add3_u32 v5, v5, v16, v17
	v_cndmask_b32_e64 v32, 0, 0x8000000, s[6:7]
	v_readlane_b32 s6, v6, 28
	v_cndmask_b32_e64 v18, v18, v22, s[2:3]
	v_cndmask_b32_e64 v22, s20, v31, s[0:1]
	v_readlane_b32 s2, v2, 23
	v_or3_b32 v29, v29, v30, v32
	v_readlane_b32 s3, v6, 60
	v_mov_b32_e32 v30, s6
	v_max_u32_e32 v22, v18, v22
	v_readlane_b32 s6, v2, 55
	v_mov_b32_e32 v31, s2
	v_readlane_b32 s2, v6, 29
	v_cndmask_b32_e64 v11, s3, v30, s[0:1]
	v_cndmask_b32_e64 v14, v18, v22, s[4:5]
	v_readlane_b32 s3, v2, 24
	v_cndmask_b32_e64 v18, s6, v31, s[0:1]
	v_and_b32_e32 v22, 0x10000000, v3
	v_readlane_b32 s4, v6, 61
	v_mov_b32_e32 v30, s2
	v_readlane_b32 s5, v2, 56
	v_max_u32_e32 v18, v14, v18
	v_mov_b32_e32 v31, s3
	v_cmp_ne_u32_e64 s[2:3], 0, v22
	v_cndmask_b32_e64 v22, s4, v30, s[0:1]
	v_readlane_b32 s4, v4, 29
	v_cndmask_b32_e64 v14, v14, v18, s[8:9]
	v_cndmask_b32_e64 v18, s5, v31, s[0:1]
	v_readlane_b32 s6, v2, 25
	v_readlane_b32 s5, v4, 61
	v_mov_b32_e32 v30, s4
	v_readlane_b32 s4, v4, 28
	v_max_u32_e32 v18, v14, v18
	v_readlane_b32 s7, v2, 57
	v_mov_b32_e32 v31, s6
	v_cndmask_b32_e64 v30, s5, v30, s[0:1]
	v_readlane_b32 s5, v4, 60
	v_mov_b32_e32 v32, s4
	v_cndmask_b32_e64 v14, v14, v18, s[10:11]
	v_cndmask_b32_e64 v18, s7, v31, s[0:1]
	v_readlane_b32 s6, v2, 26
	v_readlane_b32 s10, v2, 58
	v_cndmask_b32_e64 v32, s5, v32, s[0:1]
	v_cmp_eq_u32_e64 s[4:5], v4, v30
	v_max_u32_e32 v18, v14, v18
	v_mov_b32_e32 v30, s6
	v_and_b32_e32 v31, 0x20000000, v3
	v_cmp_eq_u32_e64 s[6:7], v4, v32
	v_cndmask_b32_e64 v11, 0, v11, s[2:3]
	v_cndmask_b32_e64 v14, v14, v18, s[12:13]
	v_cndmask_b32_e64 v18, s10, v30, s[0:1]
	v_readlane_b32 s10, v2, 27
	v_cmp_ne_u32_e64 s[8:9], 0, v31
	s_and_b64 s[6:7], s[2:3], s[6:7]
	v_add3_u32 v5, v5, v25, v24
	v_cndmask_b32_e64 v30, 0, 0x10000000, s[6:7]
	v_max_u32_e32 v18, v14, v18
	v_readlane_b32 s6, v2, 59
	v_mov_b32_e32 v31, s10
	s_and_b64 s[4:5], s[8:9], s[4:5]
	v_readlane_b32 s7, v2, 29
	v_cndmask_b32_e64 v32, 0, 0x20000000, s[4:5]
	v_readlane_b32 s4, v4, 30
	v_cndmask_b32_e64 v14, v14, v18, s[14:15]
	v_cndmask_b32_e64 v18, s6, v31, s[0:1]
	v_readlane_b32 s5, v2, 28
	v_readlane_b32 s6, v4, 62
	v_mov_b32_e32 v7, s4
	v_readlane_b32 s4, v2, 60
	v_max_u32_e32 v10, v14, v18
	v_mov_b32_e32 v18, s5
	v_readlane_b32 s10, v6, 62
	v_cndmask_b32_e64 v7, s6, v7, s[0:1]
	v_readlane_b32 s6, v6, 30
	v_cndmask_b32_e64 v8, v14, v10, s[16:17]
	v_cndmask_b32_e64 v9, s4, v18, s[0:1]
	v_mov_b32_e32 v10, s7
	v_cmp_eq_u32_e64 s[4:5], v4, v7
	v_readlane_b32 s7, v2, 62
	v_add3_u32 v5, v5, v27, v26
	v_max_u32_e32 v7, v8, v9
	v_mov_b32_e32 v9, s6
	v_readlane_b32 s6, v2, 61
	v_cndmask_b32_e64 v28, 0, v28, s[12:13]
	v_add3_u32 v5, v5, v21, v20
	v_cndmask_b32_e64 v7, v8, v7, s[2:3]
	v_and_b32_e32 v8, 2.0, v3
	v_cndmask_b32_e64 v9, s10, v9, s[0:1]
	v_cndmask_b32_e64 v10, s6, v10, s[0:1]
	v_readlane_b32 s6, v2, 30
	v_cndmask_b32_e64 v22, 0, v22, s[8:9]
	v_cmp_ne_u32_e64 s[2:3], 0, v8
	v_cndmask_b32_e64 v23, 0, v23, s[16:17]
	v_cndmask_b32_e64 v15, 0, v15, s[14:15]
	v_add3_u32 v5, v5, v19, v28
	v_ashrrev_i32_e32 v14, 31, v3
	v_cndmask_b32_e64 v8, 0, v9, s[2:3]
	v_max_u32_e32 v9, v7, v10
	v_mov_b32_e32 v10, s6
	s_and_b64 s[4:5], s[2:3], s[4:5]
	v_readlane_b32 s6, v2, 31
	v_cndmask_b32_e64 v12, 0, 2.0, s[4:5]
	v_readlane_b32 s4, v4, 31
	v_cndmask_b32_e64 v7, v7, v9, s[8:9]
	v_cndmask_b32_e64 v9, s7, v10, s[0:1]
	v_readlane_b32 s5, v4, 63
	v_mov_b32_e32 v13, s6
	v_mov_b32_e32 v10, s4
	v_readlane_b32 s4, v2, 63
	v_max_u32_e32 v9, v7, v9
	v_readlane_b32 s8, v6, 63
	v_or3_b32 v29, v29, v30, v32
	v_cndmask_b32_e64 v10, s5, v10, s[0:1]
	v_readlane_b32 s5, v6, 31
	v_cndmask_b32_e64 v7, v7, v9, s[2:3]
	v_cndmask_b32_e64 v9, s4, v13, s[0:1]
	v_bfe_u32 v13, v2, 3, 1
	v_cmp_eq_u32_e64 s[6:7], v4, v10
	v_mov_b32_e32 v6, s5
	v_add3_u32 v10, v5, v15, v23
	v_max_u32_e32 v9, v7, v9
	v_cmp_ne_u32_e64 s[4:5], 0, v13
	v_cmp_gt_i32_e64 s[2:3], 0, v3
	v_cndmask_b32_e64 v13, s8, v6, s[0:1]
	v_bfe_u32 v2, v2, 2, 1
	s_and_b64 s[0:1], s[4:5], vcc
	v_cndmask_b32_e64 v6, v7, v9, s[2:3]
	v_lshrrev_b64 v[4:5], v0, s[0:1]
	s_and_b64 s[0:1], s[2:3], s[6:7]
	v_add3_u32 v9, v10, v11, v22
	v_cndmask_b32_e64 v5, 0, 0x80000000, s[0:1]
	v_cmp_ne_u32_e64 s[0:1], 0, v2
	v_and_b32_e32 v10, v14, v13
	v_cmp_eq_u32_e64 s[2:3], v4, v3
	v_or3_b32 v7, v29, v12, v5
	s_and_b64 s[0:1], s[0:1], vcc
	v_add3_u32 v8, v9, v8, v10
	v_cndmask_b32_e64 v2, 0, 1, s[2:3]
	v_cmp_eq_u32_e64 s[2:3], 0, v4
	v_lshrrev_b64 v[4:5], v0, s[0:1]
	v_cndmask_b32_e64 v3, 2, 0, s[2:3]
	v_or_b32_e32 v3, v3, v2
.LBB21_4:                               ; %_L__BB21_3
	s_or_b64 exec, exec, s[48:49]
	v_lshl_add_u32 v0, v1, 2, v1
	v_mov_b32_e32 v1, 0
	v_add_nc_u32_e32 v9, 1, v0
	v_mov_b32_e32 v10, v1
	v_add_nc_u32_e32 v11, 2, v0
	v_mov_b32_e32 v12, v1
	v_lshlrev_b64 v[13:14], 2, v[0:1]
	v_add_nc_u32_e32 v15, 3, v0
	v_mov_b32_e32 v16, v1
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_add_nc_u32_e32 v0, 4, v0
	v_lshlrev_b64 v[11:12], 2, v[11:12]
	v_add_co_u32 v13, vcc, v13, s62
	v_lshlrev_b64 v[15:16], 2, v[15:16]
	v_add_co_ci_u32_e64 v14, null, s63, v14, vcc
	v_add_co_u32 v9, vcc, v9, s62
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	v_add_co_ci_u32_e64 v10, null, s63, v10, vcc
	v_add_co_u32 v11, vcc, v11, s62
	v_add_co_ci_u32_e64 v12, null, s63, v12, vcc
	v_add_co_u32 v15, vcc, v15, s62
	v_add_co_ci_u32_e64 v16, null, s63, v16, vcc
	v_add_co_u32 v0, vcc, v0, s62
	v_add_co_ci_u32_e64 v1, null, s63, v1, vcc
	global_store_dword v[13:14], v7, off
	global_store_dword v[9:10], v8, off
	global_store_dword v[11:12], v4, off
	global_store_dword v[15:16], v3, off
	global_store_dword v[0:1], v6, off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 37
		.amdhsa_next_free_sgpr 64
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
	.set k_div_d.num_vgpr, 37
	.set k_div_d.num_agpr, 0
	.set k_div_d.numbered_sgpr, 64
	.set k_div_d.num_named_barrier, 0
	.set k_div_d.private_seg_size, 0
	.set k_div_d.uses_vcc, 1
	.set k_div_d.uses_flat_scratch, 0
	.set k_div_d.has_dyn_sized_stack, 0
	.set k_div_d.has_recursion, 0
	.set k_div_d.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 9240
; TotalNumSgprs: 66
; NumVgprs: 37
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 9
; NumSGPRsForWavesPerEU: 66
; NumVGPRsForWavesPerEU: 37
; Occupancy: 12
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
                                        ; implicit-def: $vgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	global_load_dword v4, v[3:4], off
	v_and_b32_e32 v3, 1, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_cmp_eq_u32_e32 vcc, 1, v3
	v_and_b32_e32 v3, 0xf80, v0
	s_and_saveexec_b64 s[0:1], vcc
	s_xor_b64 s[0:1], exec, s[0:1]
	s_cbranch_execz .LBB22_2
; %bb.1:                                ; %_L__BB22_2
	v_xor_b32_e32 v5, 8, v0
	s_waitcnt vmcnt(0)
	ds_write_b32 v0, v4
	; wave barrier
	ds_read_b32 v3, v3 offset:4
	ds_read_b32 v4, v5
	; wave barrier
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v4, 3, v[3:4]
	v_xor_b32_e32 v4, 24, v0
	ds_write_b32 v0, v3
	; wave barrier
	ds_read_b32 v0, v4
                                        ; implicit-def: $vgpr4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v5, v0, v3
                                        ; implicit-def: $vgpr0
                                        ; implicit-def: $vgpr3
.LBB22_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
	s_cbranch_execz .LBB22_4
; %bb.3:                                ; %_L__BB22_1
	s_waitcnt vmcnt(0)
	v_add_nc_u32_e32 v4, 1, v4
	v_xor_b32_e32 v5, 16, v0
	ds_write_b32 v0, v4
	; wave barrier
	ds_read_b32 v0, v3
	ds_read_b32 v3, v5
	s_waitcnt lgkmcnt(0)
	v_xor_b32_e32 v5, v3, v0
.LBB22_4:                               ; %_L__BB22_3
	s_or_b64 exec, exec, s[0:1]
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
	global_store_dword v[0:1], v5, off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 6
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
	.set k_syncwarp_div.num_vgpr, 6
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
; codeLenInByte = 264
; TotalNumSgprs: 10
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 4096 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 6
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
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	s_mov_b64 s[0:1], exec
	global_load_dword v4, v[3:4], off
                                        ; implicit-def: $vgpr3
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 3, v4
	v_cmpx_ne_u32_e32 0, v5
	s_xor_b64 s[0:1], exec, s[0:1]
; %bb.1:                                ; %k_div_join_after1775
	v_lshrrev_b32_e32 v3, 3, v4
	v_cmp_eq_u32_e32 vcc, 1, v5
	v_lshlrev_b32_e32 v4, 5, v3
	v_xor_b32_e32 v3, v4, v3
	v_mul_u32_u24_e32 v4, 0x4d, v0
	v_cndmask_b32_e32 v3, v4, v3, vcc
                                        ; implicit-def: $vgpr4
; %bb.2:                                ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
; %bb.3:                                ; %_L__BB23_2
	v_lshl_add_u32 v3, v4, 1, v4
	v_or_b32_e32 v3, 1, v3
; %bb.4:                                ; %_L__BB23_3
	s_or_b64 exec, exec, s[0:1]
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_cmp_ne_u32_e32 vcc, 0, v0
	v_mbcnt_hi_u32_b32 v4, -1, v4
	v_lshlrev_b32_e32 v5, 2, v4
	v_and_b32_e32 v5, 0xfc, v5
	v_xor_b32_e32 v6, 64, v5
	v_xor_b32_e32 v7, 32, v5
	ds_bpermute_b32 v6, v6, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	ds_bpermute_b32 v6, v7, v3
	v_xor_b32_e32 v7, 16, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	ds_bpermute_b32 v6, v7, v3
	v_xor_b32_e32 v7, 8, v5
	v_xor_b32_e32 v5, 4, v5
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	ds_bpermute_b32 v6, v7, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v6, v3
	v_and_b32_e32 v6, 31, v4
	ds_bpermute_b32 v5, v5, v3
	v_sub_nc_u32_e64 v6, v6, 1 clamp
	v_and_or_b32 v4, v4, 32, v6
	v_lshlrev_b32_e32 v4, 2, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	ds_bpermute_b32 v4, v4, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v0, 0, v4, vcc
	v_xor_b32_e32 v3, v0, v3
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end23:
	.size	k_div_join, .Lfunc_end23-k_div_join
                                        ; -- End function
	.set k_div_join.num_vgpr, 8
	.set k_div_join.num_agpr, 0
	.set k_div_join.numbered_sgpr, 8
	.set k_div_join.num_named_barrier, 0
	.set k_div_join.private_seg_size, 0
	.set k_div_join.uses_vcc, 1
	.set k_div_join.uses_flat_scratch, 0
	.set k_div_join.has_dyn_sized_stack, 0
	.set k_div_join.has_recursion, 0
	.set k_div_join.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 352
; TotalNumSgprs: 10
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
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
	.globl	k_div_loop                      ; -- Begin function k_div_loop
	.p2align	8
	.type	k_div_loop,@function
k_div_loop:                             ; @k_div_loop
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_mov_b64 s[4:5], 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 31, v0
	s_mov_b64 s[0:1], 0xffffffff
                                        ; implicit-def: $sgpr6_sgpr7
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc, v3, s8
	v_add_co_ci_u32_e64 v4, null, s9, v4, vcc
	global_load_dword v6, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_add_nc_u32_e32 v4, 1, v3
	v_and_b32_e32 v7, 31, v3
	v_and_b32_e32 v3, 32, v3
	v_and_b32_e32 v4, 31, v4
	v_cmp_ne_u32_e32 vcc, 31, v7
	v_cndmask_b32_e32 v4, 31, v4, vcc
	v_cmp_eq_u32_e32 vcc, 31, v0
	v_or_b32_e32 v7, v4, v3
	v_lshlrev_b64 v[3:4], v3, s[0:1]
	v_lshlrev_b32_e32 v7, 2, v7
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v5, 9, v6
	v_mul_hi_u32 v8, 0xaaaaaaab, v5
	v_lshrrev_b32_e32 v8, 2, v8
	v_mad_i32_i24 v8, v8, -6, v5
	s_inst_prefetch 0x1
	s_branch .LBB24_2
	.p2align	6
.LBB24_1:                               ; %Flow
                                        ;   in Loop: Header=BB24_2 Depth=1
	s_or_b64 exec, exec, s[8:9]
	s_and_b64 s[0:1], exec, s[6:7]
	s_or_b64 s[4:5], s[0:1], s[4:5]
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execz .LBB24_4
.LBB24_2:                               ; %_L__BB24_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v0, v2
	v_mov_b32_e32 v5, v6
	s_or_b64 s[6:7], s[6:7], exec
	s_mov_b64 s[8:9], exec
                                        ; implicit-def: $vgpr6
	v_cmp_lt_u32_e64 s[0:1], v0, v8
	v_and_b32_e32 v10, s1, v4
	v_and_b32_e32 v9, s0, v3
	v_cmpx_ne_u64_e32 0, v[9:10]
	s_cbranch_execz .LBB24_1
; %bb.3:                                ; %_L__BB24_3
                                        ;   in Loop: Header=BB24_2 Depth=1
	v_mad_u64_u32 v[9:10], null, v5, 3, v[0:1]
	s_andn2_b64 s[6:7], s[6:7], exec
	v_cndmask_b32_e64 v2, v5, v9, s[0:1]
	ds_bpermute_b32 v6, v7, v2
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v6, v6, 0, vcc
	v_xor_b32_e32 v6, v6, v2
	v_add_nc_u32_e32 v2, 1, v0
	s_branch .LBB24_1
.LBB24_4:                               ; %k_div_loop_after1867
	s_inst_prefetch 0x2
	s_or_b64 exec, exec, s[4:5]
	v_lshlrev_b32_e32 v1, 1, v1
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v6, v0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v1, vcc, v1, s10
	v_add_co_ci_u32_e64 v2, null, s11, v2, vcc
	global_store_dwordx2 v[1:2], v[5:6], off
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
.Lfunc_end24:
	.size	k_div_loop, .Lfunc_end24-k_div_loop
                                        ; -- End function
	.set k_div_loop.num_vgpr, 11
	.set k_div_loop.num_agpr, 0
	.set k_div_loop.numbered_sgpr, 12
	.set k_div_loop.num_named_barrier, 0
	.set k_div_loop.private_seg_size, 0
	.set k_div_loop.uses_vcc, 1
	.set k_div_loop.uses_flat_scratch, 0
	.set k_div_loop.has_dyn_sized_stack, 0
	.set k_div_loop.has_recursion, 0
	.set k_div_loop.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 360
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
	.globl	k_block_reduce                  ; -- Begin function k_block_reduce
	.p2align	8
	.type	k_block_reduce,@function
k_block_reduce:                         ; @k_block_reduce
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	s_mov_b64 s[0:1], exec
	global_load_dword v1, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v7, -1, v3
	v_and_b32_e32 v8, 32, v7
	v_and_b32_e32 v9, 31, v7
	v_add_nc_u32_e32 v6, 8, v7
	v_add_nc_u32_e32 v11, 4, v7
	v_add_nc_u32_e32 v12, 2, v7
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v4, 0x3ff, v1
	v_cvt_f32_u32_e32 v3, v4
	v_or_b32_e32 v4, 16, v7
	v_fmaak_f32 v5, 0.5, v3, 0xc2c80000
	v_and_or_b32 v3, v4, 31, v8
	v_and_b32_e32 v4, 0x7fffffff, v5
	v_lshlrev_b32_e32 v3, 2, v3
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v4
	ds_bpermute_b32 v10, v3, v1
	v_cndmask_b32_e32 v4, 0x7fffffff, v5, vcc
	v_cmp_gt_u32_e32 vcc, 24, v9
	ds_bpermute_b32 v5, v3, v4
	v_cndmask_b32_e32 v6, v7, v6, vcc
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v10, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v5, v5, v4
	v_and_or_b32 v4, v6, 31, v8
	v_and_b32_e32 v6, 0x7fffffff, v5
	v_lshlrev_b32_e32 v4, 2, v4
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v6
	v_cndmask_b32_e32 v5, 0x7fffffff, v5, vcc
	v_cmp_gt_u32_e32 vcc, 28, v9
	ds_bpermute_b32 v6, v4, v5
	v_cndmask_b32_e32 v11, v7, v11, vcc
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v6, v5
	v_and_or_b32 v5, v11, 31, v8
	ds_bpermute_b32 v11, v4, v1
	v_and_b32_e32 v10, 0x7fffffff, v6
	v_lshlrev_b32_e32 v5, 2, v5
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v10
	v_cndmask_b32_e32 v6, 0x7fffffff, v6, vcc
	v_cmp_gt_u32_e32 vcc, 30, v9
	ds_bpermute_b32 v10, v5, v6
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v11, v1
	v_cndmask_b32_e32 v11, v7, v12, vcc
	v_add_nc_u32_e32 v7, 1, v7
	ds_bpermute_b32 v12, v5, v1
	v_and_b32_e32 v7, 31, v7
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v10, v10, v6
	v_and_or_b32 v6, v11, 31, v8
	v_and_b32_e32 v11, 0x7fffffff, v10
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v1, v12, v1
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v11
	ds_bpermute_b32 v12, v6, v1
	v_cndmask_b32_e32 v10, 0x7fffffff, v10, vcc
	v_cmp_ne_u32_e32 vcc, 31, v9
	ds_bpermute_b32 v11, v6, v10
	v_cndmask_b32_e32 v7, 31, v7, vcc
	v_or_b32_e32 v7, v7, v8
	v_lshlrev_b32_e32 v7, 2, v7
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v12, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v9, v11, v10
	v_and_b32_e32 v8, 0x7fffffff, v9
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v8
	v_and_b32_e32 v8, 31, v0
	v_cndmask_b32_e32 v10, 0x7fffffff, v9, vcc
	ds_bpermute_b32 v9, v7, v1
	ds_bpermute_b32 v11, v7, v10
	v_cmpx_eq_u32_e32 0, v8
	s_cbranch_execz .LBB25_2
; %bb.1:                                ; %k_block_reduce_after1947
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v10, v11, v10
	v_lshrrev_b32_e32 v12, 3, v0
	v_add_nc_u32_e32 v1, v9, v1
	v_and_b32_e32 v11, 0x7fffffff, v10
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v11
	v_cndmask_b32_e32 v10, 0x7fffffff, v10, vcc
	ds_write2_b32 v12, v10, v1 offset1:32
.LBB25_2:                               ; %_L__BB25_2
	s_or_b64 exec, exec, s[0:1]
	s_add_i32 s4, s4, 31
	v_mov_b32_e32 v1, 0
	s_lshr_b32 s0, s4, 5
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_u32_e32 vcc, s0, v0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b64 s[0:1], vcc
; %bb.3:                                ; %k_block_reduce_after1964
	v_lshlrev_b32_e32 v1, 2, v8
	ds_read2_b32 v[1:2], v1 offset1:32
; %bb.4:                                ; %_L__BB25_4
	s_or_b64 exec, exec, s[0:1]
	s_mov_b64 s[0:1], exec
	v_cmpx_gt_u32_e32 32, v0
	s_cbranch_execz .LBB25_6
; %bb.5:                                ; %k_block_reduce_after1976
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v8, v3, v1
	ds_bpermute_b32 v3, v3, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v1, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v3, v2
	v_and_b32_e32 v8, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v8
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc
	ds_bpermute_b32 v8, v4, v1
	ds_bpermute_b32 v4, v4, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v8, v1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v4, v2
	v_and_b32_e32 v8, 0x7fffffff, v1
	ds_bpermute_b32 v4, v5, v2
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v8
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc
	ds_bpermute_b32 v3, v5, v1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v4, v2
	ds_bpermute_b32 v4, v6, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v4, v2
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc
	ds_bpermute_b32 v4, v7, v2
	ds_bpermute_b32 v3, v6, v1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v4, v2
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v3
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc
	ds_bpermute_b32 v3, v7, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc, 0x7f800001, v3
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc
.LBB25_6:                               ; %_L__BB25_6
	s_or_b64 exec, exec, s[0:1]
	s_mov_b32 s1, 0
	s_mov_b64 s[4:5], exec
	v_cmpx_eq_u32_e32 0, v0
	s_cbranch_execz .LBB25_8
; %bb.7:                                ; %k_block_reduce_after2018
	s_lshl_b32 s0, s6, 1
	v_mov_b32_e32 v3, 0
	s_lshl_b64 s[0:1], s[0:1], 2
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v0, v2
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, s3
	global_store_dwordx2 v3, v[0:1], s[0:1]
.LBB25_8:                               ; %_L__BB25_8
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
		.amdhsa_wavefront_size32 0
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
.Lfunc_end25:
	.size	k_block_reduce, .Lfunc_end25-k_block_reduce
                                        ; -- End function
	.set k_block_reduce.num_vgpr, 13
	.set k_block_reduce.num_agpr, 0
	.set k_block_reduce.numbered_sgpr, 8
	.set k_block_reduce.num_named_barrier, 0
	.set k_block_reduce.private_seg_size, 0
	.set k_block_reduce.uses_vcc, 1
	.set k_block_reduce.uses_flat_scratch, 0
	.set k_block_reduce.has_dyn_sized_stack, 0
	.set k_block_reduce.has_recursion, 0
	.set k_block_reduce.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 976
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 256 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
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
	.globl	k_block_scan                    ; -- Begin function k_block_scan
	.p2align	8
	.type	k_block_scan,@function
k_block_scan:                           ; @k_block_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_and_b32_e32 v10, 31, v0
	s_mov_b64 s[12:13], exec
	v_cmp_gt_u32_e64 s[4:5], 8, v10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_cmp_gt_u32_e64 s[6:7], 16, v10
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc
	global_load_dword v5, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v7, -1, v3
	v_and_b32_e32 v6, 31, v7
	v_and_b32_e32 v8, 32, v7
	v_add_nc_u32_e32 v9, 30, v7
	v_sub_nc_u32_e64 v3, v6, 1 clamp
	v_cmp_lt_u32_e32 vcc, 1, v6
	v_cmp_lt_u32_e64 s[0:1], 3, v6
	v_cmp_lt_u32_e64 s[2:3], 7, v6
	v_or_b32_e32 v3, v3, v8
	v_cndmask_b32_e32 v9, v7, v9, vcc
	v_cmp_eq_u32_e32 vcc, 0, v10
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_or_b32 v9, v9, 31, v8
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v4, v3, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v4, 0, vcc
	v_lshlrev_b32_e32 v4, 2, v9
	v_add_nc_u32_e32 v9, v11, v5
	v_add_nc_u32_e32 v11, 28, v7
	ds_bpermute_b32 v5, v4, v9
	v_cndmask_b32_e64 v11, v7, v11, s[0:1]
	v_cmp_gt_u32_e64 s[0:1], 2, v10
	v_and_or_b32 v11, v11, 31, v8
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v12, v5, 0, s[0:1]
	v_lshlrev_b32_e32 v5, 2, v11
	v_add_nc_u32_e32 v9, v12, v9
	v_add_nc_u32_e32 v12, 24, v7
	ds_bpermute_b32 v11, v5, v9
	v_cndmask_b32_e64 v6, v7, v12, s[2:3]
	v_cmp_gt_u32_e64 s[2:3], 4, v10
	v_and_b32_e32 v12, 16, v7
	v_and_or_b32 v6, v6, 31, v8
	v_add_nc_u32_e32 v7, v12, v7
	v_lshlrev_b32_e32 v6, 2, v6
	v_and_or_b32 v7, v7, 31, v8
	v_lshlrev_b32_e32 v8, 2, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v11, 0, s[2:3]
	v_add_nc_u32_e32 v9, v11, v9
	ds_bpermute_b32 v11, v6, v9
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v11, 0, s[4:5]
	v_add_nc_u32_e32 v7, v11, v9
	v_lshrrev_b32_e32 v11, 3, v0
	ds_bpermute_b32 v9, v8, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v9, v9, 0, s[6:7]
	v_add_nc_u32_e32 v7, v9, v7
	v_and_b32_e32 v9, 0x7c, v11
	v_cmpx_eq_u32_e32 31, v10
; %bb.1:                                ; %k_block_scan_after2089
	ds_write_b32 v9, v7
; %bb.2:                                ; %_L__BB26_2
	s_or_b64 exec, exec, s[12:13]
	s_mov_b64 s[12:13], exec
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	v_cmpx_gt_u32_e32 32, v0
	s_cbranch_execz .LBB26_4
; %bb.3:                                ; %k_block_scan_after2097
	v_lshlrev_b32_e32 v0, 2, v0
	ds_read_b32 v10, v0
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v3, v3, v10
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v3, v3, 0, vcc
	v_add_nc_u32_e32 v3, v3, v10
	ds_bpermute_b32 v4, v4, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s[0:1]
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v5, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s[2:3]
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v6, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s[4:5]
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v8, v3
	v_sub_nc_u32_e32 v3, v3, v10
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s[6:7]
	v_add_nc_u32_e32 v3, v3, v4
	ds_write_b32 v0, v3
.LBB26_4:                               ; %_L__BB26_4
	s_or_b64 exec, exec, s[12:13]
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	ds_read_b32 v0, v9
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v7
	v_add_co_u32 v0, vcc, v1, s10
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 13
		.amdhsa_next_free_sgpr 14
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
	.set k_block_scan.num_vgpr, 13
	.set k_block_scan.num_agpr, 0
	.set k_block_scan.numbered_sgpr, 14
	.set k_block_scan.num_named_barrier, 0
	.set k_block_scan.private_seg_size, 0
	.set k_block_scan.uses_vcc, 1
	.set k_block_scan.uses_flat_scratch, 0
	.set k_block_scan.has_dyn_sized_stack, 0
	.set k_block_scan.has_recursion, 0
	.set k_block_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 660
; TotalNumSgprs: 16
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 128 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 16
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
	.globl	k_shfl_half                     ; -- Begin function k_shfl_half
	.p2align	8
	.type	k_shfl_half,@function
k_shfl_half:                            ; @k_shfl_half
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[5:6], null, s6, s4, v[0:1]
	v_mov_b32_e32 v6, 0
	v_and_b32_e32 v0, 16, v0
	v_lshlrev_b64 v[1:2], 2, v[5:6]
	v_add_co_u32 v1, vcc, v1, s0
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc
	s_mov_b64 s[0:1], exec
	global_load_dword v6, v[1:2], off
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_mbcnt_hi_u32_b32 v4, -1, v1
	v_and_b32_e32 v7, 16, v4
	v_and_b32_e32 v8, 31, v4
	v_and_b32_e32 v10, 32, v4
	v_lshlrev_b32_e32 v9, 2, v4
	v_or_b32_e32 v1, 15, v7
	v_xor_b32_e32 v2, 5, v8
	v_and_b32_e32 v11, 0xc0, v9
	v_cmp_lt_u32_e32 vcc, v8, v1
	v_add_co_ci_u32_e64 v3, null, 0, v4, vcc
	v_cmp_gt_u32_e32 vcc, v2, v1
	v_cndmask_b32_e32 v1, v2, v8, vcc
	v_and_or_b32 v2, v3, 31, v10
	v_or_b32_e32 v1, v1, v10
	v_lshlrev_b32_e32 v2, 2, v2
	v_lshlrev_b32_e32 v3, 2, v1
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v1, v2, v6
	ds_bpermute_b32 v2, v3, v6
	ds_bpermute_b32 v3, v11, v6 offset:12
	v_cmpx_ne_u32_e32 0, v0
	s_xor_b64 s[0:1], exec, s[0:1]
	s_cbranch_execz .LBB27_2
; %bb.1:                                ; %_L__BB27_1
	v_add_nc_u32_e32 v0, -2, v8
                                        ; implicit-def: $vgpr9
	v_cmp_lt_i32_e32 vcc, v0, v7
	v_cndmask_b32_e32 v0, v0, v4, vcc
	v_and_or_b32 v0, v0, 31, v10
	v_lshlrev_b32_e32 v0, 2, v0
	ds_bpermute_b32 v4, v0, v6
                                        ; implicit-def: $vgpr6
.LBB27_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
	s_cbranch_execz .LBB27_4
; %bb.3:                                ; %_L__BB27_2
	v_and_b32_e32 v0, 0xfc, v9
	v_xor_b32_e32 v0, 4, v0
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v4, v0, v6
.LBB27_4:                               ; %_L__BB27_3
	s_or_b64 exec, exec, s[0:1]
	v_lshlrev_b32_e32 v5, 2, v5
	v_mov_b32_e32 v6, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v5, vcc, v5, s2
	v_add_co_ci_u32_e64 v6, null, s3, v6, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[5:6], v[1:4], off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 12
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
.Lfunc_end27:
	.size	k_shfl_half, .Lfunc_end27-k_shfl_half
                                        ; -- End function
	.set k_shfl_half.num_vgpr, 12
	.set k_shfl_half.num_agpr, 0
	.set k_shfl_half.numbered_sgpr, 8
	.set k_shfl_half.num_named_barrier, 0
	.set k_shfl_half.private_seg_size, 0
	.set k_shfl_half.uses_vcc, 1
	.set k_shfl_half.uses_flat_scratch, 0
	.set k_shfl_half.has_dyn_sized_stack, 0
	.set k_shfl_half.has_recursion, 0
	.set k_shfl_half.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 328
; TotalNumSgprs: 10
; NumVgprs: 12
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 10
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
	.globl	k_lin_scan                      ; -- Begin function k_lin_scan
	.p2align	8
	.type	k_lin_scan,@function
k_lin_scan:                             ; @k_lin_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dwordx2 s[8:9], s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_lshr_b32 s7, s8, 16
	s_and_b32 s8, s8, 0xffff
	v_mad_u32_u24 v1, v2, s7, v1
	s_mul_i32 s4, s6, s8
	s_and_b32 s5, s9, 0xffff
	s_mul_i32 s4, s4, s7
	v_mad_u64_u32 v[0:1], null, v1, s8, v[0:1]
	v_mad_u64_u32 v[1:2], null, s4, s5, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshl_add_u32 v1, v1, 1, v1
	v_add_co_u32 v3, vcc, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc
	global_load_dword v7, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_mbcnt_hi_u32_b32 v3, -1, v3
	v_and_b32_e32 v8, 31, v3
	v_and_b32_e32 v9, 32, v3
	v_add_nc_u32_e32 v5, 30, v3
	v_add_nc_u32_e32 v6, 28, v3
	v_sub_nc_u32_e64 v4, v8, 1 clamp
	v_cmp_lt_u32_e32 vcc, 1, v8
	v_cmp_ne_u32_e64 s[0:1], 0, v8
	v_or_b32_e32 v4, v4, v9
	v_cndmask_b32_e32 v5, v3, v5, vcc
	v_lshlrev_b32_e32 v4, 2, v4
	v_and_or_b32 v5, v5, 31, v9
	v_lshlrev_b32_e32 v5, 2, v5
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v4, v4, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, 0, v4, s[0:1]
	v_cmp_lt_u32_e64 s[0:1], 3, v8
	v_add_nc_u32_e32 v4, v4, v7
	v_cndmask_b32_e64 v6, v3, v6, s[0:1]
	v_and_b32_e32 v7, 1, v7
	ds_bpermute_b32 v5, v5, v4
	v_and_or_b32 v6, v6, 31, v9
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v5, 0, v5, vcc
	v_cmp_lt_u32_e32 vcc, 7, v8
	v_add_nc_u32_e32 v4, v5, v4
	ds_bpermute_b32 v5, v6, v4
	v_add_nc_u32_e32 v6, 24, v3
	v_cndmask_b32_e32 v6, v3, v6, vcc
	v_and_or_b32 v6, v6, 31, v9
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v5, 0, v5, s[0:1]
	v_add_nc_u32_e32 v4, v5, v4
	ds_bpermute_b32 v5, v6, v4
	v_and_b32_e32 v6, 16, v3
	v_add_nc_u32_e32 v3, v6, v3
	v_and_or_b32 v3, v3, 31, v9
	v_lshlrev_b32_e32 v3, 2, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v5, 0, v5, vcc
	v_cmp_eq_u32_e32 vcc, v0, v8
	v_add_nc_u32_e32 v10, v5, v4
	v_lshlrev_b64 v[5:6], 2, v[1:2]
	v_cndmask_b32_e64 v12, 0, 1, vcc
	v_cmp_ne_u32_e32 vcc, 0, v7
	v_mov_b32_e32 v4, v2
	ds_bpermute_b32 v11, v3, v10
	v_add_nc_u32_e32 v3, 1, v1
	v_add_co_u32 v5, s[0:1], v5, s2
	v_add_nc_u32_e32 v1, 2, v1
	v_add_co_ci_u32_e64 v6, null, s3, v6, s[0:1]
	s_and_b64 s[0:1], vcc, exec
	v_cmp_lt_u32_e32 vcc, 15, v8
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	v_lshrrev_b64 v[7:8], v9, s[0:1]
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v11, 0, v11, vcc
	v_add_co_u32 v2, vcc, v3, s2
	v_add_co_ci_u32_e64 v3, null, s3, v4, vcc
	v_add_nc_u32_e32 v4, v11, v10
	v_add_co_u32 v0, vcc, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc
	global_store_dword v[5:6], v4, off
	global_store_dword v[2:3], v7, off
	global_store_dword v[0:1], v12, off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 13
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
.Lfunc_end28:
	.size	k_lin_scan, .Lfunc_end28-k_lin_scan
                                        ; -- End function
	.set k_lin_scan.num_vgpr, 13
	.set k_lin_scan.num_agpr, 0
	.set k_lin_scan.numbered_sgpr, 10
	.set k_lin_scan.num_named_barrier, 0
	.set k_lin_scan.private_seg_size, 0
	.set k_lin_scan.uses_vcc, 1
	.set k_lin_scan.uses_flat_scratch, 0
	.set k_lin_scan.has_dyn_sized_stack, 0
	.set k_lin_scan.has_recursion, 0
	.set k_lin_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 532
; TotalNumSgprs: 12
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 12
; NumVGPRsForWavesPerEU: 13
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
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v6, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	global_load_dword v5, v[3:4], off
	v_and_b32_e32 v3, 32, v0
                                        ; implicit-def: $vgpr4
	v_cmp_ne_u32_e32 vcc, 0, v3
                                        ; implicit-def: $vgpr3
	s_and_saveexec_b64 s[0:1], vcc
	s_xor_b64 s[4:5], exec, s[0:1]
	s_cbranch_execz .LBB29_2
; %bb.1:                                ; %_L__BB29_1
	v_mbcnt_hi_u32_b32 v6, -1, v6
	v_and_b32_e32 v0, 31, v0
	v_and_b32_e32 v3, 31, v6
	v_and_b32_e32 v4, 32, v6
	v_add_nc_u32_e32 v8, 30, v6
	v_add_nc_u32_e32 v9, 28, v6
	v_cmp_lt_u32_e64 s[0:1], 15, v0
	v_sub_nc_u32_e64 v7, v3, 1 clamp
	v_cmp_lt_u32_e32 vcc, 1, v3
	v_or_b32_e32 v7, v7, v4
	v_cndmask_b32_e32 v8, v6, v8, vcc
	v_cmp_ne_u32_e32 vcc, 0, v0
	v_lshlrev_b32_e32 v7, 2, v7
	v_and_or_b32 v8, v8, 31, v4
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v7, v7, v5
	v_lshlrev_b32_e32 v8, 2, v8
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v7, 0, v7, vcc
	v_cmp_lt_u32_e32 vcc, 3, v3
	v_add_nc_u32_e32 v7, v7, v5
	v_cndmask_b32_e32 v9, v6, v9, vcc
	v_cmp_lt_u32_e32 vcc, 1, v0
	v_and_b32_e32 v5, 1, v5
	ds_bpermute_b32 v8, v8, v7
	v_and_or_b32 v9, v9, 31, v4
	v_lshlrev_b32_e32 v9, 2, v9
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v8, 0, v8, vcc
	v_cmp_lt_u32_e32 vcc, 7, v3
	v_add_nc_u32_e32 v7, v8, v7
	ds_bpermute_b32 v8, v9, v7
	v_add_nc_u32_e32 v9, 24, v6
	v_cndmask_b32_e32 v3, v6, v9, vcc
	v_cmp_lt_u32_e32 vcc, 3, v0
	v_and_or_b32 v3, v3, 31, v4
	v_lshlrev_b32_e32 v3, 2, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v8, 0, v8, vcc
	v_cmp_lt_u32_e32 vcc, 7, v0
	v_add_nc_u32_e32 v7, v8, v7
	v_and_b32_e32 v8, 16, v6
	ds_bpermute_b32 v3, v3, v7
	v_add_nc_u32_e32 v8, v8, v6
	v_and_or_b32 v8, v8, 31, v4
	v_lshlrev_b32_e32 v8, 2, v8
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v3, 0, v3, vcc
	v_cmp_ne_u32_e32 vcc, 0, v5
                                        ; implicit-def: $vgpr5
	v_add_nc_u32_e32 v7, v3, v7
	ds_bpermute_b32 v3, v8, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v0, 0, v3, s[0:1]
	v_lshrrev_b64 v[3:4], v4, vcc
	v_lshlrev_b32_e32 v4, 2, v6
                                        ; implicit-def: $vgpr6
	v_add_nc_u32_e32 v0, v0, v7
	v_xor_b32_e32 v3, v0, v3
.LBB29_2:                               ; %Flow
	s_andn2_saveexec_b64 s[4:5], s[4:5]
	s_cbranch_execz .LBB29_4
; %bb.3:                                ; %_L__BB29_2
	v_mbcnt_hi_u32_b32 v6, -1, v6
	s_waitcnt vmcnt(0)
	v_readlane_b32 s0, v5, 0
	v_readlane_b32 s1, v5, 32
	v_readlane_b32 s6, v5, 1
	v_readlane_b32 s7, v5, 57
	v_and_b32_e32 v0, 32, v6
	v_mov_b32_e32 v7, s0
	v_readlane_b32 s0, v5, 33
	v_lshrrev_b64 v[3:4], v0, exec
	v_cmp_eq_u32_e32 vcc, 0, v0
	v_mov_b32_e32 v4, s6
	v_readlane_b32 s6, v5, 3
	v_cndmask_b32_e32 v7, s1, v7, vcc
	v_bfe_i32 v8, v3, 0, 1
	v_readlane_b32 s1, v5, 2
	v_cndmask_b32_e32 v4, s0, v4, vcc
	v_readlane_b32 s0, v5, 34
	v_and_b32_e32 v9, 2, v3
	v_and_b32_e32 v7, v8, v7
	v_mov_b32_e32 v8, s1
	v_and_b32_e32 v11, 0x80000, v3
	v_max_u32_e32 v4, v7, v4
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 4, v3
	v_cndmask_b32_e64 v4, v4, v7, s[0:1]
	v_readlane_b32 s0, v5, 35
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 4
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 8, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 36
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 5
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 16, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 37
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 6
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 32, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 38
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 7
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 64, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 39
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 8
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x80, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 40
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 9
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x100, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 41
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 10
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x200, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 42
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 11
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x400, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 43
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 12
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x800, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 44
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 13
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x1000, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 45
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 14
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x2000, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 46
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 15
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x4000, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 47
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 16
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x8000, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 48
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 17
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x10000, v3
	v_cndmask_b32_e64 v4, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 49
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 18
	v_max_u32_e32 v8, v4, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x20000, v3
	v_cndmask_b32_e64 v4, v8, v4, s[0:1]
	v_readlane_b32 s0, v5, 50
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 19
	v_max_u32_e32 v7, v4, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_and_b32_e32 v9, 0x40000, v3
	v_cndmask_b32_e64 v7, v7, v4, s[0:1]
	v_readlane_b32 s0, v5, 51
	v_lshlrev_b32_e32 v4, 2, v6
	v_mov_b32_e32 v6, s6
	v_readlane_b32 s6, v5, 20
	v_max_u32_e32 v8, v7, v8
	v_and_b32_e32 v10, 0xfc, v4
	v_cndmask_b32_e32 v6, s0, v6, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v9
	v_xor_b32_e32 v9, 64, v10
	v_xor_b32_e32 v12, 32, v10
	v_cndmask_b32_e64 v7, v8, v7, s[0:1]
	v_readlane_b32 s0, v5, 52
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 21
	ds_bpermute_b32 v9, v9, v5
	v_max_u32_e32 v6, v7, v6
	v_xor_b32_e32 v13, 8, v10
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	v_and_b32_e32 v11, 0x100000, v3
	v_cndmask_b32_e64 v6, v6, v7, s[0:1]
	v_readlane_b32 s0, v5, 53
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 22
	v_max_u32_e32 v8, v6, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	v_and_b32_e32 v11, 0x200000, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v9, v9, v5
	v_cndmask_b32_e64 v6, v8, v6, s[0:1]
	v_readlane_b32 s0, v5, 54
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 23
	v_max_u32_e32 v7, v6, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	ds_bpermute_b32 v11, v12, v9
	v_and_b32_e32 v12, 0x400000, v3
	v_cndmask_b32_e64 v6, v7, v6, s[0:1]
	v_readlane_b32 s0, v5, 55
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 24
	v_max_u32_e32 v8, v6, v8
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v12
	v_and_b32_e32 v12, 0x800000, v3
	v_cndmask_b32_e64 v6, v8, v6, s[0:1]
	v_readlane_b32 s0, v5, 56
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 25
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v9, v11, v9
	v_max_u32_e32 v7, v6, v7
	v_and_b32_e32 v11, 0x1000000, v3
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v12
	v_xor_b32_e32 v12, 16, v10
	v_xor_b32_e32 v10, 4, v10
	v_cndmask_b32_e64 v6, v7, v6, s[0:1]
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 26
	ds_bpermute_b32 v12, v12, v9
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	v_max_u32_e32 v8, v6, v8
	v_cndmask_b32_e32 v7, s7, v7, vcc
	v_and_b32_e32 v11, 0x2000000, v3
	v_readlane_b32 s7, v5, 62
	v_cndmask_b32_e64 v6, v8, v6, s[0:1]
	v_readlane_b32 s0, v5, 58
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 27
	v_max_u32_e32 v7, v6, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	v_and_b32_e32 v11, 0x4000000, v3
	v_cndmask_b32_e64 v6, v7, v6, s[0:1]
	v_readlane_b32 s0, v5, 59
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 28
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v9, v12, v9
	v_max_u32_e32 v8, v6, v8
	v_and_b32_e32 v12, 0x8000000, v3
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	ds_bpermute_b32 v11, v13, v9
	v_cndmask_b32_e64 v6, v8, v6, s[0:1]
	v_readlane_b32 s0, v5, 60
	v_mov_b32_e32 v8, s6
	v_readlane_b32 s6, v5, 29
	v_max_u32_e32 v7, v6, v7
	v_cndmask_b32_e32 v8, s0, v8, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v12
	v_and_b32_e32 v12, 0x10000000, v3
	v_cndmask_b32_e64 v6, v7, v6, s[0:1]
	v_readlane_b32 s0, v5, 61
	v_mov_b32_e32 v7, s6
	v_readlane_b32 s6, v5, 30
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v9, v11, v9
	v_max_u32_e32 v8, v6, v8
	v_and_b32_e32 v11, 0x20000000, v3
	v_cndmask_b32_e32 v7, s0, v7, vcc
	v_cmp_eq_u32_e64 s[0:1], 0, v12
	ds_bpermute_b32 v10, v10, v9
	v_cndmask_b32_e64 v6, v8, v6, s[0:1]
	v_mov_b32_e32 v8, s6
	v_cmp_eq_u32_e64 s[0:1], 0, v11
	v_readlane_b32 s6, v5, 63
	v_max_u32_e32 v7, v6, v7
	v_cndmask_b32_e32 v8, s7, v8, vcc
	v_cndmask_b32_e64 v6, v7, v6, s[0:1]
	v_readlane_b32 s0, v5, 31
	v_and_b32_e32 v7, 2.0, v3
	v_and_b32_e32 v5, 7, v5
	v_max_u32_e32 v8, v6, v8
	v_mov_b32_e32 v11, s0
	v_cmp_eq_u32_e64 s[0:1], 0, v7
	v_cndmask_b32_e64 v7, v8, v6, s[0:1]
	v_cndmask_b32_e32 v6, s6, v11, vcc
	v_cmp_eq_u32_e32 vcc, 0, v5
	v_bcnt_u32_b32 v8, v3, 0
	v_max_u32_e32 v11, v7, v6
	v_lshrrev_b64 v[5:6], v0, vcc
	v_cmp_gt_i32_e32 vcc, 0, v3
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v0, v10, v9, v8
	v_cndmask_b32_e32 v3, v7, v11, vcc
	v_cmp_ne_u32_e32 vcc, 0, v5
	v_add_co_ci_u32_e64 v3, null, v0, v3, vcc
.LBB29_4:                               ; %_L__BB29_3
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v0, 0x80, v4
	; wave barrier
	ds_bpermute_b32 v0, v0, v3 offset:124
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v3
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 14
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
.Lfunc_end29:
	.size	k_div_warp, .Lfunc_end29-k_div_warp
                                        ; -- End function
	.set k_div_warp.num_vgpr, 14
	.set k_div_warp.num_agpr, 0
	.set k_div_warp.numbered_sgpr, 8
	.set k_div_warp.num_named_barrier, 0
	.set k_div_warp.private_seg_size, 0
	.set k_div_warp.uses_vcc, 1
	.set k_div_warp.uses_flat_scratch, 0
	.set k_div_warp.has_dyn_sized_stack, 0
	.set k_div_warp.has_recursion, 0
	.set k_div_warp.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2236
; TotalNumSgprs: 10
; NumVgprs: 14
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 14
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
	v_mbcnt_lo_u32_b32 v5, -1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc
	global_load_dword v3, v[3:4], off
	v_and_b32_e32 v4, 1, v0
	v_cmp_eq_u32_e32 vcc, 1, v4
                                        ; implicit-def: $vgpr4
	s_and_saveexec_b64 s[0:1], vcc
	s_xor_b64 s[0:1], exec, s[0:1]
	s_cbranch_execz .LBB30_2
; %bb.1:                                ; %_L__BB30_1
	v_mbcnt_hi_u32_b32 v0, -1, v5
                                        ; implicit-def: $vgpr5
	v_lshlrev_b32_e32 v0, 2, v0
	v_and_b32_e32 v0, 0xfc, v0
	v_xor_b32_e32 v0, 4, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v3
                                        ; implicit-def: $vgpr3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v4, 7, v0
                                        ; implicit-def: $vgpr0
.LBB30_2:                               ; %Flow
	s_andn2_saveexec_b64 s[0:1], s[0:1]
	s_cbranch_execz .LBB30_4
; %bb.3:                                ; %_L__BB30_2
	v_and_b32_e32 v0, 30, v0
	v_mbcnt_hi_u32_b32 v4, -1, v5
	v_and_or_b32 v0, v4, 32, v0
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v3 offset:4
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u32 v4, v0, 1, v0
.LBB30_4:                               ; %_L__BB30_3
	s_or_b64 exec, exec, s[0:1]
	v_add_co_u32 v0, vcc, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc
	global_store_dword v[0:1], v4, off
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
		.amdhsa_wavefront_size32 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 6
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
	.set k_info_div_full.num_vgpr, 6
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
; codeLenInByte = 236
; TotalNumSgprs: 10
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 6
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
    .vgpr_count:     12
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .wavefront_size: 64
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
    .vgpr_count:     29
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl_f32.kd
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_warp_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_warp_butterfly.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_warp_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .wavefront_size: 64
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
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         k_compact_block.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_a.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_b.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     13
    .sgpr_spill_count: 0
    .symbol:         k_div_c.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     102
    .sgpr_spill_count: 0
    .symbol:         k_match.kd
    .uses_dynamic_stack: false
    .vgpr_count:     31
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     76
    .sgpr_spill_count: 0
    .symbol:         k_redux.kd
    .uses_dynamic_stack: false
    .vgpr_count:     77
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl64.kd
    .uses_dynamic_stack: false
    .vgpr_count:     17
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     66
    .sgpr_spill_count: 0
    .symbol:         k_div_d.kd
    .uses_dynamic_stack: false
    .vgpr_count:     37
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_join.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_div_loop.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_block_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         k_block_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl_half.kd
    .uses_dynamic_stack: false
    .vgpr_count:     12
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         k_lin_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_warp.kd
    .uses_dynamic_stack: false
    .vgpr_count:     14
    .vgpr_spill_count: 0
    .wavefront_size: 64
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
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 64
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1030
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
