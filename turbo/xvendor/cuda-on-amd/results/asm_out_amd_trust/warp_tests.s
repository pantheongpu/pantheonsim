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
	v_mbcnt_lo_u32_b32 v43, -1, 0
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
	s_and_b32 s1, s0, 31
	global_load_dword v42, v[3:4], off
	v_and_b32_e32 v44, s1, v43
	s_xor_b32 s0, s1, 31
	s_not_b32 s1, s1
	v_or_b32_e32 v45, s0, v44
	s_mov_b32 s0, 0
.LBB2_1:                                ; %_L__BB2_1
                                        ; =>This Inner Loop Header: Depth=1
	v_add_nc_u32_e32 v1, s0, v0
	v_mov_b32_e32 v33, v2
	v_mov_b32_e32 v35, v2
	v_mov_b32_e32 v37, v2
	v_mov_b32_e32 v39, v2
	v_add_nc_u32_e32 v32, 40, v1
	v_add_nc_u32_e32 v34, 0x50, v1
	v_lshlrev_b64 v[46:47], 2, v[1:2]
	v_add_nc_u32_e32 v36, 0x78, v1
	v_add_nc_u32_e32 v38, 1, v1
	v_lshlrev_b64 v[32:33], 2, v[32:33]
	v_lshlrev_b64 v[34:35], 2, v[34:35]
	v_mov_b32_e32 v41, v2
	v_add_nc_u32_e32 v40, 41, v1
	v_lshlrev_b64 v[36:37], 2, v[36:37]
	v_add_co_u32 v46, vcc_lo, v46, s2
	v_lshlrev_b64 v[38:39], 2, v[38:39]
	v_add_co_ci_u32_e64 v47, null, s3, v47, vcc_lo
	v_add_co_u32 v48, vcc_lo, v32, s2
	v_lshlrev_b64 v[40:41], 2, v[40:41]
	v_add_co_ci_u32_e64 v49, null, s3, v33, vcc_lo
	v_add_co_u32 v50, vcc_lo, v34, s2
	s_and_b32 s4, s0, 24
	v_add_co_ci_u32_e64 v51, null, s3, v35, vcc_lo
	v_add_co_u32 v52, vcc_lo, v36, s2
	v_subrev_nc_u32_e32 v3, s4, v43
	v_add_co_ci_u32_e64 v53, null, s3, v37, vcc_lo
	v_add_co_u32 v38, vcc_lo, v38, s2
	v_add_co_ci_u32_e64 v39, null, s3, v39, vcc_lo
	v_add_co_u32 v40, vcc_lo, v40, s2
	v_add_co_ci_u32_e64 v41, null, s3, v41, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v3, v44
	s_or_b32 s5, s4, 1
	v_mov_b32_e32 v8, v2
	v_add_nc_u32_e32 v7, 0x51, v1
	v_mov_b32_e32 v9, v2
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_and_or_b32 v5, s5, s1, v44
	v_mov_b32_e32 v12, v2
	v_lshlrev_b64 v[7:8], 2, v[7:8]
	v_add_nc_u32_e32 v11, 2, v1
	v_lshlrev_b32_e32 v3, 2, v3
	s_or_b32 s6, s4, 2
	v_mov_b32_e32 v13, v2
	v_subrev_nc_u32_e32 v18, s6, v43
	v_mov_b32_e32 v14, v2
	v_and_b32_e32 v3, 0x7c, v3
	v_mov_b32_e32 v15, v2
	v_and_or_b32 v22, s6, s1, v44
	v_mov_b32_e32 v16, v2
	s_or_b32 s7, s4, 3
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v3, v3, v42
	v_mov_b32_e32 v19, v2
	v_mov_b32_e32 v20, v2
	s_or_b32 s8, s4, 4
	s_or_b32 s9, s4, 5
	s_or_b32 s10, s4, 6
	v_and_or_b32 v54, s9, s1, v44
	v_subrev_nc_u32_e32 v55, s10, v43
	v_xor_b32_e32 v56, s10, v43
	v_and_or_b32 v57, s10, s1, v44
	v_mov_b32_e32 v17, v2
	v_mov_b32_e32 v21, v2
	v_mov_b32_e32 v23, v2
	v_mov_b32_e32 v27, v2
	v_mov_b32_e32 v29, v2
	v_mov_b32_e32 v35, v2
	v_add_nc_u32_e32 v26, 0x55, v1
	v_add_nc_u32_e32 v28, 0x7d, v1
	v_add_nc_u32_e32 v34, 0x56, v1
	v_mov_b32_e32 v4, v2
	s_waitcnt lgkmcnt(0)
	global_store_dword v[46:47], v3, off
	v_add_nc_u32_e32 v3, s4, v43
	v_mov_b32_e32 v6, v2
	v_mov_b32_e32 v10, v2
	v_mov_b32_e32 v25, v2
	v_mov_b32_e32 v31, v2
	v_cmp_gt_i32_e32 vcc_lo, v3, v45
	v_mov_b32_e32 v37, v2
	v_add_nc_u32_e32 v24, 45, v1
	v_add_nc_u32_e32 v30, 6, v1
	v_add_nc_u32_e32 v36, 0x7e, v1
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_add_nc_u32_e32 v32, 46, v1
	v_add_nc_u32_e32 v46, 7, v1
	v_mov_b32_e32 v33, v2
	v_mov_b32_e32 v47, v2
	v_lshlrev_b32_e32 v3, 2, v3
	s_add_i32 s0, s0, 8
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[48:49], v3, off
	v_xor_b32_e32 v3, s4, v43
	v_add_nc_u32_e32 v48, 47, v1
	v_mov_b32_e32 v49, v2
	v_cmp_gt_i32_e32 vcc_lo, v3, v45
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[50:51], v3, off
	v_and_or_b32 v3, s4, s1, v44
	v_add_nc_u32_e32 v50, s8, v43
	v_xor_b32_e32 v51, s8, v43
	s_or_b32 s4, s4, 7
	s_cmp_lg_u32 s0, 40
	v_cmp_gt_u32_e32 vcc_lo, v3, v45
	v_add_nc_u32_e32 v58, s4, v43
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[52:53], v3, off
	v_subrev_nc_u32_e32 v3, s5, v43
	v_subrev_nc_u32_e32 v52, s9, v43
	v_add_nc_u32_e32 v53, s9, v43
	v_cmp_lt_i32_e32 vcc_lo, v3, v44
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[38:39], v3, off
	v_add_nc_u32_e32 v3, s5, v43
	v_mov_b32_e32 v39, v2
	v_add_nc_u32_e32 v38, 0x7f, v1
	v_cmp_gt_i32_e32 vcc_lo, v3, v45
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[40:41], v3, off
	v_xor_b32_e32 v3, s5, v43
	v_xor_b32_e32 v40, s7, v43
	v_and_or_b32 v41, s7, s1, v44
	v_cmp_gt_i32_e32 vcc_lo, v3, v45
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_add_nc_u32_e32 v8, 0x79, v1
	v_add_nc_u32_e32 v3, s6, v43
	v_lshlrev_b64 v[7:8], 2, v[8:9]
	v_xor_b32_e32 v9, s6, v43
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v5, v45
	v_cndmask_b32_e32 v5, v5, v43, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v5, v5, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v5, off
	v_lshlrev_b64 v[7:8], 2, v[11:12]
	v_subrev_nc_u32_e32 v5, s7, v43
	v_add_nc_u32_e32 v11, s7, v43
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v18, v44
	v_cndmask_b32_e32 v12, v18, v43, vcc_lo
	v_add_nc_u32_e32 v18, 43, v1
	v_lshlrev_b32_e32 v12, 2, v12
	v_and_b32_e32 v12, 0x7c, v12
	ds_bpermute_b32 v12, v12, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v12, off
	v_add_nc_u32_e32 v12, 42, v1
	v_lshlrev_b64 v[7:8], 2, v[12:13]
	v_add_nc_u32_e32 v13, 0x52, v1
	v_subrev_nc_u32_e32 v12, s8, v43
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v3, v45
	v_cndmask_b32_e32 v3, v3, v43, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_lshlrev_b64 v[7:8], 2, v[13:14]
	v_add_nc_u32_e32 v14, 0x7a, v1
	v_and_or_b32 v13, s8, s1, v44
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v9, v45
	v_cndmask_b32_e32 v3, v9, v43, vcc_lo
	v_add_nc_u32_e32 v9, 44, v1
	v_lshlrev_b32_e32 v3, 2, v3
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_lshlrev_b64 v[7:8], 2, v[14:15]
	v_add_nc_u32_e32 v15, 3, v1
	v_xor_b32_e32 v14, s9, v43
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v22, v45
	v_cndmask_b32_e32 v3, v22, v43, vcc_lo
	v_add_nc_u32_e32 v22, 5, v1
	v_lshlrev_b32_e32 v3, 2, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_lshlrev_b64 v[7:8], 2, v[15:16]
	v_add_nc_u32_e32 v15, s10, v43
	v_add_nc_u32_e32 v16, 0x54, v1
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v5, v44
	v_cndmask_b32_e32 v3, v5, v43, vcc_lo
	v_add_nc_u32_e32 v5, 4, v1
	v_lshlrev_b32_e32 v3, 2, v3
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_lshlrev_b64 v[7:8], 2, v[18:19]
	v_add_nc_u32_e32 v19, 0x53, v1
	v_subrev_nc_u32_e32 v18, s4, v43
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v11, v45
	v_cndmask_b32_e32 v3, v11, v43, vcc_lo
	v_xor_b32_e32 v11, s4, v43
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0x7c, v3
	ds_bpermute_b32 v3, v3, v42
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v3, off
	v_lshlrev_b64 v[7:8], 2, v[19:20]
	v_and_or_b32 v19, s4, s1, v44
	v_add_nc_u32_e32 v20, 0x7c, v1
	v_add_nc_u32_e32 v3, 0x7b, v1
	v_add_nc_u32_e32 v1, 0x57, v1
	v_add_co_u32 v7, vcc_lo, v7, s2
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v40, v45
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_cndmask_b32_e32 v40, v40, v43, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v41, v45
	v_cndmask_b32_e32 v41, v41, v43, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v12, v44
	v_cndmask_b32_e32 v59, v12, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v50, v45
	v_cndmask_b32_e32 v50, v50, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v51, v45
	v_cndmask_b32_e32 v51, v51, v43, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v13, v45
	v_cndmask_b32_e32 v60, v13, v43, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v52, v44
	v_cndmask_b32_e32 v52, v52, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v53, v45
	v_cndmask_b32_e32 v53, v53, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v14, v45
	v_cndmask_b32_e32 v61, v14, v43, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v54, v45
	v_lshlrev_b64 v[13:14], 2, v[20:21]
	v_cndmask_b32_e32 v54, v54, v43, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v55, v44
	v_cndmask_b32_e32 v55, v55, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v15, v45
	v_cndmask_b32_e32 v62, v15, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v56, v45
	v_cndmask_b32_e32 v56, v56, v43, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v57, v45
	v_cndmask_b32_e32 v57, v57, v43, vcc_lo
	v_cmp_lt_i32_e32 vcc_lo, v18, v44
	v_cndmask_b32_e32 v63, v18, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v58, v45
	v_cndmask_b32_e32 v58, v58, v43, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v11, v45
	v_cndmask_b32_e32 v64, v11, v43, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, v19, v45
	v_lshlrev_b64 v[11:12], 2, v[16:17]
	v_lshlrev_b64 v[15:16], 2, v[22:23]
	v_lshlrev_b64 v[21:22], 2, v[28:29]
	v_lshlrev_b64 v[17:18], 2, v[24:25]
	v_cndmask_b32_e32 v65, v19, v43, vcc_lo
	v_lshlrev_b64 v[19:20], 2, v[26:27]
	v_lshlrev_b64 v[27:28], 2, v[34:35]
	v_lshlrev_b32_e32 v35, 2, v40
	v_add_co_u32 v3, vcc_lo, v3, s2
	v_add_co_ci_u32_e64 v4, null, s3, v4, vcc_lo
	ds_bpermute_b32 v35, v35, v42
	v_add_co_u32 v5, vcc_lo, v5, s2
	v_add_co_ci_u32_e64 v6, null, s3, v6, vcc_lo
	v_add_co_u32 v9, vcc_lo, v9, s2
	v_lshlrev_b64 v[23:24], 2, v[30:31]
	v_lshlrev_b64 v[29:30], 2, v[36:37]
	v_lshlrev_b32_e32 v37, 2, v59
	v_add_co_ci_u32_e64 v10, null, s3, v10, vcc_lo
	v_add_co_u32 v11, vcc_lo, v11, s2
	v_add_co_ci_u32_e64 v12, null, s3, v12, vcc_lo
	v_add_co_u32 v13, vcc_lo, v13, s2
	v_lshlrev_b64 v[25:26], 2, v[32:33]
	v_lshlrev_b64 v[31:32], 2, v[46:47]
	s_waitcnt lgkmcnt(0)
	global_store_dword v[7:8], v35, off
	v_lshlrev_b64 v[35:36], 2, v[38:39]
	v_lshlrev_b32_e32 v38, 2, v50
	v_lshlrev_b64 v[7:8], 2, v[1:2]
	v_lshlrev_b32_e32 v1, 2, v41
	v_lshlrev_b32_e32 v41, 2, v52
	v_lshlrev_b32_e32 v46, 2, v53
	v_add_co_ci_u32_e64 v14, null, s3, v14, vcc_lo
	v_add_co_u32 v15, vcc_lo, v15, s2
	v_and_b32_e32 v37, 0x7c, v37
	v_and_b32_e32 v38, 0x7c, v38
	v_lshlrev_b32_e32 v39, 2, v51
	v_add_co_ci_u32_e64 v16, null, s3, v16, vcc_lo
	v_add_co_u32 v17, vcc_lo, v17, s2
	v_lshlrev_b64 v[33:34], 2, v[48:49]
	v_lshlrev_b32_e32 v40, 2, v60
	v_lshlrev_b32_e32 v49, 2, v55
	v_lshlrev_b32_e32 v50, 2, v62
	v_add_co_ci_u32_e64 v18, null, s3, v18, vcc_lo
	v_add_co_u32 v19, vcc_lo, v19, s2
	ds_bpermute_b32 v1, v1, v42
	v_and_b32_e32 v41, 0x7c, v41
	v_and_b32_e32 v46, 0x7c, v46
	ds_bpermute_b32 v37, v37, v42
	v_lshlrev_b32_e32 v47, 2, v61
	v_add_co_ci_u32_e64 v20, null, s3, v20, vcc_lo
	v_add_co_u32 v21, vcc_lo, v21, s2
	ds_bpermute_b32 v38, v38, v42
	v_lshlrev_b32_e32 v48, 2, v54
	v_lshlrev_b32_e32 v53, 2, v63
	ds_bpermute_b32 v39, v39, v42
	v_lshlrev_b32_e32 v54, 2, v58
	v_add_co_ci_u32_e64 v22, null, s3, v22, vcc_lo
	v_add_co_u32 v23, vcc_lo, v23, s2
	ds_bpermute_b32 v40, v40, v42
	v_and_b32_e32 v49, 0x7c, v49
	v_and_b32_e32 v50, 0x7c, v50
	ds_bpermute_b32 v41, v41, v42
	v_lshlrev_b32_e32 v51, 2, v56
	v_add_co_ci_u32_e64 v24, null, s3, v24, vcc_lo
	v_add_co_u32 v25, vcc_lo, v25, s2
	ds_bpermute_b32 v46, v46, v42
	v_lshlrev_b32_e32 v52, 2, v57
	ds_bpermute_b32 v47, v47, v42
	v_add_co_ci_u32_e64 v26, null, s3, v26, vcc_lo
	v_add_co_u32 v27, vcc_lo, v27, s2
	ds_bpermute_b32 v48, v48, v42
	v_and_b32_e32 v53, 0x7c, v53
	v_and_b32_e32 v54, 0x7c, v54
	ds_bpermute_b32 v49, v49, v42
	v_lshlrev_b32_e32 v55, 2, v64
	v_add_co_ci_u32_e64 v28, null, s3, v28, vcc_lo
	v_add_co_u32 v29, vcc_lo, v29, s2
	ds_bpermute_b32 v50, v50, v42
	v_lshlrev_b32_e32 v56, 2, v65
	ds_bpermute_b32 v51, v51, v42
	v_add_co_ci_u32_e64 v30, null, s3, v30, vcc_lo
	v_add_co_u32 v31, vcc_lo, v31, s2
	ds_bpermute_b32 v52, v52, v42
	ds_bpermute_b32 v53, v53, v42
	v_add_co_ci_u32_e64 v32, null, s3, v32, vcc_lo
	v_add_co_u32 v33, vcc_lo, v33, s2
	ds_bpermute_b32 v54, v54, v42
	ds_bpermute_b32 v55, v55, v42
	v_add_co_ci_u32_e64 v34, null, s3, v34, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, s2
	ds_bpermute_b32 v56, v56, v42
	v_add_co_ci_u32_e64 v8, null, s3, v8, vcc_lo
	v_add_co_u32 v35, vcc_lo, v35, s2
	v_add_co_ci_u32_e64 v36, null, s3, v36, vcc_lo
	s_waitcnt lgkmcnt(16)
	global_store_dword v[3:4], v1, off
	s_waitcnt lgkmcnt(15)
	global_store_dword v[5:6], v37, off
	s_waitcnt lgkmcnt(14)
	global_store_dword v[9:10], v38, off
	s_waitcnt lgkmcnt(13)
	global_store_dword v[11:12], v39, off
	s_waitcnt lgkmcnt(12)
	global_store_dword v[13:14], v40, off
	s_waitcnt lgkmcnt(11)
	global_store_dword v[15:16], v41, off
	s_waitcnt lgkmcnt(10)
	global_store_dword v[17:18], v46, off
	s_waitcnt lgkmcnt(9)
	global_store_dword v[19:20], v47, off
	s_waitcnt lgkmcnt(8)
	global_store_dword v[21:22], v48, off
	s_waitcnt lgkmcnt(7)
	global_store_dword v[23:24], v49, off
	s_waitcnt lgkmcnt(6)
	global_store_dword v[25:26], v50, off
	s_waitcnt lgkmcnt(5)
	global_store_dword v[27:28], v51, off
	s_waitcnt lgkmcnt(4)
	global_store_dword v[29:30], v52, off
	s_waitcnt lgkmcnt(3)
	global_store_dword v[31:32], v53, off
	s_waitcnt lgkmcnt(2)
	global_store_dword v[33:34], v54, off
	s_waitcnt lgkmcnt(1)
	global_store_dword v[7:8], v55, off
	s_waitcnt lgkmcnt(0)
	global_store_dword v[35:36], v56, off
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 66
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
.Lfunc_end2:
	.size	k_shfl_sweep, .Lfunc_end2-k_shfl_sweep
                                        ; -- End function
	.set k_shfl_sweep.num_vgpr, 66
	.set k_shfl_sweep.num_agpr, 0
	.set k_shfl_sweep.numbered_sgpr, 11
	.set k_shfl_sweep.num_named_barrier, 0
	.set k_shfl_sweep.private_seg_size, 0
	.set k_shfl_sweep.uses_vcc, 1
	.set k_shfl_sweep.uses_flat_scratch, 0
	.set k_shfl_sweep.has_dyn_sized_stack, 0
	.set k_shfl_sweep.has_recursion, 0
	.set k_shfl_sweep.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2580
; TotalNumSgprs: 13
; NumVgprs: 66
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 8
; NumSGPRsForWavesPerEU: 13
; NumVGPRsForWavesPerEU: 66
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
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
	s_lshl_b32 s0, s4, 2
	s_and_b32 s0, s0, 0x7c
	global_load_dword v0, v[0:1], off
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_mov_b32_e32 v8, s0
	v_add_nc_u32_e32 v2, -3, v1
	v_or_b32_e32 v3, 15, v1
	v_add_nc_u32_e32 v6, 5, v1
	v_cmp_gt_i32_e32 vcc_lo, 0, v2
	v_cndmask_b32_e32 v2, v2, v1, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v6, v3
	v_lshlrev_b32_e32 v2, 2, v2
	v_cndmask_b32_e32 v3, v6, v1, vcc_lo
	v_xor_b32_e32 v6, 7, v1
	v_and_b32_e32 v2, 0x7c, v2
	v_lshlrev_b32_e32 v3, 2, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_and_b32_e32 v3, 0x7c, v3
	v_cndmask_b32_e32 v1, v1, v6, vcc_lo
	v_lshlrev_b32_e32 v7, 2, v1
	s_waitcnt vmcnt(0)
	v_and_or_b32 v0, 0x7fffff, v0, 0.5
	v_add_f32_e32 v0, 0x3e800000, v0
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v0
	v_cndmask_b32_e32 v6, 0x7fffffff, v0, vcc_lo
	v_add_co_u32 v4, vcc_lo, v4, s2
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc_lo
	ds_bpermute_b32 v0, v2, v6
	ds_bpermute_b32 v1, v3, v6
	ds_bpermute_b32 v2, v7, v6
	ds_bpermute_b32 v3, v8, v6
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
		.amdhsa_next_free_vgpr 9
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
	.set k_shfl_f32.num_vgpr, 9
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
; codeLenInByte = 292
; TotalNumSgprs: 10
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	s_mov_b32 s0, 0x3e000000
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_nc_u32_e32 v4, 16, v3
	v_add_nc_u32_e32 v7, 8, v3
	v_add_nc_u32_e32 v8, 4, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cndmask_b32_e32 v4, v3, v4, vcc_lo
	v_lshlrev_b32_e32 v4, 2, v4
	v_and_b32_e32 v4, 0x7c, v4
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v5, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	v_fmaak_f32 v5, s0, v5, 0xc5800000
	v_and_b32_e32 v6, 0x7fffffff, v5
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v6
	v_cndmask_b32_e32 v5, 0x7fffffff, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v7
	ds_bpermute_b32 v6, v4, v5
	v_cndmask_b32_e32 v7, v3, v7, vcc_lo
	ds_bpermute_b32 v4, v4, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v5, v6, v5
	v_lshlrev_b32_e32 v6, 2, v7
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v4, v2
	v_and_b32_e32 v7, 0x7fffffff, v5
	v_and_b32_e32 v6, 0x7c, v6
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v7
	v_cndmask_b32_e32 v5, 0x7fffffff, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v8
	ds_bpermute_b32 v7, v6, v5
	v_cndmask_b32_e32 v8, v3, v8, vcc_lo
	ds_bpermute_b32 v6, v6, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v5, v7, v5
	v_lshlrev_b32_e32 v7, 2, v8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v6, v2
	v_and_b32_e32 v8, 0x7fffffff, v5
	v_and_b32_e32 v7, 0x7c, v7
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_add_nc_u32_e32 v8, 2, v3
	v_cndmask_b32_e32 v5, 0x7fffffff, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v8
	ds_bpermute_b32 v4, v7, v5
	v_cndmask_b32_e32 v8, v3, v8, vcc_lo
	ds_bpermute_b32 v7, v7, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v4, v5
	v_lshlrev_b32_e32 v5, 2, v8
	v_add_nc_u32_e32 v8, 1, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v7, v2
	v_and_b32_e32 v6, 0x7fffffff, v4
	v_and_b32_e32 v5, 0x7c, v5
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v6
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v8
	ds_bpermute_b32 v6, v5, v4
	v_cndmask_b32_e32 v3, v3, v8, vcc_lo
	ds_bpermute_b32 v5, v5, v2
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v3, 0x7c, v3
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v6, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v5, v2
	v_and_b32_e32 v6, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v6
	v_cndmask_b32_e32 v4, 0x7fffffff, v4, vcc_lo
	ds_bpermute_b32 v6, v3, v4
	ds_bpermute_b32 v3, v3, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v6, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v3, v2
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v5
	v_cndmask_b32_e32 v3, 0x7fffffff, v4, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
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
		.amdhsa_next_free_vgpr 9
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
	.set k_warp_reduce.num_vgpr, 9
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
; codeLenInByte = 576
; TotalNumSgprs: 10
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e64 v3, null, s1, v3, vcc_lo
	global_load_dword v2, v[2:3], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_xor_b32_e32 v4, 16, v3
	v_xor_b32_e32 v5, 8, v3
	v_xor_b32_e32 v7, 4, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cndmask_b32_e32 v4, v3, v4, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_lshlrev_b32_e32 v4, 2, v4
	v_cndmask_b32_e32 v5, v3, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v7
	v_lshlrev_b32_e32 v5, 2, v5
	v_cndmask_b32_e32 v7, v3, v7, vcc_lo
	v_lshlrev_b32_e32 v7, 2, v7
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
	v_xor_b32_e32 v7, 2, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v7
	v_cndmask_b32_e32 v7, v3, v7, vcc_lo
	v_lshlrev_b32_e32 v7, 2, v7
	s_waitcnt lgkmcnt(1)
	v_max_u32_e32 v4, v5, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v6, v2
	ds_bpermute_b32 v5, v7, v4
	ds_bpermute_b32 v6, v7, v2
	v_xor_b32_e32 v7, 1, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v7
	v_cndmask_b32_e32 v3, v3, v7, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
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
; codeLenInByte = 356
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
	.globl	k_warp_scan                     ; -- Begin function k_warp_scan
	.p2align	8
	.type	k_warp_scan,@function
k_warp_scan:                            ; @k_warp_scan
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
	v_lshlrev_b32_e32 v1, 2, v1
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	s_mov_b32 s0, 0x3e000000
	global_load_dword v3, v[3:4], off
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_add_nc_u32_e32 v5, -1, v4
	v_add_nc_u32_e32 v9, -2, v4
	v_cmp_gt_i32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e32 v5, v5, v4, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v5
	v_and_b32_e32 v5, 0x7c, v5
	s_waitcnt vmcnt(0)
	v_cvt_f32_u32_sdwa v6, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
	ds_bpermute_b32 v8, v5, v3
	v_fmaak_f32 v6, s0, v6, 0xc5800000
	v_and_b32_e32 v7, 0x7fffffff, v6
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v7
	v_cndmask_b32_e32 v6, 0x7fffffff, v6, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v9
	ds_bpermute_b32 v7, v5, v6
	v_cndmask_b32_e32 v9, v9, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	v_lshlrev_b32_e32 v9, 2, v9
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v8, v8, 0, vcc_lo
	v_and_b32_e32 v9, 0x7c, v9
	v_add_nc_u32_e32 v3, v8, v3
	ds_bpermute_b32 v8, v9, v3
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v7, v7, v6
	v_and_b32_e32 v10, 0x7fffffff, v7
	v_cmp_gt_u32_e64 s0, 0x7f800001, v10
	v_cndmask_b32_e64 v7, 0x7fffffff, v7, s0
	v_cndmask_b32_e32 v6, v7, v6, vcc_lo
	ds_bpermute_b32 v7, v9, v6
	v_add_nc_u32_e32 v9, -4, v4
	v_cmp_gt_i32_e64 s0, 0, v9
	v_cndmask_b32_e64 v9, v9, v4, s0
	v_cmp_lt_u32_e64 s0, 1, v0
	v_lshlrev_b32_e32 v9, 2, v9
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v8, 0, v8, s0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v7, v6, v7
	v_and_b32_e32 v9, 0x7c, v9
	v_add_nc_u32_e32 v3, v8, v3
	v_and_b32_e32 v10, 0x7fffffff, v7
	ds_bpermute_b32 v8, v9, v3
	v_cmp_gt_u32_e64 s1, 0x7f800001, v10
	v_cndmask_b32_e64 v7, 0x7fffffff, v7, s1
	v_cndmask_b32_e64 v6, v6, v7, s0
	ds_bpermute_b32 v7, v9, v6
	v_add_nc_u32_e32 v9, -8, v4
	v_cmp_gt_i32_e64 s0, 0, v9
	v_cndmask_b32_e64 v9, v9, v4, s0
	v_cmp_lt_u32_e64 s0, 3, v0
	v_lshlrev_b32_e32 v9, 2, v9
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v8, 0, v8, s0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v7, v6, v7
	v_and_b32_e32 v9, 0x7c, v9
	v_add_nc_u32_e32 v3, v8, v3
	v_and_b32_e32 v10, 0x7fffffff, v7
	v_cmp_gt_u32_e64 s1, 0x7f800001, v10
	v_cndmask_b32_e64 v7, 0x7fffffff, v7, s1
	v_cndmask_b32_e64 v6, v6, v7, s0
	ds_bpermute_b32 v7, v9, v3
	ds_bpermute_b32 v8, v9, v6
	v_add_nc_u32_e32 v9, -16, v4
	v_cmp_gt_i32_e64 s0, 0, v9
	v_cndmask_b32_e64 v4, v9, v4, s0
	v_cmp_lt_u32_e64 s0, 7, v0
	v_lshlrev_b32_e32 v4, 2, v4
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v7, 0, v7, s0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v6, v8
	v_and_b32_e32 v4, 0x7c, v4
	v_add_nc_u32_e32 v3, v7, v3
	v_and_b32_e32 v7, 0x7fffffff, v8
	ds_bpermute_b32 v9, v4, v3
	v_cmp_gt_u32_e64 s1, 0x7f800001, v7
	v_cndmask_b32_e64 v7, 0x7fffffff, v8, s1
	v_cndmask_b32_e64 v6, v6, v7, s0
	v_cmp_lt_u32_e64 s0, 15, v0
	ds_bpermute_b32 v4, v4, v6
	s_waitcnt lgkmcnt(1)
	v_cndmask_b32_e64 v0, 0, v9, s0
	v_add_nc_u32_e32 v0, v0, v3
	ds_bpermute_b32 v3, v5, v0
	v_readlane_b32 s4, v0, 31
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v6, v4
	v_and_b32_e32 v5, 0x7fffffff, v4
	v_cmp_gt_u32_e64 s1, 0x7f800001, v5
	v_cndmask_b32_e64 v7, 0x7fffffff, v4, s1
	v_add_co_u32 v4, s1, v1, s2
	v_add_co_ci_u32_e64 v5, null, s3, v2, s1
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v2, v3, 0, vcc_lo
	v_cndmask_b32_e64 v1, v6, v7, s0
	v_mov_b32_e32 v3, s4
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
.Lfunc_end6:
	.size	k_warp_scan, .Lfunc_end6-k_warp_scan
                                        ; -- End function
	.set k_warp_scan.num_vgpr, 11
	.set k_warp_scan.num_agpr, 0
	.set k_warp_scan.numbered_sgpr, 8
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
	v_add3_u32 v3, s0, v2, v3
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
	s_waitcnt lgkmcnt(0)
	s_and_b32 s7, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s7, v[0:1]
	v_mov_b32_e32 v2, 0
	v_and_b32_e32 v0, 16, v0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_lshl_add_u32 v1, v1, 1, v1
	v_lshlrev_b64 v[5:6], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	global_load_dword v3, v[3:4], off
	v_mov_b32_e32 v4, 0xffff
	v_cndmask_b32_e32 v8, 0xffff0000, v4, vcc_lo
	v_add_co_u32 v5, vcc_lo, v5, s2
	v_add_co_ci_u32_e64 v6, null, s3, v6, vcc_lo
	v_mov_b32_e32 v4, v2
	s_waitcnt vmcnt(0)
	v_mul_lo_u32 v7, 0x9e3779b1, v3
	v_add_nc_u32_e32 v3, 1, v1
	v_add_nc_u32_e32 v1, 2, v1
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	v_cmp_lt_u32_sdwa s0, v7, s4 src0_sel:BYTE_3 src1_sel:DWORD
	v_and_b32_e32 v7, exec_lo, v8
	v_and_b32_e32 v8, s0, v8
	v_cmp_eq_u32_e32 vcc_lo, v8, v7
	v_cndmask_b32_e64 v7, 0, 1, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v8
	v_cndmask_b32_e64 v9, 2, 0, vcc_lo
	v_add_co_u32 v2, vcc_lo, v3, s2
	v_add_co_ci_u32_e64 v3, null, s3, v4, vcc_lo
	v_or_b32_e32 v4, v9, v7
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	v_mov_b32_e32 v7, s0
	global_store_dword v[5:6], v4, off
	global_store_dword v[2:3], v8, off
	global_store_dword v[0:1], v7, off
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
.Lfunc_end10:
	.size	k_vote_half, .Lfunc_end10-k_vote_half
                                        ; -- End function
	.set k_vote_half.num_vgpr, 10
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
; codeLenInByte = 292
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
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 1, v0
	v_mbcnt_lo_u32_b32 v0, -1, 0
	global_load_dword v4, v[3:4], off
                                        ; implicit-def: $vgpr3
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB11_2
; %bb.1:                                ; %_L__BB11_2
	v_add_nc_u32_e32 v3, 2, v0
	v_xor_b32_e32 v5, 4, v0
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cndmask_b32_e32 v3, v0, v3, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_lshlrev_b32_e32 v3, 2, v3
	v_cndmask_b32_e32 v0, v0, v5, vcc_lo
	v_and_b32_e32 v3, 0x7c, v3
	v_lshlrev_b32_e32 v5, 2, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v3, v4
	ds_bpermute_b32 v3, v5, v4
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], null, v3, 3, v[0:1]
                                        ; implicit-def: $vgpr0
                                        ; implicit-def: $vgpr4
.LBB11_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB11_4
; %bb.3:                                ; %_L__BB11_1
	v_add_nc_u32_e32 v3, -2, v0
	s_waitcnt vmcnt(0)
	v_readlane_b32 s1, v4, 6
	v_cmp_gt_i32_e32 vcc_lo, 0, v3
	s_mul_i32 s1, s1, 5
	v_cndmask_b32_e32 v0, v3, v0, vcc_lo
	v_lshlrev_b32_e32 v0, 2, v0
	v_and_b32_e32 v0, 0x7c, v0
	ds_bpermute_b32 v0, v0, v4
	s_waitcnt lgkmcnt(0)
	v_xad_u32 v3, 0x5a5a5a5a, v0, s1
.LBB11_4:                               ; %_L__BB11_3
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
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
.Lfunc_end11:
	.size	k_div_a, .Lfunc_end11-k_div_a
                                        ; -- End function
	.set k_div_a.num_vgpr, 6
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
; codeLenInByte = 280
; TotalNumSgprs: 10
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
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
	.globl	k_div_b                         ; -- Begin function k_div_b
	.p2align	8
	.type	k_div_b,@function
k_div_b:                                ; @k_div_b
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
.LBB12_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB12_6
; %bb.3:                                ; %_L__BB12_2
	v_mbcnt_lo_u32_b32 v4, -1, 0
	v_and_b32_e32 v6, 3, v0
	s_mov_b32 s1, exec_lo
	s_mov_b32 s4, exec_lo
	v_xor_b32_e32 v5, 1, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v5
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v5, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v5, v3
	v_cmpx_eq_u32_e32 0, v6
	s_cbranch_execz .LBB12_5
; %bb.4:                                ; %k_div_b_after1020
	v_xor_b32_e32 v3, 4, v4
	v_xor_b32_e32 v5, 8, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cndmask_b32_e32 v3, v4, v3, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_lshlrev_b32_e32 v3, 2, v3
	v_cndmask_b32_e32 v4, v4, v5, vcc_lo
	ds_bpermute_b32 v3, v3, v0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v3, v0
	v_lshlrev_b32_e32 v3, 2, v4
	ds_bpermute_b32 v3, v3, v0
	s_waitcnt lgkmcnt(0)
	v_mul_lo_u32 v3, v3, 7
	v_xor_b32_e32 v0, v3, v0
.LBB12_5:                               ; %_L__BB12_4
	s_or_b32 exec_lo, exec_lo, s4
	s_bcnt1_i32_b32 s1, s1
	v_lshl_add_u32 v4, s1, 16, v0
.LBB12_6:                               ; %Flow4
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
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
.Lfunc_end12:
	.size	k_div_b, .Lfunc_end12-k_div_b
                                        ; -- End function
	.set k_div_b.num_vgpr, 7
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
; codeLenInByte = 308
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
	s_cbranch_execz .LBB13_2
; %bb.1:                                ; %k_div_ub_after1078
	v_lshlrev_b64 v[1:2], 2, v[3:4]
	v_lshlrev_b32_e32 v0, 2, v0
	v_and_b32_e32 v0, 0x7c, v0
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	v_xor_b32_e32 v0, 64, v0
	global_load_dword v3, v[3:4], off
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v0, v3
.LBB13_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s4
	s_cbranch_execz .LBB13_4
; %bb.3:                                ; %entry._L__BB13_2_crit_edge
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v5, 0
.LBB13_4:                               ; %_L__BB13_2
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
; codeLenInByte = 184
; TotalNumSgprs: 10
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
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
                                        ; implicit-def: $sgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s4, v[0:1]
	v_mov_b32_e32 v1, 0
	s_mov_b32 s4, 0
	v_lshlrev_b64 v[1:2], 2, v[0:1]
	v_add_co_u32 v1, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc_lo
	s_mov_b32 s1, 0
	global_load_dword v3, v[1:2], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v1, 8, v3
	v_mul_hi_u32 v2, 0xcccccccd, v1
	v_lshrrev_b32_e32 v2, 2, v2
	v_mad_i32_i24 v2, v2, -5, v1
	s_inst_prefetch 0x1
	s_branch .LBB14_2
	.p2align	6
.LBB14_1:                               ; %Flow
                                        ;   in Loop: Header=BB14_2 Depth=1
	s_or_b32 exec_lo, exec_lo, s6
	s_and_b32 s0, exec_lo, s5
	s_or_b32 s1, s0, s1
	s_andn2_b32 exec_lo, exec_lo, s1
	s_cbranch_execz .LBB14_4
.LBB14_2:                               ; %_L__BB14_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v1, v3
	s_or_b32 s5, s5, exec_lo
	s_mov_b32 s6, exec_lo
	v_cmp_lt_u32_e32 vcc_lo, s4, v2
                                        ; implicit-def: $vgpr3
	v_cmpx_ne_u32_e64 s4, v2
	s_cbranch_execz .LBB14_1
; %bb.3:                                ; %_L__BB14_3
                                        ;   in Loop: Header=BB14_2 Depth=1
	s_ff1_i32_b32 s0, vcc_lo
	v_mul_lo_u32 v4, v1, 31
	s_min_u32 s0, s0, 32
	s_add_i32 s4, s4, 1
	s_lshl_b32 s0, s0, 2
	s_andn2_b32 s5, s5, exec_lo
	s_and_b32 s0, s0, 0x7c
	v_mov_b32_e32 v3, s0
	s_bcnt1_i32_b32 s0, vcc_lo
	ds_bpermute_b32 v3, v3, v1
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v3, s0, v4, v3
	s_branch .LBB14_1
.LBB14_4:                               ; %k_div_c_after1148
	s_inst_prefetch 0x2
	s_or_b32 exec_lo, exec_lo, s1
	v_lshlrev_b32_e32 v3, 1, v0
	v_mov_b32_e32 v4, 0
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add_co_u32 v3, vcc_lo, v3, s2
	v_add_co_ci_u32_e64 v4, null, s3, v4, vcc_lo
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
.Lfunc_end14:
	.size	k_div_c, .Lfunc_end14-k_div_c
                                        ; -- End function
	.set k_div_c.num_vgpr, 5
	.set k_div_c.num_agpr, 0
	.set k_div_c.numbered_sgpr, 8
	.set k_div_c.num_named_barrier, 0
	.set k_div_c.private_seg_size, 0
	.set k_div_c.uses_vcc, 1
	.set k_div_c.uses_flat_scratch, 0
	.set k_div_c.has_dyn_sized_stack, 0
	.set k_div_c.has_recursion, 0
	.set k_div_c.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 296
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
	s_cbranch_execz .LBB15_2
; %bb.1:                                ; %k_div_exit_after1177
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mov_b32_e32 v1, exec_lo
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[2:3], null, s6, s4, v[0:1]
	v_mov_b32_e32 v3, 0
	v_lshlrev_b64 v[4:5], 2, v[2:3]
	v_lshlrev_b32_e32 v2, 2, v2
	v_lshlrev_b64 v[2:3], 2, v[2:3]
	v_add_co_u32 v4, vcc_lo, v4, s0
	v_add_co_ci_u32_e64 v5, null, s1, v5, vcc_lo
	global_load_dword v0, v[4:5], off
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v4, 3, v0
	v_readlane_b32 s1, v0, 0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
	v_cmp_eq_u32_e64 s0, 0, v4
	s_cmp_eq_u32 vcc_lo, exec_lo
	v_mov_b32_e32 v0, vcc_lo
	s_cselect_b32 s4, -1, 0
	s_cmp_eq_u32 s0, 0
	v_cndmask_b32_e64 v6, 0, 1, s4
	v_add_co_u32 v4, s0, v2, s2
	v_add_co_ci_u32_e64 v5, null, s3, v3, s0
	s_cselect_b32 s0, 0, 2
	v_mov_b32_e32 v3, s1
	v_or_b32_e32 v2, s0, v6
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
; codeLenInByte = 212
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
	s_bitcmp1_b32 exec_lo, 0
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
	v_readlane_b32 s0, v6, 0
	v_readlane_b32 s1, v6, 1
	v_readlane_b32 s2, v6, 2
	v_readlane_b32 s3, v6, 3
	v_readlane_b32 s4, v6, 4
	v_cmp_eq_u32_e32 vcc_lo, s0, v6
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
	v_cmp_eq_u32_e64 s0, s1, v6
	s_and_b32 s15, vcc_lo, s15
	s_bitcmp1_b32 exec_lo, 1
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
	v_cndmask_b32_e64 v7, 0, 1, s15
	s_and_b32 s0, s16, s0
	s_bitcmp1_b32 exec_lo, 2
	v_cndmask_b32_e64 v8, 0, 2, s0
	s_cselect_b32 s15, -1, 0
	v_readlane_b32 s17, v6, 16
	s_and_b32 s1, s15, s1
	s_bitcmp1_b32 exec_lo, 3
	v_or_b32_e32 v7, v8, v7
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
	v_cndmask_b32_e64 v7, 0, exec_lo, vcc_lo
	v_cndmask_b32_e64 v8, 0, 1, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s18
	v_add_co_ci_u32_e64 v1, null, s19, v1, vcc_lo
	global_store_dword v[4:5], v6, off
	global_store_dword v[2:3], v7, off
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
	v_readlane_b32 s34, v8, 11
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
	v_readlane_b32 s51, v8, 17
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
	s_and_b32 s35, exec_lo, 0x100
	s_and_b32 s36, exec_lo, 0x200
	s_max_u32 s26, s23, s17
	s_min_i32 s28, s19, s17
	s_max_i32 s29, s25, s17
	s_min_i32 s27, s24, s27
	s_min_u32 s30, s20, s17
	s_cmp_eq_u32 s35, 0
	v_add_co_u32 v4, vcc_lo, v10, s2
	s_cselect_b32 s30, s20, s30
	s_cselect_b32 s20, s19, s28
	s_cselect_b32 s19, s24, s27
	s_cselect_b32 s23, s23, s26
	s_cselect_b32 s24, s25, s29
	s_min_i32 s25, s19, s31
	s_cmp_eq_u32 s36, 0
	v_readlane_b32 s28, v8, 10
	s_cselect_b32 s25, s19, s25
	s_max_i32 s19, s24, s18
	s_cmp_eq_u32 s36, 0
	v_add_co_ci_u32_e64 v5, null, s3, v11, vcc_lo
	s_cselect_b32 s24, s24, s19
	s_min_i32 s26, s20, s18
	s_cmp_eq_u32 s36, 0
	v_readlane_b32 s19, v9, 10
	s_cselect_b32 s26, s20, s26
	s_max_u32 s27, s23, s18
	s_cmp_eq_u32 s36, 0
	v_readlane_b32 s20, v9, 11
	s_cselect_b32 s23, s23, s27
	s_min_u32 s27, s30, s18
	s_cmp_eq_u32 s36, 0
	v_add_co_u32 v6, vcc_lo, v12, s2
	s_cselect_b32 s27, s30, s27
	s_and_b32 s45, exec_lo, 0x400
	s_and_b32 s46, exec_lo, 0x800
	s_max_u32 s29, s23, s19
	s_min_i32 s30, s26, s19
	s_max_i32 s31, s24, s19
	s_min_i32 s28, s25, s28
	s_min_u32 s33, s27, s19
	s_cmp_eq_u32 s45, 0
	v_or_b32_e32 v12, 0xf0f0000, v9
	s_cselect_b32 s29, s23, s29
	s_cselect_b32 s23, s25, s28
	s_cselect_b32 s27, s27, s33
	s_cselect_b32 s26, s26, s30
	s_cselect_b32 s24, s24, s31
	s_min_i32 s25, s23, s34
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s33, v8, 12
	s_cselect_b32 s28, s23, s25
	s_max_i32 s25, s24, s20
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s23, v9, 12
	s_cselect_b32 s30, s24, s25
	s_min_i32 s25, s26, s20
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s24, v9, 13
	s_cselect_b32 s26, s26, s25
	s_max_u32 s31, s29, s20
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s25, v9, 14
	s_cselect_b32 s29, s29, s31
	s_min_u32 s31, s27, s20
	s_cmp_eq_u32 s46, 0
	v_and_b32_e32 v10, 0xf0f0, v9
	s_cselect_b32 s27, s27, s31
	s_and_b32 s49, exec_lo, 0x1000
	s_and_b32 s50, exec_lo, 0x2000
	s_max_u32 s31, s29, s23
	s_min_i32 s34, s26, s23
	s_max_i32 s37, s30, s23
	s_min_i32 s33, s28, s33
	s_min_u32 s38, s27, s23
	s_cmp_eq_u32 s49, 0
	v_readlane_b32 s94, v12, 15
	s_cselect_b32 s28, s28, s33
	s_cselect_b32 s27, s27, s38
	s_cselect_b32 s29, s29, s31
	s_cselect_b32 s26, s26, s34
	s_cselect_b32 s33, s30, s37
	s_min_i32 s31, s28, s39
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s39, v8, 14
	s_cselect_b32 s28, s28, s31
	s_max_i32 s34, s33, s24
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s30, v9, 15
	s_cselect_b32 s37, s33, s34
	s_min_i32 s34, s26, s24
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s31, v9, 16
	s_cselect_b32 s26, s26, s34
	s_max_u32 s38, s29, s24
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s33, v9, 17
	s_cselect_b32 s29, s29, s38
	s_min_u32 s38, s27, s24
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s34, v9, 18
	s_cselect_b32 s27, s27, s38
	s_and_b32 s53, exec_lo, 0x4000
	s_and_b32 s54, exec_lo, 0x8000
	s_max_u32 s38, s29, s25
	s_min_i32 s40, s26, s25
	s_max_i32 s41, s37, s25
	s_min_i32 s39, s28, s39
	s_min_u32 s42, s27, s25
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s95, v12, 14
	s_cselect_b32 s28, s28, s39
	s_cselect_b32 s27, s27, s42
	s_cselect_b32 s29, s29, s38
	s_cselect_b32 s26, s26, s40
	s_cselect_b32 s37, s37, s41
	s_min_i32 s38, s28, s43
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s43, v8, 16
	s_cselect_b32 s28, s28, s38
	s_max_i32 s38, s37, s30
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s39, v9, 19
	s_cselect_b32 s37, s37, s38
	s_min_i32 s38, s26, s30
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s40, v9, 20
	s_cselect_b32 s26, s26, s38
	s_max_u32 s38, s29, s30
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s41, v9, 21
	s_cselect_b32 s29, s29, s38
	s_min_u32 s38, s27, s30
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s42, v9, 22
	s_cselect_b32 s27, s27, s38
	s_and_b32 s57, exec_lo, 0x10000
	s_and_b32 s58, exec_lo, 0x20000
	s_max_u32 s38, s29, s31
	s_min_i32 s44, s26, s31
	s_max_i32 s47, s37, s31
	s_min_i32 s43, s28, s43
	s_min_u32 s48, s27, s31
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s96, v12, 11
	s_cselect_b32 s48, s27, s48
	s_cselect_b32 s27, s28, s43
	s_cselect_b32 s38, s29, s38
	s_cselect_b32 s29, s26, s44
	s_cselect_b32 s28, s37, s47
	s_min_i32 s37, s27, s51
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s51, v8, 18
	s_cselect_b32 s37, s27, s37
	s_max_i32 s43, s28, s33
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s26, v9, 23
	s_cselect_b32 s43, s28, s43
	s_min_i32 s44, s29, s33
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s27, v9, 24
	s_cselect_b32 s44, s29, s44
	s_max_u32 s47, s38, s33
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s28, v9, 25
	s_cselect_b32 s38, s38, s47
	s_min_u32 s47, s48, s33
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s29, v9, 26
	s_cselect_b32 s47, s48, s47
	s_and_b32 s65, exec_lo, 0x40000
	s_and_b32 s67, exec_lo, 0x80000
	s_max_u32 s48, s38, s34
	s_min_i32 s52, s44, s34
	s_max_i32 s55, s43, s34
	s_min_i32 s51, s37, s51
	s_min_u32 s56, s47, s34
	s_cmp_eq_u32 s65, 0
	v_readlane_b32 s97, v12, 7
	s_cselect_b32 s48, s38, s48
	s_cselect_b32 s38, s37, s51
	s_cselect_b32 s47, s47, s56
	s_cselect_b32 s44, s44, s52
	s_cselect_b32 s43, s43, s55
	s_min_i32 s51, s38, s59
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s59, v8, 20
	s_cselect_b32 s51, s38, s51
	s_max_i32 s52, s43, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s37, v9, 27
	s_cselect_b32 s52, s43, s52
	s_min_i32 s55, s44, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s38, v9, 28
	s_cselect_b32 s55, s44, s55
	s_max_u32 s56, s48, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s43, v9, 29
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s39
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s44, v9, 30
	s_cselect_b32 s47, s47, s56
	s_and_b32 s70, exec_lo, 0x100000
	s_and_b32 s69, exec_lo, 0x200000
	s_max_u32 s56, s48, s40
	s_min_i32 s60, s55, s40
	s_max_i32 s61, s52, s40
	s_min_i32 s59, s51, s59
	s_min_u32 s62, s47, s40
	s_cmp_eq_u32 s70, 0
	v_readlane_b32 s98, v12, 5
	s_cselect_b32 s51, s51, s59
	s_cselect_b32 s47, s47, s62
	s_cselect_b32 s48, s48, s56
	s_cselect_b32 s55, s55, s60
	s_cselect_b32 s52, s52, s61
	s_min_i32 s56, s51, s63
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s61, v8, 22
	s_cselect_b32 s51, s51, s56
	s_max_i32 s56, s52, s41
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s59, v9, 31
	s_cselect_b32 s52, s52, s56
	s_min_i32 s56, s55, s41
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s60, v12, 31
	s_cselect_b32 s55, s55, s56
	s_max_u32 s56, s48, s41
	s_cmp_eq_u32 s69, 0
	v_add_co_ci_u32_e64 v7, null, s3, v13, vcc_lo
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s41
	s_cmp_eq_u32 s69, 0
	v_add_nc_u32_e32 v13, 6, v0
	s_cselect_b32 s47, s47, s56
	s_and_b32 s68, exec_lo, 0x400000
	s_and_b32 s66, exec_lo, 0x800000
	s_max_u32 s56, s48, s42
	s_min_i32 s62, s55, s42
	s_max_i32 s63, s52, s42
	s_min_i32 s61, s51, s61
	s_min_u32 s64, s47, s42
	s_cmp_eq_u32 s68, 0
	v_add_nc_u32_e32 v0, 8, v0
	s_cselect_b32 s51, s51, s61
	s_cselect_b32 s47, s47, s64
	s_cselect_b32 s48, s48, s56
	s_cselect_b32 s55, s55, s62
	s_cselect_b32 s52, s52, s63
	s_min_i32 s56, s51, s71
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s71, v8, 24
	s_cselect_b32 s51, s51, s56
	s_max_i32 s56, s52, s26
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s61, v10, 31
	s_cselect_b32 s52, s52, s56
	s_min_i32 s56, s55, s26
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s62, v12, 30
	s_cselect_b32 s55, s55, s56
	s_max_u32 s56, s48, s26
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s63, v12, 29
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s26
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s64, v12, 28
	s_cselect_b32 s47, s47, s56
	s_and_b32 s72, exec_lo, 0x1000000
	s_and_b32 s73, exec_lo, 0x2000000
	s_max_u32 s56, s48, s27
	s_min_i32 s74, s55, s27
	s_max_i32 s75, s52, s27
	s_min_i32 s71, s51, s71
	s_min_u32 s76, s47, s27
	s_cmp_eq_u32 s72, 0
	v_lshlrev_b64 v[14:15], 2, v[13:14]
	s_cselect_b32 s51, s51, s71
	s_cselect_b32 s47, s47, s76
	s_cselect_b32 s48, s48, s56
	s_cselect_b32 s55, s55, s74
	s_cselect_b32 s52, s52, s75
	s_min_i32 s56, s51, s77
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s77, v8, 26
	s_cselect_b32 s51, s51, s56
	s_max_i32 s56, s52, s28
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s71, v12, 27
	s_cselect_b32 s52, s52, s56
	s_min_i32 s56, s55, s28
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s74, v12, 26
	s_cselect_b32 s55, s55, s56
	s_max_u32 s56, s48, s28
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s75, v12, 25
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s28
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s76, v12, 24
	s_cselect_b32 s47, s47, s56
	s_and_b32 s78, exec_lo, 0x4000000
	s_and_b32 s79, exec_lo, 0x8000000
	s_max_u32 s56, s48, s29
	s_min_i32 s80, s55, s29
	s_max_i32 s81, s52, s29
	s_min_i32 s77, s51, s77
	s_min_u32 s82, s47, s29
	s_cmp_eq_u32 s78, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_cselect_b32 s51, s51, s77
	s_cselect_b32 s47, s47, s82
	s_cselect_b32 s48, s48, s56
	s_cselect_b32 s55, s55, s80
	s_cselect_b32 s52, s52, s81
	s_min_i32 s56, s51, s83
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s83, v8, 28
	s_cselect_b32 s51, s51, s56
	s_max_i32 s56, s52, s37
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s77, v12, 23
	s_cselect_b32 s52, s52, s56
	s_min_i32 s56, s55, s37
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s80, v12, 22
	s_cselect_b32 s55, s55, s56
	s_max_u32 s56, s48, s37
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s81, v12, 21
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s37
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s82, v12, 20
	s_cselect_b32 s47, s47, s56
	s_and_b32 s84, exec_lo, 0x10000000
	s_and_b32 s85, exec_lo, 0x20000000
	s_max_u32 s56, s48, s38
	s_min_i32 s86, s55, s38
	s_max_i32 s87, s52, s38
	s_min_i32 s83, s51, s83
	s_min_u32 s88, s47, s38
	s_cmp_eq_u32 s84, 0
	v_add_co_u32 v14, vcc_lo, v14, s2
	s_cselect_b32 s51, s51, s83
	s_cselect_b32 s47, s47, s88
	s_cselect_b32 s48, s48, s56
	s_cselect_b32 s55, s55, s86
	s_cselect_b32 s52, s52, s87
	s_min_i32 s56, s51, s89
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s89, v8, 30
	s_cselect_b32 s51, s51, s56
	s_max_i32 s56, s52, s43
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s83, v12, 19
	s_cselect_b32 s52, s52, s56
	s_min_i32 s56, s55, s43
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s86, v12, 18
	s_cselect_b32 s55, s55, s56
	s_max_u32 s56, s48, s43
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s87, v12, 17
	s_cselect_b32 s48, s48, s56
	s_min_u32 s56, s47, s43
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s88, v12, 16
	s_cselect_b32 s47, s47, s56
	s_and_b32 s56, exec_lo, 2.0
	s_max_u32 s90, s48, s44
	s_min_i32 s91, s55, s44
	s_max_i32 s92, s52, s44
	s_min_i32 s89, s51, s89
	s_min_u32 s93, s47, s44
	s_cmp_eq_u32 s56, 0
	v_add_co_ci_u32_e64 v15, null, s3, v15, vcc_lo
	s_cselect_b32 s93, s47, s93
	v_readlane_b32 s47, v8, 31
	s_cselect_b32 s90, s48, s90
	s_cselect_b32 s48, s51, s89
	s_cselect_b32 s91, s55, s91
	s_cselect_b32 s52, s52, s92
	s_min_i32 s47, s48, s47
	s_cmp_gt_i32 exec_lo, -1
	v_readlane_b32 s89, v12, 13
	s_cselect_b32 s47, s48, s47
	s_max_i32 s48, s52, s59
	s_cmp_gt_i32 exec_lo, -1
	v_readlane_b32 s92, v12, 12
	s_cselect_b32 s55, -1, s60
	s_cselect_b32 s51, 0, s61
	s_cselect_b32 s48, s52, s48
	s_min_i32 s52, s91, s59
	s_cmp_gt_i32 exec_lo, -1
	v_add_co_u32 v0, vcc_lo, v0, s2
	s_cselect_b32 s52, s91, s52
	s_max_u32 s60, s90, s59
	s_cmp_gt_i32 exec_lo, -1
	v_mov_b32_e32 v9, s52
	s_cselect_b32 s52, s90, s60
	s_min_u32 s60, s93, s59
	s_cmp_gt_i32 exec_lo, -1
	v_mov_b32_e32 v8, s52
	s_cselect_b32 s60, s93, s60
	s_cselect_b32 s52, 0, s59
	s_cmp_eq_u32 s56, 0
	v_mov_b32_e32 v11, s60
	s_cselect_b32 s56, -1, s62
	s_cmp_eq_u32 s85, 0
	v_readlane_b32 s91, v12, 10
	s_cselect_b32 s59, -1, s63
	s_cmp_eq_u32 s84, 0
	v_readlane_b32 s90, v12, 9
	s_cselect_b32 s60, -1, s64
	s_cmp_eq_u32 s79, 0
	v_readlane_b32 s93, v12, 8
	s_cselect_b32 s61, -1, s71
	s_cmp_eq_u32 s78, 0
	v_readlane_b32 s85, v12, 6
	s_cselect_b32 s62, -1, s74
	s_cmp_eq_u32 s73, 0
	v_readlane_b32 s84, v12, 4
	s_cselect_b32 s63, -1, s75
	s_cmp_eq_u32 s72, 0
	v_readlane_b32 s79, v12, 3
	s_cselect_b32 s64, -1, s76
	s_cmp_eq_u32 s66, 0
	v_readlane_b32 s71, v12, 2
	s_cselect_b32 s66, -1, s77
	s_cmp_eq_u32 s68, 0
	v_readlane_b32 s73, v12, 1
	s_cselect_b32 s68, -1, s80
	s_cmp_eq_u32 s69, 0
	v_readlane_b32 s72, v12, 0
	s_cselect_b32 s69, -1, s81
	s_cmp_eq_u32 s70, 0
	v_readlane_b32 s74, v10, 0
	s_cselect_b32 s70, -1, s82
	s_cmp_eq_u32 s67, 0
	v_readlane_b32 s75, v10, 1
	s_cselect_b32 s67, -1, s83
	s_cmp_eq_u32 s65, 0
	v_readlane_b32 s76, v10, 2
	s_cselect_b32 s65, -1, s86
	s_cmp_eq_u32 s58, 0
	v_readlane_b32 s77, v10, 3
	s_cselect_b32 s58, -1, s87
	s_cmp_eq_u32 s57, 0
	v_readlane_b32 s78, v10, 4
	s_cselect_b32 s57, -1, s88
	s_cmp_eq_u32 s54, 0
	v_readlane_b32 s80, v10, 5
	s_cselect_b32 s54, -1, s94
	s_cmp_eq_u32 s53, 0
	v_readlane_b32 s81, v10, 6
	s_cselect_b32 s53, -1, s95
	s_cmp_eq_u32 s50, 0
	v_readlane_b32 s82, v10, 7
	s_cselect_b32 s50, -1, s89
	s_cmp_eq_u32 s49, 0
	v_readlane_b32 s83, v10, 8
	s_cselect_b32 s49, -1, s92
	s_cmp_eq_u32 s46, 0
	v_readlane_b32 s86, v10, 9
	s_cselect_b32 s46, -1, s96
	s_cmp_eq_u32 s45, 0
	v_readlane_b32 s87, v10, 10
	s_cselect_b32 s45, -1, s91
	s_cmp_eq_u32 s36, 0
	v_readlane_b32 s88, v10, 11
	s_cselect_b32 s90, -1, s90
	s_cmp_eq_u32 s35, 0
	v_readlane_b32 s89, v10, 12
	s_cselect_b32 s91, -1, s93
	s_cmp_eq_u32 s22, 0
	v_readlane_b32 s92, v10, 13
	s_cselect_b32 s93, -1, s97
	s_cmp_eq_u32 s21, 0
	v_readlane_b32 s36, v10, 14
	s_cselect_b32 s85, -1, s85
	s_cmp_eq_u32 s16, 0
	v_readlane_b32 s35, v10, 15
	s_cselect_b32 s94, -1, s98
	s_cmp_eq_u32 s15, 0
	v_readlane_b32 s22, v10, 16
	s_cselect_b32 s84, -1, s84
	s_cmp_eq_u32 s12, 0
	v_readlane_b32 s21, v10, 17
	s_cselect_b32 s79, -1, s79
	s_cmp_eq_u32 s8, 0
	v_readlane_b32 s16, v10, 18
	s_cselect_b32 s71, -1, s71
	s_cmp_eq_u32 s4, 0
	v_readlane_b32 s15, v10, 19
	s_cselect_b32 s73, -1, s73
	s_cmp_eq_u32 s1, 0
	v_readlane_b32 s12, v10, 20
	s_cselect_b32 s72, -1, s72
	s_and_b32 s11, s11, s74
	s_bfe_i32 s74, exec_lo, 0x10001
	s_and_b32 s72, s73, s72
	s_bfe_i32 s73, exec_lo, 0x10002
	s_and_b32 s0, s74, s0
	s_and_b32 s74, s74, s75
	s_bfe_i32 s75, exec_lo, 0x10003
	s_and_b32 s10, s73, s10
	s_or_b32 s11, s74, s11
	s_add_i32 s74, s5, s0
	s_and_b32 s73, s73, s76
	s_bfe_i32 s76, exec_lo, 0x10004
	s_and_b32 s9, s75, s9
	s_xor_b32 s0, s5, s0
	s_add_i32 s74, s74, s10
	s_and_b32 s75, s75, s77
	s_bfe_i32 s77, exec_lo, 0x10005
	s_and_b32 s6, s76, s6
	s_and_b32 s71, s72, s71
	s_or_b32 s11, s11, s73
	s_xor_b32 s0, s0, s10
	s_add_i32 s74, s74, s9
	s_and_b32 s76, s76, s78
	s_bfe_i32 s78, exec_lo, 0x10006
	s_and_b32 s7, s77, s7
	s_and_b32 s71, s71, s79
	s_or_b32 s11, s11, s75
	s_xor_b32 s0, s0, s9
	s_add_i32 s74, s74, s6
	s_and_b32 s77, s77, s80
	s_bfe_i32 s80, exec_lo, 0x10007
	s_and_b32 s13, s78, s13
	s_and_b32 s71, s71, s84
	s_or_b32 s11, s11, s76
	s_xor_b32 s0, s0, s6
	s_add_i32 s74, s74, s7
	s_and_b32 s78, s78, s81
	s_bfe_i32 s81, exec_lo, 0x10008
	s_and_b32 s14, s80, s14
	s_and_b32 s71, s71, s94
	s_or_b32 s11, s11, s77
	s_xor_b32 s0, s0, s7
	s_add_i32 s7, s74, s13
	s_and_b32 s80, s80, s82
	s_bfe_i32 s82, exec_lo, 0x10009
	s_and_b32 s17, s81, s17
	s_and_b32 s71, s71, s85
	s_or_b32 s11, s11, s78
	s_add_i32 s7, s7, s14
	s_xor_b32 s0, s0, s13
	s_and_b32 s81, s81, s83
	s_bfe_i32 s83, exec_lo, 0x1000a
	s_and_b32 s18, s82, s18
	s_and_b32 s71, s71, s93
	s_or_b32 s11, s11, s80
	s_add_i32 s7, s7, s17
	s_xor_b32 s0, s0, s14
	s_and_b32 s82, s82, s86
	s_bfe_i32 s86, exec_lo, 0x1000b
	s_and_b32 s19, s83, s19
	s_and_b32 s13, s71, s91
	s_or_b32 s11, s11, s81
	s_add_i32 s7, s7, s18
	s_xor_b32 s0, s0, s17
	s_and_b32 s83, s83, s87
	s_bfe_i32 s87, exec_lo, 0x1000c
	s_and_b32 s20, s86, s20
	s_and_b32 s13, s13, s90
	s_or_b32 s11, s11, s82
	s_add_i32 s7, s7, s19
	s_xor_b32 s0, s0, s18
	s_and_b32 s86, s86, s88
	s_bfe_i32 s88, exec_lo, 0x1000d
	s_and_b32 s23, s87, s23
	s_and_b32 s13, s13, s45
	s_or_b32 s11, s11, s83
	s_add_i32 s7, s7, s20
	s_xor_b32 s0, s0, s19
	s_and_b32 s87, s87, s89
	s_bfe_i32 s89, exec_lo, 0x1000e
	s_and_b32 s24, s88, s24
	s_and_b32 s13, s13, s46
	s_or_b32 s11, s11, s86
	s_add_i32 s7, s7, s23
	s_xor_b32 s0, s0, s20
	s_and_b32 s88, s88, s92
	s_bfe_i32 s92, exec_lo, 0x1000f
	s_and_b32 s25, s89, s25
	s_and_b32 s13, s13, s49
	s_or_b32 s11, s11, s87
	s_add_i32 s7, s7, s24
	s_xor_b32 s0, s0, s23
	s_and_b32 s36, s89, s36
	s_bfe_i32 s89, exec_lo, 0x10010
	s_and_b32 s30, s92, s30
	s_and_b32 s13, s13, s50
	s_or_b32 s11, s11, s88
	s_add_i32 s7, s7, s25
	s_xor_b32 s0, s0, s24
	s_and_b32 s35, s92, s35
	s_bfe_i32 s92, exec_lo, 0x10011
	s_and_b32 s31, s89, s31
	s_and_b32 s13, s13, s53
	s_or_b32 s11, s11, s36
	s_add_i32 s7, s7, s30
	s_xor_b32 s0, s0, s25
	s_and_b32 s22, s89, s22
	s_bfe_i32 s89, exec_lo, 0x10012
	s_and_b32 s33, s92, s33
	s_and_b32 s13, s13, s54
	s_or_b32 s11, s11, s35
	s_add_i32 s7, s7, s31
	s_xor_b32 s0, s0, s30
	s_and_b32 s21, s92, s21
	s_bfe_i32 s92, exec_lo, 0x10013
	s_and_b32 s34, s89, s34
	s_and_b32 s13, s13, s57
	s_or_b32 s11, s11, s22
	s_add_i32 s7, s7, s33
	s_xor_b32 s0, s0, s31
	s_and_b32 s16, s89, s16
	s_bfe_i32 s89, exec_lo, 0x10014
	s_and_b32 s39, s92, s39
	s_and_b32 s13, s13, s58
	s_or_b32 s11, s11, s21
	s_add_i32 s7, s7, s34
	v_readlane_b32 s8, v10, 21
	s_xor_b32 s0, s0, s33
	s_and_b32 s15, s92, s15
	s_bfe_i32 s92, exec_lo, 0x10015
	s_and_b32 s40, s89, s40
	s_and_b32 s13, s13, s65
	s_or_b32 s11, s11, s16
	s_add_i32 s7, s7, s39
	v_readlane_b32 s4, v10, 22
	s_xor_b32 s0, s0, s34
	s_and_b32 s12, s89, s12
	s_bfe_i32 s89, exec_lo, 0x10016
	s_and_b32 s41, s92, s41
	s_and_b32 s13, s13, s67
	s_or_b32 s11, s11, s15
	s_add_i32 s7, s7, s40
	v_readlane_b32 s1, v10, 23
	s_xor_b32 s0, s0, s39
	s_and_b32 s8, s92, s8
	s_and_b32 s42, s89, s42
	s_bfe_i32 s84, exec_lo, 0x10017
	s_and_b32 s13, s13, s70
	s_or_b32 s11, s11, s12
	s_add_i32 s7, s7, s41
	v_readlane_b32 s92, v10, 24
	s_xor_b32 s0, s0, s40
	s_and_b32 s4, s89, s4
	s_bfe_i32 s75, exec_lo, 0x10018
	s_and_b32 s26, s84, s26
	s_and_b32 s13, s13, s69
	s_or_b32 s8, s11, s8
	s_add_i32 s7, s7, s42
	v_readlane_b32 s89, v10, 25
	s_xor_b32 s0, s0, s41
	s_bfe_i32 s9, exec_lo, 0x10019
	s_and_b32 s27, s75, s27
	s_and_b32 s12, s13, s68
	s_or_b32 s4, s8, s4
	s_add_i32 s7, s7, s26
	s_and_b32 s1, s84, s1
	v_readlane_b32 s72, v10, 26
	s_xor_b32 s0, s0, s42
	s_bfe_i32 s94, exec_lo, 0x1001a
	s_and_b32 s28, s9, s28
	s_and_b32 s11, s12, s66
	s_add_i32 s7, s7, s27
	s_or_b32 s1, s4, s1
	s_and_b32 s4, s75, s92
	v_readlane_b32 s5, v10, 27
	s_xor_b32 s0, s0, s26
	s_bfe_i32 s76, exec_lo, 0x1001b
	s_and_b32 s29, s94, s29
	s_and_b32 s8, s11, s64
	s_add_i32 s7, s7, s28
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s9, s89
	v_readlane_b32 s79, v10, 28
	s_xor_b32 s0, s0, s27
	s_bfe_i32 s6, exec_lo, 0x1001c
	s_and_b32 s37, s76, s37
	s_and_b32 s8, s8, s63
	s_add_i32 s7, s7, s29
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s94, s72
	v_readlane_b32 s73, v10, 29
	s_xor_b32 s0, s0, s28
	s_bfe_i32 s85, exec_lo, 0x1001d
	s_and_b32 s38, s6, s38
	s_and_b32 s8, s8, s62
	s_add_i32 s7, s7, s37
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s76, s5
	v_readlane_b32 s10, v10, 30
	s_xor_b32 s0, s0, s29
	s_bfe_i32 s77, exec_lo, 0x1001e
	s_and_b32 s43, s85, s43
	s_and_b32 s8, s8, s61
	s_add_i32 s7, s7, s38
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s6, s79
	s_xor_b32 s0, s0, s37
	s_and_b32 s44, s77, s44
	s_and_b32 s8, s8, s60
	s_add_i32 s7, s7, s43
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s85, s73
	s_xor_b32 s0, s0, s38
	s_and_b32 s8, s8, s59
	s_add_i32 s7, s7, s44
	s_or_b32 s1, s1, s4
	s_and_b32 s4, s77, s10
	s_xor_b32 s0, s0, s43
	s_and_b32 s8, s8, s56
	s_add_i32 s7, s7, s52
	s_or_b32 s1, s1, s4
	s_xor_b32 s0, s0, s44
	s_and_b32 s8, s8, s55
	v_mov_b32_e32 v10, s7
	s_or_b32 s1, s1, s51
	s_xor_b32 s0, s0, s52
	v_mov_b32_e32 v12, s8
	v_mov_b32_e32 v13, s1
	v_mov_b32_e32 v16, s0
	v_mov_b32_e32 v17, s7
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	v_mov_b32_e32 v18, s48
	v_mov_b32_e32 v19, s47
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
; codeLenInByte = 4488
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
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v10, -1, 0
	v_add_nc_u32_e32 v6, 16, v10
	v_add_nc_u32_e32 v15, 4, v10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[4:5], null, s6, s4, v[0:1]
	v_mov_b32_e32 v5, 0
	v_lshlrev_b64 v[0:1], 3, v[4:5]
	v_lshlrev_b64 v[2:3], 2, v[4:5]
	v_mul_lo_u32 v4, v4, 6
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_sub_co_u32 v2, vcc_lo, v0, v2
	v_sub_co_ci_u32_e64 v3, null, v1, v3, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	global_load_dword v2, v[2:3], off
	global_load_dwordx2 v[0:1], v[0:1], off
	v_cndmask_b32_e32 v6, v10, v6, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v6
	v_and_b32_e32 v11, 0x7c, v6
	s_waitcnt vmcnt(1)
	v_bfe_u32 v2, v2, 5, 16
	s_waitcnt vmcnt(0)
	v_mad_u64_u32 v[8:9], null, 0x7f4a7c15, v0, 0
	v_mul_lo_u32 v13, 0x7f4a7c15, v1
	v_mul_lo_u32 v14, 0x9e3779b9, v0
	v_cvt_f64_u32_e32 v[2:3], v2
	v_fma_f64 v[2:3], v[2:3], 0.5, 0xc08f4000
	ds_bpermute_b32 v7, v11, v3
	ds_bpermute_b32 v6, v11, v2
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[2:3], v[2:3], v[6:7]
	v_add_nc_u32_e32 v6, 8, v10
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_cndmask_b32_e32 v6, v10, v6, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v15
	v_lshlrev_b32_e32 v6, 2, v6
	v_and_b32_e32 v12, 0x7c, v6
	ds_bpermute_b32 v7, v12, v3
	ds_bpermute_b32 v6, v12, v2
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[0:1], v[2:3], v[6:7]
	ds_bpermute_b32 v2, v11, v8
	v_add3_u32 v6, v9, v14, v13
	v_cndmask_b32_e32 v3, v10, v15, vcc_lo
	ds_bpermute_b32 v7, v11, v6
	v_lshlrev_b32_e32 v3, 2, v3
	v_and_b32_e32 v9, 0x7c, v3
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v8, vcc_lo, v8, v2
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc_lo
	ds_bpermute_b32 v3, v9, v1
	ds_bpermute_b32 v2, v9, v0
	ds_bpermute_b32 v11, v12, v8
	v_add_co_u32 v8, vcc_lo, v8, 0
	s_waitcnt lgkmcnt(3)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc_lo
	ds_bpermute_b32 v7, v12, v6
	v_add_nc_u32_e32 v12, 2, v10
	v_cmp_gt_i32_e64 s0, 32, v12
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[0:1], v[0:1], v[2:3]
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v2, vcc_lo, v8, v11
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc_lo
	v_cndmask_b32_e64 v3, v10, v12, s0
	ds_bpermute_b32 v8, v9, v2
	v_add_co_u32 v11, vcc_lo, v2, 0
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc_lo
	v_lshlrev_b32_e32 v2, 2, v3
	ds_bpermute_b32 v7, v9, v6
	v_and_b32_e32 v9, 0x7c, v2
	ds_bpermute_b32 v3, v9, v1
	ds_bpermute_b32 v2, v9, v0
	s_waitcnt lgkmcnt(3)
	v_add_co_u32 v8, vcc_lo, v11, v8
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc_lo
	v_add_nc_u32_e32 v11, 1, v10
	ds_bpermute_b32 v12, v9, v8
	v_add_co_u32 v8, vcc_lo, v8, 0
	s_waitcnt lgkmcnt(3)
	v_add_co_ci_u32_e64 v6, null, v6, v7, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v11
	ds_bpermute_b32 v9, v9, v6
	v_cndmask_b32_e32 v7, v10, v11, vcc_lo
	s_waitcnt lgkmcnt(2)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_lshlrev_b32_e32 v0, 2, v7
	v_and_b32_e32 v0, 0x7c, v0
	s_waitcnt lgkmcnt(1)
	v_add_co_u32 v1, vcc_lo, v8, v12
	v_add_co_ci_u32_e64 v6, null, 0, v6, vcc_lo
	ds_bpermute_b32 v8, v0, v1
	v_add_co_u32 v1, vcc_lo, v1, 0
	s_waitcnt lgkmcnt(1)
	v_add_co_ci_u32_e64 v9, null, v6, v9, vcc_lo
	ds_bpermute_b32 v11, v0, v9
	ds_bpermute_b32 v7, v0, v3
	ds_bpermute_b32 v6, v0, v2
	v_xor_b32_e32 v0, 3, v10
	v_cmp_gt_i32_e32 vcc_lo, 32, v0
	v_cndmask_b32_e32 v0, v10, v0, vcc_lo
	s_waitcnt lgkmcnt(3)
	v_add_co_u32 v8, vcc_lo, v1, v8
	v_add_co_ci_u32_e64 v1, null, 0, v9, vcc_lo
	v_lshlrev_b32_e32 v9, 2, v0
	v_add_co_u32 v0, vcc_lo, v8, 0
	s_waitcnt lgkmcnt(2)
	v_add_co_ci_u32_e64 v1, null, v1, v11, vcc_lo
	s_waitcnt lgkmcnt(0)
	v_add_f64 v[2:3], v[2:3], v[6:7]
	ds_bpermute_b32 v6, v9, v8
	v_add_co_u32 v4, vcc_lo, v4, s2
	ds_bpermute_b32 v7, v9, v1
	v_add_co_ci_u32_e64 v5, null, s3, v5, vcc_lo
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
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 16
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
	.set k_shfl64.num_vgpr, 16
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
; codeLenInByte = 828
; TotalNumSgprs: 10
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[24:27], s[4:5], 0x0
                                        ; implicit-def: $sgpr1
                                        ; implicit-def: $sgpr39
                                        ; implicit-def: $sgpr2
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[2:3], 2, v[1:2]
	v_add_co_u32 v2, vcc_lo, v2, s24
	v_add_co_ci_u32_e64 v3, null, s25, v3, vcc_lo
	global_load_dword v2, v[2:3], off
	v_and_b32_e32 v3, 1, v0
	v_and_b32_e32 v0, 31, v0
	v_cmp_eq_u32_e32 vcc_lo, 1, v3
	v_cmp_eq_u32_e64 s0, 10, v0
	s_or_b32 s0, s0, vcc_lo
	v_cndmask_b32_e64 v0, 0, 1, s0
	s_xor_b32 s3, s0, -1
                                        ; implicit-def: $sgpr0
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
                                        ; implicit-def: $vgpr0
	s_and_saveexec_b32 s4, s3
	s_xor_b32 s29, exec_lo, s4
	s_cbranch_execz .LBB21_2
; %bb.1:                                ; %_L__BB21_1
	s_andn2_b32 s30, exec_lo, vcc_lo
	s_waitcnt vmcnt(0)
	v_readlane_b32 s25, v2, 30
	s_and_b32 s62, 1, s30
	s_and_b32 s64, 2, s30
	s_and_b32 s65, 4, s30
	s_and_b32 s66, 8, s30
	s_and_b32 s67, 16, s30
	s_and_b32 s68, 32, s30
	s_and_b32 s69, 64, s30
	s_and_b32 s70, 0x80, s30
	s_and_b32 s71, 0x100, s30
	s_and_b32 s72, 0x200, s30
	s_and_b32 s73, 0x400, s30
	s_and_b32 s74, 0x800, s30
	s_and_b32 s75, 0x1000, s30
	s_and_b32 s76, 0x2000, s30
	s_and_b32 s77, 0x4000, s30
	s_and_b32 s78, 0x8000, s30
	s_and_b32 s23, 0x10000, s30
	s_and_b32 s20, 0x20000, s30
	s_and_b32 s17, 0x40000, s30
	s_and_b32 s13, 0x80000, s30
	s_and_b32 s11, 0x100000, s30
	s_and_b32 s10, 0x200000, s30
	s_and_b32 s8, 0x400000, s30
	s_and_b32 s6, 0x800000, s30
	s_and_b32 s5, 0x1000000, s30
	s_and_b32 s3, 0x2000000, s30
	s_and_b32 s1, 0x4000000, s30
	s_and_b32 s0, 0x8000000, s30
	s_and_b32 s18, 0x10000000, s30
	s_and_b32 s21, 0x20000000, s30
	s_and_b32 s24, 2.0, s30
	s_cselect_b32 s2, -1, 0
	v_readlane_b32 s22, v2, 29
	s_and_b32 s2, s2, exec_lo
	s_cselect_b32 s2, s25, 0
	s_cmp_lg_u32 s21, 0
                                        ; implicit-def: $vgpr15 : SGPR spill to VGPR lane
	v_readlane_b32 s19, v2, 28
	v_writelane_b32 v15, s2, 0
	s_cselect_b32 s2, -1, 0
	v_readlane_b32 s82, v2, 19
	s_and_b32 s2, s2, exec_lo
	s_cselect_b32 s2, s22, 0
	s_cmp_lg_u32 s18, 0
	v_writelane_b32 v15, s2, 1
	s_cselect_b32 s2, -1, 0
	v_readlane_b32 s81, v2, 18
	s_and_b32 s2, s2, exec_lo
	s_cselect_b32 s2, s19, 0
	s_cmp_lg_u32 s0, 0
	v_writelane_b32 v15, s2, 2
	v_readlane_b32 s2, v2, 27
	s_cselect_b32 s4, -1, 0
	v_readlane_b32 s80, v2, 17
	s_and_b32 s4, s4, exec_lo
	v_readlane_b32 s79, v2, 16
	s_cselect_b32 s4, s2, 0
	s_cmp_lg_u32 s1, 0
	v_writelane_b32 v15, s4, 3
	v_readlane_b32 s4, v2, 26
	s_cselect_b32 s7, -1, 0
	v_readlane_b32 s83, v2, 15
	s_and_b32 s7, s7, exec_lo
	v_readlane_b32 s84, v2, 14
	s_cselect_b32 s7, s4, 0
	s_cmp_lg_u32 s3, 0
	v_writelane_b32 v15, s7, 4
	v_readlane_b32 s7, v2, 25
	s_cselect_b32 s9, -1, 0
	v_readlane_b32 s85, v2, 13
	s_and_b32 s9, s9, exec_lo
	v_readlane_b32 s86, v2, 12
	s_cselect_b32 s9, s7, 0
	s_cmp_lg_u32 s5, 0
	v_writelane_b32 v15, s9, 5
	v_readlane_b32 s9, v2, 24
	s_cselect_b32 s12, -1, 0
	v_readlane_b32 s87, v2, 11
	s_and_b32 s12, s12, exec_lo
	v_readlane_b32 s88, v2, 10
	s_cselect_b32 s12, s9, 0
	s_cmp_lg_u32 s6, 0
	v_writelane_b32 v15, s12, 6
	v_readlane_b32 s12, v2, 23
	s_cselect_b32 s14, -1, 0
	v_readlane_b32 s89, v2, 9
	s_and_b32 s14, s14, exec_lo
	v_readlane_b32 s90, v2, 8
	s_cselect_b32 s14, s12, 0
	s_cmp_lg_u32 s8, 0
	v_writelane_b32 v15, s14, 7
	v_readlane_b32 s14, v2, 22
	s_cselect_b32 s15, -1, 0
	v_readlane_b32 s91, v2, 7
	s_and_b32 s15, s15, exec_lo
	v_readlane_b32 s15, v2, 21
	s_cselect_b32 s40, s14, 0
	s_cmp_lg_u32 s10, 0
	v_readlane_b32 s92, v2, 6
	s_cselect_b32 s16, -1, 0
	v_readlane_b32 s93, v2, 5
	s_and_b32 s16, s16, exec_lo
	s_cselect_b32 s41, s15, 0
	s_cmp_lg_u32 s11, 0
	v_readlane_b32 s16, v2, 20
	s_cselect_b32 s42, -1, 0
	v_readlane_b32 s94, v2, 4
	s_and_b32 s42, s42, exec_lo
	v_readlane_b32 s95, v2, 3
	s_cselect_b32 s42, s16, 0
	s_cmp_lg_u32 s13, 0
	v_readlane_b32 s96, v2, 2
	s_cselect_b32 s43, -1, 0
	v_readlane_b32 s97, v2, 1
	s_and_b32 s43, s43, exec_lo
	s_cselect_b32 s43, s82, 0
	s_cmp_lg_u32 s17, 0
	v_and_b32_e32 v0, 1, v2
	s_cselect_b32 s44, -1, 0
	s_mov_b32 s39, exec_lo
	s_and_b32 s44, s44, exec_lo
	s_cselect_b32 s44, s81, 0
	s_cmp_lg_u32 s20, 0
	v_readlane_b32 s31, v0, 22
	s_cselect_b32 s45, -1, 0
	v_readlane_b32 s33, v0, 23
	s_and_b32 s45, s45, exec_lo
	s_cselect_b32 s45, s80, 0
	s_cmp_lg_u32 s23, 0
	v_readlane_b32 s34, v0, 24
	s_cselect_b32 s46, -1, 0
	v_readlane_b32 s36, v0, 25
	s_and_b32 s46, s46, exec_lo
	s_cselect_b32 s46, s79, 0
	s_cmp_lg_u32 s78, 0
	v_readlane_b32 s38, v0, 26
	s_cselect_b32 s47, -1, 0
	v_readlane_b32 s104, v0, 20
	s_and_b32 s47, s47, exec_lo
	s_cselect_b32 s47, s83, 0
	s_cmp_lg_u32 s77, 0
	v_readlane_b32 vcc_hi, v0, 21
	s_cselect_b32 s48, -1, 0
	s_and_b32 s48, s48, exec_lo
	s_cselect_b32 s48, s84, 0
	s_cmp_lg_u32 s76, 0
	s_cselect_b32 s49, -1, 0
	s_and_b32 s49, s49, exec_lo
	s_cselect_b32 s49, s85, 0
	s_cmp_lg_u32 s75, 0
	s_cselect_b32 s50, -1, 0
	s_and_b32 s50, s50, exec_lo
	s_cselect_b32 s50, s86, 0
	s_cmp_lg_u32 s74, 0
	s_cselect_b32 s51, -1, 0
	s_and_b32 s51, s51, exec_lo
	s_cselect_b32 s51, s87, 0
	s_cmp_lg_u32 s73, 0
	s_cselect_b32 s52, -1, 0
	s_and_b32 s52, s52, exec_lo
	s_cselect_b32 s52, s88, 0
	s_cmp_lg_u32 s72, 0
	s_cselect_b32 s53, -1, 0
	s_and_b32 s53, s53, exec_lo
	s_cselect_b32 s53, s89, 0
	s_cmp_lg_u32 s71, 0
	s_cselect_b32 s54, -1, 0
	s_and_b32 s54, s54, exec_lo
	s_cselect_b32 s54, s90, 0
	s_cmp_lg_u32 s70, 0
	s_cselect_b32 s55, -1, 0
	s_and_b32 s55, s55, exec_lo
	s_cselect_b32 s55, s91, 0
	s_cmp_lg_u32 s69, 0
	s_cselect_b32 s56, -1, 0
	s_and_b32 s56, s56, exec_lo
	s_cselect_b32 s56, s92, 0
	s_cmp_lg_u32 s68, 0
	s_cselect_b32 s57, -1, 0
	s_and_b32 s57, s57, exec_lo
	s_cselect_b32 s57, s93, 0
	s_cmp_lg_u32 s67, 0
	s_cselect_b32 s58, -1, 0
	s_and_b32 s58, s58, exec_lo
	s_cselect_b32 s58, s94, 0
	s_cmp_lg_u32 s66, 0
	s_cselect_b32 s59, -1, 0
	s_and_b32 s59, s59, exec_lo
	s_cselect_b32 s59, s95, 0
	s_cmp_lg_u32 s65, 0
	s_cselect_b32 s60, -1, 0
	s_and_b32 s60, s60, exec_lo
	s_cselect_b32 s60, s96, 0
	s_cmp_lg_u32 s64, 0
	s_cselect_b32 s61, -1, 0
	s_and_b32 s61, s61, exec_lo
	s_cselect_b32 s61, s97, 0
	s_cmp_eq_u32 s62, 1
	v_readlane_b32 s62, v2, 0
	s_cselect_b32 s63, -1, 0
	s_and_b32 s98, s63, exec_lo
	s_cselect_b32 s98, s62, -1
	s_cselect_b32 s62, s62, 0
	s_min_u32 s97, s98, s97
	s_cmp_lg_u32 s64, 0
	s_cselect_b32 s64, -1, 0
	s_and_b32 s99, s64, exec_lo
	s_cselect_b32 s97, s97, s98
	v_readlane_b32 s99, v0, 19
	s_min_u32 s96, s97, s96
	s_cmp_lg_u32 s65, 0
	s_cselect_b32 s65, -1, 0
	s_and_b32 s98, s65, exec_lo
	s_cselect_b32 s96, s96, s97
	s_min_u32 s95, s96, s95
	s_cmp_lg_u32 s66, 0
	s_cselect_b32 s66, -1, 0
	s_and_b32 s97, s66, exec_lo
	s_cselect_b32 s95, s95, s96
	v_readlane_b32 s97, v0, 18
	s_min_u32 s94, s95, s94
	s_cmp_lg_u32 s67, 0
	s_cselect_b32 s67, -1, 0
	s_and_b32 s96, s67, exec_lo
	s_cselect_b32 s94, s94, s95
	v_readlane_b32 s96, v0, 17
	s_min_u32 s93, s94, s93
	s_cmp_lg_u32 s68, 0
	s_cselect_b32 s68, -1, 0
	s_and_b32 s95, s68, exec_lo
	s_cselect_b32 s93, s93, s94
	v_readlane_b32 s95, v0, 16
	s_min_u32 s92, s93, s92
	s_cmp_lg_u32 s69, 0
	s_cselect_b32 s69, -1, 0
	s_and_b32 s94, s69, exec_lo
	s_cselect_b32 s92, s92, s93
	s_min_u32 s91, s92, s91
	s_cmp_lg_u32 s70, 0
	s_cselect_b32 s70, -1, 0
	s_and_b32 s93, s70, exec_lo
	s_cselect_b32 s91, s91, s92
	v_readlane_b32 s93, v0, 15
	s_min_u32 s90, s91, s90
	s_cmp_lg_u32 s71, 0
	s_cselect_b32 s71, -1, 0
	s_and_b32 s92, s71, exec_lo
	s_cselect_b32 s90, s90, s91
	v_readlane_b32 s92, v0, 14
	s_min_u32 s89, s90, s89
	s_cmp_lg_u32 s72, 0
	s_cselect_b32 s72, -1, 0
	s_and_b32 s91, s72, exec_lo
	s_cselect_b32 s89, s89, s90
	v_readlane_b32 s91, v0, 13
	s_min_u32 s88, s89, s88
	s_cmp_lg_u32 s73, 0
	s_cselect_b32 s73, -1, 0
	s_and_b32 s90, s73, exec_lo
	s_cselect_b32 s88, s88, s89
	s_min_u32 s87, s88, s87
	s_cmp_lg_u32 s74, 0
	s_cselect_b32 s74, -1, 0
	s_and_b32 s89, s74, exec_lo
	s_cselect_b32 s87, s87, s88
	v_readlane_b32 s89, v0, 10
	s_min_u32 s86, s87, s86
	s_cmp_lg_u32 s75, 0
	s_cselect_b32 s75, -1, 0
	s_and_b32 s88, s75, exec_lo
	s_cselect_b32 s86, s86, s87
	s_min_u32 s85, s86, s85
	s_cmp_lg_u32 s76, 0
	s_cselect_b32 s76, -1, 0
	s_and_b32 s87, s76, exec_lo
	s_cselect_b32 s85, s85, s86
	s_min_u32 s84, s85, s84
	s_cmp_lg_u32 s77, 0
	s_cselect_b32 s77, -1, 0
	s_and_b32 s86, s77, exec_lo
	s_cselect_b32 s84, s84, s85
	v_readlane_b32 s86, v0, 7
	s_min_u32 s83, s84, s83
	s_cmp_lg_u32 s78, 0
	s_cselect_b32 s78, -1, 0
	s_and_b32 s85, s78, exec_lo
	s_cselect_b32 s83, s83, s84
	v_readlane_b32 s85, v0, 4
	s_min_u32 s84, s83, s79
	s_cmp_lg_u32 s23, 0
	s_cselect_b32 s79, -1, 0
	s_and_b32 s23, s79, exec_lo
	s_cselect_b32 s23, s84, s83
	s_min_u32 s83, s23, s80
	s_cmp_lg_u32 s20, 0
	s_cselect_b32 s80, -1, 0
	s_and_b32 s20, s80, exec_lo
	s_cselect_b32 s20, s83, s23
	s_min_u32 s23, s20, s81
	s_cmp_lg_u32 s17, 0
	s_cselect_b32 s81, -1, 0
	s_and_b32 s17, s81, exec_lo
	s_cselect_b32 s17, s23, s20
	v_readlane_b32 s23, v0, 1
	s_min_u32 s20, s17, s82
	s_cmp_lg_u32 s13, 0
	v_readlane_b32 s13, v0, 0
	s_cselect_b32 s82, -1, 0
	s_and_b32 s83, s82, exec_lo
	s_cselect_b32 s17, s20, s17
	v_readlane_b32 s20, v0, 2
	s_min_u32 s16, s17, s16
	s_cmp_lg_u32 s11, 0
	v_readlane_b32 s11, v0, 3
	s_cselect_b32 s83, -1, 0
	s_and_b32 s84, s83, exec_lo
	s_cselect_b32 s16, s16, s17
	v_readlane_b32 s17, v0, 5
	s_min_u32 s15, s16, s15
	s_cmp_lg_u32 s10, 0
	v_readlane_b32 s10, v0, 6
	s_cselect_b32 s84, -1, 0
	s_and_b32 s87, s84, exec_lo
	s_cselect_b32 s15, s15, s16
	v_readlane_b32 s16, v0, 8
	s_min_u32 s14, s15, s14
	s_cmp_lg_u32 s8, 0
	v_readlane_b32 s87, v0, 9
	s_cselect_b32 s88, -1, 0
	s_and_b32 s8, s88, exec_lo
	s_cselect_b32 s8, s14, s15
	v_readlane_b32 s14, v0, 11
	s_min_u32 s12, s8, s12
	s_cmp_lg_u32 s6, 0
	v_readlane_b32 s15, v0, 12
	s_cselect_b32 s90, -1, 0
	s_and_b32 s6, s90, exec_lo
	s_cselect_b32 s6, s12, s8
	v_cmp_eq_u32_e64 s12, s15, v0
	s_min_u32 s8, s6, s9
	s_cmp_lg_u32 s5, 0
	v_cmp_eq_u32_e64 s9, s87, v0
	s_cselect_b32 s94, -1, 0
	v_cmp_eq_u32_e64 s15, s93, v0
	s_and_b32 s5, s94, exec_lo
	s_cselect_b32 s5, s8, s6
	v_cmp_eq_u32_e64 s8, s16, v0
	s_min_u32 s6, s5, s7
	s_cmp_lg_u32 s3, 0
	v_cmp_eq_u32_e64 s7, s86, v0
	s_cselect_b32 s98, -1, 0
	v_cmp_eq_u32_e64 s16, s95, v0
	s_and_b32 s3, s98, exec_lo
	s_cselect_b32 s3, s6, s5
	v_cmp_eq_u32_e64 s5, s17, v0
	s_min_u32 s4, s3, s4
	s_cmp_lg_u32 s1, 0
	v_cmp_eq_u32_e64 s6, s10, v0
	s_cselect_b32 s28, -1, 0
	v_cmp_eq_u32_e64 s10, s89, v0
	s_and_b32 s1, s28, exec_lo
	s_cselect_b32 s1, s4, s3
	v_cmp_eq_u32_e64 s4, s85, v0
	s_min_u32 s2, s1, s2
	s_cmp_lg_u32 s0, 0
	v_cmp_eq_u32_e64 s3, s11, v0
	s_cselect_b32 s35, -1, 0
	v_cmp_eq_u32_e64 s11, s14, v0
	s_and_b32 s0, s35, exec_lo
	s_cselect_b32 s37, s2, s1
	v_cmp_eq_u32_e64 s2, s20, v0
	s_min_u32 s20, s37, s19
	s_cmp_lg_u32 s18, 0
	v_cmp_eq_u32_e64 s1, s23, v0
	s_cselect_b32 s85, -1, 0
	v_cmp_eq_u32_e64 s0, s13, v0
	s_and_b32 s23, s85, exec_lo
	s_cselect_b32 s23, s20, s37
	v_cmp_eq_u32_e64 s13, s91, v0
	s_min_u32 s37, s23, s22
	s_cmp_lg_u32 s21, 0
	v_cmp_eq_u32_e64 s22, s31, v0
	s_cselect_b32 s86, -1, 0
	v_cmp_eq_u32_e64 s14, s92, v0
	s_and_b32 s31, s86, exec_lo
	s_cselect_b32 s31, s37, s23
	v_cmp_eq_u32_e64 s23, s33, v0
	s_min_u32 s33, s31, s25
	s_cmp_lg_u32 s24, 0
	v_cmp_eq_u32_e64 s24, s34, v0
	s_cselect_b32 s34, -1, 0
	v_cmp_eq_u32_e64 s25, s36, v0
	s_and_b32 s36, s34, exec_lo
	s_cselect_b32 s31, s33, s31
	s_and_b32 s0, s0, s63
	v_cmp_eq_u32_e64 s17, s96, v0
	v_cndmask_b32_e64 v3, 0, 1, s0
	s_and_b32 s0, s1, s64
	v_cmp_eq_u32_e64 s18, s97, v0
	v_cndmask_b32_e64 v4, 0, 2, s0
	s_and_b32 s0, s65, s2
	v_cmp_eq_u32_e64 s19, s99, v0
	v_cndmask_b32_e64 v5, 0, 4, s0
	s_and_b32 s0, s66, s3
	v_or_b32_e32 v3, v4, v3
	v_cndmask_b32_e64 v6, 0, 8, s0
	s_and_b32 s0, s67, s4
	v_readlane_b32 s1, v0, 27
	v_cndmask_b32_e64 v7, 0, 16, s0
	s_and_b32 s0, s68, s5
	v_or3_b32 v3, v3, v5, v6
	v_cndmask_b32_e64 v4, 0, 32, s0
	s_and_b32 s0, s69, s6
	v_readlane_b32 s2, v0, 28
	v_cndmask_b32_e64 v8, 0, 64, s0
	s_and_b32 s0, s70, s7
	v_or3_b32 v3, v3, v7, v4
	v_cndmask_b32_e64 v5, 0, 0x80, s0
	s_and_b32 s0, s71, s8
	v_readlane_b32 s3, v0, 29
	v_cndmask_b32_e64 v6, 0, 0x100, s0
	s_and_b32 s0, s72, s9
	v_or3_b32 v3, v3, v8, v5
	v_cndmask_b32_e64 v4, 0, 0x200, s0
	s_and_b32 s0, s73, s10
	v_readlane_b32 s10, v0, 30
	v_cndmask_b32_e64 v7, 0, 0x400, s0
	s_and_b32 s0, s74, s11
	v_or3_b32 v3, v3, v6, v4
	v_cndmask_b32_e64 v5, 0, 0x800, s0
	s_and_b32 s0, s75, s12
	v_cmp_eq_u32_e64 s20, s104, v0
	v_cndmask_b32_e64 v8, 0, 0x1000, s0
	s_and_b32 s0, s76, s13
	v_or3_b32 v3, v3, v7, v5
	v_cndmask_b32_e64 v4, 0, 0x2000, s0
	s_and_b32 s0, s77, s14
	v_cmp_eq_u32_e64 s21, vcc_hi, v0
	v_cndmask_b32_e64 v6, 0, 0x4000, s0
	s_and_b32 s0, s78, s15
	v_or3_b32 v3, v3, v8, v4
	v_cndmask_b32_e64 v5, 0, 0x8000, s0
	s_and_b32 s0, s79, s16
	s_and_b32 s4, s83, s20
	v_cndmask_b32_e64 v7, 0, 0x10000, s0
	s_and_b32 s0, s80, s17
	v_or3_b32 v3, v3, v6, v5
	v_cndmask_b32_e64 v4, 0, 0x20000, s0
	s_and_b32 s0, s81, s18
	s_and_b32 s5, s84, s21
	v_cndmask_b32_e64 v8, 0, 0x40000, s0
	s_and_b32 s0, s82, s19
	v_or3_b32 v3, v3, v7, v4
	v_cndmask_b32_e64 v5, 0, 0x80000, s0
	v_cmp_eq_u32_e64 s0, s38, v0
	s_and_b32 s6, s88, s22
	s_and_b32 s7, s90, s23
	s_and_b32 s8, s94, s24
	s_and_b32 s9, s98, s25
	s_and_b32 s11, s28, s0
	v_cmp_eq_u32_e64 s0, s1, v0
	v_cmp_eq_u32_e64 s1, s2, v0
	v_cmp_eq_u32_e64 s2, s3, v0
	v_cmp_eq_u32_e64 s3, s10, v0
	v_readlane_b32 s10, v2, 31
	s_and_b32 s0, s35, s0
	s_and_b32 s12, s85, s1
	s_and_b32 s2, s86, s2
	s_and_b32 s3, s34, s3
	s_min_u32 s1, s31, s10
	s_cmp_lt_i32 s30, 0
	v_cndmask_b32_e64 v4, 0, 0x100000, s4
	s_cselect_b32 s4, -1, 0
	v_or3_b32 v3, v3, v8, v5
	v_cndmask_b32_e64 v5, 0, 0x200000, s5
	s_and_b32 s5, s4, exec_lo
	s_cselect_b32 s1, s1, s31
	s_xor_b32 s5, s61, s62
	v_bfe_u32 v2, v2, 1, 1
	s_xor_b32 s5, s5, s60
	v_or3_b32 v3, v3, v4, v5
	s_xor_b32 s5, s5, s59
	v_cndmask_b32_e64 v4, 0, 0x400000, s6
	s_xor_b32 s5, s5, s58
	v_cndmask_b32_e64 v5, 0, 0x800000, s7
	s_xor_b32 s5, s5, s57
	s_xor_b32 s5, s5, s56
	s_xor_b32 s5, s5, s55
	v_or3_b32 v3, v3, v4, v5
	s_xor_b32 s5, s5, s54
	v_cndmask_b32_e64 v4, 0, 0x1000000, s8
	s_xor_b32 s5, s5, s53
	v_cndmask_b32_e64 v5, 0, 0x2000000, s9
	s_xor_b32 s5, s5, s52
	s_xor_b32 s5, s5, s51
	s_xor_b32 s5, s5, s50
	v_or3_b32 v3, v3, v4, v5
	s_xor_b32 s5, s5, s49
	v_cndmask_b32_e64 v5, 0, 0x8000000, s0
	s_xor_b32 s5, s5, s48
	v_cndmask_b32_e64 v4, 0, 0x4000000, s11
	s_xor_b32 s0, s5, s47
	v_readlane_b32 s5, v0, 31
	s_xor_b32 s0, s0, s46
	s_xor_b32 s0, s0, s45
	v_or3_b32 v3, v3, v4, v5
	s_xor_b32 s0, s0, s44
	v_cndmask_b32_e64 v5, 0, 0x20000000, s2
	s_xor_b32 s0, s0, s43
	v_cndmask_b32_e64 v4, 0, 0x10000000, s12
	s_xor_b32 s0, s0, s42
	s_xor_b32 s0, s0, s41
	s_xor_b32 s2, s0, s40
	v_cmp_eq_u32_e64 s0, s5, v0
	v_readlane_b32 s5, v15, 7
	v_or3_b32 v0, v3, v4, v5
	v_cndmask_b32_e64 v3, 0, 2.0, s3
	v_readlane_b32 s3, v15, 5
	s_and_b32 s0, s4, s0
	s_xor_b32 s2, s2, s5
	v_readlane_b32 s5, v15, 6
	v_cndmask_b32_e64 v4, 0, 0x80000000, s0
	v_readlane_b32 s0, v15, 4
	v_readlane_b32 s4, v15, 0
	s_xor_b32 s2, s2, s5
	v_or3_b32 v0, v0, v3, v4
	s_xor_b32 s2, s2, s3
	s_ashr_i32 s3, s30, 31
	s_xor_b32 s0, s2, s0
	v_readlane_b32 s2, v15, 3
	s_and_b32 s3, s3, s10
	s_xor_b32 s0, s0, s2
	v_readlane_b32 s2, v15, 2
	s_xor_b32 s0, s0, s2
	v_readlane_b32 s2, v15, 1
	s_xor_b32 s2, s0, s2
	v_cmp_ne_u32_e64 s0, 0, v2
	s_xor_b32 s2, s2, s4
                                        ; implicit-def: $vgpr2
	s_xor_b32 s2, s2, s3
	s_andn2_b32 s0, s0, vcc_lo
.LBB21_2:                               ; %Flow
	s_or_saveexec_b32 s11, s29
	v_mov_b32_e32 v4, s2
	v_mov_b32_e32 v6, s0
	v_mov_b32_e32 v3, s39
	v_mov_b32_e32 v5, s1
	s_xor_b32 exec_lo, exec_lo, s11
	s_cbranch_execz .LBB21_4
; %bb.3:                                ; %_L__BB21_2
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v0, 4, v2
	s_and_b32 s12, exec_lo, vcc_lo
	v_readlane_b32 s68, v2, 1
	s_and_b32 s46, 1, s12
	s_and_b32 s50, 2, s12
	s_and_b32 s51, 4, s12
	s_and_b32 s52, 8, s12
	s_and_b32 s54, 16, s12
	s_and_b32 s56, 32, s12
	s_and_b32 s57, 64, s12
	s_and_b32 s59, 0x80, s12
	s_and_b32 s61, 0x100, s12
	s_and_b32 s63, 0x200, s12
	s_and_b32 s64, 0x400, s12
	s_and_b32 s65, 0x800, s12
	s_and_b32 s66, 0x1000, s12
	s_and_b32 s62, 0x2000, s12
	s_and_b32 s60, 0x4000, s12
	s_and_b32 s58, 0x8000, s12
	s_and_b32 s55, 0x10000, s12
	s_and_b32 s53, 0x20000, s12
	s_and_b32 s49, 0x40000, s12
	s_and_b32 s47, 0x80000, s12
	s_and_b32 s10, 0x100000, s12
	s_and_b32 s8, 0x200000, s12
	s_and_b32 s7, 0x400000, s12
	s_and_b32 s5, 0x800000, s12
	s_and_b32 s4, 0x1000000, s12
	s_and_b32 s2, 0x2000000, s12
	s_and_b32 s1, 0x4000000, s12
	s_and_b32 s0, 0x8000000, s12
	s_and_b32 s3, 0x10000000, s12
	s_and_b32 s6, 0x20000000, s12
	v_readlane_b32 s13, v0, 30
	s_and_b32 s9, 2.0, s12
	s_cselect_b32 s14, -1, 0
	v_readlane_b32 s67, v0, 0
	s_and_b32 s14, s14, exec_lo
	s_cselect_b32 s13, s13, 0
	s_cmp_lg_u32 s6, 0
	v_readlane_b32 s14, v0, 29
	s_cselect_b32 s15, -1, 0
	v_readlane_b32 s71, v2, 21
	s_and_b32 s15, s15, exec_lo
	v_readlane_b32 s15, v0, 28
	s_cselect_b32 s14, s14, 0
	s_cmp_lg_u32 s3, 0
	v_readlane_b32 s73, v2, 23
	s_cselect_b32 s16, -1, 0
	v_readlane_b32 s74, v2, 24
	s_and_b32 s16, s16, exec_lo
	s_cselect_b32 s15, s15, 0
	s_cmp_lg_u32 s0, 0
	v_readlane_b32 s16, v0, 27
	s_cselect_b32 s17, -1, 0
	v_readlane_b32 s75, v2, 25
	s_and_b32 s17, s17, exec_lo
	v_readlane_b32 s17, v0, 26
	s_cselect_b32 s16, s16, 0
	s_cmp_lg_u32 s1, 0
	v_mul_hi_u32 v3, 0xaaaaaaab, v2
	s_cselect_b32 s18, -1, 0
	v_readlane_b32 s76, v2, 27
	s_and_b32 s18, s18, exec_lo
	s_cselect_b32 s17, s17, 0
	s_cmp_lg_u32 s2, 0
	v_readlane_b32 s18, v0, 25
	s_cselect_b32 s19, -1, 0
	v_lshrrev_b32_e32 v3, 1, v3
	s_and_b32 s19, s19, exec_lo
	v_readlane_b32 s19, v0, 24
	s_cselect_b32 s18, s18, 0
	s_cmp_lg_u32 s4, 0
	v_mad_u64_u32 v[3:4], null, v3, -3, v[2:3]
	s_cselect_b32 s20, -1, 0
	s_and_b32 s20, s20, exec_lo
	s_cselect_b32 s19, s19, 0
	s_cmp_lg_u32 s5, 0
	v_readlane_b32 s20, v0, 23
	s_cselect_b32 s21, -1, 0
	v_readlane_b32 s78, v3, 2
	s_and_b32 s21, s21, exec_lo
	v_readlane_b32 s21, v0, 22
	s_cselect_b32 s20, s20, 0
	s_cmp_lg_u32 s7, 0
	v_readlane_b32 s80, v3, 5
	s_cselect_b32 s22, -1, 0
	v_readlane_b32 s83, v3, 8
	s_and_b32 s22, s22, exec_lo
	s_cselect_b32 s21, s21, 0
	s_cmp_lg_u32 s8, 0
	v_readlane_b32 s22, v0, 21
	s_cselect_b32 s23, -1, 0
	v_readlane_b32 s85, v3, 11
	s_and_b32 s23, s23, exec_lo
	v_readlane_b32 s23, v0, 20
	s_cselect_b32 s22, s22, 0
	s_cmp_lg_u32 s10, 0
	v_readlane_b32 s86, v3, 12
	s_cselect_b32 s24, -1, 0
	s_and_b32 s24, s24, exec_lo
	s_cselect_b32 s23, s23, 0
	s_cmp_lg_u32 s47, 0
	v_readlane_b32 s24, v0, 19
	s_cselect_b32 s25, -1, 0
	s_and_b32 s25, s25, exec_lo
	v_readlane_b32 s25, v0, 18
	s_cselect_b32 s24, s24, 0
	s_cmp_lg_u32 s49, 0
	s_cselect_b32 s28, -1, 0
	s_and_b32 s28, s28, exec_lo
	s_cselect_b32 s25, s25, 0
	s_cmp_lg_u32 s53, 0
	v_readlane_b32 s28, v0, 17
	s_cselect_b32 s29, -1, 0
	s_and_b32 s29, s29, exec_lo
	v_readlane_b32 s29, v0, 16
	s_cselect_b32 s28, s28, 0
	s_cmp_lg_u32 s55, 0
	s_cselect_b32 s30, -1, 0
	s_and_b32 s30, s30, exec_lo
	s_cselect_b32 s29, s29, 0
	s_cmp_lg_u32 s58, 0
	v_readlane_b32 s30, v0, 15
	s_cselect_b32 s31, -1, 0
	s_and_b32 s31, s31, exec_lo
	v_readlane_b32 s31, v0, 14
	s_cselect_b32 s30, s30, 0
	s_cmp_lg_u32 s60, 0
	s_cselect_b32 s33, -1, 0
	s_and_b32 s33, s33, exec_lo
	s_cselect_b32 s31, s31, 0
	s_cmp_lg_u32 s62, 0
	v_readlane_b32 s33, v0, 13
	s_cselect_b32 s34, -1, 0
	s_and_b32 s34, s34, exec_lo
	v_readlane_b32 s34, v0, 12
	s_cselect_b32 s33, s33, 0
	s_cmp_lg_u32 s66, 0
	s_cselect_b32 s35, -1, 0
	s_and_b32 s35, s35, exec_lo
	s_cselect_b32 s34, s34, 0
	s_cmp_lg_u32 s65, 0
	v_readlane_b32 s35, v0, 11
	s_cselect_b32 s36, -1, 0
	s_and_b32 s36, s36, exec_lo
	v_readlane_b32 s36, v0, 10
	s_cselect_b32 s35, s35, 0
	s_cmp_lg_u32 s64, 0
	s_cselect_b32 s37, -1, 0
	s_and_b32 s37, s37, exec_lo
	s_cselect_b32 s36, s36, 0
	s_cmp_lg_u32 s63, 0
	v_readlane_b32 s37, v0, 9
	s_cselect_b32 s38, -1, 0
	s_and_b32 s38, s38, exec_lo
	v_readlane_b32 s38, v0, 8
	s_cselect_b32 s37, s37, 0
	s_cmp_lg_u32 s61, 0
	s_cselect_b32 s39, -1, 0
	s_and_b32 s39, s39, exec_lo
	s_cselect_b32 s38, s38, 0
	s_cmp_lg_u32 s59, 0
	v_readlane_b32 s39, v0, 7
	s_cselect_b32 s40, -1, 0
	s_and_b32 s40, s40, exec_lo
	v_readlane_b32 s40, v0, 6
	s_cselect_b32 s39, s39, 0
	s_cmp_lg_u32 s57, 0
	s_cselect_b32 s41, -1, 0
	s_and_b32 s41, s41, exec_lo
	s_cselect_b32 s40, s40, 0
	s_cmp_lg_u32 s56, 0
	v_readlane_b32 s41, v0, 5
	s_cselect_b32 s42, -1, 0
	s_and_b32 s42, s42, exec_lo
	v_readlane_b32 s42, v0, 4
	s_cselect_b32 s41, s41, 0
	s_cmp_lg_u32 s54, 0
	s_cselect_b32 s43, -1, 0
	s_and_b32 s43, s43, exec_lo
	s_cselect_b32 s42, s42, 0
	s_cmp_lg_u32 s52, 0
	v_readlane_b32 s43, v0, 3
	s_cselect_b32 s44, -1, 0
	s_and_b32 s44, s44, exec_lo
	v_readlane_b32 s44, v0, 2
	s_cselect_b32 s43, s43, 0
	s_cmp_lg_u32 s51, 0
	s_cselect_b32 s45, -1, 0
	s_and_b32 s45, s45, exec_lo
	s_cselect_b32 s44, s44, 0
	s_cmp_lg_u32 s50, 0
	v_readlane_b32 s45, v0, 1
	s_cselect_b32 s48, -1, 0
	s_and_b32 s48, s48, exec_lo
	s_cselect_b32 s45, s45, 0
	s_cmp_eq_u32 s46, 1
	v_readlane_b32 s46, v2, 0
	s_cselect_b32 s48, -1, 0
	s_and_b32 s69, s48, exec_lo
	s_cselect_b32 s69, s46, 0
	s_cselect_b32 s46, s67, 0
	s_max_u32 s67, s69, s68
	s_cmp_lg_u32 s50, 0
	v_readlane_b32 s68, v2, 2
	s_cselect_b32 s50, -1, 0
	s_and_b32 s70, s50, exec_lo
	s_cselect_b32 s67, s67, s69
	v_readlane_b32 s69, v2, 3
	s_max_u32 s68, s67, s68
	s_cmp_lg_u32 s51, 0
	s_cselect_b32 s51, -1, 0
	s_and_b32 s70, s51, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s52, 0
	v_readlane_b32 s69, v2, 4
	s_cselect_b32 s52, -1, 0
	s_and_b32 s70, s52, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s54, 0
	v_readlane_b32 s69, v2, 5
	s_cselect_b32 s54, -1, 0
	s_and_b32 s70, s54, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s56, 0
	v_readlane_b32 s69, v2, 6
	s_cselect_b32 s56, -1, 0
	s_and_b32 s70, s56, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s57, 0
	v_readlane_b32 s69, v2, 7
	s_cselect_b32 s57, -1, 0
	s_and_b32 s70, s57, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s59, 0
	v_readlane_b32 s69, v2, 8
	s_cselect_b32 s59, -1, 0
	s_and_b32 s70, s59, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s61, 0
	v_readlane_b32 s69, v2, 9
	s_cselect_b32 s61, -1, 0
	s_and_b32 s70, s61, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s63, 0
	v_readlane_b32 s69, v2, 10
	s_cselect_b32 s63, -1, 0
	s_and_b32 s70, s63, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s64, 0
	v_readlane_b32 s69, v2, 11
	s_cselect_b32 s64, -1, 0
	s_and_b32 s70, s64, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s65, 0
	v_readlane_b32 s69, v2, 12
	s_cselect_b32 s65, -1, 0
	s_and_b32 s70, s65, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s66, 0
	v_readlane_b32 s69, v2, 13
	s_cselect_b32 s66, -1, 0
	s_and_b32 s70, s66, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s62, 0
	v_readlane_b32 s69, v2, 14
	s_cselect_b32 s62, -1, 0
	s_and_b32 s70, s62, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s60, 0
	v_readlane_b32 s69, v2, 15
	s_cselect_b32 s60, -1, 0
	s_and_b32 s70, s60, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s58, 0
	v_readlane_b32 s69, v2, 16
	s_cselect_b32 s58, -1, 0
	s_and_b32 s70, s58, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s55, 0
	v_readlane_b32 s69, v2, 17
	s_cselect_b32 s55, -1, 0
	s_and_b32 s70, s55, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s69
	s_cmp_lg_u32 s53, 0
	v_readlane_b32 s69, v2, 18
	s_cselect_b32 s53, -1, 0
	s_and_b32 s70, s53, exec_lo
	s_cselect_b32 s67, s68, s67
	v_readlane_b32 s68, v2, 19
	s_max_u32 s69, s67, s69
	s_cmp_lg_u32 s49, 0
	v_readlane_b32 s70, v2, 20
	s_cselect_b32 s49, -1, 0
	s_and_b32 s72, s49, exec_lo
	s_cselect_b32 s67, s69, s67
	v_readlane_b32 s72, v2, 22
	s_max_u32 s68, s67, s68
	s_cmp_lg_u32 s47, 0
	s_cselect_b32 s47, -1, 0
	s_and_b32 s69, s47, exec_lo
	s_cselect_b32 s67, s68, s67
	s_max_u32 s68, s67, s70
	s_cmp_lg_u32 s10, 0
	v_readlane_b32 s10, v2, 26
	s_cselect_b32 s69, -1, 0
	s_and_b32 s70, s69, exec_lo
	s_cselect_b32 s68, s68, s67
	s_max_u32 s70, s68, s71
	s_cmp_lg_u32 s8, 0
	v_readlane_b32 s8, v2, 28
	s_cselect_b32 s67, -1, 0
	s_and_b32 s71, s67, exec_lo
	s_cselect_b32 s70, s70, s68
	s_max_u32 s71, s70, s72
	s_cmp_lg_u32 s7, 0
	v_readlane_b32 s7, v2, 29
	s_cselect_b32 s68, -1, 0
	v_readlane_b32 s72, v2, 30
	s_and_b32 s77, s68, exec_lo
	s_cselect_b32 s71, s71, s70
	v_readlane_b32 s77, v3, 0
	s_max_u32 s73, s71, s73
	s_cmp_lg_u32 s5, 0
	v_readlane_b32 s5, v3, 1
	s_cselect_b32 s70, -1, 0
	s_and_b32 s79, s70, exec_lo
	s_cselect_b32 s71, s73, s71
	v_readlane_b32 s73, v3, 3
	s_max_u32 s74, s71, s74
	s_cmp_lg_u32 s4, 0
	v_readlane_b32 s4, v3, 4
	s_cselect_b32 s79, -1, 0
	s_and_b32 s81, s79, exec_lo
	s_cselect_b32 s71, s74, s71
	v_readlane_b32 s74, v3, 6
	s_max_u32 s75, s71, s75
	s_cmp_lg_u32 s2, 0
	v_cmp_eq_u32_e64 s4, s4, v3
	s_cselect_b32 s82, -1, 0
	v_readlane_b32 s81, v3, 7
	s_and_b32 s2, s82, exec_lo
	s_cselect_b32 s2, s75, s71
	v_readlane_b32 s71, v3, 9
	s_max_u32 s10, s2, s10
	s_cmp_lg_u32 s1, 0
	v_readlane_b32 s75, v3, 10
	s_cselect_b32 s84, -1, 0
	s_and_b32 s1, s84, exec_lo
	s_cselect_b32 s2, s10, s2
	v_cmp_eq_u32_e64 s1, s5, v3
	s_max_u32 s10, s2, s76
	s_cmp_lg_u32 s0, 0
	v_cmp_eq_u32_e64 s0, s77, v3
	s_cselect_b32 s76, -1, 0
	s_and_b32 s5, s76, exec_lo
	s_cselect_b32 s5, s10, s2
	v_cmp_eq_u32_e64 s2, s78, v3
	s_max_u32 s8, s5, s8
	s_cmp_lg_u32 s3, 0
	v_cmp_eq_u32_e64 s3, s73, v3
	s_cselect_b32 s73, -1, 0
	s_and_b32 s10, s73, exec_lo
	s_cselect_b32 s8, s8, s5
	v_cmp_eq_u32_e64 s5, s80, v3
	s_max_u32 s10, s8, s7
	s_cmp_lg_u32 s6, 0
	v_cmp_eq_u32_e64 s6, s74, v3
	s_cselect_b32 s74, -1, 0
	v_cmp_eq_u32_e64 s7, s81, v3
	s_and_b32 s77, s74, exec_lo
	s_cselect_b32 s77, s10, s8
	v_cmp_eq_u32_e64 s10, s75, v3
	s_max_u32 s72, s77, s72
	s_cmp_lg_u32 s9, 0
	v_cmp_eq_u32_e64 s9, s71, v3
	s_cselect_b32 s71, -1, 0
	v_cmp_eq_u32_e64 s8, s83, v3
	s_and_b32 s75, s71, exec_lo
	s_cselect_b32 s72, s72, s77
	s_and_b32 s0, s0, s48
	v_cndmask_b32_e64 v4, 0, 1, s0
	s_and_b32 s0, s1, s50
	v_readlane_b32 s1, v3, 13
	v_cndmask_b32_e64 v5, 0, 2, s0
	s_and_b32 s0, s51, s2
	s_and_b32 s2, s64, s10
	v_cndmask_b32_e64 v6, 0, 4, s0
	s_and_b32 s0, s52, s3
	v_or_b32_e32 v4, v5, v4
	v_cndmask_b32_e64 v7, 0, 8, s0
	s_and_b32 s0, s54, s4
	v_cmp_eq_u32_e64 s1, s1, v3
	v_cndmask_b32_e64 v5, 0, 16, s0
	s_and_b32 s0, s56, s5
	v_or3_b32 v4, v4, v6, v7
	v_cndmask_b32_e64 v8, 0, 32, s0
	s_and_b32 s0, s57, s6
	s_and_b32 s1, s62, s1
	v_cndmask_b32_e64 v6, 0, 64, s0
	s_and_b32 s0, s59, s7
	v_or3_b32 v4, v4, v5, v8
	v_cndmask_b32_e64 v7, 0, 0x80, s0
	s_and_b32 s0, s61, s8
	v_readlane_b32 s3, v3, 17
	v_cndmask_b32_e64 v5, 0, 0x100, s0
	s_and_b32 s0, s63, s9
	v_or3_b32 v4, v4, v6, v7
	v_cndmask_b32_e64 v8, 0, 0x200, s0
	v_cmp_eq_u32_e64 s0, s85, v3
	v_cndmask_b32_e64 v6, 0, 0x400, s2
	v_readlane_b32 s2, v3, 16
	v_readlane_b32 s6, v3, 25
	v_or3_b32 v4, v4, v5, v8
	s_and_b32 s0, s65, s0
	v_cndmask_b32_e64 v5, 0, 0x800, s0
	v_cmp_eq_u32_e64 s0, s86, v3
	v_or3_b32 v4, v4, v6, v5
	s_and_b32 s0, s66, s0
	v_cndmask_b32_e64 v6, 0, 0x2000, s1
	v_cndmask_b32_e64 v5, 0, 0x1000, s0
	v_readlane_b32 s0, v3, 14
	v_readlane_b32 s1, v3, 15
	v_or3_b32 v4, v4, v5, v6
	v_cmp_eq_u32_e64 s0, s0, v3
	v_cmp_eq_u32_e64 s1, s1, v3
	s_and_b32 s0, s60, s0
	v_cndmask_b32_e64 v5, 0, 0x4000, s0
	s_and_b32 s0, s58, s1
	v_cmp_eq_u32_e64 s1, s3, v3
	v_cndmask_b32_e64 v6, 0, 0x8000, s0
	v_cmp_eq_u32_e64 s0, s2, v3
	v_readlane_b32 s2, v3, 20
	v_readlane_b32 s3, v3, 21
	s_and_b32 s1, s53, s1
	v_or3_b32 v4, v4, v5, v6
	s_and_b32 s0, s55, s0
	v_cndmask_b32_e64 v6, 0, 0x20000, s1
	v_cndmask_b32_e64 v5, 0, 0x10000, s0
	v_readlane_b32 s0, v3, 18
	v_readlane_b32 s1, v3, 19
	v_cmp_eq_u32_e64 s2, s2, v3
	v_or3_b32 v4, v4, v5, v6
	v_cmp_eq_u32_e64 s0, s0, v3
	v_cmp_eq_u32_e64 s1, s1, v3
	s_and_b32 s5, s69, s2
	v_readlane_b32 s2, v3, 23
	s_and_b32 s0, s49, s0
	s_and_b32 s4, s47, s1
	v_cndmask_b32_e64 v5, 0, 0x40000, s0
	v_cmp_eq_u32_e64 s0, s3, v3
	v_readlane_b32 s1, v3, 22
	v_readlane_b32 s3, v3, 24
	v_cndmask_b32_e64 v6, 0, 0x80000, s4
	s_and_b32 s7, s67, s0
	v_cmp_eq_u32_e64 s0, s1, v3
	v_cmp_eq_u32_e64 s1, s2, v3
	v_cmp_eq_u32_e64 s2, s3, v3
	v_cmp_eq_u32_e64 s3, s6, v3
	v_readlane_b32 s6, v3, 26
	s_and_b32 s8, s68, s0
	s_and_b32 s9, s70, s1
	s_and_b32 s10, s79, s2
	s_and_b32 s47, s82, s3
	v_cmp_eq_u32_e64 s0, s6, v3
	v_readlane_b32 s1, v3, 27
	v_readlane_b32 s2, v3, 28
	v_readlane_b32 s3, v3, 29
	v_readlane_b32 s6, v3, 30
	s_and_b32 s48, s84, s0
	v_cmp_eq_u32_e64 s0, s1, v3
	v_cmp_eq_u32_e64 s1, s2, v3
	v_cmp_eq_u32_e64 s2, s3, v3
	v_cmp_eq_u32_e64 s3, s6, v3
	v_readlane_b32 s6, v2, 31
	s_and_b32 s0, s76, s0
	s_and_b32 s1, s73, s1
	s_and_b32 s2, s74, s2
	s_and_b32 s3, s71, s3
	s_max_u32 s6, s72, s6
	s_cmp_lt_i32 s12, 0
	v_or3_b32 v4, v4, v5, v6
	s_cselect_b32 s4, -1, 0
	v_cndmask_b32_e64 v5, 0, 0x100000, s5
	s_and_b32 s49, s4, exec_lo
	s_cselect_b32 s6, s6, s72
	s_add_i32 s45, s45, s46
	v_cndmask_b32_e64 v6, 0, 0x200000, s7
	s_add_i32 s44, s45, s44
	s_ashr_i32 s7, s12, 31
	s_add_i32 s5, s44, s43
	s_add_i32 s5, s5, s42
	v_or3_b32 v4, v4, v5, v6
	s_add_i32 s5, s5, s41
	v_cndmask_b32_e64 v5, 0, 0x400000, s8
	s_add_i32 s5, s5, s40
	v_cndmask_b32_e64 v6, 0, 0x800000, s9
	s_add_i32 s5, s5, s39
	s_add_i32 s5, s5, s38
	s_add_i32 s5, s5, s37
	v_or3_b32 v4, v4, v5, v6
	s_add_i32 s5, s5, s36
	v_cndmask_b32_e64 v5, 0, 0x1000000, s10
	s_add_i32 s5, s5, s35
	v_cndmask_b32_e64 v6, 0, 0x2000000, s47
	s_add_i32 s5, s5, s34
	s_add_i32 s5, s5, s33
	s_add_i32 s5, s5, s31
	v_or3_b32 v4, v4, v5, v6
	s_add_i32 s5, s5, s30
	v_cndmask_b32_e64 v6, 0, 0x8000000, s0
	s_add_i32 s5, s5, s29
	v_cndmask_b32_e64 v5, 0, 0x4000000, s48
	s_add_i32 s5, s5, s28
	s_add_i32 s5, s5, s25
	s_add_i32 s0, s5, s24
	v_or3_b32 v4, v4, v5, v6
	s_add_i32 s0, s0, s23
	v_cndmask_b32_e64 v5, 0, 0x10000000, s1
	s_add_i32 s0, s0, s22
	v_readlane_b32 s1, v3, 31
	s_add_i32 s0, s0, s21
	v_cndmask_b32_e64 v6, 0, 0x20000000, s2
	s_add_i32 s0, s0, s20
	s_add_i32 s0, s0, s19
	s_add_i32 s0, s0, s18
	v_or3_b32 v4, v4, v5, v6
	s_add_i32 s0, s0, s17
	v_cndmask_b32_e64 v5, 0, 2.0, s3
	s_add_i32 s0, s0, s16
	v_readlane_b32 s3, v0, 31
	s_add_i32 s2, s0, s15
	v_cmp_eq_u32_e64 s0, s1, v3
	v_bfe_u32 v3, v2, 3, 1
	v_bfe_u32 v2, v2, 2, 1
	s_add_i32 s1, s2, s14
	s_and_b32 s3, s7, s3
	s_add_i32 s5, s1, s13
	v_cmp_ne_u32_e64 s1, 0, v3
	v_cmp_ne_u32_e64 s2, 0, v2
	s_and_b32 s0, s4, s0
	s_add_i32 s3, s5, s3
	v_cndmask_b32_e64 v0, 0, 0x80000000, s0
	s_and_b32 s1, s1, vcc_lo
	s_and_b32 s2, s2, vcc_lo
	s_cmp_eq_u32 s1, s12
	v_mov_b32_e32 v6, s2
	s_cselect_b32 s0, -1, 0
	s_cmp_eq_u32 s1, 0
	v_cndmask_b32_e64 v2, 0, 1, s0
	s_cselect_b32 s0, 0, 2
	v_or3_b32 v0, v4, v5, v0
	v_mov_b32_e32 v4, s3
	v_mov_b32_e32 v5, s6
	v_or_b32_e32 v3, s0, v2
.LBB21_4:                               ; %_L__BB21_3
	s_or_b32 exec_lo, exec_lo, s11
	v_lshl_add_u32 v1, v1, 2, v1
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v2, 0
	v_add_nc_u32_e32 v7, 1, v1
	v_mov_b32_e32 v8, v2
	v_add_nc_u32_e32 v9, 2, v1
	v_mov_b32_e32 v10, v2
	v_lshlrev_b64 v[11:12], 2, v[1:2]
	v_add_nc_u32_e32 v13, 3, v1
	v_mov_b32_e32 v14, v2
	v_lshlrev_b64 v[7:8], 2, v[7:8]
	v_add_nc_u32_e32 v1, 4, v1
	v_lshlrev_b64 v[9:10], 2, v[9:10]
	v_add_co_u32 v11, vcc_lo, v11, s26
	v_lshlrev_b64 v[13:14], 2, v[13:14]
	v_add_co_ci_u32_e64 v12, null, s27, v12, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, s26
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_ci_u32_e64 v8, null, s27, v8, vcc_lo
	v_add_co_u32 v9, vcc_lo, v9, s26
	v_add_co_ci_u32_e64 v10, null, s27, v10, vcc_lo
	v_add_co_u32 v13, vcc_lo, v13, s26
	v_add_co_ci_u32_e64 v14, null, s27, v14, vcc_lo
	v_add_co_u32 v1, vcc_lo, v1, s26
	v_add_co_ci_u32_e64 v2, null, s27, v2, vcc_lo
	global_store_dword v[11:12], v0, off
	global_store_dword v[7:8], v4, off
	global_store_dword v[9:10], v6, off
	global_store_dword v[13:14], v3, off
	global_store_dword v[1:2], v5, off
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
; codeLenInByte = 6576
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
                                        ; implicit-def: $vgpr5
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v4, v[3:4], off
	v_and_b32_e32 v3, 1, v0
	v_lshlrev_b32_e32 v0, 2, v0
	v_cmp_eq_u32_e32 vcc_lo, 1, v3
	v_and_b32_e32 v3, 0xf80, v0
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s0, exec_lo, s0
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
	s_andn2_saveexec_b32 s0, s0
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
	s_or_b32 exec_lo, exec_lo, s0
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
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
		.amdhsa_wavefront_size32 1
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
; VGPRBlocks: 0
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
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	s_mov_b32 s0, exec_lo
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
	v_xor_b32_e32 v6, 8, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_lshlrev_b32_e32 v5, 2, v5
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo
	ds_bpermute_b32 v5, v5, v3
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	ds_bpermute_b32 v5, v6, v3
	v_xor_b32_e32 v6, 4, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	ds_bpermute_b32 v5, v6, v3
	v_xor_b32_e32 v6, 2, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	ds_bpermute_b32 v5, v6, v3
	v_xor_b32_e32 v6, 1, v4
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_cndmask_b32_e32 v6, v4, v6, vcc_lo
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	ds_bpermute_b32 v5, v6, v3
	v_add_nc_u32_e32 v6, -1, v4
	v_cmp_gt_i32_e32 vcc_lo, 0, v6
	v_cndmask_b32_e32 v4, v6, v4, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
	v_lshlrev_b32_e32 v4, 2, v4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v5, v3
	v_and_b32_e32 v4, 0x7c, v4
	ds_bpermute_b32 v4, v4, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v0, 0, v4, vcc_lo
	v_xor_b32_e32 v3, v0, v3
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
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
.Lfunc_end23:
	.size	k_div_join, .Lfunc_end23-k_div_join
                                        ; -- End function
	.set k_div_join.num_vgpr, 7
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
; codeLenInByte = 392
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
	v_cmp_eq_u32_e64 s0, 31, v0
	global_load_dword v4, v[3:4], off
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_nc_u32_e32 v6, 1, v3
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	v_cndmask_b32_e32 v3, v3, v6, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v3
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v5, 9, v4
	v_mul_hi_u32 v7, 0xaaaaaaab, v5
	v_lshrrev_b32_e32 v6, 2, v7
	v_mad_i32_i24 v5, v6, -6, v5
	v_and_b32_e32 v6, 0x7c, v3
	s_branch .LBB24_2
	.p2align	6
.LBB24_1:                               ; %Flow
                                        ;   in Loop: Header=BB24_2 Depth=1
	s_andn2_b32 vcc_lo, exec_lo, s1
	s_cbranch_vccz .LBB24_4
.LBB24_2:                               ; %_L__BB24_1
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v0, v2
	v_mov_b32_e32 v3, v4
	s_mov_b32 s1, -1
                                        ; implicit-def: $vgpr4
	v_cmp_lt_u32_e32 vcc_lo, v0, v5
	s_cbranch_vccz .LBB24_1
; %bb.3:                                ; %_L__BB24_3
                                        ;   in Loop: Header=BB24_2 Depth=1
	v_mad_u64_u32 v[7:8], null, v3, 3, v[0:1]
	s_mov_b32 s1, 0
	v_cndmask_b32_e32 v2, v3, v7, vcc_lo
	ds_bpermute_b32 v4, v6, v2
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s0
	v_xor_b32_e32 v4, v4, v2
	v_add_nc_u32_e32 v2, 1, v0
	s_branch .LBB24_1
.LBB24_4:                               ; %k_div_loop_after1867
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
		.amdhsa_next_free_vgpr 9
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
	.set k_div_loop.num_vgpr, 9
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
; codeLenInByte = 316
; TotalNumSgprs: 10
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	.globl	k_block_reduce                  ; -- Begin function k_block_reduce
	.p2align	8
	.type	k_block_reduce,@function
k_block_reduce:                         ; @k_block_reduce
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v7, -1, 0
	v_add_nc_u32_e32 v6, 8, v7
	v_add_nc_u32_e32 v9, 4, v7
	v_add_nc_u32_e32 v10, 2, v7
	v_add_nc_u32_e32 v11, 1, v7
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s4, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[3:4], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	s_mov_b32 s0, exec_lo
	global_load_dword v1, v[3:4], off
	v_add_nc_u32_e32 v4, 16, v7
	v_cmp_gt_i32_e32 vcc_lo, 32, v4
	v_cndmask_b32_e32 v4, v7, v4, vcc_lo
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 0x3ff, v1
	v_cvt_f32_u32_e32 v3, v3
	v_fmaak_f32 v5, 0.5, v3, 0xc2c80000
	v_lshlrev_b32_e32 v3, 2, v4
	v_and_b32_e32 v4, 0x7fffffff, v5
	v_and_b32_e32 v3, 0x7c, v3
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v4
	ds_bpermute_b32 v8, v3, v1
	v_cndmask_b32_e32 v4, 0x7fffffff, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v6
	ds_bpermute_b32 v5, v3, v4
	v_cndmask_b32_e32 v6, v7, v6, vcc_lo
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v8, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v5, v5, v4
	v_lshlrev_b32_e32 v4, 2, v6
	v_and_b32_e32 v6, 0x7fffffff, v5
	v_and_b32_e32 v4, 0x7c, v4
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v6
	v_cndmask_b32_e32 v5, 0x7fffffff, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v9
	ds_bpermute_b32 v6, v4, v5
	v_cndmask_b32_e32 v9, v7, v9, vcc_lo
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v6, v5
	v_lshlrev_b32_e32 v5, 2, v9
	ds_bpermute_b32 v9, v4, v1
	v_and_b32_e32 v8, 0x7fffffff, v6
	v_and_b32_e32 v5, 0x7c, v5
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_cndmask_b32_e32 v6, 0x7fffffff, v6, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v10
	ds_bpermute_b32 v8, v5, v6
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v9, v1
	v_cndmask_b32_e32 v9, v7, v10, vcc_lo
	ds_bpermute_b32 v10, v5, v1
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v8, v8, v6
	v_lshlrev_b32_e32 v6, 2, v9
	v_and_b32_e32 v9, 0x7fffffff, v8
	v_and_b32_e32 v6, 0x7c, v6
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v1, v10, v1
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v9
	ds_bpermute_b32 v10, v6, v1
	v_cndmask_b32_e32 v8, 0x7fffffff, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 32, v11
	ds_bpermute_b32 v9, v6, v8
	v_cndmask_b32_e32 v7, v7, v11, vcc_lo
	v_lshlrev_b32_e32 v7, 2, v7
	v_and_b32_e32 v7, 0x7c, v7
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v1, v10, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v9, v8
	v_and_b32_e32 v9, 0x7fffffff, v8
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v9
	ds_bpermute_b32 v9, v7, v1
	v_cndmask_b32_e32 v10, 0x7fffffff, v8, vcc_lo
	v_and_b32_e32 v8, 31, v0
	ds_bpermute_b32 v11, v7, v10
	v_cmpx_eq_u32_e32 0, v8
	s_cbranch_execz .LBB25_2
; %bb.1:                                ; %k_block_reduce_after1947
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v10, v11, v10
	v_lshrrev_b32_e32 v12, 3, v0
	v_add_nc_u32_e32 v1, v9, v1
	v_and_b32_e32 v11, 0x7fffffff, v10
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v11
	v_cndmask_b32_e32 v10, 0x7fffffff, v10, vcc_lo
	ds_write2_b32 v12, v10, v1 offset1:32
.LBB25_2:                               ; %_L__BB25_2
	s_or_b32 exec_lo, exec_lo, s0
	s_add_i32 s4, s4, 31
	v_mov_b32_e32 v1, 0
	s_lshr_b32 s0, s4, 5
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_u32_e32 vcc_lo, s0, v0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s0, vcc_lo
; %bb.3:                                ; %k_block_reduce_after1964
	v_lshlrev_b32_e32 v1, 2, v8
	ds_read2_b32 v[1:2], v1 offset1:32
; %bb.4:                                ; %_L__BB25_4
	s_or_b32 exec_lo, exec_lo, s0
	s_mov_b32 s0, exec_lo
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
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc_lo
	ds_bpermute_b32 v8, v4, v1
	ds_bpermute_b32 v4, v4, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v8, v1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v4, v2
	v_and_b32_e32 v8, 0x7fffffff, v1
	ds_bpermute_b32 v4, v5, v2
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v8
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc_lo
	ds_bpermute_b32 v3, v5, v1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v4, v2
	ds_bpermute_b32 v4, v6, v2
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v3
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v2, v4, v2
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc_lo
	ds_bpermute_b32 v4, v7, v2
	ds_bpermute_b32 v3, v6, v1
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v2, v4, v2
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v3
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc_lo
	ds_bpermute_b32 v3, v7, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v3, v1
	v_and_b32_e32 v3, 0x7fffffff, v1
	v_cmp_gt_u32_e32 vcc_lo, 0x7f800001, v3
	v_cndmask_b32_e32 v1, 0x7fffffff, v1, vcc_lo
.LBB25_6:                               ; %_L__BB25_6
	s_or_b32 exec_lo, exec_lo, s0
	s_mov_b32 s1, 0
	s_mov_b32 s0, exec_lo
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
; codeLenInByte = 968
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 256 bytes/workgroup (compile time only)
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
	.globl	k_block_scan                    ; -- Begin function k_block_scan
	.p2align	8
	.type	k_block_scan,@function
k_block_scan:                           ; @k_block_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v7, -1, 0
	v_and_b32_e32 v9, 31, v0
	v_add_nc_u32_e32 v6, -2, v7
	v_cmp_gt_u32_e64 s3, 16, v9
	v_cmp_eq_u32_e64 s4, 31, v9
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[1:2], null, s6, s0, v[0:1]
	v_mov_b32_e32 v2, 0
	v_lshlrev_b64 v[1:2], 2, v[1:2]
	v_add_co_u32 v3, vcc_lo, v1, s8
	v_add_co_ci_u32_e64 v4, null, s9, v2, vcc_lo
	global_load_dword v5, v[3:4], off
	v_add_nc_u32_e32 v3, -1, v7
	v_cmp_gt_i32_e32 vcc_lo, 0, v3
	v_cndmask_b32_e32 v3, v3, v7, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v6
	v_lshlrev_b32_e32 v3, 2, v3
	v_cndmask_b32_e32 v6, v6, v7, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v9
	v_and_b32_e32 v3, 0x7c, v3
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v4, v3, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v8, v4, 0, vcc_lo
	v_and_b32_e32 v4, 0x7c, v6
	v_add_nc_u32_e32 v6, v8, v5
	v_add_nc_u32_e32 v8, -4, v7
	ds_bpermute_b32 v5, v4, v6
	v_cmp_gt_i32_e64 s0, 0, v8
	v_cndmask_b32_e64 v8, v8, v7, s0
	v_cmp_gt_u32_e64 s0, 2, v9
	v_lshlrev_b32_e32 v8, 2, v8
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v10, v5, 0, s0
	v_and_b32_e32 v5, 0x7c, v8
	v_add_nc_u32_e32 v8, v10, v6
	v_add_nc_u32_e32 v10, -8, v7
	ds_bpermute_b32 v6, v5, v8
	v_cmp_gt_i32_e64 s1, 0, v10
	v_cndmask_b32_e64 v10, v10, v7, s1
	v_cmp_gt_u32_e64 s1, 4, v9
	v_lshlrev_b32_e32 v10, 2, v10
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v6, 0, s1
	v_and_b32_e32 v6, 0x7c, v10
	v_add_nc_u32_e32 v10, v11, v8
	v_add_nc_u32_e32 v11, -16, v7
	ds_bpermute_b32 v8, v6, v10
	v_cmp_gt_i32_e64 s2, 0, v11
	v_cndmask_b32_e64 v7, v11, v7, s2
	v_cmp_gt_u32_e64 s2, 8, v9
	v_lshlrev_b32_e32 v7, 2, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v11, v8, 0, s2
	v_and_b32_e32 v8, 0x7c, v7
	v_add_nc_u32_e32 v7, v11, v10
	v_lshrrev_b32_e32 v11, 3, v0
	ds_bpermute_b32 v10, v8, v7
	v_and_b32_e32 v9, 0x7c, v11
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v10, v10, 0, s3
	v_add_nc_u32_e32 v7, v10, v7
	s_and_saveexec_b32 s5, s4
; %bb.1:                                ; %k_block_scan_after2089
	ds_write_b32 v9, v7
; %bb.2:                                ; %_L__BB26_2
	s_or_b32 exec_lo, exec_lo, s5
	s_mov_b32 s5, exec_lo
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
	v_cndmask_b32_e64 v3, v3, 0, vcc_lo
	v_add_nc_u32_e32 v3, v3, v10
	ds_bpermute_b32 v4, v4, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s0
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v5, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s1
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v6, v3
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s2
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v8, v3
	v_sub_nc_u32_e32 v3, v3, v10
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s3
	v_add_nc_u32_e32 v3, v3, v4
	ds_write_b32 v0, v3
.LBB26_4:                               ; %_L__BB26_4
	s_or_b32 exec_lo, exec_lo, s5
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	ds_read_b32 v0, v9
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, v0, v7
	v_add_co_u32 v0, vcc_lo, v1, s10
	v_add_co_ci_u32_e64 v1, null, s11, v2, vcc_lo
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
.Lfunc_end26:
	.size	k_block_scan, .Lfunc_end26-k_block_scan
                                        ; -- End function
	.set k_block_scan.num_vgpr, 12
	.set k_block_scan.num_agpr, 0
	.set k_block_scan.numbered_sgpr, 12
	.set k_block_scan.num_named_barrier, 0
	.set k_block_scan.private_seg_size, 0
	.set k_block_scan.uses_vcc, 1
	.set k_block_scan.uses_flat_scratch, 0
	.set k_block_scan.has_dyn_sized_stack, 0
	.set k_block_scan.has_recursion, 0
	.set k_block_scan.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 668
; TotalNumSgprs: 14
; NumVgprs: 12
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 128 bytes/workgroup (compile time only)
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
	.globl	k_shfl_half                     ; -- Begin function k_shfl_half
	.p2align	8
	.type	k_shfl_half,@function
k_shfl_half:                            ; @k_shfl_half
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dword s7, s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v7, -1, 0
	v_and_b32_e32 v4, 16, v7
	v_xor_b32_e32 v3, 5, v7
	s_waitcnt lgkmcnt(0)
	s_and_b32 s4, s7, 0xffff
	v_mad_u64_u32 v[5:6], null, s6, s4, v[0:1]
	v_mov_b32_e32 v6, 0
	v_and_b32_e32 v0, 16, v0
	v_lshlrev_b64 v[1:2], 2, v[5:6]
	v_add_co_u32 v1, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc_lo
	s_mov_b32 s0, exec_lo
	global_load_dword v6, v[1:2], off
	v_add_nc_u32_e32 v1, 1, v7
	v_or_b32_e32 v2, 15, v4
	v_cmp_gt_i32_e32 vcc_lo, v1, v2
	v_cndmask_b32_e32 v1, v1, v7, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, v3, v2
	v_lshlrev_b32_e32 v1, 2, v1
	v_cndmask_b32_e32 v2, v3, v7, vcc_lo
	v_lshlrev_b32_e32 v3, 2, v4
	v_and_b32_e32 v1, 0x7c, v1
	v_lshlrev_b32_e32 v2, 2, v2
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v1, v1, v6
	ds_bpermute_b32 v2, v2, v6
	ds_bpermute_b32 v3, v3, v6 offset:12
	v_cmpx_ne_u32_e32 0, v0
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB27_2
; %bb.1:                                ; %_L__BB27_1
	v_add_nc_u32_e32 v0, -2, v7
	v_cmp_lt_i32_e32 vcc_lo, v0, v4
	v_cndmask_b32_e32 v0, v0, v7, vcc_lo
                                        ; implicit-def: $vgpr7
	v_lshlrev_b32_e32 v0, 2, v0
	v_and_b32_e32 v0, 0x7c, v0
	ds_bpermute_b32 v4, v0, v6
                                        ; implicit-def: $vgpr6
.LBB27_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB27_4
; %bb.3:                                ; %_L__BB27_2
	v_xor_b32_e32 v0, 1, v7
	v_cmp_gt_i32_e32 vcc_lo, 32, v0
	v_cndmask_b32_e32 v0, v7, v0, vcc_lo
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v4, v0, v6
.LBB27_4:                               ; %_L__BB27_3
	s_or_b32 exec_lo, exec_lo, s0
	v_lshlrev_b32_e32 v5, 2, v5
	v_mov_b32_e32 v6, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v5, vcc_lo, v5, s2
	v_add_co_ci_u32_e64 v6, null, s3, v6, vcc_lo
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
.Lfunc_end27:
	.size	k_shfl_half, .Lfunc_end27-k_shfl_half
                                        ; -- End function
	.set k_shfl_half.num_vgpr, 8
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
; codeLenInByte = 304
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
	.globl	k_lin_scan                      ; -- Begin function k_lin_scan
	.p2align	8
	.type	k_lin_scan,@function
k_lin_scan:                             ; @k_lin_scan
; %bb.0:                                ; %entry
	s_clause 0x1
	s_load_dwordx2 s[8:9], s[4:5], 0x24
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mbcnt_lo_u32_b32 v8, -1, 0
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
	v_add_co_u32 v3, vcc_lo, v3, s0
	v_add_co_ci_u32_e64 v4, null, s1, v4, vcc_lo
	global_load_dword v7, v[3:4], off
	v_sub_co_u32 v3, s0, v8, 1
	v_sub_co_u32 v4, s1, v8, 2
	v_cmp_gt_i32_e32 vcc_lo, 0, v3
	v_cndmask_b32_e32 v3, v3, v8, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v4
	v_lshlrev_b32_e32 v3, 2, v3
	v_cndmask_b32_e32 v4, v4, v8, vcc_lo
	v_and_b32_e32 v3, 0x7c, v3
	v_lshlrev_b32_e32 v4, 2, v4
	v_and_b32_e32 v4, 0x7c, v4
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v3, v3, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v3, v3, 0, s0
	v_sub_co_u32 v5, s0, v8, 4
	v_add_nc_u32_e32 v3, v3, v7
	v_cmp_gt_i32_e32 vcc_lo, 0, v5
	v_and_b32_e32 v7, 1, v7
	ds_bpermute_b32 v4, v4, v3
	v_cndmask_b32_e32 v5, v5, v8, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v5
	v_and_b32_e32 v5, 0x7c, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s1
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v5, v3
	v_sub_co_u32 v5, s1, v8, 8
	v_cmp_gt_i32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e32 v5, v5, v8, vcc_lo
	v_lshlrev_b32_e32 v5, 2, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s0
	v_and_b32_e32 v5, 0x7c, v5
	v_add_nc_u32_e32 v3, v4, v3
	ds_bpermute_b32 v4, v5, v3
	v_sub_co_u32 v5, s4, v8, 16
	v_cmp_gt_i32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e32 v5, v5, v8, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, v0, v8
	v_lshlrev_b32_e32 v5, 2, v5
	v_cndmask_b32_e64 v8, 0, 1, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v4, v4, 0, s1
	v_and_b32_e32 v5, 0x7c, v5
	v_add_nc_u32_e32 v9, v4, v3
	v_mov_b32_e32 v4, v2
	v_add_nc_u32_e32 v3, 1, v1
	ds_bpermute_b32 v10, v5, v9
	v_lshlrev_b64 v[5:6], 2, v[1:2]
	v_add_nc_u32_e32 v1, 2, v1
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	v_add_co_u32 v5, s0, v5, s2
	v_add_co_ci_u32_e64 v6, null, s3, v6, s0
	s_and_b32 s0, vcc_lo, exec_lo
	v_add_co_u32 v2, vcc_lo, v3, s2
	v_add_co_ci_u32_e64 v3, null, s3, v4, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, s2
	v_mov_b32_e32 v4, s0
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e64 v7, v10, 0, s4
	v_add_co_ci_u32_e64 v1, null, s3, v1, vcc_lo
	v_add_nc_u32_e32 v7, v7, v9
	global_store_dword v[5:6], v7, off
	global_store_dword v[2:3], v4, off
	global_store_dword v[0:1], v8, off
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
		.amdhsa_next_free_vgpr 11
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
	.set k_lin_scan.num_vgpr, 11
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
; codeLenInByte = 536
; TotalNumSgprs: 12
; NumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 12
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
	.globl	k_div_warp                      ; -- Begin function k_div_warp
	.p2align	8
	.type	k_div_warp,@function
k_div_warp:                             ; @k_div_warp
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
	v_add_co_u32 v3, vcc_lo, v1, s0
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo
	global_load_dword v3, v[3:4], off
	v_and_b32_e32 v4, 32, v0
	v_cmp_ne_u32_e32 vcc_lo, 0, v4
	v_mbcnt_lo_u32_b32 v4, -1, 0
	s_and_saveexec_b32 s0, vcc_lo
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB29_2
; %bb.1:                                ; %_L__BB29_1
	v_add_nc_u32_e32 v5, -1, v4
	v_add_nc_u32_e32 v6, -2, v4
	v_and_b32_e32 v0, 31, v0
	v_add_nc_u32_e32 v7, -4, v4
	v_cmp_gt_i32_e32 vcc_lo, 0, v5
	v_cndmask_b32_e32 v5, v5, v4, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v6
	v_lshlrev_b32_e32 v5, 2, v5
	v_cndmask_b32_e32 v6, v6, v4, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v0
	v_and_b32_e32 v5, 0x7c, v5
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v5, v5, v3
	v_and_b32_e32 v6, 0x7c, v6
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v5, 0, v5, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v7
	v_add_nc_u32_e32 v5, v5, v3
	v_cndmask_b32_e32 v7, v7, v4, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, 1, v0
	v_and_b32_e32 v3, 1, v3
	ds_bpermute_b32 v6, v6, v5
	v_lshlrev_b32_e32 v7, 2, v7
	v_and_b32_e32 v7, 0x7c, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v6, 0, v6, vcc_lo
	v_add_nc_u32_e32 v5, v6, v5
	ds_bpermute_b32 v6, v7, v5
	v_add_nc_u32_e32 v7, -8, v4
	v_cmp_gt_i32_e32 vcc_lo, 0, v7
	v_cndmask_b32_e32 v7, v7, v4, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, 3, v0
	v_lshlrev_b32_e32 v7, 2, v7
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v6, 0, v6, vcc_lo
	v_and_b32_e32 v7, 0x7c, v7
	v_add_nc_u32_e32 v5, v6, v5
	ds_bpermute_b32 v6, v7, v5
	v_add_nc_u32_e32 v7, -16, v4
	v_cmp_gt_i32_e32 vcc_lo, 0, v7
	v_cndmask_b32_e32 v4, v7, v4, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, 7, v0
	v_lshlrev_b32_e32 v4, 2, v4
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v6, 0, v6, vcc_lo
	v_and_b32_e32 v4, 0x7c, v4
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_add_nc_u32_e32 v5, v6, v5
	ds_bpermute_b32 v4, v4, v5
	s_waitcnt lgkmcnt(0)
	v_cndmask_b32_e32 v0, 0, v4, vcc_lo
	v_cmp_ne_u32_e32 vcc_lo, 0, v3
                                        ; implicit-def: $vgpr4
                                        ; implicit-def: $vgpr3
	v_add_nc_u32_e32 v0, v0, v5
	v_xor_b32_e32 v5, vcc_lo, v0
.LBB29_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB29_4
; %bb.3:                                ; %_L__BB29_2
	v_xor_b32_e32 v0, 16, v4
	s_waitcnt vmcnt(0)
	v_readlane_b32 s4, v3, 0
	v_readlane_b32 s6, v3, 1
	s_bfe_i32 s5, exec_lo, 0x10000
	s_and_b32 s7, exec_lo, 2
	v_cmp_gt_i32_e32 vcc_lo, 32, v0
	s_and_b32 s4, s5, s4
	s_bcnt1_i32_b32 s1, exec_lo
	v_readlane_b32 s8, v3, 2
	s_max_u32 s6, s4, s6
	v_cndmask_b32_e32 v0, v4, v0, vcc_lo
	s_cmp_eq_u32 s7, 0
	v_xor_b32_e32 v5, 8, v4
	s_cselect_b32 s4, s4, s6
	s_and_b32 s6, exec_lo, 4
	v_lshlrev_b32_e32 v0, 2, v0
	v_readlane_b32 s9, v3, 3
	s_max_u32 s8, s4, s8
	s_cmp_eq_u32 s6, 0
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	ds_bpermute_b32 v0, v0, v3
	s_cselect_b32 s4, s4, s8
	s_and_b32 s6, exec_lo, 8
	v_readlane_b32 s10, v3, 4
	s_max_u32 s8, s4, s9
	s_cmp_eq_u32 s6, 0
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	s_cselect_b32 s4, s4, s8
	s_and_b32 s6, exec_lo, 16
	v_readlane_b32 s11, v3, 5
	s_max_u32 s8, s4, s10
	s_cmp_eq_u32 s6, 0
	v_lshlrev_b32_e32 v5, 2, v5
	s_cselect_b32 s4, s4, s8
	s_and_b32 s6, exec_lo, 32
	v_readlane_b32 s5, v3, 6
	s_max_u32 s8, s4, s11
	s_cmp_eq_u32 s6, 0
	v_readlane_b32 s7, v3, 7
	s_cselect_b32 s4, s4, s8
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v0, v3
	s_and_b32 s6, exec_lo, 64
	s_max_u32 s5, s4, s5
	s_cmp_eq_u32 s6, 0
	v_readlane_b32 s6, v3, 8
	ds_bpermute_b32 v5, v5, v0
	s_cselect_b32 s4, s4, s5
	s_and_b32 s5, exec_lo, 0x80
	s_max_u32 s7, s4, s7
	s_cmp_eq_u32 s5, 0
	v_readlane_b32 s5, v3, 9
	s_cselect_b32 s4, s4, s7
	s_and_b32 s7, exec_lo, 0x100
	s_max_u32 s6, s4, s6
	s_cmp_eq_u32 s7, 0
	v_readlane_b32 s7, v3, 10
	s_cselect_b32 s4, s4, s6
	s_and_b32 s6, exec_lo, 0x200
	s_max_u32 s5, s4, s5
	s_cmp_eq_u32 s6, 0
	s_cselect_b32 s4, s4, s5
	s_and_b32 s5, exec_lo, 0x400
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 11
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v5, v0
	v_xor_b32_e32 v5, 4, v4
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x800
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	s_max_u32 s6, s4, s7
	s_cmp_eq_u32 s5, 0
	v_readlane_b32 s5, v3, 12
	s_cselect_b32 s4, s4, s6
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	s_and_b32 s6, exec_lo, 0x1000
	v_readlane_b32 s7, v3, 13
	s_max_u32 s5, s4, s5
	s_cmp_eq_u32 s6, 0
	v_lshlrev_b32_e32 v5, 2, v5
	s_cselect_b32 s4, s4, s5
	s_and_b32 s5, exec_lo, 0x2000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 14
	s_cmp_eq_u32 s5, 0
	ds_bpermute_b32 v5, v5, v0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x4000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 15
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x8000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 16
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x10000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 17
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x20000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 18
	s_cmp_eq_u32 s5, 0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v5, v0
	s_cselect_b32 s4, s4, s6
	v_xor_b32_e32 v5, 2, v4
	s_and_b32 s5, exec_lo, 0x40000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 19
	s_cmp_eq_u32 s5, 0
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x80000
	s_max_u32 s6, s4, s7
	s_cmp_eq_u32 s5, 0
	v_readlane_b32 s5, v3, 20
	v_cndmask_b32_e32 v5, v4, v5, vcc_lo
	s_cselect_b32 s4, s4, s6
	s_and_b32 s6, exec_lo, 0x100000
	v_readlane_b32 s7, v3, 21
	s_max_u32 s5, s4, s5
	s_cmp_eq_u32 s6, 0
	v_lshlrev_b32_e32 v5, 2, v5
	s_cselect_b32 s4, s4, s5
	s_and_b32 s5, exec_lo, 0x200000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 22
	s_cmp_eq_u32 s5, 0
	ds_bpermute_b32 v5, v5, v0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x400000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 23
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x800000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 24
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x1000000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 25
	s_cmp_eq_u32 s5, 0
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x2000000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 26
	s_cmp_eq_u32 s5, 0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v5, v0
	v_xor_b32_e32 v5, 1, v4
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x4000000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 27
	s_cmp_eq_u32 s5, 0
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	s_cselect_b32 s4, s4, s6
	s_and_b32 s5, exec_lo, 0x8000000
	s_max_u32 s6, s4, s7
	s_cmp_eq_u32 s5, 0
	v_readlane_b32 s5, v3, 28
	v_cndmask_b32_e32 v4, v4, v5, vcc_lo
	s_cselect_b32 s4, s4, s6
	s_and_b32 s6, exec_lo, 0x10000000
	v_readlane_b32 s7, v3, 29
	s_max_u32 s5, s4, s5
	s_cmp_eq_u32 s6, 0
	v_lshlrev_b32_e32 v4, 2, v4
	s_cselect_b32 s4, s4, s5
	s_and_b32 s5, exec_lo, 0x20000000
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 30
	s_cmp_eq_u32 s5, 0
	ds_bpermute_b32 v4, v4, v0
	s_cselect_b32 s4, s4, s6
	v_and_b32_e32 v5, 7, v3
	s_and_b32 s5, exec_lo, 2.0
	s_max_u32 s6, s4, s7
	v_readlane_b32 s7, v3, 31
	s_cmp_eq_u32 s5, 0
	v_cmp_eq_u32_e32 vcc_lo, 0, v5
	s_cselect_b32 s4, s4, s6
	s_max_u32 s5, s4, s7
	s_cmp_lt_i32 exec_lo, 0
	s_cselect_b32 s4, s5, s4
	s_cmp_lg_u32 vcc_lo, 0
	s_cselect_b32 s5, -1, 0
	s_cmp_lg_u32 s5, 0
	s_addc_u32 s1, s1, s4
	s_waitcnt lgkmcnt(0)
	v_add3_u32 v5, v4, v0, s1
.LBB29_4:                               ; %_L__BB29_3
	s_or_b32 exec_lo, exec_lo, s0
	v_readlane_b32 s0, v5, 31
	v_add_co_u32 v0, vcc_lo, v1, s2
	v_add_co_ci_u32_e64 v1, null, s3, v2, vcc_lo
	s_waitcnt vmcnt(0)
	v_add_nc_u32_e32 v3, s0, v5
	; wave barrier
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
		.amdhsa_next_free_vgpr 8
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
	.set k_div_warp.num_vgpr, 8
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
; codeLenInByte = 1468
; TotalNumSgprs: 14
; NumVgprs: 8
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 14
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
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB30_2
; %bb.1:                                ; %_L__BB30_1
	v_mbcnt_lo_u32_b32 v0, -1, 0
	v_xor_b32_e32 v3, 1, v0
	v_cmp_gt_i32_e32 vcc_lo, 32, v3
	v_cndmask_b32_e32 v0, v0, v3, vcc_lo
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4
                                        ; implicit-def: $vgpr4
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v3, 7, v0
                                        ; implicit-def: $vgpr0
.LBB30_2:                               ; %Flow
	s_andn2_saveexec_b32 s0, s0
	s_cbranch_execz .LBB30_4
; %bb.3:                                ; %_L__BB30_2
	v_lshlrev_b32_e32 v0, 2, v0
	v_and_b32_e32 v0, 0x78, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v0, v0, v4 offset:4
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u32 v3, v0, 1, v0
.LBB30_4:                               ; %_L__BB30_3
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
; codeLenInByte = 216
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
    .sgpr_count:     13
    .sgpr_spill_count: 0
    .symbol:         k_shfl_sweep.kd
    .uses_dynamic_stack: false
    .vgpr_count:     66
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl_f32.kd
    .uses_dynamic_stack: false
    .vgpr_count:     9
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_warp_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     9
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_warp_butterfly.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_warp_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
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
    .vgpr_count:     10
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_a.kd
    .uses_dynamic_stack: false
    .vgpr_count:     6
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_b.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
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
    .vgpr_count:     6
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_c.kd
    .uses_dynamic_stack: false
    .vgpr_count:     5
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl64.kd
    .uses_dynamic_stack: false
    .vgpr_count:     16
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
    .sgpr_spill_count: 8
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
    .vgpr_count:     6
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_div_join.kd
    .uses_dynamic_stack: false
    .vgpr_count:     7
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
    .vgpr_count:     9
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_block_reduce.kd
    .uses_dynamic_stack: false
    .vgpr_count:     13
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
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         k_block_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     12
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
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         k_shfl_half.kd
    .uses_dynamic_stack: false
    .vgpr_count:     8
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
    .sgpr_count:     12
    .sgpr_spill_count: 0
    .symbol:         k_lin_scan.kd
    .uses_dynamic_stack: false
    .vgpr_count:     11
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
    .vgpr_count:     8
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
