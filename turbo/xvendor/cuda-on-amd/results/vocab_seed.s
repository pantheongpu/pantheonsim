	.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
	.amdhsa_code_object_version 6
	.text
	.protected	_Z6k_shflPfPKf          ; -- Begin function _Z6k_shflPfPKf
	.globl	_Z6k_shflPfPKf
	.p2align	8
	.type	_Z6k_shflPfPKf,@function
_Z6k_shflPfPKf:                         ; @_Z6k_shflPfPKf
; %bb.0:
	s_load_dwordx4 s[4:7], s[4:5], 0x0
	v_lshlrev_b32_e32 v1, 2, v0
	v_mbcnt_lo_u32_b32 v3, -1, 0
	v_add_nc_u32_e32 v4, -2, v3
	v_cmp_ne_u32_e32 vcc_lo, 31, v3
	v_xor_b32_e32 v5, 4, v3
	v_and_b32_e32 v7, 15, v3
	v_add_co_ci_u32_e64 v6, null, 0, v3, vcc_lo
	v_cmp_gt_i32_e32 vcc_lo, 0, v4
	v_lshlrev_b32_e32 v6, 2, v6
	v_cndmask_b32_e32 v4, v4, v3, vcc_lo
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_cmp_gt_i32_e32 vcc_lo, 32, v5
	v_lshlrev_b32_e32 v4, 2, v4
	v_cndmask_b32_e32 v5, v3, v5, vcc_lo
	v_cmp_gt_u32_e32 vcc_lo, 13, v7
	v_lshlrev_b32_e32 v5, 2, v5
	v_cndmask_b32_e64 v7, 0, 3, vcc_lo
	v_add_lshl_u32 v3, v7, v3, 2
	v_mov_b32_e32 v7, 0
	ds_bpermute_b32 v0, v3, v0
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_i32_e32 v0, v0
	s_waitcnt vmcnt(0)
	ds_bpermute_b32 v6, v6, v2
	ds_bpermute_b32 v4, v4, v2
	ds_bpermute_b32 v5, v5, v2
	ds_bpermute_b32 v3, v7, v2 offset:28
	v_cmp_lt_f32_e32 vcc_lo, 0x40400000, v2
	v_cmp_lt_f32_e64 s0, 0x42c80000, v2
	s_cmp_eq_u32 s0, 0
	s_cselect_b32 s0, -1, 0
	s_waitcnt lgkmcnt(2)
	v_add_f32_e32 v4, v6, v4
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v4, v4, v5
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v3, v4, v3
	v_cvt_f32_ubyte0_e32 v4, vcc_lo
	v_cmp_le_f32_e32 vcc_lo, 0, v2
	v_cndmask_b32_e64 v2, 1.0, 0, s0
	v_add_f32_e32 v0, v3, v0
	s_cmp_eq_u32 vcc_lo, exec_lo
	s_cselect_b32 s0, -1, 0
	v_add_f32_e32 v0, v0, v4
	v_add_f32_e32 v0, v0, v2
	v_cndmask_b32_e64 v2, 0, 2.0, s0
	v_add_f32_e32 v0, v0, v2
	global_store_dword v1, v0, s[4:5]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z6k_shflPfPKf
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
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
.Lfunc_end0:
	.size	_Z6k_shflPfPKf, .Lfunc_end0-_Z6k_shflPfPKf
                                        ; -- End function
	.set _Z6k_shflPfPKf.num_vgpr, 8
	.set _Z6k_shflPfPKf.num_agpr, 0
	.set _Z6k_shflPfPKf.numbered_sgpr, 8
	.set _Z6k_shflPfPKf.num_named_barrier, 0
	.set _Z6k_shflPfPKf.private_seg_size, 0
	.set _Z6k_shflPfPKf.uses_vcc, 1
	.set _Z6k_shflPfPKf.uses_flat_scratch, 0
	.set _Z6k_shflPfPKf.has_dyn_sized_stack, 0
	.set _Z6k_shflPfPKf.has_recursion, 0
	.set _Z6k_shflPfPKf.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 272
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
	.protected	_Z5k_ldsPfPKfPKdPKsPKh  ; -- Begin function _Z5k_ldsPfPKfPKdPKsPKh
	.globl	_Z5k_ldsPfPKfPKdPKsPKh
	.p2align	8
	.type	_Z5k_ldsPfPKfPKdPKsPKh,@function
_Z5k_ldsPfPKfPKdPKsPKh:                 ; @_Z5k_ldsPfPKfPKdPKsPKh
; %bb.0:
	s_clause 0x1
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_load_dwordx2 s[0:1], s[4:5], 0x20
	v_lshlrev_b32_e32 v5, 2, v0
	v_lshlrev_b32_e32 v2, 1, v0
	v_lshlrev_b32_e32 v6, 3, v0
	s_waitcnt lgkmcnt(0)
	global_load_dword v1, v5, s[10:11]
	global_load_ushort v7, v2, s[14:15]
	global_load_ubyte v8, v0, s[0:1]
	v_add_co_u32 v3, s1, s10, v5
	v_cmp_gt_u32_e64 s0, 0x80, v0
	v_add_co_ci_u32_e64 v4, null, s11, 0, s1
	s_waitcnt vmcnt(2)
	ds_write_b32 v5, v1 offset:3072
	s_waitcnt vmcnt(1)
	ds_write_b16 v2, v7 offset:4096
	s_waitcnt vmcnt(0)
	ds_write_b8 v0, v8 offset:4608
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB1_2
; %bb.1:
	global_load_dwordx2 v[7:8], v6, s[12:13]
	global_load_dword v2, v[3:4], off offset:4
	s_waitcnt vmcnt(0)
	ds_write2st64_b64 v6, v[1:2], v[7:8] offset1:4
.LBB1_2:
	s_or_b32 exec_lo, exec_lo, s1
	v_cmp_gt_u32_e32 vcc_lo, 64, v0
	v_lshlrev_b32_e32 v7, 4, v0
	s_and_saveexec_b32 s1, vcc_lo
	s_cbranch_execz .LBB1_4
; %bb.3:
	global_load_dwordx3 v[2:4], v[3:4], off offset:4
	s_waitcnt vmcnt(0)
	ds_write_b128 v7, v[1:4] offset:1024
.LBB1_4:
	s_or_b32 exec_lo, exec_lo, s1
	v_add_nc_u32_e32 v1, 1, v0
	v_mov_b32_e32 v2, 2
	v_add_nc_u32_e32 v3, 3, v0
	v_add_nc_u32_e32 v4, 5, v0
	v_mov_b32_e32 v8, 1
	s_waitcnt lgkmcnt(0)
	v_lshlrev_b32_sdwa v9, v2, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
	v_lshlrev_b32_sdwa v2, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
	s_barrier
	v_lshlrev_b32_sdwa v3, v8, v4 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
	v_add_nc_u32_e32 v4, 7, v0
	buffer_gl0_inv
	ds_read_b32 v8, v9 offset:3072
	ds_read_b32 v2, v2 offset:3072
	ds_read_i16 v3, v3 offset:4096
	v_and_b32_e32 v4, 0xff, v4
	ds_read_u8 v4, v4 offset:4608
	s_waitcnt lgkmcnt(2)
	v_add_f32_e32 v2, v8, v2
	s_waitcnt lgkmcnt(1)
	v_cvt_f32_i32_e32 v3, v3
	v_add_f32_e32 v2, v2, v3
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_ubyte0_e32 v3, v4
	v_add_f32_e32 v2, v2, v3
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB1_6
; %bb.5:
	v_and_b32_e32 v3, 0x7f, v1
	v_lshlrev_b32_e32 v8, 3, v3
	ds_read_b64 v[3:4], v8 offset:2048
	ds_read_b32 v6, v6
	ds_read_b32 v8, v8 offset:4
	s_waitcnt lgkmcnt(2)
	v_cvt_f32_f64_e32 v3, v[3:4]
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v3, v8, v3
	v_add_f32_e32 v3, v3, v6
	v_add_f32_e32 v2, v2, v3
.LBB1_6:
	s_or_b32 exec_lo, exec_lo, s1
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB1_8
; %bb.7:
	v_and_b32_e32 v1, 63, v1
	v_lshlrev_b32_e32 v1, 4, v1
	ds_read_b32 v1, v1 offset:1036
	ds_read_b32 v3, v7 offset:1024
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v1, v1, v3
	v_add_f32_e32 v2, v2, v1
.LBB1_8:
	s_or_b32 exec_lo, exec_lo, s0
	v_and_b32_e32 v1, 15, v0
	v_xor_b32_e32 v3, 0xffc, v5
	v_mov_b32_e32 v4, 1.0
	s_barrier
	v_lshlrev_b32_e32 v1, 2, v1
	buffer_gl0_inv
	ds_write_b32 v3, v2
	s_mov_b32 s0, exec_lo
	ds_add_f32 v1, v4 offset:3072
	v_cmpx_eq_u32_e32 0, v0
; %bb.9:
	v_mov_b32_e32 v0, 0
	ds_write_b32 v0, v0 offset:4864
; %bb.10:
	s_or_b32 exec_lo, exec_lo, s0
	s_mov_b32 s0, exec_lo
	v_add_nc_u32_e32 v0, 0xc00, v5
	v_mbcnt_lo_u32_b32 v1, s0, 0
	s_mov_b32 s1, exec_lo
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	v_cmpx_eq_u32_e32 0, v1
; %bb.11:
	s_bcnt1_i32_b32 s0, s0
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v2, s0
	ds_add_u32 v1, v2 offset:4864
; %bb.12:
	s_or_b32 exec_lo, exec_lo, s1
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	ds_read_b32 v1, v1 offset:4864
	ds_read_b32 v0, v0
	s_waitcnt lgkmcnt(1)
	v_cvt_f32_i32_e32 v1, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	global_store_dword v5, v0, s[8:9]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5k_ldsPfPKfPKdPKsPKh
		.amdhsa_group_segment_fixed_size 4872
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 40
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
.Lfunc_end1:
	.size	_Z5k_ldsPfPKfPKdPKsPKh, .Lfunc_end1-_Z5k_ldsPfPKfPKdPKsPKh
                                        ; -- End function
	.set _Z5k_ldsPfPKfPKdPKsPKh.num_vgpr, 10
	.set _Z5k_ldsPfPKfPKdPKsPKh.num_agpr, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.numbered_sgpr, 16
	.set _Z5k_ldsPfPKfPKdPKsPKh.num_named_barrier, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.private_seg_size, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.uses_vcc, 1
	.set _Z5k_ldsPfPKfPKdPKsPKh.uses_flat_scratch, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.has_dyn_sized_stack, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.has_recursion, 0
	.set _Z5k_ldsPfPKfPKdPKsPKh.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 664
; TotalNumSgprs: 18
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 4872 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 18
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
	.protected	_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi ; -- Begin function _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
	.globl	_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
	.p2align	8
	.type	_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi,@function
_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi: ; @_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
; %bb.0:
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x7c
	s_load_dword s1, s[4:5], 0x68
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	s_mov_b32 s0, exec_lo
	v_cmpx_gt_i32_e64 s1, v0
	s_cbranch_execz .LBB2_31
; %bb.1:
	s_load_dwordx16 s[8:23], s[4:5], 0x0
	v_ashrrev_i32_e32 v1, 31, v0
	s_load_dwordx2 s[0:1], s[4:5], 0x60
	s_mov_b32 s24, exec_lo
	v_add_nc_u16 v14, 0xff9c, v0
	v_mbcnt_lo_u32_b32 v16, s24, 0
	v_lshlrev_b64 v[6:7], 4, v[0:1]
	v_lshlrev_b64 v[9:10], 3, v[0:1]
	v_mul_lo_u16 v15, v0, 3
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v2, vcc_lo, s18, v6
	v_add_co_ci_u32_e64 v3, null, s19, v7, vcc_lo
	v_add_co_u32 v11, vcc_lo, s16, v6
	v_add_co_ci_u32_e64 v12, null, s17, v7, vcc_lo
	global_load_dwordx4 v[2:5], v[2:3], off
	s_mov_b32 s16, 0
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v3
	v_add_co_u32 v3, vcc_lo, s22, v9
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v8, v2
	v_add_co_ci_u32_e64 v4, null, s23, v10, vcc_lo
	global_store_dwordx4 v[11:12], v[5:8], off
	global_load_dwordx2 v[3:4], v[3:4], off
	v_add_co_u32 v5, vcc_lo, s20, v9
	v_add_co_ci_u32_e64 v6, null, s21, v10, vcc_lo
	v_add_co_u32 v11, vcc_lo, s0, v9
	v_add_co_ci_u32_e64 v12, null, s1, v10, vcc_lo
	s_load_dwordx8 s[0:7], s[4:5], 0x40
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v7, v4
	v_mov_b32_e32 v8, v3
	v_fmac_f32_e32 v3, 2.0, v2
	global_store_dwordx2 v[5:6], v[7:8], off
	global_load_dwordx2 v[4:5], v[11:12], off
	v_lshlrev_b64 v[6:7], 2, v[0:1]
	v_lshlrev_b64 v[11:12], 1, v[0:1]
	v_add_co_u32 v6, vcc_lo, s8, v6
	v_add_co_ci_u32_e64 v7, null, s9, v7, vcc_lo
	v_add_co_u32 v8, vcc_lo, s10, v9
	v_add_co_ci_u32_e64 v9, null, s11, v10, vcc_lo
	v_add_co_u32 v10, vcc_lo, s12, v11
	v_add_co_ci_u32_e64 v11, null, s13, v12, vcc_lo
	v_add_co_u32 v12, vcc_lo, s14, v0
	v_add_co_ci_u32_e64 v13, null, s15, v1, vcc_lo
	s_mov_b32 s8, exec_lo
	s_waitcnt vmcnt(0)
	v_mul_f64 v[4:5], 0x40080000, v[4:5]
	global_store_dword v[6:7], v3, off
	global_store_short v[10:11], v14, off
	global_store_dwordx2 v[8:9], v[4:5], off
	global_store_byte v[12:13], v15, off
	v_cmpx_eq_u32_e32 0, v16
	s_cbranch_execz .LBB2_3
; %bb.2:
	s_bcnt1_i32_b32 s9, s24
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, s9
	s_waitcnt lgkmcnt(0)
	global_atomic_add v2, v3, s[0:1]
.LBB2_3:
	s_or_b32 exec_lo, exec_lo, s8
	s_waitcnt lgkmcnt(0)
	s_mov_b32 s0, exec_lo
.LBB2_4:                                ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s1, s0
	v_readlane_b32 s8, v0, s1
	s_lshl_b32 s1, 1, s1
	s_andn2_b32 s0, s0, s1
	s_max_u32 s16, s16, s8
	s_cmp_lg_u32 s0, 0
	s_cbranch_scc1 .LBB2_4
; %bb.5:
	v_mbcnt_lo_u32_b32 v2, exec_lo, 0
	s_mov_b32 s0, exec_lo
	v_cmpx_eq_u32_e32 0, v2
	s_xor_b32 s0, exec_lo, s0
	s_cbranch_execz .LBB2_7
; %bb.6:
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, s16
	global_atomic_umax v2, v3, s[2:3]
.LBB2_7:
	s_or_b32 exec_lo, exec_lo, s0
	s_mov_b32 s0, exec_lo
	s_mov_b32 s1, -1
.LBB2_8:                                ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s8, s0
	v_readlane_b32 s9, v0, s8
	s_lshl_b32 s8, 1, s8
	s_andn2_b32 s0, s0, s8
	s_min_u32 s1, s1, s9
	s_cmp_lg_u32 s0, 0
	s_cbranch_scc1 .LBB2_8
; %bb.9:
	v_mbcnt_lo_u32_b32 v2, exec_lo, 0
	s_mov_b32 s0, 0
	s_mov_b32 s8, exec_lo
	v_cmpx_eq_u32_e32 0, v2
	s_xor_b32 s8, exec_lo, s8
	s_cbranch_execz .LBB2_11
; %bb.10:
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, s1
	global_atomic_umin v2, v3, s[2:3] offset:4
.LBB2_11:
	s_or_b32 exec_lo, exec_lo, s8
	v_lshlrev_b32_e64 v2, v0, 1
	s_mov_b32 s1, exec_lo
.LBB2_12:                               ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s8, s1
	v_readlane_b32 s9, v2, s8
	s_lshl_b32 s8, 1, s8
	s_andn2_b32 s1, s1, s8
	s_or_b32 s0, s0, s9
	s_cmp_lg_u32 s1, 0
	s_cbranch_scc1 .LBB2_12
; %bb.13:
	v_mbcnt_lo_u32_b32 v3, exec_lo, 0
	s_mov_b32 s1, exec_lo
	v_cmpx_eq_u32_e32 0, v3
	s_xor_b32 s1, exec_lo, s1
	s_cbranch_execz .LBB2_15
; %bb.14:
	v_mov_b32_e32 v3, 0
	v_mov_b32_e32 v4, s0
	global_atomic_or v3, v4, s[2:3] offset:8
.LBB2_15:
	s_or_b32 exec_lo, exec_lo, s1
	v_not_b32_e32 v2, v2
	s_mov_b32 s0, exec_lo
	s_mov_b32 s1, -1
.LBB2_16:                               ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s8, s0
	v_readlane_b32 s9, v2, s8
	s_lshl_b32 s8, 1, s8
	s_andn2_b32 s0, s0, s8
	s_and_b32 s1, s1, s9
	s_cmp_lg_u32 s0, 0
	s_cbranch_scc1 .LBB2_16
; %bb.17:
	v_mbcnt_lo_u32_b32 v2, exec_lo, 0
	s_mov_b32 s0, 0
	s_mov_b32 s8, exec_lo
	v_cmpx_eq_u32_e32 0, v2
	s_xor_b32 s8, exec_lo, s8
	s_cbranch_execz .LBB2_19
; %bb.18:
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, s1
	global_atomic_and v2, v3, s[2:3] offset:12
.LBB2_19:
	s_or_b32 exec_lo, exec_lo, s8
	s_mov_b32 s1, exec_lo
.LBB2_20:                               ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s8, s1
	v_readlane_b32 s9, v0, s8
	s_lshl_b32 s8, 1, s8
	s_andn2_b32 s1, s1, s8
	s_xor_b32 s0, s0, s9
	s_cmp_lg_u32 s1, 0
	s_cbranch_scc1 .LBB2_20
; %bb.21:
	v_mbcnt_lo_u32_b32 v2, exec_lo, 0
	s_mov_b32 s1, exec_lo
	v_cmpx_eq_u32_e32 0, v2
	s_xor_b32 s1, exec_lo, s1
	s_cbranch_execz .LBB2_23
; %bb.22:
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, s0
	global_atomic_xor v2, v3, s[2:3] offset:16
.LBB2_23:
	s_or_b32 exec_lo, exec_lo, s1
	v_mov_b32_e32 v2, 0
	s_mov_b32 s8, exec_lo
	s_mov_b64 s[0:1], 0
	global_atomic_swap v2, v0, s[2:3] offset:20
.LBB2_24:                               ; =>This Inner Loop Header: Depth=1
	s_ff1_i32_b32 s9, s8
	v_readlane_b32 s10, v0, s9
	v_readlane_b32 s11, v1, s9
	s_add_u32 s0, s0, s10
	s_addc_u32 s1, s1, s11
	s_lshl_b32 s9, 1, s9
	s_andn2_b32 s8, s8, s9
	s_cmp_lg_u32 s8, 0
	s_cbranch_scc1 .LBB2_24
; %bb.25:
	v_mbcnt_lo_u32_b32 v1, exec_lo, 0
	s_mov_b32 s8, exec_lo
	v_cmpx_eq_u32_e32 0, v1
	s_xor_b32 s8, exec_lo, s8
	s_cbranch_execz .LBB2_27
; %bb.26:
	v_mov_b32_e32 v2, s1
	v_mov_b32_e32 v3, 0
	v_mov_b32_e32 v1, s0
	global_atomic_add_x2 v3, v[1:2], s[4:5]
.LBB2_27:
	s_or_b32 exec_lo, exec_lo, s8
	s_mov_b32 s1, exec_lo
	s_mov_b32 s0, exec_lo
	v_mbcnt_lo_u32_b32 v1, s1, 0
	v_cmpx_eq_u32_e32 0, v1
	s_cbranch_execz .LBB2_30
; %bb.28:
	v_mov_b32_e32 v3, 0
	s_bcnt1_i32_b32 s1, s1
	v_cvt_f32_ubyte0_e32 v1, s1
	s_mov_b32 s1, 0
	global_load_dword v2, v3, s[6:7]
	v_mul_f32_e32 v4, 0.5, v1
.LBB2_29:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v1, v2, v4
	global_atomic_cmpswap v1, v3, v[1:2], s[6:7] glc
	s_waitcnt vmcnt(0)
	v_cmp_eq_u32_e32 vcc_lo, v1, v2
	v_mov_b32_e32 v2, v1
	s_or_b32 s1, vcc_lo, s1
	s_andn2_b32 exec_lo, exec_lo, s1
	s_cbranch_execnz .LBB2_29
.LBB2_30:
	s_or_b32 exec_lo, exec_lo, s0
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v2, 7
	v_add_nc_u32_e32 v0, 1, v0
	s_clause 0x1
	global_atomic_inc v1, v2, s[2:3] offset:24
	global_atomic_cmpswap v1, v[0:1], s[2:3] offset:28
.LBB2_31:
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 368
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
		.amdhsa_next_free_vgpr 17
		.amdhsa_next_free_sgpr 25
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
	.size	_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi, .Lfunc_end2-_Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
                                        ; -- End function
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.num_vgpr, 17
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.num_agpr, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.numbered_sgpr, 25
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.num_named_barrier, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.private_seg_size, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.uses_vcc, 1
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.uses_flat_scratch, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.has_dyn_sized_stack, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.has_recursion, 0
	.set _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1136
; TotalNumSgprs: 27
; NumVgprs: 17
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 27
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
	.protected	_Z6k_pairPfPKf          ; -- Begin function _Z6k_pairPfPKf
	.globl	_Z6k_pairPfPKf
	.p2align	8
	.type	_Z6k_pairPfPKf,@function
_Z6k_pairPfPKf:                         ; @_Z6k_pairPfPKf
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_lshlrev_b32_e32 v7, 2, v0
	v_add_nc_u32_e32 v8, 1, v0
	v_add_nc_u32_e32 v0, 3, v0
	s_waitcnt lgkmcnt(0)
	s_clause 0x1
	global_load_dwordx4 v[1:4], v7, s[2:3]
	global_load_dword v5, v7, s[2:3] offset:256
	ds_read_b32 v6, v7 offset:4100
	v_and_b32_e32 v8, 63, v8
	v_or_b32_e32 v9, 0x1000, v7
	v_and_b32_e32 v0, 63, v0
	v_lshlrev_b32_e32 v8, 2, v8
	v_lshlrev_b32_e32 v0, 2, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, 1.0, v6
	s_waitcnt vmcnt(0)
	ds_write2st64_b32 v7, v1, v5 offset1:1
	ds_write2st64_b32 v7, v2, v3 offset0:8 offset1:10
	ds_write_b32 v7, v4 offset:3072
	ds_write2_b32 v9, v1, v6 offset1:1
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	ds_read2st64_b32 v[1:2], v8 offset1:1
	ds_read2st64_b32 v[3:4], v7 offset0:8 offset1:10
	ds_read2st64_b32 v[5:6], v7 offset0:12 offset1:16
	s_waitcnt lgkmcnt(2)
	v_add_f32_e32 v1, v1, v2
	ds_read_b32 v2, v7 offset:4104
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	v_add_f32_e32 v1, v1, v3
	v_add_f32_e32 v1, v1, v4
	v_add_f32_e32 v1, v1, v5
	v_add_f32_e32 v1, v1, v6
	v_add_f32_e32 v1, v1, v2
	v_add_nc_u32_e32 v2, 0x804, v7
	v_add_f32_e32 v3, 1.0, v1
	v_add_f32_e32 v4, v1, v1
	ds_write2st64_b32 v0, v1, v3 offset1:1
	ds_write2_b32 v2, v1, v4 offset1:1
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	ds_read2st64_b32 v[0:1], v7 offset1:1
	ds_read2_b32 v[2:3], v2 offset1:1
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v0, v0, v1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v2
	v_add_f32_e32 v0, v0, v3
	global_store_dword v7, v0, s[0:1]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z6k_pairPfPKf
		.amdhsa_group_segment_fixed_size 4360
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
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
		.amdhsa_next_free_sgpr 6
		.amdhsa_reserve_vcc 0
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
	.size	_Z6k_pairPfPKf, .Lfunc_end3-_Z6k_pairPfPKf
                                        ; -- End function
	.set _Z6k_pairPfPKf.num_vgpr, 10
	.set _Z6k_pairPfPKf.num_agpr, 0
	.set _Z6k_pairPfPKf.numbered_sgpr, 6
	.set _Z6k_pairPfPKf.num_named_barrier, 0
	.set _Z6k_pairPfPKf.private_seg_size, 0
	.set _Z6k_pairPfPKf.uses_vcc, 0
	.set _Z6k_pairPfPKf.uses_flat_scratch, 0
	.set _Z6k_pairPfPKf.has_dyn_sized_stack, 0
	.set _Z6k_pairPfPKf.has_recursion, 0
	.set _Z6k_pairPfPKf.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 308
; TotalNumSgprs: 6
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 4360 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 6
; NumVGPRsForWavesPerEU: 10
; Occupancy: 16
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.protected	_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i ; -- Begin function _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
	.globl	_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
	.p2align	8
	.type	_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i,@function
_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i: ; @_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
; %bb.0:
	s_clause 0x1
	s_load_dword s0, s[4:5], 0x24
	s_load_dword s1, s[4:5], 0x10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s0, 0xffff
	v_mad_u64_u32 v[0:1], null, s6, s0, v[0:1]
	s_mov_b32 s0, exec_lo
	v_cmpx_gt_i32_e64 s1, v0
	s_cbranch_execz .LBB4_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	v_mad_i64_i32 v[1:2], null, v0, 12, s[2:3]
	v_mad_i64_i32 v[4:5], null, v0, 12, s[0:1]
	global_load_dwordx3 v[1:3], v[1:2], off
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v0, v3
	global_store_dwordx3 v[4:5], v[0:2], off
.LBB4_2:
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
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
		.amdhsa_next_free_sgpr 7
		.amdhsa_reserve_vcc 0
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
	.size	_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i, .Lfunc_end4-_Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
                                        ; -- End function
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.num_vgpr, 6
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.num_agpr, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.numbered_sgpr, 7
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.num_named_barrier, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.private_seg_size, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.uses_vcc, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.uses_flat_scratch, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.has_dyn_sized_stack, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.has_recursion, 0
	.set _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 112
; TotalNumSgprs: 7
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 7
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
	.protected	_Z6k_flatPcPKci         ; -- Begin function _Z6k_flatPcPKci
	.globl	_Z6k_flatPcPKci
	.p2align	8
	.type	_Z6k_flatPcPKci,@function
_Z6k_flatPcPKci:                        ; @_Z6k_flatPcPKci
; %bb.0:
	s_mov_b64 s[6:7], src_shared_base
	s_clause 0x1
	s_load_dword s6, s[4:5], 0x10
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_add_nc_u32_e32 v1, 1, v0
	ds_write_b8 v0, v1
	v_and_b32_e32 v1, 63, v1
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_gl0_inv
	s_cmp_eq_u32 s6, 0
	s_cselect_b32 s2, s2, 0
	s_cselect_b32 s3, s3, s7
	s_cselect_b32 s5, s0, 0
	v_add_co_u32 v1, s2, s2, v1
	s_cselect_b32 s4, s1, s7
	v_add_co_ci_u32_e64 v2, null, s3, 0, s2
	v_add_co_u32 v3, s2, s5, v0
	v_add_co_ci_u32_e64 v4, null, s4, 0, s2
	flat_load_ubyte v1, v[1:2]
	flat_load_ubyte v2, v[3:4]
	s_waitcnt vmcnt(0) lgkmcnt(0)
	v_add_nc_u16 v1, v2, v1
	global_store_byte v0, v1, s[0:1]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z6k_flatPcPKci
		.amdhsa_group_segment_fixed_size 64
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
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
		.amdhsa_reserve_vcc 0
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
	.size	_Z6k_flatPcPKci, .Lfunc_end5-_Z6k_flatPcPKci
                                        ; -- End function
	.set _Z6k_flatPcPKci.num_vgpr, 5
	.set _Z6k_flatPcPKci.num_agpr, 0
	.set _Z6k_flatPcPKci.numbered_sgpr, 8
	.set _Z6k_flatPcPKci.num_named_barrier, 0
	.set _Z6k_flatPcPKci.private_seg_size, 0
	.set _Z6k_flatPcPKci.uses_vcc, 0
	.set _Z6k_flatPcPKci.uses_flat_scratch, 0
	.set _Z6k_flatPcPKci.has_dyn_sized_stack, 0
	.set _Z6k_flatPcPKci.has_recursion, 0
	.set _Z6k_flatPcPKci.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 148
; TotalNumSgprs: 8
; NumVgprs: 5
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 64 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 8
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
	.type	__hip_cuid_96f84f8ac4fecd12,@object ; @__hip_cuid_96f84f8ac4fecd12
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_96f84f8ac4fecd12
__hip_cuid_96f84f8ac4fecd12:
	.byte	0                               ; 0x0
	.size	__hip_cuid_96f84f8ac4fecd12, 1

	.ident	"AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.0 26014 7b800a19466229b8479a78de19143dc33c3ab9b5)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_96f84f8ac4fecd12
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z6k_shflPfPKf
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z6k_shflPfPKf.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     8
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 4872
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z5k_ldsPfPKfPKdPKsPKh
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         _Z5k_ldsPfPKfPKdPKsPKh.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         64
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         72
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         80
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         88
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         96
        .size:           8
        .value_kind:     global_buffer
      - .offset:         104
        .size:           4
        .value_kind:     by_value
      - .offset:         112
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         116
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         120
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         124
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         126
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         128
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         130
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         132
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         134
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         152
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         160
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         168
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         176
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 368
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi
    .private_segment_fixed_size: 0
    .sgpr_count:     27
    .sgpr_spill_count: 0
    .symbol:         _Z6k_globPfPdPsPhP15HIP_vector_typeIfLj4EEPKS4_PS3_IfLj2EEPKS8_PiPjPyS_PKdi.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     17
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 4360
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z6k_pairPfPKf
    .private_segment_fixed_size: 0
    .sgpr_count:     6
    .sgpr_spill_count: 0
    .symbol:         _Z6k_pairPfPKf.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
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
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i
    .private_segment_fixed_size: 0
    .sgpr_count:     7
    .sgpr_spill_count: 0
    .symbol:         _Z4k_f3P15HIP_vector_typeIfLj3EEPKS0_i.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 64
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z6k_flatPcPKci
    .private_segment_fixed_size: 0
    .sgpr_count:     8
    .sgpr_spill_count: 0
    .symbol:         _Z6k_flatPcPKci.kd
    .uniform_work_group_size: 1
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
