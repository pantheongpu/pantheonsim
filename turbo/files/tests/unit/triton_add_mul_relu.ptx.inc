// PyTorch 2.14.1 inductor (Triton 3.8.0) for torch.relu(x + 2.0 * y) over 1,000,003 f32 elements, sm_86 PTX as Triton wrote it (the .loc
// lines and the debug sections removed). Made on the round 19 rig by docs/ptx-translator-data/gen_triton.py.
R"PTX(.version 8.8
.target sm_86
.address_size 64
.visible .entry triton_poi_fused_add_mul_relu_0(
	.param .u64 .ptr .global .align 1 triton_poi_fused_add_mul_relu_0_param_0,
	.param .u64 .ptr .global .align 1 triton_poi_fused_add_mul_relu_0_param_1,
	.param .u64 .ptr .global .align 1 triton_poi_fused_add_mul_relu_0_param_2,
	.param .u32 triton_poi_fused_add_mul_relu_0_param_3,
	.param .u64 .ptr .global .align 1 triton_poi_fused_add_mul_relu_0_param_4,
	.param .u64 .ptr .global .align 1 triton_poi_fused_add_mul_relu_0_param_5
)
.reqntid 128
{
	.reg .pred 	%p<9>;
	.reg .b32 	%r<46>;
	.reg .b64 	%rd<29>;
$L__func_begin0:
	ld.param.b64 	%rd25, [triton_poi_fused_add_mul_relu_0_param_0];
	ld.param.b64 	%rd26, [triton_poi_fused_add_mul_relu_0_param_1];
$L__tmp0:
	mov.u32 	%r25, %ctaid.x;
	shl.b32 	%r26, %r25, 10;
	ld.param.b64 	%rd27, [triton_poi_fused_add_mul_relu_0_param_2];
	mov.u32 	%r27, %tid.x;
	shl.b32 	%r28, %r27, 2;
	and.b32 	%r29, %r28, 508;
	or.b32 	%r30, %r29, %r26;
	or.b32 	%r31, %r30, 1;
	or.b32 	%r32, %r30, 2;
	or.b32 	%r33, %r30, 3;
	or.b32 	%r34, %r30, 512;
	or.b32 	%r35, %r30, 513;
	or.b32 	%r36, %r30, 514;
	or.b32 	%r37, %r30, 515;
	setp.lt.s32 	%p1, %r30, 1000003;
	setp.lt.s32 	%p2, %r31, 1000003;
	setp.lt.s32 	%p3, %r32, 1000003;
	setp.lt.s32 	%p4, %r33, 1000003;
	setp.lt.s32 	%p5, %r34, 1000003;
	setp.lt.s32 	%p6, %r35, 1000003;
	setp.lt.s32 	%p7, %r36, 1000003;
	setp.lt.s32 	%p8, %r37, 1000003;
	mul.wide.s32 	%rd28, %r30, 4;
	add.s64 	%rd1, %rd25, %rd28;
	add.s64 	%rd2, %rd1, 4;
	add.s64 	%rd3, %rd1, 8;
	add.s64 	%rd4, %rd1, 12;
	add.s64 	%rd5, %rd1, 2048;
	add.s64 	%rd6, %rd1, 2052;
	add.s64 	%rd7, %rd1, 2056;
	add.s64 	%rd8, %rd1, 2060;
	mov.u32 %r1, 0x0;
	@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
	mov.u32 %r2, 0x0;
	@%p2 ld.global.b32 { %r2 }, [ %rd2 + 0 ];
	mov.u32 %r3, 0x0;
	@%p3 ld.global.b32 { %r3 }, [ %rd3 + 0 ];
	mov.u32 %r4, 0x0;
	@%p4 ld.global.b32 { %r4 }, [ %rd4 + 0 ];
	mov.u32 %r5, 0x0;
	@%p5 ld.global.b32 { %r5 }, [ %rd5 + 0 ];
	mov.u32 %r6, 0x0;
	@%p6 ld.global.b32 { %r6 }, [ %rd6 + 0 ];
	mov.u32 %r7, 0x0;
	@%p7 ld.global.b32 { %r7 }, [ %rd7 + 0 ];
	mov.u32 %r8, 0x0;
	@%p8 ld.global.b32 { %r8 }, [ %rd8 + 0 ];
	add.s64 	%rd9, %rd26, %rd28;
	add.s64 	%rd10, %rd9, 4;
	add.s64 	%rd11, %rd9, 8;
	add.s64 	%rd12, %rd9, 12;
	add.s64 	%rd13, %rd9, 2048;
	add.s64 	%rd14, %rd9, 2052;
	add.s64 	%rd15, %rd9, 2056;
	add.s64 	%rd16, %rd9, 2060;
	mov.u32 %r9, 0x0;
	@%p1 ld.global.b32 { %r9 }, [ %rd9 + 0 ];
	mov.u32 %r10, 0x0;
	@%p2 ld.global.b32 { %r10 }, [ %rd10 + 0 ];
	mov.u32 %r11, 0x0;
	@%p3 ld.global.b32 { %r11 }, [ %rd11 + 0 ];
	mov.u32 %r12, 0x0;
	@%p4 ld.global.b32 { %r12 }, [ %rd12 + 0 ];
	mov.u32 %r13, 0x0;
	@%p5 ld.global.b32 { %r13 }, [ %rd13 + 0 ];
	mov.u32 %r14, 0x0;
	@%p6 ld.global.b32 { %r14 }, [ %rd14 + 0 ];
	mov.u32 %r15, 0x0;
	@%p7 ld.global.b32 { %r15 }, [ %rd15 + 0 ];
	mov.u32 %r16, 0x0;
	@%p8 ld.global.b32 { %r16 }, [ %rd16 + 0 ];
	fma.rn.f32 	%r38, %r9, 0f40000000, %r1;
	fma.rn.f32 	%r39, %r10, 0f40000000, %r2;
	fma.rn.f32 	%r40, %r11, 0f40000000, %r3;
	fma.rn.f32 	%r41, %r12, 0f40000000, %r4;
	fma.rn.f32 	%r42, %r13, 0f40000000, %r5;
	fma.rn.f32 	%r43, %r14, 0f40000000, %r6;
	fma.rn.f32 	%r44, %r15, 0f40000000, %r7;
	fma.rn.f32 	%r45, %r16, 0f40000000, %r8;
	max.NaN.f32 	%r17, %r38, 0f00000000;
	max.NaN.f32 	%r18, %r39, 0f00000000;
	max.NaN.f32 	%r19, %r40, 0f00000000;
	max.NaN.f32 	%r20, %r41, 0f00000000;
	max.NaN.f32 	%r21, %r42, 0f00000000;
	max.NaN.f32 	%r22, %r43, 0f00000000;
	max.NaN.f32 	%r23, %r44, 0f00000000;
	max.NaN.f32 	%r24, %r45, 0f00000000;
	add.s64 	%rd17, %rd27, %rd28;
	add.s64 	%rd18, %rd17, 4;
	add.s64 	%rd19, %rd17, 8;
	add.s64 	%rd20, %rd17, 12;
	add.s64 	%rd21, %rd17, 2048;
	add.s64 	%rd22, %rd17, 2052;
	add.s64 	%rd23, %rd17, 2056;
	add.s64 	%rd24, %rd17, 2060;
	@%p1 st.global.b32 [ %rd17 + 0 ], { %r17 };
	@%p2 st.global.b32 [ %rd18 + 0 ], { %r18 };
	@%p3 st.global.b32 [ %rd19 + 0 ], { %r19 };
	@%p4 st.global.b32 [ %rd20 + 0 ], { %r20 };
	@%p5 st.global.b32 [ %rd21 + 0 ], { %r21 };
	@%p6 st.global.b32 [ %rd22 + 0 ], { %r22 };
	@%p7 st.global.b32 [ %rd23 + 0 ], { %r23 };
	@%p8 st.global.b32 [ %rd24 + 0 ], { %r24 };
	ret;
$L__tmp1:
$L__func_end0:
}
)PTX"
