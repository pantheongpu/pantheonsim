R"PTX(.version 9.0
.target sm_120
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<85>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r83, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 1;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 5;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 3;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 30;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 2;
cvt.u64.u32 %rd20, %r83;
mul.lo.s32 %r7, %r6, %r33;
shr.u32 %r34, %r21, 31;
add.s32 %r35, %r21, %r34;
shr.s32 %r36, %r35, 1;
mul.lo.s32 %r8, %r7, %r36;
mul.lo.s32 %r37, %r8, %r22;
cvt.s64.s32 %rd2, %r37;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB25_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB25_3;
$L__BB25_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB25_3:
cvt.u32.u64 %r84, %rd36;
add.s32 %r41, %r83, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB25_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB25_6;
$L__BB25_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB25_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r84, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB25_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB25_8:
rem.s32 %r47, %r84, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r84, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB25_22;
div.s32 %r12, %r84, %r8;
neg.s32 %r51, %r36;
mul.lo.s32 %r52, %r7, %r51;
mad.lo.s32 %r53, %r52, %r12, %r84;
div.s32 %r13, %r53, %r7;
mul.lo.s32 %r54, %r13, %r7;
sub.s32 %r55, %r53, %r54;
div.s32 %r14, %r55, %r6;
shl.b32 %r56, %r14, 2;
add.s32 %r57, %r56, %r2;
setp.ge.s32 %p11, %r57, %r20;
@%p11 bra $L__BB25_22;
mov.u32 %r58, %tid.x;
mul.lo.s32 %r59, %r20, %r12;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r14, 8;
shl.b32 %r62, %r13, 7;
mad.lo.s32 %r63, %r21, %r2, %r3;
shl.b32 %r64, %r63, 6;
add.s32 %r65, %r60, %r61;
or.b32 %r66, %r64, %r58;
add.s32 %r67, %r66, %r62;
mad.lo.s32 %r68, %r65, %r21, %r67;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r68, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r69, %r83, 3;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd26, %r70, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r71, %r4, 6;
or.b32 %r15, %r71, %r58;
cvt.u64.u32 %rd13, %r5;
$L__BB25_11:
add.s32 %r83, %r83, -1;
cvt.s64.s32 %rd28, %r83;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB25_13;
cvt.u32.u64 %r72, %rd4;
cvt.u32.u64 %r73, %rd14;
div.u32 %r74, %r73, %r72;
cvt.u64.u32 %rd38, %r74;
bra.uni $L__BB25_14;
$L__BB25_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB25_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r84, %r19;
mov.u32 %r84, %r19;
@%p13 bra $L__BB25_11;
cvt.u32.u64 %r75, %rd4;
shl.b32 %r76, %r83, 9;
add.s32 %r77, %r15, %r76;
cvt.s64.s32 %rd30, %r77;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r78, %r83, %r75;
shl.b32 %r79, %r78, 3;
add.s32 %r80, %r79, %r4;
mul.wide.u32 %rd34, %r80, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB25_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB25_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB25_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB25_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r81, %r19, %r6;
setp.eq.s32 %p16, %r81, 0;
@%p16 bra $L__BB25_21;
div.s32 %r82, %r19, %r6;
setp.ge.s32 %p17, %r82, %r11;
mov.u32 %r84, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB25_11;
$L__BB25_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB25_22:
ret;
}

.entry _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_4,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_5,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_6,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_7,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_8,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_11,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_12,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_15,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_16,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_17
)
{
.reg .pred %p<23>;
.reg .b32 %r<87>;
.reg .b32 %f<136>;
.reg .b64 %rd<55>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB15_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r80, %r40, %r28;
mov.u32 %r81, %r2;
bra.uni $L__BB15_3;
$L__BB15_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r80, [%rd20];
rem.s32 %r81, %r2, %r25;
$L__BB15_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r80, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r81, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB15_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB15_5:
bar.sync 0;
setp.ge.s32 %p3, %r8, %r24;
mov.f32 %f134, 0f00000000;
@%p3 bra $L__BB15_17;
not.b32 %r51, %r8;
add.s32 %r11, %r24, %r51;
shr.u32 %r52, %r11, 8;
add.s32 %r12, %r52, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r11, 1792;
mov.f32 %f134, 0f00000000;
mov.u32 %r86, %r8;
@%p4 bra $L__BB15_9;
and.b32 %r53, %r12, 33554424;
neg.s32 %r85, %r53;
mul.wide.u32 %rd27, %r8, 8;
shl.b64 %rd28, %rd3, 2;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd54, %rd30, 8192;
shl.b64 %rd31, %rd5, 2;
add.s64 %rd32, %rd27, %rd31;
add.s64 %rd33, %rd32, %rd1;
add.s64 %rd53, %rd33, 8192;
mov.f32 %f134, 0f00000000;
mov.u32 %r86, %r8;
$L__BB15_8:
.pragma "nounroll";
ld.global.nc.v2.f32 {%f20, %f21}, [%rd54+-8192];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd53+-8192];
fma.rn.ftz.f32 %f24, %f20, %f22, %f134;
fma.rn.ftz.f32 %f25, %f21, %f23, %f24;
ld.global.nc.v2.f32 {%f26, %f27}, [%rd54+-6144];
ld.global.nc.v2.f32 {%f28, %f29}, [%rd53+-6144];
fma.rn.ftz.f32 %f30, %f26, %f28, %f25;
fma.rn.ftz.f32 %f31, %f27, %f29, %f30;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd54+-4096];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd53+-4096];
fma.rn.ftz.f32 %f36, %f32, %f34, %f31;
fma.rn.ftz.f32 %f37, %f33, %f35, %f36;
ld.global.nc.v2.f32 {%f38, %f39}, [%rd54+-2048];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd53+-2048];
fma.rn.ftz.f32 %f42, %f38, %f40, %f37;
fma.rn.ftz.f32 %f43, %f39, %f41, %f42;
ld.global.nc.v2.f32 {%f44, %f45}, [%rd54];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd53];
fma.rn.ftz.f32 %f48, %f44, %f46, %f43;
fma.rn.ftz.f32 %f49, %f45, %f47, %f48;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd54+2048];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd53+2048];
fma.rn.ftz.f32 %f54, %f50, %f52, %f49;
fma.rn.ftz.f32 %f55, %f51, %f53, %f54;
ld.global.nc.v2.f32 {%f56, %f57}, [%rd54+4096];
ld.global.nc.v2.f32 {%f58, %f59}, [%rd53+4096];
fma.rn.ftz.f32 %f60, %f56, %f58, %f55;
fma.rn.ftz.f32 %f61, %f57, %f59, %f60;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd54+6144];
ld.global.nc.v2.f32 {%f64, %f65}, [%rd53+6144];
fma.rn.ftz.f32 %f66, %f62, %f64, %f61;
fma.rn.ftz.f32 %f134, %f63, %f65, %f66;
add.s32 %r86, %r86, 2048;
add.s32 %r85, %r85, 8;
add.s64 %rd54, %rd54, 16384;
add.s64 %rd53, %rd53, 16384;
setp.eq.s32 %p5, %r85, 0;
@%p5 bra $L__BB15_9;
bra.uni $L__BB15_8;
$L__BB15_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB15_17;
shl.b64 %rd34, %rd3, 2;
add.s64 %rd8, %rd2, %rd34;
shl.b64 %rd35, %rd5, 2;
add.s64 %rd9, %rd1, %rd35;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB15_12;
mul.wide.u32 %rd36, %r86, 8;
add.s64 %rd37, %rd8, %rd36;
ld.global.nc.v2.f32 {%f68, %f69}, [%rd37];
add.s64 %rd38, %rd9, %rd36;
ld.global.nc.v2.f32 {%f70, %f71}, [%rd38];
fma.rn.ftz.f32 %f72, %f68, %f70, %f134;
fma.rn.ftz.f32 %f73, %f69, %f71, %f72;
ld.global.nc.v2.f32 {%f74, %f75}, [%rd37+2048];
ld.global.nc.v2.f32 {%f76, %f77}, [%rd38+2048];
fma.rn.ftz.f32 %f78, %f74, %f76, %f73;
fma.rn.ftz.f32 %f79, %f75, %f77, %f78;
ld.global.nc.v2.f32 {%f80, %f81}, [%rd37+4096];
ld.global.nc.v2.f32 {%f82, %f83}, [%rd38+4096];
fma.rn.ftz.f32 %f84, %f80, %f82, %f79;
fma.rn.ftz.f32 %f85, %f81, %f83, %f84;
ld.global.nc.v2.f32 {%f86, %f87}, [%rd37+6144];
ld.global.nc.v2.f32 {%f88, %f89}, [%rd38+6144];
fma.rn.ftz.f32 %f90, %f86, %f88, %f85;
fma.rn.ftz.f32 %f134, %f87, %f89, %f90;
add.s32 %r86, %r86, 1024;
$L__BB15_12:
and.b32 %r54, %r12, 3;
setp.eq.s32 %p8, %r54, 0;
@%p8 bra $L__BB15_17;
setp.eq.s32 %p9, %r54, 1;
@%p9 bra $L__BB15_15;
mul.wide.u32 %rd39, %r86, 8;
add.s64 %rd40, %rd8, %rd39;
ld.global.nc.v2.f32 {%f92, %f93}, [%rd40];
add.s64 %rd41, %rd9, %rd39;
ld.global.nc.v2.f32 {%f94, %f95}, [%rd41];
fma.rn.ftz.f32 %f96, %f92, %f94, %f134;
fma.rn.ftz.f32 %f97, %f93, %f95, %f96;
ld.global.nc.v2.f32 {%f98, %f99}, [%rd40+2048];
ld.global.nc.v2.f32 {%f100, %f101}, [%rd41+2048];
fma.rn.ftz.f32 %f102, %f98, %f100, %f97;
fma.rn.ftz.f32 %f134, %f99, %f101, %f102;
add.s32 %r86, %r86, 512;
$L__BB15_15:
and.b32 %r55, %r11, 256;
setp.ne.s32 %p10, %r55, 0;
@%p10 bra $L__BB15_17;
mul.wide.u32 %rd42, %r86, 8;
add.s64 %rd43, %rd8, %rd42;
ld.global.nc.v2.f32 {%f103, %f104}, [%rd43];
add.s64 %rd44, %rd9, %rd42;
ld.global.nc.v2.f32 {%f105, %f106}, [%rd44];
fma.rn.ftz.f32 %f107, %f103, %f105, %f134;
fma.rn.ftz.f32 %f134, %f104, %f106, %f107;
$L__BB15_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r56, %f134;
shfl.sync.bfly.b32	%r57|%p12, %r56, 16, 31, -1;
mov.b32 %f108, %r57;
add.ftz.f32 %f109, %f134, %f108;
mov.b32 %r58, %f109;
shfl.sync.bfly.b32	%r59|%p13, %r58, 8, 31, -1;
mov.b32 %f110, %r59;
add.ftz.f32 %f111, %f109, %f110;
mov.b32 %r60, %f111;
shfl.sync.bfly.b32	%r61|%p14, %r60, 4, 31, -1;
mov.b32 %f112, %r61;
add.ftz.f32 %f113, %f111, %f112;
mov.b32 %r62, %f113;
shfl.sync.bfly.b32	%r63|%p15, %r62, 2, 31, -1;
mov.b32 %f114, %r63;
add.ftz.f32 %f115, %f113, %f114;
mov.b32 %r64, %f115;
shfl.sync.bfly.b32	%r65|%p16, %r64, 1, 31, -1;
mov.b32 %f116, %r65;
add.ftz.f32 %f135, %f115, %f116;
shr.u32 %r66, %r8, 3;
and.b32 %r67, %r66, 124;
mov.u32 %r68, data_mmv;
add.s32 %r69, %r68, %r67;
st.shared.f32 [%r69], %f135;
bar.sync 0;
@%p11 bra $L__BB15_19;
ld.shared.f32 %f117, [%r10];
mov.b32 %r70, %f117;
shfl.sync.bfly.b32	%r71|%p17, %r70, 16, 31, -1;
mov.b32 %f118, %r71;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r72, %f119;
shfl.sync.bfly.b32	%r73|%p18, %r72, 8, 31, -1;
mov.b32 %f120, %r73;
add.ftz.f32 %f121, %f119, %f120;
mov.b32 %r74, %f121;
shfl.sync.bfly.b32	%r75|%p19, %r74, 4, 31, -1;
mov.b32 %f122, %r75;
add.ftz.f32 %f123, %f121, %f122;
mov.b32 %r76, %f123;
shfl.sync.bfly.b32	%r77|%p20, %r76, 2, 31, -1;
mov.b32 %f124, %r77;
add.ftz.f32 %f125, %f123, %f124;
mov.b32 %r78, %f125;
shfl.sync.bfly.b32	%r79|%p21, %r78, 1, 31, -1;
mov.b32 %f126, %r79;
add.ftz.f32 %f135, %f125, %f126;
$L__BB15_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB15_21;
cvt.u64.u32 %rd45, %r1;
cvt.s64.s32 %rd46, %r9;
add.s64 %rd47, %rd46, %rd45;
cvt.s64.s32 %rd48, %r38;
mad.lo.s64 %rd49, %rd48, %rd4, %rd47;
cvta.to.global.u64 %rd50, %rd15;
shl.b64 %rd51, %rd49, 2;
add.s64 %rd52, %rd50, %rd51;
st.global.f32 [%rd52], %f135;
$L__BB15_21:
ret;
}

.entry _Z13quantize_q8_1PKfPvlllllj5uint3(
.param .u64 .ptr .align 1 _Z13quantize_q8_1PKfPvlllllj5uint3_param_0,
.param .u64 .ptr .align 1 _Z13quantize_q8_1PKfPvlllllj5uint3_param_1,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_2,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_3,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_4,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_5,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_6,
.param .u32 _Z13quantize_q8_1PKfPvlllllj5uint3_param_7,
.param .align 4 .b8 _Z13quantize_q8_1PKfPvlllllj5uint3_param_8[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<3>;
.reg .b32 %r<35>;
.reg .b32 %f<38>;
.reg .b64 %rd<31>;
ld.param.u32 %r4, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8+8];
ld.param.u32 %r3, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8+4];
ld.param.u32 %r2, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8];
ld.param.u64 %rd7, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_0];
ld.param.u64 %rd8, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_1];
ld.param.u64 %rd9, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_2];
ld.param.u64 %rd10, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_3];
ld.param.u64 %rd11, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_4];
ld.param.u64 %rd12, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_5];
ld.param.u64 %rd13, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_6];
ld.param.u32 %r1, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_7];
mov.u32 %r5, %ntid.x;
mov.u32 %r6, %ctaid.x;
mul.wide.u32 %rd14, %r5, %r6;
mov.u32 %r7, %tid.x;
cvt.u64.u32 %rd15, %r7;
add.s64 %rd1, %rd14, %rd15;
setp.ge.s64 %p1, %rd1, %rd13;
@%p1 bra $L__BB0_7;
mov.u32 %r8, %ctaid.z;
mul.hi.u32 %r9, %r8, %r2;
add.s32 %r10, %r9, %r8;
shr.u32 %r11, %r10, %r3;
cvt.u64.u32 %rd2, %r11;
cvt.u64.u32 %rd16, %r8;
mul.wide.u32 %rd17, %r11, %r4;
sub.s64 %rd3, %rd16, %rd17;
mov.u32 %r12, %ctaid.y;
cvt.u64.u32 %rd4, %r12;
mul.wide.u32 %rd18, %r1, %r8;
add.s64 %rd19, %rd18, %rd4;
mad.lo.s64 %rd5, %rd19, %rd13, %rd1;
setp.ge.s64 %p2, %rd1, %rd9;
mov.f32 %f36, 0f00000000;
@%p2 bra $L__BB0_3;
mad.lo.s64 %rd20, %rd10, %rd4, %rd1;
mad.lo.s64 %rd21, %rd12, %rd2, %rd20;
mad.lo.s64 %rd22, %rd3, %rd11, %rd21;
cvta.to.global.u64 %rd23, %rd7;
shl.b64 %rd24, %rd22, 2;
add.s64 %rd25, %rd23, %rd24;
ld.global.nc.f32 %f36, [%rd25];
$L__BB0_3:
abs.ftz.f32 %f9, %f36;
mov.b32 %r13, %f9;
shfl.sync.bfly.b32	%r14|%p3, %r13, 16, 31, -1;
mov.b32 %f10, %r14;
max.ftz.f32 %f11, %f9, %f10;
mov.b32 %r15, %f11;
shfl.sync.bfly.b32	%r16|%p4, %r15, 8, 31, -1;
mov.b32 %f12, %r16;
max.ftz.f32 %f13, %f11, %f12;
mov.b32 %r17, %f13;
shfl.sync.bfly.b32	%r18|%p5, %r17, 4, 31, -1;
mov.b32 %f14, %r18;
max.ftz.f32 %f15, %f13, %f14;
mov.b32 %r19, %f15;
shfl.sync.bfly.b32	%r20|%p6, %r19, 2, 31, -1;
mov.b32 %f16, %r20;
max.ftz.f32 %f17, %f15, %f16;
mov.b32 %r21, %f17;
shfl.sync.bfly.b32	%r22|%p7, %r21, 1, 31, -1;
mov.b32 %f18, %r22;
max.ftz.f32 %f19, %f17, %f18;
mov.b32 %r23, %f36;
shfl.sync.bfly.b32	%r24|%p8, %r23, 16, 31, -1;
mov.b32 %f20, %r24;
add.ftz.f32 %f21, %f36, %f20;
mov.b32 %r25, %f21;
shfl.sync.bfly.b32	%r26|%p9, %r25, 8, 31, -1;
mov.b32 %f22, %r26;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r27, %f23;
shfl.sync.bfly.b32	%r28|%p10, %r27, 4, 31, -1;
mov.b32 %f24, %r28;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r29, %f25;
shfl.sync.bfly.b32	%r30|%p11, %r29, 2, 31, -1;
mov.b32 %f26, %r30;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r31, %f27;
shfl.sync.bfly.b32	%r32|%p12, %r31, 1, 31, -1;
mov.b32 %f28, %r32;
add.ftz.f32 %f3, %f27, %f28;
mov.f32 %f29, 0f42FE0000;
div.approx.ftz.f32 %f4, %f19, %f29;
setp.eq.ftz.f32 %p13, %f19, 0f00000000;
mov.f32 %f37, 0f00000000;
@%p13 bra $L__BB0_5;
div.approx.ftz.f32 %f30, %f36, %f4;
mov.f32 %f31, 0f3F000000;
copysign.f32 %f32, %f30, %f31;
add.rz.ftz.f32 %f33, %f30, %f32;
cvt.rzi.f32.f32 %f37, %f33;
$L__BB0_5:
and.b64 %rd26, %rd5, 31;
cvt.rzi.ftz.s32.f32 %r33, %f37;
cvta.to.global.u64 %rd27, %rd8;
shr.u64 %rd28, %rd5, 5;
mad.lo.s64 %rd29, %rd28, 36, %rd27;
add.s64 %rd6, %rd29, 4;
add.s64 %rd30, %rd6, %rd26;
st.global.u8 [%rd30], %r33;
setp.ne.s64 %p14, %rd26, 0;
@%p14 bra $L__BB0_7;
{ cvt.rn.f16.f32 %rs1, %f4;}
{ cvt.rn.f16.f32 %rs2, %f3;}
mov.b32 %r34, {%rs1, %rs2};
st.global.u32 [%rd6+-4], %r34;
$L__BB0_7:
ret;
}
)PTX"
