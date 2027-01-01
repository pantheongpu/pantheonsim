R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 3;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 30;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 2;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
shr.u32 %r33, %r22, 31;
add.s32 %r34, %r22, %r33;
shr.s32 %r35, %r34, 1;
mul.lo.s32 %r6, %r5, %r35;
mul.lo.s32 %r36, %r6, %r23;
cvt.s64.s32 %rd2, %r36;
mul.wide.s32 %rd3, %r36, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB25_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB25_3;

$L__BB25_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB25_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB25_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB25_6;

$L__BB25_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB25_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB25_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB25_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB25_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 2;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB25_22;

shl.b32 %r53, %r1, 1;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 8;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 7;
add.s32 %r64, %r62, %r63;
mad.lo.s32 %r65, %r61, %r22, %r64;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r65, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r66, %r4, 3;
add.s32 %r67, %r53, %r54;
add.s32 %r68, %r67, %r66;
mul.wide.s32 %rd27, %r68, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r69, %r4, 9;
add.s32 %r70, %r55, %r69;
shl.b32 %r71, %r1, 7;
add.s32 %r72, %r70, %r71;
shl.b32 %r73, %r54, 6;
add.s32 %r74, %r72, %r73;
add.s32 %r87, %r74, -512;
add.s32 %r75, %r56, %r4;
shl.b32 %r76, %r75, 3;
add.s32 %r77, %r54, %r76;
add.s32 %r78, %r77, %r53;
add.s32 %r86, %r78, -8;
add.s32 %r79, %r4, -1;
cvt.s64.s32 %rd29, %r79;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r80, %r2, 5;
cvt.u64.u32 %rd14, %r80;
bra.uni $L__BB25_11;

$L__BB25_23:
add.s32 %r87, %r87, -512;
add.s32 %r86, %r86, -8;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB25_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB25_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB25_14;

$L__BB25_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB25_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB25_23;

cvt.s64.s32 %rd31, %r87;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r86, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB25_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB25_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB25_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB25_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB25_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB25_23;

$L__BB25_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB25_22:
ret;

}

.entry _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii(
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_0,
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_1,
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_4,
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
.reg .pred %p<20>;
.reg .f32 %f<88>;
.reg .b32 %r<100>;
.reg .b64 %rd<64>;


ld.param.u64 %rd24, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_4];
ld.param.u32 %r18, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_5];
ld.param.u32 %r19, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_6];
ld.param.u32 %r20, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_7];
ld.param.u32 %r21, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_9];
ld.param.u32 %r25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_11];
ld.param.u32 %r26, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_12];
ld.param.u32 %r27, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_13];
ld.param.u32 %r31, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_15];
ld.param.u32 %r32, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_16];
ld.param.u32 %r33, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_17];
ld.param.u32 %r29, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_14+4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_14];
ld.param.u32 %r23, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_10+4];
ld.param.u32 %r22, [_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB15_2;

cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r1, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r94, [%rd28];
rem.s32 %r95, %r1, %r19;
bra.uni $L__BB15_3;

$L__BB15_2:
mul.hi.u32 %r34, %r1, %r22;
add.s32 %r35, %r34, %r1;
shr.u32 %r94, %r35, %r23;
mov.u32 %r95, %r1;

$L__BB15_3:
mov.u32 %r36, %ctaid.z;
mul.hi.u32 %r37, %r36, %r28;
add.s32 %r38, %r37, %r36;
shr.u32 %r39, %r38, %r29;
cvt.s64.s32 %rd3, %r39;
cvt.s64.s32 %rd4, %r31;
mul.lo.s32 %r40, %r94, %r25;
cvt.s64.s32 %rd5, %r40;
mov.u32 %r41, %ctaid.x;
mul.lo.s32 %r42, %r41, %r20;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r36;
cvt.s64.s32 %rd8, %r32;
mul.lo.s32 %r43, %r95, %r26;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r7, %tid.x;
setp.gt.s32 %p2, %r7, 31;
shl.b32 %r44, %r7, 2;
mov.u32 %r45, data_mmv;
add.s32 %r8, %r45, %r44;
@%p2 bra $L__BB15_5;

mov.u32 %r46, 0;
st.shared.u32 [%r8], %r46;

$L__BB15_5:
bar.sync 0;
setp.ge.s32 %p3, %r7, %r18;
mov.f32 %f86, 0f00000000;
@%p3 bra $L__BB15_12;

not.b32 %r47, %r7;
add.s32 %r9, %r47, %r18;
shr.u32 %r48, %r9, 8;
add.s32 %r49, %r48, 1;
and.b32 %r97, %r49, 3;
setp.eq.s32 %p4, %r97, 0;
mov.f32 %f86, 0f00000000;
mov.u32 %r98, %r7;
@%p4 bra $L__BB15_9;

mul.wide.s32 %rd29, %r7, 2;
mul.lo.s64 %rd30, %rd7, %rd8;
add.s64 %rd31, %rd29, %rd30;
add.s64 %rd32, %rd31, %rd9;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd61, %rd1, %rd33;
mul.lo.s64 %rd34, %rd3, %rd4;
add.s64 %rd35, %rd29, %rd34;
add.s64 %rd36, %rd35, %rd5;
add.s64 %rd37, %rd36, %rd6;
shl.b64 %rd38, %rd37, 2;
add.s64 %rd60, %rd2, %rd38;
mov.f32 %f86, 0f00000000;
mov.u32 %r98, %r7;

$L__BB15_8:
.pragma "nounroll";
ld.global.nc.v2.f32 {%f15, %f16}, [%rd60];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd61];
fma.rn.ftz.f32 %f23, %f15, %f19, %f86;
fma.rn.ftz.f32 %f86, %f16, %f20, %f23;
add.s32 %r98, %r98, 256;
add.s64 %rd61, %rd61, 2048;
add.s64 %rd60, %rd60, 2048;
add.s32 %r97, %r97, -1;
setp.ne.s32 %p5, %r97, 0;
@%p5 bra $L__BB15_8;

$L__BB15_9:
setp.lt.u32 %p6, %r9, 768;
@%p6 bra $L__BB15_12;

mul.wide.s32 %rd39, %r98, 2;
mul.lo.s64 %rd40, %rd3, %rd4;
add.s64 %rd41, %rd6, %rd5;
add.s64 %rd42, %rd41, %rd40;
add.s64 %rd43, %rd42, %rd39;
shl.b64 %rd44, %rd43, 2;
add.s64 %rd45, %rd2, %rd44;
add.s64 %rd63, %rd45, 4096;
mul.lo.s64 %rd46, %rd7, %rd8;
add.s64 %rd47, %rd9, %rd46;
add.s64 %rd48, %rd47, %rd39;
shl.b64 %rd49, %rd48, 2;
add.s64 %rd50, %rd1, %rd49;
add.s64 %rd62, %rd50, 4096;

$L__BB15_11:
ld.global.nc.v2.f32 {%f24, %f25}, [%rd63+-4096];
ld.global.nc.v2.f32 {%f28, %f29}, [%rd62+-4096];
fma.rn.ftz.f32 %f32, %f24, %f28, %f86;
fma.rn.ftz.f32 %f33, %f25, %f29, %f32;
ld.global.nc.v2.f32 {%f34, %f35}, [%rd63+-2048];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd62+-2048];
fma.rn.ftz.f32 %f42, %f34, %f38, %f33;
fma.rn.ftz.f32 %f43, %f35, %f39, %f42;
ld.global.nc.v2.f32 {%f44, %f45}, [%rd63];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd62];
fma.rn.ftz.f32 %f52, %f44, %f48, %f43;
fma.rn.ftz.f32 %f53, %f45, %f49, %f52;
ld.global.nc.v2.f32 {%f54, %f55}, [%rd63+2048];
ld.global.nc.v2.f32 {%f58, %f59}, [%rd62+2048];
fma.rn.ftz.f32 %f62, %f54, %f58, %f53;
fma.rn.ftz.f32 %f86, %f55, %f59, %f62;
add.s64 %rd63, %rd63, 8192;
add.s64 %rd62, %rd62, 8192;
add.s32 %r98, %r98, 1024;
setp.lt.s32 %p7, %r98, %r18;
@%p7 bra $L__BB15_11;

$L__BB15_12:
mov.b32 %r50, %f86;
mov.u32 %r51, 31;
mov.u32 %r52, 16;
mov.u32 %r53, -1;
shfl.sync.bfly.b32 %r54|%p8, %r50, %r52, %r51, %r53;
mov.b32 %f63, %r54;
add.ftz.f32 %f64, %f86, %f63;
mov.b32 %r55, %f64;
mov.u32 %r56, 8;
shfl.sync.bfly.b32 %r57|%p9, %r55, %r56, %r51, %r53;
mov.b32 %f65, %r57;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r58, %f66;
mov.u32 %r59, 4;
shfl.sync.bfly.b32 %r60|%p10, %r58, %r59, %r51, %r53;
mov.b32 %f67, %r60;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r61, %f68;
mov.u32 %r62, 2;
shfl.sync.bfly.b32 %r63|%p11, %r61, %r62, %r51, %r53;
mov.b32 %f69, %r63;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r64, %f70;
mov.u32 %r65, 1;
shfl.sync.bfly.b32 %r66|%p12, %r64, %r65, %r51, %r53;
mov.b32 %f71, %r66;
add.ftz.f32 %f87, %f70, %f71;
shr.s32 %r67, %r7, 31;
shr.u32 %r68, %r67, 27;
add.s32 %r69, %r7, %r68;
shr.s32 %r70, %r69, 5;
shl.b32 %r71, %r70, 2;
add.s32 %r73, %r45, %r71;
st.shared.f32 [%r73], %f87;
bar.sync 0;
@%p2 bra $L__BB15_14;

ld.shared.f32 %f72, [%r8];
mov.b32 %r74, %f72;
shfl.sync.bfly.b32 %r78|%p14, %r74, %r52, %r51, %r53;
mov.b32 %f73, %r78;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r79, %f74;
shfl.sync.bfly.b32 %r81|%p15, %r79, %r56, %r51, %r53;
mov.b32 %f75, %r81;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r82, %f76;
shfl.sync.bfly.b32 %r84|%p16, %r82, %r59, %r51, %r53;
mov.b32 %f77, %r84;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r85, %f78;
shfl.sync.bfly.b32 %r87|%p17, %r85, %r62, %r51, %r53;
mov.b32 %f79, %r87;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r88, %f80;
shfl.sync.bfly.b32 %r90|%p18, %r88, %r65, %r51, %r53;
mov.b32 %f81, %r90;
add.ftz.f32 %f87, %f80, %f81;

$L__BB15_14:
bar.sync 0;
setp.gt.s32 %p19, %r7, 0;
@%p19 bra $L__BB15_16;

mad.lo.s32 %r92, %r7, %r21, %r41;
cvt.s64.s32 %rd51, %r92;
mul.lo.s32 %r93, %r1, %r27;
cvt.s64.s32 %rd52, %r93;
add.s64 %rd53, %rd52, %rd51;
cvt.s64.s32 %rd54, %r33;
mul.lo.s64 %rd55, %rd54, %rd7;
add.s64 %rd56, %rd53, %rd55;
cvta.to.global.u64 %rd57, %rd23;
shl.b64 %rd58, %rd56, 2;
add.s64 %rd59, %rd57, %rd58;
st.global.f32 [%rd59], %f87;

$L__BB15_16:
ret;

}

.entry _Z13quantize_q8_1PKfPvlllllj5uint3(
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_0,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_1,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_2,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_3,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_4,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_5,
.param .u64 _Z13quantize_q8_1PKfPvlllllj5uint3_param_6,
.param .u32 _Z13quantize_q8_1PKfPvlllllj5uint3_param_7,
.param .align 4 .b8 _Z13quantize_q8_1PKfPvlllllj5uint3_param_8[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<3>;
.reg .f32 %f<38>;
.reg .b32 %r<45>;
.reg .b64 %rd<49>;


ld.param.u64 %rd6, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_0];
ld.param.u64 %rd7, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_1];
ld.param.u64 %rd8, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_2];
ld.param.u64 %rd9, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_3];
ld.param.u64 %rd10, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_4];
ld.param.u64 %rd11, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_5];
ld.param.u64 %rd12, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_6];
ld.param.u32 %r2, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_7];
ld.param.u32 %r5, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8+8];
ld.param.u32 %r4, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8+4];
ld.param.u32 %r3, [_Z13quantize_q8_1PKfPvlllllj5uint3_param_8];
mov.u32 %r6, %ntid.x;
mov.u32 %r7, %ctaid.x;
mul.wide.u32 %rd13, %r6, %r7;
mov.u32 %r8, %tid.x;
cvt.u64.u32 %rd14, %r8;
add.s64 %rd1, %rd13, %rd14;
setp.ge.s64 %p1, %rd1, %rd12;
@%p1 bra $L__BB0_7;

mov.u32 %r1, %ctaid.z;
cvt.u64.u32 %rd2, %r1;
mov.u32 %r9, %ctaid.y;
cvt.u64.u32 %rd15, %r9;
mul.wide.u32 %rd16, %r2, %r1;
add.s64 %rd17, %rd16, %rd15;
mul.lo.s64 %rd18, %rd17, %rd12;
add.s64 %rd3, %rd18, %rd1;
shr.s64 %rd19, %rd3, 63;
shr.u64 %rd20, %rd19, 59;
add.s64 %rd21, %rd3, %rd20;
shr.s64 %rd4, %rd21, 5;
setp.ge.s64 %p2, %rd1, %rd8;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p2 bra $L__BB0_3;

mul.hi.u32 %r10, %r1, %r3;
add.s32 %r11, %r10, %r1;
shr.u32 %r12, %r11, %r4;
cvt.u64.u32 %rd22, %r12;
mul.lo.s64 %rd23, %rd22, %rd11;
mul.lo.s64 %rd25, %rd15, %rd9;
add.s64 %rd29, %rd25, %rd1;
add.s64 %rd30, %rd29, %rd23;
mul.wide.u32 %rd31, %r12, %r5;
sub.s64 %rd32, %rd2, %rd31;
mul.lo.s64 %rd33, %rd32, %rd10;
add.s64 %rd34, %rd30, %rd33;
cvta.to.global.u64 %rd35, %rd6;
shl.b64 %rd36, %rd34, 2;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.f32 %f36, [%rd37];

$L__BB0_3:
and.b64 %rd41, %rd21, -32;
sub.s64 %rd5, %rd3, %rd41;
abs.ftz.f32 %f9, %f36;
mov.b32 %r17, %f9;
mov.u32 %r18, 31;
mov.u32 %r19, 16;
mov.u32 %r20, -1;
shfl.sync.bfly.b32 %r21|%p3, %r17, %r19, %r18, %r20;
mov.b32 %f10, %r21;
max.ftz.f32 %f11, %f9, %f10;
mov.b32 %r22, %f11;
mov.u32 %r23, 8;
shfl.sync.bfly.b32 %r24|%p4, %r22, %r23, %r18, %r20;
mov.b32 %f12, %r24;
max.ftz.f32 %f13, %f11, %f12;
mov.b32 %r25, %f13;
mov.u32 %r26, 4;
shfl.sync.bfly.b32 %r27|%p5, %r25, %r26, %r18, %r20;
mov.b32 %f14, %r27;
max.ftz.f32 %f15, %f13, %f14;
mov.b32 %r28, %f15;
mov.u32 %r29, 2;
shfl.sync.bfly.b32 %r30|%p6, %r28, %r29, %r18, %r20;
mov.b32 %f16, %r30;
max.ftz.f32 %f17, %f15, %f16;
mov.b32 %r31, %f17;
mov.u32 %r32, 1;
shfl.sync.bfly.b32 %r33|%p7, %r31, %r32, %r18, %r20;
mov.b32 %f18, %r33;
max.ftz.f32 %f19, %f17, %f18;
mov.b32 %r34, %f36;
shfl.sync.bfly.b32 %r35|%p8, %r34, %r19, %r18, %r20;
mov.b32 %f20, %r35;
add.ftz.f32 %f21, %f36, %f20;
mov.b32 %r36, %f21;
shfl.sync.bfly.b32 %r37|%p9, %r36, %r23, %r18, %r20;
mov.b32 %f22, %r37;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r38, %f23;
shfl.sync.bfly.b32 %r39|%p10, %r38, %r26, %r18, %r20;
mov.b32 %f24, %r39;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r40, %f25;
shfl.sync.bfly.b32 %r41|%p11, %r40, %r29, %r18, %r20;
mov.b32 %f26, %r41;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r42, %f27;
shfl.sync.bfly.b32 %r43|%p12, %r42, %r32, %r18, %r20;
mov.b32 %f28, %r43;
add.ftz.f32 %f3, %f27, %f28;
mov.f32 %f29, 0f42FE0000;
div.approx.ftz.f32 %f4, %f19, %f29;
setp.eq.ftz.f32 %p13, %f19, 0f00000000;
@%p13 bra $L__BB0_5;

div.approx.ftz.f32 %f30, %f36, %f4;
mov.f32 %f31, 0f3F000000;
copysign.f32 %f32, %f30, %f31;
add.rz.ftz.f32 %f33, %f30, %f32;
cvt.rzi.f32.f32 %f37, %f33;

$L__BB0_5:
cvta.to.global.u64 %rd42, %rd7;
cvt.rzi.ftz.s32.f32 %r44, %f37;
mul.lo.s64 %rd43, %rd4, 36;
add.s64 %rd44, %rd42, %rd43;
add.s64 %rd45, %rd44, %rd5;
st.global.u8 [%rd45+4], %r44;
setp.gt.s64 %p14, %rd5, 0;
@%p14 bra $L__BB0_7;


{ cvt.rn.f16.f32 %rs2, %f3;}



{ cvt.rn.f16.f32 %rs1, %f4;}


st.global.v2.u16 [%rd44], {%rs1, %rs2};

$L__BB0_7:
ret;

}
)PTX"
