R"PTX(.version 9.0
.target sm_120
.address_size 64


.entry _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli(
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10,
.param .align 4 .b8 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11[8],
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_13,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15
)
{
.reg .pred %p<5>;
.reg .b32 %r<30>;
.reg .b32 %f<51>;
.reg .b64 %rd<21>;
ld.param.f32 %f11, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11+4];
ld.param.f32 %f10, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1];
ld.param.u32 %r9, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2];
ld.param.u32 %r10, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3];
ld.param.u32 %r11, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4];
ld.param.u32 %r12, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5];
ld.param.u32 %r13, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6];
ld.param.u64 %rd3, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7];
ld.param.f32 %f7, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8];
ld.param.f32 %f8, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9];
ld.param.f32 %f49, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10];
ld.param.f32 %f12, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14];
ld.param.u32 %r14, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15];
cvta.to.global.u64 %rd1, %rd6;
cvta.to.global.u64 %rd2, %rd5;
mov.u32 %r15, %ntid.y;
mov.u32 %r16, %ctaid.y;
mov.u32 %r17, %tid.y;
mad.lo.s32 %r1, %r15, %r16, %r17;
shl.b32 %r2, %r1, 1;
setp.ge.s32 %p1, %r2, %r9;
@%p1 bra $L__BB14_8;
mov.u32 %r18, %ntid.x;
mov.u32 %r19, %ctaid.x;
mov.u32 %r20, %tid.x;
mad.lo.s32 %r21, %r18, %r19, %r20;
div.s32 %r4, %r21, %r10;
mul.lo.s32 %r22, %r4, %r10;
sub.s32 %r3, %r21, %r22;
mad.lo.s32 %r29, %r9, %r21, %r2;
mad.lo.s32 %r23, %r3, %r11, %r2;
mad.lo.s32 %r6, %r4, %r12, %r23;
setp.eq.s32 %p2, %r14, 0;
@%p2 bra $L__BB14_3;
mad.lo.s32 %r24, %r3, %r9, %r2;
cvta.to.global.u64 %rd7, %rd4;
mul.wide.s32 %rd8, %r4, 8;
add.s64 %rd9, %rd7, %rd8;
ld.global.u32 %r25, [%rd9];
mad.lo.s32 %r29, %r14, %r25, %r24;
$L__BB14_3:
setp.lt.s32 %p3, %r2, %r13;
@%p3 bra $L__BB14_5;
mul.wide.s32 %rd10, %r6, 4;
add.s64 %rd11, %rd2, %rd10;
ld.global.u32 %r26, [%rd11];
ld.global.u32 %r27, [%rd11+4];
mul.wide.s32 %rd12, %r29, 4;
add.s64 %rd13, %rd1, %rd12;
st.global.v2.u32 [%rd13], {%r26, %r27};
bra.uni $L__BB14_8;
$L__BB14_5:
cvta.to.global.u64 %rd14, %rd3;
mul.wide.s32 %rd15, %r4, 4;
add.s64 %rd16, %rd14, %rd15;
ld.global.u32 %r28, [%rd16];
cvt.rn.f32.s32 %f13, %r28;
cvt.rn.f32.u32 %f14, %r2;
mov.f32 %f15, 0f40000000;
div.approx.ftz.f32 %f16, %f14, %f15;
lg2.approx.ftz.f32 %f17, %f12;
mul.ftz.f32 %f18, %f16, %f17;
ex2.approx.ftz.f32 %f19, %f18;
mul.ftz.f32 %f20, %f19, %f13;
mov.f32 %f21, 0f3F800000;
div.approx.ftz.f32 %f1, %f20, %f21;
mul.ftz.f32 %f50, %f7, %f1;
setp.eq.ftz.f32 %p4, %f8, 0f00000000;
@%p4 bra $L__BB14_7;
cvt.rn.f32.u32 %f22, %r1;
sub.ftz.f32 %f23, %f22, %f10;
sub.ftz.f32 %f24, %f11, %f10;
max.ftz.f32 %f25, %f24, 0f3A83126F;
div.approx.ftz.f32 %f26, %f23, %f25;
max.ftz.f32 %f27, %f26, 0f00000000;
min.ftz.f32 %f28, %f27, 0f3F800000;
mov.f32 %f29, 0f3F800000;
sub.ftz.f32 %f30, %f29, %f28;
mul.ftz.f32 %f31, %f8, %f30;
sub.ftz.f32 %f32, %f29, %f31;
mul.ftz.f32 %f33, %f50, %f32;
fma.rn.ftz.f32 %f50, %f1, %f31, %f33;
rcp.approx.ftz.f32 %f34, %f7;
lg2.approx.ftz.f32 %f35, %f34;
mul.ftz.f32 %f36, %f35, 0f3F317218;
fma.rn.ftz.f32 %f37, %f36, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f49, %f49, %f37;
$L__BB14_7:
cos.approx.ftz.f32 %f38, %f50;
mul.ftz.f32 %f39, %f49, %f38;
sin.approx.ftz.f32 %f40, %f50;
mul.ftz.f32 %f41, %f49, %f40;
mul.wide.s32 %rd17, %r6, 4;
add.s64 %rd18, %rd2, %rd17;
ld.global.f32 %f42, [%rd18];
ld.global.f32 %f43, [%rd18+4];
mul.ftz.f32 %f44, %f39, %f42;
mul.ftz.f32 %f45, %f41, %f43;
sub.ftz.f32 %f46, %f44, %f45;
mul.ftz.f32 %f47, %f39, %f43;
fma.rn.ftz.f32 %f48, %f42, %f41, %f47;
mul.wide.s32 %rd19, %r29, 4;
add.s64 %rd20, %rd1, %rd19;
st.global.v2.f32 [%rd20], {%f46, %f48};
$L__BB14_8:
ret;
}

.entry _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli(
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10,
.param .align 4 .b8 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11[8],
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_13,
.param .u64 .ptr .align 1 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15
)
{
.reg .pred %p<5>;
.reg .b16 %rs<5>;
.reg .b32 %r<30>;
.reg .b32 %f<53>;
.reg .b64 %rd<21>;
ld.param.f32 %f11, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11+4];
ld.param.f32 %f10, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1];
ld.param.u32 %r9, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2];
ld.param.u32 %r10, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3];
ld.param.u32 %r11, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4];
ld.param.u32 %r12, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5];
ld.param.u32 %r13, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6];
ld.param.u64 %rd3, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7];
ld.param.f32 %f7, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8];
ld.param.f32 %f8, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9];
ld.param.f32 %f51, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10];
ld.param.f32 %f12, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14];
ld.param.u32 %r14, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15];
cvta.to.global.u64 %rd1, %rd6;
cvta.to.global.u64 %rd2, %rd5;
mov.u32 %r15, %ntid.y;
mov.u32 %r16, %ctaid.y;
mov.u32 %r17, %tid.y;
mad.lo.s32 %r1, %r15, %r16, %r17;
shl.b32 %r2, %r1, 1;
setp.ge.s32 %p1, %r2, %r9;
@%p1 bra $L__BB16_8;
mov.u32 %r18, %ntid.x;
mov.u32 %r19, %ctaid.x;
mov.u32 %r20, %tid.x;
mad.lo.s32 %r21, %r18, %r19, %r20;
div.s32 %r4, %r21, %r10;
mul.lo.s32 %r22, %r4, %r10;
sub.s32 %r3, %r21, %r22;
mad.lo.s32 %r29, %r9, %r21, %r2;
mad.lo.s32 %r23, %r3, %r11, %r2;
mad.lo.s32 %r6, %r4, %r12, %r23;
setp.eq.s32 %p2, %r14, 0;
@%p2 bra $L__BB16_3;
mad.lo.s32 %r24, %r3, %r9, %r2;
cvta.to.global.u64 %rd7, %rd4;
mul.wide.s32 %rd8, %r4, 8;
add.s64 %rd9, %rd7, %rd8;
ld.global.u32 %r25, [%rd9];
mad.lo.s32 %r29, %r14, %r25, %r24;
$L__BB16_3:
setp.lt.s32 %p3, %r2, %r13;
@%p3 bra $L__BB16_5;
mul.wide.s32 %rd10, %r6, 4;
add.s64 %rd11, %rd2, %rd10;
ld.global.f32 %f13, [%rd11];
ld.global.f32 %f14, [%rd11+4];
{ cvt.rn.f16.f32 %rs1, %f13;}
{ cvt.rn.f16.f32 %rs2, %f14;}
mul.wide.s32 %rd12, %r29, 2;
add.s64 %rd13, %rd1, %rd12;
mov.b32 %r26, {%rs1, %rs2};
st.global.u32 [%rd13], %r26;
bra.uni $L__BB16_8;
$L__BB16_5:
cvta.to.global.u64 %rd14, %rd3;
mul.wide.s32 %rd15, %r4, 4;
add.s64 %rd16, %rd14, %rd15;
ld.global.u32 %r27, [%rd16];
cvt.rn.f32.s32 %f15, %r27;
cvt.rn.f32.u32 %f16, %r2;
mov.f32 %f17, 0f40000000;
div.approx.ftz.f32 %f18, %f16, %f17;
lg2.approx.ftz.f32 %f19, %f12;
mul.ftz.f32 %f20, %f18, %f19;
ex2.approx.ftz.f32 %f21, %f20;
mul.ftz.f32 %f22, %f21, %f15;
mov.f32 %f23, 0f3F800000;
div.approx.ftz.f32 %f1, %f22, %f23;
mul.ftz.f32 %f52, %f7, %f1;
setp.eq.ftz.f32 %p4, %f8, 0f00000000;
@%p4 bra $L__BB16_7;
cvt.rn.f32.u32 %f24, %r1;
sub.ftz.f32 %f25, %f24, %f10;
sub.ftz.f32 %f26, %f11, %f10;
max.ftz.f32 %f27, %f26, 0f3A83126F;
div.approx.ftz.f32 %f28, %f25, %f27;
max.ftz.f32 %f29, %f28, 0f00000000;
min.ftz.f32 %f30, %f29, 0f3F800000;
mov.f32 %f31, 0f3F800000;
sub.ftz.f32 %f32, %f31, %f30;
mul.ftz.f32 %f33, %f8, %f32;
sub.ftz.f32 %f34, %f31, %f33;
mul.ftz.f32 %f35, %f52, %f34;
fma.rn.ftz.f32 %f52, %f1, %f33, %f35;
rcp.approx.ftz.f32 %f36, %f7;
lg2.approx.ftz.f32 %f37, %f36;
mul.ftz.f32 %f38, %f37, 0f3F317218;
fma.rn.ftz.f32 %f39, %f38, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f51, %f51, %f39;
$L__BB16_7:
cos.approx.ftz.f32 %f42, %f52;
mul.ftz.f32 %f43, %f51, %f42;
sin.approx.ftz.f32 %f44, %f52;
mul.ftz.f32 %f45, %f51, %f44;
mul.wide.s32 %rd17, %r6, 4;
add.s64 %rd18, %rd2, %rd17;
ld.global.f32 %f46, [%rd18];
ld.global.f32 %f47, [%rd18+4];
mul.ftz.f32 %f48, %f43, %f46;
mul.ftz.f32 %f49, %f45, %f47;
sub.ftz.f32 %f40, %f48, %f49;
mul.ftz.f32 %f50, %f43, %f47;
fma.rn.ftz.f32 %f41, %f46, %f45, %f50;
{ cvt.rn.f16.f32 %rs3, %f40;}
{ cvt.rn.f16.f32 %rs4, %f41;}
mul.wide.s32 %rd19, %r29, 2;
add.s64 %rd20, %rd1, %rd19;
mov.b32 %r28, {%rs3, %rs4};
st.global.u32 [%rd20], %r28;
$L__BB16_8:
ret;
}
)PTX"
