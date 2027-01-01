R"PTX(.version 9.0
.target sm_86
.address_size 64


.entry _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli(
.param .u64 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0,
.param .u64 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6,
.param .u64 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9,
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10,
.param .align 4 .b8 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11[8],
.param .f32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12,
.param .u64 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_13,
.param .u64 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14,
.param .u32 _Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15
)
{
.reg .pred %p<5>;
.reg .f32 %f<55>;
.reg .b32 %r<33>;
.reg .b64 %rd<18>;
ld.param.u64 %rd3, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1];
ld.param.u32 %r7, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2];
ld.param.u32 %r8, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3];
ld.param.u32 %r9, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4];
ld.param.u32 %r10, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5];
ld.param.u32 %r11, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7];
ld.param.f32 %f9, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8];
ld.param.f32 %f10, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9];
ld.param.f32 %f53, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10];
ld.param.f32 %f14, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14];
ld.param.u32 %r12, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15];
ld.param.f32 %f13, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11+4];
ld.param.f32 %f12, [_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11];
mov.u32 %r13, %ctaid.y;
mov.u32 %r14, %ntid.y;
mov.u32 %r15, %tid.y;
mad.lo.s32 %r16, %r14, %r13, %r15;
shl.b32 %r1, %r16, 1;
setp.ge.s32 %p1, %r1, %r7;
@%p1 bra $L__BB14_8;
mov.u32 %r17, %ntid.x;
mov.u32 %r18, %ctaid.x;
mov.u32 %r19, %tid.x;
mad.lo.s32 %r20, %r17, %r18, %r19;
div.s32 %r3, %r20, %r8;
mul.lo.s32 %r21, %r3, %r8;
sub.s32 %r2, %r20, %r21;
mad.lo.s32 %r32, %r20, %r7, %r1;
setp.eq.s32 %p2, %r12, 0;
@%p2 bra $L__BB14_3;
mad.lo.s32 %r22, %r2, %r7, %r1;
cvta.to.global.u64 %rd7, %rd6;
mul.wide.s32 %rd8, %r3, 8;
add.s64 %rd9, %rd7, %rd8;
ld.global.nc.u64 %rd10, [%rd9];
cvt.u32.u64 %r23, %rd10;
mad.lo.s32 %r32, %r23, %r12, %r22;
$L__BB14_3:
mad.lo.s32 %r24, %r2, %r9, %r1;
mad.lo.s32 %r25, %r3, %r10, %r24;
cvta.to.global.u64 %rd11, %rd3;
mul.wide.s32 %rd12, %r25, 4;
add.s64 %rd1, %rd11, %rd12;
cvta.to.global.u64 %rd13, %rd4;
mul.wide.s32 %rd14, %r32, 4;
add.s64 %rd2, %rd13, %rd14;
setp.lt.s32 %p3, %r1, %r11;
@%p3 bra $L__BB14_5;
bra.uni $L__BB14_4;
$L__BB14_5:
cvta.to.global.u64 %rd15, %rd5;
mul.wide.s32 %rd16, %r3, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.nc.u32 %r28, [%rd17];
cvt.rn.f32.s32 %f15, %r28;
cvt.rn.f32.s32 %f16, %r1;
mov.f32 %f17, 0f40000000;
div.approx.ftz.f32 %f18, %f16, %f17;
lg2.approx.ftz.f32 %f19, %f14;
mul.ftz.f32 %f20, %f18, %f19;
ex2.approx.ftz.f32 %f21, %f20;
mul.ftz.f32 %f22, %f21, %f15;
mov.f32 %f23, 0f3F800000;
div.approx.ftz.f32 %f1, %f22, %f23;
mul.ftz.f32 %f54, %f1, %f9;
setp.eq.ftz.f32 %p4, %f10, 0f00000000;
@%p4 bra $L__BB14_7;
shr.u32 %r29, %r1, 31;
add.s32 %r30, %r1, %r29;
shr.s32 %r31, %r30, 1;
cvt.rn.f32.s32 %f24, %r31;
sub.ftz.f32 %f25, %f24, %f12;
sub.ftz.f32 %f26, %f13, %f12;
mov.f32 %f27, 0f3A83126F;
max.ftz.f32 %f28, %f27, %f26;
div.approx.ftz.f32 %f29, %f25, %f28;
mov.f32 %f30, 0f00000000;
max.ftz.f32 %f31, %f30, %f29;
min.ftz.f32 %f33, %f23, %f31;
sub.ftz.f32 %f34, %f23, %f33;
mul.ftz.f32 %f35, %f34, %f10;
sub.ftz.f32 %f36, %f23, %f35;
mul.ftz.f32 %f37, %f54, %f36;
fma.rn.ftz.f32 %f54, %f1, %f35, %f37;
rcp.approx.ftz.f32 %f38, %f9;
lg2.approx.ftz.f32 %f39, %f38;
mul.ftz.f32 %f40, %f39, 0f3F317218;
fma.rn.ftz.f32 %f41, %f40, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f53, %f41, %f53;
$L__BB14_7:
cos.approx.ftz.f32 %f42, %f54;
mul.ftz.f32 %f43, %f53, %f42;
sin.approx.ftz.f32 %f44, %f54;
mul.ftz.f32 %f45, %f53, %f44;
ld.global.nc.f32 %f46, [%rd1];
mul.ftz.f32 %f47, %f43, %f46;
ld.global.nc.f32 %f48, [%rd1+4];
mul.ftz.f32 %f49, %f45, %f48;
mul.ftz.f32 %f50, %f43, %f48;
fma.rn.ftz.f32 %f51, %f46, %f45, %f50;
sub.ftz.f32 %f52, %f47, %f49;
st.global.v2.f32 [%rd2], {%f52, %f51};
bra.uni $L__BB14_8;
$L__BB14_4:
ld.global.nc.u32 %r26, [%rd1+4];
ld.global.nc.u32 %r27, [%rd1];
st.global.v2.u32 [%rd2], {%r27, %r26};
$L__BB14_8:
ret;
}
.entry _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli(
.param .u64 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0,
.param .u64 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6,
.param .u64 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9,
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10,
.param .align 4 .b8 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11[8],
.param .f32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12,
.param .u64 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_13,
.param .u64 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14,
.param .u32 _Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15
)
{
.reg .pred %p<5>;
.reg .b16 %rs<5>;
.reg .f32 %f<57>;
.reg .b32 %r<31>;
.reg .b64 %rd<18>;
ld.param.u64 %rd3, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_0];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_1];
ld.param.u32 %r7, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_2];
ld.param.u32 %r8, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_3];
ld.param.u32 %r9, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_4];
ld.param.u32 %r10, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_5];
ld.param.u32 %r11, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_6];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_7];
ld.param.f32 %f9, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_8];
ld.param.f32 %f10, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_9];
ld.param.f32 %f55, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_10];
ld.param.f32 %f14, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_12];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_14];
ld.param.u32 %r12, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_15];
ld.param.f32 %f13, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11+4];
ld.param.f32 %f12, [_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli_param_11];
mov.u32 %r13, %ctaid.y;
mov.u32 %r14, %ntid.y;
mov.u32 %r15, %tid.y;
mad.lo.s32 %r16, %r14, %r13, %r15;
shl.b32 %r1, %r16, 1;
setp.ge.s32 %p1, %r1, %r7;
@%p1 bra $L__BB16_8;
mov.u32 %r17, %ntid.x;
mov.u32 %r18, %ctaid.x;
mov.u32 %r19, %tid.x;
mad.lo.s32 %r20, %r17, %r18, %r19;
div.s32 %r3, %r20, %r8;
mul.lo.s32 %r21, %r3, %r8;
sub.s32 %r2, %r20, %r21;
mad.lo.s32 %r30, %r20, %r7, %r1;
setp.eq.s32 %p2, %r12, 0;
@%p2 bra $L__BB16_3;
mad.lo.s32 %r22, %r2, %r7, %r1;
cvta.to.global.u64 %rd7, %rd6;
mul.wide.s32 %rd8, %r3, 8;
add.s64 %rd9, %rd7, %rd8;
ld.global.nc.u64 %rd10, [%rd9];
cvt.u32.u64 %r23, %rd10;
mad.lo.s32 %r30, %r23, %r12, %r22;
$L__BB16_3:
mad.lo.s32 %r24, %r2, %r9, %r1;
mad.lo.s32 %r25, %r3, %r10, %r24;
cvta.to.global.u64 %rd11, %rd3;
mul.wide.s32 %rd12, %r25, 4;
add.s64 %rd1, %rd11, %rd12;
cvta.to.global.u64 %rd13, %rd4;
mul.wide.s32 %rd14, %r30, 2;
add.s64 %rd2, %rd13, %rd14;
setp.lt.s32 %p3, %r1, %r11;
@%p3 bra $L__BB16_5;
bra.uni $L__BB16_4;
$L__BB16_5:
cvta.to.global.u64 %rd15, %rd5;
mul.wide.s32 %rd16, %r3, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.nc.u32 %r26, [%rd17];
cvt.rn.f32.s32 %f17, %r26;
cvt.rn.f32.s32 %f18, %r1;
mov.f32 %f19, 0f40000000;
div.approx.ftz.f32 %f20, %f18, %f19;
lg2.approx.ftz.f32 %f21, %f14;
mul.ftz.f32 %f22, %f20, %f21;
ex2.approx.ftz.f32 %f23, %f22;
mul.ftz.f32 %f24, %f23, %f17;
mov.f32 %f25, 0f3F800000;
div.approx.ftz.f32 %f1, %f24, %f25;
mul.ftz.f32 %f56, %f1, %f9;
setp.eq.ftz.f32 %p4, %f10, 0f00000000;
@%p4 bra $L__BB16_7;
shr.u32 %r27, %r1, 31;
add.s32 %r28, %r1, %r27;
shr.s32 %r29, %r28, 1;
cvt.rn.f32.s32 %f26, %r29;
sub.ftz.f32 %f27, %f26, %f12;
sub.ftz.f32 %f28, %f13, %f12;
mov.f32 %f29, 0f3A83126F;
max.ftz.f32 %f30, %f29, %f28;
div.approx.ftz.f32 %f31, %f27, %f30;
mov.f32 %f32, 0f00000000;
max.ftz.f32 %f33, %f32, %f31;
min.ftz.f32 %f35, %f25, %f33;
sub.ftz.f32 %f36, %f25, %f35;
mul.ftz.f32 %f37, %f36, %f10;
sub.ftz.f32 %f38, %f25, %f37;
mul.ftz.f32 %f39, %f56, %f38;
fma.rn.ftz.f32 %f56, %f1, %f37, %f39;
rcp.approx.ftz.f32 %f40, %f9;
lg2.approx.ftz.f32 %f41, %f40;
mul.ftz.f32 %f42, %f41, 0f3F317218;
fma.rn.ftz.f32 %f43, %f42, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f55, %f43, %f55;
$L__BB16_7:
cos.approx.ftz.f32 %f46, %f56;
mul.ftz.f32 %f47, %f55, %f46;
sin.approx.ftz.f32 %f48, %f56;
mul.ftz.f32 %f49, %f55, %f48;
ld.global.nc.f32 %f50, [%rd1];
mul.ftz.f32 %f51, %f47, %f50;
ld.global.nc.f32 %f52, [%rd1+4];
mul.ftz.f32 %f53, %f49, %f52;
sub.ftz.f32 %f44, %f51, %f53;
mul.ftz.f32 %f54, %f47, %f52;
fma.rn.ftz.f32 %f45, %f50, %f49, %f54;
{ cvt.rn.f16.f32 %rs4, %f45;}
{ cvt.rn.f16.f32 %rs3, %f44;}
st.global.v2.u16 [%rd2], {%rs3, %rs4};
bra.uni $L__BB16_8;
$L__BB16_4:
ld.global.nc.f32 %f15, [%rd1];
ld.global.nc.f32 %f16, [%rd1+4];
{ cvt.rn.f16.f32 %rs2, %f16;}
{ cvt.rn.f16.f32 %rs1, %f15;}
st.global.v2.u16 [%rd2], {%rs1, %rs2};
$L__BB16_8:
ret;
}
)PTX"
