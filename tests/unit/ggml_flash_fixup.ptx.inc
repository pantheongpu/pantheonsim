R"PTX(.version 9.0
.target sm_86
.address_size 64

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<69>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r21;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r28, %r6, %r23;
cvt.s64.s32 %rd2, %r28;
mul.wide.s32 %rd3, %r28, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB2_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB2_3;

$L__BB2_2:
cvt.u32.u64 %r29, %rd4;
cvt.u32.u64 %r30, %rd3;
div.u32 %r31, %r30, %r29;
cvt.u64.u32 %rd37, %r31;

$L__BB2_3:
cvt.u32.u64 %r68, %rd37;
add.s32 %r32, %r4, 1;
cvt.s64.s32 %rd23, %r32;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB2_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB2_6;

$L__BB2_5:
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd8;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd38, %r35;

$L__BB2_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r36, %r8, %r3;
div.s32 %r9, %r68, %r3;
setp.ne.s32 %p6, %r9, %r36;
mov.pred %p18, 0;
@%p6 bra $L__BB2_8;

rem.s32 %r37, %r8, %r3;
setp.ne.s32 %p18, %r37, 0;

$L__BB2_8:
setp.eq.s32 %p7, %r68, %r8;
rem.s32 %r38, %r68, %r3;
setp.eq.s32 %p8, %r38, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB2_22;

div.s32 %r10, %r68, %r6;
mul.lo.s32 %r39, %r10, %r6;
sub.s32 %r40, %r68, %r39;
div.s32 %r11, %r40, %r5;
mul.lo.s32 %r41, %r11, %r5;
sub.s32 %r42, %r40, %r41;
div.s32 %r43, %r42, %r3;
add.s32 %r12, %r43, %r1;
setp.ge.s32 %p11, %r12, %r21;
@%p11 bra $L__BB2_22;

mov.u32 %r44, %ctaid.z;
mov.u32 %r45, %tid.x;
cvt.u32.u64 %r46, %rd4;
mad.lo.s32 %r47, %r10, %r21, %r12;
add.s32 %r48, %r11, %r44;
mad.lo.s32 %r49, %r47, %r22, %r48;
shl.b32 %r50, %r49, 6;
add.s32 %r51, %r50, %r45;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r51, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
add.s32 %r52, %r1, %r44;
add.s32 %r53, %r52, %r4;
mul.wide.s32 %rd27, %r53, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
add.s32 %r54, %r46, %r44;
add.s32 %r55, %r54, %r1;
add.s32 %r56, %r55, %r4;
add.s32 %r67, %r56, -1;
shl.b32 %r57, %r53, 6;
add.s32 %r58, %r45, %r57;
add.s32 %r66, %r58, -64;
add.s32 %r59, %r4, -1;
cvt.s64.s32 %rd29, %r59;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r60, %r2, 2;
cvt.u64.u32 %rd14, %r60;
bra.uni $L__BB2_11;

$L__BB2_23:
add.s32 %r67, %r67, -1;
add.s32 %r66, %r66, -64;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r68, %r18;

$L__BB2_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB2_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB2_14;

$L__BB2_13:
cvt.u32.u64 %r62, %rd39;
div.u32 %r63, %r62, %r46;
cvt.u64.u32 %rd40, %r63;

$L__BB2_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r68, %r18;
@%p13 bra $L__BB2_23;

cvt.s64.s32 %rd31, %r66;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r67, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB2_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB2_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB2_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB2_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r64, %r18, %r3;
setp.eq.s32 %p16, %r64, 0;
@%p16 bra $L__BB2_21;

div.s32 %r65, %r18, %r3;
setp.ge.s32 %p17, %r65, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB2_23;

$L__BB2_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB2_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<79>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 1;
shr.u32 %r29, %r28, 31;
add.s32 %r30, %r28, %r29;
shr.s32 %r31, %r30, 1;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r31;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r32, %r6, %r23;
cvt.s64.s32 %rd2, %r32;
mul.wide.s32 %rd3, %r32, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB40_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB40_3;

$L__BB40_2:
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd3;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd37, %r35;

$L__BB40_3:
cvt.u32.u64 %r78, %rd37;
add.s32 %r36, %r4, 1;
cvt.s64.s32 %rd23, %r36;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB40_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB40_6;

$L__BB40_5:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd8;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd38, %r39;

$L__BB40_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r40, %r8, %r3;
div.s32 %r9, %r78, %r3;
setp.ne.s32 %p6, %r9, %r40;
mov.pred %p18, 0;
@%p6 bra $L__BB40_8;

rem.s32 %r41, %r8, %r3;
setp.ne.s32 %p18, %r41, 0;

$L__BB40_8:
setp.eq.s32 %p7, %r78, %r8;
rem.s32 %r42, %r78, %r3;
setp.eq.s32 %p8, %r42, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB40_22;

div.s32 %r10, %r78, %r6;
mul.lo.s32 %r43, %r10, %r6;
sub.s32 %r44, %r78, %r43;
div.s32 %r11, %r44, %r5;
mul.lo.s32 %r45, %r11, %r5;
sub.s32 %r46, %r44, %r45;
div.s32 %r12, %r46, %r3;
shl.b32 %r47, %r12, 1;
add.s32 %r48, %r47, %r1;
setp.ge.s32 %p11, %r48, %r21;
@%p11 bra $L__BB40_22;

mov.u32 %r49, %ctaid.z;
add.s32 %r50, %r1, %r49;
mov.u32 %r51, %tid.x;
cvt.u32.u64 %r52, %rd4;
shl.b32 %r53, %r22, 7;
mad.lo.s32 %r54, %r10, %r21, %r1;
add.s32 %r55, %r11, %r49;
mad.lo.s32 %r56, %r54, %r22, %r55;
shl.b32 %r57, %r56, 6;
mad.lo.s32 %r58, %r53, %r12, %r51;
add.s32 %r59, %r58, %r57;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r59, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r60, %r4, 1;
add.s32 %r61, %r60, %r50;
mul.wide.s32 %rd27, %r61, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r62, %r4, 7;
add.s32 %r63, %r51, %r62;
shl.b32 %r64, %r50, 6;
add.s32 %r65, %r63, %r64;
add.s32 %r77, %r65, -128;
add.s32 %r66, %r52, %r4;
shl.b32 %r67, %r66, 1;
add.s32 %r68, %r50, %r67;
add.s32 %r76, %r68, -2;
add.s32 %r69, %r4, -1;
cvt.s64.s32 %rd29, %r69;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r70, %r2, 3;
cvt.u64.u32 %rd14, %r70;
bra.uni $L__BB40_11;

$L__BB40_23:
add.s32 %r77, %r77, -128;
add.s32 %r76, %r76, -2;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r78, %r18;

$L__BB40_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB40_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB40_14;

$L__BB40_13:
cvt.u32.u64 %r72, %rd39;
div.u32 %r73, %r72, %r52;
cvt.u64.u32 %rd40, %r73;

$L__BB40_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r78, %r18;
@%p13 bra $L__BB40_23;

cvt.s64.s32 %rd31, %r77;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r76, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB40_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB40_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB40_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB40_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r74, %r18, %r3;
setp.eq.s32 %p16, %r74, 0;
@%p16 bra $L__BB40_21;

div.s32 %r75, %r18, %r3;
setp.ge.s32 %p17, %r75, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB40_23;

$L__BB40_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB40_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_6];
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
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r33, %r6, %r23;
cvt.s64.s32 %rd2, %r33;
mul.wide.s32 %rd3, %r33, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB38_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB38_3;

$L__BB38_2:
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd37, %r36;

$L__BB38_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r37, %r4, 1;
cvt.s64.s32 %rd23, %r37;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB38_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB38_6;

$L__BB38_5:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd38, %r40;

$L__BB38_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r41, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB38_8;

rem.s32 %r42, %r8, %r3;
setp.ne.s32 %p18, %r42, 0;

$L__BB38_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r43, %r79, %r3;
setp.eq.s32 %p8, %r43, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB38_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r44, %r10, %r6;
sub.s32 %r45, %r79, %r44;
div.s32 %r11, %r45, %r5;
mul.lo.s32 %r46, %r11, %r5;
sub.s32 %r47, %r45, %r46;
div.s32 %r12, %r47, %r3;
shl.b32 %r48, %r12, 2;
add.s32 %r49, %r48, %r1;
setp.ge.s32 %p11, %r49, %r21;
@%p11 bra $L__BB38_22;

mov.u32 %r50, %ctaid.z;
add.s32 %r51, %r1, %r50;
mov.u32 %r52, %tid.x;
cvt.u32.u64 %r53, %rd4;
shl.b32 %r54, %r22, 8;
mad.lo.s32 %r55, %r10, %r21, %r1;
add.s32 %r56, %r11, %r50;
mad.lo.s32 %r57, %r55, %r22, %r56;
shl.b32 %r58, %r57, 6;
mad.lo.s32 %r59, %r54, %r12, %r52;
add.s32 %r60, %r59, %r58;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r60, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r61, %r4, 2;
add.s32 %r62, %r61, %r51;
mul.wide.s32 %rd27, %r62, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r63, %r4, 8;
add.s32 %r64, %r52, %r63;
shl.b32 %r65, %r51, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r78, %r66, -256;
add.s32 %r67, %r53, %r4;
shl.b32 %r68, %r67, 2;
add.s32 %r69, %r51, %r68;
add.s32 %r77, %r69, -4;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 4;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB38_11;

$L__BB38_23:
add.s32 %r78, %r78, -256;
add.s32 %r77, %r77, -4;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB38_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB38_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB38_14;

$L__BB38_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r53;
cvt.u64.u32 %rd40, %r74;

$L__BB38_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB38_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB38_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB38_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB38_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB38_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB38_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB38_23;

$L__BB38_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB38_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 7;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 29;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 3;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r33, %r6, %r23;
cvt.s64.s32 %rd2, %r33;
mul.wide.s32 %rd3, %r33, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB44_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB44_3;

$L__BB44_2:
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd37, %r36;

$L__BB44_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r37, %r4, 1;
cvt.s64.s32 %rd23, %r37;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB44_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB44_6;

$L__BB44_5:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd38, %r40;

$L__BB44_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r41, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB44_8;

rem.s32 %r42, %r8, %r3;
setp.ne.s32 %p18, %r42, 0;

$L__BB44_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r43, %r79, %r3;
setp.eq.s32 %p8, %r43, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB44_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r44, %r10, %r6;
sub.s32 %r45, %r79, %r44;
div.s32 %r11, %r45, %r5;
mul.lo.s32 %r46, %r11, %r5;
sub.s32 %r47, %r45, %r46;
div.s32 %r12, %r47, %r3;
shl.b32 %r48, %r12, 3;
add.s32 %r49, %r48, %r1;
setp.ge.s32 %p11, %r49, %r21;
@%p11 bra $L__BB44_22;

mov.u32 %r50, %ctaid.z;
add.s32 %r51, %r1, %r50;
mov.u32 %r52, %tid.x;
cvt.u32.u64 %r53, %rd4;
shl.b32 %r54, %r22, 9;
mad.lo.s32 %r55, %r10, %r21, %r1;
add.s32 %r56, %r11, %r50;
mad.lo.s32 %r57, %r55, %r22, %r56;
shl.b32 %r58, %r57, 6;
mad.lo.s32 %r59, %r54, %r12, %r52;
add.s32 %r60, %r59, %r58;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r60, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r61, %r4, 3;
add.s32 %r62, %r61, %r51;
mul.wide.s32 %rd27, %r62, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r63, %r4, 9;
add.s32 %r64, %r52, %r63;
shl.b32 %r65, %r51, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r78, %r66, -512;
add.s32 %r67, %r53, %r4;
shl.b32 %r68, %r67, 3;
add.s32 %r69, %r51, %r68;
add.s32 %r77, %r69, -8;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 5;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB44_11;

$L__BB44_23:
add.s32 %r78, %r78, -512;
add.s32 %r77, %r77, -8;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB44_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB44_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB44_14;

$L__BB44_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r53;
cvt.u64.u32 %rd40, %r74;

$L__BB44_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB44_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB44_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB44_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB44_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB44_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB44_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB44_23;

$L__BB44_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB44_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 15;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 28;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 4;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r33, %r6, %r23;
cvt.s64.s32 %rd2, %r33;
mul.wide.s32 %rd3, %r33, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB3_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB3_3;

$L__BB3_2:
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd37, %r36;

$L__BB3_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r37, %r4, 1;
cvt.s64.s32 %rd23, %r37;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB3_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB3_6;

$L__BB3_5:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd38, %r40;

$L__BB3_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r41, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;

rem.s32 %r42, %r8, %r3;
setp.ne.s32 %p18, %r42, 0;

$L__BB3_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r43, %r79, %r3;
setp.eq.s32 %p8, %r43, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r44, %r10, %r6;
sub.s32 %r45, %r79, %r44;
div.s32 %r11, %r45, %r5;
mul.lo.s32 %r46, %r11, %r5;
sub.s32 %r47, %r45, %r46;
div.s32 %r12, %r47, %r3;
shl.b32 %r48, %r12, 4;
add.s32 %r49, %r48, %r1;
setp.ge.s32 %p11, %r49, %r21;
@%p11 bra $L__BB3_22;

mov.u32 %r50, %ctaid.z;
add.s32 %r51, %r1, %r50;
mov.u32 %r52, %tid.x;
cvt.u32.u64 %r53, %rd4;
shl.b32 %r54, %r22, 10;
mad.lo.s32 %r55, %r10, %r21, %r1;
add.s32 %r56, %r11, %r50;
mad.lo.s32 %r57, %r55, %r22, %r56;
shl.b32 %r58, %r57, 6;
mad.lo.s32 %r59, %r54, %r12, %r52;
add.s32 %r60, %r59, %r58;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r60, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r61, %r4, 4;
add.s32 %r62, %r61, %r51;
mul.wide.s32 %rd27, %r62, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r63, %r4, 10;
add.s32 %r64, %r52, %r63;
shl.b32 %r65, %r51, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r78, %r66, -1024;
add.s32 %r67, %r53, %r4;
shl.b32 %r68, %r67, 4;
add.s32 %r69, %r51, %r68;
add.s32 %r77, %r69, -16;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 6;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB3_11;

$L__BB3_23:
add.s32 %r78, %r78, -1024;
add.s32 %r77, %r77, -16;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB3_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB3_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB3_14;

$L__BB3_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r53;
cvt.u64.u32 %rd40, %r74;

$L__BB3_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB3_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB3_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB3_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB3_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB3_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB3_23;

$L__BB3_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB3_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 31;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 27;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 5;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r33, %r6, %r23;
cvt.s64.s32 %rd2, %r33;
mul.wide.s32 %rd3, %r33, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB28_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB28_3;

$L__BB28_2:
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd37, %r36;

$L__BB28_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r37, %r4, 1;
cvt.s64.s32 %rd23, %r37;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB28_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB28_6;

$L__BB28_5:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd38, %r40;

$L__BB28_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r41, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB28_8;

rem.s32 %r42, %r8, %r3;
setp.ne.s32 %p18, %r42, 0;

$L__BB28_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r43, %r79, %r3;
setp.eq.s32 %p8, %r43, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB28_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r44, %r10, %r6;
sub.s32 %r45, %r79, %r44;
div.s32 %r11, %r45, %r5;
mul.lo.s32 %r46, %r11, %r5;
sub.s32 %r47, %r45, %r46;
div.s32 %r12, %r47, %r3;
shl.b32 %r48, %r12, 5;
add.s32 %r49, %r48, %r1;
setp.ge.s32 %p11, %r49, %r21;
@%p11 bra $L__BB28_22;

mov.u32 %r50, %ctaid.z;
add.s32 %r51, %r1, %r50;
mov.u32 %r52, %tid.x;
cvt.u32.u64 %r53, %rd4;
shl.b32 %r54, %r22, 11;
mad.lo.s32 %r55, %r10, %r21, %r1;
add.s32 %r56, %r11, %r50;
mad.lo.s32 %r57, %r55, %r22, %r56;
shl.b32 %r58, %r57, 6;
mad.lo.s32 %r59, %r54, %r12, %r52;
add.s32 %r60, %r59, %r58;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r60, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r61, %r4, 5;
add.s32 %r62, %r61, %r51;
mul.wide.s32 %rd27, %r62, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r63, %r4, 11;
add.s32 %r64, %r52, %r63;
shl.b32 %r65, %r51, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r78, %r66, -2048;
add.s32 %r67, %r53, %r4;
shl.b32 %r68, %r67, 5;
add.s32 %r69, %r51, %r68;
add.s32 %r77, %r69, -32;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 7;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB28_11;

$L__BB28_23:
add.s32 %r78, %r78, -2048;
add.s32 %r77, %r77, -32;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB28_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB28_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB28_14;

$L__BB28_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r53;
cvt.u64.u32 %rd40, %r74;

$L__BB28_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB28_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB28_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB28_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB28_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB28_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB28_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB28_23;

$L__BB28_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB28_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 63;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 26;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 6;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
mul.lo.s32 %r6, %r5, %r22;
mul.lo.s32 %r33, %r6, %r23;
cvt.s64.s32 %rd2, %r33;
mul.wide.s32 %rd3, %r33, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB3_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB3_3;

$L__BB3_2:
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd37, %r36;

$L__BB3_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r37, %r4, 1;
cvt.s64.s32 %rd23, %r37;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB3_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB3_6;

$L__BB3_5:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd38, %r40;

$L__BB3_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r41, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;

rem.s32 %r42, %r8, %r3;
setp.ne.s32 %p18, %r42, 0;

$L__BB3_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r43, %r79, %r3;
setp.eq.s32 %p8, %r43, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r44, %r10, %r6;
sub.s32 %r45, %r79, %r44;
div.s32 %r11, %r45, %r5;
mul.lo.s32 %r46, %r11, %r5;
sub.s32 %r47, %r45, %r46;
div.s32 %r12, %r47, %r3;
shl.b32 %r48, %r12, 6;
add.s32 %r49, %r48, %r1;
setp.ge.s32 %p11, %r49, %r21;
@%p11 bra $L__BB3_22;

mov.u32 %r50, %ctaid.z;
add.s32 %r51, %r1, %r50;
mov.u32 %r52, %tid.x;
cvt.u32.u64 %r53, %rd4;
shl.b32 %r54, %r22, 12;
mad.lo.s32 %r55, %r10, %r21, %r1;
add.s32 %r56, %r11, %r50;
mad.lo.s32 %r57, %r55, %r22, %r56;
shl.b32 %r58, %r57, 6;
mad.lo.s32 %r59, %r54, %r12, %r52;
add.s32 %r60, %r59, %r58;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r60, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r61, %r4, 6;
add.s32 %r62, %r61, %r51;
mul.wide.s32 %rd27, %r62, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r63, %r4, 12;
add.s32 %r64, %r52, %r63;
shl.b32 %r65, %r51, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r78, %r66, -4096;
add.s32 %r67, %r53, %r4;
shl.b32 %r68, %r67, 6;
add.s32 %r69, %r51, %r68;
add.s32 %r77, %r69, -64;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 8;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB3_11;

$L__BB3_23:
add.s32 %r78, %r78, -4096;
add.s32 %r77, %r77, -64;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB3_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB3_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB3_14;

$L__BB3_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r53;
cvt.u64.u32 %rd40, %r74;

$L__BB3_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB3_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB3_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB3_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB3_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB3_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB3_23;

$L__BB3_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB3_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<80>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r21;
shr.u32 %r28, %r22, 31;
add.s32 %r29, %r22, %r28;
shr.s32 %r30, %r29, 1;
mul.lo.s32 %r6, %r5, %r30;
mul.lo.s32 %r31, %r6, %r23;
cvt.s64.s32 %rd2, %r31;
mul.wide.s32 %rd3, %r31, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB29_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB29_3;

$L__BB29_2:
cvt.u32.u64 %r32, %rd4;
cvt.u32.u64 %r33, %rd3;
div.u32 %r34, %r33, %r32;
cvt.u64.u32 %rd37, %r34;

$L__BB29_3:
cvt.u32.u64 %r79, %rd37;
add.s32 %r35, %r4, 1;
cvt.s64.s32 %rd23, %r35;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB29_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB29_6;

$L__BB29_5:
cvt.u32.u64 %r36, %rd4;
cvt.u32.u64 %r37, %rd8;
div.u32 %r38, %r37, %r36;
cvt.u64.u32 %rd38, %r38;

$L__BB29_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r39, %r8, %r3;
div.s32 %r9, %r79, %r3;
setp.ne.s32 %p6, %r9, %r39;
mov.pred %p18, 0;
@%p6 bra $L__BB29_8;

rem.s32 %r40, %r8, %r3;
setp.ne.s32 %p18, %r40, 0;

$L__BB29_8:
setp.eq.s32 %p7, %r79, %r8;
rem.s32 %r41, %r79, %r3;
setp.eq.s32 %p8, %r41, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB29_22;

div.s32 %r10, %r79, %r6;
mul.lo.s32 %r42, %r10, %r6;
sub.s32 %r43, %r79, %r42;
div.s32 %r11, %r43, %r5;
mul.lo.s32 %r44, %r11, %r5;
sub.s32 %r45, %r43, %r44;
div.s32 %r46, %r45, %r3;
add.s32 %r12, %r46, %r1;
setp.ge.s32 %p11, %r12, %r21;
@%p11 bra $L__BB29_22;

mov.u32 %r47, %ctaid.z;
mov.u32 %r48, %tid.x;
cvt.u32.u64 %r49, %rd4;
mad.lo.s32 %r50, %r10, %r21, %r12;
mad.lo.s32 %r51, %r50, %r22, %r47;
shl.b32 %r52, %r51, 6;
shl.b32 %r53, %r11, 7;
add.s32 %r54, %r53, %r48;
add.s32 %r55, %r54, %r52;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r55, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r56, %r4, 1;
shl.b32 %r57, %r1, 1;
add.s32 %r58, %r57, %r47;
add.s32 %r59, %r58, %r56;
mul.wide.s32 %rd27, %r59, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r60, %r4, 7;
add.s32 %r61, %r48, %r60;
shl.b32 %r62, %r1, 7;
add.s32 %r63, %r61, %r62;
shl.b32 %r64, %r47, 6;
add.s32 %r65, %r63, %r64;
add.s32 %r78, %r65, -128;
add.s32 %r66, %r49, %r1;
add.s32 %r67, %r66, %r4;
shl.b32 %r68, %r67, 1;
add.s32 %r69, %r47, %r68;
add.s32 %r77, %r69, -2;
add.s32 %r70, %r4, -1;
cvt.s64.s32 %rd29, %r70;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r71, %r2, 3;
cvt.u64.u32 %rd14, %r71;
bra.uni $L__BB29_11;

$L__BB29_23:
add.s32 %r78, %r78, -128;
add.s32 %r77, %r77, -2;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r79, %r18;

$L__BB29_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB29_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB29_14;

$L__BB29_13:
cvt.u32.u64 %r73, %rd39;
div.u32 %r74, %r73, %r49;
cvt.u64.u32 %rd40, %r74;

$L__BB29_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r79, %r18;
@%p13 bra $L__BB29_23;

cvt.s64.s32 %rd31, %r78;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r77, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB29_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB29_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB29_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB29_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r75, %r18, %r3;
setp.eq.s32 %p16, %r75, 0;
@%p16 bra $L__BB29_21;

div.s32 %r76, %r18, %r3;
setp.ge.s32 %p17, %r76, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB29_23;

$L__BB29_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB29_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<88>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 1;
shr.u32 %r29, %r28, 31;
add.s32 %r30, %r28, %r29;
shr.s32 %r31, %r30, 1;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r31;
shr.u32 %r32, %r22, 31;
add.s32 %r33, %r22, %r32;
shr.s32 %r34, %r33, 1;
mul.lo.s32 %r6, %r5, %r34;
mul.lo.s32 %r35, %r6, %r23;
cvt.s64.s32 %rd2, %r35;
mul.wide.s32 %rd3, %r35, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB27_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB27_3;

$L__BB27_2:
cvt.u32.u64 %r36, %rd4;
cvt.u32.u64 %r37, %rd3;
div.u32 %r38, %r37, %r36;
cvt.u64.u32 %rd37, %r38;

$L__BB27_3:
cvt.u32.u64 %r87, %rd37;
add.s32 %r39, %r4, 1;
cvt.s64.s32 %rd23, %r39;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB27_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB27_6;

$L__BB27_5:
cvt.u32.u64 %r40, %rd4;
cvt.u32.u64 %r41, %rd8;
div.u32 %r42, %r41, %r40;
cvt.u64.u32 %rd38, %r42;

$L__BB27_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r43, %r8, %r3;
div.s32 %r9, %r87, %r3;
setp.ne.s32 %p6, %r9, %r43;
mov.pred %p18, 0;
@%p6 bra $L__BB27_8;

rem.s32 %r44, %r8, %r3;
setp.ne.s32 %p18, %r44, 0;

$L__BB27_8:
setp.eq.s32 %p7, %r87, %r8;
rem.s32 %r45, %r87, %r3;
setp.eq.s32 %p8, %r45, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB27_22;

div.s32 %r10, %r87, %r6;
mul.lo.s32 %r46, %r10, %r6;
sub.s32 %r47, %r87, %r46;
div.s32 %r11, %r47, %r5;
mul.lo.s32 %r48, %r11, %r5;
sub.s32 %r49, %r47, %r48;
div.s32 %r12, %r49, %r3;
shl.b32 %r50, %r12, 1;
add.s32 %r51, %r50, %r1;
setp.ge.s32 %p11, %r51, %r21;
@%p11 bra $L__BB27_22;

shl.b32 %r52, %r1, 1;
mov.u32 %r53, %ctaid.z;
mov.u32 %r54, %tid.x;
cvt.u32.u64 %r55, %rd4;
shl.b32 %r56, %r21, 6;
mad.lo.s32 %r57, %r1, %r22, %r53;
shl.b32 %r58, %r57, 6;
shl.b32 %r59, %r12, 7;
mad.lo.s32 %r60, %r56, %r10, %r59;
add.s32 %r61, %r58, %r54;
shl.b32 %r62, %r11, 7;
add.s32 %r63, %r61, %r62;
mad.lo.s32 %r64, %r60, %r22, %r63;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r64, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r65, %r4, 2;
add.s32 %r66, %r52, %r53;
add.s32 %r67, %r66, %r65;
mul.wide.s32 %rd27, %r67, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r68, %r4, 8;
add.s32 %r69, %r54, %r68;
shl.b32 %r70, %r1, 7;
add.s32 %r71, %r69, %r70;
shl.b32 %r72, %r53, 6;
add.s32 %r73, %r71, %r72;
add.s32 %r86, %r73, -256;
add.s32 %r74, %r55, %r4;
shl.b32 %r75, %r74, 2;
add.s32 %r76, %r53, %r75;
add.s32 %r77, %r76, %r52;
add.s32 %r85, %r77, -4;
add.s32 %r78, %r4, -1;
cvt.s64.s32 %rd29, %r78;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r79, %r2, 4;
cvt.u64.u32 %rd14, %r79;
bra.uni $L__BB27_11;

$L__BB27_23:
add.s32 %r86, %r86, -256;
add.s32 %r85, %r85, -4;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r87, %r18;

$L__BB27_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB27_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB27_14;

$L__BB27_13:
cvt.u32.u64 %r81, %rd39;
div.u32 %r82, %r81, %r55;
cvt.u64.u32 %rd40, %r82;

$L__BB27_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r87, %r18;
@%p13 bra $L__BB27_23;

cvt.s64.s32 %rd31, %r86;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r85, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB27_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB27_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB27_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB27_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r83, %r18, %r3;
setp.eq.s32 %p16, %r83, 0;
@%p16 bra $L__BB27_21;

div.s32 %r84, %r18, %r3;
setp.ge.s32 %p17, %r84, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB27_23;

$L__BB27_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB27_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 7;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 29;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 3;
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
@%p3 bra $L__BB23_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB23_3;

$L__BB23_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB23_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB23_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB23_6;

$L__BB23_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB23_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB23_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB23_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB23_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 3;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB23_22;

shl.b32 %r53, %r1, 1;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 9;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 7;
add.s32 %r64, %r62, %r63;
mad.lo.s32 %r65, %r61, %r22, %r64;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r65, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r66, %r4, 4;
add.s32 %r67, %r53, %r54;
add.s32 %r68, %r67, %r66;
mul.wide.s32 %rd27, %r68, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r69, %r4, 10;
add.s32 %r70, %r55, %r69;
shl.b32 %r71, %r1, 7;
add.s32 %r72, %r70, %r71;
shl.b32 %r73, %r54, 6;
add.s32 %r74, %r72, %r73;
add.s32 %r87, %r74, -1024;
add.s32 %r75, %r56, %r4;
shl.b32 %r76, %r75, 4;
add.s32 %r77, %r54, %r76;
add.s32 %r78, %r77, %r53;
add.s32 %r86, %r78, -16;
add.s32 %r79, %r4, -1;
cvt.s64.s32 %rd29, %r79;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r80, %r2, 6;
cvt.u64.u32 %rd14, %r80;
bra.uni $L__BB23_11;

$L__BB23_23:
add.s32 %r87, %r87, -1024;
add.s32 %r86, %r86, -16;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB23_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB23_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB23_14;

$L__BB23_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB23_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB23_23;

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
@%p14 bra $L__BB23_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB23_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB23_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB23_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB23_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB23_23;

$L__BB23_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB23_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 15;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 28;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 4;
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
@%p3 bra $L__BB21_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB21_3;

$L__BB21_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB21_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB21_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB21_6;

$L__BB21_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB21_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB21_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB21_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB21_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 4;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB21_22;

shl.b32 %r53, %r1, 1;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 10;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 7;
add.s32 %r64, %r62, %r63;
mad.lo.s32 %r65, %r61, %r22, %r64;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r65, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r66, %r4, 5;
add.s32 %r67, %r53, %r54;
add.s32 %r68, %r67, %r66;
mul.wide.s32 %rd27, %r68, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r69, %r4, 11;
add.s32 %r70, %r55, %r69;
shl.b32 %r71, %r1, 7;
add.s32 %r72, %r70, %r71;
shl.b32 %r73, %r54, 6;
add.s32 %r74, %r72, %r73;
add.s32 %r87, %r74, -2048;
add.s32 %r75, %r56, %r4;
shl.b32 %r76, %r75, 5;
add.s32 %r77, %r54, %r76;
add.s32 %r78, %r77, %r53;
add.s32 %r86, %r78, -32;
add.s32 %r79, %r4, -1;
cvt.s64.s32 %rd29, %r79;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r80, %r2, 7;
cvt.u64.u32 %rd14, %r80;
bra.uni $L__BB21_11;

$L__BB21_23:
add.s32 %r87, %r87, -2048;
add.s32 %r86, %r86, -32;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB21_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB21_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB21_14;

$L__BB21_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB21_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB21_23;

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
@%p14 bra $L__BB21_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB21_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB21_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB21_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB21_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB21_23;

$L__BB21_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB21_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_6];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_3];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 31;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 27;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 5;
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
@%p3 bra $L__BB3_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB3_3;

$L__BB3_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB3_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB3_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB3_6;

$L__BB3_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB3_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB3_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 5;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB3_22;

shl.b32 %r53, %r1, 1;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 11;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 7;
add.s32 %r64, %r62, %r63;
mad.lo.s32 %r65, %r61, %r22, %r64;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r65, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r66, %r4, 6;
add.s32 %r67, %r53, %r54;
add.s32 %r68, %r67, %r66;
mul.wide.s32 %rd27, %r68, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r69, %r4, 12;
add.s32 %r70, %r55, %r69;
shl.b32 %r71, %r1, 7;
add.s32 %r72, %r70, %r71;
shl.b32 %r73, %r54, 6;
add.s32 %r74, %r72, %r73;
add.s32 %r87, %r74, -4096;
add.s32 %r75, %r56, %r4;
shl.b32 %r76, %r75, 6;
add.s32 %r77, %r54, %r76;
add.s32 %r78, %r77, %r53;
add.s32 %r86, %r78, -64;
add.s32 %r79, %r4, -1;
cvt.s64.s32 %rd29, %r79;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r80, %r2, 8;
cvt.u64.u32 %rd14, %r80;
bra.uni $L__BB3_11;

$L__BB3_23:
add.s32 %r87, %r87, -4096;
add.s32 %r86, %r86, -64;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB3_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB3_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB3_14;

$L__BB3_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB3_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB3_23;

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
@%p14 bra $L__BB3_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB3_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB3_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB3_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB3_23;

$L__BB3_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB3_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<81>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r21;
shr.s32 %r28, %r22, 31;
shr.u32 %r29, %r28, 30;
add.s32 %r30, %r22, %r29;
shr.s32 %r31, %r30, 2;
mul.lo.s32 %r6, %r5, %r31;
mul.lo.s32 %r32, %r6, %r23;
cvt.s64.s32 %rd2, %r32;
mul.wide.s32 %rd3, %r32, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB18_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB18_3;

$L__BB18_2:
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd3;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd37, %r35;

$L__BB18_3:
cvt.u32.u64 %r80, %rd37;
add.s32 %r36, %r4, 1;
cvt.s64.s32 %rd23, %r36;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB18_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB18_6;

$L__BB18_5:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd8;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd38, %r39;

$L__BB18_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r40, %r8, %r3;
div.s32 %r9, %r80, %r3;
setp.ne.s32 %p6, %r9, %r40;
mov.pred %p18, 0;
@%p6 bra $L__BB18_8;

rem.s32 %r41, %r8, %r3;
setp.ne.s32 %p18, %r41, 0;

$L__BB18_8:
setp.eq.s32 %p7, %r80, %r8;
rem.s32 %r42, %r80, %r3;
setp.eq.s32 %p8, %r42, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB18_22;

div.s32 %r10, %r80, %r6;
mul.lo.s32 %r43, %r10, %r6;
sub.s32 %r44, %r80, %r43;
div.s32 %r11, %r44, %r5;
mul.lo.s32 %r45, %r11, %r5;
sub.s32 %r46, %r44, %r45;
div.s32 %r47, %r46, %r3;
add.s32 %r12, %r47, %r1;
setp.ge.s32 %p11, %r12, %r21;
@%p11 bra $L__BB18_22;

mov.u32 %r48, %ctaid.z;
mov.u32 %r49, %tid.x;
cvt.u32.u64 %r50, %rd4;
mad.lo.s32 %r51, %r10, %r21, %r12;
mad.lo.s32 %r52, %r51, %r22, %r48;
shl.b32 %r53, %r52, 6;
shl.b32 %r54, %r11, 8;
add.s32 %r55, %r54, %r49;
add.s32 %r56, %r55, %r53;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r56, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r57, %r4, 2;
shl.b32 %r58, %r1, 2;
add.s32 %r59, %r58, %r48;
add.s32 %r60, %r59, %r57;
mul.wide.s32 %rd27, %r60, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r61, %r4, 8;
add.s32 %r62, %r49, %r61;
shl.b32 %r63, %r1, 8;
add.s32 %r64, %r62, %r63;
shl.b32 %r65, %r48, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r79, %r66, -256;
add.s32 %r67, %r50, %r1;
add.s32 %r68, %r67, %r4;
shl.b32 %r69, %r68, 2;
add.s32 %r70, %r48, %r69;
add.s32 %r78, %r70, -4;
add.s32 %r71, %r4, -1;
cvt.s64.s32 %rd29, %r71;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r72, %r2, 4;
cvt.u64.u32 %rd14, %r72;
bra.uni $L__BB18_11;

$L__BB18_23:
add.s32 %r79, %r79, -256;
add.s32 %r78, %r78, -4;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r80, %r18;

$L__BB18_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB18_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB18_14;

$L__BB18_13:
cvt.u32.u64 %r74, %rd39;
div.u32 %r75, %r74, %r50;
cvt.u64.u32 %rd40, %r75;

$L__BB18_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r80, %r18;
@%p13 bra $L__BB18_23;

cvt.s64.s32 %rd31, %r79;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r78, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB18_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB18_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB18_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB18_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r76, %r18, %r3;
setp.eq.s32 %p16, %r76, 0;
@%p16 bra $L__BB18_21;

div.s32 %r77, %r18, %r3;
setp.ge.s32 %p17, %r77, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB18_23;

$L__BB18_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB18_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 1;
shr.u32 %r29, %r28, 31;
add.s32 %r30, %r28, %r29;
shr.s32 %r31, %r30, 1;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r31;
shr.s32 %r32, %r22, 31;
shr.u32 %r33, %r32, 30;
add.s32 %r34, %r22, %r33;
shr.s32 %r35, %r34, 2;
mul.lo.s32 %r6, %r5, %r35;
mul.lo.s32 %r36, %r6, %r23;
cvt.s64.s32 %rd2, %r36;
mul.wide.s32 %rd3, %r36, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB16_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB16_3;

$L__BB16_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB16_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB16_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB16_6;

$L__BB16_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB16_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB16_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB16_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB16_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 1;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB16_22;

shl.b32 %r53, %r1, 2;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 7;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 8;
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
shl.b32 %r71, %r1, 8;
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
bra.uni $L__BB16_11;

$L__BB16_23:
add.s32 %r87, %r87, -512;
add.s32 %r86, %r86, -8;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB16_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB16_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB16_14;

$L__BB16_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB16_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB16_23;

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
@%p14 bra $L__BB16_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB16_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB16_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB16_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB16_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB16_23;

$L__BB16_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB16_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<90>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_6];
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
shr.s32 %r33, %r22, 31;
shr.u32 %r34, %r33, 30;
add.s32 %r35, %r22, %r34;
shr.s32 %r36, %r35, 2;
mul.lo.s32 %r6, %r5, %r36;
mul.lo.s32 %r37, %r6, %r23;
cvt.s64.s32 %rd2, %r37;
mul.wide.s32 %rd3, %r37, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB14_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB14_3;

$L__BB14_2:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;

$L__BB14_3:
cvt.u32.u64 %r89, %rd37;
add.s32 %r41, %r4, 1;
cvt.s64.s32 %rd23, %r41;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB14_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB14_6;

$L__BB14_5:
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd38, %r44;

$L__BB14_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r45, %r8, %r3;
div.s32 %r9, %r89, %r3;
setp.ne.s32 %p6, %r9, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB14_8;

rem.s32 %r46, %r8, %r3;
setp.ne.s32 %p18, %r46, 0;

$L__BB14_8:
setp.eq.s32 %p7, %r89, %r8;
rem.s32 %r47, %r89, %r3;
setp.eq.s32 %p8, %r47, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB14_22;

div.s32 %r10, %r89, %r6;
mul.lo.s32 %r48, %r10, %r6;
sub.s32 %r49, %r89, %r48;
div.s32 %r11, %r49, %r5;
mul.lo.s32 %r50, %r11, %r5;
sub.s32 %r51, %r49, %r50;
div.s32 %r12, %r51, %r3;
shl.b32 %r52, %r12, 2;
add.s32 %r53, %r52, %r1;
setp.ge.s32 %p11, %r53, %r21;
@%p11 bra $L__BB14_22;

shl.b32 %r54, %r1, 2;
mov.u32 %r55, %ctaid.z;
mov.u32 %r56, %tid.x;
cvt.u32.u64 %r57, %rd4;
shl.b32 %r58, %r21, 6;
mad.lo.s32 %r59, %r1, %r22, %r55;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r12, 8;
mad.lo.s32 %r62, %r58, %r10, %r61;
add.s32 %r63, %r60, %r56;
shl.b32 %r64, %r11, 8;
add.s32 %r65, %r63, %r64;
mad.lo.s32 %r66, %r62, %r22, %r65;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r66, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r67, %r4, 4;
add.s32 %r68, %r54, %r55;
add.s32 %r69, %r68, %r67;
mul.wide.s32 %rd27, %r69, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r70, %r4, 10;
add.s32 %r71, %r56, %r70;
shl.b32 %r72, %r1, 8;
add.s32 %r73, %r71, %r72;
shl.b32 %r74, %r55, 6;
add.s32 %r75, %r73, %r74;
add.s32 %r88, %r75, -1024;
add.s32 %r76, %r57, %r4;
shl.b32 %r77, %r76, 4;
add.s32 %r78, %r55, %r77;
add.s32 %r79, %r78, %r54;
add.s32 %r87, %r79, -16;
add.s32 %r80, %r4, -1;
cvt.s64.s32 %rd29, %r80;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r81, %r2, 6;
cvt.u64.u32 %rd14, %r81;
bra.uni $L__BB14_11;

$L__BB14_23:
add.s32 %r88, %r88, -1024;
add.s32 %r87, %r87, -16;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r89, %r18;

$L__BB14_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB14_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB14_14;

$L__BB14_13:
cvt.u32.u64 %r83, %rd39;
div.u32 %r84, %r83, %r57;
cvt.u64.u32 %rd40, %r84;

$L__BB14_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r89, %r18;
@%p13 bra $L__BB14_23;

cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r87, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB14_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB14_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB14_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB14_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r85, %r18, %r3;
setp.eq.s32 %p16, %r85, 0;
@%p16 bra $L__BB14_21;

div.s32 %r86, %r18, %r3;
setp.ge.s32 %p17, %r86, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB14_23;

$L__BB14_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB14_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<90>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 7;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 29;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 3;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
shr.s32 %r33, %r22, 31;
shr.u32 %r34, %r33, 30;
add.s32 %r35, %r22, %r34;
shr.s32 %r36, %r35, 2;
mul.lo.s32 %r6, %r5, %r36;
mul.lo.s32 %r37, %r6, %r23;
cvt.s64.s32 %rd2, %r37;
mul.wide.s32 %rd3, %r37, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB12_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB12_3;

$L__BB12_2:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;

$L__BB12_3:
cvt.u32.u64 %r89, %rd37;
add.s32 %r41, %r4, 1;
cvt.s64.s32 %rd23, %r41;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB12_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB12_6;

$L__BB12_5:
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd38, %r44;

$L__BB12_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r45, %r8, %r3;
div.s32 %r9, %r89, %r3;
setp.ne.s32 %p6, %r9, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB12_8;

rem.s32 %r46, %r8, %r3;
setp.ne.s32 %p18, %r46, 0;

$L__BB12_8:
setp.eq.s32 %p7, %r89, %r8;
rem.s32 %r47, %r89, %r3;
setp.eq.s32 %p8, %r47, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB12_22;

div.s32 %r10, %r89, %r6;
mul.lo.s32 %r48, %r10, %r6;
sub.s32 %r49, %r89, %r48;
div.s32 %r11, %r49, %r5;
mul.lo.s32 %r50, %r11, %r5;
sub.s32 %r51, %r49, %r50;
div.s32 %r12, %r51, %r3;
shl.b32 %r52, %r12, 3;
add.s32 %r53, %r52, %r1;
setp.ge.s32 %p11, %r53, %r21;
@%p11 bra $L__BB12_22;

shl.b32 %r54, %r1, 2;
mov.u32 %r55, %ctaid.z;
mov.u32 %r56, %tid.x;
cvt.u32.u64 %r57, %rd4;
shl.b32 %r58, %r21, 6;
mad.lo.s32 %r59, %r1, %r22, %r55;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r12, 9;
mad.lo.s32 %r62, %r58, %r10, %r61;
add.s32 %r63, %r60, %r56;
shl.b32 %r64, %r11, 8;
add.s32 %r65, %r63, %r64;
mad.lo.s32 %r66, %r62, %r22, %r65;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r66, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r67, %r4, 5;
add.s32 %r68, %r54, %r55;
add.s32 %r69, %r68, %r67;
mul.wide.s32 %rd27, %r69, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r70, %r4, 11;
add.s32 %r71, %r56, %r70;
shl.b32 %r72, %r1, 8;
add.s32 %r73, %r71, %r72;
shl.b32 %r74, %r55, 6;
add.s32 %r75, %r73, %r74;
add.s32 %r88, %r75, -2048;
add.s32 %r76, %r57, %r4;
shl.b32 %r77, %r76, 5;
add.s32 %r78, %r55, %r77;
add.s32 %r79, %r78, %r54;
add.s32 %r87, %r79, -32;
add.s32 %r80, %r4, -1;
cvt.s64.s32 %rd29, %r80;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r81, %r2, 7;
cvt.u64.u32 %rd14, %r81;
bra.uni $L__BB12_11;

$L__BB12_23:
add.s32 %r88, %r88, -2048;
add.s32 %r87, %r87, -32;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r89, %r18;

$L__BB12_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB12_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB12_14;

$L__BB12_13:
cvt.u32.u64 %r83, %rd39;
div.u32 %r84, %r83, %r57;
cvt.u64.u32 %rd40, %r84;

$L__BB12_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r89, %r18;
@%p13 bra $L__BB12_23;

cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r87, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB12_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB12_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB12_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB12_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r85, %r18, %r3;
setp.eq.s32 %p16, %r85, 0;
@%p16 bra $L__BB12_21;

div.s32 %r86, %r18, %r3;
setp.ge.s32 %p17, %r86, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB12_23;

$L__BB12_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB12_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<90>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 15;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 28;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 4;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
shr.s32 %r33, %r22, 31;
shr.u32 %r34, %r33, 30;
add.s32 %r35, %r22, %r34;
shr.s32 %r36, %r35, 2;
mul.lo.s32 %r6, %r5, %r36;
mul.lo.s32 %r37, %r6, %r23;
cvt.s64.s32 %rd2, %r37;
mul.wide.s32 %rd3, %r37, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB3_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB3_3;

$L__BB3_2:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;

$L__BB3_3:
cvt.u32.u64 %r89, %rd37;
add.s32 %r41, %r4, 1;
cvt.s64.s32 %rd23, %r41;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB3_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB3_6;

$L__BB3_5:
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd38, %r44;

$L__BB3_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r45, %r8, %r3;
div.s32 %r9, %r89, %r3;
setp.ne.s32 %p6, %r9, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;

rem.s32 %r46, %r8, %r3;
setp.ne.s32 %p18, %r46, 0;

$L__BB3_8:
setp.eq.s32 %p7, %r89, %r8;
rem.s32 %r47, %r89, %r3;
setp.eq.s32 %p8, %r47, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;

div.s32 %r10, %r89, %r6;
mul.lo.s32 %r48, %r10, %r6;
sub.s32 %r49, %r89, %r48;
div.s32 %r11, %r49, %r5;
mul.lo.s32 %r50, %r11, %r5;
sub.s32 %r51, %r49, %r50;
div.s32 %r12, %r51, %r3;
shl.b32 %r52, %r12, 4;
add.s32 %r53, %r52, %r1;
setp.ge.s32 %p11, %r53, %r21;
@%p11 bra $L__BB3_22;

shl.b32 %r54, %r1, 2;
mov.u32 %r55, %ctaid.z;
mov.u32 %r56, %tid.x;
cvt.u32.u64 %r57, %rd4;
shl.b32 %r58, %r21, 6;
mad.lo.s32 %r59, %r1, %r22, %r55;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r12, 10;
mad.lo.s32 %r62, %r58, %r10, %r61;
add.s32 %r63, %r60, %r56;
shl.b32 %r64, %r11, 8;
add.s32 %r65, %r63, %r64;
mad.lo.s32 %r66, %r62, %r22, %r65;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r66, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r67, %r4, 6;
add.s32 %r68, %r54, %r55;
add.s32 %r69, %r68, %r67;
mul.wide.s32 %rd27, %r69, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r70, %r4, 12;
add.s32 %r71, %r56, %r70;
shl.b32 %r72, %r1, 8;
add.s32 %r73, %r71, %r72;
shl.b32 %r74, %r55, 6;
add.s32 %r75, %r73, %r74;
add.s32 %r88, %r75, -4096;
add.s32 %r76, %r57, %r4;
shl.b32 %r77, %r76, 6;
add.s32 %r78, %r55, %r77;
add.s32 %r79, %r78, %r54;
add.s32 %r87, %r79, -64;
add.s32 %r80, %r4, -1;
cvt.s64.s32 %rd29, %r80;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r81, %r2, 8;
cvt.u64.u32 %rd14, %r81;
bra.uni $L__BB3_11;

$L__BB3_23:
add.s32 %r88, %r88, -4096;
add.s32 %r87, %r87, -64;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r89, %r18;

$L__BB3_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB3_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB3_14;

$L__BB3_13:
cvt.u32.u64 %r83, %rd39;
div.u32 %r84, %r83, %r57;
cvt.u64.u32 %rd40, %r84;

$L__BB3_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r89, %r18;
@%p13 bra $L__BB3_23;

cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r87, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB3_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB3_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB3_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r85, %r18, %r3;
setp.eq.s32 %p16, %r85, 0;
@%p16 bra $L__BB3_21;

div.s32 %r86, %r18, %r3;
setp.ge.s32 %p17, %r86, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB3_23;

$L__BB3_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB3_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<81>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r21;
shr.s32 %r28, %r22, 31;
shr.u32 %r29, %r28, 29;
add.s32 %r30, %r22, %r29;
shr.s32 %r31, %r30, 3;
mul.lo.s32 %r6, %r5, %r31;
mul.lo.s32 %r32, %r6, %r23;
cvt.s64.s32 %rd2, %r32;
mul.wide.s32 %rd3, %r32, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB9_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB9_3;

$L__BB9_2:
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd3;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd37, %r35;

$L__BB9_3:
cvt.u32.u64 %r80, %rd37;
add.s32 %r36, %r4, 1;
cvt.s64.s32 %rd23, %r36;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB9_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB9_6;

$L__BB9_5:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd8;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd38, %r39;

$L__BB9_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r40, %r8, %r3;
div.s32 %r9, %r80, %r3;
setp.ne.s32 %p6, %r9, %r40;
mov.pred %p18, 0;
@%p6 bra $L__BB9_8;

rem.s32 %r41, %r8, %r3;
setp.ne.s32 %p18, %r41, 0;

$L__BB9_8:
setp.eq.s32 %p7, %r80, %r8;
rem.s32 %r42, %r80, %r3;
setp.eq.s32 %p8, %r42, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB9_22;

div.s32 %r10, %r80, %r6;
mul.lo.s32 %r43, %r10, %r6;
sub.s32 %r44, %r80, %r43;
div.s32 %r11, %r44, %r5;
mul.lo.s32 %r45, %r11, %r5;
sub.s32 %r46, %r44, %r45;
div.s32 %r47, %r46, %r3;
add.s32 %r12, %r47, %r1;
setp.ge.s32 %p11, %r12, %r21;
@%p11 bra $L__BB9_22;

mov.u32 %r48, %ctaid.z;
mov.u32 %r49, %tid.x;
cvt.u32.u64 %r50, %rd4;
mad.lo.s32 %r51, %r10, %r21, %r12;
mad.lo.s32 %r52, %r51, %r22, %r48;
shl.b32 %r53, %r52, 6;
shl.b32 %r54, %r11, 9;
add.s32 %r55, %r54, %r49;
add.s32 %r56, %r55, %r53;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r56, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r57, %r4, 3;
shl.b32 %r58, %r1, 3;
add.s32 %r59, %r58, %r48;
add.s32 %r60, %r59, %r57;
mul.wide.s32 %rd27, %r60, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r61, %r4, 9;
add.s32 %r62, %r49, %r61;
shl.b32 %r63, %r1, 9;
add.s32 %r64, %r62, %r63;
shl.b32 %r65, %r48, 6;
add.s32 %r66, %r64, %r65;
add.s32 %r79, %r66, -512;
add.s32 %r67, %r50, %r1;
add.s32 %r68, %r67, %r4;
shl.b32 %r69, %r68, 3;
add.s32 %r70, %r48, %r69;
add.s32 %r78, %r70, -8;
add.s32 %r71, %r4, -1;
cvt.s64.s32 %rd29, %r71;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r72, %r2, 5;
cvt.u64.u32 %rd14, %r72;
bra.uni $L__BB9_11;

$L__BB9_23:
add.s32 %r79, %r79, -512;
add.s32 %r78, %r78, -8;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r80, %r18;

$L__BB9_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB9_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB9_14;

$L__BB9_13:
cvt.u32.u64 %r74, %rd39;
div.u32 %r75, %r74, %r50;
cvt.u64.u32 %rd40, %r75;

$L__BB9_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r80, %r18;
@%p13 bra $L__BB9_23;

cvt.s64.s32 %rd31, %r79;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r78, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB9_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB9_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB9_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB9_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r76, %r18, %r3;
setp.eq.s32 %p16, %r76, 0;
@%p16 bra $L__BB9_21;

div.s32 %r77, %r18, %r3;
setp.ge.s32 %p17, %r77, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB9_23;

$L__BB9_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB9_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<89>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 1;
shr.u32 %r29, %r28, 31;
add.s32 %r30, %r28, %r29;
shr.s32 %r31, %r30, 1;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r31;
shr.s32 %r32, %r22, 31;
shr.u32 %r33, %r32, 29;
add.s32 %r34, %r22, %r33;
shr.s32 %r35, %r34, 3;
mul.lo.s32 %r6, %r5, %r35;
mul.lo.s32 %r36, %r6, %r23;
cvt.s64.s32 %rd2, %r36;
mul.wide.s32 %rd3, %r36, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB6_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB6_3;

$L__BB6_2:
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;

$L__BB6_3:
cvt.u32.u64 %r88, %rd37;
add.s32 %r40, %r4, 1;
cvt.s64.s32 %rd23, %r40;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB6_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB6_6;

$L__BB6_5:
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd38, %r43;

$L__BB6_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r44, %r8, %r3;
div.s32 %r9, %r88, %r3;
setp.ne.s32 %p6, %r9, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB6_8;

rem.s32 %r45, %r8, %r3;
setp.ne.s32 %p18, %r45, 0;

$L__BB6_8:
setp.eq.s32 %p7, %r88, %r8;
rem.s32 %r46, %r88, %r3;
setp.eq.s32 %p8, %r46, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB6_22;

div.s32 %r10, %r88, %r6;
mul.lo.s32 %r47, %r10, %r6;
sub.s32 %r48, %r88, %r47;
div.s32 %r11, %r48, %r5;
mul.lo.s32 %r49, %r11, %r5;
sub.s32 %r50, %r48, %r49;
div.s32 %r12, %r50, %r3;
shl.b32 %r51, %r12, 1;
add.s32 %r52, %r51, %r1;
setp.ge.s32 %p11, %r52, %r21;
@%p11 bra $L__BB6_22;

shl.b32 %r53, %r1, 3;
mov.u32 %r54, %ctaid.z;
mov.u32 %r55, %tid.x;
cvt.u32.u64 %r56, %rd4;
shl.b32 %r57, %r21, 6;
mad.lo.s32 %r58, %r1, %r22, %r54;
shl.b32 %r59, %r58, 6;
shl.b32 %r60, %r12, 7;
mad.lo.s32 %r61, %r57, %r10, %r60;
add.s32 %r62, %r59, %r55;
shl.b32 %r63, %r11, 9;
add.s32 %r64, %r62, %r63;
mad.lo.s32 %r65, %r61, %r22, %r64;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r65, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r66, %r4, 4;
add.s32 %r67, %r53, %r54;
add.s32 %r68, %r67, %r66;
mul.wide.s32 %rd27, %r68, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r69, %r4, 10;
add.s32 %r70, %r55, %r69;
shl.b32 %r71, %r1, 9;
add.s32 %r72, %r70, %r71;
shl.b32 %r73, %r54, 6;
add.s32 %r74, %r72, %r73;
add.s32 %r87, %r74, -1024;
add.s32 %r75, %r56, %r4;
shl.b32 %r76, %r75, 4;
add.s32 %r77, %r54, %r76;
add.s32 %r78, %r77, %r53;
add.s32 %r86, %r78, -16;
add.s32 %r79, %r4, -1;
cvt.s64.s32 %rd29, %r79;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r80, %r2, 6;
cvt.u64.u32 %rd14, %r80;
bra.uni $L__BB6_11;

$L__BB6_23:
add.s32 %r87, %r87, -1024;
add.s32 %r86, %r86, -16;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r88, %r18;

$L__BB6_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB6_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB6_14;

$L__BB6_13:
cvt.u32.u64 %r82, %rd39;
div.u32 %r83, %r82, %r56;
cvt.u64.u32 %rd40, %r83;

$L__BB6_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r88, %r18;
@%p13 bra $L__BB6_23;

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
@%p14 bra $L__BB6_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB6_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB6_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB6_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r84, %r18, %r3;
setp.eq.s32 %p16, %r84, 0;
@%p16 bra $L__BB6_21;

div.s32 %r85, %r18, %r3;
setp.ge.s32 %p17, %r85, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB6_23;

$L__BB6_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB6_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<90>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_6];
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
shr.s32 %r33, %r22, 31;
shr.u32 %r34, %r33, 29;
add.s32 %r35, %r22, %r34;
shr.s32 %r36, %r35, 3;
mul.lo.s32 %r6, %r5, %r36;
mul.lo.s32 %r37, %r6, %r23;
cvt.s64.s32 %rd2, %r37;
mul.wide.s32 %rd3, %r37, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB2_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB2_3;

$L__BB2_2:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;

$L__BB2_3:
cvt.u32.u64 %r89, %rd37;
add.s32 %r41, %r4, 1;
cvt.s64.s32 %rd23, %r41;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB2_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB2_6;

$L__BB2_5:
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd38, %r44;

$L__BB2_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r45, %r8, %r3;
div.s32 %r9, %r89, %r3;
setp.ne.s32 %p6, %r9, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB2_8;

rem.s32 %r46, %r8, %r3;
setp.ne.s32 %p18, %r46, 0;

$L__BB2_8:
setp.eq.s32 %p7, %r89, %r8;
rem.s32 %r47, %r89, %r3;
setp.eq.s32 %p8, %r47, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB2_22;

div.s32 %r10, %r89, %r6;
mul.lo.s32 %r48, %r10, %r6;
sub.s32 %r49, %r89, %r48;
div.s32 %r11, %r49, %r5;
mul.lo.s32 %r50, %r11, %r5;
sub.s32 %r51, %r49, %r50;
div.s32 %r12, %r51, %r3;
shl.b32 %r52, %r12, 2;
add.s32 %r53, %r52, %r1;
setp.ge.s32 %p11, %r53, %r21;
@%p11 bra $L__BB2_22;

shl.b32 %r54, %r1, 3;
mov.u32 %r55, %ctaid.z;
mov.u32 %r56, %tid.x;
cvt.u32.u64 %r57, %rd4;
shl.b32 %r58, %r21, 6;
mad.lo.s32 %r59, %r1, %r22, %r55;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r12, 8;
mad.lo.s32 %r62, %r58, %r10, %r61;
add.s32 %r63, %r60, %r56;
shl.b32 %r64, %r11, 9;
add.s32 %r65, %r63, %r64;
mad.lo.s32 %r66, %r62, %r22, %r65;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r66, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r67, %r4, 5;
add.s32 %r68, %r54, %r55;
add.s32 %r69, %r68, %r67;
mul.wide.s32 %rd27, %r69, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r70, %r4, 11;
add.s32 %r71, %r56, %r70;
shl.b32 %r72, %r1, 9;
add.s32 %r73, %r71, %r72;
shl.b32 %r74, %r55, 6;
add.s32 %r75, %r73, %r74;
add.s32 %r88, %r75, -2048;
add.s32 %r76, %r57, %r4;
shl.b32 %r77, %r76, 5;
add.s32 %r78, %r55, %r77;
add.s32 %r79, %r78, %r54;
add.s32 %r87, %r79, -32;
add.s32 %r80, %r4, -1;
cvt.s64.s32 %rd29, %r80;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r81, %r2, 7;
cvt.u64.u32 %rd14, %r81;
bra.uni $L__BB2_11;

$L__BB2_23:
add.s32 %r88, %r88, -2048;
add.s32 %r87, %r87, -32;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r89, %r18;

$L__BB2_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB2_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB2_14;

$L__BB2_13:
cvt.u32.u64 %r83, %rd39;
div.u32 %r84, %r83, %r57;
cvt.u64.u32 %rd40, %r84;

$L__BB2_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r89, %r18;
@%p13 bra $L__BB2_23;

cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r87, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB2_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB2_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB2_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB2_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r85, %r18, %r3;
setp.eq.s32 %p16, %r85, 0;
@%p16 bra $L__BB2_21;

div.s32 %r86, %r18, %r3;
setp.ge.s32 %p17, %r86, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB2_23;

$L__BB2_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB2_22:
ret;

}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii(
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<41>;
.reg .b32 %r<90>;
.reg .b64 %rd<41>;


ld.param.u64 %rd20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r25, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd21;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %nctaid.x;
add.s32 %r26, %r24, %r25;
add.s32 %r27, %r26, -1;
div.s32 %r3, %r27, %r25;
add.s32 %r28, %r21, 7;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 29;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 3;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r3, %r32;
shr.s32 %r33, %r22, 31;
shr.u32 %r34, %r33, 29;
add.s32 %r35, %r22, %r34;
shr.s32 %r36, %r35, 3;
mul.lo.s32 %r6, %r5, %r36;
mul.lo.s32 %r37, %r6, %r23;
cvt.s64.s32 %rd2, %r37;
mul.wide.s32 %rd3, %r37, %r4;
cvt.u64.u32 %rd4, %r2;
and.b64 %rd22, %rd3, -4294967296;
setp.eq.s64 %p3, %rd22, 0;
@%p3 bra $L__BB3_2;

div.s64 %rd37, %rd3, %rd4;
bra.uni $L__BB3_3;

$L__BB3_2:
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;

$L__BB3_3:
cvt.u32.u64 %r89, %rd37;
add.s32 %r41, %r4, 1;
cvt.s64.s32 %rd23, %r41;
mul.lo.s64 %rd8, %rd2, %rd23;
and.b64 %rd24, %rd8, -4294967296;
setp.eq.s64 %p4, %rd24, 0;
@%p4 bra $L__BB3_5;

div.s64 %rd38, %rd8, %rd4;
bra.uni $L__BB3_6;

$L__BB3_5:
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd38, %r44;

$L__BB3_6:
cvt.u32.u64 %r8, %rd38;
div.s32 %r45, %r8, %r3;
div.s32 %r9, %r89, %r3;
setp.ne.s32 %p6, %r9, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;

rem.s32 %r46, %r8, %r3;
setp.ne.s32 %p18, %r46, 0;

$L__BB3_8:
setp.eq.s32 %p7, %r89, %r8;
rem.s32 %r47, %r89, %r3;
setp.eq.s32 %p8, %r47, 0;
or.pred %p9, %p7, %p8;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;

div.s32 %r10, %r89, %r6;
mul.lo.s32 %r48, %r10, %r6;
sub.s32 %r49, %r89, %r48;
div.s32 %r11, %r49, %r5;
mul.lo.s32 %r50, %r11, %r5;
sub.s32 %r51, %r49, %r50;
div.s32 %r12, %r51, %r3;
shl.b32 %r52, %r12, 3;
add.s32 %r53, %r52, %r1;
setp.ge.s32 %p11, %r53, %r21;
@%p11 bra $L__BB3_22;

shl.b32 %r54, %r1, 3;
mov.u32 %r55, %ctaid.z;
mov.u32 %r56, %tid.x;
cvt.u32.u64 %r57, %rd4;
shl.b32 %r58, %r21, 6;
mad.lo.s32 %r59, %r1, %r22, %r55;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r12, 9;
mad.lo.s32 %r62, %r58, %r10, %r61;
add.s32 %r63, %r60, %r56;
shl.b32 %r64, %r11, 9;
add.s32 %r65, %r63, %r64;
mad.lo.s32 %r66, %r62, %r22, %r65;
cvta.to.global.u64 %rd25, %rd20;
mul.wide.s32 %rd26, %r66, 4;
add.s64 %rd12, %rd25, %rd26;
ld.global.f32 %f38, [%rd12];
shl.b32 %r67, %r4, 6;
add.s32 %r68, %r54, %r55;
add.s32 %r69, %r68, %r67;
mul.wide.s32 %rd27, %r69, 8;
add.s64 %rd28, %rd1, %rd27;
ld.global.nc.v2.f32 {%f39, %f40}, [%rd28];
shl.b32 %r70, %r4, 12;
add.s32 %r71, %r56, %r70;
shl.b32 %r72, %r1, 9;
add.s32 %r73, %r71, %r72;
shl.b32 %r74, %r55, 6;
add.s32 %r75, %r73, %r74;
add.s32 %r88, %r75, -4096;
add.s32 %r76, %r57, %r4;
shl.b32 %r77, %r76, 6;
add.s32 %r78, %r55, %r77;
add.s32 %r79, %r78, %r54;
add.s32 %r87, %r79, -64;
add.s32 %r80, %r4, -1;
cvt.s64.s32 %rd29, %r80;
mul.lo.s64 %rd39, %rd2, %rd29;
shl.b32 %r81, %r2, 8;
cvt.u64.u32 %rd14, %r81;
bra.uni $L__BB3_11;

$L__BB3_23:
add.s32 %r88, %r88, -4096;
add.s32 %r87, %r87, -64;
sub.s64 %rd39, %rd39, %rd2;
mov.u32 %r89, %r18;

$L__BB3_11:
and.b64 %rd30, %rd39, -4294967296;
setp.eq.s64 %p12, %rd30, 0;
@%p12 bra $L__BB3_13;

div.s64 %rd40, %rd39, %rd4;
bra.uni $L__BB3_14;

$L__BB3_13:
cvt.u32.u64 %r83, %rd39;
div.u32 %r84, %r83, %r57;
cvt.u64.u32 %rd40, %r84;

$L__BB3_14:
cvt.u32.u64 %r18, %rd40;
setp.eq.s32 %p13, %r89, %r18;
@%p13 bra $L__BB3_23;

cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd14;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f7, [%rd34];
mul.wide.u32 %rd35, %r87, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f25, %f26}, [%rd36];
max.ftz.f32 %f10, %f39, %f25;
sub.ftz.f32 %f11, %f39, %f10;
sub.ftz.f32 %f12, %f25, %f10;
setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;
mov.f32 %f37, 0f00000000;
mov.f32 %f36, %f37;
@%p14 bra $L__BB3_17;

mul.ftz.f32 %f27, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f36, %f27;

$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f12, 0fC1A00000;
@%p15 bra $L__BB3_19;

mul.ftz.f32 %f29, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f37, %f29;

$L__BB3_19:
mul.ftz.f32 %f30, %f7, %f37;
fma.rn.ftz.f32 %f38, %f38, %f36, %f30;
mul.ftz.f32 %f31, %f26, %f37;
fma.rn.ftz.f32 %f40, %f40, %f36, %f31;
rem.s32 %r85, %r18, %r3;
setp.eq.s32 %p16, %r85, 0;
@%p16 bra $L__BB3_21;

div.s32 %r86, %r18, %r3;
setp.ge.s32 %p17, %r86, %r9;
mov.f32 %f39, %f10;
@%p17 bra $L__BB3_23;

$L__BB3_21:
div.approx.ftz.f32 %f32, %f38, %f40;
st.global.f32 [%rd12], %f32;

$L__BB3_22:
ret;

}
)PTX"
