R"PTX(.version 9.0
.target sm_120
.address_size 64


.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<65>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r63, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r5, %tid.x;
mov.u32 %r25, %nctaid.x;
shl.b32 %r6, %r25, 2;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r7, %r27, %r24;
cvt.u64.u32 %rd20, %r63;
mul.lo.s32 %r8, %r7, %r20;
mul.lo.s32 %r9, %r8, %r21;
mul.lo.s32 %r28, %r9, %r22;
cvt.s64.s32 %rd2, %r28;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB2_2;
cvt.u32.u64 %r29, %rd4;
cvt.u32.u64 %r30, %rd3;
div.u32 %r31, %r30, %r29;
cvt.u64.u32 %rd36, %r31;
bra.uni $L__BB2_3;
$L__BB2_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB2_3:
cvt.u32.u64 %r64, %rd36;
add.s32 %r32, %r63, 1;
cvt.u64.u32 %rd22, %r32;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB2_5;
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd8;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd37, %r35;
bra.uni $L__BB2_6;
$L__BB2_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB2_6:
cvt.u32.u64 %r11, %rd37;
div.s32 %r12, %r64, %r7;
div.s32 %r36, %r11, %r7;
setp.ne.s32 %p6, %r12, %r36;
mov.pred %p18, 0;
@%p6 bra $L__BB2_8;
rem.s32 %r37, %r11, %r7;
setp.ne.s32 %p18, %r37, 0;
$L__BB2_8:
rem.s32 %r38, %r64, %r7;
setp.eq.s32 %p7, %r38, 0;
setp.eq.s32 %p8, %r64, %r11;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB2_22;
div.s32 %r13, %r64, %r9;
mul.lo.s32 %r39, %r13, %r9;
sub.s32 %r40, %r64, %r39;
div.s32 %r14, %r40, %r8;
mad.lo.s32 %r41, %r14, %r8, %r39;
sub.s32 %r42, %r64, %r41;
div.s32 %r15, %r42, %r7;
add.s32 %r43, %r15, %r2;
setp.ge.s32 %p11, %r43, %r20;
@%p11 bra $L__BB2_22;
mul.lo.s32 %r44, %r21, %r15;
shl.b32 %r45, %r44, 6;
mad.lo.s32 %r46, %r13, %r20, %r2;
add.s32 %r47, %r14, %r3;
mad.lo.s32 %r48, %r46, %r21, %r47;
shl.b32 %r49, %r48, 6;
or.b32 %r50, %r45, %r5;
add.s32 %r51, %r50, %r49;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r51, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
add.s32 %r52, %r4, %r63;
mul.wide.u32 %rd26, %r52, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
cvt.u64.u32 %rd13, %r6;
$L__BB2_11:
add.s32 %r63, %r63, -1;
cvt.s64.s32 %rd28, %r63;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB2_13;
cvt.u32.u64 %r53, %rd4;
cvt.u32.u64 %r54, %rd14;
div.u32 %r55, %r54, %r53;
cvt.u64.u32 %rd38, %r55;
bra.uni $L__BB2_14;
$L__BB2_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB2_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r64, %r19;
mov.u32 %r64, %r19;
@%p13 bra $L__BB2_11;
cvt.u32.u64 %r56, %rd4;
add.s32 %r57, %r4, %r63;
shl.b32 %r58, %r57, 6;
or.b32 %r59, %r58, %r5;
cvt.s64.s32 %rd30, %r59;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r60, %r57, %r56;
mul.wide.u32 %rd34, %r60, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB2_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB2_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB2_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB2_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r61, %r19, %r7;
setp.eq.s32 %p16, %r61, 0;
@%p16 bra $L__BB2_21;
div.s32 %r62, %r19, %r7;
setp.ge.s32 %p17, %r62, %r12;
mov.u32 %r64, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB2_11;
$L__BB2_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB2_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<74>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r72, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 3;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 1;
shr.u32 %r29, %r28, 31;
add.s32 %r30, %r28, %r29;
shr.s32 %r31, %r30, 1;
cvt.u64.u32 %rd20, %r72;
mul.lo.s32 %r7, %r6, %r31;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r32, %r8, %r22;
cvt.s64.s32 %rd2, %r32;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB40_2;
cvt.u32.u64 %r33, %rd4;
cvt.u32.u64 %r34, %rd3;
div.u32 %r35, %r34, %r33;
cvt.u64.u32 %rd36, %r35;
bra.uni $L__BB40_3;
$L__BB40_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB40_3:
cvt.u32.u64 %r73, %rd36;
add.s32 %r36, %r72, 1;
cvt.u64.u32 %rd22, %r36;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB40_5;
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd8;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd37, %r39;
bra.uni $L__BB40_6;
$L__BB40_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB40_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r73, %r6;
div.s32 %r40, %r10, %r6;
setp.ne.s32 %p6, %r11, %r40;
mov.pred %p18, 0;
@%p6 bra $L__BB40_8;
rem.s32 %r41, %r10, %r6;
setp.ne.s32 %p18, %r41, 0;
$L__BB40_8:
rem.s32 %r42, %r73, %r6;
setp.eq.s32 %p7, %r42, 0;
setp.eq.s32 %p8, %r73, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB40_22;
div.s32 %r12, %r73, %r8;
mul.lo.s32 %r43, %r12, %r8;
sub.s32 %r44, %r73, %r43;
div.s32 %r13, %r44, %r7;
mad.lo.s32 %r45, %r13, %r7, %r43;
sub.s32 %r46, %r73, %r45;
div.s32 %r14, %r46, %r6;
shl.b32 %r47, %r14, 1;
add.s32 %r48, %r47, %r2;
setp.ge.s32 %p11, %r48, %r20;
@%p11 bra $L__BB40_22;
mov.u32 %r49, %tid.x;
mul.lo.s32 %r50, %r21, %r14;
shl.b32 %r51, %r50, 7;
mad.lo.s32 %r52, %r12, %r20, %r2;
add.s32 %r53, %r13, %r3;
mad.lo.s32 %r54, %r52, %r21, %r53;
shl.b32 %r55, %r54, 6;
or.b32 %r56, %r51, %r49;
add.s32 %r57, %r56, %r55;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r57, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r58, %r72, 1;
add.s32 %r59, %r58, %r4;
mul.wide.u32 %rd26, %r59, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r60, %r4, 6;
or.b32 %r15, %r60, %r49;
cvt.u64.u32 %rd13, %r5;
$L__BB40_11:
add.s32 %r72, %r72, -1;
cvt.s64.s32 %rd28, %r72;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB40_13;
cvt.u32.u64 %r61, %rd4;
cvt.u32.u64 %r62, %rd14;
div.u32 %r63, %r62, %r61;
cvt.u64.u32 %rd38, %r63;
bra.uni $L__BB40_14;
$L__BB40_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB40_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r73, %r19;
mov.u32 %r73, %r19;
@%p13 bra $L__BB40_11;
cvt.u32.u64 %r64, %rd4;
shl.b32 %r65, %r72, 7;
add.s32 %r66, %r15, %r65;
cvt.s64.s32 %rd30, %r66;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r67, %r72, %r64;
shl.b32 %r68, %r67, 1;
add.s32 %r69, %r68, %r4;
mul.wide.u32 %rd34, %r69, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB40_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB40_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB40_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB40_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r70, %r19, %r6;
setp.eq.s32 %p16, %r70, 0;
@%p16 bra $L__BB40_21;
div.s32 %r71, %r19, %r6;
setp.ge.s32 %p17, %r71, %r11;
mov.u32 %r73, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB40_11;
$L__BB40_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB40_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<75>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r73, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 4;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 3;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 30;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 2;
cvt.u64.u32 %rd20, %r73;
mul.lo.s32 %r7, %r6, %r32;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r33, %r8, %r22;
cvt.s64.s32 %rd2, %r33;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB38_2;
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd36, %r36;
bra.uni $L__BB38_3;
$L__BB38_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB38_3:
cvt.u32.u64 %r74, %rd36;
add.s32 %r37, %r73, 1;
cvt.u64.u32 %rd22, %r37;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB38_5;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;
bra.uni $L__BB38_6;
$L__BB38_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB38_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r74, %r6;
div.s32 %r41, %r10, %r6;
setp.ne.s32 %p6, %r11, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB38_8;
rem.s32 %r42, %r10, %r6;
setp.ne.s32 %p18, %r42, 0;
$L__BB38_8:
rem.s32 %r43, %r74, %r6;
setp.eq.s32 %p7, %r43, 0;
setp.eq.s32 %p8, %r74, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB38_22;
div.s32 %r12, %r74, %r8;
mul.lo.s32 %r44, %r12, %r8;
sub.s32 %r45, %r74, %r44;
div.s32 %r13, %r45, %r7;
mad.lo.s32 %r46, %r13, %r7, %r44;
sub.s32 %r47, %r74, %r46;
div.s32 %r14, %r47, %r6;
shl.b32 %r48, %r14, 2;
add.s32 %r49, %r48, %r2;
setp.ge.s32 %p11, %r49, %r20;
@%p11 bra $L__BB38_22;
mov.u32 %r50, %tid.x;
mul.lo.s32 %r51, %r21, %r14;
shl.b32 %r52, %r51, 8;
mad.lo.s32 %r53, %r12, %r20, %r2;
add.s32 %r54, %r13, %r3;
mad.lo.s32 %r55, %r53, %r21, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r52, %r50;
add.s32 %r58, %r57, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r58, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r59, %r73, 2;
add.s32 %r60, %r59, %r4;
mul.wide.u32 %rd26, %r60, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r61, %r4, 6;
or.b32 %r15, %r61, %r50;
cvt.u64.u32 %rd13, %r5;
$L__BB38_11:
add.s32 %r73, %r73, -1;
cvt.s64.s32 %rd28, %r73;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB38_13;
cvt.u32.u64 %r62, %rd4;
cvt.u32.u64 %r63, %rd14;
div.u32 %r64, %r63, %r62;
cvt.u64.u32 %rd38, %r64;
bra.uni $L__BB38_14;
$L__BB38_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB38_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r74, %r19;
mov.u32 %r74, %r19;
@%p13 bra $L__BB38_11;
cvt.u32.u64 %r65, %rd4;
shl.b32 %r66, %r73, 8;
add.s32 %r67, %r15, %r66;
cvt.s64.s32 %rd30, %r67;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r68, %r73, %r65;
shl.b32 %r69, %r68, 2;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd34, %r70, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB38_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB38_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB38_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB38_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r71, %r19, %r6;
setp.eq.s32 %p16, %r71, 0;
@%p16 bra $L__BB38_21;
div.s32 %r72, %r19, %r6;
setp.ge.s32 %p17, %r72, %r11;
mov.u32 %r74, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB38_11;
$L__BB38_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB38_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<75>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r73, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 5;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 7;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 29;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 3;
cvt.u64.u32 %rd20, %r73;
mul.lo.s32 %r7, %r6, %r32;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r33, %r8, %r22;
cvt.s64.s32 %rd2, %r33;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB44_2;
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd36, %r36;
bra.uni $L__BB44_3;
$L__BB44_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB44_3:
cvt.u32.u64 %r74, %rd36;
add.s32 %r37, %r73, 1;
cvt.u64.u32 %rd22, %r37;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB44_5;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;
bra.uni $L__BB44_6;
$L__BB44_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB44_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r74, %r6;
div.s32 %r41, %r10, %r6;
setp.ne.s32 %p6, %r11, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB44_8;
rem.s32 %r42, %r10, %r6;
setp.ne.s32 %p18, %r42, 0;
$L__BB44_8:
rem.s32 %r43, %r74, %r6;
setp.eq.s32 %p7, %r43, 0;
setp.eq.s32 %p8, %r74, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB44_22;
div.s32 %r12, %r74, %r8;
mul.lo.s32 %r44, %r12, %r8;
sub.s32 %r45, %r74, %r44;
div.s32 %r13, %r45, %r7;
mad.lo.s32 %r46, %r13, %r7, %r44;
sub.s32 %r47, %r74, %r46;
div.s32 %r14, %r47, %r6;
shl.b32 %r48, %r14, 3;
add.s32 %r49, %r48, %r2;
setp.ge.s32 %p11, %r49, %r20;
@%p11 bra $L__BB44_22;
mov.u32 %r50, %tid.x;
mul.lo.s32 %r51, %r21, %r14;
shl.b32 %r52, %r51, 9;
mad.lo.s32 %r53, %r12, %r20, %r2;
add.s32 %r54, %r13, %r3;
mad.lo.s32 %r55, %r53, %r21, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r52, %r50;
add.s32 %r58, %r57, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r58, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r59, %r73, 3;
add.s32 %r60, %r59, %r4;
mul.wide.u32 %rd26, %r60, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r61, %r4, 6;
or.b32 %r15, %r61, %r50;
cvt.u64.u32 %rd13, %r5;
$L__BB44_11:
add.s32 %r73, %r73, -1;
cvt.s64.s32 %rd28, %r73;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB44_13;
cvt.u32.u64 %r62, %rd4;
cvt.u32.u64 %r63, %rd14;
div.u32 %r64, %r63, %r62;
cvt.u64.u32 %rd38, %r64;
bra.uni $L__BB44_14;
$L__BB44_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB44_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r74, %r19;
mov.u32 %r74, %r19;
@%p13 bra $L__BB44_11;
cvt.u32.u64 %r65, %rd4;
shl.b32 %r66, %r73, 9;
add.s32 %r67, %r15, %r66;
cvt.s64.s32 %rd30, %r67;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r68, %r73, %r65;
shl.b32 %r69, %r68, 3;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd34, %r70, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB44_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB44_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB44_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB44_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r71, %r19, %r6;
setp.eq.s32 %p16, %r71, 0;
@%p16 bra $L__BB44_21;
div.s32 %r72, %r19, %r6;
setp.ge.s32 %p17, %r72, %r11;
mov.u32 %r74, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB44_11;
$L__BB44_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB44_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<75>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r73, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 6;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 15;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 28;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 4;
cvt.u64.u32 %rd20, %r73;
mul.lo.s32 %r7, %r6, %r32;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r33, %r8, %r22;
cvt.s64.s32 %rd2, %r33;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB3_2;
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd36, %r36;
bra.uni $L__BB3_3;
$L__BB3_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB3_3:
cvt.u32.u64 %r74, %rd36;
add.s32 %r37, %r73, 1;
cvt.u64.u32 %rd22, %r37;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB3_5;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;
bra.uni $L__BB3_6;
$L__BB3_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB3_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r74, %r6;
div.s32 %r41, %r10, %r6;
setp.ne.s32 %p6, %r11, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;
rem.s32 %r42, %r10, %r6;
setp.ne.s32 %p18, %r42, 0;
$L__BB3_8:
rem.s32 %r43, %r74, %r6;
setp.eq.s32 %p7, %r43, 0;
setp.eq.s32 %p8, %r74, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;
div.s32 %r12, %r74, %r8;
mul.lo.s32 %r44, %r12, %r8;
sub.s32 %r45, %r74, %r44;
div.s32 %r13, %r45, %r7;
mad.lo.s32 %r46, %r13, %r7, %r44;
sub.s32 %r47, %r74, %r46;
div.s32 %r14, %r47, %r6;
shl.b32 %r48, %r14, 4;
add.s32 %r49, %r48, %r2;
setp.ge.s32 %p11, %r49, %r20;
@%p11 bra $L__BB3_22;
mov.u32 %r50, %tid.x;
mul.lo.s32 %r51, %r21, %r14;
shl.b32 %r52, %r51, 10;
mad.lo.s32 %r53, %r12, %r20, %r2;
add.s32 %r54, %r13, %r3;
mad.lo.s32 %r55, %r53, %r21, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r52, %r50;
add.s32 %r58, %r57, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r58, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r59, %r73, 4;
add.s32 %r60, %r59, %r4;
mul.wide.u32 %rd26, %r60, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r61, %r4, 6;
or.b32 %r15, %r61, %r50;
cvt.u64.u32 %rd13, %r5;
$L__BB3_11:
add.s32 %r73, %r73, -1;
cvt.s64.s32 %rd28, %r73;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB3_13;
cvt.u32.u64 %r62, %rd4;
cvt.u32.u64 %r63, %rd14;
div.u32 %r64, %r63, %r62;
cvt.u64.u32 %rd38, %r64;
bra.uni $L__BB3_14;
$L__BB3_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB3_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r74, %r19;
mov.u32 %r74, %r19;
@%p13 bra $L__BB3_11;
cvt.u32.u64 %r65, %rd4;
shl.b32 %r66, %r73, 10;
add.s32 %r67, %r15, %r66;
cvt.s64.s32 %rd30, %r67;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r68, %r73, %r65;
shl.b32 %r69, %r68, 4;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd34, %r70, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB3_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB3_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB3_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r71, %r19, %r6;
setp.eq.s32 %p16, %r71, 0;
@%p16 bra $L__BB3_21;
div.s32 %r72, %r19, %r6;
setp.ge.s32 %p17, %r72, %r11;
mov.u32 %r74, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB3_11;
$L__BB3_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB3_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<75>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r73, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 7;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 31;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 27;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 5;
cvt.u64.u32 %rd20, %r73;
mul.lo.s32 %r7, %r6, %r32;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r33, %r8, %r22;
cvt.s64.s32 %rd2, %r33;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB28_2;
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd36, %r36;
bra.uni $L__BB28_3;
$L__BB28_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB28_3:
cvt.u32.u64 %r74, %rd36;
add.s32 %r37, %r73, 1;
cvt.u64.u32 %rd22, %r37;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB28_5;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;
bra.uni $L__BB28_6;
$L__BB28_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB28_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r74, %r6;
div.s32 %r41, %r10, %r6;
setp.ne.s32 %p6, %r11, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB28_8;
rem.s32 %r42, %r10, %r6;
setp.ne.s32 %p18, %r42, 0;
$L__BB28_8:
rem.s32 %r43, %r74, %r6;
setp.eq.s32 %p7, %r43, 0;
setp.eq.s32 %p8, %r74, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB28_22;
div.s32 %r12, %r74, %r8;
mul.lo.s32 %r44, %r12, %r8;
sub.s32 %r45, %r74, %r44;
div.s32 %r13, %r45, %r7;
mad.lo.s32 %r46, %r13, %r7, %r44;
sub.s32 %r47, %r74, %r46;
div.s32 %r14, %r47, %r6;
shl.b32 %r48, %r14, 5;
add.s32 %r49, %r48, %r2;
setp.ge.s32 %p11, %r49, %r20;
@%p11 bra $L__BB28_22;
mov.u32 %r50, %tid.x;
mul.lo.s32 %r51, %r21, %r14;
shl.b32 %r52, %r51, 11;
mad.lo.s32 %r53, %r12, %r20, %r2;
add.s32 %r54, %r13, %r3;
mad.lo.s32 %r55, %r53, %r21, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r52, %r50;
add.s32 %r58, %r57, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r58, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r59, %r73, 5;
add.s32 %r60, %r59, %r4;
mul.wide.u32 %rd26, %r60, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r61, %r4, 6;
or.b32 %r15, %r61, %r50;
cvt.u64.u32 %rd13, %r5;
$L__BB28_11:
add.s32 %r73, %r73, -1;
cvt.s64.s32 %rd28, %r73;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB28_13;
cvt.u32.u64 %r62, %rd4;
cvt.u32.u64 %r63, %rd14;
div.u32 %r64, %r63, %r62;
cvt.u64.u32 %rd38, %r64;
bra.uni $L__BB28_14;
$L__BB28_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB28_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r74, %r19;
mov.u32 %r74, %r19;
@%p13 bra $L__BB28_11;
cvt.u32.u64 %r65, %rd4;
shl.b32 %r66, %r73, 11;
add.s32 %r67, %r15, %r66;
cvt.s64.s32 %rd30, %r67;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r68, %r73, %r65;
shl.b32 %r69, %r68, 5;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd34, %r70, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB28_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB28_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB28_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB28_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r71, %r19, %r6;
setp.eq.s32 %p16, %r71, 0;
@%p16 bra $L__BB28_21;
div.s32 %r72, %r19, %r6;
setp.ge.s32 %p17, %r72, %r11;
mov.u32 %r74, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB28_11;
$L__BB28_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB28_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<75>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi64ELi1EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r73, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
add.s32 %r4, %r2, %r3;
mov.u32 %r25, %nctaid.x;
shl.b32 %r5, %r25, 8;
add.s32 %r26, %r23, %r24;
add.s32 %r27, %r26, -1;
div.s32 %r6, %r27, %r24;
add.s32 %r28, %r20, 63;
shr.s32 %r29, %r28, 31;
shr.u32 %r30, %r29, 26;
add.s32 %r31, %r28, %r30;
shr.s32 %r32, %r31, 6;
cvt.u64.u32 %rd20, %r73;
mul.lo.s32 %r7, %r6, %r32;
mul.lo.s32 %r8, %r7, %r21;
mul.lo.s32 %r33, %r8, %r22;
cvt.s64.s32 %rd2, %r33;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r25;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB3_2;
cvt.u32.u64 %r34, %rd4;
cvt.u32.u64 %r35, %rd3;
div.u32 %r36, %r35, %r34;
cvt.u64.u32 %rd36, %r36;
bra.uni $L__BB3_3;
$L__BB3_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB3_3:
cvt.u32.u64 %r74, %rd36;
add.s32 %r37, %r73, 1;
cvt.u64.u32 %rd22, %r37;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB3_5;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd8;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd37, %r40;
bra.uni $L__BB3_6;
$L__BB3_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB3_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r74, %r6;
div.s32 %r41, %r10, %r6;
setp.ne.s32 %p6, %r11, %r41;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;
rem.s32 %r42, %r10, %r6;
setp.ne.s32 %p18, %r42, 0;
$L__BB3_8:
rem.s32 %r43, %r74, %r6;
setp.eq.s32 %p7, %r43, 0;
setp.eq.s32 %p8, %r74, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;
div.s32 %r12, %r74, %r8;
mul.lo.s32 %r44, %r12, %r8;
sub.s32 %r45, %r74, %r44;
div.s32 %r13, %r45, %r7;
mad.lo.s32 %r46, %r13, %r7, %r44;
sub.s32 %r47, %r74, %r46;
div.s32 %r14, %r47, %r6;
shl.b32 %r48, %r14, 6;
add.s32 %r49, %r48, %r2;
setp.ge.s32 %p11, %r49, %r20;
@%p11 bra $L__BB3_22;
mov.u32 %r50, %tid.x;
mul.lo.s32 %r51, %r21, %r14;
shl.b32 %r52, %r51, 12;
mad.lo.s32 %r53, %r12, %r20, %r2;
add.s32 %r54, %r13, %r3;
mad.lo.s32 %r55, %r53, %r21, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r52, %r50;
add.s32 %r58, %r57, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r58, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r59, %r73, 6;
add.s32 %r60, %r59, %r4;
mul.wide.u32 %rd26, %r60, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r61, %r4, 6;
or.b32 %r15, %r61, %r50;
cvt.u64.u32 %rd13, %r5;
$L__BB3_11:
add.s32 %r73, %r73, -1;
cvt.s64.s32 %rd28, %r73;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB3_13;
cvt.u32.u64 %r62, %rd4;
cvt.u32.u64 %r63, %rd14;
div.u32 %r64, %r63, %r62;
cvt.u64.u32 %rd38, %r64;
bra.uni $L__BB3_14;
$L__BB3_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB3_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r74, %r19;
mov.u32 %r74, %r19;
@%p13 bra $L__BB3_11;
cvt.u32.u64 %r65, %rd4;
shl.b32 %r66, %r73, 12;
add.s32 %r67, %r15, %r66;
cvt.s64.s32 %rd30, %r67;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r68, %r73, %r65;
shl.b32 %r69, %r68, 6;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd34, %r70, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB3_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB3_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB3_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r71, %r19, %r6;
setp.eq.s32 %p16, %r71, 0;
@%p16 bra $L__BB3_21;
div.s32 %r72, %r19, %r6;
setp.ge.s32 %p17, %r72, %r11;
mov.u32 %r74, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB3_11;
$L__BB3_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB3_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<78>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r76, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
mov.u32 %r24, %nctaid.x;
shl.b32 %r4, %r24, 3;
add.s32 %r25, %r22, %r23;
add.s32 %r26, %r25, -1;
div.s32 %r5, %r26, %r23;
cvt.u64.u32 %rd20, %r76;
mul.lo.s32 %r6, %r5, %r19;
shr.u32 %r27, %r20, 31;
add.s32 %r28, %r20, %r27;
shr.s32 %r29, %r28, 1;
mul.lo.s32 %r7, %r6, %r29;
mul.lo.s32 %r30, %r7, %r21;
cvt.s64.s32 %rd2, %r30;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r24;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB29_2;
cvt.u32.u64 %r31, %rd4;
cvt.u32.u64 %r32, %rd3;
div.u32 %r33, %r32, %r31;
cvt.u64.u32 %rd36, %r33;
bra.uni $L__BB29_3;
$L__BB29_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB29_3:
cvt.u32.u64 %r77, %rd36;
add.s32 %r34, %r76, 1;
cvt.u64.u32 %rd22, %r34;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB29_5;
cvt.u32.u64 %r35, %rd4;
cvt.u32.u64 %r36, %rd8;
div.u32 %r37, %r36, %r35;
cvt.u64.u32 %rd37, %r37;
bra.uni $L__BB29_6;
$L__BB29_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB29_6:
cvt.u32.u64 %r9, %rd37;
div.s32 %r10, %r77, %r5;
div.s32 %r38, %r9, %r5;
setp.ne.s32 %p6, %r10, %r38;
mov.pred %p18, 0;
@%p6 bra $L__BB29_8;
rem.s32 %r39, %r9, %r5;
setp.ne.s32 %p18, %r39, 0;
$L__BB29_8:
rem.s32 %r40, %r77, %r5;
setp.eq.s32 %p7, %r40, 0;
setp.eq.s32 %p8, %r77, %r9;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB29_22;
div.s32 %r11, %r77, %r7;
neg.s32 %r44, %r29;
mul.lo.s32 %r45, %r6, %r44;
mad.lo.s32 %r46, %r45, %r11, %r77;
div.s32 %r12, %r46, %r6;
mul.lo.s32 %r47, %r12, %r6;
sub.s32 %r48, %r46, %r47;
div.s32 %r13, %r48, %r5;
add.s32 %r49, %r13, %r2;
setp.ge.s32 %p11, %r49, %r19;
@%p11 bra $L__BB29_22;
mov.u32 %r50, %tid.x;
shl.b32 %r51, %r12, 7;
mad.lo.s32 %r52, %r20, %r2, %r3;
shl.b32 %r53, %r52, 6;
mad.lo.s32 %r54, %r11, %r19, %r13;
mul.lo.s32 %r55, %r20, %r54;
shl.b32 %r56, %r55, 6;
or.b32 %r57, %r53, %r50;
add.s32 %r58, %r57, %r51;
add.s32 %r59, %r58, %r56;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r59, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
add.s32 %r60, %r2, %r76;
shl.b32 %r61, %r60, 1;
add.s32 %r62, %r61, %r3;
mul.wide.s32 %rd26, %r62, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r63, %r3, 6;
or.b32 %r14, %r63, %r50;
cvt.u64.u32 %rd13, %r4;
$L__BB29_11:
add.s32 %r76, %r76, -1;
cvt.s64.s32 %rd28, %r76;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB29_13;
cvt.u32.u64 %r64, %rd4;
cvt.u32.u64 %r65, %rd14;
div.u32 %r66, %r65, %r64;
cvt.u64.u32 %rd38, %r66;
bra.uni $L__BB29_14;
$L__BB29_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB29_14:
cvt.u32.u64 %r18, %rd38;
setp.eq.s32 %p13, %r77, %r18;
mov.u32 %r77, %r18;
@%p13 bra $L__BB29_11;
cvt.u32.u64 %r67, %rd4;
add.s32 %r68, %r76, %r2;
shl.b32 %r69, %r68, 7;
add.s32 %r70, %r14, %r69;
cvt.s64.s32 %rd30, %r70;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r71, %r68, %r67;
shl.b32 %r72, %r71, 1;
add.s32 %r73, %r72, %r3;
mul.wide.u32 %rd34, %r73, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB29_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB29_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB29_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB29_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r74, %r18, %r5;
setp.eq.s32 %p16, %r74, 0;
@%p16 bra $L__BB29_21;
div.s32 %r75, %r18, %r5;
setp.ge.s32 %p17, %r75, %r10;
mov.u32 %r77, %r18;
mov.f32 %f27, %f9;
@%p17 bra $L__BB29_11;
$L__BB29_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB29_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<81>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r79, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 1;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 4;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 1;
shr.u32 %r30, %r29, 31;
add.s32 %r31, %r29, %r30;
shr.s32 %r32, %r31, 1;
cvt.u64.u32 %rd20, %r79;
mul.lo.s32 %r7, %r6, %r32;
shr.u32 %r33, %r21, 31;
add.s32 %r34, %r21, %r33;
shr.s32 %r35, %r34, 1;
mul.lo.s32 %r8, %r7, %r35;
mul.lo.s32 %r36, %r8, %r22;
cvt.s64.s32 %rd2, %r36;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB27_2;
cvt.u32.u64 %r37, %rd4;
cvt.u32.u64 %r38, %rd3;
div.u32 %r39, %r38, %r37;
cvt.u64.u32 %rd36, %r39;
bra.uni $L__BB27_3;
$L__BB27_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB27_3:
cvt.u32.u64 %r80, %rd36;
add.s32 %r40, %r79, 1;
cvt.u64.u32 %rd22, %r40;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB27_5;
cvt.u32.u64 %r41, %rd4;
cvt.u32.u64 %r42, %rd8;
div.u32 %r43, %r42, %r41;
cvt.u64.u32 %rd37, %r43;
bra.uni $L__BB27_6;
$L__BB27_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB27_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r80, %r6;
div.s32 %r44, %r10, %r6;
setp.ne.s32 %p6, %r11, %r44;
mov.pred %p18, 0;
@%p6 bra $L__BB27_8;
rem.s32 %r45, %r10, %r6;
setp.ne.s32 %p18, %r45, 0;
$L__BB27_8:
rem.s32 %r46, %r80, %r6;
setp.eq.s32 %p7, %r46, 0;
setp.eq.s32 %p8, %r80, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB27_22;
div.s32 %r12, %r80, %r8;
neg.s32 %r50, %r35;
mul.lo.s32 %r51, %r7, %r50;
mad.lo.s32 %r52, %r51, %r12, %r80;
div.s32 %r13, %r52, %r7;
mul.lo.s32 %r53, %r13, %r7;
sub.s32 %r54, %r52, %r53;
div.s32 %r14, %r54, %r6;
shl.b32 %r55, %r14, 1;
add.s32 %r56, %r55, %r2;
setp.ge.s32 %p11, %r56, %r20;
@%p11 bra $L__BB27_22;
mov.u32 %r57, %tid.x;
mad.lo.s32 %r58, %r14, %r21, %r13;
shl.b32 %r59, %r58, 7;
mad.lo.s32 %r60, %r12, %r20, %r2;
mad.lo.s32 %r61, %r60, %r21, %r3;
shl.b32 %r62, %r61, 6;
or.b32 %r63, %r59, %r57;
add.s32 %r64, %r63, %r62;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r64, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r65, %r79, 2;
add.s32 %r66, %r65, %r4;
mul.wide.u32 %rd26, %r66, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r67, %r4, 6;
or.b32 %r15, %r67, %r57;
cvt.u64.u32 %rd13, %r5;
$L__BB27_11:
add.s32 %r79, %r79, -1;
cvt.s64.s32 %rd28, %r79;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB27_13;
cvt.u32.u64 %r68, %rd4;
cvt.u32.u64 %r69, %rd14;
div.u32 %r70, %r69, %r68;
cvt.u64.u32 %rd38, %r70;
bra.uni $L__BB27_14;
$L__BB27_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB27_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r80, %r19;
mov.u32 %r80, %r19;
@%p13 bra $L__BB27_11;
cvt.u32.u64 %r71, %rd4;
shl.b32 %r72, %r79, 8;
add.s32 %r73, %r15, %r72;
cvt.s64.s32 %rd30, %r73;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r74, %r79, %r71;
shl.b32 %r75, %r74, 2;
add.s32 %r76, %r75, %r4;
mul.wide.u32 %rd34, %r76, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB27_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB27_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB27_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB27_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r77, %r19, %r6;
setp.eq.s32 %p16, %r77, 0;
@%p16 bra $L__BB27_21;
div.s32 %r78, %r19, %r6;
setp.ge.s32 %p17, %r78, %r11;
mov.u32 %r80, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB27_11;
$L__BB27_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB27_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<85>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r83, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 1;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 6;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 7;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 29;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 3;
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
@%p3 bra $L__BB23_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB23_3;
$L__BB23_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB23_3:
cvt.u32.u64 %r84, %rd36;
add.s32 %r41, %r83, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB23_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB23_6;
$L__BB23_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB23_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r84, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB23_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB23_8:
rem.s32 %r47, %r84, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r84, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB23_22;
div.s32 %r12, %r84, %r8;
neg.s32 %r51, %r36;
mul.lo.s32 %r52, %r7, %r51;
mad.lo.s32 %r53, %r52, %r12, %r84;
div.s32 %r13, %r53, %r7;
mul.lo.s32 %r54, %r13, %r7;
sub.s32 %r55, %r53, %r54;
div.s32 %r14, %r55, %r6;
shl.b32 %r56, %r14, 3;
add.s32 %r57, %r56, %r2;
setp.ge.s32 %p11, %r57, %r20;
@%p11 bra $L__BB23_22;
mov.u32 %r58, %tid.x;
mul.lo.s32 %r59, %r20, %r12;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r14, 9;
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
shl.b32 %r69, %r83, 4;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd26, %r70, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r71, %r4, 6;
or.b32 %r15, %r71, %r58;
cvt.u64.u32 %rd13, %r5;
$L__BB23_11:
add.s32 %r83, %r83, -1;
cvt.s64.s32 %rd28, %r83;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB23_13;
cvt.u32.u64 %r72, %rd4;
cvt.u32.u64 %r73, %rd14;
div.u32 %r74, %r73, %r72;
cvt.u64.u32 %rd38, %r74;
bra.uni $L__BB23_14;
$L__BB23_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB23_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r84, %r19;
mov.u32 %r84, %r19;
@%p13 bra $L__BB23_11;
cvt.u32.u64 %r75, %rd4;
shl.b32 %r76, %r83, 10;
add.s32 %r77, %r15, %r76;
cvt.s64.s32 %rd30, %r77;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r78, %r83, %r75;
shl.b32 %r79, %r78, 4;
add.s32 %r80, %r79, %r4;
mul.wide.u32 %rd34, %r80, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB23_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB23_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB23_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB23_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r81, %r19, %r6;
setp.eq.s32 %p16, %r81, 0;
@%p16 bra $L__BB23_21;
div.s32 %r82, %r19, %r6;
setp.ge.s32 %p17, %r82, %r11;
mov.u32 %r84, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB23_11;
$L__BB23_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB23_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<85>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r83, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 1;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 7;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 15;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 28;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 4;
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
@%p3 bra $L__BB21_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB21_3;
$L__BB21_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB21_3:
cvt.u32.u64 %r84, %rd36;
add.s32 %r41, %r83, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB21_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB21_6;
$L__BB21_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB21_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r84, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB21_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB21_8:
rem.s32 %r47, %r84, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r84, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB21_22;
div.s32 %r12, %r84, %r8;
neg.s32 %r51, %r36;
mul.lo.s32 %r52, %r7, %r51;
mad.lo.s32 %r53, %r52, %r12, %r84;
div.s32 %r13, %r53, %r7;
mul.lo.s32 %r54, %r13, %r7;
sub.s32 %r55, %r53, %r54;
div.s32 %r14, %r55, %r6;
shl.b32 %r56, %r14, 4;
add.s32 %r57, %r56, %r2;
setp.ge.s32 %p11, %r57, %r20;
@%p11 bra $L__BB21_22;
mov.u32 %r58, %tid.x;
mul.lo.s32 %r59, %r20, %r12;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r14, 10;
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
shl.b32 %r69, %r83, 5;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd26, %r70, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r71, %r4, 6;
or.b32 %r15, %r71, %r58;
cvt.u64.u32 %rd13, %r5;
$L__BB21_11:
add.s32 %r83, %r83, -1;
cvt.s64.s32 %rd28, %r83;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB21_13;
cvt.u32.u64 %r72, %rd4;
cvt.u32.u64 %r73, %rd14;
div.u32 %r74, %r73, %r72;
cvt.u64.u32 %rd38, %r74;
bra.uni $L__BB21_14;
$L__BB21_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB21_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r84, %r19;
mov.u32 %r84, %r19;
@%p13 bra $L__BB21_11;
cvt.u32.u64 %r75, %rd4;
shl.b32 %r76, %r83, 11;
add.s32 %r77, %r15, %r76;
cvt.s64.s32 %rd30, %r77;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r78, %r83, %r75;
shl.b32 %r79, %r78, 5;
add.s32 %r80, %r79, %r4;
mul.wide.u32 %rd34, %r80, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
)PTX"
R"PTX(sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB21_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB21_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB21_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB21_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r81, %r19, %r6;
setp.eq.s32 %p16, %r81, 0;
@%p16 bra $L__BB21_21;
div.s32 %r82, %r19, %r6;
setp.ge.s32 %p17, %r82, %r11;
mov.u32 %r84, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB21_11;
$L__BB21_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB21_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<85>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi32ELi2EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r83, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 1;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 8;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 31;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 27;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 5;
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
@%p3 bra $L__BB3_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB3_3;
$L__BB3_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB3_3:
cvt.u32.u64 %r84, %rd36;
add.s32 %r41, %r83, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB3_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB3_6;
$L__BB3_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB3_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r84, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB3_8:
rem.s32 %r47, %r84, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r84, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;
div.s32 %r12, %r84, %r8;
neg.s32 %r51, %r36;
mul.lo.s32 %r52, %r7, %r51;
mad.lo.s32 %r53, %r52, %r12, %r84;
div.s32 %r13, %r53, %r7;
mul.lo.s32 %r54, %r13, %r7;
sub.s32 %r55, %r53, %r54;
div.s32 %r14, %r55, %r6;
shl.b32 %r56, %r14, 5;
add.s32 %r57, %r56, %r2;
setp.ge.s32 %p11, %r57, %r20;
@%p11 bra $L__BB3_22;
mov.u32 %r58, %tid.x;
mul.lo.s32 %r59, %r20, %r12;
shl.b32 %r60, %r59, 6;
shl.b32 %r61, %r14, 11;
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
shl.b32 %r69, %r83, 6;
add.s32 %r70, %r69, %r4;
mul.wide.u32 %rd26, %r70, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r71, %r4, 6;
or.b32 %r15, %r71, %r58;
cvt.u64.u32 %rd13, %r5;
$L__BB3_11:
add.s32 %r83, %r83, -1;
cvt.s64.s32 %rd28, %r83;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB3_13;
cvt.u32.u64 %r72, %rd4;
cvt.u32.u64 %r73, %rd14;
div.u32 %r74, %r73, %r72;
cvt.u64.u32 %rd38, %r74;
bra.uni $L__BB3_14;
$L__BB3_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB3_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r84, %r19;
mov.u32 %r84, %r19;
@%p13 bra $L__BB3_11;
cvt.u32.u64 %r75, %rd4;
shl.b32 %r76, %r83, 12;
add.s32 %r77, %r15, %r76;
cvt.s64.s32 %rd30, %r77;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r78, %r83, %r75;
shl.b32 %r79, %r78, 6;
add.s32 %r80, %r79, %r4;
mul.wide.u32 %rd34, %r80, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB3_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB3_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB3_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r81, %r19, %r6;
setp.eq.s32 %p16, %r81, 0;
@%p16 bra $L__BB3_21;
div.s32 %r82, %r19, %r6;
setp.ge.s32 %p17, %r82, %r11;
mov.u32 %r84, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB3_11;
$L__BB3_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB3_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<80>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r78, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
mov.u32 %r24, %nctaid.x;
shl.b32 %r4, %r24, 4;
add.s32 %r25, %r22, %r23;
add.s32 %r26, %r25, -1;
div.s32 %r5, %r26, %r23;
cvt.u64.u32 %rd20, %r78;
mul.lo.s32 %r6, %r5, %r19;
shr.s32 %r27, %r20, 31;
shr.u32 %r28, %r27, 30;
add.s32 %r29, %r20, %r28;
shr.s32 %r30, %r29, 2;
mul.lo.s32 %r7, %r6, %r30;
mul.lo.s32 %r31, %r7, %r21;
cvt.s64.s32 %rd2, %r31;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r24;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB18_2;
cvt.u32.u64 %r32, %rd4;
cvt.u32.u64 %r33, %rd3;
div.u32 %r34, %r33, %r32;
cvt.u64.u32 %rd36, %r34;
bra.uni $L__BB18_3;
$L__BB18_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB18_3:
cvt.u32.u64 %r79, %rd36;
add.s32 %r35, %r78, 1;
cvt.u64.u32 %rd22, %r35;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB18_5;
cvt.u32.u64 %r36, %rd4;
cvt.u32.u64 %r37, %rd8;
div.u32 %r38, %r37, %r36;
cvt.u64.u32 %rd37, %r38;
bra.uni $L__BB18_6;
$L__BB18_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB18_6:
cvt.u32.u64 %r9, %rd37;
div.s32 %r10, %r79, %r5;
div.s32 %r39, %r9, %r5;
setp.ne.s32 %p6, %r10, %r39;
mov.pred %p18, 0;
@%p6 bra $L__BB18_8;
rem.s32 %r40, %r9, %r5;
setp.ne.s32 %p18, %r40, 0;
$L__BB18_8:
rem.s32 %r41, %r79, %r5;
setp.eq.s32 %p7, %r41, 0;
setp.eq.s32 %p8, %r79, %r9;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB18_22;
div.s32 %r11, %r79, %r7;
neg.s32 %r46, %r30;
mul.lo.s32 %r47, %r6, %r46;
mad.lo.s32 %r48, %r47, %r11, %r79;
div.s32 %r12, %r48, %r6;
mul.lo.s32 %r49, %r12, %r6;
sub.s32 %r50, %r48, %r49;
div.s32 %r13, %r50, %r5;
add.s32 %r51, %r13, %r2;
setp.ge.s32 %p11, %r51, %r19;
@%p11 bra $L__BB18_22;
mov.u32 %r52, %tid.x;
shl.b32 %r53, %r12, 8;
mad.lo.s32 %r54, %r20, %r2, %r3;
shl.b32 %r55, %r54, 6;
mad.lo.s32 %r56, %r11, %r19, %r13;
mul.lo.s32 %r57, %r20, %r56;
shl.b32 %r58, %r57, 6;
or.b32 %r59, %r55, %r52;
add.s32 %r60, %r59, %r53;
add.s32 %r61, %r60, %r58;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r61, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
add.s32 %r62, %r2, %r78;
shl.b32 %r63, %r62, 2;
add.s32 %r64, %r63, %r3;
mul.wide.s32 %rd26, %r64, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r65, %r3, 6;
or.b32 %r14, %r65, %r52;
cvt.u64.u32 %rd13, %r4;
$L__BB18_11:
add.s32 %r78, %r78, -1;
cvt.s64.s32 %rd28, %r78;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB18_13;
cvt.u32.u64 %r66, %rd4;
cvt.u32.u64 %r67, %rd14;
div.u32 %r68, %r67, %r66;
cvt.u64.u32 %rd38, %r68;
bra.uni $L__BB18_14;
$L__BB18_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB18_14:
cvt.u32.u64 %r18, %rd38;
setp.eq.s32 %p13, %r79, %r18;
mov.u32 %r79, %r18;
@%p13 bra $L__BB18_11;
cvt.u32.u64 %r69, %rd4;
add.s32 %r70, %r78, %r2;
shl.b32 %r71, %r70, 8;
add.s32 %r72, %r14, %r71;
cvt.s64.s32 %rd30, %r72;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r73, %r70, %r69;
shl.b32 %r74, %r73, 2;
add.s32 %r75, %r74, %r3;
mul.wide.u32 %rd34, %r75, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB18_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB18_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB18_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB18_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r76, %r18, %r5;
setp.eq.s32 %p16, %r76, 0;
@%p16 bra $L__BB18_21;
div.s32 %r77, %r18, %r5;
setp.ge.s32 %p17, %r77, %r10;
mov.u32 %r79, %r18;
mov.f32 %f27, %f9;
@%p17 bra $L__BB18_11;
$L__BB18_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB18_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<86>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r84, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 2;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 5;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 1;
shr.u32 %r30, %r29, 31;
add.s32 %r31, %r29, %r30;
shr.s32 %r32, %r31, 1;
cvt.u64.u32 %rd20, %r84;
mul.lo.s32 %r7, %r6, %r32;
shr.s32 %r33, %r21, 31;
shr.u32 %r34, %r33, 30;
add.s32 %r35, %r21, %r34;
shr.s32 %r36, %r35, 2;
mul.lo.s32 %r8, %r7, %r36;
mul.lo.s32 %r37, %r8, %r22;
cvt.s64.s32 %rd2, %r37;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB16_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB16_3;
$L__BB16_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB16_3:
cvt.u32.u64 %r85, %rd36;
add.s32 %r41, %r84, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB16_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB16_6;
$L__BB16_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB16_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r85, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB16_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB16_8:
rem.s32 %r47, %r85, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r85, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB16_22;
div.s32 %r12, %r85, %r8;
neg.s32 %r52, %r36;
mul.lo.s32 %r53, %r7, %r52;
mad.lo.s32 %r54, %r53, %r12, %r85;
div.s32 %r13, %r54, %r7;
mul.lo.s32 %r55, %r13, %r7;
sub.s32 %r56, %r54, %r55;
div.s32 %r14, %r56, %r6;
shl.b32 %r57, %r14, 1;
add.s32 %r58, %r57, %r2;
setp.ge.s32 %p11, %r58, %r20;
@%p11 bra $L__BB16_22;
mov.u32 %r59, %tid.x;
mul.lo.s32 %r60, %r20, %r12;
shl.b32 %r61, %r60, 6;
shl.b32 %r62, %r14, 7;
shl.b32 %r63, %r13, 8;
mad.lo.s32 %r64, %r21, %r2, %r3;
shl.b32 %r65, %r64, 6;
add.s32 %r66, %r61, %r62;
or.b32 %r67, %r65, %r59;
add.s32 %r68, %r67, %r63;
mad.lo.s32 %r69, %r66, %r21, %r68;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r69, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r70, %r84, 3;
add.s32 %r71, %r70, %r4;
mul.wide.u32 %rd26, %r71, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r72, %r4, 6;
or.b32 %r15, %r72, %r59;
cvt.u64.u32 %rd13, %r5;
$L__BB16_11:
add.s32 %r84, %r84, -1;
cvt.s64.s32 %rd28, %r84;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB16_13;
cvt.u32.u64 %r73, %rd4;
cvt.u32.u64 %r74, %rd14;
div.u32 %r75, %r74, %r73;
cvt.u64.u32 %rd38, %r75;
bra.uni $L__BB16_14;
$L__BB16_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB16_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r85, %r19;
mov.u32 %r85, %r19;
@%p13 bra $L__BB16_11;
cvt.u32.u64 %r76, %rd4;
shl.b32 %r77, %r84, 9;
add.s32 %r78, %r15, %r77;
cvt.s64.s32 %rd30, %r78;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r79, %r84, %r76;
shl.b32 %r80, %r79, 3;
add.s32 %r81, %r80, %r4;
mul.wide.u32 %rd34, %r81, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB16_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB16_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB16_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB16_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r82, %r19, %r6;
setp.eq.s32 %p16, %r82, 0;
@%p16 bra $L__BB16_21;
div.s32 %r83, %r19, %r6;
setp.ge.s32 %p17, %r83, %r11;
mov.u32 %r85, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB16_11;
$L__BB16_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB16_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<84>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r82, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 2;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 6;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 3;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 30;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 2;
cvt.u64.u32 %rd20, %r82;
mul.lo.s32 %r7, %r6, %r33;
shr.s32 %r34, %r21, 31;
shr.u32 %r35, %r34, 30;
add.s32 %r36, %r21, %r35;
shr.s32 %r37, %r36, 2;
mul.lo.s32 %r8, %r7, %r37;
mul.lo.s32 %r38, %r8, %r22;
cvt.s64.s32 %rd2, %r38;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB14_2;
cvt.u32.u64 %r39, %rd4;
cvt.u32.u64 %r40, %rd3;
div.u32 %r41, %r40, %r39;
cvt.u64.u32 %rd36, %r41;
bra.uni $L__BB14_3;
$L__BB14_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB14_3:
cvt.u32.u64 %r83, %rd36;
add.s32 %r42, %r82, 1;
cvt.u64.u32 %rd22, %r42;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB14_5;
cvt.u32.u64 %r43, %rd4;
cvt.u32.u64 %r44, %rd8;
div.u32 %r45, %r44, %r43;
cvt.u64.u32 %rd37, %r45;
bra.uni $L__BB14_6;
$L__BB14_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB14_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r83, %r6;
div.s32 %r46, %r10, %r6;
setp.ne.s32 %p6, %r11, %r46;
mov.pred %p18, 0;
@%p6 bra $L__BB14_8;
rem.s32 %r47, %r10, %r6;
setp.ne.s32 %p18, %r47, 0;
$L__BB14_8:
rem.s32 %r48, %r83, %r6;
setp.eq.s32 %p7, %r48, 0;
setp.eq.s32 %p8, %r83, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB14_22;
div.s32 %r12, %r83, %r8;
neg.s32 %r53, %r37;
mul.lo.s32 %r54, %r7, %r53;
mad.lo.s32 %r55, %r54, %r12, %r83;
div.s32 %r13, %r55, %r7;
mul.lo.s32 %r56, %r13, %r7;
sub.s32 %r57, %r55, %r56;
div.s32 %r14, %r57, %r6;
shl.b32 %r58, %r14, 2;
add.s32 %r59, %r58, %r2;
setp.ge.s32 %p11, %r59, %r20;
@%p11 bra $L__BB14_22;
mov.u32 %r60, %tid.x;
mad.lo.s32 %r61, %r14, %r21, %r13;
shl.b32 %r62, %r61, 8;
mad.lo.s32 %r63, %r12, %r20, %r2;
mad.lo.s32 %r64, %r63, %r21, %r3;
shl.b32 %r65, %r64, 6;
or.b32 %r66, %r62, %r60;
add.s32 %r67, %r66, %r65;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r67, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r68, %r82, 4;
add.s32 %r69, %r68, %r4;
mul.wide.u32 %rd26, %r69, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r70, %r4, 6;
or.b32 %r15, %r70, %r60;
cvt.u64.u32 %rd13, %r5;
$L__BB14_11:
add.s32 %r82, %r82, -1;
cvt.s64.s32 %rd28, %r82;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB14_13;
cvt.u32.u64 %r71, %rd4;
cvt.u32.u64 %r72, %rd14;
div.u32 %r73, %r72, %r71;
cvt.u64.u32 %rd38, %r73;
bra.uni $L__BB14_14;
$L__BB14_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB14_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r83, %r19;
mov.u32 %r83, %r19;
@%p13 bra $L__BB14_11;
cvt.u32.u64 %r74, %rd4;
shl.b32 %r75, %r82, 10;
add.s32 %r76, %r15, %r75;
cvt.s64.s32 %rd30, %r76;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r77, %r82, %r74;
shl.b32 %r78, %r77, 4;
add.s32 %r79, %r78, %r4;
mul.wide.u32 %rd34, %r79, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB14_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB14_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB14_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB14_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r80, %r19, %r6;
setp.eq.s32 %p16, %r80, 0;
@%p16 bra $L__BB14_21;
div.s32 %r81, %r19, %r6;
setp.ge.s32 %p17, %r81, %r11;
mov.u32 %r83, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB14_11;
$L__BB14_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB14_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<87>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r85, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 2;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 7;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 7;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 29;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 3;
cvt.u64.u32 %rd20, %r85;
mul.lo.s32 %r7, %r6, %r33;
shr.s32 %r34, %r21, 31;
shr.u32 %r35, %r34, 30;
add.s32 %r36, %r21, %r35;
shr.s32 %r37, %r36, 2;
mul.lo.s32 %r8, %r7, %r37;
mul.lo.s32 %r38, %r8, %r22;
cvt.s64.s32 %rd2, %r38;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB12_2;
cvt.u32.u64 %r39, %rd4;
cvt.u32.u64 %r40, %rd3;
div.u32 %r41, %r40, %r39;
cvt.u64.u32 %rd36, %r41;
bra.uni $L__BB12_3;
$L__BB12_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB12_3:
cvt.u32.u64 %r86, %rd36;
add.s32 %r42, %r85, 1;
cvt.u64.u32 %rd22, %r42;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB12_5;
cvt.u32.u64 %r43, %rd4;
cvt.u32.u64 %r44, %rd8;
div.u32 %r45, %r44, %r43;
cvt.u64.u32 %rd37, %r45;
bra.uni $L__BB12_6;
$L__BB12_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB12_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r86, %r6;
div.s32 %r46, %r10, %r6;
setp.ne.s32 %p6, %r11, %r46;
mov.pred %p18, 0;
@%p6 bra $L__BB12_8;
rem.s32 %r47, %r10, %r6;
setp.ne.s32 %p18, %r47, 0;
$L__BB12_8:
rem.s32 %r48, %r86, %r6;
setp.eq.s32 %p7, %r48, 0;
setp.eq.s32 %p8, %r86, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB12_22;
div.s32 %r12, %r86, %r8;
neg.s32 %r53, %r37;
mul.lo.s32 %r54, %r7, %r53;
mad.lo.s32 %r55, %r54, %r12, %r86;
div.s32 %r13, %r55, %r7;
mul.lo.s32 %r56, %r13, %r7;
sub.s32 %r57, %r55, %r56;
div.s32 %r14, %r57, %r6;
shl.b32 %r58, %r14, 3;
add.s32 %r59, %r58, %r2;
setp.ge.s32 %p11, %r59, %r20;
@%p11 bra $L__BB12_22;
mov.u32 %r60, %tid.x;
mul.lo.s32 %r61, %r20, %r12;
shl.b32 %r62, %r61, 6;
shl.b32 %r63, %r14, 9;
shl.b32 %r64, %r13, 8;
mad.lo.s32 %r65, %r21, %r2, %r3;
shl.b32 %r66, %r65, 6;
add.s32 %r67, %r62, %r63;
or.b32 %r68, %r66, %r60;
add.s32 %r69, %r68, %r64;
mad.lo.s32 %r70, %r67, %r21, %r69;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r70, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r71, %r85, 5;
add.s32 %r72, %r71, %r4;
mul.wide.u32 %rd26, %r72, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r73, %r4, 6;
or.b32 %r15, %r73, %r60;
cvt.u64.u32 %rd13, %r5;
$L__BB12_11:
add.s32 %r85, %r85, -1;
cvt.s64.s32 %rd28, %r85;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB12_13;
cvt.u32.u64 %r74, %rd4;
cvt.u32.u64 %r75, %rd14;
div.u32 %r76, %r75, %r74;
cvt.u64.u32 %rd38, %r76;
bra.uni $L__BB12_14;
$L__BB12_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB12_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r86, %r19;
mov.u32 %r86, %r19;
@%p13 bra $L__BB12_11;
cvt.u32.u64 %r77, %rd4;
shl.b32 %r78, %r85, 11;
add.s32 %r79, %r15, %r78;
cvt.s64.s32 %rd30, %r79;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r80, %r85, %r77;
shl.b32 %r81, %r80, 5;
add.s32 %r82, %r81, %r4;
mul.wide.u32 %rd34, %r82, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB12_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB12_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB12_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB12_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r83, %r19, %r6;
setp.eq.s32 %p16, %r83, 0;
@%p16 bra $L__BB12_21;
div.s32 %r84, %r19, %r6;
setp.ge.s32 %p17, %r84, %r11;
mov.u32 %r86, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB12_11;
$L__BB12_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB12_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<87>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi16ELi4EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r85, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 2;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 8;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 15;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 28;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 4;
cvt.u64.u32 %rd20, %r85;
mul.lo.s32 %r7, %r6, %r33;
shr.s32 %r34, %r21, 31;
shr.u32 %r35, %r34, 30;
add.s32 %r36, %r21, %r35;
shr.s32 %r37, %r36, 2;
mul.lo.s32 %r8, %r7, %r37;
mul.lo.s32 %r38, %r8, %r22;
cvt.s64.s32 %rd2, %r38;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB3_2;
cvt.u32.u64 %r39, %rd4;
cvt.u32.u64 %r40, %rd3;
div.u32 %r41, %r40, %r39;
cvt.u64.u32 %rd36, %r41;
bra.uni $L__BB3_3;
$L__BB3_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB3_3:
cvt.u32.u64 %r86, %rd36;
add.s32 %r42, %r85, 1;
cvt.u64.u32 %rd22, %r42;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB3_5;
cvt.u32.u64 %r43, %rd4;
cvt.u32.u64 %r44, %rd8;
div.u32 %r45, %r44, %r43;
cvt.u64.u32 %rd37, %r45;
bra.uni $L__BB3_6;
$L__BB3_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB3_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r86, %r6;
div.s32 %r46, %r10, %r6;
setp.ne.s32 %p6, %r11, %r46;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;
rem.s32 %r47, %r10, %r6;
setp.ne.s32 %p18, %r47, 0;
$L__BB3_8:
rem.s32 %r48, %r86, %r6;
setp.eq.s32 %p7, %r48, 0;
setp.eq.s32 %p8, %r86, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;
div.s32 %r12, %r86, %r8;
neg.s32 %r53, %r37;
mul.lo.s32 %r54, %r7, %r53;
mad.lo.s32 %r55, %r54, %r12, %r86;
div.s32 %r13, %r55, %r7;
mul.lo.s32 %r56, %r13, %r7;
sub.s32 %r57, %r55, %r56;
div.s32 %r14, %r57, %r6;
shl.b32 %r58, %r14, 4;
add.s32 %r59, %r58, %r2;
setp.ge.s32 %p11, %r59, %r20;
@%p11 bra $L__BB3_22;
mov.u32 %r60, %tid.x;
mul.lo.s32 %r61, %r20, %r12;
shl.b32 %r62, %r61, 6;
shl.b32 %r63, %r14, 10;
shl.b32 %r64, %r13, 8;
mad.lo.s32 %r65, %r21, %r2, %r3;
shl.b32 %r66, %r65, 6;
add.s32 %r67, %r62, %r63;
or.b32 %r68, %r66, %r60;
add.s32 %r69, %r68, %r64;
mad.lo.s32 %r70, %r67, %r21, %r69;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r70, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r71, %r85, 6;
add.s32 %r72, %r71, %r4;
mul.wide.u32 %rd26, %r72, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r73, %r4, 6;
or.b32 %r15, %r73, %r60;
cvt.u64.u32 %rd13, %r5;
$L__BB3_11:
add.s32 %r85, %r85, -1;
cvt.s64.s32 %rd28, %r85;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB3_13;
cvt.u32.u64 %r74, %rd4;
cvt.u32.u64 %r75, %rd14;
div.u32 %r76, %r75, %r74;
cvt.u64.u32 %rd38, %r76;
bra.uni $L__BB3_14;
$L__BB3_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB3_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r86, %r19;
mov.u32 %r86, %r19;
@%p13 bra $L__BB3_11;
cvt.u32.u64 %r77, %rd4;
shl.b32 %r78, %r85, 12;
add.s32 %r79, %r15, %r78;
cvt.s64.s32 %rd30, %r79;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r80, %r85, %r77;
shl.b32 %r81, %r80, 6;
add.s32 %r82, %r81, %r4;
mul.wide.u32 %rd34, %r82, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB3_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB3_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB3_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r83, %r19, %r6;
setp.eq.s32 %p16, %r83, 0;
@%p16 bra $L__BB3_21;
div.s32 %r84, %r19, %r6;
setp.ge.s32 %p17, %r84, %r11;
mov.u32 %r86, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB3_11;
$L__BB3_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB3_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<80>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r19, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi1ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r78, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
mov.u32 %r24, %nctaid.x;
shl.b32 %r4, %r24, 5;
add.s32 %r25, %r22, %r23;
add.s32 %r26, %r25, -1;
div.s32 %r5, %r26, %r23;
cvt.u64.u32 %rd20, %r78;
mul.lo.s32 %r6, %r5, %r19;
shr.s32 %r27, %r20, 31;
shr.u32 %r28, %r27, 29;
add.s32 %r29, %r20, %r28;
shr.s32 %r30, %r29, 3;
mul.lo.s32 %r7, %r6, %r30;
mul.lo.s32 %r31, %r7, %r21;
cvt.s64.s32 %rd2, %r31;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r24;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB9_2;
cvt.u32.u64 %r32, %rd4;
cvt.u32.u64 %r33, %rd3;
div.u32 %r34, %r33, %r32;
cvt.u64.u32 %rd36, %r34;
bra.uni $L__BB9_3;
$L__BB9_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB9_3:
cvt.u32.u64 %r79, %rd36;
add.s32 %r35, %r78, 1;
cvt.u64.u32 %rd22, %r35;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB9_5;
cvt.u32.u64 %r36, %rd4;
cvt.u32.u64 %r37, %rd8;
div.u32 %r38, %r37, %r36;
cvt.u64.u32 %rd37, %r38;
bra.uni $L__BB9_6;
$L__BB9_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB9_6:
cvt.u32.u64 %r9, %rd37;
div.s32 %r10, %r79, %r5;
div.s32 %r39, %r9, %r5;
setp.ne.s32 %p6, %r10, %r39;
mov.pred %p18, 0;
@%p6 bra $L__BB9_8;
rem.s32 %r40, %r9, %r5;
setp.ne.s32 %p18, %r40, 0;
$L__BB9_8:
rem.s32 %r41, %r79, %r5;
setp.eq.s32 %p7, %r41, 0;
setp.eq.s32 %p8, %r79, %r9;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB9_22;
div.s32 %r11, %r79, %r7;
neg.s32 %r46, %r30;
mul.lo.s32 %r47, %r6, %r46;
mad.lo.s32 %r48, %r47, %r11, %r79;
div.s32 %r12, %r48, %r6;
mul.lo.s32 %r49, %r12, %r6;
sub.s32 %r50, %r48, %r49;
div.s32 %r13, %r50, %r5;
add.s32 %r51, %r13, %r2;
setp.ge.s32 %p11, %r51, %r19;
@%p11 bra $L__BB9_22;
mov.u32 %r52, %tid.x;
shl.b32 %r53, %r12, 9;
mad.lo.s32 %r54, %r20, %r2, %r3;
shl.b32 %r55, %r54, 6;
mad.lo.s32 %r56, %r11, %r19, %r13;
mul.lo.s32 %r57, %r20, %r56;
shl.b32 %r58, %r57, 6;
or.b32 %r59, %r55, %r52;
add.s32 %r60, %r59, %r53;
add.s32 %r61, %r60, %r58;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r61, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
add.s32 %r62, %r2, %r78;
shl.b32 %r63, %r62, 3;
add.s32 %r64, %r63, %r3;
mul.wide.s32 %rd26, %r64, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r65, %r3, 6;
or.b32 %r14, %r65, %r52;
cvt.u64.u32 %rd13, %r4;
$L__BB9_11:
add.s32 %r78, %r78, -1;
cvt.s64.s32 %rd28, %r78;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB9_13;
cvt.u32.u64 %r66, %rd4;
cvt.u32.u64 %r67, %rd14;
div.u32 %r68, %r67, %r66;
cvt.u64.u32 %rd38, %r68;
bra.uni $L__BB9_14;
$L__BB9_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB9_14:
cvt.u32.u64 %r18, %rd38;
setp.eq.s32 %p13, %r79, %r18;
mov.u32 %r79, %r18;
@%p13 bra $L__BB9_11;
cvt.u32.u64 %r69, %rd4;
add.s32 %r70, %r78, %r2;
shl.b32 %r71, %r70, 9;
add.s32 %r72, %r14, %r71;
cvt.s64.s32 %rd30, %r72;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r73, %r70, %r69;
shl.b32 %r74, %r73, 3;
add.s32 %r75, %r74, %r3;
mul.wide.u32 %rd34, %r75, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB9_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB9_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB9_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB9_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r76, %r18, %r5;
setp.eq.s32 %p16, %r76, 0;
@%p16 bra $L__BB9_21;
div.s32 %r77, %r18, %r5;
setp.ge.s32 %p17, %r77, %r10;
mov.u32 %r79, %r18;
mov.f32 %f27, %f9;
@%p17 bra $L__BB9_11;
$L__BB9_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB9_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<86>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi2ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r84, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 3;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 6;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 1;
shr.u32 %r30, %r29, 31;
add.s32 %r31, %r29, %r30;
shr.s32 %r32, %r31, 1;
cvt.u64.u32 %rd20, %r84;
mul.lo.s32 %r7, %r6, %r32;
shr.s32 %r33, %r21, 31;
shr.u32 %r34, %r33, 29;
add.s32 %r35, %r21, %r34;
shr.s32 %r36, %r35, 3;
mul.lo.s32 %r8, %r7, %r36;
mul.lo.s32 %r37, %r8, %r22;
cvt.s64.s32 %rd2, %r37;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB6_2;
cvt.u32.u64 %r38, %rd4;
cvt.u32.u64 %r39, %rd3;
div.u32 %r40, %r39, %r38;
cvt.u64.u32 %rd36, %r40;
bra.uni $L__BB6_3;
$L__BB6_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB6_3:
cvt.u32.u64 %r85, %rd36;
add.s32 %r41, %r84, 1;
cvt.u64.u32 %rd22, %r41;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB6_5;
cvt.u32.u64 %r42, %rd4;
cvt.u32.u64 %r43, %rd8;
div.u32 %r44, %r43, %r42;
cvt.u64.u32 %rd37, %r44;
bra.uni $L__BB6_6;
$L__BB6_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB6_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r85, %r6;
div.s32 %r45, %r10, %r6;
setp.ne.s32 %p6, %r11, %r45;
mov.pred %p18, 0;
@%p6 bra $L__BB6_8;
rem.s32 %r46, %r10, %r6;
setp.ne.s32 %p18, %r46, 0;
$L__BB6_8:
rem.s32 %r47, %r85, %r6;
setp.eq.s32 %p7, %r47, 0;
setp.eq.s32 %p8, %r85, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB6_22;
div.s32 %r12, %r85, %r8;
neg.s32 %r52, %r36;
mul.lo.s32 %r53, %r7, %r52;
mad.lo.s32 %r54, %r53, %r12, %r85;
div.s32 %r13, %r54, %r7;
mul.lo.s32 %r55, %r13, %r7;
sub.s32 %r56, %r54, %r55;
div.s32 %r14, %r56, %r6;
shl.b32 %r57, %r14, 1;
add.s32 %r58, %r57, %r2;
setp.ge.s32 %p11, %r58, %r20;
@%p11 bra $L__BB6_22;
mov.u32 %r59, %tid.x;
mul.lo.s32 %r60, %r20, %r12;
shl.b32 %r61, %r60, 6;
shl.b32 %r62, %r14, 7;
shl.b32 %r63, %r13, 9;
mad.lo.s32 %r64, %r21, %r2, %r3;
shl.b32 %r65, %r64, 6;
add.s32 %r66, %r61, %r62;
or.b32 %r67, %r65, %r59;
add.s32 %r68, %r67, %r63;
mad.lo.s32 %r69, %r66, %r21, %r68;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r69, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r70, %r84, 4;
add.s32 %r71, %r70, %r4;
mul.wide.u32 %rd26, %r71, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r72, %r4, 6;
or.b32 %r15, %r72, %r59;
cvt.u64.u32 %rd13, %r5;
$L__BB6_11:
add.s32 %r84, %r84, -1;
cvt.s64.s32 %rd28, %r84;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB6_13;
cvt.u32.u64 %r73, %rd4;
cvt.u32.u64 %r74, %rd14;
div.u32 %r75, %r74, %r73;
cvt.u64.u32 %rd38, %r75;
bra.uni $L__BB6_14;
$L__BB6_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB6_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r85, %r19;
mov.u32 %r85, %r19;
@%p13 bra $L__BB6_11;
cvt.u32.u64 %r76, %rd4;
shl.b32 %r77, %r84, 10;
add.s32 %r78, %r15, %r77;
cvt.s64.s32 %rd30, %r78;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r79, %r84, %r76;
shl.b32 %r80, %r79, 4;
add.s32 %r81, %r80, %r4;
mul.wide.u32 %rd34, %r81, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB6_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB6_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB6_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB6_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r82, %r19, %r6;
setp.eq.s32 %p16, %r82, 0;
@%p16 bra $L__BB6_21;
div.s32 %r83, %r19, %r6;
setp.ge.s32 %p17, %r83, %r11;
mov.u32 %r85, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB6_11;
$L__BB6_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB6_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<87>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi4ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r85, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 3;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 7;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 3;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 30;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 2;
cvt.u64.u32 %rd20, %r85;
mul.lo.s32 %r7, %r6, %r33;
shr.s32 %r34, %r21, 31;
shr.u32 %r35, %r34, 29;
add.s32 %r36, %r21, %r35;
shr.s32 %r37, %r36, 3;
mul.lo.s32 %r8, %r7, %r37;
mul.lo.s32 %r38, %r8, %r22;
cvt.s64.s32 %rd2, %r38;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB2_2;
cvt.u32.u64 %r39, %rd4;
cvt.u32.u64 %r40, %rd3;
div.u32 %r41, %r40, %r39;
cvt.u64.u32 %rd36, %r41;
bra.uni $L__BB2_3;
$L__BB2_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB2_3:
cvt.u32.u64 %r86, %rd36;
add.s32 %r42, %r85, 1;
cvt.u64.u32 %rd22, %r42;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB2_5;
cvt.u32.u64 %r43, %rd4;
cvt.u32.u64 %r44, %rd8;
div.u32 %r45, %r44, %r43;
cvt.u64.u32 %rd37, %r45;
bra.uni $L__BB2_6;
$L__BB2_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB2_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r86, %r6;
div.s32 %r46, %r10, %r6;
setp.ne.s32 %p6, %r11, %r46;
mov.pred %p18, 0;
@%p6 bra $L__BB2_8;
rem.s32 %r47, %r10, %r6;
setp.ne.s32 %p18, %r47, 0;
$L__BB2_8:
rem.s32 %r48, %r86, %r6;
setp.eq.s32 %p7, %r48, 0;
setp.eq.s32 %p8, %r86, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB2_22;
div.s32 %r12, %r86, %r8;
neg.s32 %r53, %r37;
mul.lo.s32 %r54, %r7, %r53;
mad.lo.s32 %r55, %r54, %r12, %r86;
div.s32 %r13, %r55, %r7;
mul.lo.s32 %r56, %r13, %r7;
sub.s32 %r57, %r55, %r56;
div.s32 %r14, %r57, %r6;
shl.b32 %r58, %r14, 2;
add.s32 %r59, %r58, %r2;
setp.ge.s32 %p11, %r59, %r20;
@%p11 bra $L__BB2_22;
mov.u32 %r60, %tid.x;
mul.lo.s32 %r61, %r20, %r12;
shl.b32 %r62, %r61, 6;
shl.b32 %r63, %r14, 8;
shl.b32 %r64, %r13, 9;
mad.lo.s32 %r65, %r21, %r2, %r3;
shl.b32 %r66, %r65, 6;
add.s32 %r67, %r62, %r63;
or.b32 %r68, %r66, %r60;
add.s32 %r69, %r68, %r64;
mad.lo.s32 %r70, %r67, %r21, %r69;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r70, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r71, %r85, 5;
add.s32 %r72, %r71, %r4;
mul.wide.u32 %rd26, %r72, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r73, %r4, 6;
or.b32 %r15, %r73, %r60;
cvt.u64.u32 %rd13, %r5;
$L__BB2_11:
add.s32 %r85, %r85, -1;
cvt.s64.s32 %rd28, %r85;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB2_13;
cvt.u32.u64 %r74, %rd4;
cvt.u32.u64 %r75, %rd14;
div.u32 %r76, %r75, %r74;
cvt.u64.u32 %rd38, %r76;
bra.uni $L__BB2_14;
$L__BB2_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB2_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r86, %r19;
mov.u32 %r86, %r19;
@%p13 bra $L__BB2_11;
cvt.u32.u64 %r77, %rd4;
shl.b32 %r78, %r85, 11;
add.s32 %r79, %r15, %r78;
cvt.s64.s32 %rd30, %r79;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r80, %r85, %r77;
shl.b32 %r81, %r80, 5;
add.s32 %r82, %r81, %r4;
mul.wide.u32 %rd34, %r82, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB2_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB2_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB2_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB2_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r83, %r19, %r6;
setp.eq.s32 %p16, %r83, 0;
@%p16 bra $L__BB2_21;
div.s32 %r84, %r19, %r6;
setp.ge.s32 %p17, %r84, %r11;
mov.u32 %r86, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB2_11;
$L__BB2_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB2_22:
ret;
}

.entry _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii(
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_0,
.param .u64 .ptr .align 1 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_1,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_2,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_3,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_4,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_5,
.param .u32 _Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_6
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .b32 %r<84>;
.reg .b32 %f<31>;
.reg .b64 %rd<39>;
ld.param.u64 %rd18, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_0];
ld.param.u64 %rd19, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_1];
ld.param.u32 %r20, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_2];
ld.param.u32 %r21, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_3];
ld.param.u32 %r22, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_4];
ld.param.u32 %r23, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_5];
ld.param.u32 %r24, [_Z25flash_attn_stream_k_fixupILi64ELi8ELi8EEvPfPK6float2iiiii_param_6];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r82, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %ctaid.z;
shl.b32 %r25, %r2, 3;
add.s32 %r4, %r25, %r3;
mov.u32 %r26, %nctaid.x;
shl.b32 %r5, %r26, 8;
add.s32 %r27, %r23, %r24;
add.s32 %r28, %r27, -1;
div.s32 %r6, %r28, %r24;
add.s32 %r29, %r20, 7;
shr.s32 %r30, %r29, 31;
shr.u32 %r31, %r30, 29;
add.s32 %r32, %r29, %r31;
shr.s32 %r33, %r32, 3;
cvt.u64.u32 %rd20, %r82;
mul.lo.s32 %r7, %r6, %r33;
shr.s32 %r34, %r21, 31;
shr.u32 %r35, %r34, 29;
add.s32 %r36, %r21, %r35;
shr.s32 %r37, %r36, 3;
mul.lo.s32 %r8, %r7, %r37;
mul.lo.s32 %r38, %r8, %r22;
cvt.s64.s32 %rd2, %r38;
mul.lo.s64 %rd3, %rd2, %rd20;
cvt.u64.u32 %rd4, %r26;
and.b64 %rd21, %rd3, -4294967296;
setp.ne.s64 %p3, %rd21, 0;
@%p3 bra $L__BB3_2;
cvt.u32.u64 %r39, %rd4;
cvt.u32.u64 %r40, %rd3;
div.u32 %r41, %r40, %r39;
cvt.u64.u32 %rd36, %r41;
bra.uni $L__BB3_3;
$L__BB3_2:
div.s64 %rd36, %rd3, %rd4;
$L__BB3_3:
cvt.u32.u64 %r83, %rd36;
add.s32 %r42, %r82, 1;
cvt.u64.u32 %rd22, %r42;
mul.lo.s64 %rd8, %rd2, %rd22;
and.b64 %rd23, %rd8, -4294967296;
setp.ne.s64 %p4, %rd23, 0;
@%p4 bra $L__BB3_5;
cvt.u32.u64 %r43, %rd4;
cvt.u32.u64 %r44, %rd8;
div.u32 %r45, %r44, %r43;
cvt.u64.u32 %rd37, %r45;
bra.uni $L__BB3_6;
$L__BB3_5:
div.s64 %rd37, %rd8, %rd4;
$L__BB3_6:
cvt.u32.u64 %r10, %rd37;
div.s32 %r11, %r83, %r6;
div.s32 %r46, %r10, %r6;
setp.ne.s32 %p6, %r11, %r46;
mov.pred %p18, 0;
@%p6 bra $L__BB3_8;
rem.s32 %r47, %r10, %r6;
setp.ne.s32 %p18, %r47, 0;
$L__BB3_8:
rem.s32 %r48, %r83, %r6;
setp.eq.s32 %p7, %r48, 0;
setp.eq.s32 %p8, %r83, %r10;
or.pred %p9, %p8, %p7;
or.pred %p10, %p9, %p18;
@%p10 bra $L__BB3_22;
div.s32 %r12, %r83, %r8;
neg.s32 %r53, %r37;
mul.lo.s32 %r54, %r7, %r53;
mad.lo.s32 %r55, %r54, %r12, %r83;
div.s32 %r13, %r55, %r7;
mul.lo.s32 %r56, %r13, %r7;
sub.s32 %r57, %r55, %r56;
div.s32 %r14, %r57, %r6;
shl.b32 %r58, %r14, 3;
add.s32 %r59, %r58, %r2;
setp.ge.s32 %p11, %r59, %r20;
@%p11 bra $L__BB3_22;
mov.u32 %r60, %tid.x;
mad.lo.s32 %r61, %r14, %r21, %r13;
shl.b32 %r62, %r61, 9;
mad.lo.s32 %r63, %r12, %r20, %r2;
mad.lo.s32 %r64, %r63, %r21, %r3;
shl.b32 %r65, %r64, 6;
or.b32 %r66, %r62, %r60;
add.s32 %r67, %r66, %r65;
cvta.to.global.u64 %rd24, %rd18;
mul.wide.s32 %rd25, %r67, 4;
add.s64 %rd12, %rd24, %rd25;
ld.global.f32 %f26, [%rd12];
shl.b32 %r68, %r82, 6;
add.s32 %r69, %r68, %r4;
mul.wide.u32 %rd26, %r69, 8;
add.s64 %rd27, %rd1, %rd26;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd27];
shl.b32 %r70, %r4, 6;
or.b32 %r15, %r70, %r60;
cvt.u64.u32 %rd13, %r5;
$L__BB3_11:
add.s32 %r82, %r82, -1;
cvt.s64.s32 %rd28, %r82;
mul.lo.s64 %rd14, %rd28, %rd2;
and.b64 %rd29, %rd14, -4294967296;
setp.ne.s64 %p12, %rd29, 0;
@%p12 bra $L__BB3_13;
cvt.u32.u64 %r71, %rd4;
cvt.u32.u64 %r72, %rd14;
div.u32 %r73, %r72, %r71;
cvt.u64.u32 %rd38, %r73;
bra.uni $L__BB3_14;
$L__BB3_13:
div.s64 %rd38, %rd14, %rd4;
$L__BB3_14:
cvt.u32.u64 %r19, %rd38;
setp.eq.s32 %p13, %r83, %r19;
mov.u32 %r83, %r19;
@%p13 bra $L__BB3_11;
cvt.u32.u64 %r74, %rd4;
shl.b32 %r75, %r82, 12;
add.s32 %r76, %r15, %r75;
cvt.s64.s32 %rd30, %r76;
add.s64 %rd31, %rd30, %rd13;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f7, [%rd33];
add.s32 %r77, %r82, %r74;
shl.b32 %r78, %r77, 6;
add.s32 %r79, %r78, %r4;
mul.wide.u32 %rd34, %r79, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f19, %f8}, [%rd35];
max.ftz.f32 %f9, %f27, %f19;
sub.ftz.f32 %f10, %f27, %f9;
sub.ftz.f32 %f11, %f19, %f9;
setp.ltu.ftz.f32 %p14, %f10, 0fC1A00000;
mov.f32 %f29, 0f00000000;
@%p14 bra $L__BB3_17;
mul.ftz.f32 %f20, %f10, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f29, %f20;
$L__BB3_17:
setp.ltu.ftz.f32 %p15, %f11, 0fC1A00000;
mov.f32 %f30, 0f00000000;
@%p15 bra $L__BB3_19;
mul.ftz.f32 %f22, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f30, %f22;
$L__BB3_19:
mul.ftz.f32 %f23, %f7, %f30;
fma.rn.ftz.f32 %f26, %f26, %f29, %f23;
mul.ftz.f32 %f24, %f8, %f30;
fma.rn.ftz.f32 %f28, %f28, %f29, %f24;
rem.s32 %r80, %r19, %r6;
setp.eq.s32 %p16, %r80, 0;
@%p16 bra $L__BB3_21;
div.s32 %r81, %r19, %r6;
setp.ge.s32 %p17, %r81, %r11;
mov.u32 %r83, %r19;
mov.f32 %f27, %f9;
@%p17 bra $L__BB3_11;
$L__BB3_21:
div.approx.ftz.f32 %f25, %f26, %f28;
st.global.f32 [%rd12], %f25;
$L__BB3_22:
ret;
}
)PTX"
