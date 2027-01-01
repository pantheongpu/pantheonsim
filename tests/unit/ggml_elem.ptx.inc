R"PTX(.version 9.0
.target sm_86
.address_size 64

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_(
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_1,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5,
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10[12],
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20
)
{
.reg .pred %p<13>;
.reg .f32 %f<7>;
.reg .b32 %r<82>;
.reg .b64 %rd<23>;


ld.param.u64 %rd6, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20];
ld.param.u32 %r27, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10+8];
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10+4];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9+8];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9+4];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8+8];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8+4];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7+8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7+4];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+8];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+4];
ld.param.u32 %r41, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6];
mov.u32 %r42, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r43, %tid.x;
mad.lo.s32 %r81, %r1, %r42, %r43;
mov.u32 %r44, %ctaid.y;
mov.u32 %r45, %ntid.y;
mov.u32 %r46, %tid.y;
mad.lo.s32 %r3, %r45, %r44, %r46;
mov.u32 %r47, %ctaid.z;
mov.u32 %r48, %ntid.z;
mov.u32 %r49, %tid.z;
mad.lo.s32 %r50, %r48, %r47, %r49;
mul.hi.u32 %r51, %r50, %r41;
add.s32 %r52, %r51, %r50;
shr.u32 %r4, %r52, %r40;
mul.lo.s32 %r53, %r4, %r39;
sub.s32 %r5, %r50, %r53;
setp.ge.u32 %p2, %r81, %r15;
setp.ge.u32 %p3, %r3, %r37;
or.pred %p4, %p2, %p3;
setp.ge.u32 %p5, %r4, %r38;
or.pred %p6, %p4, %p5;
setp.ge.u32 %p7, %r5, %r39;
or.pred %p8, %p6, %p7;
@%p8 bra $L__BB25_7;

mul.hi.u32 %r54, %r3, %r19;
add.s32 %r55, %r54, %r3;
shr.u32 %r56, %r55, %r20;
mul.lo.s32 %r57, %r56, %r21;
sub.s32 %r58, %r3, %r57;
mul.hi.u32 %r59, %r4, %r22;
add.s32 %r60, %r59, %r4;
shr.u32 %r61, %r60, %r23;
mul.lo.s32 %r62, %r61, %r24;
sub.s32 %r63, %r4, %r62;
mul.hi.u32 %r64, %r5, %r25;
add.s32 %r65, %r64, %r5;
shr.u32 %r66, %r65, %r26;
mul.lo.s32 %r67, %r66, %r27;
sub.s32 %r68, %r5, %r67;
mul.lo.s32 %r69, %r3, %r31;
mad.lo.s32 %r70, %r4, %r32, %r69;
mad.lo.s32 %r6, %r5, %r33, %r70;
mul.lo.s32 %r71, %r58, %r34;
mad.lo.s32 %r72, %r63, %r35, %r71;
mad.lo.s32 %r7, %r68, %r36, %r72;
mul.lo.s32 %r73, %r3, %r28;
mad.lo.s32 %r74, %r4, %r29, %r73;
mad.lo.s32 %r8, %r5, %r30, %r74;
setp.ge.s32 %p9, %r81, %r15;
@%p9 bra $L__BB25_7;

setp.eq.s64 %p10, %rd6, 0;
mul.wide.u32 %rd9, %r6, 4;
add.s64 %rd10, %rd6, %rd9;
setp.eq.s64 %p11, %rd10, 0;
or.pred %p1, %p10, %p11;
mov.u32 %r75, %nctaid.x;
mul.lo.s32 %r12, %r1, %r75;
cvta.to.global.u64 %rd1, %rd7;
cvta.to.global.u64 %rd2, %rd8;
cvta.to.global.u64 %rd11, %rd6;
add.s64 %rd12, %rd11, %rd9;
selp.b64 %rd3, 0, %rd12, %p10;
cvt.u64.u32 %rd4, %r8;
cvt.u64.u32 %rd5, %r7;

$L__BB25_3:
@%p1 bra $L__BB25_5;
bra.uni $L__BB25_4;

$L__BB25_5:
mov.f32 %f6, 0f00000000;
bra.uni $L__BB25_6;

$L__BB25_4:
mul.wide.s32 %rd13, %r81, 4;
add.s64 %rd14, %rd3, %rd13;
ld.global.f32 %f6, [%rd14];

$L__BB25_6:
mul.hi.u32 %r76, %r81, %r16;
add.s32 %r77, %r76, %r81;
shr.u32 %r78, %r77, %r17;
mul.lo.s32 %r79, %r78, %r18;
sub.s32 %r80, %r81, %r79;
cvt.u64.u32 %rd15, %r80;
add.s64 %rd16, %rd15, %rd5;
shl.b64 %rd17, %rd16, 2;
add.s64 %rd18, %rd2, %rd17;
ld.global.f32 %f4, [%rd18];
mul.ftz.f32 %f5, %f6, %f4;
cvt.s64.s32 %rd19, %r81;
add.s64 %rd20, %rd19, %rd4;
shl.b64 %rd21, %rd20, 2;
add.s64 %rd22, %rd1, %rd21;
st.global.f32 [%rd22], %f5;
add.s32 %r81, %r81, %r12;
setp.lt.s32 %p12, %r81, %r15;
@%p12 bra $L__BB25_3;

$L__BB25_7:
ret;

}

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_(
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_1,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5,
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10[12],
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20
)
{
.reg .pred %p<13>;
.reg .f32 %f<7>;
.reg .b32 %r<82>;
.reg .b64 %rd<23>;


ld.param.u64 %rd6, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20];
ld.param.u32 %r27, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10+8];
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10+4];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_10];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9+8];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9+4];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_9];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8+8];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8+4];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_8];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7+8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7+4];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_7];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+8];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+4];
ld.param.u32 %r41, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6];
mov.u32 %r42, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r43, %tid.x;
mad.lo.s32 %r81, %r1, %r42, %r43;
mov.u32 %r44, %ctaid.y;
mov.u32 %r45, %ntid.y;
mov.u32 %r46, %tid.y;
mad.lo.s32 %r3, %r45, %r44, %r46;
mov.u32 %r47, %ctaid.z;
mov.u32 %r48, %ntid.z;
mov.u32 %r49, %tid.z;
mad.lo.s32 %r50, %r48, %r47, %r49;
mul.hi.u32 %r51, %r50, %r41;
add.s32 %r52, %r51, %r50;
shr.u32 %r4, %r52, %r40;
mul.lo.s32 %r53, %r4, %r39;
sub.s32 %r5, %r50, %r53;
setp.ge.u32 %p2, %r81, %r15;
setp.ge.u32 %p3, %r3, %r37;
or.pred %p4, %p2, %p3;
setp.ge.u32 %p5, %r4, %r38;
or.pred %p6, %p4, %p5;
setp.ge.u32 %p7, %r5, %r39;
or.pred %p8, %p6, %p7;
@%p8 bra $L__BB9_7;

mul.hi.u32 %r54, %r3, %r19;
add.s32 %r55, %r54, %r3;
shr.u32 %r56, %r55, %r20;
mul.lo.s32 %r57, %r56, %r21;
sub.s32 %r58, %r3, %r57;
mul.hi.u32 %r59, %r4, %r22;
add.s32 %r60, %r59, %r4;
shr.u32 %r61, %r60, %r23;
mul.lo.s32 %r62, %r61, %r24;
sub.s32 %r63, %r4, %r62;
mul.hi.u32 %r64, %r5, %r25;
add.s32 %r65, %r64, %r5;
shr.u32 %r66, %r65, %r26;
mul.lo.s32 %r67, %r66, %r27;
sub.s32 %r68, %r5, %r67;
mul.lo.s32 %r69, %r3, %r31;
mad.lo.s32 %r70, %r4, %r32, %r69;
mad.lo.s32 %r6, %r5, %r33, %r70;
mul.lo.s32 %r71, %r58, %r34;
mad.lo.s32 %r72, %r63, %r35, %r71;
mad.lo.s32 %r7, %r68, %r36, %r72;
mul.lo.s32 %r73, %r3, %r28;
mad.lo.s32 %r74, %r4, %r29, %r73;
mad.lo.s32 %r8, %r5, %r30, %r74;
setp.ge.s32 %p9, %r81, %r15;
@%p9 bra $L__BB9_7;

setp.eq.s64 %p10, %rd6, 0;
mul.wide.u32 %rd9, %r6, 4;
add.s64 %rd10, %rd6, %rd9;
setp.eq.s64 %p11, %rd10, 0;
or.pred %p1, %p10, %p11;
mov.u32 %r75, %nctaid.x;
mul.lo.s32 %r12, %r1, %r75;
cvta.to.global.u64 %rd1, %rd7;
cvta.to.global.u64 %rd2, %rd8;
cvta.to.global.u64 %rd11, %rd6;
add.s64 %rd12, %rd11, %rd9;
selp.b64 %rd3, 0, %rd12, %p10;
cvt.u64.u32 %rd4, %r8;
cvt.u64.u32 %rd5, %r7;

$L__BB9_3:
@%p1 bra $L__BB9_5;
bra.uni $L__BB9_4;

$L__BB9_5:
mov.f32 %f6, 0f00000000;
bra.uni $L__BB9_6;

$L__BB9_4:
mul.wide.s32 %rd13, %r81, 4;
add.s64 %rd14, %rd3, %rd13;
ld.global.f32 %f6, [%rd14];

$L__BB9_6:
mul.hi.u32 %r76, %r81, %r16;
add.s32 %r77, %r76, %r81;
shr.u32 %r78, %r77, %r17;
mul.lo.s32 %r79, %r78, %r18;
sub.s32 %r80, %r81, %r79;
cvt.u64.u32 %rd15, %r80;
add.s64 %rd16, %rd15, %rd5;
shl.b64 %rd17, %rd16, 2;
add.s64 %rd18, %rd2, %rd17;
ld.global.f32 %f4, [%rd18];
add.ftz.f32 %f5, %f6, %f4;
cvt.s64.s32 %rd19, %r81;
add.s64 %rd20, %rd19, %rd4;
shl.b64 %rd21, %rd20, 2;
add.s64 %rd22, %rd1, %rd21;
st.global.f32 [%rd22], %f5;
add.s32 %r81, %r81, %r12;
setp.lt.s32 %p12, %r81, %r15;
@%p12 bra $L__BB9_3;

$L__BB9_7:
ret;

}

.entry _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_(
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1,
.param .u32 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5,
.param .f32 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10,
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14[12],
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_15,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_16,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_17,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_18,
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_19[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_20[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_22[12]
)
{
.reg .pred %p<22>;
.reg .f32 %f<72>;
.reg .b32 %r<163>;
.reg .b64 %rd<105>;

.shared .align 4 .b8 _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum[128];

ld.param.u64 %rd35, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0];
ld.param.u64 %rd36, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1];
ld.param.u32 %r29, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2];
ld.param.u64 %rd29, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3];
ld.param.u64 %rd30, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4];
ld.param.u64 %rd31, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5];
ld.param.u64 %rd37, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7];
ld.param.u64 %rd32, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8];
ld.param.u64 %rd33, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9];
ld.param.u64 %rd34, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10];
ld.param.u32 %r41, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+8];
ld.param.u32 %r32, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+8];
ld.param.u32 %r31, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+4];
ld.param.u32 %r30, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11];
cvta.to.global.u64 %rd1, %rd36;
cvta.to.global.u64 %rd2, %rd37;
cvta.to.global.u64 %rd3, %rd35;
mov.u32 %r1, %ctaid.z;
cvt.s64.s32 %rd4, %r1;
mov.u32 %r2, %ctaid.y;
cvt.s64.s32 %rd5, %r2;
mov.u32 %r3, %ctaid.x;
cvt.s64.s32 %rd6, %r3;
mov.u32 %r42, %nctaid.y;
mad.lo.s32 %r43, %r1, %r42, %r2;
mov.u32 %r44, %nctaid.x;
mad.lo.s32 %r45, %r43, %r44, %r3;
mul.lo.s32 %r46, %r45, %r29;
cvt.s64.s32 %rd7, %r46;
mov.u32 %r161, %tid.x;
setp.ge.s32 %p1, %r161, %r29;
mov.f32 %f71, 0f00000000;
@%p1 bra $L__BB7_7;

not.b32 %r47, %r161;
add.s32 %r5, %r47, %r29;
shr.u32 %r48, %r5, 10;
add.s32 %r49, %r48, 1;
and.b32 %r156, %r49, 3;
setp.eq.s32 %p2, %r156, 0;
mov.f32 %f71, 0f00000000;
mov.u32 %r157, %r161;
@%p2 bra $L__BB7_4;

mul.lo.s64 %rd38, %rd31, %rd4;
mul.lo.s64 %rd39, %rd30, %rd5;
add.s64 %rd40, %rd38, %rd39;
mul.lo.s64 %rd41, %rd29, %rd6;
add.s64 %rd42, %rd40, %rd41;
cvt.s64.s32 %rd43, %r161;
add.s64 %rd44, %rd42, %rd43;
shl.b64 %rd45, %rd44, 2;
add.s64 %rd99, %rd3, %rd45;
mov.f32 %f71, 0f00000000;
mov.u32 %r157, %r161;

$L__BB7_3:
.pragma "nounroll";
ld.global.f32 %f15, [%rd99];
fma.rn.ftz.f32 %f71, %f15, %f15, %f71;
add.s32 %r157, %r157, 1024;
add.s64 %rd99, %rd99, 4096;
add.s32 %r156, %r156, -1;
setp.ne.s32 %p3, %r156, 0;
@%p3 bra $L__BB7_3;

$L__BB7_4:
setp.lt.u32 %p4, %r5, 3072;
@%p4 bra $L__BB7_7;

mul.lo.s64 %rd46, %rd31, %rd4;
mul.lo.s64 %rd47, %rd30, %rd5;
add.s64 %rd48, %rd46, %rd47;
mul.lo.s64 %rd49, %rd29, %rd6;
add.s64 %rd50, %rd48, %rd49;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd100, %rd3, %rd51;
mul.wide.s32 %rd12, %r157, 4;

$L__BB7_6:
add.s64 %rd52, %rd100, %rd12;
ld.global.f32 %f16, [%rd52];
fma.rn.ftz.f32 %f17, %f16, %f16, %f71;
ld.global.f32 %f18, [%rd52+4096];
fma.rn.ftz.f32 %f19, %f18, %f18, %f17;
ld.global.f32 %f20, [%rd52+8192];
fma.rn.ftz.f32 %f21, %f20, %f20, %f19;
ld.global.f32 %f22, [%rd52+12288];
fma.rn.ftz.f32 %f71, %f22, %f22, %f21;
add.s64 %rd100, %rd100, 16384;
add.s32 %r157, %r157, 4096;
setp.lt.s32 %p5, %r157, %r29;
@%p5 bra $L__BB7_6;

$L__BB7_7:
mov.b32 %r50, %f71;
mov.u32 %r51, 31;
mov.u32 %r52, 16;
mov.u32 %r53, -1;
shfl.sync.bfly.b32 %r54|%p6, %r50, %r52, %r51, %r53;
mov.b32 %f23, %r54;
add.ftz.f32 %f24, %f71, %f23;
mov.b32 %r55, %f24;
mov.u32 %r56, 8;
shfl.sync.bfly.b32 %r57|%p7, %r55, %r56, %r51, %r53;
mov.b32 %f25, %r57;
add.ftz.f32 %f26, %f24, %f25;
mov.b32 %r58, %f26;
mov.u32 %r59, 4;
shfl.sync.bfly.b32 %r60|%p8, %r58, %r59, %r51, %r53;
mov.b32 %f27, %r60;
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r61, %f28;
mov.u32 %r62, 2;
shfl.sync.bfly.b32 %r63|%p9, %r61, %r62, %r51, %r53;
mov.b32 %f29, %r63;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r64, %f30;
mov.u32 %r65, 1;
shfl.sync.bfly.b32 %r66|%p10, %r64, %r65, %r51, %r53;
mov.b32 %f31, %r66;
add.ftz.f32 %f8, %f30, %f31;
shr.s32 %r67, %r161, 31;
shr.u32 %r68, %r67, 27;
add.s32 %r69, %r161, %r68;
and.b32 %r70, %r69, -32;
sub.s32 %r14, %r161, %r70;
setp.ne.s32 %p11, %r14, 0;
@%p11 bra $L__BB7_9;

shr.s32 %r74, %r69, 5;
shl.b32 %r75, %r74, 2;
mov.u32 %r76, _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r77, %r76, %r75;
st.shared.f32 [%r77], %f8;

$L__BB7_9:
ld.param.f32 %f66, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6];
bar.sync 0;
shl.b32 %r78, %r14, 2;
mov.u32 %r79, _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r80, %r79, %r78;
ld.shared.f32 %f32, [%r80];
mov.b32 %r82, %f32;
shfl.sync.bfly.b32 %r86|%p13, %r82, %r52, %r51, %r53;
mov.b32 %f33, %r86;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r87, %f34;
shfl.sync.bfly.b32 %r89|%p14, %r87, %r56, %r51, %r53;
mov.b32 %f35, %r89;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r90, %f36;
shfl.sync.bfly.b32 %r92|%p15, %r90, %r59, %r51, %r53;
mov.b32 %f37, %r92;
add.ftz.f32 %f38, %f36, %f37;
mov.b32 %r93, %f38;
shfl.sync.bfly.b32 %r94|%p16, %r93, %r62, %r51, %r53;
mov.b32 %f39, %r94;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r95, %f40;
shfl.sync.bfly.b32 %r97|%p17, %r95, %r65, %r51, %r53;
mov.b32 %f41, %r97;
add.ftz.f32 %f42, %f40, %f41;
cvt.rn.f32.s32 %f43, %r29;
div.approx.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f44, %f66;
rsqrt.approx.ftz.f32 %f9, %f45;
@%p1 bra $L__BB7_16;

ld.param.u32 %r154, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+4];
ld.param.u32 %r153, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14];
mov.u32 %r152, %ctaid.z;
ld.param.u32 %r151, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+8];
ld.param.u32 %r150, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+4];
ld.param.u32 %r149, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13];
mov.u32 %r148, %ctaid.y;
ld.param.u32 %r147, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+8];
ld.param.u32 %r146, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+4];
ld.param.u32 %r145, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12];
mov.u32 %r144, %ctaid.x;
mul.hi.u32 %r98, %r144, %r145;
add.s32 %r99, %r98, %r144;
shr.u32 %r100, %r99, %r146;
mul.lo.s32 %r101, %r100, %r147;
sub.s32 %r102, %r144, %r101;
cvt.u64.u32 %rd53, %r102;
mul.lo.s64 %rd54, %rd53, %rd32;
mul.hi.u32 %r103, %r148, %r149;
add.s32 %r104, %r103, %r148;
shr.u32 %r105, %r104, %r150;
mul.lo.s32 %r106, %r105, %r151;
sub.s32 %r107, %r148, %r106;
cvt.u64.u32 %rd55, %r107;
mul.lo.s64 %rd56, %rd55, %rd33;
add.s64 %rd57, %rd56, %rd54;
mul.hi.u32 %r108, %r152, %r153;
add.s32 %r109, %r108, %r152;
shr.u32 %r110, %r109, %r154;
mul.lo.s32 %r111, %r110, %r41;
sub.s32 %r112, %r152, %r111;
cvt.u64.u32 %rd58, %r112;
mul.lo.s64 %rd59, %rd58, %rd34;
add.s64 %rd15, %rd57, %rd59;
not.b32 %r113, %r161;
add.s32 %r18, %r113, %r29;
shr.u32 %r114, %r18, 10;
add.s32 %r115, %r114, 1;
and.b32 %r160, %r115, 3;
setp.eq.s32 %p18, %r160, 0;
@%p18 bra $L__BB7_13;

cvt.s64.s32 %rd60, %r161;
add.s64 %rd61, %rd60, %rd7;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd102, %rd1, %rd62;
mul.lo.s64 %rd63, %rd30, %rd5;
mul.lo.s64 %rd64, %rd31, %rd4;
add.s64 %rd65, %rd64, %rd63;
mul.lo.s64 %rd66, %rd29, %rd6;
add.s64 %rd67, %rd65, %rd66;
add.s64 %rd68, %rd67, %rd60;
shl.b64 %rd69, %rd68, 2;
add.s64 %rd101, %rd3, %rd69;
neg.s32 %r20, %r32;

$L__BB7_12:
.pragma "nounroll";
mul.hi.u32 %r116, %r161, %r30;
add.s32 %r117, %r116, %r161;
shr.u32 %r118, %r117, %r31;
mad.lo.s32 %r119, %r20, %r118, %r161;
ld.global.f32 %f46, [%rd101];
mul.ftz.f32 %f47, %f9, %f46;
cvt.s64.s32 %rd70, %r119;
add.s64 %rd71, %rd15, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd2, %rd72;
ld.global.f32 %f48, [%rd73];
mul.ftz.f32 %f49, %f47, %f48;
st.global.f32 [%rd102], %f49;
add.s32 %r161, %r161, 1024;
add.s64 %rd102, %rd102, 4096;
add.s64 %rd101, %rd101, 4096;
add.s32 %r160, %r160, -1;
setp.ne.s32 %p19, %r160, 0;
@%p19 bra $L__BB7_12;

$L__BB7_13:
setp.lt.u32 %p20, %r18, 3072;
@%p20 bra $L__BB7_16;

shl.b64 %rd74, %rd7, 2;
add.s64 %rd104, %rd1, %rd74;
mul.lo.s64 %rd75, %rd30, %rd5;
mul.lo.s64 %rd76, %rd31, %rd4;
add.s64 %rd77, %rd76, %rd75;
mul.lo.s64 %rd78, %rd29, %rd6;
add.s64 %rd79, %rd77, %rd78;
shl.b64 %rd80, %rd79, 2;
add.s64 %rd103, %rd3, %rd80;
neg.s32 %r26, %r32;
mul.wide.s32 %rd24, %r161, 4;

$L__BB7_15:
mul.hi.u32 %r120, %r161, %r30;
add.s32 %r121, %r120, %r161;
shr.u32 %r122, %r121, %r31;
mad.lo.s32 %r123, %r26, %r122, %r161;
add.s64 %rd81, %rd103, %rd24;
ld.global.f32 %f50, [%rd81];
mul.ftz.f32 %f51, %f9, %f50;
cvt.s64.s32 %rd82, %r123;
add.s64 %rd83, %rd15, %rd82;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd2, %rd84;
ld.global.f32 %f52, [%rd85];
mul.ftz.f32 %f53, %f51, %f52;
add.s64 %rd86, %rd104, %rd24;
st.global.f32 [%rd86], %f53;
add.s32 %r124, %r161, 1024;
mul.hi.u32 %r125, %r124, %r30;
add.s32 %r126, %r125, %r161;
add.s32 %r127, %r126, 1024;
shr.u32 %r128, %r127, %r31;
mad.lo.s32 %r129, %r26, %r128, %r124;
ld.global.f32 %f54, [%rd81+4096];
mul.ftz.f32 %f55, %f9, %f54;
cvt.s64.s32 %rd87, %r129;
add.s64 %rd88, %rd15, %rd87;
shl.b64 %rd89, %rd88, 2;
add.s64 %rd90, %rd2, %rd89;
ld.global.f32 %f56, [%rd90];
mul.ftz.f32 %f57, %f55, %f56;
st.global.f32 [%rd86+4096], %f57;
add.s32 %r130, %r161, 2048;
mul.hi.u32 %r131, %r130, %r30;
add.s32 %r132, %r131, %r161;
add.s32 %r133, %r132, 2048;
shr.u32 %r134, %r133, %r31;
mad.lo.s32 %r135, %r26, %r134, %r161;
add.s32 %r136, %r135, 2048;
ld.global.f32 %f58, [%rd81+8192];
mul.ftz.f32 %f59, %f9, %f58;
cvt.s64.s32 %rd91, %r136;
add.s64 %rd92, %rd15, %rd91;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd2, %rd93;
ld.global.f32 %f60, [%rd94];
mul.ftz.f32 %f61, %f59, %f60;
st.global.f32 [%rd86+8192], %f61;
add.s32 %r137, %r161, 3072;
mul.hi.u32 %r138, %r137, %r30;
add.s32 %r139, %r138, %r161;
add.s32 %r140, %r139, 3072;
shr.u32 %r141, %r140, %r31;
mad.lo.s32 %r142, %r26, %r141, %r161;
add.s32 %r143, %r142, 3072;
ld.global.f32 %f62, [%rd81+12288];
mul.ftz.f32 %f63, %f9, %f62;
cvt.s64.s32 %rd95, %r143;
add.s64 %rd96, %rd15, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd2, %rd97;
ld.global.f32 %f64, [%rd98];
mul.ftz.f32 %f65, %f63, %f64;
st.global.f32 [%rd86+12288], %f65;
add.s64 %rd104, %rd104, 16384;
add.s64 %rd103, %rd103, 16384;
add.s32 %r161, %r161, 4096;
setp.lt.s32 %p21, %r161, %r29;
@%p21 bra $L__BB7_15;

$L__BB7_16:
ret;

}

.entry _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_(
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1,
.param .u32 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5,
.param .f32 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10,
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14[12],
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_15,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_16,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_17,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_18,
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_19[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_20[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_22[12]
)
{
.reg .pred %p<23>;
.reg .f32 %f<74>;
.reg .b32 %r<152>;
.reg .b64 %rd<105>;

.shared .align 4 .b8 _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum[128];

ld.param.u64 %rd35, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0];
ld.param.u64 %rd36, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1];
ld.param.u32 %r29, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2];
ld.param.u64 %rd29, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3];
ld.param.u64 %rd30, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4];
ld.param.u64 %rd31, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5];
ld.param.f32 %f12, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6];
ld.param.u64 %rd37, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7];
ld.param.u64 %rd32, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8];
ld.param.u64 %rd33, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9];
ld.param.u64 %rd34, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10];
ld.param.u32 %r41, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+8];
ld.param.u32 %r40, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+4];
ld.param.u32 %r39, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14];
ld.param.u32 %r38, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+8];
ld.param.u32 %r37, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+4];
ld.param.u32 %r36, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13];
ld.param.u32 %r35, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+8];
ld.param.u32 %r34, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+4];
ld.param.u32 %r33, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12];
ld.param.u32 %r32, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+8];
ld.param.u32 %r31, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+4];
ld.param.u32 %r30, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11];
cvta.to.global.u64 %rd1, %rd36;
cvta.to.global.u64 %rd2, %rd37;
cvta.to.global.u64 %rd3, %rd35;
mov.u32 %r1, %ctaid.z;
cvt.s64.s32 %rd4, %r1;
mov.u32 %r2, %ctaid.y;
cvt.s64.s32 %rd5, %r2;
mov.u32 %r3, %ctaid.x;
cvt.s64.s32 %rd6, %r3;
mov.u32 %r42, %nctaid.y;
mad.lo.s32 %r43, %r1, %r42, %r2;
mov.u32 %r44, %nctaid.x;
mad.lo.s32 %r45, %r43, %r44, %r3;
mul.lo.s32 %r46, %r45, %r29;
cvt.s64.s32 %rd7, %r46;
mov.u32 %r150, %tid.x;
setp.ge.s32 %p1, %r150, %r29;
mov.f32 %f72, 0f00000000;
@%p1 bra $L__BB6_7;

not.b32 %r47, %r150;
add.s32 %r5, %r47, %r29;
shr.u32 %r48, %r5, 8;
add.s32 %r49, %r48, 1;
and.b32 %r145, %r49, 3;
setp.eq.s32 %p2, %r145, 0;
mov.f32 %f72, 0f00000000;
mov.u32 %r146, %r150;
@%p2 bra $L__BB6_4;

mul.lo.s64 %rd38, %rd31, %rd4;
mul.lo.s64 %rd39, %rd30, %rd5;
add.s64 %rd40, %rd38, %rd39;
mul.lo.s64 %rd41, %rd29, %rd6;
add.s64 %rd42, %rd40, %rd41;
cvt.s64.s32 %rd43, %r150;
add.s64 %rd44, %rd42, %rd43;
shl.b64 %rd45, %rd44, 2;
add.s64 %rd99, %rd3, %rd45;
mov.f32 %f72, 0f00000000;
mov.u32 %r146, %r150;

$L__BB6_3:
.pragma "nounroll";
ld.global.f32 %f17, [%rd99];
fma.rn.ftz.f32 %f72, %f17, %f17, %f72;
add.s32 %r146, %r146, 256;
add.s64 %rd99, %rd99, 1024;
add.s32 %r145, %r145, -1;
setp.ne.s32 %p3, %r145, 0;
@%p3 bra $L__BB6_3;

$L__BB6_4:
setp.lt.u32 %p4, %r5, 768;
@%p4 bra $L__BB6_7;

mul.lo.s64 %rd46, %rd31, %rd4;
mul.lo.s64 %rd47, %rd30, %rd5;
add.s64 %rd48, %rd46, %rd47;
mul.lo.s64 %rd49, %rd29, %rd6;
add.s64 %rd50, %rd48, %rd49;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd100, %rd3, %rd51;
mul.wide.s32 %rd12, %r146, 4;

$L__BB6_6:
add.s64 %rd52, %rd100, %rd12;
ld.global.f32 %f18, [%rd52];
fma.rn.ftz.f32 %f19, %f18, %f18, %f72;
ld.global.f32 %f20, [%rd52+1024];
fma.rn.ftz.f32 %f21, %f20, %f20, %f19;
ld.global.f32 %f22, [%rd52+2048];
fma.rn.ftz.f32 %f23, %f22, %f22, %f21;
ld.global.f32 %f24, [%rd52+3072];
fma.rn.ftz.f32 %f72, %f24, %f24, %f23;
add.s64 %rd100, %rd100, 4096;
add.s32 %r146, %r146, 1024;
setp.lt.s32 %p5, %r146, %r29;
@%p5 bra $L__BB6_6;

$L__BB6_7:
mov.b32 %r50, %f72;
mov.u32 %r51, 31;
mov.u32 %r52, 16;
mov.u32 %r53, -1;
shfl.sync.bfly.b32 %r54|%p6, %r50, %r52, %r51, %r53;
mov.b32 %f25, %r54;
add.ftz.f32 %f26, %f72, %f25;
mov.b32 %r55, %f26;
mov.u32 %r56, 8;
shfl.sync.bfly.b32 %r57|%p7, %r55, %r56, %r51, %r53;
mov.b32 %f27, %r57;
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r58, %f28;
mov.u32 %r59, 4;
shfl.sync.bfly.b32 %r60|%p8, %r58, %r59, %r51, %r53;
mov.b32 %f29, %r60;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r61, %f30;
mov.u32 %r62, 2;
shfl.sync.bfly.b32 %r63|%p9, %r61, %r62, %r51, %r53;
mov.b32 %f31, %r63;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r64, %f32;
mov.u32 %r65, 1;
shfl.sync.bfly.b32 %r66|%p10, %r64, %r65, %r51, %r53;
mov.b32 %f33, %r66;
add.ftz.f32 %f8, %f32, %f33;
shr.s32 %r67, %r150, 31;
shr.u32 %r68, %r67, 27;
add.s32 %r69, %r150, %r68;
and.b32 %r70, %r69, -32;
sub.s32 %r14, %r150, %r70;
setp.ne.s32 %p11, %r14, 0;
@%p11 bra $L__BB6_9;

shr.s32 %r74, %r69, 5;
shl.b32 %r75, %r74, 2;
mov.u32 %r76, _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r77, %r76, %r75;
st.shared.f32 [%r77], %f8;

$L__BB6_9:
bar.sync 0;
setp.gt.s32 %p12, %r14, 7;
mov.f32 %f73, 0f00000000;
@%p12 bra $L__BB6_11;

shl.b32 %r78, %r14, 2;
mov.u32 %r79, _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r80, %r79, %r78;
ld.shared.f32 %f73, [%r80];

$L__BB6_11:
mov.b32 %r81, %f73;
mov.u32 %r82, 31;
mov.u32 %r83, 16;
mov.u32 %r84, -1;
shfl.sync.bfly.b32 %r85|%p13, %r81, %r83, %r82, %r84;
mov.b32 %f35, %r85;
add.ftz.f32 %f36, %f73, %f35;
mov.b32 %r86, %f36;
mov.u32 %r87, 8;
shfl.sync.bfly.b32 %r88|%p14, %r86, %r87, %r82, %r84;
mov.b32 %f37, %r88;
add.ftz.f32 %f38, %f36, %f37;
mov.b32 %r89, %f38;
mov.u32 %r90, 4;
shfl.sync.bfly.b32 %r91|%p15, %r89, %r90, %r82, %r84;
mov.b32 %f39, %r91;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r92, %f40;
mov.u32 %r93, 2;
shfl.sync.bfly.b32 %r94|%p16, %r92, %r93, %r82, %r84;
mov.b32 %f41, %r94;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r95, %f42;
mov.u32 %r96, 1;
shfl.sync.bfly.b32 %r97|%p17, %r95, %r96, %r82, %r84;
mov.b32 %f43, %r97;
add.ftz.f32 %f44, %f42, %f43;
cvt.rn.f32.s32 %f45, %r29;
div.approx.ftz.f32 %f46, %f44, %f45;
add.ftz.f32 %f47, %f46, %f12;
rsqrt.approx.ftz.f32 %f11, %f47;
@%p1 bra $L__BB6_18;

mul.hi.u32 %r98, %r2, %r36;
add.s32 %r99, %r98, %r2;
shr.u32 %r100, %r99, %r37;
mul.lo.s32 %r101, %r100, %r38;
sub.s32 %r102, %r2, %r101;
cvt.u64.u32 %rd53, %r102;
mul.lo.s64 %rd54, %rd53, %rd33;
mul.hi.u32 %r103, %r3, %r33;
add.s32 %r104, %r103, %r3;
shr.u32 %r105, %r104, %r34;
mul.lo.s32 %r106, %r105, %r35;
sub.s32 %r107, %r3, %r106;
cvt.u64.u32 %rd55, %r107;
mul.lo.s64 %rd56, %rd55, %rd32;
add.s64 %rd57, %rd54, %rd56;
mul.hi.u32 %r108, %r1, %r39;
add.s32 %r109, %r108, %r1;
shr.u32 %r110, %r109, %r40;
mul.lo.s32 %r111, %r110, %r41;
sub.s32 %r112, %r1, %r111;
cvt.u64.u32 %rd58, %r112;
mul.lo.s64 %rd59, %rd58, %rd34;
add.s64 %rd15, %rd57, %rd59;
not.b32 %r113, %r150;
add.s32 %r18, %r113, %r29;
shr.u32 %r114, %r18, 8;
add.s32 %r115, %r114, 1;
and.b32 %r149, %r115, 3;
setp.eq.s32 %p19, %r149, 0;
@%p19 bra $L__BB6_15;

cvt.s64.s32 %rd60, %r150;
add.s64 %rd61, %rd60, %rd7;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd102, %rd1, %rd62;
mul.lo.s64 %rd63, %rd30, %rd5;
mul.lo.s64 %rd64, %rd31, %rd4;
add.s64 %rd65, %rd64, %rd63;
mul.lo.s64 %rd66, %rd29, %rd6;
add.s64 %rd67, %rd65, %rd66;
add.s64 %rd68, %rd67, %rd60;
shl.b64 %rd69, %rd68, 2;
add.s64 %rd101, %rd3, %rd69;
neg.s32 %r20, %r32;

$L__BB6_14:
.pragma "nounroll";
mul.hi.u32 %r116, %r150, %r30;
add.s32 %r117, %r116, %r150;
shr.u32 %r118, %r117, %r31;
mad.lo.s32 %r119, %r20, %r118, %r150;
ld.global.f32 %f48, [%rd101];
mul.ftz.f32 %f49, %f11, %f48;
cvt.s64.s32 %rd70, %r119;
add.s64 %rd71, %rd15, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd2, %rd72;
ld.global.f32 %f50, [%rd73];
mul.ftz.f32 %f51, %f49, %f50;
st.global.f32 [%rd102], %f51;
add.s32 %r150, %r150, 256;
add.s64 %rd102, %rd102, 1024;
add.s64 %rd101, %rd101, 1024;
add.s32 %r149, %r149, -1;
setp.ne.s32 %p20, %r149, 0;
@%p20 bra $L__BB6_14;

$L__BB6_15:
setp.lt.u32 %p21, %r18, 768;
@%p21 bra $L__BB6_18;

shl.b64 %rd74, %rd7, 2;
add.s64 %rd104, %rd1, %rd74;
mul.lo.s64 %rd75, %rd30, %rd5;
mul.lo.s64 %rd76, %rd31, %rd4;
add.s64 %rd77, %rd76, %rd75;
mul.lo.s64 %rd78, %rd29, %rd6;
add.s64 %rd79, %rd77, %rd78;
shl.b64 %rd80, %rd79, 2;
add.s64 %rd103, %rd3, %rd80;
neg.s32 %r26, %r32;
mul.wide.s32 %rd24, %r150, 4;

$L__BB6_17:
mul.hi.u32 %r120, %r150, %r30;
add.s32 %r121, %r120, %r150;
shr.u32 %r122, %r121, %r31;
mad.lo.s32 %r123, %r26, %r122, %r150;
add.s64 %rd81, %rd103, %rd24;
ld.global.f32 %f52, [%rd81];
mul.ftz.f32 %f53, %f11, %f52;
cvt.s64.s32 %rd82, %r123;
add.s64 %rd83, %rd15, %rd82;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd2, %rd84;
ld.global.f32 %f54, [%rd85];
mul.ftz.f32 %f55, %f53, %f54;
add.s64 %rd86, %rd104, %rd24;
st.global.f32 [%rd86], %f55;
add.s32 %r124, %r150, 256;
mul.hi.u32 %r125, %r124, %r30;
add.s32 %r126, %r125, %r150;
add.s32 %r127, %r126, 256;
shr.u32 %r128, %r127, %r31;
mad.lo.s32 %r129, %r26, %r128, %r124;
ld.global.f32 %f56, [%rd81+1024];
mul.ftz.f32 %f57, %f11, %f56;
cvt.s64.s32 %rd87, %r129;
add.s64 %rd88, %rd15, %rd87;
shl.b64 %rd89, %rd88, 2;
add.s64 %rd90, %rd2, %rd89;
ld.global.f32 %f58, [%rd90];
mul.ftz.f32 %f59, %f57, %f58;
st.global.f32 [%rd86+1024], %f59;
add.s32 %r130, %r150, 512;
mul.hi.u32 %r131, %r130, %r30;
add.s32 %r132, %r131, %r150;
add.s32 %r133, %r132, 512;
shr.u32 %r134, %r133, %r31;
mad.lo.s32 %r135, %r26, %r134, %r150;
add.s32 %r136, %r135, 512;
ld.global.f32 %f60, [%rd81+2048];
mul.ftz.f32 %f61, %f11, %f60;
cvt.s64.s32 %rd91, %r136;
add.s64 %rd92, %rd15, %rd91;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd2, %rd93;
ld.global.f32 %f62, [%rd94];
mul.ftz.f32 %f63, %f61, %f62;
st.global.f32 [%rd86+2048], %f63;
add.s32 %r137, %r150, 768;
mul.hi.u32 %r138, %r137, %r30;
add.s32 %r139, %r138, %r150;
add.s32 %r140, %r139, 768;
shr.u32 %r141, %r140, %r31;
mad.lo.s32 %r142, %r26, %r141, %r150;
add.s32 %r143, %r142, 768;
ld.global.f32 %f64, [%rd81+3072];
mul.ftz.f32 %f65, %f11, %f64;
cvt.s64.s32 %rd95, %r143;
add.s64 %rd96, %rd15, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd2, %rd97;
ld.global.f32 %f66, [%rd98];
mul.ftz.f32 %f67, %f65, %f66;
st.global.f32 [%rd86+3072], %f67;
add.s64 %rd104, %rd104, 4096;
add.s64 %rd103, %rd103, 4096;
add.s32 %r150, %r150, 1024;
setp.lt.s32 %p22, %r150, %r29;
@%p22 bra $L__BB6_17;

$L__BB6_18:
ret;

}

.entry _Z9scale_f32PKfPfffl(
.param .u64 _Z9scale_f32PKfPfffl_param_0,
.param .u64 _Z9scale_f32PKfPfffl_param_1,
.param .f32 _Z9scale_f32PKfPfffl_param_2,
.param .f32 _Z9scale_f32PKfPfffl_param_3,
.param .u64 _Z9scale_f32PKfPfffl_param_4
)
{
.reg .pred %p<7>;
.reg .f32 %f<13>;
.reg .b32 %r<8>;
.reg .b64 %rd<68>;


ld.param.u64 %rd36, [_Z9scale_f32PKfPfffl_param_0];
ld.param.u64 %rd37, [_Z9scale_f32PKfPfffl_param_1];
ld.param.f32 %f1, [_Z9scale_f32PKfPfffl_param_2];
ld.param.f32 %f2, [_Z9scale_f32PKfPfffl_param_3];
ld.param.u64 %rd35, [_Z9scale_f32PKfPfffl_param_4];
cvta.to.global.u64 %rd1, %rd37;
cvta.to.global.u64 %rd2, %rd36;
mov.u32 %r1, %ctaid.x;
cvt.u64.u32 %rd3, %r1;
mov.u32 %r2, %ntid.x;
cvt.u64.u32 %rd4, %r2;
mul.wide.u32 %rd38, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd5, %r3;
add.s64 %rd64, %rd38, %rd5;
mov.u32 %r4, %nctaid.x;
cvt.u64.u32 %rd7, %r4;
mul.wide.u32 %rd8, %r2, %r4;
setp.ge.s64 %p1, %rd64, %rd35;
@%p1 bra $L__BB0_10;

add.s64 %rd39, %rd8, %rd35;
add.s64 %rd40, %rd7, %rd3;
mul.lo.s64 %rd41, %rd40, %rd4;
add.s64 %rd42, %rd41, %rd5;
not.b64 %rd43, %rd42;
add.s64 %rd9, %rd39, %rd43;
or.b64 %rd44, %rd9, %rd8;
and.b64 %rd45, %rd44, -4294967296;
setp.eq.s64 %p2, %rd45, 0;
@%p2 bra $L__BB0_3;

div.u64 %rd59, %rd9, %rd8;
bra.uni $L__BB0_4;

$L__BB0_3:
cvt.u32.u64 %r5, %rd8;
cvt.u32.u64 %r6, %rd9;
div.u32 %r7, %r6, %r5;
cvt.u64.u32 %rd59, %r7;

$L__BB0_4:
add.s64 %rd46, %rd59, 1;
and.b64 %rd63, %rd46, 3;
setp.eq.s64 %p3, %rd63, 0;
@%p3 bra $L__BB0_7;

shl.b64 %rd47, %rd64, 2;
add.s64 %rd61, %rd1, %rd47;
shl.b64 %rd15, %rd8, 2;
add.s64 %rd60, %rd2, %rd47;

$L__BB0_6:
.pragma "nounroll";
ld.global.f32 %f3, [%rd60];
fma.rn.ftz.f32 %f4, %f3, %f1, %f2;
st.global.f32 [%rd61], %f4;
add.s64 %rd64, %rd64, %rd8;
add.s64 %rd61, %rd61, %rd15;
add.s64 %rd60, %rd60, %rd15;
add.s64 %rd63, %rd63, -1;
setp.ne.s64 %p4, %rd63, 0;
@%p4 bra $L__BB0_6;

$L__BB0_7:
setp.lt.u64 %p5, %rd59, 3;
@%p5 bra $L__BB0_10;

shl.b64 %rd48, %rd64, 2;
add.s64 %rd66, %rd2, %rd48;
mul.lo.s64 %rd49, %rd4, %rd7;
shl.b64 %rd27, %rd49, 2;
add.s64 %rd67, %rd1, %rd48;

$L__BB0_9:
ld.global.f32 %f5, [%rd66];
fma.rn.ftz.f32 %f6, %f5, %f1, %f2;
st.global.f32 [%rd67], %f6;
add.s64 %rd50, %rd66, %rd27;
ld.global.f32 %f7, [%rd50];
fma.rn.ftz.f32 %f8, %f7, %f1, %f2;
add.s64 %rd51, %rd67, %rd27;
st.global.f32 [%rd51], %f8;
add.s64 %rd52, %rd64, %rd8;
add.s64 %rd53, %rd52, %rd8;
add.s64 %rd54, %rd50, %rd27;
ld.global.f32 %f9, [%rd54];
fma.rn.ftz.f32 %f10, %f9, %f1, %f2;
add.s64 %rd55, %rd51, %rd27;
st.global.f32 [%rd55], %f10;
add.s64 %rd56, %rd53, %rd8;
add.s64 %rd57, %rd54, %rd27;
add.s64 %rd66, %rd57, %rd27;
ld.global.f32 %f11, [%rd57];
fma.rn.ftz.f32 %f12, %f11, %f1, %f2;
add.s64 %rd58, %rd55, %rd27;
add.s64 %rd67, %rd58, %rd27;
st.global.f32 [%rd58], %f12;
add.s64 %rd64, %rd56, %rd8;
setp.lt.s64 %p6, %rd64, %rd35;
@%p6 bra $L__BB0_9;

$L__BB0_10:
ret;

}

.entry _Z13convert_unaryI6__halffEvPKvPT0_llllll(
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_0,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_1,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_2,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_3,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_4,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_5,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_6,
.param .u64 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_7
)
{
.reg .pred %p<3>;
.reg .b16 %rs<2>;
.reg .f32 %f<2>;
.reg .b32 %r<11>;
.reg .b64 %rd<42>;


ld.param.u64 %rd9, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_0];
ld.param.u64 %rd10, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_1];
ld.param.u64 %rd11, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_2];
ld.param.u64 %rd12, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_3];
ld.param.u64 %rd13, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_4];
ld.param.u64 %rd14, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_5];
ld.param.u64 %rd15, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_6];
ld.param.u64 %rd16, [_Z13convert_unaryI6__halffEvPKvPT0_llllll_param_7];
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd17, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd18, %r3;
add.s64 %rd1, %rd17, %rd18;
setp.ge.s64 %p1, %rd1, %rd11;
@%p1 bra $L__BB50_5;

mov.u32 %r4, %ctaid.z;
cvt.u64.u32 %rd2, %r4;
and.b64 %rd19, %rd13, -4294967296;
setp.eq.s64 %p2, %rd19, 0;
@%p2 bra $L__BB50_3;

div.s64 %rd40, %rd2, %rd13;
mul.lo.s64 %rd20, %rd40, %rd13;
sub.s64 %rd41, %rd2, %rd20;
bra.uni $L__BB50_4;

$L__BB50_3:
cvt.u32.u64 %r5, %rd13;
cvt.u32.u64 %r6, %rd2;
div.u32 %r7, %r6, %r5;
mul.lo.s32 %r8, %r7, %r5;
sub.s32 %r9, %r6, %r8;
cvt.u64.u32 %rd40, %r7;
cvt.u64.u32 %rd41, %r9;

$L__BB50_4:
mov.u32 %r10, %ctaid.y;
cvt.u64.u32 %rd21, %r10;
mul.lo.s64 %rd22, %rd21, %rd14;
add.s64 %rd23, %rd22, %rd1;
mul.lo.s64 %rd24, %rd41, %rd15;
add.s64 %rd25, %rd23, %rd24;
mul.lo.s64 %rd26, %rd40, %rd16;
add.s64 %rd27, %rd25, %rd26;
mul.lo.s64 %rd28, %rd40, %rd13;
add.s64 %rd29, %rd28, %rd41;
mul.lo.s64 %rd30, %rd29, %rd12;
add.s64 %rd31, %rd30, %rd21;
mul.lo.s64 %rd32, %rd31, %rd11;
add.s64 %rd33, %rd32, %rd1;
cvta.to.global.u64 %rd34, %rd9;
shl.b64 %rd35, %rd27, 1;
add.s64 %rd36, %rd34, %rd35;
ld.global.nc.u16 %rs1, [%rd36];

{ cvt.f32.f16 %f1, %rs1;}


cvta.to.global.u64 %rd37, %rd10;
shl.b64 %rd38, %rd33, 2;
add.s64 %rd39, %rd37, %rd38;
st.global.f32 [%rd39], %f1;

$L__BB50_5:
ret;

}

.entry _Z13convert_unaryIf6__halfEvPKvPT0_llllll(
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_0,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_1,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_2,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_3,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_4,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_5,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_6,
.param .u64 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_7
)
{
.reg .pred %p<3>;
.reg .b16 %rs<2>;
.reg .f32 %f<2>;
.reg .b32 %r<11>;
.reg .b64 %rd<42>;


ld.param.u64 %rd9, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_0];
ld.param.u64 %rd10, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_1];
ld.param.u64 %rd11, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_2];
ld.param.u64 %rd12, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_3];
ld.param.u64 %rd13, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_4];
ld.param.u64 %rd14, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_5];
ld.param.u64 %rd15, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_6];
ld.param.u64 %rd16, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_7];
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd17, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd18, %r3;
add.s64 %rd1, %rd17, %rd18;
setp.ge.s64 %p1, %rd1, %rd11;
@%p1 bra $L__BB36_5;

mov.u32 %r4, %ctaid.z;
cvt.u64.u32 %rd2, %r4;
and.b64 %rd19, %rd13, -4294967296;
setp.eq.s64 %p2, %rd19, 0;
@%p2 bra $L__BB36_3;

div.s64 %rd40, %rd2, %rd13;
mul.lo.s64 %rd20, %rd40, %rd13;
sub.s64 %rd41, %rd2, %rd20;
bra.uni $L__BB36_4;

$L__BB36_3:
cvt.u32.u64 %r5, %rd13;
cvt.u32.u64 %r6, %rd2;
div.u32 %r7, %r6, %r5;
mul.lo.s32 %r8, %r7, %r5;
sub.s32 %r9, %r6, %r8;
cvt.u64.u32 %rd40, %r7;
cvt.u64.u32 %rd41, %r9;

$L__BB36_4:
mov.u32 %r10, %ctaid.y;
cvt.u64.u32 %rd21, %r10;
mul.lo.s64 %rd22, %rd21, %rd14;
add.s64 %rd23, %rd22, %rd1;
mul.lo.s64 %rd24, %rd41, %rd15;
add.s64 %rd25, %rd23, %rd24;
mul.lo.s64 %rd26, %rd40, %rd16;
add.s64 %rd27, %rd25, %rd26;
mul.lo.s64 %rd28, %rd40, %rd13;
add.s64 %rd29, %rd28, %rd41;
mul.lo.s64 %rd30, %rd29, %rd12;
add.s64 %rd31, %rd30, %rd21;
mul.lo.s64 %rd32, %rd31, %rd11;
add.s64 %rd33, %rd32, %rd1;
cvta.to.global.u64 %rd34, %rd9;
shl.b64 %rd35, %rd27, 2;
add.s64 %rd36, %rd34, %rd35;
ld.global.nc.f32 %f1, [%rd36];

{ cvt.rn.f16.f32 %rs1, %f1;}


cvta.to.global.u64 %rd37, %rd10;
shl.b64 %rd38, %rd33, 1;
add.s64 %rd39, %rd37, %rd38;
st.global.u16 [%rd39], %rs1;

$L__BB36_5:
ret;

}
)PTX"
