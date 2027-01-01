R"PTX(.version 9.0
.target sm_120
.address_size 64


.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_(
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_1,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2,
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
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20
)
{
.reg .pred %p<12>;
.reg .b32 %r<96>;
.reg .b32 %f<6>;
.reg .b64 %rd<29>;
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
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+4];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4];
ld.param.u32 %r41, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5];
ld.param.u32 %r43, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+8];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19];
ld.param.u64 %rd9, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20];
cvta.to.global.u64 %rd1, %rd8;
cvta.to.global.u64 %rd2, %rd9;
mov.u32 %r1, %ntid.x;
mov.u32 %r45, %ctaid.x;
mov.u32 %r46, %tid.x;
mad.lo.s32 %r94, %r1, %r45, %r46;
mov.u32 %r47, %ntid.y;
mov.u32 %r48, %ctaid.y;
mov.u32 %r49, %tid.y;
mad.lo.s32 %r50, %r47, %r48, %r49;
mov.u32 %r51, %ntid.z;
mov.u32 %r52, %ctaid.z;
mov.u32 %r53, %tid.z;
mad.lo.s32 %r54, %r51, %r52, %r53;
mul.hi.u32 %r56, %r54, %r38;
add.s32 %r57, %r56, %r54;
shr.u32 %r58, %r57, %r37;
mul.lo.s32 %r59, %r58, %r43;
sub.s32 %r5, %r54, %r59;
setp.ge.u32 %p1, %r94, %r15;
setp.ge.u32 %p2, %r50, %r39;
or.pred %p3, %p1, %p2;
setp.ge.u32 %p4, %r58, %r41;
or.pred %p5, %p3, %p4;
setp.ge.u32 %p6, %r5, %r43;
or.pred %p7, %p5, %p6;
@%p7 bra $L__BB25_5;
mul.hi.u32 %r60, %r50, %r19;
add.s32 %r61, %r60, %r50;
shr.u32 %r62, %r61, %r20;
mul.lo.s32 %r63, %r62, %r21;
sub.s32 %r64, %r50, %r63;
mul.hi.u32 %r65, %r58, %r22;
add.s32 %r66, %r65, %r58;
shr.u32 %r67, %r66, %r23;
mul.lo.s32 %r68, %r67, %r24;
sub.s32 %r69, %r58, %r68;
mul.hi.u32 %r70, %r5, %r25;
add.s32 %r71, %r70, %r5;
shr.u32 %r72, %r71, %r26;
mul.lo.s32 %r73, %r72, %r27;
sub.s32 %r74, %r5, %r73;
mul.lo.s32 %r75, %r31, %r50;
mad.lo.s32 %r76, %r32, %r58, %r75;
mad.lo.s32 %r6, %r33, %r5, %r76;
mul.lo.s32 %r77, %r34, %r64;
mad.lo.s32 %r78, %r35, %r69, %r77;
mad.lo.s32 %r79, %r36, %r74, %r78;
cvt.u64.u32 %rd3, %r79;
mul.lo.s32 %r80, %r28, %r50;
mad.lo.s32 %r81, %r29, %r58, %r80;
mad.lo.s32 %r82, %r30, %r5, %r81;
cvt.u64.u32 %rd4, %r82;
setp.ge.s32 %p8, %r94, %r15;
@%p8 bra $L__BB25_5;
setp.eq.s64 %p9, %rd7, 0;
mov.u32 %r83, %nctaid.x;
mul.lo.s32 %r10, %r1, %r83;
@%p9 bra $L__BB25_6;
cvt.u64.u32 %rd5, %r6;
cvta.to.global.u64 %rd6, %rd7;
$L__BB25_4:
mul.hi.u32 %r84, %r94, %r16;
add.s32 %r85, %r84, %r94;
shr.u32 %r86, %r85, %r17;
mul.lo.s32 %r87, %r86, %r18;
sub.s32 %r88, %r94, %r87;
cvt.s64.s32 %rd10, %r94;
add.s64 %rd11, %rd10, %rd5;
shl.b64 %rd12, %rd11, 2;
add.s64 %rd13, %rd6, %rd12;
ld.global.f32 %f1, [%rd13];
cvt.u64.u32 %rd14, %r88;
add.s64 %rd15, %rd14, %rd3;
shl.b64 %rd16, %rd15, 2;
add.s64 %rd17, %rd2, %rd16;
ld.global.f32 %f2, [%rd17];
mul.ftz.f32 %f3, %f1, %f2;
add.s64 %rd18, %rd10, %rd4;
shl.b64 %rd19, %rd18, 2;
add.s64 %rd20, %rd1, %rd19;
st.global.f32 [%rd20], %f3;
add.s32 %r94, %r94, %r10;
setp.lt.s32 %p10, %r94, %r15;
@%p10 bra $L__BB25_4;
$L__BB25_5:
ret;
$L__BB25_6:
mul.hi.u32 %r89, %r94, %r16;
add.s32 %r90, %r89, %r94;
shr.u32 %r91, %r90, %r17;
mul.lo.s32 %r92, %r91, %r18;
sub.s32 %r93, %r94, %r92;
cvt.u64.u32 %rd21, %r93;
add.s64 %rd22, %rd21, %rd3;
shl.b64 %rd23, %rd22, 2;
add.s64 %rd24, %rd2, %rd23;
ld.global.f32 %f4, [%rd24];
mul.ftz.f32 %f5, %f4, 0f00000000;
cvt.s64.s32 %rd25, %r94;
add.s64 %rd26, %rd25, %rd4;
shl.b64 %rd27, %rd26, 2;
add.s64 %rd28, %rd1, %rd27;
st.global.f32 [%rd28], %f5;
add.s32 %r94, %r94, %r10;
setp.lt.s32 %p11, %r94, %r15;
@%p11 bra $L__BB25_6;
bra.uni $L__BB25_5;
}

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_(
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_1,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2,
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
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20
)
{
.reg .pred %p<12>;
.reg .b32 %r<96>;
.reg .b32 %f<6>;
.reg .b64 %rd<29>;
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
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_0];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+4];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_2];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_3];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_4];
ld.param.u32 %r41, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_5];
ld.param.u32 %r43, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_6+8];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_11];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_12];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_13];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_15];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_16];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_17];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_18];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_19];
ld.param.u64 %rd9, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3__param_20];
cvta.to.global.u64 %rd1, %rd8;
cvta.to.global.u64 %rd2, %rd9;
mov.u32 %r1, %ntid.x;
mov.u32 %r45, %ctaid.x;
mov.u32 %r46, %tid.x;
mad.lo.s32 %r94, %r1, %r45, %r46;
mov.u32 %r47, %ntid.y;
mov.u32 %r48, %ctaid.y;
mov.u32 %r49, %tid.y;
mad.lo.s32 %r50, %r47, %r48, %r49;
mov.u32 %r51, %ntid.z;
mov.u32 %r52, %ctaid.z;
mov.u32 %r53, %tid.z;
mad.lo.s32 %r54, %r51, %r52, %r53;
mul.hi.u32 %r56, %r54, %r38;
add.s32 %r57, %r56, %r54;
shr.u32 %r58, %r57, %r37;
mul.lo.s32 %r59, %r58, %r43;
sub.s32 %r5, %r54, %r59;
setp.ge.u32 %p1, %r94, %r15;
setp.ge.u32 %p2, %r50, %r39;
or.pred %p3, %p1, %p2;
setp.ge.u32 %p4, %r58, %r41;
or.pred %p5, %p3, %p4;
setp.ge.u32 %p6, %r5, %r43;
or.pred %p7, %p5, %p6;
@%p7 bra $L__BB9_5;
mul.hi.u32 %r60, %r50, %r19;
add.s32 %r61, %r60, %r50;
shr.u32 %r62, %r61, %r20;
mul.lo.s32 %r63, %r62, %r21;
sub.s32 %r64, %r50, %r63;
mul.hi.u32 %r65, %r58, %r22;
add.s32 %r66, %r65, %r58;
shr.u32 %r67, %r66, %r23;
mul.lo.s32 %r68, %r67, %r24;
sub.s32 %r69, %r58, %r68;
mul.hi.u32 %r70, %r5, %r25;
add.s32 %r71, %r70, %r5;
shr.u32 %r72, %r71, %r26;
mul.lo.s32 %r73, %r72, %r27;
sub.s32 %r74, %r5, %r73;
mul.lo.s32 %r75, %r31, %r50;
mad.lo.s32 %r76, %r32, %r58, %r75;
mad.lo.s32 %r6, %r33, %r5, %r76;
mul.lo.s32 %r77, %r34, %r64;
mad.lo.s32 %r78, %r35, %r69, %r77;
mad.lo.s32 %r79, %r36, %r74, %r78;
cvt.u64.u32 %rd3, %r79;
mul.lo.s32 %r80, %r28, %r50;
mad.lo.s32 %r81, %r29, %r58, %r80;
mad.lo.s32 %r82, %r30, %r5, %r81;
cvt.u64.u32 %rd4, %r82;
setp.ge.s32 %p8, %r94, %r15;
@%p8 bra $L__BB9_5;
setp.eq.s64 %p9, %rd7, 0;
mov.u32 %r83, %nctaid.x;
mul.lo.s32 %r10, %r1, %r83;
@%p9 bra $L__BB9_6;
cvt.u64.u32 %rd5, %r6;
cvta.to.global.u64 %rd6, %rd7;
$L__BB9_4:
mul.hi.u32 %r84, %r94, %r16;
add.s32 %r85, %r84, %r94;
shr.u32 %r86, %r85, %r17;
mul.lo.s32 %r87, %r86, %r18;
sub.s32 %r88, %r94, %r87;
cvt.s64.s32 %rd10, %r94;
add.s64 %rd11, %rd10, %rd5;
shl.b64 %rd12, %rd11, 2;
add.s64 %rd13, %rd6, %rd12;
ld.global.f32 %f1, [%rd13];
cvt.u64.u32 %rd14, %r88;
add.s64 %rd15, %rd14, %rd3;
shl.b64 %rd16, %rd15, 2;
add.s64 %rd17, %rd2, %rd16;
ld.global.f32 %f2, [%rd17];
add.ftz.f32 %f3, %f1, %f2;
add.s64 %rd18, %rd10, %rd4;
shl.b64 %rd19, %rd18, 2;
add.s64 %rd20, %rd1, %rd19;
st.global.f32 [%rd20], %f3;
add.s32 %r94, %r94, %r10;
setp.lt.s32 %p10, %r94, %r15;
@%p10 bra $L__BB9_4;
$L__BB9_5:
ret;
$L__BB9_6:
mul.hi.u32 %r89, %r94, %r16;
add.s32 %r90, %r89, %r94;
shr.u32 %r91, %r90, %r17;
mul.lo.s32 %r92, %r91, %r18;
sub.s32 %r93, %r94, %r92;
cvt.u64.u32 %rd21, %r93;
add.s64 %rd22, %rd21, %rd3;
shl.b64 %rd23, %rd22, 2;
add.s64 %rd24, %rd2, %rd23;
ld.global.f32 %f4, [%rd24];
add.ftz.f32 %f5, %f4, 0f00000000;
cvt.s64.s32 %rd25, %r94;
add.s64 %rd26, %rd25, %rd4;
shl.b64 %rd27, %rd26, 2;
add.s64 %rd28, %rd1, %rd27;
st.global.f32 [%rd28], %f5;
add.s32 %r94, %r94, %r10;
setp.lt.s32 %p11, %r94, %r15;
@%p11 bra $L__BB9_6;
bra.uni $L__BB9_5;
}

.entry _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_(
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0,
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1,
.param .u32 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5,
.param .f32 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6,
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10,
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14[12],
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_15,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_16,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_17,
.param .u64 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_18,
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_19[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_20[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_22[12]
)
{
.reg .pred %p<26>;
.reg .b32 %r<140>;
.reg .b32 %f<130>;
.reg .b64 %rd<89>;
.shared .align 4 .b8 _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum[128];
ld.param.u32 %r38, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+8];
ld.param.u32 %r37, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+4];
ld.param.u32 %r36, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11];
ld.param.u32 %r39, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+8];
ld.param.u32 %r40, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+4];
ld.param.u32 %r41, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14];
ld.param.u32 %r42, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+8];
ld.param.u32 %r43, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+4];
ld.param.u32 %r44, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13];
ld.param.u32 %r45, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+8];
ld.param.u32 %r46, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+4];
ld.param.u32 %r47, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12];
ld.param.u64 %rd23, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0];
ld.param.u64 %rd24, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1];
ld.param.u32 %r35, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2];
ld.param.u64 %rd25, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3];
ld.param.u64 %rd26, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4];
ld.param.u64 %rd27, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5];
ld.param.u64 %rd28, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7];
ld.param.u64 %rd29, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8];
ld.param.u64 %rd30, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9];
ld.param.u64 %rd31, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10];
cvta.to.global.u64 %rd1, %rd24;
cvta.to.global.u64 %rd2, %rd28;
cvta.to.global.u64 %rd3, %rd23;
mov.u32 %r48, %nctaid.x;
mov.u32 %r49, %nctaid.y;
mov.u32 %r50, %ctaid.x;
mov.u32 %r51, %ctaid.y;
mov.u32 %r52, %ctaid.z;
mov.u32 %r138, %tid.x;
cvt.u64.u32 %rd32, %r52;
cvt.u64.u32 %rd33, %r51;
cvt.u64.u32 %rd34, %r50;
mul.lo.s64 %rd35, %rd25, %rd34;
mad.lo.s64 %rd36, %rd26, %rd33, %rd35;
mad.lo.s64 %rd4, %rd27, %rd32, %rd36;
shl.b64 %rd37, %rd4, 2;
add.s64 %rd5, %rd3, %rd37;
mad.lo.s32 %r53, %r52, %r49, %r51;
mad.lo.s32 %r54, %r53, %r48, %r50;
mul.lo.s32 %r55, %r54, %r35;
cvt.s64.s32 %rd6, %r55;
mul.hi.u32 %r56, %r50, %r47;
add.s32 %r57, %r56, %r50;
shr.u32 %r58, %r57, %r46;
mul.lo.s32 %r59, %r58, %r45;
sub.s32 %r60, %r50, %r59;
mul.hi.u32 %r61, %r51, %r44;
add.s32 %r62, %r61, %r51;
shr.u32 %r63, %r62, %r43;
mul.lo.s32 %r64, %r63, %r42;
sub.s32 %r65, %r51, %r64;
mul.hi.u32 %r66, %r52, %r41;
add.s32 %r67, %r66, %r52;
shr.u32 %r68, %r67, %r40;
mul.lo.s32 %r69, %r68, %r39;
sub.s32 %r70, %r52, %r69;
cvt.u64.u32 %rd38, %r70;
mul.lo.s64 %rd7, %rd31, %rd38;
cvt.u64.u32 %rd39, %r65;
mul.lo.s64 %rd8, %rd30, %rd39;
cvt.u64.u32 %rd40, %r60;
mul.lo.s64 %rd9, %rd29, %rd40;
setp.ge.s32 %p1, %r138, %r35;
mov.f32 %f129, 0f00000000;
@%p1 bra $L__BB7_13;
not.b32 %r71, %r138;
add.s32 %r72, %r35, %r71;
shr.u32 %r73, %r72, 10;
add.s32 %r2, %r73, 1;
and.b32 %r3, %r2, 15;
setp.lt.u32 %p2, %r72, 15360;
mov.f32 %f129, 0f00000000;
mov.u32 %r135, %r138;
@%p2 bra $L__BB7_4;
and.b32 %r74, %r2, 8388592;
neg.s32 %r134, %r74;
mul.wide.u32 %rd42, %r138, 4;
add.s64 %rd43, %rd37, %rd42;
add.s64 %rd44, %rd43, %rd3;
add.s64 %rd86, %rd44, 32768;
mov.f32 %f129, 0f00000000;
mov.u32 %r135, %r138;
$L__BB7_3:
.pragma "nounroll";
ld.global.f32 %f21, [%rd86+-32768];
fma.rn.ftz.f32 %f22, %f21, %f21, %f129;
ld.global.f32 %f23, [%rd86+-28672];
fma.rn.ftz.f32 %f24, %f23, %f23, %f22;
ld.global.f32 %f25, [%rd86+-24576];
fma.rn.ftz.f32 %f26, %f25, %f25, %f24;
ld.global.f32 %f27, [%rd86+-20480];
fma.rn.ftz.f32 %f28, %f27, %f27, %f26;
ld.global.f32 %f29, [%rd86+-16384];
fma.rn.ftz.f32 %f30, %f29, %f29, %f28;
ld.global.f32 %f31, [%rd86+-12288];
fma.rn.ftz.f32 %f32, %f31, %f31, %f30;
ld.global.f32 %f33, [%rd86+-8192];
fma.rn.ftz.f32 %f34, %f33, %f33, %f32;
ld.global.f32 %f35, [%rd86+-4096];
fma.rn.ftz.f32 %f36, %f35, %f35, %f34;
ld.global.f32 %f37, [%rd86];
fma.rn.ftz.f32 %f38, %f37, %f37, %f36;
ld.global.f32 %f39, [%rd86+4096];
fma.rn.ftz.f32 %f40, %f39, %f39, %f38;
ld.global.f32 %f41, [%rd86+8192];
fma.rn.ftz.f32 %f42, %f41, %f41, %f40;
ld.global.f32 %f43, [%rd86+12288];
fma.rn.ftz.f32 %f44, %f43, %f43, %f42;
ld.global.f32 %f45, [%rd86+16384];
fma.rn.ftz.f32 %f46, %f45, %f45, %f44;
ld.global.f32 %f47, [%rd86+20480];
fma.rn.ftz.f32 %f48, %f47, %f47, %f46;
ld.global.f32 %f49, [%rd86+24576];
fma.rn.ftz.f32 %f50, %f49, %f49, %f48;
ld.global.f32 %f51, [%rd86+28672];
fma.rn.ftz.f32 %f129, %f51, %f51, %f50;
add.s32 %r135, %r135, 16384;
add.s32 %r134, %r134, 16;
add.s64 %rd86, %rd86, 65536;
setp.eq.s32 %p3, %r134, 0;
@%p3 bra $L__BB7_4;
bra.uni $L__BB7_3;
$L__BB7_4:
setp.eq.s32 %p4, %r3, 0;
@%p4 bra $L__BB7_13;
and.b32 %r6, %r2, 7;
setp.lt.u32 %p5, %r3, 8;
@%p5 bra $L__BB7_7;
mul.wide.u32 %rd45, %r135, 4;
add.s64 %rd46, %rd5, %rd45;
ld.global.f32 %f53, [%rd46];
fma.rn.ftz.f32 %f54, %f53, %f53, %f129;
ld.global.f32 %f55, [%rd46+4096];
fma.rn.ftz.f32 %f56, %f55, %f55, %f54;
ld.global.f32 %f57, [%rd46+8192];
fma.rn.ftz.f32 %f58, %f57, %f57, %f56;
ld.global.f32 %f59, [%rd46+12288];
fma.rn.ftz.f32 %f60, %f59, %f59, %f58;
ld.global.f32 %f61, [%rd46+16384];
fma.rn.ftz.f32 %f62, %f61, %f61, %f60;
ld.global.f32 %f63, [%rd46+20480];
fma.rn.ftz.f32 %f64, %f63, %f63, %f62;
ld.global.f32 %f65, [%rd46+24576];
fma.rn.ftz.f32 %f66, %f65, %f65, %f64;
ld.global.f32 %f67, [%rd46+28672];
fma.rn.ftz.f32 %f129, %f67, %f67, %f66;
add.s32 %r135, %r135, 8192;
$L__BB7_7:
setp.eq.s32 %p6, %r6, 0;
@%p6 bra $L__BB7_13;
and.b32 %r9, %r2, 3;
setp.lt.u32 %p7, %r6, 4;
@%p7 bra $L__BB7_10;
mul.wide.u32 %rd47, %r135, 4;
add.s64 %rd48, %rd5, %rd47;
ld.global.f32 %f69, [%rd48];
fma.rn.ftz.f32 %f70, %f69, %f69, %f129;
ld.global.f32 %f71, [%rd48+4096];
fma.rn.ftz.f32 %f72, %f71, %f71, %f70;
ld.global.f32 %f73, [%rd48+8192];
fma.rn.ftz.f32 %f74, %f73, %f73, %f72;
ld.global.f32 %f75, [%rd48+12288];
fma.rn.ftz.f32 %f129, %f75, %f75, %f74;
add.s32 %r135, %r135, 4096;
$L__BB7_10:
setp.eq.s32 %p8, %r9, 0;
@%p8 bra $L__BB7_13;
mul.wide.u32 %rd50, %r135, 4;
add.s64 %rd51, %rd37, %rd50;
add.s64 %rd85, %rd3, %rd51;
neg.s32 %r133, %r9;
$L__BB7_12:
.pragma "nounroll";
ld.global.f32 %f76, [%rd85];
fma.rn.ftz.f32 %f129, %f76, %f76, %f129;
add.s64 %rd85, %rd85, 4096;
add.s32 %r133, %r133, 1;
setp.eq.s32 %p9, %r133, 0;
@%p9 bra $L__BB7_13;
bra.uni $L__BB7_12;
$L__BB7_13:
mov.b32 %r75, %f129;
shfl.sync.bfly.b32	%r76|%p10, %r75, 16, 31, -1;
mov.b32 %f77, %r76;
add.ftz.f32 %f78, %f129, %f77;
mov.b32 %r77, %f78;
shfl.sync.bfly.b32	%r78|%p11, %r77, 8, 31, -1;
mov.b32 %f79, %r78;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r79, %f80;
shfl.sync.bfly.b32	%r80|%p12, %r79, 4, 31, -1;
mov.b32 %f81, %r80;
add.ftz.f32 %f82, %f80, %f81;
mov.b32 %r81, %f82;
shfl.sync.bfly.b32	%r82|%p13, %r81, 2, 31, -1;
mov.b32 %f83, %r82;
add.ftz.f32 %f84, %f82, %f83;
mov.b32 %r83, %f84;
shfl.sync.bfly.b32	%r84|%p14, %r83, 1, 31, -1;
mov.b32 %f85, %r84;
add.ftz.f32 %f14, %f84, %f85;
and.b32 %r19, %r138, 31;
setp.ne.s32 %p15, %r19, 0;
@%p15 bra $L__BB7_15;
shr.u32 %r85, %r138, 3;
mov.u32 %r86, _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r87, %r86, %r85;
st.shared.f32 [%r87], %f14;
$L__BB7_15:
ld.param.f32 %f120, [_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6];
setp.ge.s32 %p16, %r138, %r35;
bar.sync 0;
shl.b32 %r88, %r19, 2;
mov.u32 %r89, _ZZ12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r90, %r89, %r88;
ld.shared.f32 %f86, [%r90];
mov.b32 %r91, %f86;
shfl.sync.bfly.b32	%r92|%p17, %r91, 16, 31, -1;
mov.b32 %f87, %r92;
add.ftz.f32 %f88, %f86, %f87;
mov.b32 %r93, %f88;
shfl.sync.bfly.b32	%r94|%p18, %r93, 8, 31, -1;
mov.b32 %f89, %r94;
add.ftz.f32 %f90, %f88, %f89;
mov.b32 %r95, %f90;
shfl.sync.bfly.b32	%r96|%p19, %r95, 4, 31, -1;
mov.b32 %f91, %r96;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r97, %f92;
shfl.sync.bfly.b32	%r98|%p20, %r97, 2, 31, -1;
mov.b32 %f93, %r98;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r99, %f94;
shfl.sync.bfly.b32	%r100|%p21, %r99, 1, 31, -1;
mov.b32 %f95, %r100;
add.ftz.f32 %f96, %f94, %f95;
cvt.rn.f32.s32 %f97, %r35;
div.approx.ftz.f32 %f98, %f96, %f97;
add.ftz.f32 %f99, %f120, %f98;
rsqrt.approx.ftz.f32 %f15, %f99;
@%p16 bra $L__BB7_22;
add.s64 %rd52, %rd8, %rd9;
add.s64 %rd16, %rd52, %rd7;
not.b32 %r101, %r138;
add.s32 %r23, %r35, %r101;
and.b32 %r102, %r23, 3072;
setp.eq.s32 %p22, %r102, 3072;
@%p22 bra $L__BB7_19;
cvt.u64.u32 %rd53, %r138;
add.s64 %rd54, %rd6, %rd53;
shl.b64 %rd55, %rd54, 2;
add.s64 %rd88, %rd1, %rd55;
mul.wide.u32 %rd57, %r138, 4;
add.s64 %rd58, %rd37, %rd57;
add.s64 %rd87, %rd3, %rd58;
neg.s32 %r24, %r38;
shr.u32 %r103, %r23, 10;
add.s32 %r104, %r103, 1;
and.b32 %r105, %r104, 3;
neg.s32 %r136, %r105;
$L__BB7_18:
.pragma "nounroll";
mul.hi.u32 %r106, %r138, %r36;
add.s32 %r107, %r106, %r138;
shr.u32 %r108, %r107, %r37;
mad.lo.s32 %r109, %r24, %r108, %r138;
ld.global.f32 %f100, [%rd87];
mul.ftz.f32 %f101, %f15, %f100;
cvt.s64.s32 %rd59, %r109;
add.s64 %rd60, %rd16, %rd59;
shl.b64 %rd61, %rd60, 2;
add.s64 %rd62, %rd2, %rd61;
ld.global.f32 %f102, [%rd62];
mul.ftz.f32 %f103, %f101, %f102;
st.global.f32 [%rd88], %f103;
add.s32 %r138, %r138, 1024;
add.s64 %rd88, %rd88, 4096;
add.s64 %rd87, %rd87, 4096;
add.s32 %r136, %r136, 1;
setp.ne.s32 %p23, %r136, 0;
@%p23 bra $L__BB7_18;
$L__BB7_19:
setp.lt.u32 %p24, %r23, 3072;
@%p24 bra $L__BB7_22;
add.s32 %r139, %r138, 2048;
neg.s32 %r32, %r38;
$L__BB7_21:
add.s32 %r110, %r139, -2048;
mul.hi.u32 %r111, %r110, %r36;
add.s32 %r112, %r110, %r111;
shr.u32 %r113, %r112, %r37;
mad.lo.s32 %r114, %r32, %r113, %r110;
cvt.u64.u32 %rd63, %r110;
mul.wide.u32 %rd64, %r110, 4;
add.s64 %rd65, %rd5, %rd64;
ld.global.f32 %f104, [%rd65];
mul.ftz.f32 %f105, %f15, %f104;
cvt.s64.s32 %rd66, %r114;
add.s64 %rd67, %rd16, %rd66;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd69, %rd2, %rd68;
ld.global.f32 %f106, [%rd69];
mul.ftz.f32 %f107, %f105, %f106;
add.s64 %rd70, %rd63, %rd6;
shl.b64 %rd71, %rd70, 2;
add.s64 %rd72, %rd1, %rd71;
st.global.f32 [%rd72], %f107;
add.s32 %r115, %r139, -1024;
mul.hi.u32 %r116, %r115, %r36;
add.s32 %r117, %r115, %r116;
shr.u32 %r118, %r117, %r37;
mad.lo.s32 %r119, %r32, %r118, %r115;
ld.global.f32 %f108, [%rd65+4096];
mul.ftz.f32 %f109, %f15, %f108;
cvt.s64.s32 %rd73, %r119;
add.s64 %rd74, %rd16, %rd73;
shl.b64 %rd75, %rd74, 2;
add.s64 %rd76, %rd2, %rd75;
ld.global.f32 %f110, [%rd76];
mul.ftz.f32 %f111, %f109, %f110;
st.global.f32 [%rd72+4096], %f111;
mul.hi.u32 %r120, %r139, %r36;
add.s32 %r121, %r120, %r139;
shr.u32 %r122, %r121, %r37;
mad.lo.s32 %r123, %r32, %r122, %r139;
ld.global.f32 %f112, [%rd65+8192];
mul.ftz.f32 %f113, %f15, %f112;
cvt.s64.s32 %rd77, %r123;
add.s64 %rd78, %rd16, %rd77;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd2, %rd79;
ld.global.f32 %f114, [%rd80];
mul.ftz.f32 %f115, %f113, %f114;
st.global.f32 [%rd72+8192], %f115;
add.s32 %r124, %r139, 1024;
mul.hi.u32 %r125, %r124, %r36;
add.s32 %r126, %r124, %r125;
shr.u32 %r127, %r126, %r37;
mad.lo.s32 %r128, %r32, %r127, %r124;
ld.global.f32 %f116, [%rd65+12288];
mul.ftz.f32 %f117, %f15, %f116;
cvt.s64.s32 %rd81, %r128;
add.s64 %rd82, %rd16, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd2, %rd83;
ld.global.f32 %f118, [%rd84];
mul.ftz.f32 %f119, %f117, %f118;
st.global.f32 [%rd72+12288], %f119;
add.s32 %r34, %r139, 4096;
add.s32 %r129, %r139, 2048;
setp.lt.s32 %p25, %r129, %r35;
mov.u32 %r139, %r34;
@%p25 bra $L__BB7_21;
$L__BB7_22:
ret;
}

.entry _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_(
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0,
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1,
.param .u32 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5,
.param .f32 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6,
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10,
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14[12],
.param .u64 .ptr .align 1 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_15,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_16,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_17,
.param .u64 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_18,
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_19[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_20[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_22[12]
)
{
.reg .pred %p<27>;
.reg .b32 %r<140>;
.reg .b32 %f<133>;
.reg .b64 %rd<89>;
.shared .align 4 .b8 _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum[128];
ld.param.u32 %r38, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+8];
ld.param.u32 %r37, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11+4];
ld.param.u32 %r36, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_11];
ld.param.u32 %r39, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+8];
ld.param.u32 %r40, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14+4];
ld.param.u32 %r41, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_14];
ld.param.u32 %r42, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+8];
ld.param.u32 %r43, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13+4];
ld.param.u32 %r44, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_13];
ld.param.u32 %r45, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+8];
ld.param.u32 %r46, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12+4];
ld.param.u32 %r47, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_12];
ld.param.u64 %rd23, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_0];
ld.param.u64 %rd24, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_1];
ld.param.u32 %r35, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_2];
ld.param.u64 %rd25, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_3];
ld.param.u64 %rd26, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_4];
ld.param.u64 %rd27, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_5];
ld.param.u64 %rd28, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_7];
ld.param.u64 %rd29, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_8];
ld.param.u64 %rd30, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_9];
ld.param.u64 %rd31, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_10];
cvta.to.global.u64 %rd1, %rd24;
cvta.to.global.u64 %rd2, %rd28;
cvta.to.global.u64 %rd3, %rd23;
mov.u32 %r48, %nctaid.x;
mov.u32 %r49, %nctaid.y;
mov.u32 %r50, %ctaid.x;
mov.u32 %r51, %ctaid.y;
mov.u32 %r52, %ctaid.z;
mov.u32 %r138, %tid.x;
cvt.u64.u32 %rd32, %r52;
cvt.u64.u32 %rd33, %r51;
cvt.u64.u32 %rd34, %r50;
mul.lo.s64 %rd35, %rd25, %rd34;
mad.lo.s64 %rd36, %rd26, %rd33, %rd35;
mad.lo.s64 %rd4, %rd27, %rd32, %rd36;
shl.b64 %rd37, %rd4, 2;
add.s64 %rd5, %rd3, %rd37;
mad.lo.s32 %r53, %r52, %r49, %r51;
mad.lo.s32 %r54, %r53, %r48, %r50;
mul.lo.s32 %r55, %r54, %r35;
cvt.s64.s32 %rd6, %r55;
mul.hi.u32 %r56, %r50, %r47;
add.s32 %r57, %r56, %r50;
shr.u32 %r58, %r57, %r46;
mul.lo.s32 %r59, %r58, %r45;
sub.s32 %r60, %r50, %r59;
mul.hi.u32 %r61, %r51, %r44;
add.s32 %r62, %r61, %r51;
shr.u32 %r63, %r62, %r43;
mul.lo.s32 %r64, %r63, %r42;
sub.s32 %r65, %r51, %r64;
mul.hi.u32 %r66, %r52, %r41;
add.s32 %r67, %r66, %r52;
shr.u32 %r68, %r67, %r40;
mul.lo.s32 %r69, %r68, %r39;
sub.s32 %r70, %r52, %r69;
cvt.u64.u32 %rd38, %r70;
mul.lo.s64 %rd7, %rd31, %rd38;
cvt.u64.u32 %rd39, %r65;
mul.lo.s64 %rd8, %rd30, %rd39;
cvt.u64.u32 %rd40, %r60;
mul.lo.s64 %rd9, %rd29, %rd40;
setp.ge.s32 %p1, %r138, %r35;
mov.f32 %f131, 0f00000000;
@%p1 bra $L__BB6_13;
not.b32 %r71, %r138;
add.s32 %r72, %r35, %r71;
shr.u32 %r73, %r72, 8;
add.s32 %r2, %r73, 1;
and.b32 %r3, %r2, 15;
setp.lt.u32 %p2, %r72, 3840;
mov.f32 %f131, 0f00000000;
mov.u32 %r135, %r138;
@%p2 bra $L__BB6_4;
and.b32 %r74, %r2, 33554416;
neg.s32 %r134, %r74;
mul.wide.u32 %rd42, %r138, 4;
add.s64 %rd43, %rd37, %rd42;
add.s64 %rd44, %rd43, %rd3;
add.s64 %rd86, %rd44, 8192;
mov.f32 %f131, 0f00000000;
mov.u32 %r135, %r138;
$L__BB6_3:
.pragma "nounroll";
ld.global.f32 %f23, [%rd86+-8192];
fma.rn.ftz.f32 %f24, %f23, %f23, %f131;
ld.global.f32 %f25, [%rd86+-7168];
fma.rn.ftz.f32 %f26, %f25, %f25, %f24;
ld.global.f32 %f27, [%rd86+-6144];
fma.rn.ftz.f32 %f28, %f27, %f27, %f26;
ld.global.f32 %f29, [%rd86+-5120];
fma.rn.ftz.f32 %f30, %f29, %f29, %f28;
ld.global.f32 %f31, [%rd86+-4096];
fma.rn.ftz.f32 %f32, %f31, %f31, %f30;
ld.global.f32 %f33, [%rd86+-3072];
fma.rn.ftz.f32 %f34, %f33, %f33, %f32;
ld.global.f32 %f35, [%rd86+-2048];
fma.rn.ftz.f32 %f36, %f35, %f35, %f34;
ld.global.f32 %f37, [%rd86+-1024];
fma.rn.ftz.f32 %f38, %f37, %f37, %f36;
ld.global.f32 %f39, [%rd86];
fma.rn.ftz.f32 %f40, %f39, %f39, %f38;
ld.global.f32 %f41, [%rd86+1024];
fma.rn.ftz.f32 %f42, %f41, %f41, %f40;
ld.global.f32 %f43, [%rd86+2048];
fma.rn.ftz.f32 %f44, %f43, %f43, %f42;
ld.global.f32 %f45, [%rd86+3072];
fma.rn.ftz.f32 %f46, %f45, %f45, %f44;
ld.global.f32 %f47, [%rd86+4096];
fma.rn.ftz.f32 %f48, %f47, %f47, %f46;
ld.global.f32 %f49, [%rd86+5120];
fma.rn.ftz.f32 %f50, %f49, %f49, %f48;
ld.global.f32 %f51, [%rd86+6144];
fma.rn.ftz.f32 %f52, %f51, %f51, %f50;
ld.global.f32 %f53, [%rd86+7168];
fma.rn.ftz.f32 %f131, %f53, %f53, %f52;
add.s32 %r135, %r135, 4096;
add.s32 %r134, %r134, 16;
add.s64 %rd86, %rd86, 16384;
setp.eq.s32 %p3, %r134, 0;
@%p3 bra $L__BB6_4;
bra.uni $L__BB6_3;
$L__BB6_4:
setp.eq.s32 %p4, %r3, 0;
@%p4 bra $L__BB6_13;
and.b32 %r6, %r2, 7;
setp.lt.u32 %p5, %r3, 8;
@%p5 bra $L__BB6_7;
mul.wide.u32 %rd45, %r135, 4;
add.s64 %rd46, %rd5, %rd45;
ld.global.f32 %f55, [%rd46];
fma.rn.ftz.f32 %f56, %f55, %f55, %f131;
ld.global.f32 %f57, [%rd46+1024];
fma.rn.ftz.f32 %f58, %f57, %f57, %f56;
ld.global.f32 %f59, [%rd46+2048];
fma.rn.ftz.f32 %f60, %f59, %f59, %f58;
ld.global.f32 %f61, [%rd46+3072];
fma.rn.ftz.f32 %f62, %f61, %f61, %f60;
ld.global.f32 %f63, [%rd46+4096];
fma.rn.ftz.f32 %f64, %f63, %f63, %f62;
ld.global.f32 %f65, [%rd46+5120];
fma.rn.ftz.f32 %f66, %f65, %f65, %f64;
ld.global.f32 %f67, [%rd46+6144];
fma.rn.ftz.f32 %f68, %f67, %f67, %f66;
ld.global.f32 %f69, [%rd46+7168];
fma.rn.ftz.f32 %f131, %f69, %f69, %f68;
add.s32 %r135, %r135, 2048;
$L__BB6_7:
setp.eq.s32 %p6, %r6, 0;
@%p6 bra $L__BB6_13;
and.b32 %r9, %r2, 3;
setp.lt.u32 %p7, %r6, 4;
@%p7 bra $L__BB6_10;
mul.wide.u32 %rd47, %r135, 4;
add.s64 %rd48, %rd5, %rd47;
ld.global.f32 %f71, [%rd48];
fma.rn.ftz.f32 %f72, %f71, %f71, %f131;
ld.global.f32 %f73, [%rd48+1024];
fma.rn.ftz.f32 %f74, %f73, %f73, %f72;
ld.global.f32 %f75, [%rd48+2048];
fma.rn.ftz.f32 %f76, %f75, %f75, %f74;
ld.global.f32 %f77, [%rd48+3072];
fma.rn.ftz.f32 %f131, %f77, %f77, %f76;
add.s32 %r135, %r135, 1024;
$L__BB6_10:
setp.eq.s32 %p8, %r9, 0;
@%p8 bra $L__BB6_13;
mul.wide.u32 %rd50, %r135, 4;
add.s64 %rd51, %rd37, %rd50;
add.s64 %rd85, %rd3, %rd51;
neg.s32 %r133, %r9;
$L__BB6_12:
.pragma "nounroll";
ld.global.f32 %f78, [%rd85];
fma.rn.ftz.f32 %f131, %f78, %f78, %f131;
add.s64 %rd85, %rd85, 1024;
add.s32 %r133, %r133, 1;
setp.eq.s32 %p9, %r133, 0;
@%p9 bra $L__BB6_13;
bra.uni $L__BB6_12;
$L__BB6_13:
mov.b32 %r75, %f131;
shfl.sync.bfly.b32	%r76|%p10, %r75, 16, 31, -1;
mov.b32 %f79, %r76;
add.ftz.f32 %f80, %f131, %f79;
mov.b32 %r77, %f80;
shfl.sync.bfly.b32	%r78|%p11, %r77, 8, 31, -1;
mov.b32 %f81, %r78;
add.ftz.f32 %f82, %f80, %f81;
mov.b32 %r79, %f82;
shfl.sync.bfly.b32	%r80|%p12, %r79, 4, 31, -1;
mov.b32 %f83, %r80;
add.ftz.f32 %f84, %f82, %f83;
mov.b32 %r81, %f84;
shfl.sync.bfly.b32	%r82|%p13, %r81, 2, 31, -1;
mov.b32 %f85, %r82;
add.ftz.f32 %f86, %f84, %f85;
mov.b32 %r83, %f86;
shfl.sync.bfly.b32	%r84|%p14, %r83, 1, 31, -1;
mov.b32 %f87, %r84;
add.ftz.f32 %f14, %f86, %f87;
and.b32 %r19, %r138, 31;
setp.ne.s32 %p15, %r19, 0;
@%p15 bra $L__BB6_15;
shr.u32 %r85, %r138, 3;
mov.u32 %r86, _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r87, %r86, %r85;
st.shared.f32 [%r87], %f14;
$L__BB6_15:
bar.sync 0;
setp.gt.u32 %p16, %r19, 7;
mov.f32 %f132, 0f00000000;
@%p16 bra $L__BB6_17;
shl.b32 %r88, %r19, 2;
mov.u32 %r89, _ZZ12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_E5s_sum;
add.s32 %r90, %r89, %r88;
ld.shared.f32 %f132, [%r90];
$L__BB6_17:
ld.param.f32 %f122, [_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3__param_6];
setp.ge.s32 %p17, %r138, %r35;
mov.b32 %r91, %f132;
shfl.sync.bfly.b32	%r92|%p18, %r91, 16, 31, -1;
mov.b32 %f89, %r92;
add.ftz.f32 %f90, %f132, %f89;
mov.b32 %r93, %f90;
shfl.sync.bfly.b32	%r94|%p19, %r93, 8, 31, -1;
mov.b32 %f91, %r94;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r95, %f92;
shfl.sync.bfly.b32	%r96|%p20, %r95, 4, 31, -1;
mov.b32 %f93, %r96;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r97, %f94;
shfl.sync.bfly.b32	%r98|%p21, %r97, 2, 31, -1;
mov.b32 %f95, %r98;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r99, %f96;
shfl.sync.bfly.b32	%r100|%p22, %r99, 1, 31, -1;
mov.b32 %f97, %r100;
add.ftz.f32 %f98, %f96, %f97;
cvt.rn.f32.s32 %f99, %r35;
div.approx.ftz.f32 %f100, %f98, %f99;
add.ftz.f32 %f101, %f122, %f100;
rsqrt.approx.ftz.f32 %f17, %f101;
@%p17 bra $L__BB6_24;
add.s64 %rd52, %rd8, %rd9;
add.s64 %rd16, %rd52, %rd7;
not.b32 %r101, %r138;
add.s32 %r23, %r35, %r101;
and.b32 %r102, %r23, 768;
setp.eq.s32 %p23, %r102, 768;
@%p23 bra $L__BB6_21;
cvt.u64.u32 %rd53, %r138;
add.s64 %rd54, %rd6, %rd53;
shl.b64 %rd55, %rd54, 2;
add.s64 %rd88, %rd1, %rd55;
mul.wide.u32 %rd57, %r138, 4;
add.s64 %rd58, %rd37, %rd57;
add.s64 %rd87, %rd3, %rd58;
neg.s32 %r24, %r38;
shr.u32 %r103, %r23, 8;
add.s32 %r104, %r103, 1;
and.b32 %r105, %r104, 3;
neg.s32 %r136, %r105;
$L__BB6_20:
.pragma "nounroll";
mul.hi.u32 %r106, %r138, %r36;
add.s32 %r107, %r106, %r138;
shr.u32 %r108, %r107, %r37;
mad.lo.s32 %r109, %r24, %r108, %r138;
ld.global.f32 %f102, [%rd87];
mul.ftz.f32 %f103, %f17, %f102;
cvt.s64.s32 %rd59, %r109;
add.s64 %rd60, %rd16, %rd59;
shl.b64 %rd61, %rd60, 2;
add.s64 %rd62, %rd2, %rd61;
ld.global.f32 %f104, [%rd62];
mul.ftz.f32 %f105, %f103, %f104;
st.global.f32 [%rd88], %f105;
add.s32 %r138, %r138, 256;
add.s64 %rd88, %rd88, 1024;
add.s64 %rd87, %rd87, 1024;
add.s32 %r136, %r136, 1;
setp.ne.s32 %p24, %r136, 0;
@%p24 bra $L__BB6_20;
$L__BB6_21:
setp.lt.u32 %p25, %r23, 768;
@%p25 bra $L__BB6_24;
add.s32 %r139, %r138, 512;
neg.s32 %r32, %r38;
$L__BB6_23:
add.s32 %r110, %r139, -512;
mul.hi.u32 %r111, %r110, %r36;
add.s32 %r112, %r110, %r111;
shr.u32 %r113, %r112, %r37;
mad.lo.s32 %r114, %r32, %r113, %r110;
cvt.u64.u32 %rd63, %r110;
mul.wide.u32 %rd64, %r110, 4;
add.s64 %rd65, %rd5, %rd64;
ld.global.f32 %f106, [%rd65];
mul.ftz.f32 %f107, %f17, %f106;
cvt.s64.s32 %rd66, %r114;
add.s64 %rd67, %rd16, %rd66;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd69, %rd2, %rd68;
ld.global.f32 %f108, [%rd69];
mul.ftz.f32 %f109, %f107, %f108;
add.s64 %rd70, %rd63, %rd6;
shl.b64 %rd71, %rd70, 2;
add.s64 %rd72, %rd1, %rd71;
st.global.f32 [%rd72], %f109;
add.s32 %r115, %r139, -256;
mul.hi.u32 %r116, %r115, %r36;
add.s32 %r117, %r115, %r116;
shr.u32 %r118, %r117, %r37;
mad.lo.s32 %r119, %r32, %r118, %r115;
ld.global.f32 %f110, [%rd65+1024];
mul.ftz.f32 %f111, %f17, %f110;
cvt.s64.s32 %rd73, %r119;
add.s64 %rd74, %rd16, %rd73;
shl.b64 %rd75, %rd74, 2;
add.s64 %rd76, %rd2, %rd75;
ld.global.f32 %f112, [%rd76];
mul.ftz.f32 %f113, %f111, %f112;
st.global.f32 [%rd72+1024], %f113;
mul.hi.u32 %r120, %r139, %r36;
add.s32 %r121, %r120, %r139;
shr.u32 %r122, %r121, %r37;
mad.lo.s32 %r123, %r32, %r122, %r139;
ld.global.f32 %f114, [%rd65+2048];
mul.ftz.f32 %f115, %f17, %f114;
cvt.s64.s32 %rd77, %r123;
add.s64 %rd78, %rd16, %rd77;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd2, %rd79;
ld.global.f32 %f116, [%rd80];
mul.ftz.f32 %f117, %f115, %f116;
st.global.f32 [%rd72+2048], %f117;
add.s32 %r124, %r139, 256;
mul.hi.u32 %r125, %r124, %r36;
add.s32 %r126, %r124, %r125;
shr.u32 %r127, %r126, %r37;
mad.lo.s32 %r128, %r32, %r127, %r124;
ld.global.f32 %f118, [%rd65+3072];
mul.ftz.f32 %f119, %f17, %f118;
cvt.s64.s32 %rd81, %r128;
add.s64 %rd82, %rd16, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd2, %rd83;
ld.global.f32 %f120, [%rd84];
mul.ftz.f32 %f121, %f119, %f120;
st.global.f32 [%rd72+3072], %f121;
add.s32 %r34, %r139, 1024;
add.s32 %r129, %r139, 512;
setp.lt.s32 %p26, %r129, %r35;
mov.u32 %r139, %r34;
@%p26 bra $L__BB6_23;
$L__BB6_24:
ret;
}

.entry _Z9scale_f32PKfPfffl(
.param .u64 .ptr .align 1 _Z9scale_f32PKfPfffl_param_0,
.param .u64 .ptr .align 1 _Z9scale_f32PKfPfffl_param_1,
.param .f32 _Z9scale_f32PKfPfffl_param_2,
.param .f32 _Z9scale_f32PKfPfffl_param_3,
.param .u64 _Z9scale_f32PKfPfffl_param_4
)
{
.reg .pred %p<8>;
.reg .b32 %r<8>;
.reg .b32 %f<13>;
.reg .b64 %rd<54>;
ld.param.u64 %rd24, [_Z9scale_f32PKfPfffl_param_0];
ld.param.u64 %rd25, [_Z9scale_f32PKfPfffl_param_1];
ld.param.f32 %f1, [_Z9scale_f32PKfPfffl_param_2];
ld.param.f32 %f2, [_Z9scale_f32PKfPfffl_param_3];
ld.param.u64 %rd23, [_Z9scale_f32PKfPfffl_param_4];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ntid.x;
mul.wide.u32 %rd26, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd27, %r3;
add.s64 %rd52, %rd26, %rd27;
mov.u32 %r4, %nctaid.x;
mul.wide.u32 %rd4, %r2, %r4;
setp.ge.s64 %p1, %rd52, %rd23;
@%p1 bra $L__BB0_10;
add.s64 %rd28, %rd52, %rd4;
max.u64 %rd29, %rd23, %rd28;
setp.lt.u64 %p2, %rd28, %rd23;
selp.u64 %rd5, 1, 0, %p2;
add.s64 %rd30, %rd28, %rd5;
sub.s64 %rd6, %rd29, %rd30;
or.b64 %rd31, %rd6, %rd4;
and.b64 %rd32, %rd31, -4294967296;
setp.ne.s64 %p3, %rd32, 0;
@%p3 bra $L__BB0_3;
cvt.u32.u64 %r5, %rd4;
cvt.u32.u64 %r6, %rd6;
div.u32 %r7, %r6, %r5;
cvt.u64.u32 %rd48, %r7;
bra.uni $L__BB0_4;
$L__BB0_3:
div.u64 %rd48, %rd6, %rd4;
$L__BB0_4:
add.s64 %rd10, %rd48, %rd5;
and.b64 %rd33, %rd10, 3;
setp.eq.s64 %p4, %rd33, 3;
@%p4 bra $L__BB0_7;
shl.b64 %rd50, %rd52, 2;
shl.b64 %rd12, %rd4, 2;
add.s64 %rd34, %rd10, 1;
and.b64 %rd35, %rd34, 3;
neg.s64 %rd49, %rd35;
$L__BB0_6:
.pragma "nounroll";
add.s64 %rd36, %rd2, %rd50;
ld.global.f32 %f3, [%rd36];
fma.rn.ftz.f32 %f4, %f1, %f3, %f2;
add.s64 %rd37, %rd1, %rd50;
st.global.f32 [%rd37], %f4;
add.s64 %rd52, %rd52, %rd4;
add.s64 %rd50, %rd50, %rd12;
add.s64 %rd49, %rd49, 1;
setp.ne.s64 %p5, %rd49, 0;
@%p5 bra $L__BB0_6;
$L__BB0_7:
setp.lt.u64 %p6, %rd10, 3;
@%p6 bra $L__BB0_10;
shl.b64 %rd41, %rd4, 2;
$L__BB0_9:
shl.b64 %rd38, %rd52, 2;
add.s64 %rd39, %rd2, %rd38;
ld.global.f32 %f5, [%rd39];
fma.rn.ftz.f32 %f6, %f1, %f5, %f2;
add.s64 %rd40, %rd1, %rd38;
st.global.f32 [%rd40], %f6;
add.s64 %rd42, %rd39, %rd41;
ld.global.f32 %f7, [%rd42];
fma.rn.ftz.f32 %f8, %f1, %f7, %f2;
add.s64 %rd43, %rd40, %rd41;
st.global.f32 [%rd43], %f8;
add.s64 %rd44, %rd42, %rd41;
ld.global.f32 %f9, [%rd44];
fma.rn.ftz.f32 %f10, %f1, %f9, %f2;
add.s64 %rd45, %rd43, %rd41;
st.global.f32 [%rd45], %f10;
add.s64 %rd46, %rd44, %rd41;
ld.global.f32 %f11, [%rd46];
fma.rn.ftz.f32 %f12, %f1, %f11, %f2;
add.s64 %rd47, %rd45, %rd41;
st.global.f32 [%rd47], %f12;
add.s64 %rd52, %rd41, %rd52;
setp.lt.s64 %p7, %rd52, %rd23;
@%p7 bra $L__BB0_9;
$L__BB0_10:
ret;
}

.entry _Z13convert_unaryI6__halffEvPKvPT0_llllll(
.param .u64 .ptr .align 1 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_0,
.param .u64 .ptr .align 1 _Z13convert_unaryI6__halffEvPKvPT0_llllll_param_1,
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
.reg .b32 %r<11>;
.reg .b32 %f<2>;
.reg .b64 %rd<36>;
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
setp.ne.s64 %p2, %rd19, 0;
@%p2 bra $L__BB50_3;
cvt.u32.u64 %r5, %rd13;
cvt.u32.u64 %r6, %rd2;
div.u32 %r7, %r6, %r5;
mul.lo.s32 %r8, %r7, %r5;
sub.s32 %r9, %r6, %r8;
cvt.u64.u32 %rd34, %r7;
cvt.u64.u32 %rd35, %r9;
bra.uni $L__BB50_4;
$L__BB50_3:
div.s64 %rd34, %rd2, %rd13;
mul.lo.s64 %rd20, %rd34, %rd13;
sub.s64 %rd35, %rd2, %rd20;
$L__BB50_4:
mov.u32 %r10, %ctaid.y;
cvt.u64.u32 %rd21, %r10;
mad.lo.s64 %rd22, %rd14, %rd21, %rd1;
mad.lo.s64 %rd23, %rd35, %rd15, %rd22;
mad.lo.s64 %rd24, %rd34, %rd16, %rd23;
mad.lo.s64 %rd25, %rd34, %rd13, %rd35;
mad.lo.s64 %rd26, %rd25, %rd12, %rd21;
mad.lo.s64 %rd27, %rd26, %rd11, %rd1;
cvta.to.global.u64 %rd28, %rd9;
shl.b64 %rd29, %rd24, 1;
add.s64 %rd30, %rd28, %rd29;
ld.global.nc.u16 %rs1, [%rd30];
{ cvt.f32.f16 %f1, %rs1;}
cvta.to.global.u64 %rd31, %rd10;
shl.b64 %rd32, %rd27, 2;
add.s64 %rd33, %rd31, %rd32;
st.global.f32 [%rd33], %f1;
$L__BB50_5:
ret;
}

.entry _Z13convert_unaryIf6__halfEvPKvPT0_llllll(
.param .u64 .ptr .align 1 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_0,
.param .u64 .ptr .align 1 _Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_1,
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
.reg .b32 %r<11>;
.reg .b32 %f<2>;
.reg .b64 %rd<36>;
ld.param.u64 %rd9, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_0];
ld.param.u64 %rd10, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_1];
)PTX"
R"PTX(ld.param.u64 %rd11, [_Z13convert_unaryIf6__halfEvPKvPT0_llllll_param_2];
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
setp.ne.s64 %p2, %rd19, 0;
@%p2 bra $L__BB36_3;
cvt.u32.u64 %r5, %rd13;
cvt.u32.u64 %r6, %rd2;
div.u32 %r7, %r6, %r5;
mul.lo.s32 %r8, %r7, %r5;
sub.s32 %r9, %r6, %r8;
cvt.u64.u32 %rd34, %r7;
cvt.u64.u32 %rd35, %r9;
bra.uni $L__BB36_4;
$L__BB36_3:
div.s64 %rd34, %rd2, %rd13;
mul.lo.s64 %rd20, %rd34, %rd13;
sub.s64 %rd35, %rd2, %rd20;
$L__BB36_4:
mov.u32 %r10, %ctaid.y;
cvt.u64.u32 %rd21, %r10;
mad.lo.s64 %rd22, %rd14, %rd21, %rd1;
mad.lo.s64 %rd23, %rd35, %rd15, %rd22;
mad.lo.s64 %rd24, %rd34, %rd16, %rd23;
mad.lo.s64 %rd25, %rd34, %rd13, %rd35;
mad.lo.s64 %rd26, %rd25, %rd12, %rd21;
mad.lo.s64 %rd27, %rd26, %rd11, %rd1;
cvta.to.global.u64 %rd28, %rd9;
shl.b64 %rd29, %rd24, 2;
add.s64 %rd30, %rd28, %rd29;
ld.global.nc.f32 %f1, [%rd30];
{ cvt.rn.f16.f32 %rs1, %f1;}
cvta.to.global.u64 %rd31, %rd10;
shl.b64 %rd32, %rd27, 1;
add.s64 %rd33, %rd31, %rd32;
st.global.u16 [%rd33], %rs1;
$L__BB36_5:
ret;
}
)PTX"
