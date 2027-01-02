R"PTX(.version 9.0
.target sm_86
.address_size 64
.extern .shared .align 16 .b8 s_sum[];
.extern .shared .align 16 .b8 data_mmv[];

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_(
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_1,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5,
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10[12],
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22
)
{
.reg .pred %p<14>;
.reg .f32 %f<7>;
.reg .b32 %r<76>;
.reg .b64 %rd<39>;
ld.param.u64 %rd5, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0];
ld.param.u64 %rd6, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2];
ld.param.u32 %r12, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11];
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12];
ld.param.u32 %r27, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+8];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+4];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+8];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+4];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+4];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+8];
ld.param.u32 %r14, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+4];
ld.param.u32 %r13, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+8];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+4];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6];
mov.u32 %r41, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r42, %tid.x;
mad.lo.s32 %r75, %r1, %r41, %r42;
mov.u32 %r43, %ctaid.y;
mov.u32 %r44, %ntid.y;
mov.u32 %r45, %tid.y;
mad.lo.s32 %r3, %r44, %r43, %r45;
mov.u32 %r46, %ctaid.z;
mov.u32 %r47, %ntid.z;
mov.u32 %r48, %tid.z;
mad.lo.s32 %r49, %r47, %r46, %r48;
mul.hi.u32 %r50, %r49, %r40;
add.s32 %r51, %r50, %r49;
shr.u32 %r4, %r51, %r39;
mul.lo.s32 %r52, %r4, %r38;
sub.s32 %r5, %r49, %r52;
setp.ge.u32 %p2, %r75, %r12;
setp.ge.u32 %p3, %r3, %r36;
or.pred %p4, %p2, %p3;
setp.ge.u32 %p5, %r4, %r37;
or.pred %p6, %p4, %p5;
setp.ge.u32 %p7, %r5, %r38;
or.pred %p8, %p6, %p7;
@%p8 bra $L__BB13_6;
cvta.to.global.u64 %rd8, %rd5;
mul.hi.u32 %r53, %r3, %r16;
add.s32 %r54, %r53, %r3;
shr.u32 %r55, %r54, %r17;
mul.lo.s32 %r56, %r55, %r18;
sub.s32 %r57, %r3, %r56;
mul.hi.u32 %r58, %r4, %r19;
add.s32 %r59, %r58, %r4;
shr.u32 %r60, %r59, %r20;
mul.lo.s32 %r61, %r60, %r21;
sub.s32 %r62, %r4, %r61;
mul.hi.u32 %r63, %r5, %r22;
add.s32 %r64, %r63, %r5;
shr.u32 %r65, %r64, %r23;
mul.lo.s32 %r66, %r65, %r24;
sub.s32 %r67, %r5, %r66;
mul.wide.u32 %rd9, %r5, %r31;
mul.wide.u32 %rd10, %r4, %r30;
mul.wide.u32 %rd11, %r29, %r3;
add.s64 %rd12, %rd10, %rd11;
add.s64 %rd13, %rd12, %rd9;
mul.wide.u32 %rd14, %r67, %r35;
mul.wide.u32 %rd15, %r62, %r34;
mul.wide.u32 %rd16, %r57, %r33;
mul.wide.u32 %rd17, %r5, %r27;
mul.wide.u32 %rd18, %r4, %r26;
mul.wide.u32 %rd19, %r25, %r3;
shl.b64 %rd20, %rd13, 2;
add.s64 %rd21, %rd8, %rd20;
add.s64 %rd22, %rd5, %rd20;
setp.eq.s64 %p9, %rd5, 0;
selp.b64 %rd1, 0, %rd21, %p9;
mov.u32 %r68, %nctaid.x;
mul.lo.s32 %r6, %r1, %r68;
setp.eq.s64 %p10, %rd22, 0;
or.pred %p1, %p9, %p10;
cvt.u64.u32 %rd2, %r32;
add.s64 %rd23, %rd15, %rd16;
add.s64 %rd3, %rd23, %rd14;
add.s64 %rd24, %rd18, %rd19;
add.s64 %rd4, %rd24, %rd17;
cvta.to.global.u64 %rd31, %rd7;
cvta.to.global.u64 %rd36, %rd6;
$L__BB13_2:
@%p1 bra $L__BB13_4;
bra.uni $L__BB13_3;
$L__BB13_4:
mov.f32 %f6, 0f00000000;
bra.uni $L__BB13_5;
$L__BB13_3:
mul.wide.u32 %rd25, %r75, %r28;
shl.b64 %rd26, %rd25, 2;
add.s64 %rd27, %rd1, %rd26;
ld.global.f32 %f6, [%rd27];
$L__BB13_5:
mul.hi.u32 %r69, %r75, %r13;
add.s32 %r70, %r69, %r75;
shr.u32 %r71, %r70, %r14;
mul.lo.s32 %r72, %r71, %r15;
sub.s32 %r73, %r75, %r72;
cvt.u64.u32 %rd28, %r73;
mul.lo.s64 %rd29, %rd28, %rd2;
add.s64 %rd30, %rd3, %rd29;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f4, [%rd33];
add.ftz.f32 %f5, %f6, %f4;
cvt.u64.u32 %rd34, %r75;
add.s64 %rd35, %rd4, %rd34;
shl.b64 %rd37, %rd35, 2;
add.s64 %rd38, %rd36, %rd37;
st.global.f32 [%rd38], %f5;
sub.s32 %r74, %r12, %r75;
setp.gt.u32 %p11, %r74, %r6;
add.s32 %r75, %r75, %r6;
setp.lt.u32 %p12, %r75, %r12;
and.pred %p13, %p11, %p12;
@%p13 bra $L__BB13_2;
$L__BB13_6:
ret;
}

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_(
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_1,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5,
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9[12],
.param .align 4 .b8 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10[12],
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20,
.param .u32 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21,
.param .u64 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22
)
{
.reg .pred %p<14>;
.reg .f32 %f<7>;
.reg .b32 %r<76>;
.reg .b64 %rd<39>;
ld.param.u64 %rd5, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0];
ld.param.u64 %rd6, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2];
ld.param.u32 %r12, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3];
ld.param.u32 %r36, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11];
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12];
ld.param.u32 %r27, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16];
ld.param.u32 %r31, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+8];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+4];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+8];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+4];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+4];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+8];
ld.param.u32 %r14, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+4];
ld.param.u32 %r13, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+8];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+4];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6];
mov.u32 %r41, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r42, %tid.x;
mad.lo.s32 %r75, %r1, %r41, %r42;
mov.u32 %r43, %ctaid.y;
mov.u32 %r44, %ntid.y;
mov.u32 %r45, %tid.y;
mad.lo.s32 %r3, %r44, %r43, %r45;
mov.u32 %r46, %ctaid.z;
mov.u32 %r47, %ntid.z;
mov.u32 %r48, %tid.z;
mad.lo.s32 %r49, %r47, %r46, %r48;
mul.hi.u32 %r50, %r49, %r40;
add.s32 %r51, %r50, %r49;
shr.u32 %r4, %r51, %r39;
mul.lo.s32 %r52, %r4, %r38;
sub.s32 %r5, %r49, %r52;
setp.ge.u32 %p2, %r75, %r12;
setp.ge.u32 %p3, %r3, %r36;
or.pred %p4, %p2, %p3;
setp.ge.u32 %p5, %r4, %r37;
or.pred %p6, %p4, %p5;
setp.ge.u32 %p7, %r5, %r38;
or.pred %p8, %p6, %p7;
@%p8 bra $L__BB37_6;
cvta.to.global.u64 %rd8, %rd5;
mul.hi.u32 %r53, %r3, %r16;
add.s32 %r54, %r53, %r3;
shr.u32 %r55, %r54, %r17;
mul.lo.s32 %r56, %r55, %r18;
sub.s32 %r57, %r3, %r56;
mul.hi.u32 %r58, %r4, %r19;
add.s32 %r59, %r58, %r4;
shr.u32 %r60, %r59, %r20;
mul.lo.s32 %r61, %r60, %r21;
sub.s32 %r62, %r4, %r61;
mul.hi.u32 %r63, %r5, %r22;
add.s32 %r64, %r63, %r5;
shr.u32 %r65, %r64, %r23;
mul.lo.s32 %r66, %r65, %r24;
sub.s32 %r67, %r5, %r66;
mul.wide.u32 %rd9, %r5, %r31;
mul.wide.u32 %rd10, %r4, %r30;
mul.wide.u32 %rd11, %r29, %r3;
add.s64 %rd12, %rd10, %rd11;
add.s64 %rd13, %rd12, %rd9;
mul.wide.u32 %rd14, %r67, %r35;
mul.wide.u32 %rd15, %r62, %r34;
mul.wide.u32 %rd16, %r57, %r33;
mul.wide.u32 %rd17, %r5, %r27;
mul.wide.u32 %rd18, %r4, %r26;
mul.wide.u32 %rd19, %r25, %r3;
shl.b64 %rd20, %rd13, 2;
add.s64 %rd21, %rd8, %rd20;
add.s64 %rd22, %rd5, %rd20;
setp.eq.s64 %p9, %rd5, 0;
selp.b64 %rd1, 0, %rd21, %p9;
mov.u32 %r68, %nctaid.x;
mul.lo.s32 %r6, %r1, %r68;
setp.eq.s64 %p10, %rd22, 0;
or.pred %p1, %p9, %p10;
cvt.u64.u32 %rd2, %r32;
add.s64 %rd23, %rd15, %rd16;
add.s64 %rd3, %rd23, %rd14;
add.s64 %rd24, %rd18, %rd19;
add.s64 %rd4, %rd24, %rd17;
cvta.to.global.u64 %rd31, %rd7;
cvta.to.global.u64 %rd36, %rd6;
$L__BB37_2:
@%p1 bra $L__BB37_4;
bra.uni $L__BB37_3;
$L__BB37_4:
mov.f32 %f6, 0f00000000;
bra.uni $L__BB37_5;
$L__BB37_3:
mul.wide.u32 %rd25, %r75, %r28;
shl.b64 %rd26, %rd25, 2;
add.s64 %rd27, %rd1, %rd26;
ld.global.f32 %f6, [%rd27];
$L__BB37_5:
mul.hi.u32 %r69, %r75, %r13;
add.s32 %r70, %r69, %r75;
shr.u32 %r71, %r70, %r14;
mul.lo.s32 %r72, %r71, %r15;
sub.s32 %r73, %r75, %r72;
cvt.u64.u32 %rd28, %r73;
mul.lo.s64 %rd29, %rd28, %rd2;
add.s64 %rd30, %rd3, %rd29;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f4, [%rd33];
mul.ftz.f32 %f5, %f6, %f4;
cvt.u64.u32 %rd34, %r75;
add.s64 %rd35, %rd4, %rd34;
shl.b64 %rd37, %rd35, 2;
add.s64 %rd38, %rd36, %rd37;
st.global.f32 [%rd38], %f5;
sub.s32 %r74, %r12, %r75;
setp.gt.u32 %p11, %r74, %r6;
add.s32 %r75, %r75, %r6;
setp.lt.u32 %p12, %r75, %r12;
and.pred %p13, %p11, %p12;
@%p13 bra $L__BB37_2;
$L__BB37_6:
ret;
}

.entry _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll(
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_0,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_1,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_2,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_3,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_4,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_5,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_6,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_7,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_8
)
.maxntid 256, 1, 1
{
.reg .pred %p<17>;
.reg .b32 %r<29>;
.reg .b64 %rd<169>;
ld.param.u64 %rd78, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_0];
ld.param.u64 %rd79, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_1];
ld.param.u64 %rd75, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_2];
ld.param.u64 %rd76, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_3];
ld.param.u64 %rd77, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_6];
ld.param.u64 %rd80, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_7];
ld.param.u64 %rd81, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_8];
cvta.to.global.u64 %rd1, %rd78;
cvta.to.global.u64 %rd2, %rd79;
mul.lo.s64 %rd82, %rd80, %rd77;
mul.lo.s64 %rd3, %rd82, %rd81;
mov.u32 %r1, %ctaid.x;
cvt.u64.u32 %rd4, %r1;
mov.u32 %r2, %ntid.x;
cvt.u64.u32 %rd5, %r2;
mul.wide.u32 %rd83, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd6, %r3;
add.s64 %rd158, %rd83, %rd6;
setp.ge.s64 %p1, %rd158, %rd3;
@%p1 bra $L__BB22_40;
mov.u32 %r4, %nctaid.x;
cvt.u64.u32 %rd8, %r4;
mul.lo.s64 %rd9, %rd5, %rd8;
sub.s64 %rd10, %rd77, %rd76;
add.s64 %rd84, %rd3, %rd9;
add.s64 %rd85, %rd8, %rd4;
mul.lo.s64 %rd86, %rd85, %rd5;
add.s64 %rd87, %rd86, %rd6;
not.b64 %rd88, %rd87;
add.s64 %rd11, %rd84, %rd88;
or.b64 %rd89, %rd11, %rd9;
and.b64 %rd90, %rd89, -4294967296;
setp.eq.s64 %p2, %rd90, 0;
@%p2 bra $L__BB22_3;
div.u64 %rd151, %rd11, %rd9;
bra.uni $L__BB22_4;
$L__BB22_3:
cvt.u32.u64 %r5, %rd9;
cvt.u32.u64 %r6, %rd11;
div.u32 %r7, %r6, %r5;
cvt.u64.u32 %rd151, %r7;
$L__BB22_4:
add.s64 %rd91, %rd151, 1;
and.b64 %rd155, %rd91, 3;
setp.eq.s64 %p3, %rd155, 0;
@%p3 bra $L__BB22_13;
cvta.to.global.u64 %rd92, %rd75;
shl.b64 %rd93, %rd158, 2;
add.s64 %rd153, %rd92, %rd93;
shl.b64 %rd17, %rd9, 2;
sub.s64 %rd94, %rd76, %rd77;
shl.b64 %rd18, %rd94, 2;
add.s64 %rd152, %rd1, %rd93;
neg.s64 %rd20, %rd77;
cvt.u32.u64 %r8, %rd77;
$L__BB22_6:
.pragma "nounroll";
or.b64 %rd95, %rd158, %rd77;
and.b64 %rd96, %rd95, -4294967296;
setp.eq.s64 %p4, %rd96, 0;
@%p4 bra $L__BB22_8;
div.s64 %rd156, %rd158, %rd77;
bra.uni $L__BB22_9;
$L__BB22_8:
cvt.u32.u64 %r9, %rd158;
div.u32 %r10, %r9, %r8;
cvt.u64.u32 %rd156, %r10;
$L__BB22_9:
mul.lo.s64 %rd97, %rd20, %rd156;
add.s64 %rd98, %rd158, %rd97;
setp.lt.s64 %p5, %rd98, %rd76;
@%p5 bra $L__BB22_11;
bra.uni $L__BB22_10;
$L__BB22_11:
mul.lo.s64 %rd105, %rd18, %rd156;
add.s64 %rd157, %rd152, %rd105;
bra.uni $L__BB22_12;
$L__BB22_10:
mul.lo.s64 %rd99, %rd156, %rd10;
sub.s64 %rd100, %rd99, %rd76;
mul.lo.s64 %rd101, %rd156, %rd77;
sub.s64 %rd102, %rd158, %rd101;
add.s64 %rd103, %rd100, %rd102;
shl.b64 %rd104, %rd103, 2;
add.s64 %rd157, %rd2, %rd104;
$L__BB22_12:
ld.global.u32 %r11, [%rd157];
st.global.u32 [%rd153], %r11;
add.s64 %rd158, %rd158, %rd9;
add.s64 %rd153, %rd153, %rd17;
add.s64 %rd152, %rd152, %rd17;
add.s64 %rd155, %rd155, -1;
setp.ne.s64 %p6, %rd155, 0;
@%p6 bra $L__BB22_6;
$L__BB22_13:
setp.lt.u64 %p7, %rd151, 3;
@%p7 bra $L__BB22_40;
cvta.to.global.u64 %rd106, %rd75;
shl.b64 %rd107, %rd158, 2;
add.s64 %rd160, %rd106, %rd107;
shl.b64 %rd37, %rd9, 2;
cvt.u32.u64 %r13, %rd77;
$L__BB22_15:
or.b64 %rd110, %rd158, %rd77;
and.b64 %rd111, %rd110, -4294967296;
setp.eq.s64 %p8, %rd111, 0;
@%p8 bra $L__BB22_17;
div.s64 %rd161, %rd158, %rd77;
bra.uni $L__BB22_18;
$L__BB22_17:
cvt.u32.u64 %r14, %rd158;
div.u32 %r15, %r14, %r13;
cvt.u64.u32 %rd161, %r15;
$L__BB22_18:
mul.lo.s64 %rd112, %rd161, %rd77;
sub.s64 %rd43, %rd158, %rd112;
setp.lt.s64 %p9, %rd43, %rd76;
@%p9 bra $L__BB22_20;
bra.uni $L__BB22_19;
$L__BB22_20:
mul.lo.s64 %rd117, %rd161, %rd76;
add.s64 %rd118, %rd43, %rd117;
shl.b64 %rd119, %rd118, 2;
add.s64 %rd162, %rd1, %rd119;
bra.uni $L__BB22_21;
$L__BB22_19:
mul.lo.s64 %rd113, %rd161, %rd10;
sub.s64 %rd114, %rd113, %rd76;
add.s64 %rd115, %rd114, %rd43;
shl.b64 %rd116, %rd115, 2;
add.s64 %rd162, %rd2, %rd116;
$L__BB22_21:
ld.global.u32 %r16, [%rd162];
st.global.u32 [%rd160], %r16;
add.s64 %rd47, %rd158, %rd9;
or.b64 %rd120, %rd47, %rd77;
and.b64 %rd121, %rd120, -4294967296;
setp.eq.s64 %p10, %rd121, 0;
@%p10 bra $L__BB22_23;
div.s64 %rd163, %rd47, %rd77;
bra.uni $L__BB22_24;
$L__BB22_23:
cvt.u32.u64 %r18, %rd47;
div.u32 %r19, %r18, %r13;
cvt.u64.u32 %rd163, %r19;
$L__BB22_24:
mul.lo.s64 %rd122, %rd163, %rd77;
sub.s64 %rd51, %rd47, %rd122;
setp.lt.s64 %p11, %rd51, %rd76;
@%p11 bra $L__BB22_26;
bra.uni $L__BB22_25;
$L__BB22_26:
mul.lo.s64 %rd127, %rd163, %rd76;
add.s64 %rd128, %rd51, %rd127;
shl.b64 %rd129, %rd128, 2;
add.s64 %rd164, %rd1, %rd129;
bra.uni $L__BB22_27;
$L__BB22_25:
mul.lo.s64 %rd123, %rd163, %rd10;
sub.s64 %rd124, %rd123, %rd76;
add.s64 %rd125, %rd124, %rd51;
shl.b64 %rd126, %rd125, 2;
add.s64 %rd164, %rd2, %rd126;
$L__BB22_27:
ld.global.u32 %r20, [%rd164];
add.s64 %rd55, %rd160, %rd37;
st.global.u32 [%rd55], %r20;
add.s64 %rd56, %rd47, %rd9;
or.b64 %rd130, %rd56, %rd77;
and.b64 %rd131, %rd130, -4294967296;
setp.eq.s64 %p12, %rd131, 0;
@%p12 bra $L__BB22_29;
div.s64 %rd165, %rd56, %rd77;
bra.uni $L__BB22_30;
$L__BB22_29:
cvt.u32.u64 %r22, %rd56;
div.u32 %r23, %r22, %r13;
cvt.u64.u32 %rd165, %r23;
$L__BB22_30:
mul.lo.s64 %rd132, %rd165, %rd77;
sub.s64 %rd60, %rd56, %rd132;
setp.lt.s64 %p13, %rd60, %rd76;
@%p13 bra $L__BB22_32;
bra.uni $L__BB22_31;
$L__BB22_32:
mul.lo.s64 %rd137, %rd165, %rd76;
add.s64 %rd138, %rd60, %rd137;
shl.b64 %rd139, %rd138, 2;
add.s64 %rd166, %rd1, %rd139;
bra.uni $L__BB22_33;
$L__BB22_31:
mul.lo.s64 %rd133, %rd165, %rd10;
sub.s64 %rd134, %rd133, %rd76;
add.s64 %rd135, %rd134, %rd60;
shl.b64 %rd136, %rd135, 2;
add.s64 %rd166, %rd2, %rd136;
$L__BB22_33:
ld.global.u32 %r24, [%rd166];
add.s64 %rd64, %rd55, %rd37;
st.global.u32 [%rd64], %r24;
add.s64 %rd65, %rd56, %rd9;
or.b64 %rd140, %rd65, %rd77;
and.b64 %rd141, %rd140, -4294967296;
setp.eq.s64 %p14, %rd141, 0;
@%p14 bra $L__BB22_35;
div.s64 %rd167, %rd65, %rd77;
bra.uni $L__BB22_36;
$L__BB22_35:
cvt.u32.u64 %r26, %rd65;
div.u32 %r27, %r26, %r13;
cvt.u64.u32 %rd167, %r27;
$L__BB22_36:
mul.lo.s64 %rd142, %rd167, %rd77;
sub.s64 %rd69, %rd65, %rd142;
setp.lt.s64 %p15, %rd69, %rd76;
@%p15 bra $L__BB22_38;
bra.uni $L__BB22_37;
$L__BB22_38:
mul.lo.s64 %rd147, %rd167, %rd76;
add.s64 %rd148, %rd69, %rd147;
shl.b64 %rd149, %rd148, 2;
add.s64 %rd168, %rd1, %rd149;
bra.uni $L__BB22_39;
$L__BB22_37:
mul.lo.s64 %rd143, %rd167, %rd10;
sub.s64 %rd144, %rd143, %rd76;
add.s64 %rd145, %rd144, %rd69;
shl.b64 %rd146, %rd145, 2;
add.s64 %rd168, %rd2, %rd146;
$L__BB22_39:
ld.global.u32 %r28, [%rd168];
add.s64 %rd150, %rd64, %rd37;
add.s64 %rd160, %rd150, %rd37;
st.global.u32 [%rd150], %r28;
add.s64 %rd158, %rd65, %rd9;
setp.lt.s64 %p16, %rd158, %rd3;
@%p16 bra $L__BB22_15;
$L__BB22_40:
ret;
}

.entry _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll(
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_0,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_1,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_2,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_3,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_4,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_5,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_6,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_7,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_8,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_9,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_10,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_11,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_12,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_13,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_14,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_15,
.param .u64 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_16
)
{
.reg .pred %p<8>;
.reg .f32 %f<2>;
.reg .b32 %r<22>;
.reg .b64 %rd<91>;
ld.param.u64 %rd29, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_0];
ld.param.u64 %rd30, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_1];
ld.param.u64 %rd45, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_2];
ld.param.u64 %rd31, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_3];
ld.param.u64 %rd32, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_4];
ld.param.u64 %rd33, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_5];
ld.param.u64 %rd34, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_6];
ld.param.u64 %rd35, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_7];
ld.param.u64 %rd36, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_8];
ld.param.u64 %rd37, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_9];
ld.param.u64 %rd38, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_10];
ld.param.u64 %rd39, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_11];
ld.param.u64 %rd40, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_12];
ld.param.u64 %rd41, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_13];
ld.param.u64 %rd42, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_14];
ld.param.u64 %rd43, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_15];
ld.param.u64 %rd44, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_16];
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd46, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd47, %r3;
add.s64 %rd1, %rd46, %rd47;
setp.ge.s64 %p1, %rd1, %rd45;
@%p1 bra $L__BB23_20;
mul.lo.s64 %rd2, %rd32, %rd31;
mul.lo.s64 %rd3, %rd2, %rd33;
or.b64 %rd48, %rd1, %rd3;
and.b64 %rd49, %rd48, -4294967296;
setp.eq.s64 %p2, %rd49, 0;
@%p2 bra $L__BB23_3;
div.s64 %rd85, %rd1, %rd3;
bra.uni $L__BB23_4;
$L__BB23_3:
cvt.u32.u64 %r4, %rd3;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
cvt.u64.u32 %rd85, %r6;
$L__BB23_4:
mul.lo.s64 %rd50, %rd3, %rd85;
sub.s64 %rd7, %rd1, %rd50;
or.b64 %rd51, %rd7, %rd2;
and.b64 %rd52, %rd51, -4294967296;
setp.eq.s64 %p3, %rd52, 0;
@%p3 bra $L__BB23_6;
div.s64 %rd86, %rd7, %rd2;
bra.uni $L__BB23_7;
$L__BB23_6:
cvt.u32.u64 %r7, %rd2;
cvt.u32.u64 %r8, %rd7;
div.u32 %r9, %r8, %r7;
cvt.u64.u32 %rd86, %r9;
$L__BB23_7:
mul.lo.s64 %rd53, %rd2, %rd86;
sub.s64 %rd11, %rd7, %rd53;
or.b64 %rd54, %rd11, %rd31;
and.b64 %rd55, %rd54, -4294967296;
setp.eq.s64 %p4, %rd55, 0;
@%p4 bra $L__BB23_9;
div.s64 %rd87, %rd11, %rd31;
bra.uni $L__BB23_10;
$L__BB23_9:
cvt.u32.u64 %r10, %rd31;
cvt.u32.u64 %r11, %rd11;
div.u32 %r12, %r11, %r10;
cvt.u64.u32 %rd87, %r12;
$L__BB23_10:
mul.lo.s64 %rd56, %rd87, %rd31;
sub.s64 %rd57, %rd11, %rd56;
mul.lo.s64 %rd58, %rd57, %rd34;
mul.lo.s64 %rd59, %rd85, %rd37;
mul.lo.s64 %rd60, %rd86, %rd36;
add.s64 %rd61, %rd60, %rd59;
mul.lo.s64 %rd62, %rd87, %rd35;
add.s64 %rd63, %rd61, %rd62;
add.s64 %rd15, %rd63, %rd58;
mul.lo.s64 %rd16, %rd39, %rd38;
mul.lo.s64 %rd17, %rd16, %rd40;
or.b64 %rd64, %rd1, %rd17;
and.b64 %rd65, %rd64, -4294967296;
setp.eq.s64 %p5, %rd65, 0;
@%p5 bra $L__BB23_12;
div.s64 %rd88, %rd1, %rd17;
bra.uni $L__BB23_13;
$L__BB23_12:
cvt.u32.u64 %r13, %rd17;
cvt.u32.u64 %r14, %rd1;
div.u32 %r15, %r14, %r13;
cvt.u64.u32 %rd88, %r15;
$L__BB23_13:
mul.lo.s64 %rd66, %rd17, %rd88;
sub.s64 %rd21, %rd1, %rd66;
or.b64 %rd67, %rd21, %rd16;
and.b64 %rd68, %rd67, -4294967296;
setp.eq.s64 %p6, %rd68, 0;
@%p6 bra $L__BB23_15;
div.s64 %rd89, %rd21, %rd16;
bra.uni $L__BB23_16;
$L__BB23_15:
cvt.u32.u64 %r16, %rd16;
cvt.u32.u64 %r17, %rd21;
div.u32 %r18, %r17, %r16;
cvt.u64.u32 %rd89, %r18;
$L__BB23_16:
mul.lo.s64 %rd69, %rd16, %rd89;
sub.s64 %rd25, %rd21, %rd69;
or.b64 %rd70, %rd25, %rd38;
and.b64 %rd71, %rd70, -4294967296;
setp.eq.s64 %p7, %rd71, 0;
@%p7 bra $L__BB23_18;
div.s64 %rd90, %rd25, %rd38;
bra.uni $L__BB23_19;
$L__BB23_18:
cvt.u32.u64 %r19, %rd38;
cvt.u32.u64 %r20, %rd25;
div.u32 %r21, %r20, %r19;
cvt.u64.u32 %rd90, %r21;
$L__BB23_19:
mul.lo.s64 %rd72, %rd90, %rd38;
sub.s64 %rd73, %rd25, %rd72;
mul.lo.s64 %rd74, %rd73, %rd41;
mul.lo.s64 %rd75, %rd88, %rd44;
mul.lo.s64 %rd76, %rd89, %rd43;
add.s64 %rd77, %rd76, %rd75;
mul.lo.s64 %rd78, %rd90, %rd42;
add.s64 %rd79, %rd77, %rd78;
add.s64 %rd80, %rd79, %rd74;
cvta.to.global.u64 %rd81, %rd30;
add.s64 %rd82, %rd81, %rd80;
cvta.to.global.u64 %rd83, %rd29;
add.s64 %rd84, %rd83, %rd15;
ld.global.f32 %f1, [%rd84];
st.global.f32 [%rd82], %f1;
$L__BB23_20:
ret;
}

.entry _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii(
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_0,
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_1,
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_3[80],
.param .u64 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_4,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6[12],
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_7,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_8,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_10[12],
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_11,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_12,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_14[12],
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_15,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_16,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_17,
.param .u32 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_18
)
{
.reg .pred %p<22>;
.reg .f32 %f<88>;
.reg .b32 %r<106>;
.reg .b64 %rd<73>;
ld.param.u64 %rd27, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_0];
ld.param.u64 %rd28, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_1];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_4];
ld.param.u32 %r20, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_5];
ld.param.u32 %r24, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_7];
ld.param.u32 %r25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_9];
ld.param.u32 %r29, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_11];
ld.param.u32 %r30, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_12];
ld.param.u32 %r31, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_13];
ld.param.u32 %r35, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_15];
ld.param.u32 %r36, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_16];
ld.param.u32 %r37, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_18];
ld.param.u32 %r33, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_14+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_14];
ld.param.u32 %r27, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_10+4];
ld.param.u32 %r26, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_10];
ld.param.u32 %r23, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6+8];
ld.param.u32 %r22, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6+4];
ld.param.u32 %r21, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6];
cvta.to.global.u64 %rd1, %rd28;
cvta.to.global.u64 %rd2, %rd27;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.z;
setp.eq.s64 %p1, %rd25, 0;
@%p1 bra $L__BB31_2;
cvta.to.global.u64 %rd29, %rd25;
selp.b32 %r39, 0, %r4, %p1;
mad.lo.s32 %r40, %r39, %r38, %r2;
mul.wide.u32 %rd30, %r40, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.nc.u32 %r100, [%rd31];
mul.hi.u32 %r41, %r2, %r21;
add.s32 %r42, %r41, %r2;
shr.u32 %r43, %r42, %r22;
mul.lo.s32 %r44, %r43, %r23;
sub.s32 %r101, %r2, %r44;
bra.uni $L__BB31_3;
$L__BB31_2:
mul.hi.u32 %r45, %r2, %r26;
add.s32 %r46, %r45, %r2;
shr.u32 %r100, %r46, %r27;
mov.u32 %r101, %r2;
$L__BB31_3:
selp.b32 %r47, %r4, 0, %p1;
mul.hi.u32 %r48, %r47, %r32;
add.s32 %r49, %r48, %r47;
shr.u32 %r50, %r49, %r33;
cvt.s64.s32 %rd3, %r50;
cvt.s64.s32 %rd4, %r35;
cvt.s64.s32 %rd5, %r100;
cvt.s64.s32 %rd6, %r29;
cvt.s64.s32 %rd7, %r1;
cvt.s64.s32 %rd8, %r24;
cvt.s64.s32 %rd9, %r47;
cvt.s64.s32 %rd10, %r36;
cvt.s64.s32 %rd11, %r101;
cvt.s64.s32 %rd12, %r30;
shl.b32 %r51, %r3, 2;
mov.u32 %r52, data_mmv;
add.s32 %r10, %r52, %r51;
setp.gt.s32 %p3, %r3, 31;
@%p3 bra $L__BB31_5;
mov.u32 %r53, 0;
st.shared.u32 [%r10], %r53;
$L__BB31_5:
bar.sync 0;
setp.ge.s32 %p4, %r3, %r20;
mov.f32 %f86, 0f00000000;
@%p4 bra $L__BB31_12;
not.b32 %r54, %r3;
add.s32 %r11, %r54, %r20;
shr.u32 %r55, %r11, 8;
add.s32 %r56, %r55, 1;
and.b32 %r103, %r56, 3;
setp.eq.s32 %p5, %r103, 0;
mov.f32 %f86, 0f00000000;
mov.u32 %r104, %r3;
@%p5 bra $L__BB31_9;
mul.wide.s32 %rd32, %r3, 2;
mul.lo.s64 %rd33, %rd11, %rd12;
add.s64 %rd34, %rd32, %rd33;
mul.lo.s64 %rd35, %rd9, %rd10;
add.s64 %rd36, %rd34, %rd35;
shl.b64 %rd37, %rd36, 2;
add.s64 %rd70, %rd1, %rd37;
mul.lo.s64 %rd38, %rd5, %rd6;
add.s64 %rd39, %rd32, %rd38;
mul.lo.s64 %rd40, %rd7, %rd8;
add.s64 %rd41, %rd39, %rd40;
mul.lo.s64 %rd42, %rd3, %rd4;
add.s64 %rd43, %rd41, %rd42;
shl.b64 %rd44, %rd43, 2;
add.s64 %rd69, %rd2, %rd44;
mov.f32 %f86, 0f00000000;
mov.u32 %r104, %r3;
$L__BB31_8:
.pragma "nounroll";
ld.global.nc.v2.f32 {%f15, %f16}, [%rd69];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd70];
fma.rn.ftz.f32 %f23, %f15, %f19, %f86;
fma.rn.ftz.f32 %f86, %f16, %f20, %f23;
add.s32 %r104, %r104, 256;
add.s64 %rd70, %rd70, 2048;
add.s64 %rd69, %rd69, 2048;
add.s32 %r103, %r103, -1;
setp.ne.s32 %p6, %r103, 0;
@%p6 bra $L__BB31_8;
$L__BB31_9:
setp.lt.u32 %p7, %r11, 768;
@%p7 bra $L__BB31_12;
mul.wide.s32 %rd45, %r104, 2;
mul.lo.s64 %rd46, %rd5, %rd6;
mul.lo.s64 %rd47, %rd7, %rd8;
mul.lo.s64 %rd48, %rd3, %rd4;
add.s64 %rd49, %rd48, %rd47;
add.s64 %rd50, %rd49, %rd46;
add.s64 %rd51, %rd50, %rd45;
shl.b64 %rd52, %rd51, 2;
add.s64 %rd53, %rd2, %rd52;
add.s64 %rd72, %rd53, 4096;
mul.lo.s64 %rd54, %rd11, %rd12;
mul.lo.s64 %rd55, %rd9, %rd10;
add.s64 %rd56, %rd55, %rd54;
add.s64 %rd57, %rd56, %rd45;
shl.b64 %rd58, %rd57, 2;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd71, %rd59, 4096;
$L__BB31_11:
ld.global.nc.v2.f32 {%f24, %f25}, [%rd72+-4096];
ld.global.nc.v2.f32 {%f28, %f29}, [%rd71+-4096];
fma.rn.ftz.f32 %f32, %f24, %f28, %f86;
fma.rn.ftz.f32 %f33, %f25, %f29, %f32;
ld.global.nc.v2.f32 {%f34, %f35}, [%rd72+-2048];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd71+-2048];
fma.rn.ftz.f32 %f42, %f34, %f38, %f33;
fma.rn.ftz.f32 %f43, %f35, %f39, %f42;
ld.global.nc.v2.f32 {%f44, %f45}, [%rd72];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd71];
fma.rn.ftz.f32 %f52, %f44, %f48, %f43;
fma.rn.ftz.f32 %f53, %f45, %f49, %f52;
ld.global.nc.v2.f32 {%f54, %f55}, [%rd72+2048];
ld.global.nc.v2.f32 {%f58, %f59}, [%rd71+2048];
fma.rn.ftz.f32 %f62, %f54, %f58, %f53;
fma.rn.ftz.f32 %f86, %f55, %f59, %f62;
add.s64 %rd72, %rd72, 8192;
add.s64 %rd71, %rd71, 8192;
add.s32 %r104, %r104, 1024;
setp.lt.s32 %p8, %r104, %r20;
@%p8 bra $L__BB31_11;
$L__BB31_12:
mov.b32 %r57, %f86;
mov.u32 %r58, 31;
mov.u32 %r59, 16;
mov.u32 %r60, -1;
shfl.sync.bfly.b32 %r61|%p9, %r57, %r59, %r58, %r60;
mov.b32 %f63, %r61;
add.ftz.f32 %f64, %f86, %f63;
mov.b32 %r62, %f64;
mov.u32 %r63, 8;
shfl.sync.bfly.b32 %r64|%p10, %r62, %r63, %r58, %r60;
mov.b32 %f65, %r64;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r65, %f66;
mov.u32 %r66, 4;
shfl.sync.bfly.b32 %r67|%p11, %r65, %r66, %r58, %r60;
mov.b32 %f67, %r67;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r68, %f68;
mov.u32 %r69, 2;
shfl.sync.bfly.b32 %r70|%p12, %r68, %r69, %r58, %r60;
mov.b32 %f69, %r70;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r71, %f70;
mov.u32 %r72, 1;
shfl.sync.bfly.b32 %r73|%p13, %r71, %r72, %r58, %r60;
mov.b32 %f71, %r73;
add.ftz.f32 %f87, %f70, %f71;
and.b32 %r74, %r3, 31;
setp.ne.s32 %p14, %r74, 0;
@%p14 bra $L__BB31_14;
shr.s32 %r75, %r3, 31;
shr.u32 %r76, %r75, 27;
add.s32 %r77, %r3, %r76;
shr.s32 %r78, %r77, 5;
shl.b32 %r79, %r78, 2;
add.s32 %r81, %r52, %r79;
st.shared.f32 [%r81], %f87;
$L__BB31_14:
bar.sync 0;
@%p3 bra $L__BB31_16;
ld.shared.f32 %f72, [%r10];
mov.b32 %r82, %f72;
mov.u32 %r83, 31;
mov.u32 %r84, 16;
mov.u32 %r85, -1;
shfl.sync.bfly.b32 %r86|%p16, %r82, %r84, %r83, %r85;
mov.b32 %f73, %r86;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r87, %f74;
mov.u32 %r88, 8;
shfl.sync.bfly.b32 %r89|%p17, %r87, %r88, %r83, %r85;
mov.b32 %f75, %r89;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r90, %f76;
mov.u32 %r91, 4;
shfl.sync.bfly.b32 %r92|%p18, %r90, %r91, %r83, %r85;
mov.b32 %f77, %r92;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r93, %f78;
mov.u32 %r94, 2;
shfl.sync.bfly.b32 %r95|%p19, %r93, %r94, %r83, %r85;
mov.b32 %f79, %r95;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r96, %f80;
mov.u32 %r97, 1;
shfl.sync.bfly.b32 %r98|%p20, %r96, %r97, %r83, %r85;
mov.b32 %f81, %r98;
add.ftz.f32 %f87, %f80, %f81;
$L__BB31_16:
bar.sync 0;
setp.gt.s32 %p21, %r3, 0;
@%p21 bra $L__BB31_18;
mad.lo.s32 %r99, %r3, %r25, %r1;
cvt.s64.s32 %rd60, %r99;
mul.wide.s32 %rd61, %r31, %r2;
add.s64 %rd62, %rd61, %rd60;
cvt.s64.s32 %rd63, %r37;
mul.lo.s64 %rd64, %rd63, %rd9;
add.s64 %rd65, %rd62, %rd64;
cvta.to.global.u64 %rd66, %rd26;
shl.b64 %rd67, %rd65, 2;
add.s64 %rd68, %rd66, %rd67;
st.global.f32 [%rd68], %f87;
$L__BB31_18:
ret;
}

.entry _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_18,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_19,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_20,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_22[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_23[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_24[12],
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_25
)
{
.reg .pred %p<13>;
.reg .f32 %f<66>;
.reg .b32 %r<45>;
.reg .b64 %rd<25>;
ld.param.u64 %rd6, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
ld.param.u64 %rd7, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u32 %r16, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
ld.param.u32 %r17, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r18, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd8, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
ld.param.u64 %rd9, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
ld.param.u64 %rd10, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
ld.param.f32 %f21, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
ld.param.f32 %f22, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_25];
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r42, %ctaid.z;
setp.ge.s32 %p1, %r42, %r18;
@%p1 bra $L__BB39_11;
mov.u32 %r4, %ctaid.y;
setp.lt.s32 %p2, %r4, %r17;
mov.u32 %r5, %nctaid.z;
shr.s32 %r19, %r16, 31;
shr.u32 %r20, %r19, 30;
add.s32 %r21, %r16, %r20;
shr.s32 %r6, %r21, 2;
cvt.s64.s32 %rd1, %r2;
@%p2 bra $L__BB39_3;
bra.uni $L__BB39_2;
$L__BB39_3:
cvta.to.global.u64 %rd2, %rd6;
cvta.to.global.u64 %rd3, %rd7;
mov.u32 %r9, %nctaid.x;
mov.u32 %r10, %nctaid.y;
cvt.rn.f32.s32 %f1, %r16;
cvt.s64.s32 %rd11, %r1;
mul.lo.s64 %rd4, %rd11, %rd8;
$L__BB39_4:
cvt.s64.s32 %rd12, %r42;
mul.lo.s64 %rd13, %rd12, %rd10;
add.s64 %rd5, %rd13, %rd4;
mul.lo.s32 %r12, %r42, %r17;
mov.u32 %r44, %r4;
$L__BB39_5:
setp.ge.s32 %p4, %r2, %r6;
mov.f32 %f65, 0f00000000;
@%p4 bra $L__BB39_7;
cvt.s64.s32 %rd14, %r44;
mul.lo.s64 %rd15, %rd14, %rd9;
add.s64 %rd16, %rd5, %rd15;
shl.b64 %rd17, %rd16, 2;
add.s64 %rd18, %rd2, %rd17;
shl.b64 %rd19, %rd1, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.v4.f32 {%f61, %f62, %f63, %f64}, [%rd20];
mul.ftz.f32 %f29, %f62, %f62;
fma.rn.ftz.f32 %f30, %f61, %f61, %f29;
fma.rn.ftz.f32 %f31, %f63, %f63, %f30;
fma.rn.ftz.f32 %f32, %f64, %f64, %f31;
add.ftz.f32 %f65, %f32, 0f00000000;
$L__BB39_7:
mov.b32 %r22, %f65;
mov.u32 %r23, 31;
mov.u32 %r24, 16;
mov.u32 %r25, -1;
shfl.sync.bfly.b32 %r26|%p5, %r22, %r24, %r23, %r25;
mov.b32 %f33, %r26;
add.ftz.f32 %f34, %f65, %f33;
mov.b32 %r27, %f34;
mov.u32 %r28, 8;
shfl.sync.bfly.b32 %r29|%p6, %r27, %r28, %r23, %r25;
mov.b32 %f35, %r29;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r30, %f36;
mov.u32 %r31, 4;
shfl.sync.bfly.b32 %r32|%p7, %r30, %r31, %r23, %r25;
mov.b32 %f37, %r32;
add.ftz.f32 %f38, %f36, %f37;
mov.b32 %r33, %f38;
mov.u32 %r34, 2;
shfl.sync.bfly.b32 %r35|%p8, %r33, %r34, %r23, %r25;
mov.b32 %f39, %r35;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r36, %f40;
mov.u32 %r37, 1;
shfl.sync.bfly.b32 %r38|%p9, %r36, %r37, %r23, %r25;
mov.b32 %f41, %r38;
add.ftz.f32 %f20, %f40, %f41;
@%p4 bra $L__BB39_9;
div.approx.ftz.f32 %f42, %f20, %f1;
add.ftz.f32 %f43, %f42, %f21;
rsqrt.approx.ftz.f32 %f44, %f43;
mul.ftz.f32 %f45, %f61, %f44;
mul.ftz.f32 %f46, %f62, %f44;
mul.ftz.f32 %f47, %f63, %f44;
mul.ftz.f32 %f48, %f64, %f44;
add.s32 %r39, %r44, %r12;
mad.lo.s32 %r40, %r39, %r9, %r1;
mul.lo.s32 %r41, %r40, %r16;
mul.wide.s32 %rd21, %r41, 4;
add.s64 %rd22, %rd3, %rd21;
shl.b64 %rd23, %rd1, 4;
add.s64 %rd24, %rd22, %rd23;
mul.ftz.f32 %f49, %f48, %f22;
mul.ftz.f32 %f50, %f47, %f22;
mul.ftz.f32 %f51, %f46, %f22;
mul.ftz.f32 %f52, %f45, %f22;
st.global.v4.f32 [%rd24], {%f52, %f51, %f50, %f49};
$L__BB39_9:
add.s32 %r44, %r44, %r10;
setp.lt.s32 %p11, %r44, %r17;
@%p11 bra $L__BB39_5;
add.s32 %r42, %r42, %r5;
setp.lt.s32 %p12, %r42, %r18;
@%p12 bra $L__BB39_4;
bra.uni $L__BB39_11;
$L__BB39_2:
add.s32 %r42, %r42, %r5;
setp.lt.s32 %p3, %r42, %r18;
@%p3 bra $L__BB39_2;
$L__BB39_11:
ret;
}

.entry _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
)PTX"
R"PTX(.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_18,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_19,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_20,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_22[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_23[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_24[12],
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_25
)
{
.reg .pred %p<13>;
.reg .f32 %f<73>;
.reg .b32 %r<83>;
.reg .b64 %rd<42>;
ld.param.u64 %rd9, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
ld.param.u64 %rd10, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u32 %r22, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
ld.param.u32 %r23, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r24, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd11, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
ld.param.u64 %rd12, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
ld.param.f32 %f21, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
ld.param.u64 %rd14, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9];
ld.param.u64 %rd15, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10];
ld.param.u64 %rd16, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11];
ld.param.u64 %rd17, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12];
ld.param.u32 %r30, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+8];
ld.param.u32 %r29, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+4];
ld.param.u32 %r28, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15];
ld.param.u32 %r27, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+8];
ld.param.u32 %r26, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+4];
ld.param.u32 %r25, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14];
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r80, %ctaid.z;
setp.ge.s32 %p1, %r80, %r24;
@%p1 bra $L__BB71_11;
mov.u32 %r4, %ctaid.y;
setp.lt.s32 %p2, %r4, %r23;
mov.u32 %r5, %nctaid.z;
shr.s32 %r34, %r22, 31;
shr.u32 %r35, %r34, 30;
add.s32 %r36, %r22, %r35;
shr.s32 %r6, %r36, 2;
cvt.s64.s32 %rd1, %r2;
@%p2 bra $L__BB71_3;
bra.uni $L__BB71_2;
$L__BB71_3:
mul.hi.u32 %r37, %r1, %r25;
add.s32 %r38, %r37, %r1;
shr.u32 %r39, %r38, %r26;
mul.lo.s32 %r40, %r39, %r27;
sub.s32 %r41, %r1, %r40;
cvt.u64.u32 %rd18, %r41;
mul.lo.s64 %rd2, %rd18, %rd15;
cvta.to.global.u64 %rd3, %rd9;
cvta.to.global.u64 %rd4, %rd10;
cvta.to.global.u64 %rd5, %rd14;
mov.u32 %r9, %nctaid.x;
mov.u32 %r10, %nctaid.y;
cvt.rn.f32.s32 %f1, %r22;
cvt.s64.s32 %rd19, %r1;
mul.lo.s64 %rd6, %rd19, %rd11;
$L__BB71_4:
ld.param.u32 %r76, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+8];
ld.param.u32 %r75, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+4];
ld.param.u32 %r74, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16];
ld.param.u64 %rd41, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
cvt.s64.s32 %rd20, %r80;
mul.lo.s64 %rd21, %rd20, %rd41;
add.s64 %rd7, %rd21, %rd6;
mul.lo.s32 %r18, %r80, %r23;
mul.hi.u32 %r42, %r80, %r74;
add.s32 %r43, %r42, %r80;
shr.u32 %r44, %r43, %r75;
mul.lo.s32 %r45, %r44, %r76;
sub.s32 %r46, %r80, %r45;
cvt.u64.u32 %rd22, %r46;
mul.lo.s64 %rd8, %rd22, %rd17;
mov.u32 %r82, %r4;
$L__BB71_5:
mov.u32 %r77, %tid.x;
setp.ge.s32 %p4, %r77, %r6;
mov.f32 %f72, 0f00000000;
@%p4 bra $L__BB71_7;
cvt.s64.s32 %rd23, %r82;
mul.lo.s64 %rd24, %rd23, %rd12;
add.s64 %rd25, %rd7, %rd24;
shl.b64 %rd26, %rd25, 2;
add.s64 %rd27, %rd3, %rd26;
shl.b64 %rd28, %rd1, 4;
add.s64 %rd29, %rd27, %rd28;
ld.global.v4.f32 {%f68, %f69, %f70, %f71}, [%rd29];
mul.ftz.f32 %f28, %f69, %f69;
fma.rn.ftz.f32 %f29, %f68, %f68, %f28;
fma.rn.ftz.f32 %f30, %f70, %f70, %f29;
fma.rn.ftz.f32 %f31, %f71, %f71, %f30;
add.ftz.f32 %f72, %f31, 0f00000000;
$L__BB71_7:
mov.b32 %r47, %f72;
mov.u32 %r48, 31;
mov.u32 %r49, 16;
mov.u32 %r50, -1;
shfl.sync.bfly.b32 %r51|%p5, %r47, %r49, %r48, %r50;
mov.b32 %f32, %r51;
add.ftz.f32 %f33, %f72, %f32;
mov.b32 %r52, %f33;
mov.u32 %r53, 8;
shfl.sync.bfly.b32 %r54|%p6, %r52, %r53, %r48, %r50;
mov.b32 %f34, %r54;
add.ftz.f32 %f35, %f33, %f34;
mov.b32 %r55, %f35;
mov.u32 %r56, 4;
shfl.sync.bfly.b32 %r57|%p7, %r55, %r56, %r48, %r50;
mov.b32 %f36, %r57;
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r58, %f37;
mov.u32 %r59, 2;
shfl.sync.bfly.b32 %r60|%p8, %r58, %r59, %r48, %r50;
mov.b32 %f38, %r60;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r61, %f39;
mov.u32 %r62, 1;
shfl.sync.bfly.b32 %r63|%p9, %r61, %r62, %r48, %r50;
mov.b32 %f40, %r63;
add.ftz.f32 %f20, %f39, %f40;
@%p4 bra $L__BB71_9;
mov.u32 %r79, %ctaid.x;
ld.param.u32 %r78, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
div.approx.ftz.f32 %f41, %f20, %f1;
add.ftz.f32 %f42, %f41, %f21;
rsqrt.approx.ftz.f32 %f43, %f42;
mul.hi.u32 %r64, %r82, %r28;
add.s32 %r65, %r64, %r82;
shr.u32 %r66, %r65, %r29;
mul.lo.s32 %r67, %r66, %r30;
sub.s32 %r68, %r82, %r67;
cvt.u64.u32 %rd30, %r68;
mul.lo.s64 %rd31, %rd30, %rd16;
add.s64 %rd32, %rd31, %rd2;
add.s64 %rd33, %rd32, %rd8;
shl.b64 %rd34, %rd33, 2;
add.s64 %rd35, %rd5, %rd34;
shl.b64 %rd36, %rd1, 4;
add.s64 %rd37, %rd35, %rd36;
ld.global.v4.f32 {%f44, %f45, %f46, %f47}, [%rd37];
mul.ftz.f32 %f52, %f68, %f43;
mul.ftz.f32 %f53, %f69, %f43;
mul.ftz.f32 %f54, %f70, %f43;
mul.ftz.f32 %f55, %f71, %f43;
add.s32 %r69, %r82, %r18;
mad.lo.s32 %r70, %r69, %r9, %r79;
mul.lo.s32 %r71, %r70, %r78;
mul.wide.s32 %rd38, %r71, 4;
add.s64 %rd39, %rd4, %rd38;
add.s64 %rd40, %rd39, %rd36;
mul.ftz.f32 %f56, %f55, %f47;
mul.ftz.f32 %f57, %f54, %f46;
mul.ftz.f32 %f58, %f53, %f45;
mul.ftz.f32 %f59, %f52, %f44;
st.global.v4.f32 [%rd40], {%f59, %f58, %f57, %f56};
$L__BB71_9:
add.s32 %r82, %r82, %r10;
setp.lt.s32 %p11, %r82, %r23;
@%p11 bra $L__BB71_5;
ld.param.u32 %r73, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
mov.u32 %r72, %nctaid.z;
add.s32 %r80, %r80, %r72;
setp.lt.s32 %p12, %r80, %r73;
@%p12 bra $L__BB71_4;
bra.uni $L__BB71_11;
$L__BB71_2:
add.s32 %r80, %r80, %r5;
setp.lt.s32 %p3, %r80, %r24;
@%p3 bra $L__BB71_2;
$L__BB71_11:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb(
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<62>;
.reg .b16 %rs<7>;
.reg .f32 %f<170>;
.reg .b32 %r<246>;
.reg .b64 %rd<143>;
ld.param.s8 %rs4, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33];
ld.param.s8 %rs3, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32];
ld.param.u64 %rd46, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0];
ld.param.u64 %rd47, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r66, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r67, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd39, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd48, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12];
ld.param.u32 %r80, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20];
ld.param.u64 %rd49, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f40, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f43, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26];
ld.param.u64 %rd45, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29];
ld.param.u32 %r85, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
ld.param.u32 %r84, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r83, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r82, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r81, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f42, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f41, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r70, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r69, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r68, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16];
cvta.to.global.u64 %rd1, %rd49;
cvta.to.global.u64 %rd2, %rd47;
cvta.to.global.u64 %rd3, %rd48;
cvta.to.global.u64 %rd4, %rd46;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r236, %ctaid.z;
setp.ge.s32 %p1, %r236, %r67;
@%p1 bra $L__BB76_57;
mov.u32 %r4, %ctaid.y;
cvt.s64.s32 %rd50, %r1;
shr.u32 %r86, %r2, 3;
and.b32 %r87, %r86, 536870908;
mov.u32 %r88, s_sum;
add.s32 %r15, %r88, %r87;
and.b32 %r16, %r2, 31;
shl.b32 %r89, %r2, 2;
and.b32 %r90, %r89, 124;
add.s32 %r17, %r88, %r90;
mul.lo.s64 %rd6, %rd50, %rd39;
shl.b32 %r18, %r2, 1;
cvt.s64.s32 %rd7, %r85;
shr.u32 %r91, %r80, 31;
add.s32 %r92, %r80, %r91;
shr.s32 %r20, %r92, 1;
add.s32 %r25, %r81, %r82;
add.s32 %r26, %r25, %r83;
add.s32 %r27, %r26, %r84;
sub.ftz.f32 %f3, %f42, %f41;
rcp.approx.ftz.f32 %f4, %f38;
mul.lo.s32 %r28, %r82, 3;
mul.lo.s32 %r29, %r83, 3;
mul.lo.s32 %r30, %r81, 3;
not.b32 %r93, %r2;
add.s32 %r31, %r93, %r65;
shr.u32 %r94, %r31, 6;
add.s32 %r95, %r94, 1;
and.b32 %r32, %r95, 3;
cvt.s64.s32 %rd8, %r2;
cvta.to.global.u64 %rd10, %rd45;
$L__BB76_2:
setp.ge.s32 %p2, %r4, %r66;
@%p2 bra $L__BB76_56;
ld.param.u64 %rd110, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd109, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd108, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15];
ld.param.u32 %r199, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r198, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r197, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19];
ld.param.u64 %rd107, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7];
mov.u32 %r237, %r4;
$L__BB76_4:
mov.u32 %r216, %ctaid.x;
mul.hi.u32 %r215, %r236, %r197;
add.s32 %r214, %r215, %r236;
shr.u32 %r213, %r214, %r198;
mul.lo.s32 %r212, %r213, %r199;
sub.s32 %r211, %r236, %r212;
cvt.u64.u32 %rd122, %r211;
mul.lo.s64 %rd121, %rd122, %rd108;
ld.param.u32 %r210, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17];
mul.hi.u32 %r209, %r216, %r210;
ld.param.u32 %r208, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+4];
add.s32 %r207, %r209, %r216;
ld.param.u32 %r206, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+8];
shr.u32 %r205, %r207, %r208;
mul.lo.s32 %r204, %r205, %r206;
sub.s32 %r203, %r216, %r204;
cvt.u64.u32 %rd120, %r203;
mul.lo.s64 %rd119, %rd120, %rd109;
ld.param.u64 %rd118, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14];
ld.param.u32 %r202, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r201, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r200, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18];
cvt.s64.s32 %rd117, %r236;
ld.param.u64 %rd116, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd115, %r216;
mul.lo.s64 %rd114, %rd115, %rd116;
mul.lo.s64 %rd113, %rd117, %rd107;
add.s64 %rd112, %rd113, %rd114;
ld.param.u64 %rd111, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd16, %r237;
mul.lo.s64 %rd17, %rd16, %rd111;
add.s64 %rd18, %rd112, %rd17;
mul.hi.u32 %r106, %r237, %r200;
add.s32 %r107, %r106, %r237;
shr.u32 %r108, %r107, %r201;
mul.lo.s32 %r109, %r108, %r202;
sub.s32 %r110, %r237, %r109;
cvt.u64.u32 %rd58, %r110;
mul.lo.s64 %rd59, %rd58, %rd118;
add.s64 %rd60, %rd59, %rd119;
add.s64 %rd19, %rd60, %rd121;
setp.ge.s32 %p3, %r2, %r65;
mov.f32 %f162, 0f00000000;
@%p3 bra $L__BB76_12;
setp.eq.s32 %p4, %r32, 0;
mov.f32 %f162, 0f00000000;
mov.u32 %r238, %r2;
@%p4 bra $L__BB76_9;
add.s32 %r238, %r2, 64;
setp.eq.s32 %p5, %r32, 1;
add.s64 %rd61, %rd18, %rd8;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd20, %rd4, %rd62;
ld.global.f32 %f47, [%rd20];
fma.rn.ftz.f32 %f162, %f47, %f47, 0f00000000;
@%p5 bra $L__BB76_9;
add.s32 %r238, %r2, 128;
setp.eq.s32 %p6, %r32, 2;
ld.global.f32 %f48, [%rd20+256];
fma.rn.ftz.f32 %f162, %f48, %f48, %f162;
@%p6 bra $L__BB76_9;
add.s32 %r238, %r2, 192;
ld.global.f32 %f49, [%rd20+512];
fma.rn.ftz.f32 %f162, %f49, %f49, %f162;
$L__BB76_9:
not.b32 %r223, %r2;
add.s32 %r222, %r223, %r65;
setp.lt.u32 %p7, %r222, 192;
@%p7 bra $L__BB76_12;
ld.param.u64 %rd138, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd137, %r237;
mul.lo.s64 %rd136, %rd137, %rd138;
mov.u32 %r224, %ctaid.x;
ld.param.u64 %rd135, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd134, %r224;
mul.lo.s64 %rd133, %rd134, %rd135;
shl.b64 %rd132, %rd133, 2;
cvt.s64.s32 %rd131, %r236;
mul.lo.s64 %rd130, %rd131, %rd107;
shl.b64 %rd129, %rd130, 2;
add.s64 %rd128, %rd4, %rd132;
add.s64 %rd127, %rd128, %rd129;
shl.b64 %rd63, %rd136, 2;
add.s64 %rd139, %rd127, %rd63;
mul.wide.s32 %rd22, %r238, 4;
$L__BB76_11:
add.s64 %rd64, %rd139, %rd22;
ld.global.f32 %f50, [%rd64];
fma.rn.ftz.f32 %f51, %f50, %f50, %f162;
ld.global.f32 %f52, [%rd64+256];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd64+512];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd64+768];
fma.rn.ftz.f32 %f162, %f56, %f56, %f55;
add.s64 %rd139, %rd139, 1024;
add.s32 %r238, %r238, 256;
setp.lt.s32 %p8, %r238, %r65;
@%p8 bra $L__BB76_11;
$L__BB76_12:
mov.b32 %r111, %f162;
mov.u32 %r112, 31;
mov.u32 %r113, 16;
mov.u32 %r114, -1;
shfl.sync.bfly.b32 %r115|%p9, %r111, %r113, %r112, %r114;
mov.b32 %f57, %r115;
add.ftz.f32 %f58, %f162, %f57;
mov.b32 %r116, %f58;
mov.u32 %r117, 8;
shfl.sync.bfly.b32 %r118|%p10, %r116, %r117, %r112, %r114;
mov.b32 %f59, %r118;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r119, %f60;
mov.u32 %r120, 4;
shfl.sync.bfly.b32 %r121|%p11, %r119, %r120, %r112, %r114;
mov.b32 %f61, %r121;
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r122, %f62;
mov.u32 %r123, 2;
shfl.sync.bfly.b32 %r124|%p12, %r122, %r123, %r112, %r114;
mov.b32 %f63, %r124;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r125, %f64;
mov.u32 %r126, 1;
shfl.sync.bfly.b32 %r127|%p13, %r125, %r126, %r112, %r114;
mov.b32 %f65, %r127;
add.ftz.f32 %f13, %f64, %f65;
setp.ne.s32 %p14, %r16, 0;
@%p14 bra $L__BB76_14;
st.shared.f32 [%r15], %f13;
$L__BB76_14:
setp.gt.u32 %p15, %r16, 1;
bar.sync 0;
mov.f32 %f163, 0f00000000;
@%p15 bra $L__BB76_16;
ld.shared.f32 %f163, [%r17];
$L__BB76_16:
ld.param.u32 %r235, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
cvt.s64.s32 %rd126, %r236;
mul.lo.s64 %rd125, %rd126, %rd110;
add.s64 %rd124, %rd125, %rd6;
ld.param.u64 %rd123, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f158, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11];
cvt.rn.f32.s32 %f157, %r65;
mov.b32 %r128, %f163;
mov.u32 %r129, 31;
mov.u32 %r130, 16;
mov.u32 %r131, -1;
shfl.sync.bfly.b32 %r132|%p16, %r128, %r130, %r129, %r131;
mov.b32 %f67, %r132;
add.ftz.f32 %f68, %f163, %f67;
mov.b32 %r133, %f68;
mov.u32 %r134, 8;
shfl.sync.bfly.b32 %r135|%p17, %r133, %r134, %r129, %r131;
mov.b32 %f69, %r135;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r136, %f70;
mov.u32 %r137, 4;
shfl.sync.bfly.b32 %r138|%p18, %r136, %r137, %r129, %r131;
mov.b32 %f71, %r138;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r139, %f72;
mov.u32 %r140, 2;
shfl.sync.bfly.b32 %r141|%p19, %r139, %r140, %r129, %r131;
mov.b32 %f73, %r141;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r142, %f74;
mov.u32 %r143, 1;
shfl.sync.bfly.b32 %r144|%p20, %r142, %r143, %r129, %r131;
mov.b32 %f75, %r144;
add.ftz.f32 %f76, %f74, %f75;
div.approx.ftz.f32 %f77, %f76, %f157;
add.ftz.f32 %f78, %f77, %f158;
rsqrt.approx.ftz.f32 %f16, %f78;
mul.lo.s64 %rd65, %rd16, %rd123;
add.s64 %rd140, %rd124, %rd65;
setp.eq.s32 %p21, %r235, 0;
@%p21 bra $L__BB76_18;
shl.b64 %rd66, %rd16, 3;
add.s64 %rd67, %rd10, %rd66;
ld.global.u64 %rd68, [%rd67];
mul.lo.s64 %rd69, %rd68, %rd7;
add.s64 %rd140, %rd69, %rd6;
$L__BB76_18:
setp.ge.s32 %p22, %r18, %r65;
@%p22 bra $L__BB76_55;
ld.param.s8 %rs6, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31];
or.b16 %rs5, %rs3, %rs6;
setp.eq.s16 %p23, %rs5, 0;
add.s32 %r41, %r237, %r66;
add.s32 %r42, %r41, %r66;
add.s32 %r43, %r42, %r66;
@%p23 bra $L__BB76_39;
mov.u32 %r240, %r18;
$L__BB76_21:
setp.lt.s32 %p24, %r240, %r80;
@%p24 bra $L__BB76_23;
bra.uni $L__BB76_22;
$L__BB76_23:
shr.u32 %r145, %r240, 31;
add.s32 %r146, %r240, %r145;
shr.s32 %r241, %r146, 1;
add.s32 %r242, %r241, %r20;
bra.uni $L__BB76_24;
$L__BB76_22:
add.s32 %r242, %r240, 1;
mov.u32 %r241, %r240;
$L__BB76_24:
setp.lt.s32 %p61, %r240, %r80;
cvt.s64.s32 %rd70, %r241;
add.s64 %rd71, %rd18, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd4, %rd72;
ld.global.f32 %f79, [%rd73];
mul.ftz.f32 %f80, %f16, %f79;
mul.hi.u32 %r147, %r241, %r68;
add.s32 %r148, %r147, %r241;
shr.u32 %r149, %r148, %r69;
mul.lo.s32 %r150, %r149, %r70;
sub.s32 %r151, %r241, %r150;
cvt.u64.u32 %rd74, %r151;
add.s64 %rd75, %rd19, %rd74;
shl.b64 %rd76, %rd75, 2;
add.s64 %rd77, %rd3, %rd76;
ld.global.f32 %f81, [%rd77];
mul.ftz.f32 %f17, %f80, %f81;
cvt.s64.s32 %rd28, %r242;
add.s64 %rd78, %rd18, %rd28;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd4, %rd79;
ld.global.f32 %f82, [%rd80];
mul.ftz.f32 %f83, %f16, %f82;
mul.hi.u32 %r152, %r242, %r68;
add.s32 %r153, %r152, %r242;
shr.u32 %r154, %r153, %r69;
mul.lo.s32 %r155, %r154, %r70;
sub.s32 %r156, %r242, %r155;
cvt.u64.u32 %rd81, %r156;
add.s64 %rd82, %rd19, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd3, %rd83;
ld.global.f32 %f84, [%rd84];
mul.ftz.f32 %f166, %f83, %f84;
add.s64 %rd85, %rd140, %rd70;
shl.b64 %rd86, %rd85, 2;
add.s64 %rd29, %rd2, %rd86;
@%p61 bra $L__BB76_26;
bra.uni $L__BB76_25;
$L__BB76_26:
setp.eq.s16 %p26, %rs3, 0;
mov.u64 %rd141, %rd16;
@%p26 bra $L__BB76_35;
setp.eq.s16 %p27, %rs4, 0;
shr.u32 %r157, %r240, 31;
add.s32 %r158, %r240, %r157;
shr.s32 %r159, %r158, 1;
rem.s32 %r50, %r159, %r27;
@%p27 bra $L__BB76_31;
add.s32 %r243, %r237, %r66;
mul.hi.s32 %r160, %r50, 1431655766;
shr.u32 %r161, %r160, 31;
add.s32 %r162, %r160, %r161;
mul.lo.s32 %r163, %r162, 3;
sub.s32 %r51, %r50, %r163;
setp.eq.s32 %p28, %r51, 1;
setp.lt.s32 %p29, %r50, %r28;
and.pred %p30, %p29, %p28;
@%p30 bra $L__BB76_34;
add.s32 %r228, %r237, %r66;
add.s32 %r243, %r228, %r66;
setp.eq.s32 %p31, %r51, 2;
setp.lt.s32 %p32, %r50, %r29;
and.pred %p33, %p32, %p31;
@%p33 bra $L__BB76_34;
setp.eq.s32 %p34, %r51, 0;
setp.lt.s32 %p35, %r50, %r30;
and.pred %p36, %p35, %p34;
selp.b32 %r243, %r237, %r43, %p36;
bra.uni $L__BB76_34;
$L__BB76_25:
st.global.f32 [%rd29], %f17;
bra.uni $L__BB76_38;
$L__BB76_31:
setp.lt.s32 %p37, %r50, %r81;
mov.u32 %r243, %r237;
@%p37 bra $L__BB76_34;
add.s32 %r243, %r237, %r66;
setp.lt.s32 %p38, %r50, %r25;
@%p38 bra $L__BB76_34;
add.s32 %r230, %r237, %r66;
add.s32 %r229, %r230, %r66;
setp.lt.s32 %p39, %r50, %r26;
selp.b32 %r243, %r229, %r43, %p39;
$L__BB76_34:
cvt.s64.s32 %rd141, %r243;
$L__BB76_35:
shl.b64 %rd87, %rd141, 2;
add.s64 %rd88, %rd1, %rd87;
ld.global.u32 %r164, [%rd88];
cvt.rn.f32.s32 %f85, %r164;
cvt.rn.f32.s32 %f86, %r240;
mov.f32 %f87, 0f40000000;
div.approx.ftz.f32 %f88, %f86, %f87;
lg2.approx.ftz.f32 %f89, %f43;
mul.ftz.f32 %f90, %f88, %f89;
ex2.approx.ftz.f32 %f91, %f90;
mul.ftz.f32 %f92, %f91, %f85;
mov.f32 %f93, 0f3F800000;
div.approx.ftz.f32 %f19, %f92, %f93;
mul.ftz.f32 %f165, %f19, %f38;
setp.eq.ftz.f32 %p40, %f39, 0f00000000;
mov.f32 %f164, %f40;
@%p40 bra $L__BB76_37;
shr.u32 %r165, %r240, 31;
add.s32 %r166, %r240, %r165;
shr.s32 %r167, %r166, 1;
cvt.rn.f32.s32 %f94, %r167;
sub.ftz.f32 %f95, %f94, %f41;
mov.f32 %f96, 0f3A83126F;
max.ftz.f32 %f97, %f96, %f3;
div.approx.ftz.f32 %f98, %f95, %f97;
mov.f32 %f99, 0f00000000;
max.ftz.f32 %f100, %f99, %f98;
min.ftz.f32 %f102, %f93, %f100;
sub.ftz.f32 %f103, %f93, %f102;
mul.ftz.f32 %f104, %f103, %f39;
sub.ftz.f32 %f105, %f93, %f104;
mul.ftz.f32 %f106, %f165, %f105;
fma.rn.ftz.f32 %f165, %f19, %f104, %f106;
lg2.approx.ftz.f32 %f107, %f4;
mul.ftz.f32 %f108, %f107, 0f3F317218;
fma.rn.ftz.f32 %f109, %f108, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f164, %f109, %f40;
$L__BB76_37:
cos.approx.ftz.f32 %f110, %f165;
mul.ftz.f32 %f111, %f164, %f110;
sin.approx.ftz.f32 %f112, %f165;
mul.ftz.f32 %f113, %f164, %f112;
mul.ftz.f32 %f114, %f17, %f111;
mul.ftz.f32 %f115, %f166, %f113;
sub.ftz.f32 %f116, %f114, %f115;
st.global.f32 [%rd29], %f116;
mul.ftz.f32 %f117, %f17, %f113;
fma.rn.ftz.f32 %f166, %f166, %f111, %f117;
$L__BB76_38:
add.s64 %rd89, %rd140, %rd28;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd91, %rd2, %rd90;
st.global.f32 [%rd91], %f166;
add.s32 %r240, %r240, 128;
setp.lt.s32 %p41, %r240, %r65;
@%p41 bra $L__BB76_21;
bra.uni $L__BB76_55;
$L__BB76_39:
mov.u32 %r244, %r18;
$L__BB76_40:
cvt.s64.s32 %rd32, %r244;
add.s64 %rd92, %rd18, %rd32;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd4, %rd93;
ld.global.f32 %f118, [%rd94];
mul.ftz.f32 %f119, %f16, %f118;
mul.hi.u32 %r168, %r244, %r68;
add.s32 %r169, %r168, %r244;
shr.u32 %r170, %r169, %r69;
mul.lo.s32 %r171, %r170, %r70;
sub.s32 %r172, %r244, %r171;
cvt.u64.u32 %rd95, %r172;
add.s64 %rd96, %rd19, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd3, %rd97;
ld.global.f32 %f120, [%rd98];
mul.ftz.f32 %f27, %f119, %f120;
ld.global.f32 %f121, [%rd94+4];
mul.ftz.f32 %f122, %f16, %f121;
add.s32 %r173, %r244, 1;
mul.hi.u32 %r174, %r173, %r68;
add.s32 %r175, %r174, %r173;
shr.u32 %r176, %r175, %r69;
mul.lo.s32 %r177, %r176, %r70;
sub.s32 %r178, %r173, %r177;
cvt.u64.u32 %rd99, %r178;
add.s64 %rd100, %rd19, %rd99;
shl.b64 %rd101, %rd100, 2;
add.s64 %rd102, %rd3, %rd101;
ld.global.f32 %f123, [%rd102];
mul.ftz.f32 %f169, %f122, %f123;
add.s64 %rd103, %rd140, %rd32;
shl.b64 %rd104, %rd103, 2;
add.s64 %rd33, %rd2, %rd104;
setp.lt.s32 %p42, %r244, %r80;
@%p42 bra $L__BB76_42;
bra.uni $L__BB76_41;
$L__BB76_42:
setp.eq.s16 %p43, %rs3, 0;
mov.u64 %rd142, %rd16;
@%p43 bra $L__BB76_51;
cvt.u32.u64 %r179, %rd32;
shr.u32 %r180, %r179, 31;
add.s32 %r181, %r179, %r180;
shr.s32 %r182, %r181, 1;
rem.s32 %r57, %r182, %r27;
setp.eq.s16 %p44, %rs4, 0;
@%p44 bra $L__BB76_47;
add.s32 %r245, %r237, %r66;
mul.hi.s32 %r183, %r57, 1431655766;
shr.u32 %r184, %r183, 31;
add.s32 %r185, %r183, %r184;
mul.lo.s32 %r186, %r185, 3;
sub.s32 %r58, %r57, %r186;
setp.eq.s32 %p45, %r58, 1;
setp.lt.s32 %p46, %r57, %r28;
and.pred %p47, %p46, %p45;
@%p47 bra $L__BB76_50;
add.s32 %r232, %r237, %r66;
add.s32 %r245, %r232, %r66;
setp.eq.s32 %p48, %r58, 2;
setp.lt.s32 %p49, %r57, %r29;
and.pred %p50, %p49, %p48;
@%p50 bra $L__BB76_50;
setp.eq.s32 %p51, %r58, 0;
setp.lt.s32 %p52, %r57, %r30;
and.pred %p53, %p52, %p51;
selp.b32 %r245, %r237, %r43, %p53;
bra.uni $L__BB76_50;
$L__BB76_41:
st.global.f32 [%rd33], %f27;
bra.uni $L__BB76_54;
$L__BB76_47:
setp.lt.s32 %p54, %r57, %r81;
mov.u32 %r245, %r237;
@%p54 bra $L__BB76_50;
add.s32 %r245, %r237, %r66;
setp.lt.s32 %p55, %r57, %r25;
@%p55 bra $L__BB76_50;
add.s32 %r234, %r237, %r66;
add.s32 %r233, %r234, %r66;
setp.lt.s32 %p56, %r57, %r26;
selp.b32 %r245, %r233, %r43, %p56;
$L__BB76_50:
cvt.s64.s32 %rd142, %r245;
$L__BB76_51:
shl.b64 %rd105, %rd142, 2;
add.s64 %rd106, %rd1, %rd105;
ld.global.u32 %r187, [%rd106];
cvt.rn.f32.s32 %f124, %r187;
cvt.u32.u64 %r188, %rd32;
cvt.rn.f32.s32 %f125, %r188;
mov.f32 %f126, 0f40000000;
div.approx.ftz.f32 %f127, %f125, %f126;
lg2.approx.ftz.f32 %f128, %f43;
mul.ftz.f32 %f129, %f127, %f128;
ex2.approx.ftz.f32 %f130, %f129;
mul.ftz.f32 %f131, %f130, %f124;
mov.f32 %f132, 0f3F800000;
div.approx.ftz.f32 %f29, %f131, %f132;
mul.ftz.f32 %f168, %f29, %f38;
setp.eq.ftz.f32 %p57, %f39, 0f00000000;
mov.f32 %f167, %f40;
@%p57 bra $L__BB76_53;
shr.u32 %r190, %r188, 31;
add.s32 %r191, %r188, %r190;
shr.s32 %r192, %r191, 1;
cvt.rn.f32.s32 %f133, %r192;
sub.ftz.f32 %f134, %f133, %f41;
mov.f32 %f135, 0f3A83126F;
max.ftz.f32 %f136, %f135, %f3;
div.approx.ftz.f32 %f137, %f134, %f136;
mov.f32 %f138, 0f00000000;
max.ftz.f32 %f139, %f138, %f137;
min.ftz.f32 %f141, %f132, %f139;
sub.ftz.f32 %f142, %f132, %f141;
mul.ftz.f32 %f143, %f142, %f39;
sub.ftz.f32 %f144, %f132, %f143;
mul.ftz.f32 %f145, %f168, %f144;
fma.rn.ftz.f32 %f168, %f29, %f143, %f145;
lg2.approx.ftz.f32 %f146, %f4;
mul.ftz.f32 %f147, %f146, 0f3F317218;
fma.rn.ftz.f32 %f148, %f147, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f167, %f148, %f40;
$L__BB76_53:
cos.approx.ftz.f32 %f149, %f168;
mul.ftz.f32 %f150, %f167, %f149;
sin.approx.ftz.f32 %f151, %f168;
mul.ftz.f32 %f152, %f167, %f151;
mul.ftz.f32 %f153, %f27, %f150;
mul.ftz.f32 %f154, %f169, %f152;
sub.ftz.f32 %f155, %f153, %f154;
st.global.f32 [%rd33], %f155;
mul.ftz.f32 %f156, %f27, %f152;
fma.rn.ftz.f32 %f169, %f169, %f150, %f156;
$L__BB76_54:
st.global.f32 [%rd33+4], %f169;
cvt.u32.u64 %r193, %rd32;
add.s32 %r244, %r193, 128;
setp.lt.s32 %p58, %r244, %r65;
@%p58 bra $L__BB76_40;
$L__BB76_55:
mov.u32 %r194, %nctaid.y;
bar.sync 0;
add.s32 %r237, %r237, %r194;
setp.lt.s32 %p59, %r237, %r66;
@%p59 bra $L__BB76_4;
$L__BB76_56:
ld.param.u32 %r196, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
mov.u32 %r195, %nctaid.z;
add.s32 %r236, %r236, %r195;
setp.lt.s32 %p60, %r236, %r196;
@%p60 bra $L__BB76_2;
$L__BB76_57:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb(
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<62>;
.reg .b16 %rs<7>;
.reg .f32 %f<170>;
.reg .b32 %r<246>;
.reg .b64 %rd<143>;
ld.param.s8 %rs4, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33];
ld.param.s8 %rs3, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32];
ld.param.u64 %rd46, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0];
ld.param.u64 %rd47, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r66, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r67, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd39, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd48, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12];
ld.param.u32 %r80, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20];
ld.param.u64 %rd49, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f40, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f43, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26];
ld.param.u64 %rd45, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29];
ld.param.u32 %r85, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
ld.param.u32 %r84, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r83, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r82, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r81, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f42, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f41, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r70, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r69, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r68, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16];
cvta.to.global.u64 %rd1, %rd49;
cvta.to.global.u64 %rd2, %rd47;
cvta.to.global.u64 %rd3, %rd48;
cvta.to.global.u64 %rd4, %rd46;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r236, %ctaid.z;
setp.ge.s32 %p1, %r236, %r67;
@%p1 bra $L__BB78_57;
mov.u32 %r4, %ctaid.y;
cvt.s64.s32 %rd50, %r1;
shr.u32 %r86, %r2, 3;
and.b32 %r87, %r86, 536870908;
mov.u32 %r88, s_sum;
add.s32 %r15, %r88, %r87;
and.b32 %r16, %r2, 31;
shl.b32 %r89, %r2, 2;
and.b32 %r90, %r89, 124;
add.s32 %r17, %r88, %r90;
mul.lo.s64 %rd6, %rd50, %rd39;
shl.b32 %r18, %r2, 1;
cvt.s64.s32 %rd7, %r85;
shr.u32 %r91, %r80, 31;
add.s32 %r92, %r80, %r91;
shr.s32 %r20, %r92, 1;
add.s32 %r25, %r81, %r82;
add.s32 %r26, %r25, %r83;
add.s32 %r27, %r26, %r84;
sub.ftz.f32 %f3, %f42, %f41;
rcp.approx.ftz.f32 %f4, %f38;
mul.lo.s32 %r28, %r82, 3;
mul.lo.s32 %r29, %r83, 3;
mul.lo.s32 %r30, %r81, 3;
not.b32 %r93, %r2;
add.s32 %r31, %r93, %r65;
shr.u32 %r94, %r31, 8;
add.s32 %r95, %r94, 1;
and.b32 %r32, %r95, 3;
cvt.s64.s32 %rd8, %r2;
cvta.to.global.u64 %rd10, %rd45;
$L__BB78_2:
setp.ge.s32 %p2, %r4, %r66;
@%p2 bra $L__BB78_56;
ld.param.u64 %rd110, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd109, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd108, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15];
ld.param.u32 %r199, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r198, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r197, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19];
ld.param.u64 %rd107, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7];
mov.u32 %r237, %r4;
$L__BB78_4:
mov.u32 %r216, %ctaid.x;
mul.hi.u32 %r215, %r236, %r197;
add.s32 %r214, %r215, %r236;
shr.u32 %r213, %r214, %r198;
mul.lo.s32 %r212, %r213, %r199;
sub.s32 %r211, %r236, %r212;
cvt.u64.u32 %rd122, %r211;
mul.lo.s64 %rd121, %rd122, %rd108;
ld.param.u32 %r210, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17];
mul.hi.u32 %r209, %r216, %r210;
ld.param.u32 %r208, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+4];
add.s32 %r207, %r209, %r216;
ld.param.u32 %r206, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+8];
shr.u32 %r205, %r207, %r208;
mul.lo.s32 %r204, %r205, %r206;
sub.s32 %r203, %r216, %r204;
cvt.u64.u32 %rd120, %r203;
mul.lo.s64 %rd119, %rd120, %rd109;
ld.param.u64 %rd118, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14];
ld.param.u32 %r202, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r201, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r200, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18];
cvt.s64.s32 %rd117, %r236;
ld.param.u64 %rd116, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd115, %r216;
mul.lo.s64 %rd114, %rd115, %rd116;
mul.lo.s64 %rd113, %rd117, %rd107;
add.s64 %rd112, %rd113, %rd114;
ld.param.u64 %rd111, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd16, %r237;
mul.lo.s64 %rd17, %rd16, %rd111;
add.s64 %rd18, %rd112, %rd17;
mul.hi.u32 %r106, %r237, %r200;
add.s32 %r107, %r106, %r237;
shr.u32 %r108, %r107, %r201;
mul.lo.s32 %r109, %r108, %r202;
sub.s32 %r110, %r237, %r109;
cvt.u64.u32 %rd58, %r110;
mul.lo.s64 %rd59, %rd58, %rd118;
add.s64 %rd60, %rd59, %rd119;
add.s64 %rd19, %rd60, %rd121;
setp.ge.s32 %p3, %r2, %r65;
mov.f32 %f162, 0f00000000;
@%p3 bra $L__BB78_12;
setp.eq.s32 %p4, %r32, 0;
mov.f32 %f162, 0f00000000;
mov.u32 %r238, %r2;
@%p4 bra $L__BB78_9;
add.s32 %r238, %r2, 256;
setp.eq.s32 %p5, %r32, 1;
add.s64 %rd61, %rd18, %rd8;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd20, %rd4, %rd62;
ld.global.f32 %f47, [%rd20];
fma.rn.ftz.f32 %f162, %f47, %f47, 0f00000000;
@%p5 bra $L__BB78_9;
add.s32 %r238, %r2, 512;
setp.eq.s32 %p6, %r32, 2;
ld.global.f32 %f48, [%rd20+1024];
fma.rn.ftz.f32 %f162, %f48, %f48, %f162;
@%p6 bra $L__BB78_9;
add.s32 %r238, %r2, 768;
ld.global.f32 %f49, [%rd20+2048];
fma.rn.ftz.f32 %f162, %f49, %f49, %f162;
$L__BB78_9:
not.b32 %r223, %r2;
add.s32 %r222, %r223, %r65;
setp.lt.u32 %p7, %r222, 768;
@%p7 bra $L__BB78_12;
ld.param.u64 %rd138, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd137, %r237;
mul.lo.s64 %rd136, %rd137, %rd138;
mov.u32 %r224, %ctaid.x;
ld.param.u64 %rd135, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd134, %r224;
mul.lo.s64 %rd133, %rd134, %rd135;
shl.b64 %rd132, %rd133, 2;
cvt.s64.s32 %rd131, %r236;
mul.lo.s64 %rd130, %rd131, %rd107;
shl.b64 %rd129, %rd130, 2;
add.s64 %rd128, %rd4, %rd132;
add.s64 %rd127, %rd128, %rd129;
shl.b64 %rd63, %rd136, 2;
add.s64 %rd139, %rd127, %rd63;
mul.wide.s32 %rd22, %r238, 4;
$L__BB78_11:
add.s64 %rd64, %rd139, %rd22;
ld.global.f32 %f50, [%rd64];
fma.rn.ftz.f32 %f51, %f50, %f50, %f162;
ld.global.f32 %f52, [%rd64+1024];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd64+2048];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd64+3072];
fma.rn.ftz.f32 %f162, %f56, %f56, %f55;
add.s64 %rd139, %rd139, 4096;
add.s32 %r238, %r238, 1024;
setp.lt.s32 %p8, %r238, %r65;
@%p8 bra $L__BB78_11;
$L__BB78_12:
mov.b32 %r111, %f162;
mov.u32 %r112, 31;
mov.u32 %r113, 16;
mov.u32 %r114, -1;
shfl.sync.bfly.b32 %r115|%p9, %r111, %r113, %r112, %r114;
mov.b32 %f57, %r115;
add.ftz.f32 %f58, %f162, %f57;
mov.b32 %r116, %f58;
mov.u32 %r117, 8;
shfl.sync.bfly.b32 %r118|%p10, %r116, %r117, %r112, %r114;
mov.b32 %f59, %r118;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r119, %f60;
mov.u32 %r120, 4;
shfl.sync.bfly.b32 %r121|%p11, %r119, %r120, %r112, %r114;
mov.b32 %f61, %r121;
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r122, %f62;
mov.u32 %r123, 2;
shfl.sync.bfly.b32 %r124|%p12, %r122, %r123, %r112, %r114;
mov.b32 %f63, %r124;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r125, %f64;
mov.u32 %r126, 1;
shfl.sync.bfly.b32 %r127|%p13, %r125, %r126, %r112, %r114;
mov.b32 %f65, %r127;
add.ftz.f32 %f13, %f64, %f65;
setp.ne.s32 %p14, %r16, 0;
@%p14 bra $L__BB78_14;
st.shared.f32 [%r15], %f13;
$L__BB78_14:
setp.gt.u32 %p15, %r16, 7;
bar.sync 0;
mov.f32 %f163, 0f00000000;
@%p15 bra $L__BB78_16;
ld.shared.f32 %f163, [%r17];
$L__BB78_16:
ld.param.u32 %r235, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
cvt.s64.s32 %rd126, %r236;
mul.lo.s64 %rd125, %rd126, %rd110;
add.s64 %rd124, %rd125, %rd6;
ld.param.u64 %rd123, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f158, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11];
cvt.rn.f32.s32 %f157, %r65;
mov.b32 %r128, %f163;
mov.u32 %r129, 31;
mov.u32 %r130, 16;
mov.u32 %r131, -1;
shfl.sync.bfly.b32 %r132|%p16, %r128, %r130, %r129, %r131;
mov.b32 %f67, %r132;
add.ftz.f32 %f68, %f163, %f67;
mov.b32 %r133, %f68;
mov.u32 %r134, 8;
shfl.sync.bfly.b32 %r135|%p17, %r133, %r134, %r129, %r131;
mov.b32 %f69, %r135;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r136, %f70;
mov.u32 %r137, 4;
shfl.sync.bfly.b32 %r138|%p18, %r136, %r137, %r129, %r131;
mov.b32 %f71, %r138;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r139, %f72;
mov.u32 %r140, 2;
shfl.sync.bfly.b32 %r141|%p19, %r139, %r140, %r129, %r131;
mov.b32 %f73, %r141;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r142, %f74;
mov.u32 %r143, 1;
shfl.sync.bfly.b32 %r144|%p20, %r142, %r143, %r129, %r131;
mov.b32 %f75, %r144;
add.ftz.f32 %f76, %f74, %f75;
div.approx.ftz.f32 %f77, %f76, %f157;
add.ftz.f32 %f78, %f77, %f158;
rsqrt.approx.ftz.f32 %f16, %f78;
mul.lo.s64 %rd65, %rd16, %rd123;
add.s64 %rd140, %rd124, %rd65;
setp.eq.s32 %p21, %r235, 0;
@%p21 bra $L__BB78_18;
shl.b64 %rd66, %rd16, 3;
add.s64 %rd67, %rd10, %rd66;
ld.global.u64 %rd68, [%rd67];
mul.lo.s64 %rd69, %rd68, %rd7;
add.s64 %rd140, %rd69, %rd6;
$L__BB78_18:
setp.ge.s32 %p22, %r18, %r65;
@%p22 bra $L__BB78_55;
ld.param.s8 %rs6, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31];
or.b16 %rs5, %rs3, %rs6;
setp.eq.s16 %p23, %rs5, 0;
add.s32 %r41, %r237, %r66;
add.s32 %r42, %r41, %r66;
add.s32 %r43, %r42, %r66;
@%p23 bra $L__BB78_39;
mov.u32 %r240, %r18;
$L__BB78_21:
setp.lt.s32 %p24, %r240, %r80;
@%p24 bra $L__BB78_23;
bra.uni $L__BB78_22;
$L__BB78_23:
shr.u32 %r145, %r240, 31;
add.s32 %r146, %r240, %r145;
shr.s32 %r241, %r146, 1;
add.s32 %r242, %r241, %r20;
bra.uni $L__BB78_24;
$L__BB78_22:
add.s32 %r242, %r240, 1;
mov.u32 %r241, %r240;
$L__BB78_24:
setp.lt.s32 %p61, %r240, %r80;
cvt.s64.s32 %rd70, %r241;
add.s64 %rd71, %rd18, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd4, %rd72;
ld.global.f32 %f79, [%rd73];
mul.ftz.f32 %f80, %f16, %f79;
mul.hi.u32 %r147, %r241, %r68;
add.s32 %r148, %r147, %r241;
shr.u32 %r149, %r148, %r69;
mul.lo.s32 %r150, %r149, %r70;
sub.s32 %r151, %r241, %r150;
cvt.u64.u32 %rd74, %r151;
add.s64 %rd75, %rd19, %rd74;
shl.b64 %rd76, %rd75, 2;
add.s64 %rd77, %rd3, %rd76;
ld.global.f32 %f81, [%rd77];
mul.ftz.f32 %f17, %f80, %f81;
cvt.s64.s32 %rd28, %r242;
add.s64 %rd78, %rd18, %rd28;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd4, %rd79;
ld.global.f32 %f82, [%rd80];
mul.ftz.f32 %f83, %f16, %f82;
mul.hi.u32 %r152, %r242, %r68;
add.s32 %r153, %r152, %r242;
shr.u32 %r154, %r153, %r69;
mul.lo.s32 %r155, %r154, %r70;
sub.s32 %r156, %r242, %r155;
cvt.u64.u32 %rd81, %r156;
add.s64 %rd82, %rd19, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd3, %rd83;
ld.global.f32 %f84, [%rd84];
mul.ftz.f32 %f166, %f83, %f84;
add.s64 %rd85, %rd140, %rd70;
shl.b64 %rd86, %rd85, 2;
add.s64 %rd29, %rd2, %rd86;
@%p61 bra $L__BB78_26;
bra.uni $L__BB78_25;
$L__BB78_26:
setp.eq.s16 %p26, %rs3, 0;
mov.u64 %rd141, %rd16;
@%p26 bra $L__BB78_35;
setp.eq.s16 %p27, %rs4, 0;
shr.u32 %r157, %r240, 31;
add.s32 %r158, %r240, %r157;
shr.s32 %r159, %r158, 1;
rem.s32 %r50, %r159, %r27;
@%p27 bra $L__BB78_31;
add.s32 %r243, %r237, %r66;
mul.hi.s32 %r160, %r50, 1431655766;
shr.u32 %r161, %r160, 31;
add.s32 %r162, %r160, %r161;
mul.lo.s32 %r163, %r162, 3;
sub.s32 %r51, %r50, %r163;
setp.eq.s32 %p28, %r51, 1;
setp.lt.s32 %p29, %r50, %r28;
and.pred %p30, %p29, %p28;
@%p30 bra $L__BB78_34;
add.s32 %r228, %r237, %r66;
add.s32 %r243, %r228, %r66;
setp.eq.s32 %p31, %r51, 2;
setp.lt.s32 %p32, %r50, %r29;
and.pred %p33, %p32, %p31;
@%p33 bra $L__BB78_34;
)PTX"
R"PTX(setp.eq.s32 %p34, %r51, 0;
setp.lt.s32 %p35, %r50, %r30;
and.pred %p36, %p35, %p34;
selp.b32 %r243, %r237, %r43, %p36;
bra.uni $L__BB78_34;
$L__BB78_25:
st.global.f32 [%rd29], %f17;
bra.uni $L__BB78_38;
$L__BB78_31:
setp.lt.s32 %p37, %r50, %r81;
mov.u32 %r243, %r237;
@%p37 bra $L__BB78_34;
add.s32 %r243, %r237, %r66;
setp.lt.s32 %p38, %r50, %r25;
@%p38 bra $L__BB78_34;
add.s32 %r230, %r237, %r66;
add.s32 %r229, %r230, %r66;
setp.lt.s32 %p39, %r50, %r26;
selp.b32 %r243, %r229, %r43, %p39;
$L__BB78_34:
cvt.s64.s32 %rd141, %r243;
$L__BB78_35:
shl.b64 %rd87, %rd141, 2;
add.s64 %rd88, %rd1, %rd87;
ld.global.u32 %r164, [%rd88];
cvt.rn.f32.s32 %f85, %r164;
cvt.rn.f32.s32 %f86, %r240;
mov.f32 %f87, 0f40000000;
div.approx.ftz.f32 %f88, %f86, %f87;
lg2.approx.ftz.f32 %f89, %f43;
mul.ftz.f32 %f90, %f88, %f89;
ex2.approx.ftz.f32 %f91, %f90;
mul.ftz.f32 %f92, %f91, %f85;
mov.f32 %f93, 0f3F800000;
div.approx.ftz.f32 %f19, %f92, %f93;
mul.ftz.f32 %f165, %f19, %f38;
setp.eq.ftz.f32 %p40, %f39, 0f00000000;
mov.f32 %f164, %f40;
@%p40 bra $L__BB78_37;
shr.u32 %r165, %r240, 31;
add.s32 %r166, %r240, %r165;
shr.s32 %r167, %r166, 1;
cvt.rn.f32.s32 %f94, %r167;
sub.ftz.f32 %f95, %f94, %f41;
mov.f32 %f96, 0f3A83126F;
max.ftz.f32 %f97, %f96, %f3;
div.approx.ftz.f32 %f98, %f95, %f97;
mov.f32 %f99, 0f00000000;
max.ftz.f32 %f100, %f99, %f98;
min.ftz.f32 %f102, %f93, %f100;
sub.ftz.f32 %f103, %f93, %f102;
mul.ftz.f32 %f104, %f103, %f39;
sub.ftz.f32 %f105, %f93, %f104;
mul.ftz.f32 %f106, %f165, %f105;
fma.rn.ftz.f32 %f165, %f19, %f104, %f106;
lg2.approx.ftz.f32 %f107, %f4;
mul.ftz.f32 %f108, %f107, 0f3F317218;
fma.rn.ftz.f32 %f109, %f108, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f164, %f109, %f40;
$L__BB78_37:
cos.approx.ftz.f32 %f110, %f165;
mul.ftz.f32 %f111, %f164, %f110;
sin.approx.ftz.f32 %f112, %f165;
mul.ftz.f32 %f113, %f164, %f112;
mul.ftz.f32 %f114, %f17, %f111;
mul.ftz.f32 %f115, %f166, %f113;
sub.ftz.f32 %f116, %f114, %f115;
st.global.f32 [%rd29], %f116;
mul.ftz.f32 %f117, %f17, %f113;
fma.rn.ftz.f32 %f166, %f166, %f111, %f117;
$L__BB78_38:
add.s64 %rd89, %rd140, %rd28;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd91, %rd2, %rd90;
st.global.f32 [%rd91], %f166;
add.s32 %r240, %r240, 512;
setp.lt.s32 %p41, %r240, %r65;
@%p41 bra $L__BB78_21;
bra.uni $L__BB78_55;
$L__BB78_39:
mov.u32 %r244, %r18;
$L__BB78_40:
cvt.s64.s32 %rd32, %r244;
add.s64 %rd92, %rd18, %rd32;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd4, %rd93;
ld.global.f32 %f118, [%rd94];
mul.ftz.f32 %f119, %f16, %f118;
mul.hi.u32 %r168, %r244, %r68;
add.s32 %r169, %r168, %r244;
shr.u32 %r170, %r169, %r69;
mul.lo.s32 %r171, %r170, %r70;
sub.s32 %r172, %r244, %r171;
cvt.u64.u32 %rd95, %r172;
add.s64 %rd96, %rd19, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd3, %rd97;
ld.global.f32 %f120, [%rd98];
mul.ftz.f32 %f27, %f119, %f120;
ld.global.f32 %f121, [%rd94+4];
mul.ftz.f32 %f122, %f16, %f121;
add.s32 %r173, %r244, 1;
mul.hi.u32 %r174, %r173, %r68;
add.s32 %r175, %r174, %r173;
shr.u32 %r176, %r175, %r69;
mul.lo.s32 %r177, %r176, %r70;
sub.s32 %r178, %r173, %r177;
cvt.u64.u32 %rd99, %r178;
add.s64 %rd100, %rd19, %rd99;
shl.b64 %rd101, %rd100, 2;
add.s64 %rd102, %rd3, %rd101;
ld.global.f32 %f123, [%rd102];
mul.ftz.f32 %f169, %f122, %f123;
add.s64 %rd103, %rd140, %rd32;
shl.b64 %rd104, %rd103, 2;
add.s64 %rd33, %rd2, %rd104;
setp.lt.s32 %p42, %r244, %r80;
@%p42 bra $L__BB78_42;
bra.uni $L__BB78_41;
$L__BB78_42:
setp.eq.s16 %p43, %rs3, 0;
mov.u64 %rd142, %rd16;
@%p43 bra $L__BB78_51;
cvt.u32.u64 %r179, %rd32;
shr.u32 %r180, %r179, 31;
add.s32 %r181, %r179, %r180;
shr.s32 %r182, %r181, 1;
rem.s32 %r57, %r182, %r27;
setp.eq.s16 %p44, %rs4, 0;
@%p44 bra $L__BB78_47;
add.s32 %r245, %r237, %r66;
mul.hi.s32 %r183, %r57, 1431655766;
shr.u32 %r184, %r183, 31;
add.s32 %r185, %r183, %r184;
mul.lo.s32 %r186, %r185, 3;
sub.s32 %r58, %r57, %r186;
setp.eq.s32 %p45, %r58, 1;
setp.lt.s32 %p46, %r57, %r28;
and.pred %p47, %p46, %p45;
@%p47 bra $L__BB78_50;
add.s32 %r232, %r237, %r66;
add.s32 %r245, %r232, %r66;
setp.eq.s32 %p48, %r58, 2;
setp.lt.s32 %p49, %r57, %r29;
and.pred %p50, %p49, %p48;
@%p50 bra $L__BB78_50;
setp.eq.s32 %p51, %r58, 0;
setp.lt.s32 %p52, %r57, %r30;
and.pred %p53, %p52, %p51;
selp.b32 %r245, %r237, %r43, %p53;
bra.uni $L__BB78_50;
$L__BB78_41:
st.global.f32 [%rd33], %f27;
bra.uni $L__BB78_54;
$L__BB78_47:
setp.lt.s32 %p54, %r57, %r81;
mov.u32 %r245, %r237;
@%p54 bra $L__BB78_50;
add.s32 %r245, %r237, %r66;
setp.lt.s32 %p55, %r57, %r25;
@%p55 bra $L__BB78_50;
add.s32 %r234, %r237, %r66;
add.s32 %r233, %r234, %r66;
setp.lt.s32 %p56, %r57, %r26;
selp.b32 %r245, %r233, %r43, %p56;
$L__BB78_50:
cvt.s64.s32 %rd142, %r245;
$L__BB78_51:
shl.b64 %rd105, %rd142, 2;
add.s64 %rd106, %rd1, %rd105;
ld.global.u32 %r187, [%rd106];
cvt.rn.f32.s32 %f124, %r187;
cvt.u32.u64 %r188, %rd32;
cvt.rn.f32.s32 %f125, %r188;
mov.f32 %f126, 0f40000000;
div.approx.ftz.f32 %f127, %f125, %f126;
lg2.approx.ftz.f32 %f128, %f43;
mul.ftz.f32 %f129, %f127, %f128;
ex2.approx.ftz.f32 %f130, %f129;
mul.ftz.f32 %f131, %f130, %f124;
mov.f32 %f132, 0f3F800000;
div.approx.ftz.f32 %f29, %f131, %f132;
mul.ftz.f32 %f168, %f29, %f38;
setp.eq.ftz.f32 %p57, %f39, 0f00000000;
mov.f32 %f167, %f40;
@%p57 bra $L__BB78_53;
shr.u32 %r190, %r188, 31;
add.s32 %r191, %r188, %r190;
shr.s32 %r192, %r191, 1;
cvt.rn.f32.s32 %f133, %r192;
sub.ftz.f32 %f134, %f133, %f41;
mov.f32 %f135, 0f3A83126F;
max.ftz.f32 %f136, %f135, %f3;
div.approx.ftz.f32 %f137, %f134, %f136;
mov.f32 %f138, 0f00000000;
max.ftz.f32 %f139, %f138, %f137;
min.ftz.f32 %f141, %f132, %f139;
sub.ftz.f32 %f142, %f132, %f141;
mul.ftz.f32 %f143, %f142, %f39;
sub.ftz.f32 %f144, %f132, %f143;
mul.ftz.f32 %f145, %f168, %f144;
fma.rn.ftz.f32 %f168, %f29, %f143, %f145;
lg2.approx.ftz.f32 %f146, %f4;
mul.ftz.f32 %f147, %f146, 0f3F317218;
fma.rn.ftz.f32 %f148, %f147, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f167, %f148, %f40;
$L__BB78_53:
cos.approx.ftz.f32 %f149, %f168;
mul.ftz.f32 %f150, %f167, %f149;
sin.approx.ftz.f32 %f151, %f168;
mul.ftz.f32 %f152, %f167, %f151;
mul.ftz.f32 %f153, %f27, %f150;
mul.ftz.f32 %f154, %f169, %f152;
sub.ftz.f32 %f155, %f153, %f154;
st.global.f32 [%rd33], %f155;
mul.ftz.f32 %f156, %f27, %f152;
fma.rn.ftz.f32 %f169, %f169, %f150, %f156;
$L__BB78_54:
st.global.f32 [%rd33+4], %f169;
cvt.u32.u64 %r193, %rd32;
add.s32 %r244, %r193, 512;
setp.lt.s32 %p58, %r244, %r65;
@%p58 bra $L__BB78_40;
$L__BB78_55:
mov.u32 %r194, %nctaid.y;
bar.sync 0;
add.s32 %r237, %r237, %r194;
setp.lt.s32 %p59, %r237, %r66;
@%p59 bra $L__BB78_4;
$L__BB78_56:
ld.param.u32 %r196, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
mov.u32 %r195, %nctaid.z;
add.s32 %r236, %r236, %r195;
setp.lt.s32 %p60, %r236, %r196;
@%p60 bra $L__BB78_2;
$L__BB78_57:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb(
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<62>;
.reg .b16 %rs<23>;
.reg .f32 %f<170>;
.reg .b32 %r<246>;
.reg .b64 %rd<143>;
ld.param.s8 %rs10, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33];
ld.param.s8 %rs9, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32];
ld.param.u64 %rd46, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0];
ld.param.u64 %rd47, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r66, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r67, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd39, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd48, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12];
ld.param.u32 %r80, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20];
ld.param.u64 %rd49, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26];
ld.param.u64 %rd45, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29];
ld.param.u32 %r85, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
ld.param.u32 %r84, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r83, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r82, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r81, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r70, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r69, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r68, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16];
cvta.to.global.u64 %rd1, %rd49;
cvta.to.global.u64 %rd2, %rd47;
cvta.to.global.u64 %rd3, %rd48;
cvta.to.global.u64 %rd4, %rd46;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r236, %ctaid.z;
setp.ge.s32 %p1, %r236, %r67;
@%p1 bra $L__BB86_57;
mov.u32 %r4, %ctaid.y;
cvt.s64.s32 %rd50, %r1;
shr.u32 %r86, %r2, 3;
and.b32 %r87, %r86, 536870908;
mov.u32 %r88, s_sum;
add.s32 %r15, %r88, %r87;
and.b32 %r16, %r2, 31;
shl.b32 %r89, %r2, 2;
and.b32 %r90, %r89, 124;
add.s32 %r17, %r88, %r90;
mul.lo.s64 %rd6, %rd50, %rd39;
shl.b32 %r18, %r2, 1;
cvt.s64.s32 %rd7, %r85;
shr.u32 %r91, %r80, 31;
add.s32 %r92, %r80, %r91;
shr.s32 %r20, %r92, 1;
add.s32 %r25, %r81, %r82;
add.s32 %r26, %r25, %r83;
add.s32 %r27, %r26, %r84;
sub.ftz.f32 %f3, %f38, %f37;
rcp.approx.ftz.f32 %f4, %f34;
mul.lo.s32 %r28, %r82, 3;
mul.lo.s32 %r29, %r83, 3;
mul.lo.s32 %r30, %r81, 3;
not.b32 %r93, %r2;
add.s32 %r31, %r93, %r65;
shr.u32 %r94, %r31, 6;
add.s32 %r95, %r94, 1;
and.b32 %r32, %r95, 3;
cvt.s64.s32 %rd8, %r2;
cvta.to.global.u64 %rd10, %rd45;
$L__BB86_2:
setp.ge.s32 %p2, %r4, %r66;
@%p2 bra $L__BB86_56;
ld.param.u64 %rd110, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd109, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd108, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15];
ld.param.u32 %r199, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r198, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r197, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19];
ld.param.u64 %rd107, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7];
mov.u32 %r237, %r4;
$L__BB86_4:
mov.u32 %r216, %ctaid.x;
mul.hi.u32 %r215, %r236, %r197;
add.s32 %r214, %r215, %r236;
shr.u32 %r213, %r214, %r198;
mul.lo.s32 %r212, %r213, %r199;
sub.s32 %r211, %r236, %r212;
cvt.u64.u32 %rd122, %r211;
mul.lo.s64 %rd121, %rd122, %rd108;
ld.param.u32 %r210, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17];
mul.hi.u32 %r209, %r216, %r210;
ld.param.u32 %r208, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+4];
add.s32 %r207, %r209, %r216;
ld.param.u32 %r206, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+8];
shr.u32 %r205, %r207, %r208;
mul.lo.s32 %r204, %r205, %r206;
sub.s32 %r203, %r216, %r204;
cvt.u64.u32 %rd120, %r203;
mul.lo.s64 %rd119, %rd120, %rd109;
ld.param.u64 %rd118, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14];
ld.param.u32 %r202, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r201, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r200, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18];
cvt.s64.s32 %rd117, %r236;
ld.param.u64 %rd116, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd115, %r216;
mul.lo.s64 %rd114, %rd115, %rd116;
mul.lo.s64 %rd113, %rd117, %rd107;
add.s64 %rd112, %rd113, %rd114;
ld.param.u64 %rd111, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd16, %r237;
mul.lo.s64 %rd17, %rd16, %rd111;
add.s64 %rd18, %rd112, %rd17;
mul.hi.u32 %r106, %r237, %r200;
add.s32 %r107, %r106, %r237;
shr.u32 %r108, %r107, %r201;
mul.lo.s32 %r109, %r108, %r202;
sub.s32 %r110, %r237, %r109;
cvt.u64.u32 %rd58, %r110;
mul.lo.s64 %rd59, %rd58, %rd118;
add.s64 %rd60, %rd59, %rd119;
add.s64 %rd19, %rd60, %rd121;
setp.ge.s32 %p3, %r2, %r65;
mov.f32 %f164, 0f00000000;
@%p3 bra $L__BB86_12;
setp.eq.s32 %p4, %r32, 0;
mov.f32 %f164, 0f00000000;
mov.u32 %r238, %r2;
@%p4 bra $L__BB86_9;
add.s32 %r238, %r2, 64;
setp.eq.s32 %p5, %r32, 1;
add.s64 %rd61, %rd18, %rd8;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd20, %rd4, %rd62;
ld.global.f32 %f43, [%rd20];
fma.rn.ftz.f32 %f164, %f43, %f43, 0f00000000;
@%p5 bra $L__BB86_9;
add.s32 %r238, %r2, 128;
setp.eq.s32 %p6, %r32, 2;
ld.global.f32 %f44, [%rd20+256];
fma.rn.ftz.f32 %f164, %f44, %f44, %f164;
@%p6 bra $L__BB86_9;
add.s32 %r238, %r2, 192;
ld.global.f32 %f45, [%rd20+512];
fma.rn.ftz.f32 %f164, %f45, %f45, %f164;
$L__BB86_9:
not.b32 %r223, %r2;
add.s32 %r222, %r223, %r65;
setp.lt.u32 %p7, %r222, 192;
@%p7 bra $L__BB86_12;
ld.param.u64 %rd138, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd137, %r237;
mul.lo.s64 %rd136, %rd137, %rd138;
mov.u32 %r224, %ctaid.x;
ld.param.u64 %rd135, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd134, %r224;
mul.lo.s64 %rd133, %rd134, %rd135;
shl.b64 %rd132, %rd133, 2;
cvt.s64.s32 %rd131, %r236;
mul.lo.s64 %rd130, %rd131, %rd107;
shl.b64 %rd129, %rd130, 2;
add.s64 %rd128, %rd4, %rd132;
add.s64 %rd127, %rd128, %rd129;
shl.b64 %rd63, %rd136, 2;
add.s64 %rd139, %rd127, %rd63;
mul.wide.s32 %rd22, %r238, 4;
$L__BB86_11:
add.s64 %rd64, %rd139, %rd22;
ld.global.f32 %f46, [%rd64];
fma.rn.ftz.f32 %f47, %f46, %f46, %f164;
ld.global.f32 %f48, [%rd64+256];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd64+512];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd64+768];
fma.rn.ftz.f32 %f164, %f52, %f52, %f51;
add.s64 %rd139, %rd139, 1024;
add.s32 %r238, %r238, 256;
setp.lt.s32 %p8, %r238, %r65;
@%p8 bra $L__BB86_11;
$L__BB86_12:
mov.b32 %r111, %f164;
mov.u32 %r112, 31;
mov.u32 %r113, 16;
mov.u32 %r114, -1;
shfl.sync.bfly.b32 %r115|%p9, %r111, %r113, %r112, %r114;
mov.b32 %f53, %r115;
add.ftz.f32 %f54, %f164, %f53;
mov.b32 %r116, %f54;
mov.u32 %r117, 8;
shfl.sync.bfly.b32 %r118|%p10, %r116, %r117, %r112, %r114;
mov.b32 %f55, %r118;
add.ftz.f32 %f56, %f54, %f55;
mov.b32 %r119, %f56;
mov.u32 %r120, 4;
shfl.sync.bfly.b32 %r121|%p11, %r119, %r120, %r112, %r114;
mov.b32 %f57, %r121;
add.ftz.f32 %f58, %f56, %f57;
mov.b32 %r122, %f58;
mov.u32 %r123, 2;
shfl.sync.bfly.b32 %r124|%p12, %r122, %r123, %r112, %r114;
mov.b32 %f59, %r124;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r125, %f60;
mov.u32 %r126, 1;
shfl.sync.bfly.b32 %r127|%p13, %r125, %r126, %r112, %r114;
mov.b32 %f61, %r127;
add.ftz.f32 %f13, %f60, %f61;
setp.ne.s32 %p14, %r16, 0;
@%p14 bra $L__BB86_14;
st.shared.f32 [%r15], %f13;
$L__BB86_14:
setp.gt.u32 %p15, %r16, 1;
bar.sync 0;
mov.f32 %f165, 0f00000000;
@%p15 bra $L__BB86_16;
ld.shared.f32 %f165, [%r17];
$L__BB86_16:
ld.param.u32 %r235, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
cvt.s64.s32 %rd126, %r236;
mul.lo.s64 %rd125, %rd126, %rd110;
add.s64 %rd124, %rd125, %rd6;
ld.param.u64 %rd123, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f160, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11];
cvt.rn.f32.s32 %f159, %r65;
mov.b32 %r128, %f165;
mov.u32 %r129, 31;
mov.u32 %r130, 16;
mov.u32 %r131, -1;
shfl.sync.bfly.b32 %r132|%p16, %r128, %r130, %r129, %r131;
mov.b32 %f63, %r132;
add.ftz.f32 %f64, %f165, %f63;
mov.b32 %r133, %f64;
mov.u32 %r134, 8;
shfl.sync.bfly.b32 %r135|%p17, %r133, %r134, %r129, %r131;
mov.b32 %f65, %r135;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r136, %f66;
mov.u32 %r137, 4;
shfl.sync.bfly.b32 %r138|%p18, %r136, %r137, %r129, %r131;
mov.b32 %f67, %r138;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r139, %f68;
mov.u32 %r140, 2;
shfl.sync.bfly.b32 %r141|%p19, %r139, %r140, %r129, %r131;
mov.b32 %f69, %r141;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r142, %f70;
mov.u32 %r143, 1;
shfl.sync.bfly.b32 %r144|%p20, %r142, %r143, %r129, %r131;
mov.b32 %f71, %r144;
add.ftz.f32 %f72, %f70, %f71;
div.approx.ftz.f32 %f73, %f72, %f159;
add.ftz.f32 %f74, %f73, %f160;
rsqrt.approx.ftz.f32 %f16, %f74;
mul.lo.s64 %rd65, %rd16, %rd123;
add.s64 %rd140, %rd124, %rd65;
setp.eq.s32 %p21, %r235, 0;
@%p21 bra $L__BB86_18;
shl.b64 %rd66, %rd16, 3;
add.s64 %rd67, %rd10, %rd66;
ld.global.u64 %rd68, [%rd67];
mul.lo.s64 %rd69, %rd68, %rd7;
add.s64 %rd140, %rd69, %rd6;
$L__BB86_18:
setp.ge.s32 %p22, %r18, %r65;
@%p22 bra $L__BB86_55;
ld.param.s8 %rs20, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31];
or.b16 %rs19, %rs9, %rs20;
setp.eq.s16 %p23, %rs19, 0;
add.s32 %r41, %r237, %r66;
add.s32 %r42, %r41, %r66;
add.s32 %r43, %r42, %r66;
@%p23 bra $L__BB86_39;
mov.u32 %r240, %r18;
$L__BB86_21:
setp.lt.s32 %p24, %r240, %r80;
@%p24 bra $L__BB86_23;
bra.uni $L__BB86_22;
$L__BB86_23:
shr.u32 %r145, %r240, 31;
add.s32 %r146, %r240, %r145;
shr.s32 %r241, %r146, 1;
add.s32 %r242, %r241, %r20;
bra.uni $L__BB86_24;
$L__BB86_22:
add.s32 %r242, %r240, 1;
mov.u32 %r241, %r240;
$L__BB86_24:
setp.lt.s32 %p61, %r240, %r80;
cvt.s64.s32 %rd70, %r241;
add.s64 %rd71, %rd18, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd4, %rd72;
ld.global.f32 %f75, [%rd73];
mul.ftz.f32 %f76, %f16, %f75;
mul.hi.u32 %r147, %r241, %r68;
add.s32 %r148, %r147, %r241;
shr.u32 %r149, %r148, %r69;
mul.lo.s32 %r150, %r149, %r70;
sub.s32 %r151, %r241, %r150;
cvt.u64.u32 %rd74, %r151;
add.s64 %rd75, %rd19, %rd74;
shl.b64 %rd76, %rd75, 2;
add.s64 %rd77, %rd3, %rd76;
ld.global.f32 %f77, [%rd77];
mul.ftz.f32 %f17, %f76, %f77;
cvt.s64.s32 %rd28, %r242;
add.s64 %rd78, %rd18, %rd28;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd4, %rd79;
ld.global.f32 %f78, [%rd80];
mul.ftz.f32 %f79, %f16, %f78;
mul.hi.u32 %r152, %r242, %r68;
add.s32 %r153, %r152, %r242;
shr.u32 %r154, %r153, %r69;
mul.lo.s32 %r155, %r154, %r70;
sub.s32 %r156, %r242, %r155;
cvt.u64.u32 %rd81, %r156;
add.s64 %rd82, %rd19, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd3, %rd83;
ld.global.f32 %f80, [%rd84];
mul.ftz.f32 %f18, %f79, %f80;
add.s64 %rd85, %rd140, %rd70;
shl.b64 %rd86, %rd85, 1;
add.s64 %rd29, %rd2, %rd86;
@%p61 bra $L__BB86_26;
bra.uni $L__BB86_25;
$L__BB86_26:
setp.eq.s16 %p26, %rs9, 0;
mov.u64 %rd141, %rd16;
@%p26 bra $L__BB86_35;
setp.eq.s16 %p27, %rs10, 0;
shr.u32 %r157, %r240, 31;
add.s32 %r158, %r240, %r157;
shr.s32 %r159, %r158, 1;
rem.s32 %r50, %r159, %r27;
@%p27 bra $L__BB86_31;
add.s32 %r243, %r237, %r66;
mul.hi.s32 %r160, %r50, 1431655766;
shr.u32 %r161, %r160, 31;
add.s32 %r162, %r160, %r161;
mul.lo.s32 %r163, %r162, 3;
sub.s32 %r51, %r50, %r163;
setp.eq.s32 %p28, %r51, 1;
setp.lt.s32 %p29, %r50, %r28;
and.pred %p30, %p29, %p28;
@%p30 bra $L__BB86_34;
add.s32 %r228, %r237, %r66;
add.s32 %r243, %r228, %r66;
setp.eq.s32 %p31, %r51, 2;
setp.lt.s32 %p32, %r50, %r29;
and.pred %p33, %p32, %p31;
@%p33 bra $L__BB86_34;
setp.eq.s32 %p34, %r51, 0;
setp.lt.s32 %p35, %r50, %r30;
and.pred %p36, %p35, %p34;
selp.b32 %r243, %r237, %r43, %p36;
bra.uni $L__BB86_34;
$L__BB86_25:
{ cvt.rn.f16.f32 %rs11, %f17;}
st.global.u16 [%rd29], %rs11;
{ cvt.rn.f16.f32 %rs21, %f18;}
bra.uni $L__BB86_38;
$L__BB86_31:
setp.lt.s32 %p37, %r50, %r81;
mov.u32 %r243, %r237;
@%p37 bra $L__BB86_34;
add.s32 %r243, %r237, %r66;
setp.lt.s32 %p38, %r50, %r25;
@%p38 bra $L__BB86_34;
add.s32 %r230, %r237, %r66;
add.s32 %r229, %r230, %r66;
setp.lt.s32 %p39, %r50, %r26;
selp.b32 %r243, %r229, %r43, %p39;
$L__BB86_34:
cvt.s64.s32 %rd141, %r243;
$L__BB86_35:
shl.b64 %rd87, %rd141, 2;
add.s64 %rd88, %rd1, %rd87;
ld.global.u32 %r164, [%rd88];
cvt.rn.f32.s32 %f83, %r164;
cvt.rn.f32.s32 %f84, %r240;
mov.f32 %f85, 0f40000000;
div.approx.ftz.f32 %f86, %f84, %f85;
lg2.approx.ftz.f32 %f87, %f39;
mul.ftz.f32 %f88, %f86, %f87;
ex2.approx.ftz.f32 %f89, %f88;
mul.ftz.f32 %f90, %f89, %f83;
mov.f32 %f91, 0f3F800000;
div.approx.ftz.f32 %f19, %f90, %f91;
mul.ftz.f32 %f167, %f19, %f34;
setp.eq.ftz.f32 %p40, %f35, 0f00000000;
mov.f32 %f166, %f36;
@%p40 bra $L__BB86_37;
shr.u32 %r165, %r240, 31;
add.s32 %r166, %r240, %r165;
shr.s32 %r167, %r166, 1;
cvt.rn.f32.s32 %f92, %r167;
sub.ftz.f32 %f93, %f92, %f37;
mov.f32 %f94, 0f3A83126F;
max.ftz.f32 %f95, %f94, %f3;
div.approx.ftz.f32 %f96, %f93, %f95;
mov.f32 %f97, 0f00000000;
max.ftz.f32 %f98, %f97, %f96;
min.ftz.f32 %f100, %f91, %f98;
sub.ftz.f32 %f101, %f91, %f100;
mul.ftz.f32 %f102, %f101, %f35;
sub.ftz.f32 %f103, %f91, %f102;
mul.ftz.f32 %f104, %f167, %f103;
fma.rn.ftz.f32 %f167, %f19, %f102, %f104;
lg2.approx.ftz.f32 %f105, %f4;
mul.ftz.f32 %f106, %f105, 0f3F317218;
fma.rn.ftz.f32 %f107, %f106, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f166, %f107, %f36;
$L__BB86_37:
cos.approx.ftz.f32 %f110, %f167;
mul.ftz.f32 %f111, %f166, %f110;
sin.approx.ftz.f32 %f112, %f167;
mul.ftz.f32 %f113, %f166, %f112;
mul.ftz.f32 %f114, %f17, %f111;
mul.ftz.f32 %f115, %f18, %f113;
sub.ftz.f32 %f108, %f114, %f115;
{ cvt.rn.f16.f32 %rs13, %f108;}
st.global.u16 [%rd29], %rs13;
mul.ftz.f32 %f116, %f17, %f113;
fma.rn.ftz.f32 %f109, %f18, %f111, %f116;
{ cvt.rn.f16.f32 %rs21, %f109;}
$L__BB86_38:
add.s64 %rd89, %rd140, %rd28;
shl.b64 %rd90, %rd89, 1;
add.s64 %rd91, %rd2, %rd90;
st.global.u16 [%rd91], %rs21;
add.s32 %r240, %r240, 128;
setp.lt.s32 %p41, %r240, %r65;
@%p41 bra $L__BB86_21;
bra.uni $L__BB86_55;
$L__BB86_39:
mov.u32 %r244, %r18;
$L__BB86_40:
cvt.s64.s32 %rd32, %r244;
add.s64 %rd92, %rd18, %rd32;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd4, %rd93;
ld.global.f32 %f117, [%rd94];
mul.ftz.f32 %f118, %f16, %f117;
mul.hi.u32 %r168, %r244, %r68;
add.s32 %r169, %r168, %r244;
shr.u32 %r170, %r169, %r69;
mul.lo.s32 %r171, %r170, %r70;
sub.s32 %r172, %r244, %r171;
cvt.u64.u32 %rd95, %r172;
add.s64 %rd96, %rd19, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd3, %rd97;
ld.global.f32 %f119, [%rd98];
mul.ftz.f32 %f25, %f118, %f119;
ld.global.f32 %f120, [%rd94+4];
mul.ftz.f32 %f121, %f16, %f120;
add.s32 %r173, %r244, 1;
mul.hi.u32 %r174, %r173, %r68;
add.s32 %r175, %r174, %r173;
shr.u32 %r176, %r175, %r69;
mul.lo.s32 %r177, %r176, %r70;
sub.s32 %r178, %r173, %r177;
cvt.u64.u32 %rd99, %r178;
add.s64 %rd100, %rd19, %rd99;
shl.b64 %rd101, %rd100, 2;
add.s64 %rd102, %rd3, %rd101;
ld.global.f32 %f122, [%rd102];
mul.ftz.f32 %f26, %f121, %f122;
add.s64 %rd103, %rd140, %rd32;
shl.b64 %rd104, %rd103, 1;
add.s64 %rd33, %rd2, %rd104;
setp.lt.s32 %p42, %r244, %r80;
@%p42 bra $L__BB86_42;
bra.uni $L__BB86_41;
$L__BB86_42:
setp.eq.s16 %p43, %rs9, 0;
mov.u64 %rd142, %rd16;
@%p43 bra $L__BB86_51;
cvt.u32.u64 %r179, %rd32;
shr.u32 %r180, %r179, 31;
add.s32 %r181, %r179, %r180;
shr.s32 %r182, %r181, 1;
rem.s32 %r57, %r182, %r27;
setp.eq.s16 %p44, %rs10, 0;
@%p44 bra $L__BB86_47;
add.s32 %r245, %r237, %r66;
mul.hi.s32 %r183, %r57, 1431655766;
shr.u32 %r184, %r183, 31;
add.s32 %r185, %r183, %r184;
mul.lo.s32 %r186, %r185, 3;
sub.s32 %r58, %r57, %r186;
setp.eq.s32 %p45, %r58, 1;
setp.lt.s32 %p46, %r57, %r28;
and.pred %p47, %p46, %p45;
@%p47 bra $L__BB86_50;
add.s32 %r232, %r237, %r66;
add.s32 %r245, %r232, %r66;
setp.eq.s32 %p48, %r58, 2;
setp.lt.s32 %p49, %r57, %r29;
and.pred %p50, %p49, %p48;
@%p50 bra $L__BB86_50;
setp.eq.s32 %p51, %r58, 0;
setp.lt.s32 %p52, %r57, %r30;
and.pred %p53, %p52, %p51;
selp.b32 %r245, %r237, %r43, %p53;
bra.uni $L__BB86_50;
$L__BB86_41:
{ cvt.rn.f16.f32 %rs15, %f25;}
st.global.u16 [%rd33], %rs15;
{ cvt.rn.f16.f32 %rs22, %f26;}
bra.uni $L__BB86_54;
$L__BB86_47:
setp.lt.s32 %p54, %r57, %r81;
mov.u32 %r245, %r237;
@%p54 bra $L__BB86_50;
add.s32 %r245, %r237, %r66;
setp.lt.s32 %p55, %r57, %r25;
@%p55 bra $L__BB86_50;
add.s32 %r234, %r237, %r66;
add.s32 %r233, %r234, %r66;
setp.lt.s32 %p56, %r57, %r26;
selp.b32 %r245, %r233, %r43, %p56;
$L__BB86_50:
cvt.s64.s32 %rd142, %r245;
$L__BB86_51:
shl.b64 %rd105, %rd142, 2;
add.s64 %rd106, %rd1, %rd105;
ld.global.u32 %r187, [%rd106];
cvt.rn.f32.s32 %f125, %r187;
cvt.u32.u64 %r188, %rd32;
cvt.rn.f32.s32 %f126, %r188;
mov.f32 %f127, 0f40000000;
div.approx.ftz.f32 %f128, %f126, %f127;
lg2.approx.ftz.f32 %f129, %f39;
mul.ftz.f32 %f130, %f128, %f129;
ex2.approx.ftz.f32 %f131, %f130;
mul.ftz.f32 %f132, %f131, %f125;
mov.f32 %f133, 0f3F800000;
div.approx.ftz.f32 %f27, %f132, %f133;
mul.ftz.f32 %f169, %f27, %f34;
setp.eq.ftz.f32 %p57, %f35, 0f00000000;
mov.f32 %f168, %f36;
@%p57 bra $L__BB86_53;
shr.u32 %r190, %r188, 31;
add.s32 %r191, %r188, %r190;
shr.s32 %r192, %r191, 1;
cvt.rn.f32.s32 %f134, %r192;
sub.ftz.f32 %f135, %f134, %f37;
mov.f32 %f136, 0f3A83126F;
max.ftz.f32 %f137, %f136, %f3;
div.approx.ftz.f32 %f138, %f135, %f137;
mov.f32 %f139, 0f00000000;
max.ftz.f32 %f140, %f139, %f138;
min.ftz.f32 %f142, %f133, %f140;
sub.ftz.f32 %f143, %f133, %f142;
mul.ftz.f32 %f144, %f143, %f35;
sub.ftz.f32 %f145, %f133, %f144;
mul.ftz.f32 %f146, %f169, %f145;
fma.rn.ftz.f32 %f169, %f27, %f144, %f146;
lg2.approx.ftz.f32 %f147, %f4;
mul.ftz.f32 %f148, %f147, 0f3F317218;
fma.rn.ftz.f32 %f149, %f148, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f168, %f149, %f36;
$L__BB86_53:
cos.approx.ftz.f32 %f152, %f169;
mul.ftz.f32 %f153, %f168, %f152;
sin.approx.ftz.f32 %f154, %f169;
mul.ftz.f32 %f155, %f168, %f154;
mul.ftz.f32 %f156, %f25, %f153;
mul.ftz.f32 %f157, %f26, %f155;
sub.ftz.f32 %f150, %f156, %f157;
{ cvt.rn.f16.f32 %rs17, %f150;}
st.global.u16 [%rd33], %rs17;
mul.ftz.f32 %f158, %f25, %f155;
fma.rn.ftz.f32 %f151, %f26, %f153, %f158;
{ cvt.rn.f16.f32 %rs22, %f151;}
$L__BB86_54:
st.global.u16 [%rd33+2], %rs22;
cvt.u32.u64 %r193, %rd32;
add.s32 %r244, %r193, 128;
setp.lt.s32 %p58, %r244, %r65;
@%p58 bra $L__BB86_40;
$L__BB86_55:
mov.u32 %r194, %nctaid.y;
bar.sync 0;
add.s32 %r237, %r237, %r194;
setp.lt.s32 %p59, %r237, %r66;
@%p59 bra $L__BB86_4;
$L__BB86_56:
ld.param.u32 %r196, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
mov.u32 %r195, %nctaid.z;
add.s32 %r236, %r236, %r195;
setp.lt.s32 %p60, %r236, %r196;
@%p60 bra $L__BB86_2;
$L__BB86_57:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb(
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<62>;
.reg .b16 %rs<23>;
.reg .f32 %f<170>;
.reg .b32 %r<246>;
.reg .b64 %rd<143>;
ld.param.s8 %rs10, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33];
ld.param.s8 %rs9, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32];
ld.param.u64 %rd46, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0];
ld.param.u64 %rd47, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r66, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r67, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd39, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd48, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12];
ld.param.u32 %r80, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20];
ld.param.u64 %rd49, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26];
ld.param.u64 %rd45, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29];
ld.param.u32 %r85, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
ld.param.u32 %r84, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r83, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r82, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r81, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r70, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r69, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r68, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16];
cvta.to.global.u64 %rd1, %rd49;
cvta.to.global.u64 %rd2, %rd47;
cvta.to.global.u64 %rd3, %rd48;
cvta.to.global.u64 %rd4, %rd46;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r236, %ctaid.z;
setp.ge.s32 %p1, %r236, %r67;
@%p1 bra $L__BB88_57;
mov.u32 %r4, %ctaid.y;
cvt.s64.s32 %rd50, %r1;
shr.u32 %r86, %r2, 3;
and.b32 %r87, %r86, 536870908;
mov.u32 %r88, s_sum;
add.s32 %r15, %r88, %r87;
and.b32 %r16, %r2, 31;
shl.b32 %r89, %r2, 2;
and.b32 %r90, %r89, 124;
add.s32 %r17, %r88, %r90;
mul.lo.s64 %rd6, %rd50, %rd39;
shl.b32 %r18, %r2, 1;
cvt.s64.s32 %rd7, %r85;
shr.u32 %r91, %r80, 31;
add.s32 %r92, %r80, %r91;
shr.s32 %r20, %r92, 1;
add.s32 %r25, %r81, %r82;
add.s32 %r26, %r25, %r83;
add.s32 %r27, %r26, %r84;
sub.ftz.f32 %f3, %f38, %f37;
rcp.approx.ftz.f32 %f4, %f34;
mul.lo.s32 %r28, %r82, 3;
mul.lo.s32 %r29, %r83, 3;
mul.lo.s32 %r30, %r81, 3;
not.b32 %r93, %r2;
add.s32 %r31, %r93, %r65;
shr.u32 %r94, %r31, 8;
add.s32 %r95, %r94, 1;
and.b32 %r32, %r95, 3;
cvt.s64.s32 %rd8, %r2;
cvta.to.global.u64 %rd10, %rd45;
$L__BB88_2:
setp.ge.s32 %p2, %r4, %r66;
@%p2 bra $L__BB88_56;
ld.param.u64 %rd110, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd109, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd108, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15];
ld.param.u32 %r199, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r198, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r197, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19];
ld.param.u64 %rd107, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7];
mov.u32 %r237, %r4;
$L__BB88_4:
mov.u32 %r216, %ctaid.x;
mul.hi.u32 %r215, %r236, %r197;
add.s32 %r214, %r215, %r236;
shr.u32 %r213, %r214, %r198;
mul.lo.s32 %r212, %r213, %r199;
sub.s32 %r211, %r236, %r212;
cvt.u64.u32 %rd122, %r211;
mul.lo.s64 %rd121, %rd122, %rd108;
ld.param.u32 %r210, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17];
mul.hi.u32 %r209, %r216, %r210;
ld.param.u32 %r208, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+4];
add.s32 %r207, %r209, %r216;
ld.param.u32 %r206, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+8];
shr.u32 %r205, %r207, %r208;
mul.lo.s32 %r204, %r205, %r206;
sub.s32 %r203, %r216, %r204;
cvt.u64.u32 %rd120, %r203;
mul.lo.s64 %rd119, %rd120, %rd109;
ld.param.u64 %rd118, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14];
ld.param.u32 %r202, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r201, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r200, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18];
cvt.s64.s32 %rd117, %r236;
ld.param.u64 %rd116, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd115, %r216;
mul.lo.s64 %rd114, %rd115, %rd116;
mul.lo.s64 %rd113, %rd117, %rd107;
add.s64 %rd112, %rd113, %rd114;
ld.param.u64 %rd111, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd16, %r237;
mul.lo.s64 %rd17, %rd16, %rd111;
add.s64 %rd18, %rd112, %rd17;
mul.hi.u32 %r106, %r237, %r200;
add.s32 %r107, %r106, %r237;
shr.u32 %r108, %r107, %r201;
mul.lo.s32 %r109, %r108, %r202;
sub.s32 %r110, %r237, %r109;
cvt.u64.u32 %rd58, %r110;
mul.lo.s64 %rd59, %rd58, %rd118;
add.s64 %rd60, %rd59, %rd119;
add.s64 %rd19, %rd60, %rd121;
setp.ge.s32 %p3, %r2, %r65;
mov.f32 %f164, 0f00000000;
@%p3 bra $L__BB88_12;
setp.eq.s32 %p4, %r32, 0;
mov.f32 %f164, 0f00000000;
mov.u32 %r238, %r2;
@%p4 bra $L__BB88_9;
add.s32 %r238, %r2, 256;
setp.eq.s32 %p5, %r32, 1;
add.s64 %rd61, %rd18, %rd8;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd20, %rd4, %rd62;
ld.global.f32 %f43, [%rd20];
fma.rn.ftz.f32 %f164, %f43, %f43, 0f00000000;
@%p5 bra $L__BB88_9;
add.s32 %r238, %r2, 512;
setp.eq.s32 %p6, %r32, 2;
ld.global.f32 %f44, [%rd20+1024];
fma.rn.ftz.f32 %f164, %f44, %f44, %f164;
@%p6 bra $L__BB88_9;
add.s32 %r238, %r2, 768;
ld.global.f32 %f45, [%rd20+2048];
fma.rn.ftz.f32 %f164, %f45, %f45, %f164;
$L__BB88_9:
not.b32 %r223, %r2;
add.s32 %r222, %r223, %r65;
setp.lt.u32 %p7, %r222, 768;
@%p7 bra $L__BB88_12;
ld.param.u64 %rd138, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
cvt.s64.s32 %rd137, %r237;
mul.lo.s64 %rd136, %rd137, %rd138;
mov.u32 %r224, %ctaid.x;
ld.param.u64 %rd135, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
cvt.s64.s32 %rd134, %r224;
mul.lo.s64 %rd133, %rd134, %rd135;
shl.b64 %rd132, %rd133, 2;
cvt.s64.s32 %rd131, %r236;
mul.lo.s64 %rd130, %rd131, %rd107;
shl.b64 %rd129, %rd130, 2;
add.s64 %rd128, %rd4, %rd132;
add.s64 %rd127, %rd128, %rd129;
shl.b64 %rd63, %rd136, 2;
add.s64 %rd139, %rd127, %rd63;
mul.wide.s32 %rd22, %r238, 4;
$L__BB88_11:
add.s64 %rd64, %rd139, %rd22;
ld.global.f32 %f46, [%rd64];
fma.rn.ftz.f32 %f47, %f46, %f46, %f164;
ld.global.f32 %f48, [%rd64+1024];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd64+2048];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd64+3072];
fma.rn.ftz.f32 %f164, %f52, %f52, %f51;
add.s64 %rd139, %rd139, 4096;
add.s32 %r238, %r238, 1024;
setp.lt.s32 %p8, %r238, %r65;
@%p8 bra $L__BB88_11;
$L__BB88_12:
mov.b32 %r111, %f164;
mov.u32 %r112, 31;
mov.u32 %r113, 16;
mov.u32 %r114, -1;
shfl.sync.bfly.b32 %r115|%p9, %r111, %r113, %r112, %r114;
mov.b32 %f53, %r115;
add.ftz.f32 %f54, %f164, %f53;
mov.b32 %r116, %f54;
mov.u32 %r117, 8;
shfl.sync.bfly.b32 %r118|%p10, %r116, %r117, %r112, %r114;
mov.b32 %f55, %r118;
add.ftz.f32 %f56, %f54, %f55;
mov.b32 %r119, %f56;
mov.u32 %r120, 4;
shfl.sync.bfly.b32 %r121|%p11, %r119, %r120, %r112, %r114;
mov.b32 %f57, %r121;
add.ftz.f32 %f58, %f56, %f57;
mov.b32 %r122, %f58;
mov.u32 %r123, 2;
shfl.sync.bfly.b32 %r124|%p12, %r122, %r123, %r112, %r114;
mov.b32 %f59, %r124;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r125, %f60;
mov.u32 %r126, 1;
shfl.sync.bfly.b32 %r127|%p13, %r125, %r126, %r112, %r114;
mov.b32 %f61, %r127;
add.ftz.f32 %f13, %f60, %f61;
setp.ne.s32 %p14, %r16, 0;
@%p14 bra $L__BB88_14;
st.shared.f32 [%r15], %f13;
$L__BB88_14:
setp.gt.u32 %p15, %r16, 7;
bar.sync 0;
mov.f32 %f165, 0f00000000;
@%p15 bra $L__BB88_16;
ld.shared.f32 %f165, [%r17];
$L__BB88_16:
ld.param.u32 %r235, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
cvt.s64.s32 %rd126, %r236;
mul.lo.s64 %rd125, %rd126, %rd110;
add.s64 %rd124, %rd125, %rd6;
ld.param.u64 %rd123, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f160, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11];
cvt.rn.f32.s32 %f159, %r65;
mov.b32 %r128, %f165;
mov.u32 %r129, 31;
mov.u32 %r130, 16;
mov.u32 %r131, -1;
shfl.sync.bfly.b32 %r132|%p16, %r128, %r130, %r129, %r131;
mov.b32 %f63, %r132;
add.ftz.f32 %f64, %f165, %f63;
mov.b32 %r133, %f64;
mov.u32 %r134, 8;
shfl.sync.bfly.b32 %r135|%p17, %r133, %r134, %r129, %r131;
mov.b32 %f65, %r135;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r136, %f66;
mov.u32 %r137, 4;
shfl.sync.bfly.b32 %r138|%p18, %r136, %r137, %r129, %r131;
mov.b32 %f67, %r138;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r139, %f68;
mov.u32 %r140, 2;
shfl.sync.bfly.b32 %r141|%p19, %r139, %r140, %r129, %r131;
mov.b32 %f69, %r141;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r142, %f70;
mov.u32 %r143, 1;
shfl.sync.bfly.b32 %r144|%p20, %r142, %r143, %r129, %r131;
mov.b32 %f71, %r144;
add.ftz.f32 %f72, %f70, %f71;
div.approx.ftz.f32 %f73, %f72, %f159;
add.ftz.f32 %f74, %f73, %f160;
rsqrt.approx.ftz.f32 %f16, %f74;
mul.lo.s64 %rd65, %rd16, %rd123;
add.s64 %rd140, %rd124, %rd65;
setp.eq.s32 %p21, %r235, 0;
@%p21 bra $L__BB88_18;
shl.b64 %rd66, %rd16, 3;
add.s64 %rd67, %rd10, %rd66;
ld.global.u64 %rd68, [%rd67];
mul.lo.s64 %rd69, %rd68, %rd7;
add.s64 %rd140, %rd69, %rd6;
$L__BB88_18:
setp.ge.s32 %p22, %r18, %r65;
@%p22 bra $L__BB88_55;
ld.param.s8 %rs20, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31];
or.b16 %rs19, %rs9, %rs20;
setp.eq.s16 %p23, %rs19, 0;
add.s32 %r41, %r237, %r66;
add.s32 %r42, %r41, %r66;
add.s32 %r43, %r42, %r66;
@%p23 bra $L__BB88_39;
mov.u32 %r240, %r18;
$L__BB88_21:
setp.lt.s32 %p24, %r240, %r80;
@%p24 bra $L__BB88_23;
bra.uni $L__BB88_22;
$L__BB88_23:
shr.u32 %r145, %r240, 31;
add.s32 %r146, %r240, %r145;
shr.s32 %r241, %r146, 1;
add.s32 %r242, %r241, %r20;
bra.uni $L__BB88_24;
$L__BB88_22:
add.s32 %r242, %r240, 1;
mov.u32 %r241, %r240;
$L__BB88_24:
setp.lt.s32 %p61, %r240, %r80;
cvt.s64.s32 %rd70, %r241;
add.s64 %rd71, %rd18, %rd70;
shl.b64 %rd72, %rd71, 2;
add.s64 %rd73, %rd4, %rd72;
ld.global.f32 %f75, [%rd73];
mul.ftz.f32 %f76, %f16, %f75;
mul.hi.u32 %r147, %r241, %r68;
add.s32 %r148, %r147, %r241;
shr.u32 %r149, %r148, %r69;
mul.lo.s32 %r150, %r149, %r70;
sub.s32 %r151, %r241, %r150;
cvt.u64.u32 %rd74, %r151;
add.s64 %rd75, %rd19, %rd74;
shl.b64 %rd76, %rd75, 2;
add.s64 %rd77, %rd3, %rd76;
ld.global.f32 %f77, [%rd77];
mul.ftz.f32 %f17, %f76, %f77;
cvt.s64.s32 %rd28, %r242;
add.s64 %rd78, %rd18, %rd28;
shl.b64 %rd79, %rd78, 2;
add.s64 %rd80, %rd4, %rd79;
ld.global.f32 %f78, [%rd80];
mul.ftz.f32 %f79, %f16, %f78;
mul.hi.u32 %r152, %r242, %r68;
add.s32 %r153, %r152, %r242;
shr.u32 %r154, %r153, %r69;
mul.lo.s32 %r155, %r154, %r70;
sub.s32 %r156, %r242, %r155;
cvt.u64.u32 %rd81, %r156;
add.s64 %rd82, %rd19, %rd81;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd3, %rd83;
ld.global.f32 %f80, [%rd84];
mul.ftz.f32 %f18, %f79, %f80;
add.s64 %rd85, %rd140, %rd70;
shl.b64 %rd86, %rd85, 1;
add.s64 %rd29, %rd2, %rd86;
@%p61 bra $L__BB88_26;
bra.uni $L__BB88_25;
$L__BB88_26:
setp.eq.s16 %p26, %rs9, 0;
mov.u64 %rd141, %rd16;
@%p26 bra $L__BB88_35;
setp.eq.s16 %p27, %rs10, 0;
shr.u32 %r157, %r240, 31;
add.s32 %r158, %r240, %r157;
shr.s32 %r159, %r158, 1;
rem.s32 %r50, %r159, %r27;
@%p27 bra $L__BB88_31;
add.s32 %r243, %r237, %r66;
mul.hi.s32 %r160, %r50, 1431655766;
shr.u32 %r161, %r160, 31;
add.s32 %r162, %r160, %r161;
mul.lo.s32 %r163, %r162, 3;
sub.s32 %r51, %r50, %r163;
setp.eq.s32 %p28, %r51, 1;
setp.lt.s32 %p29, %r50, %r28;
and.pred %p30, %p29, %p28;
@%p30 bra $L__BB88_34;
add.s32 %r228, %r237, %r66;
add.s32 %r243, %r228, %r66;
setp.eq.s32 %p31, %r51, 2;
setp.lt.s32 %p32, %r50, %r29;
and.pred %p33, %p32, %p31;
@%p33 bra $L__BB88_34;
setp.eq.s32 %p34, %r51, 0;
setp.lt.s32 %p35, %r50, %r30;
and.pred %p36, %p35, %p34;
selp.b32 %r243, %r237, %r43, %p36;
bra.uni $L__BB88_34;
$L__BB88_25:
{ cvt.rn.f16.f32 %rs11, %f17;}
st.global.u16 [%rd29], %rs11;
{ cvt.rn.f16.f32 %rs21, %f18;}
bra.uni $L__BB88_38;
$L__BB88_31:
setp.lt.s32 %p37, %r50, %r81;
mov.u32 %r243, %r237;
@%p37 bra $L__BB88_34;
add.s32 %r243, %r237, %r66;
setp.lt.s32 %p38, %r50, %r25;
@%p38 bra $L__BB88_34;
add.s32 %r230, %r237, %r66;
add.s32 %r229, %r230, %r66;
setp.lt.s32 %p39, %r50, %r26;
selp.b32 %r243, %r229, %r43, %p39;
$L__BB88_34:
cvt.s64.s32 %rd141, %r243;
$L__BB88_35:
shl.b64 %rd87, %rd141, 2;
add.s64 %rd88, %rd1, %rd87;
ld.global.u32 %r164, [%rd88];
cvt.rn.f32.s32 %f83, %r164;
cvt.rn.f32.s32 %f84, %r240;
mov.f32 %f85, 0f40000000;
div.approx.ftz.f32 %f86, %f84, %f85;
lg2.approx.ftz.f32 %f87, %f39;
mul.ftz.f32 %f88, %f86, %f87;
ex2.approx.ftz.f32 %f89, %f88;
mul.ftz.f32 %f90, %f89, %f83;
mov.f32 %f91, 0f3F800000;
div.approx.ftz.f32 %f19, %f90, %f91;
mul.ftz.f32 %f167, %f19, %f34;
setp.eq.ftz.f32 %p40, %f35, 0f00000000;
mov.f32 %f166, %f36;
@%p40 bra $L__BB88_37;
shr.u32 %r165, %r240, 31;
add.s32 %r166, %r240, %r165;
shr.s32 %r167, %r166, 1;
cvt.rn.f32.s32 %f92, %r167;
sub.ftz.f32 %f93, %f92, %f37;
mov.f32 %f94, 0f3A83126F;
max.ftz.f32 %f95, %f94, %f3;
div.approx.ftz.f32 %f96, %f93, %f95;
mov.f32 %f97, 0f00000000;
max.ftz.f32 %f98, %f97, %f96;
min.ftz.f32 %f100, %f91, %f98;
sub.ftz.f32 %f101, %f91, %f100;
mul.ftz.f32 %f102, %f101, %f35;
sub.ftz.f32 %f103, %f91, %f102;
mul.ftz.f32 %f104, %f167, %f103;
fma.rn.ftz.f32 %f167, %f19, %f102, %f104;
lg2.approx.ftz.f32 %f105, %f4;
mul.ftz.f32 %f106, %f105, 0f3F317218;
fma.rn.ftz.f32 %f107, %f106, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f166, %f107, %f36;
)PTX"
R"PTX($L__BB88_37:
cos.approx.ftz.f32 %f110, %f167;
mul.ftz.f32 %f111, %f166, %f110;
sin.approx.ftz.f32 %f112, %f167;
mul.ftz.f32 %f113, %f166, %f112;
mul.ftz.f32 %f114, %f17, %f111;
mul.ftz.f32 %f115, %f18, %f113;
sub.ftz.f32 %f108, %f114, %f115;
{ cvt.rn.f16.f32 %rs13, %f108;}
st.global.u16 [%rd29], %rs13;
mul.ftz.f32 %f116, %f17, %f113;
fma.rn.ftz.f32 %f109, %f18, %f111, %f116;
{ cvt.rn.f16.f32 %rs21, %f109;}
$L__BB88_38:
add.s64 %rd89, %rd140, %rd28;
shl.b64 %rd90, %rd89, 1;
add.s64 %rd91, %rd2, %rd90;
st.global.u16 [%rd91], %rs21;
add.s32 %r240, %r240, 512;
setp.lt.s32 %p41, %r240, %r65;
@%p41 bra $L__BB88_21;
bra.uni $L__BB88_55;
$L__BB88_39:
mov.u32 %r244, %r18;
$L__BB88_40:
cvt.s64.s32 %rd32, %r244;
add.s64 %rd92, %rd18, %rd32;
shl.b64 %rd93, %rd92, 2;
add.s64 %rd94, %rd4, %rd93;
ld.global.f32 %f117, [%rd94];
mul.ftz.f32 %f118, %f16, %f117;
mul.hi.u32 %r168, %r244, %r68;
add.s32 %r169, %r168, %r244;
shr.u32 %r170, %r169, %r69;
mul.lo.s32 %r171, %r170, %r70;
sub.s32 %r172, %r244, %r171;
cvt.u64.u32 %rd95, %r172;
add.s64 %rd96, %rd19, %rd95;
shl.b64 %rd97, %rd96, 2;
add.s64 %rd98, %rd3, %rd97;
ld.global.f32 %f119, [%rd98];
mul.ftz.f32 %f25, %f118, %f119;
ld.global.f32 %f120, [%rd94+4];
mul.ftz.f32 %f121, %f16, %f120;
add.s32 %r173, %r244, 1;
mul.hi.u32 %r174, %r173, %r68;
add.s32 %r175, %r174, %r173;
shr.u32 %r176, %r175, %r69;
mul.lo.s32 %r177, %r176, %r70;
sub.s32 %r178, %r173, %r177;
cvt.u64.u32 %rd99, %r178;
add.s64 %rd100, %rd19, %rd99;
shl.b64 %rd101, %rd100, 2;
add.s64 %rd102, %rd3, %rd101;
ld.global.f32 %f122, [%rd102];
mul.ftz.f32 %f26, %f121, %f122;
add.s64 %rd103, %rd140, %rd32;
shl.b64 %rd104, %rd103, 1;
add.s64 %rd33, %rd2, %rd104;
setp.lt.s32 %p42, %r244, %r80;
@%p42 bra $L__BB88_42;
bra.uni $L__BB88_41;
$L__BB88_42:
setp.eq.s16 %p43, %rs9, 0;
mov.u64 %rd142, %rd16;
@%p43 bra $L__BB88_51;
cvt.u32.u64 %r179, %rd32;
shr.u32 %r180, %r179, 31;
add.s32 %r181, %r179, %r180;
shr.s32 %r182, %r181, 1;
rem.s32 %r57, %r182, %r27;
setp.eq.s16 %p44, %rs10, 0;
@%p44 bra $L__BB88_47;
add.s32 %r245, %r237, %r66;
mul.hi.s32 %r183, %r57, 1431655766;
shr.u32 %r184, %r183, 31;
add.s32 %r185, %r183, %r184;
mul.lo.s32 %r186, %r185, 3;
sub.s32 %r58, %r57, %r186;
setp.eq.s32 %p45, %r58, 1;
setp.lt.s32 %p46, %r57, %r28;
and.pred %p47, %p46, %p45;
@%p47 bra $L__BB88_50;
add.s32 %r232, %r237, %r66;
add.s32 %r245, %r232, %r66;
setp.eq.s32 %p48, %r58, 2;
setp.lt.s32 %p49, %r57, %r29;
and.pred %p50, %p49, %p48;
@%p50 bra $L__BB88_50;
setp.eq.s32 %p51, %r58, 0;
setp.lt.s32 %p52, %r57, %r30;
and.pred %p53, %p52, %p51;
selp.b32 %r245, %r237, %r43, %p53;
bra.uni $L__BB88_50;
$L__BB88_41:
{ cvt.rn.f16.f32 %rs15, %f25;}
st.global.u16 [%rd33], %rs15;
{ cvt.rn.f16.f32 %rs22, %f26;}
bra.uni $L__BB88_54;
$L__BB88_47:
setp.lt.s32 %p54, %r57, %r81;
mov.u32 %r245, %r237;
@%p54 bra $L__BB88_50;
add.s32 %r245, %r237, %r66;
setp.lt.s32 %p55, %r57, %r25;
@%p55 bra $L__BB88_50;
add.s32 %r234, %r237, %r66;
add.s32 %r233, %r234, %r66;
setp.lt.s32 %p56, %r57, %r26;
selp.b32 %r245, %r233, %r43, %p56;
$L__BB88_50:
cvt.s64.s32 %rd142, %r245;
$L__BB88_51:
shl.b64 %rd105, %rd142, 2;
add.s64 %rd106, %rd1, %rd105;
ld.global.u32 %r187, [%rd106];
cvt.rn.f32.s32 %f125, %r187;
cvt.u32.u64 %r188, %rd32;
cvt.rn.f32.s32 %f126, %r188;
mov.f32 %f127, 0f40000000;
div.approx.ftz.f32 %f128, %f126, %f127;
lg2.approx.ftz.f32 %f129, %f39;
mul.ftz.f32 %f130, %f128, %f129;
ex2.approx.ftz.f32 %f131, %f130;
mul.ftz.f32 %f132, %f131, %f125;
mov.f32 %f133, 0f3F800000;
div.approx.ftz.f32 %f27, %f132, %f133;
mul.ftz.f32 %f169, %f27, %f34;
setp.eq.ftz.f32 %p57, %f35, 0f00000000;
mov.f32 %f168, %f36;
@%p57 bra $L__BB88_53;
shr.u32 %r190, %r188, 31;
add.s32 %r191, %r188, %r190;
shr.s32 %r192, %r191, 1;
cvt.rn.f32.s32 %f134, %r192;
sub.ftz.f32 %f135, %f134, %f37;
mov.f32 %f136, 0f3A83126F;
max.ftz.f32 %f137, %f136, %f3;
div.approx.ftz.f32 %f138, %f135, %f137;
mov.f32 %f139, 0f00000000;
max.ftz.f32 %f140, %f139, %f138;
min.ftz.f32 %f142, %f133, %f140;
sub.ftz.f32 %f143, %f133, %f142;
mul.ftz.f32 %f144, %f143, %f35;
sub.ftz.f32 %f145, %f133, %f144;
mul.ftz.f32 %f146, %f169, %f145;
fma.rn.ftz.f32 %f169, %f27, %f144, %f146;
lg2.approx.ftz.f32 %f147, %f4;
mul.ftz.f32 %f148, %f147, 0f3F317218;
fma.rn.ftz.f32 %f149, %f148, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f168, %f149, %f36;
$L__BB88_53:
cos.approx.ftz.f32 %f152, %f169;
mul.ftz.f32 %f153, %f168, %f152;
sin.approx.ftz.f32 %f154, %f169;
mul.ftz.f32 %f155, %f168, %f154;
mul.ftz.f32 %f156, %f25, %f153;
mul.ftz.f32 %f157, %f26, %f155;
sub.ftz.f32 %f150, %f156, %f157;
{ cvt.rn.f16.f32 %rs17, %f150;}
st.global.u16 [%rd33], %rs17;
mul.ftz.f32 %f158, %f25, %f155;
fma.rn.ftz.f32 %f151, %f26, %f153, %f158;
{ cvt.rn.f16.f32 %rs22, %f151;}
$L__BB88_54:
st.global.u16 [%rd33+2], %rs22;
cvt.u32.u64 %r193, %rd32;
add.s32 %r244, %r193, 512;
setp.lt.s32 %p58, %r244, %r65;
@%p58 bra $L__BB88_40;
$L__BB88_55:
mov.u32 %r194, %nctaid.y;
bar.sync 0;
add.s32 %r237, %r237, %r194;
setp.lt.s32 %p59, %r237, %r66;
@%p59 bra $L__BB88_4;
$L__BB88_56:
ld.param.u32 %r196, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
mov.u32 %r195, %nctaid.z;
add.s32 %r236, %r236, %r195;
setp.lt.s32 %p60, %r236, %r196;
@%p60 bra $L__BB88_2;
$L__BB88_57:
ret;
}

.entry _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil(
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_0,
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_1,
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_2,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_3,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_4,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_5,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_6,
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_7,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_8,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_9,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_10,
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_11
)
{
.local .align 16 .b8 __local_depot4[16];
.reg .b64 %SP;
.reg .b64 %SPL;
.reg .pred %p<8>;
.reg .f32 %f<60>;
.reg .b32 %r<22>;
.reg .b64 %rd<108>;
mov.u64 %SPL, __local_depot4;
ld.param.u64 %rd32, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_0];
ld.param.u64 %rd33, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_1];
ld.param.u64 %rd30, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_2];
ld.param.u32 %r2, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_4];
ld.param.u32 %r4, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_5];
ld.param.u32 %r5, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_6];
ld.param.u64 %rd34, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_7];
ld.param.s32 %rd9, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_8];
ld.param.u32 %r3, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_9];
ld.param.u32 %r6, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_10];
ld.param.u64 %rd31, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_11];
cvta.to.global.u64 %rd35, %rd33;
add.u64 %rd1, %SPL, 0;
cvta.to.global.u64 %rd2, %rd32;
mov.u32 %r7, %ctaid.x;
mul.lo.s32 %r8, %r7, %r4;
cvt.s64.s32 %rd3, %r8;
mov.u32 %r9, %ctaid.y;
cvt.s64.s32 %rd4, %r9;
mul.wide.s32 %rd5, %r9, 128;
cvt.s64.s32 %rd6, %r2;
mul.wide.s32 %rd37, %r9, %r5;
shl.b64 %rd38, %rd37, 5;
cvta.to.global.u64 %rd7, %rd34;
mul.lo.s32 %r10, %r7, %r6;
cvt.s64.s32 %rd8, %r10;
mov.f32 %f57, 0f00000000;
st.local.v4.f32 [%rd1], {%f57, %f57, %f57, %f57};
shr.s32 %r11, %r5, 2;
mov.u32 %r1, %tid.x;
mul.lo.s32 %r12, %r11, %r1;
cvt.s64.s32 %rd39, %r12;
add.s64 %rd40, %rd38, %rd39;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd35, %rd41;
ld.global.nc.f32 %f1, [%rd42];
ld.global.nc.f32 %f2, [%rd42+4];
ld.global.nc.f32 %f3, [%rd42+8];
ld.global.nc.f32 %f4, [%rd42+12];
setp.eq.s64 %p1, %rd30, 0;
@%p1 bra $L__BB4_2;
cvta.to.global.u64 %rd43, %rd30;
cvt.s64.s32 %rd44, %r1;
add.s64 %rd45, %rd5, %rd44;
shl.b64 %rd46, %rd45, 2;
add.s64 %rd47, %rd43, %rd46;
ld.global.nc.f32 %f57, [%rd47];
$L__BB4_2:
setp.lt.s64 %p2, %rd31, 1;
@%p2 bra $L__BB4_14;
mul.lo.s64 %rd49, %rd5, %rd6;
add.s64 %rd50, %rd49, %rd3;
add.s64 %rd11, %rd2, %rd50;
shr.s32 %r13, %r2, 2;
mul.lo.s32 %r14, %r13, %r1;
cvt.s64.s32 %rd12, %r14;
shr.s32 %r15, %r3, 2;
cvt.s64.s32 %rd13, %r15;
cvt.s64.s32 %rd14, %r1;
and.b64 %rd15, %rd31, 1;
mul.wide.s32 %rd51, %r14, 4;
add.s64 %rd16, %rd11, %rd51;
setp.eq.s64 %p3, %rd31, 1;
mov.u64 %rd107, 0;
@%p3 bra $L__BB4_9;
sub.s64 %rd17, %rd15, %rd31;
mul.lo.s64 %rd53, %rd4, %rd6;
shl.b64 %rd54, %rd53, 5;
add.s64 %rd55, %rd54, %rd12;
shl.b64 %rd56, %rd55, 2;
add.s64 %rd57, %rd2, %rd56;
add.s64 %rd58, %rd57, %rd3;
add.s64 %rd105, %rd58, 16;
shl.b64 %rd19, %rd13, 2;
mul.lo.s64 %rd59, %rd4, %rd9;
shl.b64 %rd60, %rd59, 5;
add.s64 %rd61, %rd60, %rd14;
shl.b64 %rd62, %rd61, 2;
add.s64 %rd63, %rd7, %rd62;
add.s64 %rd104, %rd63, %rd8;
shl.b64 %rd21, %rd13, 3;
mov.u64 %rd107, 0;
$L__BB4_5:
setp.eq.s64 %p4, %rd107, 0;
@%p4 bra $L__BB4_7;
ld.global.nc.f32 %f58, [%rd105+-4];
shl.b64 %rd64, %rd107, 2;
add.s64 %rd65, %rd64, -4;
and.b64 %rd66, %rd65, 12;
add.s64 %rd67, %rd1, %rd66;
st.local.f32 [%rd67], %f58;
bra.uni $L__BB4_8;
$L__BB4_7:
ld.global.nc.f32 %f14, [%rd16+12];
mov.b32 %r16, %f14;
ld.global.nc.f32 %f15, [%rd16+8];
ld.global.nc.f32 %f16, [%rd16+4];
ld.global.nc.f32 %f17, [%rd16];
st.local.v4.f32 [%rd1], {%f17, %f16, %f15, %f14};
mov.b64 %rd68, {%r17, %r16};
shr.u64 %rd69, %rd68, 32;
cvt.u32.u64 %r18, %rd69;
mov.b32 %f58, %r18;
$L__BB4_8:
shl.b64 %rd70, %rd107, 2;
and.b64 %rd71, %rd70, 8;
add.s64 %rd72, %rd1, %rd71;
ld.local.f32 %f18, [%rd72];
fma.rn.ftz.f32 %f19, %f18, %f1, 0f00000000;
add.s64 %rd73, %rd70, 4;
and.b64 %rd74, %rd73, 12;
add.s64 %rd75, %rd1, %rd74;
ld.local.f32 %f20, [%rd75];
fma.rn.ftz.f32 %f21, %f20, %f2, %f19;
xor.b64 %rd76, %rd71, 8;
add.s64 %rd77, %rd1, %rd76;
ld.local.f32 %f22, [%rd77];
fma.rn.ftz.f32 %f23, %f22, %f3, %f21;
fma.rn.ftz.f32 %f24, %f58, %f4, %f23;
add.ftz.f32 %f25, %f57, %f24;
mul.ftz.f32 %f26, %f25, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f27, %f26;
add.ftz.f32 %f28, %f27, 0f3F800000;
div.approx.ftz.f32 %f29, %f25, %f28;
st.global.f32 [%rd104], %f29;
ld.global.nc.f32 %f30, [%rd105];
st.local.f32 [%rd72], %f30;
fma.rn.ftz.f32 %f31, %f20, %f1, 0f00000000;
ld.local.f32 %f32, [%rd77];
fma.rn.ftz.f32 %f33, %f32, %f2, %f31;
fma.rn.ftz.f32 %f34, %f58, %f3, %f33;
fma.rn.ftz.f32 %f35, %f30, %f4, %f34;
add.ftz.f32 %f36, %f57, %f35;
mul.ftz.f32 %f37, %f36, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f38, %f37;
add.ftz.f32 %f39, %f38, 0f3F800000;
div.approx.ftz.f32 %f40, %f36, %f39;
add.s64 %rd78, %rd104, %rd19;
st.global.f32 [%rd78], %f40;
add.s64 %rd107, %rd107, 2;
add.s64 %rd79, %rd17, %rd107;
add.s64 %rd105, %rd105, 8;
add.s64 %rd104, %rd104, %rd21;
setp.ne.s64 %p5, %rd79, 0;
@%p5 bra $L__BB4_5;
$L__BB4_9:
setp.eq.s64 %p6, %rd15, 0;
mul.lo.s64 %rd80, %rd5, %rd9;
add.s64 %rd81, %rd80, %rd8;
add.s64 %rd29, %rd7, %rd81;
@%p6 bra $L__BB4_14;
setp.eq.s64 %p7, %rd107, 0;
@%p7 bra $L__BB4_12;
add.s64 %rd82, %rd107, %rd12;
shl.b64 %rd83, %rd82, 2;
add.s64 %rd84, %rd11, %rd83;
ld.global.nc.f32 %f59, [%rd84+12];
shl.b64 %rd85, %rd107, 2;
add.s64 %rd86, %rd85, -4;
and.b64 %rd87, %rd86, 12;
add.s64 %rd88, %rd1, %rd87;
st.local.f32 [%rd88], %f59;
bra.uni $L__BB4_13;
$L__BB4_12:
ld.global.nc.f32 %f41, [%rd16+12];
mov.b32 %r19, %f41;
ld.global.nc.f32 %f42, [%rd16+8];
ld.global.nc.f32 %f43, [%rd16+4];
ld.global.nc.f32 %f44, [%rd16];
st.local.v4.f32 [%rd1], {%f44, %f43, %f42, %f41};
mov.b64 %rd89, {%r20, %r19};
shr.u64 %rd90, %rd89, 32;
cvt.u32.u64 %r21, %rd90;
mov.b32 %f59, %r21;
$L__BB4_13:
shl.b64 %rd91, %rd107, 2;
and.b64 %rd92, %rd91, 12;
add.s64 %rd93, %rd1, %rd92;
ld.local.f32 %f45, [%rd93];
fma.rn.ftz.f32 %f46, %f45, %f1, 0f00000000;
add.s64 %rd94, %rd91, 4;
and.b64 %rd95, %rd94, 12;
add.s64 %rd96, %rd1, %rd95;
ld.local.f32 %f47, [%rd96];
fma.rn.ftz.f32 %f48, %f47, %f2, %f46;
add.s64 %rd97, %rd91, 8;
and.b64 %rd98, %rd97, 12;
add.s64 %rd99, %rd1, %rd98;
ld.local.f32 %f49, [%rd99];
fma.rn.ftz.f32 %f50, %f49, %f3, %f48;
fma.rn.ftz.f32 %f51, %f59, %f4, %f50;
add.ftz.f32 %f52, %f57, %f51;
mul.ftz.f32 %f53, %f52, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f54, %f53;
add.ftz.f32 %f55, %f54, 0f3F800000;
div.approx.ftz.f32 %f56, %f52, %f55;
mul.lo.s64 %rd100, %rd107, %rd13;
add.s64 %rd101, %rd100, %rd14;
shl.b64 %rd102, %rd101, 2;
add.s64 %rd103, %rd29, %rd102;
st.global.f32 [%rd103], %f56;
$L__BB4_14:
ret;
}

.entry _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll(
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_0,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_1,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_2,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_3,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_4,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_5,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_6
)
{
.reg .pred %p<4>;
.reg .f32 %f<8>;
.reg .b32 %r<9>;
.reg .b64 %rd<36>;
ld.param.u64 %rd8, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_0];
ld.param.u64 %rd9, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_1];
ld.param.u64 %rd10, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_2];
ld.param.u64 %rd14, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_3];
ld.param.u64 %rd11, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_4];
ld.param.u64 %rd12, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_5];
ld.param.u64 %rd13, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_6];
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd15, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd16, %r3;
add.s64 %rd1, %rd15, %rd16;
setp.ge.s64 %p1, %rd1, %rd14;
@%p1 bra $L__BB164_5;
or.b64 %rd17, %rd1, %rd11;
and.b64 %rd18, %rd17, -4294967296;
setp.eq.s64 %p2, %rd18, 0;
@%p2 bra $L__BB164_3;
div.s64 %rd34, %rd1, %rd11;
mul.lo.s64 %rd19, %rd34, %rd11;
sub.s64 %rd35, %rd1, %rd19;
bra.uni $L__BB164_4;
$L__BB164_3:
cvt.u32.u64 %r4, %rd11;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
mul.lo.s32 %r7, %r6, %r4;
sub.s32 %r8, %r5, %r7;
cvt.u64.u32 %rd34, %r6;
cvt.u64.u32 %rd35, %r8;
$L__BB164_4:
mul.lo.s64 %rd20, %rd34, %rd12;
add.s64 %rd21, %rd20, %rd35;
mul.lo.s64 %rd22, %rd34, %rd13;
add.s64 %rd23, %rd22, %rd35;
setp.eq.s64 %p3, %rd12, %rd13;
selp.b64 %rd24, %rd21, %rd23, %p3;
cvta.to.global.u64 %rd25, %rd8;
shl.b64 %rd26, %rd21, 2;
add.s64 %rd27, %rd25, %rd26;
ld.global.f32 %f1, [%rd27];
mul.ftz.f32 %f2, %f1, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f3, %f2;
add.ftz.f32 %f4, %f3, 0f3F800000;
div.approx.ftz.f32 %f5, %f1, %f4;
cvta.to.global.u64 %rd28, %rd9;
shl.b64 %rd29, %rd24, 2;
add.s64 %rd30, %rd28, %rd29;
ld.global.f32 %f6, [%rd30];
mul.ftz.f32 %f7, %f5, %f6;
cvta.to.global.u64 %rd31, %rd10;
shl.b64 %rd32, %rd1, 2;
add.s64 %rd33, %rd31, %rd32;
st.global.f32 [%rd33], %f7;
$L__BB164_5:
ret;
}

.entry _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll(
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_0,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_1,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_2,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_3,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_4,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_5,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_6
)
{
.reg .pred %p<4>;
.reg .f32 %f<8>;
.reg .b32 %r<9>;
.reg .b64 %rd<36>;
ld.param.u64 %rd8, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_0];
ld.param.u64 %rd9, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_1];
ld.param.u64 %rd10, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_2];
ld.param.u64 %rd14, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_3];
ld.param.u64 %rd11, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_4];
ld.param.u64 %rd12, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_5];
ld.param.u64 %rd13, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_6];
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd15, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd16, %r3;
add.s64 %rd1, %rd15, %rd16;
setp.ge.s64 %p1, %rd1, %rd14;
@%p1 bra $L__BB183_5;
or.b64 %rd17, %rd1, %rd11;
and.b64 %rd18, %rd17, -4294967296;
setp.eq.s64 %p2, %rd18, 0;
@%p2 bra $L__BB183_3;
div.s64 %rd34, %rd1, %rd11;
mul.lo.s64 %rd19, %rd34, %rd11;
sub.s64 %rd35, %rd1, %rd19;
bra.uni $L__BB183_4;
$L__BB183_3:
cvt.u32.u64 %r4, %rd11;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
mul.lo.s32 %r7, %r6, %r4;
sub.s32 %r8, %r5, %r7;
cvt.u64.u32 %rd34, %r6;
cvt.u64.u32 %rd35, %r8;
$L__BB183_4:
mul.lo.s64 %rd20, %rd34, %rd12;
add.s64 %rd21, %rd20, %rd35;
mul.lo.s64 %rd22, %rd34, %rd13;
add.s64 %rd23, %rd22, %rd35;
setp.eq.s64 %p3, %rd12, %rd13;
selp.b64 %rd24, %rd21, %rd23, %p3;
cvta.to.global.u64 %rd25, %rd8;
shl.b64 %rd26, %rd21, 2;
add.s64 %rd27, %rd25, %rd26;
ld.global.f32 %f1, [%rd27];
mul.ftz.f32 %f2, %f1, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f3, %f2;
add.ftz.f32 %f4, %f3, 0f3F800000;
rcp.approx.ftz.f32 %f5, %f4;
cvta.to.global.u64 %rd28, %rd9;
shl.b64 %rd29, %rd24, 2;
add.s64 %rd30, %rd28, %rd29;
ld.global.f32 %f6, [%rd30];
mul.ftz.f32 %f7, %f6, %f5;
cvta.to.global.u64 %rd31, %rd10;
shl.b64 %rd32, %rd1, 2;
add.s64 %rd33, %rd31, %rd32;
st.global.f32 [%rd33], %f7;
$L__BB183_5:
ret;
}
)PTX"
