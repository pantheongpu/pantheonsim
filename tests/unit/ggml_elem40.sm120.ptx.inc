R"PTX(.version 9.0
.target sm_120a
.address_size 64
.extern .shared .align 16 .b8 s_sum[];
.extern .shared .align 16 .b8 data_mmv[];

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_(
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_1,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2,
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
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22
)
{
.reg .pred %p<15>;
.reg .b32 %r<94>;
.reg .b32 %f<6>;
.reg .b64 %rd<42>;
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+8];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+4];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+8];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+4];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+8];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+4];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+8];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+4];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+4];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2];
ld.param.u32 %r14, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4];
ld.param.u32 %r42, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5];
ld.param.u32 %r44, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+8];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21];
ld.param.u64 %rd9, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22];
cvta.to.global.u64 %rd1, %rd8;
cvta.to.global.u64 %rd2, %rd9;
griddepcontrol.launch_dependents;
mov.u32 %r1, %ntid.x;
mov.u32 %r46, %ctaid.x;
mov.u32 %r47, %tid.x;
mad.lo.s32 %r92, %r1, %r46, %r47;
mov.u32 %r48, %ntid.y;
mov.u32 %r49, %ctaid.y;
mov.u32 %r50, %tid.y;
mad.lo.s32 %r51, %r48, %r49, %r50;
mov.u32 %r52, %ntid.z;
mov.u32 %r53, %ctaid.z;
mov.u32 %r54, %tid.z;
mad.lo.s32 %r55, %r52, %r53, %r54;
mul.hi.u32 %r57, %r55, %r39;
add.s32 %r58, %r57, %r55;
shr.u32 %r59, %r58, %r38;
mul.lo.s32 %r60, %r59, %r44;
sub.s32 %r5, %r55, %r60;
setp.ge.u32 %p1, %r92, %r14;
setp.ge.u32 %p2, %r51, %r40;
or.pred %p3, %p1, %p2;
setp.ge.u32 %p4, %r59, %r42;
or.pred %p5, %p3, %p4;
setp.ge.u32 %p6, %r5, %r44;
or.pred %p7, %p5, %p6;
@%p7 bra $L__BB13_4;
ld.param.u32 %r91, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20];
ld.param.u32 %r90, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15];
ld.param.u32 %r89, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11];
mul.hi.u32 %r61, %r51, %r18;
add.s32 %r62, %r61, %r51;
shr.u32 %r63, %r62, %r19;
mul.lo.s32 %r64, %r63, %r20;
sub.s32 %r65, %r51, %r64;
mul.hi.u32 %r66, %r59, %r21;
add.s32 %r67, %r66, %r59;
shr.u32 %r68, %r67, %r22;
mul.lo.s32 %r69, %r68, %r23;
sub.s32 %r70, %r59, %r69;
mul.hi.u32 %r71, %r5, %r24;
add.s32 %r72, %r71, %r5;
shr.u32 %r73, %r72, %r25;
mul.lo.s32 %r74, %r73, %r26;
sub.s32 %r75, %r5, %r74;
mul.wide.u32 %rd10, %r33, %r5;
mul.wide.u32 %rd11, %r32, %r59;
mul.wide.u32 %rd12, %r90, %r51;
mul.wide.u32 %rd13, %r37, %r75;
mul.wide.u32 %rd14, %r91, %r70;
mul.wide.u32 %rd15, %r35, %r65;
mul.wide.u32 %rd16, %r29, %r5;
mul.wide.u32 %rd17, %r28, %r59;
mul.wide.u32 %rd18, %r89, %r51;
setp.eq.s64 %p8, %rd7, 0;
mov.u32 %r76, %nctaid.x;
mul.lo.s32 %r6, %r1, %r76;
griddepcontrol.wait;
add.s64 %rd19, %rd11, %rd12;
add.s64 %rd3, %rd19, %rd10;
add.s64 %rd20, %rd14, %rd15;
add.s64 %rd4, %rd20, %rd13;
add.s64 %rd21, %rd17, %rd18;
add.s64 %rd5, %rd21, %rd16;
@%p8 bra $L__BB13_5;
cvta.to.global.u64 %rd6, %rd7;
$L__BB13_3:
mul.hi.u32 %r77, %r92, %r15;
add.s32 %r78, %r77, %r92;
shr.u32 %r79, %r78, %r16;
mul.lo.s32 %r80, %r79, %r17;
sub.s32 %r81, %r92, %r80;
cvt.u64.u32 %rd22, %r92;
mul.wide.u32 %rd23, %r92, %r30;
add.s64 %rd24, %rd3, %rd23;
shl.b64 %rd25, %rd24, 2;
add.s64 %rd26, %rd6, %rd25;
ld.global.f32 %f1, [%rd26];
mul.wide.u32 %rd27, %r81, %r34;
add.s64 %rd28, %rd4, %rd27;
shl.b64 %rd29, %rd28, 2;
add.s64 %rd30, %rd2, %rd29;
ld.global.f32 %f2, [%rd30];
add.ftz.f32 %f3, %f1, %f2;
add.s64 %rd31, %rd5, %rd22;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
st.global.f32 [%rd33], %f3;
sub.s32 %r82, %r14, %r92;
setp.gt.u32 %p9, %r82, %r6;
add.s32 %r92, %r92, %r6;
setp.lt.u32 %p10, %r92, %r14;
and.pred %p11, %p9, %p10;
@%p11 bra $L__BB13_3;
$L__BB13_4:
ret;
$L__BB13_5:
mul.hi.u32 %r83, %r92, %r15;
add.s32 %r84, %r83, %r92;
shr.u32 %r85, %r84, %r16;
mul.lo.s32 %r86, %r85, %r17;
sub.s32 %r87, %r92, %r86;
mul.wide.u32 %rd34, %r87, %r34;
add.s64 %rd35, %rd4, %rd34;
shl.b64 %rd36, %rd35, 2;
add.s64 %rd37, %rd2, %rd36;
ld.global.f32 %f4, [%rd37];
add.ftz.f32 %f5, %f4, 0f00000000;
cvt.u64.u32 %rd38, %r92;
add.s64 %rd39, %rd5, %rd38;
shl.b64 %rd40, %rd39, 2;
add.s64 %rd41, %rd1, %rd40;
st.global.f32 [%rd41], %f5;
sub.s32 %r88, %r14, %r92;
setp.gt.u32 %p12, %r88, %r6;
add.s32 %r92, %r92, %r6;
setp.lt.u32 %p13, %r92, %r14;
and.pred %p14, %p12, %p13;
@%p14 bra $L__BB13_5;
bra.uni $L__BB13_4;
}

.entry _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_(
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_1,
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2,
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
.param .u64 .ptr .align 1 _Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22
)
{
.reg .pred %p<15>;
.reg .b32 %r<94>;
.reg .b32 %f<6>;
.reg .b64 %rd<42>;
ld.param.u32 %r26, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+8];
ld.param.u32 %r25, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10+4];
ld.param.u32 %r24, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_10];
ld.param.u32 %r23, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+8];
ld.param.u32 %r22, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9+4];
ld.param.u32 %r21, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_9];
ld.param.u32 %r20, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+8];
ld.param.u32 %r19, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8+4];
ld.param.u32 %r18, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_8];
ld.param.u32 %r17, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+8];
ld.param.u32 %r16, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7+4];
ld.param.u32 %r15, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_7];
ld.param.u64 %rd7, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_0];
ld.param.u32 %r38, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+4];
ld.param.u32 %r39, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6];
ld.param.u64 %rd8, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_2];
ld.param.u32 %r14, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_3];
ld.param.u32 %r40, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_4];
ld.param.u32 %r42, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_5];
ld.param.u32 %r44, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_6+8];
ld.param.u32 %r28, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_12];
ld.param.u32 %r29, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_13];
ld.param.u32 %r30, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_14];
ld.param.u32 %r32, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_16];
ld.param.u32 %r33, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_17];
ld.param.u32 %r34, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_18];
ld.param.u32 %r35, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_19];
ld.param.u32 %r37, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_21];
ld.param.u64 %rd9, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_22];
cvta.to.global.u64 %rd1, %rd8;
cvta.to.global.u64 %rd2, %rd9;
griddepcontrol.launch_dependents;
mov.u32 %r1, %ntid.x;
mov.u32 %r46, %ctaid.x;
mov.u32 %r47, %tid.x;
mad.lo.s32 %r92, %r1, %r46, %r47;
mov.u32 %r48, %ntid.y;
mov.u32 %r49, %ctaid.y;
mov.u32 %r50, %tid.y;
mad.lo.s32 %r51, %r48, %r49, %r50;
mov.u32 %r52, %ntid.z;
mov.u32 %r53, %ctaid.z;
mov.u32 %r54, %tid.z;
mad.lo.s32 %r55, %r52, %r53, %r54;
mul.hi.u32 %r57, %r55, %r39;
add.s32 %r58, %r57, %r55;
shr.u32 %r59, %r58, %r38;
mul.lo.s32 %r60, %r59, %r44;
sub.s32 %r5, %r55, %r60;
setp.ge.u32 %p1, %r92, %r14;
setp.ge.u32 %p2, %r51, %r40;
or.pred %p3, %p1, %p2;
setp.ge.u32 %p4, %r59, %r42;
or.pred %p5, %p3, %p4;
setp.ge.u32 %p6, %r5, %r44;
or.pred %p7, %p5, %p6;
@%p7 bra $L__BB37_4;
ld.param.u32 %r91, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_20];
ld.param.u32 %r90, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_15];
ld.param.u32 %r89, [_Z11k_bin_bcastIXadL_ZN42_INTERNAL_9f680df4_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3__param_11];
mul.hi.u32 %r61, %r51, %r18;
add.s32 %r62, %r61, %r51;
shr.u32 %r63, %r62, %r19;
mul.lo.s32 %r64, %r63, %r20;
sub.s32 %r65, %r51, %r64;
mul.hi.u32 %r66, %r59, %r21;
add.s32 %r67, %r66, %r59;
shr.u32 %r68, %r67, %r22;
mul.lo.s32 %r69, %r68, %r23;
sub.s32 %r70, %r59, %r69;
mul.hi.u32 %r71, %r5, %r24;
add.s32 %r72, %r71, %r5;
shr.u32 %r73, %r72, %r25;
mul.lo.s32 %r74, %r73, %r26;
sub.s32 %r75, %r5, %r74;
mul.wide.u32 %rd10, %r33, %r5;
mul.wide.u32 %rd11, %r32, %r59;
mul.wide.u32 %rd12, %r90, %r51;
mul.wide.u32 %rd13, %r37, %r75;
mul.wide.u32 %rd14, %r91, %r70;
mul.wide.u32 %rd15, %r35, %r65;
mul.wide.u32 %rd16, %r29, %r5;
mul.wide.u32 %rd17, %r28, %r59;
mul.wide.u32 %rd18, %r89, %r51;
setp.eq.s64 %p8, %rd7, 0;
mov.u32 %r76, %nctaid.x;
mul.lo.s32 %r6, %r1, %r76;
griddepcontrol.wait;
add.s64 %rd19, %rd11, %rd12;
add.s64 %rd3, %rd19, %rd10;
add.s64 %rd20, %rd14, %rd15;
add.s64 %rd4, %rd20, %rd13;
add.s64 %rd21, %rd17, %rd18;
add.s64 %rd5, %rd21, %rd16;
@%p8 bra $L__BB37_5;
cvta.to.global.u64 %rd6, %rd7;
$L__BB37_3:
mul.hi.u32 %r77, %r92, %r15;
add.s32 %r78, %r77, %r92;
shr.u32 %r79, %r78, %r16;
mul.lo.s32 %r80, %r79, %r17;
sub.s32 %r81, %r92, %r80;
cvt.u64.u32 %rd22, %r92;
mul.wide.u32 %rd23, %r92, %r30;
add.s64 %rd24, %rd3, %rd23;
shl.b64 %rd25, %rd24, 2;
add.s64 %rd26, %rd6, %rd25;
ld.global.f32 %f1, [%rd26];
mul.wide.u32 %rd27, %r81, %r34;
add.s64 %rd28, %rd4, %rd27;
shl.b64 %rd29, %rd28, 2;
add.s64 %rd30, %rd2, %rd29;
ld.global.f32 %f2, [%rd30];
mul.ftz.f32 %f3, %f1, %f2;
add.s64 %rd31, %rd5, %rd22;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
st.global.f32 [%rd33], %f3;
sub.s32 %r82, %r14, %r92;
setp.gt.u32 %p9, %r82, %r6;
add.s32 %r92, %r92, %r6;
setp.lt.u32 %p10, %r92, %r14;
and.pred %p11, %p9, %p10;
@%p11 bra $L__BB37_3;
$L__BB37_4:
ret;
$L__BB37_5:
mul.hi.u32 %r83, %r92, %r15;
add.s32 %r84, %r83, %r92;
shr.u32 %r85, %r84, %r16;
mul.lo.s32 %r86, %r85, %r17;
sub.s32 %r87, %r92, %r86;
mul.wide.u32 %rd34, %r87, %r34;
add.s64 %rd35, %rd4, %rd34;
shl.b64 %rd36, %rd35, 2;
add.s64 %rd37, %rd2, %rd36;
ld.global.f32 %f4, [%rd37];
mul.ftz.f32 %f5, %f4, 0f00000000;
cvt.u64.u32 %rd38, %r92;
add.s64 %rd39, %rd5, %rd38;
shl.b64 %rd40, %rd39, 2;
add.s64 %rd41, %rd1, %rd40;
st.global.f32 [%rd41], %f5;
sub.s32 %r88, %r14, %r92;
setp.gt.u32 %p12, %r88, %r6;
add.s32 %r92, %r92, %r6;
setp.lt.u32 %p13, %r92, %r14;
and.pred %p14, %p12, %p13;
@%p14 bra $L__BB37_5;
bra.uni $L__BB37_4;
}

.entry _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll(
.param .u64 .ptr .align 1 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_0,
.param .u64 .ptr .align 1 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_1,
.param .u64 .ptr .align 1 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_2,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_3,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_4,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_5,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_6,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_7,
.param .u64 _Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_8
)
.maxntid 256
{
.reg .pred %p<18>;
.reg .b32 %r<43>;
.reg .b64 %rd<146>;
ld.param.u64 %rd62, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_0];
ld.param.u64 %rd63, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_1];
ld.param.u64 %rd64, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_2];
ld.param.u64 %rd60, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_3];
ld.param.u64 %rd61, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_6];
ld.param.u64 %rd65, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_7];
ld.param.u64 %rd66, [_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll_param_8];
cvta.to.global.u64 %rd1, %rd62;
cvta.to.global.u64 %rd2, %rd64;
cvta.to.global.u64 %rd3, %rd63;
mul.lo.s64 %rd67, %rd65, %rd61;
mul.lo.s64 %rd4, %rd67, %rd66;
griddepcontrol.wait;
mov.u32 %r16, %ctaid.x;
cvt.u64.u32 %rd5, %r16;
mov.u32 %r17, %ntid.x;
cvt.u64.u32 %rd6, %r17;
mul.wide.u32 %rd7, %r16, %r17;
mov.u32 %r18, %tid.x;
cvt.u64.u32 %rd138, %r18;
add.s64 %rd141, %rd7, %rd138;
setp.ge.s64 %p1, %rd141, %rd4;
@%p1 bra $L__BB22_41;
sub.s64 %rd10, %rd61, %rd60;
mov.u32 %r19, %nctaid.x;
cvt.u64.u32 %rd68, %r19;
mul.lo.s64 %rd11, %rd6, %rd68;
add.s64 %rd69, %rd68, %rd5;
mad.lo.s64 %rd70, %rd69, %rd6, %rd138;
max.u64 %rd71, %rd4, %rd70;
setp.lt.u64 %p2, %rd70, %rd4;
selp.u64 %rd12, 1, 0, %p2;
add.s64 %rd72, %rd70, %rd12;
sub.s64 %rd13, %rd71, %rd72;
or.b64 %rd73, %rd13, %rd11;
and.b64 %rd74, %rd73, -4294967296;
setp.ne.s64 %p3, %rd74, 0;
@%p3 bra $L__BB22_3;
cvt.u32.u64 %r20, %rd11;
cvt.u32.u64 %r21, %rd13;
div.u32 %r22, %r21, %r20;
cvt.u64.u32 %rd135, %r22;
bra.uni $L__BB22_4;
$L__BB22_3:
div.u64 %rd135, %rd13, %rd11;
$L__BB22_4:
add.s64 %rd17, %rd135, %rd12;
and.b64 %rd75, %rd17, 3;
setp.eq.s64 %p4, %rd75, 3;
@%p4 bra $L__BB22_14;
shl.b64 %rd137, %rd141, 2;
sub.s64 %rd76, %rd60, %rd61;
shl.b64 %rd19, %rd76, 2;
shl.b64 %rd20, %rd60, 2;
neg.s64 %rd21, %rd61;
add.s64 %rd77, %rd17, 1;
and.b64 %rd78, %rd77, 3;
neg.s64 %rd136, %rd78;
cvt.u32.u64 %r23, %rd61;
$L__BB22_6:
.pragma "nounroll";
add.s64 %rd26, %rd7, %rd138;
or.b64 %rd79, %rd26, %rd61;
and.b64 %rd80, %rd79, -4294967296;
setp.ne.s64 %p5, %rd80, 0;
@%p5 bra $L__BB22_8;
cvt.u32.u64 %r24, %rd26;
div.u32 %r25, %r24, %r23;
cvt.u64.u32 %rd139, %r25;
bra.uni $L__BB22_9;
$L__BB22_8:
div.s64 %rd139, %rd26, %rd61;
$L__BB22_9:
mad.lo.s64 %rd81, %rd21, %rd139, %rd26;
setp.lt.s64 %p6, %rd81, %rd60;
@%p6 bra $L__BB22_11;
not.b64 %rd82, %rd139;
mad.lo.s64 %rd83, %rd20, %rd82, %rd137;
add.s64 %rd84, %rd3, %rd83;
ld.global.u32 %r38, [%rd84];
bra.uni $L__BB22_12;
$L__BB22_11:
mad.lo.s64 %rd85, %rd19, %rd139, %rd137;
add.s64 %rd86, %rd1, %rd85;
ld.global.u32 %r38, [%rd86];
$L__BB22_12:
add.s64 %rd87, %rd2, %rd137;
st.global.u32 [%rd87], %r38;
add.s64 %rd138, %rd138, %rd11;
shl.b64 %rd88, %rd11, 2;
add.s64 %rd137, %rd137, %rd88;
add.s64 %rd136, %rd136, 1;
setp.ne.s64 %p7, %rd136, 0;
@%p7 bra $L__BB22_6;
add.s64 %rd141, %rd7, %rd138;
$L__BB22_14:
setp.lt.u64 %p8, %rd17, 3;
@%p8 bra $L__BB22_41;
cvt.u32.u64 %r26, %rd61;
$L__BB22_16:
or.b64 %rd89, %rd141, %rd61;
and.b64 %rd90, %rd89, -4294967296;
setp.ne.s64 %p9, %rd90, 0;
@%p9 bra $L__BB22_18;
cvt.u32.u64 %r27, %rd141;
div.u32 %r28, %r27, %r26;
cvt.u64.u32 %rd142, %r28;
bra.uni $L__BB22_19;
$L__BB22_18:
div.s64 %rd142, %rd141, %rd61;
$L__BB22_19:
mul.lo.s64 %rd91, %rd142, %rd61;
sub.s64 %rd39, %rd141, %rd91;
setp.ge.s64 %p10, %rd39, %rd60;
@%p10 bra $L__BB22_21;
mad.lo.s64 %rd97, %rd142, %rd60, %rd39;
shl.b64 %rd98, %rd97, 2;
add.s64 %rd99, %rd1, %rd98;
ld.global.u32 %r39, [%rd99];
bra.uni $L__BB22_22;
$L__BB22_21:
mul.lo.s64 %rd92, %rd142, %rd10;
sub.s64 %rd93, %rd92, %rd60;
add.s64 %rd94, %rd93, %rd39;
shl.b64 %rd95, %rd94, 2;
add.s64 %rd96, %rd3, %rd95;
ld.global.u32 %r39, [%rd96];
$L__BB22_22:
shl.b64 %rd100, %rd141, 2;
add.s64 %rd40, %rd2, %rd100;
st.global.u32 [%rd40], %r39;
add.s64 %rd41, %rd141, %rd11;
or.b64 %rd101, %rd41, %rd61;
and.b64 %rd102, %rd101, -4294967296;
setp.ne.s64 %p11, %rd102, 0;
@%p11 bra $L__BB22_24;
cvt.u32.u64 %r30, %rd41;
div.u32 %r31, %r30, %r26;
cvt.u64.u32 %rd143, %r31;
bra.uni $L__BB22_25;
$L__BB22_24:
div.s64 %rd143, %rd41, %rd61;
$L__BB22_25:
mul.lo.s64 %rd103, %rd143, %rd61;
sub.s64 %rd45, %rd41, %rd103;
setp.lt.s64 %p12, %rd45, %rd60;
@%p12 bra $L__BB22_27;
mul.lo.s64 %rd104, %rd143, %rd10;
sub.s64 %rd105, %rd104, %rd60;
add.s64 %rd106, %rd105, %rd45;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd3, %rd107;
ld.global.u32 %r40, [%rd108];
bra.uni $L__BB22_28;
$L__BB22_27:
mad.lo.s64 %rd109, %rd143, %rd60, %rd45;
shl.b64 %rd110, %rd109, 2;
add.s64 %rd111, %rd1, %rd110;
ld.global.u32 %r40, [%rd111];
$L__BB22_28:
shl.b64 %rd46, %rd11, 2;
add.s64 %rd47, %rd40, %rd46;
st.global.u32 [%rd47], %r40;
add.s64 %rd48, %rd41, %rd11;
or.b64 %rd112, %rd48, %rd61;
and.b64 %rd113, %rd112, -4294967296;
setp.ne.s64 %p13, %rd113, 0;
@%p13 bra $L__BB22_30;
cvt.u32.u64 %r33, %rd48;
div.u32 %r34, %r33, %r26;
cvt.u64.u32 %rd144, %r34;
bra.uni $L__BB22_31;
$L__BB22_30:
div.s64 %rd144, %rd48, %rd61;
$L__BB22_31:
mul.lo.s64 %rd114, %rd144, %rd61;
sub.s64 %rd52, %rd48, %rd114;
setp.lt.s64 %p14, %rd52, %rd60;
@%p14 bra $L__BB22_33;
mul.lo.s64 %rd115, %rd144, %rd10;
sub.s64 %rd116, %rd115, %rd60;
add.s64 %rd117, %rd116, %rd52;
shl.b64 %rd118, %rd117, 2;
add.s64 %rd119, %rd3, %rd118;
ld.global.u32 %r41, [%rd119];
bra.uni $L__BB22_34;
$L__BB22_33:
mad.lo.s64 %rd120, %rd144, %rd60, %rd52;
shl.b64 %rd121, %rd120, 2;
add.s64 %rd122, %rd1, %rd121;
ld.global.u32 %r41, [%rd122];
$L__BB22_34:
add.s64 %rd53, %rd47, %rd46;
st.global.u32 [%rd53], %r41;
add.s64 %rd54, %rd48, %rd11;
or.b64 %rd123, %rd54, %rd61;
and.b64 %rd124, %rd123, -4294967296;
setp.ne.s64 %p15, %rd124, 0;
@%p15 bra $L__BB22_36;
cvt.u32.u64 %r36, %rd54;
div.u32 %r37, %r36, %r26;
cvt.u64.u32 %rd145, %r37;
bra.uni $L__BB22_37;
$L__BB22_36:
div.s64 %rd145, %rd54, %rd61;
$L__BB22_37:
mul.lo.s64 %rd125, %rd145, %rd61;
sub.s64 %rd58, %rd54, %rd125;
setp.lt.s64 %p16, %rd58, %rd60;
@%p16 bra $L__BB22_39;
mul.lo.s64 %rd126, %rd145, %rd10;
sub.s64 %rd127, %rd126, %rd60;
add.s64 %rd128, %rd127, %rd58;
shl.b64 %rd129, %rd128, 2;
add.s64 %rd130, %rd3, %rd129;
ld.global.u32 %r42, [%rd130];
bra.uni $L__BB22_40;
$L__BB22_39:
mad.lo.s64 %rd131, %rd145, %rd60, %rd58;
shl.b64 %rd132, %rd131, 2;
add.s64 %rd133, %rd1, %rd132;
ld.global.u32 %r42, [%rd133];
$L__BB22_40:
add.s64 %rd134, %rd53, %rd46;
st.global.u32 [%rd134], %r42;
add.s64 %rd141, %rd54, %rd11;
setp.lt.s64 %p17, %rd141, %rd4;
@%p17 bra $L__BB22_16;
$L__BB22_41:
ret;
}

.entry _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll(
.param .u64 .ptr .align 1 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_0,
.param .u64 .ptr .align 1 _Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_1,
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
.reg .b32 %r<22>;
.reg .b32 %f<2>;
.reg .b64 %rd<86>;
ld.param.u64 %rd34, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_1];
ld.param.u64 %rd49, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_2];
ld.param.u64 %rd35, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_3];
ld.param.u64 %rd36, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_4];
ld.param.u64 %rd37, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_5];
ld.param.u64 %rd38, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_6];
ld.param.u64 %rd39, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_7];
ld.param.u64 %rd40, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_8];
ld.param.u64 %rd41, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_9];
ld.param.u64 %rd42, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_10];
ld.param.u64 %rd43, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_11];
ld.param.u64 %rd44, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_12];
ld.param.u64 %rd45, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_13];
ld.param.u64 %rd46, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_14];
ld.param.u64 %rd47, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_15];
ld.param.u64 %rd48, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_16];
griddepcontrol.launch_dependents;
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %ctaid.x;
mul.wide.u32 %rd50, %r1, %r2;
mov.u32 %r3, %tid.x;
cvt.u64.u32 %rd51, %r3;
add.s64 %rd1, %rd50, %rd51;
setp.ge.s64 %p1, %rd1, %rd49;
@%p1 bra $L__BB23_20;
mul.lo.s64 %rd2, %rd36, %rd35;
mul.lo.s64 %rd3, %rd2, %rd37;
or.b64 %rd52, %rd1, %rd3;
and.b64 %rd53, %rd52, -4294967296;
setp.ne.s64 %p2, %rd53, 0;
@%p2 bra $L__BB23_3;
cvt.u32.u64 %r4, %rd3;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
cvt.u64.u32 %rd80, %r6;
bra.uni $L__BB23_4;
$L__BB23_3:
div.s64 %rd80, %rd1, %rd3;
$L__BB23_4:
mul.lo.s64 %rd7, %rd3, %rd80;
sub.s64 %rd8, %rd1, %rd7;
or.b64 %rd54, %rd8, %rd2;
and.b64 %rd55, %rd54, -4294967296;
setp.ne.s64 %p3, %rd55, 0;
@%p3 bra $L__BB23_6;
cvt.u32.u64 %r7, %rd2;
cvt.u32.u64 %r8, %rd8;
div.u32 %r9, %r8, %r7;
cvt.u64.u32 %rd81, %r9;
bra.uni $L__BB23_7;
$L__BB23_6:
div.s64 %rd81, %rd8, %rd2;
$L__BB23_7:
mad.lo.s64 %rd12, %rd2, %rd81, %rd7;
sub.s64 %rd13, %rd1, %rd12;
or.b64 %rd56, %rd13, %rd35;
and.b64 %rd57, %rd56, -4294967296;
setp.ne.s64 %p4, %rd57, 0;
@%p4 bra $L__BB23_9;
cvt.u32.u64 %r10, %rd35;
cvt.u32.u64 %r11, %rd13;
div.u32 %r12, %r11, %r10;
cvt.u64.u32 %rd82, %r12;
bra.uni $L__BB23_10;
$L__BB23_9:
div.s64 %rd82, %rd13, %rd35;
$L__BB23_10:
mad.lo.s64 %rd58, %rd82, %rd35, %rd12;
sub.s64 %rd59, %rd1, %rd58;
mul.lo.s64 %rd60, %rd80, %rd41;
mad.lo.s64 %rd61, %rd81, %rd40, %rd60;
mad.lo.s64 %rd62, %rd82, %rd39, %rd61;
mad.lo.s64 %rd17, %rd59, %rd38, %rd62;
mul.lo.s64 %rd18, %rd43, %rd42;
mul.lo.s64 %rd19, %rd18, %rd44;
or.b64 %rd63, %rd1, %rd19;
and.b64 %rd64, %rd63, -4294967296;
setp.ne.s64 %p5, %rd64, 0;
@%p5 bra $L__BB23_12;
cvt.u32.u64 %r13, %rd19;
cvt.u32.u64 %r14, %rd1;
div.u32 %r15, %r14, %r13;
cvt.u64.u32 %rd83, %r15;
bra.uni $L__BB23_13;
$L__BB23_12:
div.s64 %rd83, %rd1, %rd19;
$L__BB23_13:
mul.lo.s64 %rd23, %rd19, %rd83;
sub.s64 %rd24, %rd1, %rd23;
or.b64 %rd65, %rd24, %rd18;
and.b64 %rd66, %rd65, -4294967296;
setp.ne.s64 %p6, %rd66, 0;
@%p6 bra $L__BB23_15;
cvt.u32.u64 %r16, %rd18;
cvt.u32.u64 %r17, %rd24;
div.u32 %r18, %r17, %r16;
cvt.u64.u32 %rd84, %r18;
bra.uni $L__BB23_16;
$L__BB23_15:
div.s64 %rd84, %rd24, %rd18;
$L__BB23_16:
mad.lo.s64 %rd28, %rd18, %rd84, %rd23;
sub.s64 %rd29, %rd1, %rd28;
or.b64 %rd67, %rd29, %rd42;
and.b64 %rd68, %rd67, -4294967296;
setp.ne.s64 %p7, %rd68, 0;
@%p7 bra $L__BB23_18;
cvt.u32.u64 %r19, %rd42;
cvt.u32.u64 %r20, %rd29;
div.u32 %r21, %r20, %r19;
cvt.u64.u32 %rd85, %r21;
bra.uni $L__BB23_19;
$L__BB23_18:
div.s64 %rd85, %rd29, %rd42;
$L__BB23_19:
ld.param.u64 %rd79, [_Z10cpy_scalarIXadL_ZN36_INTERNAL_5d3ff9fd_6_cpy_cu_bfba63e212cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll_param_0];
mad.lo.s64 %rd69, %rd85, %rd42, %rd28;
sub.s64 %rd70, %rd1, %rd69;
mul.lo.s64 %rd71, %rd83, %rd48;
mad.lo.s64 %rd72, %rd84, %rd47, %rd71;
mad.lo.s64 %rd73, %rd85, %rd46, %rd72;
mad.lo.s64 %rd74, %rd70, %rd45, %rd73;
griddepcontrol.wait;
cvta.to.global.u64 %rd75, %rd79;
add.s64 %rd76, %rd75, %rd17;
cvta.to.global.u64 %rd77, %rd34;
add.s64 %rd78, %rd77, %rd74;
ld.global.f32 %f1, [%rd76];
st.global.f32 [%rd78], %f1;
$L__BB23_20:
ret;
}

.entry _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_4,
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
.reg .pred %p<24>;
.reg .b32 %r<97>;
.reg .b32 %f<136>;
.reg .b64 %rd<56>;
ld.param.u32 %r36, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_14+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_14];
ld.param.u32 %r30, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_10+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6+8];
ld.param.u32 %r26, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6+4];
ld.param.u32 %r25, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_6];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_7];
ld.param.u32 %r32, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_11];
ld.param.u32 %r33, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_12];
ld.param.u32 %r34, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_13];
ld.param.u32 %r38, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_15];
ld.param.u32 %r39, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_16];
ld.param.u32 %r40, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_17];
ld.param.u32 %r41, [_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii_param_18];
cvta.to.global.u64 %rd1, %rd18;
cvta.to.global.u64 %rd2, %rd17;
mov.u32 %r1, %ctaid.y;
mov.u32 %r2, %tid.x;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd15, 0;
mov.u32 %r89, %ctaid.z;
@%p1 bra $L__BB31_2;
mul.hi.u32 %r48, %r1, %r29;
add.s32 %r49, %r48, %r1;
shr.u32 %r90, %r49, %r30;
mov.u32 %r91, %r1;
bra.uni $L__BB31_3;
$L__BB31_2:
cvta.to.global.u64 %rd19, %rd15;
mad.lo.s32 %r43, %r41, %r89, %r1;
mul.wide.u32 %rd20, %r43, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.u32 %r90, [%rd21];
mul.hi.u32 %r44, %r1, %r25;
add.s32 %r45, %r44, %r1;
shr.u32 %r46, %r45, %r26;
mul.lo.s32 %r47, %r46, %r27;
sub.s32 %r91, %r1, %r47;
mov.b32 %r89, 0;
$L__BB31_3:
mul.hi.u32 %r50, %r89, %r35;
add.s32 %r51, %r50, %r89;
shr.u32 %r52, %r51, %r36;
mul.wide.s32 %rd22, %r52, %r38;
mul.wide.s32 %rd23, %r90, %r32;
mov.u32 %r53, %ctaid.x;
cvt.u64.u32 %rd3, %r53;
cvt.s64.s32 %rd24, %r28;
mad.lo.s64 %rd25, %rd24, %rd3, %rd23;
add.s64 %rd4, %rd25, %rd22;
cvt.u64.u32 %rd5, %r89;
cvt.s64.s32 %rd26, %r39;
mul.wide.s32 %rd27, %r91, %r33;
mad.lo.s64 %rd6, %rd5, %rd26, %rd27;
setp.gt.u32 %p2, %r2, 31;
shl.b32 %r54, %r2, 2;
mov.u32 %r55, data_mmv;
add.s32 %r10, %r55, %r54;
@%p2 bra $L__BB31_5;
mov.b32 %r56, 0;
st.shared.u32 [%r10], %r56;
$L__BB31_5:
bar.sync 0;
setp.ge.s32 %p3, %r2, %r24;
mov.f32 %f134, 0f00000000;
@%p3 bra $L__BB31_17;
not.b32 %r57, %r2;
add.s32 %r11, %r24, %r57;
shr.u32 %r58, %r11, 8;
add.s32 %r12, %r58, 1;
setp.lt.u32 %p4, %r11, 1792;
mov.f32 %f134, 0f00000000;
mov.u32 %r94, %r2;
@%p4 bra $L__BB31_9;
and.b32 %r59, %r12, 33554424;
neg.s32 %r92, %r59;
mul.wide.u32 %rd28, %r2, 8;
shl.b64 %rd29, %rd4, 2;
add.s64 %rd30, %rd28, %rd29;
add.s64 %rd31, %rd30, %rd2;
add.s64 %rd55, %rd31, 8192;
shl.b64 %rd32, %rd6, 2;
add.s64 %rd33, %rd28, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd54, %rd34, 8192;
mov.f32 %f134, 0f00000000;
mov.u32 %r94, %r2;
$L__BB31_8:
.pragma "nounroll";
ld.global.v2.f32 {%f20, %f21}, [%rd55+-8192];
ld.global.v2.f32 {%f22, %f23}, [%rd54+-8192];
fma.rn.ftz.f32 %f24, %f20, %f22, %f134;
fma.rn.ftz.f32 %f25, %f21, %f23, %f24;
ld.global.v2.f32 {%f26, %f27}, [%rd55+-6144];
ld.global.v2.f32 {%f28, %f29}, [%rd54+-6144];
fma.rn.ftz.f32 %f30, %f26, %f28, %f25;
fma.rn.ftz.f32 %f31, %f27, %f29, %f30;
ld.global.v2.f32 {%f32, %f33}, [%rd55+-4096];
ld.global.v2.f32 {%f34, %f35}, [%rd54+-4096];
fma.rn.ftz.f32 %f36, %f32, %f34, %f31;
fma.rn.ftz.f32 %f37, %f33, %f35, %f36;
ld.global.v2.f32 {%f38, %f39}, [%rd55+-2048];
ld.global.v2.f32 {%f40, %f41}, [%rd54+-2048];
fma.rn.ftz.f32 %f42, %f38, %f40, %f37;
fma.rn.ftz.f32 %f43, %f39, %f41, %f42;
ld.global.v2.f32 {%f44, %f45}, [%rd55];
ld.global.v2.f32 {%f46, %f47}, [%rd54];
fma.rn.ftz.f32 %f48, %f44, %f46, %f43;
fma.rn.ftz.f32 %f49, %f45, %f47, %f48;
ld.global.v2.f32 {%f50, %f51}, [%rd55+2048];
ld.global.v2.f32 {%f52, %f53}, [%rd54+2048];
fma.rn.ftz.f32 %f54, %f50, %f52, %f49;
fma.rn.ftz.f32 %f55, %f51, %f53, %f54;
ld.global.v2.f32 {%f56, %f57}, [%rd55+4096];
ld.global.v2.f32 {%f58, %f59}, [%rd54+4096];
fma.rn.ftz.f32 %f60, %f56, %f58, %f55;
fma.rn.ftz.f32 %f61, %f57, %f59, %f60;
ld.global.v2.f32 {%f62, %f63}, [%rd55+6144];
ld.global.v2.f32 {%f64, %f65}, [%rd54+6144];
fma.rn.ftz.f32 %f66, %f62, %f64, %f61;
fma.rn.ftz.f32 %f134, %f63, %f65, %f66;
add.s32 %r94, %r94, 2048;
add.s32 %r92, %r92, 8;
add.s64 %rd55, %rd55, 16384;
add.s64 %rd54, %rd54, 16384;
setp.ne.s32 %p5, %r92, 0;
@%p5 bra $L__BB31_8;
$L__BB31_9:
and.b32 %r19, %r12, 7;
setp.eq.s32 %p6, %r19, 0;
@%p6 bra $L__BB31_17;
shl.b64 %rd35, %rd4, 2;
add.s64 %rd13, %rd2, %rd35;
shl.b64 %rd36, %rd6, 2;
add.s64 %rd14, %rd1, %rd36;
setp.lt.u32 %p7, %r19, 4;
@%p7 bra $L__BB31_12;
mul.wide.u32 %rd37, %r94, 8;
add.s64 %rd38, %rd13, %rd37;
ld.global.v2.f32 {%f68, %f69}, [%rd38];
add.s64 %rd39, %rd14, %rd37;
ld.global.v2.f32 {%f70, %f71}, [%rd39];
fma.rn.ftz.f32 %f72, %f68, %f70, %f134;
fma.rn.ftz.f32 %f73, %f69, %f71, %f72;
ld.global.v2.f32 {%f74, %f75}, [%rd38+2048];
ld.global.v2.f32 {%f76, %f77}, [%rd39+2048];
fma.rn.ftz.f32 %f78, %f74, %f76, %f73;
fma.rn.ftz.f32 %f79, %f75, %f77, %f78;
ld.global.v2.f32 {%f80, %f81}, [%rd38+4096];
ld.global.v2.f32 {%f82, %f83}, [%rd39+4096];
fma.rn.ftz.f32 %f84, %f80, %f82, %f79;
fma.rn.ftz.f32 %f85, %f81, %f83, %f84;
ld.global.v2.f32 {%f86, %f87}, [%rd38+6144];
ld.global.v2.f32 {%f88, %f89}, [%rd39+6144];
fma.rn.ftz.f32 %f90, %f86, %f88, %f85;
fma.rn.ftz.f32 %f134, %f87, %f89, %f90;
add.s32 %r94, %r94, 1024;
$L__BB31_12:
and.b32 %r60, %r12, 3;
setp.eq.s32 %p8, %r60, 0;
@%p8 bra $L__BB31_17;
setp.eq.s32 %p9, %r60, 1;
@%p9 bra $L__BB31_15;
mul.wide.u32 %rd40, %r94, 8;
add.s64 %rd41, %rd13, %rd40;
ld.global.v2.f32 {%f92, %f93}, [%rd41];
add.s64 %rd42, %rd14, %rd40;
ld.global.v2.f32 {%f94, %f95}, [%rd42];
fma.rn.ftz.f32 %f96, %f92, %f94, %f134;
fma.rn.ftz.f32 %f97, %f93, %f95, %f96;
ld.global.v2.f32 {%f98, %f99}, [%rd41+2048];
ld.global.v2.f32 {%f100, %f101}, [%rd42+2048];
fma.rn.ftz.f32 %f102, %f98, %f100, %f97;
fma.rn.ftz.f32 %f134, %f99, %f101, %f102;
add.s32 %r94, %r94, 512;
$L__BB31_15:
and.b32 %r61, %r11, 256;
setp.ne.s32 %p10, %r61, 0;
@%p10 bra $L__BB31_17;
mul.wide.u32 %rd43, %r94, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.v2.f32 {%f103, %f104}, [%rd44];
add.s64 %rd45, %rd14, %rd43;
ld.global.v2.f32 {%f105, %f106}, [%rd45];
fma.rn.ftz.f32 %f107, %f103, %f105, %f134;
fma.rn.ftz.f32 %f134, %f104, %f106, %f107;
$L__BB31_17:
griddepcontrol.launch_dependents;
mov.b32 %r62, %f134;
shfl.sync.bfly.b32	%r63|%p11, %r62, 16, 31, -1;
mov.b32 %f108, %r63;
add.ftz.f32 %f109, %f134, %f108;
mov.b32 %r64, %f109;
shfl.sync.bfly.b32	%r65|%p12, %r64, 8, 31, -1;
mov.b32 %f110, %r65;
add.ftz.f32 %f111, %f109, %f110;
mov.b32 %r66, %f111;
shfl.sync.bfly.b32	%r67|%p13, %r66, 4, 31, -1;
mov.b32 %f112, %r67;
add.ftz.f32 %f113, %f111, %f112;
mov.b32 %r68, %f113;
shfl.sync.bfly.b32	%r69|%p14, %r68, 2, 31, -1;
mov.b32 %f114, %r69;
add.ftz.f32 %f115, %f113, %f114;
mov.b32 %r70, %f115;
shfl.sync.bfly.b32	%r71|%p15, %r70, 1, 31, -1;
mov.b32 %f116, %r71;
add.ftz.f32 %f135, %f115, %f116;
and.b32 %r72, %r2, 31;
setp.ne.s32 %p16, %r72, 0;
@%p16 bra $L__BB31_19;
shr.u32 %r73, %r2, 3;
mov.u32 %r74, data_mmv;
add.s32 %r75, %r74, %r73;
st.shared.f32 [%r75], %f135;
$L__BB31_19:
setp.gt.u32 %p17, %r2, 31;
bar.sync 0;
@%p17 bra $L__BB31_21;
shl.b32 %r76, %r2, 2;
mov.u32 %r77, data_mmv;
add.s32 %r78, %r77, %r76;
ld.shared.f32 %f117, [%r78];
mov.b32 %r79, %f117;
shfl.sync.bfly.b32	%r80|%p18, %r79, 16, 31, -1;
mov.b32 %f118, %r80;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r81, %f119;
shfl.sync.bfly.b32	%r82|%p19, %r81, 8, 31, -1;
mov.b32 %f120, %r82;
add.ftz.f32 %f121, %f119, %f120;
mov.b32 %r83, %f121;
shfl.sync.bfly.b32	%r84|%p20, %r83, 4, 31, -1;
mov.b32 %f122, %r84;
add.ftz.f32 %f123, %f121, %f122;
mov.b32 %r85, %f123;
shfl.sync.bfly.b32	%r86|%p21, %r85, 2, 31, -1;
mov.b32 %f124, %r86;
add.ftz.f32 %f125, %f123, %f124;
mov.b32 %r87, %f125;
shfl.sync.bfly.b32	%r88|%p22, %r87, 1, 31, -1;
mov.b32 %f126, %r88;
add.ftz.f32 %f135, %f125, %f126;
$L__BB31_21:
bar.sync 0;
setp.ne.s32 %p23, %r2, 0;
@%p23 bra $L__BB31_23;
cvt.s64.s32 %rd46, %r34;
cvt.u64.u32 %rd47, %r1;
mad.lo.s64 %rd48, %rd46, %rd47, %rd3;
cvt.s64.s32 %rd49, %r40;
mad.lo.s64 %rd50, %rd5, %rd49, %rd48;
cvta.to.global.u64 %rd51, %rd16;
shl.b64 %rd52, %rd50, 2;
add.s64 %rd53, %rd51, %rd52;
st.global.f32 [%rd53], %f135;
$L__BB31_23:
ret;
}

.entry _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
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
.reg .pred %p<12>;
.reg .b32 %r<35>;
.reg .b32 %f<72>;
.reg .b64 %rd<23>;
ld.param.u64 %rd5, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
ld.param.u64 %rd6, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u32 %r12, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
ld.param.u32 %r13, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r14, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd7, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
griddepcontrol.launch_dependents;
mov.u32 %r1, %ctaid.x;
griddepcontrol.wait;
mov.u32 %r33, %ctaid.z;
setp.ge.s32 %p1, %r33, %r14;
@%p1 bra $L__BB39_10;
mov.u32 %r3, %tid.x;
cvta.to.global.u64 %rd10, %rd6;
cvta.to.global.u64 %rd11, %rd5;
mov.u32 %r4, %ctaid.y;
cvt.u64.u32 %rd12, %r1;
mul.lo.s64 %rd1, %rd7, %rd12;
shr.s32 %r15, %r12, 31;
shr.u32 %r16, %r15, 30;
add.s32 %r17, %r12, %r16;
shr.s32 %r5, %r17, 2;
mul.wide.u32 %rd13, %r3, 16;
add.s64 %rd2, %rd11, %rd13;
cvt.rn.f32.s32 %f1, %r12;
add.s64 %rd3, %rd10, %rd13;
mov.u32 %r6, %nctaid.y;
$L__BB39_2:
setp.ge.s32 %p2, %r4, %r13;
@%p2 bra $L__BB39_9;
ld.param.u64 %rd22, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
cvt.s64.s32 %rd14, %r33;
mad.lo.s64 %rd4, %rd22, %rd14, %rd1;
mul.lo.s32 %r8, %r33, %r13;
mov.u32 %r34, %r4;
$L__BB39_4:
setp.ge.s32 %p3, %r3, %r5;
mov.f32 %f67, 0f00000000;
@%p3 bra $L__BB39_6;
ld.param.u64 %rd21, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
cvt.s64.s32 %rd15, %r34;
mad.lo.s64 %rd16, %rd21, %rd15, %rd4;
shl.b64 %rd17, %rd16, 2;
add.s64 %rd18, %rd2, %rd17;
ld.global.v4.f32 {%f66, %f65, %f64, %f63}, [%rd18];
mul.ftz.f32 %f29, %f65, %f65;
fma.rn.ftz.f32 %f30, %f66, %f66, %f29;
fma.rn.ftz.f32 %f31, %f64, %f64, %f30;
fma.rn.ftz.f32 %f32, %f63, %f63, %f31;
add.ftz.f32 %f67, %f32, 0f00000000;
$L__BB39_6:
mov.b32 %r18, %f67;
shfl.sync.bfly.b32	%r19|%p5, %r18, 16, 31, -1;
mov.b32 %f33, %r19;
add.ftz.f32 %f34, %f67, %f33;
mov.b32 %r20, %f34;
shfl.sync.bfly.b32	%r21|%p6, %r20, 8, 31, -1;
mov.b32 %f35, %r21;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r22, %f36;
shfl.sync.bfly.b32	%r23|%p7, %r22, 4, 31, -1;
mov.b32 %f37, %r23;
add.ftz.f32 %f38, %f36, %f37;
mov.b32 %r24, %f38;
shfl.sync.bfly.b32	%r25|%p8, %r24, 2, 31, -1;
mov.b32 %f39, %r25;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r26, %f40;
shfl.sync.bfly.b32	%r27|%p9, %r26, 1, 31, -1;
mov.b32 %f41, %r27;
add.ftz.f32 %f42, %f40, %f41;
)PTX"
R"PTX(div.approx.ftz.f32 %f20, %f42, %f1;
@%p3 bra $L__BB39_8;
ld.param.f32 %f54, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_25];
ld.param.f32 %f53, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
add.s32 %r28, %r34, %r8;
mov.u32 %r29, %nctaid.x;
mad.lo.s32 %r30, %r28, %r29, %r1;
mul.lo.s32 %r31, %r30, %r12;
add.ftz.f32 %f43, %f53, %f20;
rsqrt.approx.ftz.f32 %f44, %f43;
mul.ftz.f32 %f45, %f66, %f44;
mul.ftz.f32 %f46, %f65, %f44;
mul.ftz.f32 %f47, %f64, %f44;
mul.ftz.f32 %f48, %f63, %f44;
mul.ftz.f32 %f49, %f54, %f45;
mul.ftz.f32 %f50, %f54, %f46;
mul.ftz.f32 %f51, %f54, %f47;
mul.ftz.f32 %f52, %f54, %f48;
mul.wide.s32 %rd19, %r31, 4;
add.s64 %rd20, %rd3, %rd19;
st.global.v4.f32 [%rd20], {%f49, %f50, %f51, %f52};
$L__BB39_8:
add.s32 %r34, %r34, %r6;
setp.lt.s32 %p10, %r34, %r13;
@%p10 bra $L__BB39_4;
$L__BB39_9:
mov.u32 %r32, %nctaid.z;
add.s32 %r33, %r33, %r32;
setp.lt.s32 %p11, %r33, %r14;
@%p11 bra $L__BB39_2;
$L__BB39_10:
ret;
}

.entry _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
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
.reg .pred %p<12>;
.reg .b32 %r<59>;
.reg .b32 %f<73>;
.reg .b64 %rd<37>;
ld.param.u32 %r25, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+8];
ld.param.u32 %r24, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+4];
ld.param.u32 %r23, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16];
ld.param.u32 %r22, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+8];
ld.param.u32 %r21, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+4];
ld.param.u32 %r20, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15];
ld.param.u32 %r19, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+8];
ld.param.u32 %r18, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+4];
ld.param.u32 %r17, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14];
ld.param.u64 %rd8, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
ld.param.u64 %rd9, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u32 %r14, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
ld.param.u32 %r15, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r16, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd10, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
ld.param.u64 %rd11, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
ld.param.f32 %f25, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
ld.param.u64 %rd13, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9];
ld.param.u64 %rd14, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10];
ld.param.u64 %rd15, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11];
griddepcontrol.launch_dependents;
mov.u32 %r1, %ctaid.x;
griddepcontrol.wait;
mov.u32 %r57, %ctaid.z;
setp.ge.s32 %p1, %r57, %r16;
@%p1 bra $L__BB71_10;
mov.u32 %r3, %tid.x;
cvta.to.global.u64 %rd17, %rd13;
cvta.to.global.u64 %rd18, %rd9;
cvta.to.global.u64 %rd19, %rd8;
mov.u32 %r4, %ctaid.y;
cvt.u64.u32 %rd20, %r1;
mul.lo.s64 %rd1, %rd10, %rd20;
mul.hi.u32 %r26, %r1, %r17;
add.s32 %r27, %r26, %r1;
shr.u32 %r28, %r27, %r18;
mul.lo.s32 %r29, %r28, %r19;
sub.s32 %r30, %r1, %r29;
cvt.u64.u32 %rd21, %r30;
mul.lo.s64 %rd2, %rd14, %rd21;
shr.s32 %r31, %r14, 31;
shr.u32 %r32, %r31, 30;
add.s32 %r33, %r14, %r32;
shr.s32 %r5, %r33, 2;
mul.wide.u32 %rd22, %r3, 16;
add.s64 %rd3, %rd19, %rd22;
cvt.rn.f32.s32 %f1, %r14;
add.s64 %rd4, %rd17, %rd22;
add.s64 %rd5, %rd18, %rd22;
mov.u32 %r6, %nctaid.y;
mov.u32 %r7, %nctaid.z;
mov.u32 %r8, %nctaid.x;
$L__BB71_2:
setp.ge.s32 %p2, %r4, %r15;
@%p2 bra $L__BB71_9;
ld.param.u64 %rd36, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12];
ld.param.u64 %rd35, [_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
cvt.s64.s32 %rd23, %r57;
mad.lo.s64 %rd6, %rd35, %rd23, %rd1;
mul.lo.s32 %r10, %r57, %r15;
mul.hi.u32 %r34, %r57, %r23;
add.s32 %r35, %r34, %r57;
shr.u32 %r36, %r35, %r24;
mul.lo.s32 %r37, %r36, %r25;
sub.s32 %r38, %r57, %r37;
cvt.u64.u32 %rd24, %r38;
mad.lo.s64 %rd7, %rd36, %rd24, %rd2;
mov.u32 %r58, %r4;
$L__BB71_4:
setp.ge.s32 %p3, %r3, %r5;
mov.f32 %f68, 0f00000000;
@%p3 bra $L__BB71_6;
cvt.s64.s32 %rd25, %r58;
mad.lo.s64 %rd26, %rd11, %rd25, %rd6;
shl.b64 %rd27, %rd26, 2;
add.s64 %rd28, %rd3, %rd27;
ld.global.v4.f32 {%f67, %f66, %f65, %f64}, [%rd28];
mul.ftz.f32 %f28, %f66, %f66;
fma.rn.ftz.f32 %f29, %f67, %f67, %f28;
fma.rn.ftz.f32 %f30, %f65, %f65, %f29;
fma.rn.ftz.f32 %f31, %f64, %f64, %f30;
add.ftz.f32 %f68, %f31, 0f00000000;
$L__BB71_6:
mov.b32 %r39, %f68;
shfl.sync.bfly.b32	%r40|%p5, %r39, 16, 31, -1;
mov.b32 %f32, %r40;
add.ftz.f32 %f33, %f68, %f32;
mov.b32 %r41, %f33;
shfl.sync.bfly.b32	%r42|%p6, %r41, 8, 31, -1;
mov.b32 %f34, %r42;
add.ftz.f32 %f35, %f33, %f34;
mov.b32 %r43, %f35;
shfl.sync.bfly.b32	%r44|%p7, %r43, 4, 31, -1;
mov.b32 %f36, %r44;
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r45, %f37;
shfl.sync.bfly.b32	%r46|%p8, %r45, 2, 31, -1;
mov.b32 %f38, %r46;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r47, %f39;
shfl.sync.bfly.b32	%r48|%p9, %r47, 1, 31, -1;
mov.b32 %f40, %r48;
add.ftz.f32 %f41, %f39, %f40;
div.approx.ftz.f32 %f20, %f41, %f1;
@%p3 bra $L__BB71_8;
add.s32 %r49, %r58, %r10;
mad.lo.s32 %r50, %r49, %r8, %r1;
mul.lo.s32 %r51, %r50, %r14;
add.ftz.f32 %f42, %f25, %f20;
rsqrt.approx.ftz.f32 %f43, %f42;
mul.ftz.f32 %f44, %f67, %f43;
mul.ftz.f32 %f45, %f66, %f43;
mul.ftz.f32 %f46, %f65, %f43;
mul.ftz.f32 %f47, %f64, %f43;
mul.hi.u32 %r52, %r58, %r20;
add.s32 %r53, %r52, %r58;
shr.u32 %r54, %r53, %r21;
mul.lo.s32 %r55, %r54, %r22;
sub.s32 %r56, %r58, %r55;
cvt.u64.u32 %rd29, %r56;
mad.lo.s64 %rd30, %rd15, %rd29, %rd7;
shl.b64 %rd31, %rd30, 2;
add.s64 %rd32, %rd4, %rd31;
ld.global.v4.f32 {%f48, %f49, %f50, %f51}, [%rd32];
mul.ftz.f32 %f52, %f44, %f48;
mul.ftz.f32 %f53, %f45, %f49;
mul.ftz.f32 %f54, %f46, %f50;
mul.ftz.f32 %f55, %f47, %f51;
mul.wide.s32 %rd33, %r51, 4;
add.s64 %rd34, %rd5, %rd33;
st.global.v4.f32 [%rd34], {%f52, %f53, %f54, %f55};
$L__BB71_8:
add.s32 %r58, %r58, %r6;
setp.lt.s32 %p10, %r58, %r15;
@%p10 bra $L__BB71_4;
$L__BB71_9:
add.s32 %r57, %r57, %r7;
setp.lt.s32 %p11, %r57, %r16;
@%p11 bra $L__BB71_2;
$L__BB71_10:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb(
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1,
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
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<47>;
.reg .b16 %rs<6>;
.reg .b32 %r<153>;
.reg .b32 %f<173>;
.reg .b64 %rd<89>;
ld.param.u32 %r64, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r63, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r62, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r61, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r59, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r58, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r57, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19];
ld.param.u32 %r56, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r55, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r54, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18];
ld.param.u32 %r53, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+8];
ld.param.u32 %r52, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+4];
ld.param.u32 %r51, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17];
ld.param.u32 %r50, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r49, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r48, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16];
ld.param.u64 %rd36, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0];
ld.param.u32 %r45, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r46, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r47, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd25, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
ld.param.u64 %rd28, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11];
ld.param.u32 %r60, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f40, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
ld.param.s8 %rs2, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31];
ld.param.s8 %rs3, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32];
cvta.to.global.u64 %rd1, %rd36;
griddepcontrol.launch_dependents;
mov.u32 %r1, %tid.x;
griddepcontrol.wait;
mov.u32 %r144, %ctaid.z;
setp.ge.s32 %p1, %r144, %r47;
@%p1 bra $L__BB76_42;
ld.param.u64 %rd86, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29];
ld.param.u64 %rd85, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21];
ld.param.u64 %rd82, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd79, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd77, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
mov.u32 %r66, %ctaid.x;
mov.u32 %r3, %ctaid.y;
cvt.u64.u32 %rd37, %r66;
mul.lo.s64 %rd2, %rd77, %rd37;
mul.hi.u32 %r67, %r66, %r51;
add.s32 %r68, %r67, %r66;
shr.u32 %r69, %r68, %r52;
mul.lo.s32 %r70, %r69, %r53;
sub.s32 %r71, %r66, %r70;
cvt.u64.u32 %rd38, %r71;
mul.lo.s64 %rd3, %rd82, %rd38;
and.b32 %r4, %r1, 31;
cvt.rn.f32.s32 %f1, %r45;
mul.lo.s64 %rd4, %rd79, %rd37;
cvt.s64.s32 %rd5, %r65;
or.b16 %rs1, %rs3, %rs2;
shr.u32 %r72, %r60, 31;
add.s32 %r73, %r60, %r72;
shr.s32 %r5, %r73, 1;
add.s32 %r7, %r61, %r62;
add.s32 %r8, %r7, %r63;
add.s32 %r9, %r8, %r64;
mul.lo.s32 %r10, %r62, 3;
mul.lo.s32 %r11, %r46, 3;
shl.b32 %r12, %r46, 1;
sub.ftz.f32 %f41, %f39, %f38;
max.ftz.f32 %f3, %f41, 0f3A83126F;
rcp.approx.ftz.f32 %f4, %f35;
mov.u32 %r13, %nctaid.y;
not.b32 %r74, %r1;
add.s32 %r14, %r45, %r74;
shr.u32 %r75, %r14, 6;
add.s32 %r76, %r75, 1;
and.b32 %r15, %r76, 15;
and.b32 %r16, %r76, 7;
and.b32 %r17, %r76, 3;
cvta.to.global.u64 %rd6, %rd86;
cvta.to.global.u64 %rd7, %rd85;
lg2.approx.ftz.f32 %f135, %f40;
lg2.approx.ftz.f32 %f150, %f4;
mul.ftz.f32 %f151, %f150, 0f3F317218;
fma.rn.ftz.f32 %f152, %f151, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f29, %f37, %f152;
$L__BB76_2:
setp.ge.s32 %p2, %r3, %r46;
@%p2 bra $L__BB76_41;
ld.param.u64 %rd84, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15];
ld.param.u64 %rd80, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd78, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7];
cvt.s64.s32 %rd39, %r144;
mad.lo.s64 %rd8, %rd78, %rd39, %rd2;
mul.hi.u32 %r77, %r144, %r57;
add.s32 %r78, %r77, %r144;
shr.u32 %r79, %r78, %r58;
mul.lo.s32 %r80, %r79, %r59;
sub.s32 %r81, %r144, %r80;
cvt.u64.u32 %rd40, %r81;
mad.lo.s64 %rd9, %rd84, %rd40, %rd3;
mad.lo.s64 %rd10, %rd80, %rd39, %rd4;
mov.u32 %r145, %r3;
$L__BB76_4:
setp.ge.s32 %p3, %r1, %r45;
cvt.s64.s32 %rd11, %r145;
mad.lo.s64 %rd12, %rd25, %rd11, %rd8;
shl.b64 %rd41, %rd12, 2;
add.s64 %rd13, %rd1, %rd41;
mov.f32 %f168, 0f00000000;
@%p3 bra $L__BB76_18;
setp.lt.u32 %p4, %r14, 960;
mov.f32 %f168, 0f00000000;
mov.u32 %r150, %r1;
@%p4 bra $L__BB76_8;
shr.u32 %r82, %r14, 6;
add.s32 %r83, %r82, 1;
and.b32 %r84, %r83, 134217712;
neg.s32 %r149, %r84;
mul.wide.u32 %rd43, %r1, 4;
add.s64 %rd44, %rd43, %rd1;
add.s64 %rd45, %rd44, %rd41;
add.s64 %rd87, %rd45, 2048;
mov.f32 %f168, 0f00000000;
mov.u32 %r150, %r1;
$L__BB76_7:
.pragma "nounroll";
ld.global.f32 %f46, [%rd87+-2048];
fma.rn.ftz.f32 %f47, %f46, %f46, %f168;
ld.global.f32 %f48, [%rd87+-1792];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd87+-1536];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd87+-1280];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd87+-1024];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd87+-768];
fma.rn.ftz.f32 %f57, %f56, %f56, %f55;
ld.global.f32 %f58, [%rd87+-512];
fma.rn.ftz.f32 %f59, %f58, %f58, %f57;
ld.global.f32 %f60, [%rd87+-256];
fma.rn.ftz.f32 %f61, %f60, %f60, %f59;
ld.global.f32 %f62, [%rd87];
fma.rn.ftz.f32 %f63, %f62, %f62, %f61;
ld.global.f32 %f64, [%rd87+256];
fma.rn.ftz.f32 %f65, %f64, %f64, %f63;
ld.global.f32 %f66, [%rd87+512];
fma.rn.ftz.f32 %f67, %f66, %f66, %f65;
ld.global.f32 %f68, [%rd87+768];
fma.rn.ftz.f32 %f69, %f68, %f68, %f67;
ld.global.f32 %f70, [%rd87+1024];
fma.rn.ftz.f32 %f71, %f70, %f70, %f69;
ld.global.f32 %f72, [%rd87+1280];
fma.rn.ftz.f32 %f73, %f72, %f72, %f71;
ld.global.f32 %f74, [%rd87+1536];
fma.rn.ftz.f32 %f75, %f74, %f74, %f73;
ld.global.f32 %f76, [%rd87+1792];
fma.rn.ftz.f32 %f168, %f76, %f76, %f75;
add.s32 %r150, %r150, 1024;
add.s32 %r149, %r149, 16;
add.s64 %rd87, %rd87, 4096;
setp.eq.s32 %p5, %r149, 0;
@%p5 bra $L__BB76_8;
bra.uni $L__BB76_7;
$L__BB76_8:
setp.eq.s32 %p6, %r15, 0;
@%p6 bra $L__BB76_18;
add.s32 %r85, %r15, -1;
setp.lt.u32 %p7, %r85, 7;
@%p7 bra $L__BB76_11;
mul.wide.u32 %rd46, %r150, 4;
add.s64 %rd47, %rd13, %rd46;
ld.global.f32 %f78, [%rd47];
fma.rn.ftz.f32 %f79, %f78, %f78, %f168;
ld.global.f32 %f80, [%rd47+256];
fma.rn.ftz.f32 %f81, %f80, %f80, %f79;
ld.global.f32 %f82, [%rd47+512];
fma.rn.ftz.f32 %f83, %f82, %f82, %f81;
ld.global.f32 %f84, [%rd47+768];
fma.rn.ftz.f32 %f85, %f84, %f84, %f83;
ld.global.f32 %f86, [%rd47+1024];
fma.rn.ftz.f32 %f87, %f86, %f86, %f85;
ld.global.f32 %f88, [%rd47+1280];
fma.rn.ftz.f32 %f89, %f88, %f88, %f87;
ld.global.f32 %f90, [%rd47+1536];
fma.rn.ftz.f32 %f91, %f90, %f90, %f89;
ld.global.f32 %f92, [%rd47+1792];
fma.rn.ftz.f32 %f168, %f92, %f92, %f91;
add.s32 %r150, %r150, 512;
$L__BB76_11:
setp.eq.s32 %p8, %r16, 0;
@%p8 bra $L__BB76_18;
add.s32 %r86, %r16, -1;
setp.lt.u32 %p9, %r86, 3;
@%p9 bra $L__BB76_14;
mul.wide.u32 %rd48, %r150, 4;
add.s64 %rd49, %rd13, %rd48;
ld.global.f32 %f94, [%rd49];
fma.rn.ftz.f32 %f95, %f94, %f94, %f168;
ld.global.f32 %f96, [%rd49+256];
fma.rn.ftz.f32 %f97, %f96, %f96, %f95;
ld.global.f32 %f98, [%rd49+512];
fma.rn.ftz.f32 %f99, %f98, %f98, %f97;
ld.global.f32 %f100, [%rd49+768];
fma.rn.ftz.f32 %f168, %f100, %f100, %f99;
add.s32 %r150, %r150, 256;
$L__BB76_14:
setp.eq.s32 %p10, %r17, 0;
@%p10 bra $L__BB76_18;
setp.eq.s32 %p11, %r17, 1;
mul.wide.u32 %rd50, %r150, 4;
add.s64 %rd15, %rd13, %rd50;
ld.global.f32 %f101, [%rd15];
fma.rn.ftz.f32 %f168, %f101, %f101, %f168;
@%p11 bra $L__BB76_18;
setp.eq.s32 %p12, %r17, 2;
ld.global.f32 %f102, [%rd15+256];
fma.rn.ftz.f32 %f168, %f102, %f102, %f168;
@%p12 bra $L__BB76_18;
ld.global.f32 %f103, [%rd15+512];
fma.rn.ftz.f32 %f168, %f103, %f103, %f168;
$L__BB76_18:
setp.ne.s32 %p13, %r4, 0;
mov.b32 %r87, %f168;
shfl.sync.bfly.b32	%r88|%p14, %r87, 16, 31, -1;
mov.b32 %f104, %r88;
add.ftz.f32 %f105, %f168, %f104;
mov.b32 %r89, %f105;
shfl.sync.bfly.b32	%r90|%p15, %r89, 8, 31, -1;
mov.b32 %f106, %r90;
add.ftz.f32 %f107, %f105, %f106;
mov.b32 %r91, %f107;
shfl.sync.bfly.b32	%r92|%p16, %r91, 4, 31, -1;
mov.b32 %f108, %r92;
add.ftz.f32 %f109, %f107, %f108;
mov.b32 %r93, %f109;
shfl.sync.bfly.b32	%r94|%p17, %r93, 2, 31, -1;
mov.b32 %f110, %r94;
add.ftz.f32 %f111, %f109, %f110;
mov.b32 %r95, %f111;
shfl.sync.bfly.b32	%r96|%p18, %r95, 1, 31, -1;
mov.b32 %f112, %r96;
add.ftz.f32 %f19, %f111, %f112;
@%p13 bra $L__BB76_20;
shr.u32 %r97, %r1, 3;
mov.u32 %r98, s_sum;
add.s32 %r99, %r98, %r97;
st.shared.f32 [%r99], %f19;
$L__BB76_20:
setp.gt.u32 %p19, %r4, 1;
bar.sync 0;
mov.f32 %f169, 0f00000000;
@%p19 bra $L__BB76_22;
shl.b32 %r100, %r4, 2;
mov.u32 %r101, s_sum;
add.s32 %r102, %r101, %r100;
ld.shared.f32 %f169, [%r102];
$L__BB76_22:
setp.eq.s32 %p20, %r65, 0;
mov.b32 %r103, %f169;
shfl.sync.bfly.b32	%r104|%p21, %r103, 16, 31, -1;
mov.b32 %f114, %r104;
add.ftz.f32 %f115, %f169, %f114;
mov.b32 %r105, %f115;
shfl.sync.bfly.b32	%r106|%p22, %r105, 8, 31, -1;
mov.b32 %f116, %r106;
add.ftz.f32 %f117, %f115, %f116;
mov.b32 %r107, %f117;
shfl.sync.bfly.b32	%r108|%p23, %r107, 4, 31, -1;
mov.b32 %f118, %r108;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r109, %f119;
shfl.sync.bfly.b32	%r110|%p24, %r109, 2, 31, -1;
mov.b32 %f120, %r110;
add.ftz.f32 %f121, %f119, %f120;
mov.b32 %r111, %f121;
shfl.sync.bfly.b32	%r112|%p25, %r111, 1, 31, -1;
mov.b32 %f122, %r112;
add.ftz.f32 %f123, %f121, %f122;
div.approx.ftz.f32 %f124, %f123, %f1;
add.ftz.f32 %f22, %f34, %f124;
mad.lo.s64 %rd88, %rd28, %rd11, %rd10;
@%p20 bra $L__BB76_24;
shl.b64 %rd51, %rd11, 3;
add.s64 %rd52, %rd6, %rd51;
ld.global.u64 %rd53, [%rd52];
mad.lo.s64 %rd88, %rd53, %rd5, %rd4;
$L__BB76_24:
shl.b32 %r113, %r1, 1;
setp.ge.s32 %p26, %r113, %r45;
@%p26 bra $L__BB76_40;
ld.param.u64 %rd83, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14];
ld.param.u64 %rd81, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12];
ld.param.u64 %rd76, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1];
shl.b32 %r151, %r1, 1;
cvta.to.global.u64 %rd54, %rd76;
shl.b64 %rd55, %rd88, 2;
add.s64 %rd21, %rd54, %rd55;
rsqrt.approx.ftz.f32 %f23, %f22;
mul.hi.u32 %r114, %r145, %r54;
add.s32 %r115, %r114, %r145;
shr.u32 %r116, %r115, %r55;
mul.lo.s32 %r117, %r116, %r56;
sub.s32 %r118, %r145, %r117;
cvt.u64.u32 %rd56, %r118;
mad.lo.s64 %rd57, %rd83, %rd56, %rd9;
cvta.to.global.u64 %rd58, %rd81;
shl.b64 %rd59, %rd57, 2;
add.s64 %rd22, %rd58, %rd59;
add.s32 %r31, %r145, %r12;
sub.s32 %r32, %r31, %r46;
$L__BB76_26:
setp.ne.s16 %p27, %rs1, 0;
setp.lt.s32 %p28, %r151, %r60;
and.pred %p29, %p27, %p28;
shr.u32 %r34, %r151, 1;
add.s32 %r119, %r34, %r5;
add.s32 %r120, %r151, 1;
selp.b32 %r35, %r34, %r151, %p29;
selp.b32 %r36, %r119, %r120, %p29;
mul.wide.u32 %rd60, %r35, 4;
add.s64 %rd61, %rd13, %rd60;
ld.global.f32 %f125, [%rd61];
mul.ftz.f32 %f126, %f23, %f125;
mul.hi.u32 %r121, %r35, %r48;
add.s32 %r122, %r121, %r35;
shr.u32 %r123, %r122, %r49;
mul.lo.s32 %r124, %r123, %r50;
sub.s32 %r125, %r35, %r124;
mul.wide.u32 %rd62, %r125, 4;
add.s64 %rd63, %rd22, %rd62;
ld.global.f32 %f127, [%rd63];
mul.ftz.f32 %f24, %f126, %f127;
mul.wide.s32 %rd64, %r36, 4;
add.s64 %rd65, %rd13, %rd64;
ld.global.f32 %f128, [%rd65];
mul.ftz.f32 %f129, %f23, %f128;
mul.hi.u32 %r126, %r36, %r48;
add.s32 %r127, %r126, %r36;
shr.u32 %r128, %r127, %r49;
mul.lo.s32 %r129, %r128, %r50;
sub.s32 %r130, %r36, %r129;
mul.wide.u32 %rd66, %r130, 4;
add.s64 %rd67, %rd22, %rd66;
ld.global.f32 %f130, [%rd67];
mul.ftz.f32 %f172, %f129, %f130;
@%p28 bra $L__BB76_28;
mul.wide.u32 %rd68, %r35, 4;
add.s64 %rd69, %rd21, %rd68;
st.global.f32 [%rd69], %f24;
bra.uni $L__BB76_39;
$L__BB76_28:
setp.eq.s16 %p30, %rs3, 0;
mov.u32 %r152, %r145;
@%p30 bra $L__BB76_36;
ld.param.s8 %rs5, [_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33];
setp.eq.s16 %p31, %rs5, 0;
rem.s32 %r37, %r34, %r9;
@%p31 bra $L__BB76_33;
mul.hi.u32 %r132, %r37, -1431655765;
shr.u32 %r133, %r132, 1;
mul.lo.s32 %r134, %r133, 3;
sub.s32 %r38, %r37, %r134;
setp.eq.s32 %p32, %r38, 1;
setp.lt.s32 %p33, %r37, %r10;
and.pred %p34, %p32, %p33;
mov.u32 %r152, %r32;
@%p34 bra $L__BB76_36;
setp.eq.s32 %p35, %r38, 2;
mul.lo.s32 %r135, %r63, 3;
setp.lt.s32 %p36, %r37, %r135;
and.pred %p37, %p35, %p36;
mov.u32 %r152, %r31;
@%p37 bra $L__BB76_36;
setp.eq.s32 %p38, %r38, 0;
mul.lo.s32 %r137, %r61, 3;
setp.lt.s32 %p39, %r37, %r137;
selp.b32 %r139, 0, %r11, %p39;
selp.b32 %r140, %r139, %r11, %p38;
add.s32 %r152, %r145, %r140;
bra.uni $L__BB76_36;
$L__BB76_33:
setp.lt.s32 %p40, %r37, %r61;
mov.u32 %r152, %r145;
@%p40 bra $L__BB76_36;
setp.lt.s32 %p41, %r37, %r7;
mov.u32 %r152, %r32;
@%p41 bra $L__BB76_36;
setp.lt.s32 %p42, %r37, %r8;
selp.b32 %r141, %r12, %r11, %p42;
add.s32 %r152, %r145, %r141;
$L__BB76_36:
setp.eq.ftz.f32 %p43, %f36, 0f00000000;
mul.wide.s32 %rd70, %r152, 4;
add.s64 %rd71, %rd7, %rd70;
ld.global.u32 %r142, [%rd71];
cvt.rn.f32.s32 %f131, %r142;
cvt.rn.f32.u32 %f132, %r151;
mov.f32 %f133, 0f40000000;
div.approx.ftz.f32 %f134, %f132, %f133;
mul.ftz.f32 %f136, %f134, %f135;
ex2.approx.ftz.f32 %f137, %f136;
mul.ftz.f32 %f138, %f137, %f131;
mov.f32 %f139, 0f3F800000;
div.approx.ftz.f32 %f26, %f138, %f139;
mul.ftz.f32 %f171, %f35, %f26;
mov.f32 %f170, %f37;
@%p43 bra $L__BB76_38;
cvt.rn.f32.u32 %f140, %r34;
sub.ftz.f32 %f141, %f140, %f38;
div.approx.ftz.f32 %f142, %f141, %f3;
max.ftz.f32 %f143, %f142, 0f00000000;
min.ftz.f32 %f144, %f143, 0f3F800000;
mov.f32 %f145, 0f3F800000;
sub.ftz.f32 %f146, %f145, %f144;
mul.ftz.f32 %f147, %f36, %f146;
sub.ftz.f32 %f148, %f145, %f147;
mul.ftz.f32 %f149, %f171, %f148;
fma.rn.ftz.f32 %f171, %f26, %f147, %f149;
mov.f32 %f170, %f29;
$L__BB76_38:
cos.approx.ftz.f32 %f153, %f171;
mul.ftz.f32 %f154, %f170, %f153;
sin.approx.ftz.f32 %f155, %f171;
mul.ftz.f32 %f156, %f170, %f155;
mul.ftz.f32 %f157, %f24, %f154;
mul.ftz.f32 %f158, %f172, %f156;
sub.ftz.f32 %f159, %f157, %f158;
mul.wide.u32 %rd72, %r35, 4;
add.s64 %rd73, %rd21, %rd72;
st.global.f32 [%rd73], %f159;
mul.ftz.f32 %f160, %f24, %f156;
fma.rn.ftz.f32 %f172, %f172, %f154, %f160;
$L__BB76_39:
mul.wide.s32 %rd74, %r36, 4;
add.s64 %rd75, %rd21, %rd74;
st.global.f32 [%rd75], %f172;
add.s32 %r151, %r151, 128;
setp.lt.s32 %p44, %r151, %r45;
@%p44 bra $L__BB76_26;
$L__BB76_40:
bar.sync 0;
add.s32 %r145, %r145, %r13;
setp.lt.s32 %p45, %r145, %r46;
@%p45 bra $L__BB76_4;
$L__BB76_41:
mov.u32 %r143, %nctaid.z;
add.s32 %r144, %r144, %r143;
setp.lt.s32 %p46, %r144, %r47;
@%p46 bra $L__BB76_2;
$L__BB76_42:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb(
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1,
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
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<47>;
.reg .b16 %rs<6>;
.reg .b32 %r<153>;
.reg .b32 %f<173>;
.reg .b64 %rd<89>;
ld.param.u32 %r64, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r63, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r62, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r61, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f39, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r59, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r58, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r57, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_19];
ld.param.u32 %r56, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r55, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r54, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_18];
ld.param.u32 %r53, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+8];
ld.param.u32 %r52, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17+4];
ld.param.u32 %r51, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_17];
ld.param.u32 %r50, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r49, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r48, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_16];
ld.param.u64 %rd36, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_0];
ld.param.u32 %r45, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r46, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r47, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd25, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_6];
ld.param.u64 %rd28, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_11];
ld.param.u32 %r60, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_20];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f40, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_26];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_30];
ld.param.s8 %rs2, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_31];
ld.param.s8 %rs3, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_32];
cvta.to.global.u64 %rd1, %rd36;
griddepcontrol.launch_dependents;
mov.u32 %r1, %tid.x;
griddepcontrol.wait;
mov.u32 %r144, %ctaid.z;
setp.ge.s32 %p1, %r144, %r47;
@%p1 bra $L__BB78_42;
ld.param.u64 %rd86, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_29];
ld.param.u64 %rd85, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_21];
ld.param.u64 %rd82, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd79, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd77, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_5];
mov.u32 %r66, %ctaid.x;
mov.u32 %r3, %ctaid.y;
cvt.u64.u32 %rd37, %r66;
mul.lo.s64 %rd2, %rd77, %rd37;
mul.hi.u32 %r67, %r66, %r51;
add.s32 %r68, %r67, %r66;
shr.u32 %r69, %r68, %r52;
mul.lo.s32 %r70, %r69, %r53;
sub.s32 %r71, %r66, %r70;
cvt.u64.u32 %rd38, %r71;
mul.lo.s64 %rd3, %rd82, %rd38;
and.b32 %r4, %r1, 31;
cvt.rn.f32.s32 %f1, %r45;
mul.lo.s64 %rd4, %rd79, %rd37;
cvt.s64.s32 %rd5, %r65;
or.b16 %rs1, %rs3, %rs2;
shr.u32 %r72, %r60, 31;
add.s32 %r73, %r60, %r72;
shr.s32 %r5, %r73, 1;
add.s32 %r7, %r61, %r62;
add.s32 %r8, %r7, %r63;
add.s32 %r9, %r8, %r64;
mul.lo.s32 %r10, %r62, 3;
mul.lo.s32 %r11, %r46, 3;
shl.b32 %r12, %r46, 1;
sub.ftz.f32 %f41, %f39, %f38;
max.ftz.f32 %f3, %f41, 0f3A83126F;
rcp.approx.ftz.f32 %f4, %f35;
mov.u32 %r13, %nctaid.y;
not.b32 %r74, %r1;
add.s32 %r14, %r45, %r74;
shr.u32 %r75, %r14, 8;
add.s32 %r76, %r75, 1;
and.b32 %r15, %r76, 15;
and.b32 %r16, %r76, 7;
and.b32 %r17, %r76, 3;
cvta.to.global.u64 %rd6, %rd86;
cvta.to.global.u64 %rd7, %rd85;
lg2.approx.ftz.f32 %f135, %f40;
lg2.approx.ftz.f32 %f150, %f4;
mul.ftz.f32 %f151, %f150, 0f3F317218;
fma.rn.ftz.f32 %f152, %f151, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f29, %f37, %f152;
$L__BB78_2:
setp.ge.s32 %p2, %r3, %r46;
@%p2 bra $L__BB78_41;
ld.param.u64 %rd84, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_15];
ld.param.u64 %rd80, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd78, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_7];
cvt.s64.s32 %rd39, %r144;
mad.lo.s64 %rd8, %rd78, %rd39, %rd2;
mul.hi.u32 %r77, %r144, %r57;
add.s32 %r78, %r77, %r144;
shr.u32 %r79, %r78, %r58;
mul.lo.s32 %r80, %r79, %r59;
sub.s32 %r81, %r144, %r80;
cvt.u64.u32 %rd40, %r81;
mad.lo.s64 %rd9, %rd84, %rd40, %rd3;
mad.lo.s64 %rd10, %rd80, %rd39, %rd4;
mov.u32 %r145, %r3;
$L__BB78_4:
setp.ge.s32 %p3, %r1, %r45;
cvt.s64.s32 %rd11, %r145;
mad.lo.s64 %rd12, %rd25, %rd11, %rd8;
shl.b64 %rd41, %rd12, 2;
add.s64 %rd13, %rd1, %rd41;
mov.f32 %f168, 0f00000000;
@%p3 bra $L__BB78_18;
setp.lt.u32 %p4, %r14, 3840;
mov.f32 %f168, 0f00000000;
mov.u32 %r150, %r1;
@%p4 bra $L__BB78_8;
shr.u32 %r82, %r14, 8;
add.s32 %r83, %r82, 1;
and.b32 %r84, %r83, 33554416;
neg.s32 %r149, %r84;
mul.wide.u32 %rd43, %r1, 4;
add.s64 %rd44, %rd43, %rd1;
add.s64 %rd45, %rd44, %rd41;
add.s64 %rd87, %rd45, 8192;
mov.f32 %f168, 0f00000000;
mov.u32 %r150, %r1;
$L__BB78_7:
.pragma "nounroll";
ld.global.f32 %f46, [%rd87+-8192];
fma.rn.ftz.f32 %f47, %f46, %f46, %f168;
ld.global.f32 %f48, [%rd87+-7168];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd87+-6144];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd87+-5120];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd87+-4096];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd87+-3072];
fma.rn.ftz.f32 %f57, %f56, %f56, %f55;
ld.global.f32 %f58, [%rd87+-2048];
fma.rn.ftz.f32 %f59, %f58, %f58, %f57;
ld.global.f32 %f60, [%rd87+-1024];
fma.rn.ftz.f32 %f61, %f60, %f60, %f59;
ld.global.f32 %f62, [%rd87];
fma.rn.ftz.f32 %f63, %f62, %f62, %f61;
ld.global.f32 %f64, [%rd87+1024];
fma.rn.ftz.f32 %f65, %f64, %f64, %f63;
ld.global.f32 %f66, [%rd87+2048];
fma.rn.ftz.f32 %f67, %f66, %f66, %f65;
ld.global.f32 %f68, [%rd87+3072];
fma.rn.ftz.f32 %f69, %f68, %f68, %f67;
ld.global.f32 %f70, [%rd87+4096];
fma.rn.ftz.f32 %f71, %f70, %f70, %f69;
ld.global.f32 %f72, [%rd87+5120];
fma.rn.ftz.f32 %f73, %f72, %f72, %f71;
ld.global.f32 %f74, [%rd87+6144];
fma.rn.ftz.f32 %f75, %f74, %f74, %f73;
ld.global.f32 %f76, [%rd87+7168];
fma.rn.ftz.f32 %f168, %f76, %f76, %f75;
add.s32 %r150, %r150, 4096;
add.s32 %r149, %r149, 16;
add.s64 %rd87, %rd87, 16384;
setp.eq.s32 %p5, %r149, 0;
@%p5 bra $L__BB78_8;
bra.uni $L__BB78_7;
$L__BB78_8:
setp.eq.s32 %p6, %r15, 0;
@%p6 bra $L__BB78_18;
add.s32 %r85, %r15, -1;
setp.lt.u32 %p7, %r85, 7;
@%p7 bra $L__BB78_11;
mul.wide.u32 %rd46, %r150, 4;
add.s64 %rd47, %rd13, %rd46;
ld.global.f32 %f78, [%rd47];
fma.rn.ftz.f32 %f79, %f78, %f78, %f168;
ld.global.f32 %f80, [%rd47+1024];
fma.rn.ftz.f32 %f81, %f80, %f80, %f79;
ld.global.f32 %f82, [%rd47+2048];
fma.rn.ftz.f32 %f83, %f82, %f82, %f81;
ld.global.f32 %f84, [%rd47+3072];
fma.rn.ftz.f32 %f85, %f84, %f84, %f83;
ld.global.f32 %f86, [%rd47+4096];
fma.rn.ftz.f32 %f87, %f86, %f86, %f85;
ld.global.f32 %f88, [%rd47+5120];
fma.rn.ftz.f32 %f89, %f88, %f88, %f87;
ld.global.f32 %f90, [%rd47+6144];
fma.rn.ftz.f32 %f91, %f90, %f90, %f89;
ld.global.f32 %f92, [%rd47+7168];
fma.rn.ftz.f32 %f168, %f92, %f92, %f91;
add.s32 %r150, %r150, 2048;
$L__BB78_11:
setp.eq.s32 %p8, %r16, 0;
@%p8 bra $L__BB78_18;
add.s32 %r86, %r16, -1;
setp.lt.u32 %p9, %r86, 3;
@%p9 bra $L__BB78_14;
mul.wide.u32 %rd48, %r150, 4;
add.s64 %rd49, %rd13, %rd48;
ld.global.f32 %f94, [%rd49];
fma.rn.ftz.f32 %f95, %f94, %f94, %f168;
ld.global.f32 %f96, [%rd49+1024];
fma.rn.ftz.f32 %f97, %f96, %f96, %f95;
ld.global.f32 %f98, [%rd49+2048];
fma.rn.ftz.f32 %f99, %f98, %f98, %f97;
ld.global.f32 %f100, [%rd49+3072];
fma.rn.ftz.f32 %f168, %f100, %f100, %f99;
add.s32 %r150, %r150, 1024;
$L__BB78_14:
setp.eq.s32 %p10, %r17, 0;
@%p10 bra $L__BB78_18;
setp.eq.s32 %p11, %r17, 1;
mul.wide.u32 %rd50, %r150, 4;
add.s64 %rd15, %rd13, %rd50;
ld.global.f32 %f101, [%rd15];
fma.rn.ftz.f32 %f168, %f101, %f101, %f168;
@%p11 bra $L__BB78_18;
setp.eq.s32 %p12, %r17, 2;
ld.global.f32 %f102, [%rd15+1024];
fma.rn.ftz.f32 %f168, %f102, %f102, %f168;
@%p12 bra $L__BB78_18;
ld.global.f32 %f103, [%rd15+2048];
fma.rn.ftz.f32 %f168, %f103, %f103, %f168;
$L__BB78_18:
setp.ne.s32 %p13, %r4, 0;
mov.b32 %r87, %f168;
shfl.sync.bfly.b32	%r88|%p14, %r87, 16, 31, -1;
mov.b32 %f104, %r88;
add.ftz.f32 %f105, %f168, %f104;
mov.b32 %r89, %f105;
shfl.sync.bfly.b32	%r90|%p15, %r89, 8, 31, -1;
mov.b32 %f106, %r90;
add.ftz.f32 %f107, %f105, %f106;
mov.b32 %r91, %f107;
shfl.sync.bfly.b32	%r92|%p16, %r91, 4, 31, -1;
mov.b32 %f108, %r92;
add.ftz.f32 %f109, %f107, %f108;
mov.b32 %r93, %f109;
shfl.sync.bfly.b32	%r94|%p17, %r93, 2, 31, -1;
mov.b32 %f110, %r94;
add.ftz.f32 %f111, %f109, %f110;
mov.b32 %r95, %f111;
shfl.sync.bfly.b32	%r96|%p18, %r95, 1, 31, -1;
mov.b32 %f112, %r96;
add.ftz.f32 %f19, %f111, %f112;
@%p13 bra $L__BB78_20;
shr.u32 %r97, %r1, 3;
mov.u32 %r98, s_sum;
add.s32 %r99, %r98, %r97;
st.shared.f32 [%r99], %f19;
$L__BB78_20:
setp.gt.u32 %p19, %r4, 7;
bar.sync 0;
mov.f32 %f169, 0f00000000;
@%p19 bra $L__BB78_22;
shl.b32 %r100, %r4, 2;
mov.u32 %r101, s_sum;
add.s32 %r102, %r101, %r100;
ld.shared.f32 %f169, [%r102];
$L__BB78_22:
setp.eq.s32 %p20, %r65, 0;
mov.b32 %r103, %f169;
shfl.sync.bfly.b32	%r104|%p21, %r103, 16, 31, -1;
mov.b32 %f114, %r104;
add.ftz.f32 %f115, %f169, %f114;
mov.b32 %r105, %f115;
shfl.sync.bfly.b32	%r106|%p22, %r105, 8, 31, -1;
mov.b32 %f116, %r106;
add.ftz.f32 %f117, %f115, %f116;
mov.b32 %r107, %f117;
shfl.sync.bfly.b32	%r108|%p23, %r107, 4, 31, -1;
mov.b32 %f118, %r108;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r109, %f119;
shfl.sync.bfly.b32	%r110|%p24, %r109, 2, 31, -1;
mov.b32 %f120, %r110;
add.ftz.f32 %f121, %f119, %f120;
mov.b32 %r111, %f121;
shfl.sync.bfly.b32	%r112|%p25, %r111, 1, 31, -1;
mov.b32 %f122, %r112;
add.ftz.f32 %f123, %f121, %f122;
div.approx.ftz.f32 %f124, %f123, %f1;
add.ftz.f32 %f22, %f34, %f124;
mad.lo.s64 %rd88, %rd28, %rd11, %rd10;
@%p20 bra $L__BB78_24;
shl.b64 %rd51, %rd11, 3;
add.s64 %rd52, %rd6, %rd51;
ld.global.u64 %rd53, [%rd52];
mad.lo.s64 %rd88, %rd53, %rd5, %rd4;
$L__BB78_24:
shl.b32 %r113, %r1, 1;
setp.ge.s32 %p26, %r113, %r45;
@%p26 bra $L__BB78_40;
ld.param.u64 %rd83, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_14];
ld.param.u64 %rd81, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_12];
ld.param.u64 %rd76, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_1];
shl.b32 %r151, %r1, 1;
cvta.to.global.u64 %rd54, %rd76;
shl.b64 %rd55, %rd88, 2;
add.s64 %rd21, %rd54, %rd55;
rsqrt.approx.ftz.f32 %f23, %f22;
mul.hi.u32 %r114, %r145, %r54;
add.s32 %r115, %r114, %r145;
shr.u32 %r116, %r115, %r55;
mul.lo.s32 %r117, %r116, %r56;
sub.s32 %r118, %r145, %r117;
cvt.u64.u32 %rd56, %r118;
mad.lo.s64 %rd57, %rd83, %rd56, %rd9;
cvta.to.global.u64 %rd58, %rd81;
shl.b64 %rd59, %rd57, 2;
add.s64 %rd22, %rd58, %rd59;
add.s32 %r31, %r145, %r12;
sub.s32 %r32, %r31, %r46;
$L__BB78_26:
setp.ne.s16 %p27, %rs1, 0;
setp.lt.s32 %p28, %r151, %r60;
and.pred %p29, %p27, %p28;
shr.u32 %r34, %r151, 1;
add.s32 %r119, %r34, %r5;
add.s32 %r120, %r151, 1;
selp.b32 %r35, %r34, %r151, %p29;
selp.b32 %r36, %r119, %r120, %p29;
mul.wide.u32 %rd60, %r35, 4;
add.s64 %rd61, %rd13, %rd60;
ld.global.f32 %f125, [%rd61];
mul.ftz.f32 %f126, %f23, %f125;
mul.hi.u32 %r121, %r35, %r48;
add.s32 %r122, %r121, %r35;
shr.u32 %r123, %r122, %r49;
mul.lo.s32 %r124, %r123, %r50;
sub.s32 %r125, %r35, %r124;
mul.wide.u32 %rd62, %r125, 4;
add.s64 %rd63, %rd22, %rd62;
ld.global.f32 %f127, [%rd63];
mul.ftz.f32 %f24, %f126, %f127;
mul.wide.s32 %rd64, %r36, 4;
add.s64 %rd65, %rd13, %rd64;
ld.global.f32 %f128, [%rd65];
mul.ftz.f32 %f129, %f23, %f128;
mul.hi.u32 %r126, %r36, %r48;
add.s32 %r127, %r126, %r36;
shr.u32 %r128, %r127, %r49;
mul.lo.s32 %r129, %r128, %r50;
sub.s32 %r130, %r36, %r129;
mul.wide.u32 %rd66, %r130, 4;
add.s64 %rd67, %rd22, %rd66;
ld.global.f32 %f130, [%rd67];
mul.ftz.f32 %f172, %f129, %f130;
@%p28 bra $L__BB78_28;
mul.wide.u32 %rd68, %r35, 4;
add.s64 %rd69, %rd21, %rd68;
st.global.f32 [%rd69], %f24;
bra.uni $L__BB78_39;
$L__BB78_28:
setp.eq.s16 %p30, %rs3, 0;
mov.u32 %r152, %r145;
@%p30 bra $L__BB78_36;
ld.param.s8 %rs5, [_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb_param_33];
setp.eq.s16 %p31, %rs5, 0;
rem.s32 %r37, %r34, %r9;
@%p31 bra $L__BB78_33;
mul.hi.u32 %r132, %r37, -1431655765;
shr.u32 %r133, %r132, 1;
mul.lo.s32 %r134, %r133, 3;
sub.s32 %r38, %r37, %r134;
setp.eq.s32 %p32, %r38, 1;
setp.lt.s32 %p33, %r37, %r10;
and.pred %p34, %p32, %p33;
mov.u32 %r152, %r32;
@%p34 bra $L__BB78_36;
setp.eq.s32 %p35, %r38, 2;
mul.lo.s32 %r135, %r63, 3;
setp.lt.s32 %p36, %r37, %r135;
and.pred %p37, %p35, %p36;
mov.u32 %r152, %r31;
@%p37 bra $L__BB78_36;
setp.eq.s32 %p38, %r38, 0;
mul.lo.s32 %r137, %r61, 3;
setp.lt.s32 %p39, %r37, %r137;
selp.b32 %r139, 0, %r11, %p39;
selp.b32 %r140, %r139, %r11, %p38;
add.s32 %r152, %r145, %r140;
bra.uni $L__BB78_36;
$L__BB78_33:
setp.lt.s32 %p40, %r37, %r61;
mov.u32 %r152, %r145;
@%p40 bra $L__BB78_36;
setp.lt.s32 %p41, %r37, %r7;
mov.u32 %r152, %r32;
@%p41 bra $L__BB78_36;
setp.lt.s32 %p42, %r37, %r8;
selp.b32 %r141, %r12, %r11, %p42;
add.s32 %r152, %r145, %r141;
$L__BB78_36:
setp.eq.ftz.f32 %p43, %f36, 0f00000000;
mul.wide.s32 %rd70, %r152, 4;
add.s64 %rd71, %rd7, %rd70;
ld.global.u32 %r142, [%rd71];
cvt.rn.f32.s32 %f131, %r142;
cvt.rn.f32.u32 %f132, %r151;
mov.f32 %f133, 0f40000000;
div.approx.ftz.f32 %f134, %f132, %f133;
mul.ftz.f32 %f136, %f134, %f135;
ex2.approx.ftz.f32 %f137, %f136;
mul.ftz.f32 %f138, %f137, %f131;
mov.f32 %f139, 0f3F800000;
div.approx.ftz.f32 %f26, %f138, %f139;
mul.ftz.f32 %f171, %f35, %f26;
mov.f32 %f170, %f37;
@%p43 bra $L__BB78_38;
cvt.rn.f32.u32 %f140, %r34;
sub.ftz.f32 %f141, %f140, %f38;
div.approx.ftz.f32 %f142, %f141, %f3;
max.ftz.f32 %f143, %f142, 0f00000000;
min.ftz.f32 %f144, %f143, 0f3F800000;
mov.f32 %f145, 0f3F800000;
sub.ftz.f32 %f146, %f145, %f144;
mul.ftz.f32 %f147, %f36, %f146;
sub.ftz.f32 %f148, %f145, %f147;
mul.ftz.f32 %f149, %f171, %f148;
fma.rn.ftz.f32 %f171, %f26, %f147, %f149;
mov.f32 %f170, %f29;
$L__BB78_38:
cos.approx.ftz.f32 %f153, %f171;
mul.ftz.f32 %f154, %f170, %f153;
sin.approx.ftz.f32 %f155, %f171;
mul.ftz.f32 %f156, %f170, %f155;
mul.ftz.f32 %f157, %f24, %f154;
mul.ftz.f32 %f158, %f172, %f156;
sub.ftz.f32 %f159, %f157, %f158;
mul.wide.u32 %rd72, %r35, 4;
add.s64 %rd73, %rd21, %rd72;
st.global.f32 [%rd73], %f159;
mul.ftz.f32 %f160, %f24, %f156;
fma.rn.ftz.f32 %f172, %f172, %f154, %f160;
)PTX"
R"PTX($L__BB78_39:
mul.wide.s32 %rd74, %r36, 4;
add.s64 %rd75, %rd21, %rd74;
st.global.f32 [%rd75], %f172;
add.s32 %r151, %r151, 512;
setp.lt.s32 %p44, %r151, %r45;
@%p44 bra $L__BB78_26;
$L__BB78_40:
bar.sync 0;
add.s32 %r145, %r145, %r13;
setp.lt.s32 %p45, %r145, %r46;
@%p45 bra $L__BB78_4;
$L__BB78_41:
mov.u32 %r143, %nctaid.z;
add.s32 %r144, %r144, %r143;
setp.lt.s32 %p46, %r144, %r47;
@%p46 bra $L__BB78_2;
$L__BB78_42:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb(
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1,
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
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<47>;
.reg .b16 %rs<14>;
.reg .b32 %r<153>;
.reg .b32 %f<173>;
.reg .b64 %rd<89>;
ld.param.u32 %r64, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r63, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r62, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r61, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r59, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r58, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r57, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19];
ld.param.u32 %r56, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r55, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r54, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18];
ld.param.u32 %r53, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+8];
ld.param.u32 %r52, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+4];
ld.param.u32 %r51, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17];
ld.param.u32 %r50, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r49, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r48, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16];
ld.param.u64 %rd36, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0];
ld.param.u32 %r45, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r46, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r47, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd25, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
ld.param.u64 %rd28, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f32, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11];
ld.param.u32 %r60, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20];
ld.param.f32 %f33, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
ld.param.s8 %rs5, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31];
ld.param.s8 %rs6, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32];
cvta.to.global.u64 %rd1, %rd36;
griddepcontrol.launch_dependents;
mov.u32 %r1, %tid.x;
griddepcontrol.wait;
mov.u32 %r144, %ctaid.z;
setp.ge.s32 %p1, %r144, %r47;
@%p1 bra $L__BB86_42;
ld.param.u64 %rd86, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29];
ld.param.u64 %rd85, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21];
ld.param.u64 %rd82, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd79, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd77, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
mov.u32 %r66, %ctaid.x;
mov.u32 %r3, %ctaid.y;
cvt.u64.u32 %rd37, %r66;
mul.lo.s64 %rd2, %rd77, %rd37;
mul.hi.u32 %r67, %r66, %r51;
add.s32 %r68, %r67, %r66;
shr.u32 %r69, %r68, %r52;
mul.lo.s32 %r70, %r69, %r53;
sub.s32 %r71, %r66, %r70;
cvt.u64.u32 %rd38, %r71;
mul.lo.s64 %rd3, %rd82, %rd38;
and.b32 %r4, %r1, 31;
cvt.rn.f32.s32 %f1, %r45;
mul.lo.s64 %rd4, %rd79, %rd37;
cvt.s64.s32 %rd5, %r65;
or.b16 %rs1, %rs6, %rs5;
shr.u32 %r72, %r60, 31;
add.s32 %r73, %r60, %r72;
shr.s32 %r5, %r73, 1;
add.s32 %r7, %r61, %r62;
add.s32 %r8, %r7, %r63;
add.s32 %r9, %r8, %r64;
mul.lo.s32 %r10, %r62, 3;
mul.lo.s32 %r11, %r46, 3;
shl.b32 %r12, %r46, 1;
sub.ftz.f32 %f39, %f37, %f36;
max.ftz.f32 %f3, %f39, 0f3A83126F;
rcp.approx.ftz.f32 %f4, %f33;
mov.u32 %r13, %nctaid.y;
not.b32 %r74, %r1;
add.s32 %r14, %r45, %r74;
shr.u32 %r75, %r14, 6;
add.s32 %r76, %r75, 1;
and.b32 %r15, %r76, 15;
and.b32 %r16, %r76, 7;
and.b32 %r17, %r76, 3;
cvta.to.global.u64 %rd6, %rd86;
cvta.to.global.u64 %rd7, %rd85;
lg2.approx.ftz.f32 %f135, %f38;
lg2.approx.ftz.f32 %f150, %f4;
mul.ftz.f32 %f151, %f150, 0f3F317218;
fma.rn.ftz.f32 %f152, %f151, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f29, %f35, %f152;
$L__BB86_2:
setp.ge.s32 %p2, %r3, %r46;
@%p2 bra $L__BB86_41;
ld.param.u64 %rd84, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15];
ld.param.u64 %rd80, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd78, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7];
cvt.s64.s32 %rd39, %r144;
mad.lo.s64 %rd8, %rd78, %rd39, %rd2;
mul.hi.u32 %r77, %r144, %r57;
add.s32 %r78, %r77, %r144;
shr.u32 %r79, %r78, %r58;
mul.lo.s32 %r80, %r79, %r59;
sub.s32 %r81, %r144, %r80;
cvt.u64.u32 %rd40, %r81;
mad.lo.s64 %rd9, %rd84, %rd40, %rd3;
mad.lo.s64 %rd10, %rd80, %rd39, %rd4;
mov.u32 %r145, %r3;
$L__BB86_4:
setp.ge.s32 %p3, %r1, %r45;
cvt.s64.s32 %rd11, %r145;
mad.lo.s64 %rd12, %rd25, %rd11, %rd8;
shl.b64 %rd41, %rd12, 2;
add.s64 %rd13, %rd1, %rd41;
mov.f32 %f169, 0f00000000;
@%p3 bra $L__BB86_18;
setp.lt.u32 %p4, %r14, 960;
mov.f32 %f169, 0f00000000;
mov.u32 %r150, %r1;
@%p4 bra $L__BB86_8;
shr.u32 %r82, %r14, 6;
add.s32 %r83, %r82, 1;
and.b32 %r84, %r83, 134217712;
neg.s32 %r149, %r84;
mul.wide.u32 %rd43, %r1, 4;
add.s64 %rd44, %rd43, %rd1;
add.s64 %rd45, %rd44, %rd41;
add.s64 %rd87, %rd45, 2048;
mov.f32 %f169, 0f00000000;
mov.u32 %r150, %r1;
$L__BB86_7:
.pragma "nounroll";
ld.global.f32 %f44, [%rd87+-2048];
fma.rn.ftz.f32 %f45, %f44, %f44, %f169;
ld.global.f32 %f46, [%rd87+-1792];
fma.rn.ftz.f32 %f47, %f46, %f46, %f45;
ld.global.f32 %f48, [%rd87+-1536];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd87+-1280];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd87+-1024];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd87+-768];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd87+-512];
fma.rn.ftz.f32 %f57, %f56, %f56, %f55;
ld.global.f32 %f58, [%rd87+-256];
fma.rn.ftz.f32 %f59, %f58, %f58, %f57;
ld.global.f32 %f60, [%rd87];
fma.rn.ftz.f32 %f61, %f60, %f60, %f59;
ld.global.f32 %f62, [%rd87+256];
fma.rn.ftz.f32 %f63, %f62, %f62, %f61;
ld.global.f32 %f64, [%rd87+512];
fma.rn.ftz.f32 %f65, %f64, %f64, %f63;
ld.global.f32 %f66, [%rd87+768];
fma.rn.ftz.f32 %f67, %f66, %f66, %f65;
ld.global.f32 %f68, [%rd87+1024];
fma.rn.ftz.f32 %f69, %f68, %f68, %f67;
ld.global.f32 %f70, [%rd87+1280];
fma.rn.ftz.f32 %f71, %f70, %f70, %f69;
ld.global.f32 %f72, [%rd87+1536];
fma.rn.ftz.f32 %f73, %f72, %f72, %f71;
ld.global.f32 %f74, [%rd87+1792];
fma.rn.ftz.f32 %f169, %f74, %f74, %f73;
add.s32 %r150, %r150, 1024;
add.s32 %r149, %r149, 16;
add.s64 %rd87, %rd87, 4096;
setp.eq.s32 %p5, %r149, 0;
@%p5 bra $L__BB86_8;
bra.uni $L__BB86_7;
$L__BB86_8:
setp.eq.s32 %p6, %r15, 0;
@%p6 bra $L__BB86_18;
add.s32 %r85, %r15, -1;
setp.lt.u32 %p7, %r85, 7;
@%p7 bra $L__BB86_11;
mul.wide.u32 %rd46, %r150, 4;
add.s64 %rd47, %rd13, %rd46;
ld.global.f32 %f76, [%rd47];
fma.rn.ftz.f32 %f77, %f76, %f76, %f169;
ld.global.f32 %f78, [%rd47+256];
fma.rn.ftz.f32 %f79, %f78, %f78, %f77;
ld.global.f32 %f80, [%rd47+512];
fma.rn.ftz.f32 %f81, %f80, %f80, %f79;
ld.global.f32 %f82, [%rd47+768];
fma.rn.ftz.f32 %f83, %f82, %f82, %f81;
ld.global.f32 %f84, [%rd47+1024];
fma.rn.ftz.f32 %f85, %f84, %f84, %f83;
ld.global.f32 %f86, [%rd47+1280];
fma.rn.ftz.f32 %f87, %f86, %f86, %f85;
ld.global.f32 %f88, [%rd47+1536];
fma.rn.ftz.f32 %f89, %f88, %f88, %f87;
ld.global.f32 %f90, [%rd47+1792];
fma.rn.ftz.f32 %f169, %f90, %f90, %f89;
add.s32 %r150, %r150, 512;
$L__BB86_11:
setp.eq.s32 %p8, %r16, 0;
@%p8 bra $L__BB86_18;
add.s32 %r86, %r16, -1;
setp.lt.u32 %p9, %r86, 3;
@%p9 bra $L__BB86_14;
mul.wide.u32 %rd48, %r150, 4;
add.s64 %rd49, %rd13, %rd48;
ld.global.f32 %f92, [%rd49];
fma.rn.ftz.f32 %f93, %f92, %f92, %f169;
ld.global.f32 %f94, [%rd49+256];
fma.rn.ftz.f32 %f95, %f94, %f94, %f93;
ld.global.f32 %f96, [%rd49+512];
fma.rn.ftz.f32 %f97, %f96, %f96, %f95;
ld.global.f32 %f98, [%rd49+768];
fma.rn.ftz.f32 %f169, %f98, %f98, %f97;
add.s32 %r150, %r150, 256;
$L__BB86_14:
setp.eq.s32 %p10, %r17, 0;
@%p10 bra $L__BB86_18;
setp.eq.s32 %p11, %r17, 1;
mul.wide.u32 %rd50, %r150, 4;
add.s64 %rd15, %rd13, %rd50;
ld.global.f32 %f99, [%rd15];
fma.rn.ftz.f32 %f169, %f99, %f99, %f169;
@%p11 bra $L__BB86_18;
setp.eq.s32 %p12, %r17, 2;
ld.global.f32 %f100, [%rd15+256];
fma.rn.ftz.f32 %f169, %f100, %f100, %f169;
@%p12 bra $L__BB86_18;
ld.global.f32 %f101, [%rd15+512];
fma.rn.ftz.f32 %f169, %f101, %f101, %f169;
$L__BB86_18:
setp.ne.s32 %p13, %r4, 0;
mov.b32 %r87, %f169;
shfl.sync.bfly.b32	%r88|%p14, %r87, 16, 31, -1;
mov.b32 %f102, %r88;
add.ftz.f32 %f103, %f169, %f102;
mov.b32 %r89, %f103;
shfl.sync.bfly.b32	%r90|%p15, %r89, 8, 31, -1;
mov.b32 %f104, %r90;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r91, %f105;
shfl.sync.bfly.b32	%r92|%p16, %r91, 4, 31, -1;
mov.b32 %f106, %r92;
add.ftz.f32 %f107, %f105, %f106;
mov.b32 %r93, %f107;
shfl.sync.bfly.b32	%r94|%p17, %r93, 2, 31, -1;
mov.b32 %f108, %r94;
add.ftz.f32 %f109, %f107, %f108;
mov.b32 %r95, %f109;
shfl.sync.bfly.b32	%r96|%p18, %r95, 1, 31, -1;
mov.b32 %f110, %r96;
add.ftz.f32 %f19, %f109, %f110;
@%p13 bra $L__BB86_20;
shr.u32 %r97, %r1, 3;
mov.u32 %r98, s_sum;
add.s32 %r99, %r98, %r97;
st.shared.f32 [%r99], %f19;
$L__BB86_20:
setp.gt.u32 %p19, %r4, 1;
bar.sync 0;
mov.f32 %f170, 0f00000000;
@%p19 bra $L__BB86_22;
shl.b32 %r100, %r4, 2;
mov.u32 %r101, s_sum;
add.s32 %r102, %r101, %r100;
ld.shared.f32 %f170, [%r102];
$L__BB86_22:
setp.eq.s32 %p20, %r65, 0;
mov.b32 %r103, %f170;
shfl.sync.bfly.b32	%r104|%p21, %r103, 16, 31, -1;
mov.b32 %f112, %r104;
add.ftz.f32 %f113, %f170, %f112;
mov.b32 %r105, %f113;
shfl.sync.bfly.b32	%r106|%p22, %r105, 8, 31, -1;
mov.b32 %f114, %r106;
add.ftz.f32 %f115, %f113, %f114;
mov.b32 %r107, %f115;
shfl.sync.bfly.b32	%r108|%p23, %r107, 4, 31, -1;
mov.b32 %f116, %r108;
add.ftz.f32 %f117, %f115, %f116;
mov.b32 %r109, %f117;
shfl.sync.bfly.b32	%r110|%p24, %r109, 2, 31, -1;
mov.b32 %f118, %r110;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r111, %f119;
shfl.sync.bfly.b32	%r112|%p25, %r111, 1, 31, -1;
mov.b32 %f120, %r112;
add.ftz.f32 %f121, %f119, %f120;
div.approx.ftz.f32 %f122, %f121, %f1;
add.ftz.f32 %f22, %f32, %f122;
mad.lo.s64 %rd88, %rd28, %rd11, %rd10;
@%p20 bra $L__BB86_24;
shl.b64 %rd51, %rd11, 3;
add.s64 %rd52, %rd6, %rd51;
ld.global.u64 %rd53, [%rd52];
mad.lo.s64 %rd88, %rd53, %rd5, %rd4;
$L__BB86_24:
shl.b32 %r113, %r1, 1;
setp.ge.s32 %p26, %r113, %r45;
@%p26 bra $L__BB86_40;
ld.param.u64 %rd83, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14];
ld.param.u64 %rd81, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12];
ld.param.u64 %rd76, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1];
shl.b32 %r151, %r1, 1;
cvta.to.global.u64 %rd54, %rd76;
shl.b64 %rd55, %rd88, 1;
add.s64 %rd21, %rd54, %rd55;
rsqrt.approx.ftz.f32 %f23, %f22;
mul.hi.u32 %r114, %r145, %r54;
add.s32 %r115, %r114, %r145;
shr.u32 %r116, %r115, %r55;
mul.lo.s32 %r117, %r116, %r56;
sub.s32 %r118, %r145, %r117;
cvt.u64.u32 %rd56, %r118;
mad.lo.s64 %rd57, %rd83, %rd56, %rd9;
cvta.to.global.u64 %rd58, %rd81;
shl.b64 %rd59, %rd57, 2;
add.s64 %rd22, %rd58, %rd59;
add.s32 %r31, %r145, %r12;
sub.s32 %r32, %r31, %r46;
$L__BB86_26:
setp.ne.s16 %p27, %rs1, 0;
setp.lt.s32 %p28, %r151, %r60;
and.pred %p29, %p27, %p28;
shr.u32 %r34, %r151, 1;
add.s32 %r119, %r34, %r5;
add.s32 %r120, %r151, 1;
selp.b32 %r35, %r34, %r151, %p29;
selp.b32 %r36, %r119, %r120, %p29;
mul.wide.u32 %rd60, %r35, 4;
add.s64 %rd61, %rd13, %rd60;
ld.global.f32 %f123, [%rd61];
mul.ftz.f32 %f124, %f23, %f123;
mul.hi.u32 %r121, %r35, %r48;
add.s32 %r122, %r121, %r35;
shr.u32 %r123, %r122, %r49;
mul.lo.s32 %r124, %r123, %r50;
sub.s32 %r125, %r35, %r124;
mul.wide.u32 %rd62, %r125, 4;
add.s64 %rd63, %rd22, %rd62;
ld.global.f32 %f125, [%rd63];
mul.ftz.f32 %f24, %f124, %f125;
mul.wide.s32 %rd64, %r36, 4;
add.s64 %rd65, %rd13, %rd64;
ld.global.f32 %f126, [%rd65];
mul.ftz.f32 %f127, %f23, %f126;
mul.hi.u32 %r126, %r36, %r48;
add.s32 %r127, %r126, %r36;
shr.u32 %r128, %r127, %r49;
mul.lo.s32 %r129, %r128, %r50;
sub.s32 %r130, %r36, %r129;
mul.wide.u32 %rd66, %r130, 4;
add.s64 %rd67, %rd22, %rd66;
ld.global.f32 %f128, [%rd67];
mul.ftz.f32 %f25, %f127, %f128;
@%p28 bra $L__BB86_28;
{ cvt.rn.f16.f32 %rs8, %f24;}
mul.wide.u32 %rd68, %r35, 2;
add.s64 %rd69, %rd21, %rd68;
st.global.u16 [%rd69], %rs8;
{ cvt.rn.f16.f32 %rs13, %f25;}
bra.uni $L__BB86_39;
$L__BB86_28:
setp.eq.s16 %p30, %rs6, 0;
mov.u32 %r152, %r145;
@%p30 bra $L__BB86_36;
ld.param.s8 %rs12, [_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33];
setp.eq.s16 %p31, %rs12, 0;
rem.s32 %r37, %r34, %r9;
@%p31 bra $L__BB86_33;
mul.hi.u32 %r132, %r37, -1431655765;
shr.u32 %r133, %r132, 1;
mul.lo.s32 %r134, %r133, 3;
sub.s32 %r38, %r37, %r134;
setp.eq.s32 %p32, %r38, 1;
setp.lt.s32 %p33, %r37, %r10;
and.pred %p34, %p32, %p33;
mov.u32 %r152, %r32;
@%p34 bra $L__BB86_36;
setp.eq.s32 %p35, %r38, 2;
mul.lo.s32 %r135, %r63, 3;
setp.lt.s32 %p36, %r37, %r135;
and.pred %p37, %p35, %p36;
mov.u32 %r152, %r31;
@%p37 bra $L__BB86_36;
setp.eq.s32 %p38, %r38, 0;
mul.lo.s32 %r137, %r61, 3;
setp.lt.s32 %p39, %r37, %r137;
selp.b32 %r139, 0, %r11, %p39;
selp.b32 %r140, %r139, %r11, %p38;
add.s32 %r152, %r145, %r140;
bra.uni $L__BB86_36;
$L__BB86_33:
setp.lt.s32 %p40, %r37, %r61;
mov.u32 %r152, %r145;
@%p40 bra $L__BB86_36;
setp.lt.s32 %p41, %r37, %r7;
mov.u32 %r152, %r32;
@%p41 bra $L__BB86_36;
setp.lt.s32 %p42, %r37, %r8;
selp.b32 %r141, %r12, %r11, %p42;
add.s32 %r152, %r145, %r141;
$L__BB86_36:
setp.eq.ftz.f32 %p43, %f34, 0f00000000;
mul.wide.s32 %rd70, %r152, 4;
add.s64 %rd71, %rd7, %rd70;
ld.global.u32 %r142, [%rd71];
cvt.rn.f32.s32 %f131, %r142;
cvt.rn.f32.u32 %f132, %r151;
mov.f32 %f133, 0f40000000;
div.approx.ftz.f32 %f134, %f132, %f133;
mul.ftz.f32 %f136, %f134, %f135;
ex2.approx.ftz.f32 %f137, %f136;
mul.ftz.f32 %f138, %f137, %f131;
mov.f32 %f139, 0f3F800000;
div.approx.ftz.f32 %f26, %f138, %f139;
mul.ftz.f32 %f172, %f33, %f26;
mov.f32 %f171, %f35;
@%p43 bra $L__BB86_38;
cvt.rn.f32.u32 %f140, %r34;
sub.ftz.f32 %f141, %f140, %f36;
div.approx.ftz.f32 %f142, %f141, %f3;
max.ftz.f32 %f143, %f142, 0f00000000;
min.ftz.f32 %f144, %f143, 0f3F800000;
mov.f32 %f145, 0f3F800000;
sub.ftz.f32 %f146, %f145, %f144;
mul.ftz.f32 %f147, %f34, %f146;
sub.ftz.f32 %f148, %f145, %f147;
mul.ftz.f32 %f149, %f172, %f148;
fma.rn.ftz.f32 %f172, %f26, %f147, %f149;
mov.f32 %f171, %f29;
$L__BB86_38:
cos.approx.ftz.f32 %f155, %f172;
mul.ftz.f32 %f156, %f171, %f155;
sin.approx.ftz.f32 %f157, %f172;
mul.ftz.f32 %f158, %f171, %f157;
mul.ftz.f32 %f159, %f24, %f156;
mul.ftz.f32 %f160, %f25, %f158;
sub.ftz.f32 %f153, %f159, %f160;
{ cvt.rn.f16.f32 %rs10, %f153;}
mul.wide.u32 %rd72, %r35, 2;
add.s64 %rd73, %rd21, %rd72;
st.global.u16 [%rd73], %rs10;
mul.ftz.f32 %f161, %f24, %f158;
fma.rn.ftz.f32 %f154, %f25, %f156, %f161;
{ cvt.rn.f16.f32 %rs13, %f154;}
$L__BB86_39:
mul.wide.s32 %rd74, %r36, 2;
add.s64 %rd75, %rd21, %rd74;
st.global.u16 [%rd75], %rs13;
add.s32 %r151, %r151, 128;
setp.lt.s32 %p44, %r151, %r45;
@%p44 bra $L__BB86_26;
$L__BB86_40:
bar.sync 0;
add.s32 %r145, %r145, %r13;
setp.lt.s32 %p45, %r145, %r46;
@%p45 bra $L__BB86_4;
$L__BB86_41:
mov.u32 %r143, %nctaid.z;
add.s32 %r144, %r144, %r143;
setp.lt.s32 %p46, %r144, %r47;
@%p46 bra $L__BB86_2;
$L__BB86_42:
ret;
}

.entry _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb(
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1,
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
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14,
.param .u64 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18[12],
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19[12],
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23,
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25[8],
.param .f32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26,
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_27,
.param .align 4 .b8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28[16],
.param .u64 .ptr .align 1 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29,
.param .u32 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32,
.param .u8 _Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33
)
{
.reg .pred %p<47>;
.reg .b16 %rs<14>;
.reg .b32 %r<153>;
.reg .b32 %f<173>;
.reg .b64 %rd<89>;
ld.param.u32 %r64, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+12];
ld.param.u32 %r63, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+8];
ld.param.u32 %r62, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28+4];
ld.param.u32 %r61, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_28];
ld.param.f32 %f37, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25+4];
ld.param.f32 %f36, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_25];
ld.param.u32 %r59, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+8];
ld.param.u32 %r58, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19+4];
ld.param.u32 %r57, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_19];
ld.param.u32 %r56, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+8];
ld.param.u32 %r55, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18+4];
ld.param.u32 %r54, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_18];
ld.param.u32 %r53, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+8];
ld.param.u32 %r52, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17+4];
ld.param.u32 %r51, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_17];
ld.param.u32 %r50, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+8];
ld.param.u32 %r49, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16+4];
ld.param.u32 %r48, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_16];
ld.param.u64 %rd36, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_0];
ld.param.u32 %r45, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_2];
ld.param.u32 %r46, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_3];
ld.param.u32 %r47, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_4];
ld.param.u64 %rd25, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_6];
ld.param.u64 %rd28, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_9];
ld.param.f32 %f32, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_11];
ld.param.u32 %r60, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_20];
ld.param.f32 %f33, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_22];
ld.param.f32 %f34, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_23];
ld.param.f32 %f35, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_24];
ld.param.f32 %f38, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_26];
ld.param.u32 %r65, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_30];
ld.param.s8 %rs5, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_31];
ld.param.s8 %rs6, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_32];
cvta.to.global.u64 %rd1, %rd36;
griddepcontrol.launch_dependents;
mov.u32 %r1, %tid.x;
griddepcontrol.wait;
mov.u32 %r144, %ctaid.z;
setp.ge.s32 %p1, %r144, %r47;
@%p1 bra $L__BB88_42;
ld.param.u64 %rd86, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_29];
ld.param.u64 %rd85, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_21];
ld.param.u64 %rd82, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_13];
ld.param.u64 %rd79, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_8];
ld.param.u64 %rd77, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_5];
mov.u32 %r66, %ctaid.x;
mov.u32 %r3, %ctaid.y;
cvt.u64.u32 %rd37, %r66;
mul.lo.s64 %rd2, %rd77, %rd37;
mul.hi.u32 %r67, %r66, %r51;
add.s32 %r68, %r67, %r66;
shr.u32 %r69, %r68, %r52;
mul.lo.s32 %r70, %r69, %r53;
sub.s32 %r71, %r66, %r70;
cvt.u64.u32 %rd38, %r71;
mul.lo.s64 %rd3, %rd82, %rd38;
and.b32 %r4, %r1, 31;
cvt.rn.f32.s32 %f1, %r45;
mul.lo.s64 %rd4, %rd79, %rd37;
cvt.s64.s32 %rd5, %r65;
or.b16 %rs1, %rs6, %rs5;
shr.u32 %r72, %r60, 31;
add.s32 %r73, %r60, %r72;
shr.s32 %r5, %r73, 1;
add.s32 %r7, %r61, %r62;
add.s32 %r8, %r7, %r63;
add.s32 %r9, %r8, %r64;
mul.lo.s32 %r10, %r62, 3;
mul.lo.s32 %r11, %r46, 3;
shl.b32 %r12, %r46, 1;
sub.ftz.f32 %f39, %f37, %f36;
max.ftz.f32 %f3, %f39, 0f3A83126F;
rcp.approx.ftz.f32 %f4, %f33;
mov.u32 %r13, %nctaid.y;
not.b32 %r74, %r1;
add.s32 %r14, %r45, %r74;
shr.u32 %r75, %r14, 8;
add.s32 %r76, %r75, 1;
and.b32 %r15, %r76, 15;
and.b32 %r16, %r76, 7;
and.b32 %r17, %r76, 3;
cvta.to.global.u64 %rd6, %rd86;
cvta.to.global.u64 %rd7, %rd85;
lg2.approx.ftz.f32 %f135, %f38;
lg2.approx.ftz.f32 %f150, %f4;
mul.ftz.f32 %f151, %f150, 0f3F317218;
fma.rn.ftz.f32 %f152, %f151, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f29, %f35, %f152;
$L__BB88_2:
setp.ge.s32 %p2, %r3, %r46;
@%p2 bra $L__BB88_41;
ld.param.u64 %rd84, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_15];
ld.param.u64 %rd80, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_10];
ld.param.u64 %rd78, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_7];
cvt.s64.s32 %rd39, %r144;
mad.lo.s64 %rd8, %rd78, %rd39, %rd2;
mul.hi.u32 %r77, %r144, %r57;
add.s32 %r78, %r77, %r144;
shr.u32 %r79, %r78, %r58;
mul.lo.s32 %r80, %r79, %r59;
sub.s32 %r81, %r144, %r80;
cvt.u64.u32 %rd40, %r81;
mad.lo.s64 %rd9, %rd84, %rd40, %rd3;
mad.lo.s64 %rd10, %rd80, %rd39, %rd4;
mov.u32 %r145, %r3;
$L__BB88_4:
setp.ge.s32 %p3, %r1, %r45;
cvt.s64.s32 %rd11, %r145;
mad.lo.s64 %rd12, %rd25, %rd11, %rd8;
shl.b64 %rd41, %rd12, 2;
add.s64 %rd13, %rd1, %rd41;
mov.f32 %f169, 0f00000000;
@%p3 bra $L__BB88_18;
setp.lt.u32 %p4, %r14, 3840;
mov.f32 %f169, 0f00000000;
mov.u32 %r150, %r1;
@%p4 bra $L__BB88_8;
shr.u32 %r82, %r14, 8;
add.s32 %r83, %r82, 1;
and.b32 %r84, %r83, 33554416;
neg.s32 %r149, %r84;
mul.wide.u32 %rd43, %r1, 4;
add.s64 %rd44, %rd43, %rd1;
add.s64 %rd45, %rd44, %rd41;
add.s64 %rd87, %rd45, 8192;
mov.f32 %f169, 0f00000000;
mov.u32 %r150, %r1;
$L__BB88_7:
.pragma "nounroll";
ld.global.f32 %f44, [%rd87+-8192];
fma.rn.ftz.f32 %f45, %f44, %f44, %f169;
ld.global.f32 %f46, [%rd87+-7168];
fma.rn.ftz.f32 %f47, %f46, %f46, %f45;
ld.global.f32 %f48, [%rd87+-6144];
fma.rn.ftz.f32 %f49, %f48, %f48, %f47;
ld.global.f32 %f50, [%rd87+-5120];
fma.rn.ftz.f32 %f51, %f50, %f50, %f49;
ld.global.f32 %f52, [%rd87+-4096];
fma.rn.ftz.f32 %f53, %f52, %f52, %f51;
ld.global.f32 %f54, [%rd87+-3072];
fma.rn.ftz.f32 %f55, %f54, %f54, %f53;
ld.global.f32 %f56, [%rd87+-2048];
fma.rn.ftz.f32 %f57, %f56, %f56, %f55;
ld.global.f32 %f58, [%rd87+-1024];
fma.rn.ftz.f32 %f59, %f58, %f58, %f57;
ld.global.f32 %f60, [%rd87];
fma.rn.ftz.f32 %f61, %f60, %f60, %f59;
ld.global.f32 %f62, [%rd87+1024];
fma.rn.ftz.f32 %f63, %f62, %f62, %f61;
ld.global.f32 %f64, [%rd87+2048];
fma.rn.ftz.f32 %f65, %f64, %f64, %f63;
ld.global.f32 %f66, [%rd87+3072];
fma.rn.ftz.f32 %f67, %f66, %f66, %f65;
ld.global.f32 %f68, [%rd87+4096];
fma.rn.ftz.f32 %f69, %f68, %f68, %f67;
ld.global.f32 %f70, [%rd87+5120];
fma.rn.ftz.f32 %f71, %f70, %f70, %f69;
ld.global.f32 %f72, [%rd87+6144];
fma.rn.ftz.f32 %f73, %f72, %f72, %f71;
ld.global.f32 %f74, [%rd87+7168];
fma.rn.ftz.f32 %f169, %f74, %f74, %f73;
add.s32 %r150, %r150, 4096;
add.s32 %r149, %r149, 16;
add.s64 %rd87, %rd87, 16384;
setp.eq.s32 %p5, %r149, 0;
@%p5 bra $L__BB88_8;
bra.uni $L__BB88_7;
$L__BB88_8:
setp.eq.s32 %p6, %r15, 0;
@%p6 bra $L__BB88_18;
add.s32 %r85, %r15, -1;
setp.lt.u32 %p7, %r85, 7;
@%p7 bra $L__BB88_11;
mul.wide.u32 %rd46, %r150, 4;
add.s64 %rd47, %rd13, %rd46;
ld.global.f32 %f76, [%rd47];
fma.rn.ftz.f32 %f77, %f76, %f76, %f169;
ld.global.f32 %f78, [%rd47+1024];
fma.rn.ftz.f32 %f79, %f78, %f78, %f77;
ld.global.f32 %f80, [%rd47+2048];
fma.rn.ftz.f32 %f81, %f80, %f80, %f79;
ld.global.f32 %f82, [%rd47+3072];
fma.rn.ftz.f32 %f83, %f82, %f82, %f81;
ld.global.f32 %f84, [%rd47+4096];
fma.rn.ftz.f32 %f85, %f84, %f84, %f83;
ld.global.f32 %f86, [%rd47+5120];
fma.rn.ftz.f32 %f87, %f86, %f86, %f85;
ld.global.f32 %f88, [%rd47+6144];
fma.rn.ftz.f32 %f89, %f88, %f88, %f87;
ld.global.f32 %f90, [%rd47+7168];
fma.rn.ftz.f32 %f169, %f90, %f90, %f89;
add.s32 %r150, %r150, 2048;
$L__BB88_11:
setp.eq.s32 %p8, %r16, 0;
@%p8 bra $L__BB88_18;
add.s32 %r86, %r16, -1;
setp.lt.u32 %p9, %r86, 3;
@%p9 bra $L__BB88_14;
mul.wide.u32 %rd48, %r150, 4;
add.s64 %rd49, %rd13, %rd48;
ld.global.f32 %f92, [%rd49];
fma.rn.ftz.f32 %f93, %f92, %f92, %f169;
ld.global.f32 %f94, [%rd49+1024];
fma.rn.ftz.f32 %f95, %f94, %f94, %f93;
ld.global.f32 %f96, [%rd49+2048];
fma.rn.ftz.f32 %f97, %f96, %f96, %f95;
ld.global.f32 %f98, [%rd49+3072];
fma.rn.ftz.f32 %f169, %f98, %f98, %f97;
add.s32 %r150, %r150, 1024;
$L__BB88_14:
setp.eq.s32 %p10, %r17, 0;
@%p10 bra $L__BB88_18;
setp.eq.s32 %p11, %r17, 1;
mul.wide.u32 %rd50, %r150, 4;
add.s64 %rd15, %rd13, %rd50;
ld.global.f32 %f99, [%rd15];
fma.rn.ftz.f32 %f169, %f99, %f99, %f169;
@%p11 bra $L__BB88_18;
setp.eq.s32 %p12, %r17, 2;
ld.global.f32 %f100, [%rd15+1024];
fma.rn.ftz.f32 %f169, %f100, %f100, %f169;
@%p12 bra $L__BB88_18;
ld.global.f32 %f101, [%rd15+2048];
fma.rn.ftz.f32 %f169, %f101, %f101, %f169;
$L__BB88_18:
setp.ne.s32 %p13, %r4, 0;
mov.b32 %r87, %f169;
shfl.sync.bfly.b32	%r88|%p14, %r87, 16, 31, -1;
mov.b32 %f102, %r88;
add.ftz.f32 %f103, %f169, %f102;
mov.b32 %r89, %f103;
shfl.sync.bfly.b32	%r90|%p15, %r89, 8, 31, -1;
mov.b32 %f104, %r90;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r91, %f105;
shfl.sync.bfly.b32	%r92|%p16, %r91, 4, 31, -1;
mov.b32 %f106, %r92;
add.ftz.f32 %f107, %f105, %f106;
mov.b32 %r93, %f107;
shfl.sync.bfly.b32	%r94|%p17, %r93, 2, 31, -1;
mov.b32 %f108, %r94;
add.ftz.f32 %f109, %f107, %f108;
mov.b32 %r95, %f109;
shfl.sync.bfly.b32	%r96|%p18, %r95, 1, 31, -1;
mov.b32 %f110, %r96;
add.ftz.f32 %f19, %f109, %f110;
@%p13 bra $L__BB88_20;
shr.u32 %r97, %r1, 3;
mov.u32 %r98, s_sum;
add.s32 %r99, %r98, %r97;
st.shared.f32 [%r99], %f19;
$L__BB88_20:
setp.gt.u32 %p19, %r4, 7;
bar.sync 0;
mov.f32 %f170, 0f00000000;
@%p19 bra $L__BB88_22;
shl.b32 %r100, %r4, 2;
mov.u32 %r101, s_sum;
add.s32 %r102, %r101, %r100;
ld.shared.f32 %f170, [%r102];
$L__BB88_22:
setp.eq.s32 %p20, %r65, 0;
mov.b32 %r103, %f170;
shfl.sync.bfly.b32	%r104|%p21, %r103, 16, 31, -1;
mov.b32 %f112, %r104;
add.ftz.f32 %f113, %f170, %f112;
mov.b32 %r105, %f113;
shfl.sync.bfly.b32	%r106|%p22, %r105, 8, 31, -1;
mov.b32 %f114, %r106;
add.ftz.f32 %f115, %f113, %f114;
mov.b32 %r107, %f115;
shfl.sync.bfly.b32	%r108|%p23, %r107, 4, 31, -1;
mov.b32 %f116, %r108;
add.ftz.f32 %f117, %f115, %f116;
mov.b32 %r109, %f117;
shfl.sync.bfly.b32	%r110|%p24, %r109, 2, 31, -1;
mov.b32 %f118, %r110;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r111, %f119;
shfl.sync.bfly.b32	%r112|%p25, %r111, 1, 31, -1;
mov.b32 %f120, %r112;
add.ftz.f32 %f121, %f119, %f120;
div.approx.ftz.f32 %f122, %f121, %f1;
add.ftz.f32 %f22, %f32, %f122;
mad.lo.s64 %rd88, %rd28, %rd11, %rd10;
@%p20 bra $L__BB88_24;
shl.b64 %rd51, %rd11, 3;
add.s64 %rd52, %rd6, %rd51;
ld.global.u64 %rd53, [%rd52];
mad.lo.s64 %rd88, %rd53, %rd5, %rd4;
$L__BB88_24:
shl.b32 %r113, %r1, 1;
setp.ge.s32 %p26, %r113, %r45;
@%p26 bra $L__BB88_40;
ld.param.u64 %rd83, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_14];
ld.param.u64 %rd81, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_12];
ld.param.u64 %rd76, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_1];
shl.b32 %r151, %r1, 1;
cvta.to.global.u64 %rd54, %rd76;
shl.b64 %rd55, %rd88, 1;
add.s64 %rd21, %rd54, %rd55;
rsqrt.approx.ftz.f32 %f23, %f22;
mul.hi.u32 %r114, %r145, %r54;
add.s32 %r115, %r114, %r145;
shr.u32 %r116, %r115, %r55;
mul.lo.s32 %r117, %r116, %r56;
sub.s32 %r118, %r145, %r117;
cvt.u64.u32 %rd56, %r118;
mad.lo.s64 %rd57, %rd83, %rd56, %rd9;
cvta.to.global.u64 %rd58, %rd81;
shl.b64 %rd59, %rd57, 2;
add.s64 %rd22, %rd58, %rd59;
add.s32 %r31, %r145, %r12;
sub.s32 %r32, %r31, %r46;
$L__BB88_26:
setp.ne.s16 %p27, %rs1, 0;
setp.lt.s32 %p28, %r151, %r60;
and.pred %p29, %p27, %p28;
shr.u32 %r34, %r151, 1;
add.s32 %r119, %r34, %r5;
add.s32 %r120, %r151, 1;
selp.b32 %r35, %r34, %r151, %p29;
selp.b32 %r36, %r119, %r120, %p29;
mul.wide.u32 %rd60, %r35, 4;
add.s64 %rd61, %rd13, %rd60;
ld.global.f32 %f123, [%rd61];
mul.ftz.f32 %f124, %f23, %f123;
mul.hi.u32 %r121, %r35, %r48;
add.s32 %r122, %r121, %r35;
shr.u32 %r123, %r122, %r49;
mul.lo.s32 %r124, %r123, %r50;
sub.s32 %r125, %r35, %r124;
mul.wide.u32 %rd62, %r125, 4;
add.s64 %rd63, %rd22, %rd62;
ld.global.f32 %f125, [%rd63];
mul.ftz.f32 %f24, %f124, %f125;
mul.wide.s32 %rd64, %r36, 4;
add.s64 %rd65, %rd13, %rd64;
ld.global.f32 %f126, [%rd65];
mul.ftz.f32 %f127, %f23, %f126;
mul.hi.u32 %r126, %r36, %r48;
add.s32 %r127, %r126, %r36;
shr.u32 %r128, %r127, %r49;
mul.lo.s32 %r129, %r128, %r50;
sub.s32 %r130, %r36, %r129;
mul.wide.u32 %rd66, %r130, 4;
add.s64 %rd67, %rd22, %rd66;
ld.global.f32 %f128, [%rd67];
mul.ftz.f32 %f25, %f127, %f128;
@%p28 bra $L__BB88_28;
{ cvt.rn.f16.f32 %rs8, %f24;}
mul.wide.u32 %rd68, %r35, 2;
add.s64 %rd69, %rd21, %rd68;
st.global.u16 [%rd69], %rs8;
{ cvt.rn.f16.f32 %rs13, %f25;}
bra.uni $L__BB88_39;
$L__BB88_28:
setp.eq.s16 %p30, %rs6, 0;
mov.u32 %r152, %r145;
@%p30 bra $L__BB88_36;
ld.param.s8 %rs12, [_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb_param_33];
setp.eq.s16 %p31, %rs12, 0;
rem.s32 %r37, %r34, %r9;
@%p31 bra $L__BB88_33;
mul.hi.u32 %r132, %r37, -1431655765;
shr.u32 %r133, %r132, 1;
mul.lo.s32 %r134, %r133, 3;
sub.s32 %r38, %r37, %r134;
setp.eq.s32 %p32, %r38, 1;
setp.lt.s32 %p33, %r37, %r10;
and.pred %p34, %p32, %p33;
mov.u32 %r152, %r32;
@%p34 bra $L__BB88_36;
setp.eq.s32 %p35, %r38, 2;
mul.lo.s32 %r135, %r63, 3;
setp.lt.s32 %p36, %r37, %r135;
and.pred %p37, %p35, %p36;
mov.u32 %r152, %r31;
@%p37 bra $L__BB88_36;
setp.eq.s32 %p38, %r38, 0;
mul.lo.s32 %r137, %r61, 3;
setp.lt.s32 %p39, %r37, %r137;
selp.b32 %r139, 0, %r11, %p39;
selp.b32 %r140, %r139, %r11, %p38;
add.s32 %r152, %r145, %r140;
bra.uni $L__BB88_36;
$L__BB88_33:
setp.lt.s32 %p40, %r37, %r61;
mov.u32 %r152, %r145;
@%p40 bra $L__BB88_36;
setp.lt.s32 %p41, %r37, %r7;
mov.u32 %r152, %r32;
@%p41 bra $L__BB88_36;
setp.lt.s32 %p42, %r37, %r8;
selp.b32 %r141, %r12, %r11, %p42;
add.s32 %r152, %r145, %r141;
$L__BB88_36:
setp.eq.ftz.f32 %p43, %f34, 0f00000000;
mul.wide.s32 %rd70, %r152, 4;
add.s64 %rd71, %rd7, %rd70;
ld.global.u32 %r142, [%rd71];
cvt.rn.f32.s32 %f131, %r142;
cvt.rn.f32.u32 %f132, %r151;
mov.f32 %f133, 0f40000000;
div.approx.ftz.f32 %f134, %f132, %f133;
mul.ftz.f32 %f136, %f134, %f135;
ex2.approx.ftz.f32 %f137, %f136;
mul.ftz.f32 %f138, %f137, %f131;
mov.f32 %f139, 0f3F800000;
div.approx.ftz.f32 %f26, %f138, %f139;
mul.ftz.f32 %f172, %f33, %f26;
mov.f32 %f171, %f35;
@%p43 bra $L__BB88_38;
cvt.rn.f32.u32 %f140, %r34;
sub.ftz.f32 %f141, %f140, %f36;
div.approx.ftz.f32 %f142, %f141, %f3;
max.ftz.f32 %f143, %f142, 0f00000000;
min.ftz.f32 %f144, %f143, 0f3F800000;
mov.f32 %f145, 0f3F800000;
sub.ftz.f32 %f146, %f145, %f144;
mul.ftz.f32 %f147, %f34, %f146;
sub.ftz.f32 %f148, %f145, %f147;
mul.ftz.f32 %f149, %f172, %f148;
fma.rn.ftz.f32 %f172, %f26, %f147, %f149;
mov.f32 %f171, %f29;
$L__BB88_38:
cos.approx.ftz.f32 %f155, %f172;
mul.ftz.f32 %f156, %f171, %f155;
sin.approx.ftz.f32 %f157, %f172;
mul.ftz.f32 %f158, %f171, %f157;
mul.ftz.f32 %f159, %f24, %f156;
mul.ftz.f32 %f160, %f25, %f158;
sub.ftz.f32 %f153, %f159, %f160;
{ cvt.rn.f16.f32 %rs10, %f153;}
mul.wide.u32 %rd72, %r35, 2;
add.s64 %rd73, %rd21, %rd72;
st.global.u16 [%rd73], %rs10;
mul.ftz.f32 %f161, %f24, %f158;
fma.rn.ftz.f32 %f154, %f25, %f156, %f161;
{ cvt.rn.f16.f32 %rs13, %f154;}
$L__BB88_39:
mul.wide.s32 %rd74, %r36, 2;
add.s64 %rd75, %rd21, %rd74;
st.global.u16 [%rd75], %rs13;
add.s32 %r151, %r151, 512;
setp.lt.s32 %p44, %r151, %r45;
@%p44 bra $L__BB88_26;
$L__BB88_40:
bar.sync 0;
add.s32 %r145, %r145, %r13;
setp.lt.s32 %p45, %r145, %r46;
@%p45 bra $L__BB88_4;
$L__BB88_41:
mov.u32 %r143, %nctaid.z;
add.s32 %r144, %r144, %r143;
setp.lt.s32 %p46, %r144, %r47;
@%p46 bra $L__BB88_2;
$L__BB88_42:
ret;
}

.entry _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil(
.param .u64 .ptr .align 1 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_0,
.param .u64 .ptr .align 1 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_1,
.param .u64 .ptr .align 1 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_2,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_3,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_4,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_5,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_6,
.param .u64 .ptr .align 1 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_7,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_8,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_9,
.param .u32 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_10,
.param .u64 _Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_11
)
{
.local .align 16 .b8 __local_depot4[16];
.reg .b64 %SP;
.reg .b64 %SPL;
.reg .pred %p<9>;
.reg .b32 %r<18>;
.reg .b32 %f<59>;
.reg .b64 %rd<99>;
mov.u64 %SPL, __local_depot4;
ld.param.u64 %rd27, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_0];
ld.param.u64 %rd28, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_1];
ld.param.u64 %rd24, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_2];
ld.param.u32 %r3, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_4];
ld.param.u32 %r5, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_5];
ld.param.u32 %r6, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_6];
ld.param.s32 %rd29, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_8];
ld.param.u32 %r4, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_9];
ld.param.u32 %r7, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_10];
ld.param.u64 %rd26, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_11];
cvta.to.global.u64 %rd30, %rd28;
cvta.to.global.u64 %rd1, %rd27;
add.u64 %rd2, %SPL, 0;
griddepcontrol.launch_dependents;
mov.u32 %r1, %tid.x;
mov.u32 %r8, %ctaid.x;
mov.u32 %r9, %ctaid.y;
mul.lo.s32 %r10, %r5, %r8;
cvt.s64.s32 %rd3, %r10;
shl.b32 %r2, %r9, 7;
cvt.u64.u32 %rd32, %r2;
cvt.s64.s32 %rd33, %r3;
mul.lo.s64 %rd4, %rd33, %rd32;
cvt.s64.s32 %rd34, %r6;
mad.lo.s64 %rd35, %rd34, %rd32, %rd30;
mul.lo.s32 %r11, %r7, %r8;
cvt.s64.s32 %rd5, %r11;
mul.lo.s64 %rd6, %rd29, %rd32;
shr.s32 %r12, %r6, 2;
mov.f32 %f56, 0f00000000;
st.local.v4.f32 [%rd2], {%f56, %f56, %f56, %f56};
griddepcontrol.wait;
mul.lo.s32 %r13, %r12, %r1;
mul.wide.s32 %rd36, %r13, 4;
add.s64 %rd37, %rd35, %rd36;
ld.global.f32 %f1, [%rd37];
ld.global.f32 %f2, [%rd37+4];
ld.global.f32 %f3, [%rd37+8];
ld.global.f32 %f4, [%rd37+12];
setp.eq.s64 %p1, %rd24, 0;
@%p1 bra $L__BB4_2;
cvta.to.global.u64 %rd38, %rd24;
add.s32 %r14, %r2, %r1;
mul.wide.u32 %rd39, %r14, 4;
add.s64 %rd40, %rd38, %rd39;
ld.global.f32 %f56, [%rd40];
$L__BB4_2:
setp.lt.s64 %p2, %rd26, 1;
@%p2 bra $L__BB4_14;
add.s64 %rd42, %rd4, %rd3;
add.s64 %rd7, %rd1, %rd42;
shr.s32 %r15, %r3, 2;
mul.lo.s32 %r16, %r15, %r1;
cvt.s64.s32 %rd8, %r16;
shr.s32 %r17, %r4, 2;
cvt.s64.s32 %rd9, %r17;
cvt.u64.u32 %rd10, %r1;
setp.eq.s64 %p3, %rd26, 1;
mul.wide.s32 %rd43, %r16, 4;
add.s64 %rd11, %rd7, %rd43;
mov.b64 %rd98, 0;
@%p3 bra $L__BB4_9;
ld.param.u64 %rd93, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_7];
shl.b64 %rd45, %rd8, 2;
add.s64 %rd46, %rd4, %rd45;
add.s64 %rd47, %rd46, %rd3;
add.s64 %rd48, %rd47, %rd1;
add.s64 %rd96, %rd48, 16;
shl.b64 %rd49, %rd10, 2;
add.s64 %rd50, %rd6, %rd49;
add.s64 %rd51, %rd50, %rd5;
cvta.to.global.u64 %rd52, %rd93;
add.s64 %rd95, %rd52, %rd51;
mov.b64 %rd97, 0;
$L__BB4_5:
setp.ne.s64 %p4, %rd97, 0;
shl.b64 %rd53, %rd97, 2;
add.s64 %rd54, %rd53, -4;
and.b64 %rd55, %rd54, 12;
add.s64 %rd17, %rd2, %rd55;
@%p4 bra $L__BB4_7;
ld.global.f32 %f14, [%rd11];
ld.global.f32 %f15, [%rd11+4];
ld.global.f32 %f16, [%rd11+8];
ld.global.f32 %f17, [%rd11+12];
st.local.v4.f32 [%rd2], {%f14, %f15, %f16, %f17};
shl.b64 %rd56, %rd97, 2;
add.s64 %rd57, %rd56, -4;
and.b64 %rd58, %rd57, 12;
add.s64 %rd59, %rd2, %rd58;
ld.local.f32 %f57, [%rd59];
bra.uni $L__BB4_8;
$L__BB4_7:
ld.global.f32 %f57, [%rd96+-4];
st.local.f32 [%rd17], %f57;
$L__BB4_8:
and.b64 %rd98, %rd26, 9223372036854775806;
shl.b64 %rd60, %rd97, 2;
and.b64 %rd61, %rd60, 8;
add.s64 %rd62, %rd2, %rd61;
ld.local.f32 %f18, [%rd62];
fma.rn.ftz.f32 %f19, %f18, %f1, 0f00000000;
add.s64 %rd63, %rd60, 4;
and.b64 %rd64, %rd63, 12;
add.s64 %rd65, %rd2, %rd64;
ld.local.f32 %f20, [%rd65];
fma.rn.ftz.f32 %f21, %f20, %f2, %f19;
xor.b64 %rd66, %rd61, 8;
add.s64 %rd67, %rd2, %rd66;
ld.local.f32 %f22, [%rd67];
fma.rn.ftz.f32 %f23, %f22, %f3, %f21;
fma.rn.ftz.f32 %f24, %f57, %f4, %f23;
add.ftz.f32 %f25, %f56, %f24;
mul.ftz.f32 %f26, %f25, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f27, %f26;
add.ftz.f32 %f28, %f27, 0f3F800000;
div.approx.ftz.f32 %f29, %f25, %f28;
st.global.f32 [%rd95], %f29;
ld.global.f32 %f30, [%rd96];
st.local.f32 [%rd62], %f30;
fma.rn.ftz.f32 %f31, %f20, %f1, 0f00000000;
fma.rn.ftz.f32 %f32, %f22, %f2, %f31;
fma.rn.ftz.f32 %f33, %f57, %f3, %f32;
fma.rn.ftz.f32 %f34, %f30, %f4, %f33;
add.ftz.f32 %f35, %f56, %f34;
mul.ftz.f32 %f36, %f35, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f37, %f36;
add.ftz.f32 %f38, %f37, 0f3F800000;
div.approx.ftz.f32 %f39, %f35, %f38;
shl.b64 %rd68, %rd9, 2;
add.s64 %rd69, %rd95, %rd68;
st.global.f32 [%rd69], %f39;
add.s64 %rd97, %rd97, 2;
add.s64 %rd96, %rd96, 8;
sub.s64 %rd70, %rd97, %rd98;
shl.b64 %rd71, %rd9, 3;
add.s64 %rd95, %rd95, %rd71;
setp.ne.s64 %p5, %rd70, 0;
@%p5 bra $L__BB4_5;
$L__BB4_9:
and.b64 %rd72, %rd26, 1;
setp.eq.b64 %p6, %rd72, 1;
not.pred %p7, %p6;
@%p7 bra $L__BB4_14;
setp.eq.s64 %p8, %rd98, 0;
shl.b64 %rd73, %rd98, 2;
add.s64 %rd74, %rd73, -4;
and.b64 %rd75, %rd74, 12;
add.s64 %rd23, %rd2, %rd75;
@%p8 bra $L__BB4_12;
add.s64 %rd76, %rd98, %rd8;
shl.b64 %rd77, %rd76, 2;
add.s64 %rd78, %rd7, %rd77;
ld.global.f32 %f58, [%rd78+12];
st.local.f32 [%rd23], %f58;
bra.uni $L__BB4_13;
$L__BB4_12:
ld.global.f32 %f40, [%rd11];
ld.global.f32 %f41, [%rd11+4];
ld.global.f32 %f42, [%rd11+8];
ld.global.f32 %f43, [%rd11+12];
st.local.v4.f32 [%rd2], {%f40, %f41, %f42, %f43};
ld.local.f32 %f58, [%rd23];
$L__BB4_13:
ld.param.u64 %rd94, [_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil_param_7];
and.b64 %rd80, %rd73, 12;
add.s64 %rd81, %rd2, %rd80;
ld.local.f32 %f44, [%rd81];
fma.rn.ftz.f32 %f45, %f44, %f1, 0f00000000;
add.s64 %rd82, %rd73, 4;
and.b64 %rd83, %rd82, 12;
add.s64 %rd84, %rd2, %rd83;
ld.local.f32 %f46, [%rd84];
fma.rn.ftz.f32 %f47, %f46, %f2, %f45;
xor.b64 %rd85, %rd80, 8;
add.s64 %rd86, %rd2, %rd85;
ld.local.f32 %f48, [%rd86];
fma.rn.ftz.f32 %f49, %f48, %f3, %f47;
fma.rn.ftz.f32 %f50, %f58, %f4, %f49;
add.ftz.f32 %f51, %f56, %f50;
mul.ftz.f32 %f52, %f51, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f53, %f52;
add.ftz.f32 %f54, %f53, 0f3F800000;
div.approx.ftz.f32 %f55, %f51, %f54;
mad.lo.s64 %rd87, %rd98, %rd9, %rd10;
add.s64 %rd88, %rd6, %rd5;
cvta.to.global.u64 %rd89, %rd94;
add.s64 %rd90, %rd89, %rd88;
shl.b64 %rd91, %rd87, 2;
add.s64 %rd92, %rd90, %rd91;
st.global.f32 [%rd92], %f55;
$L__BB4_14:
ret;
}

.entry _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll(
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_0,
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_1,
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_2,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_3,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_4,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_5,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_6
)
{
.reg .pred %p<4>;
.reg .b32 %r<9>;
.reg .b32 %f<8>;
.reg .b64 %rd<34>;
ld.param.u64 %rd8, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_0];
ld.param.u64 %rd9, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_1];
ld.param.u64 %rd10, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_2];
ld.param.u64 %rd14, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_3];
)PTX"
R"PTX(ld.param.u64 %rd11, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_4];
ld.param.u64 %rd12, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_5];
ld.param.u64 %rd13, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll_param_6];
griddepcontrol.launch_dependents;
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
setp.ne.s64 %p2, %rd18, 0;
@%p2 bra $L__BB164_3;
cvt.u32.u64 %r4, %rd11;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
mul.lo.s32 %r7, %r6, %r4;
sub.s32 %r8, %r5, %r7;
cvt.u64.u32 %rd32, %r6;
cvt.u64.u32 %rd33, %r8;
bra.uni $L__BB164_4;
$L__BB164_3:
div.s64 %rd32, %rd1, %rd11;
mul.lo.s64 %rd19, %rd32, %rd11;
sub.s64 %rd33, %rd1, %rd19;
$L__BB164_4:
mad.lo.s64 %rd20, %rd32, %rd12, %rd33;
setp.eq.s64 %p3, %rd12, %rd13;
mad.lo.s64 %rd21, %rd32, %rd13, %rd33;
selp.b64 %rd22, %rd20, %rd21, %p3;
griddepcontrol.wait;
cvta.to.global.u64 %rd23, %rd8;
shl.b64 %rd24, %rd20, 2;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f1, [%rd25];
mul.ftz.f32 %f2, %f1, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f3, %f2;
add.ftz.f32 %f4, %f3, 0f3F800000;
div.approx.ftz.f32 %f5, %f1, %f4;
cvta.to.global.u64 %rd26, %rd9;
shl.b64 %rd27, %rd22, 2;
add.s64 %rd28, %rd26, %rd27;
ld.global.f32 %f6, [%rd28];
mul.ftz.f32 %f7, %f5, %f6;
cvta.to.global.u64 %rd29, %rd10;
shl.b64 %rd30, %rd1, 2;
add.s64 %rd31, %rd29, %rd30;
st.global.f32 [%rd31], %f7;
$L__BB164_5:
ret;
}

.entry _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll(
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_0,
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_1,
.param .u64 .ptr .align 1 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_2,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_3,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_4,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_5,
.param .u64 _Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_6
)
{
.reg .pred %p<4>;
.reg .b32 %r<9>;
.reg .b32 %f<8>;
.reg .b64 %rd<34>;
ld.param.u64 %rd8, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_0];
ld.param.u64 %rd9, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_1];
ld.param.u64 %rd10, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_2];
ld.param.u64 %rd14, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_3];
ld.param.u64 %rd11, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_4];
ld.param.u64 %rd12, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_5];
ld.param.u64 %rd13, [_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_8a0b2cf6_8_unary_cu_eb6d536610op_sigmoidEfEEfEvPKT0_S3_PS1_llll_param_6];
griddepcontrol.launch_dependents;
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
setp.ne.s64 %p2, %rd18, 0;
@%p2 bra $L__BB183_3;
cvt.u32.u64 %r4, %rd11;
cvt.u32.u64 %r5, %rd1;
div.u32 %r6, %r5, %r4;
mul.lo.s32 %r7, %r6, %r4;
sub.s32 %r8, %r5, %r7;
cvt.u64.u32 %rd32, %r6;
cvt.u64.u32 %rd33, %r8;
bra.uni $L__BB183_4;
$L__BB183_3:
div.s64 %rd32, %rd1, %rd11;
mul.lo.s64 %rd19, %rd32, %rd11;
sub.s64 %rd33, %rd1, %rd19;
$L__BB183_4:
mad.lo.s64 %rd20, %rd32, %rd12, %rd33;
setp.eq.s64 %p3, %rd12, %rd13;
mad.lo.s64 %rd21, %rd32, %rd13, %rd33;
selp.b64 %rd22, %rd20, %rd21, %p3;
griddepcontrol.wait;
cvta.to.global.u64 %rd23, %rd8;
shl.b64 %rd24, %rd20, 2;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f1, [%rd25];
mul.ftz.f32 %f2, %f1, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f3, %f2;
add.ftz.f32 %f4, %f3, 0f3F800000;
rcp.approx.ftz.f32 %f5, %f4;
cvta.to.global.u64 %rd26, %rd9;
shl.b64 %rd27, %rd22, 2;
add.s64 %rd28, %rd26, %rd27;
ld.global.f32 %f6, [%rd28];
mul.ftz.f32 %f7, %f6, %f5;
cvta.to.global.u64 %rd29, %rd10;
shl.b64 %rd30, %rd1, 2;
add.s64 %rd31, %rd29, %rd30;
st.global.f32 [%rd31], %f7;
$L__BB183_5:
ret;
}
)PTX"
