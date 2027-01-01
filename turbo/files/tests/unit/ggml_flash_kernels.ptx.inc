R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 meta[];

.entry _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil(
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_0,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_1,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_2,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_3,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_4,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_5,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_6,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_7,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_8,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_9,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_10,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_11,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_12,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_13,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_14,
.param .align 4 .b8 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_15[12],
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_16,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_17,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_18,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_19,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_20,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_21,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_22,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_23,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_24,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_25,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_26,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_27,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_28,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_29,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_30,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_31,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_32,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_33,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_34,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_35,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_36
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<101>;
.reg .b16 %rs<9>;
.reg .f32 %f<788>;
.reg .b32 %r<607>;
.reg .b64 %rd<141>;

.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ[4096];

.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_max_shared[128];

.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_sum_shared[128];

ld.param.u64 %rd32, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_0];
ld.param.u64 %rd33, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_1];
ld.param.u64 %rd34, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_2];
ld.param.u64 %rd35, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_3];
ld.param.u64 %rd37, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_5];
ld.param.f32 %f79, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_8];
ld.param.f32 %f83, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_9];
ld.param.f32 %f80, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_10];
ld.param.f32 %f81, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_11];
ld.param.u32 %r22, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_12];
ld.param.u32 %r23, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_16];
ld.param.u32 %r24, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_18];
ld.param.u32 %r25, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_19];
ld.param.u32 %r26, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_20];
ld.param.u32 %r605, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_22];
ld.param.u32 %r28, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_23];
ld.param.u32 %r29, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_25];
ld.param.u32 %r30, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_26];
ld.param.u64 %rd40, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_27];
ld.param.u32 %r31, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_28];
ld.param.u32 %r32, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_29];
ld.param.u64 %rd41, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_30];
ld.param.u32 %r33, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_33];
ld.param.u32 %r34, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_34];
ld.param.u64 %rd42, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_36];
mov.u32 %r35, %ctaid.z;
div.u32 %r2, %r35, %r23;
mul.lo.s32 %r36, %r2, %r23;
sub.s32 %r3, %r35, %r36;
mov.u32 %r4, %ctaid.x;
setp.le.ftz.f32 %p1, %f83, 0f00000000;
mov.f32 %f751, 0f3F800000;
@%p1 bra $L__BB0_2;

setp.lt.u32 %p2, %r3, %r22;
selp.f32 %f84, %f80, %f81, %p2;
sub.s32 %r37, %r3, %r22;
shl.b32 %r38, %r37, 1;
selp.b32 %r39, %r3, %r38, %p2;
add.s32 %r40, %r39, 1;
cvt.rn.f32.s32 %f85, %r40;
lg2.approx.ftz.f32 %f86, %f84;
mul.ftz.f32 %f87, %f86, %f85;
ex2.approx.ftz.f32 %f751, %f87;

$L__BB0_2:
mov.u32 %r5, %tid.y;
shl.b32 %r6, %r5, 5;
mov.u32 %r7, %tid.x;
add.s32 %r8, %r6, %r7;
mul.lo.s32 %r41, %r4, %r24;
mad.lo.s32 %r42, %r2, %r26, %r41;
mad.lo.s32 %r43, %r3, %r25, %r42;
cvt.s64.s32 %rd43, %r43;
cvta.to.global.u64 %rd44, %rd32;
add.s64 %rd45, %rd44, %rd43;
and.b32 %r9, %r7, 7;
shl.b32 %r44, %r7, 2;
and.b32 %r10, %r44, 28;
mul.wide.u32 %rd46, %r10, 8;
add.s64 %rd47, %rd45, %rd46;
ld.global.nc.v4.u32 {%r45, %r46, %r47, %r48}, [%rd47];
mov.b32 %f88, %r45;
mul.ftz.f32 %f3, %f88, %f79;
mov.b32 %f89, %r46;
mul.ftz.f32 %f4, %f89, %f79;
mov.b32 %f90, %r47;
mul.ftz.f32 %f5, %f90, %f79;
mov.b32 %f91, %r48;
mul.ftz.f32 %f6, %f91, %f79;
ld.global.nc.v4.u32 {%r53, %r54, %r55, %r56}, [%rd47+16];
mov.b32 %f92, %r53;
mul.ftz.f32 %f7, %f92, %f79;
mov.b32 %f93, %r54;
mul.ftz.f32 %f8, %f93, %f79;
mov.b32 %f94, %r55;
mul.ftz.f32 %f9, %f94, %f79;
mov.b32 %f95, %r56;
mul.ftz.f32 %f10, %f95, %f79;
setp.eq.s64 %p3, %rd37, 0;
@%p3 bra $L__BB0_4;

mov.u32 %r61, %nctaid.x;
mad.lo.s32 %r62, %r2, %r61, %r4;
cvta.to.global.u64 %rd48, %rd37;
mul.wide.u32 %rd49, %r62, 4;
add.s64 %rd50, %rd48, %rd49;
ld.global.nc.u32 %r605, [%rd50];

$L__BB0_4:
mov.u32 %r63, %ctaid.y;
shl.b32 %r606, %r63, 7;
setp.ge.s32 %p4, %r606, %r605;
shl.b32 %r64, %r8, 2;
mov.u32 %r65, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ;
add.s32 %r14, %r65, %r64;
mov.f32 %f765, 0f00000000;
mov.f32 %f784, 0fFEFFFFFF;
mov.f32 %f766, %f765;
mov.f32 %f767, %f765;
mov.f32 %f768, %f765;
mov.f32 %f769, %f765;
mov.f32 %f770, %f765;
mov.f32 %f771, %f765;
mov.f32 %f772, %f765;
mov.f32 %f774, %f765;
@%p4 bra $L__BB0_10;

cvt.s64.s32 %rd51, %r2;
div.s32 %r66, %r23, %r28;
div.s32 %r67, %r3, %r66;
mov.u32 %r68, %nctaid.y;
shl.b32 %r69, %r68, 7;
shr.u32 %r70, %r7, 3;
add.s32 %r71, %r70, %r6;
shl.b32 %r72, %r9, 3;
cvt.u64.u32 %rd1, %r72;
mul.lo.s32 %r73, %r69, %r29;
cvt.u64.u32 %rd2, %r73;
mul.lo.s32 %r74, %r69, %r31;
cvt.u64.u32 %rd3, %r74;
cvt.u64.u32 %rd4, %r69;
and.b32 %r75, %r7, -8;
add.s32 %r76, %r6, %r75;
mul.lo.s32 %r77, %r76, %r29;
cvt.s64.s32 %rd5, %r77;
cvt.u64.u32 %rd6, %r10;
add.s32 %r78, %r77, %r29;
cvt.s64.s32 %rd7, %r78;
add.s32 %r79, %r78, %r29;
cvt.s64.s32 %rd8, %r79;
add.s32 %r80, %r79, %r29;
cvt.s64.s32 %rd9, %r80;
add.s32 %r81, %r80, %r29;
cvt.s64.s32 %rd10, %r81;
add.s32 %r82, %r81, %r29;
cvt.s64.s32 %rd11, %r82;
add.s32 %r83, %r82, %r29;
cvt.s64.s32 %rd12, %r83;
add.s32 %r84, %r83, %r29;
cvt.s64.s32 %rd13, %r84;
shl.b32 %r85, %r71, 2;
add.s32 %r15, %r65, %r85;
mul.lo.s32 %r87, %r71, %r31;
cvt.s64.s32 %rd14, %r87;
shl.b32 %r88, %r31, 2;
add.s32 %r89, %r87, %r88;
cvt.s64.s32 %rd15, %r89;
add.s32 %r90, %r89, %r88;
cvt.s64.s32 %rd16, %r90;
add.s32 %r91, %r90, %r88;
cvt.s64.s32 %rd17, %r91;
add.s32 %r92, %r91, %r88;
cvt.s64.s32 %rd18, %r92;
add.s32 %r93, %r92, %r88;
cvt.s64.s32 %rd19, %r93;
add.s32 %r94, %r93, %r88;
cvt.s64.s32 %rd20, %r94;
add.s32 %r95, %r94, %r88;
cvt.s64.s32 %rd21, %r95;
cvt.s64.s32 %rd22, %r76;
cvta.to.global.u64 %rd52, %rd35;
mul.lo.s32 %r96, %r4, %r34;
cvt.s64.s32 %rd53, %r96;
rem.s32 %r97, %r2, %r33;
cvt.s64.s32 %rd54, %r97;
mul.lo.s64 %rd55, %rd54, %rd42;
add.s64 %rd56, %rd55, %rd53;
add.s64 %rd57, %rd52, %rd56;
mul.wide.u32 %rd58, %r606, 2;
add.s64 %rd140, %rd57, %rd58;
cvta.to.global.u64 %rd59, %rd34;
mul.lo.s32 %r98, %r67, %r32;
cvt.s64.s32 %rd60, %r98;
mul.lo.s64 %rd61, %rd51, %rd41;
mul.lo.s32 %r99, %r606, %r31;
cvt.u64.u32 %rd62, %r99;
add.s64 %rd63, %rd61, %rd62;
add.s64 %rd64, %rd63, %rd60;
add.s64 %rd139, %rd59, %rd64;
cvta.to.global.u64 %rd65, %rd33;
mul.lo.s32 %r100, %r67, %r30;
cvt.s64.s32 %rd66, %r100;
mul.lo.s64 %rd67, %rd51, %rd40;
mul.lo.s32 %r101, %r606, %r29;
cvt.u64.u32 %rd68, %r101;
add.s64 %rd69, %rd67, %rd68;
add.s64 %rd70, %rd69, %rd66;
add.s64 %rd138, %rd65, %rd70;
mov.f32 %f762, 0fFEFFFFFF;
mov.f32 %f765, 0f00000000;
shl.b64 %rd74, %rd22, 1;
shl.b64 %rd108, %rd1, 1;

$L__BB0_6:
setp.eq.s64 %p5, %rd35, 0;
@%p5 bra $L__BB0_8;

setp.eq.s32 %p6, %r9, 7;
add.s64 %rd71, %rd138, %rd5;
shl.b64 %rd72, %rd6, 2;
add.s64 %rd73, %rd71, %rd72;
ld.global.nc.v4.u32 {%r166, %r167, %r168, %r169}, [%rd73];
mov.u32 %r170, 1;
mov.u32 %r171, 2;

{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f117, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f118, high;}


fma.rn.ftz.f32 %f189, %f117, %f3, 0f00000000;
fma.rn.ftz.f32 %f190, %f118, %f4, %f189;

{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f119, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f120, high;}


fma.rn.ftz.f32 %f191, %f119, %f5, %f190;
fma.rn.ftz.f32 %f192, %f120, %f6, %f191;

{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f121, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f122, high;}


fma.rn.ftz.f32 %f193, %f121, %f7, %f192;
fma.rn.ftz.f32 %f194, %f122, %f8, %f193;

{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f123, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f124, high;}


fma.rn.ftz.f32 %f195, %f123, %f9, %f194;
fma.rn.ftz.f32 %f196, %f124, %f10, %f195;
mov.b32 %r172, %f196;
mov.u32 %r173, 6175;
mov.u32 %r174, 4;
mov.u32 %r175, -1;
shfl.sync.bfly.b32 %r176|%p7, %r172, %r174, %r173, %r175;
mov.b32 %f197, %r176;
add.ftz.f32 %f198, %f196, %f197;
mov.b32 %r177, %f198;
shfl.sync.bfly.b32 %r178|%p8, %r177, %r171, %r173, %r175;
mov.b32 %f199, %r178;
add.ftz.f32 %f200, %f198, %f199;
mov.b32 %r179, %f200;
shfl.sync.bfly.b32 %r180|%p9, %r179, %r170, %r173, %r175;
mov.b32 %f201, %r180;
add.ftz.f32 %f202, %f200, %f201;
add.s64 %rd75, %rd140, %rd74;
ld.global.nc.u16 %rs1, [%rd75];

{ cvt.f32.f16 %f125, %rs1;}


fma.rn.ftz.f32 %f203, %f751, %f125, %f202;
add.ftz.f32 %f204, %f203, 0f3F316F00;
max.ftz.f32 %f205, %f762, %f204;
setp.eq.s32 %p10, %r9, 0;
selp.f32 %f206, %f203, %f760, %p10;
add.s64 %rd76, %rd138, %rd7;
add.s64 %rd77, %rd76, %rd72;
ld.global.nc.v4.u32 {%r181, %r182, %r183, %r184}, [%rd77];

{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f126, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f127, high;}


fma.rn.ftz.f32 %f207, %f126, %f3, 0f00000000;
fma.rn.ftz.f32 %f208, %f127, %f4, %f207;

{.reg .f16 low,high;
mov.b32 {low,high},%r182;
cvt.f32.f16 %f128, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r182;
cvt.f32.f16 %f129, high;}


fma.rn.ftz.f32 %f209, %f128, %f5, %f208;
fma.rn.ftz.f32 %f210, %f129, %f6, %f209;

{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f130, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f131, high;}


fma.rn.ftz.f32 %f211, %f130, %f7, %f210;
fma.rn.ftz.f32 %f212, %f131, %f8, %f211;

{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f132, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f133, high;}


fma.rn.ftz.f32 %f213, %f132, %f9, %f212;
fma.rn.ftz.f32 %f214, %f133, %f10, %f213;
mov.b32 %r185, %f214;
shfl.sync.bfly.b32 %r186|%p11, %r185, %r174, %r173, %r175;
mov.b32 %f215, %r186;
add.ftz.f32 %f216, %f214, %f215;
mov.b32 %r187, %f216;
shfl.sync.bfly.b32 %r188|%p12, %r187, %r171, %r173, %r175;
mov.b32 %f217, %r188;
add.ftz.f32 %f218, %f216, %f217;
mov.b32 %r189, %f218;
shfl.sync.bfly.b32 %r190|%p13, %r189, %r170, %r173, %r175;
mov.b32 %f219, %r190;
add.ftz.f32 %f220, %f218, %f219;
ld.global.nc.u16 %rs2, [%rd75+2];

{ cvt.f32.f16 %f134, %rs2;}


fma.rn.ftz.f32 %f221, %f751, %f134, %f220;
add.ftz.f32 %f222, %f221, 0f3F316F00;
max.ftz.f32 %f223, %f205, %f222;
setp.eq.s32 %p14, %r9, 1;
selp.f32 %f224, %f221, %f206, %p14;
add.s64 %rd78, %rd138, %rd8;
add.s64 %rd79, %rd78, %rd72;
ld.global.nc.v4.u32 {%r191, %r192, %r193, %r194}, [%rd79];

{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f135, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f136, high;}


fma.rn.ftz.f32 %f225, %f135, %f3, 0f00000000;
fma.rn.ftz.f32 %f226, %f136, %f4, %f225;

{.reg .f16 low,high;
mov.b32 {low,high},%r192;
cvt.f32.f16 %f137, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r192;
cvt.f32.f16 %f138, high;}


fma.rn.ftz.f32 %f227, %f137, %f5, %f226;
fma.rn.ftz.f32 %f228, %f138, %f6, %f227;

{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f139, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f140, high;}


fma.rn.ftz.f32 %f229, %f139, %f7, %f228;
fma.rn.ftz.f32 %f230, %f140, %f8, %f229;

{.reg .f16 low,high;
mov.b32 {low,high},%r194;
cvt.f32.f16 %f141, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r194;
cvt.f32.f16 %f142, high;}


fma.rn.ftz.f32 %f231, %f141, %f9, %f230;
fma.rn.ftz.f32 %f232, %f142, %f10, %f231;
mov.b32 %r195, %f232;
shfl.sync.bfly.b32 %r196|%p15, %r195, %r174, %r173, %r175;
mov.b32 %f233, %r196;
add.ftz.f32 %f234, %f232, %f233;
mov.b32 %r197, %f234;
shfl.sync.bfly.b32 %r198|%p16, %r197, %r171, %r173, %r175;
mov.b32 %f235, %r198;
add.ftz.f32 %f236, %f234, %f235;
mov.b32 %r199, %f236;
shfl.sync.bfly.b32 %r200|%p17, %r199, %r170, %r173, %r175;
mov.b32 %f237, %r200;
add.ftz.f32 %f238, %f236, %f237;
ld.global.nc.u16 %rs3, [%rd75+4];

{ cvt.f32.f16 %f143, %rs3;}


fma.rn.ftz.f32 %f239, %f751, %f143, %f238;
add.ftz.f32 %f240, %f239, 0f3F316F00;
max.ftz.f32 %f241, %f223, %f240;
setp.eq.s32 %p18, %r9, 2;
selp.f32 %f242, %f239, %f224, %p18;
add.s64 %rd80, %rd138, %rd9;
add.s64 %rd81, %rd80, %rd72;
ld.global.nc.v4.u32 {%r201, %r202, %r203, %r204}, [%rd81];

{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f144, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f145, high;}


fma.rn.ftz.f32 %f243, %f144, %f3, 0f00000000;
fma.rn.ftz.f32 %f244, %f145, %f4, %f243;

{.reg .f16 low,high;
mov.b32 {low,high},%r202;
cvt.f32.f16 %f146, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r202;
cvt.f32.f16 %f147, high;}


fma.rn.ftz.f32 %f245, %f146, %f5, %f244;
fma.rn.ftz.f32 %f246, %f147, %f6, %f245;

{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f148, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f149, high;}


fma.rn.ftz.f32 %f247, %f148, %f7, %f246;
fma.rn.ftz.f32 %f248, %f149, %f8, %f247;

{.reg .f16 low,high;
mov.b32 {low,high},%r204;
cvt.f32.f16 %f150, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r204;
cvt.f32.f16 %f151, high;}


fma.rn.ftz.f32 %f249, %f150, %f9, %f248;
fma.rn.ftz.f32 %f250, %f151, %f10, %f249;
mov.b32 %r205, %f250;
shfl.sync.bfly.b32 %r206|%p19, %r205, %r174, %r173, %r175;
mov.b32 %f251, %r206;
add.ftz.f32 %f252, %f250, %f251;
mov.b32 %r207, %f252;
shfl.sync.bfly.b32 %r208|%p20, %r207, %r171, %r173, %r175;
mov.b32 %f253, %r208;
add.ftz.f32 %f254, %f252, %f253;
mov.b32 %r209, %f254;
shfl.sync.bfly.b32 %r210|%p21, %r209, %r170, %r173, %r175;
mov.b32 %f255, %r210;
add.ftz.f32 %f256, %f254, %f255;
ld.global.nc.u16 %rs4, [%rd75+6];

{ cvt.f32.f16 %f152, %rs4;}


fma.rn.ftz.f32 %f257, %f751, %f152, %f256;
add.ftz.f32 %f258, %f257, 0f3F316F00;
max.ftz.f32 %f259, %f241, %f258;
setp.eq.s32 %p22, %r9, 3;
selp.f32 %f260, %f257, %f242, %p22;
add.s64 %rd82, %rd138, %rd10;
add.s64 %rd83, %rd82, %rd72;
ld.global.nc.v4.u32 {%r211, %r212, %r213, %r214}, [%rd83];

{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f153, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f154, high;}


fma.rn.ftz.f32 %f261, %f153, %f3, 0f00000000;
fma.rn.ftz.f32 %f262, %f154, %f4, %f261;

{.reg .f16 low,high;
mov.b32 {low,high},%r212;
cvt.f32.f16 %f155, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r212;
cvt.f32.f16 %f156, high;}


fma.rn.ftz.f32 %f263, %f155, %f5, %f262;
fma.rn.ftz.f32 %f264, %f156, %f6, %f263;

{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f157, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f158, high;}


fma.rn.ftz.f32 %f265, %f157, %f7, %f264;
fma.rn.ftz.f32 %f266, %f158, %f8, %f265;

{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f159, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f160, high;}


fma.rn.ftz.f32 %f267, %f159, %f9, %f266;
fma.rn.ftz.f32 %f268, %f160, %f10, %f267;
mov.b32 %r215, %f268;
shfl.sync.bfly.b32 %r216|%p23, %r215, %r174, %r173, %r175;
mov.b32 %f269, %r216;
add.ftz.f32 %f270, %f268, %f269;
mov.b32 %r217, %f270;
shfl.sync.bfly.b32 %r218|%p24, %r217, %r171, %r173, %r175;
mov.b32 %f271, %r218;
add.ftz.f32 %f272, %f270, %f271;
mov.b32 %r219, %f272;
shfl.sync.bfly.b32 %r220|%p25, %r219, %r170, %r173, %r175;
mov.b32 %f273, %r220;
add.ftz.f32 %f274, %f272, %f273;
ld.global.nc.u16 %rs5, [%rd75+8];

{ cvt.f32.f16 %f161, %rs5;}


fma.rn.ftz.f32 %f275, %f751, %f161, %f274;
add.ftz.f32 %f276, %f275, 0f3F316F00;
max.ftz.f32 %f277, %f259, %f276;
setp.eq.s32 %p26, %r9, 4;
selp.f32 %f278, %f275, %f260, %p26;
add.s64 %rd84, %rd138, %rd11;
add.s64 %rd85, %rd84, %rd72;
ld.global.nc.v4.u32 {%r221, %r222, %r223, %r224}, [%rd85];

{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f162, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f163, high;}


fma.rn.ftz.f32 %f279, %f162, %f3, 0f00000000;
fma.rn.ftz.f32 %f280, %f163, %f4, %f279;

{.reg .f16 low,high;
mov.b32 {low,high},%r222;
cvt.f32.f16 %f164, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r222;
cvt.f32.f16 %f165, high;}


fma.rn.ftz.f32 %f281, %f164, %f5, %f280;
fma.rn.ftz.f32 %f282, %f165, %f6, %f281;

{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f166, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f167, high;}


fma.rn.ftz.f32 %f283, %f166, %f7, %f282;
fma.rn.ftz.f32 %f284, %f167, %f8, %f283;

{.reg .f16 low,high;
mov.b32 {low,high},%r224;
cvt.f32.f16 %f168, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r224;
cvt.f32.f16 %f169, high;}


fma.rn.ftz.f32 %f285, %f168, %f9, %f284;
fma.rn.ftz.f32 %f286, %f169, %f10, %f285;
mov.b32 %r225, %f286;
shfl.sync.bfly.b32 %r226|%p27, %r225, %r174, %r173, %r175;
mov.b32 %f287, %r226;
add.ftz.f32 %f288, %f286, %f287;
mov.b32 %r227, %f288;
shfl.sync.bfly.b32 %r228|%p28, %r227, %r171, %r173, %r175;
mov.b32 %f289, %r228;
add.ftz.f32 %f290, %f288, %f289;
mov.b32 %r229, %f290;
shfl.sync.bfly.b32 %r230|%p29, %r229, %r170, %r173, %r175;
mov.b32 %f291, %r230;
add.ftz.f32 %f292, %f290, %f291;
ld.global.nc.u16 %rs6, [%rd75+10];

{ cvt.f32.f16 %f170, %rs6;}


fma.rn.ftz.f32 %f293, %f751, %f170, %f292;
add.ftz.f32 %f294, %f293, 0f3F316F00;
max.ftz.f32 %f295, %f277, %f294;
setp.eq.s32 %p30, %r9, 5;
selp.f32 %f296, %f293, %f278, %p30;
add.s64 %rd86, %rd138, %rd12;
add.s64 %rd87, %rd86, %rd72;
ld.global.nc.v4.u32 {%r231, %r232, %r233, %r234}, [%rd87];

{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f171, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f172, high;}


fma.rn.ftz.f32 %f297, %f171, %f3, 0f00000000;
fma.rn.ftz.f32 %f298, %f172, %f4, %f297;

{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f173, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f174, high;}


fma.rn.ftz.f32 %f299, %f173, %f5, %f298;
fma.rn.ftz.f32 %f300, %f174, %f6, %f299;

{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f175, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f176, high;}


fma.rn.ftz.f32 %f301, %f175, %f7, %f300;
fma.rn.ftz.f32 %f302, %f176, %f8, %f301;

{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f177, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f178, high;}


fma.rn.ftz.f32 %f303, %f177, %f9, %f302;
fma.rn.ftz.f32 %f304, %f178, %f10, %f303;
mov.b32 %r235, %f304;
shfl.sync.bfly.b32 %r236|%p31, %r235, %r174, %r173, %r175;
mov.b32 %f305, %r236;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r237, %f306;
shfl.sync.bfly.b32 %r238|%p32, %r237, %r171, %r173, %r175;
mov.b32 %f307, %r238;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r239, %f308;
shfl.sync.bfly.b32 %r240|%p33, %r239, %r170, %r173, %r175;
mov.b32 %f309, %r240;
add.ftz.f32 %f310, %f308, %f309;
ld.global.nc.u16 %rs7, [%rd75+12];

{ cvt.f32.f16 %f179, %rs7;}


fma.rn.ftz.f32 %f311, %f751, %f179, %f310;
add.ftz.f32 %f312, %f311, 0f3F316F00;
max.ftz.f32 %f313, %f295, %f312;
setp.eq.s32 %p34, %r9, 6;
selp.f32 %f314, %f311, %f296, %p34;
add.s64 %rd88, %rd138, %rd13;
add.s64 %rd89, %rd88, %rd72;
ld.global.nc.v4.u32 {%r241, %r242, %r243, %r244}, [%rd89];

{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f180, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f181, high;}


fma.rn.ftz.f32 %f315, %f180, %f3, 0f00000000;
fma.rn.ftz.f32 %f316, %f181, %f4, %f315;

{.reg .f16 low,high;
mov.b32 {low,high},%r242;
cvt.f32.f16 %f182, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r242;
cvt.f32.f16 %f183, high;}


fma.rn.ftz.f32 %f317, %f182, %f5, %f316;
fma.rn.ftz.f32 %f318, %f183, %f6, %f317;

{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f184, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f185, high;}


fma.rn.ftz.f32 %f319, %f184, %f7, %f318;
fma.rn.ftz.f32 %f320, %f185, %f8, %f319;

{.reg .f16 low,high;
mov.b32 {low,high},%r244;
cvt.f32.f16 %f186, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r244;
cvt.f32.f16 %f187, high;}


fma.rn.ftz.f32 %f321, %f186, %f9, %f320;
fma.rn.ftz.f32 %f322, %f187, %f10, %f321;
mov.b32 %r245, %f322;
shfl.sync.bfly.b32 %r246|%p35, %r245, %r174, %r173, %r175;
mov.b32 %f323, %r246;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r247, %f324;
shfl.sync.bfly.b32 %r248|%p36, %r247, %r171, %r173, %r175;
mov.b32 %f325, %r248;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r249, %f326;
shfl.sync.bfly.b32 %r250|%p37, %r249, %r170, %r173, %r175;
mov.b32 %f327, %r250;
add.ftz.f32 %f328, %f326, %f327;
ld.global.nc.u16 %rs8, [%rd75+14];

{ cvt.f32.f16 %f188, %rs8;}


fma.rn.ftz.f32 %f329, %f751, %f188, %f328;
add.ftz.f32 %f330, %f329, 0f3F316F00;
max.ftz.f32 %f763, %f313, %f330;
selp.f32 %f764, %f329, %f314, %p6;
bra.uni $L__BB0_9;

$L__BB0_8:
setp.eq.s32 %p38, %r9, 7;
add.s64 %rd90, %rd138, %rd5;
shl.b64 %rd91, %rd6, 2;
add.s64 %rd92, %rd90, %rd91;
ld.global.nc.v4.u32 {%r315, %r316, %r317, %r318}, [%rd92];
mov.u32 %r319, 1;
mov.u32 %r320, 2;

{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f331, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f332, high;}


fma.rn.ftz.f32 %f395, %f331, %f3, 0f00000000;
fma.rn.ftz.f32 %f396, %f332, %f4, %f395;

{.reg .f16 low,high;
mov.b32 {low,high},%r316;
cvt.f32.f16 %f333, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r316;
cvt.f32.f16 %f334, high;}


fma.rn.ftz.f32 %f397, %f333, %f5, %f396;
fma.rn.ftz.f32 %f398, %f334, %f6, %f397;

{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f335, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f336, high;}


fma.rn.ftz.f32 %f399, %f335, %f7, %f398;
fma.rn.ftz.f32 %f400, %f336, %f8, %f399;

{.reg .f16 low,high;
mov.b32 {low,high},%r318;
cvt.f32.f16 %f337, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r318;
cvt.f32.f16 %f338, high;}


fma.rn.ftz.f32 %f401, %f337, %f9, %f400;
fma.rn.ftz.f32 %f402, %f338, %f10, %f401;
mov.b32 %r321, %f402;
mov.u32 %r322, 6175;
mov.u32 %r323, 4;
mov.u32 %r324, -1;
shfl.sync.bfly.b32 %r325|%p39, %r321, %r323, %r322, %r324;
mov.b32 %f403, %r325;
add.ftz.f32 %f404, %f402, %f403;
mov.b32 %r326, %f404;
shfl.sync.bfly.b32 %r327|%p40, %r326, %r320, %r322, %r324;
mov.b32 %f405, %r327;
add.ftz.f32 %f406, %f404, %f405;
mov.b32 %r328, %f406;
shfl.sync.bfly.b32 %r329|%p41, %r328, %r319, %r322, %r324;
mov.b32 %f407, %r329;
add.ftz.f32 %f408, %f406, %f407;
add.ftz.f32 %f409, %f408, 0f3F316F00;
max.ftz.f32 %f410, %f762, %f409;
setp.eq.s32 %p42, %r9, 0;
selp.f32 %f411, %f408, %f760, %p42;
add.s64 %rd93, %rd138, %rd7;
add.s64 %rd94, %rd93, %rd91;
ld.global.nc.v4.u32 {%r330, %r331, %r332, %r333}, [%rd94];

{.reg .f16 low,high;
mov.b32 {low,high},%r330;
cvt.f32.f16 %f339, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r330;
cvt.f32.f16 %f340, high;}


fma.rn.ftz.f32 %f412, %f339, %f3, 0f00000000;
fma.rn.ftz.f32 %f413, %f340, %f4, %f412;

{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f341, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f342, high;}


fma.rn.ftz.f32 %f414, %f341, %f5, %f413;
fma.rn.ftz.f32 %f415, %f342, %f6, %f414;

{.reg .f16 low,high;
mov.b32 {low,high},%r332;
cvt.f32.f16 %f343, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r332;
cvt.f32.f16 %f344, high;}


fma.rn.ftz.f32 %f416, %f343, %f7, %f415;
fma.rn.ftz.f32 %f417, %f344, %f8, %f416;

{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f345, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f346, high;}


fma.rn.ftz.f32 %f418, %f345, %f9, %f417;
fma.rn.ftz.f32 %f419, %f346, %f10, %f418;
mov.b32 %r334, %f419;
shfl.sync.bfly.b32 %r335|%p43, %r334, %r323, %r322, %r324;
mov.b32 %f420, %r335;
add.ftz.f32 %f421, %f419, %f420;
mov.b32 %r336, %f421;
shfl.sync.bfly.b32 %r337|%p44, %r336, %r320, %r322, %r324;
mov.b32 %f422, %r337;
add.ftz.f32 %f423, %f421, %f422;
mov.b32 %r338, %f423;
shfl.sync.bfly.b32 %r339|%p45, %r338, %r319, %r322, %r324;
mov.b32 %f424, %r339;
add.ftz.f32 %f425, %f423, %f424;
add.ftz.f32 %f426, %f425, 0f3F316F00;
max.ftz.f32 %f427, %f410, %f426;
setp.eq.s32 %p46, %r9, 1;
selp.f32 %f428, %f425, %f411, %p46;
add.s64 %rd95, %rd138, %rd8;
add.s64 %rd96, %rd95, %rd91;
ld.global.nc.v4.u32 {%r340, %r341, %r342, %r343}, [%rd96];

{.reg .f16 low,high;
mov.b32 {low,high},%r340;
cvt.f32.f16 %f347, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r340;
cvt.f32.f16 %f348, high;}


fma.rn.ftz.f32 %f429, %f347, %f3, 0f00000000;
fma.rn.ftz.f32 %f430, %f348, %f4, %f429;

{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f349, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f350, high;}


fma.rn.ftz.f32 %f431, %f349, %f5, %f430;
fma.rn.ftz.f32 %f432, %f350, %f6, %f431;

{.reg .f16 low,high;
mov.b32 {low,high},%r342;
cvt.f32.f16 %f351, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r342;
cvt.f32.f16 %f352, high;}


fma.rn.ftz.f32 %f433, %f351, %f7, %f432;
fma.rn.ftz.f32 %f434, %f352, %f8, %f433;

{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f353, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f354, high;}


fma.rn.ftz.f32 %f435, %f353, %f9, %f434;
fma.rn.ftz.f32 %f436, %f354, %f10, %f435;
mov.b32 %r344, %f436;
shfl.sync.bfly.b32 %r345|%p47, %r344, %r323, %r322, %r324;
mov.b32 %f437, %r345;
add.ftz.f32 %f438, %f436, %f437;
mov.b32 %r346, %f438;
shfl.sync.bfly.b32 %r347|%p48, %r346, %r320, %r322, %r324;
mov.b32 %f439, %r347;
add.ftz.f32 %f440, %f438, %f439;
mov.b32 %r348, %f440;
shfl.sync.bfly.b32 %r349|%p49, %r348, %r319, %r322, %r324;
mov.b32 %f441, %r349;
add.ftz.f32 %f442, %f440, %f441;
add.ftz.f32 %f443, %f442, 0f3F316F00;
max.ftz.f32 %f444, %f427, %f443;
setp.eq.s32 %p50, %r9, 2;
selp.f32 %f445, %f442, %f428, %p50;
add.s64 %rd97, %rd138, %rd9;
add.s64 %rd98, %rd97, %rd91;
ld.global.nc.v4.u32 {%r350, %r351, %r352, %r353}, [%rd98];

{.reg .f16 low,high;
mov.b32 {low,high},%r350;
cvt.f32.f16 %f355, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r350;
cvt.f32.f16 %f356, high;}


fma.rn.ftz.f32 %f446, %f355, %f3, 0f00000000;
fma.rn.ftz.f32 %f447, %f356, %f4, %f446;

{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f357, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f358, high;}


fma.rn.ftz.f32 %f448, %f357, %f5, %f447;
fma.rn.ftz.f32 %f449, %f358, %f6, %f448;

{.reg .f16 low,high;
mov.b32 {low,high},%r352;
cvt.f32.f16 %f359, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r352;
cvt.f32.f16 %f360, high;}


fma.rn.ftz.f32 %f450, %f359, %f7, %f449;
fma.rn.ftz.f32 %f451, %f360, %f8, %f450;

{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f361, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f362, high;}


fma.rn.ftz.f32 %f452, %f361, %f9, %f451;
fma.rn.ftz.f32 %f453, %f362, %f10, %f452;
mov.b32 %r354, %f453;
shfl.sync.bfly.b32 %r355|%p51, %r354, %r323, %r322, %r324;
mov.b32 %f454, %r355;
add.ftz.f32 %f455, %f453, %f454;
mov.b32 %r356, %f455;
shfl.sync.bfly.b32 %r357|%p52, %r356, %r320, %r322, %r324;
mov.b32 %f456, %r357;
add.ftz.f32 %f457, %f455, %f456;
mov.b32 %r358, %f457;
shfl.sync.bfly.b32 %r359|%p53, %r358, %r319, %r322, %r324;
mov.b32 %f458, %r359;
add.ftz.f32 %f459, %f457, %f458;
add.ftz.f32 %f460, %f459, 0f3F316F00;
max.ftz.f32 %f461, %f444, %f460;
setp.eq.s32 %p54, %r9, 3;
selp.f32 %f462, %f459, %f445, %p54;
add.s64 %rd99, %rd138, %rd10;
add.s64 %rd100, %rd99, %rd91;
ld.global.nc.v4.u32 {%r360, %r361, %r362, %r363}, [%rd100];

{.reg .f16 low,high;
mov.b32 {low,high},%r360;
cvt.f32.f16 %f363, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r360;
cvt.f32.f16 %f364, high;}


fma.rn.ftz.f32 %f463, %f363, %f3, 0f00000000;
fma.rn.ftz.f32 %f464, %f364, %f4, %f463;

{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f365, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f366, high;}


fma.rn.ftz.f32 %f465, %f365, %f5, %f464;
fma.rn.ftz.f32 %f466, %f366, %f6, %f465;

{.reg .f16 low,high;
mov.b32 {low,high},%r362;
cvt.f32.f16 %f367, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r362;
cvt.f32.f16 %f368, high;}


fma.rn.ftz.f32 %f467, %f367, %f7, %f466;
fma.rn.ftz.f32 %f468, %f368, %f8, %f467;

{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f369, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f370, high;}


fma.rn.ftz.f32 %f469, %f369, %f9, %f468;
fma.rn.ftz.f32 %f470, %f370, %f10, %f469;
mov.b32 %r364, %f470;
shfl.sync.bfly.b32 %r365|%p55, %r364, %r323, %r322, %r324;
mov.b32 %f471, %r365;
add.ftz.f32 %f472, %f470, %f471;
mov.b32 %r366, %f472;
shfl.sync.bfly.b32 %r367|%p56, %r366, %r320, %r322, %r324;
mov.b32 %f473, %r367;
add.ftz.f32 %f474, %f472, %f473;
mov.b32 %r368, %f474;
shfl.sync.bfly.b32 %r369|%p57, %r368, %r319, %r322, %r324;
mov.b32 %f475, %r369;
add.ftz.f32 %f476, %f474, %f475;
add.ftz.f32 %f477, %f476, 0f3F316F00;
max.ftz.f32 %f478, %f461, %f477;
setp.eq.s32 %p58, %r9, 4;
selp.f32 %f479, %f476, %f462, %p58;
add.s64 %rd101, %rd138, %rd11;
add.s64 %rd102, %rd101, %rd91;
ld.global.nc.v4.u32 {%r370, %r371, %r372, %r373}, [%rd102];

{.reg .f16 low,high;
mov.b32 {low,high},%r370;
cvt.f32.f16 %f371, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r370;
cvt.f32.f16 %f372, high;}


fma.rn.ftz.f32 %f480, %f371, %f3, 0f00000000;
fma.rn.ftz.f32 %f481, %f372, %f4, %f480;

{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f373, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f374, high;}


fma.rn.ftz.f32 %f482, %f373, %f5, %f481;
fma.rn.ftz.f32 %f483, %f374, %f6, %f482;

{.reg .f16 low,high;
mov.b32 {low,high},%r372;
cvt.f32.f16 %f375, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r372;
cvt.f32.f16 %f376, high;}


fma.rn.ftz.f32 %f484, %f375, %f7, %f483;
fma.rn.ftz.f32 %f485, %f376, %f8, %f484;

{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f377, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f378, high;}


fma.rn.ftz.f32 %f486, %f377, %f9, %f485;
fma.rn.ftz.f32 %f487, %f378, %f10, %f486;
mov.b32 %r374, %f487;
shfl.sync.bfly.b32 %r375|%p59, %r374, %r323, %r322, %r324;
mov.b32 %f488, %r375;
add.ftz.f32 %f489, %f487, %f488;
mov.b32 %r376, %f489;
shfl.sync.bfly.b32 %r377|%p60, %r376, %r320, %r322, %r324;
mov.b32 %f490, %r377;
add.ftz.f32 %f491, %f489, %f490;
mov.b32 %r378, %f491;
shfl.sync.bfly.b32 %r379|%p61, %r378, %r319, %r322, %r324;
mov.b32 %f492, %r379;
add.ftz.f32 %f493, %f491, %f492;
add.ftz.f32 %f494, %f493, 0f3F316F00;
max.ftz.f32 %f495, %f478, %f494;
setp.eq.s32 %p62, %r9, 5;
selp.f32 %f496, %f493, %f479, %p62;
add.s64 %rd103, %rd138, %rd12;
add.s64 %rd104, %rd103, %rd91;
ld.global.nc.v4.u32 {%r380, %r381, %r382, %r383}, [%rd104];

{.reg .f16 low,high;
mov.b32 {low,high},%r380;
cvt.f32.f16 %f379, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r380;
cvt.f32.f16 %f380, high;}


fma.rn.ftz.f32 %f497, %f379, %f3, 0f00000000;
fma.rn.ftz.f32 %f498, %f380, %f4, %f497;

{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f381, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f382, high;}


fma.rn.ftz.f32 %f499, %f381, %f5, %f498;
fma.rn.ftz.f32 %f500, %f382, %f6, %f499;

{.reg .f16 low,high;
mov.b32 {low,high},%r382;
cvt.f32.f16 %f383, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r382;
cvt.f32.f16 %f384, high;}


fma.rn.ftz.f32 %f501, %f383, %f7, %f500;
fma.rn.ftz.f32 %f502, %f384, %f8, %f501;

{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f385, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f386, high;}


fma.rn.ftz.f32 %f503, %f385, %f9, %f502;
fma.rn.ftz.f32 %f504, %f386, %f10, %f503;
mov.b32 %r384, %f504;
shfl.sync.bfly.b32 %r385|%p63, %r384, %r323, %r322, %r324;
mov.b32 %f505, %r385;
add.ftz.f32 %f506, %f504, %f505;
mov.b32 %r386, %f506;
shfl.sync.bfly.b32 %r387|%p64, %r386, %r320, %r322, %r324;
mov.b32 %f507, %r387;
add.ftz.f32 %f508, %f506, %f507;
mov.b32 %r388, %f508;
shfl.sync.bfly.b32 %r389|%p65, %r388, %r319, %r322, %r324;
mov.b32 %f509, %r389;
add.ftz.f32 %f510, %f508, %f509;
add.ftz.f32 %f511, %f510, 0f3F316F00;
max.ftz.f32 %f512, %f495, %f511;
setp.eq.s32 %p66, %r9, 6;
selp.f32 %f513, %f510, %f496, %p66;
add.s64 %rd105, %rd138, %rd13;
add.s64 %rd106, %rd105, %rd91;
ld.global.nc.v4.u32 {%r390, %r391, %r392, %r393}, [%rd106];

{.reg .f16 low,high;
mov.b32 {low,high},%r390;
cvt.f32.f16 %f387, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r390;
cvt.f32.f16 %f388, high;}


fma.rn.ftz.f32 %f514, %f387, %f3, 0f00000000;
fma.rn.ftz.f32 %f515, %f388, %f4, %f514;

{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f389, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f390, high;}


fma.rn.ftz.f32 %f516, %f389, %f5, %f515;
fma.rn.ftz.f32 %f517, %f390, %f6, %f516;

{.reg .f16 low,high;
mov.b32 {low,high},%r392;
cvt.f32.f16 %f391, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r392;
cvt.f32.f16 %f392, high;}


fma.rn.ftz.f32 %f518, %f391, %f7, %f517;
fma.rn.ftz.f32 %f519, %f392, %f8, %f518;

{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f393, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f394, high;}


fma.rn.ftz.f32 %f520, %f393, %f9, %f519;
fma.rn.ftz.f32 %f521, %f394, %f10, %f520;
mov.b32 %r394, %f521;
shfl.sync.bfly.b32 %r395|%p67, %r394, %r323, %r322, %r324;
mov.b32 %f522, %r395;
add.ftz.f32 %f523, %f521, %f522;
mov.b32 %r396, %f523;
shfl.sync.bfly.b32 %r397|%p68, %r396, %r320, %r322, %r324;
mov.b32 %f524, %r397;
add.ftz.f32 %f525, %f523, %f524;
mov.b32 %r398, %f525;
shfl.sync.bfly.b32 %r399|%p69, %r398, %r319, %r322, %r324;
mov.b32 %f526, %r399;
add.ftz.f32 %f527, %f525, %f526;
add.ftz.f32 %f528, %f527, 0f3F316F00;
max.ftz.f32 %f763, %f512, %f528;
selp.f32 %f764, %f527, %f513, %p38;

$L__BB0_9:
mov.b32 %r464, %f763;
mov.u32 %r465, 31;
mov.u32 %r466, 8;
mov.u32 %r467, -1;
shfl.sync.bfly.b32 %r468|%p70, %r464, %r466, %r465, %r467;
mov.b32 %f593, %r468;
max.ftz.f32 %f594, %f763, %f593;
mov.b32 %r469, %f594;
mov.u32 %r470, 16;
shfl.sync.bfly.b32 %r471|%p71, %r469, %r470, %r465, %r467;
mov.b32 %f595, %r471;
max.ftz.f32 %f784, %f594, %f595;
sub.ftz.f32 %f596, %f762, %f784;
mul.ftz.f32 %f597, %f596, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f598, %f597;
sub.ftz.f32 %f599, %f764, %f784;
mul.ftz.f32 %f600, %f599, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f760, %f600;
st.shared.f32 [%r14], %f760;
bar.warp.sync -1;
ld.shared.f32 %f601, [%r15];
add.s64 %rd107, %rd139, %rd14;
add.s64 %rd109, %rd107, %rd108;
ld.global.nc.v4.u32 {%r472, %r473, %r474, %r475}, [%rd109];

{.reg .f16 low,high;
mov.b32 {low,high},%r472;
cvt.f32.f16 %f529, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r472;
cvt.f32.f16 %f530, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f531, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f532, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r474;
cvt.f32.f16 %f533, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r474;
cvt.f32.f16 %f534, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f535, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f536, high;}


mul.ftz.f32 %f602, %f601, %f529;
fma.rn.ftz.f32 %f603, %f598, %f768, %f602;
mul.ftz.f32 %f604, %f601, %f530;
fma.rn.ftz.f32 %f605, %f598, %f767, %f604;
mul.ftz.f32 %f606, %f601, %f531;
fma.rn.ftz.f32 %f607, %f598, %f766, %f606;
mul.ftz.f32 %f608, %f601, %f532;
fma.rn.ftz.f32 %f609, %f598, %f765, %f608;
mul.ftz.f32 %f610, %f601, %f533;
fma.rn.ftz.f32 %f611, %f598, %f769, %f610;
mul.ftz.f32 %f612, %f601, %f534;
fma.rn.ftz.f32 %f613, %f598, %f770, %f612;
mul.ftz.f32 %f614, %f601, %f535;
fma.rn.ftz.f32 %f615, %f598, %f771, %f614;
mul.ftz.f32 %f616, %f601, %f536;
fma.rn.ftz.f32 %f617, %f598, %f772, %f616;
ld.shared.f32 %f618, [%r15+16];
add.s64 %rd110, %rd139, %rd15;
add.s64 %rd111, %rd110, %rd108;
ld.global.nc.v4.u32 {%r476, %r477, %r478, %r479}, [%rd111];

{.reg .f16 low,high;
mov.b32 {low,high},%r476;
cvt.f32.f16 %f537, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r476;
cvt.f32.f16 %f538, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f539, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f540, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r478;
cvt.f32.f16 %f541, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r478;
cvt.f32.f16 %f542, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f543, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f544, high;}


fma.rn.ftz.f32 %f619, %f618, %f537, %f603;
fma.rn.ftz.f32 %f620, %f618, %f538, %f605;
fma.rn.ftz.f32 %f621, %f618, %f539, %f607;
fma.rn.ftz.f32 %f622, %f618, %f540, %f609;
fma.rn.ftz.f32 %f623, %f618, %f541, %f611;
fma.rn.ftz.f32 %f624, %f618, %f542, %f613;
fma.rn.ftz.f32 %f625, %f618, %f543, %f615;
fma.rn.ftz.f32 %f626, %f618, %f544, %f617;
ld.shared.f32 %f627, [%r15+32];
add.s64 %rd112, %rd139, %rd16;
add.s64 %rd113, %rd112, %rd108;
ld.global.nc.v4.u32 {%r480, %r481, %r482, %r483}, [%rd113];

{.reg .f16 low,high;
mov.b32 {low,high},%r480;
cvt.f32.f16 %f545, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r480;
cvt.f32.f16 %f546, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f547, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f548, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r482;
cvt.f32.f16 %f549, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r482;
cvt.f32.f16 %f550, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f551, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f552, high;}


fma.rn.ftz.f32 %f628, %f627, %f545, %f619;
fma.rn.ftz.f32 %f629, %f627, %f546, %f620;
fma.rn.ftz.f32 %f630, %f627, %f547, %f621;
fma.rn.ftz.f32 %f631, %f627, %f548, %f622;
fma.rn.ftz.f32 %f632, %f627, %f549, %f623;
fma.rn.ftz.f32 %f633, %f627, %f550, %f624;
fma.rn.ftz.f32 %f634, %f627, %f551, %f625;
fma.rn.ftz.f32 %f635, %f627, %f552, %f626;
ld.shared.f32 %f636, [%r15+48];
add.s64 %rd114, %rd139, %rd17;
add.s64 %rd115, %rd114, %rd108;
ld.global.nc.v4.u32 {%r484, %r485, %r486, %r487}, [%rd115];

{.reg .f16 low,high;
mov.b32 {low,high},%r484;
cvt.f32.f16 %f553, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r484;
cvt.f32.f16 %f554, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f555, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f556, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r486;
cvt.f32.f16 %f557, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r486;
cvt.f32.f16 %f558, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f559, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f560, high;}


fma.rn.ftz.f32 %f637, %f636, %f553, %f628;
fma.rn.ftz.f32 %f638, %f636, %f554, %f629;
fma.rn.ftz.f32 %f639, %f636, %f555, %f630;
fma.rn.ftz.f32 %f640, %f636, %f556, %f631;
fma.rn.ftz.f32 %f641, %f636, %f557, %f632;
fma.rn.ftz.f32 %f642, %f636, %f558, %f633;
fma.rn.ftz.f32 %f643, %f636, %f559, %f634;
fma.rn.ftz.f32 %f644, %f636, %f560, %f635;
ld.shared.f32 %f645, [%r15+64];
add.s64 %rd116, %rd139, %rd18;
add.s64 %rd117, %rd116, %rd108;
ld.global.nc.v4.u32 {%r488, %r489, %r490, %r491}, [%rd117];

{.reg .f16 low,high;
mov.b32 {low,high},%r488;
cvt.f32.f16 %f561, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r488;
cvt.f32.f16 %f562, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f563, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f564, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r490;
cvt.f32.f16 %f565, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r490;
cvt.f32.f16 %f566, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f567, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f568, high;}


fma.rn.ftz.f32 %f646, %f645, %f561, %f637;
fma.rn.ftz.f32 %f647, %f645, %f562, %f638;
fma.rn.ftz.f32 %f648, %f645, %f563, %f639;
fma.rn.ftz.f32 %f649, %f645, %f564, %f640;
fma.rn.ftz.f32 %f650, %f645, %f565, %f641;
fma.rn.ftz.f32 %f651, %f645, %f566, %f642;
fma.rn.ftz.f32 %f652, %f645, %f567, %f643;
fma.rn.ftz.f32 %f653, %f645, %f568, %f644;
ld.shared.f32 %f654, [%r15+80];
add.s64 %rd118, %rd139, %rd19;
add.s64 %rd119, %rd118, %rd108;
ld.global.nc.v4.u32 {%r492, %r493, %r494, %r495}, [%rd119];

{.reg .f16 low,high;
mov.b32 {low,high},%r492;
cvt.f32.f16 %f569, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r492;
cvt.f32.f16 %f570, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f571, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f572, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r494;
cvt.f32.f16 %f573, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r494;
cvt.f32.f16 %f574, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f575, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f576, high;}


fma.rn.ftz.f32 %f655, %f654, %f569, %f646;
fma.rn.ftz.f32 %f656, %f654, %f570, %f647;
fma.rn.ftz.f32 %f657, %f654, %f571, %f648;
fma.rn.ftz.f32 %f658, %f654, %f572, %f649;
fma.rn.ftz.f32 %f659, %f654, %f573, %f650;
fma.rn.ftz.f32 %f660, %f654, %f574, %f651;
fma.rn.ftz.f32 %f661, %f654, %f575, %f652;
fma.rn.ftz.f32 %f662, %f654, %f576, %f653;
ld.shared.f32 %f663, [%r15+96];
add.s64 %rd120, %rd139, %rd20;
add.s64 %rd121, %rd120, %rd108;
ld.global.nc.v4.u32 {%r496, %r497, %r498, %r499}, [%rd121];

{.reg .f16 low,high;
mov.b32 {low,high},%r496;
cvt.f32.f16 %f577, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r496;
cvt.f32.f16 %f578, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f579, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f580, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r498;
cvt.f32.f16 %f581, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r498;
cvt.f32.f16 %f582, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r499;
cvt.f32.f16 %f583, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r499;
cvt.f32.f16 %f584, high;}


fma.rn.ftz.f32 %f664, %f663, %f577, %f655;
fma.rn.ftz.f32 %f665, %f663, %f578, %f656;
fma.rn.ftz.f32 %f666, %f663, %f579, %f657;
fma.rn.ftz.f32 %f667, %f663, %f580, %f658;
fma.rn.ftz.f32 %f668, %f663, %f581, %f659;
fma.rn.ftz.f32 %f669, %f663, %f582, %f660;
fma.rn.ftz.f32 %f670, %f663, %f583, %f661;
fma.rn.ftz.f32 %f671, %f663, %f584, %f662;
ld.shared.f32 %f672, [%r15+112];
add.s64 %rd122, %rd139, %rd21;
add.s64 %rd123, %rd122, %rd108;
ld.global.nc.v4.u32 {%r500, %r501, %r502, %r503}, [%rd123];

{.reg .f16 low,high;
mov.b32 {low,high},%r500;
cvt.f32.f16 %f585, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r500;
cvt.f32.f16 %f586, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r501;
cvt.f32.f16 %f587, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r501;
cvt.f32.f16 %f588, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r502;
cvt.f32.f16 %f589, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r502;
cvt.f32.f16 %f590, high;}



{.reg .f16 low,high;
mov.b32 {low,high},%r503;
cvt.f32.f16 %f591, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r503;
cvt.f32.f16 %f592, high;}


fma.rn.ftz.f32 %f768, %f672, %f585, %f664;
fma.rn.ftz.f32 %f767, %f672, %f586, %f665;
fma.rn.ftz.f32 %f766, %f672, %f587, %f666;
fma.rn.ftz.f32 %f765, %f672, %f588, %f667;
fma.rn.ftz.f32 %f769, %f672, %f589, %f668;
fma.rn.ftz.f32 %f770, %f672, %f590, %f669;
fma.rn.ftz.f32 %f771, %f672, %f591, %f670;
fma.rn.ftz.f32 %f772, %f672, %f592, %f671;
fma.rn.ftz.f32 %f774, %f774, %f598, %f760;
cvt.u32.u64 %r504, %rd4;
add.s32 %r606, %r606, %r504;
add.s64 %rd138, %rd138, %rd2;
add.s64 %rd139, %rd139, %rd3;
shl.b64 %rd124, %rd4, 1;
add.s64 %rd140, %rd140, %rd124;
setp.lt.s32 %p72, %r606, %r605;
mov.f32 %f762, %f784;
@%p72 bra $L__BB0_6;

$L__BB0_10:
ld.param.u64 %rd134, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_4];
mov.u32 %r582, %ctaid.y;
setp.ne.s32 %p73, %r582, 0;
setp.eq.s64 %p74, %rd134, 0;
or.pred %p75, %p73, %p74;
@%p75 bra $L__BB0_15;

mov.u32 %r604, %tid.y;
ld.param.u64 %rd137, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_4];
cvta.to.global.u64 %rd125, %rd137;
mul.wide.s32 %rd126, %r3, 4;
add.s64 %rd127, %rd125, %rd126;
ld.global.nc.f32 %f49, [%rd127];
setp.gt.s32 %p76, %r604, 0;
@%p76 bra $L__BB0_15;

mov.u32 %r599, %tid.x;
max.ftz.f32 %f50, %f49, %f784;
setp.ne.s32 %p77, %r599, 0;
mov.f32 %f775, 0f00000000;
@%p77 bra $L__BB0_14;

sub.ftz.f32 %f674, %f49, %f50;
mul.ftz.f32 %f675, %f674, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f775, %f675;

$L__BB0_14:
sub.ftz.f32 %f676, %f784, %f50;
mul.ftz.f32 %f677, %f676, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f678, %f677;
mul.ftz.f32 %f768, %f678, %f768;
mul.ftz.f32 %f767, %f678, %f767;
mul.ftz.f32 %f766, %f678, %f766;
mul.ftz.f32 %f765, %f678, %f765;
mul.ftz.f32 %f769, %f678, %f769;
mul.ftz.f32 %f770, %f678, %f770;
mul.ftz.f32 %f771, %f678, %f771;
mul.ftz.f32 %f772, %f678, %f772;
fma.rn.ftz.f32 %f774, %f774, %f678, %f775;
mov.f32 %f784, %f50;

$L__BB0_15:
mov.u32 %r600, %tid.y;
mov.u32 %r584, %tid.x;
shl.b32 %r583, %r584, 2;
mov.u32 %r507, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_max_shared;
add.s32 %r18, %r507, %r583;
mov.u32 %r508, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_sum_shared;
add.s32 %r19, %r508, %r583;
setp.ne.s32 %p78, %r600, 0;
@%p78 bra $L__BB0_17;

mov.u32 %r509, -16777217;
st.shared.u32 [%r18], %r509;
mov.u32 %r510, 0;
st.shared.u32 [%r19], %r510;

$L__BB0_17:
mov.u32 %r585, %tid.x;
bar.sync 0;
setp.ne.s32 %p79, %r585, 0;
@%p79 bra $L__BB0_19;

mov.u32 %r603, %tid.y;
shl.b32 %r511, %r603, 2;
add.s32 %r513, %r507, %r511;
st.shared.f32 [%r513], %f784;

$L__BB0_19:
mov.u32 %r601, %tid.y;
shl.b32 %r590, %r7, 2;
mov.u32 %r589, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ;
mov.u32 %r588, %tid.x;
shl.b32 %r587, %r588, 2;
and.b32 %r586, %r587, 28;
bar.sync 0;
ld.shared.f32 %f679, [%r18];
mov.b32 %r514, %f679;
mov.u32 %r515, 31;
mov.u32 %r516, 16;
mov.u32 %r517, -1;
shfl.sync.bfly.b32 %r518|%p81, %r514, %r516, %r515, %r517;
mov.b32 %f680, %r518;
max.ftz.f32 %f681, %f679, %f680;
mov.b32 %r519, %f681;
mov.u32 %r520, 8;
shfl.sync.bfly.b32 %r521|%p82, %r519, %r520, %r515, %r517;
mov.b32 %f682, %r521;
max.ftz.f32 %f683, %f681, %f682;
mov.b32 %r522, %f683;
mov.u32 %r523, 4;
shfl.sync.bfly.b32 %r524|%p83, %r522, %r523, %r515, %r517;
mov.b32 %f684, %r524;
max.ftz.f32 %f685, %f683, %f684;
mov.b32 %r525, %f685;
mov.u32 %r526, 2;
shfl.sync.bfly.b32 %r527|%p84, %r525, %r526, %r515, %r517;
mov.b32 %f686, %r527;
max.ftz.f32 %f687, %f685, %f686;
mov.b32 %r528, %f687;
mov.u32 %r529, 1;
shfl.sync.bfly.b32 %r530|%p85, %r528, %r529, %r515, %r517;
mov.b32 %f688, %r530;
max.ftz.f32 %f72, %f687, %f688;
sub.ftz.f32 %f689, %f784, %f72;
mul.ftz.f32 %f690, %f689, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f691, %f690;
and.b32 %r532, %r587, 536870880;
shl.b32 %r533, %r601, 7;
add.s32 %r534, %r532, %r533;
or.b32 %r535, %r534, %r586;
shl.b32 %r536, %r535, 3;
add.s32 %r538, %r589, %r536;
mul.ftz.f32 %f692, %f691, %f767;
mul.ftz.f32 %f693, %f691, %f768;
st.shared.v2.f32 [%r538], {%f693, %f692};
mul.ftz.f32 %f694, %f691, %f765;
mul.ftz.f32 %f695, %f691, %f766;
st.shared.v2.f32 [%r538+8], {%f695, %f694};
mul.ftz.f32 %f696, %f691, %f772;
mul.ftz.f32 %f697, %f691, %f771;
mul.ftz.f32 %f698, %f691, %f770;
mul.ftz.f32 %f699, %f691, %f769;
st.shared.v4.f32 [%r538+16], {%f699, %f698, %f697, %f696};
mul.ftz.f32 %f700, %f774, %f691;
mov.b32 %r539, %f700;
shfl.sync.bfly.b32 %r540|%p86, %r539, %r516, %r515, %r517;
mov.b32 %f701, %r540;
add.ftz.f32 %f702, %f700, %f701;
mov.b32 %r541, %f702;
shfl.sync.bfly.b32 %r542|%p87, %r541, %r520, %r515, %r517;
mov.b32 %f703, %r542;
add.ftz.f32 %f704, %f702, %f703;
mov.b32 %r543, %f704;
shfl.sync.bfly.b32 %r544|%p88, %r543, %r523, %r515, %r517;
mov.b32 %f705, %r544;
add.ftz.f32 %f706, %f704, %f705;
mov.b32 %r545, %f706;
shfl.sync.bfly.b32 %r546|%p89, %r545, %r526, %r515, %r517;
mov.b32 %f707, %r546;
add.ftz.f32 %f708, %f706, %f707;
mov.b32 %r547, %f708;
shfl.sync.bfly.b32 %r548|%p90, %r547, %r529, %r515, %r517;
mov.b32 %f709, %r548;
add.ftz.f32 %f787, %f708, %f709;
@%p79 bra $L__BB0_21;

mov.u32 %r602, %tid.y;
shl.b32 %r549, %r602, 2;
add.s32 %r551, %r508, %r549;
st.shared.f32 [%r551], %f787;

$L__BB0_21:
bar.sync 0;
setp.lt.s32 %p91, %r8, 64;
@%p91 bra $L__BB0_22;
bra.uni $L__BB0_25;

$L__BB0_22:
ld.shared.f32 %f710, [%r19];
mov.b32 %r552, %f710;
mov.u32 %r553, 31;
mov.u32 %r554, 16;
mov.u32 %r555, -1;
shfl.sync.bfly.b32 %r556|%p92, %r552, %r554, %r553, %r555;
mov.b32 %f711, %r556;
add.ftz.f32 %f712, %f710, %f711;
mov.b32 %r557, %f712;
mov.u32 %r558, 8;
shfl.sync.bfly.b32 %r559|%p93, %r557, %r558, %r553, %r555;
mov.b32 %f713, %r559;
add.ftz.f32 %f714, %f712, %f713;
mov.b32 %r560, %f714;
mov.u32 %r561, 4;
shfl.sync.bfly.b32 %r562|%p94, %r560, %r561, %r553, %r555;
mov.b32 %f715, %r562;
add.ftz.f32 %f716, %f714, %f715;
mov.b32 %r563, %f716;
mov.u32 %r564, 2;
shfl.sync.bfly.b32 %r565|%p95, %r563, %r564, %r553, %r555;
mov.b32 %f717, %r565;
add.ftz.f32 %f718, %f716, %f717;
mov.b32 %r566, %f718;
mov.u32 %r567, 1;
shfl.sync.bfly.b32 %r568|%p96, %r566, %r567, %r553, %r555;
mov.b32 %f719, %r568;
add.ftz.f32 %f787, %f718, %f719;
ld.shared.f32 %f720, [%r14];
add.ftz.f32 %f721, %f720, 0f00000000;
ld.shared.f32 %f722, [%r14+256];
add.ftz.f32 %f723, %f721, %f722;
ld.shared.f32 %f724, [%r14+512];
add.ftz.f32 %f725, %f723, %f724;
ld.shared.f32 %f726, [%r14+768];
add.ftz.f32 %f727, %f725, %f726;
ld.shared.f32 %f728, [%r14+1024];
add.ftz.f32 %f729, %f727, %f728;
ld.shared.f32 %f730, [%r14+1280];
add.ftz.f32 %f731, %f729, %f730;
ld.shared.f32 %f732, [%r14+1536];
add.ftz.f32 %f733, %f731, %f732;
ld.shared.f32 %f734, [%r14+1792];
add.ftz.f32 %f735, %f733, %f734;
ld.shared.f32 %f736, [%r14+2048];
add.ftz.f32 %f737, %f735, %f736;
ld.shared.f32 %f738, [%r14+2304];
add.ftz.f32 %f739, %f737, %f738;
ld.shared.f32 %f740, [%r14+2560];
add.ftz.f32 %f741, %f739, %f740;
ld.shared.f32 %f742, [%r14+2816];
add.ftz.f32 %f743, %f741, %f742;
ld.shared.f32 %f744, [%r14+3072];
add.ftz.f32 %f745, %f743, %f744;
ld.shared.f32 %f746, [%r14+3328];
add.ftz.f32 %f747, %f745, %f746;
ld.shared.f32 %f748, [%r14+3584];
add.ftz.f32 %f749, %f747, %f748;
ld.shared.f32 %f750, [%r14+3840];
add.ftz.f32 %f786, %f749, %f750;
mov.u32 %r20, %nctaid.y;
setp.ne.s32 %p97, %r20, 1;
@%p97 bra $L__BB0_24;

div.approx.ftz.f32 %f786, %f786, %f787;

$L__BB0_24:
ld.param.u64 %rd136, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_6];
ld.param.u32 %r598, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_15+8];
mov.u32 %r597, %ctaid.y;
ld.param.u32 %r596, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_16];
mov.u32 %r595, %ctaid.x;
mad.lo.s32 %r570, %r2, %r598, %r595;
mad.lo.s32 %r571, %r570, %r596, %r3;
mad.lo.s32 %r573, %r571, %r20, %r597;
shl.b32 %r574, %r573, 6;
add.s32 %r575, %r574, %r8;
cvta.to.global.u64 %rd128, %rd136;
mul.wide.u32 %rd129, %r575, 4;
add.s64 %rd130, %rd128, %rd129;
st.global.f32 [%rd130], %f786;

$L__BB0_25:
mov.u32 %r21, %nctaid.y;
setp.eq.s32 %p98, %r21, 1;
setp.gt.s32 %p99, %r8, 0;
or.pred %p100, %p98, %p99;
@%p100 bra $L__BB0_27;

ld.param.u64 %rd135, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_7];
ld.param.u32 %r594, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_15+8];
mov.u32 %r593, %ctaid.y;
ld.param.u32 %r592, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_16];
mov.u32 %r591, %ctaid.x;
add.s32 %r577, %r8, %r591;
mad.lo.s32 %r578, %r2, %r594, %r577;
mad.lo.s32 %r579, %r578, %r592, %r3;
mad.lo.s32 %r581, %r579, %r21, %r593;
cvta.to.global.u64 %rd131, %rd135;
mul.wide.u32 %rd132, %r581, 8;
add.s64 %rd133, %rd131, %rd132;
st.global.v2.f32 [%rd133], {%f72, %f787};

$L__BB0_27:
ret;

}

.entry _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi(
.param .u64 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_0,
.param .u64 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_1,
.param .u64 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_2,
.param .u32 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_3
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .f32 %f<106>;
.reg .b32 %r<104>;
.reg .b64 %rd<47>;


ld.param.u64 %rd19, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_0];
ld.param.u64 %rd17, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_1];
ld.param.u64 %rd18, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_2];
ld.param.u32 %r51, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_3];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r52, %ctaid.z;
mov.u32 %r53, %nctaid.x;
mov.u32 %r54, %ctaid.x;
mad.lo.s32 %r55, %r52, %r53, %r54;
mov.u32 %r56, %nctaid.y;
mov.u32 %r57, %ctaid.y;
mad.lo.s32 %r1, %r55, %r56, %r57;
mul.lo.s32 %r2, %r1, %r51;
shl.b32 %r58, %r2, 6;
cvt.s64.s32 %rd2, %r58;
mov.u32 %r3, %tid.x;
shl.b32 %r4, %r51, 1;
setp.ge.s32 %p1, %r3, %r4;
@%p1 bra $L__BB3_7;

cvt.s64.s32 %rd3, %r2;
cvta.to.global.u64 %rd4, %rd17;
not.b32 %r59, %r3;
add.s32 %r5, %r4, %r59;
shr.u32 %r60, %r5, 6;
add.s32 %r61, %r60, 1;
and.b32 %r87, %r61, 3;
setp.eq.s32 %p2, %r87, 0;
mov.u32 %r88, %r3;
@%p2 bra $L__BB3_4;

shl.b32 %r62, %r3, 2;
mov.u32 %r63, meta;
add.s32 %r85, %r63, %r62;
shl.b64 %rd20, %rd3, 3;
add.s64 %rd21, %rd4, %rd20;
mul.wide.s32 %rd22, %r3, 4;
add.s64 %rd43, %rd21, %rd22;
mov.u32 %r88, %r3;

$L__BB3_3:
.pragma "nounroll";
ld.global.nc.f32 %f23, [%rd43];
st.shared.f32 [%r85], %f23;
add.s32 %r88, %r88, 64;
add.s32 %r85, %r85, 256;
add.s64 %rd43, %rd43, 256;
add.s32 %r87, %r87, -1;
setp.ne.s32 %p3, %r87, 0;
@%p3 bra $L__BB3_3;

$L__BB3_4:
setp.lt.u32 %p4, %r5, 192;
@%p4 bra $L__BB3_7;

shl.b32 %r64, %r88, 2;
mov.u32 %r65, meta;
add.s32 %r66, %r65, %r64;
add.s32 %r89, %r66, 512;
shl.b64 %rd23, %rd3, 3;
add.s64 %rd24, %rd4, %rd23;
mul.wide.s32 %rd25, %r88, 4;
add.s64 %rd26, %rd24, %rd25;
add.s64 %rd44, %rd26, 512;

$L__BB3_6:
ld.global.nc.f32 %f24, [%rd44+-512];
st.shared.f32 [%r89+-512], %f24;
ld.global.nc.f32 %f25, [%rd44+-256];
st.shared.f32 [%r89+-256], %f25;
ld.global.nc.f32 %f26, [%rd44];
st.shared.f32 [%r89], %f26;
ld.global.nc.f32 %f27, [%rd44+256];
st.shared.f32 [%r89+256], %f27;
add.s32 %r89, %r89, 1024;
add.s64 %rd44, %rd44, 1024;
add.s32 %r88, %r88, 256;
setp.lt.s32 %p5, %r88, %r4;
@%p5 bra $L__BB3_6;

$L__BB3_7:
bar.sync 0;
ld.shared.f32 %f95, [meta];
setp.lt.s32 %p6, %r51, 2;
@%p6 bra $L__BB3_14;

add.s32 %r68, %r51, -1;
and.b32 %r96, %r68, 3;
add.s32 %r69, %r51, -2;
setp.lt.u32 %p7, %r69, 3;
mov.u32 %r94, 1;
@%p7 bra $L__BB3_11;

sub.s32 %r91, %r51, %r96;
mov.u32 %r94, 1;
mov.u32 %r92, meta;

$L__BB3_10:
ld.shared.f32 %f29, [%r92+8];
max.ftz.f32 %f30, %f95, %f29;
ld.shared.f32 %f31, [%r92+16];
max.ftz.f32 %f32, %f30, %f31;
ld.shared.f32 %f33, [%r92+24];
max.ftz.f32 %f34, %f32, %f33;
add.s32 %r26, %r92, 32;
ld.shared.f32 %f35, [%r92+32];
max.ftz.f32 %f95, %f34, %f35;
add.s32 %r94, %r94, 4;
add.s32 %r91, %r91, -4;
setp.ne.s32 %p8, %r91, 1;
mov.u32 %r92, %r26;
@%p8 bra $L__BB3_10;

$L__BB3_11:
setp.eq.s32 %p9, %r96, 0;
@%p9 bra $L__BB3_14;

shl.b32 %r72, %r94, 3;
mov.u32 %r73, meta;
add.s32 %r95, %r73, %r72;

$L__BB3_13:
.pragma "nounroll";
ld.shared.f32 %f36, [%r95];
max.ftz.f32 %f95, %f95, %f36;
add.s32 %r95, %r95, 8;
add.s32 %r96, %r96, -1;
setp.ne.s32 %p10, %r96, 0;
@%p10 bra $L__BB3_13;

$L__BB3_14:
setp.lt.s32 %p11, %r51, 1;
mov.f32 %f104, 0f00000000;
mov.f32 %f105, %f104;
@%p11 bra $L__BB3_21;

add.s32 %r75, %r51, -1;
and.b32 %r103, %r51, 3;
setp.lt.u32 %p12, %r75, 3;
mov.f32 %f105, 0f00000000;
mov.u32 %r101, 0;
mov.f32 %f104, %f105;
@%p12 bra $L__BB3_18;

sub.s32 %r100, %r51, %r103;
add.s32 %r78, %r3, 128;
cvt.s64.s32 %rd27, %r78;
add.s64 %rd28, %rd2, %rd27;
shl.b64 %rd29, %rd28, 2;
add.s64 %rd45, %rd1, %rd29;
add.s32 %r98, %r3, 192;
mov.f32 %f105, 0f00000000;
mov.u32 %r101, 0;
mov.u32 %r97, meta;

$L__BB3_17:
ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r97];
sub.ftz.f32 %f52, %f44, %f95;
mul.ftz.f32 %f53, %f52, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f54, %f53;
add.s32 %r79, %r98, -192;
cvt.s64.s32 %rd30, %r79;
add.s64 %rd31, %rd30, %rd2;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f55, [%rd33];
fma.rn.ftz.f32 %f56, %f54, %f55, %f104;
fma.rn.ftz.f32 %f57, %f54, %f45, %f105;
sub.ftz.f32 %f58, %f46, %f95;
mul.ftz.f32 %f59, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f60, %f59;
ld.global.nc.f32 %f61, [%rd33+256];
fma.rn.ftz.f32 %f62, %f60, %f61, %f56;
fma.rn.ftz.f32 %f63, %f60, %f47, %f57;
ld.shared.v4.f32 {%f64, %f65, %f66, %f67}, [%r97+16];
sub.ftz.f32 %f72, %f64, %f95;
mul.ftz.f32 %f73, %f72, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f74, %f73;
ld.global.nc.f32 %f75, [%rd45];
fma.rn.ftz.f32 %f76, %f74, %f75, %f62;
fma.rn.ftz.f32 %f77, %f74, %f65, %f63;
sub.ftz.f32 %f78, %f66, %f95;
mul.ftz.f32 %f79, %f78, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f80, %f79;
ld.global.nc.f32 %f81, [%rd33+768];
fma.rn.ftz.f32 %f104, %f80, %f81, %f76;
fma.rn.ftz.f32 %f105, %f80, %f67, %f77;
add.s32 %r101, %r101, 4;
add.s64 %rd45, %rd45, 1024;
add.s32 %r98, %r98, 256;
add.s32 %r97, %r97, 32;
add.s32 %r100, %r100, -4;
setp.ne.s32 %p13, %r100, 0;
@%p13 bra $L__BB3_17;

$L__BB3_18:
setp.eq.s32 %p14, %r103, 0;
@%p14 bra $L__BB3_21;

shl.b32 %r80, %r101, 6;
add.s32 %r81, %r3, %r80;
cvt.s64.s32 %rd34, %r81;
add.s64 %rd35, %rd2, %rd34;
shl.b64 %rd36, %rd35, 2;
add.s64 %rd46, %rd1, %rd36;
shl.b32 %r82, %r101, 3;
mov.u32 %r83, meta;
add.s32 %r102, %r83, %r82;

$L__BB3_20:
.pragma "nounroll";
ld.shared.v2.f32 {%f82, %f83}, [%r102];
sub.ftz.f32 %f86, %f82, %f95;
mul.ftz.f32 %f87, %f86, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f88, %f87;
ld.global.nc.f32 %f89, [%rd46];
fma.rn.ftz.f32 %f104, %f88, %f89, %f104;
fma.rn.ftz.f32 %f105, %f88, %f83, %f105;
add.s64 %rd46, %rd46, 256;
add.s32 %r102, %r102, 8;
add.s32 %r103, %r103, -1;
setp.ne.s32 %p15, %r103, 0;
@%p15 bra $L__BB3_20;

$L__BB3_21:
cvt.s64.s32 %rd37, %r3;
shl.b32 %r84, %r1, 6;
cvt.s64.s32 %rd38, %r84;
add.s64 %rd39, %rd38, %rd37;
cvta.to.global.u64 %rd40, %rd18;
shl.b64 %rd41, %rd39, 2;
add.s64 %rd42, %rd40, %rd41;
div.approx.ftz.f32 %f90, %f104, %f105;
st.global.f32 [%rd42], %f90;
ret;

}
)PTX"
