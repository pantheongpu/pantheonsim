R"PTX(.version 9.0
.target sm_120
.address_size 64

.extern .shared .align 16 .b8 meta[];

.entry _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil(
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_0,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_1,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_2,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_3,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_4,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_5,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_6,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_7,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<76>;
.reg .b16 %rs<9>;
.reg .b32 %r<321>;
.reg .b32 %f<584>;
.reg .b64 %rd<102>;
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ[4096];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_max_shared[128];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_sum_shared[128];
ld.param.u64 %rd28, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_0];
ld.param.u32 %r1, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_15+8];
ld.param.u64 %rd29, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_1];
ld.param.u64 %rd33, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_2];
ld.param.u64 %rd30, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_3];
ld.param.u64 %rd31, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_4];
ld.param.u64 %rd32, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_5];
ld.param.u64 %rd34, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_6];
ld.param.u64 %rd35, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_7];
ld.param.f32 %f110, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_8];
ld.param.f32 %f114, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_9];
ld.param.f32 %f111, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_10];
ld.param.f32 %f112, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_11];
ld.param.u32 %r39, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_12];
ld.param.u32 %r40, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_16];
ld.param.u32 %r44, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_18];
ld.param.u32 %r45, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_19];
ld.param.u32 %r46, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_20];
ld.param.u32 %r319, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_22];
ld.param.u32 %r47, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_23];
ld.param.u32 %r42, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_25];
ld.param.u32 %r48, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_26];
ld.param.u64 %rd36, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_27];
ld.param.u32 %r43, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_28];
ld.param.u32 %r49, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_29];
ld.param.u64 %rd37, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_30];
ld.param.u32 %r50, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_33];
ld.param.u32 %r51, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_34];
ld.param.u64 %rd38, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil_param_36];
cvta.to.global.u64 %rd39, %rd30;
cvta.to.global.u64 %rd1, %rd33;
cvta.to.global.u64 %rd2, %rd34;
cvta.to.global.u64 %rd3, %rd35;
cvta.to.global.u64 %rd4, %rd31;
cvta.to.global.u64 %rd5, %rd32;
mov.u32 %r2, %ctaid.x;
mov.u32 %r52, %ctaid.z;
div.u32 %r3, %r52, %r40;
mul.lo.s32 %r53, %r3, %r40;
sub.s32 %r4, %r52, %r53;
div.s32 %r54, %r40, %r47;
mul.lo.s32 %r55, %r44, %r2;
mad.lo.s32 %r56, %r3, %r46, %r55;
mad.lo.s32 %r5, %r4, %r45, %r56;
cvt.u64.u32 %rd40, %r3;
mul.lo.s64 %rd6, %rd36, %rd40;
div.s32 %r57, %r4, %r54;
mul.lo.s32 %r58, %r57, %r48;
cvt.s64.s32 %rd7, %r58;
mul.lo.s64 %rd8, %rd37, %rd40;
mul.lo.s32 %r59, %r57, %r49;
cvt.s64.s32 %rd9, %r59;
rem.s32 %r60, %r3, %r50;
cvt.u64.u32 %rd41, %r60;
mul.lo.s32 %r61, %r51, %r2;
cvt.s64.s32 %rd42, %r61;
mad.lo.s64 %rd43, %rd38, %rd41, %rd42;
add.s64 %rd10, %rd39, %rd43;
setp.le.ftz.f32 %p1, %f114, 0f00000000;
mov.f32 %f541, 0f3F800000;
@%p1 bra $L__BB0_2;
setp.lt.u32 %p2, %r4, %r39;
selp.f32 %f115, %f111, %f112, %p2;
sub.s32 %r62, %r4, %r39;
shl.b32 %r63, %r62, 1;
selp.b32 %r64, %r4, %r63, %p2;
add.s32 %r65, %r64, 1;
cvt.rn.f32.s32 %f116, %r65;
lg2.approx.ftz.f32 %f117, %f115;
mul.ftz.f32 %f118, %f117, %f116;
ex2.approx.ftz.f32 %f541, %f118;
$L__BB0_2:
cvt.s64.s32 %rd44, %r5;
mov.u32 %r6, %tid.y;
shl.b32 %r7, %r6, 5;
mov.u32 %r8, %tid.x;
add.s32 %r9, %r7, %r8;
cvta.to.global.u64 %rd45, %rd28;
add.s64 %rd46, %rd45, %rd44;
shl.b32 %r10, %r8, 2;
and.b32 %r11, %r10, 28;
shl.b32 %r66, %r8, 5;
cvt.u64.u32 %rd47, %r66;
and.b64 %rd48, %rd47, 224;
add.s64 %rd49, %rd46, %rd48;
ld.global.nc.v4.f32 {%f119, %f120, %f121, %f122}, [%rd49];
ld.global.nc.v4.f32 {%f123, %f124, %f125, %f126}, [%rd49+16];
mul.ftz.f32 %f3, %f110, %f119;
mul.ftz.f32 %f4, %f110, %f120;
mul.ftz.f32 %f5, %f110, %f121;
mul.ftz.f32 %f6, %f110, %f122;
mul.ftz.f32 %f7, %f110, %f123;
mul.ftz.f32 %f8, %f110, %f124;
mul.ftz.f32 %f9, %f110, %f125;
mul.ftz.f32 %f10, %f110, %f126;
setp.eq.s64 %p3, %rd32, 0;
@%p3 bra $L__BB0_4;
mov.u32 %r67, %nctaid.x;
mad.lo.s32 %r68, %r3, %r67, %r2;
mul.wide.u32 %rd50, %r68, 4;
add.s64 %rd51, %rd5, %rd50;
ld.global.nc.u32 %r319, [%rd51];
$L__BB0_4:
mov.u32 %r14, %ctaid.y;
shl.b32 %r320, %r14, 7;
mul.lo.s32 %r69, %r42, %r320;
cvt.u64.u32 %rd52, %r69;
add.s64 %rd53, %rd6, %rd52;
add.s64 %rd54, %rd53, %rd7;
cvta.to.global.u64 %rd55, %rd29;
add.s64 %rd99, %rd55, %rd54;
mul.lo.s32 %r70, %r43, %r320;
cvt.u64.u32 %rd56, %r70;
add.s64 %rd57, %rd8, %rd56;
add.s64 %rd58, %rd57, %rd9;
add.s64 %rd100, %rd1, %rd58;
setp.ge.s32 %p4, %r320, %r319;
shl.b32 %r71, %r9, 2;
mov.u32 %r72, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ;
add.s32 %r16, %r72, %r71;
mov.f32 %f580, 0fFEFFFFFF;
mov.f32 %f561, 0f00000000;
mov.f32 %f562, %f561;
mov.f32 %f563, %f561;
mov.f32 %f564, %f561;
mov.f32 %f565, %f561;
mov.f32 %f566, %f561;
mov.f32 %f567, %f561;
mov.f32 %f568, %f561;
mov.f32 %f570, %f561;
@%p4 bra $L__BB0_23;
mov.u32 %r73, %nctaid.y;
shl.b32 %r17, %r73, 7;
and.b32 %r74, %r8, 120;
add.s32 %r18, %r7, %r74;
and.b32 %r19, %r8, 7;
shr.u32 %r75, %r8, 3;
add.s32 %r76, %r75, %r7;
shl.b32 %r77, %r8, 3;
and.b32 %r20, %r77, 56;
mul.lo.s32 %r21, %r42, %r17;
mul.lo.s32 %r22, %r43, %r17;
mul.lo.s32 %r23, %r18, %r42;
shl.b32 %r78, %r76, 2;
add.s32 %r24, %r72, %r78;
mul.lo.s32 %r25, %r76, %r43;
shl.b32 %r80, %r43, 2;
add.s32 %r26, %r25, %r80;
shl.b32 %r81, %r43, 3;
add.s32 %r27, %r81, %r25;
add.s32 %r28, %r27, %r80;
shl.b32 %r82, %r43, 4;
add.s32 %r29, %r82, %r25;
add.s32 %r30, %r29, %r80;
add.s32 %r31, %r81, %r29;
add.s32 %r32, %r31, %r80;
mul.wide.u32 %rd59, %r320, 2;
add.s64 %rd101, %rd10, %rd59;
mov.f32 %f552, 0fFEFFFFFF;
mov.f32 %f561, 0f00000000;
cvt.s64.s32 %rd60, %r23;
mul.wide.u32 %rd61, %r11, 4;
mul.wide.u32 %rd63, %r18, 2;
$L__BB0_6:
setp.eq.s64 %p5, %rd30, 0;
add.s64 %rd62, %rd99, %rd61;
add.s64 %rd17, %rd62, %rd60;
ld.global.nc.v4.u32 {%r84, %r86, %r88, %r90}, [%rd17];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f132, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f133, high;}
fma.rn.ftz.f32 %f140, %f132, %f3, 0f00000000;
fma.rn.ftz.f32 %f141, %f133, %f4, %f140;
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f135, high;}
fma.rn.ftz.f32 %f142, %f134, %f5, %f141;
fma.rn.ftz.f32 %f143, %f135, %f6, %f142;
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f137, high;}
fma.rn.ftz.f32 %f144, %f136, %f7, %f143;
fma.rn.ftz.f32 %f145, %f137, %f8, %f144;
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f139, high;}
fma.rn.ftz.f32 %f146, %f138, %f9, %f145;
fma.rn.ftz.f32 %f147, %f139, %f10, %f146;
mov.b32 %r91, %f147;
shfl.sync.bfly.b32	%r92|%p6, %r91, 4, 6175, -1;
mov.b32 %f148, %r92;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r93, %f149;
shfl.sync.bfly.b32	%r94|%p7, %r93, 2, 6175, -1;
mov.b32 %f150, %r94;
add.ftz.f32 %f151, %f149, %f150;
mov.b32 %r95, %f151;
shfl.sync.bfly.b32	%r96|%p8, %r95, 1, 6175, -1;
mov.b32 %f152, %r96;
add.ftz.f32 %f553, %f151, %f152;
add.s64 %rd18, %rd101, %rd63;
@%p5 bra $L__BB0_8;
ld.global.nc.u16 %rs1, [%rd18];
{ cvt.f32.f16 %f153, %rs1;}
fma.rn.ftz.f32 %f553, %f541, %f153, %f553;
$L__BB0_8:
setp.eq.s64 %p9, %rd30, 0;
cvt.s64.s32 %rd64, %r42;
add.s64 %rd19, %rd17, %rd64;
ld.global.nc.v4.u32 {%r98, %r100, %r102, %r104}, [%rd19];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f154, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f155, high;}
fma.rn.ftz.f32 %f162, %f154, %f3, 0f00000000;
fma.rn.ftz.f32 %f163, %f155, %f4, %f162;
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f156, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f157, high;}
fma.rn.ftz.f32 %f164, %f156, %f5, %f163;
fma.rn.ftz.f32 %f165, %f157, %f6, %f164;
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f158, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f159, high;}
fma.rn.ftz.f32 %f166, %f158, %f7, %f165;
fma.rn.ftz.f32 %f167, %f159, %f8, %f166;
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f160, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f161, high;}
fma.rn.ftz.f32 %f168, %f160, %f9, %f167;
fma.rn.ftz.f32 %f169, %f161, %f10, %f168;
mov.b32 %r105, %f169;
shfl.sync.bfly.b32	%r106|%p10, %r105, 4, 6175, -1;
mov.b32 %f170, %r106;
add.ftz.f32 %f171, %f169, %f170;
mov.b32 %r107, %f171;
shfl.sync.bfly.b32	%r108|%p11, %r107, 2, 6175, -1;
mov.b32 %f172, %r108;
add.ftz.f32 %f173, %f171, %f172;
mov.b32 %r109, %f173;
shfl.sync.bfly.b32	%r110|%p12, %r109, 1, 6175, -1;
mov.b32 %f174, %r110;
add.ftz.f32 %f554, %f173, %f174;
@%p9 bra $L__BB0_10;
ld.global.nc.u16 %rs2, [%rd18+2];
{ cvt.f32.f16 %f175, %rs2;}
fma.rn.ftz.f32 %f554, %f541, %f175, %f554;
$L__BB0_10:
setp.eq.s32 %p13, %r19, 1;
setp.eq.s64 %p14, %rd30, 0;
add.ftz.f32 %f184, %f554, 0f3F316F00;
add.ftz.f32 %f185, %f553, 0f3F316F00;
max.ftz.f32 %f186, %f552, %f185;
max.ftz.f32 %f28, %f186, %f184;
setp.eq.s32 %p15, %r19, 0;
selp.f32 %f187, %f553, %f550, %p15;
selp.f32 %f29, %f554, %f187, %p13;
add.s64 %rd20, %rd19, %rd64;
ld.global.nc.v4.u32 {%r112, %r114, %r116, %r118}, [%rd20];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f176, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f177, high;}
fma.rn.ftz.f32 %f188, %f176, %f3, 0f00000000;
fma.rn.ftz.f32 %f189, %f177, %f4, %f188;
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f178, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f179, high;}
fma.rn.ftz.f32 %f190, %f178, %f5, %f189;
fma.rn.ftz.f32 %f191, %f179, %f6, %f190;
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f180, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f181, high;}
fma.rn.ftz.f32 %f192, %f180, %f7, %f191;
fma.rn.ftz.f32 %f193, %f181, %f8, %f192;
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f182, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f183, high;}
fma.rn.ftz.f32 %f194, %f182, %f9, %f193;
fma.rn.ftz.f32 %f195, %f183, %f10, %f194;
mov.b32 %r119, %f195;
shfl.sync.bfly.b32	%r120|%p16, %r119, 4, 6175, -1;
mov.b32 %f196, %r120;
add.ftz.f32 %f197, %f195, %f196;
mov.b32 %r121, %f197;
shfl.sync.bfly.b32	%r122|%p17, %r121, 2, 6175, -1;
mov.b32 %f198, %r122;
add.ftz.f32 %f199, %f197, %f198;
mov.b32 %r123, %f199;
shfl.sync.bfly.b32	%r124|%p18, %r123, 1, 6175, -1;
mov.b32 %f200, %r124;
add.ftz.f32 %f555, %f199, %f200;
@%p14 bra $L__BB0_12;
ld.global.nc.u16 %rs3, [%rd18+4];
{ cvt.f32.f16 %f201, %rs3;}
fma.rn.ftz.f32 %f555, %f541, %f201, %f555;
$L__BB0_12:
setp.eq.s32 %p19, %r19, 2;
setp.eq.s64 %p20, %rd30, 0;
add.ftz.f32 %f210, %f555, 0f3F316F00;
max.ftz.f32 %f33, %f28, %f210;
selp.f32 %f34, %f555, %f29, %p19;
add.s64 %rd21, %rd20, %rd64;
ld.global.nc.v4.u32 {%r126, %r128, %r130, %r132}, [%rd21];
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f203, high;}
fma.rn.ftz.f32 %f211, %f202, %f3, 0f00000000;
fma.rn.ftz.f32 %f212, %f203, %f4, %f211;
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f205, high;}
fma.rn.ftz.f32 %f213, %f204, %f5, %f212;
fma.rn.ftz.f32 %f214, %f205, %f6, %f213;
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f207, high;}
fma.rn.ftz.f32 %f215, %f206, %f7, %f214;
fma.rn.ftz.f32 %f216, %f207, %f8, %f215;
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f209, high;}
fma.rn.ftz.f32 %f217, %f208, %f9, %f216;
fma.rn.ftz.f32 %f218, %f209, %f10, %f217;
mov.b32 %r133, %f218;
shfl.sync.bfly.b32	%r134|%p21, %r133, 4, 6175, -1;
mov.b32 %f219, %r134;
add.ftz.f32 %f220, %f218, %f219;
mov.b32 %r135, %f220;
shfl.sync.bfly.b32	%r136|%p22, %r135, 2, 6175, -1;
mov.b32 %f221, %r136;
add.ftz.f32 %f222, %f220, %f221;
mov.b32 %r137, %f222;
shfl.sync.bfly.b32	%r138|%p23, %r137, 1, 6175, -1;
mov.b32 %f223, %r138;
add.ftz.f32 %f556, %f222, %f223;
@%p20 bra $L__BB0_14;
ld.global.nc.u16 %rs4, [%rd18+6];
{ cvt.f32.f16 %f224, %rs4;}
fma.rn.ftz.f32 %f556, %f541, %f224, %f556;
$L__BB0_14:
setp.eq.s32 %p24, %r19, 3;
setp.eq.s64 %p25, %rd30, 0;
add.ftz.f32 %f233, %f556, 0f3F316F00;
max.ftz.f32 %f38, %f33, %f233;
selp.f32 %f39, %f556, %f34, %p24;
add.s64 %rd22, %rd21, %rd64;
ld.global.nc.v4.u32 {%r140, %r142, %r144, %r146}, [%rd22];
{.reg .f16 low,high;
mov.b32 {low,high},%r140;
cvt.f32.f16 %f225, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r140;
cvt.f32.f16 %f226, high;}
fma.rn.ftz.f32 %f234, %f225, %f3, 0f00000000;
fma.rn.ftz.f32 %f235, %f226, %f4, %f234;
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f227, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f228, high;}
fma.rn.ftz.f32 %f236, %f227, %f5, %f235;
fma.rn.ftz.f32 %f237, %f228, %f6, %f236;
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f229, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f230, high;}
fma.rn.ftz.f32 %f238, %f229, %f7, %f237;
fma.rn.ftz.f32 %f239, %f230, %f8, %f238;
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f231, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f232, high;}
fma.rn.ftz.f32 %f240, %f231, %f9, %f239;
fma.rn.ftz.f32 %f241, %f232, %f10, %f240;
mov.b32 %r147, %f241;
shfl.sync.bfly.b32	%r148|%p26, %r147, 4, 6175, -1;
mov.b32 %f242, %r148;
add.ftz.f32 %f243, %f241, %f242;
mov.b32 %r149, %f243;
shfl.sync.bfly.b32	%r150|%p27, %r149, 2, 6175, -1;
mov.b32 %f244, %r150;
add.ftz.f32 %f245, %f243, %f244;
mov.b32 %r151, %f245;
shfl.sync.bfly.b32	%r152|%p28, %r151, 1, 6175, -1;
mov.b32 %f246, %r152;
add.ftz.f32 %f557, %f245, %f246;
@%p25 bra $L__BB0_16;
ld.global.nc.u16 %rs5, [%rd18+8];
{ cvt.f32.f16 %f247, %rs5;}
fma.rn.ftz.f32 %f557, %f541, %f247, %f557;
$L__BB0_16:
setp.eq.s32 %p29, %r19, 4;
setp.eq.s64 %p30, %rd30, 0;
add.ftz.f32 %f256, %f557, 0f3F316F00;
max.ftz.f32 %f43, %f38, %f256;
selp.f32 %f44, %f557, %f39, %p29;
add.s64 %rd23, %rd22, %rd64;
ld.global.nc.v4.u32 {%r154, %r156, %r158, %r160}, [%rd23];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f248, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f249, high;}
fma.rn.ftz.f32 %f257, %f248, %f3, 0f00000000;
fma.rn.ftz.f32 %f258, %f249, %f4, %f257;
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f250, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f251, high;}
fma.rn.ftz.f32 %f259, %f250, %f5, %f258;
fma.rn.ftz.f32 %f260, %f251, %f6, %f259;
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f252, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f253, high;}
fma.rn.ftz.f32 %f261, %f252, %f7, %f260;
fma.rn.ftz.f32 %f262, %f253, %f8, %f261;
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f254, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f255, high;}
fma.rn.ftz.f32 %f263, %f254, %f9, %f262;
fma.rn.ftz.f32 %f264, %f255, %f10, %f263;
mov.b32 %r161, %f264;
shfl.sync.bfly.b32	%r162|%p31, %r161, 4, 6175, -1;
mov.b32 %f265, %r162;
add.ftz.f32 %f266, %f264, %f265;
mov.b32 %r163, %f266;
shfl.sync.bfly.b32	%r164|%p32, %r163, 2, 6175, -1;
mov.b32 %f267, %r164;
add.ftz.f32 %f268, %f266, %f267;
mov.b32 %r165, %f268;
shfl.sync.bfly.b32	%r166|%p33, %r165, 1, 6175, -1;
mov.b32 %f269, %r166;
add.ftz.f32 %f558, %f268, %f269;
@%p30 bra $L__BB0_18;
ld.global.nc.u16 %rs6, [%rd18+10];
{ cvt.f32.f16 %f270, %rs6;}
fma.rn.ftz.f32 %f558, %f541, %f270, %f558;
$L__BB0_18:
setp.eq.s32 %p34, %r19, 5;
setp.eq.s64 %p35, %rd30, 0;
add.ftz.f32 %f279, %f558, 0f3F316F00;
max.ftz.f32 %f48, %f43, %f279;
selp.f32 %f49, %f558, %f44, %p34;
add.s64 %rd24, %rd23, %rd64;
ld.global.nc.v4.u32 {%r168, %r170, %r172, %r174}, [%rd24];
{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f271, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f272, high;}
fma.rn.ftz.f32 %f280, %f271, %f3, 0f00000000;
fma.rn.ftz.f32 %f281, %f272, %f4, %f280;
{.reg .f16 low,high;
mov.b32 {low,high},%r170;
cvt.f32.f16 %f273, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r170;
cvt.f32.f16 %f274, high;}
fma.rn.ftz.f32 %f282, %f273, %f5, %f281;
fma.rn.ftz.f32 %f283, %f274, %f6, %f282;
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f275, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f276, high;}
fma.rn.ftz.f32 %f284, %f275, %f7, %f283;
fma.rn.ftz.f32 %f285, %f276, %f8, %f284;
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f277, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f278, high;}
fma.rn.ftz.f32 %f286, %f277, %f9, %f285;
fma.rn.ftz.f32 %f287, %f278, %f10, %f286;
mov.b32 %r175, %f287;
shfl.sync.bfly.b32	%r176|%p36, %r175, 4, 6175, -1;
mov.b32 %f288, %r176;
add.ftz.f32 %f289, %f287, %f288;
mov.b32 %r177, %f289;
shfl.sync.bfly.b32	%r178|%p37, %r177, 2, 6175, -1;
mov.b32 %f290, %r178;
add.ftz.f32 %f291, %f289, %f290;
mov.b32 %r179, %f291;
shfl.sync.bfly.b32	%r180|%p38, %r179, 1, 6175, -1;
mov.b32 %f292, %r180;
add.ftz.f32 %f559, %f291, %f292;
@%p35 bra $L__BB0_20;
ld.global.nc.u16 %rs7, [%rd18+12];
{ cvt.f32.f16 %f293, %rs7;}
fma.rn.ftz.f32 %f559, %f541, %f293, %f559;
$L__BB0_20:
setp.eq.s32 %p39, %r19, 6;
setp.eq.s64 %p40, %rd30, 0;
add.ftz.f32 %f302, %f559, 0f3F316F00;
max.ftz.f32 %f53, %f48, %f302;
selp.f32 %f54, %f559, %f49, %p39;
add.s64 %rd71, %rd24, %rd64;
ld.global.nc.v4.u32 {%r182, %r184, %r186, %r188}, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r182;
cvt.f32.f16 %f294, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r182;
cvt.f32.f16 %f295, high;}
fma.rn.ftz.f32 %f303, %f294, %f3, 0f00000000;
fma.rn.ftz.f32 %f304, %f295, %f4, %f303;
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f296, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f297, high;}
fma.rn.ftz.f32 %f305, %f296, %f5, %f304;
fma.rn.ftz.f32 %f306, %f297, %f6, %f305;
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f298, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f299, high;}
fma.rn.ftz.f32 %f307, %f298, %f7, %f306;
fma.rn.ftz.f32 %f308, %f299, %f8, %f307;
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f300, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f301, high;}
fma.rn.ftz.f32 %f309, %f300, %f9, %f308;
fma.rn.ftz.f32 %f310, %f301, %f10, %f309;
mov.b32 %r189, %f310;
shfl.sync.bfly.b32	%r190|%p41, %r189, 4, 6175, -1;
mov.b32 %f311, %r190;
add.ftz.f32 %f312, %f310, %f311;
mov.b32 %r191, %f312;
shfl.sync.bfly.b32	%r192|%p42, %r191, 2, 6175, -1;
mov.b32 %f313, %r192;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r193, %f314;
shfl.sync.bfly.b32	%r194|%p43, %r193, 1, 6175, -1;
mov.b32 %f315, %r194;
add.ftz.f32 %f560, %f314, %f315;
@%p40 bra $L__BB0_22;
ld.global.nc.u16 %rs8, [%rd18+14];
{ cvt.f32.f16 %f316, %rs8;}
fma.rn.ftz.f32 %f560, %f541, %f316, %f560;
$L__BB0_22:
cvt.s64.s32 %rd72, %r32;
cvt.s64.s32 %rd73, %r31;
cvt.s64.s32 %rd74, %r30;
cvt.s64.s32 %rd75, %r29;
cvt.s64.s32 %rd76, %r28;
cvt.s64.s32 %rd77, %r27;
cvt.s64.s32 %rd78, %r26;
cvt.s64.s32 %rd79, %r25;
setp.eq.s32 %p44, %r19, 7;
cvt.u64.u32 %rd80, %r22;
cvt.u64.u32 %rd81, %r21;
add.ftz.f32 %f381, %f560, 0f3F316F00;
max.ftz.f32 %f382, %f53, %f381;
selp.f32 %f383, %f560, %f54, %p44;
mov.b32 %r259, %f382;
shfl.sync.bfly.b32	%r260|%p45, %r259, 8, 31, -1;
mov.b32 %f384, %r260;
max.ftz.f32 %f385, %f382, %f384;
mov.b32 %r261, %f385;
shfl.sync.bfly.b32	%r262|%p46, %r261, 16, 31, -1;
mov.b32 %f386, %r262;
max.ftz.f32 %f580, %f385, %f386;
sub.ftz.f32 %f387, %f552, %f580;
mul.ftz.f32 %f388, %f387, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f389, %f388;
sub.ftz.f32 %f390, %f383, %f580;
mul.ftz.f32 %f391, %f390, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f550, %f391;
fma.rn.ftz.f32 %f570, %f570, %f389, %f550;
st.shared.f32 [%r16], %f550;
bar.warp.sync -1;
mul.wide.u32 %rd82, %r20, 2;
add.s64 %rd83, %rd100, %rd82;
ld.shared.f32 %f392, [%r24];
add.s64 %rd84, %rd83, %rd79;
ld.global.nc.v4.u32 {%r196, %r198, %r200, %r202}, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r196;
cvt.f32.f16 %f317, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r196;
cvt.f32.f16 %f318, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r198;
cvt.f32.f16 %f319, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r198;
cvt.f32.f16 %f320, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r200;
cvt.f32.f16 %f321, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r200;
cvt.f32.f16 %f322, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r202;
cvt.f32.f16 %f323, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r202;
cvt.f32.f16 %f324, high;}
mul.ftz.f32 %f393, %f392, %f317;
fma.rn.ftz.f32 %f394, %f389, %f564, %f393;
mul.ftz.f32 %f395, %f392, %f318;
fma.rn.ftz.f32 %f396, %f389, %f563, %f395;
mul.ftz.f32 %f397, %f392, %f319;
fma.rn.ftz.f32 %f398, %f389, %f562, %f397;
mul.ftz.f32 %f399, %f392, %f320;
fma.rn.ftz.f32 %f400, %f389, %f561, %f399;
mul.ftz.f32 %f401, %f392, %f321;
fma.rn.ftz.f32 %f402, %f389, %f565, %f401;
mul.ftz.f32 %f403, %f392, %f322;
fma.rn.ftz.f32 %f404, %f389, %f566, %f403;
mul.ftz.f32 %f405, %f392, %f323;
fma.rn.ftz.f32 %f406, %f389, %f567, %f405;
mul.ftz.f32 %f407, %f392, %f324;
fma.rn.ftz.f32 %f408, %f389, %f568, %f407;
ld.shared.f32 %f409, [%r24+16];
add.s64 %rd85, %rd83, %rd78;
ld.global.nc.v4.u32 {%r204, %r206, %r208, %r210}, [%rd85];
{.reg .f16 low,high;
mov.b32 {low,high},%r204;
cvt.f32.f16 %f325, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r204;
cvt.f32.f16 %f326, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r206;
cvt.f32.f16 %f327, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r206;
cvt.f32.f16 %f328, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f329, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f330, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r210;
cvt.f32.f16 %f331, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r210;
cvt.f32.f16 %f332, high;}
fma.rn.ftz.f32 %f410, %f409, %f325, %f394;
fma.rn.ftz.f32 %f411, %f409, %f326, %f396;
fma.rn.ftz.f32 %f412, %f409, %f327, %f398;
fma.rn.ftz.f32 %f413, %f409, %f328, %f400;
fma.rn.ftz.f32 %f414, %f409, %f329, %f402;
fma.rn.ftz.f32 %f415, %f409, %f330, %f404;
fma.rn.ftz.f32 %f416, %f409, %f331, %f406;
fma.rn.ftz.f32 %f417, %f409, %f332, %f408;
ld.shared.f32 %f418, [%r24+32];
add.s64 %rd86, %rd83, %rd77;
ld.global.nc.v4.u32 {%r212, %r214, %r216, %r218}, [%rd86];
{.reg .f16 low,high;
mov.b32 {low,high},%r212;
cvt.f32.f16 %f333, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r212;
cvt.f32.f16 %f334, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f335, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f336, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r216;
cvt.f32.f16 %f337, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r216;
cvt.f32.f16 %f338, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r218;
cvt.f32.f16 %f339, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r218;
cvt.f32.f16 %f340, high;}
fma.rn.ftz.f32 %f419, %f418, %f333, %f410;
fma.rn.ftz.f32 %f420, %f418, %f334, %f411;
fma.rn.ftz.f32 %f421, %f418, %f335, %f412;
fma.rn.ftz.f32 %f422, %f418, %f336, %f413;
fma.rn.ftz.f32 %f423, %f418, %f337, %f414;
fma.rn.ftz.f32 %f424, %f418, %f338, %f415;
fma.rn.ftz.f32 %f425, %f418, %f339, %f416;
fma.rn.ftz.f32 %f426, %f418, %f340, %f417;
ld.shared.f32 %f427, [%r24+48];
add.s64 %rd87, %rd83, %rd76;
ld.global.nc.v4.u32 {%r220, %r222, %r224, %r226}, [%rd87];
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f341, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f342, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r222;
cvt.f32.f16 %f343, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r222;
cvt.f32.f16 %f344, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r224;
cvt.f32.f16 %f345, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r224;
cvt.f32.f16 %f346, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r226;
cvt.f32.f16 %f347, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r226;
cvt.f32.f16 %f348, high;}
fma.rn.ftz.f32 %f428, %f427, %f341, %f419;
fma.rn.ftz.f32 %f429, %f427, %f342, %f420;
fma.rn.ftz.f32 %f430, %f427, %f343, %f421;
fma.rn.ftz.f32 %f431, %f427, %f344, %f422;
fma.rn.ftz.f32 %f432, %f427, %f345, %f423;
fma.rn.ftz.f32 %f433, %f427, %f346, %f424;
fma.rn.ftz.f32 %f434, %f427, %f347, %f425;
fma.rn.ftz.f32 %f435, %f427, %f348, %f426;
ld.shared.f32 %f436, [%r24+64];
add.s64 %rd88, %rd83, %rd75;
ld.global.nc.v4.u32 {%r228, %r230, %r232, %r234}, [%rd88];
{.reg .f16 low,high;
mov.b32 {low,high},%r228;
cvt.f32.f16 %f349, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r228;
cvt.f32.f16 %f350, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r230;
cvt.f32.f16 %f351, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r230;
cvt.f32.f16 %f352, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f353, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f354, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f355, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f356, high;}
fma.rn.ftz.f32 %f437, %f436, %f349, %f428;
fma.rn.ftz.f32 %f438, %f436, %f350, %f429;
fma.rn.ftz.f32 %f439, %f436, %f351, %f430;
fma.rn.ftz.f32 %f440, %f436, %f352, %f431;
fma.rn.ftz.f32 %f441, %f436, %f353, %f432;
fma.rn.ftz.f32 %f442, %f436, %f354, %f433;
fma.rn.ftz.f32 %f443, %f436, %f355, %f434;
fma.rn.ftz.f32 %f444, %f436, %f356, %f435;
ld.shared.f32 %f445, [%r24+80];
add.s64 %rd89, %rd83, %rd74;
ld.global.nc.v4.u32 {%r236, %r238, %r240, %r242}, [%rd89];
{.reg .f16 low,high;
mov.b32 {low,high},%r236;
cvt.f32.f16 %f357, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r236;
cvt.f32.f16 %f358, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r238;
cvt.f32.f16 %f359, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r238;
cvt.f32.f16 %f360, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r240;
cvt.f32.f16 %f361, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r240;
cvt.f32.f16 %f362, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r242;
cvt.f32.f16 %f363, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r242;
cvt.f32.f16 %f364, high;}
fma.rn.ftz.f32 %f446, %f445, %f357, %f437;
fma.rn.ftz.f32 %f447, %f445, %f358, %f438;
fma.rn.ftz.f32 %f448, %f445, %f359, %f439;
fma.rn.ftz.f32 %f449, %f445, %f360, %f440;
fma.rn.ftz.f32 %f450, %f445, %f361, %f441;
fma.rn.ftz.f32 %f451, %f445, %f362, %f442;
fma.rn.ftz.f32 %f452, %f445, %f363, %f443;
fma.rn.ftz.f32 %f453, %f445, %f364, %f444;
ld.shared.f32 %f454, [%r24+96];
add.s64 %rd90, %rd83, %rd73;
ld.global.nc.v4.u32 {%r244, %r246, %r248, %r250}, [%rd90];
{.reg .f16 low,high;
mov.b32 {low,high},%r244;
cvt.f32.f16 %f365, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r244;
cvt.f32.f16 %f366, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r246;
cvt.f32.f16 %f367, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r246;
cvt.f32.f16 %f368, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r248;
cvt.f32.f16 %f369, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r248;
cvt.f32.f16 %f370, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r250;
cvt.f32.f16 %f371, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r250;
cvt.f32.f16 %f372, high;}
fma.rn.ftz.f32 %f455, %f454, %f365, %f446;
fma.rn.ftz.f32 %f456, %f454, %f366, %f447;
fma.rn.ftz.f32 %f457, %f454, %f367, %f448;
fma.rn.ftz.f32 %f458, %f454, %f368, %f449;
fma.rn.ftz.f32 %f459, %f454, %f369, %f450;
fma.rn.ftz.f32 %f460, %f454, %f370, %f451;
fma.rn.ftz.f32 %f461, %f454, %f371, %f452;
fma.rn.ftz.f32 %f462, %f454, %f372, %f453;
ld.shared.f32 %f463, [%r24+112];
add.s64 %rd91, %rd83, %rd72;
ld.global.nc.v4.u32 {%r252, %r254, %r256, %r258}, [%rd91];
{.reg .f16 low,high;
mov.b32 {low,high},%r252;
cvt.f32.f16 %f373, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r252;
cvt.f32.f16 %f374, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r254;
cvt.f32.f16 %f375, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r254;
cvt.f32.f16 %f376, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r256;
cvt.f32.f16 %f377, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r256;
cvt.f32.f16 %f378, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f379, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f380, high;}
fma.rn.ftz.f32 %f564, %f463, %f373, %f455;
fma.rn.ftz.f32 %f563, %f463, %f374, %f456;
fma.rn.ftz.f32 %f562, %f463, %f375, %f457;
fma.rn.ftz.f32 %f561, %f463, %f376, %f458;
fma.rn.ftz.f32 %f565, %f463, %f377, %f459;
fma.rn.ftz.f32 %f566, %f463, %f378, %f460;
fma.rn.ftz.f32 %f567, %f463, %f379, %f461;
fma.rn.ftz.f32 %f568, %f463, %f380, %f462;
add.s32 %r320, %r320, %r17;
add.s64 %rd99, %rd99, %rd81;
add.s64 %rd100, %rd100, %rd80;
mul.wide.u32 %rd92, %r17, 2;
add.s64 %rd101, %rd101, %rd92;
setp.lt.s32 %p47, %r320, %r319;
mov.f32 %f552, %f580;
@%p47 bra $L__BB0_6;
$L__BB0_23:
setp.eq.s64 %p48, %rd31, 0;
setp.ne.s32 %p49, %r14, 0;
or.pred %p50, %p49, %p48;
@%p50 bra $L__BB0_28;
mul.wide.s32 %rd93, %r4, 4;
add.s64 %rd94, %rd4, %rd93;
ld.global.nc.f32 %f79, [%rd94];
setp.ne.s32 %p51, %r6, 0;
@%p51 bra $L__BB0_28;
max.ftz.f32 %f80, %f79, %f580;
sub.ftz.f32 %f465, %f580, %f80;
mul.ftz.f32 %f81, %f465, 0f3FB8AA3B;
setp.ne.s32 %p52, %r8, 0;
mov.f32 %f571, 0f00000000;
@%p52 bra $L__BB0_27;
sub.ftz.f32 %f466, %f79, %f80;
mul.ftz.f32 %f467, %f466, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f571, %f467;
$L__BB0_27:
ex2.approx.ftz.f32 %f468, %f81;
fma.rn.ftz.f32 %f570, %f570, %f468, %f571;
mul.ftz.f32 %f564, %f468, %f564;
mul.ftz.f32 %f563, %f468, %f563;
mul.ftz.f32 %f562, %f468, %f562;
mul.ftz.f32 %f561, %f468, %f561;
mul.ftz.f32 %f565, %f468, %f565;
mul.ftz.f32 %f566, %f468, %f566;
mul.ftz.f32 %f567, %f468, %f567;
mul.ftz.f32 %f568, %f468, %f568;
mov.f32 %f580, %f80;
$L__BB0_28:
setp.ne.s32 %p53, %r6, 0;
mov.u32 %r264, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_max_shared;
add.s32 %r35, %r264, %r10;
mov.u32 %r265, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_sum_shared;
add.s32 %r36, %r265, %r10;
@%p53 bra $L__BB0_30;
mov.b32 %r266, -16777217;
st.shared.u32 [%r35], %r266;
mov.b32 %r267, 0;
st.shared.u32 [%r36], %r267;
$L__BB0_30:
bar.sync 0;
setp.ne.s32 %p54, %r8, 0;
@%p54 bra $L__BB0_32;
shl.b32 %r268, %r6, 2;
add.s32 %r270, %r264, %r268;
st.shared.f32 [%r270], %f580;
$L__BB0_32:
setp.ne.s32 %p55, %r8, 0;
bar.sync 0;
ld.shared.f32 %f469, [%r35];
mov.b32 %r271, %f469;
shfl.sync.bfly.b32	%r272|%p56, %r271, 16, 31, -1;
mov.b32 %f470, %r272;
max.ftz.f32 %f471, %f469, %f470;
mov.b32 %r273, %f471;
shfl.sync.bfly.b32	%r274|%p57, %r273, 8, 31, -1;
mov.b32 %f472, %r274;
max.ftz.f32 %f473, %f471, %f472;
mov.b32 %r275, %f473;
shfl.sync.bfly.b32	%r276|%p58, %r275, 4, 31, -1;
mov.b32 %f474, %r276;
max.ftz.f32 %f475, %f473, %f474;
mov.b32 %r277, %f475;
shfl.sync.bfly.b32	%r278|%p59, %r277, 2, 31, -1;
mov.b32 %f476, %r278;
max.ftz.f32 %f477, %f475, %f476;
mov.b32 %r279, %f477;
shfl.sync.bfly.b32	%r280|%p60, %r279, 1, 31, -1;
mov.b32 %f478, %r280;
max.ftz.f32 %f103, %f477, %f478;
sub.ftz.f32 %f479, %f580, %f103;
shl.b32 %r281, %r6, 7;
and.b32 %r282, %r10, 480;
add.s32 %r283, %r282, %r281;
mul.ftz.f32 %f480, %f479, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f481, %f480;
mul.ftz.f32 %f482, %f481, %f564;
mul.ftz.f32 %f483, %f481, %f563;
mul.ftz.f32 %f484, %f481, %f562;
mul.ftz.f32 %f485, %f481, %f561;
mul.ftz.f32 %f486, %f481, %f565;
mul.ftz.f32 %f487, %f481, %f566;
mul.ftz.f32 %f488, %f481, %f567;
mul.ftz.f32 %f489, %f481, %f568;
or.b32 %r284, %r283, %r11;
shl.b32 %r285, %r284, 3;
mov.u32 %r286, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE2KQ;
add.s32 %r287, %r286, %r285;
st.shared.v4.f32 [%r287], {%f482, %f483, %f484, %f485};
st.shared.v4.f32 [%r287+16], {%f486, %f487, %f488, %f489};
mul.ftz.f32 %f490, %f570, %f481;
mov.b32 %r288, %f490;
shfl.sync.bfly.b32	%r289|%p61, %r288, 16, 31, -1;
mov.b32 %f491, %r289;
add.ftz.f32 %f492, %f490, %f491;
mov.b32 %r290, %f492;
shfl.sync.bfly.b32	%r291|%p62, %r290, 8, 31, -1;
mov.b32 %f493, %r291;
add.ftz.f32 %f494, %f492, %f493;
mov.b32 %r292, %f494;
shfl.sync.bfly.b32	%r293|%p63, %r292, 4, 31, -1;
mov.b32 %f495, %r293;
add.ftz.f32 %f496, %f494, %f495;
mov.b32 %r294, %f496;
shfl.sync.bfly.b32	%r295|%p64, %r294, 2, 31, -1;
mov.b32 %f497, %r295;
add.ftz.f32 %f498, %f496, %f497;
mov.b32 %r296, %f498;
shfl.sync.bfly.b32	%r297|%p65, %r296, 1, 31, -1;
mov.b32 %f499, %r297;
add.ftz.f32 %f583, %f498, %f499;
@%p55 bra $L__BB0_34;
shl.b32 %r298, %r6, 2;
mov.u32 %r299, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiilE13KQ_sum_shared;
add.s32 %r300, %r299, %r298;
st.shared.f32 [%r300], %f583;
$L__BB0_34:
bar.sync 0;
setp.gt.u32 %p66, %r9, 63;
@%p66 bra $L__BB0_38;
ld.shared.f32 %f500, [%r36];
mov.b32 %r301, %f500;
shfl.sync.bfly.b32	%r302|%p67, %r301, 16, 31, -1;
mov.b32 %f501, %r302;
add.ftz.f32 %f502, %f500, %f501;
mov.b32 %r303, %f502;
shfl.sync.bfly.b32	%r304|%p68, %r303, 8, 31, -1;
mov.b32 %f503, %r304;
add.ftz.f32 %f504, %f502, %f503;
mov.b32 %r305, %f504;
shfl.sync.bfly.b32	%r306|%p69, %r305, 4, 31, -1;
mov.b32 %f505, %r306;
add.ftz.f32 %f506, %f504, %f505;
mov.b32 %r307, %f506;
shfl.sync.bfly.b32	%r308|%p70, %r307, 2, 31, -1;
mov.b32 %f507, %r308;
add.ftz.f32 %f508, %f506, %f507;
mov.b32 %r309, %f508;
shfl.sync.bfly.b32	%r310|%p71, %r309, 1, 31, -1;
mov.b32 %f509, %r310;
add.ftz.f32 %f583, %f508, %f509;
ld.shared.f32 %f510, [%r16];
add.ftz.f32 %f511, %f510, 0f00000000;
ld.shared.f32 %f512, [%r16+256];
add.ftz.f32 %f513, %f511, %f512;
ld.shared.f32 %f514, [%r16+512];
add.ftz.f32 %f515, %f513, %f514;
ld.shared.f32 %f516, [%r16+768];
add.ftz.f32 %f517, %f515, %f516;
ld.shared.f32 %f518, [%r16+1024];
add.ftz.f32 %f519, %f517, %f518;
ld.shared.f32 %f520, [%r16+1280];
add.ftz.f32 %f521, %f519, %f520;
ld.shared.f32 %f522, [%r16+1536];
add.ftz.f32 %f523, %f521, %f522;
ld.shared.f32 %f524, [%r16+1792];
add.ftz.f32 %f525, %f523, %f524;
ld.shared.f32 %f526, [%r16+2048];
add.ftz.f32 %f527, %f525, %f526;
ld.shared.f32 %f528, [%r16+2304];
add.ftz.f32 %f529, %f527, %f528;
ld.shared.f32 %f530, [%r16+2560];
add.ftz.f32 %f531, %f529, %f530;
ld.shared.f32 %f532, [%r16+2816];
add.ftz.f32 %f533, %f531, %f532;
ld.shared.f32 %f534, [%r16+3072];
add.ftz.f32 %f535, %f533, %f534;
ld.shared.f32 %f536, [%r16+3328];
add.ftz.f32 %f537, %f535, %f536;
ld.shared.f32 %f538, [%r16+3584];
add.ftz.f32 %f539, %f537, %f538;
ld.shared.f32 %f540, [%r16+3840];
add.ftz.f32 %f582, %f539, %f540;
mov.u32 %r37, %nctaid.y;
setp.ne.s32 %p72, %r37, 1;
@%p72 bra $L__BB0_37;
div.approx.ftz.f32 %f582, %f582, %f583;
$L__BB0_37:
mad.lo.s32 %r311, %r3, %r1, %r2;
mad.lo.s32 %r312, %r311, %r40, %r4;
mad.lo.s32 %r313, %r312, %r37, %r14;
shl.b32 %r314, %r313, 6;
add.s32 %r315, %r314, %r9;
mul.wide.u32 %rd95, %r315, 4;
add.s64 %rd96, %rd2, %rd95;
st.global.f32 [%rd96], %f582;
$L__BB0_38:
mov.u32 %r38, %nctaid.y;
setp.eq.s32 %p73, %r38, 1;
setp.ne.s32 %p74, %r9, 0;
or.pred %p75, %p73, %p74;
@%p75 bra $L__BB0_40;
mad.lo.s32 %r316, %r3, %r1, %r2;
mad.lo.s32 %r317, %r316, %r40, %r4;
mad.lo.s32 %r318, %r317, %r38, %r14;
mul.wide.u32 %rd97, %r318, 8;
add.s64 %rd98, %rd3, %rd97;
st.global.v2.f32 [%rd98], {%f103, %f583};
$L__BB0_40:
ret;
}

.entry _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi(
.param .u64 .ptr .align 1 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_0,
.param .u64 .ptr .align 1 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_1,
.param .u64 .ptr .align 1 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_2,
.param .u32 _Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_3
)
.maxntid 64
.minnctapersm 1
{
.reg .pred %p<24>;
.reg .b32 %r<132>;
.reg .b32 %f<259>;
.reg .b64 %rd<61>;
ld.param.u64 %rd14, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_0];
ld.param.u64 %rd15, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_1];
ld.param.u64 %rd13, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_2];
ld.param.u32 %r55, [_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi_param_3];
cvta.to.global.u64 %rd1, %rd15;
cvta.to.global.u64 %rd2, %rd14;
mov.u32 %r56, %nctaid.x;
mov.u32 %r57, %nctaid.y;
mov.u32 %r58, %ctaid.x;
mov.u32 %r59, %ctaid.y;
mov.u32 %r60, %ctaid.z;
mad.lo.s32 %r61, %r60, %r56, %r58;
mad.lo.s32 %r1, %r61, %r57, %r59;
mul.lo.s32 %r2, %r55, %r1;
shl.b32 %r62, %r2, 6;
cvt.s64.s32 %rd3, %r62;
mov.u32 %r3, %tid.x;
shl.b32 %r4, %r55, 1;
setp.ge.s32 %p1, %r3, %r4;
@%p1 bra $L__BB4_7;
not.b32 %r63, %r3;
add.s32 %r5, %r4, %r63;
and.b32 %r64, %r5, 192;
setp.eq.s32 %p2, %r64, 192;
mov.u32 %r118, %r3;
@%p2 bra $L__BB4_4;
shr.u32 %r65, %r5, 6;
add.s32 %r66, %r65, 1;
and.b32 %r67, %r66, 3;
shl.b32 %r68, %r3, 2;
mov.u32 %r69, meta;
add.s32 %r115, %r69, %r68;
mul.wide.s32 %rd16, %r2, 8;
mul.wide.u32 %rd17, %r3, 4;
add.s64 %rd18, %rd16, %rd17;
add.s64 %rd58, %rd1, %rd18;
neg.s32 %r114, %r67;
shl.b32 %r70, %r66, 6;
and.b32 %r71, %r70, 192;
or.b32 %r118, %r3, %r71;
$L__BB4_3:
.pragma "nounroll";
ld.global.nc.f32 %f39, [%rd58];
st.shared.f32 [%r115], %f39;
add.s32 %r115, %r115, 256;
add.s64 %rd58, %rd58, 256;
add.s32 %r114, %r114, 1;
setp.ne.s32 %p3, %r114, 0;
@%p3 bra $L__BB4_3;
$L__BB4_4:
setp.lt.u32 %p4, %r5, 192;
@%p4 bra $L__BB4_7;
mul.wide.s32 %rd19, %r2, 8;
mul.wide.u32 %rd20, %r118, 4;
add.s64 %rd21, %rd19, %rd20;
add.s64 %rd22, %rd21, %rd1;
add.s64 %rd59, %rd22, 512;
shl.b32 %r72, %r118, 2;
mov.u32 %r73, meta;
add.s32 %r74, %r72, %r73;
add.s32 %r117, %r74, 512;
$L__BB4_6:
ld.global.nc.f32 %f40, [%rd59+-512];
st.shared.f32 [%r117+-512], %f40;
ld.global.nc.f32 %f41, [%rd59+-256];
st.shared.f32 [%r117+-256], %f41;
ld.global.nc.f32 %f42, [%rd59];
st.shared.f32 [%r117], %f42;
ld.global.nc.f32 %f43, [%rd59+256];
st.shared.f32 [%r117+256], %f43;
add.s32 %r118, %r118, 256;
add.s64 %rd59, %rd59, 1024;
add.s32 %r117, %r117, 1024;
setp.lt.s32 %p5, %r118, %r4;
@%p5 bra $L__BB4_6;
$L__BB4_7:
bar.sync 0;
ld.shared.f32 %f241, [meta];
setp.lt.s32 %p6, %r55, 2;
@%p6 bra $L__BB4_21;
add.s32 %r19, %r55, -1;
add.s32 %r76, %r55, -2;
and.b32 %r20, %r19, 15;
setp.lt.u32 %p7, %r76, 15;
mov.b32 %r120, 1;
@%p7 bra $L__BB4_12;
mov.u32 %r79, meta;
add.s32 %r124, %r79, 64;
and.b32 %r80, %r19, -16;
neg.s32 %r126, %r80;
mov.b32 %r125, 0;
$L__BB4_10:
.pragma "nounroll";
ld.shared.f32 %f45, [%r124+-56];
max.ftz.f32 %f46, %f241, %f45;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f47, %f48, %f49, %f50}, [%r124+-48];
max.ftz.f32 %f51, %f46, %f47;
max.ftz.f32 %f52, %f51, %f49;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f53, %f54, %f55, %f56}, [%r124+-32];
max.ftz.f32 %f57, %f52, %f53;
max.ftz.f32 %f58, %f57, %f55;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f59, %f60, %f61, %f62}, [%r124+-16];
max.ftz.f32 %f63, %f58, %f59;
max.ftz.f32 %f64, %f63, %f61;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f65, %f66, %f67, %f68}, [%r124];
max.ftz.f32 %f69, %f64, %f65;
max.ftz.f32 %f70, %f69, %f67;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f71, %f72, %f73, %f74}, [%r124+16];
max.ftz.f32 %f75, %f70, %f71;
max.ftz.f32 %f76, %f75, %f73;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f77, %f78, %f79, %f80}, [%r124+32];
max.ftz.f32 %f81, %f76, %f77;
max.ftz.f32 %f82, %f81, %f79;
.pragma "used_bytes_mask 3855";
ld.shared.v4.f32 {%f83, %f84, %f85, %f86}, [%r124+48];
max.ftz.f32 %f87, %f82, %f83;
max.ftz.f32 %f88, %f87, %f85;
ld.shared.f32 %f89, [%r124+64];
max.ftz.f32 %f241, %f88, %f89;
add.s32 %r126, %r126, 16;
add.s32 %r125, %r125, 16;
add.s32 %r124, %r124, 128;
setp.eq.s32 %p8, %r126, 0;
@%p8 bra $L__BB4_11;
bra.uni $L__BB4_10;
$L__BB4_11:
add.s32 %r120, %r125, 1;
$L__BB4_12:
setp.eq.s32 %p9, %r20, 0;
@%p9 bra $L__BB4_21;
and.b32 %r24, %r19, 7;
setp.lt.u32 %p10, %r20, 8;
@%p10 bra $L__BB4_15;
shl.b32 %r81, %r120, 3;
mov.u32 %r82, meta;
add.s32 %r83, %r82, %r81;
ld.shared.f32 %f91, [%r83];
max.ftz.f32 %f92, %f241, %f91;
ld.shared.f32 %f93, [%r83+8];
max.ftz.f32 %f94, %f92, %f93;
ld.shared.f32 %f95, [%r83+16];
max.ftz.f32 %f96, %f94, %f95;
ld.shared.f32 %f97, [%r83+24];
max.ftz.f32 %f98, %f96, %f97;
ld.shared.f32 %f99, [%r83+32];
max.ftz.f32 %f100, %f98, %f99;
ld.shared.f32 %f101, [%r83+40];
max.ftz.f32 %f102, %f100, %f101;
ld.shared.f32 %f103, [%r83+48];
max.ftz.f32 %f104, %f102, %f103;
ld.shared.f32 %f105, [%r83+56];
max.ftz.f32 %f241, %f104, %f105;
add.s32 %r120, %r120, 8;
$L__BB4_15:
setp.eq.s32 %p11, %r24, 0;
@%p11 bra $L__BB4_21;
and.b32 %r27, %r19, 3;
setp.lt.u32 %p12, %r24, 4;
@%p12 bra $L__BB4_18;
shl.b32 %r84, %r120, 3;
mov.u32 %r85, meta;
add.s32 %r86, %r85, %r84;
ld.shared.f32 %f107, [%r86];
max.ftz.f32 %f108, %f241, %f107;
ld.shared.f32 %f109, [%r86+8];
max.ftz.f32 %f110, %f108, %f109;
ld.shared.f32 %f111, [%r86+16];
max.ftz.f32 %f112, %f110, %f111;
ld.shared.f32 %f113, [%r86+24];
max.ftz.f32 %f241, %f112, %f113;
add.s32 %r120, %r120, 4;
$L__BB4_18:
setp.eq.s32 %p13, %r27, 0;
@%p13 bra $L__BB4_21;
shl.b32 %r87, %r120, 3;
mov.u32 %r88, meta;
add.s32 %r123, %r88, %r87;
neg.s32 %r122, %r27;
$L__BB4_20:
.pragma "nounroll";
ld.shared.f32 %f114, [%r123];
max.ftz.f32 %f241, %f241, %f114;
add.s32 %r123, %r123, 8;
add.s32 %r122, %r122, 1;
setp.ne.s32 %p14, %r122, 0;
@%p14 bra $L__BB4_20;
$L__BB4_21:
setp.lt.s32 %p15, %r55, 1;
mov.f32 %f257, 0f00000000;
mov.f32 %f258, %f257;
@%p15 bra $L__BB4_33;
and.b32 %r36, %r55, 7;
setp.lt.u32 %p16, %r55, 8;
mov.f32 %f258, 0f00000000;
mov.b32 %r129, 0;
mov.f32 %f257, %f258;
@%p16 bra $L__BB4_25;
and.b32 %r129, %r55, 2147483640;
neg.s32 %r128, %r129;
cvt.u64.u32 %rd23, %r3;
add.s64 %rd24, %rd3, %rd23;
shl.b64 %rd25, %rd24, 2;
add.s64 %rd26, %rd25, %rd2;
add.s64 %rd60, %rd26, 1024;
mov.u32 %r91, meta;
add.s32 %r127, %r91, 32;
mov.f32 %f258, 0f00000000;
$L__BB4_24:
.pragma "nounroll";
ld.shared.v4.f32 {%f119, %f120, %f121, %f122}, [%r127+-32];
sub.ftz.f32 %f123, %f119, %f241;
mul.ftz.f32 %f124, %f123, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f125, %f124;
ld.global.nc.f32 %f126, [%rd60+-1024];
fma.rn.ftz.f32 %f127, %f125, %f126, %f257;
fma.rn.ftz.f32 %f128, %f125, %f120, %f258;
sub.ftz.f32 %f129, %f121, %f241;
mul.ftz.f32 %f130, %f129, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f130;
ld.global.nc.f32 %f132, [%rd60+-768];
fma.rn.ftz.f32 %f133, %f131, %f132, %f127;
fma.rn.ftz.f32 %f134, %f131, %f122, %f128;
ld.shared.v4.f32 {%f135, %f136, %f137, %f138}, [%r127+-16];
sub.ftz.f32 %f139, %f135, %f241;
mul.ftz.f32 %f140, %f139, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f140;
ld.global.nc.f32 %f142, [%rd60+-512];
fma.rn.ftz.f32 %f143, %f141, %f142, %f133;
fma.rn.ftz.f32 %f144, %f141, %f136, %f134;
sub.ftz.f32 %f145, %f137, %f241;
mul.ftz.f32 %f146, %f145, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f146;
ld.global.nc.f32 %f148, [%rd60+-256];
fma.rn.ftz.f32 %f149, %f147, %f148, %f143;
fma.rn.ftz.f32 %f150, %f147, %f138, %f144;
ld.shared.v4.f32 {%f151, %f152, %f153, %f154}, [%r127];
sub.ftz.f32 %f155, %f151, %f241;
mul.ftz.f32 %f156, %f155, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f157, %f156;
ld.global.nc.f32 %f158, [%rd60];
fma.rn.ftz.f32 %f159, %f157, %f158, %f149;
fma.rn.ftz.f32 %f160, %f157, %f152, %f150;
sub.ftz.f32 %f161, %f153, %f241;
mul.ftz.f32 %f162, %f161, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f163, %f162;
ld.global.nc.f32 %f164, [%rd60+256];
fma.rn.ftz.f32 %f165, %f163, %f164, %f159;
fma.rn.ftz.f32 %f166, %f163, %f154, %f160;
ld.shared.v4.f32 {%f167, %f168, %f169, %f170}, [%r127+16];
sub.ftz.f32 %f171, %f167, %f241;
mul.ftz.f32 %f172, %f171, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f173, %f172;
ld.global.nc.f32 %f174, [%rd60+512];
fma.rn.ftz.f32 %f175, %f173, %f174, %f165;
fma.rn.ftz.f32 %f176, %f173, %f168, %f166;
sub.ftz.f32 %f177, %f169, %f241;
mul.ftz.f32 %f178, %f177, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f179, %f178;
ld.global.nc.f32 %f180, [%rd60+768];
fma.rn.ftz.f32 %f257, %f179, %f180, %f175;
fma.rn.ftz.f32 %f258, %f179, %f170, %f176;
add.s32 %r128, %r128, 8;
add.s32 %r127, %r127, 64;
add.s64 %rd60, %rd60, 2048;
setp.ne.s32 %p17, %r128, 0;
@%p17 bra $L__BB4_24;
$L__BB4_25:
setp.eq.s32 %p18, %r36, 0;
@%p18 bra $L__BB4_33;
and.b32 %r50, %r55, 3;
setp.lt.u32 %p19, %r36, 4;
@%p19 bra $L__BB4_28;
shl.b32 %r92, %r129, 3;
mov.u32 %r93, meta;
add.s32 %r94, %r93, %r92;
ld.shared.v2.f32 {%f182, %f183}, [%r94];
sub.ftz.f32 %f184, %f182, %f241;
mul.ftz.f32 %f185, %f184, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f186, %f185;
shl.b32 %r95, %r129, 6;
or.b32 %r96, %r95, %r3;
cvt.u64.u32 %rd27, %r96;
add.s64 %rd28, %rd27, %rd3;
shl.b64 %rd29, %rd28, 2;
add.s64 %rd30, %rd2, %rd29;
ld.global.nc.f32 %f187, [%rd30];
fma.rn.ftz.f32 %f188, %f186, %f187, %f257;
fma.rn.ftz.f32 %f189, %f186, %f183, %f258;
ld.shared.v2.f32 {%f190, %f191}, [%r94+8];
sub.ftz.f32 %f192, %f190, %f241;
mul.ftz.f32 %f193, %f192, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.s32 %r97, %r96, 64;
cvt.u64.u32 %rd31, %r97;
add.s64 %rd32, %rd31, %rd3;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd2, %rd33;
ld.global.nc.f32 %f195, [%rd34];
fma.rn.ftz.f32 %f196, %f194, %f195, %f188;
fma.rn.ftz.f32 %f197, %f194, %f191, %f189;
ld.shared.v2.f32 {%f198, %f199}, [%r94+16];
sub.ftz.f32 %f200, %f198, %f241;
mul.ftz.f32 %f201, %f200, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f202, %f201;
add.s32 %r98, %r96, 128;
cvt.u64.u32 %rd35, %r98;
add.s64 %rd36, %rd35, %rd3;
shl.b64 %rd37, %rd36, 2;
add.s64 %rd38, %rd2, %rd37;
ld.global.nc.f32 %f203, [%rd38];
fma.rn.ftz.f32 %f204, %f202, %f203, %f196;
fma.rn.ftz.f32 %f205, %f202, %f199, %f197;
ld.shared.v2.f32 {%f206, %f207}, [%r94+24];
sub.ftz.f32 %f208, %f206, %f241;
mul.ftz.f32 %f209, %f208, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f210, %f209;
add.s32 %r99, %r96, 192;
cvt.u64.u32 %rd39, %r99;
add.s64 %rd40, %rd39, %rd3;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd2, %rd41;
ld.global.nc.f32 %f211, [%rd42];
fma.rn.ftz.f32 %f257, %f210, %f211, %f204;
fma.rn.ftz.f32 %f258, %f210, %f207, %f205;
add.s32 %r129, %r129, 4;
$L__BB4_28:
setp.eq.s32 %p20, %r50, 0;
@%p20 bra $L__BB4_33;
setp.eq.s32 %p21, %r50, 1;
@%p21 bra $L__BB4_31;
shl.b32 %r100, %r129, 3;
mov.u32 %r101, meta;
add.s32 %r102, %r101, %r100;
ld.shared.v2.f32 {%f213, %f214}, [%r102];
sub.ftz.f32 %f215, %f213, %f241;
mul.ftz.f32 %f216, %f215, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f217, %f216;
shl.b32 %r103, %r129, 6;
or.b32 %r104, %r103, %r3;
cvt.u64.u32 %rd43, %r104;
add.s64 %rd44, %rd43, %rd3;
shl.b64 %rd45, %rd44, 2;
add.s64 %rd46, %rd2, %rd45;
ld.global.nc.f32 %f218, [%rd46];
fma.rn.ftz.f32 %f219, %f217, %f218, %f257;
fma.rn.ftz.f32 %f220, %f217, %f214, %f258;
ld.shared.v2.f32 {%f221, %f222}, [%r102+8];
sub.ftz.f32 %f223, %f221, %f241;
mul.ftz.f32 %f224, %f223, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f225, %f224;
add.s32 %r105, %r104, 64;
cvt.u64.u32 %rd47, %r105;
add.s64 %rd48, %rd47, %rd3;
shl.b64 %rd49, %rd48, 2;
add.s64 %rd50, %rd2, %rd49;
ld.global.nc.f32 %f226, [%rd50];
fma.rn.ftz.f32 %f257, %f225, %f226, %f219;
fma.rn.ftz.f32 %f258, %f225, %f222, %f220;
add.s32 %r129, %r129, 2;
$L__BB4_31:
and.b32 %r106, %r55, 1;
setp.eq.b32 %p22, %r106, 1;
not.pred %p23, %p22;
@%p23 bra $L__BB4_33;
shl.b32 %r107, %r129, 3;
mov.u32 %r108, meta;
add.s32 %r109, %r108, %r107;
ld.shared.v2.f32 {%f227, %f228}, [%r109];
sub.ftz.f32 %f229, %f227, %f241;
mul.ftz.f32 %f230, %f229, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f231, %f230;
shl.b32 %r110, %r129, 6;
or.b32 %r111, %r110, %r3;
cvt.u64.u32 %rd51, %r111;
add.s64 %rd52, %rd51, %rd3;
shl.b64 %rd53, %rd52, 2;
add.s64 %rd54, %rd2, %rd53;
ld.global.nc.f32 %f232, [%rd54];
fma.rn.ftz.f32 %f257, %f231, %f232, %f257;
fma.rn.ftz.f32 %f258, %f231, %f228, %f258;
$L__BB4_33:
cvta.to.global.u64 %rd55, %rd13;
shl.b32 %r112, %r1, 6;
div.approx.ftz.f32 %f233, %f257, %f258;
or.b32 %r113, %r112, %r3;
mul.wide.u32 %rd56, %r113, 4;
add.s64 %rd57, %rd55, %rd56;
st.global.f32 [%rd57], %f233;
ret;
}
)PTX"
