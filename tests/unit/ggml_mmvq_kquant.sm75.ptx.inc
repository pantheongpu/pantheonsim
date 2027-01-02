R"PTX(.version 9.0
.target sm_75
.address_size 64

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<20>;
.reg .f32 %f<128>;
.reg .b32 %r<287>;
.reg .b64 %rd<80>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[128];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r48, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r48, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd23, 0;
mov.u32 %r49, %nctaid.y;
add.s32 %r50, %r49, -1;
mov.u32 %r51, %ctaid.y;
setp.eq.s32 %p4, %r51, %r50;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r51, %p1;
mov.u32 %r283, 0;
selp.b64 %rd28, %rd23, %rd27, %p1;
cvta.to.global.u64 %rd1, %rd28;
@%p1 bra $L__BB157_4;
setp.eq.s64 %p5, %rd17, 0;
@%p5 bra $L__BB157_3;
cvta.to.global.u64 %rd29, %rd17;
mul.wide.u32 %rd30, %r5, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.nc.u32 %r283, [%rd31];
bra.uni $L__BB157_4;
$L__BB157_3:
mul.hi.u32 %r52, %r5, %r35;
add.s32 %r53, %r52, %r5;
shr.u32 %r283, %r53, %r36;
$L__BB157_4:
setp.eq.s64 %p6, %rd17, 0;
mov.u32 %r284, %r5;
@%p6 bra $L__BB157_6;
mul.hi.u32 %r54, %r5, %r31;
add.s32 %r55, %r54, %r5;
shr.u32 %r56, %r55, %r32;
mul.lo.s32 %r57, %r56, %r33;
sub.s32 %r284, %r5, %r57;
$L__BB157_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd32, %rd24, %rd19, %p1;
cvta.to.global.u64 %rd3, %rd32;
selp.b32 %r12, %r5, %r283, %p6;
or.b32 %r58, %r2, %r1;
setp.ne.s32 %p8, %r58, 0;
mov.f32 %f123, 0f00000000;
mov.f32 %f118, %f123;
mov.f32 %f119, %f123;
@%p8 bra $L__BB157_11;
setp.eq.s64 %p9, %rd18, 0;
mov.f32 %f118, 0f00000000;
mov.f32 %f119, %f118;
@%p9 bra $L__BB157_9;
cvta.to.global.u64 %rd33, %rd18;
mul.lo.s32 %r59, %r11, %r46;
cvt.u64.u32 %rd34, %r59;
mul.lo.s32 %r60, %r12, %r40;
cvt.u64.u32 %rd35, %r60;
cvt.u64.u32 %rd36, %r2;
cvt.s64.s32 %rd37, %r4;
add.s64 %rd38, %rd36, %rd37;
add.s64 %rd39, %rd38, %rd34;
add.s64 %rd40, %rd39, %rd35;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd33, %rd41;
ld.global.f32 %f119, [%rd42];
$L__BB157_9:
setp.eq.s64 %p10, %rd20, 0;
setp.eq.s64 %p11, %rd19, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB157_11;
cvta.to.global.u64 %rd43, %rd20;
mul.lo.s32 %r61, %r11, %r46;
cvt.u64.u32 %rd44, %r61;
mul.lo.s32 %r62, %r12, %r40;
cvt.u64.u32 %rd45, %r62;
cvt.u64.u32 %rd46, %r2;
cvt.s64.s32 %rd47, %r4;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd44;
add.s64 %rd50, %rd49, %rd45;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd43, %rd51;
ld.global.f32 %f118, [%rd52];
$L__BB157_11:
shr.s32 %r63, %r3, 31;
shr.u32 %r64, %r63, 28;
add.s32 %r65, %r3, %r64;
shr.s32 %r286, %r65, 4;
shr.u32 %r66, %r30, 8;
setp.ge.s32 %p13, %r286, %r66;
mov.f32 %f122, %f123;
@%p13 bra $L__BB157_16;
and.b32 %r70, %r65, -16;
sub.s32 %r14, %r3, %r70;
shr.s32 %r71, %r14, 31;
shr.u32 %r72, %r71, 30;
add.s32 %r73, %r14, %r72;
shr.s32 %r74, %r73, 2;
shl.b32 %r75, %r74, 1;
shl.b32 %r76, %r74, 5;
and.b32 %r77, %r73, -4;
sub.s32 %r78, %r14, %r77;
shl.b32 %r79, %r78, 2;
add.s32 %r80, %r76, %r79;
cvt.s64.s32 %rd53, %r80;
cvt.s64.s32 %rd6, %r75;
cvt.s64.s32 %rd7, %r78;
shl.b32 %r285, %r286, 3;
add.s64 %rd54, %rd3, %rd53;
add.s64 %rd8, %rd54, 16;
mul.hi.u32 %r81, %r11, %r41;
add.s32 %r82, %r81, %r11;
shr.u32 %r83, %r82, %r42;
mad.lo.s32 %r84, %r83, %r44, %r286;
mad.lo.s32 %r85, %r283, %r38, %r84;
mad.lo.s32 %r86, %r4, %r34, %r85;
mul.wide.s32 %rd79, %r86, 144;
cvt.u64.u32 %rd55, %r75;
and.b64 %rd56, %rd55, 2;
or.b64 %rd57, %rd56, 8;
add.s64 %rd10, %rd3, %rd57;
add.s64 %rd58, %rd1, %rd53;
add.s64 %rd11, %rd58, 32;
add.s64 %rd12, %rd1, %rd57;
mul.lo.s32 %r87, %r284, %r39;
cvt.u64.u32 %rd59, %r87;
mul.lo.s32 %r88, %r11, %r45;
cvt.u64.u32 %rd60, %r88;
add.s64 %rd13, %rd59, %rd60;
mov.f32 %f122, 0f00000000;
cvta.to.global.u64 %rd61, %rd16;
shl.b64 %rd69, %rd7, 2;
mov.f32 %f123, %f122;
$L__BB157_13:
cvt.u64.u32 %rd62, %r285;
add.s64 %rd63, %rd13, %rd62;
add.s64 %rd64, %rd11, %rd79;
ld.global.nc.u32 %r125, [%rd64+-16];
ld.global.nc.u32 %r126, [%rd64];
add.s64 %rd65, %rd12, %rd79;
ld.global.nc.u16 %rs9, [%rd65+-4];
cvt.u32.u16 %r127, %rs9;
ld.global.nc.u16 %rs10, [%rd65];
cvt.u32.u16 %r128, %rs10;
ld.global.nc.u16 %rs11, [%rd65+4];
cvt.u32.u16 %r129, %rs11;
and.b32 %r130, %r127, 16191;
and.b32 %r131, %r129, 3855;
and.b32 %r132, %r127, 49344;
shr.u32 %r133, %r132, 2;
or.b32 %r134, %r131, %r133;
setp.gt.s32 %p14, %r14, 7;
and.b32 %r135, %r128, 16191;
shr.u32 %r136, %r129, 4;
and.b32 %r137, %r136, 3855;
and.b32 %r138, %r128, 49344;
shr.u32 %r139, %r138, 2;
or.b32 %r140, %r137, %r139;
add.s64 %rd66, %rd63, %rd6;
mul.lo.s64 %rd67, %rd66, 36;
add.s64 %rd68, %rd61, %rd67;
ld.global.nc.u32 %r18, [%rd68];
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f37, low;}
add.s64 %rd70, %rd68, %rd69;
ld.global.nc.u32 %r19, [%rd70+4];
ld.global.nc.u32 %r20, [%rd70+20];
ld.global.nc.u32 %r21, [%rd68+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f38, low;}
ld.global.nc.u32 %r22, [%rd70+40];
ld.global.nc.u32 %r23, [%rd70+56];
add.s64 %rd71, %rd1, %rd79;
and.b32 %r92, %r125, 252645135;
and.b32 %r96, %r126, 252645135;
mov.u32 %r118, 0;
dp4a.s32.s32 %r91, %r92, %r19, %r118;
dp4a.s32.s32 %r95, %r96, %r20, %r91;
mov.u32 %r120, 16843009;
dp4a.s32.s32 %r99, %r120, %r19, %r118;
dp4a.s32.s32 %r103, %r120, %r20, %r99;
selp.b32 %r141, %r134, %r130, %p14;
cvt.u16.u32 %rs12, %r141;
and.b32 %r142, %r141, 63;
mul.lo.s32 %r143, %r95, %r142;
cvt.rn.f32.s32 %f41, %r143;
fma.rn.ftz.f32 %f42, %f37, %f41, 0f00000000;
selp.b32 %r144, %r140, %r135, %p14;
cvt.u16.u32 %rs13, %r144;
and.b32 %r145, %r144, 63;
mul.lo.s32 %r146, %r103, %r145;
cvt.rn.f32.s32 %f43, %r146;
fma.rn.ftz.f32 %f44, %f37, %f43, 0f00000000;
shr.u32 %r147, %r125, 4;
and.b32 %r108, %r147, 252645135;
shr.u32 %r148, %r126, 4;
and.b32 %r112, %r148, 252645135;
dp4a.s32.s32 %r107, %r108, %r22, %r118;
dp4a.s32.s32 %r111, %r112, %r23, %r107;
dp4a.s32.s32 %r115, %r120, %r22, %r118;
dp4a.s32.s32 %r119, %r120, %r23, %r115;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r149, %rs14;
mul.lo.s32 %r150, %r111, %r149;
cvt.rn.f32.s32 %f45, %r150;
fma.rn.ftz.f32 %f46, %f38, %f45, %f42;
shr.u16 %rs15, %rs13, 8;
cvt.u32.u16 %r151, %rs15;
mul.lo.s32 %r152, %r119, %r151;
cvt.rn.f32.s32 %f47, %r152;
fma.rn.ftz.f32 %f48, %f38, %f47, %f44;
ld.global.nc.u32 %r123, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f40, high;}
mul.ftz.f32 %f49, %f46, %f39;
mul.ftz.f32 %f50, %f48, %f40;
sub.ftz.f32 %f51, %f49, %f50;
add.ftz.f32 %f123, %f123, %f51;
setp.eq.s64 %p15, %rd19, 0;
@%p15 bra $L__BB157_15;
add.s64 %rd72, %rd8, %rd79;
ld.global.u32 %r189, [%rd72];
ld.global.u32 %r190, [%rd72+16];
add.s64 %rd73, %rd10, %rd79;
ld.global.u16 %r191, [%rd73+-4];
ld.global.u16 %r192, [%rd73];
ld.global.u16 %r193, [%rd73+4];
and.b32 %r194, %r191, 16191;
and.b32 %r195, %r193, 3855;
and.b32 %r196, %r191, 49344;
shr.u32 %r197, %r196, 2;
or.b32 %r198, %r195, %r197;
and.b32 %r199, %r192, 16191;
shr.u32 %r200, %r193, 4;
and.b32 %r201, %r200, 3855;
and.b32 %r202, %r192, 49344;
shr.u32 %r203, %r202, 2;
or.b32 %r204, %r201, %r203;
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f52, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f53, low;}
add.s64 %rd74, %rd3, %rd79;
and.b32 %r156, %r189, 252645135;
and.b32 %r160, %r190, 252645135;
dp4a.s32.s32 %r155, %r156, %r19, %r118;
dp4a.s32.s32 %r159, %r160, %r20, %r155;
dp4a.s32.s32 %r163, %r120, %r19, %r118;
dp4a.s32.s32 %r167, %r120, %r20, %r163;
selp.b32 %r205, %r198, %r194, %p14;
cvt.u16.u32 %rs16, %r205;
and.b32 %r206, %r205, 63;
mul.lo.s32 %r207, %r159, %r206;
cvt.rn.f32.s32 %f56, %r207;
fma.rn.ftz.f32 %f57, %f52, %f56, 0f00000000;
selp.b32 %r208, %r204, %r199, %p14;
cvt.u16.u32 %rs17, %r208;
and.b32 %r209, %r208, 63;
mul.lo.s32 %r210, %r167, %r209;
cvt.rn.f32.s32 %f58, %r210;
fma.rn.ftz.f32 %f59, %f52, %f58, 0f00000000;
shr.u32 %r211, %r189, 4;
and.b32 %r172, %r211, 252645135;
shr.u32 %r212, %r190, 4;
and.b32 %r176, %r212, 252645135;
dp4a.s32.s32 %r171, %r172, %r22, %r118;
dp4a.s32.s32 %r175, %r176, %r23, %r171;
dp4a.s32.s32 %r179, %r120, %r22, %r118;
dp4a.s32.s32 %r183, %r120, %r23, %r179;
shr.u16 %rs18, %rs16, 8;
cvt.u32.u16 %r213, %rs18;
mul.lo.s32 %r214, %r175, %r213;
cvt.rn.f32.s32 %f60, %r214;
fma.rn.ftz.f32 %f61, %f53, %f60, %f57;
shr.u16 %rs19, %rs17, 8;
cvt.u32.u16 %r215, %rs19;
mul.lo.s32 %r216, %r183, %r215;
cvt.rn.f32.s32 %f62, %r216;
fma.rn.ftz.f32 %f63, %f53, %f62, %f59;
ld.global.u32 %r188, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f54, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f55, high;}
mul.ftz.f32 %f64, %f61, %f54;
mul.ftz.f32 %f65, %f63, %f55;
sub.ftz.f32 %f66, %f64, %f65;
add.ftz.f32 %f122, %f122, %f66;
$L__BB157_15:
add.s32 %r285, %r285, 32;
add.s64 %rd79, %rd79, 576;
add.s32 %r286, %r286, 4;
setp.lt.s32 %p17, %r286, %r66;
@%p17 bra $L__BB157_13;
$L__BB157_16:
setp.eq.s32 %p18, %r1, 0;
@%p18 bra $L__BB157_19;
setp.eq.s64 %p19, %rd19, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r221, %r1, 7;
mov.u32 %r222, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r223, %r222, %r221;
shl.b32 %r224, %r2, 2;
add.s32 %r225, %r223, %r224;
st.shared.f32 [%r225+-128], %f123;
@%p19 bra $L__BB157_19;
shl.b32 %r227, %r26, 7;
mov.u32 %r228, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r229, %r228, %r227;
add.s32 %r231, %r229, %r224;
st.shared.f32 [%r231], %f122;
$L__BB157_19:
setp.ne.s32 %p20, %r1, 0;
bar.sync 0;
@%p20 bra $L__BB157_37;
setp.eq.s64 %p21, %rd19, 0;
shl.b32 %r234, %r2, 2;
mov.u32 %r235, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r236, %r235, %r234;
ld.shared.f32 %f13, [%r236];
@%p21 bra $L__BB157_22;
mov.u32 %r239, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r240, %r239, %r234;
ld.shared.f32 %f67, [%r240];
add.ftz.f32 %f122, %f122, %f67;
$L__BB157_22:
add.ftz.f32 %f68, %f123, %f13;
mov.b32 %r241, %f68;
mov.u32 %r242, 31;
mov.u32 %r243, 16;
mov.u32 %r244, -1;
shfl.sync.bfly.b32 %r245|%p22, %r241, %r243, %r242, %r244;
mov.b32 %f69, %r245;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r246, %f70;
mov.u32 %r247, 8;
shfl.sync.bfly.b32 %r248|%p23, %r246, %r247, %r242, %r244;
mov.b32 %f71, %r248;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r249, %f72;
mov.u32 %r250, 4;
shfl.sync.bfly.b32 %r251|%p24, %r249, %r250, %r242, %r244;
mov.b32 %f73, %r251;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r252, %f74;
mov.u32 %r253, 2;
shfl.sync.bfly.b32 %r254|%p25, %r252, %r253, %r242, %r244;
mov.b32 %f75, %r254;
add.ftz.f32 %f16, %f74, %f75;
mov.b32 %r255, %f16;
mov.u32 %r256, 1;
shfl.sync.bfly.b32 %r27|%p2, %r255, %r256, %r242, %r244;
@%p21 bra $L__BB157_24;
mov.b32 %r257, %f122;
shfl.sync.bfly.b32 %r261|%p27, %r257, %r243, %r242, %r244;
mov.b32 %f76, %r261;
add.ftz.f32 %f77, %f122, %f76;
mov.b32 %r262, %f77;
shfl.sync.bfly.b32 %r264|%p28, %r262, %r247, %r242, %r244;
mov.b32 %f78, %r264;
add.ftz.f32 %f79, %f77, %f78;
mov.b32 %r265, %f79;
shfl.sync.bfly.b32 %r267|%p29, %r265, %r250, %r242, %r244;
mov.b32 %f80, %r267;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r268, %f81;
shfl.sync.bfly.b32 %r270|%p30, %r268, %r253, %r242, %r244;
mov.b32 %f82, %r270;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r271, %f83;
shfl.sync.bfly.b32 %r273|%p31, %r271, %r256, %r242, %r244;
mov.b32 %f84, %r273;
add.ftz.f32 %f122, %f83, %f84;
$L__BB157_24:
setp.ne.s32 %p32, %r2, 0;
mov.b32 %f85, %r27;
add.ftz.f32 %f19, %f16, %f85;
@%p32 bra $L__BB157_37;
add.ftz.f32 %f127, %f119, %f19;
@%p21 bra $L__BB157_36;
add.ftz.f32 %f21, %f118, %f122;
setp.gt.s32 %p34, %r28, 2;
@%p34 bra $L__BB157_30;
setp.eq.s32 %p37, %r28, 1;
@%p37 bra $L__BB157_34;
setp.eq.s32 %p38, %r28, 2;
@%p38 bra $L__BB157_29;
bra.uni $L__BB157_35;
$L__BB157_29:
mul.ftz.f32 %f105, %f21, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f106, %f105;
add.ftz.f32 %f107, %f106, 0f3F800000;
div.approx.ftz.f32 %f108, %f21, %f107;
mul.ftz.f32 %f127, %f127, %f108;
bra.uni $L__BB157_36;
$L__BB157_30:
setp.eq.s32 %p35, %r28, 3;
@%p35 bra $L__BB157_33;
setp.ne.s32 %p36, %r28, 6;
@%p36 bra $L__BB157_35;
min.ftz.f32 %f86, %f21, %f28;
neg.ftz.f32 %f87, %f28;
min.ftz.f32 %f88, %f127, %f28;
max.ftz.f32 %f89, %f88, %f87;
mul.ftz.f32 %f90, %f86, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f91, %f90;
add.ftz.f32 %f92, %f91, 0f3F800000;
div.approx.ftz.f32 %f93, %f86, %f92;
mul.ftz.f32 %f127, %f89, %f93;
bra.uni $L__BB157_36;
$L__BB157_34:
mul.ftz.f32 %f109, %f21, 0f3F000000;
mul.ftz.f32 %f110, %f21, 0f3D372713;
fma.rn.ftz.f32 %f111, %f21, %f110, 0f3F800000;
mul.ftz.f32 %f112, %f21, 0f3F4C422A;
mul.ftz.f32 %f113, %f112, %f111;
tanh.approx.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
mul.ftz.f32 %f116, %f109, %f115;
mul.ftz.f32 %f127, %f127, %f116;
bra.uni $L__BB157_36;
$L__BB157_33:
mov.f32 %f94, 0f40E00000;
min.ftz.f32 %f95, %f21, %f94;
min.ftz.f32 %f96, %f127, %f94;
mov.f32 %f97, 0fC0E00000;
max.ftz.f32 %f98, %f96, %f97;
mul.ftz.f32 %f99, %f95, 0f3FD9DB23;
mul.ftz.f32 %f100, %f99, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f101, %f100;
add.ftz.f32 %f102, %f101, 0f3F800000;
div.approx.ftz.f32 %f103, %f95, %f102;
add.ftz.f32 %f104, %f98, 0f3F800000;
mul.ftz.f32 %f127, %f104, %f103;
bra.uni $L__BB157_36;
$L__BB157_35:
mul.ftz.f32 %f127, %f127, %f21;
$L__BB157_36:
ld.param.u32 %r282, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r281, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r280, %ctaid.z;
mad.lo.s32 %r278, %r5, %r282, %r4;
mad.lo.s32 %r279, %r280, %r281, %r278;
selp.b64 %rd75, %rd25, %rd26, %p1;
cvta.to.global.u64 %rd76, %rd75;
mul.wide.u32 %rd77, %r279, 4;
add.s64 %rd78, %rd76, %rd77;
st.global.f32 [%rd78], %f127;
$L__BB157_37:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .f32 %f<72>;
.reg .b32 %r<309>;
.reg .b64 %rd<55>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd15;
cvta.to.global.u64 %rd54, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r44, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r44, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r43, 8;
mov.u32 %r6, %ctaid.y;
setp.eq.s64 %p1, %rd12, 0;
@%p1 bra $L__BB158_2;
cvta.to.global.u64 %rd16, %rd12;
mul.wide.u32 %rd17, %r6, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r304, [%rd18];
mul.hi.u32 %r45, %r6, %r27;
add.s32 %r46, %r45, %r6;
shr.u32 %r47, %r46, %r28;
mul.lo.s32 %r48, %r47, %r29;
sub.s32 %r305, %r6, %r48;
bra.uni $L__BB158_3;
$L__BB158_2:
mul.hi.u32 %r49, %r6, %r31;
add.s32 %r50, %r49, %r6;
shr.u32 %r304, %r50, %r32;
mov.u32 %r305, %r6;
$L__BB158_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r51, %r12, %r37;
add.s32 %r52, %r51, %r12;
shr.u32 %r53, %r52, %r38;
mul.lo.s32 %r13, %r53, %r40;
mul.lo.s32 %r14, %r304, %r34;
mul.lo.s32 %r15, %r4, %r30;
shr.s32 %r54, %r3, 31;
shr.u32 %r55, %r54, 28;
add.s32 %r56, %r3, %r55;
shr.s32 %r308, %r56, 4;
setp.ge.s32 %p2, %r308, %r5;
mov.f32 %f71, 0f00000000;
@%p2 bra $L__BB158_9;
mul.lo.s32 %r57, %r305, %r35;
cvt.u64.u32 %rd19, %r57;
and.b32 %r61, %r56, -16;
sub.s32 %r17, %r3, %r61;
shr.s32 %r62, %r17, 31;
shr.u32 %r63, %r62, 30;
add.s32 %r64, %r17, %r63;
shr.s32 %r65, %r64, 2;
shl.b32 %r66, %r65, 1;
shl.b32 %r67, %r65, 5;
and.b32 %r68, %r64, -4;
sub.s32 %r69, %r17, %r68;
shl.b32 %r70, %r69, 2;
add.s32 %r71, %r67, %r70;
cvt.s64.s32 %rd3, %r71;
and.b32 %r72, %r65, 1;
cvt.u64.u32 %rd4, %r72;
cvt.s64.s32 %rd20, %r66;
mul.lo.s32 %r73, %r12, %r41;
cvt.u64.u32 %rd21, %r73;
add.s64 %rd22, %rd21, %rd20;
add.s64 %rd5, %rd22, %rd19;
cvt.s64.s32 %rd6, %r69;
not.b32 %r74, %r308;
add.s32 %r18, %r5, %r74;
and.b32 %r75, %r18, 4;
setp.ne.s32 %p3, %r75, 0;
mov.f32 %f71, 0f00000000;
@%p3 bra $L__BB158_6;
setp.gt.s32 %p4, %r17, 7;
shl.b32 %r112, %r308, 3;
cvt.u64.u32 %rd23, %r112;
add.s32 %r113, %r14, %r15;
add.s32 %r114, %r113, %r13;
add.s32 %r115, %r114, %r308;
mul.wide.s32 %rd24, %r115, 144;
add.s64 %rd25, %rd54, %rd24;
add.s64 %rd26, %rd25, %rd3;
ld.global.nc.u32 %r116, [%rd26+16];
ld.global.nc.u32 %r117, [%rd26+32];
shl.b64 %rd27, %rd4, 1;
add.s64 %rd28, %rd25, %rd27;
ld.global.nc.u16 %rs1, [%rd28+4];
cvt.u32.u16 %r118, %rs1;
ld.global.nc.u16 %rs2, [%rd28+8];
cvt.u32.u16 %r119, %rs2;
ld.global.nc.u16 %rs3, [%rd28+12];
cvt.u32.u16 %r120, %rs3;
and.b32 %r121, %r118, 16191;
and.b32 %r122, %r120, 3855;
and.b32 %r123, %r118, 49344;
shr.u32 %r124, %r123, 2;
or.b32 %r125, %r122, %r124;
and.b32 %r126, %r119, 16191;
shr.u32 %r127, %r120, 4;
and.b32 %r128, %r127, 3855;
and.b32 %r129, %r119, 49344;
shr.u32 %r130, %r129, 2;
or.b32 %r131, %r128, %r130;
add.s64 %rd29, %rd5, %rd23;
mul.lo.s64 %rd30, %rd29, 36;
add.s64 %rd31, %rd1, %rd30;
ld.global.nc.u32 %r76, [%rd31];
{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f11, low;}
shl.b64 %rd32, %rd6, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r80, [%rd33+4];
ld.global.nc.u32 %r84, [%rd33+20];
ld.global.nc.u32 %r77, [%rd31+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f12, low;}
ld.global.nc.u32 %r96, [%rd33+40];
ld.global.nc.u32 %r100, [%rd33+56];
and.b32 %r79, %r116, 252645135;
and.b32 %r83, %r117, 252645135;
mov.u32 %r105, 0;
dp4a.s32.s32 %r78, %r79, %r80, %r105;
dp4a.s32.s32 %r82, %r83, %r84, %r78;
mov.u32 %r107, 16843009;
dp4a.s32.s32 %r86, %r107, %r80, %r105;
dp4a.s32.s32 %r90, %r107, %r84, %r86;
selp.b32 %r132, %r125, %r121, %p4;
cvt.u16.u32 %rs4, %r132;
and.b32 %r133, %r132, 63;
mul.lo.s32 %r134, %r82, %r133;
cvt.rn.f32.s32 %f15, %r134;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
selp.b32 %r135, %r131, %r126, %p4;
cvt.u16.u32 %rs5, %r135;
and.b32 %r136, %r135, 63;
mul.lo.s32 %r137, %r90, %r136;
cvt.rn.f32.s32 %f17, %r137;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r138, %r116, 4;
and.b32 %r95, %r138, 252645135;
shr.u32 %r139, %r117, 4;
and.b32 %r99, %r139, 252645135;
dp4a.s32.s32 %r94, %r95, %r96, %r105;
dp4a.s32.s32 %r98, %r99, %r100, %r94;
dp4a.s32.s32 %r102, %r107, %r96, %r105;
dp4a.s32.s32 %r106, %r107, %r100, %r102;
shr.u16 %rs6, %rs4, 8;
cvt.u32.u16 %r140, %rs6;
mul.lo.s32 %r141, %r98, %r140;
cvt.rn.f32.s32 %f19, %r141;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
shr.u16 %rs7, %rs5, 8;
cvt.u32.u16 %r142, %rs7;
mul.lo.s32 %r143, %r106, %r142;
cvt.rn.f32.s32 %f21, %r143;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r110, [%rd25];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f71, %f25, 0f00000000;
add.s32 %r308, %r308, 4;
$L__BB158_6:
and.b32 %r144, %r18, -4;
setp.eq.s32 %p5, %r144, 0;
@%p5 bra $L__BB158_9;
add.s32 %r145, %r308, %r13;
add.s32 %r146, %r145, %r14;
add.s32 %r147, %r146, %r15;
mul.wide.s32 %rd7, %r147, 144;
shl.b32 %r148, %r308, 3;
add.s32 %r307, %r148, 32;
shl.b64 %rd34, %rd4, 1;
or.b64 %rd35, %rd34, %rd7;
or.b64 %rd8, %rd35, 8;
add.s64 %rd36, %rd7, %rd3;
add.s64 %rd9, %rd36, 16;
$L__BB158_8:
add.s32 %r221, %r307, -32;
cvt.u64.u32 %rd37, %r221;
add.s64 %rd38, %rd54, %rd9;
ld.global.nc.u32 %r222, [%rd38];
ld.global.nc.u32 %r223, [%rd38+16];
add.s64 %rd39, %rd54, %rd8;
ld.global.nc.u16 %rs8, [%rd39+-4];
cvt.u32.u16 %r224, %rs8;
ld.global.nc.u16 %rs9, [%rd39];
cvt.u32.u16 %r225, %rs9;
ld.global.nc.u16 %rs10, [%rd39+4];
cvt.u32.u16 %r226, %rs10;
and.b32 %r227, %r224, 16191;
and.b32 %r228, %r226, 3855;
and.b32 %r229, %r224, 49344;
shr.u32 %r230, %r229, 2;
or.b32 %r231, %r228, %r230;
setp.gt.s32 %p6, %r17, 7;
and.b32 %r232, %r225, 16191;
shr.u32 %r233, %r226, 4;
and.b32 %r234, %r233, 3855;
and.b32 %r235, %r225, 49344;
shr.u32 %r236, %r235, 2;
or.b32 %r237, %r234, %r236;
add.s64 %rd40, %rd5, %rd37;
mul.lo.s64 %rd41, %rd40, 36;
add.s64 %rd42, %rd1, %rd41;
ld.global.nc.u32 %r149, [%rd42];
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f26, low;}
shl.b64 %rd43, %rd6, 2;
add.s64 %rd44, %rd42, %rd43;
ld.global.nc.u32 %r153, [%rd44+4];
ld.global.nc.u32 %r157, [%rd44+20];
ld.global.nc.u32 %r150, [%rd42+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f27, low;}
ld.global.nc.u32 %r169, [%rd44+40];
ld.global.nc.u32 %r173, [%rd44+56];
add.s64 %rd45, %rd54, %rd7;
and.b32 %r152, %r222, 252645135;
and.b32 %r156, %r223, 252645135;
mov.u32 %r214, 0;
dp4a.s32.s32 %r151, %r152, %r153, %r214;
dp4a.s32.s32 %r155, %r156, %r157, %r151;
mov.u32 %r216, 16843009;
dp4a.s32.s32 %r159, %r216, %r153, %r214;
dp4a.s32.s32 %r163, %r216, %r157, %r159;
selp.b32 %r238, %r231, %r227, %p6;
cvt.u16.u32 %rs11, %r238;
and.b32 %r239, %r238, 63;
mul.lo.s32 %r240, %r155, %r239;
cvt.rn.f32.s32 %f34, %r240;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
selp.b32 %r241, %r237, %r232, %p6;
cvt.u16.u32 %rs12, %r241;
and.b32 %r242, %r241, 63;
mul.lo.s32 %r243, %r163, %r242;
cvt.rn.f32.s32 %f36, %r243;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r244, %r222, 4;
and.b32 %r168, %r244, 252645135;
shr.u32 %r245, %r223, 4;
and.b32 %r172, %r245, 252645135;
dp4a.s32.s32 %r167, %r168, %r169, %r214;
dp4a.s32.s32 %r171, %r172, %r173, %r167;
dp4a.s32.s32 %r175, %r216, %r169, %r214;
dp4a.s32.s32 %r179, %r216, %r173, %r175;
shr.u16 %rs13, %rs11, 8;
cvt.u32.u16 %r246, %rs13;
mul.lo.s32 %r247, %r171, %r246;
cvt.rn.f32.s32 %f38, %r247;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r248, %rs14;
mul.lo.s32 %r249, %r179, %r248;
cvt.rn.f32.s32 %f40, %r249;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r183, [%rd45];
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f71, %f44;
ld.global.nc.u32 %r250, [%rd38+576];
ld.global.nc.u32 %r251, [%rd38+592];
ld.global.nc.u16 %rs15, [%rd39+572];
cvt.u32.u16 %r252, %rs15;
ld.global.nc.u16 %rs16, [%rd39+576];
cvt.u32.u16 %r253, %rs16;
ld.global.nc.u16 %rs17, [%rd39+580];
cvt.u32.u16 %r254, %rs17;
and.b32 %r255, %r252, 16191;
and.b32 %r256, %r254, 3855;
and.b32 %r257, %r252, 49344;
shr.u32 %r258, %r257, 2;
or.b32 %r259, %r256, %r258;
and.b32 %r260, %r253, 16191;
shr.u32 %r261, %r254, 4;
and.b32 %r262, %r261, 3855;
and.b32 %r263, %r253, 49344;
shr.u32 %r264, %r263, 2;
or.b32 %r265, %r262, %r264;
cvt.u64.u32 %rd46, %r307;
add.s64 %rd47, %rd5, %rd46;
mul.lo.s64 %rd48, %rd47, 36;
add.s64 %rd49, %rd1, %rd48;
ld.global.nc.u32 %r185, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f30, low;}
add.s64 %rd50, %rd49, %rd43;
ld.global.nc.u32 %r189, [%rd50+4];
ld.global.nc.u32 %r193, [%rd50+20];
ld.global.nc.u32 %r186, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f31, low;}
ld.global.nc.u32 %r205, [%rd50+40];
ld.global.nc.u32 %r209, [%rd50+56];
and.b32 %r188, %r250, 252645135;
and.b32 %r192, %r251, 252645135;
dp4a.s32.s32 %r187, %r188, %r189, %r214;
dp4a.s32.s32 %r191, %r192, %r193, %r187;
dp4a.s32.s32 %r195, %r216, %r189, %r214;
dp4a.s32.s32 %r199, %r216, %r193, %r195;
selp.b32 %r266, %r259, %r255, %p6;
cvt.u16.u32 %rs18, %r266;
and.b32 %r267, %r266, 63;
mul.lo.s32 %r268, %r191, %r267;
cvt.rn.f32.s32 %f46, %r268;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
selp.b32 %r269, %r265, %r260, %p6;
cvt.u16.u32 %rs19, %r269;
and.b32 %r270, %r269, 63;
mul.lo.s32 %r271, %r199, %r270;
cvt.rn.f32.s32 %f48, %r271;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r272, %r250, 4;
and.b32 %r204, %r272, 252645135;
shr.u32 %r273, %r251, 4;
and.b32 %r208, %r273, 252645135;
dp4a.s32.s32 %r203, %r204, %r205, %r214;
dp4a.s32.s32 %r207, %r208, %r209, %r203;
dp4a.s32.s32 %r211, %r216, %r205, %r214;
dp4a.s32.s32 %r215, %r216, %r209, %r211;
shr.u16 %rs20, %rs18, 8;
cvt.u32.u16 %r274, %rs20;
mul.lo.s32 %r275, %r207, %r274;
cvt.rn.f32.s32 %f50, %r275;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
shr.u16 %rs21, %rs19, 8;
cvt.u32.u16 %r276, %rs21;
mul.lo.s32 %r277, %r215, %r276;
cvt.rn.f32.s32 %f52, %r277;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r219, [%rd45+576];
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f71, %f45, %f56;
add.s64 %rd54, %rd54, 1152;
add.s32 %r307, %r307, 64;
add.s32 %r308, %r308, 8;
setp.lt.s32 %p7, %r308, %r5;
@%p7 bra $L__BB158_8;
$L__BB158_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB158_11;
shl.b32 %r278, %r1, 7;
mov.u32 %r279, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r280, %r279, %r278;
shl.b32 %r281, %r2, 2;
add.s32 %r282, %r280, %r281;
st.shared.f32 [%r282+-128], %f71;
$L__BB158_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB158_14;
mad.lo.s32 %r283, %r6, %r36, %r4;
mad.lo.s32 %r26, %r12, %r42, %r283;
shl.b32 %r284, %r2, 2;
mov.u32 %r285, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r286, %r285, %r284;
mov.u32 %r287, 2;
ld.shared.f32 %f57, [%r286];
add.ftz.f32 %f58, %f71, %f57;
mov.b32 %r288, %f58;
mov.u32 %r289, 31;
mov.u32 %r290, 16;
mov.u32 %r291, -1;
shfl.sync.bfly.b32 %r292|%p10, %r288, %r290, %r289, %r291;
mov.b32 %f59, %r292;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r293, %f60;
mov.u32 %r294, 8;
shfl.sync.bfly.b32 %r295|%p11, %r293, %r294, %r289, %r291;
mov.b32 %f61, %r295;
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r296, %f62;
mov.u32 %r297, 4;
shfl.sync.bfly.b32 %r298|%p12, %r296, %r297, %r289, %r291;
mov.b32 %f63, %r298;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r299, %f64;
shfl.sync.bfly.b32 %r300|%p13, %r299, %r287, %r289, %r291;
mov.b32 %f65, %r300;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r301, %f66;
mov.u32 %r302, 1;
shfl.sync.bfly.b32 %r303|%p14, %r301, %r302, %r289, %r291;
mov.b32 %f67, %r303;
add.ftz.f32 %f7, %f66, %f67;
setp.ne.s32 %p15, %r2, 0;
@%p15 bra $L__BB158_14;
cvta.to.global.u64 %rd51, %rd13;
mul.wide.u32 %rd52, %r26, 4;
add.s64 %rd53, %rd51, %rd52;
st.global.f32 [%rd53], %f7;
$L__BB158_14:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<20>;
.reg .f32 %f<128>;
.reg .b32 %r<287>;
.reg .b64 %rd<80>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[128];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r48, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r48, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd23, 0;
mov.u32 %r49, %nctaid.y;
add.s32 %r50, %r49, -1;
mov.u32 %r51, %ctaid.y;
setp.eq.s32 %p4, %r51, %r50;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r51, %p1;
mov.u32 %r283, 0;
selp.b64 %rd28, %rd23, %rd27, %p1;
cvta.to.global.u64 %rd1, %rd28;
@%p1 bra $L__BB159_4;
setp.eq.s64 %p5, %rd17, 0;
@%p5 bra $L__BB159_3;
cvta.to.global.u64 %rd29, %rd17;
mul.wide.u32 %rd30, %r5, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.nc.u32 %r283, [%rd31];
bra.uni $L__BB159_4;
$L__BB159_3:
mul.hi.u32 %r52, %r5, %r35;
add.s32 %r53, %r52, %r5;
shr.u32 %r283, %r53, %r36;
$L__BB159_4:
setp.eq.s64 %p6, %rd17, 0;
mov.u32 %r284, %r5;
@%p6 bra $L__BB159_6;
mul.hi.u32 %r54, %r5, %r31;
add.s32 %r55, %r54, %r5;
shr.u32 %r56, %r55, %r32;
mul.lo.s32 %r57, %r56, %r33;
sub.s32 %r284, %r5, %r57;
$L__BB159_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd32, %rd24, %rd19, %p1;
cvta.to.global.u64 %rd3, %rd32;
selp.b32 %r12, %r5, %r283, %p6;
or.b32 %r58, %r2, %r1;
setp.ne.s32 %p8, %r58, 0;
mov.f32 %f123, 0f00000000;
mov.f32 %f118, %f123;
mov.f32 %f119, %f123;
@%p8 bra $L__BB159_11;
setp.eq.s64 %p9, %rd18, 0;
mov.f32 %f118, 0f00000000;
mov.f32 %f119, %f118;
@%p9 bra $L__BB159_9;
cvta.to.global.u64 %rd33, %rd18;
mul.lo.s32 %r59, %r11, %r46;
cvt.u64.u32 %rd34, %r59;
mul.lo.s32 %r60, %r12, %r40;
cvt.u64.u32 %rd35, %r60;
cvt.u64.u32 %rd36, %r2;
cvt.s64.s32 %rd37, %r4;
add.s64 %rd38, %rd36, %rd37;
add.s64 %rd39, %rd38, %rd34;
add.s64 %rd40, %rd39, %rd35;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd33, %rd41;
ld.global.f32 %f119, [%rd42];
$L__BB159_9:
setp.eq.s64 %p10, %rd20, 0;
setp.eq.s64 %p11, %rd19, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB159_11;
cvta.to.global.u64 %rd43, %rd20;
mul.lo.s32 %r61, %r11, %r46;
cvt.u64.u32 %rd44, %r61;
mul.lo.s32 %r62, %r12, %r40;
cvt.u64.u32 %rd45, %r62;
cvt.u64.u32 %rd46, %r2;
cvt.s64.s32 %rd47, %r4;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd44;
add.s64 %rd50, %rd49, %rd45;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd43, %rd51;
ld.global.f32 %f118, [%rd52];
$L__BB159_11:
shr.s32 %r63, %r3, 31;
shr.u32 %r64, %r63, 28;
add.s32 %r65, %r3, %r64;
shr.s32 %r286, %r65, 4;
shr.u32 %r66, %r30, 8;
setp.ge.s32 %p13, %r286, %r66;
mov.f32 %f122, %f123;
@%p13 bra $L__BB159_16;
and.b32 %r70, %r65, -16;
sub.s32 %r14, %r3, %r70;
shr.s32 %r71, %r14, 31;
shr.u32 %r72, %r71, 30;
add.s32 %r73, %r14, %r72;
shr.s32 %r74, %r73, 2;
shl.b32 %r75, %r74, 1;
shl.b32 %r76, %r74, 5;
and.b32 %r77, %r73, -4;
sub.s32 %r78, %r14, %r77;
shl.b32 %r79, %r78, 2;
add.s32 %r80, %r76, %r79;
cvt.s64.s32 %rd53, %r80;
cvt.s64.s32 %rd6, %r75;
cvt.s64.s32 %rd7, %r78;
shl.b32 %r285, %r286, 3;
add.s64 %rd54, %rd3, %rd53;
add.s64 %rd8, %rd54, 16;
mul.hi.u32 %r81, %r11, %r41;
add.s32 %r82, %r81, %r11;
shr.u32 %r83, %r82, %r42;
mad.lo.s32 %r84, %r83, %r44, %r286;
mad.lo.s32 %r85, %r283, %r38, %r84;
mad.lo.s32 %r86, %r4, %r34, %r85;
mul.wide.s32 %rd79, %r86, 144;
cvt.u64.u32 %rd55, %r75;
and.b64 %rd56, %rd55, 2;
or.b64 %rd57, %rd56, 8;
add.s64 %rd10, %rd3, %rd57;
add.s64 %rd58, %rd1, %rd53;
add.s64 %rd11, %rd58, 32;
add.s64 %rd12, %rd1, %rd57;
mul.lo.s32 %r87, %r284, %r39;
cvt.u64.u32 %rd59, %r87;
mul.lo.s32 %r88, %r11, %r45;
cvt.u64.u32 %rd60, %r88;
add.s64 %rd13, %rd59, %rd60;
mov.f32 %f122, 0f00000000;
cvta.to.global.u64 %rd61, %rd16;
shl.b64 %rd69, %rd7, 2;
mov.f32 %f123, %f122;
$L__BB159_13:
cvt.u64.u32 %rd62, %r285;
add.s64 %rd63, %rd13, %rd62;
add.s64 %rd64, %rd11, %rd79;
ld.global.nc.u32 %r125, [%rd64+-16];
ld.global.nc.u32 %r126, [%rd64];
add.s64 %rd65, %rd12, %rd79;
ld.global.nc.u16 %rs9, [%rd65+-4];
cvt.u32.u16 %r127, %rs9;
ld.global.nc.u16 %rs10, [%rd65];
cvt.u32.u16 %r128, %rs10;
ld.global.nc.u16 %rs11, [%rd65+4];
cvt.u32.u16 %r129, %rs11;
and.b32 %r130, %r127, 16191;
and.b32 %r131, %r129, 3855;
and.b32 %r132, %r127, 49344;
shr.u32 %r133, %r132, 2;
or.b32 %r134, %r131, %r133;
setp.gt.s32 %p14, %r14, 7;
and.b32 %r135, %r128, 16191;
shr.u32 %r136, %r129, 4;
and.b32 %r137, %r136, 3855;
and.b32 %r138, %r128, 49344;
shr.u32 %r139, %r138, 2;
or.b32 %r140, %r137, %r139;
add.s64 %rd66, %rd63, %rd6;
mul.lo.s64 %rd67, %rd66, 36;
add.s64 %rd68, %rd61, %rd67;
ld.global.nc.u32 %r18, [%rd68];
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f37, low;}
add.s64 %rd70, %rd68, %rd69;
ld.global.nc.u32 %r19, [%rd70+4];
ld.global.nc.u32 %r20, [%rd70+20];
ld.global.nc.u32 %r21, [%rd68+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f38, low;}
ld.global.nc.u32 %r22, [%rd70+40];
ld.global.nc.u32 %r23, [%rd70+56];
add.s64 %rd71, %rd1, %rd79;
and.b32 %r92, %r125, 252645135;
and.b32 %r96, %r126, 252645135;
mov.u32 %r118, 0;
dp4a.s32.s32 %r91, %r92, %r19, %r118;
dp4a.s32.s32 %r95, %r96, %r20, %r91;
mov.u32 %r120, 16843009;
dp4a.s32.s32 %r99, %r120, %r19, %r118;
dp4a.s32.s32 %r103, %r120, %r20, %r99;
selp.b32 %r141, %r134, %r130, %p14;
cvt.u16.u32 %rs12, %r141;
and.b32 %r142, %r141, 63;
mul.lo.s32 %r143, %r95, %r142;
cvt.rn.f32.s32 %f41, %r143;
fma.rn.ftz.f32 %f42, %f37, %f41, 0f00000000;
selp.b32 %r144, %r140, %r135, %p14;
cvt.u16.u32 %rs13, %r144;
and.b32 %r145, %r144, 63;
mul.lo.s32 %r146, %r103, %r145;
cvt.rn.f32.s32 %f43, %r146;
fma.rn.ftz.f32 %f44, %f37, %f43, 0f00000000;
shr.u32 %r147, %r125, 4;
and.b32 %r108, %r147, 252645135;
shr.u32 %r148, %r126, 4;
and.b32 %r112, %r148, 252645135;
dp4a.s32.s32 %r107, %r108, %r22, %r118;
dp4a.s32.s32 %r111, %r112, %r23, %r107;
dp4a.s32.s32 %r115, %r120, %r22, %r118;
dp4a.s32.s32 %r119, %r120, %r23, %r115;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r149, %rs14;
mul.lo.s32 %r150, %r111, %r149;
cvt.rn.f32.s32 %f45, %r150;
fma.rn.ftz.f32 %f46, %f38, %f45, %f42;
shr.u16 %rs15, %rs13, 8;
cvt.u32.u16 %r151, %rs15;
mul.lo.s32 %r152, %r119, %r151;
cvt.rn.f32.s32 %f47, %r152;
fma.rn.ftz.f32 %f48, %f38, %f47, %f44;
ld.global.nc.u32 %r123, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f40, high;}
mul.ftz.f32 %f49, %f46, %f39;
mul.ftz.f32 %f50, %f48, %f40;
sub.ftz.f32 %f51, %f49, %f50;
add.ftz.f32 %f123, %f123, %f51;
setp.eq.s64 %p15, %rd19, 0;
@%p15 bra $L__BB159_15;
add.s64 %rd72, %rd8, %rd79;
ld.global.u32 %r189, [%rd72];
ld.global.u32 %r190, [%rd72+16];
add.s64 %rd73, %rd10, %rd79;
ld.global.u16 %r191, [%rd73+-4];
ld.global.u16 %r192, [%rd73];
ld.global.u16 %r193, [%rd73+4];
and.b32 %r194, %r191, 16191;
and.b32 %r195, %r193, 3855;
and.b32 %r196, %r191, 49344;
shr.u32 %r197, %r196, 2;
or.b32 %r198, %r195, %r197;
and.b32 %r199, %r192, 16191;
shr.u32 %r200, %r193, 4;
and.b32 %r201, %r200, 3855;
and.b32 %r202, %r192, 49344;
shr.u32 %r203, %r202, 2;
or.b32 %r204, %r201, %r203;
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f52, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f53, low;}
add.s64 %rd74, %rd3, %rd79;
and.b32 %r156, %r189, 252645135;
and.b32 %r160, %r190, 252645135;
dp4a.s32.s32 %r155, %r156, %r19, %r118;
dp4a.s32.s32 %r159, %r160, %r20, %r155;
dp4a.s32.s32 %r163, %r120, %r19, %r118;
dp4a.s32.s32 %r167, %r120, %r20, %r163;
selp.b32 %r205, %r198, %r194, %p14;
cvt.u16.u32 %rs16, %r205;
and.b32 %r206, %r205, 63;
mul.lo.s32 %r207, %r159, %r206;
cvt.rn.f32.s32 %f56, %r207;
fma.rn.ftz.f32 %f57, %f52, %f56, 0f00000000;
selp.b32 %r208, %r204, %r199, %p14;
cvt.u16.u32 %rs17, %r208;
and.b32 %r209, %r208, 63;
mul.lo.s32 %r210, %r167, %r209;
cvt.rn.f32.s32 %f58, %r210;
fma.rn.ftz.f32 %f59, %f52, %f58, 0f00000000;
shr.u32 %r211, %r189, 4;
and.b32 %r172, %r211, 252645135;
shr.u32 %r212, %r190, 4;
and.b32 %r176, %r212, 252645135;
dp4a.s32.s32 %r171, %r172, %r22, %r118;
dp4a.s32.s32 %r175, %r176, %r23, %r171;
dp4a.s32.s32 %r179, %r120, %r22, %r118;
dp4a.s32.s32 %r183, %r120, %r23, %r179;
shr.u16 %rs18, %rs16, 8;
cvt.u32.u16 %r213, %rs18;
mul.lo.s32 %r214, %r175, %r213;
cvt.rn.f32.s32 %f60, %r214;
fma.rn.ftz.f32 %f61, %f53, %f60, %f57;
shr.u16 %rs19, %rs17, 8;
cvt.u32.u16 %r215, %rs19;
mul.lo.s32 %r216, %r183, %r215;
cvt.rn.f32.s32 %f62, %r216;
fma.rn.ftz.f32 %f63, %f53, %f62, %f59;
ld.global.u32 %r188, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f54, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r188;
cvt.f32.f16 %f55, high;}
mul.ftz.f32 %f64, %f61, %f54;
mul.ftz.f32 %f65, %f63, %f55;
sub.ftz.f32 %f66, %f64, %f65;
add.ftz.f32 %f122, %f122, %f66;
$L__BB159_15:
add.s32 %r285, %r285, 32;
add.s64 %rd79, %rd79, 576;
add.s32 %r286, %r286, 4;
setp.lt.s32 %p17, %r286, %r66;
@%p17 bra $L__BB159_13;
$L__BB159_16:
setp.eq.s32 %p18, %r1, 0;
@%p18 bra $L__BB159_19;
setp.eq.s64 %p19, %rd19, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r221, %r1, 7;
mov.u32 %r222, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r223, %r222, %r221;
shl.b32 %r224, %r2, 2;
add.s32 %r225, %r223, %r224;
st.shared.f32 [%r225+-128], %f123;
@%p19 bra $L__BB159_19;
shl.b32 %r227, %r26, 7;
mov.u32 %r228, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r229, %r228, %r227;
add.s32 %r231, %r229, %r224;
st.shared.f32 [%r231], %f122;
$L__BB159_19:
setp.ne.s32 %p20, %r1, 0;
bar.sync 0;
@%p20 bra $L__BB159_37;
setp.eq.s64 %p21, %rd19, 0;
shl.b32 %r234, %r2, 2;
mov.u32 %r235, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r236, %r235, %r234;
ld.shared.f32 %f13, [%r236];
@%p21 bra $L__BB159_22;
mov.u32 %r239, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r240, %r239, %r234;
ld.shared.f32 %f67, [%r240];
add.ftz.f32 %f122, %f122, %f67;
$L__BB159_22:
add.ftz.f32 %f68, %f123, %f13;
mov.b32 %r241, %f68;
mov.u32 %r242, 31;
mov.u32 %r243, 16;
mov.u32 %r244, -1;
shfl.sync.bfly.b32 %r245|%p22, %r241, %r243, %r242, %r244;
mov.b32 %f69, %r245;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r246, %f70;
mov.u32 %r247, 8;
shfl.sync.bfly.b32 %r248|%p23, %r246, %r247, %r242, %r244;
mov.b32 %f71, %r248;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r249, %f72;
mov.u32 %r250, 4;
shfl.sync.bfly.b32 %r251|%p24, %r249, %r250, %r242, %r244;
mov.b32 %f73, %r251;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r252, %f74;
mov.u32 %r253, 2;
shfl.sync.bfly.b32 %r254|%p25, %r252, %r253, %r242, %r244;
mov.b32 %f75, %r254;
add.ftz.f32 %f16, %f74, %f75;
mov.b32 %r255, %f16;
mov.u32 %r256, 1;
shfl.sync.bfly.b32 %r27|%p2, %r255, %r256, %r242, %r244;
@%p21 bra $L__BB159_24;
mov.b32 %r257, %f122;
shfl.sync.bfly.b32 %r261|%p27, %r257, %r243, %r242, %r244;
mov.b32 %f76, %r261;
add.ftz.f32 %f77, %f122, %f76;
mov.b32 %r262, %f77;
shfl.sync.bfly.b32 %r264|%p28, %r262, %r247, %r242, %r244;
mov.b32 %f78, %r264;
add.ftz.f32 %f79, %f77, %f78;
mov.b32 %r265, %f79;
shfl.sync.bfly.b32 %r267|%p29, %r265, %r250, %r242, %r244;
mov.b32 %f80, %r267;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r268, %f81;
shfl.sync.bfly.b32 %r270|%p30, %r268, %r253, %r242, %r244;
mov.b32 %f82, %r270;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r271, %f83;
shfl.sync.bfly.b32 %r273|%p31, %r271, %r256, %r242, %r244;
mov.b32 %f84, %r273;
add.ftz.f32 %f122, %f83, %f84;
$L__BB159_24:
setp.ne.s32 %p32, %r2, 0;
mov.b32 %f85, %r27;
add.ftz.f32 %f19, %f16, %f85;
@%p32 bra $L__BB159_37;
add.ftz.f32 %f127, %f119, %f19;
@%p21 bra $L__BB159_36;
add.ftz.f32 %f21, %f118, %f122;
setp.gt.s32 %p34, %r28, 2;
@%p34 bra $L__BB159_30;
setp.eq.s32 %p37, %r28, 1;
@%p37 bra $L__BB159_34;
setp.eq.s32 %p38, %r28, 2;
@%p38 bra $L__BB159_29;
bra.uni $L__BB159_35;
$L__BB159_29:
mul.ftz.f32 %f105, %f21, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f106, %f105;
add.ftz.f32 %f107, %f106, 0f3F800000;
div.approx.ftz.f32 %f108, %f21, %f107;
mul.ftz.f32 %f127, %f127, %f108;
bra.uni $L__BB159_36;
$L__BB159_30:
setp.eq.s32 %p35, %r28, 3;
@%p35 bra $L__BB159_33;
setp.ne.s32 %p36, %r28, 6;
@%p36 bra $L__BB159_35;
min.ftz.f32 %f86, %f21, %f28;
neg.ftz.f32 %f87, %f28;
min.ftz.f32 %f88, %f127, %f28;
max.ftz.f32 %f89, %f88, %f87;
mul.ftz.f32 %f90, %f86, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f91, %f90;
add.ftz.f32 %f92, %f91, 0f3F800000;
div.approx.ftz.f32 %f93, %f86, %f92;
mul.ftz.f32 %f127, %f89, %f93;
bra.uni $L__BB159_36;
$L__BB159_34:
mul.ftz.f32 %f109, %f21, 0f3F000000;
mul.ftz.f32 %f110, %f21, 0f3D372713;
fma.rn.ftz.f32 %f111, %f21, %f110, 0f3F800000;
mul.ftz.f32 %f112, %f21, 0f3F4C422A;
mul.ftz.f32 %f113, %f112, %f111;
tanh.approx.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
mul.ftz.f32 %f116, %f109, %f115;
mul.ftz.f32 %f127, %f127, %f116;
bra.uni $L__BB159_36;
$L__BB159_33:
mov.f32 %f94, 0f40E00000;
min.ftz.f32 %f95, %f21, %f94;
min.ftz.f32 %f96, %f127, %f94;
mov.f32 %f97, 0fC0E00000;
max.ftz.f32 %f98, %f96, %f97;
mul.ftz.f32 %f99, %f95, 0f3FD9DB23;
mul.ftz.f32 %f100, %f99, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f101, %f100;
add.ftz.f32 %f102, %f101, 0f3F800000;
div.approx.ftz.f32 %f103, %f95, %f102;
add.ftz.f32 %f104, %f98, 0f3F800000;
mul.ftz.f32 %f127, %f104, %f103;
bra.uni $L__BB159_36;
$L__BB159_35:
mul.ftz.f32 %f127, %f127, %f21;
$L__BB159_36:
ld.param.u32 %r282, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r281, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r280, %ctaid.z;
mad.lo.s32 %r278, %r5, %r282, %r4;
)PTX"
R"PTX(mad.lo.s32 %r279, %r280, %r281, %r278;
selp.b64 %rd75, %rd25, %rd26, %p1;
cvta.to.global.u64 %rd76, %rd75;
mul.wide.u32 %rd77, %r279, 4;
add.s64 %rd78, %rd76, %rd77;
st.global.f32 [%rd78], %f127;
$L__BB159_37:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .f32 %f<72>;
.reg .b32 %r<309>;
.reg .b64 %rd<55>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd15;
cvta.to.global.u64 %rd54, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r44, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r44, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r43, 8;
mov.u32 %r6, %ctaid.y;
setp.eq.s64 %p1, %rd12, 0;
@%p1 bra $L__BB160_2;
cvta.to.global.u64 %rd16, %rd12;
mul.wide.u32 %rd17, %r6, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r304, [%rd18];
mul.hi.u32 %r45, %r6, %r27;
add.s32 %r46, %r45, %r6;
shr.u32 %r47, %r46, %r28;
mul.lo.s32 %r48, %r47, %r29;
sub.s32 %r305, %r6, %r48;
bra.uni $L__BB160_3;
$L__BB160_2:
mul.hi.u32 %r49, %r6, %r31;
add.s32 %r50, %r49, %r6;
shr.u32 %r304, %r50, %r32;
mov.u32 %r305, %r6;
$L__BB160_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r51, %r12, %r37;
add.s32 %r52, %r51, %r12;
shr.u32 %r53, %r52, %r38;
mul.lo.s32 %r13, %r53, %r40;
mul.lo.s32 %r14, %r304, %r34;
mul.lo.s32 %r15, %r4, %r30;
shr.s32 %r54, %r3, 31;
shr.u32 %r55, %r54, 28;
add.s32 %r56, %r3, %r55;
shr.s32 %r308, %r56, 4;
setp.ge.s32 %p2, %r308, %r5;
mov.f32 %f71, 0f00000000;
@%p2 bra $L__BB160_9;
mul.lo.s32 %r57, %r305, %r35;
cvt.u64.u32 %rd19, %r57;
and.b32 %r61, %r56, -16;
sub.s32 %r17, %r3, %r61;
shr.s32 %r62, %r17, 31;
shr.u32 %r63, %r62, 30;
add.s32 %r64, %r17, %r63;
shr.s32 %r65, %r64, 2;
shl.b32 %r66, %r65, 1;
shl.b32 %r67, %r65, 5;
and.b32 %r68, %r64, -4;
sub.s32 %r69, %r17, %r68;
shl.b32 %r70, %r69, 2;
add.s32 %r71, %r67, %r70;
cvt.s64.s32 %rd3, %r71;
and.b32 %r72, %r65, 1;
cvt.u64.u32 %rd4, %r72;
cvt.s64.s32 %rd20, %r66;
mul.lo.s32 %r73, %r12, %r41;
cvt.u64.u32 %rd21, %r73;
add.s64 %rd22, %rd21, %rd20;
add.s64 %rd5, %rd22, %rd19;
cvt.s64.s32 %rd6, %r69;
not.b32 %r74, %r308;
add.s32 %r18, %r5, %r74;
and.b32 %r75, %r18, 4;
setp.ne.s32 %p3, %r75, 0;
mov.f32 %f71, 0f00000000;
@%p3 bra $L__BB160_6;
setp.gt.s32 %p4, %r17, 7;
shl.b32 %r112, %r308, 3;
cvt.u64.u32 %rd23, %r112;
add.s32 %r113, %r14, %r15;
add.s32 %r114, %r113, %r13;
add.s32 %r115, %r114, %r308;
mul.wide.s32 %rd24, %r115, 144;
add.s64 %rd25, %rd54, %rd24;
add.s64 %rd26, %rd25, %rd3;
ld.global.nc.u32 %r116, [%rd26+16];
ld.global.nc.u32 %r117, [%rd26+32];
shl.b64 %rd27, %rd4, 1;
add.s64 %rd28, %rd25, %rd27;
ld.global.nc.u16 %rs1, [%rd28+4];
cvt.u32.u16 %r118, %rs1;
ld.global.nc.u16 %rs2, [%rd28+8];
cvt.u32.u16 %r119, %rs2;
ld.global.nc.u16 %rs3, [%rd28+12];
cvt.u32.u16 %r120, %rs3;
and.b32 %r121, %r118, 16191;
and.b32 %r122, %r120, 3855;
and.b32 %r123, %r118, 49344;
shr.u32 %r124, %r123, 2;
or.b32 %r125, %r122, %r124;
and.b32 %r126, %r119, 16191;
shr.u32 %r127, %r120, 4;
and.b32 %r128, %r127, 3855;
and.b32 %r129, %r119, 49344;
shr.u32 %r130, %r129, 2;
or.b32 %r131, %r128, %r130;
add.s64 %rd29, %rd5, %rd23;
mul.lo.s64 %rd30, %rd29, 36;
add.s64 %rd31, %rd1, %rd30;
ld.global.nc.u32 %r76, [%rd31];
{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f11, low;}
shl.b64 %rd32, %rd6, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r80, [%rd33+4];
ld.global.nc.u32 %r84, [%rd33+20];
ld.global.nc.u32 %r77, [%rd31+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f12, low;}
ld.global.nc.u32 %r96, [%rd33+40];
ld.global.nc.u32 %r100, [%rd33+56];
and.b32 %r79, %r116, 252645135;
and.b32 %r83, %r117, 252645135;
mov.u32 %r105, 0;
dp4a.s32.s32 %r78, %r79, %r80, %r105;
dp4a.s32.s32 %r82, %r83, %r84, %r78;
mov.u32 %r107, 16843009;
dp4a.s32.s32 %r86, %r107, %r80, %r105;
dp4a.s32.s32 %r90, %r107, %r84, %r86;
selp.b32 %r132, %r125, %r121, %p4;
cvt.u16.u32 %rs4, %r132;
and.b32 %r133, %r132, 63;
mul.lo.s32 %r134, %r82, %r133;
cvt.rn.f32.s32 %f15, %r134;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
selp.b32 %r135, %r131, %r126, %p4;
cvt.u16.u32 %rs5, %r135;
and.b32 %r136, %r135, 63;
mul.lo.s32 %r137, %r90, %r136;
cvt.rn.f32.s32 %f17, %r137;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r138, %r116, 4;
and.b32 %r95, %r138, 252645135;
shr.u32 %r139, %r117, 4;
and.b32 %r99, %r139, 252645135;
dp4a.s32.s32 %r94, %r95, %r96, %r105;
dp4a.s32.s32 %r98, %r99, %r100, %r94;
dp4a.s32.s32 %r102, %r107, %r96, %r105;
dp4a.s32.s32 %r106, %r107, %r100, %r102;
shr.u16 %rs6, %rs4, 8;
cvt.u32.u16 %r140, %rs6;
mul.lo.s32 %r141, %r98, %r140;
cvt.rn.f32.s32 %f19, %r141;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
shr.u16 %rs7, %rs5, 8;
cvt.u32.u16 %r142, %rs7;
mul.lo.s32 %r143, %r106, %r142;
cvt.rn.f32.s32 %f21, %r143;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r110, [%rd25];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f71, %f25, 0f00000000;
add.s32 %r308, %r308, 4;
$L__BB160_6:
and.b32 %r144, %r18, -4;
setp.eq.s32 %p5, %r144, 0;
@%p5 bra $L__BB160_9;
add.s32 %r145, %r308, %r13;
add.s32 %r146, %r145, %r14;
add.s32 %r147, %r146, %r15;
mul.wide.s32 %rd7, %r147, 144;
shl.b32 %r148, %r308, 3;
add.s32 %r307, %r148, 32;
shl.b64 %rd34, %rd4, 1;
or.b64 %rd35, %rd34, %rd7;
or.b64 %rd8, %rd35, 8;
add.s64 %rd36, %rd7, %rd3;
add.s64 %rd9, %rd36, 16;
$L__BB160_8:
add.s32 %r221, %r307, -32;
cvt.u64.u32 %rd37, %r221;
add.s64 %rd38, %rd54, %rd9;
ld.global.nc.u32 %r222, [%rd38];
ld.global.nc.u32 %r223, [%rd38+16];
add.s64 %rd39, %rd54, %rd8;
ld.global.nc.u16 %rs8, [%rd39+-4];
cvt.u32.u16 %r224, %rs8;
ld.global.nc.u16 %rs9, [%rd39];
cvt.u32.u16 %r225, %rs9;
ld.global.nc.u16 %rs10, [%rd39+4];
cvt.u32.u16 %r226, %rs10;
and.b32 %r227, %r224, 16191;
and.b32 %r228, %r226, 3855;
and.b32 %r229, %r224, 49344;
shr.u32 %r230, %r229, 2;
or.b32 %r231, %r228, %r230;
setp.gt.s32 %p6, %r17, 7;
and.b32 %r232, %r225, 16191;
shr.u32 %r233, %r226, 4;
and.b32 %r234, %r233, 3855;
and.b32 %r235, %r225, 49344;
shr.u32 %r236, %r235, 2;
or.b32 %r237, %r234, %r236;
add.s64 %rd40, %rd5, %rd37;
mul.lo.s64 %rd41, %rd40, 36;
add.s64 %rd42, %rd1, %rd41;
ld.global.nc.u32 %r149, [%rd42];
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f26, low;}
shl.b64 %rd43, %rd6, 2;
add.s64 %rd44, %rd42, %rd43;
ld.global.nc.u32 %r153, [%rd44+4];
ld.global.nc.u32 %r157, [%rd44+20];
ld.global.nc.u32 %r150, [%rd42+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f27, low;}
ld.global.nc.u32 %r169, [%rd44+40];
ld.global.nc.u32 %r173, [%rd44+56];
add.s64 %rd45, %rd54, %rd7;
and.b32 %r152, %r222, 252645135;
and.b32 %r156, %r223, 252645135;
mov.u32 %r214, 0;
dp4a.s32.s32 %r151, %r152, %r153, %r214;
dp4a.s32.s32 %r155, %r156, %r157, %r151;
mov.u32 %r216, 16843009;
dp4a.s32.s32 %r159, %r216, %r153, %r214;
dp4a.s32.s32 %r163, %r216, %r157, %r159;
selp.b32 %r238, %r231, %r227, %p6;
cvt.u16.u32 %rs11, %r238;
and.b32 %r239, %r238, 63;
mul.lo.s32 %r240, %r155, %r239;
cvt.rn.f32.s32 %f34, %r240;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
selp.b32 %r241, %r237, %r232, %p6;
cvt.u16.u32 %rs12, %r241;
and.b32 %r242, %r241, 63;
mul.lo.s32 %r243, %r163, %r242;
cvt.rn.f32.s32 %f36, %r243;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r244, %r222, 4;
and.b32 %r168, %r244, 252645135;
shr.u32 %r245, %r223, 4;
and.b32 %r172, %r245, 252645135;
dp4a.s32.s32 %r167, %r168, %r169, %r214;
dp4a.s32.s32 %r171, %r172, %r173, %r167;
dp4a.s32.s32 %r175, %r216, %r169, %r214;
dp4a.s32.s32 %r179, %r216, %r173, %r175;
shr.u16 %rs13, %rs11, 8;
cvt.u32.u16 %r246, %rs13;
mul.lo.s32 %r247, %r171, %r246;
cvt.rn.f32.s32 %f38, %r247;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r248, %rs14;
mul.lo.s32 %r249, %r179, %r248;
cvt.rn.f32.s32 %f40, %r249;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r183, [%rd45];
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f71, %f44;
ld.global.nc.u32 %r250, [%rd38+576];
ld.global.nc.u32 %r251, [%rd38+592];
ld.global.nc.u16 %rs15, [%rd39+572];
cvt.u32.u16 %r252, %rs15;
ld.global.nc.u16 %rs16, [%rd39+576];
cvt.u32.u16 %r253, %rs16;
ld.global.nc.u16 %rs17, [%rd39+580];
cvt.u32.u16 %r254, %rs17;
and.b32 %r255, %r252, 16191;
and.b32 %r256, %r254, 3855;
and.b32 %r257, %r252, 49344;
shr.u32 %r258, %r257, 2;
or.b32 %r259, %r256, %r258;
and.b32 %r260, %r253, 16191;
shr.u32 %r261, %r254, 4;
and.b32 %r262, %r261, 3855;
and.b32 %r263, %r253, 49344;
shr.u32 %r264, %r263, 2;
or.b32 %r265, %r262, %r264;
cvt.u64.u32 %rd46, %r307;
add.s64 %rd47, %rd5, %rd46;
mul.lo.s64 %rd48, %rd47, 36;
add.s64 %rd49, %rd1, %rd48;
ld.global.nc.u32 %r185, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f30, low;}
add.s64 %rd50, %rd49, %rd43;
ld.global.nc.u32 %r189, [%rd50+4];
ld.global.nc.u32 %r193, [%rd50+20];
ld.global.nc.u32 %r186, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f31, low;}
ld.global.nc.u32 %r205, [%rd50+40];
ld.global.nc.u32 %r209, [%rd50+56];
and.b32 %r188, %r250, 252645135;
and.b32 %r192, %r251, 252645135;
dp4a.s32.s32 %r187, %r188, %r189, %r214;
dp4a.s32.s32 %r191, %r192, %r193, %r187;
dp4a.s32.s32 %r195, %r216, %r189, %r214;
dp4a.s32.s32 %r199, %r216, %r193, %r195;
selp.b32 %r266, %r259, %r255, %p6;
cvt.u16.u32 %rs18, %r266;
and.b32 %r267, %r266, 63;
mul.lo.s32 %r268, %r191, %r267;
cvt.rn.f32.s32 %f46, %r268;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
selp.b32 %r269, %r265, %r260, %p6;
cvt.u16.u32 %rs19, %r269;
and.b32 %r270, %r269, 63;
mul.lo.s32 %r271, %r199, %r270;
cvt.rn.f32.s32 %f48, %r271;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r272, %r250, 4;
and.b32 %r204, %r272, 252645135;
shr.u32 %r273, %r251, 4;
and.b32 %r208, %r273, 252645135;
dp4a.s32.s32 %r203, %r204, %r205, %r214;
dp4a.s32.s32 %r207, %r208, %r209, %r203;
dp4a.s32.s32 %r211, %r216, %r205, %r214;
dp4a.s32.s32 %r215, %r216, %r209, %r211;
shr.u16 %rs20, %rs18, 8;
cvt.u32.u16 %r274, %rs20;
mul.lo.s32 %r275, %r207, %r274;
cvt.rn.f32.s32 %f50, %r275;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
shr.u16 %rs21, %rs19, 8;
cvt.u32.u16 %r276, %rs21;
mul.lo.s32 %r277, %r215, %r276;
cvt.rn.f32.s32 %f52, %r277;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r219, [%rd45+576];
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f71, %f45, %f56;
add.s64 %rd54, %rd54, 1152;
add.s32 %r307, %r307, 64;
add.s32 %r308, %r308, 8;
setp.lt.s32 %p7, %r308, %r5;
@%p7 bra $L__BB160_8;
$L__BB160_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB160_11;
shl.b32 %r278, %r1, 7;
mov.u32 %r279, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r280, %r279, %r278;
shl.b32 %r281, %r2, 2;
add.s32 %r282, %r280, %r281;
st.shared.f32 [%r282+-128], %f71;
$L__BB160_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB160_14;
mad.lo.s32 %r283, %r6, %r36, %r4;
mad.lo.s32 %r26, %r12, %r42, %r283;
shl.b32 %r284, %r2, 2;
mov.u32 %r285, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r286, %r285, %r284;
mov.u32 %r287, 2;
ld.shared.f32 %f57, [%r286];
add.ftz.f32 %f58, %f71, %f57;
mov.b32 %r288, %f58;
mov.u32 %r289, 31;
mov.u32 %r290, 16;
mov.u32 %r291, -1;
shfl.sync.bfly.b32 %r292|%p10, %r288, %r290, %r289, %r291;
mov.b32 %f59, %r292;
add.ftz.f32 %f60, %f58, %f59;
mov.b32 %r293, %f60;
mov.u32 %r294, 8;
shfl.sync.bfly.b32 %r295|%p11, %r293, %r294, %r289, %r291;
mov.b32 %f61, %r295;
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r296, %f62;
mov.u32 %r297, 4;
shfl.sync.bfly.b32 %r298|%p12, %r296, %r297, %r289, %r291;
mov.b32 %f63, %r298;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r299, %f64;
shfl.sync.bfly.b32 %r300|%p13, %r299, %r287, %r289, %r291;
mov.b32 %f65, %r300;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r301, %f66;
mov.u32 %r302, 1;
shfl.sync.bfly.b32 %r303|%p14, %r301, %r302, %r289, %r291;
mov.b32 %f67, %r303;
add.ftz.f32 %f7, %f66, %f67;
setp.ne.s32 %p15, %r2, 0;
@%p15 bra $L__BB160_14;
cvta.to.global.u64 %rd51, %rd13;
mul.wide.u32 %rd52, %r26, 4;
add.s64 %rd53, %rd51, %rd52;
st.global.f32 [%rd53], %f7;
$L__BB160_14:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<29>;
.reg .f32 %f<113>;
.reg .b32 %r<297>;
.reg .b64 %rd<88>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[128];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r48, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r48, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd25, 0;
mov.u32 %r49, %nctaid.y;
add.s32 %r50, %r49, -1;
mov.u32 %r51, %ctaid.y;
setp.eq.s32 %p4, %r51, %r50;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r51, %p1;
mov.u32 %r293, 0;
selp.b64 %rd30, %rd25, %rd29, %p1;
cvta.to.global.u64 %rd1, %rd30;
@%p1 bra $L__BB187_4;
setp.eq.s64 %p5, %rd19, 0;
@%p5 bra $L__BB187_3;
cvta.to.global.u64 %rd31, %rd19;
mul.wide.u32 %rd32, %r5, 4;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r293, [%rd33];
bra.uni $L__BB187_4;
$L__BB187_3:
mul.hi.u32 %r52, %r5, %r35;
add.s32 %r53, %r52, %r5;
shr.u32 %r293, %r53, %r36;
$L__BB187_4:
setp.eq.s64 %p6, %rd19, 0;
mov.u32 %r294, %r5;
@%p6 bra $L__BB187_6;
mul.hi.u32 %r54, %r5, %r31;
add.s32 %r55, %r54, %r5;
shr.u32 %r56, %r55, %r32;
mul.lo.s32 %r57, %r56, %r33;
sub.s32 %r294, %r5, %r57;
$L__BB187_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd34, %rd26, %rd21, %p1;
cvta.to.global.u64 %rd3, %rd34;
selp.b32 %r12, %r5, %r293, %p6;
or.b32 %r58, %r2, %r1;
setp.ne.s32 %p8, %r58, 0;
mov.f32 %f107, 0f00000000;
mov.f32 %f103, %f107;
mov.f32 %f104, %f107;
@%p8 bra $L__BB187_11;
setp.eq.s64 %p9, %rd20, 0;
mov.f32 %f103, 0f00000000;
mov.f32 %f104, %f103;
@%p9 bra $L__BB187_9;
cvta.to.global.u64 %rd35, %rd20;
mul.lo.s32 %r59, %r11, %r46;
cvt.u64.u32 %rd36, %r59;
mul.lo.s32 %r60, %r12, %r40;
cvt.u64.u32 %rd37, %r60;
cvt.u64.u32 %rd38, %r2;
cvt.s64.s32 %rd39, %r4;
add.s64 %rd40, %rd38, %rd39;
add.s64 %rd41, %rd40, %rd36;
add.s64 %rd42, %rd41, %rd37;
shl.b64 %rd43, %rd42, 2;
add.s64 %rd44, %rd35, %rd43;
ld.global.f32 %f104, [%rd44];
$L__BB187_9:
setp.eq.s64 %p10, %rd22, 0;
setp.eq.s64 %p11, %rd21, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB187_11;
cvta.to.global.u64 %rd45, %rd22;
mul.lo.s32 %r61, %r11, %r46;
cvt.u64.u32 %rd46, %r61;
mul.lo.s32 %r62, %r12, %r40;
cvt.u64.u32 %rd47, %r62;
cvt.u64.u32 %rd48, %r2;
cvt.s64.s32 %rd49, %r4;
add.s64 %rd50, %rd48, %rd49;
add.s64 %rd51, %rd50, %rd46;
add.s64 %rd52, %rd51, %rd47;
shl.b64 %rd53, %rd52, 2;
add.s64 %rd54, %rd45, %rd53;
ld.global.f32 %f103, [%rd54];
$L__BB187_11:
shr.s32 %r63, %r3, 31;
shr.u32 %r64, %r63, 28;
add.s32 %r65, %r3, %r64;
shr.s32 %r296, %r65, 4;
shr.u32 %r66, %r30, 8;
setp.ge.s32 %p13, %r296, %r66;
mov.f32 %f109, %f107;
@%p13 bra $L__BB187_16;
and.b32 %r70, %r65, -16;
sub.s32 %r71, %r3, %r70;
shl.b32 %r72, %r71, 1;
shr.s32 %r73, %r71, 31;
shr.u32 %r74, %r73, 29;
add.s32 %r75, %r71, %r74;
shr.s32 %r76, %r75, 3;
shl.b32 %r77, %r76, 2;
shr.s32 %r78, %r72, 31;
shr.u32 %r79, %r78, 28;
add.s32 %r80, %r72, %r79;
and.b32 %r81, %r80, -16;
sub.s32 %r82, %r72, %r81;
shr.s32 %r83, %r82, 31;
shr.u32 %r84, %r83, 29;
add.s32 %r85, %r82, %r84;
shr.s32 %r86, %r85, 3;
add.s32 %r87, %r86, %r77;
and.b32 %r88, %r75, -8;
shr.u32 %r89, %r83, 30;
add.s32 %r90, %r82, %r89;
shr.s32 %r91, %r90, 2;
add.s32 %r92, %r91, %r88;
shl.b32 %r14, %r86, 1;
shr.u32 %r93, %r78, 29;
add.s32 %r94, %r72, %r93;
and.b32 %r95, %r94, -8;
sub.s32 %r96, %r72, %r95;
add.s32 %r97, %r88, %r96;
cvt.s64.s32 %rd55, %r92;
shl.b32 %r98, %r71, 2;
shl.b32 %r99, %r97, 1;
cvt.s64.s32 %rd6, %r96;
cvt.s64.s32 %rd7, %r87;
shl.b32 %r295, %r296, 3;
mul.wide.s32 %rd56, %r98, 2;
add.s64 %rd57, %rd1, %rd56;
add.s64 %rd8, %rd57, 6;
mul.hi.u32 %r100, %r11, %r41;
add.s32 %r101, %r100, %r11;
shr.u32 %r102, %r101, %r42;
mad.lo.s32 %r103, %r102, %r44, %r296;
mad.lo.s32 %r104, %r293, %r38, %r103;
mad.lo.s32 %r105, %r4, %r34, %r104;
mul.wide.s32 %rd87, %r105, 210;
add.s64 %rd10, %rd3, %rd56;
mul.wide.s32 %rd58, %r99, 2;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd11, %rd59, 134;
add.s64 %rd60, %rd1, %rd55;
add.s64 %rd12, %rd60, 196;
add.s64 %rd61, %rd3, %rd58;
add.s64 %rd13, %rd61, 128;
add.s64 %rd62, %rd3, %rd55;
add.s64 %rd14, %rd62, 192;
mul.lo.s32 %r106, %r294, %r39;
cvt.u64.u32 %rd63, %r106;
mul.lo.s32 %r107, %r11, %r45;
cvt.u64.u32 %rd64, %r107;
add.s64 %rd15, %rd63, %rd64;
mov.f32 %f109, 0f00000000;
cvta.to.global.u64 %rd65, %rd18;
shl.b64 %rd73, %rd6, 2;
mov.f32 %f107, %f109;
$L__BB187_13:
cvt.u64.u32 %rd66, %r295;
add.s64 %rd67, %rd15, %rd66;
add.s64 %rd68, %rd8, %rd87;
ld.global.nc.u16 %rs10, [%rd68+-6];
ld.global.nc.u16 %rs11, [%rd68+-4];
mov.b32 %r142, {%rs10, %rs11};
add.s64 %rd69, %rd11, %rd87;
ld.global.nc.u16 %rs12, [%rd69+-6];
ld.global.nc.u16 %rs13, [%rd69+-4];
mov.b32 %r143, {%rs12, %rs13};
shr.s32 %r144, %r143, %r14;
ld.global.nc.u16 %rs14, [%rd68+-2];
ld.global.nc.u16 %rs15, [%rd68];
mov.b32 %r145, {%rs14, %rs15};
ld.global.nc.u16 %rs16, [%rd69+-2];
ld.global.nc.u16 %rs17, [%rd69];
mov.b32 %r146, {%rs16, %rs17};
shr.s32 %r147, %r146, %r14;
add.s64 %rd70, %rd67, %rd7;
mul.lo.s64 %rd71, %rd70, 36;
add.s64 %rd72, %rd65, %rd71;
add.s64 %rd74, %rd72, %rd73;
ld.global.nc.u32 %r18, [%rd74+4];
ld.global.nc.u32 %r19, [%rd74+8];
ld.global.nc.u32 %r20, [%rd72];
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f37, low;}
ld.global.nc.u32 %r21, [%rd74+76];
ld.global.nc.u32 %r22, [%rd74+80];
ld.global.nc.u32 %r23, [%rd72+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f38, low;}
add.s64 %rd75, %rd1, %rd87;
ld.global.nc.u16 %rs9, [%rd75+208];
{ cvt.f32.f16 %f39, %rs9;}
add.s64 %rd76, %rd12, %rd87;
ld.global.nc.u8 %rs18, [%rd76+-4];
cvt.u32.u16 %r148, %rs18;
cvt.s32.s8 %r149, %r148;
and.b32 %r150, %r142, 252645135;
shl.b32 %r151, %r144, 4;
and.b32 %r152, %r151, 808464432;
or.b32 %r111, %r152, %r150;
mov.u32 %r129, 0;
dp4a.s32.s32 %r110, %r111, %r18, %r129;
mov.u32 %r139, -522133280;
dp4a.s32.s32 %r114, %r139, %r18, %r110;
and.b32 %r153, %r145, 252645135;
shl.b32 %r154, %r147, 4;
and.b32 %r155, %r154, 808464432;
or.b32 %r119, %r155, %r153;
dp4a.s32.s32 %r118, %r119, %r19, %r114;
dp4a.s32.s32 %r122, %r139, %r19, %r118;
mul.lo.s32 %r156, %r122, %r149;
cvt.rn.f32.s32 %f40, %r156;
ld.global.nc.u8 %rs19, [%rd76];
cvt.u32.u16 %r157, %rs19;
cvt.s32.s8 %r158, %r157;
fma.rn.ftz.f32 %f41, %f37, %f40, 0f00000000;
shr.u32 %r159, %r142, 4;
and.b32 %r160, %r159, 252645135;
and.b32 %r161, %r144, 808464432;
or.b32 %r127, %r161, %r160;
dp4a.s32.s32 %r126, %r127, %r21, %r129;
dp4a.s32.s32 %r130, %r139, %r21, %r126;
shr.u32 %r162, %r145, 4;
and.b32 %r163, %r162, 252645135;
and.b32 %r164, %r147, 808464432;
or.b32 %r135, %r164, %r163;
dp4a.s32.s32 %r134, %r135, %r22, %r130;
dp4a.s32.s32 %r138, %r139, %r22, %r134;
mul.lo.s32 %r165, %r138, %r158;
cvt.rn.f32.s32 %f42, %r165;
fma.rn.ftz.f32 %f43, %f38, %f42, %f41;
fma.rn.ftz.f32 %f109, %f39, %f43, %f109;
setp.eq.s64 %p14, %rd21, 0;
@%p14 bra $L__BB187_15;
add.s64 %rd77, %rd10, %rd87;
ld.global.u16 %rs21, [%rd77];
ld.global.u16 %rs22, [%rd77+2];
mov.b32 %r200, {%rs21, %rs22};
add.s64 %rd78, %rd13, %rd87;
ld.global.u16 %rs23, [%rd78];
ld.global.u16 %rs24, [%rd78+2];
mov.b32 %r201, {%rs23, %rs24};
shr.s32 %r202, %r201, %r14;
ld.global.u16 %rs25, [%rd77+4];
ld.global.u16 %rs26, [%rd77+6];
mov.b32 %r203, {%rs25, %rs26};
ld.global.u16 %rs27, [%rd78+4];
ld.global.u16 %rs28, [%rd78+6];
mov.b32 %r204, {%rs27, %rs28};
shr.s32 %r205, %r204, %r14;
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f44, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f45, low;}
add.s64 %rd79, %rd3, %rd87;
ld.global.u16 %rs20, [%rd79+208];
{ cvt.f32.f16 %f46, %rs20;}
add.s64 %rd80, %rd14, %rd87;
ld.global.s8 %r206, [%rd80];
and.b32 %r207, %r200, 252645135;
shl.b32 %r208, %r202, 4;
and.b32 %r209, %r208, 808464432;
or.b32 %r169, %r209, %r207;
dp4a.s32.s32 %r168, %r169, %r18, %r129;
dp4a.s32.s32 %r172, %r139, %r18, %r168;
and.b32 %r210, %r203, 252645135;
shl.b32 %r211, %r205, 4;
and.b32 %r212, %r211, 808464432;
or.b32 %r177, %r212, %r210;
dp4a.s32.s32 %r176, %r177, %r19, %r172;
dp4a.s32.s32 %r180, %r139, %r19, %r176;
mul.lo.s32 %r213, %r180, %r206;
cvt.rn.f32.s32 %f47, %r213;
ld.global.s8 %r214, [%rd80+4];
fma.rn.ftz.f32 %f48, %f44, %f47, 0f00000000;
shr.u32 %r215, %r200, 4;
and.b32 %r216, %r215, 252645135;
and.b32 %r217, %r202, 808464432;
or.b32 %r185, %r217, %r216;
dp4a.s32.s32 %r184, %r185, %r21, %r129;
dp4a.s32.s32 %r188, %r139, %r21, %r184;
shr.u32 %r218, %r203, 4;
and.b32 %r219, %r218, 252645135;
and.b32 %r220, %r205, 808464432;
or.b32 %r193, %r220, %r219;
dp4a.s32.s32 %r192, %r193, %r22, %r188;
dp4a.s32.s32 %r196, %r139, %r22, %r192;
mul.lo.s32 %r221, %r196, %r214;
cvt.rn.f32.s32 %f49, %r221;
fma.rn.ftz.f32 %f50, %f45, %f49, %f48;
fma.rn.ftz.f32 %f107, %f46, %f50, %f107;
$L__BB187_15:
add.s32 %r295, %r295, 32;
add.s64 %rd87, %rd87, 840;
add.s32 %r296, %r296, 4;
setp.lt.s32 %p15, %r296, %r66;
@%p15 bra $L__BB187_13;
$L__BB187_16:
setp.eq.s32 %p16, %r1, 0;
@%p16 bra $L__BB187_19;
setp.eq.s64 %p17, %rd21, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r226, %r1, 7;
mov.u32 %r227, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r228, %r227, %r226;
shl.b32 %r229, %r2, 2;
add.s32 %r230, %r228, %r229;
st.shared.f32 [%r230+-128], %f109;
@%p17 bra $L__BB187_19;
shl.b32 %r232, %r26, 7;
mov.u32 %r233, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r234, %r233, %r232;
add.s32 %r236, %r234, %r229;
st.shared.f32 [%r236], %f107;
$L__BB187_19:
setp.ne.s32 %p18, %r1, 0;
bar.sync 0;
@%p18 bra $L__BB187_37;
setp.eq.s64 %p19, %rd21, 0;
shl.b32 %r239, %r2, 2;
mov.u32 %r240, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r241, %r240, %r239;
ld.shared.f32 %f13, [%r241];
@%p19 bra $L__BB187_22;
mov.u32 %r244, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r245, %r244, %r239;
ld.shared.f32 %f51, [%r245];
add.ftz.f32 %f107, %f107, %f51;
$L__BB187_22:
add.ftz.f32 %f52, %f109, %f13;
mov.b32 %r246, %f52;
mov.u32 %r247, 31;
mov.u32 %r248, 16;
mov.u32 %r249, -1;
shfl.sync.bfly.b32 %r250|%p20, %r246, %r248, %r247, %r249;
mov.b32 %f53, %r250;
add.ftz.f32 %f54, %f52, %f53;
mov.b32 %r251, %f54;
mov.u32 %r252, 8;
shfl.sync.bfly.b32 %r253|%p21, %r251, %r252, %r247, %r249;
mov.b32 %f55, %r253;
add.ftz.f32 %f56, %f54, %f55;
mov.b32 %r254, %f56;
mov.u32 %r255, 4;
shfl.sync.bfly.b32 %r256|%p22, %r254, %r255, %r247, %r249;
mov.b32 %f57, %r256;
add.ftz.f32 %f58, %f56, %f57;
mov.b32 %r257, %f58;
mov.u32 %r258, 2;
shfl.sync.bfly.b32 %r259|%p23, %r257, %r258, %r247, %r249;
mov.b32 %f59, %r259;
add.ftz.f32 %f16, %f58, %f59;
mov.b32 %r260, %f16;
mov.u32 %r261, 1;
shfl.sync.bfly.b32 %r27|%p2, %r260, %r261, %r247, %r249;
@%p19 bra $L__BB187_24;
mov.b32 %r262, %f107;
shfl.sync.bfly.b32 %r266|%p25, %r262, %r248, %r247, %r249;
mov.b32 %f60, %r266;
add.ftz.f32 %f61, %f107, %f60;
mov.b32 %r267, %f61;
shfl.sync.bfly.b32 %r269|%p26, %r267, %r252, %r247, %r249;
mov.b32 %f62, %r269;
add.ftz.f32 %f63, %f61, %f62;
mov.b32 %r270, %f63;
shfl.sync.bfly.b32 %r272|%p27, %r270, %r255, %r247, %r249;
mov.b32 %f64, %r272;
add.ftz.f32 %f65, %f63, %f64;
mov.b32 %r273, %f65;
shfl.sync.bfly.b32 %r275|%p28, %r273, %r258, %r247, %r249;
mov.b32 %f66, %r275;
add.ftz.f32 %f67, %f65, %f66;
mov.b32 %r276, %f67;
shfl.sync.bfly.b32 %r278|%p29, %r276, %r261, %r247, %r249;
mov.b32 %f68, %r278;
add.ftz.f32 %f107, %f67, %f68;
$L__BB187_24:
setp.ne.s32 %p30, %r2, 0;
mov.b32 %f69, %r27;
add.ftz.f32 %f19, %f16, %f69;
@%p30 bra $L__BB187_37;
add.ftz.f32 %f112, %f104, %f19;
@%p19 bra $L__BB187_36;
add.ftz.f32 %f21, %f103, %f107;
setp.gt.s32 %p32, %r28, 2;
@%p32 bra $L__BB187_30;
setp.eq.s32 %p35, %r28, 1;
@%p35 bra $L__BB187_34;
setp.eq.s32 %p36, %r28, 2;
@%p36 bra $L__BB187_29;
bra.uni $L__BB187_35;
$L__BB187_29:
mul.ftz.f32 %f89, %f21, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f90, %f89;
add.ftz.f32 %f91, %f90, 0f3F800000;
div.approx.ftz.f32 %f92, %f21, %f91;
mul.ftz.f32 %f112, %f112, %f92;
bra.uni $L__BB187_36;
$L__BB187_30:
setp.eq.s32 %p33, %r28, 3;
@%p33 bra $L__BB187_33;
setp.ne.s32 %p34, %r28, 6;
@%p34 bra $L__BB187_35;
ld.param.f32 %f101, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
min.ftz.f32 %f70, %f21, %f101;
neg.ftz.f32 %f71, %f101;
min.ftz.f32 %f72, %f112, %f101;
max.ftz.f32 %f73, %f72, %f71;
mul.ftz.f32 %f74, %f70, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f75, %f74;
add.ftz.f32 %f76, %f75, 0f3F800000;
div.approx.ftz.f32 %f77, %f70, %f76;
mul.ftz.f32 %f112, %f73, %f77;
bra.uni $L__BB187_36;
$L__BB187_34:
mul.ftz.f32 %f93, %f21, 0f3F000000;
mul.ftz.f32 %f94, %f21, 0f3D372713;
fma.rn.ftz.f32 %f95, %f21, %f94, 0f3F800000;
mul.ftz.f32 %f96, %f21, 0f3F4C422A;
mul.ftz.f32 %f97, %f96, %f95;
tanh.approx.f32 %f98, %f97;
add.ftz.f32 %f99, %f98, 0f3F800000;
mul.ftz.f32 %f100, %f93, %f99;
mul.ftz.f32 %f112, %f112, %f100;
bra.uni $L__BB187_36;
$L__BB187_33:
mov.f32 %f78, 0f40E00000;
min.ftz.f32 %f79, %f21, %f78;
min.ftz.f32 %f80, %f112, %f78;
mov.f32 %f81, 0fC0E00000;
max.ftz.f32 %f82, %f80, %f81;
mul.ftz.f32 %f83, %f79, 0f3FD9DB23;
mul.ftz.f32 %f84, %f83, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f85, %f84;
add.ftz.f32 %f86, %f85, 0f3F800000;
div.approx.ftz.f32 %f87, %f79, %f86;
add.ftz.f32 %f88, %f82, 0f3F800000;
mul.ftz.f32 %f112, %f88, %f87;
bra.uni $L__BB187_36;
$L__BB187_35:
mul.ftz.f32 %f112, %f112, %f21;
$L__BB187_36:
mov.u32 %r292, %ctaid.y;
ld.param.u64 %rd86, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
mov.u32 %r291, %ctaid.x;
ld.param.u32 %r290, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r289, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r288, %ctaid.z;
and.pred %p40, %p4, %p3;
mov.u32 %r287, %nctaid.y;
add.s32 %r286, %r287, -1;
ld.param.u64 %rd85, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
setp.ne.s64 %p39, %rd85, 0;
setp.eq.s32 %p38, %r292, %r286;
and.pred %p37, %p38, %p39;
selp.b32 %r285, 0, %r292, %p37;
mad.lo.s32 %r283, %r285, %r290, %r291;
mad.lo.s32 %r284, %r288, %r289, %r283;
selp.b64 %rd81, %rd86, %rd28, %p37;
cvta.to.global.u64 %rd82, %rd81;
mul.wide.u32 %rd83, %r284, 4;
add.s64 %rd84, %rd82, %rd83;
st.global.f32 [%rd84], %f112;
$L__BB187_37:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .f32 %f<27>;
.reg .b32 %r<177>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r24, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r23, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
mov.u32 %r1, %tid.y;
shl.b32 %r38, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r38, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r37, 8;
mov.u32 %r6, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB188_2;
cvta.to.global.u64 %rd17, %rd15;
mul.wide.u32 %rd18, %r6, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r173, [%rd19];
mul.hi.u32 %r39, %r6, %r21;
add.s32 %r40, %r39, %r6;
shr.u32 %r41, %r40, %r22;
mul.lo.s32 %r42, %r41, %r23;
sub.s32 %r174, %r6, %r42;
bra.uni $L__BB188_3;
$L__BB188_2:
mul.hi.u32 %r43, %r6, %r25;
add.s32 %r44, %r43, %r6;
shr.u32 %r173, %r44, %r26;
mov.u32 %r174, %r6;
$L__BB188_3:
mov.u32 %r12, %ctaid.z;
shr.s32 %r45, %r3, 31;
shr.u32 %r46, %r45, 28;
add.s32 %r47, %r3, %r46;
shr.s32 %r176, %r47, 4;
setp.ge.s32 %p2, %r176, %r5;
mov.f32 %f26, 0f00000000;
@%p2 bra $L__BB188_6;
cvta.to.global.u64 %rd20, %rd13;
and.b32 %r51, %r47, -16;
sub.s32 %r52, %r3, %r51;
shl.b32 %r53, %r52, 1;
shr.s32 %r54, %r52, 31;
shr.u32 %r55, %r54, 29;
add.s32 %r56, %r52, %r55;
shr.s32 %r57, %r56, 3;
shl.b32 %r58, %r57, 2;
shr.s32 %r59, %r53, 31;
shr.u32 %r60, %r59, 28;
add.s32 %r61, %r53, %r60;
and.b32 %r62, %r61, -16;
sub.s32 %r63, %r53, %r62;
shr.s32 %r64, %r63, 31;
shr.u32 %r65, %r64, 29;
add.s32 %r66, %r63, %r65;
shr.s32 %r67, %r66, 3;
add.s32 %r68, %r67, %r58;
and.b32 %r69, %r56, -8;
shr.u32 %r70, %r64, 30;
add.s32 %r71, %r63, %r70;
shr.s32 %r72, %r71, 2;
add.s32 %r73, %r72, %r69;
shl.b32 %r14, %r67, 1;
shr.u32 %r74, %r59, 29;
add.s32 %r75, %r53, %r74;
and.b32 %r76, %r75, -8;
sub.s32 %r77, %r53, %r76;
add.s32 %r78, %r69, %r77;
cvt.s64.s32 %rd21, %r73;
shl.b32 %r79, %r52, 2;
shl.b32 %r80, %r78, 1;
cvt.s64.s32 %rd1, %r77;
cvt.s64.s32 %rd2, %r68;
shl.b32 %r175, %r176, 3;
mul.hi.u32 %r81, %r12, %r31;
add.s32 %r82, %r81, %r12;
shr.u32 %r83, %r82, %r32;
mad.lo.s32 %r84, %r83, %r34, %r176;
mad.lo.s32 %r85, %r173, %r28, %r84;
mad.lo.s32 %r86, %r4, %r24, %r85;
mul.wide.s32 %rd22, %r86, 210;
add.s64 %rd23, %rd22, %rd21;
add.s64 %rd24, %rd20, %rd23;
add.s64 %rd42, %rd24, 196;
add.s64 %rd41, %rd20, %rd22;
mul.wide.s32 %rd25, %r79, 2;
or.b64 %rd5, %rd25, 6;
mul.wide.s32 %rd26, %r80, 2;
add.s64 %rd6, %rd26, 128;
cvta.to.global.u64 %rd7, %rd14;
mul.lo.s32 %r87, %r174, %r29;
cvt.u64.u32 %rd27, %r87;
mul.lo.s32 %r88, %r12, %r35;
cvt.u64.u32 %rd28, %r88;
add.s64 %rd8, %rd27, %rd28;
mov.f32 %f26, 0f00000000;
shl.b64 %rd36, %rd1, 2;
$L__BB188_5:
cvt.u64.u32 %rd29, %r175;
add.s64 %rd30, %rd8, %rd29;
add.s64 %rd31, %rd41, %rd5;
ld.global.nc.u16 %rs2, [%rd31+-6];
ld.global.nc.u16 %rs3, [%rd31+-4];
mov.b32 %r123, {%rs2, %rs3};
add.s64 %rd32, %rd41, %rd6;
ld.global.nc.u16 %rs4, [%rd32];
ld.global.nc.u16 %rs5, [%rd32+2];
mov.b32 %r124, {%rs4, %rs5};
shr.s32 %r125, %r124, %r14;
ld.global.nc.u16 %rs6, [%rd31+-2];
ld.global.nc.u16 %rs7, [%rd31];
mov.b32 %r126, {%rs6, %rs7};
ld.global.nc.u16 %rs8, [%rd32+4];
ld.global.nc.u16 %rs9, [%rd32+6];
mov.b32 %r127, {%rs8, %rs9};
shr.s32 %r128, %r127, %r14;
add.s64 %rd33, %rd30, %rd2;
mul.lo.s64 %rd34, %rd33, 36;
add.s64 %rd35, %rd7, %rd34;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.u32 %r93, [%rd37+4];
ld.global.nc.u32 %r101, [%rd37+8];
ld.global.nc.u32 %r89, [%rd35];
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r109, [%rd37+76];
ld.global.nc.u32 %r117, [%rd37+80];
ld.global.nc.u32 %r90, [%rd35+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd41+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd42+-4];
cvt.u32.u16 %r129, %rs10;
cvt.s32.s8 %r130, %r129;
and.b32 %r131, %r123, 252645135;
shl.b32 %r132, %r125, 4;
and.b32 %r133, %r132, 808464432;
or.b32 %r92, %r133, %r131;
mov.u32 %r110, 0;
dp4a.s32.s32 %r91, %r92, %r93, %r110;
mov.u32 %r120, -522133280;
dp4a.s32.s32 %r95, %r120, %r93, %r91;
and.b32 %r134, %r126, 252645135;
shl.b32 %r135, %r128, 4;
and.b32 %r136, %r135, 808464432;
or.b32 %r100, %r136, %r134;
dp4a.s32.s32 %r99, %r100, %r101, %r95;
dp4a.s32.s32 %r103, %r120, %r101, %r99;
mul.lo.s32 %r137, %r103, %r130;
cvt.rn.f32.s32 %f10, %r137;
ld.global.nc.u8 %rs11, [%rd42];
cvt.u32.u16 %r138, %rs11;
cvt.s32.s8 %r139, %r138;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r140, %r123, 4;
and.b32 %r141, %r140, 252645135;
and.b32 %r142, %r125, 808464432;
or.b32 %r108, %r142, %r141;
dp4a.s32.s32 %r107, %r108, %r109, %r110;
dp4a.s32.s32 %r111, %r120, %r109, %r107;
shr.u32 %r143, %r126, 4;
and.b32 %r144, %r143, 252645135;
and.b32 %r145, %r128, 808464432;
or.b32 %r116, %r145, %r144;
dp4a.s32.s32 %r115, %r116, %r117, %r111;
dp4a.s32.s32 %r119, %r120, %r117, %r115;
mul.lo.s32 %r146, %r119, %r139;
cvt.rn.f32.s32 %f12, %r146;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f26, %f9, %f13, %f26;
add.s32 %r175, %r175, 32;
add.s64 %rd42, %rd42, 840;
add.s64 %rd41, %rd41, 840;
add.s32 %r176, %r176, 4;
setp.lt.s32 %p3, %r176, %r5;
@%p3 bra $L__BB188_5;
$L__BB188_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB188_8;
shl.b32 %r147, %r1, 7;
mov.u32 %r148, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r149, %r148, %r147;
shl.b32 %r150, %r2, 2;
add.s32 %r151, %r149, %r150;
st.shared.f32 [%r151+-128], %f26;
$L__BB188_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB188_11;
mad.lo.s32 %r152, %r6, %r30, %r4;
mad.lo.s32 %r20, %r12, %r36, %r152;
shl.b32 %r153, %r2, 2;
mov.u32 %r154, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r155, %r154, %r153;
mov.u32 %r156, 2;
ld.shared.f32 %f14, [%r155];
add.ftz.f32 %f15, %f26, %f14;
mov.b32 %r157, %f15;
mov.u32 %r158, 31;
mov.u32 %r159, 16;
mov.u32 %r160, -1;
shfl.sync.bfly.b32 %r161|%p6, %r157, %r159, %r158, %r160;
mov.b32 %f16, %r161;
add.ftz.f32 %f17, %f15, %f16;
mov.b32 %r162, %f17;
mov.u32 %r163, 8;
shfl.sync.bfly.b32 %r164|%p7, %r162, %r163, %r158, %r160;
mov.b32 %f18, %r164;
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r165, %f19;
mov.u32 %r166, 4;
shfl.sync.bfly.b32 %r167|%p8, %r165, %r166, %r158, %r160;
mov.b32 %f20, %r167;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r168, %f21;
shfl.sync.bfly.b32 %r169|%p9, %r168, %r156, %r158, %r160;
mov.b32 %f22, %r169;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r170, %f23;
mov.u32 %r171, 1;
shfl.sync.bfly.b32 %r172|%p10, %r170, %r171, %r158, %r160;
mov.b32 %f24, %r172;
add.ftz.f32 %f4, %f23, %f24;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB188_11;
cvta.to.global.u64 %rd38, %rd16;
mul.wide.u32 %rd39, %r20, 4;
add.s64 %rd40, %rd38, %rd39;
st.global.f32 [%rd40], %f4;
$L__BB188_11:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<29>;
.reg .f32 %f<113>;
.reg .b32 %r<297>;
.reg .b64 %rd<88>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[128];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r48, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r48, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd25, 0;
mov.u32 %r49, %nctaid.y;
add.s32 %r50, %r49, -1;
mov.u32 %r51, %ctaid.y;
setp.eq.s32 %p4, %r51, %r50;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r51, %p1;
mov.u32 %r293, 0;
selp.b64 %rd30, %rd25, %rd29, %p1;
cvta.to.global.u64 %rd1, %rd30;
@%p1 bra $L__BB189_4;
setp.eq.s64 %p5, %rd19, 0;
@%p5 bra $L__BB189_3;
cvta.to.global.u64 %rd31, %rd19;
mul.wide.u32 %rd32, %r5, 4;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r293, [%rd33];
bra.uni $L__BB189_4;
$L__BB189_3:
mul.hi.u32 %r52, %r5, %r35;
add.s32 %r53, %r52, %r5;
shr.u32 %r293, %r53, %r36;
$L__BB189_4:
setp.eq.s64 %p6, %rd19, 0;
mov.u32 %r294, %r5;
)PTX"
R"PTX(@%p6 bra $L__BB189_6;
mul.hi.u32 %r54, %r5, %r31;
add.s32 %r55, %r54, %r5;
shr.u32 %r56, %r55, %r32;
mul.lo.s32 %r57, %r56, %r33;
sub.s32 %r294, %r5, %r57;
$L__BB189_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd34, %rd26, %rd21, %p1;
cvta.to.global.u64 %rd3, %rd34;
selp.b32 %r12, %r5, %r293, %p6;
or.b32 %r58, %r2, %r1;
setp.ne.s32 %p8, %r58, 0;
mov.f32 %f107, 0f00000000;
mov.f32 %f103, %f107;
mov.f32 %f104, %f107;
@%p8 bra $L__BB189_11;
setp.eq.s64 %p9, %rd20, 0;
mov.f32 %f103, 0f00000000;
mov.f32 %f104, %f103;
@%p9 bra $L__BB189_9;
cvta.to.global.u64 %rd35, %rd20;
mul.lo.s32 %r59, %r11, %r46;
cvt.u64.u32 %rd36, %r59;
mul.lo.s32 %r60, %r12, %r40;
cvt.u64.u32 %rd37, %r60;
cvt.u64.u32 %rd38, %r2;
cvt.s64.s32 %rd39, %r4;
add.s64 %rd40, %rd38, %rd39;
add.s64 %rd41, %rd40, %rd36;
add.s64 %rd42, %rd41, %rd37;
shl.b64 %rd43, %rd42, 2;
add.s64 %rd44, %rd35, %rd43;
ld.global.f32 %f104, [%rd44];
$L__BB189_9:
setp.eq.s64 %p10, %rd22, 0;
setp.eq.s64 %p11, %rd21, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB189_11;
cvta.to.global.u64 %rd45, %rd22;
mul.lo.s32 %r61, %r11, %r46;
cvt.u64.u32 %rd46, %r61;
mul.lo.s32 %r62, %r12, %r40;
cvt.u64.u32 %rd47, %r62;
cvt.u64.u32 %rd48, %r2;
cvt.s64.s32 %rd49, %r4;
add.s64 %rd50, %rd48, %rd49;
add.s64 %rd51, %rd50, %rd46;
add.s64 %rd52, %rd51, %rd47;
shl.b64 %rd53, %rd52, 2;
add.s64 %rd54, %rd45, %rd53;
ld.global.f32 %f103, [%rd54];
$L__BB189_11:
shr.s32 %r63, %r3, 31;
shr.u32 %r64, %r63, 28;
add.s32 %r65, %r3, %r64;
shr.s32 %r296, %r65, 4;
shr.u32 %r66, %r30, 8;
setp.ge.s32 %p13, %r296, %r66;
mov.f32 %f109, %f107;
@%p13 bra $L__BB189_16;
and.b32 %r70, %r65, -16;
sub.s32 %r71, %r3, %r70;
shl.b32 %r72, %r71, 1;
shr.s32 %r73, %r71, 31;
shr.u32 %r74, %r73, 29;
add.s32 %r75, %r71, %r74;
shr.s32 %r76, %r75, 3;
shl.b32 %r77, %r76, 2;
shr.s32 %r78, %r72, 31;
shr.u32 %r79, %r78, 28;
add.s32 %r80, %r72, %r79;
and.b32 %r81, %r80, -16;
sub.s32 %r82, %r72, %r81;
shr.s32 %r83, %r82, 31;
shr.u32 %r84, %r83, 29;
add.s32 %r85, %r82, %r84;
shr.s32 %r86, %r85, 3;
add.s32 %r87, %r86, %r77;
and.b32 %r88, %r75, -8;
shr.u32 %r89, %r83, 30;
add.s32 %r90, %r82, %r89;
shr.s32 %r91, %r90, 2;
add.s32 %r92, %r91, %r88;
shl.b32 %r14, %r86, 1;
shr.u32 %r93, %r78, 29;
add.s32 %r94, %r72, %r93;
and.b32 %r95, %r94, -8;
sub.s32 %r96, %r72, %r95;
add.s32 %r97, %r88, %r96;
cvt.s64.s32 %rd55, %r92;
shl.b32 %r98, %r71, 2;
shl.b32 %r99, %r97, 1;
cvt.s64.s32 %rd6, %r96;
cvt.s64.s32 %rd7, %r87;
shl.b32 %r295, %r296, 3;
mul.wide.s32 %rd56, %r98, 2;
add.s64 %rd57, %rd1, %rd56;
add.s64 %rd8, %rd57, 6;
mul.hi.u32 %r100, %r11, %r41;
add.s32 %r101, %r100, %r11;
shr.u32 %r102, %r101, %r42;
mad.lo.s32 %r103, %r102, %r44, %r296;
mad.lo.s32 %r104, %r293, %r38, %r103;
mad.lo.s32 %r105, %r4, %r34, %r104;
mul.wide.s32 %rd87, %r105, 210;
add.s64 %rd10, %rd3, %rd56;
mul.wide.s32 %rd58, %r99, 2;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd11, %rd59, 134;
add.s64 %rd60, %rd1, %rd55;
add.s64 %rd12, %rd60, 196;
add.s64 %rd61, %rd3, %rd58;
add.s64 %rd13, %rd61, 128;
add.s64 %rd62, %rd3, %rd55;
add.s64 %rd14, %rd62, 192;
mul.lo.s32 %r106, %r294, %r39;
cvt.u64.u32 %rd63, %r106;
mul.lo.s32 %r107, %r11, %r45;
cvt.u64.u32 %rd64, %r107;
add.s64 %rd15, %rd63, %rd64;
mov.f32 %f109, 0f00000000;
cvta.to.global.u64 %rd65, %rd18;
shl.b64 %rd73, %rd6, 2;
mov.f32 %f107, %f109;
$L__BB189_13:
cvt.u64.u32 %rd66, %r295;
add.s64 %rd67, %rd15, %rd66;
add.s64 %rd68, %rd8, %rd87;
ld.global.nc.u16 %rs10, [%rd68+-6];
ld.global.nc.u16 %rs11, [%rd68+-4];
mov.b32 %r142, {%rs10, %rs11};
add.s64 %rd69, %rd11, %rd87;
ld.global.nc.u16 %rs12, [%rd69+-6];
ld.global.nc.u16 %rs13, [%rd69+-4];
mov.b32 %r143, {%rs12, %rs13};
shr.s32 %r144, %r143, %r14;
ld.global.nc.u16 %rs14, [%rd68+-2];
ld.global.nc.u16 %rs15, [%rd68];
mov.b32 %r145, {%rs14, %rs15};
ld.global.nc.u16 %rs16, [%rd69+-2];
ld.global.nc.u16 %rs17, [%rd69];
mov.b32 %r146, {%rs16, %rs17};
shr.s32 %r147, %r146, %r14;
add.s64 %rd70, %rd67, %rd7;
mul.lo.s64 %rd71, %rd70, 36;
add.s64 %rd72, %rd65, %rd71;
add.s64 %rd74, %rd72, %rd73;
ld.global.nc.u32 %r18, [%rd74+4];
ld.global.nc.u32 %r19, [%rd74+8];
ld.global.nc.u32 %r20, [%rd72];
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f37, low;}
ld.global.nc.u32 %r21, [%rd74+76];
ld.global.nc.u32 %r22, [%rd74+80];
ld.global.nc.u32 %r23, [%rd72+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f38, low;}
add.s64 %rd75, %rd1, %rd87;
ld.global.nc.u16 %rs9, [%rd75+208];
{ cvt.f32.f16 %f39, %rs9;}
add.s64 %rd76, %rd12, %rd87;
ld.global.nc.u8 %rs18, [%rd76+-4];
cvt.u32.u16 %r148, %rs18;
cvt.s32.s8 %r149, %r148;
and.b32 %r150, %r142, 252645135;
shl.b32 %r151, %r144, 4;
and.b32 %r152, %r151, 808464432;
or.b32 %r111, %r152, %r150;
mov.u32 %r129, 0;
dp4a.s32.s32 %r110, %r111, %r18, %r129;
mov.u32 %r139, -522133280;
dp4a.s32.s32 %r114, %r139, %r18, %r110;
and.b32 %r153, %r145, 252645135;
shl.b32 %r154, %r147, 4;
and.b32 %r155, %r154, 808464432;
or.b32 %r119, %r155, %r153;
dp4a.s32.s32 %r118, %r119, %r19, %r114;
dp4a.s32.s32 %r122, %r139, %r19, %r118;
mul.lo.s32 %r156, %r122, %r149;
cvt.rn.f32.s32 %f40, %r156;
ld.global.nc.u8 %rs19, [%rd76];
cvt.u32.u16 %r157, %rs19;
cvt.s32.s8 %r158, %r157;
fma.rn.ftz.f32 %f41, %f37, %f40, 0f00000000;
shr.u32 %r159, %r142, 4;
and.b32 %r160, %r159, 252645135;
and.b32 %r161, %r144, 808464432;
or.b32 %r127, %r161, %r160;
dp4a.s32.s32 %r126, %r127, %r21, %r129;
dp4a.s32.s32 %r130, %r139, %r21, %r126;
shr.u32 %r162, %r145, 4;
and.b32 %r163, %r162, 252645135;
and.b32 %r164, %r147, 808464432;
or.b32 %r135, %r164, %r163;
dp4a.s32.s32 %r134, %r135, %r22, %r130;
dp4a.s32.s32 %r138, %r139, %r22, %r134;
mul.lo.s32 %r165, %r138, %r158;
cvt.rn.f32.s32 %f42, %r165;
fma.rn.ftz.f32 %f43, %f38, %f42, %f41;
fma.rn.ftz.f32 %f109, %f39, %f43, %f109;
setp.eq.s64 %p14, %rd21, 0;
@%p14 bra $L__BB189_15;
add.s64 %rd77, %rd10, %rd87;
ld.global.u16 %rs21, [%rd77];
ld.global.u16 %rs22, [%rd77+2];
mov.b32 %r200, {%rs21, %rs22};
add.s64 %rd78, %rd13, %rd87;
ld.global.u16 %rs23, [%rd78];
ld.global.u16 %rs24, [%rd78+2];
mov.b32 %r201, {%rs23, %rs24};
shr.s32 %r202, %r201, %r14;
ld.global.u16 %rs25, [%rd77+4];
ld.global.u16 %rs26, [%rd77+6];
mov.b32 %r203, {%rs25, %rs26};
ld.global.u16 %rs27, [%rd78+4];
ld.global.u16 %rs28, [%rd78+6];
mov.b32 %r204, {%rs27, %rs28};
shr.s32 %r205, %r204, %r14;
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f44, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f45, low;}
add.s64 %rd79, %rd3, %rd87;
ld.global.u16 %rs20, [%rd79+208];
{ cvt.f32.f16 %f46, %rs20;}
add.s64 %rd80, %rd14, %rd87;
ld.global.s8 %r206, [%rd80];
and.b32 %r207, %r200, 252645135;
shl.b32 %r208, %r202, 4;
and.b32 %r209, %r208, 808464432;
or.b32 %r169, %r209, %r207;
dp4a.s32.s32 %r168, %r169, %r18, %r129;
dp4a.s32.s32 %r172, %r139, %r18, %r168;
and.b32 %r210, %r203, 252645135;
shl.b32 %r211, %r205, 4;
and.b32 %r212, %r211, 808464432;
or.b32 %r177, %r212, %r210;
dp4a.s32.s32 %r176, %r177, %r19, %r172;
dp4a.s32.s32 %r180, %r139, %r19, %r176;
mul.lo.s32 %r213, %r180, %r206;
cvt.rn.f32.s32 %f47, %r213;
ld.global.s8 %r214, [%rd80+4];
fma.rn.ftz.f32 %f48, %f44, %f47, 0f00000000;
shr.u32 %r215, %r200, 4;
and.b32 %r216, %r215, 252645135;
and.b32 %r217, %r202, 808464432;
or.b32 %r185, %r217, %r216;
dp4a.s32.s32 %r184, %r185, %r21, %r129;
dp4a.s32.s32 %r188, %r139, %r21, %r184;
shr.u32 %r218, %r203, 4;
and.b32 %r219, %r218, 252645135;
and.b32 %r220, %r205, 808464432;
or.b32 %r193, %r220, %r219;
dp4a.s32.s32 %r192, %r193, %r22, %r188;
dp4a.s32.s32 %r196, %r139, %r22, %r192;
mul.lo.s32 %r221, %r196, %r214;
cvt.rn.f32.s32 %f49, %r221;
fma.rn.ftz.f32 %f50, %f45, %f49, %f48;
fma.rn.ftz.f32 %f107, %f46, %f50, %f107;
$L__BB189_15:
add.s32 %r295, %r295, 32;
add.s64 %rd87, %rd87, 840;
add.s32 %r296, %r296, 4;
setp.lt.s32 %p15, %r296, %r66;
@%p15 bra $L__BB189_13;
$L__BB189_16:
setp.eq.s32 %p16, %r1, 0;
@%p16 bra $L__BB189_19;
setp.eq.s64 %p17, %rd21, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r226, %r1, 7;
mov.u32 %r227, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r228, %r227, %r226;
shl.b32 %r229, %r2, 2;
add.s32 %r230, %r228, %r229;
st.shared.f32 [%r230+-128], %f109;
@%p17 bra $L__BB189_19;
shl.b32 %r232, %r26, 7;
mov.u32 %r233, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r234, %r233, %r232;
add.s32 %r236, %r234, %r229;
st.shared.f32 [%r236], %f107;
$L__BB189_19:
setp.ne.s32 %p18, %r1, 0;
bar.sync 0;
@%p18 bra $L__BB189_37;
setp.eq.s64 %p19, %rd21, 0;
shl.b32 %r239, %r2, 2;
mov.u32 %r240, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r241, %r240, %r239;
ld.shared.f32 %f13, [%r241];
@%p19 bra $L__BB189_22;
mov.u32 %r244, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r245, %r244, %r239;
ld.shared.f32 %f51, [%r245];
add.ftz.f32 %f107, %f107, %f51;
$L__BB189_22:
add.ftz.f32 %f52, %f109, %f13;
mov.b32 %r246, %f52;
mov.u32 %r247, 31;
mov.u32 %r248, 16;
mov.u32 %r249, -1;
shfl.sync.bfly.b32 %r250|%p20, %r246, %r248, %r247, %r249;
mov.b32 %f53, %r250;
add.ftz.f32 %f54, %f52, %f53;
mov.b32 %r251, %f54;
mov.u32 %r252, 8;
shfl.sync.bfly.b32 %r253|%p21, %r251, %r252, %r247, %r249;
mov.b32 %f55, %r253;
add.ftz.f32 %f56, %f54, %f55;
mov.b32 %r254, %f56;
mov.u32 %r255, 4;
shfl.sync.bfly.b32 %r256|%p22, %r254, %r255, %r247, %r249;
mov.b32 %f57, %r256;
add.ftz.f32 %f58, %f56, %f57;
mov.b32 %r257, %f58;
mov.u32 %r258, 2;
shfl.sync.bfly.b32 %r259|%p23, %r257, %r258, %r247, %r249;
mov.b32 %f59, %r259;
add.ftz.f32 %f16, %f58, %f59;
mov.b32 %r260, %f16;
mov.u32 %r261, 1;
shfl.sync.bfly.b32 %r27|%p2, %r260, %r261, %r247, %r249;
@%p19 bra $L__BB189_24;
mov.b32 %r262, %f107;
shfl.sync.bfly.b32 %r266|%p25, %r262, %r248, %r247, %r249;
mov.b32 %f60, %r266;
add.ftz.f32 %f61, %f107, %f60;
mov.b32 %r267, %f61;
shfl.sync.bfly.b32 %r269|%p26, %r267, %r252, %r247, %r249;
mov.b32 %f62, %r269;
add.ftz.f32 %f63, %f61, %f62;
mov.b32 %r270, %f63;
shfl.sync.bfly.b32 %r272|%p27, %r270, %r255, %r247, %r249;
mov.b32 %f64, %r272;
add.ftz.f32 %f65, %f63, %f64;
mov.b32 %r273, %f65;
shfl.sync.bfly.b32 %r275|%p28, %r273, %r258, %r247, %r249;
mov.b32 %f66, %r275;
add.ftz.f32 %f67, %f65, %f66;
mov.b32 %r276, %f67;
shfl.sync.bfly.b32 %r278|%p29, %r276, %r261, %r247, %r249;
mov.b32 %f68, %r278;
add.ftz.f32 %f107, %f67, %f68;
$L__BB189_24:
setp.ne.s32 %p30, %r2, 0;
mov.b32 %f69, %r27;
add.ftz.f32 %f19, %f16, %f69;
@%p30 bra $L__BB189_37;
add.ftz.f32 %f112, %f104, %f19;
@%p19 bra $L__BB189_36;
add.ftz.f32 %f21, %f103, %f107;
setp.gt.s32 %p32, %r28, 2;
@%p32 bra $L__BB189_30;
setp.eq.s32 %p35, %r28, 1;
@%p35 bra $L__BB189_34;
setp.eq.s32 %p36, %r28, 2;
@%p36 bra $L__BB189_29;
bra.uni $L__BB189_35;
$L__BB189_29:
mul.ftz.f32 %f89, %f21, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f90, %f89;
add.ftz.f32 %f91, %f90, 0f3F800000;
div.approx.ftz.f32 %f92, %f21, %f91;
mul.ftz.f32 %f112, %f112, %f92;
bra.uni $L__BB189_36;
$L__BB189_30:
setp.eq.s32 %p33, %r28, 3;
@%p33 bra $L__BB189_33;
setp.ne.s32 %p34, %r28, 6;
@%p34 bra $L__BB189_35;
ld.param.f32 %f101, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
min.ftz.f32 %f70, %f21, %f101;
neg.ftz.f32 %f71, %f101;
min.ftz.f32 %f72, %f112, %f101;
max.ftz.f32 %f73, %f72, %f71;
mul.ftz.f32 %f74, %f70, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f75, %f74;
add.ftz.f32 %f76, %f75, 0f3F800000;
div.approx.ftz.f32 %f77, %f70, %f76;
mul.ftz.f32 %f112, %f73, %f77;
bra.uni $L__BB189_36;
$L__BB189_34:
mul.ftz.f32 %f93, %f21, 0f3F000000;
mul.ftz.f32 %f94, %f21, 0f3D372713;
fma.rn.ftz.f32 %f95, %f21, %f94, 0f3F800000;
mul.ftz.f32 %f96, %f21, 0f3F4C422A;
mul.ftz.f32 %f97, %f96, %f95;
tanh.approx.f32 %f98, %f97;
add.ftz.f32 %f99, %f98, 0f3F800000;
mul.ftz.f32 %f100, %f93, %f99;
mul.ftz.f32 %f112, %f112, %f100;
bra.uni $L__BB189_36;
$L__BB189_33:
mov.f32 %f78, 0f40E00000;
min.ftz.f32 %f79, %f21, %f78;
min.ftz.f32 %f80, %f112, %f78;
mov.f32 %f81, 0fC0E00000;
max.ftz.f32 %f82, %f80, %f81;
mul.ftz.f32 %f83, %f79, 0f3FD9DB23;
mul.ftz.f32 %f84, %f83, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f85, %f84;
add.ftz.f32 %f86, %f85, 0f3F800000;
div.approx.ftz.f32 %f87, %f79, %f86;
add.ftz.f32 %f88, %f82, 0f3F800000;
mul.ftz.f32 %f112, %f88, %f87;
bra.uni $L__BB189_36;
$L__BB189_35:
mul.ftz.f32 %f112, %f112, %f21;
$L__BB189_36:
mov.u32 %r292, %ctaid.y;
ld.param.u64 %rd86, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
mov.u32 %r291, %ctaid.x;
ld.param.u32 %r290, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r289, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r288, %ctaid.z;
and.pred %p40, %p4, %p3;
mov.u32 %r287, %nctaid.y;
add.s32 %r286, %r287, -1;
ld.param.u64 %rd85, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
setp.ne.s64 %p39, %rd85, 0;
setp.eq.s32 %p38, %r292, %r286;
and.pred %p37, %p38, %p39;
selp.b32 %r285, 0, %r292, %p37;
mad.lo.s32 %r283, %r285, %r290, %r291;
mad.lo.s32 %r284, %r288, %r289, %r283;
selp.b64 %rd81, %rd86, %rd28, %p37;
cvta.to.global.u64 %rd82, %rd81;
mul.wide.u32 %rd83, %r284, 4;
add.s64 %rd84, %rd82, %rd83;
st.global.f32 [%rd84], %f112;
$L__BB189_37:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 64, 1, 1
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .f32 %f<27>;
.reg .b32 %r<177>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[128];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r24, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r23, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
mov.u32 %r1, %tid.y;
shl.b32 %r38, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r38, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r37, 8;
mov.u32 %r6, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB190_2;
cvta.to.global.u64 %rd17, %rd15;
mul.wide.u32 %rd18, %r6, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r173, [%rd19];
mul.hi.u32 %r39, %r6, %r21;
add.s32 %r40, %r39, %r6;
shr.u32 %r41, %r40, %r22;
mul.lo.s32 %r42, %r41, %r23;
sub.s32 %r174, %r6, %r42;
bra.uni $L__BB190_3;
$L__BB190_2:
mul.hi.u32 %r43, %r6, %r25;
add.s32 %r44, %r43, %r6;
shr.u32 %r173, %r44, %r26;
mov.u32 %r174, %r6;
$L__BB190_3:
mov.u32 %r12, %ctaid.z;
shr.s32 %r45, %r3, 31;
shr.u32 %r46, %r45, 28;
add.s32 %r47, %r3, %r46;
shr.s32 %r176, %r47, 4;
setp.ge.s32 %p2, %r176, %r5;
mov.f32 %f26, 0f00000000;
@%p2 bra $L__BB190_6;
cvta.to.global.u64 %rd20, %rd13;
and.b32 %r51, %r47, -16;
sub.s32 %r52, %r3, %r51;
shl.b32 %r53, %r52, 1;
shr.s32 %r54, %r52, 31;
shr.u32 %r55, %r54, 29;
add.s32 %r56, %r52, %r55;
shr.s32 %r57, %r56, 3;
shl.b32 %r58, %r57, 2;
shr.s32 %r59, %r53, 31;
shr.u32 %r60, %r59, 28;
add.s32 %r61, %r53, %r60;
and.b32 %r62, %r61, -16;
sub.s32 %r63, %r53, %r62;
shr.s32 %r64, %r63, 31;
shr.u32 %r65, %r64, 29;
add.s32 %r66, %r63, %r65;
shr.s32 %r67, %r66, 3;
add.s32 %r68, %r67, %r58;
and.b32 %r69, %r56, -8;
shr.u32 %r70, %r64, 30;
add.s32 %r71, %r63, %r70;
shr.s32 %r72, %r71, 2;
add.s32 %r73, %r72, %r69;
shl.b32 %r14, %r67, 1;
shr.u32 %r74, %r59, 29;
add.s32 %r75, %r53, %r74;
and.b32 %r76, %r75, -8;
sub.s32 %r77, %r53, %r76;
add.s32 %r78, %r69, %r77;
cvt.s64.s32 %rd21, %r73;
shl.b32 %r79, %r52, 2;
shl.b32 %r80, %r78, 1;
cvt.s64.s32 %rd1, %r77;
cvt.s64.s32 %rd2, %r68;
shl.b32 %r175, %r176, 3;
mul.hi.u32 %r81, %r12, %r31;
add.s32 %r82, %r81, %r12;
shr.u32 %r83, %r82, %r32;
mad.lo.s32 %r84, %r83, %r34, %r176;
mad.lo.s32 %r85, %r173, %r28, %r84;
mad.lo.s32 %r86, %r4, %r24, %r85;
mul.wide.s32 %rd22, %r86, 210;
add.s64 %rd23, %rd22, %rd21;
add.s64 %rd24, %rd20, %rd23;
add.s64 %rd42, %rd24, 196;
add.s64 %rd41, %rd20, %rd22;
mul.wide.s32 %rd25, %r79, 2;
or.b64 %rd5, %rd25, 6;
mul.wide.s32 %rd26, %r80, 2;
add.s64 %rd6, %rd26, 128;
cvta.to.global.u64 %rd7, %rd14;
mul.lo.s32 %r87, %r174, %r29;
cvt.u64.u32 %rd27, %r87;
mul.lo.s32 %r88, %r12, %r35;
cvt.u64.u32 %rd28, %r88;
add.s64 %rd8, %rd27, %rd28;
mov.f32 %f26, 0f00000000;
shl.b64 %rd36, %rd1, 2;
$L__BB190_5:
cvt.u64.u32 %rd29, %r175;
add.s64 %rd30, %rd8, %rd29;
add.s64 %rd31, %rd41, %rd5;
ld.global.nc.u16 %rs2, [%rd31+-6];
ld.global.nc.u16 %rs3, [%rd31+-4];
mov.b32 %r123, {%rs2, %rs3};
add.s64 %rd32, %rd41, %rd6;
ld.global.nc.u16 %rs4, [%rd32];
ld.global.nc.u16 %rs5, [%rd32+2];
mov.b32 %r124, {%rs4, %rs5};
shr.s32 %r125, %r124, %r14;
ld.global.nc.u16 %rs6, [%rd31+-2];
ld.global.nc.u16 %rs7, [%rd31];
mov.b32 %r126, {%rs6, %rs7};
ld.global.nc.u16 %rs8, [%rd32+4];
ld.global.nc.u16 %rs9, [%rd32+6];
mov.b32 %r127, {%rs8, %rs9};
shr.s32 %r128, %r127, %r14;
add.s64 %rd33, %rd30, %rd2;
mul.lo.s64 %rd34, %rd33, 36;
add.s64 %rd35, %rd7, %rd34;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.u32 %r93, [%rd37+4];
ld.global.nc.u32 %r101, [%rd37+8];
ld.global.nc.u32 %r89, [%rd35];
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r109, [%rd37+76];
ld.global.nc.u32 %r117, [%rd37+80];
ld.global.nc.u32 %r90, [%rd35+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd41+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd42+-4];
cvt.u32.u16 %r129, %rs10;
cvt.s32.s8 %r130, %r129;
and.b32 %r131, %r123, 252645135;
shl.b32 %r132, %r125, 4;
and.b32 %r133, %r132, 808464432;
or.b32 %r92, %r133, %r131;
mov.u32 %r110, 0;
dp4a.s32.s32 %r91, %r92, %r93, %r110;
mov.u32 %r120, -522133280;
dp4a.s32.s32 %r95, %r120, %r93, %r91;
and.b32 %r134, %r126, 252645135;
shl.b32 %r135, %r128, 4;
and.b32 %r136, %r135, 808464432;
or.b32 %r100, %r136, %r134;
dp4a.s32.s32 %r99, %r100, %r101, %r95;
dp4a.s32.s32 %r103, %r120, %r101, %r99;
mul.lo.s32 %r137, %r103, %r130;
cvt.rn.f32.s32 %f10, %r137;
ld.global.nc.u8 %rs11, [%rd42];
cvt.u32.u16 %r138, %rs11;
cvt.s32.s8 %r139, %r138;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r140, %r123, 4;
and.b32 %r141, %r140, 252645135;
and.b32 %r142, %r125, 808464432;
or.b32 %r108, %r142, %r141;
dp4a.s32.s32 %r107, %r108, %r109, %r110;
dp4a.s32.s32 %r111, %r120, %r109, %r107;
shr.u32 %r143, %r126, 4;
and.b32 %r144, %r143, 252645135;
and.b32 %r145, %r128, 808464432;
or.b32 %r116, %r145, %r144;
dp4a.s32.s32 %r115, %r116, %r117, %r111;
dp4a.s32.s32 %r119, %r120, %r117, %r115;
mul.lo.s32 %r146, %r119, %r139;
cvt.rn.f32.s32 %f12, %r146;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f26, %f9, %f13, %f26;
add.s32 %r175, %r175, 32;
add.s64 %rd42, %rd42, 840;
add.s64 %rd41, %rd41, 840;
add.s32 %r176, %r176, 4;
setp.lt.s32 %p3, %r176, %r5;
@%p3 bra $L__BB190_5;
$L__BB190_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB190_8;
shl.b32 %r147, %r1, 7;
mov.u32 %r148, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r149, %r148, %r147;
shl.b32 %r150, %r2, 2;
add.s32 %r151, %r149, %r150;
st.shared.f32 [%r151+-128], %f26;
$L__BB190_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB190_11;
mad.lo.s32 %r152, %r6, %r30, %r4;
mad.lo.s32 %r20, %r12, %r36, %r152;
shl.b32 %r153, %r2, 2;
mov.u32 %r154, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r155, %r154, %r153;
mov.u32 %r156, 2;
ld.shared.f32 %f14, [%r155];
add.ftz.f32 %f15, %f26, %f14;
mov.b32 %r157, %f15;
mov.u32 %r158, 31;
mov.u32 %r159, 16;
mov.u32 %r160, -1;
shfl.sync.bfly.b32 %r161|%p6, %r157, %r159, %r158, %r160;
mov.b32 %f16, %r161;
add.ftz.f32 %f17, %f15, %f16;
mov.b32 %r162, %f17;
mov.u32 %r163, 8;
shfl.sync.bfly.b32 %r164|%p7, %r162, %r163, %r158, %r160;
mov.b32 %f18, %r164;
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r165, %f19;
mov.u32 %r166, 4;
shfl.sync.bfly.b32 %r167|%p8, %r165, %r166, %r158, %r160;
mov.b32 %f20, %r167;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r168, %f21;
shfl.sync.bfly.b32 %r169|%p9, %r168, %r156, %r158, %r160;
mov.b32 %f22, %r169;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r170, %f23;
mov.u32 %r171, 1;
shfl.sync.bfly.b32 %r172|%p10, %r170, %r171, %r158, %r160;
mov.b32 %f24, %r172;
add.ftz.f32 %f4, %f23, %f24;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB190_11;
cvta.to.global.u64 %rd38, %rd16;
mul.wide.u32 %rd39, %r20, 4;
add.s64 %rd40, %rd38, %rd39;
st.global.f32 [%rd40], %f4;
$L__BB190_11:
ret;
}
)PTX"
