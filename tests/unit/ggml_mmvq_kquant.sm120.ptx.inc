R"PTX(.version 9.0
.target sm_120a
.address_size 64


.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<19>;
.reg .b32 %r<216>;
.reg .b32 %f<151>;
.reg .b64 %rd<72>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd5, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd25;
mov.u32 %r2, %tid.y;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r49, 5;
setp.ne.s64 %p3, %rd24, 0;
mov.u32 %r210, %ctaid.y;
mov.u32 %r51, %nctaid.y;
add.s32 %r53, %r51, -1;
setp.eq.s32 %p4, %r210, %r53;
and.pred %p1, %p3, %p4;
selp.b32 %r7, 0, %r210, %p1;
selp.b64 %rd27, %rd24, %rd23, %p1;
selp.b64 %rd6, %rd22, %rd26, %p1;
cvta.to.global.u64 %rd7, %rd27;
griddepcontrol.wait;
@%p1 bra $L__BB90_4;
setp.eq.s64 %p5, %rd21, 0;
@%p5 bra $L__BB90_3;
cvta.to.global.u64 %rd28, %rd21;
mul.wide.u32 %rd29, %r210, 4;
add.s64 %rd30, %rd28, %rd29;
ld.global.u32 %r210, [%rd30];
bra.uni $L__BB90_5;
$L__BB90_3:
mul.hi.u32 %r54, %r210, %r37;
add.s32 %r55, %r54, %r210;
shr.u32 %r211, %r55, %r38;
mov.u32 %r212, %r210;
bra.uni $L__BB90_6;
$L__BB90_4:
setp.eq.s64 %p6, %rd21, 0;
mov.b32 %r210, 0;
mov.u32 %r211, %r210;
mov.u32 %r212, %r210;
@%p6 bra $L__BB90_6;
$L__BB90_5:
mul.hi.u32 %r57, %r7, %r33;
add.s32 %r58, %r57, %r7;
shr.u32 %r59, %r58, %r34;
mul.lo.s32 %r60, %r59, %r35;
sub.s32 %r212, %r7, %r60;
mov.u32 %r211, %r210;
$L__BB90_6:
mov.u32 %r15, %ctaid.z;
mul.hi.u32 %r61, %r15, %r43;
add.s32 %r62, %r61, %r15;
shr.u32 %r16, %r62, %r44;
setp.ne.s64 %p7, %rd3, 0;
setp.ne.s64 %p8, %rd4, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd31, %rd5, %rd3, %p1;
cvta.to.global.u64 %rd8, %rd31;
or.b32 %r63, %r3, %r2;
setp.ne.s32 %p9, %r63, 0;
mov.f32 %f134, 0f00000000;
mov.f32 %f135, %f134;
@%p9 bra $L__BB90_11;
setp.eq.s64 %p10, %rd2, 0;
mov.f32 %f135, 0f00000000;
@%p10 bra $L__BB90_9;
mul.lo.s32 %r64, %r48, %r15;
cvt.u64.u32 %rd32, %r64;
mul.lo.s32 %r65, %r210, %r42;
cvt.u64.u32 %rd33, %r65;
add.s32 %r66, %r3, %r4;
cvt.u64.u32 %rd34, %r66;
add.s64 %rd35, %rd34, %rd32;
add.s64 %rd36, %rd35, %rd33;
cvta.to.global.u64 %rd37, %rd2;
shl.b64 %rd38, %rd36, 2;
add.s64 %rd39, %rd37, %rd38;
ld.global.f32 %f135, [%rd39];
$L__BB90_9:
mov.f32 %f134, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB90_11;
mul.lo.s32 %r67, %r48, %r15;
cvt.u64.u32 %rd40, %r67;
mul.lo.s32 %r68, %r210, %r42;
cvt.u64.u32 %rd41, %r68;
add.s32 %r69, %r3, %r4;
cvt.u64.u32 %rd42, %r69;
add.s64 %rd43, %rd42, %rd40;
add.s64 %rd44, %rd43, %rd41;
cvta.to.global.u64 %rd45, %rd4;
shl.b64 %rd46, %rd44, 2;
add.s64 %rd47, %rd45, %rd46;
ld.global.f32 %f134, [%rd47];
$L__BB90_11:
mul.lo.s32 %r70, %r47, %r15;
cvt.u64.u32 %rd9, %r70;
mul.lo.s32 %r71, %r212, %r41;
cvt.u64.u32 %rd10, %r71;
mul.lo.s32 %r17, %r16, %r46;
mul.lo.s32 %r18, %r211, %r40;
mul.lo.s32 %r19, %r36, %r4;
shl.b32 %r72, %r2, 5;
add.s32 %r73, %r72, %r3;
shr.u32 %r215, %r73, 2;
setp.ge.u32 %p12, %r215, %r5;
mov.f32 %f145, 0f00000000;
mov.f32 %f143, %f145;
@%p12 bra $L__BB90_23;
not.b32 %r74, %r215;
add.s32 %r21, %r5, %r74;
and.b32 %r75, %r21, 32;
setp.ne.s32 %p13, %r75, 0;
mov.f32 %f143, 0f00000000;
mov.f32 %f145, %f143;
@%p13 bra $L__BB90_16;
setp.eq.s64 %p14, %rd3, 0;
cvt.u64.u32 %rd48, %r215;
add.s64 %rd49, %rd10, %rd9;
add.s64 %rd50, %rd49, %rd48;
mad.lo.s64 %rd11, %rd50, 36, %rd1;
add.s32 %r85, %r17, %r19;
add.s32 %r86, %r85, %r18;
add.s32 %r22, %r86, %r215;
mul.wide.s32 %rd51, %r22, 34;
add.s64 %rd52, %rd7, %rd51;
shl.b32 %r87, %r3, 2;
and.b32 %r23, %r87, 12;
mul.wide.u32 %rd53, %r23, 2;
add.s64 %rd54, %rd52, %rd53;
ld.global.u16 %r88, [%rd54+2];
ld.global.u16 %r89, [%rd54+4];
shl.b32 %r90, %r89, 16;
or.b32 %r78, %r90, %r88;
shl.b32 %r91, %r3, 3;
cvt.u64.u32 %rd55, %r91;
and.b64 %rd56, %rd55, 24;
add.s64 %rd12, %rd11, %rd56;
ld.global.u32 %r79, [%rd12+4];
ld.global.u16 %r92, [%rd54+6];
ld.global.u16 %r93, [%rd54+8];
shl.b32 %r94, %r93, 16;
or.b32 %r82, %r94, %r92;
ld.global.u32 %r83, [%rd12+8];
ld.global.u16 %rs1, [%rd52];
{ cvt.f32.f16 %f46, %rs1;}
ld.global.u32 %r76, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high}, %r76;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f47, %rs2;}
mov.b32 %r80, 0;
dp4a.s32.s32 %r77, %r78, %r79, %r80;
dp4a.s32.s32 %r81, %r82, %r83, %r77;
mul.ftz.f32 %f49, %f46, %f47;
cvt.rn.f32.s32 %f50, %r81;
fma.rn.ftz.f32 %f145, %f49, %f50, 0f00000000;
mov.f32 %f143, 0f00000000;
@%p14 bra $L__BB90_15;
add.s64 %rd58, %rd8, %rd51;
add.s64 %rd60, %rd58, %rd53;
ld.global.u16 %r104, [%rd60+2];
ld.global.u16 %r105, [%rd60+4];
shl.b32 %r106, %r105, 16;
or.b32 %r97, %r106, %r104;
ld.global.u32 %r98, [%rd12+4];
ld.global.u16 %r107, [%rd60+6];
ld.global.u16 %r108, [%rd60+8];
shl.b32 %r109, %r108, 16;
or.b32 %r101, %r109, %r107;
ld.global.u32 %r102, [%rd12+8];
ld.global.u16 %rs4, [%rd58];
{ cvt.f32.f16 %f51, %rs4;}
ld.global.u32 %r95, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high}, %r95;
mov.b16 %rs5, low;}
{ cvt.f32.f16 %f52, %rs5;}
mov.b32 %r99, 0;
dp4a.s32.s32 %r96, %r97, %r98, %r99;
dp4a.s32.s32 %r100, %r101, %r102, %r96;
mul.ftz.f32 %f53, %f51, %f52;
cvt.rn.f32.s32 %f54, %r100;
fma.rn.ftz.f32 %f143, %f53, %f54, 0f00000000;
$L__BB90_15:
add.s32 %r215, %r215, 32;
$L__BB90_16:
setp.lt.u32 %p15, %r21, 32;
@%p15 bra $L__BB90_23;
and.b32 %r110, %r3, 3;
mul.wide.u32 %rd13, %r110, 8;
cvt.u64.u32 %rd61, %r215;
add.s64 %rd62, %rd61, %rd10;
add.s64 %rd63, %rd62, %rd9;
mad.lo.s64 %rd64, %rd63, 36, %rd1;
add.s64 %rd71, %rd64, 1152;
add.s32 %r111, %r215, %r17;
add.s32 %r112, %r111, %r18;
add.s32 %r214, %r112, %r19;
$L__BB90_18:
setp.eq.s64 %p16, %rd3, 0;
mul.wide.s32 %rd65, %r214, 34;
add.s64 %rd16, %rd7, %rd65;
add.s64 %rd17, %rd8, %rd65;
add.s64 %rd18, %rd16, %rd13;
ld.global.u16 %r122, [%rd18+2];
ld.global.u16 %r123, [%rd18+4];
shl.b32 %r124, %r123, 16;
or.b32 %r115, %r124, %r122;
add.s64 %rd19, %rd71, %rd13;
ld.global.u32 %r116, [%rd19+-1148];
ld.global.u16 %r125, [%rd18+6];
ld.global.u16 %r126, [%rd18+8];
shl.b32 %r127, %r126, 16;
or.b32 %r119, %r127, %r125;
ld.global.u32 %r120, [%rd19+-1144];
ld.global.u16 %rs7, [%rd16];
{ cvt.f32.f16 %f55, %rs7;}
ld.global.u32 %r113, [%rd71+-1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r113;
mov.b16 %rs8, low;}
{ cvt.f32.f16 %f56, %rs8;}
mov.b32 %r117, 0;
dp4a.s32.s32 %r114, %r115, %r116, %r117;
dp4a.s32.s32 %r118, %r119, %r120, %r114;
mul.ftz.f32 %f57, %f55, %f56;
cvt.rn.f32.s32 %f58, %r118;
fma.rn.ftz.f32 %f16, %f57, %f58, %f145;
@%p16 bra $L__BB90_20;
add.s64 %rd66, %rd17, %rd13;
ld.global.u16 %r137, [%rd66+2];
ld.global.u16 %r138, [%rd66+4];
shl.b32 %r139, %r138, 16;
or.b32 %r130, %r139, %r137;
ld.global.u32 %r131, [%rd19+-1148];
ld.global.u16 %r140, [%rd66+6];
ld.global.u16 %r141, [%rd66+8];
shl.b32 %r142, %r141, 16;
or.b32 %r134, %r142, %r140;
ld.global.u32 %r135, [%rd19+-1144];
ld.global.u16 %rs10, [%rd17];
{ cvt.f32.f16 %f59, %rs10;}
ld.global.u32 %r128, [%rd71+-1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r128;
mov.b16 %rs11, low;}
{ cvt.f32.f16 %f60, %rs11;}
mov.b32 %r132, 0;
dp4a.s32.s32 %r129, %r130, %r131, %r132;
dp4a.s32.s32 %r133, %r134, %r135, %r129;
mul.ftz.f32 %f61, %f59, %f60;
cvt.rn.f32.s32 %f62, %r133;
fma.rn.ftz.f32 %f143, %f61, %f62, %f143;
$L__BB90_20:
setp.eq.s64 %p17, %rd3, 0;
ld.global.u16 %r152, [%rd18+1090];
ld.global.u16 %r153, [%rd18+1092];
shl.b32 %r154, %r153, 16;
or.b32 %r145, %r154, %r152;
ld.global.u32 %r146, [%rd19+4];
ld.global.u16 %r155, [%rd18+1094];
ld.global.u16 %r156, [%rd18+1096];
shl.b32 %r157, %r156, 16;
or.b32 %r149, %r157, %r155;
ld.global.u32 %r150, [%rd19+8];
ld.global.u16 %rs13, [%rd16+1088];
{ cvt.f32.f16 %f63, %rs13;}
ld.global.u32 %r143, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high}, %r143;
mov.b16 %rs14, low;}
{ cvt.f32.f16 %f64, %rs14;}
mov.b32 %r147, 0;
dp4a.s32.s32 %r144, %r145, %r146, %r147;
dp4a.s32.s32 %r148, %r149, %r150, %r144;
mul.ftz.f32 %f65, %f63, %f64;
cvt.rn.f32.s32 %f66, %r148;
fma.rn.ftz.f32 %f145, %f65, %f66, %f16;
@%p17 bra $L__BB90_22;
add.s64 %rd67, %rd17, %rd13;
ld.global.u16 %r167, [%rd67+1090];
ld.global.u16 %r168, [%rd67+1092];
shl.b32 %r169, %r168, 16;
or.b32 %r160, %r169, %r167;
ld.global.u32 %r161, [%rd19+4];
ld.global.u16 %r170, [%rd67+1094];
ld.global.u16 %r171, [%rd67+1096];
shl.b32 %r172, %r171, 16;
or.b32 %r164, %r172, %r170;
ld.global.u32 %r165, [%rd19+8];
ld.global.u16 %rs16, [%rd17+1088];
{ cvt.f32.f16 %f67, %rs16;}
ld.global.u32 %r158, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high}, %r158;
mov.b16 %rs17, low;}
{ cvt.f32.f16 %f68, %rs17;}
mov.b32 %r162, 0;
dp4a.s32.s32 %r159, %r160, %r161, %r162;
dp4a.s32.s32 %r163, %r164, %r165, %r159;
mul.ftz.f32 %f69, %f67, %f68;
cvt.rn.f32.s32 %f70, %r163;
fma.rn.ftz.f32 %f143, %f69, %f70, %f143;
$L__BB90_22:
add.s32 %r215, %r215, 64;
add.s64 %rd71, %rd71, 2304;
add.s32 %r214, %r214, 64;
setp.lt.u32 %p18, %r215, %r5;
@%p18 bra $L__BB90_18;
$L__BB90_23:
setp.eq.s32 %p19, %r2, 0;
@%p19 bra $L__BB90_26;
setp.eq.s64 %p20, %rd3, 0;
shl.b32 %r173, %r2, 7;
mov.u32 %r174, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r175, %r174, %r173;
shl.b32 %r176, %r3, 2;
add.s32 %r177, %r175, %r176;
st.shared.f32 [%r177+-128], %f145;
@%p20 bra $L__BB90_26;
mov.u32 %r179, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r180, %r179, %r173;
add.s32 %r182, %r180, %r176;
st.shared.f32 [%r182+-128], %f143;
$L__BB90_26:
setp.ne.s32 %p21, %r2, 0;
bar.sync 0;
@%p21 bra $L__BB90_45;
setp.eq.s64 %p22, %rd3, 0;
mad.lo.s32 %r183, %r42, %r7, %r4;
mad.lo.s32 %r31, %r48, %r15, %r183;
shl.b32 %r184, %r3, 2;
mov.u32 %r185, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r32, %r185, %r184;
@%p22 bra $L__BB90_29;
mov.u32 %r187, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r188, %r187, %r184;
ld.shared.f32 %f76, [%r32];
add.ftz.f32 %f77, %f145, %f76;
ld.shared.f32 %f78, [%r188];
add.ftz.f32 %f79, %f143, %f78;
ld.shared.f32 %f80, [%r32+128];
add.ftz.f32 %f81, %f77, %f80;
ld.shared.f32 %f82, [%r188+128];
add.ftz.f32 %f83, %f79, %f82;
ld.shared.f32 %f84, [%r32+256];
add.ftz.f32 %f148, %f81, %f84;
ld.shared.f32 %f85, [%r188+256];
add.ftz.f32 %f143, %f83, %f85;
bra.uni $L__BB90_30;
$L__BB90_29:
ld.shared.f32 %f71, [%r32];
add.ftz.f32 %f72, %f145, %f71;
ld.shared.f32 %f73, [%r32+128];
add.ftz.f32 %f74, %f72, %f73;
ld.shared.f32 %f75, [%r32+256];
add.ftz.f32 %f148, %f74, %f75;
$L__BB90_30:
setp.eq.s64 %p23, %rd3, 0;
mov.b32 %r189, %f148;
shfl.sync.bfly.b32	%r190|%p24, %r189, 16, 31, -1;
mov.b32 %f86, %r190;
add.ftz.f32 %f87, %f148, %f86;
mov.b32 %r191, %f87;
shfl.sync.bfly.b32	%r192|%p25, %r191, 8, 31, -1;
mov.b32 %f88, %r192;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r193, %f89;
shfl.sync.bfly.b32	%r194|%p26, %r193, 4, 31, -1;
mov.b32 %f90, %r194;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r195, %f91;
shfl.sync.bfly.b32	%r196|%p27, %r195, 2, 31, -1;
mov.b32 %f92, %r196;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r197, %f93;
shfl.sync.bfly.b32	%r198|%p28, %r197, 1, 31, -1;
mov.b32 %f94, %r198;
add.ftz.f32 %f29, %f93, %f94;
@%p23 bra $L__BB90_32;
mov.b32 %r199, %f143;
shfl.sync.bfly.b32	%r200|%p29, %r199, 16, 31, -1;
mov.b32 %f95, %r200;
add.ftz.f32 %f96, %f143, %f95;
mov.b32 %r201, %f96;
shfl.sync.bfly.b32	%r202|%p30, %r201, 8, 31, -1;
mov.b32 %f97, %r202;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r203, %f98;
shfl.sync.bfly.b32	%r204|%p31, %r203, 4, 31, -1;
mov.b32 %f99, %r204;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r205, %f100;
shfl.sync.bfly.b32	%r206|%p32, %r205, 2, 31, -1;
mov.b32 %f101, %r206;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r207, %f102;
shfl.sync.bfly.b32	%r208|%p33, %r207, 1, 31, -1;
mov.b32 %f103, %r208;
add.ftz.f32 %f143, %f102, %f103;
$L__BB90_32:
setp.ne.s32 %p34, %r3, 0;
@%p34 bra $L__BB90_45;
setp.eq.s64 %p35, %rd3, 0;
add.ftz.f32 %f150, %f135, %f29;
@%p35 bra $L__BB90_44;
add.ftz.f32 %f33, %f134, %f143;
setp.gt.s32 %p36, %r1, 2;
@%p36 bra $L__BB90_38;
setp.eq.s32 %p39, %r1, 1;
@%p39 bra $L__BB90_41;
setp.eq.s32 %p40, %r1, 2;
@%p40 bra $L__BB90_37;
bra.uni $L__BB90_43;
$L__BB90_37:
mul.ftz.f32 %f121, %f33, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f122, %f121;
add.ftz.f32 %f123, %f122, 0f3F800000;
div.approx.ftz.f32 %f124, %f33, %f123;
mul.ftz.f32 %f150, %f150, %f124;
bra.uni $L__BB90_44;
$L__BB90_38:
setp.eq.s32 %p37, %r1, 3;
@%p37 bra $L__BB90_42;
setp.eq.s32 %p38, %r1, 6;
@%p38 bra $L__BB90_40;
bra.uni $L__BB90_43;
$L__BB90_40:
min.ftz.f32 %f104, %f33, %f1;
min.ftz.f32 %f105, %f150, %f1;
neg.ftz.f32 %f106, %f1;
max.ftz.f32 %f107, %f105, %f106;
mul.ftz.f32 %f108, %f104, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f109, %f108;
add.ftz.f32 %f110, %f109, 0f3F800000;
div.approx.ftz.f32 %f111, %f104, %f110;
mul.ftz.f32 %f150, %f107, %f111;
bra.uni $L__BB90_44;
$L__BB90_41:
mul.ftz.f32 %f125, %f33, 0f3F000000;
mul.ftz.f32 %f126, %f33, 0f3F4C422A;
mul.ftz.f32 %f127, %f33, 0f3D372713;
fma.rn.ftz.f32 %f128, %f33, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f126, %f128;
tanh.approx.f32 %f130, %f129;
add.ftz.f32 %f131, %f130, 0f3F800000;
mul.ftz.f32 %f132, %f125, %f131;
mul.ftz.f32 %f150, %f150, %f132;
bra.uni $L__BB90_44;
$L__BB90_42:
min.ftz.f32 %f112, %f33, 0f40E00000;
min.ftz.f32 %f113, %f150, 0f40E00000;
max.ftz.f32 %f114, %f113, 0fC0E00000;
mul.ftz.f32 %f115, %f112, 0fBFD9DB23;
mul.ftz.f32 %f116, %f115, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f117, %f116;
add.ftz.f32 %f118, %f117, 0f3F800000;
div.approx.ftz.f32 %f119, %f112, %f118;
add.ftz.f32 %f120, %f114, 0f3F800000;
mul.ftz.f32 %f150, %f120, %f119;
bra.uni $L__BB90_44;
$L__BB90_43:
mul.ftz.f32 %f150, %f150, %f33;
$L__BB90_44:
cvta.to.global.u64 %rd68, %rd6;
mul.wide.u32 %rd69, %r31, 4;
add.s64 %rd70, %rd68, %rd69;
st.global.f32 [%rd70], %f150;
$L__BB90_45:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .b32 %r<177>;
.reg .b32 %f<56>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd16;
cvta.to.global.u64 %rd2, %rd15;
mov.u32 %r1, %tid.y;
shl.b32 %r51, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r51, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r50, 5;
mov.u32 %r6, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd13, 0;
@%p1 bra $L__BB91_2;
mul.hi.u32 %r56, %r6, %r38;
add.s32 %r57, %r56, %r6;
shr.u32 %r169, %r57, %r39;
mov.u32 %r170, %r6;
bra.uni $L__BB91_3;
$L__BB91_2:
cvta.to.global.u64 %rd17, %rd13;
mul.wide.u32 %rd18, %r6, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.u32 %r169, [%rd19];
mul.hi.u32 %r52, %r6, %r34;
add.s32 %r53, %r52, %r6;
shr.u32 %r54, %r53, %r35;
mul.lo.s32 %r55, %r54, %r36;
sub.s32 %r170, %r6, %r55;
$L__BB91_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r58, %r12, %r44;
add.s32 %r59, %r58, %r12;
shr.u32 %r60, %r59, %r45;
mul.lo.s32 %r61, %r48, %r12;
cvt.u64.u32 %rd3, %r61;
mul.lo.s32 %r62, %r170, %r42;
cvt.u64.u32 %rd4, %r62;
mul.lo.s32 %r13, %r60, %r47;
mul.lo.s32 %r14, %r169, %r41;
mul.lo.s32 %r15, %r37, %r4;
shr.u32 %r174, %r3, 2;
setp.ge.u32 %p2, %r174, %r5;
mov.f32 %f55, 0f00000000;
@%p2 bra $L__BB91_10;
not.b32 %r63, %r174;
add.s32 %r17, %r5, %r63;
and.b32 %r64, %r17, 96;
setp.eq.s32 %p3, %r64, 96;
mov.f32 %f55, 0f00000000;
@%p3 bra $L__BB91_7;
shr.u32 %r65, %r17, 5;
add.s32 %r66, %r65, 1;
and.b32 %r67, %r66, 3;
neg.s32 %r172, %r67;
cvt.u64.u32 %rd20, %r3;
shr.u64 %rd21, %rd20, 2;
add.s64 %rd22, %rd21, %rd4;
add.s64 %rd23, %rd22, %rd3;
mad.lo.s64 %rd24, %rd23, 36, %rd1;
add.s64 %rd42, %rd24, 8;
and.b32 %r68, %r2, 3;
mul.wide.u32 %rd6, %r68, 8;
add.s64 %rd7, %rd2, 4;
add.s32 %r69, %r174, %r13;
add.s32 %r70, %r69, %r14;
add.s32 %r171, %r70, %r15;
mov.f32 %f55, 0f00000000;
$L__BB91_6:
.pragma "nounroll";
mul.wide.s32 %rd25, %r171, 34;
add.s64 %rd26, %rd7, %rd25;
add.s64 %rd27, %rd26, %rd6;
ld.global.nc.u16 %rs4, [%rd27+-2];
cvt.u32.u16 %r80, %rs4;
ld.global.nc.u16 %rs5, [%rd27];
cvt.u32.u16 %r81, %rs5;
shl.b32 %r82, %r81, 16;
or.b32 %r73, %r82, %r80;
add.s64 %rd28, %rd42, %rd6;
ld.global.u32 %r74, [%rd28+-4];
ld.global.nc.u16 %rs6, [%rd27+2];
cvt.u32.u16 %r83, %rs6;
ld.global.nc.u16 %rs7, [%rd27+4];
cvt.u32.u16 %r84, %rs7;
shl.b32 %r85, %r84, 16;
or.b32 %r77, %r85, %r83;
ld.global.u32 %r78, [%rd28];
ld.global.nc.u16 %rs1, [%rd26+-4];
{ cvt.f32.f16 %f13, %rs1;}
ld.global.u32 %r71, [%rd42+-8];
{.reg .f16 low,high;
mov.b32 {low,high}, %r71;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f14, %rs2;}
mov.b32 %r75, 0;
dp4a.s32.s32 %r72, %r73, %r74, %r75;
dp4a.s32.s32 %r76, %r77, %r78, %r72;
mul.ftz.f32 %f15, %f13, %f14;
cvt.rn.f32.s32 %f16, %r76;
fma.rn.ftz.f32 %f55, %f15, %f16, %f55;
add.s32 %r174, %r174, 32;
add.s32 %r172, %r172, 1;
setp.ne.s32 %p4, %r172, 0;
add.s64 %rd42, %rd42, 1152;
add.s32 %r171, %r171, 32;
@%p4 bra $L__BB91_6;
$L__BB91_7:
setp.lt.u32 %p5, %r17, 96;
@%p5 bra $L__BB91_10;
and.b32 %r86, %r2, 3;
mul.wide.u32 %rd29, %r86, 8;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd10, %rd30, 2178;
add.s32 %r87, %r174, %r13;
add.s32 %r88, %r87, %r14;
add.s32 %r175, %r88, %r15;
add.s64 %rd11, %rd2, 2176;
add.s64 %rd12, %rd4, %rd3;
shl.b32 %r89, %r2, 1;
and.b32 %r28, %r89, 6;
$L__BB91_9:
mul.wide.s32 %rd31, %r175, 34;
add.s64 %rd32, %rd10, %rd31;
add.s64 %rd33, %rd11, %rd31;
cvt.u64.u32 %rd34, %r174;
add.s64 %rd35, %rd12, %rd34;
mad.lo.s64 %rd36, %rd35, 36, %rd1;
ld.global.nc.u16 %rs20, [%rd32+-2176];
cvt.u32.u16 %r126, %rs20;
ld.global.nc.u16 %rs21, [%rd32+-2174];
cvt.u32.u16 %r127, %rs21;
shl.b32 %r128, %r127, 16;
or.b32 %r92, %r128, %r126;
mul.wide.u32 %rd37, %r28, 4;
add.s64 %rd38, %rd36, %rd37;
ld.global.u32 %r93, [%rd38+4];
ld.global.nc.u16 %rs22, [%rd32+-2172];
cvt.u32.u16 %r129, %rs22;
ld.global.nc.u16 %rs23, [%rd32+-2170];
cvt.u32.u16 %r130, %rs23;
shl.b32 %r131, %r130, 16;
or.b32 %r96, %r131, %r129;
ld.global.u32 %r97, [%rd38+8];
ld.global.nc.u16 %rs8, [%rd33+-2176];
{ cvt.f32.f16 %f17, %rs8;}
ld.global.u32 %r90, [%rd36];
{.reg .f16 low,high;
mov.b32 {low,high}, %r90;
mov.b16 %rs9, low;}
{ cvt.f32.f16 %f18, %rs9;}
mov.b32 %r121, 0;
dp4a.s32.s32 %r91, %r92, %r93, %r121;
dp4a.s32.s32 %r95, %r96, %r97, %r91;
mul.ftz.f32 %f25, %f17, %f18;
cvt.rn.f32.s32 %f26, %r95;
fma.rn.ftz.f32 %f27, %f25, %f26, %f55;
ld.global.nc.u16 %rs24, [%rd32+-1088];
cvt.u32.u16 %r132, %rs24;
ld.global.nc.u16 %rs25, [%rd32+-1086];
cvt.u32.u16 %r133, %rs25;
shl.b32 %r134, %r133, 16;
or.b32 %r101, %r134, %r132;
ld.global.u32 %r102, [%rd38+1156];
ld.global.nc.u16 %rs26, [%rd32+-1084];
cvt.u32.u16 %r135, %rs26;
ld.global.nc.u16 %rs27, [%rd32+-1082];
cvt.u32.u16 %r136, %rs27;
shl.b32 %r137, %r136, 16;
or.b32 %r105, %r137, %r135;
ld.global.u32 %r106, [%rd38+1160];
ld.global.nc.u16 %rs11, [%rd33+-1088];
{ cvt.f32.f16 %f19, %rs11;}
ld.global.u32 %r99, [%rd36+1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r99;
mov.b16 %rs12, low;}
{ cvt.f32.f16 %f20, %rs12;}
dp4a.s32.s32 %r100, %r101, %r102, %r121;
dp4a.s32.s32 %r104, %r105, %r106, %r100;
mul.ftz.f32 %f28, %f19, %f20;
cvt.rn.f32.s32 %f29, %r104;
fma.rn.ftz.f32 %f30, %f28, %f29, %f27;
ld.global.nc.u16 %rs28, [%rd32];
cvt.u32.u16 %r138, %rs28;
ld.global.nc.u16 %rs29, [%rd32+2];
cvt.u32.u16 %r139, %rs29;
shl.b32 %r140, %r139, 16;
or.b32 %r110, %r140, %r138;
ld.global.u32 %r111, [%rd38+2308];
ld.global.nc.u16 %rs30, [%rd32+4];
cvt.u32.u16 %r141, %rs30;
ld.global.nc.u16 %rs31, [%rd32+6];
cvt.u32.u16 %r142, %rs31;
shl.b32 %r143, %r142, 16;
or.b32 %r114, %r143, %r141;
ld.global.u32 %r115, [%rd38+2312];
ld.global.nc.u16 %rs14, [%rd33];
{ cvt.f32.f16 %f21, %rs14;}
ld.global.u32 %r108, [%rd36+2304];
{.reg .f16 low,high;
mov.b32 {low,high}, %r108;
mov.b16 %rs15, low;}
{ cvt.f32.f16 %f22, %rs15;}
dp4a.s32.s32 %r109, %r110, %r111, %r121;
dp4a.s32.s32 %r113, %r114, %r115, %r109;
mul.ftz.f32 %f31, %f21, %f22;
cvt.rn.f32.s32 %f32, %r113;
fma.rn.ftz.f32 %f33, %f31, %f32, %f30;
ld.global.nc.u16 %rs32, [%rd32+1088];
cvt.u32.u16 %r144, %rs32;
ld.global.nc.u16 %rs33, [%rd32+1090];
cvt.u32.u16 %r145, %rs33;
shl.b32 %r146, %r145, 16;
or.b32 %r119, %r146, %r144;
ld.global.u32 %r120, [%rd38+3460];
ld.global.nc.u16 %rs34, [%rd32+1092];
cvt.u32.u16 %r147, %rs34;
ld.global.nc.u16 %rs35, [%rd32+1094];
cvt.u32.u16 %r148, %rs35;
shl.b32 %r149, %r148, 16;
or.b32 %r123, %r149, %r147;
ld.global.u32 %r124, [%rd38+3464];
ld.global.nc.u16 %rs17, [%rd33+1088];
{ cvt.f32.f16 %f23, %rs17;}
ld.global.u32 %r117, [%rd36+3456];
{.reg .f16 low,high;
mov.b32 {low,high}, %r117;
mov.b16 %rs18, low;}
{ cvt.f32.f16 %f24, %rs18;}
dp4a.s32.s32 %r118, %r119, %r120, %r121;
dp4a.s32.s32 %r122, %r123, %r124, %r118;
mul.ftz.f32 %f34, %f23, %f24;
cvt.rn.f32.s32 %f35, %r122;
fma.rn.ftz.f32 %f55, %f34, %f35, %f33;
add.s32 %r174, %r174, 128;
add.s32 %r175, %r175, 128;
setp.lt.u32 %p6, %r174, %r5;
@%p6 bra $L__BB91_9;
$L__BB91_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB91_12;
shl.b32 %r150, %r1, 7;
mov.u32 %r151, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r152, %r151, %r150;
shl.b32 %r153, %r2, 2;
add.s32 %r154, %r152, %r153;
st.shared.f32 [%r154+-128], %f55;
$L__BB91_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB91_15;
mad.lo.s32 %r155, %r43, %r6, %r4;
mad.lo.s32 %r33, %r49, %r12, %r155;
shl.b32 %r156, %r2, 2;
mov.u32 %r157, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r158, %r157, %r156;
ld.shared.f32 %f36, [%r158];
add.ftz.f32 %f37, %f55, %f36;
ld.shared.f32 %f38, [%r158+128];
add.ftz.f32 %f39, %f37, %f38;
ld.shared.f32 %f40, [%r158+256];
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r159, %f41;
shfl.sync.bfly.b32	%r160|%p9, %r159, 16, 31, -1;
mov.b32 %f42, %r160;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r161, %f43;
shfl.sync.bfly.b32	%r162|%p10, %r161, 8, 31, -1;
mov.b32 %f44, %r162;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r163, %f45;
shfl.sync.bfly.b32	%r164|%p11, %r163, 4, 31, -1;
mov.b32 %f46, %r164;
add.ftz.f32 %f47, %f45, %f46;
mov.b32 %r165, %f47;
shfl.sync.bfly.b32	%r166|%p12, %r165, 2, 31, -1;
mov.b32 %f48, %r166;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r167, %f49;
shfl.sync.bfly.b32	%r168|%p13, %r167, 1, 31, -1;
mov.b32 %f50, %r168;
add.ftz.f32 %f8, %f49, %f50;
setp.ne.s32 %p14, %r2, 0;
@%p14 bra $L__BB91_15;
cvta.to.global.u64 %rd39, %rd14;
mul.wide.u32 %rd40, %r33, 4;
add.s64 %rd41, %rd39, %rd40;
st.global.f32 [%rd41], %f8;
$L__BB91_15:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<19>;
.reg .b32 %r<216>;
.reg .b32 %f<151>;
.reg .b64 %rd<72>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd5, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd25;
mov.u32 %r2, %tid.y;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r49, 5;
setp.ne.s64 %p3, %rd24, 0;
mov.u32 %r210, %ctaid.y;
mov.u32 %r51, %nctaid.y;
add.s32 %r53, %r51, -1;
setp.eq.s32 %p4, %r210, %r53;
and.pred %p1, %p3, %p4;
selp.b32 %r7, 0, %r210, %p1;
selp.b64 %rd27, %rd24, %rd23, %p1;
selp.b64 %rd6, %rd22, %rd26, %p1;
cvta.to.global.u64 %rd7, %rd27;
griddepcontrol.wait;
@%p1 bra $L__BB92_4;
setp.eq.s64 %p5, %rd21, 0;
@%p5 bra $L__BB92_3;
cvta.to.global.u64 %rd28, %rd21;
mul.wide.u32 %rd29, %r210, 4;
add.s64 %rd30, %rd28, %rd29;
ld.global.u32 %r210, [%rd30];
bra.uni $L__BB92_5;
$L__BB92_3:
mul.hi.u32 %r54, %r210, %r37;
add.s32 %r55, %r54, %r210;
shr.u32 %r211, %r55, %r38;
mov.u32 %r212, %r210;
bra.uni $L__BB92_6;
$L__BB92_4:
setp.eq.s64 %p6, %rd21, 0;
mov.b32 %r210, 0;
mov.u32 %r211, %r210;
mov.u32 %r212, %r210;
@%p6 bra $L__BB92_6;
$L__BB92_5:
mul.hi.u32 %r57, %r7, %r33;
add.s32 %r58, %r57, %r7;
shr.u32 %r59, %r58, %r34;
mul.lo.s32 %r60, %r59, %r35;
sub.s32 %r212, %r7, %r60;
mov.u32 %r211, %r210;
$L__BB92_6:
mov.u32 %r15, %ctaid.z;
mul.hi.u32 %r61, %r15, %r43;
add.s32 %r62, %r61, %r15;
shr.u32 %r16, %r62, %r44;
setp.ne.s64 %p7, %rd3, 0;
setp.ne.s64 %p8, %rd4, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd31, %rd5, %rd3, %p1;
cvta.to.global.u64 %rd8, %rd31;
or.b32 %r63, %r3, %r2;
setp.ne.s32 %p9, %r63, 0;
mov.f32 %f134, 0f00000000;
mov.f32 %f135, %f134;
@%p9 bra $L__BB92_11;
setp.eq.s64 %p10, %rd2, 0;
mov.f32 %f135, 0f00000000;
@%p10 bra $L__BB92_9;
mul.lo.s32 %r64, %r48, %r15;
cvt.u64.u32 %rd32, %r64;
mul.lo.s32 %r65, %r210, %r42;
cvt.u64.u32 %rd33, %r65;
add.s32 %r66, %r3, %r4;
cvt.u64.u32 %rd34, %r66;
add.s64 %rd35, %rd34, %rd32;
add.s64 %rd36, %rd35, %rd33;
cvta.to.global.u64 %rd37, %rd2;
shl.b64 %rd38, %rd36, 2;
add.s64 %rd39, %rd37, %rd38;
ld.global.f32 %f135, [%rd39];
$L__BB92_9:
mov.f32 %f134, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB92_11;
mul.lo.s32 %r67, %r48, %r15;
cvt.u64.u32 %rd40, %r67;
mul.lo.s32 %r68, %r210, %r42;
cvt.u64.u32 %rd41, %r68;
add.s32 %r69, %r3, %r4;
cvt.u64.u32 %rd42, %r69;
add.s64 %rd43, %rd42, %rd40;
add.s64 %rd44, %rd43, %rd41;
cvta.to.global.u64 %rd45, %rd4;
shl.b64 %rd46, %rd44, 2;
add.s64 %rd47, %rd45, %rd46;
ld.global.f32 %f134, [%rd47];
$L__BB92_11:
mul.lo.s32 %r70, %r47, %r15;
cvt.u64.u32 %rd9, %r70;
mul.lo.s32 %r71, %r212, %r41;
cvt.u64.u32 %rd10, %r71;
mul.lo.s32 %r17, %r16, %r46;
mul.lo.s32 %r18, %r211, %r40;
mul.lo.s32 %r19, %r36, %r4;
shl.b32 %r72, %r2, 5;
add.s32 %r73, %r72, %r3;
shr.u32 %r215, %r73, 2;
setp.ge.u32 %p12, %r215, %r5;
mov.f32 %f145, 0f00000000;
mov.f32 %f143, %f145;
@%p12 bra $L__BB92_23;
not.b32 %r74, %r215;
add.s32 %r21, %r5, %r74;
and.b32 %r75, %r21, 32;
setp.ne.s32 %p13, %r75, 0;
mov.f32 %f143, 0f00000000;
mov.f32 %f145, %f143;
@%p13 bra $L__BB92_16;
setp.eq.s64 %p14, %rd3, 0;
cvt.u64.u32 %rd48, %r215;
add.s64 %rd49, %rd10, %rd9;
add.s64 %rd50, %rd49, %rd48;
mad.lo.s64 %rd11, %rd50, 36, %rd1;
add.s32 %r85, %r17, %r19;
add.s32 %r86, %r85, %r18;
add.s32 %r22, %r86, %r215;
mul.wide.s32 %rd51, %r22, 34;
add.s64 %rd52, %rd7, %rd51;
shl.b32 %r87, %r3, 2;
and.b32 %r23, %r87, 12;
mul.wide.u32 %rd53, %r23, 2;
add.s64 %rd54, %rd52, %rd53;
ld.global.u16 %r88, [%rd54+2];
ld.global.u16 %r89, [%rd54+4];
shl.b32 %r90, %r89, 16;
or.b32 %r78, %r90, %r88;
shl.b32 %r91, %r3, 3;
cvt.u64.u32 %rd55, %r91;
and.b64 %rd56, %rd55, 24;
add.s64 %rd12, %rd11, %rd56;
ld.global.u32 %r79, [%rd12+4];
ld.global.u16 %r92, [%rd54+6];
ld.global.u16 %r93, [%rd54+8];
shl.b32 %r94, %r93, 16;
or.b32 %r82, %r94, %r92;
ld.global.u32 %r83, [%rd12+8];
ld.global.u16 %rs1, [%rd52];
{ cvt.f32.f16 %f46, %rs1;}
ld.global.u32 %r76, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high}, %r76;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f47, %rs2;}
mov.b32 %r80, 0;
dp4a.s32.s32 %r77, %r78, %r79, %r80;
dp4a.s32.s32 %r81, %r82, %r83, %r77;
mul.ftz.f32 %f49, %f46, %f47;
cvt.rn.f32.s32 %f50, %r81;
fma.rn.ftz.f32 %f145, %f49, %f50, 0f00000000;
mov.f32 %f143, 0f00000000;
@%p14 bra $L__BB92_15;
add.s64 %rd58, %rd8, %rd51;
add.s64 %rd60, %rd58, %rd53;
ld.global.u16 %r104, [%rd60+2];
ld.global.u16 %r105, [%rd60+4];
shl.b32 %r106, %r105, 16;
or.b32 %r97, %r106, %r104;
ld.global.u32 %r98, [%rd12+4];
ld.global.u16 %r107, [%rd60+6];
ld.global.u16 %r108, [%rd60+8];
shl.b32 %r109, %r108, 16;
or.b32 %r101, %r109, %r107;
ld.global.u32 %r102, [%rd12+8];
ld.global.u16 %rs4, [%rd58];
{ cvt.f32.f16 %f51, %rs4;}
ld.global.u32 %r95, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high}, %r95;
mov.b16 %rs5, low;}
{ cvt.f32.f16 %f52, %rs5;}
mov.b32 %r99, 0;
dp4a.s32.s32 %r96, %r97, %r98, %r99;
dp4a.s32.s32 %r100, %r101, %r102, %r96;
mul.ftz.f32 %f53, %f51, %f52;
cvt.rn.f32.s32 %f54, %r100;
fma.rn.ftz.f32 %f143, %f53, %f54, 0f00000000;
$L__BB92_15:
add.s32 %r215, %r215, 32;
$L__BB92_16:
setp.lt.u32 %p15, %r21, 32;
@%p15 bra $L__BB92_23;
and.b32 %r110, %r3, 3;
mul.wide.u32 %rd13, %r110, 8;
cvt.u64.u32 %rd61, %r215;
add.s64 %rd62, %rd61, %rd10;
add.s64 %rd63, %rd62, %rd9;
mad.lo.s64 %rd64, %rd63, 36, %rd1;
add.s64 %rd71, %rd64, 1152;
add.s32 %r111, %r215, %r17;
add.s32 %r112, %r111, %r18;
add.s32 %r214, %r112, %r19;
$L__BB92_18:
setp.eq.s64 %p16, %rd3, 0;
mul.wide.s32 %rd65, %r214, 34;
add.s64 %rd16, %rd7, %rd65;
add.s64 %rd17, %rd8, %rd65;
add.s64 %rd18, %rd16, %rd13;
ld.global.u16 %r122, [%rd18+2];
ld.global.u16 %r123, [%rd18+4];
shl.b32 %r124, %r123, 16;
or.b32 %r115, %r124, %r122;
add.s64 %rd19, %rd71, %rd13;
ld.global.u32 %r116, [%rd19+-1148];
ld.global.u16 %r125, [%rd18+6];
ld.global.u16 %r126, [%rd18+8];
shl.b32 %r127, %r126, 16;
or.b32 %r119, %r127, %r125;
ld.global.u32 %r120, [%rd19+-1144];
ld.global.u16 %rs7, [%rd16];
{ cvt.f32.f16 %f55, %rs7;}
ld.global.u32 %r113, [%rd71+-1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r113;
mov.b16 %rs8, low;}
{ cvt.f32.f16 %f56, %rs8;}
mov.b32 %r117, 0;
dp4a.s32.s32 %r114, %r115, %r116, %r117;
dp4a.s32.s32 %r118, %r119, %r120, %r114;
mul.ftz.f32 %f57, %f55, %f56;
cvt.rn.f32.s32 %f58, %r118;
fma.rn.ftz.f32 %f16, %f57, %f58, %f145;
@%p16 bra $L__BB92_20;
add.s64 %rd66, %rd17, %rd13;
ld.global.u16 %r137, [%rd66+2];
ld.global.u16 %r138, [%rd66+4];
shl.b32 %r139, %r138, 16;
or.b32 %r130, %r139, %r137;
ld.global.u32 %r131, [%rd19+-1148];
ld.global.u16 %r140, [%rd66+6];
ld.global.u16 %r141, [%rd66+8];
shl.b32 %r142, %r141, 16;
or.b32 %r134, %r142, %r140;
ld.global.u32 %r135, [%rd19+-1144];
ld.global.u16 %rs10, [%rd17];
{ cvt.f32.f16 %f59, %rs10;}
ld.global.u32 %r128, [%rd71+-1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r128;
mov.b16 %rs11, low;}
{ cvt.f32.f16 %f60, %rs11;}
mov.b32 %r132, 0;
dp4a.s32.s32 %r129, %r130, %r131, %r132;
dp4a.s32.s32 %r133, %r134, %r135, %r129;
mul.ftz.f32 %f61, %f59, %f60;
cvt.rn.f32.s32 %f62, %r133;
fma.rn.ftz.f32 %f143, %f61, %f62, %f143;
$L__BB92_20:
setp.eq.s64 %p17, %rd3, 0;
ld.global.u16 %r152, [%rd18+1090];
ld.global.u16 %r153, [%rd18+1092];
shl.b32 %r154, %r153, 16;
or.b32 %r145, %r154, %r152;
ld.global.u32 %r146, [%rd19+4];
ld.global.u16 %r155, [%rd18+1094];
ld.global.u16 %r156, [%rd18+1096];
shl.b32 %r157, %r156, 16;
or.b32 %r149, %r157, %r155;
ld.global.u32 %r150, [%rd19+8];
ld.global.u16 %rs13, [%rd16+1088];
{ cvt.f32.f16 %f63, %rs13;}
ld.global.u32 %r143, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high}, %r143;
mov.b16 %rs14, low;}
{ cvt.f32.f16 %f64, %rs14;}
mov.b32 %r147, 0;
dp4a.s32.s32 %r144, %r145, %r146, %r147;
dp4a.s32.s32 %r148, %r149, %r150, %r144;
mul.ftz.f32 %f65, %f63, %f64;
cvt.rn.f32.s32 %f66, %r148;
fma.rn.ftz.f32 %f145, %f65, %f66, %f16;
@%p17 bra $L__BB92_22;
add.s64 %rd67, %rd17, %rd13;
ld.global.u16 %r167, [%rd67+1090];
ld.global.u16 %r168, [%rd67+1092];
shl.b32 %r169, %r168, 16;
or.b32 %r160, %r169, %r167;
ld.global.u32 %r161, [%rd19+4];
ld.global.u16 %r170, [%rd67+1094];
ld.global.u16 %r171, [%rd67+1096];
shl.b32 %r172, %r171, 16;
or.b32 %r164, %r172, %r170;
ld.global.u32 %r165, [%rd19+8];
ld.global.u16 %rs16, [%rd17+1088];
{ cvt.f32.f16 %f67, %rs16;}
ld.global.u32 %r158, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high}, %r158;
mov.b16 %rs17, low;}
{ cvt.f32.f16 %f68, %rs17;}
mov.b32 %r162, 0;
dp4a.s32.s32 %r159, %r160, %r161, %r162;
dp4a.s32.s32 %r163, %r164, %r165, %r159;
mul.ftz.f32 %f69, %f67, %f68;
cvt.rn.f32.s32 %f70, %r163;
fma.rn.ftz.f32 %f143, %f69, %f70, %f143;
$L__BB92_22:
add.s32 %r215, %r215, 64;
add.s64 %rd71, %rd71, 2304;
add.s32 %r214, %r214, 64;
setp.lt.u32 %p18, %r215, %r5;
@%p18 bra $L__BB92_18;
$L__BB92_23:
setp.eq.s32 %p19, %r2, 0;
@%p19 bra $L__BB92_26;
setp.eq.s64 %p20, %rd3, 0;
shl.b32 %r173, %r2, 7;
mov.u32 %r174, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r175, %r174, %r173;
shl.b32 %r176, %r3, 2;
add.s32 %r177, %r175, %r176;
st.shared.f32 [%r177+-128], %f145;
@%p20 bra $L__BB92_26;
mov.u32 %r179, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r180, %r179, %r173;
add.s32 %r182, %r180, %r176;
st.shared.f32 [%r182+-128], %f143;
$L__BB92_26:
setp.ne.s32 %p21, %r2, 0;
bar.sync 0;
@%p21 bra $L__BB92_45;
setp.eq.s64 %p22, %rd3, 0;
mad.lo.s32 %r183, %r42, %r7, %r4;
mad.lo.s32 %r31, %r48, %r15, %r183;
shl.b32 %r184, %r3, 2;
mov.u32 %r185, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r32, %r185, %r184;
@%p22 bra $L__BB92_29;
mov.u32 %r187, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r188, %r187, %r184;
ld.shared.f32 %f76, [%r32];
add.ftz.f32 %f77, %f145, %f76;
ld.shared.f32 %f78, [%r188];
add.ftz.f32 %f79, %f143, %f78;
ld.shared.f32 %f80, [%r32+128];
add.ftz.f32 %f81, %f77, %f80;
ld.shared.f32 %f82, [%r188+128];
add.ftz.f32 %f83, %f79, %f82;
ld.shared.f32 %f84, [%r32+256];
add.ftz.f32 %f148, %f81, %f84;
ld.shared.f32 %f85, [%r188+256];
add.ftz.f32 %f143, %f83, %f85;
bra.uni $L__BB92_30;
$L__BB92_29:
ld.shared.f32 %f71, [%r32];
add.ftz.f32 %f72, %f145, %f71;
ld.shared.f32 %f73, [%r32+128];
add.ftz.f32 %f74, %f72, %f73;
ld.shared.f32 %f75, [%r32+256];
add.ftz.f32 %f148, %f74, %f75;
$L__BB92_30:
setp.eq.s64 %p23, %rd3, 0;
mov.b32 %r189, %f148;
shfl.sync.bfly.b32	%r190|%p24, %r189, 16, 31, -1;
mov.b32 %f86, %r190;
add.ftz.f32 %f87, %f148, %f86;
mov.b32 %r191, %f87;
shfl.sync.bfly.b32	%r192|%p25, %r191, 8, 31, -1;
mov.b32 %f88, %r192;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r193, %f89;
shfl.sync.bfly.b32	%r194|%p26, %r193, 4, 31, -1;
mov.b32 %f90, %r194;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r195, %f91;
shfl.sync.bfly.b32	%r196|%p27, %r195, 2, 31, -1;
mov.b32 %f92, %r196;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r197, %f93;
shfl.sync.bfly.b32	%r198|%p28, %r197, 1, 31, -1;
mov.b32 %f94, %r198;
add.ftz.f32 %f29, %f93, %f94;
@%p23 bra $L__BB92_32;
mov.b32 %r199, %f143;
shfl.sync.bfly.b32	%r200|%p29, %r199, 16, 31, -1;
mov.b32 %f95, %r200;
add.ftz.f32 %f96, %f143, %f95;
mov.b32 %r201, %f96;
shfl.sync.bfly.b32	%r202|%p30, %r201, 8, 31, -1;
mov.b32 %f97, %r202;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r203, %f98;
shfl.sync.bfly.b32	%r204|%p31, %r203, 4, 31, -1;
mov.b32 %f99, %r204;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r205, %f100;
shfl.sync.bfly.b32	%r206|%p32, %r205, 2, 31, -1;
mov.b32 %f101, %r206;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r207, %f102;
shfl.sync.bfly.b32	%r208|%p33, %r207, 1, 31, -1;
mov.b32 %f103, %r208;
add.ftz.f32 %f143, %f102, %f103;
$L__BB92_32:
setp.ne.s32 %p34, %r3, 0;
@%p34 bra $L__BB92_45;
setp.eq.s64 %p35, %rd3, 0;
add.ftz.f32 %f150, %f135, %f29;
@%p35 bra $L__BB92_44;
add.ftz.f32 %f33, %f134, %f143;
setp.gt.s32 %p36, %r1, 2;
@%p36 bra $L__BB92_38;
setp.eq.s32 %p39, %r1, 1;
@%p39 bra $L__BB92_41;
setp.eq.s32 %p40, %r1, 2;
@%p40 bra $L__BB92_37;
bra.uni $L__BB92_43;
$L__BB92_37:
mul.ftz.f32 %f121, %f33, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f122, %f121;
add.ftz.f32 %f123, %f122, 0f3F800000;
div.approx.ftz.f32 %f124, %f33, %f123;
mul.ftz.f32 %f150, %f150, %f124;
bra.uni $L__BB92_44;
$L__BB92_38:
setp.eq.s32 %p37, %r1, 3;
@%p37 bra $L__BB92_42;
setp.eq.s32 %p38, %r1, 6;
@%p38 bra $L__BB92_40;
bra.uni $L__BB92_43;
$L__BB92_40:
min.ftz.f32 %f104, %f33, %f1;
min.ftz.f32 %f105, %f150, %f1;
neg.ftz.f32 %f106, %f1;
max.ftz.f32 %f107, %f105, %f106;
mul.ftz.f32 %f108, %f104, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f109, %f108;
add.ftz.f32 %f110, %f109, 0f3F800000;
div.approx.ftz.f32 %f111, %f104, %f110;
mul.ftz.f32 %f150, %f107, %f111;
bra.uni $L__BB92_44;
$L__BB92_41:
mul.ftz.f32 %f125, %f33, 0f3F000000;
mul.ftz.f32 %f126, %f33, 0f3F4C422A;
mul.ftz.f32 %f127, %f33, 0f3D372713;
fma.rn.ftz.f32 %f128, %f33, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f126, %f128;
tanh.approx.f32 %f130, %f129;
add.ftz.f32 %f131, %f130, 0f3F800000;
mul.ftz.f32 %f132, %f125, %f131;
mul.ftz.f32 %f150, %f150, %f132;
bra.uni $L__BB92_44;
$L__BB92_42:
min.ftz.f32 %f112, %f33, 0f40E00000;
min.ftz.f32 %f113, %f150, 0f40E00000;
max.ftz.f32 %f114, %f113, 0fC0E00000;
mul.ftz.f32 %f115, %f112, 0fBFD9DB23;
mul.ftz.f32 %f116, %f115, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f117, %f116;
add.ftz.f32 %f118, %f117, 0f3F800000;
div.approx.ftz.f32 %f119, %f112, %f118;
add.ftz.f32 %f120, %f114, 0f3F800000;
mul.ftz.f32 %f150, %f120, %f119;
bra.uni $L__BB92_44;
$L__BB92_43:
mul.ftz.f32 %f150, %f150, %f33;
$L__BB92_44:
cvta.to.global.u64 %rd68, %rd6;
mul.wide.u32 %rd69, %r31, 4;
add.s64 %rd70, %rd68, %rd69;
st.global.f32 [%rd70], %f150;
$L__BB92_45:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_18
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .b32 %r<177>;
.reg .b32 %f<56>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
)PTX"
R"PTX(ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd16;
cvta.to.global.u64 %rd2, %rd15;
mov.u32 %r1, %tid.y;
shl.b32 %r51, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r51, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r50, 5;
mov.u32 %r6, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd13, 0;
@%p1 bra $L__BB93_2;
mul.hi.u32 %r56, %r6, %r38;
add.s32 %r57, %r56, %r6;
shr.u32 %r169, %r57, %r39;
mov.u32 %r170, %r6;
bra.uni $L__BB93_3;
$L__BB93_2:
cvta.to.global.u64 %rd17, %rd13;
mul.wide.u32 %rd18, %r6, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.u32 %r169, [%rd19];
mul.hi.u32 %r52, %r6, %r34;
add.s32 %r53, %r52, %r6;
shr.u32 %r54, %r53, %r35;
mul.lo.s32 %r55, %r54, %r36;
sub.s32 %r170, %r6, %r55;
$L__BB93_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r58, %r12, %r44;
add.s32 %r59, %r58, %r12;
shr.u32 %r60, %r59, %r45;
mul.lo.s32 %r61, %r48, %r12;
cvt.u64.u32 %rd3, %r61;
mul.lo.s32 %r62, %r170, %r42;
cvt.u64.u32 %rd4, %r62;
mul.lo.s32 %r13, %r60, %r47;
mul.lo.s32 %r14, %r169, %r41;
mul.lo.s32 %r15, %r37, %r4;
shr.u32 %r174, %r3, 2;
setp.ge.u32 %p2, %r174, %r5;
mov.f32 %f55, 0f00000000;
@%p2 bra $L__BB93_10;
not.b32 %r63, %r174;
add.s32 %r17, %r5, %r63;
and.b32 %r64, %r17, 96;
setp.eq.s32 %p3, %r64, 96;
mov.f32 %f55, 0f00000000;
@%p3 bra $L__BB93_7;
shr.u32 %r65, %r17, 5;
add.s32 %r66, %r65, 1;
and.b32 %r67, %r66, 3;
neg.s32 %r172, %r67;
cvt.u64.u32 %rd20, %r3;
shr.u64 %rd21, %rd20, 2;
add.s64 %rd22, %rd21, %rd4;
add.s64 %rd23, %rd22, %rd3;
mad.lo.s64 %rd24, %rd23, 36, %rd1;
add.s64 %rd42, %rd24, 8;
and.b32 %r68, %r2, 3;
mul.wide.u32 %rd6, %r68, 8;
add.s64 %rd7, %rd2, 4;
add.s32 %r69, %r174, %r13;
add.s32 %r70, %r69, %r14;
add.s32 %r171, %r70, %r15;
mov.f32 %f55, 0f00000000;
$L__BB93_6:
.pragma "nounroll";
mul.wide.s32 %rd25, %r171, 34;
add.s64 %rd26, %rd7, %rd25;
add.s64 %rd27, %rd26, %rd6;
ld.global.nc.u16 %rs4, [%rd27+-2];
cvt.u32.u16 %r80, %rs4;
ld.global.nc.u16 %rs5, [%rd27];
cvt.u32.u16 %r81, %rs5;
shl.b32 %r82, %r81, 16;
or.b32 %r73, %r82, %r80;
add.s64 %rd28, %rd42, %rd6;
ld.global.u32 %r74, [%rd28+-4];
ld.global.nc.u16 %rs6, [%rd27+2];
cvt.u32.u16 %r83, %rs6;
ld.global.nc.u16 %rs7, [%rd27+4];
cvt.u32.u16 %r84, %rs7;
shl.b32 %r85, %r84, 16;
or.b32 %r77, %r85, %r83;
ld.global.u32 %r78, [%rd28];
ld.global.nc.u16 %rs1, [%rd26+-4];
{ cvt.f32.f16 %f13, %rs1;}
ld.global.u32 %r71, [%rd42+-8];
{.reg .f16 low,high;
mov.b32 {low,high}, %r71;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f14, %rs2;}
mov.b32 %r75, 0;
dp4a.s32.s32 %r72, %r73, %r74, %r75;
dp4a.s32.s32 %r76, %r77, %r78, %r72;
mul.ftz.f32 %f15, %f13, %f14;
cvt.rn.f32.s32 %f16, %r76;
fma.rn.ftz.f32 %f55, %f15, %f16, %f55;
add.s32 %r174, %r174, 32;
add.s32 %r172, %r172, 1;
setp.ne.s32 %p4, %r172, 0;
add.s64 %rd42, %rd42, 1152;
add.s32 %r171, %r171, 32;
@%p4 bra $L__BB93_6;
$L__BB93_7:
setp.lt.u32 %p5, %r17, 96;
@%p5 bra $L__BB93_10;
and.b32 %r86, %r2, 3;
mul.wide.u32 %rd29, %r86, 8;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd10, %rd30, 2178;
add.s32 %r87, %r174, %r13;
add.s32 %r88, %r87, %r14;
add.s32 %r175, %r88, %r15;
add.s64 %rd11, %rd2, 2176;
add.s64 %rd12, %rd4, %rd3;
shl.b32 %r89, %r2, 1;
and.b32 %r28, %r89, 6;
$L__BB93_9:
mul.wide.s32 %rd31, %r175, 34;
add.s64 %rd32, %rd10, %rd31;
add.s64 %rd33, %rd11, %rd31;
cvt.u64.u32 %rd34, %r174;
add.s64 %rd35, %rd12, %rd34;
mad.lo.s64 %rd36, %rd35, 36, %rd1;
ld.global.nc.u16 %rs20, [%rd32+-2176];
cvt.u32.u16 %r126, %rs20;
ld.global.nc.u16 %rs21, [%rd32+-2174];
cvt.u32.u16 %r127, %rs21;
shl.b32 %r128, %r127, 16;
or.b32 %r92, %r128, %r126;
mul.wide.u32 %rd37, %r28, 4;
add.s64 %rd38, %rd36, %rd37;
ld.global.u32 %r93, [%rd38+4];
ld.global.nc.u16 %rs22, [%rd32+-2172];
cvt.u32.u16 %r129, %rs22;
ld.global.nc.u16 %rs23, [%rd32+-2170];
cvt.u32.u16 %r130, %rs23;
shl.b32 %r131, %r130, 16;
or.b32 %r96, %r131, %r129;
ld.global.u32 %r97, [%rd38+8];
ld.global.nc.u16 %rs8, [%rd33+-2176];
{ cvt.f32.f16 %f17, %rs8;}
ld.global.u32 %r90, [%rd36];
{.reg .f16 low,high;
mov.b32 {low,high}, %r90;
mov.b16 %rs9, low;}
{ cvt.f32.f16 %f18, %rs9;}
mov.b32 %r121, 0;
dp4a.s32.s32 %r91, %r92, %r93, %r121;
dp4a.s32.s32 %r95, %r96, %r97, %r91;
mul.ftz.f32 %f25, %f17, %f18;
cvt.rn.f32.s32 %f26, %r95;
fma.rn.ftz.f32 %f27, %f25, %f26, %f55;
ld.global.nc.u16 %rs24, [%rd32+-1088];
cvt.u32.u16 %r132, %rs24;
ld.global.nc.u16 %rs25, [%rd32+-1086];
cvt.u32.u16 %r133, %rs25;
shl.b32 %r134, %r133, 16;
or.b32 %r101, %r134, %r132;
ld.global.u32 %r102, [%rd38+1156];
ld.global.nc.u16 %rs26, [%rd32+-1084];
cvt.u32.u16 %r135, %rs26;
ld.global.nc.u16 %rs27, [%rd32+-1082];
cvt.u32.u16 %r136, %rs27;
shl.b32 %r137, %r136, 16;
or.b32 %r105, %r137, %r135;
ld.global.u32 %r106, [%rd38+1160];
ld.global.nc.u16 %rs11, [%rd33+-1088];
{ cvt.f32.f16 %f19, %rs11;}
ld.global.u32 %r99, [%rd36+1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r99;
mov.b16 %rs12, low;}
{ cvt.f32.f16 %f20, %rs12;}
dp4a.s32.s32 %r100, %r101, %r102, %r121;
dp4a.s32.s32 %r104, %r105, %r106, %r100;
mul.ftz.f32 %f28, %f19, %f20;
cvt.rn.f32.s32 %f29, %r104;
fma.rn.ftz.f32 %f30, %f28, %f29, %f27;
ld.global.nc.u16 %rs28, [%rd32];
cvt.u32.u16 %r138, %rs28;
ld.global.nc.u16 %rs29, [%rd32+2];
cvt.u32.u16 %r139, %rs29;
shl.b32 %r140, %r139, 16;
or.b32 %r110, %r140, %r138;
ld.global.u32 %r111, [%rd38+2308];
ld.global.nc.u16 %rs30, [%rd32+4];
cvt.u32.u16 %r141, %rs30;
ld.global.nc.u16 %rs31, [%rd32+6];
cvt.u32.u16 %r142, %rs31;
shl.b32 %r143, %r142, 16;
or.b32 %r114, %r143, %r141;
ld.global.u32 %r115, [%rd38+2312];
ld.global.nc.u16 %rs14, [%rd33];
{ cvt.f32.f16 %f21, %rs14;}
ld.global.u32 %r108, [%rd36+2304];
{.reg .f16 low,high;
mov.b32 {low,high}, %r108;
mov.b16 %rs15, low;}
{ cvt.f32.f16 %f22, %rs15;}
dp4a.s32.s32 %r109, %r110, %r111, %r121;
dp4a.s32.s32 %r113, %r114, %r115, %r109;
mul.ftz.f32 %f31, %f21, %f22;
cvt.rn.f32.s32 %f32, %r113;
fma.rn.ftz.f32 %f33, %f31, %f32, %f30;
ld.global.nc.u16 %rs32, [%rd32+1088];
cvt.u32.u16 %r144, %rs32;
ld.global.nc.u16 %rs33, [%rd32+1090];
cvt.u32.u16 %r145, %rs33;
shl.b32 %r146, %r145, 16;
or.b32 %r119, %r146, %r144;
ld.global.u32 %r120, [%rd38+3460];
ld.global.nc.u16 %rs34, [%rd32+1092];
cvt.u32.u16 %r147, %rs34;
ld.global.nc.u16 %rs35, [%rd32+1094];
cvt.u32.u16 %r148, %rs35;
shl.b32 %r149, %r148, 16;
or.b32 %r123, %r149, %r147;
ld.global.u32 %r124, [%rd38+3464];
ld.global.nc.u16 %rs17, [%rd33+1088];
{ cvt.f32.f16 %f23, %rs17;}
ld.global.u32 %r117, [%rd36+3456];
{.reg .f16 low,high;
mov.b32 {low,high}, %r117;
mov.b16 %rs18, low;}
{ cvt.f32.f16 %f24, %rs18;}
dp4a.s32.s32 %r118, %r119, %r120, %r121;
dp4a.s32.s32 %r122, %r123, %r124, %r118;
mul.ftz.f32 %f34, %f23, %f24;
cvt.rn.f32.s32 %f35, %r122;
fma.rn.ftz.f32 %f55, %f34, %f35, %f33;
add.s32 %r174, %r174, 128;
add.s32 %r175, %r175, 128;
setp.lt.u32 %p6, %r174, %r5;
@%p6 bra $L__BB93_9;
$L__BB93_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB93_12;
shl.b32 %r150, %r1, 7;
mov.u32 %r151, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r152, %r151, %r150;
shl.b32 %r153, %r2, 2;
add.s32 %r154, %r152, %r153;
st.shared.f32 [%r154+-128], %f55;
$L__BB93_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB93_15;
mad.lo.s32 %r155, %r43, %r6, %r4;
mad.lo.s32 %r33, %r49, %r12, %r155;
shl.b32 %r156, %r2, 2;
mov.u32 %r157, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r158, %r157, %r156;
ld.shared.f32 %f36, [%r158];
add.ftz.f32 %f37, %f55, %f36;
ld.shared.f32 %f38, [%r158+128];
add.ftz.f32 %f39, %f37, %f38;
ld.shared.f32 %f40, [%r158+256];
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r159, %f41;
shfl.sync.bfly.b32	%r160|%p9, %r159, 16, 31, -1;
mov.b32 %f42, %r160;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r161, %f43;
shfl.sync.bfly.b32	%r162|%p10, %r161, 8, 31, -1;
mov.b32 %f44, %r162;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r163, %f45;
shfl.sync.bfly.b32	%r164|%p11, %r163, 4, 31, -1;
mov.b32 %f46, %r164;
add.ftz.f32 %f47, %f45, %f46;
mov.b32 %r165, %f47;
shfl.sync.bfly.b32	%r166|%p12, %r165, 2, 31, -1;
mov.b32 %f48, %r166;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r167, %f49;
shfl.sync.bfly.b32	%r168|%p13, %r167, 1, 31, -1;
mov.b32 %f50, %r168;
add.ftz.f32 %f8, %f49, %f50;
setp.ne.s32 %p14, %r2, 0;
@%p14 bra $L__BB93_15;
cvta.to.global.u64 %rd39, %rd14;
mul.wide.u32 %rd40, %r33, 4;
add.s64 %rd41, %rd39, %rd40;
st.global.f32 [%rd41], %f8;
$L__BB93_15:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<9>;
.reg .b32 %r<250>;
.reg .b32 %f<139>;
.reg .b64 %rd<64>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r2, %tid.y;
shl.b32 %r49, %r2, 5;
mov.u32 %r3, %tid.x;
add.s32 %r4, %r49, %r3;
mov.u32 %r5, %ctaid.x;
shr.u32 %r6, %r48, 8;
setp.ne.s64 %p3, %rd21, 0;
mov.u32 %r245, %ctaid.y;
mov.u32 %r51, %nctaid.y;
add.s32 %r53, %r51, -1;
setp.eq.s32 %p4, %r245, %r53;
and.pred %p1, %p3, %p4;
selp.b32 %r8, 0, %r245, %p1;
selp.b64 %rd5, %rd21, %rd20, %p1;
selp.b64 %rd6, %rd19, %rd22, %p1;
griddepcontrol.wait;
@%p1 bra $L__BB157_4;
setp.eq.s64 %p5, %rd18, 0;
@%p5 bra $L__BB157_3;
cvta.to.global.u64 %rd23, %rd18;
mul.wide.u32 %rd24, %r245, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.u32 %r245, [%rd25];
bra.uni $L__BB157_5;
$L__BB157_3:
mul.hi.u32 %r54, %r245, %r36;
add.s32 %r55, %r54, %r245;
shr.u32 %r246, %r55, %r37;
mov.u32 %r247, %r245;
bra.uni $L__BB157_6;
$L__BB157_4:
setp.eq.s64 %p6, %rd18, 0;
mov.b32 %r245, 0;
mov.u32 %r246, %r245;
mov.u32 %r247, %r245;
@%p6 bra $L__BB157_6;
$L__BB157_5:
mul.hi.u32 %r57, %r8, %r32;
add.s32 %r58, %r57, %r8;
shr.u32 %r59, %r58, %r33;
mul.lo.s32 %r60, %r59, %r34;
sub.s32 %r247, %r8, %r60;
mov.u32 %r246, %r245;
$L__BB157_6:
mov.u32 %r16, %ctaid.z;
mul.hi.u32 %r61, %r16, %r42;
add.s32 %r62, %r61, %r16;
shr.u32 %r17, %r62, %r43;
setp.ne.s64 %p7, %rd2, 0;
setp.ne.s64 %p8, %rd3, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd7, %rd4, %rd2, %p1;
or.b32 %r63, %r3, %r2;
setp.ne.s32 %p9, %r63, 0;
mov.f32 %f128, 0f00000000;
mov.f32 %f129, %f128;
@%p9 bra $L__BB157_11;
setp.eq.s64 %p10, %rd1, 0;
mov.f32 %f129, 0f00000000;
@%p10 bra $L__BB157_9;
mul.lo.s32 %r64, %r47, %r16;
cvt.u64.u32 %rd26, %r64;
mul.lo.s32 %r65, %r245, %r41;
cvt.u64.u32 %rd27, %r65;
add.s32 %r66, %r3, %r5;
cvt.u64.u32 %rd28, %r66;
add.s64 %rd29, %rd28, %rd26;
add.s64 %rd30, %rd29, %rd27;
cvta.to.global.u64 %rd31, %rd1;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f129, [%rd33];
$L__BB157_9:
mov.f32 %f128, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB157_11;
mul.lo.s32 %r67, %r47, %r16;
cvt.u64.u32 %rd34, %r67;
mul.lo.s32 %r68, %r245, %r41;
cvt.u64.u32 %rd35, %r68;
add.s32 %r69, %r3, %r5;
cvt.u64.u32 %rd36, %r69;
add.s64 %rd37, %rd36, %rd34;
add.s64 %rd38, %rd37, %rd35;
cvta.to.global.u64 %rd39, %rd3;
shl.b64 %rd40, %rd38, 2;
add.s64 %rd41, %rd39, %rd40;
ld.global.f32 %f128, [%rd41];
$L__BB157_11:
mul.lo.s32 %r18, %r46, %r16;
mul.lo.s32 %r19, %r247, %r40;
mul.lo.s32 %r20, %r17, %r45;
mul.lo.s32 %r21, %r246, %r39;
shr.u32 %r249, %r4, 4;
setp.ge.u32 %p12, %r249, %r6;
mov.f32 %f133, 0f00000000;
mov.f32 %f132, %f133;
@%p12 bra $L__BB157_16;
shl.b32 %r70, %r3, 1;
and.b32 %r23, %r70, 30;
shr.u32 %r71, %r23, 3;
shl.b32 %r72, %r71, 1;
shl.b32 %r73, %r71, 5;
shl.b32 %r74, %r3, 2;
and.b32 %r75, %r74, 12;
or.b32 %r24, %r75, %r73;
cvt.u64.u32 %rd42, %r74;
and.b64 %rd43, %rd42, 12;
add.s64 %rd8, %rd43, 40;
cvt.u64.u32 %rd44, %r19;
cvt.u64.u32 %rd45, %r18;
add.s64 %rd46, %rd44, %rd45;
shl.b32 %r76, %r249, 3;
or.b32 %r77, %r76, %r72;
cvt.u64.u32 %rd47, %r77;
add.s64 %rd48, %rd46, %rd47;
cvta.to.global.u64 %rd49, %rd17;
mad.lo.s64 %rd63, %rd48, 36, %rd49;
cvt.u64.u32 %rd50, %r72;
and.b64 %rd51, %rd50, 2;
or.b64 %rd10, %rd51, 8;
add.s32 %r78, %r249, %r20;
add.s32 %r79, %r78, %r21;
mad.lo.s32 %r248, %r35, %r5, %r79;
cvta.to.global.u64 %rd11, %rd5;
cvta.to.global.u64 %rd12, %rd7;
mov.f32 %f132, 0f00000000;
cvt.u64.u32 %rd52, %r24;
mov.f32 %f133, %f132;
$L__BB157_13:
setp.gt.u32 %p13, %r23, 15;
setp.eq.s64 %p14, %rd2, 0;
mul.wide.s32 %rd14, %r248, 144;
add.s64 %rd53, %rd11, %rd14;
add.s64 %rd54, %rd53, %rd52;
ld.global.u32 %r116, [%rd54+16];
ld.global.u32 %r117, [%rd54+32];
add.s64 %rd55, %rd53, %rd10;
ld.global.u16 %r118, [%rd55+-4];
ld.global.u16 %r119, [%rd55];
ld.global.u16 %r120, [%rd55+4];
and.b32 %r121, %r118, 16191;
and.b32 %r122, %r120, 3855;
shr.u32 %r123, %r118, 2;
and.b32 %r124, %r123, 12336;
or.b32 %r125, %r122, %r124;
selp.b32 %r126, %r125, %r121, %p13;
cvt.u16.u32 %rs1, %r126;
and.b32 %r127, %r119, 16191;
shr.u32 %r128, %r120, 4;
and.b32 %r129, %r128, 3855;
shr.u32 %r130, %r119, 2;
and.b32 %r131, %r130, 12336;
or.b32 %r132, %r129, %r131;
selp.b32 %r133, %r132, %r127, %p13;
cvt.u16.u32 %rs2, %r133;
ld.global.u32 %r80, [%rd63];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f35, low;}
add.s64 %rd15, %rd63, %rd8;
ld.global.u32 %r84, [%rd15+-36];
ld.global.u32 %r88, [%rd15+-20];
ld.global.u32 %r81, [%rd63+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f36, low;}
ld.global.u32 %r100, [%rd15];
ld.global.u32 %r104, [%rd15+16];
and.b32 %r83, %r116, 252645135;
and.b32 %r87, %r117, 252645135;
mov.b32 %r109, 0;
dp4a.s32.s32 %r82, %r83, %r84, %r109;
dp4a.s32.s32 %r86, %r87, %r88, %r82;
mov.b32 %r111, 16843009;
dp4a.s32.s32 %r90, %r111, %r84, %r109;
dp4a.s32.s32 %r94, %r111, %r88, %r90;
shr.u16 %rs3, %rs1, 8;
and.b32 %r134, %r126, 63;
mul.lo.s32 %r135, %r86, %r134;
cvt.rn.f32.s32 %f39, %r135;
fma.rn.ftz.f32 %f40, %f35, %f39, 0f00000000;
shr.u16 %rs4, %rs2, 8;
and.b32 %r136, %r133, 63;
mul.lo.s32 %r137, %r94, %r136;
cvt.rn.f32.s32 %f41, %r137;
fma.rn.ftz.f32 %f42, %f35, %f41, 0f00000000;
shr.u32 %r138, %r116, 4;
and.b32 %r99, %r138, 252645135;
shr.u32 %r139, %r117, 4;
and.b32 %r103, %r139, 252645135;
dp4a.s32.s32 %r98, %r99, %r100, %r109;
dp4a.s32.s32 %r102, %r103, %r104, %r98;
dp4a.s32.s32 %r106, %r111, %r100, %r109;
dp4a.s32.s32 %r110, %r111, %r104, %r106;
cvt.u32.u16 %r140, %rs3;
mul.lo.s32 %r141, %r102, %r140;
cvt.rn.f32.s32 %f43, %r141;
fma.rn.ftz.f32 %f44, %f36, %f43, %f40;
cvt.u32.u16 %r142, %rs4;
mul.lo.s32 %r143, %r110, %r142;
cvt.rn.f32.s32 %f45, %r143;
fma.rn.ftz.f32 %f46, %f36, %f45, %f42;
ld.global.u32 %r115, [%rd53];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f38, high;}
mul.ftz.f32 %f47, %f44, %f37;
mul.ftz.f32 %f48, %f46, %f38;
sub.ftz.f32 %f49, %f47, %f48;
add.ftz.f32 %f133, %f133, %f49;
@%p14 bra $L__BB157_15;
add.s64 %rd56, %rd12, %rd14;
setp.gt.u32 %p15, %r23, 15;
add.s64 %rd58, %rd56, %rd52;
ld.global.u32 %r180, [%rd58+16];
ld.global.u32 %r181, [%rd58+32];
add.s64 %rd59, %rd56, %rd10;
ld.global.u16 %r182, [%rd59+-4];
ld.global.u16 %r183, [%rd59];
ld.global.u16 %r184, [%rd59+4];
and.b32 %r185, %r182, 16191;
and.b32 %r186, %r184, 3855;
shr.u32 %r187, %r182, 2;
and.b32 %r188, %r187, 12336;
or.b32 %r189, %r186, %r188;
selp.b32 %r190, %r189, %r185, %p15;
cvt.u16.u32 %rs5, %r190;
and.b32 %r191, %r183, 16191;
shr.u32 %r192, %r184, 4;
and.b32 %r193, %r192, 3855;
shr.u32 %r194, %r183, 2;
and.b32 %r195, %r194, 12336;
or.b32 %r196, %r193, %r195;
selp.b32 %r197, %r196, %r191, %p15;
cvt.u16.u32 %rs6, %r197;
ld.global.u32 %r144, [%rd63];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f50, low;}
ld.global.u32 %r148, [%rd15+-36];
ld.global.u32 %r152, [%rd15+-20];
ld.global.u32 %r145, [%rd63+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f51, low;}
ld.global.u32 %r164, [%rd15];
ld.global.u32 %r168, [%rd15+16];
and.b32 %r147, %r180, 252645135;
and.b32 %r151, %r181, 252645135;
mov.b32 %r173, 0;
dp4a.s32.s32 %r146, %r147, %r148, %r173;
dp4a.s32.s32 %r150, %r151, %r152, %r146;
mov.b32 %r175, 16843009;
dp4a.s32.s32 %r154, %r175, %r148, %r173;
dp4a.s32.s32 %r158, %r175, %r152, %r154;
shr.u16 %rs7, %rs5, 8;
and.b32 %r198, %r190, 63;
mul.lo.s32 %r199, %r150, %r198;
cvt.rn.f32.s32 %f54, %r199;
fma.rn.ftz.f32 %f55, %f50, %f54, 0f00000000;
shr.u16 %rs8, %rs6, 8;
and.b32 %r200, %r197, 63;
mul.lo.s32 %r201, %r158, %r200;
cvt.rn.f32.s32 %f56, %r201;
fma.rn.ftz.f32 %f57, %f50, %f56, 0f00000000;
shr.u32 %r202, %r180, 4;
and.b32 %r163, %r202, 252645135;
shr.u32 %r203, %r181, 4;
and.b32 %r167, %r203, 252645135;
dp4a.s32.s32 %r162, %r163, %r164, %r173;
dp4a.s32.s32 %r166, %r167, %r168, %r162;
dp4a.s32.s32 %r170, %r175, %r164, %r173;
dp4a.s32.s32 %r174, %r175, %r168, %r170;
cvt.u32.u16 %r204, %rs7;
mul.lo.s32 %r205, %r166, %r204;
cvt.rn.f32.s32 %f58, %r205;
fma.rn.ftz.f32 %f59, %f51, %f58, %f55;
cvt.u32.u16 %r206, %rs8;
mul.lo.s32 %r207, %r174, %r206;
cvt.rn.f32.s32 %f60, %r207;
fma.rn.ftz.f32 %f61, %f51, %f60, %f57;
ld.global.u32 %r179, [%rd56];
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f52, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f53, high;}
mul.ftz.f32 %f62, %f59, %f52;
mul.ftz.f32 %f63, %f61, %f53;
sub.ftz.f32 %f64, %f62, %f63;
add.ftz.f32 %f132, %f132, %f64;
$L__BB157_15:
add.s32 %r249, %r249, 8;
add.s64 %rd63, %rd63, 2304;
add.s32 %r248, %r248, 8;
setp.lt.u32 %p16, %r249, %r6;
@%p16 bra $L__BB157_13;
$L__BB157_16:
setp.eq.s32 %p17, %r2, 0;
@%p17 bra $L__BB157_19;
setp.eq.s64 %p18, %rd2, 0;
shl.b32 %r208, %r2, 7;
mov.u32 %r209, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r210, %r209, %r208;
shl.b32 %r211, %r3, 2;
add.s32 %r212, %r210, %r211;
st.shared.f32 [%r212+-128], %f133;
@%p18 bra $L__BB157_19;
mov.u32 %r214, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r215, %r214, %r208;
add.s32 %r217, %r215, %r211;
st.shared.f32 [%r217+-128], %f132;
$L__BB157_19:
setp.ne.s32 %p19, %r2, 0;
bar.sync 0;
@%p19 bra $L__BB157_38;
setp.eq.s64 %p20, %rd2, 0;
mad.lo.s32 %r218, %r41, %r8, %r5;
mad.lo.s32 %r30, %r47, %r16, %r218;
shl.b32 %r219, %r3, 2;
mov.u32 %r220, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r31, %r220, %r219;
@%p20 bra $L__BB157_22;
mov.u32 %r222, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r223, %r222, %r219;
ld.shared.f32 %f70, [%r31];
add.ftz.f32 %f71, %f133, %f70;
ld.shared.f32 %f72, [%r223];
add.ftz.f32 %f73, %f132, %f72;
ld.shared.f32 %f74, [%r31+128];
add.ftz.f32 %f75, %f71, %f74;
ld.shared.f32 %f76, [%r223+128];
add.ftz.f32 %f77, %f73, %f76;
ld.shared.f32 %f78, [%r31+256];
add.ftz.f32 %f136, %f75, %f78;
ld.shared.f32 %f79, [%r223+256];
add.ftz.f32 %f132, %f77, %f79;
bra.uni $L__BB157_23;
$L__BB157_22:
ld.shared.f32 %f65, [%r31];
add.ftz.f32 %f66, %f133, %f65;
ld.shared.f32 %f67, [%r31+128];
add.ftz.f32 %f68, %f66, %f67;
ld.shared.f32 %f69, [%r31+256];
add.ftz.f32 %f136, %f68, %f69;
$L__BB157_23:
setp.eq.s64 %p21, %rd2, 0;
mov.b32 %r224, %f136;
shfl.sync.bfly.b32	%r225|%p22, %r224, 16, 31, -1;
mov.b32 %f80, %r225;
add.ftz.f32 %f81, %f136, %f80;
mov.b32 %r226, %f81;
shfl.sync.bfly.b32	%r227|%p23, %r226, 8, 31, -1;
mov.b32 %f82, %r227;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r228, %f83;
shfl.sync.bfly.b32	%r229|%p24, %r228, 4, 31, -1;
mov.b32 %f84, %r229;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r230, %f85;
shfl.sync.bfly.b32	%r231|%p25, %r230, 2, 31, -1;
mov.b32 %f86, %r231;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r232, %f87;
shfl.sync.bfly.b32	%r233|%p26, %r232, 1, 31, -1;
mov.b32 %f88, %r233;
add.ftz.f32 %f19, %f87, %f88;
@%p21 bra $L__BB157_25;
mov.b32 %r234, %f132;
shfl.sync.bfly.b32	%r235|%p27, %r234, 16, 31, -1;
mov.b32 %f89, %r235;
add.ftz.f32 %f90, %f132, %f89;
mov.b32 %r236, %f90;
shfl.sync.bfly.b32	%r237|%p28, %r236, 8, 31, -1;
mov.b32 %f91, %r237;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r238, %f92;
shfl.sync.bfly.b32	%r239|%p29, %r238, 4, 31, -1;
mov.b32 %f93, %r239;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r240, %f94;
shfl.sync.bfly.b32	%r241|%p30, %r240, 2, 31, -1;
mov.b32 %f95, %r241;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r242, %f96;
shfl.sync.bfly.b32	%r243|%p31, %r242, 1, 31, -1;
mov.b32 %f97, %r243;
add.ftz.f32 %f132, %f96, %f97;
$L__BB157_25:
setp.ne.s32 %p32, %r3, 0;
@%p32 bra $L__BB157_38;
setp.eq.s64 %p33, %rd2, 0;
add.ftz.f32 %f138, %f129, %f19;
@%p33 bra $L__BB157_37;
add.ftz.f32 %f23, %f128, %f132;
setp.gt.s32 %p34, %r1, 2;
@%p34 bra $L__BB157_31;
setp.eq.s32 %p37, %r1, 1;
@%p37 bra $L__BB157_34;
setp.eq.s32 %p38, %r1, 2;
@%p38 bra $L__BB157_30;
bra.uni $L__BB157_36;
$L__BB157_30:
mul.ftz.f32 %f115, %f23, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
div.approx.ftz.f32 %f118, %f23, %f117;
mul.ftz.f32 %f138, %f138, %f118;
bra.uni $L__BB157_37;
$L__BB157_31:
setp.eq.s32 %p35, %r1, 3;
@%p35 bra $L__BB157_35;
setp.eq.s32 %p36, %r1, 6;
@%p36 bra $L__BB157_33;
bra.uni $L__BB157_36;
$L__BB157_33:
min.ftz.f32 %f98, %f23, %f1;
min.ftz.f32 %f99, %f138, %f1;
neg.ftz.f32 %f100, %f1;
max.ftz.f32 %f101, %f99, %f100;
mul.ftz.f32 %f102, %f98, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f98, %f104;
mul.ftz.f32 %f138, %f101, %f105;
bra.uni $L__BB157_37;
$L__BB157_34:
mul.ftz.f32 %f119, %f23, 0f3F000000;
mul.ftz.f32 %f120, %f23, 0f3F4C422A;
mul.ftz.f32 %f121, %f23, 0f3D372713;
fma.rn.ftz.f32 %f122, %f23, %f121, 0f3F800000;
mul.ftz.f32 %f123, %f120, %f122;
tanh.approx.f32 %f124, %f123;
add.ftz.f32 %f125, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f119, %f125;
mul.ftz.f32 %f138, %f138, %f126;
bra.uni $L__BB157_37;
$L__BB157_35:
min.ftz.f32 %f106, %f23, 0f40E00000;
min.ftz.f32 %f107, %f138, 0f40E00000;
max.ftz.f32 %f108, %f107, 0fC0E00000;
mul.ftz.f32 %f109, %f106, 0fBFD9DB23;
mul.ftz.f32 %f110, %f109, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
div.approx.ftz.f32 %f113, %f106, %f112;
add.ftz.f32 %f114, %f108, 0f3F800000;
mul.ftz.f32 %f138, %f114, %f113;
bra.uni $L__BB157_37;
$L__BB157_36:
mul.ftz.f32 %f138, %f138, %f23;
$L__BB157_37:
cvta.to.global.u64 %rd60, %rd6;
mul.wide.u32 %rd61, %r30, 4;
add.s64 %rd62, %rd60, %rd61;
st.global.f32 [%rd62], %f138;
$L__BB157_38:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .b32 %r<289>;
.reg .b32 %f<76>;
.reg .b64 %rd<50>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd11, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd14;
cvta.to.global.u64 %rd2, %rd13;
mov.u32 %r1, %tid.y;
mov.u32 %r2, %tid.x;
mov.u32 %r3, %ctaid.x;
shr.u32 %r4, %r46, 8;
mov.u32 %r5, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd11, 0;
@%p1 bra $L__BB158_2;
mul.hi.u32 %r51, %r5, %r34;
add.s32 %r52, %r51, %r5;
shr.u32 %r284, %r52, %r35;
mov.u32 %r285, %r5;
bra.uni $L__BB158_3;
$L__BB158_2:
cvta.to.global.u64 %rd15, %rd11;
mul.wide.u32 %rd16, %r5, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.u32 %r284, [%rd17];
mul.hi.u32 %r47, %r5, %r30;
add.s32 %r48, %r47, %r5;
shr.u32 %r49, %r48, %r31;
mul.lo.s32 %r50, %r49, %r32;
sub.s32 %r285, %r5, %r50;
$L__BB158_3:
mov.u32 %r11, %ctaid.z;
mul.hi.u32 %r53, %r11, %r40;
add.s32 %r54, %r53, %r11;
shr.u32 %r55, %r54, %r41;
mul.lo.s32 %r56, %r44, %r11;
cvt.u64.u32 %rd3, %r56;
mul.lo.s32 %r57, %r285, %r38;
cvt.u64.u32 %rd4, %r57;
mul.lo.s32 %r12, %r55, %r43;
mul.lo.s32 %r13, %r284, %r37;
mul.lo.s32 %r14, %r33, %r3;
shl.b32 %r58, %r1, 5;
add.s32 %r59, %r58, %r2;
shr.u32 %r288, %r59, 4;
setp.ge.u32 %p2, %r288, %r4;
mov.f32 %f75, 0f00000000;
@%p2 bra $L__BB158_9;
shl.b32 %r60, %r2, 1;
and.b32 %r16, %r60, 30;
shr.u32 %r61, %r16, 3;
shl.b32 %r17, %r61, 1;
shl.b32 %r62, %r61, 5;
shl.b32 %r63, %r2, 2;
and.b32 %r64, %r63, 12;
or.b32 %r18, %r64, %r62;
and.b32 %r19, %r61, 1;
and.b32 %r20, %r2, 3;
not.b32 %r65, %r288;
add.s32 %r21, %r4, %r65;
and.b32 %r66, %r21, 8;
setp.ne.s32 %p3, %r66, 0;
mov.f32 %f75, 0f00000000;
@%p3 bra $L__BB158_6;
setp.gt.u32 %p4, %r16, 15;
cvt.u64.u32 %rd18, %r18;
shl.b32 %r103, %r288, 3;
cvt.u64.u32 %rd19, %r103;
add.s64 %rd20, %rd4, %rd3;
add.s64 %rd21, %rd20, %rd19;
add.s32 %r104, %r12, %r14;
add.s32 %r105, %r104, %r13;
add.s32 %r106, %r105, %r288;
mul.wide.s32 %rd22, %r106, 144;
add.s64 %rd23, %rd2, %rd22;
add.s64 %rd24, %rd23, %rd18;
ld.global.nc.u32 %r107, [%rd24+16];
ld.global.nc.u32 %r108, [%rd24+32];
mul.wide.u32 %rd25, %r19, 2;
add.s64 %rd26, %rd23, %rd25;
ld.global.nc.u16 %rs1, [%rd26+4];
cvt.u32.u16 %r109, %rs1;
ld.global.nc.u16 %rs2, [%rd26+8];
cvt.u32.u16 %r110, %rs2;
ld.global.nc.u16 %rs3, [%rd26+12];
cvt.u32.u16 %r111, %rs3;
and.b32 %r112, %r109, 16191;
and.b32 %r113, %r111, 3855;
shr.u32 %r114, %r109, 2;
and.b32 %r115, %r114, 12336;
or.b32 %r116, %r113, %r115;
selp.b32 %r117, %r116, %r112, %p4;
cvt.u16.u32 %rs4, %r117;
and.b32 %r118, %r110, 16191;
shr.u32 %r119, %r111, 4;
and.b32 %r120, %r119, 3855;
shr.u32 %r121, %r110, 2;
and.b32 %r122, %r121, 12336;
or.b32 %r123, %r120, %r122;
selp.b32 %r124, %r123, %r118, %p4;
cvt.u16.u32 %rs5, %r124;
cvt.u64.u32 %rd27, %r17;
add.s64 %rd28, %rd21, %rd27;
mad.lo.s64 %rd29, %rd28, 36, %rd1;
ld.global.u32 %r67, [%rd29];
{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f11, low;}
mul.wide.u32 %rd30, %r20, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.u32 %r71, [%rd31+4];
ld.global.u32 %r75, [%rd31+20];
ld.global.u32 %r68, [%rd29+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f12, low;}
ld.global.u32 %r87, [%rd31+40];
ld.global.u32 %r91, [%rd31+56];
and.b32 %r70, %r107, 252645135;
and.b32 %r74, %r108, 252645135;
mov.b32 %r96, 0;
dp4a.s32.s32 %r69, %r70, %r71, %r96;
dp4a.s32.s32 %r73, %r74, %r75, %r69;
mov.b32 %r98, 16843009;
dp4a.s32.s32 %r77, %r98, %r71, %r96;
dp4a.s32.s32 %r81, %r98, %r75, %r77;
shr.u16 %rs6, %rs4, 8;
and.b32 %r125, %r117, 63;
mul.lo.s32 %r126, %r73, %r125;
cvt.rn.f32.s32 %f15, %r126;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
shr.u16 %rs7, %rs5, 8;
and.b32 %r127, %r124, 63;
mul.lo.s32 %r128, %r81, %r127;
cvt.rn.f32.s32 %f17, %r128;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r129, %r107, 4;
and.b32 %r86, %r129, 252645135;
shr.u32 %r130, %r108, 4;
and.b32 %r90, %r130, 252645135;
dp4a.s32.s32 %r85, %r86, %r87, %r96;
dp4a.s32.s32 %r89, %r90, %r91, %r85;
dp4a.s32.s32 %r93, %r98, %r87, %r96;
dp4a.s32.s32 %r97, %r98, %r91, %r93;
cvt.u32.u16 %r131, %rs6;
mul.lo.s32 %r132, %r89, %r131;
cvt.rn.f32.s32 %f19, %r132;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
cvt.u32.u16 %r133, %rs7;
mul.lo.s32 %r134, %r97, %r133;
cvt.rn.f32.s32 %f21, %r134;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r102, [%rd23];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f75, %f25, 0f00000000;
add.s32 %r288, %r288, 8;
$L__BB158_6:
setp.lt.u32 %p5, %r21, 8;
@%p5 bra $L__BB158_9;
cvt.u64.u32 %rd32, %r18;
cvt.u64.u32 %rd33, %r17;
mul.wide.u32 %rd34, %r20, 4;
add.s64 %rd5, %rd34, 2308;
mul.wide.u32 %rd35, %r288, 8;
or.b64 %rd36, %rd35, %rd33;
add.s64 %rd37, %rd36, %rd4;
add.s64 %rd38, %rd37, %rd3;
mad.lo.s64 %rd39, %rd38, 36, %rd1;
add.s64 %rd49, %rd39, 2304;
add.s64 %rd7, %rd2, %rd32;
add.s32 %r135, %r288, %r12;
add.s32 %r136, %r135, %r13;
add.s32 %r287, %r136, %r14;
mul.wide.u32 %rd40, %r19, 2;
or.b64 %rd8, %rd40, 1156;
$L__BB158_8:
setp.gt.u32 %p6, %r16, 15;
mul.wide.s32 %rd41, %r287, 144;
add.s64 %rd42, %rd7, %rd41;
add.s64 %rd43, %rd2, %rd41;
ld.global.nc.u32 %r209, [%rd42+16];
ld.global.nc.u32 %r210, [%rd42+32];
add.s64 %rd44, %rd43, %rd8;
ld.global.nc.u16 %rs8, [%rd44+-1152];
cvt.u32.u16 %r211, %rs8;
ld.global.nc.u16 %rs9, [%rd44+-1148];
cvt.u32.u16 %r212, %rs9;
ld.global.nc.u16 %rs10, [%rd44+-1144];
cvt.u32.u16 %r213, %rs10;
and.b32 %r214, %r211, 16191;
and.b32 %r215, %r213, 3855;
shr.u32 %r216, %r211, 2;
and.b32 %r217, %r216, 12336;
or.b32 %r218, %r215, %r217;
selp.b32 %r219, %r218, %r214, %p6;
cvt.u16.u32 %rs11, %r219;
and.b32 %r220, %r212, 16191;
shr.u32 %r221, %r213, 4;
and.b32 %r222, %r221, 3855;
shr.u32 %r223, %r212, 2;
and.b32 %r224, %r223, 12336;
or.b32 %r225, %r222, %r224;
selp.b32 %r226, %r225, %r220, %p6;
cvt.u16.u32 %rs12, %r226;
ld.global.u32 %r137, [%rd49+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f26, low;}
add.s64 %rd45, %rd49, %rd5;
ld.global.u32 %r141, [%rd45+-4608];
ld.global.u32 %r145, [%rd45+-4592];
ld.global.u32 %r138, [%rd49+-2268];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f27, low;}
ld.global.u32 %r157, [%rd45+-4572];
ld.global.u32 %r161, [%rd45+-4556];
and.b32 %r140, %r209, 252645135;
and.b32 %r144, %r210, 252645135;
mov.b32 %r202, 0;
dp4a.s32.s32 %r139, %r140, %r141, %r202;
dp4a.s32.s32 %r143, %r144, %r145, %r139;
mov.b32 %r204, 16843009;
dp4a.s32.s32 %r147, %r204, %r141, %r202;
dp4a.s32.s32 %r151, %r204, %r145, %r147;
shr.u16 %rs13, %rs11, 8;
and.b32 %r227, %r219, 63;
mul.lo.s32 %r228, %r143, %r227;
cvt.rn.f32.s32 %f34, %r228;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
shr.u16 %rs14, %rs12, 8;
and.b32 %r229, %r226, 63;
mul.lo.s32 %r230, %r151, %r229;
cvt.rn.f32.s32 %f36, %r230;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r231, %r209, 4;
and.b32 %r156, %r231, 252645135;
shr.u32 %r232, %r210, 4;
and.b32 %r160, %r232, 252645135;
dp4a.s32.s32 %r155, %r156, %r157, %r202;
dp4a.s32.s32 %r159, %r160, %r161, %r155;
dp4a.s32.s32 %r163, %r204, %r157, %r202;
dp4a.s32.s32 %r167, %r204, %r161, %r163;
cvt.u32.u16 %r233, %rs13;
mul.lo.s32 %r234, %r159, %r233;
cvt.rn.f32.s32 %f38, %r234;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
cvt.u32.u16 %r235, %rs14;
mul.lo.s32 %r236, %r167, %r235;
cvt.rn.f32.s32 %f40, %r236;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r172, [%rd43];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f75, %f44;
ld.global.nc.u32 %r237, [%rd42+1168];
ld.global.nc.u32 %r238, [%rd42+1184];
ld.global.nc.u16 %rs15, [%rd44];
cvt.u32.u16 %r239, %rs15;
ld.global.nc.u16 %rs16, [%rd44+4];
cvt.u32.u16 %r240, %rs16;
ld.global.nc.u16 %rs17, [%rd44+8];
cvt.u32.u16 %r241, %rs17;
and.b32 %r242, %r239, 16191;
and.b32 %r243, %r241, 3855;
shr.u32 %r244, %r239, 2;
and.b32 %r245, %r244, 12336;
or.b32 %r246, %r243, %r245;
selp.b32 %r247, %r246, %r242, %p6;
cvt.u16.u32 %rs18, %r247;
and.b32 %r248, %r240, 16191;
shr.u32 %r249, %r241, 4;
and.b32 %r250, %r249, 3855;
shr.u32 %r251, %r240, 2;
and.b32 %r252, %r251, 12336;
or.b32 %r253, %r250, %r252;
selp.b32 %r254, %r253, %r248, %p6;
cvt.u16.u32 %rs19, %r254;
ld.global.u32 %r173, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f30, low;}
ld.global.u32 %r185, [%rd45+-2304];
ld.global.u32 %r189, [%rd45+-2288];
ld.global.u32 %r174, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f31, low;}
ld.global.u32 %r201, [%rd45+-2268];
ld.global.u32 %r205, [%rd45+-2252];
and.b32 %r176, %r237, 252645135;
and.b32 %r180, %r238, 252645135;
dp4a.s32.s32 %r175, %r176, %r185, %r202;
dp4a.s32.s32 %r179, %r180, %r189, %r175;
dp4a.s32.s32 %r183, %r204, %r185, %r202;
dp4a.s32.s32 %r187, %r204, %r189, %r183;
shr.u16 %rs20, %rs18, 8;
and.b32 %r255, %r247, 63;
mul.lo.s32 %r256, %r179, %r255;
cvt.rn.f32.s32 %f46, %r256;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
shr.u16 %rs21, %rs19, 8;
and.b32 %r257, %r254, 63;
mul.lo.s32 %r258, %r187, %r257;
cvt.rn.f32.s32 %f48, %r258;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r259, %r237, 4;
and.b32 %r192, %r259, 252645135;
shr.u32 %r260, %r238, 4;
and.b32 %r196, %r260, 252645135;
dp4a.s32.s32 %r191, %r192, %r201, %r202;
dp4a.s32.s32 %r195, %r196, %r205, %r191;
dp4a.s32.s32 %r199, %r204, %r201, %r202;
dp4a.s32.s32 %r203, %r204, %r205, %r199;
cvt.u32.u16 %r261, %rs20;
mul.lo.s32 %r262, %r195, %r261;
cvt.rn.f32.s32 %f50, %r262;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
cvt.u32.u16 %r263, %rs21;
mul.lo.s32 %r264, %r203, %r263;
cvt.rn.f32.s32 %f52, %r264;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r208, [%rd43+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f75, %f45, %f56;
add.s32 %r288, %r288, 16;
add.s64 %rd49, %rd49, 4608;
add.s32 %r287, %r287, 16;
setp.lt.u32 %p7, %r288, %r4;
@%p7 bra $L__BB158_8;
$L__BB158_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB158_11;
shl.b32 %r265, %r1, 7;
mov.u32 %r266, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r267, %r266, %r265;
shl.b32 %r268, %r2, 2;
add.s32 %r269, %r267, %r268;
st.shared.f32 [%r269+-128], %f75;
$L__BB158_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB158_14;
mad.lo.s32 %r270, %r39, %r5, %r3;
mad.lo.s32 %r29, %r45, %r11, %r270;
shl.b32 %r271, %r2, 2;
mov.u32 %r272, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r273, %r272, %r271;
ld.shared.f32 %f57, [%r273];
add.ftz.f32 %f58, %f75, %f57;
ld.shared.f32 %f59, [%r273+128];
add.ftz.f32 %f60, %f58, %f59;
ld.shared.f32 %f61, [%r273+256];
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r274, %f62;
shfl.sync.bfly.b32	%r275|%p10, %r274, 16, 31, -1;
mov.b32 %f63, %r275;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r276, %f64;
shfl.sync.bfly.b32	%r277|%p11, %r276, 8, 31, -1;
mov.b32 %f65, %r277;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r278, %f66;
shfl.sync.bfly.b32	%r279|%p12, %r278, 4, 31, -1;
mov.b32 %f67, %r279;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r280, %f68;
shfl.sync.bfly.b32	%r281|%p13, %r280, 2, 31, -1;
mov.b32 %f69, %r281;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r282, %f70;
shfl.sync.bfly.b32	%r283|%p14, %r282, 1, 31, -1;
mov.b32 %f71, %r283;
add.ftz.f32 %f7, %f70, %f71;
setp.ne.s32 %p15, %r2, 0;
@%p15 bra $L__BB158_14;
cvta.to.global.u64 %rd46, %rd12;
mul.wide.u32 %rd47, %r29, 4;
add.s64 %rd48, %rd46, %rd47;
st.global.f32 [%rd48], %f7;
$L__BB158_14:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<9>;
.reg .b32 %r<250>;
.reg .b32 %f<139>;
.reg .b64 %rd<64>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r2, %tid.y;
shl.b32 %r49, %r2, 5;
mov.u32 %r3, %tid.x;
add.s32 %r4, %r49, %r3;
mov.u32 %r5, %ctaid.x;
shr.u32 %r6, %r48, 8;
setp.ne.s64 %p3, %rd21, 0;
mov.u32 %r245, %ctaid.y;
mov.u32 %r51, %nctaid.y;
add.s32 %r53, %r51, -1;
setp.eq.s32 %p4, %r245, %r53;
and.pred %p1, %p3, %p4;
selp.b32 %r8, 0, %r245, %p1;
selp.b64 %rd5, %rd21, %rd20, %p1;
selp.b64 %rd6, %rd19, %rd22, %p1;
griddepcontrol.wait;
@%p1 bra $L__BB159_4;
setp.eq.s64 %p5, %rd18, 0;
@%p5 bra $L__BB159_3;
cvta.to.global.u64 %rd23, %rd18;
mul.wide.u32 %rd24, %r245, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.u32 %r245, [%rd25];
bra.uni $L__BB159_5;
$L__BB159_3:
mul.hi.u32 %r54, %r245, %r36;
add.s32 %r55, %r54, %r245;
shr.u32 %r246, %r55, %r37;
mov.u32 %r247, %r245;
bra.uni $L__BB159_6;
$L__BB159_4:
setp.eq.s64 %p6, %rd18, 0;
mov.b32 %r245, 0;
mov.u32 %r246, %r245;
mov.u32 %r247, %r245;
@%p6 bra $L__BB159_6;
$L__BB159_5:
mul.hi.u32 %r57, %r8, %r32;
add.s32 %r58, %r57, %r8;
shr.u32 %r59, %r58, %r33;
mul.lo.s32 %r60, %r59, %r34;
sub.s32 %r247, %r8, %r60;
mov.u32 %r246, %r245;
$L__BB159_6:
mov.u32 %r16, %ctaid.z;
mul.hi.u32 %r61, %r16, %r42;
add.s32 %r62, %r61, %r16;
shr.u32 %r17, %r62, %r43;
setp.ne.s64 %p7, %rd2, 0;
setp.ne.s64 %p8, %rd3, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd7, %rd4, %rd2, %p1;
or.b32 %r63, %r3, %r2;
setp.ne.s32 %p9, %r63, 0;
mov.f32 %f128, 0f00000000;
mov.f32 %f129, %f128;
@%p9 bra $L__BB159_11;
setp.eq.s64 %p10, %rd1, 0;
mov.f32 %f129, 0f00000000;
@%p10 bra $L__BB159_9;
mul.lo.s32 %r64, %r47, %r16;
cvt.u64.u32 %rd26, %r64;
mul.lo.s32 %r65, %r245, %r41;
cvt.u64.u32 %rd27, %r65;
add.s32 %r66, %r3, %r5;
cvt.u64.u32 %rd28, %r66;
add.s64 %rd29, %rd28, %rd26;
add.s64 %rd30, %rd29, %rd27;
cvta.to.global.u64 %rd31, %rd1;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f129, [%rd33];
$L__BB159_9:
mov.f32 %f128, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB159_11;
mul.lo.s32 %r67, %r47, %r16;
cvt.u64.u32 %rd34, %r67;
mul.lo.s32 %r68, %r245, %r41;
cvt.u64.u32 %rd35, %r68;
add.s32 %r69, %r3, %r5;
cvt.u64.u32 %rd36, %r69;
add.s64 %rd37, %rd36, %rd34;
add.s64 %rd38, %rd37, %rd35;
cvta.to.global.u64 %rd39, %rd3;
shl.b64 %rd40, %rd38, 2;
add.s64 %rd41, %rd39, %rd40;
ld.global.f32 %f128, [%rd41];
$L__BB159_11:
mul.lo.s32 %r18, %r46, %r16;
mul.lo.s32 %r19, %r247, %r40;
mul.lo.s32 %r20, %r17, %r45;
mul.lo.s32 %r21, %r246, %r39;
shr.u32 %r249, %r4, 4;
setp.ge.u32 %p12, %r249, %r6;
mov.f32 %f133, 0f00000000;
mov.f32 %f132, %f133;
@%p12 bra $L__BB159_16;
shl.b32 %r70, %r3, 1;
and.b32 %r23, %r70, 30;
shr.u32 %r71, %r23, 3;
shl.b32 %r72, %r71, 1;
shl.b32 %r73, %r71, 5;
shl.b32 %r74, %r3, 2;
and.b32 %r75, %r74, 12;
or.b32 %r24, %r75, %r73;
cvt.u64.u32 %rd42, %r74;
and.b64 %rd43, %rd42, 12;
add.s64 %rd8, %rd43, 40;
cvt.u64.u32 %rd44, %r19;
cvt.u64.u32 %rd45, %r18;
add.s64 %rd46, %rd44, %rd45;
shl.b32 %r76, %r249, 3;
or.b32 %r77, %r76, %r72;
cvt.u64.u32 %rd47, %r77;
add.s64 %rd48, %rd46, %rd47;
cvta.to.global.u64 %rd49, %rd17;
mad.lo.s64 %rd63, %rd48, 36, %rd49;
cvt.u64.u32 %rd50, %r72;
and.b64 %rd51, %rd50, 2;
or.b64 %rd10, %rd51, 8;
add.s32 %r78, %r249, %r20;
add.s32 %r79, %r78, %r21;
mad.lo.s32 %r248, %r35, %r5, %r79;
cvta.to.global.u64 %rd11, %rd5;
cvta.to.global.u64 %rd12, %rd7;
mov.f32 %f132, 0f00000000;
cvt.u64.u32 %rd52, %r24;
mov.f32 %f133, %f132;
$L__BB159_13:
setp.gt.u32 %p13, %r23, 15;
setp.eq.s64 %p14, %rd2, 0;
mul.wide.s32 %rd14, %r248, 144;
add.s64 %rd53, %rd11, %rd14;
add.s64 %rd54, %rd53, %rd52;
ld.global.u32 %r116, [%rd54+16];
ld.global.u32 %r117, [%rd54+32];
add.s64 %rd55, %rd53, %rd10;
ld.global.u16 %r118, [%rd55+-4];
ld.global.u16 %r119, [%rd55];
ld.global.u16 %r120, [%rd55+4];
and.b32 %r121, %r118, 16191;
and.b32 %r122, %r120, 3855;
shr.u32 %r123, %r118, 2;
)PTX"
R"PTX(and.b32 %r124, %r123, 12336;
or.b32 %r125, %r122, %r124;
selp.b32 %r126, %r125, %r121, %p13;
cvt.u16.u32 %rs1, %r126;
and.b32 %r127, %r119, 16191;
shr.u32 %r128, %r120, 4;
and.b32 %r129, %r128, 3855;
shr.u32 %r130, %r119, 2;
and.b32 %r131, %r130, 12336;
or.b32 %r132, %r129, %r131;
selp.b32 %r133, %r132, %r127, %p13;
cvt.u16.u32 %rs2, %r133;
ld.global.u32 %r80, [%rd63];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f35, low;}
add.s64 %rd15, %rd63, %rd8;
ld.global.u32 %r84, [%rd15+-36];
ld.global.u32 %r88, [%rd15+-20];
ld.global.u32 %r81, [%rd63+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f36, low;}
ld.global.u32 %r100, [%rd15];
ld.global.u32 %r104, [%rd15+16];
and.b32 %r83, %r116, 252645135;
and.b32 %r87, %r117, 252645135;
mov.b32 %r109, 0;
dp4a.s32.s32 %r82, %r83, %r84, %r109;
dp4a.s32.s32 %r86, %r87, %r88, %r82;
mov.b32 %r111, 16843009;
dp4a.s32.s32 %r90, %r111, %r84, %r109;
dp4a.s32.s32 %r94, %r111, %r88, %r90;
shr.u16 %rs3, %rs1, 8;
and.b32 %r134, %r126, 63;
mul.lo.s32 %r135, %r86, %r134;
cvt.rn.f32.s32 %f39, %r135;
fma.rn.ftz.f32 %f40, %f35, %f39, 0f00000000;
shr.u16 %rs4, %rs2, 8;
and.b32 %r136, %r133, 63;
mul.lo.s32 %r137, %r94, %r136;
cvt.rn.f32.s32 %f41, %r137;
fma.rn.ftz.f32 %f42, %f35, %f41, 0f00000000;
shr.u32 %r138, %r116, 4;
and.b32 %r99, %r138, 252645135;
shr.u32 %r139, %r117, 4;
and.b32 %r103, %r139, 252645135;
dp4a.s32.s32 %r98, %r99, %r100, %r109;
dp4a.s32.s32 %r102, %r103, %r104, %r98;
dp4a.s32.s32 %r106, %r111, %r100, %r109;
dp4a.s32.s32 %r110, %r111, %r104, %r106;
cvt.u32.u16 %r140, %rs3;
mul.lo.s32 %r141, %r102, %r140;
cvt.rn.f32.s32 %f43, %r141;
fma.rn.ftz.f32 %f44, %f36, %f43, %f40;
cvt.u32.u16 %r142, %rs4;
mul.lo.s32 %r143, %r110, %r142;
cvt.rn.f32.s32 %f45, %r143;
fma.rn.ftz.f32 %f46, %f36, %f45, %f42;
ld.global.u32 %r115, [%rd53];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f38, high;}
mul.ftz.f32 %f47, %f44, %f37;
mul.ftz.f32 %f48, %f46, %f38;
sub.ftz.f32 %f49, %f47, %f48;
add.ftz.f32 %f133, %f133, %f49;
@%p14 bra $L__BB159_15;
add.s64 %rd56, %rd12, %rd14;
setp.gt.u32 %p15, %r23, 15;
add.s64 %rd58, %rd56, %rd52;
ld.global.u32 %r180, [%rd58+16];
ld.global.u32 %r181, [%rd58+32];
add.s64 %rd59, %rd56, %rd10;
ld.global.u16 %r182, [%rd59+-4];
ld.global.u16 %r183, [%rd59];
ld.global.u16 %r184, [%rd59+4];
and.b32 %r185, %r182, 16191;
and.b32 %r186, %r184, 3855;
shr.u32 %r187, %r182, 2;
and.b32 %r188, %r187, 12336;
or.b32 %r189, %r186, %r188;
selp.b32 %r190, %r189, %r185, %p15;
cvt.u16.u32 %rs5, %r190;
and.b32 %r191, %r183, 16191;
shr.u32 %r192, %r184, 4;
and.b32 %r193, %r192, 3855;
shr.u32 %r194, %r183, 2;
and.b32 %r195, %r194, 12336;
or.b32 %r196, %r193, %r195;
selp.b32 %r197, %r196, %r191, %p15;
cvt.u16.u32 %rs6, %r197;
ld.global.u32 %r144, [%rd63];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f50, low;}
ld.global.u32 %r148, [%rd15+-36];
ld.global.u32 %r152, [%rd15+-20];
ld.global.u32 %r145, [%rd63+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f51, low;}
ld.global.u32 %r164, [%rd15];
ld.global.u32 %r168, [%rd15+16];
and.b32 %r147, %r180, 252645135;
and.b32 %r151, %r181, 252645135;
mov.b32 %r173, 0;
dp4a.s32.s32 %r146, %r147, %r148, %r173;
dp4a.s32.s32 %r150, %r151, %r152, %r146;
mov.b32 %r175, 16843009;
dp4a.s32.s32 %r154, %r175, %r148, %r173;
dp4a.s32.s32 %r158, %r175, %r152, %r154;
shr.u16 %rs7, %rs5, 8;
and.b32 %r198, %r190, 63;
mul.lo.s32 %r199, %r150, %r198;
cvt.rn.f32.s32 %f54, %r199;
fma.rn.ftz.f32 %f55, %f50, %f54, 0f00000000;
shr.u16 %rs8, %rs6, 8;
and.b32 %r200, %r197, 63;
mul.lo.s32 %r201, %r158, %r200;
cvt.rn.f32.s32 %f56, %r201;
fma.rn.ftz.f32 %f57, %f50, %f56, 0f00000000;
shr.u32 %r202, %r180, 4;
and.b32 %r163, %r202, 252645135;
shr.u32 %r203, %r181, 4;
and.b32 %r167, %r203, 252645135;
dp4a.s32.s32 %r162, %r163, %r164, %r173;
dp4a.s32.s32 %r166, %r167, %r168, %r162;
dp4a.s32.s32 %r170, %r175, %r164, %r173;
dp4a.s32.s32 %r174, %r175, %r168, %r170;
cvt.u32.u16 %r204, %rs7;
mul.lo.s32 %r205, %r166, %r204;
cvt.rn.f32.s32 %f58, %r205;
fma.rn.ftz.f32 %f59, %f51, %f58, %f55;
cvt.u32.u16 %r206, %rs8;
mul.lo.s32 %r207, %r174, %r206;
cvt.rn.f32.s32 %f60, %r207;
fma.rn.ftz.f32 %f61, %f51, %f60, %f57;
ld.global.u32 %r179, [%rd56];
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f52, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f53, high;}
mul.ftz.f32 %f62, %f59, %f52;
mul.ftz.f32 %f63, %f61, %f53;
sub.ftz.f32 %f64, %f62, %f63;
add.ftz.f32 %f132, %f132, %f64;
$L__BB159_15:
add.s32 %r249, %r249, 8;
add.s64 %rd63, %rd63, 2304;
add.s32 %r248, %r248, 8;
setp.lt.u32 %p16, %r249, %r6;
@%p16 bra $L__BB159_13;
$L__BB159_16:
setp.eq.s32 %p17, %r2, 0;
@%p17 bra $L__BB159_19;
setp.eq.s64 %p18, %rd2, 0;
shl.b32 %r208, %r2, 7;
mov.u32 %r209, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r210, %r209, %r208;
shl.b32 %r211, %r3, 2;
add.s32 %r212, %r210, %r211;
st.shared.f32 [%r212+-128], %f133;
@%p18 bra $L__BB159_19;
mov.u32 %r214, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r215, %r214, %r208;
add.s32 %r217, %r215, %r211;
st.shared.f32 [%r217+-128], %f132;
$L__BB159_19:
setp.ne.s32 %p19, %r2, 0;
bar.sync 0;
@%p19 bra $L__BB159_38;
setp.eq.s64 %p20, %rd2, 0;
mad.lo.s32 %r218, %r41, %r8, %r5;
mad.lo.s32 %r30, %r47, %r16, %r218;
shl.b32 %r219, %r3, 2;
mov.u32 %r220, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r31, %r220, %r219;
@%p20 bra $L__BB159_22;
mov.u32 %r222, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r223, %r222, %r219;
ld.shared.f32 %f70, [%r31];
add.ftz.f32 %f71, %f133, %f70;
ld.shared.f32 %f72, [%r223];
add.ftz.f32 %f73, %f132, %f72;
ld.shared.f32 %f74, [%r31+128];
add.ftz.f32 %f75, %f71, %f74;
ld.shared.f32 %f76, [%r223+128];
add.ftz.f32 %f77, %f73, %f76;
ld.shared.f32 %f78, [%r31+256];
add.ftz.f32 %f136, %f75, %f78;
ld.shared.f32 %f79, [%r223+256];
add.ftz.f32 %f132, %f77, %f79;
bra.uni $L__BB159_23;
$L__BB159_22:
ld.shared.f32 %f65, [%r31];
add.ftz.f32 %f66, %f133, %f65;
ld.shared.f32 %f67, [%r31+128];
add.ftz.f32 %f68, %f66, %f67;
ld.shared.f32 %f69, [%r31+256];
add.ftz.f32 %f136, %f68, %f69;
$L__BB159_23:
setp.eq.s64 %p21, %rd2, 0;
mov.b32 %r224, %f136;
shfl.sync.bfly.b32	%r225|%p22, %r224, 16, 31, -1;
mov.b32 %f80, %r225;
add.ftz.f32 %f81, %f136, %f80;
mov.b32 %r226, %f81;
shfl.sync.bfly.b32	%r227|%p23, %r226, 8, 31, -1;
mov.b32 %f82, %r227;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r228, %f83;
shfl.sync.bfly.b32	%r229|%p24, %r228, 4, 31, -1;
mov.b32 %f84, %r229;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r230, %f85;
shfl.sync.bfly.b32	%r231|%p25, %r230, 2, 31, -1;
mov.b32 %f86, %r231;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r232, %f87;
shfl.sync.bfly.b32	%r233|%p26, %r232, 1, 31, -1;
mov.b32 %f88, %r233;
add.ftz.f32 %f19, %f87, %f88;
@%p21 bra $L__BB159_25;
mov.b32 %r234, %f132;
shfl.sync.bfly.b32	%r235|%p27, %r234, 16, 31, -1;
mov.b32 %f89, %r235;
add.ftz.f32 %f90, %f132, %f89;
mov.b32 %r236, %f90;
shfl.sync.bfly.b32	%r237|%p28, %r236, 8, 31, -1;
mov.b32 %f91, %r237;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r238, %f92;
shfl.sync.bfly.b32	%r239|%p29, %r238, 4, 31, -1;
mov.b32 %f93, %r239;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r240, %f94;
shfl.sync.bfly.b32	%r241|%p30, %r240, 2, 31, -1;
mov.b32 %f95, %r241;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r242, %f96;
shfl.sync.bfly.b32	%r243|%p31, %r242, 1, 31, -1;
mov.b32 %f97, %r243;
add.ftz.f32 %f132, %f96, %f97;
$L__BB159_25:
setp.ne.s32 %p32, %r3, 0;
@%p32 bra $L__BB159_38;
setp.eq.s64 %p33, %rd2, 0;
add.ftz.f32 %f138, %f129, %f19;
@%p33 bra $L__BB159_37;
add.ftz.f32 %f23, %f128, %f132;
setp.gt.s32 %p34, %r1, 2;
@%p34 bra $L__BB159_31;
setp.eq.s32 %p37, %r1, 1;
@%p37 bra $L__BB159_34;
setp.eq.s32 %p38, %r1, 2;
@%p38 bra $L__BB159_30;
bra.uni $L__BB159_36;
$L__BB159_30:
mul.ftz.f32 %f115, %f23, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
div.approx.ftz.f32 %f118, %f23, %f117;
mul.ftz.f32 %f138, %f138, %f118;
bra.uni $L__BB159_37;
$L__BB159_31:
setp.eq.s32 %p35, %r1, 3;
@%p35 bra $L__BB159_35;
setp.eq.s32 %p36, %r1, 6;
@%p36 bra $L__BB159_33;
bra.uni $L__BB159_36;
$L__BB159_33:
min.ftz.f32 %f98, %f23, %f1;
min.ftz.f32 %f99, %f138, %f1;
neg.ftz.f32 %f100, %f1;
max.ftz.f32 %f101, %f99, %f100;
mul.ftz.f32 %f102, %f98, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f98, %f104;
mul.ftz.f32 %f138, %f101, %f105;
bra.uni $L__BB159_37;
$L__BB159_34:
mul.ftz.f32 %f119, %f23, 0f3F000000;
mul.ftz.f32 %f120, %f23, 0f3F4C422A;
mul.ftz.f32 %f121, %f23, 0f3D372713;
fma.rn.ftz.f32 %f122, %f23, %f121, 0f3F800000;
mul.ftz.f32 %f123, %f120, %f122;
tanh.approx.f32 %f124, %f123;
add.ftz.f32 %f125, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f119, %f125;
mul.ftz.f32 %f138, %f138, %f126;
bra.uni $L__BB159_37;
$L__BB159_35:
min.ftz.f32 %f106, %f23, 0f40E00000;
min.ftz.f32 %f107, %f138, 0f40E00000;
max.ftz.f32 %f108, %f107, 0fC0E00000;
mul.ftz.f32 %f109, %f106, 0fBFD9DB23;
mul.ftz.f32 %f110, %f109, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
div.approx.ftz.f32 %f113, %f106, %f112;
add.ftz.f32 %f114, %f108, 0f3F800000;
mul.ftz.f32 %f138, %f114, %f113;
bra.uni $L__BB159_37;
$L__BB159_36:
mul.ftz.f32 %f138, %f138, %f23;
$L__BB159_37:
cvta.to.global.u64 %rd60, %rd6;
mul.wide.u32 %rd61, %r30, 4;
add.s64 %rd62, %rd60, %rd61;
st.global.f32 [%rd62], %f138;
$L__BB159_38:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .b32 %r<289>;
.reg .b32 %f<76>;
.reg .b64 %rd<50>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd11, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd14;
cvta.to.global.u64 %rd2, %rd13;
mov.u32 %r1, %tid.y;
mov.u32 %r2, %tid.x;
mov.u32 %r3, %ctaid.x;
shr.u32 %r4, %r46, 8;
mov.u32 %r5, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd11, 0;
@%p1 bra $L__BB160_2;
mul.hi.u32 %r51, %r5, %r34;
add.s32 %r52, %r51, %r5;
shr.u32 %r284, %r52, %r35;
mov.u32 %r285, %r5;
bra.uni $L__BB160_3;
$L__BB160_2:
cvta.to.global.u64 %rd15, %rd11;
mul.wide.u32 %rd16, %r5, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.u32 %r284, [%rd17];
mul.hi.u32 %r47, %r5, %r30;
add.s32 %r48, %r47, %r5;
shr.u32 %r49, %r48, %r31;
mul.lo.s32 %r50, %r49, %r32;
sub.s32 %r285, %r5, %r50;
$L__BB160_3:
mov.u32 %r11, %ctaid.z;
mul.hi.u32 %r53, %r11, %r40;
add.s32 %r54, %r53, %r11;
shr.u32 %r55, %r54, %r41;
mul.lo.s32 %r56, %r44, %r11;
cvt.u64.u32 %rd3, %r56;
mul.lo.s32 %r57, %r285, %r38;
cvt.u64.u32 %rd4, %r57;
mul.lo.s32 %r12, %r55, %r43;
mul.lo.s32 %r13, %r284, %r37;
mul.lo.s32 %r14, %r33, %r3;
shl.b32 %r58, %r1, 5;
add.s32 %r59, %r58, %r2;
shr.u32 %r288, %r59, 4;
setp.ge.u32 %p2, %r288, %r4;
mov.f32 %f75, 0f00000000;
@%p2 bra $L__BB160_9;
shl.b32 %r60, %r2, 1;
and.b32 %r16, %r60, 30;
shr.u32 %r61, %r16, 3;
shl.b32 %r17, %r61, 1;
shl.b32 %r62, %r61, 5;
shl.b32 %r63, %r2, 2;
and.b32 %r64, %r63, 12;
or.b32 %r18, %r64, %r62;
and.b32 %r19, %r61, 1;
and.b32 %r20, %r2, 3;
not.b32 %r65, %r288;
add.s32 %r21, %r4, %r65;
and.b32 %r66, %r21, 8;
setp.ne.s32 %p3, %r66, 0;
mov.f32 %f75, 0f00000000;
@%p3 bra $L__BB160_6;
setp.gt.u32 %p4, %r16, 15;
cvt.u64.u32 %rd18, %r18;
shl.b32 %r103, %r288, 3;
cvt.u64.u32 %rd19, %r103;
add.s64 %rd20, %rd4, %rd3;
add.s64 %rd21, %rd20, %rd19;
add.s32 %r104, %r12, %r14;
add.s32 %r105, %r104, %r13;
add.s32 %r106, %r105, %r288;
mul.wide.s32 %rd22, %r106, 144;
add.s64 %rd23, %rd2, %rd22;
add.s64 %rd24, %rd23, %rd18;
ld.global.nc.u32 %r107, [%rd24+16];
ld.global.nc.u32 %r108, [%rd24+32];
mul.wide.u32 %rd25, %r19, 2;
add.s64 %rd26, %rd23, %rd25;
ld.global.nc.u16 %rs1, [%rd26+4];
cvt.u32.u16 %r109, %rs1;
ld.global.nc.u16 %rs2, [%rd26+8];
cvt.u32.u16 %r110, %rs2;
ld.global.nc.u16 %rs3, [%rd26+12];
cvt.u32.u16 %r111, %rs3;
and.b32 %r112, %r109, 16191;
and.b32 %r113, %r111, 3855;
shr.u32 %r114, %r109, 2;
and.b32 %r115, %r114, 12336;
or.b32 %r116, %r113, %r115;
selp.b32 %r117, %r116, %r112, %p4;
cvt.u16.u32 %rs4, %r117;
and.b32 %r118, %r110, 16191;
shr.u32 %r119, %r111, 4;
and.b32 %r120, %r119, 3855;
shr.u32 %r121, %r110, 2;
and.b32 %r122, %r121, 12336;
or.b32 %r123, %r120, %r122;
selp.b32 %r124, %r123, %r118, %p4;
cvt.u16.u32 %rs5, %r124;
cvt.u64.u32 %rd27, %r17;
add.s64 %rd28, %rd21, %rd27;
mad.lo.s64 %rd29, %rd28, 36, %rd1;
ld.global.u32 %r67, [%rd29];
{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f11, low;}
mul.wide.u32 %rd30, %r20, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.u32 %r71, [%rd31+4];
ld.global.u32 %r75, [%rd31+20];
ld.global.u32 %r68, [%rd29+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f12, low;}
ld.global.u32 %r87, [%rd31+40];
ld.global.u32 %r91, [%rd31+56];
and.b32 %r70, %r107, 252645135;
and.b32 %r74, %r108, 252645135;
mov.b32 %r96, 0;
dp4a.s32.s32 %r69, %r70, %r71, %r96;
dp4a.s32.s32 %r73, %r74, %r75, %r69;
mov.b32 %r98, 16843009;
dp4a.s32.s32 %r77, %r98, %r71, %r96;
dp4a.s32.s32 %r81, %r98, %r75, %r77;
shr.u16 %rs6, %rs4, 8;
and.b32 %r125, %r117, 63;
mul.lo.s32 %r126, %r73, %r125;
cvt.rn.f32.s32 %f15, %r126;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
shr.u16 %rs7, %rs5, 8;
and.b32 %r127, %r124, 63;
mul.lo.s32 %r128, %r81, %r127;
cvt.rn.f32.s32 %f17, %r128;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r129, %r107, 4;
and.b32 %r86, %r129, 252645135;
shr.u32 %r130, %r108, 4;
and.b32 %r90, %r130, 252645135;
dp4a.s32.s32 %r85, %r86, %r87, %r96;
dp4a.s32.s32 %r89, %r90, %r91, %r85;
dp4a.s32.s32 %r93, %r98, %r87, %r96;
dp4a.s32.s32 %r97, %r98, %r91, %r93;
cvt.u32.u16 %r131, %rs6;
mul.lo.s32 %r132, %r89, %r131;
cvt.rn.f32.s32 %f19, %r132;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
cvt.u32.u16 %r133, %rs7;
mul.lo.s32 %r134, %r97, %r133;
cvt.rn.f32.s32 %f21, %r134;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r102, [%rd23];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f75, %f25, 0f00000000;
add.s32 %r288, %r288, 8;
$L__BB160_6:
setp.lt.u32 %p5, %r21, 8;
@%p5 bra $L__BB160_9;
cvt.u64.u32 %rd32, %r18;
cvt.u64.u32 %rd33, %r17;
mul.wide.u32 %rd34, %r20, 4;
add.s64 %rd5, %rd34, 2308;
mul.wide.u32 %rd35, %r288, 8;
or.b64 %rd36, %rd35, %rd33;
add.s64 %rd37, %rd36, %rd4;
add.s64 %rd38, %rd37, %rd3;
mad.lo.s64 %rd39, %rd38, 36, %rd1;
add.s64 %rd49, %rd39, 2304;
add.s64 %rd7, %rd2, %rd32;
add.s32 %r135, %r288, %r12;
add.s32 %r136, %r135, %r13;
add.s32 %r287, %r136, %r14;
mul.wide.u32 %rd40, %r19, 2;
or.b64 %rd8, %rd40, 1156;
$L__BB160_8:
setp.gt.u32 %p6, %r16, 15;
mul.wide.s32 %rd41, %r287, 144;
add.s64 %rd42, %rd7, %rd41;
add.s64 %rd43, %rd2, %rd41;
ld.global.nc.u32 %r209, [%rd42+16];
ld.global.nc.u32 %r210, [%rd42+32];
add.s64 %rd44, %rd43, %rd8;
ld.global.nc.u16 %rs8, [%rd44+-1152];
cvt.u32.u16 %r211, %rs8;
ld.global.nc.u16 %rs9, [%rd44+-1148];
cvt.u32.u16 %r212, %rs9;
ld.global.nc.u16 %rs10, [%rd44+-1144];
cvt.u32.u16 %r213, %rs10;
and.b32 %r214, %r211, 16191;
and.b32 %r215, %r213, 3855;
shr.u32 %r216, %r211, 2;
and.b32 %r217, %r216, 12336;
or.b32 %r218, %r215, %r217;
selp.b32 %r219, %r218, %r214, %p6;
cvt.u16.u32 %rs11, %r219;
and.b32 %r220, %r212, 16191;
shr.u32 %r221, %r213, 4;
and.b32 %r222, %r221, 3855;
shr.u32 %r223, %r212, 2;
and.b32 %r224, %r223, 12336;
or.b32 %r225, %r222, %r224;
selp.b32 %r226, %r225, %r220, %p6;
cvt.u16.u32 %rs12, %r226;
ld.global.u32 %r137, [%rd49+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f26, low;}
add.s64 %rd45, %rd49, %rd5;
ld.global.u32 %r141, [%rd45+-4608];
ld.global.u32 %r145, [%rd45+-4592];
ld.global.u32 %r138, [%rd49+-2268];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f27, low;}
ld.global.u32 %r157, [%rd45+-4572];
ld.global.u32 %r161, [%rd45+-4556];
and.b32 %r140, %r209, 252645135;
and.b32 %r144, %r210, 252645135;
mov.b32 %r202, 0;
dp4a.s32.s32 %r139, %r140, %r141, %r202;
dp4a.s32.s32 %r143, %r144, %r145, %r139;
mov.b32 %r204, 16843009;
dp4a.s32.s32 %r147, %r204, %r141, %r202;
dp4a.s32.s32 %r151, %r204, %r145, %r147;
shr.u16 %rs13, %rs11, 8;
and.b32 %r227, %r219, 63;
mul.lo.s32 %r228, %r143, %r227;
cvt.rn.f32.s32 %f34, %r228;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
shr.u16 %rs14, %rs12, 8;
and.b32 %r229, %r226, 63;
mul.lo.s32 %r230, %r151, %r229;
cvt.rn.f32.s32 %f36, %r230;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r231, %r209, 4;
and.b32 %r156, %r231, 252645135;
shr.u32 %r232, %r210, 4;
and.b32 %r160, %r232, 252645135;
dp4a.s32.s32 %r155, %r156, %r157, %r202;
dp4a.s32.s32 %r159, %r160, %r161, %r155;
dp4a.s32.s32 %r163, %r204, %r157, %r202;
dp4a.s32.s32 %r167, %r204, %r161, %r163;
cvt.u32.u16 %r233, %rs13;
mul.lo.s32 %r234, %r159, %r233;
cvt.rn.f32.s32 %f38, %r234;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
cvt.u32.u16 %r235, %rs14;
mul.lo.s32 %r236, %r167, %r235;
cvt.rn.f32.s32 %f40, %r236;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r172, [%rd43];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f75, %f44;
ld.global.nc.u32 %r237, [%rd42+1168];
ld.global.nc.u32 %r238, [%rd42+1184];
ld.global.nc.u16 %rs15, [%rd44];
cvt.u32.u16 %r239, %rs15;
ld.global.nc.u16 %rs16, [%rd44+4];
cvt.u32.u16 %r240, %rs16;
ld.global.nc.u16 %rs17, [%rd44+8];
cvt.u32.u16 %r241, %rs17;
and.b32 %r242, %r239, 16191;
and.b32 %r243, %r241, 3855;
shr.u32 %r244, %r239, 2;
and.b32 %r245, %r244, 12336;
or.b32 %r246, %r243, %r245;
selp.b32 %r247, %r246, %r242, %p6;
cvt.u16.u32 %rs18, %r247;
and.b32 %r248, %r240, 16191;
shr.u32 %r249, %r241, 4;
and.b32 %r250, %r249, 3855;
shr.u32 %r251, %r240, 2;
and.b32 %r252, %r251, 12336;
or.b32 %r253, %r250, %r252;
selp.b32 %r254, %r253, %r248, %p6;
cvt.u16.u32 %rs19, %r254;
ld.global.u32 %r173, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f30, low;}
ld.global.u32 %r185, [%rd45+-2304];
ld.global.u32 %r189, [%rd45+-2288];
ld.global.u32 %r174, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f31, low;}
ld.global.u32 %r201, [%rd45+-2268];
ld.global.u32 %r205, [%rd45+-2252];
and.b32 %r176, %r237, 252645135;
and.b32 %r180, %r238, 252645135;
dp4a.s32.s32 %r175, %r176, %r185, %r202;
dp4a.s32.s32 %r179, %r180, %r189, %r175;
dp4a.s32.s32 %r183, %r204, %r185, %r202;
dp4a.s32.s32 %r187, %r204, %r189, %r183;
shr.u16 %rs20, %rs18, 8;
and.b32 %r255, %r247, 63;
mul.lo.s32 %r256, %r179, %r255;
cvt.rn.f32.s32 %f46, %r256;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
shr.u16 %rs21, %rs19, 8;
and.b32 %r257, %r254, 63;
mul.lo.s32 %r258, %r187, %r257;
cvt.rn.f32.s32 %f48, %r258;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r259, %r237, 4;
and.b32 %r192, %r259, 252645135;
shr.u32 %r260, %r238, 4;
and.b32 %r196, %r260, 252645135;
dp4a.s32.s32 %r191, %r192, %r201, %r202;
dp4a.s32.s32 %r195, %r196, %r205, %r191;
dp4a.s32.s32 %r199, %r204, %r201, %r202;
dp4a.s32.s32 %r203, %r204, %r205, %r199;
cvt.u32.u16 %r261, %rs20;
mul.lo.s32 %r262, %r195, %r261;
cvt.rn.f32.s32 %f50, %r262;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
cvt.u32.u16 %r263, %rs21;
mul.lo.s32 %r264, %r203, %r263;
cvt.rn.f32.s32 %f52, %r264;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r208, [%rd43+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r208;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f75, %f45, %f56;
add.s32 %r288, %r288, 16;
add.s64 %rd49, %rd49, 4608;
add.s32 %r287, %r287, 16;
setp.lt.u32 %p7, %r288, %r4;
@%p7 bra $L__BB160_8;
$L__BB160_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB160_11;
shl.b32 %r265, %r1, 7;
mov.u32 %r266, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r267, %r266, %r265;
shl.b32 %r268, %r2, 2;
add.s32 %r269, %r267, %r268;
st.shared.f32 [%r269+-128], %f75;
$L__BB160_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB160_14;
mad.lo.s32 %r270, %r39, %r5, %r3;
mad.lo.s32 %r29, %r45, %r11, %r270;
shl.b32 %r271, %r2, 2;
mov.u32 %r272, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r273, %r272, %r271;
ld.shared.f32 %f57, [%r273];
add.ftz.f32 %f58, %f75, %f57;
ld.shared.f32 %f59, [%r273+128];
add.ftz.f32 %f60, %f58, %f59;
ld.shared.f32 %f61, [%r273+256];
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r274, %f62;
shfl.sync.bfly.b32	%r275|%p10, %r274, 16, 31, -1;
mov.b32 %f63, %r275;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r276, %f64;
shfl.sync.bfly.b32	%r277|%p11, %r276, 8, 31, -1;
mov.b32 %f65, %r277;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r278, %f66;
shfl.sync.bfly.b32	%r279|%p12, %r278, 4, 31, -1;
mov.b32 %f67, %r279;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r280, %f68;
shfl.sync.bfly.b32	%r281|%p13, %r280, 2, 31, -1;
mov.b32 %f69, %r281;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r282, %f70;
shfl.sync.bfly.b32	%r283|%p14, %r282, 1, 31, -1;
mov.b32 %f71, %r283;
add.ftz.f32 %f7, %f70, %f71;
setp.ne.s32 %p15, %r2, 0;
@%p15 bra $L__BB160_14;
cvta.to.global.u64 %rd46, %rd12;
mul.wide.u32 %rd47, %r29, 4;
add.s64 %rd48, %rd46, %rd47;
st.global.f32 [%rd48], %f7;
$L__BB160_14:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<37>;
.reg .b16 %rs<3>;
.reg .b32 %r<266>;
.reg .b32 %f<123>;
.reg .b64 %rd<67>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r2, %tid.y;
shl.b32 %r53, %r2, 5;
mov.u32 %r3, %tid.x;
add.s32 %r4, %r53, %r3;
mov.u32 %r5, %ctaid.x;
shr.u32 %r6, %r52, 8;
setp.ne.s64 %p3, %rd21, 0;
mov.u32 %r261, %ctaid.y;
mov.u32 %r55, %nctaid.y;
add.s32 %r57, %r55, -1;
setp.eq.s32 %p4, %r261, %r57;
and.pred %p1, %p3, %p4;
selp.b32 %r8, 0, %r261, %p1;
selp.b64 %rd5, %rd21, %rd20, %p1;
selp.b64 %rd6, %rd19, %rd22, %p1;
griddepcontrol.wait;
@%p1 bra $L__BB187_4;
setp.eq.s64 %p5, %rd18, 0;
@%p5 bra $L__BB187_3;
cvta.to.global.u64 %rd23, %rd18;
mul.wide.u32 %rd24, %r261, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.u32 %r261, [%rd25];
bra.uni $L__BB187_5;
$L__BB187_3:
mul.hi.u32 %r58, %r261, %r40;
add.s32 %r59, %r58, %r261;
shr.u32 %r262, %r59, %r41;
mov.u32 %r263, %r261;
bra.uni $L__BB187_6;
$L__BB187_4:
setp.eq.s64 %p6, %rd18, 0;
mov.b32 %r261, 0;
mov.u32 %r262, %r261;
mov.u32 %r263, %r261;
@%p6 bra $L__BB187_6;
$L__BB187_5:
mul.hi.u32 %r61, %r8, %r36;
add.s32 %r62, %r61, %r8;
shr.u32 %r63, %r62, %r37;
mul.lo.s32 %r64, %r63, %r38;
sub.s32 %r263, %r8, %r64;
mov.u32 %r262, %r261;
$L__BB187_6:
mov.u32 %r16, %ctaid.z;
mul.hi.u32 %r65, %r16, %r46;
add.s32 %r66, %r65, %r16;
shr.u32 %r17, %r66, %r47;
setp.ne.s64 %p7, %rd2, 0;
setp.ne.s64 %p8, %rd3, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd7, %rd4, %rd2, %p1;
or.b32 %r67, %r3, %r2;
setp.ne.s32 %p9, %r67, 0;
mov.f32 %f112, 0f00000000;
mov.f32 %f113, %f112;
@%p9 bra $L__BB187_11;
setp.eq.s64 %p10, %rd1, 0;
mov.f32 %f113, 0f00000000;
@%p10 bra $L__BB187_9;
mul.lo.s32 %r68, %r51, %r16;
cvt.u64.u32 %rd26, %r68;
mul.lo.s32 %r69, %r261, %r45;
cvt.u64.u32 %rd27, %r69;
add.s32 %r70, %r3, %r5;
cvt.u64.u32 %rd28, %r70;
add.s64 %rd29, %rd28, %rd26;
add.s64 %rd30, %rd29, %rd27;
cvta.to.global.u64 %rd31, %rd1;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f113, [%rd33];
$L__BB187_9:
mov.f32 %f112, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB187_11;
mul.lo.s32 %r71, %r51, %r16;
cvt.u64.u32 %rd34, %r71;
mul.lo.s32 %r72, %r261, %r45;
cvt.u64.u32 %rd35, %r72;
add.s32 %r73, %r3, %r5;
cvt.u64.u32 %rd36, %r73;
add.s64 %rd37, %rd36, %rd34;
add.s64 %rd38, %rd37, %rd35;
cvta.to.global.u64 %rd39, %rd3;
shl.b64 %rd40, %rd38, 2;
add.s64 %rd41, %rd39, %rd40;
ld.global.f32 %f112, [%rd41];
$L__BB187_11:
mul.lo.s32 %r18, %r50, %r16;
mul.lo.s32 %r19, %r263, %r44;
mul.lo.s32 %r20, %r17, %r49;
mul.lo.s32 %r21, %r262, %r43;
shr.u32 %r265, %r4, 4;
setp.ge.u32 %p12, %r265, %r6;
mov.f32 %f117, 0f00000000;
mov.f32 %f116, %f117;
@%p12 bra $L__BB187_16;
shl.b32 %r74, %r3, 1;
shr.u32 %r75, %r3, 1;
and.b32 %r76, %r75, 4;
shr.u32 %r77, %r3, 2;
and.b32 %r78, %r77, 1;
or.b32 %r79, %r76, %r78;
and.b32 %r80, %r3, 8;
and.b32 %r81, %r75, 3;
and.b32 %r23, %r75, 2;
and.b32 %r82, %r74, 6;
or.b32 %r83, %r82, %r80;
shl.b32 %r84, %r83, 1;
cvt.u64.u32 %rd42, %r79;
or.b32 %r24, %r80, %r81;
and.b32 %r85, %r3, 3;
mul.wide.u32 %rd8, %r85, 8;
shr.u32 %r86, %r4, 1;
cvt.u64.u32 %rd43, %r86;
and.b64 %rd44, %rd43, 4088;
cvt.u64.u32 %rd45, %r19;
add.s64 %rd46, %rd44, %rd45;
cvt.u64.u32 %rd47, %r18;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd42;
cvta.to.global.u64 %rd50, %rd17;
mad.lo.s64 %rd51, %rd49, 36, %rd50;
add.s64 %rd66, %rd51, 72;
add.s32 %r87, %r265, %r20;
add.s32 %r88, %r87, %r21;
mad.lo.s32 %r264, %r39, %r5, %r88;
mul.wide.u32 %rd10, %r84, 2;
and.b32 %r89, %r3, 15;
mul.wide.u32 %rd11, %r89, 8;
cvta.to.global.u64 %rd12, %rd5;
cvta.to.global.u64 %rd13, %rd7;
mov.f32 %f116, 0f00000000;
mov.f32 %f117, %f116;
$L__BB187_13:
cvt.u64.u32 %rd52, %r24;
setp.eq.s64 %p13, %rd2, 0;
mul.wide.s32 %rd15, %r264, 210;
add.s64 %rd53, %rd12, %rd15;
add.s64 %rd54, %rd53, %rd11;
ld.global.u16 %r124, [%rd54];
ld.global.u16 %r125, [%rd54+2];
shl.b32 %r126, %r125, 16;
or.b32 %r127, %r126, %r124;
add.s64 %rd55, %rd53, %rd10;
ld.global.u16 %r128, [%rd55+128];
ld.global.u16 %r129, [%rd55+130];
shl.b32 %r130, %r129, 16;
or.b32 %r131, %r130, %r128;
shr.s32 %r132, %r131, %r23;
ld.global.u16 %r133, [%rd54+4];
ld.global.u16 %r134, [%rd54+6];
shl.b32 %r135, %r134, 16;
or.b32 %r136, %r135, %r133;
ld.global.u16 %r137, [%rd55+132];
ld.global.u16 %r138, [%rd55+134];
shl.b32 %r139, %r138, 16;
or.b32 %r140, %r139, %r137;
shr.s32 %r141, %r140, %r23;
add.s64 %rd56, %rd66, %rd8;
ld.global.nc.u32 %r28, [%rd56+-68];
ld.global.nc.u32 %r29, [%rd56+-64];
ld.global.nc.u32 %r90, [%rd66+-72];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f37, low;}
ld.global.nc.u32 %r30, [%rd56+4];
ld.global.nc.u32 %r31, [%rd56+8];
ld.global.nc.u32 %r91, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f38, low;}
ld.global.u16 %rs1, [%rd53+208];
{ cvt.f32.f16 %f39, %rs1;}
add.s64 %rd57, %rd53, %rd52;
ld.global.s8 %r142, [%rd57+192];
and.b32 %r143, %r127, 252645135;
shl.b32 %r144, %r132, 4;
and.b32 %r145, %r144, 808464432;
or.b32 %r93, %r145, %r143;
mov.b32 %r111, 0;
dp4a.s32.s32 %r92, %r93, %r28, %r111;
mov.b32 %r121, -522133280;
dp4a.s32.s32 %r96, %r121, %r28, %r92;
and.b32 %r146, %r136, 252645135;
shl.b32 %r147, %r141, 4;
and.b32 %r148, %r147, 808464432;
or.b32 %r101, %r148, %r146;
dp4a.s32.s32 %r100, %r101, %r29, %r96;
dp4a.s32.s32 %r104, %r121, %r29, %r100;
mul.lo.s32 %r149, %r104, %r142;
cvt.rn.f32.s32 %f40, %r149;
ld.global.s8 %r150, [%rd57+196];
fma.rn.ftz.f32 %f41, %f37, %f40, 0f00000000;
shr.u32 %r151, %r127, 4;
and.b32 %r152, %r151, 252645135;
and.b32 %r153, %r132, 808464432;
or.b32 %r109, %r153, %r152;
dp4a.s32.s32 %r108, %r109, %r30, %r111;
dp4a.s32.s32 %r112, %r121, %r30, %r108;
shr.u32 %r154, %r136, 4;
and.b32 %r155, %r154, 252645135;
and.b32 %r156, %r141, 808464432;
or.b32 %r117, %r156, %r155;
dp4a.s32.s32 %r116, %r117, %r31, %r112;
dp4a.s32.s32 %r120, %r121, %r31, %r116;
mul.lo.s32 %r157, %r120, %r150;
cvt.rn.f32.s32 %f42, %r157;
fma.rn.ftz.f32 %f43, %f38, %f42, %f41;
fma.rn.ftz.f32 %f117, %f39, %f43, %f117;
@%p13 bra $L__BB187_15;
add.s64 %rd58, %rd13, %rd15;
add.s64 %rd60, %rd58, %rd11;
ld.global.u16 %r190, [%rd60];
ld.global.u16 %r191, [%rd60+2];
shl.b32 %r192, %r191, 16;
or.b32 %r193, %r192, %r190;
add.s64 %rd61, %rd58, %rd10;
ld.global.u16 %r194, [%rd61+128];
ld.global.u16 %r195, [%rd61+130];
shl.b32 %r196, %r195, 16;
or.b32 %r197, %r196, %r194;
shr.s32 %r198, %r197, %r23;
ld.global.u16 %r199, [%rd60+4];
ld.global.u16 %r200, [%rd60+6];
shl.b32 %r201, %r200, 16;
or.b32 %r202, %r201, %r199;
ld.global.u16 %r203, [%rd61+132];
ld.global.u16 %r204, [%rd61+134];
shl.b32 %r205, %r204, 16;
or.b32 %r206, %r205, %r203;
shr.s32 %r207, %r206, %r23;
ld.global.u16 %rs2, [%rd58+208];
{ cvt.f32.f16 %f44, %rs2;}
add.s64 %rd62, %rd58, %rd52;
ld.global.s8 %r208, [%rd62+192];
and.b32 %r209, %r193, 252645135;
shl.b32 %r210, %r198, 4;
and.b32 %r211, %r210, 808464432;
or.b32 %r159, %r211, %r209;
mov.b32 %r177, 0;
dp4a.s32.s32 %r158, %r159, %r28, %r177;
mov.b32 %r187, -522133280;
dp4a.s32.s32 %r162, %r187, %r28, %r158;
and.b32 %r212, %r202, 252645135;
shl.b32 %r213, %r207, 4;
and.b32 %r214, %r213, 808464432;
or.b32 %r167, %r214, %r212;
dp4a.s32.s32 %r166, %r167, %r29, %r162;
dp4a.s32.s32 %r170, %r187, %r29, %r166;
mul.lo.s32 %r215, %r170, %r208;
cvt.rn.f32.s32 %f45, %r215;
ld.global.s8 %r216, [%rd62+196];
fma.rn.ftz.f32 %f46, %f37, %f45, 0f00000000;
shr.u32 %r217, %r193, 4;
and.b32 %r218, %r217, 252645135;
and.b32 %r219, %r198, 808464432;
or.b32 %r175, %r219, %r218;
dp4a.s32.s32 %r174, %r175, %r30, %r177;
dp4a.s32.s32 %r178, %r187, %r30, %r174;
shr.u32 %r220, %r202, 4;
and.b32 %r221, %r220, 252645135;
and.b32 %r222, %r207, 808464432;
or.b32 %r183, %r222, %r221;
dp4a.s32.s32 %r182, %r183, %r31, %r178;
dp4a.s32.s32 %r186, %r187, %r31, %r182;
mul.lo.s32 %r223, %r186, %r216;
cvt.rn.f32.s32 %f47, %r223;
fma.rn.ftz.f32 %f48, %f38, %f47, %f46;
fma.rn.ftz.f32 %f116, %f44, %f48, %f116;
$L__BB187_15:
add.s32 %r265, %r265, 8;
add.s64 %rd66, %rd66, 2304;
add.s32 %r264, %r264, 8;
setp.lt.u32 %p14, %r265, %r6;
@%p14 bra $L__BB187_13;
$L__BB187_16:
setp.eq.s32 %p15, %r2, 0;
@%p15 bra $L__BB187_19;
setp.eq.s64 %p16, %rd2, 0;
shl.b32 %r224, %r2, 7;
mov.u32 %r225, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r226, %r225, %r224;
shl.b32 %r227, %r3, 2;
add.s32 %r228, %r226, %r227;
st.shared.f32 [%r228+-128], %f117;
@%p16 bra $L__BB187_19;
mov.u32 %r230, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r231, %r230, %r224;
add.s32 %r233, %r231, %r227;
st.shared.f32 [%r233+-128], %f116;
$L__BB187_19:
setp.ne.s32 %p17, %r2, 0;
bar.sync 0;
@%p17 bra $L__BB187_38;
setp.eq.s64 %p18, %rd2, 0;
mad.lo.s32 %r234, %r45, %r8, %r5;
mad.lo.s32 %r34, %r51, %r16, %r234;
shl.b32 %r235, %r3, 2;
mov.u32 %r236, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r35, %r236, %r235;
@%p18 bra $L__BB187_22;
mov.u32 %r238, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r239, %r238, %r235;
ld.shared.f32 %f54, [%r35];
add.ftz.f32 %f55, %f117, %f54;
ld.shared.f32 %f56, [%r239];
add.ftz.f32 %f57, %f116, %f56;
ld.shared.f32 %f58, [%r35+128];
add.ftz.f32 %f59, %f55, %f58;
ld.shared.f32 %f60, [%r239+128];
add.ftz.f32 %f61, %f57, %f60;
ld.shared.f32 %f62, [%r35+256];
add.ftz.f32 %f120, %f59, %f62;
ld.shared.f32 %f63, [%r239+256];
add.ftz.f32 %f116, %f61, %f63;
bra.uni $L__BB187_23;
$L__BB187_22:
ld.shared.f32 %f49, [%r35];
add.ftz.f32 %f50, %f117, %f49;
ld.shared.f32 %f51, [%r35+128];
add.ftz.f32 %f52, %f50, %f51;
ld.shared.f32 %f53, [%r35+256];
add.ftz.f32 %f120, %f52, %f53;
$L__BB187_23:
setp.eq.s64 %p19, %rd2, 0;
mov.b32 %r240, %f120;
shfl.sync.bfly.b32	%r241|%p20, %r240, 16, 31, -1;
mov.b32 %f64, %r241;
add.ftz.f32 %f65, %f120, %f64;
mov.b32 %r242, %f65;
shfl.sync.bfly.b32	%r243|%p21, %r242, 8, 31, -1;
mov.b32 %f66, %r243;
add.ftz.f32 %f67, %f65, %f66;
mov.b32 %r244, %f67;
shfl.sync.bfly.b32	%r245|%p22, %r244, 4, 31, -1;
mov.b32 %f68, %r245;
add.ftz.f32 %f69, %f67, %f68;
mov.b32 %r246, %f69;
shfl.sync.bfly.b32	%r247|%p23, %r246, 2, 31, -1;
mov.b32 %f70, %r247;
add.ftz.f32 %f71, %f69, %f70;
mov.b32 %r248, %f71;
shfl.sync.bfly.b32	%r249|%p24, %r248, 1, 31, -1;
mov.b32 %f72, %r249;
add.ftz.f32 %f21, %f71, %f72;
@%p19 bra $L__BB187_25;
mov.b32 %r250, %f116;
shfl.sync.bfly.b32	%r251|%p25, %r250, 16, 31, -1;
mov.b32 %f73, %r251;
add.ftz.f32 %f74, %f116, %f73;
mov.b32 %r252, %f74;
shfl.sync.bfly.b32	%r253|%p26, %r252, 8, 31, -1;
mov.b32 %f75, %r253;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r254, %f76;
shfl.sync.bfly.b32	%r255|%p27, %r254, 4, 31, -1;
mov.b32 %f77, %r255;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r256, %f78;
shfl.sync.bfly.b32	%r257|%p28, %r256, 2, 31, -1;
mov.b32 %f79, %r257;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r258, %f80;
shfl.sync.bfly.b32	%r259|%p29, %r258, 1, 31, -1;
mov.b32 %f81, %r259;
add.ftz.f32 %f116, %f80, %f81;
$L__BB187_25:
setp.ne.s32 %p30, %r3, 0;
@%p30 bra $L__BB187_38;
setp.eq.s64 %p31, %rd2, 0;
add.ftz.f32 %f122, %f113, %f21;
@%p31 bra $L__BB187_37;
add.ftz.f32 %f25, %f112, %f116;
setp.gt.s32 %p32, %r1, 2;
@%p32 bra $L__BB187_31;
setp.eq.s32 %p35, %r1, 1;
@%p35 bra $L__BB187_34;
setp.eq.s32 %p36, %r1, 2;
@%p36 bra $L__BB187_30;
bra.uni $L__BB187_36;
$L__BB187_30:
mul.ftz.f32 %f99, %f25, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f100, %f99;
add.ftz.f32 %f101, %f100, 0f3F800000;
div.approx.ftz.f32 %f102, %f25, %f101;
mul.ftz.f32 %f122, %f122, %f102;
bra.uni $L__BB187_37;
$L__BB187_31:
setp.eq.s32 %p33, %r1, 3;
@%p33 bra $L__BB187_35;
setp.eq.s32 %p34, %r1, 6;
@%p34 bra $L__BB187_33;
bra.uni $L__BB187_36;
$L__BB187_33:
min.ftz.f32 %f82, %f25, %f1;
min.ftz.f32 %f83, %f122, %f1;
neg.ftz.f32 %f84, %f1;
max.ftz.f32 %f85, %f83, %f84;
mul.ftz.f32 %f86, %f82, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f87, %f86;
add.ftz.f32 %f88, %f87, 0f3F800000;
div.approx.ftz.f32 %f89, %f82, %f88;
mul.ftz.f32 %f122, %f85, %f89;
bra.uni $L__BB187_37;
$L__BB187_34:
mul.ftz.f32 %f103, %f25, 0f3F000000;
mul.ftz.f32 %f104, %f25, 0f3F4C422A;
mul.ftz.f32 %f105, %f25, 0f3D372713;
fma.rn.ftz.f32 %f106, %f25, %f105, 0f3F800000;
mul.ftz.f32 %f107, %f104, %f106;
tanh.approx.f32 %f108, %f107;
add.ftz.f32 %f109, %f108, 0f3F800000;
mul.ftz.f32 %f110, %f103, %f109;
mul.ftz.f32 %f122, %f122, %f110;
bra.uni $L__BB187_37;
$L__BB187_35:
min.ftz.f32 %f90, %f25, 0f40E00000;
min.ftz.f32 %f91, %f122, 0f40E00000;
max.ftz.f32 %f92, %f91, 0fC0E00000;
mul.ftz.f32 %f93, %f90, 0fBFD9DB23;
mul.ftz.f32 %f94, %f93, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f95, %f94;
add.ftz.f32 %f96, %f95, 0f3F800000;
div.approx.ftz.f32 %f97, %f90, %f96;
add.ftz.f32 %f98, %f92, 0f3F800000;
mul.ftz.f32 %f122, %f98, %f97;
bra.uni $L__BB187_37;
$L__BB187_36:
mul.ftz.f32 %f122, %f122, %f25;
$L__BB187_37:
cvta.to.global.u64 %rd63, %rd6;
mul.wide.u32 %rd64, %r34, 4;
add.s64 %rd65, %rd63, %rd64;
st.global.f32 [%rd65], %f122;
$L__BB187_38:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .b32 %r<160>;
.reg .b32 %f<31>;
.reg .b64 %rd<40>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r24, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd11, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r40, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r40, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r39, 8;
mov.u32 %r6, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd12, 0;
@%p1 bra $L__BB188_2;
mul.hi.u32 %r45, %r6, %r27;
add.s32 %r46, %r45, %r6;
shr.u32 %r156, %r46, %r28;
mov.u32 %r157, %r6;
bra.uni $L__BB188_3;
$L__BB188_2:
cvta.to.global.u64 %rd15, %rd12;
mul.wide.u32 %rd16, %r6, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.u32 %r156, [%rd17];
mul.hi.u32 %r41, %r6, %r23;
add.s32 %r42, %r41, %r6;
shr.u32 %r43, %r42, %r24;
mul.lo.s32 %r44, %r43, %r25;
sub.s32 %r157, %r6, %r44;
$L__BB188_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r47, %r12, %r33;
add.s32 %r48, %r47, %r12;
shr.u32 %r49, %r48, %r34;
mul.lo.s32 %r50, %r37, %r12;
cvt.u64.u32 %rd2, %r50;
mul.lo.s32 %r51, %r157, %r31;
cvt.u64.u32 %rd3, %r51;
mul.lo.s32 %r13, %r49, %r36;
mul.lo.s32 %r14, %r156, %r30;
shr.u32 %r159, %r3, 4;
setp.ge.u32 %p2, %r159, %r5;
mov.f32 %f30, 0f00000000;
@%p2 bra $L__BB188_6;
shl.b32 %r52, %r2, 1;
shr.u32 %r53, %r2, 1;
and.b32 %r54, %r53, 4;
shr.u32 %r55, %r2, 2;
and.b32 %r56, %r55, 1;
or.b32 %r57, %r54, %r56;
and.b32 %r58, %r2, 8;
and.b32 %r59, %r53, 3;
and.b32 %r16, %r53, 2;
and.b32 %r60, %r52, 6;
or.b32 %r61, %r60, %r58;
shl.b32 %r62, %r61, 1;
cvt.u64.u32 %rd18, %r57;
or.b32 %r63, %r58, %r59;
cvt.u64.u32 %rd19, %r63;
and.b32 %r64, %r2, 3;
mul.wide.u32 %rd4, %r64, 8;
shr.u32 %r65, %r3, 1;
cvt.u64.u32 %rd20, %r65;
and.b64 %rd21, %rd20, 4088;
add.s64 %rd22, %rd21, %rd3;
add.s64 %rd23, %rd22, %rd2;
add.s64 %rd24, %rd23, %rd18;
cvta.to.global.u64 %rd25, %rd11;
mad.lo.s64 %rd26, %rd24, 36, %rd25;
add.s64 %rd39, %rd26, 72;
add.s64 %rd27, %rd19, %rd1;
add.s64 %rd6, %rd27, 196;
add.s32 %r66, %r159, %r13;
add.s32 %r67, %r66, %r14;
mad.lo.s32 %r158, %r26, %r4, %r67;
mul.wide.u32 %rd28, %r62, 2;
or.b64 %rd7, %rd28, 128;
and.b32 %r68, %r2, 15;
mul.wide.u32 %rd29, %r68, 8;
or.b64 %rd8, %rd29, 4;
mov.f32 %f30, 0f00000000;
$L__BB188_5:
mul.wide.s32 %rd30, %r158, 210;
add.s64 %rd31, %rd6, %rd30;
add.s64 %rd32, %rd1, %rd30;
add.s64 %rd33, %rd32, %rd8;
ld.global.nc.u16 %rs2, [%rd33+-4];
cvt.u32.u16 %r103, %rs2;
ld.global.nc.u16 %rs3, [%rd33+-2];
cvt.u32.u16 %r104, %rs3;
shl.b32 %r105, %r104, 16;
or.b32 %r106, %r105, %r103;
add.s64 %rd34, %rd32, %rd7;
ld.global.nc.u16 %rs4, [%rd34];
cvt.u32.u16 %r107, %rs4;
ld.global.nc.u16 %rs5, [%rd34+2];
cvt.u32.u16 %r108, %rs5;
shl.b32 %r109, %r108, 16;
or.b32 %r110, %r109, %r107;
shr.s32 %r111, %r110, %r16;
ld.global.nc.u16 %rs6, [%rd33];
cvt.u32.u16 %r112, %rs6;
ld.global.nc.u16 %rs7, [%rd33+2];
cvt.u32.u16 %r113, %rs7;
shl.b32 %r114, %r113, 16;
or.b32 %r115, %r114, %r112;
ld.global.nc.u16 %rs8, [%rd34+4];
cvt.u32.u16 %r116, %rs8;
ld.global.nc.u16 %rs9, [%rd34+6];
cvt.u32.u16 %r117, %rs9;
shl.b32 %r118, %r117, 16;
or.b32 %r119, %r118, %r116;
shr.s32 %r120, %r119, %r16;
add.s64 %rd35, %rd39, %rd4;
ld.global.nc.u32 %r73, [%rd35+-68];
ld.global.nc.u32 %r81, [%rd35+-64];
ld.global.nc.u32 %r69, [%rd39+-72];
{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r89, [%rd35+4];
ld.global.nc.u32 %r97, [%rd35+8];
ld.global.nc.u32 %r70, [%rd39];
{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd32+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd31+-4];
cvt.s32.s8 %r121, %rs10;
and.b32 %r122, %r106, 252645135;
shl.b32 %r123, %r111, 4;
and.b32 %r124, %r123, 808464432;
or.b32 %r72, %r124, %r122;
mov.b32 %r90, 0;
dp4a.s32.s32 %r71, %r72, %r73, %r90;
mov.b32 %r100, -522133280;
dp4a.s32.s32 %r75, %r100, %r73, %r71;
and.b32 %r125, %r115, 252645135;
shl.b32 %r126, %r120, 4;
and.b32 %r127, %r126, 808464432;
or.b32 %r80, %r127, %r125;
dp4a.s32.s32 %r79, %r80, %r81, %r75;
dp4a.s32.s32 %r83, %r100, %r81, %r79;
mul.lo.s32 %r128, %r83, %r121;
cvt.rn.f32.s32 %f10, %r128;
ld.global.nc.u8 %rs11, [%rd31];
cvt.s32.s8 %r129, %rs11;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r130, %r106, 4;
and.b32 %r131, %r130, 252645135;
and.b32 %r132, %r111, 808464432;
or.b32 %r88, %r132, %r131;
dp4a.s32.s32 %r87, %r88, %r89, %r90;
dp4a.s32.s32 %r91, %r100, %r89, %r87;
shr.u32 %r133, %r115, 4;
and.b32 %r134, %r133, 252645135;
and.b32 %r135, %r120, 808464432;
or.b32 %r96, %r135, %r134;
dp4a.s32.s32 %r95, %r96, %r97, %r91;
dp4a.s32.s32 %r99, %r100, %r97, %r95;
mul.lo.s32 %r136, %r99, %r129;
cvt.rn.f32.s32 %f12, %r136;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f30, %f9, %f13, %f30;
add.s32 %r159, %r159, 8;
add.s64 %rd39, %rd39, 2304;
add.s32 %r158, %r158, 8;
setp.lt.u32 %p3, %r159, %r5;
@%p3 bra $L__BB188_5;
$L__BB188_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB188_8;
shl.b32 %r137, %r1, 7;
mov.u32 %r138, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r139, %r138, %r137;
shl.b32 %r140, %r2, 2;
add.s32 %r141, %r139, %r140;
st.shared.f32 [%r141+-128], %f30;
$L__BB188_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB188_11;
mad.lo.s32 %r142, %r32, %r6, %r4;
mad.lo.s32 %r22, %r38, %r12, %r142;
shl.b32 %r143, %r2, 2;
mov.u32 %r144, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r145, %r144, %r143;
ld.shared.f32 %f14, [%r145];
add.ftz.f32 %f15, %f30, %f14;
ld.shared.f32 %f16, [%r145+128];
add.ftz.f32 %f17, %f15, %f16;
ld.shared.f32 %f18, [%r145+256];
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r146, %f19;
shfl.sync.bfly.b32	%r147|%p6, %r146, 16, 31, -1;
mov.b32 %f20, %r147;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r148, %f21;
shfl.sync.bfly.b32	%r149|%p7, %r148, 8, 31, -1;
mov.b32 %f22, %r149;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r150, %f23;
shfl.sync.bfly.b32	%r151|%p8, %r150, 4, 31, -1;
mov.b32 %f24, %r151;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r152, %f25;
shfl.sync.bfly.b32	%r153|%p9, %r152, 2, 31, -1;
mov.b32 %f26, %r153;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r154, %f27;
shfl.sync.bfly.b32	%r155|%p10, %r154, 1, 31, -1;
mov.b32 %f28, %r155;
add.ftz.f32 %f4, %f27, %f28;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB188_11;
cvta.to.global.u64 %rd36, %rd13;
)PTX"
R"PTX(mul.wide.u32 %rd37, %r22, 4;
add.s64 %rd38, %rd36, %rd37;
st.global.f32 [%rd38], %f4;
$L__BB188_11:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<37>;
.reg .b16 %rs<3>;
.reg .b32 %r<266>;
.reg .b32 %f<123>;
.reg .b64 %rd<67>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.f32 %f1, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r2, %tid.y;
shl.b32 %r53, %r2, 5;
mov.u32 %r3, %tid.x;
add.s32 %r4, %r53, %r3;
mov.u32 %r5, %ctaid.x;
shr.u32 %r6, %r52, 8;
setp.ne.s64 %p3, %rd21, 0;
mov.u32 %r261, %ctaid.y;
mov.u32 %r55, %nctaid.y;
add.s32 %r57, %r55, -1;
setp.eq.s32 %p4, %r261, %r57;
and.pred %p1, %p3, %p4;
selp.b32 %r8, 0, %r261, %p1;
selp.b64 %rd5, %rd21, %rd20, %p1;
selp.b64 %rd6, %rd19, %rd22, %p1;
griddepcontrol.wait;
@%p1 bra $L__BB189_4;
setp.eq.s64 %p5, %rd18, 0;
@%p5 bra $L__BB189_3;
cvta.to.global.u64 %rd23, %rd18;
mul.wide.u32 %rd24, %r261, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.u32 %r261, [%rd25];
bra.uni $L__BB189_5;
$L__BB189_3:
mul.hi.u32 %r58, %r261, %r40;
add.s32 %r59, %r58, %r261;
shr.u32 %r262, %r59, %r41;
mov.u32 %r263, %r261;
bra.uni $L__BB189_6;
$L__BB189_4:
setp.eq.s64 %p6, %rd18, 0;
mov.b32 %r261, 0;
mov.u32 %r262, %r261;
mov.u32 %r263, %r261;
@%p6 bra $L__BB189_6;
$L__BB189_5:
mul.hi.u32 %r61, %r8, %r36;
add.s32 %r62, %r61, %r8;
shr.u32 %r63, %r62, %r37;
mul.lo.s32 %r64, %r63, %r38;
sub.s32 %r263, %r8, %r64;
mov.u32 %r262, %r261;
$L__BB189_6:
mov.u32 %r16, %ctaid.z;
mul.hi.u32 %r65, %r16, %r46;
add.s32 %r66, %r65, %r16;
shr.u32 %r17, %r66, %r47;
setp.ne.s64 %p7, %rd2, 0;
setp.ne.s64 %p8, %rd3, 0;
and.pred %p2, %p8, %p7;
selp.b64 %rd7, %rd4, %rd2, %p1;
or.b32 %r67, %r3, %r2;
setp.ne.s32 %p9, %r67, 0;
mov.f32 %f112, 0f00000000;
mov.f32 %f113, %f112;
@%p9 bra $L__BB189_11;
setp.eq.s64 %p10, %rd1, 0;
mov.f32 %f113, 0f00000000;
@%p10 bra $L__BB189_9;
mul.lo.s32 %r68, %r51, %r16;
cvt.u64.u32 %rd26, %r68;
mul.lo.s32 %r69, %r261, %r45;
cvt.u64.u32 %rd27, %r69;
add.s32 %r70, %r3, %r5;
cvt.u64.u32 %rd28, %r70;
add.s64 %rd29, %rd28, %rd26;
add.s64 %rd30, %rd29, %rd27;
cvta.to.global.u64 %rd31, %rd1;
shl.b64 %rd32, %rd30, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.f32 %f113, [%rd33];
$L__BB189_9:
mov.f32 %f112, 0f00000000;
not.pred %p11, %p2;
@%p11 bra $L__BB189_11;
mul.lo.s32 %r71, %r51, %r16;
cvt.u64.u32 %rd34, %r71;
mul.lo.s32 %r72, %r261, %r45;
cvt.u64.u32 %rd35, %r72;
add.s32 %r73, %r3, %r5;
cvt.u64.u32 %rd36, %r73;
add.s64 %rd37, %rd36, %rd34;
add.s64 %rd38, %rd37, %rd35;
cvta.to.global.u64 %rd39, %rd3;
shl.b64 %rd40, %rd38, 2;
add.s64 %rd41, %rd39, %rd40;
ld.global.f32 %f112, [%rd41];
$L__BB189_11:
mul.lo.s32 %r18, %r50, %r16;
mul.lo.s32 %r19, %r263, %r44;
mul.lo.s32 %r20, %r17, %r49;
mul.lo.s32 %r21, %r262, %r43;
shr.u32 %r265, %r4, 4;
setp.ge.u32 %p12, %r265, %r6;
mov.f32 %f117, 0f00000000;
mov.f32 %f116, %f117;
@%p12 bra $L__BB189_16;
shl.b32 %r74, %r3, 1;
shr.u32 %r75, %r3, 1;
and.b32 %r76, %r75, 4;
shr.u32 %r77, %r3, 2;
and.b32 %r78, %r77, 1;
or.b32 %r79, %r76, %r78;
and.b32 %r80, %r3, 8;
and.b32 %r81, %r75, 3;
and.b32 %r23, %r75, 2;
and.b32 %r82, %r74, 6;
or.b32 %r83, %r82, %r80;
shl.b32 %r84, %r83, 1;
cvt.u64.u32 %rd42, %r79;
or.b32 %r24, %r80, %r81;
and.b32 %r85, %r3, 3;
mul.wide.u32 %rd8, %r85, 8;
shr.u32 %r86, %r4, 1;
cvt.u64.u32 %rd43, %r86;
and.b64 %rd44, %rd43, 4088;
cvt.u64.u32 %rd45, %r19;
add.s64 %rd46, %rd44, %rd45;
cvt.u64.u32 %rd47, %r18;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd42;
cvta.to.global.u64 %rd50, %rd17;
mad.lo.s64 %rd51, %rd49, 36, %rd50;
add.s64 %rd66, %rd51, 72;
add.s32 %r87, %r265, %r20;
add.s32 %r88, %r87, %r21;
mad.lo.s32 %r264, %r39, %r5, %r88;
mul.wide.u32 %rd10, %r84, 2;
and.b32 %r89, %r3, 15;
mul.wide.u32 %rd11, %r89, 8;
cvta.to.global.u64 %rd12, %rd5;
cvta.to.global.u64 %rd13, %rd7;
mov.f32 %f116, 0f00000000;
mov.f32 %f117, %f116;
$L__BB189_13:
cvt.u64.u32 %rd52, %r24;
setp.eq.s64 %p13, %rd2, 0;
mul.wide.s32 %rd15, %r264, 210;
add.s64 %rd53, %rd12, %rd15;
add.s64 %rd54, %rd53, %rd11;
ld.global.u16 %r124, [%rd54];
ld.global.u16 %r125, [%rd54+2];
shl.b32 %r126, %r125, 16;
or.b32 %r127, %r126, %r124;
add.s64 %rd55, %rd53, %rd10;
ld.global.u16 %r128, [%rd55+128];
ld.global.u16 %r129, [%rd55+130];
shl.b32 %r130, %r129, 16;
or.b32 %r131, %r130, %r128;
shr.s32 %r132, %r131, %r23;
ld.global.u16 %r133, [%rd54+4];
ld.global.u16 %r134, [%rd54+6];
shl.b32 %r135, %r134, 16;
or.b32 %r136, %r135, %r133;
ld.global.u16 %r137, [%rd55+132];
ld.global.u16 %r138, [%rd55+134];
shl.b32 %r139, %r138, 16;
or.b32 %r140, %r139, %r137;
shr.s32 %r141, %r140, %r23;
add.s64 %rd56, %rd66, %rd8;
ld.global.nc.u32 %r28, [%rd56+-68];
ld.global.nc.u32 %r29, [%rd56+-64];
ld.global.nc.u32 %r90, [%rd66+-72];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f37, low;}
ld.global.nc.u32 %r30, [%rd56+4];
ld.global.nc.u32 %r31, [%rd56+8];
ld.global.nc.u32 %r91, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f38, low;}
ld.global.u16 %rs1, [%rd53+208];
{ cvt.f32.f16 %f39, %rs1;}
add.s64 %rd57, %rd53, %rd52;
ld.global.s8 %r142, [%rd57+192];
and.b32 %r143, %r127, 252645135;
shl.b32 %r144, %r132, 4;
and.b32 %r145, %r144, 808464432;
or.b32 %r93, %r145, %r143;
mov.b32 %r111, 0;
dp4a.s32.s32 %r92, %r93, %r28, %r111;
mov.b32 %r121, -522133280;
dp4a.s32.s32 %r96, %r121, %r28, %r92;
and.b32 %r146, %r136, 252645135;
shl.b32 %r147, %r141, 4;
and.b32 %r148, %r147, 808464432;
or.b32 %r101, %r148, %r146;
dp4a.s32.s32 %r100, %r101, %r29, %r96;
dp4a.s32.s32 %r104, %r121, %r29, %r100;
mul.lo.s32 %r149, %r104, %r142;
cvt.rn.f32.s32 %f40, %r149;
ld.global.s8 %r150, [%rd57+196];
fma.rn.ftz.f32 %f41, %f37, %f40, 0f00000000;
shr.u32 %r151, %r127, 4;
and.b32 %r152, %r151, 252645135;
and.b32 %r153, %r132, 808464432;
or.b32 %r109, %r153, %r152;
dp4a.s32.s32 %r108, %r109, %r30, %r111;
dp4a.s32.s32 %r112, %r121, %r30, %r108;
shr.u32 %r154, %r136, 4;
and.b32 %r155, %r154, 252645135;
and.b32 %r156, %r141, 808464432;
or.b32 %r117, %r156, %r155;
dp4a.s32.s32 %r116, %r117, %r31, %r112;
dp4a.s32.s32 %r120, %r121, %r31, %r116;
mul.lo.s32 %r157, %r120, %r150;
cvt.rn.f32.s32 %f42, %r157;
fma.rn.ftz.f32 %f43, %f38, %f42, %f41;
fma.rn.ftz.f32 %f117, %f39, %f43, %f117;
@%p13 bra $L__BB189_15;
add.s64 %rd58, %rd13, %rd15;
add.s64 %rd60, %rd58, %rd11;
ld.global.u16 %r190, [%rd60];
ld.global.u16 %r191, [%rd60+2];
shl.b32 %r192, %r191, 16;
or.b32 %r193, %r192, %r190;
add.s64 %rd61, %rd58, %rd10;
ld.global.u16 %r194, [%rd61+128];
ld.global.u16 %r195, [%rd61+130];
shl.b32 %r196, %r195, 16;
or.b32 %r197, %r196, %r194;
shr.s32 %r198, %r197, %r23;
ld.global.u16 %r199, [%rd60+4];
ld.global.u16 %r200, [%rd60+6];
shl.b32 %r201, %r200, 16;
or.b32 %r202, %r201, %r199;
ld.global.u16 %r203, [%rd61+132];
ld.global.u16 %r204, [%rd61+134];
shl.b32 %r205, %r204, 16;
or.b32 %r206, %r205, %r203;
shr.s32 %r207, %r206, %r23;
ld.global.u16 %rs2, [%rd58+208];
{ cvt.f32.f16 %f44, %rs2;}
add.s64 %rd62, %rd58, %rd52;
ld.global.s8 %r208, [%rd62+192];
and.b32 %r209, %r193, 252645135;
shl.b32 %r210, %r198, 4;
and.b32 %r211, %r210, 808464432;
or.b32 %r159, %r211, %r209;
mov.b32 %r177, 0;
dp4a.s32.s32 %r158, %r159, %r28, %r177;
mov.b32 %r187, -522133280;
dp4a.s32.s32 %r162, %r187, %r28, %r158;
and.b32 %r212, %r202, 252645135;
shl.b32 %r213, %r207, 4;
and.b32 %r214, %r213, 808464432;
or.b32 %r167, %r214, %r212;
dp4a.s32.s32 %r166, %r167, %r29, %r162;
dp4a.s32.s32 %r170, %r187, %r29, %r166;
mul.lo.s32 %r215, %r170, %r208;
cvt.rn.f32.s32 %f45, %r215;
ld.global.s8 %r216, [%rd62+196];
fma.rn.ftz.f32 %f46, %f37, %f45, 0f00000000;
shr.u32 %r217, %r193, 4;
and.b32 %r218, %r217, 252645135;
and.b32 %r219, %r198, 808464432;
or.b32 %r175, %r219, %r218;
dp4a.s32.s32 %r174, %r175, %r30, %r177;
dp4a.s32.s32 %r178, %r187, %r30, %r174;
shr.u32 %r220, %r202, 4;
and.b32 %r221, %r220, 252645135;
and.b32 %r222, %r207, 808464432;
or.b32 %r183, %r222, %r221;
dp4a.s32.s32 %r182, %r183, %r31, %r178;
dp4a.s32.s32 %r186, %r187, %r31, %r182;
mul.lo.s32 %r223, %r186, %r216;
cvt.rn.f32.s32 %f47, %r223;
fma.rn.ftz.f32 %f48, %f38, %f47, %f46;
fma.rn.ftz.f32 %f116, %f44, %f48, %f116;
$L__BB189_15:
add.s32 %r265, %r265, 8;
add.s64 %rd66, %rd66, 2304;
add.s32 %r264, %r264, 8;
setp.lt.u32 %p14, %r265, %r6;
@%p14 bra $L__BB189_13;
$L__BB189_16:
setp.eq.s32 %p15, %r2, 0;
@%p15 bra $L__BB189_19;
setp.eq.s64 %p16, %rd2, 0;
shl.b32 %r224, %r2, 7;
mov.u32 %r225, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r226, %r225, %r224;
shl.b32 %r227, %r3, 2;
add.s32 %r228, %r226, %r227;
st.shared.f32 [%r228+-128], %f117;
@%p16 bra $L__BB189_19;
mov.u32 %r230, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r231, %r230, %r224;
add.s32 %r233, %r231, %r227;
st.shared.f32 [%r233+-128], %f116;
$L__BB189_19:
setp.ne.s32 %p17, %r2, 0;
bar.sync 0;
@%p17 bra $L__BB189_38;
setp.eq.s64 %p18, %rd2, 0;
mad.lo.s32 %r234, %r45, %r8, %r5;
mad.lo.s32 %r34, %r51, %r16, %r234;
shl.b32 %r235, %r3, 2;
mov.u32 %r236, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r35, %r236, %r235;
@%p18 bra $L__BB189_22;
mov.u32 %r238, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r239, %r238, %r235;
ld.shared.f32 %f54, [%r35];
add.ftz.f32 %f55, %f117, %f54;
ld.shared.f32 %f56, [%r239];
add.ftz.f32 %f57, %f116, %f56;
ld.shared.f32 %f58, [%r35+128];
add.ftz.f32 %f59, %f55, %f58;
ld.shared.f32 %f60, [%r239+128];
add.ftz.f32 %f61, %f57, %f60;
ld.shared.f32 %f62, [%r35+256];
add.ftz.f32 %f120, %f59, %f62;
ld.shared.f32 %f63, [%r239+256];
add.ftz.f32 %f116, %f61, %f63;
bra.uni $L__BB189_23;
$L__BB189_22:
ld.shared.f32 %f49, [%r35];
add.ftz.f32 %f50, %f117, %f49;
ld.shared.f32 %f51, [%r35+128];
add.ftz.f32 %f52, %f50, %f51;
ld.shared.f32 %f53, [%r35+256];
add.ftz.f32 %f120, %f52, %f53;
$L__BB189_23:
setp.eq.s64 %p19, %rd2, 0;
mov.b32 %r240, %f120;
shfl.sync.bfly.b32	%r241|%p20, %r240, 16, 31, -1;
mov.b32 %f64, %r241;
add.ftz.f32 %f65, %f120, %f64;
mov.b32 %r242, %f65;
shfl.sync.bfly.b32	%r243|%p21, %r242, 8, 31, -1;
mov.b32 %f66, %r243;
add.ftz.f32 %f67, %f65, %f66;
mov.b32 %r244, %f67;
shfl.sync.bfly.b32	%r245|%p22, %r244, 4, 31, -1;
mov.b32 %f68, %r245;
add.ftz.f32 %f69, %f67, %f68;
mov.b32 %r246, %f69;
shfl.sync.bfly.b32	%r247|%p23, %r246, 2, 31, -1;
mov.b32 %f70, %r247;
add.ftz.f32 %f71, %f69, %f70;
mov.b32 %r248, %f71;
shfl.sync.bfly.b32	%r249|%p24, %r248, 1, 31, -1;
mov.b32 %f72, %r249;
add.ftz.f32 %f21, %f71, %f72;
@%p19 bra $L__BB189_25;
mov.b32 %r250, %f116;
shfl.sync.bfly.b32	%r251|%p25, %r250, 16, 31, -1;
mov.b32 %f73, %r251;
add.ftz.f32 %f74, %f116, %f73;
mov.b32 %r252, %f74;
shfl.sync.bfly.b32	%r253|%p26, %r252, 8, 31, -1;
mov.b32 %f75, %r253;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r254, %f76;
shfl.sync.bfly.b32	%r255|%p27, %r254, 4, 31, -1;
mov.b32 %f77, %r255;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r256, %f78;
shfl.sync.bfly.b32	%r257|%p28, %r256, 2, 31, -1;
mov.b32 %f79, %r257;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r258, %f80;
shfl.sync.bfly.b32	%r259|%p29, %r258, 1, 31, -1;
mov.b32 %f81, %r259;
add.ftz.f32 %f116, %f80, %f81;
$L__BB189_25:
setp.ne.s32 %p30, %r3, 0;
@%p30 bra $L__BB189_38;
setp.eq.s64 %p31, %rd2, 0;
add.ftz.f32 %f122, %f113, %f21;
@%p31 bra $L__BB189_37;
add.ftz.f32 %f25, %f112, %f116;
setp.gt.s32 %p32, %r1, 2;
@%p32 bra $L__BB189_31;
setp.eq.s32 %p35, %r1, 1;
@%p35 bra $L__BB189_34;
setp.eq.s32 %p36, %r1, 2;
@%p36 bra $L__BB189_30;
bra.uni $L__BB189_36;
$L__BB189_30:
mul.ftz.f32 %f99, %f25, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f100, %f99;
add.ftz.f32 %f101, %f100, 0f3F800000;
div.approx.ftz.f32 %f102, %f25, %f101;
mul.ftz.f32 %f122, %f122, %f102;
bra.uni $L__BB189_37;
$L__BB189_31:
setp.eq.s32 %p33, %r1, 3;
@%p33 bra $L__BB189_35;
setp.eq.s32 %p34, %r1, 6;
@%p34 bra $L__BB189_33;
bra.uni $L__BB189_36;
$L__BB189_33:
min.ftz.f32 %f82, %f25, %f1;
min.ftz.f32 %f83, %f122, %f1;
neg.ftz.f32 %f84, %f1;
max.ftz.f32 %f85, %f83, %f84;
mul.ftz.f32 %f86, %f82, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f87, %f86;
add.ftz.f32 %f88, %f87, 0f3F800000;
div.approx.ftz.f32 %f89, %f82, %f88;
mul.ftz.f32 %f122, %f85, %f89;
bra.uni $L__BB189_37;
$L__BB189_34:
mul.ftz.f32 %f103, %f25, 0f3F000000;
mul.ftz.f32 %f104, %f25, 0f3F4C422A;
mul.ftz.f32 %f105, %f25, 0f3D372713;
fma.rn.ftz.f32 %f106, %f25, %f105, 0f3F800000;
mul.ftz.f32 %f107, %f104, %f106;
tanh.approx.f32 %f108, %f107;
add.ftz.f32 %f109, %f108, 0f3F800000;
mul.ftz.f32 %f110, %f103, %f109;
mul.ftz.f32 %f122, %f122, %f110;
bra.uni $L__BB189_37;
$L__BB189_35:
min.ftz.f32 %f90, %f25, 0f40E00000;
min.ftz.f32 %f91, %f122, 0f40E00000;
max.ftz.f32 %f92, %f91, 0fC0E00000;
mul.ftz.f32 %f93, %f90, 0fBFD9DB23;
mul.ftz.f32 %f94, %f93, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f95, %f94;
add.ftz.f32 %f96, %f95, 0f3F800000;
div.approx.ftz.f32 %f97, %f90, %f96;
add.ftz.f32 %f98, %f92, 0f3F800000;
mul.ftz.f32 %f122, %f98, %f97;
bra.uni $L__BB189_37;
$L__BB189_36:
mul.ftz.f32 %f122, %f122, %f25;
$L__BB189_37:
cvta.to.global.u64 %rd63, %rd6;
mul.wide.u32 %rd64, %r34, 4;
add.s64 %rd65, %rd63, %rd64;
st.global.f32 [%rd65], %f122;
$L__BB189_38:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .b32 %r<160>;
.reg .b32 %f<31>;
.reg .b64 %rd<40>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r24, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd11, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
cvta.to.global.u64 %rd1, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r40, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r40, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r39, 8;
mov.u32 %r6, %ctaid.y;
griddepcontrol.wait;
setp.ne.s64 %p1, %rd12, 0;
@%p1 bra $L__BB190_2;
mul.hi.u32 %r45, %r6, %r27;
add.s32 %r46, %r45, %r6;
shr.u32 %r156, %r46, %r28;
mov.u32 %r157, %r6;
bra.uni $L__BB190_3;
$L__BB190_2:
cvta.to.global.u64 %rd15, %rd12;
mul.wide.u32 %rd16, %r6, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.u32 %r156, [%rd17];
mul.hi.u32 %r41, %r6, %r23;
add.s32 %r42, %r41, %r6;
shr.u32 %r43, %r42, %r24;
mul.lo.s32 %r44, %r43, %r25;
sub.s32 %r157, %r6, %r44;
$L__BB190_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r47, %r12, %r33;
add.s32 %r48, %r47, %r12;
shr.u32 %r49, %r48, %r34;
mul.lo.s32 %r50, %r37, %r12;
cvt.u64.u32 %rd2, %r50;
mul.lo.s32 %r51, %r157, %r31;
cvt.u64.u32 %rd3, %r51;
mul.lo.s32 %r13, %r49, %r36;
mul.lo.s32 %r14, %r156, %r30;
shr.u32 %r159, %r3, 4;
setp.ge.u32 %p2, %r159, %r5;
mov.f32 %f30, 0f00000000;
@%p2 bra $L__BB190_6;
shl.b32 %r52, %r2, 1;
shr.u32 %r53, %r2, 1;
and.b32 %r54, %r53, 4;
shr.u32 %r55, %r2, 2;
and.b32 %r56, %r55, 1;
or.b32 %r57, %r54, %r56;
and.b32 %r58, %r2, 8;
and.b32 %r59, %r53, 3;
and.b32 %r16, %r53, 2;
and.b32 %r60, %r52, 6;
or.b32 %r61, %r60, %r58;
shl.b32 %r62, %r61, 1;
cvt.u64.u32 %rd18, %r57;
or.b32 %r63, %r58, %r59;
cvt.u64.u32 %rd19, %r63;
and.b32 %r64, %r2, 3;
mul.wide.u32 %rd4, %r64, 8;
shr.u32 %r65, %r3, 1;
cvt.u64.u32 %rd20, %r65;
and.b64 %rd21, %rd20, 4088;
add.s64 %rd22, %rd21, %rd3;
add.s64 %rd23, %rd22, %rd2;
add.s64 %rd24, %rd23, %rd18;
cvta.to.global.u64 %rd25, %rd11;
mad.lo.s64 %rd26, %rd24, 36, %rd25;
add.s64 %rd39, %rd26, 72;
add.s64 %rd27, %rd19, %rd1;
add.s64 %rd6, %rd27, 196;
add.s32 %r66, %r159, %r13;
add.s32 %r67, %r66, %r14;
mad.lo.s32 %r158, %r26, %r4, %r67;
mul.wide.u32 %rd28, %r62, 2;
or.b64 %rd7, %rd28, 128;
and.b32 %r68, %r2, 15;
mul.wide.u32 %rd29, %r68, 8;
or.b64 %rd8, %rd29, 4;
mov.f32 %f30, 0f00000000;
$L__BB190_5:
mul.wide.s32 %rd30, %r158, 210;
add.s64 %rd31, %rd6, %rd30;
add.s64 %rd32, %rd1, %rd30;
add.s64 %rd33, %rd32, %rd8;
ld.global.nc.u16 %rs2, [%rd33+-4];
cvt.u32.u16 %r103, %rs2;
ld.global.nc.u16 %rs3, [%rd33+-2];
cvt.u32.u16 %r104, %rs3;
shl.b32 %r105, %r104, 16;
or.b32 %r106, %r105, %r103;
add.s64 %rd34, %rd32, %rd7;
ld.global.nc.u16 %rs4, [%rd34];
cvt.u32.u16 %r107, %rs4;
ld.global.nc.u16 %rs5, [%rd34+2];
cvt.u32.u16 %r108, %rs5;
shl.b32 %r109, %r108, 16;
or.b32 %r110, %r109, %r107;
shr.s32 %r111, %r110, %r16;
ld.global.nc.u16 %rs6, [%rd33];
cvt.u32.u16 %r112, %rs6;
ld.global.nc.u16 %rs7, [%rd33+2];
cvt.u32.u16 %r113, %rs7;
shl.b32 %r114, %r113, 16;
or.b32 %r115, %r114, %r112;
ld.global.nc.u16 %rs8, [%rd34+4];
cvt.u32.u16 %r116, %rs8;
ld.global.nc.u16 %rs9, [%rd34+6];
cvt.u32.u16 %r117, %rs9;
shl.b32 %r118, %r117, 16;
or.b32 %r119, %r118, %r116;
shr.s32 %r120, %r119, %r16;
add.s64 %rd35, %rd39, %rd4;
ld.global.nc.u32 %r73, [%rd35+-68];
ld.global.nc.u32 %r81, [%rd35+-64];
ld.global.nc.u32 %r69, [%rd39+-72];
{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r89, [%rd35+4];
ld.global.nc.u32 %r97, [%rd35+8];
ld.global.nc.u32 %r70, [%rd39];
{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd32+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd31+-4];
cvt.s32.s8 %r121, %rs10;
and.b32 %r122, %r106, 252645135;
shl.b32 %r123, %r111, 4;
and.b32 %r124, %r123, 808464432;
or.b32 %r72, %r124, %r122;
mov.b32 %r90, 0;
dp4a.s32.s32 %r71, %r72, %r73, %r90;
mov.b32 %r100, -522133280;
dp4a.s32.s32 %r75, %r100, %r73, %r71;
and.b32 %r125, %r115, 252645135;
shl.b32 %r126, %r120, 4;
and.b32 %r127, %r126, 808464432;
or.b32 %r80, %r127, %r125;
dp4a.s32.s32 %r79, %r80, %r81, %r75;
dp4a.s32.s32 %r83, %r100, %r81, %r79;
mul.lo.s32 %r128, %r83, %r121;
cvt.rn.f32.s32 %f10, %r128;
ld.global.nc.u8 %rs11, [%rd31];
cvt.s32.s8 %r129, %rs11;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r130, %r106, 4;
and.b32 %r131, %r130, 252645135;
and.b32 %r132, %r111, 808464432;
or.b32 %r88, %r132, %r131;
dp4a.s32.s32 %r87, %r88, %r89, %r90;
dp4a.s32.s32 %r91, %r100, %r89, %r87;
shr.u32 %r133, %r115, 4;
and.b32 %r134, %r133, 252645135;
and.b32 %r135, %r120, 808464432;
or.b32 %r96, %r135, %r134;
dp4a.s32.s32 %r95, %r96, %r97, %r91;
dp4a.s32.s32 %r99, %r100, %r97, %r95;
mul.lo.s32 %r136, %r99, %r129;
cvt.rn.f32.s32 %f12, %r136;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f30, %f9, %f13, %f30;
add.s32 %r159, %r159, 8;
add.s64 %rd39, %rd39, 2304;
add.s32 %r158, %r158, 8;
setp.lt.u32 %p3, %r159, %r5;
@%p3 bra $L__BB190_5;
$L__BB190_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB190_8;
shl.b32 %r137, %r1, 7;
mov.u32 %r138, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r139, %r138, %r137;
shl.b32 %r140, %r2, 2;
add.s32 %r141, %r139, %r140;
st.shared.f32 [%r141+-128], %f30;
$L__BB190_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB190_11;
mad.lo.s32 %r142, %r32, %r6, %r4;
mad.lo.s32 %r22, %r38, %r12, %r142;
shl.b32 %r143, %r2, 2;
mov.u32 %r144, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r145, %r144, %r143;
ld.shared.f32 %f14, [%r145];
add.ftz.f32 %f15, %f30, %f14;
ld.shared.f32 %f16, [%r145+128];
add.ftz.f32 %f17, %f15, %f16;
ld.shared.f32 %f18, [%r145+256];
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r146, %f19;
shfl.sync.bfly.b32	%r147|%p6, %r146, 16, 31, -1;
mov.b32 %f20, %r147;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r148, %f21;
shfl.sync.bfly.b32	%r149|%p7, %r148, 8, 31, -1;
mov.b32 %f22, %r149;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r150, %f23;
shfl.sync.bfly.b32	%r151|%p8, %r150, 4, 31, -1;
mov.b32 %f24, %r151;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r152, %f25;
shfl.sync.bfly.b32	%r153|%p9, %r152, 2, 31, -1;
mov.b32 %f26, %r153;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r154, %f27;
shfl.sync.bfly.b32	%r155|%p10, %r154, 1, 31, -1;
mov.b32 %f28, %r155;
add.ftz.f32 %f4, %f27, %f28;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB190_11;
cvta.to.global.u64 %rd36, %rd13;
mul.wide.u32 %rd37, %r22, 4;
add.s64 %rd38, %rd36, %rd37;
st.global.f32 [%rd38], %f4;
$L__BB190_11:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<35>;
.reg .b16 %rs<45>;
.reg .b32 %r<217>;
.reg .b32 %f<132>;
.reg .b64 %rd<58>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate[384];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3];
ld.param.u64 %rd2, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+8];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+24];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r53, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
mov.u32 %r2, %tid.y;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r53, 8;
mov.u32 %r6, %ctaid.y;
setp.ne.s64 %p1, %rd16, 0;
@%p1 bra $L__BB72_2;
mul.hi.u32 %r58, %r6, %r41;
add.s32 %r59, %r58, %r6;
shr.u32 %r213, %r59, %r42;
mov.u32 %r212, %r6;
mov.u32 %r214, %r6;
bra.uni $L__BB72_3;
$L__BB72_2:
cvta.to.global.u64 %rd18, %rd16;
mul.wide.u32 %rd19, %r6, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r212, [%rd20];
mul.hi.u32 %r54, %r6, %r37;
add.s32 %r55, %r54, %r6;
shr.u32 %r56, %r55, %r38;
mul.lo.s32 %r57, %r56, %r39;
sub.s32 %r214, %r6, %r57;
mov.u32 %r213, %r212;
$L__BB72_3:
mov.u32 %r13, %ctaid.z;
mul.hi.u32 %r60, %r13, %r47;
add.s32 %r61, %r60, %r13;
shr.u32 %r14, %r61, %r48;
setp.eq.s64 %p2, %rd1, 0;
mov.f32 %f121, 0f00000000;
@%p2 bra $L__BB72_6;
or.b32 %r62, %r3, %r2;
setp.ne.s32 %p3, %r62, 0;
@%p3 bra $L__BB72_6;
mul.lo.s32 %r63, %r212, %r46;
cvt.u64.u32 %rd21, %r63;
mul.lo.s32 %r64, %r52, %r13;
cvt.u64.u32 %rd22, %r64;
add.s32 %r65, %r3, %r4;
cvt.u64.u32 %rd23, %r65;
add.s64 %rd24, %rd23, %rd22;
add.s64 %rd25, %rd24, %rd21;
cvta.to.global.u64 %rd26, %rd1;
shl.b64 %rd27, %rd25, 2;
add.s64 %rd28, %rd26, %rd27;
ld.global.f32 %f121, [%rd28];
$L__BB72_6:
setp.eq.s64 %p4, %rd3, 0;
setp.eq.s64 %p5, %rd2, 0;
or.pred %p6, %p4, %p5;
mov.f32 %f122, 0f00000000;
@%p6 bra $L__BB72_9;
or.b32 %r66, %r3, %r2;
setp.ne.s32 %p7, %r66, 0;
@%p7 bra $L__BB72_9;
mul.lo.s32 %r67, %r212, %r46;
cvt.u64.u32 %rd29, %r67;
mul.lo.s32 %r68, %r52, %r13;
cvt.u64.u32 %rd30, %r68;
add.s32 %r69, %r3, %r4;
cvt.u64.u32 %rd31, %r69;
add.s64 %rd32, %rd31, %rd30;
add.s64 %rd33, %rd32, %rd29;
cvta.to.global.u64 %rd34, %rd3;
shl.b64 %rd35, %rd33, 2;
add.s64 %rd36, %rd34, %rd35;
ld.global.f32 %f122, [%rd36];
$L__BB72_9:
mul.lo.s32 %r15, %r51, %r13;
mul.lo.s32 %r16, %r214, %r45;
mul.lo.s32 %r17, %r14, %r50;
mul.lo.s32 %r18, %r213, %r44;
shl.b32 %r70, %r2, 5;
add.s32 %r71, %r70, %r3;
shr.u32 %r216, %r71, 4;
setp.ge.u32 %p8, %r216, %r5;
mov.f32 %f126, 0f00000000;
mov.f32 %f125, %f126;
@%p8 bra $L__BB72_20;
shl.b32 %r72, %r3, 1;
and.b32 %r20, %r72, 30;
shr.u32 %r73, %r20, 3;
shl.b32 %r74, %r73, 1;
shl.b32 %r75, %r73, 5;
shl.b32 %r76, %r3, 2;
and.b32 %r77, %r76, 12;
or.b32 %r21, %r77, %r75;
cvt.u64.u32 %rd37, %r76;
and.b64 %rd38, %rd37, 12;
add.s64 %rd4, %rd38, 40;
cvt.u64.u32 %rd39, %r16;
cvt.u64.u32 %rd40, %r15;
add.s64 %rd41, %rd39, %rd40;
shl.b32 %r78, %r216, 3;
or.b32 %r79, %r78, %r74;
cvt.u64.u32 %rd42, %r79;
add.s64 %rd43, %rd41, %rd42;
cvta.to.global.u64 %rd44, %rd15;
mad.lo.s64 %rd57, %rd43, 36, %rd44;
add.s32 %r80, %r216, %r17;
add.s32 %r81, %r80, %r18;
mad.lo.s32 %r215, %r40, %r4, %r81;
mul.wide.u32 %rd6, %r73, 2;
cvta.to.global.u64 %rd7, %rd2;
cvta.to.global.u64 %rd8, %rd14;
mov.f32 %f125, 0f00000000;
mov.f32 %f126, %f125;
$L__BB72_11:
setp.gt.u32 %p9, %r20, 15;
cvt.u64.u32 %rd45, %r21;
mul.wide.s32 %rd10, %r215, 144;
add.s64 %rd11, %rd8, %rd10;
add.s64 %rd46, %rd11, %rd45;
ld.global.nc.u32 %r25, [%rd46+16];
ld.global.nc.u32 %r26, [%rd46+32];
@%p9 bra $L__BB72_13;
add.s64 %rd48, %rd11, %rd6;
ld.global.nc.u16 %rs23, [%rd48+4];
and.b16 %rs42, %rs23, 16191;
ld.global.nc.u16 %rs24, [%rd48+8];
and.b16 %rs41, %rs24, 16191;
bra.uni $L__BB72_14;
$L__BB72_13:
add.s64 %rd47, %rd11, %rd6;
ld.global.nc.u16 %rs13, [%rd47+8];
and.b16 %rs14, %rs13, 3855;
ld.global.nc.u16 %rs15, [%rd47];
shr.u16 %rs16, %rs15, 2;
and.b16 %rs17, %rs16, 12336;
or.b16 %rs42, %rs17, %rs14;
shr.u16 %rs18, %rs13, 4;
and.b16 %rs19, %rs18, 3855;
ld.global.nc.u16 %rs20, [%rd47+4];
shr.u16 %rs21, %rs20, 2;
and.b16 %rs22, %rs21, 12336;
or.b16 %rs41, %rs22, %rs19;
$L__BB72_14:
setp.eq.s64 %p10, %rd2, 0;
ld.global.nc.u32 %r82, [%rd57];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f35, low;}
add.s64 %rd49, %rd57, %rd4;
ld.global.nc.u32 %r27, [%rd49+-36];
ld.global.nc.u32 %r28, [%rd49+-20];
ld.global.nc.u32 %r83, [%rd57+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f36, low;}
ld.global.nc.u32 %r29, [%rd49];
ld.global.nc.u32 %r30, [%rd49+16];
and.b32 %r85, %r25, 252645135;
and.b32 %r89, %r26, 252645135;
mov.b32 %r111, 0;
dp4a.s32.s32 %r84, %r85, %r27, %r111;
dp4a.s32.s32 %r88, %r89, %r28, %r84;
mov.b32 %r113, 16843009;
dp4a.s32.s32 %r92, %r113, %r27, %r111;
dp4a.s32.s32 %r96, %r113, %r28, %r92;
shr.u16 %rs25, %rs42, 8;
cvt.u32.u16 %r118, %rs42;
and.b32 %r119, %r118, 255;
mul.lo.s32 %r120, %r88, %r119;
cvt.rn.f32.s32 %f39, %r120;
fma.rn.ftz.f32 %f40, %f35, %f39, 0f00000000;
shr.u16 %rs26, %rs41, 8;
cvt.u32.u16 %r121, %rs41;
and.b32 %r122, %r121, 255;
mul.lo.s32 %r123, %r96, %r122;
cvt.rn.f32.s32 %f41, %r123;
fma.rn.ftz.f32 %f42, %f35, %f41, 0f00000000;
shr.u32 %r124, %r25, 4;
and.b32 %r101, %r124, 252645135;
shr.u32 %r125, %r26, 4;
and.b32 %r105, %r125, 252645135;
dp4a.s32.s32 %r100, %r101, %r29, %r111;
dp4a.s32.s32 %r104, %r105, %r30, %r100;
dp4a.s32.s32 %r108, %r113, %r29, %r111;
dp4a.s32.s32 %r112, %r113, %r30, %r108;
cvt.u32.u16 %r126, %rs25;
mul.lo.s32 %r127, %r104, %r126;
cvt.rn.f32.s32 %f43, %r127;
fma.rn.ftz.f32 %f44, %f36, %f43, %f40;
cvt.u32.u16 %r128, %rs26;
mul.lo.s32 %r129, %r112, %r128;
cvt.rn.f32.s32 %f45, %r129;
fma.rn.ftz.f32 %f46, %f36, %f45, %f42;
ld.global.nc.u32 %r117, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f38, high;}
mul.ftz.f32 %f47, %f44, %f37;
mul.ftz.f32 %f48, %f46, %f38;
sub.ftz.f32 %f49, %f47, %f48;
add.ftz.f32 %f126, %f126, %f49;
@%p10 bra $L__BB72_19;
add.s64 %rd12, %rd7, %rd10;
setp.gt.u32 %p11, %r20, 15;
add.s64 %rd51, %rd12, %rd45;
ld.global.u32 %r31, [%rd51+16];
ld.global.u32 %r32, [%rd51+32];
@%p11 bra $L__BB72_17;
add.s64 %rd53, %rd12, %rd6;
ld.global.u16 %rs37, [%rd53+4];
and.b16 %rs43, %rs37, 16191;
ld.global.u16 %rs38, [%rd53+8];
and.b16 %rs44, %rs38, 16191;
bra.uni $L__BB72_18;
$L__BB72_17:
add.s64 %rd52, %rd12, %rd6;
ld.global.u16 %rs27, [%rd52+8];
and.b16 %rs28, %rs27, 3855;
ld.global.u16 %rs29, [%rd52];
shr.u16 %rs30, %rs29, 2;
and.b16 %rs31, %rs30, 12336;
or.b16 %rs43, %rs31, %rs28;
shr.u16 %rs32, %rs27, 4;
and.b16 %rs33, %rs32, 3855;
ld.global.u16 %rs34, [%rd52+4];
shr.u16 %rs35, %rs34, 2;
and.b16 %rs36, %rs35, 12336;
or.b16 %rs44, %rs36, %rs33;
$L__BB72_18:
and.b32 %r131, %r31, 252645135;
and.b32 %r135, %r32, 252645135;
mov.b32 %r157, 0;
dp4a.s32.s32 %r130, %r131, %r27, %r157;
dp4a.s32.s32 %r134, %r135, %r28, %r130;
mov.b32 %r159, 16843009;
dp4a.s32.s32 %r138, %r159, %r27, %r157;
dp4a.s32.s32 %r142, %r159, %r28, %r138;
shr.u16 %rs39, %rs43, 8;
cvt.u32.u16 %r164, %rs43;
and.b32 %r165, %r164, 255;
mul.lo.s32 %r166, %r134, %r165;
cvt.rn.f32.s32 %f52, %r166;
fma.rn.ftz.f32 %f53, %f35, %f52, 0f00000000;
shr.u16 %rs40, %rs44, 8;
cvt.u32.u16 %r167, %rs44;
and.b32 %r168, %r167, 255;
mul.lo.s32 %r169, %r142, %r168;
cvt.rn.f32.s32 %f54, %r169;
fma.rn.ftz.f32 %f55, %f35, %f54, 0f00000000;
shr.u32 %r170, %r31, 4;
and.b32 %r147, %r170, 252645135;
shr.u32 %r171, %r32, 4;
and.b32 %r151, %r171, 252645135;
dp4a.s32.s32 %r146, %r147, %r29, %r157;
dp4a.s32.s32 %r150, %r151, %r30, %r146;
dp4a.s32.s32 %r154, %r159, %r29, %r157;
dp4a.s32.s32 %r158, %r159, %r30, %r154;
cvt.u32.u16 %r172, %rs39;
mul.lo.s32 %r173, %r150, %r172;
cvt.rn.f32.s32 %f56, %r173;
fma.rn.ftz.f32 %f57, %f36, %f56, %f53;
cvt.u32.u16 %r174, %rs40;
mul.lo.s32 %r175, %r158, %r174;
cvt.rn.f32.s32 %f58, %r175;
fma.rn.ftz.f32 %f59, %f36, %f58, %f55;
ld.global.u32 %r163, [%rd12];
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f50, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f51, high;}
mul.ftz.f32 %f60, %f57, %f50;
mul.ftz.f32 %f61, %f59, %f51;
sub.ftz.f32 %f62, %f60, %f61;
add.ftz.f32 %f125, %f125, %f62;
$L__BB72_19:
add.s32 %r216, %r216, 8;
add.s64 %rd57, %rd57, 2304;
add.s32 %r215, %r215, 8;
setp.lt.u32 %p12, %r216, %r5;
@%p12 bra $L__BB72_11;
$L__BB72_20:
setp.eq.s32 %p13, %r2, 0;
@%p13 bra $L__BB72_23;
setp.eq.s64 %p14, %rd2, 0;
shl.b32 %r176, %r2, 7;
mov.u32 %r177, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r178, %r177, %r176;
shl.b32 %r179, %r3, 2;
add.s32 %r180, %r178, %r179;
st.shared.f32 [%r180+-128], %f126;
@%p14 bra $L__BB72_23;
mov.u32 %r182, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r183, %r182, %r176;
add.s32 %r185, %r183, %r179;
st.shared.f32 [%r185+-128], %f125;
$L__BB72_23:
setp.ne.s32 %p15, %r2, 0;
bar.sync 0;
@%p15 bra $L__BB72_39;
setp.eq.s64 %p16, %rd2, 0;
mad.lo.s32 %r186, %r46, %r6, %r4;
mad.lo.s32 %r35, %r52, %r13, %r186;
shl.b32 %r187, %r3, 2;
mov.u32 %r188, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r36, %r188, %r187;
@%p16 bra $L__BB72_26;
mov.u32 %r190, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r191, %r190, %r187;
ld.shared.f32 %f68, [%r36];
add.ftz.f32 %f69, %f126, %f68;
ld.shared.f32 %f70, [%r191];
add.ftz.f32 %f71, %f125, %f70;
ld.shared.f32 %f72, [%r36+128];
add.ftz.f32 %f73, %f69, %f72;
ld.shared.f32 %f74, [%r191+128];
add.ftz.f32 %f75, %f71, %f74;
ld.shared.f32 %f76, [%r36+256];
add.ftz.f32 %f129, %f73, %f76;
ld.shared.f32 %f77, [%r191+256];
add.ftz.f32 %f125, %f75, %f77;
bra.uni $L__BB72_27;
$L__BB72_26:
ld.shared.f32 %f63, [%r36];
add.ftz.f32 %f64, %f126, %f63;
ld.shared.f32 %f65, [%r36+128];
add.ftz.f32 %f66, %f64, %f65;
ld.shared.f32 %f67, [%r36+256];
add.ftz.f32 %f129, %f66, %f67;
$L__BB72_27:
setp.eq.s64 %p17, %rd2, 0;
mov.b32 %r192, %f129;
shfl.sync.bfly.b32	%r193|%p18, %r192, 16, 31, -1;
mov.b32 %f78, %r193;
add.ftz.f32 %f79, %f129, %f78;
mov.b32 %r194, %f79;
shfl.sync.bfly.b32	%r195|%p19, %r194, 8, 31, -1;
mov.b32 %f80, %r195;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r196, %f81;
shfl.sync.bfly.b32	%r197|%p20, %r196, 4, 31, -1;
mov.b32 %f82, %r197;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r198, %f83;
shfl.sync.bfly.b32	%r199|%p21, %r198, 2, 31, -1;
mov.b32 %f84, %r199;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r200, %f85;
shfl.sync.bfly.b32	%r201|%p22, %r200, 1, 31, -1;
mov.b32 %f86, %r201;
add.ftz.f32 %f19, %f85, %f86;
@%p17 bra $L__BB72_29;
mov.b32 %r202, %f125;
shfl.sync.bfly.b32	%r203|%p23, %r202, 16, 31, -1;
mov.b32 %f87, %r203;
add.ftz.f32 %f88, %f125, %f87;
mov.b32 %r204, %f88;
shfl.sync.bfly.b32	%r205|%p24, %r204, 8, 31, -1;
mov.b32 %f89, %r205;
add.ftz.f32 %f90, %f88, %f89;
mov.b32 %r206, %f90;
shfl.sync.bfly.b32	%r207|%p25, %r206, 4, 31, -1;
mov.b32 %f91, %r207;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r208, %f92;
shfl.sync.bfly.b32	%r209|%p26, %r208, 2, 31, -1;
mov.b32 %f93, %r209;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r210, %f94;
shfl.sync.bfly.b32	%r211|%p27, %r210, 1, 31, -1;
mov.b32 %f95, %r211;
add.ftz.f32 %f125, %f94, %f95;
$L__BB72_29:
setp.ne.s32 %p28, %r3, 0;
@%p28 bra $L__BB72_39;
setp.eq.s64 %p29, %rd1, 0;
setp.eq.s64 %p30, %rd2, 0;
add.ftz.f32 %f96, %f121, %f19;
selp.f32 %f131, %f19, %f96, %p29;
@%p30 bra $L__BB72_38;
setp.ne.s64 %p31, %rd3, 0;
add.ftz.f32 %f97, %f122, %f125;
selp.f32 %f23, %f97, %f125, %p31;
setp.eq.s32 %p32, %r1, 1;
@%p32 bra $L__BB72_35;
setp.eq.s32 %p33, %r1, 3;
@%p33 bra $L__BB72_36;
setp.ne.s32 %p34, %r1, 2;
@%p34 bra $L__BB72_37;
mul.ftz.f32 %f107, %f23, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f108, %f107;
add.ftz.f32 %f109, %f108, 0f3F800000;
div.approx.ftz.f32 %f110, %f23, %f109;
mul.ftz.f32 %f131, %f131, %f110;
bra.uni $L__BB72_38;
$L__BB72_35:
mul.ftz.f32 %f111, %f23, 0f3F000000;
mul.ftz.f32 %f112, %f23, 0f3F4C422A;
mul.ftz.f32 %f113, %f23, 0f3D372713;
fma.rn.ftz.f32 %f114, %f23, %f113, 0f3F800000;
mul.ftz.f32 %f115, %f112, %f114;
tanh.approx.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
mul.ftz.f32 %f118, %f111, %f117;
mul.ftz.f32 %f131, %f131, %f118;
bra.uni $L__BB72_38;
$L__BB72_36:
min.ftz.f32 %f98, %f23, 0f40E00000;
min.ftz.f32 %f99, %f131, 0f40E00000;
max.ftz.f32 %f100, %f99, 0fC0E00000;
mul.ftz.f32 %f101, %f98, 0fBFD9DB23;
mul.ftz.f32 %f102, %f101, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f98, %f104;
add.ftz.f32 %f106, %f100, 0f3F800000;
mul.ftz.f32 %f131, %f106, %f105;
bra.uni $L__BB72_38;
$L__BB72_37:
mul.ftz.f32 %f131, %f131, %f23;
$L__BB72_38:
cvta.to.global.u64 %rd54, %rd17;
mul.wide.u32 %rd55, %r35, 4;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f131;
$L__BB72_39:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<17>;
.reg .b16 %rs<67>;
.reg .b32 %r<246>;
.reg .b32 %f<76>;
.reg .b64 %rd<51>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
cvta.to.global.u64 %rd1, %rd18;
cvta.to.global.u64 %rd2, %rd17;
mov.u32 %r1, %tid.y;
mov.u32 %r2, %tid.x;
mov.u32 %r3, %ctaid.x;
shr.u32 %r4, %r52, 8;
mov.u32 %r5, %ctaid.y;
setp.ne.s64 %p1, %rd15, 0;
@%p1 bra $L__BB73_2;
mul.hi.u32 %r57, %r5, %r40;
add.s32 %r58, %r57, %r5;
shr.u32 %r241, %r58, %r41;
mov.u32 %r242, %r5;
bra.uni $L__BB73_3;
$L__BB73_2:
cvta.to.global.u64 %rd19, %rd15;
mul.wide.u32 %rd20, %r5, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.u32 %r241, [%rd21];
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r55, %r54, %r37;
mul.lo.s32 %r56, %r55, %r38;
sub.s32 %r242, %r5, %r56;
$L__BB73_3:
mov.u32 %r11, %ctaid.z;
mul.hi.u32 %r59, %r11, %r46;
add.s32 %r60, %r59, %r11;
shr.u32 %r61, %r60, %r47;
mul.lo.s32 %r62, %r50, %r11;
cvt.u64.u32 %rd3, %r62;
mul.lo.s32 %r63, %r242, %r44;
cvt.u64.u32 %rd4, %r63;
mul.lo.s32 %r12, %r61, %r49;
mul.lo.s32 %r13, %r241, %r43;
mul.lo.s32 %r14, %r39, %r3;
shl.b32 %r64, %r1, 5;
add.s32 %r65, %r64, %r2;
shr.u32 %r245, %r65, 4;
setp.ge.u32 %p2, %r245, %r4;
mov.f32 %f75, 0f00000000;
@%p2 bra $L__BB73_18;
shl.b32 %r66, %r2, 1;
and.b32 %r16, %r66, 30;
shr.u32 %r17, %r16, 3;
shl.b32 %r18, %r17, 1;
shl.b32 %r67, %r17, 5;
shl.b32 %r68, %r2, 2;
and.b32 %r69, %r68, 12;
or.b32 %r19, %r69, %r67;
and.b32 %r20, %r2, 3;
not.b32 %r70, %r245;
add.s32 %r21, %r4, %r70;
and.b32 %r71, %r21, 8;
setp.ne.s32 %p3, %r71, 0;
mov.f32 %f75, 0f00000000;
@%p3 bra $L__BB73_9;
setp.lt.u32 %p4, %r16, 16;
cvt.u64.u32 %rd22, %r19;
add.s32 %r72, %r12, %r14;
add.s32 %r73, %r72, %r13;
add.s32 %r74, %r73, %r245;
mul.wide.s32 %rd23, %r74, 144;
add.s64 %rd5, %rd2, %rd23;
add.s64 %rd24, %rd5, %rd22;
ld.global.nc.u32 %r22, [%rd24+16];
ld.global.nc.u32 %r23, [%rd24+32];
@%p4 bra $L__BB73_7;
mul.wide.u32 %rd25, %r17, 2;
add.s64 %rd26, %rd5, %rd25;
ld.global.nc.u16 %rs19, [%rd26+8];
and.b16 %rs20, %rs19, 3855;
ld.global.nc.u16 %rs21, [%rd26];
shr.u16 %rs22, %rs21, 2;
and.b16 %rs23, %rs22, 12336;
or.b16 %rs62, %rs23, %rs20;
shr.u16 %rs24, %rs19, 4;
and.b16 %rs25, %rs24, 3855;
ld.global.nc.u16 %rs26, [%rd26+4];
shr.u16 %rs27, %rs26, 2;
and.b16 %rs28, %rs27, 12336;
or.b16 %rs61, %rs28, %rs25;
bra.uni $L__BB73_8;
$L__BB73_7:
mul.wide.u32 %rd27, %r17, 2;
add.s64 %rd28, %rd5, %rd27;
ld.global.nc.u16 %rs29, [%rd28+4];
and.b16 %rs62, %rs29, 16191;
ld.global.nc.u16 %rs30, [%rd28+8];
and.b16 %rs61, %rs30, 16191;
$L__BB73_8:
cvt.u64.u32 %rd29, %r18;
add.s64 %rd30, %rd4, %rd3;
shl.b32 %r111, %r245, 3;
cvt.u64.u32 %rd31, %r111;
add.s64 %rd32, %rd30, %rd31;
add.s64 %rd33, %rd32, %rd29;
mad.lo.s64 %rd34, %rd33, 36, %rd1;
ld.global.nc.u32 %r75, [%rd34];
{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f12, low;}
mul.wide.u32 %rd35, %r20, 4;
add.s64 %rd36, %rd34, %rd35;
ld.global.nc.u32 %r79, [%rd36+4];
ld.global.nc.u32 %r83, [%rd36+20];
ld.global.nc.u32 %r76, [%rd34+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f13, low;}
ld.global.nc.u32 %r95, [%rd36+40];
ld.global.nc.u32 %r99, [%rd36+56];
and.b32 %r78, %r22, 252645135;
and.b32 %r82, %r23, 252645135;
mov.b32 %r104, 0;
dp4a.s32.s32 %r77, %r78, %r79, %r104;
dp4a.s32.s32 %r81, %r82, %r83, %r77;
mov.b32 %r106, 16843009;
dp4a.s32.s32 %r85, %r106, %r79, %r104;
)PTX"
R"PTX(dp4a.s32.s32 %r89, %r106, %r83, %r85;
shr.u16 %rs31, %rs62, 8;
cvt.u32.u16 %r112, %rs62;
and.b32 %r113, %r112, 255;
mul.lo.s32 %r114, %r81, %r113;
cvt.rn.f32.s32 %f16, %r114;
fma.rn.ftz.f32 %f17, %f12, %f16, 0f00000000;
shr.u16 %rs32, %rs61, 8;
cvt.u32.u16 %r115, %rs61;
and.b32 %r116, %r115, 255;
mul.lo.s32 %r117, %r89, %r116;
cvt.rn.f32.s32 %f18, %r117;
fma.rn.ftz.f32 %f19, %f12, %f18, 0f00000000;
shr.u32 %r118, %r22, 4;
and.b32 %r94, %r118, 252645135;
shr.u32 %r119, %r23, 4;
and.b32 %r98, %r119, 252645135;
dp4a.s32.s32 %r93, %r94, %r95, %r104;
dp4a.s32.s32 %r97, %r98, %r99, %r93;
dp4a.s32.s32 %r101, %r106, %r95, %r104;
dp4a.s32.s32 %r105, %r106, %r99, %r101;
cvt.u32.u16 %r120, %rs31;
mul.lo.s32 %r121, %r97, %r120;
cvt.rn.f32.s32 %f20, %r121;
fma.rn.ftz.f32 %f21, %f13, %f20, %f17;
cvt.u32.u16 %r122, %rs32;
mul.lo.s32 %r123, %r105, %r122;
cvt.rn.f32.s32 %f22, %r123;
fma.rn.ftz.f32 %f23, %f13, %f22, %f19;
ld.global.nc.u32 %r110, [%rd5];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f14, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f15, high;}
mul.ftz.f32 %f24, %f21, %f14;
mul.ftz.f32 %f25, %f23, %f15;
sub.ftz.f32 %f26, %f24, %f25;
add.ftz.f32 %f75, %f26, 0f00000000;
add.s32 %r245, %r245, 8;
$L__BB73_9:
setp.lt.u32 %p5, %r21, 8;
@%p5 bra $L__BB73_18;
cvt.u64.u32 %rd37, %r18;
mul.wide.u32 %rd38, %r20, 4;
add.s64 %rd6, %rd38, 2308;
mul.wide.u32 %rd39, %r245, 8;
or.b64 %rd40, %rd39, %rd37;
add.s64 %rd41, %rd40, %rd4;
add.s64 %rd42, %rd41, %rd3;
mad.lo.s64 %rd43, %rd42, 36, %rd1;
add.s64 %rd50, %rd43, 2304;
add.s64 %rd44, %rd37, %rd2;
add.s64 %rd8, %rd44, 1160;
add.s32 %r124, %r245, %r12;
add.s32 %r125, %r124, %r13;
add.s32 %r244, %r125, %r14;
$L__BB73_11:
setp.gt.u32 %p6, %r16, 15;
cvt.u64.u32 %rd45, %r19;
mul.wide.s32 %rd46, %r244, 144;
add.s64 %rd10, %rd8, %rd46;
add.s64 %rd11, %rd2, %rd46;
add.s64 %rd12, %rd11, %rd45;
ld.global.nc.u32 %r29, [%rd12+16];
ld.global.nc.u32 %r30, [%rd12+32];
@%p6 bra $L__BB73_13;
ld.global.nc.u16 %rs43, [%rd10+-1156];
and.b16 %rs64, %rs43, 16191;
ld.global.nc.u16 %rs44, [%rd10+-1152];
and.b16 %rs63, %rs44, 16191;
bra.uni $L__BB73_14;
$L__BB73_13:
ld.global.nc.u16 %rs33, [%rd10+-1152];
and.b16 %rs34, %rs33, 3855;
ld.global.nc.u16 %rs35, [%rd10+-1160];
shr.u16 %rs36, %rs35, 2;
and.b16 %rs37, %rs36, 12336;
or.b16 %rs64, %rs37, %rs34;
shr.u16 %rs38, %rs33, 4;
and.b16 %rs39, %rs38, 3855;
ld.global.nc.u16 %rs40, [%rd10+-1156];
shr.u16 %rs41, %rs40, 2;
and.b16 %rs42, %rs41, 12336;
or.b16 %rs63, %rs42, %rs39;
$L__BB73_14:
setp.lt.u32 %p7, %r16, 16;
ld.global.nc.u32 %r126, [%rd50+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f27, low;}
add.s64 %rd13, %rd50, %rd6;
ld.global.nc.u32 %r130, [%rd13+-4608];
ld.global.nc.u32 %r134, [%rd13+-4592];
ld.global.nc.u32 %r127, [%rd50+-2268];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f28, low;}
ld.global.nc.u32 %r146, [%rd13+-4572];
ld.global.nc.u32 %r150, [%rd13+-4556];
and.b32 %r129, %r29, 252645135;
and.b32 %r133, %r30, 252645135;
mov.b32 %r155, 0;
dp4a.s32.s32 %r128, %r129, %r130, %r155;
dp4a.s32.s32 %r132, %r133, %r134, %r128;
mov.b32 %r157, 16843009;
dp4a.s32.s32 %r136, %r157, %r130, %r155;
dp4a.s32.s32 %r140, %r157, %r134, %r136;
shr.u16 %rs45, %rs64, 8;
cvt.u32.u16 %r162, %rs64;
and.b32 %r163, %r162, 255;
mul.lo.s32 %r164, %r132, %r163;
cvt.rn.f32.s32 %f31, %r164;
fma.rn.ftz.f32 %f32, %f27, %f31, 0f00000000;
shr.u16 %rs46, %rs63, 8;
cvt.u32.u16 %r165, %rs63;
and.b32 %r166, %r165, 255;
mul.lo.s32 %r167, %r140, %r166;
cvt.rn.f32.s32 %f33, %r167;
fma.rn.ftz.f32 %f34, %f27, %f33, 0f00000000;
shr.u32 %r168, %r29, 4;
and.b32 %r145, %r168, 252645135;
shr.u32 %r169, %r30, 4;
and.b32 %r149, %r169, 252645135;
dp4a.s32.s32 %r144, %r145, %r146, %r155;
dp4a.s32.s32 %r148, %r149, %r150, %r144;
dp4a.s32.s32 %r152, %r157, %r146, %r155;
dp4a.s32.s32 %r156, %r157, %r150, %r152;
cvt.u32.u16 %r170, %rs45;
mul.lo.s32 %r171, %r148, %r170;
cvt.rn.f32.s32 %f35, %r171;
fma.rn.ftz.f32 %f36, %f28, %f35, %f32;
cvt.u32.u16 %r172, %rs46;
mul.lo.s32 %r173, %r156, %r172;
cvt.rn.f32.s32 %f37, %r173;
fma.rn.ftz.f32 %f38, %f28, %f37, %f34;
ld.global.nc.u32 %r161, [%rd11];
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f30, high;}
mul.ftz.f32 %f39, %f36, %f29;
mul.ftz.f32 %f40, %f38, %f30;
sub.ftz.f32 %f41, %f39, %f40;
add.ftz.f32 %f5, %f75, %f41;
ld.global.nc.u32 %r31, [%rd12+1168];
ld.global.nc.u32 %r32, [%rd12+1184];
@%p7 bra $L__BB73_16;
ld.global.nc.u16 %rs47, [%rd10];
and.b16 %rs48, %rs47, 3855;
ld.global.nc.u16 %rs49, [%rd10+-8];
shr.u16 %rs50, %rs49, 2;
and.b16 %rs51, %rs50, 12336;
or.b16 %rs66, %rs51, %rs48;
shr.u16 %rs52, %rs47, 4;
and.b16 %rs53, %rs52, 3855;
ld.global.nc.u16 %rs54, [%rd10+-4];
shr.u16 %rs55, %rs54, 2;
and.b16 %rs56, %rs55, 12336;
or.b16 %rs65, %rs56, %rs53;
bra.uni $L__BB73_17;
$L__BB73_16:
ld.global.nc.u16 %rs57, [%rd10+-4];
and.b16 %rs66, %rs57, 16191;
ld.global.nc.u16 %rs58, [%rd10];
and.b16 %rs65, %rs58, 16191;
$L__BB73_17:
ld.global.nc.u32 %r174, [%rd50];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f42, low;}
ld.global.nc.u32 %r178, [%rd13+-2304];
ld.global.nc.u32 %r182, [%rd13+-2288];
ld.global.nc.u32 %r175, [%rd50+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f43, low;}
ld.global.nc.u32 %r194, [%rd13+-2268];
ld.global.nc.u32 %r198, [%rd13+-2252];
and.b32 %r177, %r31, 252645135;
and.b32 %r181, %r32, 252645135;
mov.b32 %r203, 0;
dp4a.s32.s32 %r176, %r177, %r178, %r203;
dp4a.s32.s32 %r180, %r181, %r182, %r176;
mov.b32 %r205, 16843009;
dp4a.s32.s32 %r184, %r205, %r178, %r203;
dp4a.s32.s32 %r188, %r205, %r182, %r184;
shr.u16 %rs59, %rs66, 8;
cvt.u32.u16 %r210, %rs66;
and.b32 %r211, %r210, 255;
mul.lo.s32 %r212, %r180, %r211;
cvt.rn.f32.s32 %f46, %r212;
fma.rn.ftz.f32 %f47, %f42, %f46, 0f00000000;
shr.u16 %rs60, %rs65, 8;
cvt.u32.u16 %r213, %rs65;
and.b32 %r214, %r213, 255;
mul.lo.s32 %r215, %r188, %r214;
cvt.rn.f32.s32 %f48, %r215;
fma.rn.ftz.f32 %f49, %f42, %f48, 0f00000000;
shr.u32 %r216, %r31, 4;
and.b32 %r193, %r216, 252645135;
shr.u32 %r217, %r32, 4;
and.b32 %r197, %r217, 252645135;
dp4a.s32.s32 %r192, %r193, %r194, %r203;
dp4a.s32.s32 %r196, %r197, %r198, %r192;
dp4a.s32.s32 %r200, %r205, %r194, %r203;
dp4a.s32.s32 %r204, %r205, %r198, %r200;
cvt.u32.u16 %r218, %rs59;
mul.lo.s32 %r219, %r196, %r218;
cvt.rn.f32.s32 %f50, %r219;
fma.rn.ftz.f32 %f51, %f43, %f50, %f47;
cvt.u32.u16 %r220, %rs60;
mul.lo.s32 %r221, %r204, %r220;
cvt.rn.f32.s32 %f52, %r221;
fma.rn.ftz.f32 %f53, %f43, %f52, %f49;
ld.global.nc.u32 %r209, [%rd11+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f44, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f45, high;}
mul.ftz.f32 %f54, %f51, %f44;
mul.ftz.f32 %f55, %f53, %f45;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f75, %f5, %f56;
add.s32 %r245, %r245, 16;
add.s64 %rd50, %rd50, 4608;
add.s32 %r244, %r244, 16;
setp.lt.u32 %p8, %r245, %r4;
@%p8 bra $L__BB73_11;
$L__BB73_18:
setp.eq.s32 %p9, %r1, 0;
@%p9 bra $L__BB73_20;
shl.b32 %r222, %r1, 7;
mov.u32 %r223, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r224, %r223, %r222;
shl.b32 %r225, %r2, 2;
add.s32 %r226, %r224, %r225;
st.shared.f32 [%r226+-128], %f75;
$L__BB73_20:
setp.ne.s32 %p10, %r1, 0;
bar.sync 0;
@%p10 bra $L__BB73_23;
mad.lo.s32 %r227, %r45, %r5, %r3;
mad.lo.s32 %r35, %r51, %r11, %r227;
shl.b32 %r228, %r2, 2;
mov.u32 %r229, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r230, %r229, %r228;
ld.shared.f32 %f57, [%r230];
add.ftz.f32 %f58, %f75, %f57;
ld.shared.f32 %f59, [%r230+128];
add.ftz.f32 %f60, %f58, %f59;
ld.shared.f32 %f61, [%r230+256];
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r231, %f62;
shfl.sync.bfly.b32	%r232|%p11, %r231, 16, 31, -1;
mov.b32 %f63, %r232;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r233, %f64;
shfl.sync.bfly.b32	%r234|%p12, %r233, 8, 31, -1;
mov.b32 %f65, %r234;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r235, %f66;
shfl.sync.bfly.b32	%r236|%p13, %r235, 4, 31, -1;
mov.b32 %f67, %r236;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r237, %f68;
shfl.sync.bfly.b32	%r238|%p14, %r237, 2, 31, -1;
mov.b32 %f69, %r238;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r239, %f70;
shfl.sync.bfly.b32	%r240|%p15, %r239, 1, 31, -1;
mov.b32 %f71, %r240;
add.ftz.f32 %f8, %f70, %f71;
setp.ne.s32 %p16, %r2, 0;
@%p16 bra $L__BB73_23;
cvta.to.global.u64 %rd47, %rd16;
mul.wide.u32 %rd48, %r35, 4;
add.s64 %rd49, %rd47, %rd48;
st.global.f32 [%rd49], %f8;
$L__BB73_23:
ret;
}
)PTX"
