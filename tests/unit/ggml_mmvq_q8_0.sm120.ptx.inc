R"PTX(.version 9.0
.target sm_120
.address_size 64


.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .b32 %r<177>;
.reg .b32 %f<56>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
cvta.to.global.u64 %rd1, %rd16;
cvta.to.global.u64 %rd2, %rd15;
mov.u32 %r1, %tid.y;
shl.b32 %r51, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r51, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r50, 5;
mov.u32 %r6, %ctaid.y;
setp.ne.s64 %p1, %rd13, 0;
@%p1 bra $L__BB37_2;
mul.hi.u32 %r56, %r6, %r38;
add.s32 %r57, %r56, %r6;
shr.u32 %r169, %r57, %r39;
mov.u32 %r170, %r6;
bra.uni $L__BB37_3;
$L__BB37_2:
cvta.to.global.u64 %rd17, %rd13;
mul.wide.u32 %rd18, %r6, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r169, [%rd19];
mul.hi.u32 %r52, %r6, %r34;
add.s32 %r53, %r52, %r6;
shr.u32 %r54, %r53, %r35;
mul.lo.s32 %r55, %r54, %r36;
sub.s32 %r170, %r6, %r55;
$L__BB37_3:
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
@%p2 bra $L__BB37_10;
not.b32 %r63, %r174;
add.s32 %r17, %r5, %r63;
and.b32 %r64, %r17, 96;
setp.eq.s32 %p3, %r64, 96;
mov.f32 %f55, 0f00000000;
@%p3 bra $L__BB37_7;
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
$L__BB37_6:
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
ld.global.nc.u32 %r74, [%rd28+-4];
ld.global.nc.u16 %rs6, [%rd27+2];
cvt.u32.u16 %r83, %rs6;
ld.global.nc.u16 %rs7, [%rd27+4];
cvt.u32.u16 %r84, %rs7;
shl.b32 %r85, %r84, 16;
or.b32 %r77, %r85, %r83;
ld.global.nc.u32 %r78, [%rd28];
ld.global.nc.u16 %rs1, [%rd26+-4];
{ cvt.f32.f16 %f13, %rs1;}
ld.global.nc.u32 %r71, [%rd42+-8];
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
@%p4 bra $L__BB37_6;
$L__BB37_7:
setp.lt.u32 %p5, %r17, 96;
@%p5 bra $L__BB37_10;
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
$L__BB37_9:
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
ld.global.nc.u32 %r93, [%rd38+4];
ld.global.nc.u16 %rs22, [%rd32+-2172];
cvt.u32.u16 %r129, %rs22;
ld.global.nc.u16 %rs23, [%rd32+-2170];
cvt.u32.u16 %r130, %rs23;
shl.b32 %r131, %r130, 16;
or.b32 %r96, %r131, %r129;
ld.global.nc.u32 %r97, [%rd38+8];
ld.global.nc.u16 %rs8, [%rd33+-2176];
{ cvt.f32.f16 %f17, %rs8;}
ld.global.nc.u32 %r90, [%rd36];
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
ld.global.nc.u32 %r102, [%rd38+1156];
ld.global.nc.u16 %rs26, [%rd32+-1084];
cvt.u32.u16 %r135, %rs26;
ld.global.nc.u16 %rs27, [%rd32+-1082];
cvt.u32.u16 %r136, %rs27;
shl.b32 %r137, %r136, 16;
or.b32 %r105, %r137, %r135;
ld.global.nc.u32 %r106, [%rd38+1160];
ld.global.nc.u16 %rs11, [%rd33+-1088];
{ cvt.f32.f16 %f19, %rs11;}
ld.global.nc.u32 %r99, [%rd36+1152];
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
ld.global.nc.u32 %r111, [%rd38+2308];
ld.global.nc.u16 %rs30, [%rd32+4];
cvt.u32.u16 %r141, %rs30;
ld.global.nc.u16 %rs31, [%rd32+6];
cvt.u32.u16 %r142, %rs31;
shl.b32 %r143, %r142, 16;
or.b32 %r114, %r143, %r141;
ld.global.nc.u32 %r115, [%rd38+2312];
ld.global.nc.u16 %rs14, [%rd33];
{ cvt.f32.f16 %f21, %rs14;}
ld.global.nc.u32 %r108, [%rd36+2304];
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
ld.global.nc.u32 %r120, [%rd38+3460];
ld.global.nc.u16 %rs34, [%rd32+1092];
cvt.u32.u16 %r147, %rs34;
ld.global.nc.u16 %rs35, [%rd32+1094];
cvt.u32.u16 %r148, %rs35;
shl.b32 %r149, %r148, 16;
or.b32 %r123, %r149, %r147;
ld.global.nc.u32 %r124, [%rd38+3464];
ld.global.nc.u16 %rs17, [%rd33+1088];
{ cvt.f32.f16 %f23, %rs17;}
ld.global.nc.u32 %r117, [%rd36+3456];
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
@%p6 bra $L__BB37_9;
$L__BB37_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB37_12;
shl.b32 %r150, %r1, 7;
mov.u32 %r151, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r152, %r151, %r150;
shl.b32 %r153, %r2, 2;
add.s32 %r154, %r152, %r153;
st.shared.f32 [%r154+-128], %f55;
$L__BB37_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB37_15;
mad.lo.s32 %r155, %r43, %r6, %r4;
mad.lo.s32 %r33, %r49, %r12, %r155;
shl.b32 %r156, %r2, 2;
mov.u32 %r157, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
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
@%p14 bra $L__BB37_15;
cvta.to.global.u64 %rd39, %rd14;
mul.wide.u32 %rd40, %r33, 4;
add.s64 %rd41, %rd39, %rd40;
st.global.f32 [%rd41], %f8;
$L__BB37_15:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_8,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14[12],
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16,
.param .u32 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<37>;
.reg .b16 %rs<25>;
.reg .b32 %r<212>;
.reg .b32 %f<144>;
.reg .b64 %rd<66>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate[384];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u64 %rd3, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3];
ld.param.u64 %rd6, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+16];
ld.param.u32 %r1, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+24];
ld.param.u64 %rd4, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+8];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r53, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
cvta.to.global.u64 %rd1, %rd20;
cvta.to.global.u64 %rd2, %rd19;
cvta.to.global.u64 %rd5, %rd4;
mov.u32 %r2, %tid.y;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r53, 5;
mov.u32 %r6, %ctaid.y;
setp.ne.s64 %p1, %rd17, 0;
@%p1 bra $L__BB36_2;
mul.hi.u32 %r58, %r6, %r41;
add.s32 %r59, %r58, %r6;
shr.u32 %r207, %r59, %r42;
mov.u32 %r206, %r6;
mov.u32 %r208, %r6;
bra.uni $L__BB36_3;
$L__BB36_2:
cvta.to.global.u64 %rd21, %rd17;
mul.wide.u32 %rd22, %r6, 4;
add.s64 %rd23, %rd21, %rd22;
ld.global.nc.u32 %r206, [%rd23];
mul.hi.u32 %r54, %r6, %r37;
add.s32 %r55, %r54, %r6;
shr.u32 %r56, %r55, %r38;
mul.lo.s32 %r57, %r56, %r39;
sub.s32 %r208, %r6, %r57;
mov.u32 %r207, %r206;
$L__BB36_3:
mov.u32 %r13, %ctaid.z;
mul.hi.u32 %r60, %r13, %r47;
add.s32 %r61, %r60, %r13;
shr.u32 %r14, %r61, %r48;
setp.eq.s64 %p2, %rd3, 0;
mov.f32 %f127, 0f00000000;
@%p2 bra $L__BB36_6;
or.b32 %r62, %r3, %r2;
setp.ne.s32 %p3, %r62, 0;
@%p3 bra $L__BB36_6;
mul.lo.s32 %r63, %r206, %r46;
cvt.u64.u32 %rd24, %r63;
mul.lo.s32 %r64, %r52, %r13;
cvt.u64.u32 %rd25, %r64;
add.s32 %r65, %r3, %r4;
cvt.u64.u32 %rd26, %r65;
add.s64 %rd27, %rd26, %rd25;
add.s64 %rd28, %rd27, %rd24;
cvta.to.global.u64 %rd29, %rd3;
shl.b64 %rd30, %rd28, 2;
add.s64 %rd31, %rd29, %rd30;
ld.global.f32 %f127, [%rd31];
$L__BB36_6:
setp.eq.s64 %p4, %rd6, 0;
setp.eq.s64 %p5, %rd4, 0;
or.pred %p6, %p4, %p5;
mov.f32 %f128, 0f00000000;
@%p6 bra $L__BB36_9;
or.b32 %r66, %r3, %r2;
setp.ne.s32 %p7, %r66, 0;
@%p7 bra $L__BB36_9;
mul.lo.s32 %r67, %r206, %r46;
cvt.u64.u32 %rd32, %r67;
mul.lo.s32 %r68, %r52, %r13;
cvt.u64.u32 %rd33, %r68;
add.s32 %r69, %r3, %r4;
cvt.u64.u32 %rd34, %r69;
add.s64 %rd35, %rd34, %rd33;
add.s64 %rd36, %rd35, %rd32;
cvta.to.global.u64 %rd37, %rd6;
shl.b64 %rd38, %rd36, 2;
add.s64 %rd39, %rd37, %rd38;
ld.global.f32 %f128, [%rd39];
$L__BB36_9:
mul.lo.s32 %r70, %r51, %r13;
cvt.u64.u32 %rd7, %r70;
mul.lo.s32 %r71, %r208, %r45;
cvt.u64.u32 %rd8, %r71;
mul.lo.s32 %r15, %r14, %r50;
mul.lo.s32 %r16, %r207, %r44;
mul.lo.s32 %r17, %r40, %r4;
shl.b32 %r72, %r2, 5;
add.s32 %r73, %r72, %r3;
shr.u32 %r211, %r73, 2;
setp.ge.u32 %p8, %r211, %r5;
mov.f32 %f138, 0f00000000;
mov.f32 %f136, %f138;
@%p8 bra $L__BB36_21;
not.b32 %r74, %r211;
add.s32 %r19, %r5, %r74;
and.b32 %r75, %r19, 32;
setp.ne.s32 %p9, %r75, 0;
mov.f32 %f136, 0f00000000;
mov.f32 %f138, %f136;
@%p9 bra $L__BB36_14;
setp.eq.s64 %p10, %rd4, 0;
cvt.u64.u32 %rd40, %r211;
add.s64 %rd41, %rd8, %rd7;
add.s64 %rd42, %rd41, %rd40;
mad.lo.s64 %rd43, %rd42, 36, %rd1;
add.s32 %r85, %r15, %r17;
add.s32 %r86, %r85, %r16;
add.s32 %r20, %r86, %r211;
mul.wide.s32 %rd44, %r20, 34;
add.s64 %rd45, %rd2, %rd44;
shl.b32 %r87, %r3, 2;
and.b32 %r21, %r87, 12;
mul.wide.u32 %rd46, %r21, 2;
add.s64 %rd47, %rd45, %rd46;
ld.global.nc.u16 %rs4, [%rd47+2];
cvt.u32.u16 %r88, %rs4;
ld.global.nc.u16 %rs5, [%rd47+4];
cvt.u32.u16 %r89, %rs5;
shl.b32 %r90, %r89, 16;
or.b32 %r78, %r90, %r88;
shl.b32 %r91, %r3, 3;
cvt.u64.u32 %rd48, %r91;
and.b64 %rd49, %rd48, 24;
add.s64 %rd50, %rd43, %rd49;
ld.global.nc.u32 %r22, [%rd50+4];
ld.global.nc.u16 %rs6, [%rd47+6];
cvt.u32.u16 %r92, %rs6;
ld.global.nc.u16 %rs7, [%rd47+8];
cvt.u32.u16 %r93, %rs7;
shl.b32 %r94, %r93, 16;
or.b32 %r82, %r94, %r92;
ld.global.nc.u32 %r23, [%rd50+8];
ld.global.nc.u16 %rs1, [%rd45];
{ cvt.f32.f16 %f47, %rs1;}
ld.global.nc.u32 %r76, [%rd43];
{.reg .f16 low,high;
mov.b32 {low,high}, %r76;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f48, %rs2;}
mov.b32 %r80, 0;
dp4a.s32.s32 %r77, %r78, %r22, %r80;
dp4a.s32.s32 %r81, %r82, %r23, %r77;
mul.ftz.f32 %f50, %f47, %f48;
cvt.rn.f32.s32 %f51, %r81;
fma.rn.ftz.f32 %f138, %f50, %f51, 0f00000000;
mov.f32 %f136, 0f00000000;
@%p10 bra $L__BB36_13;
add.s64 %rd52, %rd5, %rd44;
add.s64 %rd54, %rd52, %rd46;
ld.global.u16 %r103, [%rd54+2];
ld.global.u16 %r104, [%rd54+4];
shl.b32 %r105, %r104, 16;
or.b32 %r96, %r105, %r103;
ld.global.u16 %r106, [%rd54+6];
ld.global.u16 %r107, [%rd54+8];
shl.b32 %r108, %r107, 16;
or.b32 %r100, %r108, %r106;
ld.global.u16 %rs8, [%rd52];
{ cvt.f32.f16 %f52, %rs8;}
mov.b32 %r98, 0;
dp4a.s32.s32 %r95, %r96, %r22, %r98;
dp4a.s32.s32 %r99, %r100, %r23, %r95;
mul.ftz.f32 %f53, %f52, %f48;
cvt.rn.f32.s32 %f54, %r99;
fma.rn.ftz.f32 %f136, %f53, %f54, 0f00000000;
$L__BB36_13:
add.s32 %r211, %r211, 32;
$L__BB36_14:
setp.lt.u32 %p11, %r19, 32;
@%p11 bra $L__BB36_21;
and.b32 %r109, %r3, 3;
mul.wide.u32 %rd9, %r109, 8;
cvt.u64.u32 %rd55, %r211;
add.s64 %rd56, %rd55, %rd8;
add.s64 %rd57, %rd56, %rd7;
mad.lo.s64 %rd58, %rd57, 36, %rd1;
add.s64 %rd65, %rd58, 1152;
add.s32 %r110, %r211, %r15;
add.s32 %r111, %r110, %r16;
add.s32 %r210, %r111, %r17;
$L__BB36_16:
setp.eq.s64 %p12, %rd4, 0;
mul.wide.s32 %rd59, %r210, 34;
add.s64 %rd12, %rd2, %rd59;
add.s64 %rd13, %rd5, %rd59;
add.s64 %rd14, %rd12, %rd9;
ld.global.nc.u16 %rs12, [%rd14+2];
cvt.u32.u16 %r121, %rs12;
ld.global.nc.u16 %rs13, [%rd14+4];
cvt.u32.u16 %r122, %rs13;
shl.b32 %r123, %r122, 16;
or.b32 %r114, %r123, %r121;
add.s64 %rd15, %rd65, %rd9;
ld.global.nc.u32 %r29, [%rd15+-1148];
ld.global.nc.u16 %rs14, [%rd14+6];
cvt.u32.u16 %r124, %rs14;
ld.global.nc.u16 %rs15, [%rd14+8];
cvt.u32.u16 %r125, %rs15;
shl.b32 %r126, %r125, 16;
or.b32 %r118, %r126, %r124;
ld.global.nc.u32 %r30, [%rd15+-1144];
ld.global.nc.u16 %rs9, [%rd12];
{ cvt.f32.f16 %f55, %rs9;}
ld.global.nc.u32 %r112, [%rd65+-1152];
{.reg .f16 low,high;
mov.b32 {low,high}, %r112;
mov.b16 %rs10, low;}
{ cvt.f32.f16 %f56, %rs10;}
mov.b32 %r116, 0;
dp4a.s32.s32 %r113, %r114, %r29, %r116;
dp4a.s32.s32 %r117, %r118, %r30, %r113;
mul.ftz.f32 %f57, %f55, %f56;
cvt.rn.f32.s32 %f58, %r117;
fma.rn.ftz.f32 %f16, %f57, %f58, %f138;
@%p12 bra $L__BB36_18;
add.s64 %rd60, %rd13, %rd9;
ld.global.u16 %r135, [%rd60+2];
ld.global.u16 %r136, [%rd60+4];
shl.b32 %r137, %r136, 16;
or.b32 %r128, %r137, %r135;
ld.global.u16 %r138, [%rd60+6];
ld.global.u16 %r139, [%rd60+8];
shl.b32 %r140, %r139, 16;
or.b32 %r132, %r140, %r138;
ld.global.u16 %rs16, [%rd13];
{ cvt.f32.f16 %f59, %rs16;}
mov.b32 %r130, 0;
dp4a.s32.s32 %r127, %r128, %r29, %r130;
dp4a.s32.s32 %r131, %r132, %r30, %r127;
mul.ftz.f32 %f60, %f59, %f56;
cvt.rn.f32.s32 %f61, %r131;
fma.rn.ftz.f32 %f136, %f60, %f61, %f136;
$L__BB36_18:
setp.eq.s64 %p13, %rd4, 0;
ld.global.nc.u16 %rs20, [%rd14+1090];
cvt.u32.u16 %r150, %rs20;
ld.global.nc.u16 %rs21, [%rd14+1092];
cvt.u32.u16 %r151, %rs21;
shl.b32 %r152, %r151, 16;
or.b32 %r143, %r152, %r150;
ld.global.nc.u32 %r31, [%rd15+4];
ld.global.nc.u16 %rs22, [%rd14+1094];
cvt.u32.u16 %r153, %rs22;
ld.global.nc.u16 %rs23, [%rd14+1096];
cvt.u32.u16 %r154, %rs23;
shl.b32 %r155, %r154, 16;
or.b32 %r147, %r155, %r153;
ld.global.nc.u32 %r32, [%rd15+8];
ld.global.nc.u16 %rs17, [%rd12+1088];
{ cvt.f32.f16 %f62, %rs17;}
ld.global.nc.u32 %r141, [%rd65];
{.reg .f16 low,high;
mov.b32 {low,high}, %r141;
mov.b16 %rs18, low;}
{ cvt.f32.f16 %f63, %rs18;}
mov.b32 %r145, 0;
dp4a.s32.s32 %r142, %r143, %r31, %r145;
dp4a.s32.s32 %r146, %r147, %r32, %r142;
mul.ftz.f32 %f64, %f62, %f63;
cvt.rn.f32.s32 %f65, %r146;
fma.rn.ftz.f32 %f138, %f64, %f65, %f16;
@%p13 bra $L__BB36_20;
add.s64 %rd61, %rd13, %rd9;
ld.global.u16 %r164, [%rd61+1090];
ld.global.u16 %r165, [%rd61+1092];
shl.b32 %r166, %r165, 16;
or.b32 %r157, %r166, %r164;
ld.global.u16 %r167, [%rd61+1094];
ld.global.u16 %r168, [%rd61+1096];
shl.b32 %r169, %r168, 16;
or.b32 %r161, %r169, %r167;
ld.global.u16 %rs24, [%rd13+1088];
{ cvt.f32.f16 %f66, %rs24;}
mov.b32 %r159, 0;
dp4a.s32.s32 %r156, %r157, %r31, %r159;
dp4a.s32.s32 %r160, %r161, %r32, %r156;
mul.ftz.f32 %f67, %f66, %f63;
cvt.rn.f32.s32 %f68, %r160;
fma.rn.ftz.f32 %f136, %f67, %f68, %f136;
$L__BB36_20:
add.s32 %r211, %r211, 64;
add.s64 %rd65, %rd65, 2304;
add.s32 %r210, %r210, 64;
setp.lt.u32 %p14, %r211, %r5;
@%p14 bra $L__BB36_16;
$L__BB36_21:
setp.eq.s32 %p15, %r2, 0;
@%p15 bra $L__BB36_24;
setp.eq.s64 %p16, %rd4, 0;
shl.b32 %r170, %r2, 7;
mov.u32 %r171, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r172, %r171, %r170;
shl.b32 %r173, %r3, 2;
add.s32 %r174, %r172, %r173;
st.shared.f32 [%r174+-128], %f138;
@%p16 bra $L__BB36_24;
mov.u32 %r176, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r177, %r176, %r170;
add.s32 %r179, %r177, %r173;
st.shared.f32 [%r179+-128], %f136;
$L__BB36_24:
setp.ne.s32 %p17, %r2, 0;
bar.sync 0;
@%p17 bra $L__BB36_40;
setp.eq.s64 %p18, %rd4, 0;
mad.lo.s32 %r180, %r46, %r6, %r4;
mad.lo.s32 %r35, %r52, %r13, %r180;
shl.b32 %r181, %r3, 2;
mov.u32 %r182, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r36, %r182, %r181;
@%p18 bra $L__BB36_27;
mov.u32 %r184, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r185, %r184, %r181;
ld.shared.f32 %f74, [%r36];
add.ftz.f32 %f75, %f138, %f74;
ld.shared.f32 %f76, [%r185];
add.ftz.f32 %f77, %f136, %f76;
ld.shared.f32 %f78, [%r36+128];
add.ftz.f32 %f79, %f75, %f78;
ld.shared.f32 %f80, [%r185+128];
add.ftz.f32 %f81, %f77, %f80;
ld.shared.f32 %f82, [%r36+256];
add.ftz.f32 %f141, %f79, %f82;
ld.shared.f32 %f83, [%r185+256];
add.ftz.f32 %f136, %f81, %f83;
bra.uni $L__BB36_28;
$L__BB36_27:
ld.shared.f32 %f69, [%r36];
add.ftz.f32 %f70, %f138, %f69;
ld.shared.f32 %f71, [%r36+128];
add.ftz.f32 %f72, %f70, %f71;
ld.shared.f32 %f73, [%r36+256];
add.ftz.f32 %f141, %f72, %f73;
$L__BB36_28:
setp.eq.s64 %p19, %rd4, 0;
mov.b32 %r186, %f141;
shfl.sync.bfly.b32	%r187|%p20, %r186, 16, 31, -1;
mov.b32 %f84, %r187;
add.ftz.f32 %f85, %f141, %f84;
mov.b32 %r188, %f85;
shfl.sync.bfly.b32	%r189|%p21, %r188, 8, 31, -1;
mov.b32 %f86, %r189;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r190, %f87;
shfl.sync.bfly.b32	%r191|%p22, %r190, 4, 31, -1;
mov.b32 %f88, %r191;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r192, %f89;
shfl.sync.bfly.b32	%r193|%p23, %r192, 2, 31, -1;
mov.b32 %f90, %r193;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r194, %f91;
shfl.sync.bfly.b32	%r195|%p24, %r194, 1, 31, -1;
mov.b32 %f92, %r195;
add.ftz.f32 %f30, %f91, %f92;
@%p19 bra $L__BB36_30;
mov.b32 %r196, %f136;
shfl.sync.bfly.b32	%r197|%p25, %r196, 16, 31, -1;
mov.b32 %f93, %r197;
add.ftz.f32 %f94, %f136, %f93;
mov.b32 %r198, %f94;
shfl.sync.bfly.b32	%r199|%p26, %r198, 8, 31, -1;
mov.b32 %f95, %r199;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r200, %f96;
shfl.sync.bfly.b32	%r201|%p27, %r200, 4, 31, -1;
mov.b32 %f97, %r201;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r202, %f98;
shfl.sync.bfly.b32	%r203|%p28, %r202, 2, 31, -1;
mov.b32 %f99, %r203;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r204, %f100;
shfl.sync.bfly.b32	%r205|%p29, %r204, 1, 31, -1;
mov.b32 %f101, %r205;
add.ftz.f32 %f136, %f100, %f101;
$L__BB36_30:
setp.ne.s32 %p30, %r3, 0;
@%p30 bra $L__BB36_40;
setp.eq.s64 %p31, %rd3, 0;
setp.eq.s64 %p32, %rd4, 0;
add.ftz.f32 %f102, %f127, %f30;
selp.f32 %f143, %f30, %f102, %p31;
@%p32 bra $L__BB36_39;
setp.ne.s64 %p33, %rd6, 0;
add.ftz.f32 %f103, %f128, %f136;
selp.f32 %f34, %f103, %f136, %p33;
setp.eq.s32 %p34, %r1, 1;
@%p34 bra $L__BB36_36;
setp.eq.s32 %p35, %r1, 3;
@%p35 bra $L__BB36_37;
setp.ne.s32 %p36, %r1, 2;
@%p36 bra $L__BB36_38;
mul.ftz.f32 %f113, %f34, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f34, %f115;
mul.ftz.f32 %f143, %f143, %f116;
bra.uni $L__BB36_39;
$L__BB36_36:
mul.ftz.f32 %f117, %f34, 0f3F000000;
mul.ftz.f32 %f118, %f34, 0f3F4C422A;
mul.ftz.f32 %f119, %f34, 0f3D372713;
fma.rn.ftz.f32 %f120, %f34, %f119, 0f3F800000;
mul.ftz.f32 %f121, %f118, %f120;
tanh.approx.f32 %f122, %f121;
add.ftz.f32 %f123, %f122, 0f3F800000;
mul.ftz.f32 %f124, %f117, %f123;
mul.ftz.f32 %f143, %f143, %f124;
bra.uni $L__BB36_39;
$L__BB36_37:
min.ftz.f32 %f104, %f34, 0f40E00000;
min.ftz.f32 %f105, %f143, 0f40E00000;
max.ftz.f32 %f106, %f105, 0fC0E00000;
mul.ftz.f32 %f107, %f104, 0fBFD9DB23;
mul.ftz.f32 %f108, %f107, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f109, %f108;
add.ftz.f32 %f110, %f109, 0f3F800000;
div.approx.ftz.f32 %f111, %f104, %f110;
add.ftz.f32 %f112, %f106, 0f3F800000;
mul.ftz.f32 %f143, %f112, %f111;
bra.uni $L__BB36_39;
$L__BB36_38:
mul.ftz.f32 %f143, %f143, %f34;
$L__BB36_39:
cvta.to.global.u64 %rd62, %rd18;
mul.wide.u32 %rd63, %r35, 4;
add.s64 %rd64, %rd62, %rd63;
st.global.f32 [%rd64], %f143;
$L__BB36_40:
ret;
}
)PTX"
