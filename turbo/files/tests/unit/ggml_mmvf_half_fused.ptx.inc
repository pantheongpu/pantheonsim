R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<35>;
.reg .b16 %rs<9>;
.reg .f32 %f<199>;
.reg .b32 %r<135>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p3, %rd47, 0;
@%p3 bra $L__BB144_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r125, [%rd56];
rem.s32 %r126, %r2, %r27;
bra.uni $L__BB144_3;

$L__BB144_2:
mul.hi.u32 %r42, %r2, %r30;
add.s32 %r43, %r42, %r2;
shr.u32 %r125, %r43, %r31;
mov.u32 %r126, %r2;

$L__BB144_3:
mov.u32 %r44, %ctaid.z;
mul.hi.u32 %r45, %r44, %r36;
add.s32 %r46, %r45, %r44;
shr.u32 %r47, %r46, %r37;
mul.wide.s32 %rd5, %r47, %r39;
mul.lo.s32 %r48, %r125, %r33;
cvt.s64.s32 %rd6, %r48;
mul.lo.s32 %r49, %r1, %r28;
cvt.s64.s32 %rd7, %r49;
add.s64 %rd57, %rd6, %rd7;
add.s64 %rd58, %rd57, %rd5;
cvt.s64.s32 %rd8, %r44;
cvt.s64.s32 %rd9, %r40;
mul.lo.s32 %r50, %r126, %r34;
cvt.s64.s32 %rd10, %r50;
mul.wide.s32 %rd11, %r41, %r44;
cvta.to.global.u64 %rd59, %rd49;
setp.ne.s64 %p4, %rd49, 0;
selp.b64 %rd60, %rd59, 0, %p4;
setp.ne.s64 %p1, %rd50, 0;
and.pred %p2, %p1, %p4;
shl.b64 %rd61, %rd58, 1;
add.s64 %rd62, %rd60, %rd61;
selp.b64 %rd12, %rd62, 0, %p4;
mov.u32 %r8, %tid.x;
setp.ge.s32 %p5, %r8, %r26;
mov.f32 %f193, 0f00000000;
mov.f32 %f194, %f193;
@%p5 bra $L__BB144_17;

not.b32 %r51, %r8;
add.s32 %r9, %r51, %r26;
shr.u32 %r52, %r9, 5;
add.s32 %r53, %r52, 1;
and.b32 %r128, %r53, 3;
@%p4 bra $L__BB144_11;
bra.uni $L__BB144_5;

$L__BB144_11:
setp.eq.s32 %p11, %r128, 0;
mov.f32 %f194, 0f00000000;
mov.u32 %r133, %r8;
mov.f32 %f193, %f194;
@%p11 bra $L__BB144_14;

mul.wide.s32 %rd83, %r8, 2;
mul.lo.s64 %rd84, %rd8, %rd9;
add.s64 %rd85, %rd83, %rd84;
add.s64 %rd86, %rd85, %rd10;
shl.b64 %rd87, %rd86, 2;
add.s64 %rd132, %rd1, %rd87;
mul.wide.s32 %rd88, %r8, 4;
add.s64 %rd131, %rd12, %rd88;
add.s64 %rd89, %rd83, %rd5;
add.s64 %rd90, %rd89, %rd6;
add.s64 %rd91, %rd90, %rd7;
shl.b64 %rd92, %rd91, 1;
add.s64 %rd130, %rd2, %rd92;
mov.f32 %f194, 0f00000000;
mov.u32 %r133, %r8;

$L__BB144_13:
.pragma "nounroll";
ld.global.nc.u32 %r64, [%rd130];

{.reg .f16 low,high;
mov.b32 {low,high},%r64;
cvt.f32.f16 %f82, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r64;
cvt.f32.f16 %f83, high;}


ld.global.nc.u32 %r66, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r66;
cvt.f32.f16 %f84, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r66;
cvt.f32.f16 %f85, high;}


ld.global.nc.v2.f32 {%f86, %f87}, [%rd132];
fma.rn.ftz.f32 %f90, %f82, %f86, %f193;
fma.rn.ftz.f32 %f193, %f83, %f87, %f90;
fma.rn.ftz.f32 %f91, %f84, %f86, %f194;
fma.rn.ftz.f32 %f194, %f85, %f87, %f91;
add.s32 %r133, %r133, 32;
add.s64 %rd132, %rd132, 256;
add.s64 %rd131, %rd131, 128;
add.s64 %rd130, %rd130, 128;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p12, %r128, 0;
@%p12 bra $L__BB144_13;

$L__BB144_14:
setp.lt.u32 %p13, %r9, 96;
@%p13 bra $L__BB144_17;

mul.wide.s32 %rd93, %r133, 2;
add.s64 %rd94, %rd7, %rd6;
add.s64 %rd95, %rd94, %rd5;
add.s64 %rd96, %rd95, %rd93;
shl.b64 %rd97, %rd96, 1;
add.s64 %rd98, %rd2, %rd97;
add.s64 %rd135, %rd98, 256;
mul.wide.s32 %rd99, %r133, 4;
add.s64 %rd100, %rd12, %rd99;
add.s64 %rd134, %rd100, 256;
mul.lo.s64 %rd101, %rd8, %rd9;
add.s64 %rd102, %rd10, %rd101;
add.s64 %rd103, %rd102, %rd93;
shl.b64 %rd104, %rd103, 2;
add.s64 %rd105, %rd1, %rd104;
add.s64 %rd133, %rd105, 512;

$L__BB144_16:
ld.global.nc.u32 %r68, [%rd135+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f92, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f93, high;}


ld.global.nc.u32 %r70, [%rd134+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f94, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f95, high;}


ld.global.nc.v2.f32 {%f108, %f109}, [%rd133+-512];
fma.rn.ftz.f32 %f112, %f92, %f108, %f193;
fma.rn.ftz.f32 %f113, %f93, %f109, %f112;
fma.rn.ftz.f32 %f114, %f94, %f108, %f194;
fma.rn.ftz.f32 %f115, %f95, %f109, %f114;
ld.global.nc.u32 %r72, [%rd135+-128];

{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r74, [%rd134+-128];

{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f116, %f117}, [%rd133+-256];
fma.rn.ftz.f32 %f120, %f96, %f116, %f113;
fma.rn.ftz.f32 %f121, %f97, %f117, %f120;
fma.rn.ftz.f32 %f122, %f98, %f116, %f115;
fma.rn.ftz.f32 %f123, %f99, %f117, %f122;
ld.global.nc.u32 %r76, [%rd135];

{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r78, [%rd134];

{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f124, %f125}, [%rd133];
fma.rn.ftz.f32 %f128, %f100, %f124, %f121;
fma.rn.ftz.f32 %f129, %f101, %f125, %f128;
fma.rn.ftz.f32 %f130, %f102, %f124, %f123;
fma.rn.ftz.f32 %f131, %f103, %f125, %f130;
ld.global.nc.u32 %r80, [%rd135+128];

{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r82, [%rd134+128];

{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f132, %f133}, [%rd133+256];
fma.rn.ftz.f32 %f136, %f104, %f132, %f129;
fma.rn.ftz.f32 %f193, %f105, %f133, %f136;
fma.rn.ftz.f32 %f137, %f106, %f132, %f131;
fma.rn.ftz.f32 %f194, %f107, %f133, %f137;
add.s64 %rd135, %rd135, 512;
add.s64 %rd134, %rd134, 512;
add.s64 %rd133, %rd133, 1024;
add.s32 %r133, %r133, 128;
setp.lt.s32 %p14, %r133, %r26;
@%p14 bra $L__BB144_16;
bra.uni $L__BB144_17;

$L__BB144_5:
setp.eq.s32 %p7, %r128, 0;
mov.f32 %f194, 0f00000000;
mov.u32 %r129, %r8;
mov.f32 %f193, %f194;
@%p7 bra $L__BB144_8;

mul.wide.s32 %rd63, %r8, 2;
mul.lo.s64 %rd64, %rd8, %rd9;
add.s64 %rd65, %rd63, %rd64;
add.s64 %rd66, %rd65, %rd10;
shl.b64 %rd67, %rd66, 2;
add.s64 %rd127, %rd1, %rd67;
add.s64 %rd68, %rd63, %rd5;
add.s64 %rd69, %rd68, %rd6;
add.s64 %rd70, %rd69, %rd7;
shl.b64 %rd71, %rd70, 1;
add.s64 %rd126, %rd2, %rd71;
mov.f32 %f193, 0f00000000;
mov.u32 %r129, %r8;

$L__BB144_7:
.pragma "nounroll";
ld.global.nc.u32 %r54, [%rd126];

{.reg .f16 low,high;
mov.b32 {low,high},%r54;
cvt.f32.f16 %f37, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r54;
cvt.f32.f16 %f38, high;}


ld.global.nc.v2.f32 {%f39, %f40}, [%rd127];
fma.rn.ftz.f32 %f43, %f37, %f39, %f193;
fma.rn.ftz.f32 %f193, %f38, %f40, %f43;
add.s32 %r129, %r129, 32;
add.s64 %rd127, %rd127, 256;
add.s64 %rd126, %rd126, 128;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p8, %r128, 0;
@%p8 bra $L__BB144_7;

$L__BB144_8:
setp.lt.u32 %p9, %r9, 96;
@%p9 bra $L__BB144_17;

mul.wide.s32 %rd72, %r129, 2;
add.s64 %rd73, %rd7, %rd6;
add.s64 %rd74, %rd73, %rd5;
add.s64 %rd75, %rd74, %rd72;
shl.b64 %rd76, %rd75, 1;
add.s64 %rd77, %rd2, %rd76;
add.s64 %rd129, %rd77, 256;
mul.lo.s64 %rd78, %rd8, %rd9;
add.s64 %rd79, %rd10, %rd78;
add.s64 %rd80, %rd79, %rd72;
shl.b64 %rd81, %rd80, 2;
add.s64 %rd82, %rd1, %rd81;
add.s64 %rd128, %rd82, 512;

$L__BB144_10:
ld.global.nc.u32 %r56, [%rd129+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r56;
cvt.f32.f16 %f45, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r56;
cvt.f32.f16 %f46, high;}


ld.global.nc.v2.f32 {%f54, %f55}, [%rd128+-512];
fma.rn.ftz.f32 %f58, %f45, %f54, %f193;
fma.rn.ftz.f32 %f59, %f46, %f55, %f58;
ld.global.nc.u32 %r58, [%rd129+-128];

{.reg .f16 low,high;
mov.b32 {low,high},%r58;
cvt.f32.f16 %f47, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r58;
cvt.f32.f16 %f48, high;}


ld.global.nc.v2.f32 {%f60, %f61}, [%rd128+-256];
fma.rn.ftz.f32 %f64, %f47, %f60, %f59;
fma.rn.ftz.f32 %f65, %f48, %f61, %f64;
ld.global.nc.u32 %r60, [%rd129];

{.reg .f16 low,high;
mov.b32 {low,high},%r60;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r60;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f66, %f67}, [%rd128];
fma.rn.ftz.f32 %f70, %f49, %f66, %f65;
fma.rn.ftz.f32 %f71, %f50, %f67, %f70;
ld.global.nc.u32 %r62, [%rd129+128];

{.reg .f16 low,high;
mov.b32 {low,high},%r62;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r62;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f72, %f73}, [%rd128+256];
fma.rn.ftz.f32 %f76, %f51, %f72, %f71;
fma.rn.ftz.f32 %f193, %f52, %f73, %f76;
add.s64 %rd129, %rd129, 512;
add.s64 %rd128, %rd128, 1024;
add.s32 %r129, %r129, 128;
setp.lt.s32 %p10, %r129, %r26;
@%p10 bra $L__BB144_10;

$L__BB144_17:
cvta.to.global.u64 %rd106, %rd50;
selp.b64 %rd43, %rd106, 0, %p1;
mov.b32 %r84, %f193;
mov.u32 %r85, 31;
mov.u32 %r86, 16;
mov.u32 %r87, -1;
shfl.sync.bfly.b32 %r88|%p15, %r84, %r86, %r85, %r87;
mov.b32 %f138, %r88;
add.ftz.f32 %f139, %f193, %f138;
mov.b32 %r89, %f139;
mov.u32 %r90, 8;
shfl.sync.bfly.b32 %r91|%p16, %r89, %r90, %r85, %r87;
mov.b32 %f140, %r91;
add.ftz.f32 %f141, %f139, %f140;
mov.b32 %r92, %f141;
mov.u32 %r93, 4;
shfl.sync.bfly.b32 %r94|%p17, %r92, %r93, %r85, %r87;
mov.b32 %f142, %r94;
add.ftz.f32 %f143, %f141, %f142;
mov.b32 %r95, %f143;
mov.u32 %r96, 2;
shfl.sync.bfly.b32 %r97|%p18, %r95, %r96, %r85, %r87;
mov.b32 %f144, %r97;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r98, %f145;
mov.u32 %r99, 1;
shfl.sync.bfly.b32 %r100|%p19, %r98, %r99, %r85, %r87;
mov.b32 %f146, %r100;
add.ftz.f32 %f198, %f145, %f146;
setp.eq.s64 %p20, %rd49, 0;
@%p20 bra $L__BB144_19;

mov.b32 %r101, %f194;
shfl.sync.bfly.b32 %r105|%p21, %r101, %r86, %r85, %r87;
mov.b32 %f147, %r105;
add.ftz.f32 %f148, %f194, %f147;
mov.b32 %r106, %f148;
shfl.sync.bfly.b32 %r108|%p22, %r106, %r90, %r85, %r87;
mov.b32 %f149, %r108;
add.ftz.f32 %f150, %f148, %f149;
mov.b32 %r109, %f150;
shfl.sync.bfly.b32 %r111|%p23, %r109, %r93, %r85, %r87;
mov.b32 %f151, %r111;
add.ftz.f32 %f152, %f150, %f151;
mov.b32 %r112, %f152;
shfl.sync.bfly.b32 %r114|%p24, %r112, %r96, %r85, %r87;
mov.b32 %f153, %r114;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r115, %f154;
shfl.sync.bfly.b32 %r117|%p25, %r115, %r99, %r85, %r87;
mov.b32 %f155, %r117;
add.ftz.f32 %f194, %f154, %f155;

$L__BB144_19:
setp.gt.s32 %p26, %r8, 0;
@%p26 bra $L__BB144_32;

selp.b32 %r118, %r2, %r125, %p3;
mul.lo.s32 %r119, %r118, %r35;
cvt.s64.s32 %rd107, %r119;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p28, %rd48, 0;
@%p28 bra $L__BB144_22;

setp.ne.s64 %p29, %rd48, 0;
mad.lo.s32 %r120, %r8, %r29, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p29;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p29;
mul.wide.s32 %rd113, %r120, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f156, [%rd114];
add.ftz.f32 %f198, %f198, %f156;

$L__BB144_22:
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd43, %rd115;
selp.b64 %rd46, %rd116, %rd43, %p2;
@%p20 bra $L__BB144_31;

not.pred %p31, %p2;
@%p31 bra $L__BB144_25;

mad.lo.s32 %r121, %r8, %r29, %r1;
mul.wide.s32 %rd117, %r121, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f157, [%rd118];
add.ftz.f32 %f194, %f194, %f157;

$L__BB144_25:
setp.eq.s32 %p32, %r25, 1;
@%p32 bra $L__BB144_30;

setp.eq.s32 %p33, %r25, 2;
@%p33 bra $L__BB144_29;

setp.ne.s32 %p34, %r25, 3;
@%p34 bra $L__BB144_31;

mov.f32 %f158, 0f40E00000;
min.ftz.f32 %f159, %f194, %f158;
min.ftz.f32 %f160, %f198, %f158;
mov.f32 %f161, 0fC0E00000;
max.ftz.f32 %f162, %f160, %f161;
mul.ftz.f32 %f163, %f159, 0f3FD9DB23;
mul.ftz.f32 %f164, %f163, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f165, %f164;
add.ftz.f32 %f166, %f165, 0f3F800000;
div.approx.ftz.f32 %f167, %f159, %f166;
add.ftz.f32 %f168, %f162, 0f3F800000;
mul.ftz.f32 %f198, %f168, %f167;
bra.uni $L__BB144_31;

$L__BB144_30:
mul.ftz.f32 %f173, %f194, 0f3F000000;
mul.ftz.f32 %f174, %f194, 0f3D372713;
fma.rn.ftz.f32 %f175, %f194, %f174, 0f3F800000;
mul.ftz.f32 %f176, %f194, 0f3F4C422A;
mul.ftz.f32 %f177, %f176, %f175;
tanh.approx.f32 %f178, %f177;
add.ftz.f32 %f179, %f178, 0f3F800000;
mul.ftz.f32 %f180, %f173, %f179;
mul.ftz.f32 %f198, %f198, %f180;
bra.uni $L__BB144_31;

$L__BB144_29:
mul.ftz.f32 %f169, %f194, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f170, %f169;
add.ftz.f32 %f171, %f170, 0f3F800000;
div.approx.ftz.f32 %f172, %f194, %f171;
mul.ftz.f32 %f198, %f198, %f172;

$L__BB144_31:
mad.lo.s32 %r123, %r8, %r29, %r1;
cvt.s64.s32 %rd119, %r123;
mul.lo.s32 %r124, %r2, %r35;
cvt.s64.s32 %rd120, %r124;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f198;

$L__BB144_32:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB146_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB146_3;

$L__BB146_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB146_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB146_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB146_6;

st.shared.u32 [%r9+128], %r54;

$L__BB146_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB146_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
shr.u32 %r57, %r10, 6;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB146_14;
bra.uni $L__BB146_8;

$L__BB146_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB146_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB146_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd130];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd132];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 64;
add.s64 %rd132, %rd132, 512;
add.s64 %rd131, %rd131, 256;
add.s64 %rd130, %rd130, 256;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB146_16;

$L__BB146_17:
setp.lt.u32 %p16, %r10, 192;
@%p16 bra $L__BB146_20;

mul.wide.s32 %rd94, %r186, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 512;
mul.wide.s32 %rd100, %r186, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 512;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 1024;

$L__BB146_19:
ld.global.nc.u32 %r73, [%rd135+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd134+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd133+-1024];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd135+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd134+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd133+-512];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd135];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd134];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd133];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd135+256];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd134+256];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd133+512];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd135, %rd135, 1024;
add.s64 %rd134, %rd134, 1024;
add.s64 %rd133, %rd133, 2048;
add.s32 %r186, %r186, 256;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB146_19;
bra.uni $L__BB146_20;

$L__BB146_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB146_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB146_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd126];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd127];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 64;
add.s64 %rd127, %rd127, 512;
add.s64 %rd126, %rd126, 256;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB146_10;

$L__BB146_11:
setp.lt.u32 %p12, %r10, 192;
@%p12 bra $L__BB146_20;

mul.wide.s32 %rd73, %r182, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 512;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 1024;

$L__BB146_13:
ld.global.nc.u32 %r61, [%rd129+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd128+-1024];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd129+-256];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd128+-512];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd129];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd128];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd129+256];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd128+512];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd129, %rd129, 1024;
add.s64 %rd128, %rd128, 2048;
add.s32 %r182, %r182, 256;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB146_13;

$L__BB146_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB146_22;
bra.uni $L__BB146_21;

$L__BB146_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB146_23;

$L__BB146_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB146_23:
bar.sync 0;
@%p5 bra $L__BB146_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB146_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB146_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB146_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd107, %r172;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB146_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p44;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p44;
mul.wide.s32 %rd113, %r173, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f180, [%rd114];
add.ftz.f32 %f224, %f224, %f180;

$L__BB146_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p45 bra $L__BB146_38;

not.pred %p46, %p3;
@%p46 bra $L__BB146_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd117, %r174, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f181, [%rd118];
add.ftz.f32 %f218, %f218, %f181;

$L__BB146_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB146_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB146_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB146_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB146_38;

$L__BB146_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB146_38;

$L__BB146_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB146_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd119, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd120, %r177;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f224;

$L__BB146_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB148_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB148_3;

$L__BB148_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB148_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB148_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB148_6;

st.shared.u32 [%r9+128], %r54;

$L__BB148_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB148_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
mul.wide.u32 %rd64, %r10, -1431655765;
shr.u64 %rd65, %rd64, 38;
cvt.u32.u64 %r57, %rd65;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB148_14;
bra.uni $L__BB148_8;

$L__BB148_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB148_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB148_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd132];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd133];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd134];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 96;
add.s64 %rd134, %rd134, 768;
add.s64 %rd133, %rd133, 384;
add.s64 %rd132, %rd132, 384;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB148_16;

$L__BB148_17:
setp.lt.u32 %p16, %r10, 288;
@%p16 bra $L__BB148_20;

mul.wide.s32 %rd96, %r186, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 768;
mul.wide.s32 %rd102, %r186, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 768;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 1536;

$L__BB148_19:
ld.global.nc.u32 %r73, [%rd137+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd136+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd135+-1536];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd137+-384];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd136+-384];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd135+-768];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd137];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd136];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd135];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd137+384];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd136+384];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd135+768];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd137, %rd137, 1536;
add.s64 %rd136, %rd136, 1536;
add.s64 %rd135, %rd135, 3072;
add.s32 %r186, %r186, 384;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB148_19;
bra.uni $L__BB148_20;

$L__BB148_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB148_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB148_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd128];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd129];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 96;
add.s64 %rd129, %rd129, 768;
add.s64 %rd128, %rd128, 384;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB148_10;

$L__BB148_11:
setp.lt.u32 %p12, %r10, 288;
@%p12 bra $L__BB148_20;

mul.wide.s32 %rd75, %r182, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 768;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 1536;

$L__BB148_13:
ld.global.nc.u32 %r61, [%rd131+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd130+-1536];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd131+-384];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd130+-768];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd130];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd131+384];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd130+768];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd131, %rd131, 1536;
add.s64 %rd130, %rd130, 3072;
add.s32 %r182, %r182, 384;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB148_13;

$L__BB148_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB148_22;
bra.uni $L__BB148_21;

$L__BB148_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB148_23;

$L__BB148_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB148_23:
bar.sync 0;
@%p5 bra $L__BB148_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB148_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB148_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB148_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd109, %r172;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB148_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p44;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p44;
mul.wide.s32 %rd115, %r173, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f180, [%rd116];
add.ftz.f32 %f224, %f224, %f180;

$L__BB148_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p45 bra $L__BB148_38;

not.pred %p46, %p3;
@%p46 bra $L__BB148_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd119, %r174, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f181, [%rd120];
add.ftz.f32 %f218, %f218, %f181;

$L__BB148_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB148_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB148_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB148_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB148_38;

$L__BB148_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB148_38;

$L__BB148_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB148_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd121, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd122, %r177;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f224;

$L__BB148_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB150_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB150_3;

$L__BB150_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB150_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB150_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB150_6;

st.shared.u32 [%r9+128], %r54;

$L__BB150_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB150_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
shr.u32 %r57, %r10, 7;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB150_14;
bra.uni $L__BB150_8;

$L__BB150_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB150_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB150_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd130];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd132];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 128;
add.s64 %rd132, %rd132, 1024;
add.s64 %rd131, %rd131, 512;
add.s64 %rd130, %rd130, 512;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB150_16;

$L__BB150_17:
setp.lt.u32 %p16, %r10, 384;
@%p16 bra $L__BB150_20;

mul.wide.s32 %rd94, %r186, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 1024;
mul.wide.s32 %rd100, %r186, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 1024;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 2048;

$L__BB150_19:
ld.global.nc.u32 %r73, [%rd135+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd134+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd133+-2048];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd135+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd134+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd133+-1024];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd135];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd134];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd133];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd135+512];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd134+512];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd133+1024];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd135, %rd135, 2048;
add.s64 %rd134, %rd134, 2048;
add.s64 %rd133, %rd133, 4096;
add.s32 %r186, %r186, 512;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB150_19;
bra.uni $L__BB150_20;

$L__BB150_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB150_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB150_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd126];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd127];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 128;
add.s64 %rd127, %rd127, 1024;
add.s64 %rd126, %rd126, 512;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB150_10;

$L__BB150_11:
setp.lt.u32 %p12, %r10, 384;
@%p12 bra $L__BB150_20;

mul.wide.s32 %rd73, %r182, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 1024;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 2048;

$L__BB150_13:
ld.global.nc.u32 %r61, [%rd129+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd128+-2048];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd129+-512];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd128+-1024];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd129];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd128];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd129+512];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd128+1024];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd129, %rd129, 2048;
add.s64 %rd128, %rd128, 4096;
add.s32 %r182, %r182, 512;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB150_13;

$L__BB150_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB150_22;
bra.uni $L__BB150_21;

$L__BB150_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB150_23;

$L__BB150_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB150_23:
bar.sync 0;
@%p5 bra $L__BB150_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB150_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB150_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB150_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd107, %r172;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB150_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p44;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p44;
mul.wide.s32 %rd113, %r173, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f180, [%rd114];
add.ftz.f32 %f224, %f224, %f180;

$L__BB150_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p45 bra $L__BB150_38;

not.pred %p46, %p3;
@%p46 bra $L__BB150_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd117, %r174, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f181, [%rd118];
add.ftz.f32 %f218, %f218, %f181;

$L__BB150_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB150_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB150_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB150_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB150_38;

$L__BB150_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB150_38;

$L__BB150_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB150_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd119, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd120, %r177;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f224;

$L__BB150_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB152_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB152_3;

$L__BB152_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB152_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB152_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB152_6;

st.shared.u32 [%r9+128], %r54;

$L__BB152_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB152_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
mul.wide.u32 %rd64, %r10, -858993459;
shr.u64 %rd65, %rd64, 39;
cvt.u32.u64 %r57, %rd65;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB152_14;
bra.uni $L__BB152_8;

$L__BB152_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB152_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB152_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd132];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd133];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd134];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 160;
add.s64 %rd134, %rd134, 1280;
add.s64 %rd133, %rd133, 640;
add.s64 %rd132, %rd132, 640;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB152_16;

$L__BB152_17:
setp.lt.u32 %p16, %r10, 480;
@%p16 bra $L__BB152_20;

mul.wide.s32 %rd96, %r186, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1280;
mul.wide.s32 %rd102, %r186, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1280;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 2560;

$L__BB152_19:
ld.global.nc.u32 %r73, [%rd137+-1280];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd136+-1280];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd135+-2560];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd137+-640];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd136+-640];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd135+-1280];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd137];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd136];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd135];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd137+640];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd136+640];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd135+1280];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd137, %rd137, 2560;
add.s64 %rd136, %rd136, 2560;
add.s64 %rd135, %rd135, 5120;
add.s32 %r186, %r186, 640;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB152_19;
bra.uni $L__BB152_20;

$L__BB152_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB152_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB152_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd128];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd129];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 160;
add.s64 %rd129, %rd129, 1280;
add.s64 %rd128, %rd128, 640;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB152_10;

$L__BB152_11:
setp.lt.u32 %p12, %r10, 480;
@%p12 bra $L__BB152_20;

mul.wide.s32 %rd75, %r182, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1280;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 2560;

$L__BB152_13:
ld.global.nc.u32 %r61, [%rd131+-1280];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd130+-2560];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd131+-640];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd130+-1280];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd130];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd131+640];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd130+1280];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd131, %rd131, 2560;
add.s64 %rd130, %rd130, 5120;
add.s32 %r182, %r182, 640;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB152_13;

$L__BB152_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB152_22;
bra.uni $L__BB152_21;

$L__BB152_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB152_23;

$L__BB152_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB152_23:
bar.sync 0;
@%p5 bra $L__BB152_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB152_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB152_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB152_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd109, %r172;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB152_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p44;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p44;
mul.wide.s32 %rd115, %r173, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f180, [%rd116];
add.ftz.f32 %f224, %f224, %f180;

$L__BB152_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p45 bra $L__BB152_38;

not.pred %p46, %p3;
@%p46 bra $L__BB152_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd119, %r174, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f181, [%rd120];
add.ftz.f32 %f218, %f218, %f181;

$L__BB152_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB152_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB152_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB152_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB152_38;

$L__BB152_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB152_38;

$L__BB152_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB152_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd121, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd122, %r177;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f224;

$L__BB152_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB154_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB154_3;

$L__BB154_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB154_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB154_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB154_6;

st.shared.u32 [%r9+128], %r54;

$L__BB154_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB154_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
mul.wide.u32 %rd64, %r10, -1431655765;
shr.u64 %rd65, %rd64, 39;
cvt.u32.u64 %r57, %rd65;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB154_14;
bra.uni $L__BB154_8;

$L__BB154_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB154_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB154_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd132];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd133];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd134];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 192;
add.s64 %rd134, %rd134, 1536;
add.s64 %rd133, %rd133, 768;
add.s64 %rd132, %rd132, 768;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB154_16;

$L__BB154_17:
setp.lt.u32 %p16, %r10, 576;
@%p16 bra $L__BB154_20;

mul.wide.s32 %rd96, %r186, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1536;
mul.wide.s32 %rd102, %r186, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1536;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 3072;

$L__BB154_19:
ld.global.nc.u32 %r73, [%rd137+-1536];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd136+-1536];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd135+-3072];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd137+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd136+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd135+-1536];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd137];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd136];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd135];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd137+768];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd136+768];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd135+1536];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd137, %rd137, 3072;
add.s64 %rd136, %rd136, 3072;
add.s64 %rd135, %rd135, 6144;
add.s32 %r186, %r186, 768;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB154_19;
bra.uni $L__BB154_20;

$L__BB154_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB154_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB154_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd128];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd129];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 192;
add.s64 %rd129, %rd129, 1536;
add.s64 %rd128, %rd128, 768;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB154_10;

$L__BB154_11:
setp.lt.u32 %p12, %r10, 576;
@%p12 bra $L__BB154_20;

mul.wide.s32 %rd75, %r182, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1536;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 3072;

$L__BB154_13:
ld.global.nc.u32 %r61, [%rd131+-1536];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd130+-3072];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd131+-768];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd130+-1536];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd130];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd131+768];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd130+1536];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd131, %rd131, 3072;
add.s64 %rd130, %rd130, 6144;
add.s32 %r182, %r182, 768;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB154_13;

$L__BB154_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB154_22;
bra.uni $L__BB154_21;

$L__BB154_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB154_23;

$L__BB154_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB154_23:
bar.sync 0;
@%p5 bra $L__BB154_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB154_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB154_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB154_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd109, %r172;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB154_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p44;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p44;
mul.wide.s32 %rd115, %r173, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f180, [%rd116];
add.ftz.f32 %f224, %f224, %f180;

$L__BB154_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p45 bra $L__BB154_38;

not.pred %p46, %p3;
@%p46 bra $L__BB154_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd119, %r174, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f181, [%rd120];
add.ftz.f32 %f218, %f218, %f181;

$L__BB154_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB154_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB154_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB154_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB154_38;

$L__BB154_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB154_38;

$L__BB154_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB154_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd121, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd122, %r177;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f224;

$L__BB154_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<189>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB156_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r179, [%rd56];
rem.s32 %r180, %r2, %r28;
bra.uni $L__BB156_3;

$L__BB156_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r179, %r44, %r32;
mov.u32 %r180, %r2;

$L__BB156_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r179, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r180, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB156_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB156_6;

st.shared.u32 [%r9+128], %r54;

$L__BB156_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB156_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
shr.u32 %r57, %r10, 5;
mul.wide.u32 %rd64, %r57, 613566757;
shr.u64 %rd65, %rd64, 32;
cvt.u32.u64 %r58, %rd65;
add.s32 %r59, %r58, 1;
and.b32 %r182, %r59, 3;
@%p1 bra $L__BB156_14;
bra.uni $L__BB156_8;

$L__BB156_14:
setp.eq.s32 %p14, %r182, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r187, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB156_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.f32 %f218, 0f00000000;
mov.u32 %r187, %r8;

$L__BB156_16:
.pragma "nounroll";
ld.global.nc.u32 %r70, [%rd132];

{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r70;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r72, [%rd133];

{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd134];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r187, %r187, 224;
add.s64 %rd134, %rd134, 1792;
add.s64 %rd133, %rd133, 896;
add.s64 %rd132, %rd132, 896;
add.s32 %r182, %r182, -1;
setp.ne.s32 %p15, %r182, 0;
@%p15 bra $L__BB156_16;

$L__BB156_17:
setp.lt.u32 %p16, %r10, 672;
@%p16 bra $L__BB156_20;

mul.wide.s32 %rd96, %r187, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1792;
mul.wide.s32 %rd102, %r187, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1792;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 3584;

$L__BB156_19:
ld.global.nc.u32 %r74, [%rd137+-1792];

{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r76, [%rd136+-1792];

{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd135+-3584];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r78, [%rd137+-896];

{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r80, [%rd136+-896];

{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd135+-1792];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r82, [%rd137];

{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r84, [%rd136];

{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd135];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r86, [%rd137+896];

{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r88, [%rd136+896];

{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd135+1792];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd137, %rd137, 3584;
add.s64 %rd136, %rd136, 3584;
add.s64 %rd135, %rd135, 7168;
add.s32 %r187, %r187, 896;
setp.lt.s32 %p17, %r187, %r27;
@%p17 bra $L__BB156_19;
bra.uni $L__BB156_20;

$L__BB156_8:
setp.eq.s32 %p10, %r182, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r183, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB156_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.f32 %f217, 0f00000000;
mov.u32 %r183, %r8;

$L__BB156_10:
.pragma "nounroll";
ld.global.nc.u32 %r60, [%rd128];

{.reg .f16 low,high;
mov.b32 {low,high},%r60;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r60;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd129];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r183, %r183, 224;
add.s64 %rd129, %rd129, 1792;
add.s64 %rd128, %rd128, 896;
add.s32 %r182, %r182, -1;
setp.ne.s32 %p11, %r182, 0;
@%p11 bra $L__BB156_10;

$L__BB156_11:
setp.lt.u32 %p12, %r10, 672;
@%p12 bra $L__BB156_20;

mul.wide.s32 %rd75, %r183, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1792;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 3584;

$L__BB156_13:
ld.global.nc.u32 %r62, [%rd131+-1792];

{.reg .f16 low,high;
mov.b32 {low,high},%r62;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r62;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd130+-3584];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r64, [%rd131+-896];

{.reg .f16 low,high;
mov.b32 {low,high},%r64;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r64;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd130+-1792];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r66, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r66;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r66;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd130];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r68, [%rd131+896];

{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r68;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd130+1792];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd131, %rd131, 3584;
add.s64 %rd130, %rd130, 7168;
add.s32 %r183, %r183, 896;
setp.lt.s32 %p13, %r183, %r27;
@%p13 bra $L__BB156_13;

$L__BB156_20:
mov.b32 %r90, %f217;
mov.u32 %r91, 31;
mov.u32 %r92, 16;
mov.u32 %r93, -1;
shfl.sync.bfly.b32 %r94|%p18, %r90, %r92, %r91, %r93;
mov.b32 %f142, %r94;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r95, %f143;
mov.u32 %r96, 8;
shfl.sync.bfly.b32 %r97|%p19, %r95, %r96, %r91, %r93;
mov.b32 %f144, %r97;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r98, %f145;
mov.u32 %r99, 4;
shfl.sync.bfly.b32 %r100|%p20, %r98, %r99, %r91, %r93;
mov.b32 %f146, %r100;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r101, %f147;
mov.u32 %r102, 2;
shfl.sync.bfly.b32 %r103|%p21, %r101, %r102, %r91, %r93;
mov.b32 %f148, %r103;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r104, %f149;
mov.u32 %r105, 1;
shfl.sync.bfly.b32 %r106|%p22, %r104, %r105, %r91, %r93;
mov.b32 %f150, %r106;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB156_22;
bra.uni $L__BB156_21;

$L__BB156_22:
mov.b32 %r114, %f218;
shfl.sync.bfly.b32 %r118|%p24, %r114, %r92, %r91, %r93;
mov.b32 %f151, %r118;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r119, %f152;
shfl.sync.bfly.b32 %r121|%p25, %r119, %r96, %r91, %r93;
mov.b32 %f153, %r121;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r122, %f154;
shfl.sync.bfly.b32 %r124|%p26, %r122, %r99, %r91, %r93;
mov.b32 %f155, %r124;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r125, %f156;
shfl.sync.bfly.b32 %r127|%p27, %r125, %r102, %r91, %r93;
mov.b32 %f157, %r127;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r128, %f158;
shfl.sync.bfly.b32 %r130|%p28, %r128, %r105, %r91, %r93;
mov.b32 %f159, %r130;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r131, %r8, 31;
shr.u32 %r132, %r131, 27;
add.s32 %r133, %r8, %r132;
shr.s32 %r134, %r133, 5;
shl.b32 %r135, %r134, 2;
add.s32 %r137, %r53, %r135;
st.shared.f32 [%r137], %f224;
st.shared.f32 [%r137+128], %f218;
bra.uni $L__BB156_23;

$L__BB156_21:
shr.s32 %r107, %r8, 31;
shr.u32 %r108, %r107, 27;
add.s32 %r109, %r8, %r108;
shr.s32 %r110, %r109, 5;
shl.b32 %r111, %r110, 2;
add.s32 %r113, %r53, %r111;
st.shared.f32 [%r113], %f224;

$L__BB156_23:
bar.sync 0;
@%p5 bra $L__BB156_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r138, %f160;
mov.u32 %r139, 31;
mov.u32 %r140, 16;
mov.u32 %r141, -1;
shfl.sync.bfly.b32 %r142|%p31, %r138, %r140, %r139, %r141;
mov.b32 %f161, %r142;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r143, %f162;
mov.u32 %r144, 8;
shfl.sync.bfly.b32 %r145|%p32, %r143, %r144, %r139, %r141;
mov.b32 %f163, %r145;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r146, %f164;
mov.u32 %r147, 4;
shfl.sync.bfly.b32 %r148|%p33, %r146, %r147, %r139, %r141;
mov.b32 %f165, %r148;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r149, %f166;
mov.u32 %r150, 2;
shfl.sync.bfly.b32 %r151|%p34, %r149, %r150, %r139, %r141;
mov.b32 %f167, %r151;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r152, %f168;
mov.u32 %r153, 1;
shfl.sync.bfly.b32 %r154|%p35, %r152, %r153, %r139, %r141;
mov.b32 %f169, %r154;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB156_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r155, %f170;
shfl.sync.bfly.b32 %r159|%p36, %r155, %r140, %r139, %r141;
mov.b32 %f171, %r159;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r160, %f172;
shfl.sync.bfly.b32 %r162|%p37, %r160, %r144, %r139, %r141;
mov.b32 %f173, %r162;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r163, %f174;
shfl.sync.bfly.b32 %r165|%p38, %r163, %r147, %r139, %r141;
mov.b32 %f175, %r165;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r166, %f176;
shfl.sync.bfly.b32 %r168|%p39, %r166, %r150, %r139, %r141;
mov.b32 %f177, %r168;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r169, %f178;
shfl.sync.bfly.b32 %r171|%p40, %r169, %r153, %r139, %r141;
mov.b32 %f179, %r171;
add.ftz.f32 %f218, %f178, %f179;

$L__BB156_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB156_39;

selp.b32 %r172, %r2, %r179, %p4;
mul.lo.s32 %r173, %r172, %r36;
cvt.s64.s32 %rd109, %r173;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB156_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r174, %r8, %r30, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p44;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p44;
mul.wide.s32 %rd115, %r174, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f180, [%rd116];
add.ftz.f32 %f224, %f224, %f180;

$L__BB156_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p45 bra $L__BB156_38;

not.pred %p46, %p3;
@%p46 bra $L__BB156_32;

mad.lo.s32 %r175, %r8, %r30, %r1;
mul.wide.s32 %rd119, %r175, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f181, [%rd120];
add.ftz.f32 %f218, %f218, %f181;

$L__BB156_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB156_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB156_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB156_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB156_38;

$L__BB156_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB156_38;

$L__BB156_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB156_38:
mad.lo.s32 %r177, %r8, %r30, %r1;
cvt.s64.s32 %rd121, %r177;
mul.lo.s32 %r178, %r2, %r36;
cvt.s64.s32 %rd122, %r178;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f224;

$L__BB156_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<50>;
.reg .b16 %rs<9>;
.reg .f32 %f<225>;
.reg .b32 %r<188>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB158_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r178, [%rd56];
rem.s32 %r179, %r2, %r28;
bra.uni $L__BB158_3;

$L__BB158_2:
mul.hi.u32 %r43, %r2, %r31;
add.s32 %r44, %r43, %r2;
shr.u32 %r178, %r44, %r32;
mov.u32 %r179, %r2;

$L__BB158_3:
mov.u32 %r45, %ctaid.z;
mul.hi.u32 %r46, %r45, %r37;
add.s32 %r47, %r46, %r45;
shr.u32 %r48, %r47, %r38;
mul.wide.s32 %rd5, %r48, %r40;
mul.lo.s32 %r49, %r178, %r34;
cvt.s64.s32 %rd6, %r49;
mul.lo.s32 %r50, %r1, %r29;
cvt.s64.s32 %rd7, %r50;
cvt.s64.s32 %rd8, %r45;
cvt.s64.s32 %rd9, %r41;
mul.lo.s32 %r51, %r179, %r35;
cvt.s64.s32 %rd10, %r51;
mul.wide.s32 %rd11, %r42, %r45;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r52, %r8, 2;
mov.u32 %r53, data_mmv;
add.s32 %r9, %r53, %r52;
@%p5 bra $L__BB158_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r54, 0;
st.shared.u32 [%r9], %r54;
@%p6 bra $L__BB158_6;

st.shared.u32 [%r9+128], %r54;

$L__BB158_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
setp.ge.s32 %p8, %r8, %r27;
mov.f32 %f217, 0f00000000;
mov.f32 %f218, %f217;
@%p8 bra $L__BB158_20;

not.b32 %r56, %r8;
add.s32 %r10, %r56, %r27;
shr.u32 %r57, %r10, 8;
add.s32 %r58, %r57, 1;
and.b32 %r181, %r58, 3;
@%p1 bra $L__BB158_14;
bra.uni $L__BB158_8;

$L__BB158_14:
setp.eq.s32 %p14, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;
mov.f32 %f217, %f218;
@%p14 bra $L__BB158_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.f32 %f218, 0f00000000;
mov.u32 %r186, %r8;

$L__BB158_16:
.pragma "nounroll";
ld.global.nc.u32 %r69, [%rd130];

{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f86, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r69;
cvt.f32.f16 %f87, high;}


ld.global.nc.u32 %r71, [%rd131];

{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f88, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r71;
cvt.f32.f16 %f89, high;}


ld.global.nc.v2.f32 {%f90, %f91}, [%rd132];
fma.rn.ftz.f32 %f94, %f86, %f90, %f217;
fma.rn.ftz.f32 %f217, %f87, %f91, %f94;
fma.rn.ftz.f32 %f95, %f88, %f90, %f218;
fma.rn.ftz.f32 %f218, %f89, %f91, %f95;
add.s32 %r186, %r186, 256;
add.s64 %rd132, %rd132, 2048;
add.s64 %rd131, %rd131, 1024;
add.s64 %rd130, %rd130, 1024;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p15, %r181, 0;
@%p15 bra $L__BB158_16;

$L__BB158_17:
setp.lt.u32 %p16, %r10, 768;
@%p16 bra $L__BB158_20;

mul.wide.s32 %rd94, %r186, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 2048;
mul.wide.s32 %rd100, %r186, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 2048;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 4096;

$L__BB158_19:
ld.global.nc.u32 %r73, [%rd135+-2048];

{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f96, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r73;
cvt.f32.f16 %f97, high;}


ld.global.nc.u32 %r75, [%rd134+-2048];

{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f98, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r75;
cvt.f32.f16 %f99, high;}


ld.global.nc.v2.f32 {%f112, %f113}, [%rd133+-4096];
fma.rn.ftz.f32 %f116, %f96, %f112, %f217;
fma.rn.ftz.f32 %f117, %f97, %f113, %f116;
fma.rn.ftz.f32 %f118, %f98, %f112, %f218;
fma.rn.ftz.f32 %f119, %f99, %f113, %f118;
ld.global.nc.u32 %r77, [%rd135+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f100, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f101, high;}


ld.global.nc.u32 %r79, [%rd134+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f102, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f103, high;}


ld.global.nc.v2.f32 {%f120, %f121}, [%rd133+-2048];
fma.rn.ftz.f32 %f124, %f100, %f120, %f117;
fma.rn.ftz.f32 %f125, %f101, %f121, %f124;
fma.rn.ftz.f32 %f126, %f102, %f120, %f119;
fma.rn.ftz.f32 %f127, %f103, %f121, %f126;
ld.global.nc.u32 %r81, [%rd135];

{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f104, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f105, high;}


ld.global.nc.u32 %r83, [%rd134];

{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f106, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f107, high;}


ld.global.nc.v2.f32 {%f128, %f129}, [%rd133];
fma.rn.ftz.f32 %f132, %f104, %f128, %f125;
fma.rn.ftz.f32 %f133, %f105, %f129, %f132;
fma.rn.ftz.f32 %f134, %f106, %f128, %f127;
fma.rn.ftz.f32 %f135, %f107, %f129, %f134;
ld.global.nc.u32 %r85, [%rd135+1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f108, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f109, high;}


ld.global.nc.u32 %r87, [%rd134+1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f110, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f111, high;}


ld.global.nc.v2.f32 {%f136, %f137}, [%rd133+2048];
fma.rn.ftz.f32 %f140, %f108, %f136, %f133;
fma.rn.ftz.f32 %f217, %f109, %f137, %f140;
fma.rn.ftz.f32 %f141, %f110, %f136, %f135;
fma.rn.ftz.f32 %f218, %f111, %f137, %f141;
add.s64 %rd135, %rd135, 4096;
add.s64 %rd134, %rd134, 4096;
add.s64 %rd133, %rd133, 8192;
add.s32 %r186, %r186, 1024;
setp.lt.s32 %p17, %r186, %r27;
@%p17 bra $L__BB158_19;
bra.uni $L__BB158_20;

$L__BB158_8:
setp.eq.s32 %p10, %r181, 0;
mov.f32 %f218, 0f00000000;
mov.u32 %r182, %r8;
mov.f32 %f217, %f218;
@%p10 bra $L__BB158_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.f32 %f217, 0f00000000;
mov.u32 %r182, %r8;

$L__BB158_10:
.pragma "nounroll";
ld.global.nc.u32 %r59, [%rd126];

{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f41, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r59;
cvt.f32.f16 %f42, high;}


ld.global.nc.v2.f32 {%f43, %f44}, [%rd127];
fma.rn.ftz.f32 %f47, %f41, %f43, %f217;
fma.rn.ftz.f32 %f217, %f42, %f44, %f47;
add.s32 %r182, %r182, 256;
add.s64 %rd127, %rd127, 2048;
add.s64 %rd126, %rd126, 1024;
add.s32 %r181, %r181, -1;
setp.ne.s32 %p11, %r181, 0;
@%p11 bra $L__BB158_10;

$L__BB158_11:
setp.lt.u32 %p12, %r10, 768;
@%p12 bra $L__BB158_20;

mul.wide.s32 %rd73, %r182, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 2048;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 4096;

$L__BB158_13:
ld.global.nc.u32 %r61, [%rd129+-2048];

{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f49, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r61;
cvt.f32.f16 %f50, high;}


ld.global.nc.v2.f32 {%f58, %f59}, [%rd128+-4096];
fma.rn.ftz.f32 %f62, %f49, %f58, %f217;
fma.rn.ftz.f32 %f63, %f50, %f59, %f62;
ld.global.nc.u32 %r63, [%rd129+-1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f51, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r63;
cvt.f32.f16 %f52, high;}


ld.global.nc.v2.f32 {%f64, %f65}, [%rd128+-2048];
fma.rn.ftz.f32 %f68, %f51, %f64, %f63;
fma.rn.ftz.f32 %f69, %f52, %f65, %f68;
ld.global.nc.u32 %r65, [%rd129];

{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f53, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r65;
cvt.f32.f16 %f54, high;}


ld.global.nc.v2.f32 {%f70, %f71}, [%rd128];
fma.rn.ftz.f32 %f74, %f53, %f70, %f69;
fma.rn.ftz.f32 %f75, %f54, %f71, %f74;
ld.global.nc.u32 %r67, [%rd129+1024];

{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f55, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r67;
cvt.f32.f16 %f56, high;}


ld.global.nc.v2.f32 {%f76, %f77}, [%rd128+2048];
fma.rn.ftz.f32 %f80, %f55, %f76, %f75;
fma.rn.ftz.f32 %f217, %f56, %f77, %f80;
add.s64 %rd129, %rd129, 4096;
add.s64 %rd128, %rd128, 8192;
add.s32 %r182, %r182, 1024;
setp.lt.s32 %p13, %r182, %r27;
@%p13 bra $L__BB158_13;

$L__BB158_20:
mov.b32 %r89, %f217;
mov.u32 %r90, 31;
mov.u32 %r91, 16;
mov.u32 %r92, -1;
shfl.sync.bfly.b32 %r93|%p18, %r89, %r91, %r90, %r92;
mov.b32 %f142, %r93;
add.ftz.f32 %f143, %f217, %f142;
mov.b32 %r94, %f143;
mov.u32 %r95, 8;
shfl.sync.bfly.b32 %r96|%p19, %r94, %r95, %r90, %r92;
mov.b32 %f144, %r96;
add.ftz.f32 %f145, %f143, %f144;
mov.b32 %r97, %f145;
mov.u32 %r98, 4;
shfl.sync.bfly.b32 %r99|%p20, %r97, %r98, %r90, %r92;
mov.b32 %f146, %r99;
add.ftz.f32 %f147, %f145, %f146;
mov.b32 %r100, %f147;
mov.u32 %r101, 2;
shfl.sync.bfly.b32 %r102|%p21, %r100, %r101, %r90, %r92;
mov.b32 %f148, %r102;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r103, %f149;
mov.u32 %r104, 1;
shfl.sync.bfly.b32 %r105|%p22, %r103, %r104, %r90, %r92;
mov.b32 %f150, %r105;
add.ftz.f32 %f224, %f149, %f150;
@%p1 bra $L__BB158_22;
bra.uni $L__BB158_21;

$L__BB158_22:
mov.b32 %r113, %f218;
shfl.sync.bfly.b32 %r117|%p24, %r113, %r91, %r90, %r92;
mov.b32 %f151, %r117;
add.ftz.f32 %f152, %f218, %f151;
mov.b32 %r118, %f152;
shfl.sync.bfly.b32 %r120|%p25, %r118, %r95, %r90, %r92;
mov.b32 %f153, %r120;
add.ftz.f32 %f154, %f152, %f153;
mov.b32 %r121, %f154;
shfl.sync.bfly.b32 %r123|%p26, %r121, %r98, %r90, %r92;
mov.b32 %f155, %r123;
add.ftz.f32 %f156, %f154, %f155;
mov.b32 %r124, %f156;
shfl.sync.bfly.b32 %r126|%p27, %r124, %r101, %r90, %r92;
mov.b32 %f157, %r126;
add.ftz.f32 %f158, %f156, %f157;
mov.b32 %r127, %f158;
shfl.sync.bfly.b32 %r129|%p28, %r127, %r104, %r90, %r92;
mov.b32 %f159, %r129;
add.ftz.f32 %f218, %f158, %f159;
shr.s32 %r130, %r8, 31;
shr.u32 %r131, %r130, 27;
add.s32 %r132, %r8, %r131;
shr.s32 %r133, %r132, 5;
shl.b32 %r134, %r133, 2;
add.s32 %r136, %r53, %r134;
st.shared.f32 [%r136], %f224;
st.shared.f32 [%r136+128], %f218;
bra.uni $L__BB158_23;

$L__BB158_21:
shr.s32 %r106, %r8, 31;
shr.u32 %r107, %r106, 27;
add.s32 %r108, %r8, %r107;
shr.s32 %r109, %r108, 5;
shl.b32 %r110, %r109, 2;
add.s32 %r112, %r53, %r110;
st.shared.f32 [%r112], %f224;

$L__BB158_23:
bar.sync 0;
@%p5 bra $L__BB158_26;

setp.eq.s64 %p30, %rd49, 0;
ld.shared.f32 %f160, [%r9];
mov.b32 %r137, %f160;
mov.u32 %r138, 31;
mov.u32 %r139, 16;
mov.u32 %r140, -1;
shfl.sync.bfly.b32 %r141|%p31, %r137, %r139, %r138, %r140;
mov.b32 %f161, %r141;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r142, %f162;
mov.u32 %r143, 8;
shfl.sync.bfly.b32 %r144|%p32, %r142, %r143, %r138, %r140;
mov.b32 %f163, %r144;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r145, %f164;
mov.u32 %r146, 4;
shfl.sync.bfly.b32 %r147|%p33, %r145, %r146, %r138, %r140;
mov.b32 %f165, %r147;
add.ftz.f32 %f166, %f164, %f165;
mov.b32 %r148, %f166;
mov.u32 %r149, 2;
shfl.sync.bfly.b32 %r150|%p34, %r148, %r149, %r138, %r140;
mov.b32 %f167, %r150;
add.ftz.f32 %f168, %f166, %f167;
mov.b32 %r151, %f168;
mov.u32 %r152, 1;
shfl.sync.bfly.b32 %r153|%p35, %r151, %r152, %r138, %r140;
mov.b32 %f169, %r153;
add.ftz.f32 %f224, %f168, %f169;
@%p30 bra $L__BB158_26;

ld.shared.f32 %f170, [%r9+128];
mov.b32 %r154, %f170;
shfl.sync.bfly.b32 %r158|%p36, %r154, %r139, %r138, %r140;
mov.b32 %f171, %r158;
add.ftz.f32 %f172, %f170, %f171;
mov.b32 %r159, %f172;
shfl.sync.bfly.b32 %r161|%p37, %r159, %r143, %r138, %r140;
mov.b32 %f173, %r161;
add.ftz.f32 %f174, %f172, %f173;
mov.b32 %r162, %f174;
shfl.sync.bfly.b32 %r164|%p38, %r162, %r146, %r138, %r140;
mov.b32 %f175, %r164;
add.ftz.f32 %f176, %f174, %f175;
mov.b32 %r165, %f176;
shfl.sync.bfly.b32 %r167|%p39, %r165, %r149, %r138, %r140;
mov.b32 %f177, %r167;
add.ftz.f32 %f178, %f176, %f177;
mov.b32 %r168, %f178;
shfl.sync.bfly.b32 %r170|%p40, %r168, %r152, %r138, %r140;
mov.b32 %f179, %r170;
add.ftz.f32 %f218, %f178, %f179;

$L__BB158_26:
bar.sync 0;
setp.gt.s32 %p41, %r8, 0;
@%p41 bra $L__BB158_39;

selp.b32 %r171, %r2, %r178, %p4;
mul.lo.s32 %r172, %r171, %r36;
cvt.s64.s32 %rd107, %r172;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p43, %rd48, 0;
@%p43 bra $L__BB158_29;

setp.ne.s64 %p44, %rd48, 0;
mad.lo.s32 %r173, %r8, %r30, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p44;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p44;
mul.wide.s32 %rd113, %r173, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f180, [%rd114];
add.ftz.f32 %f224, %f224, %f180;

$L__BB158_29:
setp.eq.s64 %p45, %rd49, 0;
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p45 bra $L__BB158_38;

not.pred %p46, %p3;
@%p46 bra $L__BB158_32;

mad.lo.s32 %r174, %r8, %r30, %r1;
mul.wide.s32 %rd117, %r174, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f181, [%rd118];
add.ftz.f32 %f218, %f218, %f181;

$L__BB158_32:
setp.eq.s32 %p47, %r26, 1;
@%p47 bra $L__BB158_37;

setp.eq.s32 %p48, %r26, 2;
@%p48 bra $L__BB158_36;

setp.ne.s32 %p49, %r26, 3;
@%p49 bra $L__BB158_38;

mov.f32 %f182, 0f40E00000;
min.ftz.f32 %f183, %f218, %f182;
min.ftz.f32 %f184, %f224, %f182;
mov.f32 %f185, 0fC0E00000;
max.ftz.f32 %f186, %f184, %f185;
mul.ftz.f32 %f187, %f183, 0f3FD9DB23;
mul.ftz.f32 %f188, %f187, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f189, %f188;
add.ftz.f32 %f190, %f189, 0f3F800000;
div.approx.ftz.f32 %f191, %f183, %f190;
add.ftz.f32 %f192, %f186, 0f3F800000;
mul.ftz.f32 %f224, %f192, %f191;
bra.uni $L__BB158_38;

$L__BB158_37:
mul.ftz.f32 %f197, %f218, 0f3F000000;
mul.ftz.f32 %f198, %f218, 0f3D372713;
fma.rn.ftz.f32 %f199, %f218, %f198, 0f3F800000;
mul.ftz.f32 %f200, %f218, 0f3F4C422A;
mul.ftz.f32 %f201, %f200, %f199;
tanh.approx.f32 %f202, %f201;
add.ftz.f32 %f203, %f202, 0f3F800000;
mul.ftz.f32 %f204, %f197, %f203;
mul.ftz.f32 %f224, %f224, %f204;
bra.uni $L__BB158_38;

$L__BB158_36:
mul.ftz.f32 %f193, %f218, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f194, %f193;
add.ftz.f32 %f195, %f194, 0f3F800000;
div.approx.ftz.f32 %f196, %f218, %f195;
mul.ftz.f32 %f224, %f224, %f196;

$L__BB158_38:
mad.lo.s32 %r176, %r8, %r30, %r1;
cvt.s64.s32 %rd119, %r176;
mul.lo.s32 %r177, %r2, %r36;
cvt.s64.s32 %rd120, %r177;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f224;

$L__BB158_39:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<36>;
.reg .b16 %rs<117>;
.reg .f32 %f<124>;
.reg .b32 %r<199>;
.reg .b64 %rd<134>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p3, %rd47, 0;
@%p3 bra $L__BB72_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r189, [%rd56];
rem.s32 %r190, %r2, %r27;
bra.uni $L__BB72_3;

$L__BB72_2:
mul.hi.u32 %r42, %r2, %r30;
add.s32 %r43, %r42, %r2;
shr.u32 %r189, %r43, %r31;
mov.u32 %r190, %r2;

$L__BB72_3:
mov.u32 %r44, %ctaid.z;
mul.hi.u32 %r45, %r44, %r36;
add.s32 %r46, %r45, %r44;
shr.u32 %r47, %r46, %r37;
mul.wide.s32 %rd5, %r47, %r39;
mul.lo.s32 %r48, %r189, %r33;
cvt.s64.s32 %rd6, %r48;
mul.lo.s32 %r49, %r1, %r28;
cvt.s64.s32 %rd7, %r49;
add.s64 %rd57, %rd6, %rd7;
add.s64 %rd58, %rd57, %rd5;
cvt.s64.s32 %rd8, %r44;
cvt.s64.s32 %rd9, %r40;
mul.lo.s32 %r50, %r190, %r34;
cvt.s64.s32 %rd10, %r50;
mul.wide.s32 %rd11, %r41, %r44;
cvta.to.global.u64 %rd59, %rd49;
setp.ne.s64 %p4, %rd49, 0;
selp.b64 %rd60, %rd59, 0, %p4;
setp.ne.s64 %p1, %rd50, 0;
and.pred %p2, %p1, %p4;
shl.b64 %rd61, %rd58, 1;
add.s64 %rd62, %rd60, %rd61;
selp.b64 %rd12, %rd62, 0, %p4;
mov.f32 %f11, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f11;}



{ cvt.rn.f16.f32 %rs113, %f11;}



{ cvt.rn.f16.f32 %rs116, %f11;}



{ cvt.rn.f16.f32 %rs115, %f11;}


mov.u32 %r8, %tid.x;
setp.ge.s32 %p5, %r8, %r26;
@%p5 bra $L__BB72_17;

not.b32 %r51, %r8;
add.s32 %r9, %r51, %r26;
shr.u32 %r52, %r9, 5;
add.s32 %r53, %r52, 1;
and.b32 %r192, %r53, 3;
@%p4 bra $L__BB72_11;
bra.uni $L__BB72_5;

$L__BB72_11:
setp.eq.s32 %p11, %r192, 0;
mov.u32 %r197, %r8;
@%p11 bra $L__BB72_14;

mul.wide.s32 %rd83, %r8, 2;
mul.lo.s64 %rd84, %rd8, %rd9;
add.s64 %rd85, %rd83, %rd84;
add.s64 %rd86, %rd85, %rd10;
shl.b64 %rd87, %rd86, 2;
add.s64 %rd130, %rd1, %rd87;
mul.wide.s32 %rd88, %r8, 4;
add.s64 %rd129, %rd12, %rd88;
add.s64 %rd89, %rd83, %rd5;
add.s64 %rd90, %rd89, %rd6;
add.s64 %rd91, %rd90, %rd7;
shl.b64 %rd92, %rd91, 1;
add.s64 %rd128, %rd2, %rd92;
mov.u32 %r197, %r8;

$L__BB72_13:
.pragma "nounroll";
ld.global.nc.u32 %r85, [%rd128];
ld.global.nc.u32 %r91, [%rd129];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd130];

{ cvt.rn.f16.f32 %rs70, %f45;}



{ cvt.rn.f16.f32 %rs69, %f44;}


mov.b32 %r86, {%rs69, %rs70};

{mul.f16x2 %r84,%r85,%r86;
}

mov.b32 %r88, {%rs114, %rs113};

{add.f16x2 %r87,%r88,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;

{ cvt.rn.f16.f32 %rs72, %f45;}



{ cvt.rn.f16.f32 %rs71, %f44;}


mov.b32 %r92, {%rs71, %rs72};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs116, %rs115};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs116, %rs115}, %r93;
add.s32 %r197, %r197, 32;
add.s64 %rd130, %rd130, 256;
add.s64 %rd129, %rd129, 128;
add.s64 %rd128, %rd128, 128;
add.s32 %r192, %r192, -1;
setp.ne.s32 %p12, %r192, 0;
@%p12 bra $L__BB72_13;

$L__BB72_14:
setp.lt.u32 %p13, %r9, 96;
@%p13 bra $L__BB72_17;

mul.wide.s32 %rd93, %r197, 2;
add.s64 %rd94, %rd7, %rd6;
add.s64 %rd95, %rd94, %rd5;
add.s64 %rd96, %rd95, %rd93;
shl.b64 %rd97, %rd96, 1;
add.s64 %rd98, %rd2, %rd97;
add.s64 %rd133, %rd98, 256;
mul.wide.s32 %rd99, %r197, 4;
add.s64 %rd100, %rd12, %rd99;
add.s64 %rd132, %rd100, 256;
mul.lo.s64 %rd101, %rd8, %rd9;
add.s64 %rd102, %rd10, %rd101;
add.s64 %rd103, %rd102, %rd93;
shl.b64 %rd104, %rd103, 2;
add.s64 %rd105, %rd1, %rd104;
add.s64 %rd131, %rd105, 512;

$L__BB72_16:
ld.global.nc.u32 %r97, [%rd133+-256];
ld.global.nc.u32 %r103, [%rd132+-256];
ld.global.nc.v2.f32 {%f62, %f63}, [%rd131+-512];

{ cvt.rn.f16.f32 %rs74, %f63;}



{ cvt.rn.f16.f32 %rs73, %f62;}


mov.b32 %r98, {%rs73, %rs74};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs114, %rs113};

{add.f16x2 %r99,%r100,%r96;
}


{ cvt.rn.f16.f32 %rs76, %f63;}



{ cvt.rn.f16.f32 %rs75, %f62;}


mov.b32 %r104, {%rs75, %rs76};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs116, %rs115};

{add.f16x2 %r105,%r106,%r102;
}

ld.global.nc.u32 %r109, [%rd133+-128];
ld.global.nc.u32 %r115, [%rd132+-128];
ld.global.nc.v2.f32 {%f64, %f65}, [%rd131+-256];

{ cvt.rn.f16.f32 %rs78, %f65;}



{ cvt.rn.f16.f32 %rs77, %f64;}


mov.b32 %r110, {%rs77, %rs78};

{mul.f16x2 %r108,%r109,%r110;
}


{add.f16x2 %r111,%r99,%r108;
}


{ cvt.rn.f16.f32 %rs80, %f65;}



{ cvt.rn.f16.f32 %rs79, %f64;}


mov.b32 %r116, {%rs79, %rs80};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}

ld.global.nc.u32 %r121, [%rd133];
ld.global.nc.u32 %r127, [%rd132];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd131];

{ cvt.rn.f16.f32 %rs82, %f67;}



{ cvt.rn.f16.f32 %rs81, %f66;}


mov.b32 %r122, {%rs81, %rs82};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}


{ cvt.rn.f16.f32 %rs84, %f67;}



{ cvt.rn.f16.f32 %rs83, %f66;}


mov.b32 %r128, {%rs83, %rs84};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}

ld.global.nc.u32 %r133, [%rd133+128];
ld.global.nc.u32 %r139, [%rd132+128];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd131+256];

{ cvt.rn.f16.f32 %rs86, %f69;}



{ cvt.rn.f16.f32 %rs85, %f68;}


mov.b32 %r134, {%rs85, %rs86};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

mov.b32 {%rs114, %rs113}, %r135;

{ cvt.rn.f16.f32 %rs88, %f69;}



{ cvt.rn.f16.f32 %rs87, %f68;}


mov.b32 %r140, {%rs87, %rs88};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs116, %rs115}, %r141;
add.s64 %rd133, %rd133, 512;
add.s64 %rd132, %rd132, 512;
add.s64 %rd131, %rd131, 1024;
add.s32 %r197, %r197, 128;
setp.lt.s32 %p14, %r197, %r26;
@%p14 bra $L__BB72_16;
bra.uni $L__BB72_17;

$L__BB72_5:
setp.eq.s32 %p7, %r192, 0;
mov.u32 %r193, %r8;
@%p7 bra $L__BB72_8;

mul.wide.s32 %rd63, %r8, 2;
mul.lo.s64 %rd64, %rd8, %rd9;
add.s64 %rd65, %rd63, %rd64;
add.s64 %rd66, %rd65, %rd10;
shl.b64 %rd67, %rd66, 2;
add.s64 %rd125, %rd1, %rd67;
add.s64 %rd68, %rd63, %rd5;
add.s64 %rd69, %rd68, %rd6;
add.s64 %rd70, %rd69, %rd7;
shl.b64 %rd71, %rd70, 1;
add.s64 %rd124, %rd2, %rd71;
mov.u32 %r193, %r8;

$L__BB72_7:
.pragma "nounroll";
ld.global.nc.u32 %r55, [%rd124];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd125];

{ cvt.rn.f16.f32 %rs59, %f23;}



{ cvt.rn.f16.f32 %rs58, %f22;}


mov.b32 %r56, {%rs58, %rs59};

{mul.f16x2 %r54,%r55,%r56;
}

mov.b32 %r58, {%rs114, %rs113};

{add.f16x2 %r57,%r58,%r54;
}

mov.b32 {%rs114, %rs113}, %r57;
add.s32 %r193, %r193, 32;
add.s64 %rd125, %rd125, 256;
add.s64 %rd124, %rd124, 128;
add.s32 %r192, %r192, -1;
setp.ne.s32 %p8, %r192, 0;
@%p8 bra $L__BB72_7;

$L__BB72_8:
setp.lt.u32 %p9, %r9, 96;
@%p9 bra $L__BB72_17;

mul.wide.s32 %rd72, %r193, 2;
add.s64 %rd73, %rd7, %rd6;
add.s64 %rd74, %rd73, %rd5;
add.s64 %rd75, %rd74, %rd72;
shl.b64 %rd76, %rd75, 1;
add.s64 %rd77, %rd2, %rd76;
add.s64 %rd127, %rd77, 256;
mul.lo.s64 %rd78, %rd8, %rd9;
add.s64 %rd79, %rd10, %rd78;
add.s64 %rd80, %rd79, %rd72;
shl.b64 %rd81, %rd80, 2;
add.s64 %rd82, %rd1, %rd81;
add.s64 %rd126, %rd82, 512;

$L__BB72_10:
ld.global.nc.u32 %r61, [%rd127+-256];
ld.global.nc.v2.f32 {%f32, %f33}, [%rd126+-512];

{ cvt.rn.f16.f32 %rs61, %f33;}



{ cvt.rn.f16.f32 %rs60, %f32;}


mov.b32 %r62, {%rs60, %rs61};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

ld.global.nc.u32 %r67, [%rd127+-128];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd126+-256];

{ cvt.rn.f16.f32 %rs63, %f35;}



{ cvt.rn.f16.f32 %rs62, %f34;}


mov.b32 %r68, {%rs62, %rs63};

{mul.f16x2 %r66,%r67,%r68;
}


{add.f16x2 %r69,%r63,%r66;
}

ld.global.nc.u32 %r73, [%rd127];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd126];

{ cvt.rn.f16.f32 %rs65, %f37;}



{ cvt.rn.f16.f32 %rs64, %f36;}


mov.b32 %r74, {%rs64, %rs65};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd127+128];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd126+256];

{ cvt.rn.f16.f32 %rs67, %f39;}



{ cvt.rn.f16.f32 %rs66, %f38;}


mov.b32 %r80, {%rs66, %rs67};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

mov.b32 {%rs114, %rs113}, %r81;
add.s64 %rd127, %rd127, 512;
add.s64 %rd126, %rd126, 1024;
add.s32 %r193, %r193, 128;
setp.lt.s32 %p10, %r193, %r26;
@%p10 bra $L__BB72_10;

$L__BB72_17:
mov.b32 %r145, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f70, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f71, high;}


setp.eq.s64 %p15, %rd49, 0;
@%p15 bra $L__BB72_19;

mov.b32 %r147, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f73, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f74, high;}


add.ftz.f32 %f11, %f73, %f74;

$L__BB72_19:
add.ftz.f32 %f75, %f70, %f71;
mov.b32 %r148, %f75;
mov.u32 %r149, 31;
mov.u32 %r150, 16;
mov.u32 %r151, -1;
shfl.sync.bfly.b32 %r152|%p16, %r148, %r150, %r149, %r151;
mov.b32 %f76, %r152;
add.ftz.f32 %f77, %f75, %f76;
mov.b32 %r153, %f77;
mov.u32 %r154, 8;
shfl.sync.bfly.b32 %r155|%p17, %r153, %r154, %r149, %r151;
mov.b32 %f78, %r155;
add.ftz.f32 %f79, %f77, %f78;
mov.b32 %r156, %f79;
mov.u32 %r157, 4;
shfl.sync.bfly.b32 %r158|%p18, %r156, %r157, %r149, %r151;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 2;
shfl.sync.bfly.b32 %r161|%p19, %r159, %r160, %r149, %r151;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 1;
shfl.sync.bfly.b32 %r164|%p20, %r162, %r163, %r149, %r151;
mov.b32 %f84, %r164;
add.ftz.f32 %f123, %f83, %f84;
@%p15 bra $L__BB72_21;

mov.b32 %r165, %f11;
shfl.sync.bfly.b32 %r169|%p22, %r165, %r150, %r149, %r151;
mov.b32 %f85, %r169;
add.ftz.f32 %f86, %f11, %f85;
mov.b32 %r170, %f86;
shfl.sync.bfly.b32 %r172|%p23, %r170, %r154, %r149, %r151;
mov.b32 %f87, %r172;
add.ftz.f32 %f88, %f86, %f87;
mov.b32 %r173, %f88;
shfl.sync.bfly.b32 %r175|%p24, %r173, %r157, %r149, %r151;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f88, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p25, %r176, %r160, %r149, %r151;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p26, %r179, %r163, %r149, %r151;
mov.b32 %f93, %r181;
add.ftz.f32 %f11, %f92, %f93;

$L__BB72_21:
cvta.to.global.u64 %rd106, %rd50;
selp.b64 %rd43, %rd106, 0, %p1;
setp.gt.s32 %p27, %r8, 0;
@%p27 bra $L__BB72_34;

setp.eq.s64 %p28, %rd48, 0;
setp.ne.s64 %p29, %rd48, 0;
selp.b32 %r182, %r2, %r189, %p3;
mul.lo.s32 %r183, %r182, %r35;
cvt.s64.s32 %rd107, %r183;
add.s64 %rd108, %rd11, %rd107;
mul.lo.s32 %r184, %r2, %r35;
cvt.s64.s32 %rd44, %r184;
cvta.to.global.u64 %rd109, %rd48;
selp.b64 %rd110, %rd109, 0, %p29;
shl.b64 %rd111, %rd108, 2;
add.s64 %rd112, %rd110, %rd111;
selp.b64 %rd45, %rd112, 0, %p29;
add.s64 %rd113, %rd43, %rd111;
selp.b64 %rd46, %rd113, %rd43, %p2;
@%p28 bra $L__BB72_24;

mad.lo.s32 %r185, %r8, %r29, %r1;
mul.wide.s32 %rd114, %r185, 4;
add.s64 %rd115, %rd45, %rd114;
ld.global.nc.f32 %f94, [%rd115];
add.ftz.f32 %f123, %f123, %f94;

$L__BB72_24:
@%p15 bra $L__BB72_33;

not.pred %p32, %p2;
@%p32 bra $L__BB72_27;

mad.lo.s32 %r186, %r8, %r29, %r1;
mul.wide.s32 %rd116, %r186, 4;
add.s64 %rd117, %rd46, %rd116;
ld.global.nc.f32 %f95, [%rd117];
add.ftz.f32 %f11, %f11, %f95;

$L__BB72_27:
setp.eq.s32 %p33, %r25, 1;
@%p33 bra $L__BB72_32;

setp.eq.s32 %p34, %r25, 2;
@%p34 bra $L__BB72_31;

setp.ne.s32 %p35, %r25, 3;
@%p35 bra $L__BB72_33;

mov.f32 %f96, 0f40E00000;
min.ftz.f32 %f97, %f11, %f96;
min.ftz.f32 %f98, %f123, %f96;
mov.f32 %f99, 0fC0E00000;
max.ftz.f32 %f100, %f98, %f99;
mul.ftz.f32 %f101, %f97, 0f3FD9DB23;
mul.ftz.f32 %f102, %f101, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f97, %f104;
add.ftz.f32 %f106, %f100, 0f3F800000;
mul.ftz.f32 %f123, %f106, %f105;
bra.uni $L__BB72_33;

$L__BB72_32:
mul.ftz.f32 %f111, %f11, 0f3F000000;
mul.ftz.f32 %f112, %f11, 0f3D372713;
fma.rn.ftz.f32 %f113, %f11, %f112, 0f3F800000;
mul.ftz.f32 %f114, %f11, 0f3F4C422A;
mul.ftz.f32 %f115, %f114, %f113;
tanh.approx.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
mul.ftz.f32 %f118, %f111, %f117;
mul.ftz.f32 %f123, %f123, %f118;
bra.uni $L__BB72_33;

$L__BB72_31:
mul.ftz.f32 %f107, %f11, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f108, %f107;
add.ftz.f32 %f109, %f108, 0f3F800000;
div.approx.ftz.f32 %f110, %f11, %f109;
mul.ftz.f32 %f123, %f123, %f110;

$L__BB72_33:
mad.lo.s32 %r188, %r8, %r29, %r1;
cvt.s64.s32 %rd118, %r188;
add.s64 %rd119, %rd44, %rd118;
add.s64 %rd120, %rd119, %rd11;
cvta.to.global.u64 %rd121, %rd51;
shl.b64 %rd122, %rd120, 2;
add.s64 %rd123, %rd121, %rd122;
st.global.f32 [%rd123], %f123;

$L__BB72_34:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB74_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB74_3;

$L__BB74_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB74_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB74_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB74_6;

st.shared.u32 [%r9+128], %r55;

$L__BB74_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB74_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
shr.u32 %r58, %r10, 6;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB74_14;
bra.uni $L__BB74_8;

$L__BB74_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB74_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.u32 %r243, %r8;

$L__BB74_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd130];
ld.global.nc.u32 %r97, [%rd131];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd132];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 64;
add.s64 %rd132, %rd132, 512;
add.s64 %rd131, %rd131, 256;
add.s64 %rd130, %rd130, 256;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB74_16;

$L__BB74_17:
setp.lt.u32 %p16, %r10, 192;
@%p16 bra $L__BB74_20;

mul.wide.s32 %rd94, %r243, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 512;
mul.wide.s32 %rd100, %r243, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 512;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 1024;

$L__BB74_19:
ld.global.nc.u32 %r103, [%rd135+-512];
ld.global.nc.u32 %r109, [%rd134+-512];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd133+-1024];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd135+-256];
ld.global.nc.u32 %r121, [%rd134+-256];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd133+-512];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd135];
ld.global.nc.u32 %r133, [%rd134];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd133];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd135+256];
ld.global.nc.u32 %r145, [%rd134+256];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd133+512];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd135, %rd135, 1024;
add.s64 %rd134, %rd134, 1024;
add.s64 %rd133, %rd133, 2048;
add.s32 %r243, %r243, 256;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB74_19;
bra.uni $L__BB74_20;

$L__BB74_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB74_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.u32 %r239, %r8;

$L__BB74_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd126];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd127];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 64;
add.s64 %rd127, %rd127, 512;
add.s64 %rd126, %rd126, 256;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB74_10;

$L__BB74_11:
setp.lt.u32 %p12, %r10, 192;
@%p12 bra $L__BB74_20;

mul.wide.s32 %rd73, %r239, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 512;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 1024;

$L__BB74_13:
ld.global.nc.u32 %r67, [%rd129+-512];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd128+-1024];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd129+-256];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd128+-512];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd129];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd128];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd129+256];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd128+512];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd129, %rd129, 1024;
add.s64 %rd128, %rd128, 2048;
add.s32 %r239, %r239, 256;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB74_13;

$L__BB74_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB74_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB74_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB74_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB74_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB74_26;

st.shared.f32 [%r26+128], %f144;

$L__BB74_26:
bar.sync 0;
@%p5 bra $L__BB74_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB74_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB74_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB74_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd107, %r229;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB74_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p46;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p46;
mul.wide.s32 %rd113, %r230, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f118, [%rd114];
add.ftz.f32 %f149, %f149, %f118;

$L__BB74_32:
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p18 bra $L__BB74_41;

not.pred %p48, %p3;
@%p48 bra $L__BB74_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd117, %r231, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f119, [%rd118];
add.ftz.f32 %f144, %f144, %f119;

$L__BB74_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB74_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB74_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB74_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB74_41;

$L__BB74_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB74_41;

$L__BB74_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB74_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd119, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd120, %r234;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f149;

$L__BB74_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB76_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB76_3;

$L__BB76_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB76_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB76_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB76_6;

st.shared.u32 [%r9+128], %r55;

$L__BB76_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB76_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
mul.wide.u32 %rd64, %r10, -1431655765;
shr.u64 %rd65, %rd64, 38;
cvt.u32.u64 %r58, %rd65;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB76_14;
bra.uni $L__BB76_8;

$L__BB76_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB76_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.u32 %r243, %r8;

$L__BB76_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd132];
ld.global.nc.u32 %r97, [%rd133];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd134];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 96;
add.s64 %rd134, %rd134, 768;
add.s64 %rd133, %rd133, 384;
add.s64 %rd132, %rd132, 384;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB76_16;

$L__BB76_17:
setp.lt.u32 %p16, %r10, 288;
@%p16 bra $L__BB76_20;

mul.wide.s32 %rd96, %r243, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 768;
mul.wide.s32 %rd102, %r243, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 768;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 1536;

$L__BB76_19:
ld.global.nc.u32 %r103, [%rd137+-768];
ld.global.nc.u32 %r109, [%rd136+-768];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd135+-1536];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd137+-384];
ld.global.nc.u32 %r121, [%rd136+-384];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd135+-768];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd137];
ld.global.nc.u32 %r133, [%rd136];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd135];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd137+384];
ld.global.nc.u32 %r145, [%rd136+384];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd135+768];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd137, %rd137, 1536;
add.s64 %rd136, %rd136, 1536;
add.s64 %rd135, %rd135, 3072;
add.s32 %r243, %r243, 384;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB76_19;
bra.uni $L__BB76_20;

$L__BB76_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB76_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.u32 %r239, %r8;

$L__BB76_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd128];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd129];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 96;
add.s64 %rd129, %rd129, 768;
add.s64 %rd128, %rd128, 384;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB76_10;

$L__BB76_11:
setp.lt.u32 %p12, %r10, 288;
@%p12 bra $L__BB76_20;

mul.wide.s32 %rd75, %r239, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 768;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 1536;

$L__BB76_13:
ld.global.nc.u32 %r67, [%rd131+-768];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd130+-1536];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd131+-384];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd130+-768];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd131];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd130];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd131+384];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd130+768];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd131, %rd131, 1536;
add.s64 %rd130, %rd130, 3072;
add.s32 %r239, %r239, 384;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB76_13;

$L__BB76_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB76_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB76_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB76_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB76_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB76_26;

st.shared.f32 [%r26+128], %f144;

$L__BB76_26:
bar.sync 0;
@%p5 bra $L__BB76_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB76_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB76_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB76_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd109, %r229;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB76_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p46;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p46;
mul.wide.s32 %rd115, %r230, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f118, [%rd116];
add.ftz.f32 %f149, %f149, %f118;

$L__BB76_32:
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p18 bra $L__BB76_41;

not.pred %p48, %p3;
@%p48 bra $L__BB76_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd119, %r231, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f119, [%rd120];
add.ftz.f32 %f144, %f144, %f119;

$L__BB76_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB76_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB76_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB76_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB76_41;

$L__BB76_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB76_41;

$L__BB76_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB76_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd121, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd122, %r234;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f149;

$L__BB76_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB78_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB78_3;

$L__BB78_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB78_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB78_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB78_6;

st.shared.u32 [%r9+128], %r55;

$L__BB78_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB78_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
shr.u32 %r58, %r10, 7;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB78_14;
bra.uni $L__BB78_8;

$L__BB78_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB78_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.u32 %r243, %r8;

$L__BB78_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd130];
ld.global.nc.u32 %r97, [%rd131];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd132];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 128;
add.s64 %rd132, %rd132, 1024;
add.s64 %rd131, %rd131, 512;
add.s64 %rd130, %rd130, 512;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB78_16;

$L__BB78_17:
setp.lt.u32 %p16, %r10, 384;
@%p16 bra $L__BB78_20;

mul.wide.s32 %rd94, %r243, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 1024;
mul.wide.s32 %rd100, %r243, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 1024;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 2048;

$L__BB78_19:
ld.global.nc.u32 %r103, [%rd135+-1024];
ld.global.nc.u32 %r109, [%rd134+-1024];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd133+-2048];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd135+-512];
ld.global.nc.u32 %r121, [%rd134+-512];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd133+-1024];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd135];
ld.global.nc.u32 %r133, [%rd134];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd133];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd135+512];
ld.global.nc.u32 %r145, [%rd134+512];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd133+1024];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd135, %rd135, 2048;
add.s64 %rd134, %rd134, 2048;
add.s64 %rd133, %rd133, 4096;
add.s32 %r243, %r243, 512;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB78_19;
bra.uni $L__BB78_20;

$L__BB78_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB78_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.u32 %r239, %r8;

$L__BB78_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd126];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd127];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 128;
add.s64 %rd127, %rd127, 1024;
add.s64 %rd126, %rd126, 512;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB78_10;

$L__BB78_11:
setp.lt.u32 %p12, %r10, 384;
@%p12 bra $L__BB78_20;

mul.wide.s32 %rd73, %r239, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 1024;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 2048;

$L__BB78_13:
ld.global.nc.u32 %r67, [%rd129+-1024];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd128+-2048];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd129+-512];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd128+-1024];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd129];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd128];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd129+512];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd128+1024];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd129, %rd129, 2048;
add.s64 %rd128, %rd128, 4096;
add.s32 %r239, %r239, 512;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB78_13;

$L__BB78_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB78_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB78_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB78_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB78_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB78_26;

st.shared.f32 [%r26+128], %f144;

$L__BB78_26:
bar.sync 0;
@%p5 bra $L__BB78_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB78_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB78_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB78_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd107, %r229;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB78_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p46;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p46;
mul.wide.s32 %rd113, %r230, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f118, [%rd114];
add.ftz.f32 %f149, %f149, %f118;

$L__BB78_32:
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p18 bra $L__BB78_41;

not.pred %p48, %p3;
@%p48 bra $L__BB78_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd117, %r231, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f119, [%rd118];
add.ftz.f32 %f144, %f144, %f119;

$L__BB78_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB78_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB78_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB78_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB78_41;

$L__BB78_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB78_41;

$L__BB78_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB78_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd119, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd120, %r234;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f149;

$L__BB78_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB80_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB80_3;

$L__BB80_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB80_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB80_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB80_6;

st.shared.u32 [%r9+128], %r55;

$L__BB80_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB80_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
mul.wide.u32 %rd64, %r10, -858993459;
shr.u64 %rd65, %rd64, 39;
cvt.u32.u64 %r58, %rd65;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB80_14;
bra.uni $L__BB80_8;

$L__BB80_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB80_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.u32 %r243, %r8;

$L__BB80_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd132];
ld.global.nc.u32 %r97, [%rd133];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd134];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 160;
add.s64 %rd134, %rd134, 1280;
add.s64 %rd133, %rd133, 640;
add.s64 %rd132, %rd132, 640;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB80_16;

$L__BB80_17:
setp.lt.u32 %p16, %r10, 480;
@%p16 bra $L__BB80_20;

mul.wide.s32 %rd96, %r243, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1280;
mul.wide.s32 %rd102, %r243, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1280;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 2560;

$L__BB80_19:
ld.global.nc.u32 %r103, [%rd137+-1280];
ld.global.nc.u32 %r109, [%rd136+-1280];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd135+-2560];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd137+-640];
ld.global.nc.u32 %r121, [%rd136+-640];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd135+-1280];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd137];
ld.global.nc.u32 %r133, [%rd136];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd135];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd137+640];
ld.global.nc.u32 %r145, [%rd136+640];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd135+1280];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd137, %rd137, 2560;
add.s64 %rd136, %rd136, 2560;
add.s64 %rd135, %rd135, 5120;
add.s32 %r243, %r243, 640;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB80_19;
bra.uni $L__BB80_20;

$L__BB80_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB80_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.u32 %r239, %r8;

$L__BB80_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd128];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd129];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 160;
add.s64 %rd129, %rd129, 1280;
add.s64 %rd128, %rd128, 640;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB80_10;

$L__BB80_11:
setp.lt.u32 %p12, %r10, 480;
@%p12 bra $L__BB80_20;

mul.wide.s32 %rd75, %r239, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1280;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 2560;

$L__BB80_13:
ld.global.nc.u32 %r67, [%rd131+-1280];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd130+-2560];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd131+-640];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd130+-1280];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd131];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd130];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd131+640];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd130+1280];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd131, %rd131, 2560;
add.s64 %rd130, %rd130, 5120;
add.s32 %r239, %r239, 640;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB80_13;

$L__BB80_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB80_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB80_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB80_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB80_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB80_26;

st.shared.f32 [%r26+128], %f144;

$L__BB80_26:
bar.sync 0;
@%p5 bra $L__BB80_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB80_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB80_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB80_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd109, %r229;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB80_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p46;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p46;
mul.wide.s32 %rd115, %r230, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f118, [%rd116];
add.ftz.f32 %f149, %f149, %f118;

$L__BB80_32:
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p18 bra $L__BB80_41;

not.pred %p48, %p3;
@%p48 bra $L__BB80_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd119, %r231, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f119, [%rd120];
add.ftz.f32 %f144, %f144, %f119;

$L__BB80_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB80_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB80_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB80_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB80_41;

$L__BB80_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB80_41;

$L__BB80_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB80_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd121, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd122, %r234;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f149;

$L__BB80_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB82_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB82_3;

$L__BB82_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB82_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB82_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB82_6;

st.shared.u32 [%r9+128], %r55;

$L__BB82_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB82_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
mul.wide.u32 %rd64, %r10, -1431655765;
shr.u64 %rd65, %rd64, 39;
cvt.u32.u64 %r58, %rd65;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB82_14;
bra.uni $L__BB82_8;

$L__BB82_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB82_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.u32 %r243, %r8;

$L__BB82_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd132];
ld.global.nc.u32 %r97, [%rd133];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd134];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 192;
add.s64 %rd134, %rd134, 1536;
add.s64 %rd133, %rd133, 768;
add.s64 %rd132, %rd132, 768;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB82_16;

$L__BB82_17:
setp.lt.u32 %p16, %r10, 576;
@%p16 bra $L__BB82_20;

mul.wide.s32 %rd96, %r243, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1536;
mul.wide.s32 %rd102, %r243, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1536;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 3072;

$L__BB82_19:
ld.global.nc.u32 %r103, [%rd137+-1536];
ld.global.nc.u32 %r109, [%rd136+-1536];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd135+-3072];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd137+-768];
ld.global.nc.u32 %r121, [%rd136+-768];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd135+-1536];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd137];
ld.global.nc.u32 %r133, [%rd136];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd135];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd137+768];
ld.global.nc.u32 %r145, [%rd136+768];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd135+1536];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd137, %rd137, 3072;
add.s64 %rd136, %rd136, 3072;
add.s64 %rd135, %rd135, 6144;
add.s32 %r243, %r243, 768;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB82_19;
bra.uni $L__BB82_20;

$L__BB82_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB82_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.u32 %r239, %r8;

$L__BB82_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd128];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd129];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 192;
add.s64 %rd129, %rd129, 1536;
add.s64 %rd128, %rd128, 768;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB82_10;

$L__BB82_11:
setp.lt.u32 %p12, %r10, 576;
@%p12 bra $L__BB82_20;

mul.wide.s32 %rd75, %r239, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1536;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 3072;

$L__BB82_13:
ld.global.nc.u32 %r67, [%rd131+-1536];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd130+-3072];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd131+-768];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd130+-1536];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd131];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd130];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd131+768];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd130+1536];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd131, %rd131, 3072;
add.s64 %rd130, %rd130, 6144;
add.s32 %r239, %r239, 768;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB82_13;

$L__BB82_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB82_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB82_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB82_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB82_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB82_26;

st.shared.f32 [%r26+128], %f144;

$L__BB82_26:
bar.sync 0;
@%p5 bra $L__BB82_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB82_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB82_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB82_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd109, %r229;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB82_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p46;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p46;
mul.wide.s32 %rd115, %r230, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f118, [%rd116];
add.ftz.f32 %f149, %f149, %f118;

$L__BB82_32:
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p18 bra $L__BB82_41;

not.pred %p48, %p3;
@%p48 bra $L__BB82_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd119, %r231, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f119, [%rd120];
add.ftz.f32 %f144, %f144, %f119;

$L__BB82_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB82_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB82_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB82_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB82_41;

$L__BB82_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB82_41;

$L__BB82_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB82_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd121, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd122, %r234;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f149;

$L__BB82_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<246>;
.reg .b64 %rd<138>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB84_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r236, [%rd56];
rem.s32 %r237, %r2, %r29;
bra.uni $L__BB84_3;

$L__BB84_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r236, %r45, %r33;
mov.u32 %r237, %r2;

$L__BB84_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r236, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r237, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB84_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB84_6;

st.shared.u32 [%r9+128], %r55;

$L__BB84_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB84_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
shr.u32 %r58, %r10, 5;
mul.wide.u32 %rd64, %r58, 613566757;
shr.u64 %rd65, %rd64, 32;
cvt.u32.u64 %r59, %rd65;
add.s32 %r60, %r59, 1;
and.b32 %r239, %r60, 3;
@%p1 bra $L__BB84_14;
bra.uni $L__BB84_8;

$L__BB84_14:
setp.eq.s32 %p14, %r239, 0;
mov.u32 %r244, %r8;
@%p14 bra $L__BB84_17;

mul.wide.s32 %rd86, %r8, 2;
mul.lo.s64 %rd87, %rd8, %rd9;
add.s64 %rd88, %rd86, %rd87;
add.s64 %rd89, %rd88, %rd10;
shl.b64 %rd90, %rd89, 2;
add.s64 %rd134, %rd1, %rd90;
mul.wide.s32 %rd91, %r8, 4;
add.s64 %rd133, %rd13, %rd91;
add.s64 %rd92, %rd86, %rd5;
add.s64 %rd93, %rd92, %rd6;
add.s64 %rd94, %rd93, %rd7;
shl.b64 %rd95, %rd94, 1;
add.s64 %rd132, %rd2, %rd95;
mov.u32 %r244, %r8;

$L__BB84_16:
.pragma "nounroll";
ld.global.nc.u32 %r92, [%rd132];
ld.global.nc.u32 %r98, [%rd133];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd134];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r93, {%rs69, %rs70};

{mul.f16x2 %r91,%r92,%r93;
}

mov.b32 %r95, {%rs114, %rs113};

{add.f16x2 %r94,%r95,%r91;
}

mov.b32 {%rs114, %rs113}, %r94;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r99, {%rs71, %rs72};

{mul.f16x2 %r97,%r98,%r99;
}

mov.b32 %r101, {%rs116, %rs115};

{add.f16x2 %r100,%r101,%r97;
}

mov.b32 {%rs116, %rs115}, %r100;
add.s32 %r244, %r244, 224;
add.s64 %rd134, %rd134, 1792;
add.s64 %rd133, %rd133, 896;
add.s64 %rd132, %rd132, 896;
add.s32 %r239, %r239, -1;
setp.ne.s32 %p15, %r239, 0;
@%p15 bra $L__BB84_16;

$L__BB84_17:
setp.lt.u32 %p16, %r10, 672;
@%p16 bra $L__BB84_20;

mul.wide.s32 %rd96, %r244, 2;
add.s64 %rd97, %rd7, %rd6;
add.s64 %rd98, %rd97, %rd5;
add.s64 %rd99, %rd98, %rd96;
shl.b64 %rd100, %rd99, 1;
add.s64 %rd101, %rd2, %rd100;
add.s64 %rd137, %rd101, 1792;
mul.wide.s32 %rd102, %r244, 4;
add.s64 %rd103, %rd13, %rd102;
add.s64 %rd136, %rd103, 1792;
mul.lo.s64 %rd104, %rd8, %rd9;
add.s64 %rd105, %rd10, %rd104;
add.s64 %rd106, %rd105, %rd96;
shl.b64 %rd107, %rd106, 2;
add.s64 %rd108, %rd1, %rd107;
add.s64 %rd135, %rd108, 3584;

$L__BB84_19:
ld.global.nc.u32 %r104, [%rd137+-1792];
ld.global.nc.u32 %r110, [%rd136+-1792];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd135+-3584];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r105, {%rs73, %rs74};

{mul.f16x2 %r103,%r104,%r105;
}

mov.b32 %r107, {%rs114, %rs113};

{add.f16x2 %r106,%r107,%r103;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r111, {%rs75, %rs76};

{mul.f16x2 %r109,%r110,%r111;
}

mov.b32 %r113, {%rs116, %rs115};

{add.f16x2 %r112,%r113,%r109;
}

ld.global.nc.u32 %r116, [%rd137+-896];
ld.global.nc.u32 %r122, [%rd136+-896];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd135+-1792];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r117, {%rs77, %rs78};

{mul.f16x2 %r115,%r116,%r117;
}


{add.f16x2 %r118,%r106,%r115;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r123, {%rs79, %rs80};

{mul.f16x2 %r121,%r122,%r123;
}


{add.f16x2 %r124,%r112,%r121;
}

ld.global.nc.u32 %r128, [%rd137];
ld.global.nc.u32 %r134, [%rd136];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd135];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r129, {%rs81, %rs82};

{mul.f16x2 %r127,%r128,%r129;
}


{add.f16x2 %r130,%r118,%r127;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r135, {%rs83, %rs84};

{mul.f16x2 %r133,%r134,%r135;
}


{add.f16x2 %r136,%r124,%r133;
}

ld.global.nc.u32 %r140, [%rd137+896];
ld.global.nc.u32 %r146, [%rd136+896];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd135+1792];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r141, {%rs85, %rs86};

{mul.f16x2 %r139,%r140,%r141;
}


{add.f16x2 %r142,%r130,%r139;
}

mov.b32 {%rs114, %rs113}, %r142;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r147, {%rs87, %rs88};

{mul.f16x2 %r145,%r146,%r147;
}


{add.f16x2 %r148,%r136,%r145;
}

mov.b32 {%rs116, %rs115}, %r148;
add.s64 %rd137, %rd137, 3584;
add.s64 %rd136, %rd136, 3584;
add.s64 %rd135, %rd135, 7168;
add.s32 %r244, %r244, 896;
setp.lt.s32 %p17, %r244, %r28;
@%p17 bra $L__BB84_19;
bra.uni $L__BB84_20;

$L__BB84_8:
setp.eq.s32 %p10, %r239, 0;
mov.u32 %r240, %r8;
@%p10 bra $L__BB84_11;

mul.wide.s32 %rd66, %r8, 2;
mul.lo.s64 %rd67, %rd8, %rd9;
add.s64 %rd68, %rd66, %rd67;
add.s64 %rd69, %rd68, %rd10;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd129, %rd1, %rd70;
add.s64 %rd71, %rd66, %rd5;
add.s64 %rd72, %rd71, %rd6;
add.s64 %rd73, %rd72, %rd7;
shl.b64 %rd74, %rd73, 1;
add.s64 %rd128, %rd2, %rd74;
mov.u32 %r240, %r8;

$L__BB84_10:
.pragma "nounroll";
ld.global.nc.u32 %r62, [%rd128];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd129];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r63, {%rs58, %rs59};

{mul.f16x2 %r61,%r62,%r63;
}

mov.b32 %r65, {%rs114, %rs113};

{add.f16x2 %r64,%r65,%r61;
}

mov.b32 {%rs114, %rs113}, %r64;
add.s32 %r240, %r240, 224;
add.s64 %rd129, %rd129, 1792;
add.s64 %rd128, %rd128, 896;
add.s32 %r239, %r239, -1;
setp.ne.s32 %p11, %r239, 0;
@%p11 bra $L__BB84_10;

$L__BB84_11:
setp.lt.u32 %p12, %r10, 672;
@%p12 bra $L__BB84_20;

mul.wide.s32 %rd75, %r240, 2;
add.s64 %rd76, %rd7, %rd6;
add.s64 %rd77, %rd76, %rd5;
add.s64 %rd78, %rd77, %rd75;
shl.b64 %rd79, %rd78, 1;
add.s64 %rd80, %rd2, %rd79;
add.s64 %rd131, %rd80, 1792;
mul.lo.s64 %rd81, %rd8, %rd9;
add.s64 %rd82, %rd10, %rd81;
add.s64 %rd83, %rd82, %rd75;
shl.b64 %rd84, %rd83, 2;
add.s64 %rd85, %rd1, %rd84;
add.s64 %rd130, %rd85, 3584;

$L__BB84_13:
ld.global.nc.u32 %r68, [%rd131+-1792];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd130+-3584];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r69, {%rs60, %rs61};

{mul.f16x2 %r67,%r68,%r69;
}

mov.b32 %r71, {%rs114, %rs113};

{add.f16x2 %r70,%r71,%r67;
}

ld.global.nc.u32 %r74, [%rd131+-896];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd130+-1792];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r75, {%rs62, %rs63};

{mul.f16x2 %r73,%r74,%r75;
}


{add.f16x2 %r76,%r70,%r73;
}

ld.global.nc.u32 %r80, [%rd131];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd130];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r81, {%rs64, %rs65};

{mul.f16x2 %r79,%r80,%r81;
}


{add.f16x2 %r82,%r76,%r79;
}

ld.global.nc.u32 %r86, [%rd131+896];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd130+1792];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r87, {%rs66, %rs67};

{mul.f16x2 %r85,%r86,%r87;
}


{add.f16x2 %r88,%r82,%r85;
}

mov.b32 {%rs114, %rs113}, %r88;
add.s64 %rd131, %rd131, 3584;
add.s64 %rd130, %rd130, 7168;
add.s32 %r240, %r240, 896;
setp.lt.s32 %p13, %r240, %r28;
@%p13 bra $L__BB84_13;

$L__BB84_20:
mov.b32 %r152, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB84_22;

mov.b32 %r154, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB84_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r155, %f79;
mov.u32 %r156, 31;
mov.u32 %r157, 16;
mov.u32 %r158, -1;
shfl.sync.bfly.b32 %r159|%p19, %r155, %r157, %r156, %r158;
mov.b32 %f80, %r159;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r160, %f81;
mov.u32 %r161, 8;
shfl.sync.bfly.b32 %r162|%p20, %r160, %r161, %r156, %r158;
mov.b32 %f82, %r162;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r163, %f83;
mov.u32 %r164, 4;
shfl.sync.bfly.b32 %r165|%p21, %r163, %r164, %r156, %r158;
mov.b32 %f84, %r165;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r166, %f85;
mov.u32 %r167, 2;
shfl.sync.bfly.b32 %r168|%p22, %r166, %r167, %r156, %r158;
mov.b32 %f86, %r168;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r169, %f87;
mov.u32 %r170, 1;
shfl.sync.bfly.b32 %r171|%p23, %r169, %r170, %r156, %r158;
mov.b32 %f88, %r171;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB84_24;

mov.b32 %r172, %f144;
shfl.sync.bfly.b32 %r176|%p25, %r172, %r157, %r156, %r158;
mov.b32 %f89, %r176;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r177, %f90;
shfl.sync.bfly.b32 %r179|%p26, %r177, %r161, %r156, %r158;
mov.b32 %f91, %r179;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r180, %f92;
shfl.sync.bfly.b32 %r182|%p27, %r180, %r164, %r156, %r158;
mov.b32 %f93, %r182;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r183, %f94;
shfl.sync.bfly.b32 %r185|%p28, %r183, %r167, %r156, %r158;
mov.b32 %f95, %r185;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r186, %f96;
shfl.sync.bfly.b32 %r188|%p29, %r186, %r170, %r156, %r158;
mov.b32 %f97, %r188;
add.ftz.f32 %f144, %f96, %f97;

$L__BB84_24:
shr.s32 %r189, %r8, 31;
shr.u32 %r190, %r189, 27;
add.s32 %r191, %r8, %r190;
shr.s32 %r192, %r191, 5;
shl.b32 %r193, %r192, 2;
add.s32 %r26, %r54, %r193;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB84_26;

st.shared.f32 [%r26+128], %f144;

$L__BB84_26:
bar.sync 0;
@%p5 bra $L__BB84_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r195, %f98;
mov.u32 %r196, 31;
mov.u32 %r197, 16;
mov.u32 %r198, -1;
shfl.sync.bfly.b32 %r199|%p33, %r195, %r197, %r196, %r198;
mov.b32 %f99, %r199;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r200, %f100;
mov.u32 %r201, 8;
shfl.sync.bfly.b32 %r202|%p34, %r200, %r201, %r196, %r198;
mov.b32 %f101, %r202;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r203, %f102;
mov.u32 %r204, 4;
shfl.sync.bfly.b32 %r205|%p35, %r203, %r204, %r196, %r198;
mov.b32 %f103, %r205;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r206, %f104;
mov.u32 %r207, 2;
shfl.sync.bfly.b32 %r208|%p36, %r206, %r207, %r196, %r198;
mov.b32 %f105, %r208;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r209, %f106;
mov.u32 %r210, 1;
shfl.sync.bfly.b32 %r211|%p37, %r209, %r210, %r196, %r198;
mov.b32 %f107, %r211;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB84_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r212, %f108;
shfl.sync.bfly.b32 %r216|%p38, %r212, %r197, %r196, %r198;
mov.b32 %f109, %r216;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r217, %f110;
shfl.sync.bfly.b32 %r219|%p39, %r217, %r201, %r196, %r198;
mov.b32 %f111, %r219;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r220, %f112;
shfl.sync.bfly.b32 %r222|%p40, %r220, %r204, %r196, %r198;
mov.b32 %f113, %r222;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r223, %f114;
shfl.sync.bfly.b32 %r225|%p41, %r223, %r207, %r196, %r198;
mov.b32 %f115, %r225;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r226, %f116;
shfl.sync.bfly.b32 %r228|%p42, %r226, %r210, %r196, %r198;
mov.b32 %f117, %r228;
add.ftz.f32 %f144, %f116, %f117;

$L__BB84_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB84_42;

selp.b32 %r229, %r2, %r236, %p4;
mul.lo.s32 %r230, %r229, %r37;
cvt.s64.s32 %rd109, %r230;
add.s64 %rd45, %rd11, %rd109;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB84_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r231, %r8, %r31, %r1;
cvta.to.global.u64 %rd110, %rd48;
selp.b64 %rd111, %rd110, 0, %p46;
shl.b64 %rd112, %rd45, 2;
add.s64 %rd113, %rd111, %rd112;
selp.b64 %rd114, %rd113, 0, %p46;
mul.wide.s32 %rd115, %r231, 4;
add.s64 %rd116, %rd114, %rd115;
ld.global.nc.f32 %f118, [%rd116];
add.ftz.f32 %f149, %f149, %f118;

$L__BB84_32:
shl.b64 %rd117, %rd45, 2;
add.s64 %rd118, %rd12, %rd117;
selp.b64 %rd46, %rd118, %rd12, %p3;
@%p18 bra $L__BB84_41;

not.pred %p48, %p3;
@%p48 bra $L__BB84_35;

mad.lo.s32 %r232, %r8, %r31, %r1;
mul.wide.s32 %rd119, %r232, 4;
add.s64 %rd120, %rd46, %rd119;
ld.global.nc.f32 %f119, [%rd120];
add.ftz.f32 %f144, %f144, %f119;

$L__BB84_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB84_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB84_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB84_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB84_41;

$L__BB84_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB84_41;

$L__BB84_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB84_41:
mad.lo.s32 %r234, %r8, %r31, %r1;
cvt.s64.s32 %rd121, %r234;
mul.lo.s32 %r235, %r2, %r37;
cvt.s64.s32 %rd122, %r235;
add.s64 %rd123, %rd122, %rd121;
add.s64 %rd124, %rd123, %rd11;
cvta.to.global.u64 %rd125, %rd51;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd125, %rd126;
st.global.f32 [%rd127], %f149;

$L__BB84_42:
ret;

}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<52>;
.reg .b16 %rs<117>;
.reg .f32 %f<150>;
.reg .b32 %r<245>;
.reg .b64 %rd<136>;


ld.param.u64 %rd52, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd53, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd51, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
cvta.to.global.u64 %rd1, %rd53;
cvta.to.global.u64 %rd2, %rd52;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p4, %rd47, 0;
@%p4 bra $L__BB86_2;

cvta.to.global.u64 %rd54, %rd47;
mul.wide.s32 %rd55, %r2, 4;
add.s64 %rd56, %rd54, %rd55;
ld.global.nc.u32 %r235, [%rd56];
rem.s32 %r236, %r2, %r29;
bra.uni $L__BB86_3;

$L__BB86_2:
mul.hi.u32 %r44, %r2, %r32;
add.s32 %r45, %r44, %r2;
shr.u32 %r235, %r45, %r33;
mov.u32 %r236, %r2;

$L__BB86_3:
mov.u32 %r46, %ctaid.z;
mul.hi.u32 %r47, %r46, %r38;
add.s32 %r48, %r47, %r46;
shr.u32 %r49, %r48, %r39;
mul.wide.s32 %rd5, %r49, %r41;
mul.lo.s32 %r50, %r235, %r35;
cvt.s64.s32 %rd6, %r50;
mul.lo.s32 %r51, %r1, %r30;
cvt.s64.s32 %rd7, %r51;
cvt.s64.s32 %rd8, %r46;
cvt.s64.s32 %rd9, %r42;
mul.lo.s32 %r52, %r236, %r36;
cvt.s64.s32 %rd10, %r52;
mul.wide.s32 %rd11, %r43, %r46;
setp.ne.s64 %p1, %rd49, 0;
setp.ne.s64 %p2, %rd50, 0;
and.pred %p3, %p2, %p1;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p5, %r8, 31;
shl.b32 %r53, %r8, 2;
mov.u32 %r54, data_mmv;
add.s32 %r9, %r54, %r53;
@%p5 bra $L__BB86_6;

setp.eq.s64 %p6, %rd49, 0;
mov.u32 %r55, 0;
st.shared.u32 [%r9], %r55;
@%p6 bra $L__BB86_6;

st.shared.u32 [%r9+128], %r55;

$L__BB86_6:
cvta.to.global.u64 %rd57, %rd50;
selp.b64 %rd12, %rd57, 0, %p2;
bar.sync 0;
cvta.to.global.u64 %rd58, %rd49;
selp.b64 %rd59, %rd58, 0, %p1;
add.s64 %rd60, %rd6, %rd7;
add.s64 %rd61, %rd60, %rd5;
shl.b64 %rd62, %rd61, 1;
add.s64 %rd63, %rd59, %rd62;
selp.b64 %rd13, %rd63, 0, %p1;
mov.f32 %f144, 0f00000000;

{ cvt.rn.f16.f32 %rs114, %f144;}



{ cvt.rn.f16.f32 %rs113, %f144;}



{ cvt.rn.f16.f32 %rs116, %f144;}



{ cvt.rn.f16.f32 %rs115, %f144;}


setp.ge.s32 %p8, %r8, %r28;
@%p8 bra $L__BB86_20;

not.b32 %r57, %r8;
add.s32 %r10, %r57, %r28;
shr.u32 %r58, %r10, 8;
add.s32 %r59, %r58, 1;
and.b32 %r238, %r59, 3;
@%p1 bra $L__BB86_14;
bra.uni $L__BB86_8;

$L__BB86_14:
setp.eq.s32 %p14, %r238, 0;
mov.u32 %r243, %r8;
@%p14 bra $L__BB86_17;

mul.wide.s32 %rd84, %r8, 2;
mul.lo.s64 %rd85, %rd8, %rd9;
add.s64 %rd86, %rd84, %rd85;
add.s64 %rd87, %rd86, %rd10;
shl.b64 %rd88, %rd87, 2;
add.s64 %rd132, %rd1, %rd88;
mul.wide.s32 %rd89, %r8, 4;
add.s64 %rd131, %rd13, %rd89;
add.s64 %rd90, %rd84, %rd5;
add.s64 %rd91, %rd90, %rd6;
add.s64 %rd92, %rd91, %rd7;
shl.b64 %rd93, %rd92, 1;
add.s64 %rd130, %rd2, %rd93;
mov.u32 %r243, %r8;

$L__BB86_16:
.pragma "nounroll";
ld.global.nc.u32 %r91, [%rd130];
ld.global.nc.u32 %r97, [%rd131];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd132];

{ cvt.rn.f16.f32 %rs70, %f49;}



{ cvt.rn.f16.f32 %rs69, %f48;}


mov.b32 %r92, {%rs69, %rs70};

{mul.f16x2 %r90,%r91,%r92;
}

mov.b32 %r94, {%rs114, %rs113};

{add.f16x2 %r93,%r94,%r90;
}

mov.b32 {%rs114, %rs113}, %r93;

{ cvt.rn.f16.f32 %rs72, %f49;}



{ cvt.rn.f16.f32 %rs71, %f48;}


mov.b32 %r98, {%rs71, %rs72};

{mul.f16x2 %r96,%r97,%r98;
}

mov.b32 %r100, {%rs116, %rs115};

{add.f16x2 %r99,%r100,%r96;
}

mov.b32 {%rs116, %rs115}, %r99;
add.s32 %r243, %r243, 256;
add.s64 %rd132, %rd132, 2048;
add.s64 %rd131, %rd131, 1024;
add.s64 %rd130, %rd130, 1024;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p15, %r238, 0;
@%p15 bra $L__BB86_16;

$L__BB86_17:
setp.lt.u32 %p16, %r10, 768;
@%p16 bra $L__BB86_20;

mul.wide.s32 %rd94, %r243, 2;
add.s64 %rd95, %rd7, %rd6;
add.s64 %rd96, %rd95, %rd5;
add.s64 %rd97, %rd96, %rd94;
shl.b64 %rd98, %rd97, 1;
add.s64 %rd99, %rd2, %rd98;
add.s64 %rd135, %rd99, 2048;
mul.wide.s32 %rd100, %r243, 4;
add.s64 %rd101, %rd13, %rd100;
add.s64 %rd134, %rd101, 2048;
mul.lo.s64 %rd102, %rd8, %rd9;
add.s64 %rd103, %rd10, %rd102;
add.s64 %rd104, %rd103, %rd94;
shl.b64 %rd105, %rd104, 2;
add.s64 %rd106, %rd1, %rd105;
add.s64 %rd133, %rd106, 4096;

$L__BB86_19:
ld.global.nc.u32 %r103, [%rd135+-2048];
ld.global.nc.u32 %r109, [%rd134+-2048];
ld.global.nc.v2.f32 {%f66, %f67}, [%rd133+-4096];

{ cvt.rn.f16.f32 %rs74, %f67;}



{ cvt.rn.f16.f32 %rs73, %f66;}


mov.b32 %r104, {%rs73, %rs74};

{mul.f16x2 %r102,%r103,%r104;
}

mov.b32 %r106, {%rs114, %rs113};

{add.f16x2 %r105,%r106,%r102;
}


{ cvt.rn.f16.f32 %rs76, %f67;}



{ cvt.rn.f16.f32 %rs75, %f66;}


mov.b32 %r110, {%rs75, %rs76};

{mul.f16x2 %r108,%r109,%r110;
}

mov.b32 %r112, {%rs116, %rs115};

{add.f16x2 %r111,%r112,%r108;
}

ld.global.nc.u32 %r115, [%rd135+-1024];
ld.global.nc.u32 %r121, [%rd134+-1024];
ld.global.nc.v2.f32 {%f68, %f69}, [%rd133+-2048];

{ cvt.rn.f16.f32 %rs78, %f69;}



{ cvt.rn.f16.f32 %rs77, %f68;}


mov.b32 %r116, {%rs77, %rs78};

{mul.f16x2 %r114,%r115,%r116;
}


{add.f16x2 %r117,%r105,%r114;
}


{ cvt.rn.f16.f32 %rs80, %f69;}



{ cvt.rn.f16.f32 %rs79, %f68;}


mov.b32 %r122, {%rs79, %rs80};

{mul.f16x2 %r120,%r121,%r122;
}


{add.f16x2 %r123,%r111,%r120;
}

ld.global.nc.u32 %r127, [%rd135];
ld.global.nc.u32 %r133, [%rd134];
ld.global.nc.v2.f32 {%f70, %f71}, [%rd133];

{ cvt.rn.f16.f32 %rs82, %f71;}



{ cvt.rn.f16.f32 %rs81, %f70;}


mov.b32 %r128, {%rs81, %rs82};

{mul.f16x2 %r126,%r127,%r128;
}


{add.f16x2 %r129,%r117,%r126;
}


{ cvt.rn.f16.f32 %rs84, %f71;}



{ cvt.rn.f16.f32 %rs83, %f70;}


mov.b32 %r134, {%rs83, %rs84};

{mul.f16x2 %r132,%r133,%r134;
}


{add.f16x2 %r135,%r123,%r132;
}

ld.global.nc.u32 %r139, [%rd135+1024];
ld.global.nc.u32 %r145, [%rd134+1024];
ld.global.nc.v2.f32 {%f72, %f73}, [%rd133+2048];

{ cvt.rn.f16.f32 %rs86, %f73;}



{ cvt.rn.f16.f32 %rs85, %f72;}


mov.b32 %r140, {%rs85, %rs86};

{mul.f16x2 %r138,%r139,%r140;
}


{add.f16x2 %r141,%r129,%r138;
}

mov.b32 {%rs114, %rs113}, %r141;

{ cvt.rn.f16.f32 %rs88, %f73;}



{ cvt.rn.f16.f32 %rs87, %f72;}


mov.b32 %r146, {%rs87, %rs88};

{mul.f16x2 %r144,%r145,%r146;
}


{add.f16x2 %r147,%r135,%r144;
}

mov.b32 {%rs116, %rs115}, %r147;
add.s64 %rd135, %rd135, 4096;
add.s64 %rd134, %rd134, 4096;
add.s64 %rd133, %rd133, 8192;
add.s32 %r243, %r243, 1024;
setp.lt.s32 %p17, %r243, %r28;
@%p17 bra $L__BB86_19;
bra.uni $L__BB86_20;

$L__BB86_8:
setp.eq.s32 %p10, %r238, 0;
mov.u32 %r239, %r8;
@%p10 bra $L__BB86_11;

mul.wide.s32 %rd64, %r8, 2;
mul.lo.s64 %rd65, %rd8, %rd9;
add.s64 %rd66, %rd64, %rd65;
add.s64 %rd67, %rd66, %rd10;
shl.b64 %rd68, %rd67, 2;
add.s64 %rd127, %rd1, %rd68;
add.s64 %rd69, %rd64, %rd5;
add.s64 %rd70, %rd69, %rd6;
add.s64 %rd71, %rd70, %rd7;
shl.b64 %rd72, %rd71, 1;
add.s64 %rd126, %rd2, %rd72;
mov.u32 %r239, %r8;

$L__BB86_10:
.pragma "nounroll";
ld.global.nc.u32 %r61, [%rd126];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd127];

{ cvt.rn.f16.f32 %rs59, %f27;}



{ cvt.rn.f16.f32 %rs58, %f26;}


mov.b32 %r62, {%rs58, %rs59};

{mul.f16x2 %r60,%r61,%r62;
}

mov.b32 %r64, {%rs114, %rs113};

{add.f16x2 %r63,%r64,%r60;
}

mov.b32 {%rs114, %rs113}, %r63;
add.s32 %r239, %r239, 256;
add.s64 %rd127, %rd127, 2048;
add.s64 %rd126, %rd126, 1024;
add.s32 %r238, %r238, -1;
setp.ne.s32 %p11, %r238, 0;
@%p11 bra $L__BB86_10;

$L__BB86_11:
setp.lt.u32 %p12, %r10, 768;
@%p12 bra $L__BB86_20;

mul.wide.s32 %rd73, %r239, 2;
add.s64 %rd74, %rd7, %rd6;
add.s64 %rd75, %rd74, %rd5;
add.s64 %rd76, %rd75, %rd73;
shl.b64 %rd77, %rd76, 1;
add.s64 %rd78, %rd2, %rd77;
add.s64 %rd129, %rd78, 2048;
mul.lo.s64 %rd79, %rd8, %rd9;
add.s64 %rd80, %rd10, %rd79;
add.s64 %rd81, %rd80, %rd73;
shl.b64 %rd82, %rd81, 2;
add.s64 %rd83, %rd1, %rd82;
add.s64 %rd128, %rd83, 4096;

$L__BB86_13:
ld.global.nc.u32 %r67, [%rd129+-2048];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd128+-4096];

{ cvt.rn.f16.f32 %rs61, %f37;}



{ cvt.rn.f16.f32 %rs60, %f36;}


mov.b32 %r68, {%rs60, %rs61};

{mul.f16x2 %r66,%r67,%r68;
}

mov.b32 %r70, {%rs114, %rs113};

{add.f16x2 %r69,%r70,%r66;
}

ld.global.nc.u32 %r73, [%rd129+-1024];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd128+-2048];

{ cvt.rn.f16.f32 %rs63, %f39;}



{ cvt.rn.f16.f32 %rs62, %f38;}


mov.b32 %r74, {%rs62, %rs63};

{mul.f16x2 %r72,%r73,%r74;
}


{add.f16x2 %r75,%r69,%r72;
}

ld.global.nc.u32 %r79, [%rd129];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd128];

{ cvt.rn.f16.f32 %rs65, %f41;}



{ cvt.rn.f16.f32 %rs64, %f40;}


mov.b32 %r80, {%rs64, %rs65};

{mul.f16x2 %r78,%r79,%r80;
}


{add.f16x2 %r81,%r75,%r78;
}

ld.global.nc.u32 %r85, [%rd129+1024];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd128+2048];

{ cvt.rn.f16.f32 %rs67, %f43;}



{ cvt.rn.f16.f32 %rs66, %f42;}


mov.b32 %r86, {%rs66, %rs67};

{mul.f16x2 %r84,%r85,%r86;
}


{add.f16x2 %r87,%r81,%r84;
}

mov.b32 {%rs114, %rs113}, %r87;
add.s64 %rd129, %rd129, 4096;
add.s64 %rd128, %rd128, 8192;
add.s32 %r239, %r239, 1024;
setp.lt.s32 %p13, %r239, %r28;
@%p13 bra $L__BB86_13;

$L__BB86_20:
mov.b32 %r151, {%rs114, %rs113};

{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f74, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f75, high;}


setp.eq.s64 %p18, %rd49, 0;
@%p18 bra $L__BB86_22;

mov.b32 %r153, {%rs116, %rs115};

{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f77, low;}



{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f78, high;}


add.ftz.f32 %f144, %f77, %f78;

$L__BB86_22:
add.ftz.f32 %f79, %f74, %f75;
mov.b32 %r154, %f79;
mov.u32 %r155, 31;
mov.u32 %r156, 16;
mov.u32 %r157, -1;
shfl.sync.bfly.b32 %r158|%p19, %r154, %r156, %r155, %r157;
mov.b32 %f80, %r158;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r159, %f81;
mov.u32 %r160, 8;
shfl.sync.bfly.b32 %r161|%p20, %r159, %r160, %r155, %r157;
mov.b32 %f82, %r161;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r162, %f83;
mov.u32 %r163, 4;
shfl.sync.bfly.b32 %r164|%p21, %r162, %r163, %r155, %r157;
mov.b32 %f84, %r164;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r165, %f85;
mov.u32 %r166, 2;
shfl.sync.bfly.b32 %r167|%p22, %r165, %r166, %r155, %r157;
mov.b32 %f86, %r167;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r168, %f87;
mov.u32 %r169, 1;
shfl.sync.bfly.b32 %r170|%p23, %r168, %r169, %r155, %r157;
mov.b32 %f88, %r170;
add.ftz.f32 %f149, %f87, %f88;
@%p18 bra $L__BB86_24;

mov.b32 %r171, %f144;
shfl.sync.bfly.b32 %r175|%p25, %r171, %r156, %r155, %r157;
mov.b32 %f89, %r175;
add.ftz.f32 %f90, %f144, %f89;
mov.b32 %r176, %f90;
shfl.sync.bfly.b32 %r178|%p26, %r176, %r160, %r155, %r157;
mov.b32 %f91, %r178;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r179, %f92;
shfl.sync.bfly.b32 %r181|%p27, %r179, %r163, %r155, %r157;
mov.b32 %f93, %r181;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r182, %f94;
shfl.sync.bfly.b32 %r184|%p28, %r182, %r166, %r155, %r157;
mov.b32 %f95, %r184;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r185, %f96;
shfl.sync.bfly.b32 %r187|%p29, %r185, %r169, %r155, %r157;
mov.b32 %f97, %r187;
add.ftz.f32 %f144, %f96, %f97;

$L__BB86_24:
shr.s32 %r188, %r8, 31;
shr.u32 %r189, %r188, 27;
add.s32 %r190, %r8, %r189;
shr.s32 %r191, %r190, 5;
shl.b32 %r192, %r191, 2;
add.s32 %r26, %r54, %r192;
st.shared.f32 [%r26], %f149;
@%p18 bra $L__BB86_26;

st.shared.f32 [%r26+128], %f144;

$L__BB86_26:
bar.sync 0;
@%p5 bra $L__BB86_29;

ld.shared.f32 %f98, [%r9];
mov.b32 %r194, %f98;
mov.u32 %r195, 31;
mov.u32 %r196, 16;
mov.u32 %r197, -1;
shfl.sync.bfly.b32 %r198|%p33, %r194, %r196, %r195, %r197;
mov.b32 %f99, %r198;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r199, %f100;
mov.u32 %r200, 8;
shfl.sync.bfly.b32 %r201|%p34, %r199, %r200, %r195, %r197;
mov.b32 %f101, %r201;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r202, %f102;
mov.u32 %r203, 4;
shfl.sync.bfly.b32 %r204|%p35, %r202, %r203, %r195, %r197;
mov.b32 %f103, %r204;
add.ftz.f32 %f104, %f102, %f103;
mov.b32 %r205, %f104;
mov.u32 %r206, 2;
shfl.sync.bfly.b32 %r207|%p36, %r205, %r206, %r195, %r197;
mov.b32 %f105, %r207;
add.ftz.f32 %f106, %f104, %f105;
mov.b32 %r208, %f106;
mov.u32 %r209, 1;
shfl.sync.bfly.b32 %r210|%p37, %r208, %r209, %r195, %r197;
mov.b32 %f107, %r210;
add.ftz.f32 %f149, %f106, %f107;
@%p18 bra $L__BB86_29;

ld.shared.f32 %f108, [%r9+128];
mov.b32 %r211, %f108;
shfl.sync.bfly.b32 %r215|%p38, %r211, %r196, %r195, %r197;
mov.b32 %f109, %r215;
add.ftz.f32 %f110, %f108, %f109;
mov.b32 %r216, %f110;
shfl.sync.bfly.b32 %r218|%p39, %r216, %r200, %r195, %r197;
mov.b32 %f111, %r218;
add.ftz.f32 %f112, %f110, %f111;
mov.b32 %r219, %f112;
shfl.sync.bfly.b32 %r221|%p40, %r219, %r203, %r195, %r197;
mov.b32 %f113, %r221;
add.ftz.f32 %f114, %f112, %f113;
mov.b32 %r222, %f114;
shfl.sync.bfly.b32 %r224|%p41, %r222, %r206, %r195, %r197;
mov.b32 %f115, %r224;
add.ftz.f32 %f116, %f114, %f115;
mov.b32 %r225, %f116;
shfl.sync.bfly.b32 %r227|%p42, %r225, %r209, %r195, %r197;
mov.b32 %f117, %r227;
add.ftz.f32 %f144, %f116, %f117;

$L__BB86_29:
bar.sync 0;
setp.gt.s32 %p43, %r8, 0;
@%p43 bra $L__BB86_42;

selp.b32 %r228, %r2, %r235, %p4;
mul.lo.s32 %r229, %r228, %r37;
cvt.s64.s32 %rd107, %r229;
add.s64 %rd45, %rd11, %rd107;
setp.eq.s64 %p45, %rd48, 0;
@%p45 bra $L__BB86_32;

setp.ne.s64 %p46, %rd48, 0;
mad.lo.s32 %r230, %r8, %r31, %r1;
cvta.to.global.u64 %rd108, %rd48;
selp.b64 %rd109, %rd108, 0, %p46;
shl.b64 %rd110, %rd45, 2;
add.s64 %rd111, %rd109, %rd110;
selp.b64 %rd112, %rd111, 0, %p46;
mul.wide.s32 %rd113, %r230, 4;
add.s64 %rd114, %rd112, %rd113;
ld.global.nc.f32 %f118, [%rd114];
add.ftz.f32 %f149, %f149, %f118;

$L__BB86_32:
shl.b64 %rd115, %rd45, 2;
add.s64 %rd116, %rd12, %rd115;
selp.b64 %rd46, %rd116, %rd12, %p3;
@%p18 bra $L__BB86_41;

not.pred %p48, %p3;
@%p48 bra $L__BB86_35;

mad.lo.s32 %r231, %r8, %r31, %r1;
mul.wide.s32 %rd117, %r231, 4;
add.s64 %rd118, %rd46, %rd117;
ld.global.nc.f32 %f119, [%rd118];
add.ftz.f32 %f144, %f144, %f119;

$L__BB86_35:
setp.eq.s32 %p49, %r27, 1;
@%p49 bra $L__BB86_40;

setp.eq.s32 %p50, %r27, 2;
@%p50 bra $L__BB86_39;

setp.ne.s32 %p51, %r27, 3;
@%p51 bra $L__BB86_41;

mov.f32 %f120, 0f40E00000;
min.ftz.f32 %f121, %f144, %f120;
min.ftz.f32 %f122, %f149, %f120;
mov.f32 %f123, 0fC0E00000;
max.ftz.f32 %f124, %f122, %f123;
mul.ftz.f32 %f125, %f121, 0f3FD9DB23;
mul.ftz.f32 %f126, %f125, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
div.approx.ftz.f32 %f129, %f121, %f128;
add.ftz.f32 %f130, %f124, 0f3F800000;
mul.ftz.f32 %f149, %f130, %f129;
bra.uni $L__BB86_41;

$L__BB86_40:
mul.ftz.f32 %f135, %f144, 0f3F000000;
mul.ftz.f32 %f136, %f144, 0f3D372713;
fma.rn.ftz.f32 %f137, %f144, %f136, 0f3F800000;
mul.ftz.f32 %f138, %f144, 0f3F4C422A;
mul.ftz.f32 %f139, %f138, %f137;
tanh.approx.f32 %f140, %f139;
add.ftz.f32 %f141, %f140, 0f3F800000;
mul.ftz.f32 %f142, %f135, %f141;
mul.ftz.f32 %f149, %f149, %f142;
bra.uni $L__BB86_41;

$L__BB86_39:
mul.ftz.f32 %f131, %f144, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f132, %f131;
add.ftz.f32 %f133, %f132, 0f3F800000;
div.approx.ftz.f32 %f134, %f144, %f133;
mul.ftz.f32 %f149, %f149, %f134;

$L__BB86_41:
mad.lo.s32 %r233, %r8, %r31, %r1;
cvt.s64.s32 %rd119, %r233;
mul.lo.s32 %r234, %r2, %r37;
cvt.s64.s32 %rd120, %r234;
add.s64 %rd121, %rd120, %rd119;
add.s64 %rd122, %rd121, %rd11;
cvta.to.global.u64 %rd123, %rd51;
shl.b64 %rd124, %rd122, 2;
add.s64 %rd125, %rd123, %rd124;
st.global.f32 [%rd125], %f149;

$L__BB86_42:
ret;

}

)PTX"
