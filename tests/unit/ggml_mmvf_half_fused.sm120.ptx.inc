R"PTX(.version 9.0
.target sm_120
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<39>;
.reg .b16 %rs<5>;
.reg .b32 %r<203>;
.reg .b32 %f<358>;
.reg .b64 %rd<125>;
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB144_2;
mul.hi.u32 %r58, %r2, %r41;
add.s32 %r59, %r58, %r2;
shr.u32 %r191, %r59, %r42;
mov.u32 %r190, %r2;
mov.u32 %r192, %r2;
bra.uni $L__BB144_3;
$L__BB144_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r190, [%rd43];
rem.s32 %r192, %r2, %r39;
mov.u32 %r191, %r190;
$L__BB144_3:
mov.u32 %r60, %ctaid.z;
mul.hi.u32 %r61, %r60, %r47;
add.s32 %r62, %r61, %r60;
shr.u32 %r63, %r62, %r48;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r63, %r50;
mul.lo.s32 %r64, %r191, %r44;
cvt.s64.s32 %rd46, %r64;
mul.lo.s32 %r65, %r40, %r1;
cvt.s64.s32 %rd47, %r65;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r60;
cvt.s64.s32 %rd50, %r51;
mul.lo.s32 %r66, %r192, %r45;
cvt.s64.s32 %rd51, %r66;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r52;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r46, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB144_5;
mul.lo.s32 %r67, %r190, %r46;
cvt.s64.s32 %rd54, %r67;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB144_5:
@%p1 bra $L__BB144_7;
mul.lo.s32 %r68, %r190, %r46;
cvt.s64.s32 %rd58, %r68;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB144_7:
setp.ge.s32 %p6, %r9, %r38;
mov.f32 %f352, 0f00000000;
mov.f32 %f353, %f352;
@%p6 bra $L__BB144_31;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p7, %rd36, 0;
@%p7 bra $L__BB144_20;
not.b32 %r134, %r9;
add.s32 %r11, %r38, %r134;
shr.u32 %r135, %r11, 5;
add.s32 %r12, %r135, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p15, %r11, 224;
mov.f32 %f352, 0f00000000;
mov.u32 %r195, %r9;
@%p15 bra $L__BB144_12;
and.b32 %r136, %r12, 268435448;
neg.s32 %r193, %r136;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 512;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 1024;
mov.f32 %f352, 0f00000000;
mov.u32 %r195, %r9;
$L__BB144_11:
.pragma "nounroll";
ld.global.nc.u32 %r137, [%rd121+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f198, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f199, high;}
ld.global.nc.v2.f32 {%f214, %f215}, [%rd120+-1024];
fma.rn.ftz.f32 %f216, %f198, %f214, %f352;
fma.rn.ftz.f32 %f217, %f199, %f215, %f216;
ld.global.nc.u32 %r139, [%rd121+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f200, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f201, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-768];
fma.rn.ftz.f32 %f220, %f200, %f218, %f217;
fma.rn.ftz.f32 %f221, %f201, %f219, %f220;
ld.global.nc.u32 %r141, [%rd121+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-512];
fma.rn.ftz.f32 %f224, %f202, %f222, %f221;
fma.rn.ftz.f32 %f225, %f203, %f223, %f224;
ld.global.nc.u32 %r143, [%rd121+-128];
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-256];
fma.rn.ftz.f32 %f228, %f204, %f226, %f225;
fma.rn.ftz.f32 %f229, %f205, %f227, %f228;
ld.global.nc.u32 %r145, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120];
fma.rn.ftz.f32 %f232, %f206, %f230, %f229;
fma.rn.ftz.f32 %f233, %f207, %f231, %f232;
ld.global.nc.u32 %r147, [%rd121+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120+256];
fma.rn.ftz.f32 %f236, %f208, %f234, %f233;
fma.rn.ftz.f32 %f237, %f209, %f235, %f236;
ld.global.nc.u32 %r149, [%rd121+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+512];
fma.rn.ftz.f32 %f240, %f210, %f238, %f237;
fma.rn.ftz.f32 %f241, %f211, %f239, %f240;
ld.global.nc.u32 %r151, [%rd121+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+768];
fma.rn.ftz.f32 %f244, %f212, %f242, %f241;
fma.rn.ftz.f32 %f352, %f213, %f243, %f244;
add.s32 %r195, %r195, 256;
add.s32 %r193, %r193, 8;
add.s64 %rd121, %rd121, 1024;
add.s64 %rd120, %rd120, 2048;
setp.ne.s32 %p16, %r193, 0;
@%p16 bra $L__BB144_11;
$L__BB144_12:
setp.eq.s32 %p17, %r13, 0;
mov.f32 %f353, 0f00000000;
@%p17 bra $L__BB144_31;
setp.lt.u32 %p18, %r13, 4;
@%p18 bra $L__BB144_15;
mul.wide.u32 %rd95, %r195, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r153, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f247, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f248, high;}
mul.wide.u32 %rd97, %r195, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f255, %f256}, [%rd98];
fma.rn.ftz.f32 %f257, %f247, %f255, %f352;
fma.rn.ftz.f32 %f258, %f248, %f256, %f257;
ld.global.nc.u32 %r155, [%rd96+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f249, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f250, high;}
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98+256];
fma.rn.ftz.f32 %f261, %f249, %f259, %f258;
fma.rn.ftz.f32 %f262, %f250, %f260, %f261;
ld.global.nc.u32 %r157, [%rd96+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f252, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+512];
fma.rn.ftz.f32 %f265, %f251, %f263, %f262;
fma.rn.ftz.f32 %f266, %f252, %f264, %f265;
ld.global.nc.u32 %r159, [%rd96+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+768];
fma.rn.ftz.f32 %f269, %f253, %f267, %f266;
fma.rn.ftz.f32 %f352, %f254, %f268, %f269;
add.s32 %r195, %r195, 128;
$L__BB144_15:
and.b32 %r161, %r12, 3;
setp.eq.s32 %p19, %r161, 0;
@%p19 bra $L__BB144_31;
setp.eq.s32 %p20, %r161, 1;
@%p20 bra $L__BB144_18;
mul.wide.u32 %rd99, %r195, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r162, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f272, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f273, high;}
mul.wide.u32 %rd101, %r195, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f276, %f277}, [%rd102];
fma.rn.ftz.f32 %f278, %f272, %f276, %f352;
fma.rn.ftz.f32 %f279, %f273, %f277, %f278;
ld.global.nc.u32 %r164, [%rd100+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f274, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f275, high;}
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102+256];
fma.rn.ftz.f32 %f282, %f274, %f280, %f279;
fma.rn.ftz.f32 %f352, %f275, %f281, %f282;
add.s32 %r195, %r195, 64;
$L__BB144_18:
and.b32 %r166, %r11, 32;
setp.ne.s32 %p21, %r166, 0;
@%p21 bra $L__BB144_31;
mul.wide.u32 %rd103, %r195, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r167, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f284, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f285, high;}
mul.wide.u32 %rd105, %r195, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f287, %f288}, [%rd106];
fma.rn.ftz.f32 %f289, %f284, %f287, %f352;
fma.rn.ftz.f32 %f352, %f285, %f288, %f289;
bra.uni $L__BB144_31;
$L__BB144_20:
not.b32 %r69, %r9;
add.s32 %r24, %r38, %r69;
shr.u32 %r70, %r24, 5;
add.s32 %r25, %r70, 1;
and.b32 %r26, %r25, 7;
setp.lt.u32 %p8, %r24, 224;
mov.f32 %f353, 0f00000000;
mov.u32 %r202, %r9;
mov.f32 %f352, %f353;
@%p8 bra $L__BB144_23;
and.b32 %r71, %r25, 268435448;
neg.s32 %r201, %r71;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 512;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 1024;
mov.f32 %f353, 0f00000000;
mov.u32 %r202, %r9;
$L__BB144_22:
.pragma "nounroll";
ld.global.nc.u32 %r72, [%rd124+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r72;
cvt.f32.f16 %f52, high;}
ld.global.u32 %r74, [%rd123+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r74;
cvt.f32.f16 %f54, high;}
ld.global.nc.v2.f32 {%f83, %f84}, [%rd122+-1024];
fma.rn.ftz.f32 %f85, %f51, %f83, %f352;
fma.rn.ftz.f32 %f86, %f52, %f84, %f85;
fma.rn.ftz.f32 %f87, %f53, %f83, %f353;
fma.rn.ftz.f32 %f88, %f54, %f84, %f87;
ld.global.nc.u32 %r76, [%rd124+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r76;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r78, [%rd123+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f89, %f90}, [%rd122+-768];
fma.rn.ftz.f32 %f91, %f55, %f89, %f86;
fma.rn.ftz.f32 %f92, %f56, %f90, %f91;
fma.rn.ftz.f32 %f93, %f57, %f89, %f88;
fma.rn.ftz.f32 %f94, %f58, %f90, %f93;
ld.global.nc.u32 %r80, [%rd124+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r82, [%rd123+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f95, %f96}, [%rd122+-512];
fma.rn.ftz.f32 %f97, %f59, %f95, %f92;
fma.rn.ftz.f32 %f98, %f60, %f96, %f97;
fma.rn.ftz.f32 %f99, %f61, %f95, %f94;
fma.rn.ftz.f32 %f100, %f62, %f96, %f99;
ld.global.nc.u32 %r84, [%rd124+-128];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r86, [%rd123+-128];
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f101, %f102}, [%rd122+-256];
fma.rn.ftz.f32 %f103, %f63, %f101, %f98;
fma.rn.ftz.f32 %f104, %f64, %f102, %f103;
fma.rn.ftz.f32 %f105, %f65, %f101, %f100;
fma.rn.ftz.f32 %f106, %f66, %f102, %f105;
ld.global.nc.u32 %r88, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r90, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f107, %f108}, [%rd122];
fma.rn.ftz.f32 %f109, %f67, %f107, %f104;
fma.rn.ftz.f32 %f110, %f68, %f108, %f109;
fma.rn.ftz.f32 %f111, %f69, %f107, %f106;
fma.rn.ftz.f32 %f112, %f70, %f108, %f111;
ld.global.nc.u32 %r92, [%rd124+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r94, [%rd123+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f113, %f114}, [%rd122+256];
fma.rn.ftz.f32 %f115, %f71, %f113, %f110;
fma.rn.ftz.f32 %f116, %f72, %f114, %f115;
fma.rn.ftz.f32 %f117, %f73, %f113, %f112;
fma.rn.ftz.f32 %f118, %f74, %f114, %f117;
ld.global.nc.u32 %r96, [%rd124+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r98, [%rd123+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f119, %f120}, [%rd122+512];
fma.rn.ftz.f32 %f121, %f75, %f119, %f116;
fma.rn.ftz.f32 %f122, %f76, %f120, %f121;
fma.rn.ftz.f32 %f123, %f77, %f119, %f118;
fma.rn.ftz.f32 %f124, %f78, %f120, %f123;
ld.global.nc.u32 %r100, [%rd124+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r102, [%rd123+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f125, %f126}, [%rd122+768];
fma.rn.ftz.f32 %f127, %f79, %f125, %f122;
fma.rn.ftz.f32 %f352, %f80, %f126, %f127;
fma.rn.ftz.f32 %f128, %f81, %f125, %f124;
fma.rn.ftz.f32 %f353, %f82, %f126, %f128;
add.s32 %r202, %r202, 256;
add.s32 %r201, %r201, 8;
add.s64 %rd124, %rd124, 1024;
add.s64 %rd123, %rd123, 1024;
add.s64 %rd122, %rd122, 2048;
setp.eq.s32 %p9, %r201, 0;
@%p9 bra $L__BB144_23;
bra.uni $L__BB144_22;
$L__BB144_23:
setp.eq.s32 %p10, %r26, 0;
@%p10 bra $L__BB144_31;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p11, %r26, 4;
@%p11 bra $L__BB144_26;
mul.wide.u32 %rd72, %r202, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r104, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f130, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f131, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r106, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f132, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f133, high;}
mul.wide.u32 %rd75, %r202, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f146, %f147}, [%rd76];
fma.rn.ftz.f32 %f148, %f130, %f146, %f352;
fma.rn.ftz.f32 %f149, %f131, %f147, %f148;
fma.rn.ftz.f32 %f150, %f132, %f146, %f353;
fma.rn.ftz.f32 %f151, %f133, %f147, %f150;
ld.global.nc.u32 %r108, [%rd73+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f135, high;}
ld.global.u32 %r110, [%rd74+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f137, high;}
ld.global.nc.v2.f32 {%f152, %f153}, [%rd76+256];
fma.rn.ftz.f32 %f154, %f134, %f152, %f149;
fma.rn.ftz.f32 %f155, %f135, %f153, %f154;
fma.rn.ftz.f32 %f156, %f136, %f152, %f151;
fma.rn.ftz.f32 %f157, %f137, %f153, %f156;
ld.global.nc.u32 %r112, [%rd73+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r114, [%rd74+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f158, %f159}, [%rd76+512];
fma.rn.ftz.f32 %f160, %f138, %f158, %f155;
fma.rn.ftz.f32 %f161, %f139, %f159, %f160;
fma.rn.ftz.f32 %f162, %f140, %f158, %f157;
fma.rn.ftz.f32 %f163, %f141, %f159, %f162;
ld.global.nc.u32 %r116, [%rd73+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r118, [%rd74+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f164, %f165}, [%rd76+768];
fma.rn.ftz.f32 %f166, %f142, %f164, %f161;
fma.rn.ftz.f32 %f352, %f143, %f165, %f166;
fma.rn.ftz.f32 %f167, %f144, %f164, %f163;
fma.rn.ftz.f32 %f353, %f145, %f165, %f167;
add.s32 %r202, %r202, 128;
$L__BB144_26:
and.b32 %r120, %r25, 3;
setp.eq.s32 %p12, %r120, 0;
@%p12 bra $L__BB144_31;
setp.eq.s32 %p13, %r120, 1;
@%p13 bra $L__BB144_29;
mul.wide.u32 %rd77, %r202, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r121, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f169, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f170, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r123, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f171, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f172, high;}
mul.wide.u32 %rd80, %r202, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f177, %f178}, [%rd81];
fma.rn.ftz.f32 %f179, %f169, %f177, %f352;
fma.rn.ftz.f32 %f180, %f170, %f178, %f179;
fma.rn.ftz.f32 %f181, %f171, %f177, %f353;
fma.rn.ftz.f32 %f182, %f172, %f178, %f181;
ld.global.nc.u32 %r125, [%rd78+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r125;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r125;
cvt.f32.f16 %f174, high;}
ld.global.u32 %r127, [%rd79+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f176, high;}
ld.global.nc.v2.f32 {%f183, %f184}, [%rd81+256];
fma.rn.ftz.f32 %f185, %f173, %f183, %f180;
fma.rn.ftz.f32 %f352, %f174, %f184, %f185;
fma.rn.ftz.f32 %f186, %f175, %f183, %f182;
fma.rn.ftz.f32 %f353, %f176, %f184, %f186;
add.s32 %r202, %r202, 64;
$L__BB144_29:
and.b32 %r129, %r24, 32;
setp.ne.s32 %p14, %r129, 0;
@%p14 bra $L__BB144_31;
mul.wide.u32 %rd82, %r202, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r130, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f187, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f188, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r132, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f189, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f190, high;}
mul.wide.u32 %rd85, %r202, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f191, %f192}, [%rd86];
fma.rn.ftz.f32 %f193, %f187, %f191, %f352;
fma.rn.ftz.f32 %f352, %f188, %f192, %f193;
fma.rn.ftz.f32 %f194, %f189, %f191, %f353;
fma.rn.ftz.f32 %f353, %f190, %f192, %f194;
$L__BB144_31:
setp.eq.s64 %p22, %rd36, 0;
mov.b32 %r169, %f352;
shfl.sync.bfly.b32	%r170|%p23, %r169, 16, 31, -1;
mov.b32 %f290, %r170;
add.ftz.f32 %f291, %f352, %f290;
mov.b32 %r171, %f291;
shfl.sync.bfly.b32	%r172|%p24, %r171, 8, 31, -1;
mov.b32 %f292, %r172;
add.ftz.f32 %f293, %f291, %f292;
mov.b32 %r173, %f293;
shfl.sync.bfly.b32	%r174|%p25, %r173, 4, 31, -1;
mov.b32 %f294, %r174;
add.ftz.f32 %f295, %f293, %f294;
mov.b32 %r175, %f295;
shfl.sync.bfly.b32	%r176|%p26, %r175, 2, 31, -1;
mov.b32 %f296, %r176;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r177, %f297;
shfl.sync.bfly.b32	%r178|%p27, %r177, 1, 31, -1;
mov.b32 %f298, %r178;
add.ftz.f32 %f357, %f297, %f298;
@%p22 bra $L__BB144_33;
mov.b32 %r179, %f353;
shfl.sync.bfly.b32	%r180|%p28, %r179, 16, 31, -1;
mov.b32 %f299, %r180;
add.ftz.f32 %f300, %f353, %f299;
mov.b32 %r181, %f300;
shfl.sync.bfly.b32	%r182|%p29, %r181, 8, 31, -1;
mov.b32 %f301, %r182;
add.ftz.f32 %f302, %f300, %f301;
mov.b32 %r183, %f302;
shfl.sync.bfly.b32	%r184|%p30, %r183, 4, 31, -1;
mov.b32 %f303, %r184;
add.ftz.f32 %f304, %f302, %f303;
mov.b32 %r185, %f304;
shfl.sync.bfly.b32	%r186|%p31, %r185, 2, 31, -1;
mov.b32 %f305, %r186;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r187, %f306;
shfl.sync.bfly.b32	%r188|%p32, %r187, 1, 31, -1;
mov.b32 %f307, %r188;
add.ftz.f32 %f353, %f306, %f307;
$L__BB144_33:
setp.ne.s32 %p33, %r9, 0;
@%p33 bra $L__BB144_46;
setp.eq.s64 %p34, %rd35, 0;
@%p34 bra $L__BB144_36;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f308, [%rd108];
add.ftz.f32 %f357, %f357, %f308;
$L__BB144_36:
setp.eq.s64 %p35, %rd36, 0;
@%p35 bra $L__BB144_45;
@%p1 bra $L__BB144_39;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f309, [%rd110];
add.ftz.f32 %f353, %f353, %f309;
$L__BB144_39:
setp.eq.s32 %p36, %r37, 1;
@%p36 bra $L__BB144_43;
setp.eq.s32 %p37, %r37, 3;
@%p37 bra $L__BB144_44;
setp.ne.s32 %p38, %r37, 2;
@%p38 bra $L__BB144_45;
mul.ftz.f32 %f319, %f353, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f320, %f319;
add.ftz.f32 %f321, %f320, 0f3F800000;
div.approx.ftz.f32 %f322, %f353, %f321;
mul.ftz.f32 %f357, %f357, %f322;
bra.uni $L__BB144_45;
$L__BB144_43:
mul.ftz.f32 %f323, %f353, 0f3F000000;
mul.ftz.f32 %f324, %f353, 0f3F4C422A;
mul.ftz.f32 %f325, %f353, 0f3D372713;
fma.rn.ftz.f32 %f326, %f353, %f325, 0f3F800000;
mul.ftz.f32 %f327, %f324, %f326;
tanh.approx.f32 %f328, %f327;
add.ftz.f32 %f329, %f328, 0f3F800000;
mul.ftz.f32 %f330, %f323, %f329;
mul.ftz.f32 %f357, %f357, %f330;
bra.uni $L__BB144_45;
$L__BB144_44:
min.ftz.f32 %f310, %f353, 0f40E00000;
min.ftz.f32 %f311, %f357, 0f40E00000;
max.ftz.f32 %f312, %f311, 0fC0E00000;
mul.ftz.f32 %f313, %f310, 0fBFD9DB23;
mul.ftz.f32 %f314, %f313, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f315, %f314;
add.ftz.f32 %f316, %f315, 0f3F800000;
div.approx.ftz.f32 %f317, %f310, %f316;
add.ftz.f32 %f318, %f312, 0f3F800000;
mul.ftz.f32 %f357, %f318, %f317;
$L__BB144_45:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f357;
$L__BB144_46:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<236>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB146_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r224, %r60, %r43;
mov.u32 %r223, %r2;
mov.u32 %r225, %r2;
bra.uni $L__BB146_3;
$L__BB146_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r223, [%rd43];
rem.s32 %r225, %r2, %r40;
mov.u32 %r224, %r223;
$L__BB146_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r224, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r225, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB146_5;
mul.lo.s32 %r68, %r223, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB146_5:
@%p1 bra $L__BB146_7;
mul.lo.s32 %r69, %r223, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB146_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB146_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB146_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB146_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB146_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB146_23;
not.b32 %r139, %r9;
add.s32 %r12, %r39, %r139;
shr.u32 %r140, %r12, 6;
add.s32 %r13, %r140, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r12, 448;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
@%p17 bra $L__BB146_15;
and.b32 %r141, %r13, 134217720;
neg.s32 %r226, %r141;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 1024;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 2048;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
$L__BB146_14:
.pragma "nounroll";
ld.global.nc.u32 %r142, [%rd121+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-2048];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r144, [%rd121+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-1536];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r146, [%rd121+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-1024];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r148, [%rd121+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-512];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r150, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r152, [%rd121+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+512];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r154, [%rd121+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+1024];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r156, [%rd121+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+1536];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r228, %r228, 512;
add.s32 %r226, %r226, 8;
add.s64 %rd121, %rd121, 2048;
add.s64 %rd120, %rd120, 4096;
setp.ne.s32 %p18, %r226, 0;
@%p18 bra $L__BB146_14;
$L__BB146_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB146_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB146_18;
mul.wide.u32 %rd95, %r228, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r158, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r228, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r160, [%rd96+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+512];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r162, [%rd96+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+1024];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r164, [%rd96+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+1536];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r228, %r228, 256;
$L__BB146_18:
and.b32 %r166, %r13, 3;
setp.eq.s32 %p21, %r166, 0;
@%p21 bra $L__BB146_34;
setp.eq.s32 %p22, %r166, 1;
@%p22 bra $L__BB146_21;
mul.wide.u32 %rd99, %r228, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r167, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r228, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r169, [%rd100+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+512];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r228, %r228, 128;
$L__BB146_21:
and.b32 %r171, %r12, 64;
setp.ne.s32 %p23, %r171, 0;
@%p23 bra $L__BB146_34;
mul.wide.u32 %rd103, %r228, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r172, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r228, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB146_34;
$L__BB146_23:
not.b32 %r74, %r9;
add.s32 %r25, %r39, %r74;
shr.u32 %r75, %r25, 6;
add.s32 %r26, %r75, 1;
setp.lt.u32 %p10, %r25, 448;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB146_26;
and.b32 %r76, %r26, 134217720;
neg.s32 %r234, %r76;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 1024;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 2048;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
$L__BB146_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd124+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r79, [%rd123+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-2048];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r81, [%rd124+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r83, [%rd123+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-1536];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r85, [%rd124+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r87, [%rd123+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-1024];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r89, [%rd124+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r91, [%rd123+-256];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-512];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r93, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r95, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r97, [%rd124+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r99, [%rd123+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+512];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r101, [%rd124+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r103, [%rd123+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+1024];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r105, [%rd124+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r107, [%rd123+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+1536];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r235, %r235, 512;
add.s32 %r234, %r234, 8;
add.s64 %rd124, %rd124, 2048;
add.s64 %rd123, %rd123, 2048;
add.s64 %rd122, %rd122, 4096;
setp.eq.s32 %p11, %r234, 0;
@%p11 bra $L__BB146_26;
bra.uni $L__BB146_25;
$L__BB146_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB146_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB146_29;
mul.wide.u32 %rd72, %r235, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r109, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r111, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r235, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r113, [%rd73+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r115, [%rd74+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+512];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r117, [%rd73+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r119, [%rd74+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+1024];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r121, [%rd73+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r123, [%rd74+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+1536];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r235, %r235, 256;
$L__BB146_29:
and.b32 %r125, %r26, 3;
setp.eq.s32 %p14, %r125, 0;
@%p14 bra $L__BB146_34;
setp.eq.s32 %p15, %r125, 1;
@%p15 bra $L__BB146_32;
mul.wide.u32 %rd77, %r235, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r126, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r128, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r235, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r130, [%rd78+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r132, [%rd79+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+512];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r235, %r235, 128;
$L__BB146_32:
and.b32 %r134, %r25, 64;
setp.ne.s32 %p16, %r134, 0;
@%p16 bra $L__BB146_34;
mul.wide.u32 %rd82, %r235, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r135, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r137, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r235, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB146_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r174, %f376;
shfl.sync.bfly.b32	%r175|%p25, %r174, 16, 31, -1;
mov.b32 %f294, %r175;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r176, %f295;
shfl.sync.bfly.b32	%r177|%p26, %r176, 8, 31, -1;
mov.b32 %f296, %r177;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r178, %f297;
shfl.sync.bfly.b32	%r179|%p27, %r178, 4, 31, -1;
mov.b32 %f298, %r179;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r180, %f299;
shfl.sync.bfly.b32	%r181|%p28, %r180, 2, 31, -1;
mov.b32 %f300, %r181;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r182, %f301;
shfl.sync.bfly.b32	%r183|%p29, %r182, 1, 31, -1;
mov.b32 %f302, %r183;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB146_36;
mov.b32 %r184, %f377;
shfl.sync.bfly.b32	%r185|%p30, %r184, 16, 31, -1;
mov.b32 %f303, %r185;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r186, %f304;
shfl.sync.bfly.b32	%r187|%p31, %r186, 8, 31, -1;
mov.b32 %f305, %r187;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r188, %f306;
shfl.sync.bfly.b32	%r189|%p32, %r188, 4, 31, -1;
mov.b32 %f307, %r189;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r190, %f308;
shfl.sync.bfly.b32	%r191|%p33, %r190, 2, 31, -1;
mov.b32 %f309, %r191;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r192, %f310;
shfl.sync.bfly.b32	%r193|%p34, %r192, 1, 31, -1;
mov.b32 %f311, %r193;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r194, %r9, 3;
and.b32 %r195, %r194, 124;
mov.u32 %r196, data_mmv;
add.s32 %r197, %r196, %r195;
st.shared.f32 [%r197], %f383;
st.shared.f32 [%r197+128], %f377;
bra.uni $L__BB146_37;
$L__BB146_36:
shr.u32 %r198, %r9, 3;
and.b32 %r199, %r198, 124;
mov.u32 %r200, data_mmv;
add.s32 %r201, %r200, %r199;
st.shared.f32 [%r201], %f383;
$L__BB146_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB146_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r202, %f312;
shfl.sync.bfly.b32	%r203|%p37, %r202, 16, 31, -1;
mov.b32 %f313, %r203;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r204, %f314;
shfl.sync.bfly.b32	%r205|%p38, %r204, 8, 31, -1;
mov.b32 %f315, %r205;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r206, %f316;
shfl.sync.bfly.b32	%r207|%p39, %r206, 4, 31, -1;
mov.b32 %f317, %r207;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r208, %f318;
shfl.sync.bfly.b32	%r209|%p40, %r208, 2, 31, -1;
mov.b32 %f319, %r209;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r210, %f320;
shfl.sync.bfly.b32	%r211|%p41, %r210, 1, 31, -1;
mov.b32 %f321, %r211;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB146_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r212, %f322;
shfl.sync.bfly.b32	%r213|%p42, %r212, 16, 31, -1;
mov.b32 %f323, %r213;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r214, %f324;
shfl.sync.bfly.b32	%r215|%p43, %r214, 8, 31, -1;
mov.b32 %f325, %r215;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r216, %f326;
shfl.sync.bfly.b32	%r217|%p44, %r216, 4, 31, -1;
mov.b32 %f327, %r217;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r218, %f328;
shfl.sync.bfly.b32	%r219|%p45, %r218, 2, 31, -1;
mov.b32 %f329, %r219;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r220, %f330;
shfl.sync.bfly.b32	%r221|%p46, %r220, 1, 31, -1;
mov.b32 %f331, %r221;
add.ftz.f32 %f377, %f330, %f331;
$L__BB146_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB146_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB146_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB146_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB146_52;
@%p1 bra $L__BB146_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB146_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB146_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB146_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB146_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB146_52;
$L__BB146_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB146_52;
$L__BB146_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB146_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB146_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<238>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
)PTX"
R"PTX(ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB148_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r226, %r60, %r43;
mov.u32 %r225, %r2;
mov.u32 %r227, %r2;
bra.uni $L__BB148_3;
$L__BB148_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r225, [%rd43];
rem.s32 %r227, %r2, %r40;
mov.u32 %r226, %r225;
$L__BB148_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r226, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r227, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB148_5;
mul.lo.s32 %r68, %r225, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB148_5:
@%p1 bra $L__BB148_7;
mul.lo.s32 %r69, %r225, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB148_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB148_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB148_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB148_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB148_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB148_23;
not.b32 %r140, %r9;
add.s32 %r141, %r39, %r140;
mul.hi.u32 %r142, %r141, -1431655765;
shr.u32 %r12, %r142, 6;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r141, 672;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
@%p17 bra $L__BB148_15;
and.b32 %r143, %r13, 134217720;
neg.s32 %r228, %r143;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 1536;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 3072;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
$L__BB148_14:
.pragma "nounroll";
ld.global.nc.u32 %r144, [%rd121+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-3072];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r146, [%rd121+-1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-2304];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r148, [%rd121+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-1536];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r150, [%rd121+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-768];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r152, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r154, [%rd121+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+768];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r156, [%rd121+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+1536];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r158, [%rd121+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+2304];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r230, %r230, 768;
add.s32 %r228, %r228, 8;
add.s64 %rd121, %rd121, 3072;
add.s64 %rd120, %rd120, 6144;
setp.ne.s32 %p18, %r228, 0;
@%p18 bra $L__BB148_14;
$L__BB148_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB148_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB148_18;
mul.wide.u32 %rd95, %r230, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r160, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r230, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r162, [%rd96+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+768];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r164, [%rd96+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+1536];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r166, [%rd96+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+2304];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r230, %r230, 384;
$L__BB148_18:
and.b32 %r168, %r13, 3;
setp.eq.s32 %p21, %r168, 0;
@%p21 bra $L__BB148_34;
setp.eq.s32 %p22, %r168, 1;
@%p22 bra $L__BB148_21;
mul.wide.u32 %rd99, %r230, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r169, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r230, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r171, [%rd100+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+768];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r230, %r230, 192;
$L__BB148_21:
and.b32 %r173, %r12, 1;
setp.eq.b32 %p23, %r173, 1;
@%p23 bra $L__BB148_34;
mul.wide.u32 %rd103, %r230, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r174, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r230, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB148_34;
$L__BB148_23:
not.b32 %r74, %r9;
add.s32 %r75, %r39, %r74;
mul.hi.u32 %r76, %r75, -1431655765;
shr.u32 %r25, %r76, 6;
add.s32 %r26, %r25, 1;
setp.lt.u32 %p10, %r75, 672;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB148_26;
and.b32 %r77, %r26, 134217720;
neg.s32 %r236, %r77;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 1536;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 3072;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
$L__BB148_25:
.pragma "nounroll";
ld.global.nc.u32 %r78, [%rd124+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r80, [%rd123+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-3072];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r82, [%rd124+-1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r84, [%rd123+-1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-2304];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r86, [%rd124+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r88, [%rd123+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-1536];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r90, [%rd124+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r92, [%rd123+-384];
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-768];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r94, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r96, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r98, [%rd124+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r100, [%rd123+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+768];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r102, [%rd124+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r104, [%rd123+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+1536];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r106, [%rd124+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r108, [%rd123+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+2304];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r237, %r237, 768;
add.s32 %r236, %r236, 8;
add.s64 %rd124, %rd124, 3072;
add.s64 %rd123, %rd123, 3072;
add.s64 %rd122, %rd122, 6144;
setp.eq.s32 %p11, %r236, 0;
@%p11 bra $L__BB148_26;
bra.uni $L__BB148_25;
$L__BB148_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB148_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB148_29;
mul.wide.u32 %rd72, %r237, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r110, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r112, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r237, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r114, [%rd73+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r116, [%rd74+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+768];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r118, [%rd73+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r120, [%rd74+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+1536];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r122, [%rd73+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r124, [%rd74+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+2304];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r237, %r237, 384;
$L__BB148_29:
and.b32 %r126, %r26, 3;
setp.eq.s32 %p14, %r126, 0;
@%p14 bra $L__BB148_34;
setp.eq.s32 %p15, %r126, 1;
@%p15 bra $L__BB148_32;
mul.wide.u32 %rd77, %r237, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r127, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r129, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r237, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r131, [%rd78+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r133, [%rd79+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+768];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r237, %r237, 192;
$L__BB148_32:
and.b32 %r135, %r25, 1;
setp.eq.b32 %p16, %r135, 1;
@%p16 bra $L__BB148_34;
mul.wide.u32 %rd82, %r237, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r136, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r138, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r237, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB148_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r176, %f376;
shfl.sync.bfly.b32	%r177|%p25, %r176, 16, 31, -1;
mov.b32 %f294, %r177;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r178, %f295;
shfl.sync.bfly.b32	%r179|%p26, %r178, 8, 31, -1;
mov.b32 %f296, %r179;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r180, %f297;
shfl.sync.bfly.b32	%r181|%p27, %r180, 4, 31, -1;
mov.b32 %f298, %r181;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r182, %f299;
shfl.sync.bfly.b32	%r183|%p28, %r182, 2, 31, -1;
mov.b32 %f300, %r183;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r184, %f301;
shfl.sync.bfly.b32	%r185|%p29, %r184, 1, 31, -1;
mov.b32 %f302, %r185;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB148_36;
mov.b32 %r186, %f377;
shfl.sync.bfly.b32	%r187|%p30, %r186, 16, 31, -1;
mov.b32 %f303, %r187;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r188, %f304;
shfl.sync.bfly.b32	%r189|%p31, %r188, 8, 31, -1;
mov.b32 %f305, %r189;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r190, %f306;
shfl.sync.bfly.b32	%r191|%p32, %r190, 4, 31, -1;
mov.b32 %f307, %r191;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r192, %f308;
shfl.sync.bfly.b32	%r193|%p33, %r192, 2, 31, -1;
mov.b32 %f309, %r193;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r194, %f310;
shfl.sync.bfly.b32	%r195|%p34, %r194, 1, 31, -1;
mov.b32 %f311, %r195;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r196, %r9, 3;
and.b32 %r197, %r196, 124;
mov.u32 %r198, data_mmv;
add.s32 %r199, %r198, %r197;
st.shared.f32 [%r199], %f383;
st.shared.f32 [%r199+128], %f377;
bra.uni $L__BB148_37;
$L__BB148_36:
shr.u32 %r200, %r9, 3;
and.b32 %r201, %r200, 124;
mov.u32 %r202, data_mmv;
add.s32 %r203, %r202, %r201;
st.shared.f32 [%r203], %f383;
$L__BB148_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB148_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r204, %f312;
shfl.sync.bfly.b32	%r205|%p37, %r204, 16, 31, -1;
mov.b32 %f313, %r205;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r206, %f314;
shfl.sync.bfly.b32	%r207|%p38, %r206, 8, 31, -1;
mov.b32 %f315, %r207;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r208, %f316;
shfl.sync.bfly.b32	%r209|%p39, %r208, 4, 31, -1;
mov.b32 %f317, %r209;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r210, %f318;
shfl.sync.bfly.b32	%r211|%p40, %r210, 2, 31, -1;
mov.b32 %f319, %r211;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r212, %f320;
shfl.sync.bfly.b32	%r213|%p41, %r212, 1, 31, -1;
mov.b32 %f321, %r213;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB148_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r214, %f322;
shfl.sync.bfly.b32	%r215|%p42, %r214, 16, 31, -1;
mov.b32 %f323, %r215;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r216, %f324;
shfl.sync.bfly.b32	%r217|%p43, %r216, 8, 31, -1;
mov.b32 %f325, %r217;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r218, %f326;
shfl.sync.bfly.b32	%r219|%p44, %r218, 4, 31, -1;
mov.b32 %f327, %r219;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r220, %f328;
shfl.sync.bfly.b32	%r221|%p45, %r220, 2, 31, -1;
mov.b32 %f329, %r221;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r222, %f330;
shfl.sync.bfly.b32	%r223|%p46, %r222, 1, 31, -1;
mov.b32 %f331, %r223;
add.ftz.f32 %f377, %f330, %f331;
$L__BB148_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB148_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB148_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB148_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB148_52;
@%p1 bra $L__BB148_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB148_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB148_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB148_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB148_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB148_52;
$L__BB148_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB148_52;
$L__BB148_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB148_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB148_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<236>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB150_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r224, %r60, %r43;
mov.u32 %r223, %r2;
mov.u32 %r225, %r2;
bra.uni $L__BB150_3;
$L__BB150_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r223, [%rd43];
rem.s32 %r225, %r2, %r40;
mov.u32 %r224, %r223;
$L__BB150_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r224, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r225, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB150_5;
mul.lo.s32 %r68, %r223, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB150_5:
@%p1 bra $L__BB150_7;
mul.lo.s32 %r69, %r223, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB150_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB150_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB150_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB150_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB150_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB150_23;
not.b32 %r139, %r9;
add.s32 %r12, %r39, %r139;
shr.u32 %r140, %r12, 7;
add.s32 %r13, %r140, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r12, 896;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
@%p17 bra $L__BB150_15;
and.b32 %r141, %r13, 67108856;
neg.s32 %r226, %r141;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 2048;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 4096;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
$L__BB150_14:
.pragma "nounroll";
ld.global.nc.u32 %r142, [%rd121+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-4096];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r144, [%rd121+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-3072];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r146, [%rd121+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-2048];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r148, [%rd121+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-1024];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r150, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r152, [%rd121+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+1024];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r154, [%rd121+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+2048];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r156, [%rd121+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+3072];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r228, %r228, 1024;
add.s32 %r226, %r226, 8;
add.s64 %rd121, %rd121, 4096;
add.s64 %rd120, %rd120, 8192;
setp.ne.s32 %p18, %r226, 0;
@%p18 bra $L__BB150_14;
$L__BB150_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB150_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB150_18;
mul.wide.u32 %rd95, %r228, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r158, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r228, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r160, [%rd96+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+1024];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r162, [%rd96+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+2048];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r164, [%rd96+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+3072];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r228, %r228, 512;
$L__BB150_18:
and.b32 %r166, %r13, 3;
setp.eq.s32 %p21, %r166, 0;
@%p21 bra $L__BB150_34;
setp.eq.s32 %p22, %r166, 1;
@%p22 bra $L__BB150_21;
mul.wide.u32 %rd99, %r228, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r167, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r228, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r169, [%rd100+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+1024];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r228, %r228, 256;
$L__BB150_21:
and.b32 %r171, %r12, 128;
setp.ne.s32 %p23, %r171, 0;
@%p23 bra $L__BB150_34;
mul.wide.u32 %rd103, %r228, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r172, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r228, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB150_34;
$L__BB150_23:
not.b32 %r74, %r9;
add.s32 %r25, %r39, %r74;
shr.u32 %r75, %r25, 7;
add.s32 %r26, %r75, 1;
setp.lt.u32 %p10, %r25, 896;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB150_26;
and.b32 %r76, %r26, 67108856;
neg.s32 %r234, %r76;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 2048;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 4096;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
$L__BB150_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd124+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r79, [%rd123+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-4096];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r81, [%rd124+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r83, [%rd123+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-3072];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r85, [%rd124+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r87, [%rd123+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-2048];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r89, [%rd124+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r91, [%rd123+-512];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-1024];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r93, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r95, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r97, [%rd124+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r99, [%rd123+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+1024];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r101, [%rd124+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r103, [%rd123+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+2048];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r105, [%rd124+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r107, [%rd123+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+3072];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r235, %r235, 1024;
add.s32 %r234, %r234, 8;
add.s64 %rd124, %rd124, 4096;
add.s64 %rd123, %rd123, 4096;
add.s64 %rd122, %rd122, 8192;
setp.eq.s32 %p11, %r234, 0;
@%p11 bra $L__BB150_26;
bra.uni $L__BB150_25;
$L__BB150_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB150_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB150_29;
mul.wide.u32 %rd72, %r235, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r109, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r111, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r235, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r113, [%rd73+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r115, [%rd74+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+1024];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r117, [%rd73+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r119, [%rd74+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+2048];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r121, [%rd73+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r123, [%rd74+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+3072];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r235, %r235, 512;
$L__BB150_29:
and.b32 %r125, %r26, 3;
setp.eq.s32 %p14, %r125, 0;
@%p14 bra $L__BB150_34;
setp.eq.s32 %p15, %r125, 1;
@%p15 bra $L__BB150_32;
mul.wide.u32 %rd77, %r235, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r126, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r128, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r235, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r130, [%rd78+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r132, [%rd79+512];
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+1024];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r235, %r235, 256;
$L__BB150_32:
and.b32 %r134, %r25, 128;
setp.ne.s32 %p16, %r134, 0;
@%p16 bra $L__BB150_34;
mul.wide.u32 %rd82, %r235, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r135, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r137, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r235, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB150_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r174, %f376;
shfl.sync.bfly.b32	%r175|%p25, %r174, 16, 31, -1;
mov.b32 %f294, %r175;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r176, %f295;
shfl.sync.bfly.b32	%r177|%p26, %r176, 8, 31, -1;
mov.b32 %f296, %r177;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r178, %f297;
shfl.sync.bfly.b32	%r179|%p27, %r178, 4, 31, -1;
mov.b32 %f298, %r179;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r180, %f299;
shfl.sync.bfly.b32	%r181|%p28, %r180, 2, 31, -1;
mov.b32 %f300, %r181;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r182, %f301;
shfl.sync.bfly.b32	%r183|%p29, %r182, 1, 31, -1;
mov.b32 %f302, %r183;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB150_36;
mov.b32 %r184, %f377;
shfl.sync.bfly.b32	%r185|%p30, %r184, 16, 31, -1;
mov.b32 %f303, %r185;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r186, %f304;
shfl.sync.bfly.b32	%r187|%p31, %r186, 8, 31, -1;
mov.b32 %f305, %r187;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r188, %f306;
shfl.sync.bfly.b32	%r189|%p32, %r188, 4, 31, -1;
mov.b32 %f307, %r189;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r190, %f308;
shfl.sync.bfly.b32	%r191|%p33, %r190, 2, 31, -1;
mov.b32 %f309, %r191;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r192, %f310;
shfl.sync.bfly.b32	%r193|%p34, %r192, 1, 31, -1;
mov.b32 %f311, %r193;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r194, %r9, 3;
and.b32 %r195, %r194, 124;
mov.u32 %r196, data_mmv;
add.s32 %r197, %r196, %r195;
st.shared.f32 [%r197], %f383;
st.shared.f32 [%r197+128], %f377;
bra.uni $L__BB150_37;
$L__BB150_36:
shr.u32 %r198, %r9, 3;
and.b32 %r199, %r198, 124;
mov.u32 %r200, data_mmv;
add.s32 %r201, %r200, %r199;
st.shared.f32 [%r201], %f383;
$L__BB150_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB150_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r202, %f312;
shfl.sync.bfly.b32	%r203|%p37, %r202, 16, 31, -1;
mov.b32 %f313, %r203;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r204, %f314;
shfl.sync.bfly.b32	%r205|%p38, %r204, 8, 31, -1;
mov.b32 %f315, %r205;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r206, %f316;
shfl.sync.bfly.b32	%r207|%p39, %r206, 4, 31, -1;
mov.b32 %f317, %r207;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r208, %f318;
shfl.sync.bfly.b32	%r209|%p40, %r208, 2, 31, -1;
mov.b32 %f319, %r209;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r210, %f320;
shfl.sync.bfly.b32	%r211|%p41, %r210, 1, 31, -1;
mov.b32 %f321, %r211;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB150_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r212, %f322;
shfl.sync.bfly.b32	%r213|%p42, %r212, 16, 31, -1;
mov.b32 %f323, %r213;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r214, %f324;
shfl.sync.bfly.b32	%r215|%p43, %r214, 8, 31, -1;
mov.b32 %f325, %r215;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r216, %f326;
shfl.sync.bfly.b32	%r217|%p44, %r216, 4, 31, -1;
mov.b32 %f327, %r217;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r218, %f328;
shfl.sync.bfly.b32	%r219|%p45, %r218, 2, 31, -1;
mov.b32 %f329, %r219;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r220, %f330;
shfl.sync.bfly.b32	%r221|%p46, %r220, 1, 31, -1;
mov.b32 %f331, %r221;
add.ftz.f32 %f377, %f330, %f331;
$L__BB150_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB150_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB150_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB150_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB150_52;
@%p1 bra $L__BB150_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB150_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB150_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB150_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB150_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB150_52;
$L__BB150_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB150_52;
$L__BB150_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB150_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB150_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<238>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
)PTX"
R"PTX(ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB152_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r226, %r60, %r43;
mov.u32 %r225, %r2;
mov.u32 %r227, %r2;
bra.uni $L__BB152_3;
$L__BB152_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r225, [%rd43];
rem.s32 %r227, %r2, %r40;
mov.u32 %r226, %r225;
$L__BB152_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r226, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r227, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB152_5;
mul.lo.s32 %r68, %r225, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB152_5:
@%p1 bra $L__BB152_7;
mul.lo.s32 %r69, %r225, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB152_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB152_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB152_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB152_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB152_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB152_23;
not.b32 %r140, %r9;
add.s32 %r141, %r39, %r140;
mul.hi.u32 %r142, %r141, -858993459;
shr.u32 %r12, %r142, 7;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r141, 1120;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
@%p17 bra $L__BB152_15;
and.b32 %r143, %r13, 67108856;
neg.s32 %r228, %r143;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 2560;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 5120;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
$L__BB152_14:
.pragma "nounroll";
ld.global.nc.u32 %r144, [%rd121+-2560];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-5120];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r146, [%rd121+-1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-3840];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r148, [%rd121+-1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-2560];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r150, [%rd121+-640];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-1280];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r152, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r154, [%rd121+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+1280];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r156, [%rd121+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+2560];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r158, [%rd121+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+3840];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r230, %r230, 1280;
add.s32 %r228, %r228, 8;
add.s64 %rd121, %rd121, 5120;
add.s64 %rd120, %rd120, 10240;
setp.ne.s32 %p18, %r228, 0;
@%p18 bra $L__BB152_14;
$L__BB152_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB152_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB152_18;
mul.wide.u32 %rd95, %r230, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r160, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r230, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r162, [%rd96+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+1280];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r164, [%rd96+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+2560];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r166, [%rd96+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+3840];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r230, %r230, 640;
$L__BB152_18:
and.b32 %r168, %r13, 3;
setp.eq.s32 %p21, %r168, 0;
@%p21 bra $L__BB152_34;
setp.eq.s32 %p22, %r168, 1;
@%p22 bra $L__BB152_21;
mul.wide.u32 %rd99, %r230, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r169, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r230, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r171, [%rd100+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+1280];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r230, %r230, 320;
$L__BB152_21:
and.b32 %r173, %r12, 1;
setp.eq.b32 %p23, %r173, 1;
@%p23 bra $L__BB152_34;
mul.wide.u32 %rd103, %r230, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r174, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r230, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB152_34;
$L__BB152_23:
not.b32 %r74, %r9;
add.s32 %r75, %r39, %r74;
mul.hi.u32 %r76, %r75, -858993459;
shr.u32 %r25, %r76, 7;
add.s32 %r26, %r25, 1;
setp.lt.u32 %p10, %r75, 1120;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB152_26;
and.b32 %r77, %r26, 67108856;
neg.s32 %r236, %r77;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 2560;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 5120;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
$L__BB152_25:
.pragma "nounroll";
ld.global.nc.u32 %r78, [%rd124+-2560];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r80, [%rd123+-2560];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-5120];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r82, [%rd124+-1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r84, [%rd123+-1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-3840];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r86, [%rd124+-1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r88, [%rd123+-1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-2560];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r90, [%rd124+-640];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r92, [%rd123+-640];
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-1280];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r94, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r96, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r98, [%rd124+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r100, [%rd123+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+1280];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r102, [%rd124+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r104, [%rd123+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+2560];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r106, [%rd124+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r108, [%rd123+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+3840];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r237, %r237, 1280;
add.s32 %r236, %r236, 8;
add.s64 %rd124, %rd124, 5120;
add.s64 %rd123, %rd123, 5120;
add.s64 %rd122, %rd122, 10240;
setp.eq.s32 %p11, %r236, 0;
@%p11 bra $L__BB152_26;
bra.uni $L__BB152_25;
$L__BB152_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB152_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB152_29;
mul.wide.u32 %rd72, %r237, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r110, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r112, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r237, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r114, [%rd73+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r116, [%rd74+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+1280];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r118, [%rd73+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r120, [%rd74+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+2560];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r122, [%rd73+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r124, [%rd74+1920];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+3840];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r237, %r237, 640;
$L__BB152_29:
and.b32 %r126, %r26, 3;
setp.eq.s32 %p14, %r126, 0;
@%p14 bra $L__BB152_34;
setp.eq.s32 %p15, %r126, 1;
@%p15 bra $L__BB152_32;
mul.wide.u32 %rd77, %r237, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r127, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r129, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r237, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r131, [%rd78+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r133, [%rd79+640];
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+1280];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r237, %r237, 320;
$L__BB152_32:
and.b32 %r135, %r25, 1;
setp.eq.b32 %p16, %r135, 1;
@%p16 bra $L__BB152_34;
mul.wide.u32 %rd82, %r237, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r136, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r138, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r237, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB152_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r176, %f376;
shfl.sync.bfly.b32	%r177|%p25, %r176, 16, 31, -1;
mov.b32 %f294, %r177;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r178, %f295;
shfl.sync.bfly.b32	%r179|%p26, %r178, 8, 31, -1;
mov.b32 %f296, %r179;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r180, %f297;
shfl.sync.bfly.b32	%r181|%p27, %r180, 4, 31, -1;
mov.b32 %f298, %r181;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r182, %f299;
shfl.sync.bfly.b32	%r183|%p28, %r182, 2, 31, -1;
mov.b32 %f300, %r183;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r184, %f301;
shfl.sync.bfly.b32	%r185|%p29, %r184, 1, 31, -1;
mov.b32 %f302, %r185;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB152_36;
mov.b32 %r186, %f377;
shfl.sync.bfly.b32	%r187|%p30, %r186, 16, 31, -1;
mov.b32 %f303, %r187;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r188, %f304;
shfl.sync.bfly.b32	%r189|%p31, %r188, 8, 31, -1;
mov.b32 %f305, %r189;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r190, %f306;
shfl.sync.bfly.b32	%r191|%p32, %r190, 4, 31, -1;
mov.b32 %f307, %r191;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r192, %f308;
shfl.sync.bfly.b32	%r193|%p33, %r192, 2, 31, -1;
mov.b32 %f309, %r193;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r194, %f310;
shfl.sync.bfly.b32	%r195|%p34, %r194, 1, 31, -1;
mov.b32 %f311, %r195;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r196, %r9, 3;
and.b32 %r197, %r196, 124;
mov.u32 %r198, data_mmv;
add.s32 %r199, %r198, %r197;
st.shared.f32 [%r199], %f383;
st.shared.f32 [%r199+128], %f377;
bra.uni $L__BB152_37;
$L__BB152_36:
shr.u32 %r200, %r9, 3;
and.b32 %r201, %r200, 124;
mov.u32 %r202, data_mmv;
add.s32 %r203, %r202, %r201;
st.shared.f32 [%r203], %f383;
$L__BB152_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB152_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r204, %f312;
shfl.sync.bfly.b32	%r205|%p37, %r204, 16, 31, -1;
mov.b32 %f313, %r205;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r206, %f314;
shfl.sync.bfly.b32	%r207|%p38, %r206, 8, 31, -1;
mov.b32 %f315, %r207;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r208, %f316;
shfl.sync.bfly.b32	%r209|%p39, %r208, 4, 31, -1;
mov.b32 %f317, %r209;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r210, %f318;
shfl.sync.bfly.b32	%r211|%p40, %r210, 2, 31, -1;
mov.b32 %f319, %r211;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r212, %f320;
shfl.sync.bfly.b32	%r213|%p41, %r212, 1, 31, -1;
mov.b32 %f321, %r213;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB152_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r214, %f322;
shfl.sync.bfly.b32	%r215|%p42, %r214, 16, 31, -1;
mov.b32 %f323, %r215;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r216, %f324;
shfl.sync.bfly.b32	%r217|%p43, %r216, 8, 31, -1;
mov.b32 %f325, %r217;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r218, %f326;
shfl.sync.bfly.b32	%r219|%p44, %r218, 4, 31, -1;
mov.b32 %f327, %r219;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r220, %f328;
shfl.sync.bfly.b32	%r221|%p45, %r220, 2, 31, -1;
mov.b32 %f329, %r221;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r222, %f330;
shfl.sync.bfly.b32	%r223|%p46, %r222, 1, 31, -1;
mov.b32 %f331, %r223;
add.ftz.f32 %f377, %f330, %f331;
$L__BB152_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB152_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB152_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB152_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB152_52;
@%p1 bra $L__BB152_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB152_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB152_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB152_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB152_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB152_52;
$L__BB152_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB152_52;
$L__BB152_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB152_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB152_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<238>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB154_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r226, %r60, %r43;
mov.u32 %r225, %r2;
mov.u32 %r227, %r2;
bra.uni $L__BB154_3;
$L__BB154_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r225, [%rd43];
rem.s32 %r227, %r2, %r40;
mov.u32 %r226, %r225;
$L__BB154_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r226, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r227, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB154_5;
mul.lo.s32 %r68, %r225, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB154_5:
@%p1 bra $L__BB154_7;
mul.lo.s32 %r69, %r225, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB154_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB154_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB154_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB154_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB154_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB154_23;
not.b32 %r140, %r9;
add.s32 %r141, %r39, %r140;
mul.hi.u32 %r142, %r141, -1431655765;
shr.u32 %r12, %r142, 7;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r141, 1344;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
@%p17 bra $L__BB154_15;
and.b32 %r143, %r13, 67108856;
neg.s32 %r228, %r143;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 3072;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 6144;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
$L__BB154_14:
.pragma "nounroll";
ld.global.nc.u32 %r144, [%rd121+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-6144];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r146, [%rd121+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-4608];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r148, [%rd121+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-3072];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r150, [%rd121+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-1536];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r152, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r154, [%rd121+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+1536];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r156, [%rd121+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+3072];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r158, [%rd121+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+4608];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r230, %r230, 1536;
add.s32 %r228, %r228, 8;
add.s64 %rd121, %rd121, 6144;
add.s64 %rd120, %rd120, 12288;
setp.ne.s32 %p18, %r228, 0;
@%p18 bra $L__BB154_14;
$L__BB154_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB154_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB154_18;
mul.wide.u32 %rd95, %r230, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r160, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r230, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r162, [%rd96+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+1536];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r164, [%rd96+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+3072];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r166, [%rd96+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+4608];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r230, %r230, 768;
$L__BB154_18:
and.b32 %r168, %r13, 3;
setp.eq.s32 %p21, %r168, 0;
@%p21 bra $L__BB154_34;
setp.eq.s32 %p22, %r168, 1;
@%p22 bra $L__BB154_21;
mul.wide.u32 %rd99, %r230, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r169, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r230, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r171, [%rd100+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+1536];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r230, %r230, 384;
$L__BB154_21:
and.b32 %r173, %r12, 1;
setp.eq.b32 %p23, %r173, 1;
@%p23 bra $L__BB154_34;
mul.wide.u32 %rd103, %r230, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r174, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r230, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB154_34;
$L__BB154_23:
not.b32 %r74, %r9;
add.s32 %r75, %r39, %r74;
mul.hi.u32 %r76, %r75, -1431655765;
shr.u32 %r25, %r76, 7;
add.s32 %r26, %r25, 1;
setp.lt.u32 %p10, %r75, 1344;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB154_26;
and.b32 %r77, %r26, 67108856;
neg.s32 %r236, %r77;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 3072;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 6144;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
$L__BB154_25:
.pragma "nounroll";
ld.global.nc.u32 %r78, [%rd124+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r80, [%rd123+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-6144];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r82, [%rd124+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r84, [%rd123+-2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-4608];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r86, [%rd124+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r88, [%rd123+-1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-3072];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r90, [%rd124+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r92, [%rd123+-768];
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-1536];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r94, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r96, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r98, [%rd124+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r100, [%rd123+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+1536];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r102, [%rd124+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r104, [%rd123+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+3072];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r106, [%rd124+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r108, [%rd123+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+4608];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r237, %r237, 1536;
add.s32 %r236, %r236, 8;
add.s64 %rd124, %rd124, 6144;
add.s64 %rd123, %rd123, 6144;
add.s64 %rd122, %rd122, 12288;
setp.eq.s32 %p11, %r236, 0;
@%p11 bra $L__BB154_26;
bra.uni $L__BB154_25;
$L__BB154_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB154_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB154_29;
mul.wide.u32 %rd72, %r237, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r110, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r112, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r237, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r114, [%rd73+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r116, [%rd74+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+1536];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r118, [%rd73+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r120, [%rd74+1536];
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+3072];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r122, [%rd73+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r124, [%rd74+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+4608];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r237, %r237, 768;
$L__BB154_29:
and.b32 %r126, %r26, 3;
setp.eq.s32 %p14, %r126, 0;
@%p14 bra $L__BB154_34;
setp.eq.s32 %p15, %r126, 1;
@%p15 bra $L__BB154_32;
mul.wide.u32 %rd77, %r237, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r127, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r129, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r237, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r131, [%rd78+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r133, [%rd79+768];
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+1536];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r237, %r237, 384;
$L__BB154_32:
and.b32 %r135, %r25, 1;
setp.eq.b32 %p16, %r135, 1;
@%p16 bra $L__BB154_34;
mul.wide.u32 %rd82, %r237, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r136, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r138, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r237, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB154_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r176, %f376;
shfl.sync.bfly.b32	%r177|%p25, %r176, 16, 31, -1;
mov.b32 %f294, %r177;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r178, %f295;
shfl.sync.bfly.b32	%r179|%p26, %r178, 8, 31, -1;
mov.b32 %f296, %r179;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r180, %f297;
shfl.sync.bfly.b32	%r181|%p27, %r180, 4, 31, -1;
mov.b32 %f298, %r181;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r182, %f299;
shfl.sync.bfly.b32	%r183|%p28, %r182, 2, 31, -1;
mov.b32 %f300, %r183;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r184, %f301;
shfl.sync.bfly.b32	%r185|%p29, %r184, 1, 31, -1;
mov.b32 %f302, %r185;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB154_36;
mov.b32 %r186, %f377;
shfl.sync.bfly.b32	%r187|%p30, %r186, 16, 31, -1;
mov.b32 %f303, %r187;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r188, %f304;
shfl.sync.bfly.b32	%r189|%p31, %r188, 8, 31, -1;
mov.b32 %f305, %r189;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r190, %f306;
shfl.sync.bfly.b32	%r191|%p32, %r190, 4, 31, -1;
mov.b32 %f307, %r191;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r192, %f308;
shfl.sync.bfly.b32	%r193|%p33, %r192, 2, 31, -1;
mov.b32 %f309, %r193;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r194, %f310;
shfl.sync.bfly.b32	%r195|%p34, %r194, 1, 31, -1;
mov.b32 %f311, %r195;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r196, %r9, 3;
and.b32 %r197, %r196, 124;
mov.u32 %r198, data_mmv;
add.s32 %r199, %r198, %r197;
st.shared.f32 [%r199], %f383;
st.shared.f32 [%r199+128], %f377;
bra.uni $L__BB154_37;
$L__BB154_36:
shr.u32 %r200, %r9, 3;
and.b32 %r201, %r200, 124;
mov.u32 %r202, data_mmv;
add.s32 %r203, %r202, %r201;
st.shared.f32 [%r203], %f383;
$L__BB154_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB154_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r204, %f312;
shfl.sync.bfly.b32	%r205|%p37, %r204, 16, 31, -1;
mov.b32 %f313, %r205;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r206, %f314;
shfl.sync.bfly.b32	%r207|%p38, %r206, 8, 31, -1;
mov.b32 %f315, %r207;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r208, %f316;
shfl.sync.bfly.b32	%r209|%p39, %r208, 4, 31, -1;
mov.b32 %f317, %r209;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r210, %f318;
shfl.sync.bfly.b32	%r211|%p40, %r210, 2, 31, -1;
mov.b32 %f319, %r211;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r212, %f320;
shfl.sync.bfly.b32	%r213|%p41, %r212, 1, 31, -1;
mov.b32 %f321, %r213;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB154_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r214, %f322;
shfl.sync.bfly.b32	%r215|%p42, %r214, 16, 31, -1;
mov.b32 %f323, %r215;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r216, %f324;
shfl.sync.bfly.b32	%r217|%p43, %r216, 8, 31, -1;
mov.b32 %f325, %r217;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r218, %f326;
shfl.sync.bfly.b32	%r219|%p44, %r218, 4, 31, -1;
mov.b32 %f327, %r219;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r220, %f328;
shfl.sync.bfly.b32	%r221|%p45, %r220, 2, 31, -1;
mov.b32 %f329, %r221;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r222, %f330;
shfl.sync.bfly.b32	%r223|%p46, %r222, 1, 31, -1;
mov.b32 %f331, %r223;
add.ftz.f32 %f377, %f330, %f331;
$L__BB154_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB154_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB154_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB154_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB154_52;
@%p1 bra $L__BB154_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB154_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB154_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB154_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB154_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB154_52;
$L__BB154_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB154_52;
$L__BB154_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB154_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB154_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<238>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
)PTX"
R"PTX(ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB156_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r226, %r60, %r43;
mov.u32 %r225, %r2;
mov.u32 %r227, %r2;
bra.uni $L__BB156_3;
$L__BB156_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r225, [%rd43];
rem.s32 %r227, %r2, %r40;
mov.u32 %r226, %r225;
$L__BB156_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r226, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r227, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB156_5;
mul.lo.s32 %r68, %r225, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB156_5:
@%p1 bra $L__BB156_7;
mul.lo.s32 %r69, %r225, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB156_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB156_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB156_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB156_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB156_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB156_23;
not.b32 %r140, %r9;
add.s32 %r141, %r39, %r140;
shr.u32 %r142, %r141, 5;
mul.hi.u32 %r12, %r142, 613566757;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r141, 1568;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
@%p17 bra $L__BB156_15;
and.b32 %r143, %r13, 67108856;
neg.s32 %r228, %r143;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 3584;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 7168;
mov.f32 %f376, 0f00000000;
mov.u32 %r230, %r9;
$L__BB156_14:
.pragma "nounroll";
ld.global.nc.u32 %r144, [%rd121+-3584];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-7168];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r146, [%rd121+-2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-5376];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r148, [%rd121+-1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-3584];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r150, [%rd121+-896];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-1792];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r152, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r154, [%rd121+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+1792];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r156, [%rd121+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+3584];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r158, [%rd121+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+5376];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r230, %r230, 1792;
add.s32 %r228, %r228, 8;
add.s64 %rd121, %rd121, 7168;
add.s64 %rd120, %rd120, 14336;
setp.ne.s32 %p18, %r228, 0;
@%p18 bra $L__BB156_14;
$L__BB156_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB156_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB156_18;
mul.wide.u32 %rd95, %r230, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r160, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r230, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r162, [%rd96+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+1792];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r164, [%rd96+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+3584];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r166, [%rd96+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+5376];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r230, %r230, 896;
$L__BB156_18:
and.b32 %r168, %r13, 3;
setp.eq.s32 %p21, %r168, 0;
@%p21 bra $L__BB156_34;
setp.eq.s32 %p22, %r168, 1;
@%p22 bra $L__BB156_21;
mul.wide.u32 %rd99, %r230, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r169, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r230, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r171, [%rd100+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+1792];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r230, %r230, 448;
$L__BB156_21:
and.b32 %r173, %r12, 1;
setp.eq.b32 %p23, %r173, 1;
@%p23 bra $L__BB156_34;
mul.wide.u32 %rd103, %r230, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r174, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r230, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB156_34;
$L__BB156_23:
not.b32 %r74, %r9;
add.s32 %r75, %r39, %r74;
shr.u32 %r76, %r75, 5;
mul.hi.u32 %r25, %r76, 613566757;
add.s32 %r26, %r25, 1;
setp.lt.u32 %p10, %r75, 1568;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB156_26;
and.b32 %r77, %r26, 67108856;
neg.s32 %r236, %r77;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 3584;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 7168;
mov.f32 %f377, 0f00000000;
mov.u32 %r237, %r9;
$L__BB156_25:
.pragma "nounroll";
ld.global.nc.u32 %r78, [%rd124+-3584];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r80, [%rd123+-3584];
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r80;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-7168];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r82, [%rd124+-2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r84, [%rd123+-2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r84;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-5376];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r86, [%rd124+-1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r86;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r88, [%rd123+-1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r88;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-3584];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r90, [%rd124+-896];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r92, [%rd123+-896];
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r92;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-1792];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r94, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r94;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r96, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r96;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r98, [%rd124+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r98;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r100, [%rd123+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r100;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+1792];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r102, [%rd124+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r102;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r104, [%rd123+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r104;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+3584];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r106, [%rd124+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r106;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r108, [%rd123+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r108;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+5376];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r237, %r237, 1792;
add.s32 %r236, %r236, 8;
add.s64 %rd124, %rd124, 7168;
add.s64 %rd123, %rd123, 7168;
add.s64 %rd122, %rd122, 14336;
setp.eq.s32 %p11, %r236, 0;
@%p11 bra $L__BB156_26;
bra.uni $L__BB156_25;
$L__BB156_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB156_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB156_29;
mul.wide.u32 %rd72, %r237, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r110, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r110;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r112, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r112;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r237, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r114, [%rd73+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r114;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r116, [%rd74+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r116;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+1792];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r118, [%rd73+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r118;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r120, [%rd74+1792];
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r120;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+3584];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r122, [%rd73+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r122;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r124, [%rd74+2688];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+5376];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r237, %r237, 896;
$L__BB156_29:
and.b32 %r126, %r26, 3;
setp.eq.s32 %p14, %r126, 0;
@%p14 bra $L__BB156_34;
setp.eq.s32 %p15, %r126, 1;
@%p15 bra $L__BB156_32;
mul.wide.u32 %rd77, %r237, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r127, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r129, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r237, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r131, [%rd78+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r133, [%rd79+896];
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+1792];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r237, %r237, 448;
$L__BB156_32:
and.b32 %r135, %r25, 1;
setp.eq.b32 %p16, %r135, 1;
@%p16 bra $L__BB156_34;
mul.wide.u32 %rd82, %r237, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r136, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r136;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r138, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r138;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r237, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB156_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r176, %f376;
shfl.sync.bfly.b32	%r177|%p25, %r176, 16, 31, -1;
mov.b32 %f294, %r177;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r178, %f295;
shfl.sync.bfly.b32	%r179|%p26, %r178, 8, 31, -1;
mov.b32 %f296, %r179;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r180, %f297;
shfl.sync.bfly.b32	%r181|%p27, %r180, 4, 31, -1;
mov.b32 %f298, %r181;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r182, %f299;
shfl.sync.bfly.b32	%r183|%p28, %r182, 2, 31, -1;
mov.b32 %f300, %r183;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r184, %f301;
shfl.sync.bfly.b32	%r185|%p29, %r184, 1, 31, -1;
mov.b32 %f302, %r185;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB156_36;
mov.b32 %r186, %f377;
shfl.sync.bfly.b32	%r187|%p30, %r186, 16, 31, -1;
mov.b32 %f303, %r187;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r188, %f304;
shfl.sync.bfly.b32	%r189|%p31, %r188, 8, 31, -1;
mov.b32 %f305, %r189;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r190, %f306;
shfl.sync.bfly.b32	%r191|%p32, %r190, 4, 31, -1;
mov.b32 %f307, %r191;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r192, %f308;
shfl.sync.bfly.b32	%r193|%p33, %r192, 2, 31, -1;
mov.b32 %f309, %r193;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r194, %f310;
shfl.sync.bfly.b32	%r195|%p34, %r194, 1, 31, -1;
mov.b32 %f311, %r195;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r196, %r9, 3;
and.b32 %r197, %r196, 124;
mov.u32 %r198, data_mmv;
add.s32 %r199, %r198, %r197;
st.shared.f32 [%r199], %f383;
st.shared.f32 [%r199+128], %f377;
bra.uni $L__BB156_37;
$L__BB156_36:
shr.u32 %r200, %r9, 3;
and.b32 %r201, %r200, 124;
mov.u32 %r202, data_mmv;
add.s32 %r203, %r202, %r201;
st.shared.f32 [%r203], %f383;
$L__BB156_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB156_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r204, %f312;
shfl.sync.bfly.b32	%r205|%p37, %r204, 16, 31, -1;
mov.b32 %f313, %r205;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r206, %f314;
shfl.sync.bfly.b32	%r207|%p38, %r206, 8, 31, -1;
mov.b32 %f315, %r207;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r208, %f316;
shfl.sync.bfly.b32	%r209|%p39, %r208, 4, 31, -1;
mov.b32 %f317, %r209;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r210, %f318;
shfl.sync.bfly.b32	%r211|%p40, %r210, 2, 31, -1;
mov.b32 %f319, %r211;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r212, %f320;
shfl.sync.bfly.b32	%r213|%p41, %r212, 1, 31, -1;
mov.b32 %f321, %r213;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB156_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r214, %f322;
shfl.sync.bfly.b32	%r215|%p42, %r214, 16, 31, -1;
mov.b32 %f323, %r215;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r216, %f324;
shfl.sync.bfly.b32	%r217|%p43, %r216, 8, 31, -1;
mov.b32 %f325, %r217;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r218, %f326;
shfl.sync.bfly.b32	%r219|%p44, %r218, 4, 31, -1;
mov.b32 %f327, %r219;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r220, %f328;
shfl.sync.bfly.b32	%r221|%p45, %r220, 2, 31, -1;
mov.b32 %f329, %r221;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r222, %f330;
shfl.sync.bfly.b32	%r223|%p46, %r222, 1, 31, -1;
mov.b32 %f331, %r223;
add.ftz.f32 %f377, %f330, %f331;
$L__BB156_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB156_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB156_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB156_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB156_52;
@%p1 bra $L__BB156_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB156_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB156_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB156_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB156_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB156_52;
$L__BB156_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB156_52;
$L__BB156_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB156_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB156_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<5>;
.reg .b32 %r<236>;
.reg .b32 %f<384>;
.reg .b64 %rd<125>;
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd40, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r51, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r52, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r53, [_Z13mul_mat_vec_fI6__halffLi1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd40;
cvta.to.global.u64 %rd2, %rd39;
cvta.to.global.u64 %rd119, %rd37;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd34, 0;
@%p2 bra $L__BB158_2;
mul.hi.u32 %r59, %r2, %r42;
add.s32 %r60, %r59, %r2;
shr.u32 %r224, %r60, %r43;
mov.u32 %r223, %r2;
mov.u32 %r225, %r2;
bra.uni $L__BB158_3;
$L__BB158_2:
cvta.to.global.u64 %rd41, %rd34;
mul.wide.u32 %rd42, %r2, 4;
add.s64 %rd43, %rd41, %rd42;
ld.global.nc.u32 %r223, [%rd43];
rem.s32 %r225, %r2, %r40;
mov.u32 %r224, %r223;
$L__BB158_3:
mov.u32 %r61, %ctaid.z;
mul.hi.u32 %r62, %r61, %r48;
add.s32 %r63, %r62, %r61;
shr.u32 %r64, %r63, %r49;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd45, %r64, %r51;
mul.lo.s32 %r65, %r224, %r45;
cvt.s64.s32 %rd46, %r65;
mul.lo.s32 %r66, %r41, %r1;
cvt.s64.s32 %rd47, %r66;
add.s64 %rd48, %rd45, %rd47;
add.s64 %rd7, %rd48, %rd46;
cvt.u64.u32 %rd49, %r61;
cvt.s64.s32 %rd50, %r52;
mul.lo.s32 %r67, %r225, %r46;
cvt.s64.s32 %rd51, %r67;
mad.lo.s64 %rd8, %rd50, %rd49, %rd51;
cvt.s64.s32 %rd52, %r53;
mul.lo.s64 %rd9, %rd52, %rd49;
mul.lo.s32 %r10, %r47, %r2;
setp.eq.s64 %p3, %rd36, 0;
setp.eq.s64 %p4, %rd35, 0;
setp.eq.s64 %p5, %rd37, 0;
cvta.to.global.u64 %rd53, %rd36;
selp.b64 %rd10, 0, %rd53, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd118, 0;
@%p4 bra $L__BB158_5;
mul.lo.s32 %r68, %r223, %r47;
cvt.s64.s32 %rd54, %r68;
add.s64 %rd55, %rd9, %rd54;
cvta.to.global.u64 %rd56, %rd35;
shl.b64 %rd57, %rd55, 2;
add.s64 %rd118, %rd56, %rd57;
$L__BB158_5:
@%p1 bra $L__BB158_7;
mul.lo.s32 %r69, %r223, %r47;
cvt.s64.s32 %rd58, %r69;
add.s64 %rd59, %rd9, %rd58;
shl.b64 %rd60, %rd59, 2;
add.s64 %rd119, %rd119, %rd60;
$L__BB158_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r70, %r9, 2;
mov.u32 %r71, data_mmv;
add.s32 %r11, %r71, %r70;
@%p6 bra $L__BB158_10;
mov.b32 %r72, 0;
st.shared.u32 [%r11], %r72;
@%p3 bra $L__BB158_10;
mov.b32 %r73, 0;
st.shared.u32 [%r11+128], %r73;
$L__BB158_10:
bar.sync 0;
setp.ge.s32 %p8, %r9, %r39;
mov.f32 %f376, 0f00000000;
mov.f32 %f377, %f376;
@%p8 bra $L__BB158_34;
shl.b64 %rd61, %rd7, 1;
add.s64 %rd15, %rd2, %rd61;
shl.b64 %rd62, %rd8, 2;
add.s64 %rd16, %rd1, %rd62;
setp.ne.s64 %p9, %rd36, 0;
@%p9 bra $L__BB158_23;
not.b32 %r139, %r9;
add.s32 %r12, %r39, %r139;
shr.u32 %r140, %r12, 8;
add.s32 %r13, %r140, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p17, %r12, 1792;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
@%p17 bra $L__BB158_15;
and.b32 %r141, %r13, 33554424;
neg.s32 %r226, %r141;
mul.wide.u32 %rd87, %r9, 4;
add.s64 %rd89, %rd87, %rd61;
add.s64 %rd90, %rd89, %rd2;
add.s64 %rd121, %rd90, 4096;
mul.wide.u32 %rd91, %r9, 8;
add.s64 %rd93, %rd91, %rd62;
add.s64 %rd94, %rd93, %rd1;
add.s64 %rd120, %rd94, 8192;
mov.f32 %f376, 0f00000000;
mov.u32 %r228, %r9;
$L__BB158_14:
.pragma "nounroll";
ld.global.nc.u32 %r142, [%rd121+-4096];
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f203, high;}
ld.global.nc.v2.f32 {%f218, %f219}, [%rd120+-8192];
fma.rn.ftz.f32 %f220, %f202, %f218, %f376;
fma.rn.ftz.f32 %f221, %f203, %f219, %f220;
ld.global.nc.u32 %r144, [%rd121+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r144;
cvt.f32.f16 %f205, high;}
ld.global.nc.v2.f32 {%f222, %f223}, [%rd120+-6144];
fma.rn.ftz.f32 %f224, %f204, %f222, %f221;
fma.rn.ftz.f32 %f225, %f205, %f223, %f224;
ld.global.nc.u32 %r146, [%rd121+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f207, high;}
ld.global.nc.v2.f32 {%f226, %f227}, [%rd120+-4096];
fma.rn.ftz.f32 %f228, %f206, %f226, %f225;
fma.rn.ftz.f32 %f229, %f207, %f227, %f228;
ld.global.nc.u32 %r148, [%rd121+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r148;
cvt.f32.f16 %f209, high;}
ld.global.nc.v2.f32 {%f230, %f231}, [%rd120+-2048];
fma.rn.ftz.f32 %f232, %f208, %f230, %f229;
fma.rn.ftz.f32 %f233, %f209, %f231, %f232;
ld.global.nc.u32 %r150, [%rd121];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f210, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f211, high;}
ld.global.nc.v2.f32 {%f234, %f235}, [%rd120];
fma.rn.ftz.f32 %f236, %f210, %f234, %f233;
fma.rn.ftz.f32 %f237, %f211, %f235, %f236;
ld.global.nc.u32 %r152, [%rd121+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f212, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r152;
cvt.f32.f16 %f213, high;}
ld.global.nc.v2.f32 {%f238, %f239}, [%rd120+2048];
fma.rn.ftz.f32 %f240, %f212, %f238, %f237;
fma.rn.ftz.f32 %f241, %f213, %f239, %f240;
ld.global.nc.u32 %r154, [%rd121+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f214, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r154;
cvt.f32.f16 %f215, high;}
ld.global.nc.v2.f32 {%f242, %f243}, [%rd120+4096];
fma.rn.ftz.f32 %f244, %f214, %f242, %f241;
fma.rn.ftz.f32 %f245, %f215, %f243, %f244;
ld.global.nc.u32 %r156, [%rd121+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f216, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r156;
cvt.f32.f16 %f217, high;}
ld.global.nc.v2.f32 {%f246, %f247}, [%rd120+6144];
fma.rn.ftz.f32 %f248, %f216, %f246, %f245;
fma.rn.ftz.f32 %f376, %f217, %f247, %f248;
add.s32 %r228, %r228, 2048;
add.s32 %r226, %r226, 8;
add.s64 %rd121, %rd121, 8192;
add.s64 %rd120, %rd120, 16384;
setp.ne.s32 %p18, %r226, 0;
@%p18 bra $L__BB158_14;
$L__BB158_15:
setp.eq.s32 %p19, %r14, 0;
mov.f32 %f377, 0f00000000;
@%p19 bra $L__BB158_34;
setp.lt.u32 %p20, %r14, 4;
@%p20 bra $L__BB158_18;
mul.wide.u32 %rd95, %r228, 4;
add.s64 %rd96, %rd15, %rd95;
ld.global.nc.u32 %r158, [%rd96];
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r158;
cvt.f32.f16 %f252, high;}
mul.wide.u32 %rd97, %r228, 8;
add.s64 %rd98, %rd16, %rd97;
ld.global.nc.v2.f32 {%f259, %f260}, [%rd98];
fma.rn.ftz.f32 %f261, %f251, %f259, %f376;
fma.rn.ftz.f32 %f262, %f252, %f260, %f261;
ld.global.nc.u32 %r160, [%rd96+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r160;
cvt.f32.f16 %f254, high;}
ld.global.nc.v2.f32 {%f263, %f264}, [%rd98+2048];
fma.rn.ftz.f32 %f265, %f253, %f263, %f262;
fma.rn.ftz.f32 %f266, %f254, %f264, %f265;
ld.global.nc.u32 %r162, [%rd96+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f256, high;}
ld.global.nc.v2.f32 {%f267, %f268}, [%rd98+4096];
fma.rn.ftz.f32 %f269, %f255, %f267, %f266;
fma.rn.ftz.f32 %f270, %f256, %f268, %f269;
ld.global.nc.u32 %r164, [%rd96+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f258, high;}
ld.global.nc.v2.f32 {%f271, %f272}, [%rd98+6144];
fma.rn.ftz.f32 %f273, %f257, %f271, %f270;
fma.rn.ftz.f32 %f376, %f258, %f272, %f273;
add.s32 %r228, %r228, 1024;
$L__BB158_18:
and.b32 %r166, %r13, 3;
setp.eq.s32 %p21, %r166, 0;
@%p21 bra $L__BB158_34;
setp.eq.s32 %p22, %r166, 1;
@%p22 bra $L__BB158_21;
mul.wide.u32 %rd99, %r228, 4;
add.s64 %rd100, %rd15, %rd99;
ld.global.nc.u32 %r167, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f276, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f277, high;}
mul.wide.u32 %rd101, %r228, 8;
add.s64 %rd102, %rd16, %rd101;
ld.global.nc.v2.f32 {%f280, %f281}, [%rd102];
fma.rn.ftz.f32 %f282, %f276, %f280, %f376;
fma.rn.ftz.f32 %f283, %f277, %f281, %f282;
ld.global.nc.u32 %r169, [%rd100+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f278, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f279, high;}
ld.global.nc.v2.f32 {%f284, %f285}, [%rd102+2048];
fma.rn.ftz.f32 %f286, %f278, %f284, %f283;
fma.rn.ftz.f32 %f376, %f279, %f285, %f286;
add.s32 %r228, %r228, 512;
$L__BB158_21:
and.b32 %r171, %r12, 256;
setp.ne.s32 %p23, %r171, 0;
@%p23 bra $L__BB158_34;
mul.wide.u32 %rd103, %r228, 4;
add.s64 %rd104, %rd15, %rd103;
ld.global.nc.u32 %r172, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f288, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f289, high;}
mul.wide.u32 %rd105, %r228, 8;
add.s64 %rd106, %rd16, %rd105;
ld.global.nc.v2.f32 {%f291, %f292}, [%rd106];
fma.rn.ftz.f32 %f293, %f288, %f291, %f376;
fma.rn.ftz.f32 %f376, %f289, %f292, %f293;
bra.uni $L__BB158_34;
$L__BB158_23:
not.b32 %r74, %r9;
add.s32 %r25, %r39, %r74;
shr.u32 %r75, %r25, 8;
add.s32 %r26, %r75, 1;
setp.lt.u32 %p10, %r25, 1792;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
mov.f32 %f376, %f377;
@%p10 bra $L__BB158_26;
and.b32 %r76, %r26, 33554424;
neg.s32 %r234, %r76;
mul.wide.u32 %rd63, %r9, 4;
add.s64 %rd65, %rd63, %rd61;
add.s64 %rd66, %rd65, 4096;
add.s64 %rd124, %rd2, %rd66;
add.s64 %rd123, %rd10, %rd66;
mul.wide.u32 %rd67, %r9, 8;
add.s64 %rd69, %rd67, %rd62;
add.s64 %rd70, %rd69, %rd1;
add.s64 %rd122, %rd70, 8192;
mov.f32 %f377, 0f00000000;
mov.u32 %r235, %r9;
$L__BB158_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd124+-4096];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f56, high;}
ld.global.u32 %r79, [%rd123+-4096];
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r79;
cvt.f32.f16 %f58, high;}
ld.global.nc.v2.f32 {%f87, %f88}, [%rd122+-8192];
fma.rn.ftz.f32 %f89, %f55, %f87, %f376;
fma.rn.ftz.f32 %f90, %f56, %f88, %f89;
fma.rn.ftz.f32 %f91, %f57, %f87, %f377;
fma.rn.ftz.f32 %f92, %f58, %f88, %f91;
ld.global.nc.u32 %r81, [%rd124+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f60, high;}
ld.global.u32 %r83, [%rd123+-3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r83;
cvt.f32.f16 %f62, high;}
ld.global.nc.v2.f32 {%f93, %f94}, [%rd122+-6144];
fma.rn.ftz.f32 %f95, %f59, %f93, %f90;
fma.rn.ftz.f32 %f96, %f60, %f94, %f95;
fma.rn.ftz.f32 %f97, %f61, %f93, %f92;
fma.rn.ftz.f32 %f98, %f62, %f94, %f97;
ld.global.nc.u32 %r85, [%rd124+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f64, high;}
ld.global.u32 %r87, [%rd123+-2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f66, high;}
ld.global.nc.v2.f32 {%f99, %f100}, [%rd122+-4096];
fma.rn.ftz.f32 %f101, %f63, %f99, %f96;
fma.rn.ftz.f32 %f102, %f64, %f100, %f101;
fma.rn.ftz.f32 %f103, %f65, %f99, %f98;
fma.rn.ftz.f32 %f104, %f66, %f100, %f103;
ld.global.nc.u32 %r89, [%rd124+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f68, high;}
ld.global.u32 %r91, [%rd123+-1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f70, high;}
ld.global.nc.v2.f32 {%f105, %f106}, [%rd122+-2048];
fma.rn.ftz.f32 %f107, %f67, %f105, %f102;
fma.rn.ftz.f32 %f108, %f68, %f106, %f107;
fma.rn.ftz.f32 %f109, %f69, %f105, %f104;
fma.rn.ftz.f32 %f110, %f70, %f106, %f109;
ld.global.nc.u32 %r93, [%rd124];
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f72, high;}
ld.global.u32 %r95, [%rd123];
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f74, high;}
ld.global.nc.v2.f32 {%f111, %f112}, [%rd122];
fma.rn.ftz.f32 %f113, %f71, %f111, %f108;
fma.rn.ftz.f32 %f114, %f72, %f112, %f113;
fma.rn.ftz.f32 %f115, %f73, %f111, %f110;
fma.rn.ftz.f32 %f116, %f74, %f112, %f115;
ld.global.nc.u32 %r97, [%rd124+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f76, high;}
ld.global.u32 %r99, [%rd123+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f78, high;}
ld.global.nc.v2.f32 {%f117, %f118}, [%rd122+2048];
fma.rn.ftz.f32 %f119, %f75, %f117, %f114;
fma.rn.ftz.f32 %f120, %f76, %f118, %f119;
fma.rn.ftz.f32 %f121, %f77, %f117, %f116;
fma.rn.ftz.f32 %f122, %f78, %f118, %f121;
ld.global.nc.u32 %r101, [%rd124+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f80, high;}
ld.global.u32 %r103, [%rd123+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f82, high;}
ld.global.nc.v2.f32 {%f123, %f124}, [%rd122+4096];
fma.rn.ftz.f32 %f125, %f79, %f123, %f120;
fma.rn.ftz.f32 %f126, %f80, %f124, %f125;
fma.rn.ftz.f32 %f127, %f81, %f123, %f122;
fma.rn.ftz.f32 %f128, %f82, %f124, %f127;
ld.global.nc.u32 %r105, [%rd124+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f84, high;}
ld.global.u32 %r107, [%rd123+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f86, high;}
ld.global.nc.v2.f32 {%f129, %f130}, [%rd122+6144];
fma.rn.ftz.f32 %f131, %f83, %f129, %f126;
fma.rn.ftz.f32 %f376, %f84, %f130, %f131;
fma.rn.ftz.f32 %f132, %f85, %f129, %f128;
fma.rn.ftz.f32 %f377, %f86, %f130, %f132;
add.s32 %r235, %r235, 2048;
add.s32 %r234, %r234, 8;
add.s64 %rd124, %rd124, 8192;
add.s64 %rd123, %rd123, 8192;
add.s64 %rd122, %rd122, 16384;
setp.eq.s32 %p11, %r234, 0;
@%p11 bra $L__BB158_26;
bra.uni $L__BB158_25;
$L__BB158_26:
and.b32 %r29, %r26, 7;
setp.eq.s32 %p12, %r29, 0;
@%p12 bra $L__BB158_34;
add.s64 %rd26, %rd10, %rd61;
setp.lt.u32 %p13, %r29, 4;
@%p13 bra $L__BB158_29;
mul.wide.u32 %rd72, %r235, 4;
add.s64 %rd73, %rd15, %rd72;
ld.global.nc.u32 %r109, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f135, high;}
add.s64 %rd74, %rd26, %rd72;
ld.global.u32 %r111, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f137, high;}
mul.wide.u32 %rd75, %r235, 8;
add.s64 %rd76, %rd16, %rd75;
ld.global.nc.v2.f32 {%f150, %f151}, [%rd76];
fma.rn.ftz.f32 %f152, %f134, %f150, %f376;
fma.rn.ftz.f32 %f153, %f135, %f151, %f152;
fma.rn.ftz.f32 %f154, %f136, %f150, %f377;
fma.rn.ftz.f32 %f155, %f137, %f151, %f154;
ld.global.nc.u32 %r113, [%rd73+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f139, high;}
ld.global.u32 %r115, [%rd74+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f140, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f141, high;}
ld.global.nc.v2.f32 {%f156, %f157}, [%rd76+2048];
fma.rn.ftz.f32 %f158, %f138, %f156, %f153;
fma.rn.ftz.f32 %f159, %f139, %f157, %f158;
fma.rn.ftz.f32 %f160, %f140, %f156, %f155;
fma.rn.ftz.f32 %f161, %f141, %f157, %f160;
ld.global.nc.u32 %r117, [%rd73+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f142, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f143, high;}
ld.global.u32 %r119, [%rd74+2048];
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f144, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f145, high;}
ld.global.nc.v2.f32 {%f162, %f163}, [%rd76+4096];
fma.rn.ftz.f32 %f164, %f142, %f162, %f159;
fma.rn.ftz.f32 %f165, %f143, %f163, %f164;
fma.rn.ftz.f32 %f166, %f144, %f162, %f161;
fma.rn.ftz.f32 %f167, %f145, %f163, %f166;
ld.global.nc.u32 %r121, [%rd73+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f146, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f147, high;}
ld.global.u32 %r123, [%rd74+3072];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f148, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f149, high;}
ld.global.nc.v2.f32 {%f168, %f169}, [%rd76+6144];
fma.rn.ftz.f32 %f170, %f146, %f168, %f165;
fma.rn.ftz.f32 %f376, %f147, %f169, %f170;
fma.rn.ftz.f32 %f171, %f148, %f168, %f167;
fma.rn.ftz.f32 %f377, %f149, %f169, %f171;
add.s32 %r235, %r235, 1024;
$L__BB158_29:
and.b32 %r125, %r26, 3;
setp.eq.s32 %p14, %r125, 0;
@%p14 bra $L__BB158_34;
setp.eq.s32 %p15, %r125, 1;
@%p15 bra $L__BB158_32;
mul.wide.u32 %rd77, %r235, 4;
add.s64 %rd78, %rd15, %rd77;
ld.global.nc.u32 %r126, [%rd78];
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r126;
cvt.f32.f16 %f174, high;}
add.s64 %rd79, %rd26, %rd77;
ld.global.u32 %r128, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r128;
cvt.f32.f16 %f176, high;}
mul.wide.u32 %rd80, %r235, 8;
add.s64 %rd81, %rd16, %rd80;
ld.global.nc.v2.f32 {%f181, %f182}, [%rd81];
fma.rn.ftz.f32 %f183, %f173, %f181, %f376;
fma.rn.ftz.f32 %f184, %f174, %f182, %f183;
fma.rn.ftz.f32 %f185, %f175, %f181, %f377;
fma.rn.ftz.f32 %f186, %f176, %f182, %f185;
ld.global.nc.u32 %r130, [%rd78+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r130;
cvt.f32.f16 %f178, high;}
ld.global.u32 %r132, [%rd79+1024];
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r132;
cvt.f32.f16 %f180, high;}
ld.global.nc.v2.f32 {%f187, %f188}, [%rd81+2048];
fma.rn.ftz.f32 %f189, %f177, %f187, %f184;
fma.rn.ftz.f32 %f376, %f178, %f188, %f189;
fma.rn.ftz.f32 %f190, %f179, %f187, %f186;
fma.rn.ftz.f32 %f377, %f180, %f188, %f190;
add.s32 %r235, %r235, 512;
$L__BB158_32:
and.b32 %r134, %r25, 256;
setp.ne.s32 %p16, %r134, 0;
@%p16 bra $L__BB158_34;
mul.wide.u32 %rd82, %r235, 4;
add.s64 %rd83, %rd15, %rd82;
ld.global.nc.u32 %r135, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f192, high;}
add.s64 %rd84, %rd26, %rd82;
ld.global.u32 %r137, [%rd84];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f194, high;}
mul.wide.u32 %rd85, %r235, 8;
add.s64 %rd86, %rd16, %rd85;
ld.global.nc.v2.f32 {%f195, %f196}, [%rd86];
fma.rn.ftz.f32 %f197, %f191, %f195, %f376;
fma.rn.ftz.f32 %f376, %f192, %f196, %f197;
fma.rn.ftz.f32 %f198, %f193, %f195, %f377;
fma.rn.ftz.f32 %f377, %f194, %f196, %f198;
$L__BB158_34:
setp.eq.s64 %p24, %rd36, 0;
mov.b32 %r174, %f376;
shfl.sync.bfly.b32	%r175|%p25, %r174, 16, 31, -1;
mov.b32 %f294, %r175;
add.ftz.f32 %f295, %f376, %f294;
mov.b32 %r176, %f295;
shfl.sync.bfly.b32	%r177|%p26, %r176, 8, 31, -1;
mov.b32 %f296, %r177;
add.ftz.f32 %f297, %f295, %f296;
mov.b32 %r178, %f297;
shfl.sync.bfly.b32	%r179|%p27, %r178, 4, 31, -1;
mov.b32 %f298, %r179;
add.ftz.f32 %f299, %f297, %f298;
mov.b32 %r180, %f299;
shfl.sync.bfly.b32	%r181|%p28, %r180, 2, 31, -1;
mov.b32 %f300, %r181;
add.ftz.f32 %f301, %f299, %f300;
mov.b32 %r182, %f301;
shfl.sync.bfly.b32	%r183|%p29, %r182, 1, 31, -1;
mov.b32 %f302, %r183;
add.ftz.f32 %f383, %f301, %f302;
@%p24 bra $L__BB158_36;
mov.b32 %r184, %f377;
shfl.sync.bfly.b32	%r185|%p30, %r184, 16, 31, -1;
mov.b32 %f303, %r185;
add.ftz.f32 %f304, %f377, %f303;
mov.b32 %r186, %f304;
shfl.sync.bfly.b32	%r187|%p31, %r186, 8, 31, -1;
mov.b32 %f305, %r187;
add.ftz.f32 %f306, %f304, %f305;
mov.b32 %r188, %f306;
shfl.sync.bfly.b32	%r189|%p32, %r188, 4, 31, -1;
mov.b32 %f307, %r189;
add.ftz.f32 %f308, %f306, %f307;
mov.b32 %r190, %f308;
shfl.sync.bfly.b32	%r191|%p33, %r190, 2, 31, -1;
mov.b32 %f309, %r191;
add.ftz.f32 %f310, %f308, %f309;
mov.b32 %r192, %f310;
shfl.sync.bfly.b32	%r193|%p34, %r192, 1, 31, -1;
mov.b32 %f311, %r193;
add.ftz.f32 %f377, %f310, %f311;
shr.u32 %r194, %r9, 3;
and.b32 %r195, %r194, 124;
mov.u32 %r196, data_mmv;
add.s32 %r197, %r196, %r195;
st.shared.f32 [%r197], %f383;
st.shared.f32 [%r197+128], %f377;
bra.uni $L__BB158_37;
$L__BB158_36:
shr.u32 %r198, %r9, 3;
and.b32 %r199, %r198, 124;
mov.u32 %r200, data_mmv;
add.s32 %r201, %r200, %r199;
st.shared.f32 [%r201], %f383;
$L__BB158_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB158_40;
setp.eq.s64 %p36, %rd36, 0;
ld.shared.f32 %f312, [%r11];
mov.b32 %r202, %f312;
shfl.sync.bfly.b32	%r203|%p37, %r202, 16, 31, -1;
mov.b32 %f313, %r203;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r204, %f314;
shfl.sync.bfly.b32	%r205|%p38, %r204, 8, 31, -1;
mov.b32 %f315, %r205;
add.ftz.f32 %f316, %f314, %f315;
mov.b32 %r206, %f316;
shfl.sync.bfly.b32	%r207|%p39, %r206, 4, 31, -1;
mov.b32 %f317, %r207;
add.ftz.f32 %f318, %f316, %f317;
mov.b32 %r208, %f318;
shfl.sync.bfly.b32	%r209|%p40, %r208, 2, 31, -1;
mov.b32 %f319, %r209;
add.ftz.f32 %f320, %f318, %f319;
mov.b32 %r210, %f320;
shfl.sync.bfly.b32	%r211|%p41, %r210, 1, 31, -1;
mov.b32 %f321, %r211;
add.ftz.f32 %f383, %f320, %f321;
@%p36 bra $L__BB158_40;
ld.shared.f32 %f322, [%r11+128];
mov.b32 %r212, %f322;
shfl.sync.bfly.b32	%r213|%p42, %r212, 16, 31, -1;
mov.b32 %f323, %r213;
add.ftz.f32 %f324, %f322, %f323;
mov.b32 %r214, %f324;
shfl.sync.bfly.b32	%r215|%p43, %r214, 8, 31, -1;
mov.b32 %f325, %r215;
add.ftz.f32 %f326, %f324, %f325;
mov.b32 %r216, %f326;
shfl.sync.bfly.b32	%r217|%p44, %r216, 4, 31, -1;
mov.b32 %f327, %r217;
add.ftz.f32 %f328, %f326, %f327;
mov.b32 %r218, %f328;
shfl.sync.bfly.b32	%r219|%p45, %r218, 2, 31, -1;
mov.b32 %f329, %r219;
add.ftz.f32 %f330, %f328, %f329;
mov.b32 %r220, %f330;
shfl.sync.bfly.b32	%r221|%p46, %r220, 1, 31, -1;
mov.b32 %f331, %r221;
add.ftz.f32 %f377, %f330, %f331;
$L__BB158_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB158_53;
setp.eq.s64 %p48, %rd35, 0;
@%p48 bra $L__BB158_43;
mul.wide.u32 %rd107, %r1, 4;
add.s64 %rd108, %rd118, %rd107;
ld.global.f32 %f332, [%rd108];
add.ftz.f32 %f383, %f383, %f332;
$L__BB158_43:
setp.eq.s64 %p49, %rd36, 0;
@%p49 bra $L__BB158_52;
@%p1 bra $L__BB158_46;
mul.wide.u32 %rd109, %r1, 4;
add.s64 %rd110, %rd119, %rd109;
ld.global.f32 %f333, [%rd110];
add.ftz.f32 %f377, %f377, %f333;
$L__BB158_46:
setp.eq.s32 %p50, %r38, 1;
@%p50 bra $L__BB158_50;
setp.eq.s32 %p51, %r38, 3;
@%p51 bra $L__BB158_51;
setp.ne.s32 %p52, %r38, 2;
@%p52 bra $L__BB158_52;
mul.ftz.f32 %f343, %f377, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f344, %f343;
add.ftz.f32 %f345, %f344, 0f3F800000;
div.approx.ftz.f32 %f346, %f377, %f345;
mul.ftz.f32 %f383, %f383, %f346;
bra.uni $L__BB158_52;
$L__BB158_50:
mul.ftz.f32 %f347, %f377, 0f3F000000;
mul.ftz.f32 %f348, %f377, 0f3F4C422A;
mul.ftz.f32 %f349, %f377, 0f3D372713;
fma.rn.ftz.f32 %f350, %f377, %f349, 0f3F800000;
mul.ftz.f32 %f351, %f348, %f350;
tanh.approx.f32 %f352, %f351;
add.ftz.f32 %f353, %f352, 0f3F800000;
mul.ftz.f32 %f354, %f347, %f353;
mul.ftz.f32 %f383, %f383, %f354;
bra.uni $L__BB158_52;
$L__BB158_51:
min.ftz.f32 %f334, %f377, 0f40E00000;
min.ftz.f32 %f335, %f383, 0f40E00000;
max.ftz.f32 %f336, %f335, 0fC0E00000;
mul.ftz.f32 %f337, %f334, 0fBFD9DB23;
mul.ftz.f32 %f338, %f337, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f339, %f338;
add.ftz.f32 %f340, %f339, 0f3F800000;
div.approx.ftz.f32 %f341, %f334, %f340;
add.ftz.f32 %f342, %f336, 0f3F800000;
mul.ftz.f32 %f383, %f342, %f341;
$L__BB158_52:
cvt.u64.u32 %rd111, %r1;
cvt.s64.s32 %rd112, %r10;
add.s64 %rd113, %rd112, %rd111;
add.s64 %rd114, %rd113, %rd9;
cvta.to.global.u64 %rd115, %rd38;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd115, %rd116;
st.global.f32 [%rd117], %f383;
$L__BB158_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<38>;
.reg .b16 %rs<152>;
.reg .b32 %r<287>;
.reg .b32 %f<111>;
.reg .b64 %rd<119>;
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r41, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r47, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB72_2;
mul.hi.u32 %r55, %r2, %r38;
add.s32 %r56, %r55, %r2;
shr.u32 %r276, %r56, %r39;
mov.u32 %r275, %r2;
mov.u32 %r277, %r2;
bra.uni $L__BB72_3;
$L__BB72_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r275, [%rd42];
rem.s32 %r277, %r2, %r36;
mov.u32 %r276, %r275;
$L__BB72_3:
mov.u32 %r57, %ctaid.z;
mul.hi.u32 %r58, %r57, %r44;
add.s32 %r59, %r58, %r57;
shr.u32 %r60, %r59, %r45;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r60, %r47;
mul.lo.s32 %r61, %r276, %r41;
cvt.s64.s32 %rd45, %r61;
mul.lo.s32 %r62, %r37, %r1;
cvt.s64.s32 %rd46, %r62;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r57;
cvt.s64.s32 %rd49, %r48;
mul.lo.s32 %r63, %r277, %r42;
cvt.s64.s32 %rd50, %r63;
)PTX"
R"PTX(mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r49;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r43, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB72_5;
mul.lo.s32 %r64, %r275, %r43;
cvt.s64.s32 %rd53, %r64;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB72_5:
@%p1 bra $L__BB72_7;
mul.lo.s32 %r65, %r275, %r43;
cvt.s64.s32 %rd57, %r65;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB72_7:
mov.f32 %f15, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f15;}
setp.ge.s32 %p6, %r9, %r35;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p6 bra $L__BB72_28;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p7, %rd35, 0;
@%p7 bra $L__BB72_20;
not.b32 %r155, %r9;
add.s32 %r11, %r35, %r155;
shr.u32 %r156, %r11, 5;
add.s32 %r12, %r156, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p13, %r11, 224;
mov.u32 %r280, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p13 bra $L__BB72_12;
and.b32 %r157, %r12, 268435448;
neg.s32 %r278, %r157;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 512;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 1024;
mov.u32 %r280, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB72_11:
.pragma "nounroll";
ld.global.nc.u32 %r159, [%rd115+-512];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd114+-1024];
{ cvt.rn.f16.f32 %rs82, %f30;}
{ cvt.rn.f16.f32 %rs83, %f31;}
mov.b32 %r160, {%rs82, %rs83};
{mul.f16x2 %r158,%r159,%r160;
}
mov.b32 %r162, {%rs149, %rs148};
{add.f16x2 %r161,%r162,%r158;
}
ld.global.nc.u32 %r165, [%rd115+-384];
ld.global.nc.v2.f32 {%f32, %f33}, [%rd114+-768];
{ cvt.rn.f16.f32 %rs84, %f32;}
{ cvt.rn.f16.f32 %rs85, %f33;}
mov.b32 %r166, {%rs84, %rs85};
{mul.f16x2 %r164,%r165,%r166;
}
{add.f16x2 %r167,%r161,%r164;
}
ld.global.nc.u32 %r171, [%rd115+-256];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-512];
{ cvt.rn.f16.f32 %rs86, %f34;}
{ cvt.rn.f16.f32 %rs87, %f35;}
mov.b32 %r172, {%rs86, %rs87};
{mul.f16x2 %r170,%r171,%r172;
}
{add.f16x2 %r173,%r167,%r170;
}
ld.global.nc.u32 %r177, [%rd115+-128];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-256];
{ cvt.rn.f16.f32 %rs88, %f36;}
{ cvt.rn.f16.f32 %rs89, %f37;}
mov.b32 %r178, {%rs88, %rs89};
{mul.f16x2 %r176,%r177,%r178;
}
{add.f16x2 %r179,%r173,%r176;
}
ld.global.nc.u32 %r183, [%rd115];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f38;}
{ cvt.rn.f16.f32 %rs91, %f39;}
mov.b32 %r184, {%rs90, %rs91};
{mul.f16x2 %r182,%r183,%r184;
}
{add.f16x2 %r185,%r179,%r182;
}
ld.global.nc.u32 %r189, [%rd115+128];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+256];
{ cvt.rn.f16.f32 %rs92, %f40;}
{ cvt.rn.f16.f32 %rs93, %f41;}
mov.b32 %r190, {%rs92, %rs93};
{mul.f16x2 %r188,%r189,%r190;
}
{add.f16x2 %r191,%r185,%r188;
}
ld.global.nc.u32 %r195, [%rd115+256];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114+512];
{ cvt.rn.f16.f32 %rs94, %f42;}
{ cvt.rn.f16.f32 %rs95, %f43;}
mov.b32 %r196, {%rs94, %rs95};
{mul.f16x2 %r194,%r195,%r196;
}
{add.f16x2 %r197,%r191,%r194;
}
ld.global.nc.u32 %r201, [%rd115+384];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+768];
{ cvt.rn.f16.f32 %rs96, %f44;}
{ cvt.rn.f16.f32 %rs97, %f45;}
mov.b32 %r202, {%rs96, %rs97};
{mul.f16x2 %r200,%r201,%r202;
}
{add.f16x2 %r203,%r197,%r200;
}
mov.b32 {%rs149, %rs148}, %r203;
add.s32 %r280, %r280, 256;
add.s32 %r278, %r278, 8;
add.s64 %rd115, %rd115, 1024;
add.s64 %rd114, %rd114, 2048;
setp.ne.s32 %p14, %r278, 0;
@%p14 bra $L__BB72_11;
$L__BB72_12:
setp.eq.s32 %p15, %r13, 0;
mov.u16 %rs151, %rs150;
@%p15 bra $L__BB72_28;
setp.lt.u32 %p16, %r13, 4;
@%p16 bra $L__BB72_15;
mul.wide.u32 %rd89, %r280, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r207, [%rd90];
mul.wide.u32 %rd91, %r280, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f46, %f47}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f46;}
{ cvt.rn.f16.f32 %rs100, %f47;}
mov.b32 %r208, {%rs99, %rs100};
{mul.f16x2 %r206,%r207,%r208;
}
mov.b32 %r210, {%rs149, %rs148};
{add.f16x2 %r209,%r210,%r206;
}
ld.global.nc.u32 %r213, [%rd90+128];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd92+256];
{ cvt.rn.f16.f32 %rs101, %f48;}
{ cvt.rn.f16.f32 %rs102, %f49;}
mov.b32 %r214, {%rs101, %rs102};
{mul.f16x2 %r212,%r213,%r214;
}
{add.f16x2 %r215,%r209,%r212;
}
ld.global.nc.u32 %r219, [%rd90+256];
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92+512];
{ cvt.rn.f16.f32 %rs103, %f50;}
{ cvt.rn.f16.f32 %rs104, %f51;}
mov.b32 %r220, {%rs103, %rs104};
{mul.f16x2 %r218,%r219,%r220;
}
{add.f16x2 %r221,%r215,%r218;
}
ld.global.nc.u32 %r225, [%rd90+384];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+768];
{ cvt.rn.f16.f32 %rs105, %f52;}
{ cvt.rn.f16.f32 %rs106, %f53;}
mov.b32 %r226, {%rs105, %rs106};
{mul.f16x2 %r224,%r225,%r226;
}
{add.f16x2 %r227,%r221,%r224;
}
mov.b32 {%rs149, %rs148}, %r227;
add.s32 %r280, %r280, 128;
$L__BB72_15:
and.b32 %r230, %r12, 3;
setp.eq.s32 %p17, %r230, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB72_28;
setp.eq.s32 %p18, %r230, 1;
@%p18 bra $L__BB72_18;
mul.wide.u32 %rd93, %r280, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r232, [%rd94];
mul.wide.u32 %rd95, %r280, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f54, %f55}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f54;}
{ cvt.rn.f16.f32 %rs109, %f55;}
mov.b32 %r233, {%rs108, %rs109};
{mul.f16x2 %r231,%r232,%r233;
}
mov.b32 %r235, {%rs149, %rs148};
{add.f16x2 %r234,%r235,%r231;
}
ld.global.nc.u32 %r238, [%rd94+128];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd96+256];
{ cvt.rn.f16.f32 %rs110, %f56;}
{ cvt.rn.f16.f32 %rs111, %f57;}
mov.b32 %r239, {%rs110, %rs111};
{mul.f16x2 %r237,%r238,%r239;
}
{add.f16x2 %r240,%r234,%r237;
}
mov.b32 {%rs149, %rs148}, %r240;
add.s32 %r280, %r280, 64;
$L__BB72_18:
and.b32 %r243, %r11, 32;
setp.ne.s32 %p19, %r243, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB72_28;
mul.wide.u32 %rd97, %r280, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r245, [%rd98];
mul.wide.u32 %rd99, %r280, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f58;}
{ cvt.rn.f16.f32 %rs113, %f59;}
mov.b32 %r246, {%rs112, %rs113};
{mul.f16x2 %r244,%r245,%r246;
}
mov.b32 %r248, {%rs149, %rs148};
{add.f16x2 %r247,%r248,%r244;
}
mov.b32 {%rs149, %rs148}, %r247;
mov.u16 %rs151, %rs150;
bra.uni $L__BB72_28;
$L__BB72_20:
not.b32 %r66, %r9;
add.s32 %r24, %r35, %r66;
shr.u32 %r67, %r24, 5;
add.s32 %r25, %r67, 1;
setp.lt.u32 %p8, %r24, 96;
mov.u32 %r285, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p8 bra $L__BB72_23;
and.b32 %r68, %r25, 268435452;
neg.s32 %r283, %r68;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 256;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 512;
mov.u32 %r285, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB72_22:
.pragma "nounroll";
ld.global.nc.u32 %r70, [%rd118+-256];
ld.global.u32 %r76, [%rd117+-256];
ld.global.nc.v2.f32 {%f16, %f17}, [%rd116+-512];
{ cvt.rn.f16.f32 %rs66, %f16;}
{ cvt.rn.f16.f32 %rs67, %f17;}
mov.b32 %r71, {%rs66, %rs67};
{mul.f16x2 %r69,%r70,%r71;
}
mov.b32 %r73, {%rs149, %rs148};
{add.f16x2 %r72,%r73,%r69;
}
{mul.f16x2 %r75,%r76,%r71;
}
mov.b32 %r79, {%rs151, %rs150};
{add.f16x2 %r78,%r79,%r75;
}
ld.global.nc.u32 %r82, [%rd118+-128];
ld.global.u32 %r88, [%rd117+-128];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd116+-256];
{ cvt.rn.f16.f32 %rs68, %f18;}
{ cvt.rn.f16.f32 %rs69, %f19;}
mov.b32 %r83, {%rs68, %rs69};
{mul.f16x2 %r81,%r82,%r83;
}
{add.f16x2 %r84,%r72,%r81;
}
{mul.f16x2 %r87,%r88,%r83;
}
{add.f16x2 %r90,%r78,%r87;
}
ld.global.nc.u32 %r94, [%rd118];
ld.global.u32 %r100, [%rd117];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f20;}
{ cvt.rn.f16.f32 %rs71, %f21;}
mov.b32 %r95, {%rs70, %rs71};
{mul.f16x2 %r93,%r94,%r95;
}
{add.f16x2 %r96,%r84,%r93;
}
{mul.f16x2 %r99,%r100,%r95;
}
{add.f16x2 %r102,%r90,%r99;
}
ld.global.nc.u32 %r106, [%rd118+128];
ld.global.u32 %r112, [%rd117+128];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+256];
{ cvt.rn.f16.f32 %rs72, %f22;}
{ cvt.rn.f16.f32 %rs73, %f23;}
mov.b32 %r107, {%rs72, %rs73};
{mul.f16x2 %r105,%r106,%r107;
}
{add.f16x2 %r108,%r96,%r105;
}
mov.b32 {%rs149, %rs148}, %r108;
{mul.f16x2 %r111,%r112,%r107;
}
{add.f16x2 %r114,%r102,%r111;
}
mov.b32 {%rs151, %rs150}, %r114;
add.s32 %r285, %r285, 128;
add.s32 %r283, %r283, 4;
add.s64 %rd118, %rd118, 512;
add.s64 %rd117, %rd117, 512;
add.s64 %rd116, %rd116, 1024;
setp.ne.s32 %p9, %r283, 0;
@%p9 bra $L__BB72_22;
$L__BB72_23:
add.s64 %rd32, %rd10, %rd60;
and.b32 %r117, %r25, 3;
setp.eq.s32 %p10, %r117, 0;
@%p10 bra $L__BB72_28;
setp.eq.s32 %p11, %r117, 1;
@%p11 bra $L__BB72_26;
mul.wide.u32 %rd71, %r285, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r119, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r125, [%rd73];
mul.wide.u32 %rd74, %r285, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f24, %f25}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f24;}
{ cvt.rn.f16.f32 %rs76, %f25;}
mov.b32 %r120, {%rs75, %rs76};
{mul.f16x2 %r118,%r119,%r120;
}
mov.b32 %r122, {%rs149, %rs148};
{add.f16x2 %r121,%r122,%r118;
}
{mul.f16x2 %r124,%r125,%r120;
}
mov.b32 %r128, {%rs151, %rs150};
{add.f16x2 %r127,%r128,%r124;
}
ld.global.nc.u32 %r131, [%rd72+128];
ld.global.u32 %r137, [%rd73+128];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd75+256];
{ cvt.rn.f16.f32 %rs77, %f26;}
{ cvt.rn.f16.f32 %rs78, %f27;}
mov.b32 %r132, {%rs77, %rs78};
{mul.f16x2 %r130,%r131,%r132;
}
{add.f16x2 %r133,%r121,%r130;
}
mov.b32 {%rs149, %rs148}, %r133;
{mul.f16x2 %r136,%r137,%r132;
}
{add.f16x2 %r139,%r127,%r136;
}
mov.b32 {%rs151, %rs150}, %r139;
add.s32 %r285, %r285, 64;
$L__BB72_26:
and.b32 %r142, %r24, 32;
setp.ne.s32 %p12, %r142, 0;
@%p12 bra $L__BB72_28;
mul.wide.u32 %rd76, %r285, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r144, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r150, [%rd78];
mul.wide.u32 %rd79, %r285, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f28;}
{ cvt.rn.f16.f32 %rs80, %f29;}
mov.b32 %r145, {%rs79, %rs80};
{mul.f16x2 %r143,%r144,%r145;
}
mov.b32 %r147, {%rs149, %rs148};
{add.f16x2 %r146,%r147,%r143;
}
mov.b32 {%rs149, %rs148}, %r146;
{mul.f16x2 %r149,%r150,%r145;
}
mov.b32 %r153, {%rs151, %rs150};
{add.f16x2 %r152,%r153,%r149;
}
mov.b32 {%rs151, %rs150}, %r152;
$L__BB72_28:
setp.eq.s64 %p20, %rd35, 0;
mov.b32 %r250, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r250;
cvt.f32.f16 %f60, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r250;
cvt.f32.f16 %f61, high;}
add.ftz.f32 %f1, %f60, %f61;
mov.f32 %f10, 0f00000000;
@%p20 bra $L__BB72_30;
mov.b32 %r252, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r252;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r252;
cvt.f32.f16 %f64, high;}
add.ftz.f32 %f10, %f63, %f64;
$L__BB72_30:
setp.eq.s64 %p21, %rd35, 0;
mov.b32 %r254, %f1;
shfl.sync.bfly.b32	%r255|%p22, %r254, 16, 31, -1;
mov.b32 %f65, %r255;
add.ftz.f32 %f66, %f1, %f65;
mov.b32 %r256, %f66;
shfl.sync.bfly.b32	%r257|%p23, %r256, 8, 31, -1;
mov.b32 %f67, %r257;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r258, %f68;
shfl.sync.bfly.b32	%r259|%p24, %r258, 4, 31, -1;
mov.b32 %f69, %r259;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r260, %f70;
shfl.sync.bfly.b32	%r261|%p25, %r260, 2, 31, -1;
mov.b32 %f71, %r261;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r262, %f72;
shfl.sync.bfly.b32	%r263|%p26, %r262, 1, 31, -1;
mov.b32 %f73, %r263;
add.ftz.f32 %f110, %f72, %f73;
@%p21 bra $L__BB72_32;
mov.b32 %r264, %f10;
shfl.sync.bfly.b32	%r265|%p27, %r264, 16, 31, -1;
mov.b32 %f74, %r265;
add.ftz.f32 %f75, %f10, %f74;
mov.b32 %r266, %f75;
shfl.sync.bfly.b32	%r267|%p28, %r266, 8, 31, -1;
mov.b32 %f76, %r267;
add.ftz.f32 %f77, %f75, %f76;
mov.b32 %r268, %f77;
shfl.sync.bfly.b32	%r269|%p29, %r268, 4, 31, -1;
mov.b32 %f78, %r269;
add.ftz.f32 %f79, %f77, %f78;
mov.b32 %r270, %f79;
shfl.sync.bfly.b32	%r271|%p30, %r270, 2, 31, -1;
mov.b32 %f80, %r271;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r272, %f81;
shfl.sync.bfly.b32	%r273|%p31, %r272, 1, 31, -1;
mov.b32 %f82, %r273;
add.ftz.f32 %f10, %f81, %f82;
$L__BB72_32:
setp.ne.s32 %p32, %r9, 0;
@%p32 bra $L__BB72_45;
setp.eq.s64 %p33, %rd34, 0;
@%p33 bra $L__BB72_35;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f83, [%rd102];
add.ftz.f32 %f110, %f110, %f83;
$L__BB72_35:
setp.eq.s64 %p34, %rd35, 0;
@%p34 bra $L__BB72_44;
@%p1 bra $L__BB72_38;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f84, [%rd104];
add.ftz.f32 %f10, %f10, %f84;
$L__BB72_38:
setp.eq.s32 %p35, %r34, 1;
@%p35 bra $L__BB72_42;
setp.eq.s32 %p36, %r34, 3;
@%p36 bra $L__BB72_43;
setp.ne.s32 %p37, %r34, 2;
@%p37 bra $L__BB72_44;
mul.ftz.f32 %f94, %f10, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f95, %f94;
add.ftz.f32 %f96, %f95, 0f3F800000;
div.approx.ftz.f32 %f97, %f10, %f96;
mul.ftz.f32 %f110, %f110, %f97;
bra.uni $L__BB72_44;
$L__BB72_42:
mul.ftz.f32 %f98, %f10, 0f3F000000;
mul.ftz.f32 %f99, %f10, 0f3F4C422A;
mul.ftz.f32 %f100, %f10, 0f3D372713;
fma.rn.ftz.f32 %f101, %f10, %f100, 0f3F800000;
mul.ftz.f32 %f102, %f99, %f101;
tanh.approx.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
mul.ftz.f32 %f105, %f98, %f104;
mul.ftz.f32 %f110, %f110, %f105;
bra.uni $L__BB72_44;
$L__BB72_43:
min.ftz.f32 %f85, %f10, 0f40E00000;
min.ftz.f32 %f86, %f110, 0f40E00000;
max.ftz.f32 %f87, %f86, 0fC0E00000;
mul.ftz.f32 %f88, %f85, 0fBFD9DB23;
mul.ftz.f32 %f89, %f88, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f90, %f89;
add.ftz.f32 %f91, %f90, 0f3F800000;
div.approx.ftz.f32 %f92, %f85, %f91;
add.ftz.f32 %f93, %f87, 0f3F800000;
mul.ftz.f32 %f110, %f93, %f92;
$L__BB72_44:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f110;
$L__BB72_45:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<318>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB74_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r307, %r57, %r40;
mov.u32 %r306, %r2;
mov.u32 %r308, %r2;
bra.uni $L__BB74_3;
$L__BB74_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r306, [%rd42];
rem.s32 %r308, %r2, %r37;
mov.u32 %r307, %r306;
$L__BB74_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r307, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r308, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB74_5;
mul.lo.s32 %r65, %r306, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB74_5:
@%p1 bra $L__BB74_7;
mul.lo.s32 %r66, %r306, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB74_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB74_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB74_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB74_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB74_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB74_23;
not.b32 %r163, %r9;
add.s32 %r12, %r36, %r163;
shr.u32 %r164, %r12, 6;
add.s32 %r13, %r164, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r12, 448;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB74_15;
and.b32 %r165, %r13, 134217720;
neg.s32 %r309, %r165;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 1024;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 2048;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB74_14:
.pragma "nounroll";
ld.global.nc.u32 %r167, [%rd115+-1024];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-2048];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r168, {%rs82, %rs83};
{mul.f16x2 %r166,%r167,%r168;
}
mov.b32 %r170, {%rs149, %rs148};
{add.f16x2 %r169,%r170,%r166;
}
ld.global.nc.u32 %r173, [%rd115+-768];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-1536];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r174, {%rs84, %rs85};
{mul.f16x2 %r172,%r173,%r174;
}
{add.f16x2 %r175,%r169,%r172;
}
ld.global.nc.u32 %r179, [%rd115+-512];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-1024];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r180, {%rs86, %rs87};
{mul.f16x2 %r178,%r179,%r180;
}
{add.f16x2 %r181,%r175,%r178;
}
ld.global.nc.u32 %r185, [%rd115+-256];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-512];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r186, {%rs88, %rs89};
{mul.f16x2 %r184,%r185,%r186;
}
{add.f16x2 %r187,%r181,%r184;
}
ld.global.nc.u32 %r191, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r192, {%rs90, %rs91};
{mul.f16x2 %r190,%r191,%r192;
}
{add.f16x2 %r193,%r187,%r190;
}
ld.global.nc.u32 %r197, [%rd115+256];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+512];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r198, {%rs92, %rs93};
{mul.f16x2 %r196,%r197,%r198;
}
{add.f16x2 %r199,%r193,%r196;
}
ld.global.nc.u32 %r203, [%rd115+512];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+1024];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r204, {%rs94, %rs95};
{mul.f16x2 %r202,%r203,%r204;
}
{add.f16x2 %r205,%r199,%r202;
}
ld.global.nc.u32 %r209, [%rd115+768];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+1536];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r210, {%rs96, %rs97};
{mul.f16x2 %r208,%r209,%r210;
}
{add.f16x2 %r211,%r205,%r208;
}
mov.b32 {%rs149, %rs148}, %r211;
add.s32 %r311, %r311, 512;
add.s32 %r309, %r309, 8;
add.s64 %rd115, %rd115, 2048;
add.s64 %rd114, %rd114, 4096;
setp.ne.s32 %p16, %r309, 0;
@%p16 bra $L__BB74_14;
$L__BB74_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB74_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB74_18;
mul.wide.u32 %rd89, %r311, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r215, [%rd90];
mul.wide.u32 %rd91, %r311, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r216, {%rs99, %rs100};
{mul.f16x2 %r214,%r215,%r216;
}
mov.b32 %r218, {%rs149, %rs148};
{add.f16x2 %r217,%r218,%r214;
}
ld.global.nc.u32 %r221, [%rd90+256];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+512];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r222, {%rs101, %rs102};
{mul.f16x2 %r220,%r221,%r222;
}
{add.f16x2 %r223,%r217,%r220;
}
ld.global.nc.u32 %r227, [%rd90+512];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+1024];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r228, {%rs103, %rs104};
{mul.f16x2 %r226,%r227,%r228;
}
{add.f16x2 %r229,%r223,%r226;
}
ld.global.nc.u32 %r233, [%rd90+768];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+1536];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r234, {%rs105, %rs106};
{mul.f16x2 %r232,%r233,%r234;
}
{add.f16x2 %r235,%r229,%r232;
}
mov.b32 {%rs149, %rs148}, %r235;
add.s32 %r311, %r311, 256;
$L__BB74_18:
and.b32 %r238, %r13, 3;
setp.eq.s32 %p19, %r238, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB74_31;
setp.eq.s32 %p20, %r238, 1;
@%p20 bra $L__BB74_21;
mul.wide.u32 %rd93, %r311, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r240, [%rd94];
mul.wide.u32 %rd95, %r311, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r241, {%rs108, %rs109};
{mul.f16x2 %r239,%r240,%r241;
}
mov.b32 %r243, {%rs149, %rs148};
{add.f16x2 %r242,%r243,%r239;
}
ld.global.nc.u32 %r246, [%rd94+256];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+512];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r247, {%rs110, %rs111};
{mul.f16x2 %r245,%r246,%r247;
}
{add.f16x2 %r248,%r242,%r245;
}
mov.b32 {%rs149, %rs148}, %r248;
add.s32 %r311, %r311, 128;
$L__BB74_21:
and.b32 %r251, %r12, 64;
setp.ne.s32 %p21, %r251, 0;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB74_31;
mul.wide.u32 %rd97, %r311, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r253, [%rd98];
mul.wide.u32 %rd99, %r311, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r254, {%rs112, %rs113};
{mul.f16x2 %r252,%r253,%r254;
}
mov.b32 %r256, {%rs149, %rs148};
{add.f16x2 %r255,%r256,%r252;
}
mov.b32 {%rs149, %rs148}, %r255;
mov.u16 %rs151, %rs150;
bra.uni $L__BB74_31;
$L__BB74_23:
not.b32 %r71, %r9;
add.s32 %r25, %r36, %r71;
setp.lt.u32 %p10, %r25, 192;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB74_26;
shr.u32 %r72, %r25, 6;
add.s32 %r73, %r72, 1;
and.b32 %r74, %r73, 134217724;
neg.s32 %r314, %r74;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 512;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 1024;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB74_25:
.pragma "nounroll";
ld.global.nc.u32 %r76, [%rd118+-512];
ld.global.u32 %r82, [%rd117+-512];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-1024];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r77, {%rs66, %rs67};
{mul.f16x2 %r75,%r76,%r77;
}
mov.b32 %r79, {%rs149, %rs148};
{add.f16x2 %r78,%r79,%r75;
}
{mul.f16x2 %r81,%r82,%r77;
}
mov.b32 %r85, {%rs151, %rs150};
{add.f16x2 %r84,%r85,%r81;
}
ld.global.nc.u32 %r88, [%rd118+-256];
ld.global.u32 %r94, [%rd117+-256];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-512];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r89, {%rs68, %rs69};
{mul.f16x2 %r87,%r88,%r89;
}
{add.f16x2 %r90,%r78,%r87;
}
{mul.f16x2 %r93,%r94,%r89;
}
{add.f16x2 %r96,%r84,%r93;
}
ld.global.nc.u32 %r100, [%rd118];
ld.global.u32 %r106, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r101, {%rs70, %rs71};
{mul.f16x2 %r99,%r100,%r101;
}
{add.f16x2 %r102,%r90,%r99;
}
{mul.f16x2 %r105,%r106,%r101;
}
{add.f16x2 %r108,%r96,%r105;
}
ld.global.nc.u32 %r112, [%rd118+256];
ld.global.u32 %r118, [%rd117+256];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+512];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r113, {%rs72, %rs73};
{mul.f16x2 %r111,%r112,%r113;
}
{add.f16x2 %r114,%r102,%r111;
}
mov.b32 {%rs149, %rs148}, %r114;
{mul.f16x2 %r117,%r118,%r113;
}
{add.f16x2 %r120,%r108,%r117;
}
mov.b32 {%rs151, %rs150}, %r120;
add.s32 %r316, %r316, 256;
add.s32 %r314, %r314, 4;
add.s64 %rd118, %rd118, 1024;
add.s64 %rd117, %rd117, 1024;
add.s64 %rd116, %rd116, 2048;
setp.ne.s32 %p11, %r314, 0;
@%p11 bra $L__BB74_25;
$L__BB74_26:
add.s64 %rd32, %rd10, %rd60;
shr.u32 %r124, %r25, 6;
add.s32 %r125, %r124, 1;
and.b32 %r123, %r125, 3;
setp.eq.s32 %p12, %r123, 0;
@%p12 bra $L__BB74_31;
setp.eq.s32 %p13, %r123, 1;
@%p13 bra $L__BB74_29;
mul.wide.u32 %rd71, %r316, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r316, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+256];
ld.global.u32 %r145, [%rd73+256];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+512];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r316, %r316, 128;
$L__BB74_29:
and.b32 %r150, %r25, 64;
setp.ne.s32 %p14, %r150, 0;
@%p14 bra $L__BB74_31;
mul.wide.u32 %rd76, %r316, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r316, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB74_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r258, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB74_33;
mov.b32 %r260, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB74_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r262, %f1;
shfl.sync.bfly.b32	%r263|%p24, %r262, 16, 31, -1;
mov.b32 %f69, %r263;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r264, %f70;
shfl.sync.bfly.b32	%r265|%p25, %r264, 8, 31, -1;
mov.b32 %f71, %r265;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r266, %f72;
shfl.sync.bfly.b32	%r267|%p26, %r266, 4, 31, -1;
mov.b32 %f73, %r267;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r268, %f74;
shfl.sync.bfly.b32	%r269|%p27, %r268, 2, 31, -1;
mov.b32 %f75, %r269;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r270, %f76;
shfl.sync.bfly.b32	%r271|%p28, %r270, 1, 31, -1;
mov.b32 %f77, %r271;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB74_35;
mov.b32 %r272, %f131;
shfl.sync.bfly.b32	%r273|%p29, %r272, 16, 31, -1;
mov.b32 %f78, %r273;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r274, %f79;
shfl.sync.bfly.b32	%r275|%p30, %r274, 8, 31, -1;
mov.b32 %f80, %r275;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r276, %f81;
shfl.sync.bfly.b32	%r277|%p31, %r276, 4, 31, -1;
mov.b32 %f82, %r277;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r278, %f83;
shfl.sync.bfly.b32	%r279|%p32, %r278, 2, 31, -1;
mov.b32 %f84, %r279;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r280, %f85;
shfl.sync.bfly.b32	%r281|%p33, %r280, 1, 31, -1;
mov.b32 %f86, %r281;
add.ftz.f32 %f131, %f85, %f86;
$L__BB74_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r282, %r9, 3;
and.b32 %r283, %r282, 124;
mov.u32 %r284, data_mmv;
add.s32 %r34, %r284, %r283;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB74_37;
st.shared.f32 [%r34+128], %f131;
$L__BB74_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB74_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r285, %f87;
shfl.sync.bfly.b32	%r286|%p37, %r285, 16, 31, -1;
mov.b32 %f88, %r286;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r287, %f89;
shfl.sync.bfly.b32	%r288|%p38, %r287, 8, 31, -1;
mov.b32 %f90, %r288;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r289, %f91;
shfl.sync.bfly.b32	%r290|%p39, %r289, 4, 31, -1;
mov.b32 %f92, %r290;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r291, %f93;
shfl.sync.bfly.b32	%r292|%p40, %r291, 2, 31, -1;
mov.b32 %f94, %r292;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r293, %f95;
shfl.sync.bfly.b32	%r294|%p41, %r293, 1, 31, -1;
mov.b32 %f96, %r294;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB74_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r295, %f97;
shfl.sync.bfly.b32	%r296|%p42, %r295, 16, 31, -1;
mov.b32 %f98, %r296;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r297, %f99;
shfl.sync.bfly.b32	%r298|%p43, %r297, 8, 31, -1;
mov.b32 %f100, %r298;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r299, %f101;
shfl.sync.bfly.b32	%r300|%p44, %r299, 4, 31, -1;
mov.b32 %f102, %r300;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r301, %f103;
shfl.sync.bfly.b32	%r302|%p45, %r301, 2, 31, -1;
mov.b32 %f104, %r302;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r303, %f105;
shfl.sync.bfly.b32	%r304|%p46, %r303, 1, 31, -1;
mov.b32 %f106, %r304;
add.ftz.f32 %f131, %f105, %f106;
$L__BB74_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB74_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB74_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB74_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB74_52;
@%p1 bra $L__BB74_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB74_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB74_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB74_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB74_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB74_52;
$L__BB74_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB74_52;
$L__BB74_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB74_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB74_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<319>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB76_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r308, %r57, %r40;
mov.u32 %r307, %r2;
mov.u32 %r309, %r2;
bra.uni $L__BB76_3;
$L__BB76_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r307, [%rd42];
rem.s32 %r309, %r2, %r37;
mov.u32 %r308, %r307;
$L__BB76_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r308, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r309, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB76_5;
mul.lo.s32 %r65, %r307, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB76_5:
@%p1 bra $L__BB76_7;
mul.lo.s32 %r66, %r307, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB76_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB76_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB76_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB76_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB76_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB76_23;
not.b32 %r163, %r9;
add.s32 %r164, %r36, %r163;
mul.hi.u32 %r165, %r164, -1431655765;
shr.u32 %r12, %r165, 6;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r164, 672;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB76_15;
and.b32 %r166, %r13, 134217720;
neg.s32 %r310, %r166;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 1536;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 3072;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB76_14:
.pragma "nounroll";
ld.global.nc.u32 %r168, [%rd115+-1536];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-3072];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r169, {%rs82, %rs83};
{mul.f16x2 %r167,%r168,%r169;
}
mov.b32 %r171, {%rs149, %rs148};
{add.f16x2 %r170,%r171,%r167;
}
ld.global.nc.u32 %r174, [%rd115+-1152];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-2304];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r175, {%rs84, %rs85};
{mul.f16x2 %r173,%r174,%r175;
}
{add.f16x2 %r176,%r170,%r173;
}
ld.global.nc.u32 %r180, [%rd115+-768];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-1536];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r181, {%rs86, %rs87};
{mul.f16x2 %r179,%r180,%r181;
}
{add.f16x2 %r182,%r176,%r179;
}
ld.global.nc.u32 %r186, [%rd115+-384];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-768];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r187, {%rs88, %rs89};
{mul.f16x2 %r185,%r186,%r187;
}
{add.f16x2 %r188,%r182,%r185;
}
ld.global.nc.u32 %r192, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r193, {%rs90, %rs91};
{mul.f16x2 %r191,%r192,%r193;
}
{add.f16x2 %r194,%r188,%r191;
}
ld.global.nc.u32 %r198, [%rd115+384];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+768];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r199, {%rs92, %rs93};
{mul.f16x2 %r197,%r198,%r199;
}
{add.f16x2 %r200,%r194,%r197;
}
ld.global.nc.u32 %r204, [%rd115+768];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+1536];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r205, {%rs94, %rs95};
{mul.f16x2 %r203,%r204,%r205;
}
{add.f16x2 %r206,%r200,%r203;
}
ld.global.nc.u32 %r210, [%rd115+1152];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+2304];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r211, {%rs96, %rs97};
{mul.f16x2 %r209,%r210,%r211;
}
{add.f16x2 %r212,%r206,%r209;
}
mov.b32 {%rs149, %rs148}, %r212;
add.s32 %r312, %r312, 768;
add.s32 %r310, %r310, 8;
add.s64 %rd115, %rd115, 3072;
add.s64 %rd114, %rd114, 6144;
setp.ne.s32 %p16, %r310, 0;
@%p16 bra $L__BB76_14;
$L__BB76_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB76_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB76_18;
mul.wide.u32 %rd89, %r312, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r216, [%rd90];
mul.wide.u32 %rd91, %r312, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r217, {%rs99, %rs100};
{mul.f16x2 %r215,%r216,%r217;
}
mov.b32 %r219, {%rs149, %rs148};
{add.f16x2 %r218,%r219,%r215;
}
ld.global.nc.u32 %r222, [%rd90+384];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+768];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r223, {%rs101, %rs102};
{mul.f16x2 %r221,%r222,%r223;
}
{add.f16x2 %r224,%r218,%r221;
}
ld.global.nc.u32 %r228, [%rd90+768];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+1536];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r229, {%rs103, %rs104};
{mul.f16x2 %r227,%r228,%r229;
}
{add.f16x2 %r230,%r224,%r227;
}
ld.global.nc.u32 %r234, [%rd90+1152];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+2304];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r235, {%rs105, %rs106};
{mul.f16x2 %r233,%r234,%r235;
}
{add.f16x2 %r236,%r230,%r233;
}
mov.b32 {%rs149, %rs148}, %r236;
add.s32 %r312, %r312, 384;
$L__BB76_18:
and.b32 %r239, %r13, 3;
setp.eq.s32 %p19, %r239, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB76_31;
setp.eq.s32 %p20, %r239, 1;
@%p20 bra $L__BB76_21;
mul.wide.u32 %rd93, %r312, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r241, [%rd94];
mul.wide.u32 %rd95, %r312, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r242, {%rs108, %rs109};
{mul.f16x2 %r240,%r241,%r242;
}
mov.b32 %r244, {%rs149, %rs148};
{add.f16x2 %r243,%r244,%r240;
}
ld.global.nc.u32 %r247, [%rd94+384];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+768];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r248, {%rs110, %rs111};
{mul.f16x2 %r246,%r247,%r248;
}
{add.f16x2 %r249,%r243,%r246;
}
mov.b32 {%rs149, %rs148}, %r249;
add.s32 %r312, %r312, 192;
$L__BB76_21:
and.b32 %r252, %r12, 1;
setp.eq.b32 %p21, %r252, 1;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB76_31;
mul.wide.u32 %rd97, %r312, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r254, [%rd98];
mul.wide.u32 %rd99, %r312, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r255, {%rs112, %rs113};
{mul.f16x2 %r253,%r254,%r255;
}
mov.b32 %r257, {%rs149, %rs148};
{add.f16x2 %r256,%r257,%r253;
}
mov.b32 {%rs149, %rs148}, %r256;
mov.u16 %rs151, %rs150;
bra.uni $L__BB76_31;
$L__BB76_23:
not.b32 %r71, %r9;
add.s32 %r72, %r36, %r71;
mul.hi.u32 %r73, %r72, -1431655765;
shr.u32 %r25, %r73, 6;
setp.lt.u32 %p10, %r72, 288;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB76_26;
add.s32 %r74, %r25, 1;
and.b32 %r75, %r74, 134217724;
neg.s32 %r315, %r75;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 768;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 1536;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB76_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd118+-768];
ld.global.u32 %r83, [%rd117+-768];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-1536];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r78, {%rs66, %rs67};
{mul.f16x2 %r76,%r77,%r78;
}
mov.b32 %r80, {%rs149, %rs148};
{add.f16x2 %r79,%r80,%r76;
}
{mul.f16x2 %r82,%r83,%r78;
}
mov.b32 %r86, {%rs151, %rs150};
{add.f16x2 %r85,%r86,%r82;
}
ld.global.nc.u32 %r89, [%rd118+-384];
ld.global.u32 %r95, [%rd117+-384];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-768];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r90, {%rs68, %rs69};
{mul.f16x2 %r88,%r89,%r90;
}
{add.f16x2 %r91,%r79,%r88;
}
{mul.f16x2 %r94,%r95,%r90;
}
{add.f16x2 %r97,%r85,%r94;
}
ld.global.nc.u32 %r101, [%rd118];
ld.global.u32 %r107, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r102, {%rs70, %rs71};
{mul.f16x2 %r100,%r101,%r102;
}
{add.f16x2 %r103,%r91,%r100;
}
{mul.f16x2 %r106,%r107,%r102;
}
{add.f16x2 %r109,%r97,%r106;
}
ld.global.nc.u32 %r113, [%rd118+384];
ld.global.u32 %r119, [%rd117+384];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+768];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r114, {%rs72, %rs73};
{mul.f16x2 %r112,%r113,%r114;
}
{add.f16x2 %r115,%r103,%r112;
}
mov.b32 {%rs149, %rs148}, %r115;
{mul.f16x2 %r118,%r119,%r114;
}
{add.f16x2 %r121,%r109,%r118;
}
mov.b32 {%rs151, %rs150}, %r121;
add.s32 %r317, %r317, 384;
add.s32 %r315, %r315, 4;
add.s64 %rd118, %rd118, 1536;
add.s64 %rd117, %rd117, 1536;
add.s64 %rd116, %rd116, 3072;
setp.ne.s32 %p11, %r315, 0;
@%p11 bra $L__BB76_25;
$L__BB76_26:
add.s64 %rd32, %rd10, %rd60;
add.s32 %r125, %r25, 1;
and.b32 %r124, %r125, 3;
setp.eq.s32 %p12, %r124, 0;
@%p12 bra $L__BB76_31;
setp.eq.s32 %p13, %r124, 1;
@%p13 bra $L__BB76_29;
mul.wide.u32 %rd71, %r317, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r317, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+384];
ld.global.u32 %r145, [%rd73+384];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+768];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r317, %r317, 192;
$L__BB76_29:
and.b32 %r150, %r25, 1;
setp.eq.b32 %p14, %r150, 1;
@%p14 bra $L__BB76_31;
mul.wide.u32 %rd76, %r317, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r317, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB76_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r259, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB76_33;
mov.b32 %r261, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB76_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r263, %f1;
shfl.sync.bfly.b32	%r264|%p24, %r263, 16, 31, -1;
mov.b32 %f69, %r264;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r265, %f70;
shfl.sync.bfly.b32	%r266|%p25, %r265, 8, 31, -1;
mov.b32 %f71, %r266;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r267, %f72;
shfl.sync.bfly.b32	%r268|%p26, %r267, 4, 31, -1;
mov.b32 %f73, %r268;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r269, %f74;
shfl.sync.bfly.b32	%r270|%p27, %r269, 2, 31, -1;
mov.b32 %f75, %r270;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r271, %f76;
shfl.sync.bfly.b32	%r272|%p28, %r271, 1, 31, -1;
mov.b32 %f77, %r272;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB76_35;
mov.b32 %r273, %f131;
shfl.sync.bfly.b32	%r274|%p29, %r273, 16, 31, -1;
mov.b32 %f78, %r274;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r275, %f79;
shfl.sync.bfly.b32	%r276|%p30, %r275, 8, 31, -1;
mov.b32 %f80, %r276;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r277, %f81;
shfl.sync.bfly.b32	%r278|%p31, %r277, 4, 31, -1;
mov.b32 %f82, %r278;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r279, %f83;
shfl.sync.bfly.b32	%r280|%p32, %r279, 2, 31, -1;
mov.b32 %f84, %r280;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r281, %f85;
shfl.sync.bfly.b32	%r282|%p33, %r281, 1, 31, -1;
mov.b32 %f86, %r282;
add.ftz.f32 %f131, %f85, %f86;
$L__BB76_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r283, %r9, 3;
and.b32 %r284, %r283, 124;
mov.u32 %r285, data_mmv;
add.s32 %r34, %r285, %r284;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB76_37;
st.shared.f32 [%r34+128], %f131;
$L__BB76_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB76_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r286, %f87;
shfl.sync.bfly.b32	%r287|%p37, %r286, 16, 31, -1;
mov.b32 %f88, %r287;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r288, %f89;
shfl.sync.bfly.b32	%r289|%p38, %r288, 8, 31, -1;
mov.b32 %f90, %r289;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r290, %f91;
shfl.sync.bfly.b32	%r291|%p39, %r290, 4, 31, -1;
mov.b32 %f92, %r291;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r292, %f93;
shfl.sync.bfly.b32	%r293|%p40, %r292, 2, 31, -1;
mov.b32 %f94, %r293;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r294, %f95;
shfl.sync.bfly.b32	%r295|%p41, %r294, 1, 31, -1;
mov.b32 %f96, %r295;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB76_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r296, %f97;
shfl.sync.bfly.b32	%r297|%p42, %r296, 16, 31, -1;
mov.b32 %f98, %r297;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r298, %f99;
shfl.sync.bfly.b32	%r299|%p43, %r298, 8, 31, -1;
mov.b32 %f100, %r299;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r300, %f101;
shfl.sync.bfly.b32	%r301|%p44, %r300, 4, 31, -1;
mov.b32 %f102, %r301;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r302, %f103;
shfl.sync.bfly.b32	%r303|%p45, %r302, 2, 31, -1;
mov.b32 %f104, %r303;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r304, %f105;
shfl.sync.bfly.b32	%r305|%p46, %r304, 1, 31, -1;
mov.b32 %f106, %r305;
add.ftz.f32 %f131, %f105, %f106;
$L__BB76_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB76_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB76_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB76_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB76_52;
@%p1 bra $L__BB76_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB76_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB76_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB76_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB76_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB76_52;
$L__BB76_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB76_52;
$L__BB76_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB76_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
)PTX"
R"PTX(add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB76_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<318>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB78_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r307, %r57, %r40;
mov.u32 %r306, %r2;
mov.u32 %r308, %r2;
bra.uni $L__BB78_3;
$L__BB78_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r306, [%rd42];
rem.s32 %r308, %r2, %r37;
mov.u32 %r307, %r306;
$L__BB78_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r307, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r308, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB78_5;
mul.lo.s32 %r65, %r306, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB78_5:
@%p1 bra $L__BB78_7;
mul.lo.s32 %r66, %r306, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB78_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB78_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB78_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB78_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB78_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB78_23;
not.b32 %r163, %r9;
add.s32 %r12, %r36, %r163;
shr.u32 %r164, %r12, 7;
add.s32 %r13, %r164, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r12, 896;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB78_15;
and.b32 %r165, %r13, 67108856;
neg.s32 %r309, %r165;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 2048;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 4096;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB78_14:
.pragma "nounroll";
ld.global.nc.u32 %r167, [%rd115+-2048];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-4096];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r168, {%rs82, %rs83};
{mul.f16x2 %r166,%r167,%r168;
}
mov.b32 %r170, {%rs149, %rs148};
{add.f16x2 %r169,%r170,%r166;
}
ld.global.nc.u32 %r173, [%rd115+-1536];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-3072];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r174, {%rs84, %rs85};
{mul.f16x2 %r172,%r173,%r174;
}
{add.f16x2 %r175,%r169,%r172;
}
ld.global.nc.u32 %r179, [%rd115+-1024];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-2048];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r180, {%rs86, %rs87};
{mul.f16x2 %r178,%r179,%r180;
}
{add.f16x2 %r181,%r175,%r178;
}
ld.global.nc.u32 %r185, [%rd115+-512];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-1024];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r186, {%rs88, %rs89};
{mul.f16x2 %r184,%r185,%r186;
}
{add.f16x2 %r187,%r181,%r184;
}
ld.global.nc.u32 %r191, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r192, {%rs90, %rs91};
{mul.f16x2 %r190,%r191,%r192;
}
{add.f16x2 %r193,%r187,%r190;
}
ld.global.nc.u32 %r197, [%rd115+512];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+1024];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r198, {%rs92, %rs93};
{mul.f16x2 %r196,%r197,%r198;
}
{add.f16x2 %r199,%r193,%r196;
}
ld.global.nc.u32 %r203, [%rd115+1024];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+2048];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r204, {%rs94, %rs95};
{mul.f16x2 %r202,%r203,%r204;
}
{add.f16x2 %r205,%r199,%r202;
}
ld.global.nc.u32 %r209, [%rd115+1536];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+3072];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r210, {%rs96, %rs97};
{mul.f16x2 %r208,%r209,%r210;
}
{add.f16x2 %r211,%r205,%r208;
}
mov.b32 {%rs149, %rs148}, %r211;
add.s32 %r311, %r311, 1024;
add.s32 %r309, %r309, 8;
add.s64 %rd115, %rd115, 4096;
add.s64 %rd114, %rd114, 8192;
setp.ne.s32 %p16, %r309, 0;
@%p16 bra $L__BB78_14;
$L__BB78_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB78_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB78_18;
mul.wide.u32 %rd89, %r311, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r215, [%rd90];
mul.wide.u32 %rd91, %r311, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r216, {%rs99, %rs100};
{mul.f16x2 %r214,%r215,%r216;
}
mov.b32 %r218, {%rs149, %rs148};
{add.f16x2 %r217,%r218,%r214;
}
ld.global.nc.u32 %r221, [%rd90+512];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+1024];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r222, {%rs101, %rs102};
{mul.f16x2 %r220,%r221,%r222;
}
{add.f16x2 %r223,%r217,%r220;
}
ld.global.nc.u32 %r227, [%rd90+1024];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+2048];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r228, {%rs103, %rs104};
{mul.f16x2 %r226,%r227,%r228;
}
{add.f16x2 %r229,%r223,%r226;
}
ld.global.nc.u32 %r233, [%rd90+1536];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+3072];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r234, {%rs105, %rs106};
{mul.f16x2 %r232,%r233,%r234;
}
{add.f16x2 %r235,%r229,%r232;
}
mov.b32 {%rs149, %rs148}, %r235;
add.s32 %r311, %r311, 512;
$L__BB78_18:
and.b32 %r238, %r13, 3;
setp.eq.s32 %p19, %r238, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB78_31;
setp.eq.s32 %p20, %r238, 1;
@%p20 bra $L__BB78_21;
mul.wide.u32 %rd93, %r311, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r240, [%rd94];
mul.wide.u32 %rd95, %r311, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r241, {%rs108, %rs109};
{mul.f16x2 %r239,%r240,%r241;
}
mov.b32 %r243, {%rs149, %rs148};
{add.f16x2 %r242,%r243,%r239;
}
ld.global.nc.u32 %r246, [%rd94+512];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+1024];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r247, {%rs110, %rs111};
{mul.f16x2 %r245,%r246,%r247;
}
{add.f16x2 %r248,%r242,%r245;
}
mov.b32 {%rs149, %rs148}, %r248;
add.s32 %r311, %r311, 256;
$L__BB78_21:
and.b32 %r251, %r12, 128;
setp.ne.s32 %p21, %r251, 0;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB78_31;
mul.wide.u32 %rd97, %r311, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r253, [%rd98];
mul.wide.u32 %rd99, %r311, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r254, {%rs112, %rs113};
{mul.f16x2 %r252,%r253,%r254;
}
mov.b32 %r256, {%rs149, %rs148};
{add.f16x2 %r255,%r256,%r252;
}
mov.b32 {%rs149, %rs148}, %r255;
mov.u16 %rs151, %rs150;
bra.uni $L__BB78_31;
$L__BB78_23:
not.b32 %r71, %r9;
add.s32 %r25, %r36, %r71;
setp.lt.u32 %p10, %r25, 384;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB78_26;
shr.u32 %r72, %r25, 7;
add.s32 %r73, %r72, 1;
and.b32 %r74, %r73, 67108860;
neg.s32 %r314, %r74;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 1024;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 2048;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB78_25:
.pragma "nounroll";
ld.global.nc.u32 %r76, [%rd118+-1024];
ld.global.u32 %r82, [%rd117+-1024];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-2048];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r77, {%rs66, %rs67};
{mul.f16x2 %r75,%r76,%r77;
}
mov.b32 %r79, {%rs149, %rs148};
{add.f16x2 %r78,%r79,%r75;
}
{mul.f16x2 %r81,%r82,%r77;
}
mov.b32 %r85, {%rs151, %rs150};
{add.f16x2 %r84,%r85,%r81;
}
ld.global.nc.u32 %r88, [%rd118+-512];
ld.global.u32 %r94, [%rd117+-512];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-1024];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r89, {%rs68, %rs69};
{mul.f16x2 %r87,%r88,%r89;
}
{add.f16x2 %r90,%r78,%r87;
}
{mul.f16x2 %r93,%r94,%r89;
}
{add.f16x2 %r96,%r84,%r93;
}
ld.global.nc.u32 %r100, [%rd118];
ld.global.u32 %r106, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r101, {%rs70, %rs71};
{mul.f16x2 %r99,%r100,%r101;
}
{add.f16x2 %r102,%r90,%r99;
}
{mul.f16x2 %r105,%r106,%r101;
}
{add.f16x2 %r108,%r96,%r105;
}
ld.global.nc.u32 %r112, [%rd118+512];
ld.global.u32 %r118, [%rd117+512];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+1024];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r113, {%rs72, %rs73};
{mul.f16x2 %r111,%r112,%r113;
}
{add.f16x2 %r114,%r102,%r111;
}
mov.b32 {%rs149, %rs148}, %r114;
{mul.f16x2 %r117,%r118,%r113;
}
{add.f16x2 %r120,%r108,%r117;
}
mov.b32 {%rs151, %rs150}, %r120;
add.s32 %r316, %r316, 512;
add.s32 %r314, %r314, 4;
add.s64 %rd118, %rd118, 2048;
add.s64 %rd117, %rd117, 2048;
add.s64 %rd116, %rd116, 4096;
setp.ne.s32 %p11, %r314, 0;
@%p11 bra $L__BB78_25;
$L__BB78_26:
add.s64 %rd32, %rd10, %rd60;
shr.u32 %r124, %r25, 7;
add.s32 %r125, %r124, 1;
and.b32 %r123, %r125, 3;
setp.eq.s32 %p12, %r123, 0;
@%p12 bra $L__BB78_31;
setp.eq.s32 %p13, %r123, 1;
@%p13 bra $L__BB78_29;
mul.wide.u32 %rd71, %r316, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r316, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+512];
ld.global.u32 %r145, [%rd73+512];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+1024];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r316, %r316, 256;
$L__BB78_29:
and.b32 %r150, %r25, 128;
setp.ne.s32 %p14, %r150, 0;
@%p14 bra $L__BB78_31;
mul.wide.u32 %rd76, %r316, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r316, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB78_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r258, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB78_33;
mov.b32 %r260, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB78_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r262, %f1;
shfl.sync.bfly.b32	%r263|%p24, %r262, 16, 31, -1;
mov.b32 %f69, %r263;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r264, %f70;
shfl.sync.bfly.b32	%r265|%p25, %r264, 8, 31, -1;
mov.b32 %f71, %r265;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r266, %f72;
shfl.sync.bfly.b32	%r267|%p26, %r266, 4, 31, -1;
mov.b32 %f73, %r267;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r268, %f74;
shfl.sync.bfly.b32	%r269|%p27, %r268, 2, 31, -1;
mov.b32 %f75, %r269;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r270, %f76;
shfl.sync.bfly.b32	%r271|%p28, %r270, 1, 31, -1;
mov.b32 %f77, %r271;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB78_35;
mov.b32 %r272, %f131;
shfl.sync.bfly.b32	%r273|%p29, %r272, 16, 31, -1;
mov.b32 %f78, %r273;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r274, %f79;
shfl.sync.bfly.b32	%r275|%p30, %r274, 8, 31, -1;
mov.b32 %f80, %r275;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r276, %f81;
shfl.sync.bfly.b32	%r277|%p31, %r276, 4, 31, -1;
mov.b32 %f82, %r277;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r278, %f83;
shfl.sync.bfly.b32	%r279|%p32, %r278, 2, 31, -1;
mov.b32 %f84, %r279;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r280, %f85;
shfl.sync.bfly.b32	%r281|%p33, %r280, 1, 31, -1;
mov.b32 %f86, %r281;
add.ftz.f32 %f131, %f85, %f86;
$L__BB78_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r282, %r9, 3;
and.b32 %r283, %r282, 124;
mov.u32 %r284, data_mmv;
add.s32 %r34, %r284, %r283;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB78_37;
st.shared.f32 [%r34+128], %f131;
$L__BB78_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB78_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r285, %f87;
shfl.sync.bfly.b32	%r286|%p37, %r285, 16, 31, -1;
mov.b32 %f88, %r286;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r287, %f89;
shfl.sync.bfly.b32	%r288|%p38, %r287, 8, 31, -1;
mov.b32 %f90, %r288;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r289, %f91;
shfl.sync.bfly.b32	%r290|%p39, %r289, 4, 31, -1;
mov.b32 %f92, %r290;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r291, %f93;
shfl.sync.bfly.b32	%r292|%p40, %r291, 2, 31, -1;
mov.b32 %f94, %r292;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r293, %f95;
shfl.sync.bfly.b32	%r294|%p41, %r293, 1, 31, -1;
mov.b32 %f96, %r294;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB78_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r295, %f97;
shfl.sync.bfly.b32	%r296|%p42, %r295, 16, 31, -1;
mov.b32 %f98, %r296;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r297, %f99;
shfl.sync.bfly.b32	%r298|%p43, %r297, 8, 31, -1;
mov.b32 %f100, %r298;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r299, %f101;
shfl.sync.bfly.b32	%r300|%p44, %r299, 4, 31, -1;
mov.b32 %f102, %r300;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r301, %f103;
shfl.sync.bfly.b32	%r302|%p45, %r301, 2, 31, -1;
mov.b32 %f104, %r302;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r303, %f105;
shfl.sync.bfly.b32	%r304|%p46, %r303, 1, 31, -1;
mov.b32 %f106, %r304;
add.ftz.f32 %f131, %f105, %f106;
$L__BB78_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB78_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB78_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB78_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB78_52;
@%p1 bra $L__BB78_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB78_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB78_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB78_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB78_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB78_52;
$L__BB78_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB78_52;
$L__BB78_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB78_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB78_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<319>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB80_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r308, %r57, %r40;
mov.u32 %r307, %r2;
mov.u32 %r309, %r2;
bra.uni $L__BB80_3;
$L__BB80_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r307, [%rd42];
rem.s32 %r309, %r2, %r37;
mov.u32 %r308, %r307;
$L__BB80_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r308, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r309, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB80_5;
mul.lo.s32 %r65, %r307, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB80_5:
@%p1 bra $L__BB80_7;
mul.lo.s32 %r66, %r307, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB80_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB80_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB80_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB80_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB80_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB80_23;
not.b32 %r163, %r9;
add.s32 %r164, %r36, %r163;
mul.hi.u32 %r165, %r164, -858993459;
shr.u32 %r12, %r165, 7;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r164, 1120;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB80_15;
and.b32 %r166, %r13, 67108856;
neg.s32 %r310, %r166;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 2560;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 5120;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB80_14:
.pragma "nounroll";
ld.global.nc.u32 %r168, [%rd115+-2560];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-5120];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r169, {%rs82, %rs83};
{mul.f16x2 %r167,%r168,%r169;
}
mov.b32 %r171, {%rs149, %rs148};
{add.f16x2 %r170,%r171,%r167;
}
ld.global.nc.u32 %r174, [%rd115+-1920];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-3840];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r175, {%rs84, %rs85};
{mul.f16x2 %r173,%r174,%r175;
}
{add.f16x2 %r176,%r170,%r173;
}
ld.global.nc.u32 %r180, [%rd115+-1280];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-2560];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r181, {%rs86, %rs87};
{mul.f16x2 %r179,%r180,%r181;
}
{add.f16x2 %r182,%r176,%r179;
}
ld.global.nc.u32 %r186, [%rd115+-640];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-1280];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r187, {%rs88, %rs89};
{mul.f16x2 %r185,%r186,%r187;
}
{add.f16x2 %r188,%r182,%r185;
}
ld.global.nc.u32 %r192, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r193, {%rs90, %rs91};
{mul.f16x2 %r191,%r192,%r193;
}
{add.f16x2 %r194,%r188,%r191;
}
ld.global.nc.u32 %r198, [%rd115+640];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+1280];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r199, {%rs92, %rs93};
{mul.f16x2 %r197,%r198,%r199;
}
{add.f16x2 %r200,%r194,%r197;
}
ld.global.nc.u32 %r204, [%rd115+1280];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+2560];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r205, {%rs94, %rs95};
{mul.f16x2 %r203,%r204,%r205;
}
{add.f16x2 %r206,%r200,%r203;
}
ld.global.nc.u32 %r210, [%rd115+1920];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+3840];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r211, {%rs96, %rs97};
{mul.f16x2 %r209,%r210,%r211;
}
{add.f16x2 %r212,%r206,%r209;
}
mov.b32 {%rs149, %rs148}, %r212;
add.s32 %r312, %r312, 1280;
add.s32 %r310, %r310, 8;
add.s64 %rd115, %rd115, 5120;
add.s64 %rd114, %rd114, 10240;
setp.ne.s32 %p16, %r310, 0;
@%p16 bra $L__BB80_14;
$L__BB80_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB80_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB80_18;
mul.wide.u32 %rd89, %r312, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r216, [%rd90];
mul.wide.u32 %rd91, %r312, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r217, {%rs99, %rs100};
{mul.f16x2 %r215,%r216,%r217;
}
mov.b32 %r219, {%rs149, %rs148};
{add.f16x2 %r218,%r219,%r215;
}
ld.global.nc.u32 %r222, [%rd90+640];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+1280];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r223, {%rs101, %rs102};
{mul.f16x2 %r221,%r222,%r223;
}
{add.f16x2 %r224,%r218,%r221;
}
ld.global.nc.u32 %r228, [%rd90+1280];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+2560];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r229, {%rs103, %rs104};
{mul.f16x2 %r227,%r228,%r229;
}
{add.f16x2 %r230,%r224,%r227;
}
ld.global.nc.u32 %r234, [%rd90+1920];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+3840];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r235, {%rs105, %rs106};
{mul.f16x2 %r233,%r234,%r235;
}
{add.f16x2 %r236,%r230,%r233;
}
mov.b32 {%rs149, %rs148}, %r236;
add.s32 %r312, %r312, 640;
$L__BB80_18:
and.b32 %r239, %r13, 3;
setp.eq.s32 %p19, %r239, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB80_31;
setp.eq.s32 %p20, %r239, 1;
@%p20 bra $L__BB80_21;
mul.wide.u32 %rd93, %r312, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r241, [%rd94];
mul.wide.u32 %rd95, %r312, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r242, {%rs108, %rs109};
{mul.f16x2 %r240,%r241,%r242;
}
mov.b32 %r244, {%rs149, %rs148};
{add.f16x2 %r243,%r244,%r240;
}
ld.global.nc.u32 %r247, [%rd94+640];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+1280];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r248, {%rs110, %rs111};
{mul.f16x2 %r246,%r247,%r248;
}
{add.f16x2 %r249,%r243,%r246;
}
mov.b32 {%rs149, %rs148}, %r249;
add.s32 %r312, %r312, 320;
$L__BB80_21:
and.b32 %r252, %r12, 1;
setp.eq.b32 %p21, %r252, 1;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB80_31;
mul.wide.u32 %rd97, %r312, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r254, [%rd98];
mul.wide.u32 %rd99, %r312, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r255, {%rs112, %rs113};
{mul.f16x2 %r253,%r254,%r255;
}
mov.b32 %r257, {%rs149, %rs148};
{add.f16x2 %r256,%r257,%r253;
}
mov.b32 {%rs149, %rs148}, %r256;
mov.u16 %rs151, %rs150;
bra.uni $L__BB80_31;
$L__BB80_23:
not.b32 %r71, %r9;
add.s32 %r72, %r36, %r71;
mul.hi.u32 %r73, %r72, -858993459;
shr.u32 %r25, %r73, 7;
setp.lt.u32 %p10, %r72, 480;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB80_26;
add.s32 %r74, %r25, 1;
and.b32 %r75, %r74, 67108860;
neg.s32 %r315, %r75;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 1280;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 2560;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB80_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd118+-1280];
ld.global.u32 %r83, [%rd117+-1280];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-2560];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r78, {%rs66, %rs67};
{mul.f16x2 %r76,%r77,%r78;
}
mov.b32 %r80, {%rs149, %rs148};
{add.f16x2 %r79,%r80,%r76;
}
{mul.f16x2 %r82,%r83,%r78;
}
mov.b32 %r86, {%rs151, %rs150};
{add.f16x2 %r85,%r86,%r82;
}
ld.global.nc.u32 %r89, [%rd118+-640];
ld.global.u32 %r95, [%rd117+-640];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-1280];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r90, {%rs68, %rs69};
{mul.f16x2 %r88,%r89,%r90;
}
{add.f16x2 %r91,%r79,%r88;
}
{mul.f16x2 %r94,%r95,%r90;
}
{add.f16x2 %r97,%r85,%r94;
}
ld.global.nc.u32 %r101, [%rd118];
ld.global.u32 %r107, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r102, {%rs70, %rs71};
{mul.f16x2 %r100,%r101,%r102;
}
{add.f16x2 %r103,%r91,%r100;
}
{mul.f16x2 %r106,%r107,%r102;
}
{add.f16x2 %r109,%r97,%r106;
}
ld.global.nc.u32 %r113, [%rd118+640];
ld.global.u32 %r119, [%rd117+640];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+1280];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r114, {%rs72, %rs73};
{mul.f16x2 %r112,%r113,%r114;
}
{add.f16x2 %r115,%r103,%r112;
}
mov.b32 {%rs149, %rs148}, %r115;
{mul.f16x2 %r118,%r119,%r114;
}
{add.f16x2 %r121,%r109,%r118;
}
mov.b32 {%rs151, %rs150}, %r121;
add.s32 %r317, %r317, 640;
add.s32 %r315, %r315, 4;
add.s64 %rd118, %rd118, 2560;
add.s64 %rd117, %rd117, 2560;
add.s64 %rd116, %rd116, 5120;
setp.ne.s32 %p11, %r315, 0;
@%p11 bra $L__BB80_25;
$L__BB80_26:
add.s64 %rd32, %rd10, %rd60;
add.s32 %r125, %r25, 1;
and.b32 %r124, %r125, 3;
setp.eq.s32 %p12, %r124, 0;
@%p12 bra $L__BB80_31;
setp.eq.s32 %p13, %r124, 1;
@%p13 bra $L__BB80_29;
mul.wide.u32 %rd71, %r317, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r317, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+640];
ld.global.u32 %r145, [%rd73+640];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+1280];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r317, %r317, 320;
$L__BB80_29:
and.b32 %r150, %r25, 1;
setp.eq.b32 %p14, %r150, 1;
@%p14 bra $L__BB80_31;
mul.wide.u32 %rd76, %r317, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r317, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB80_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r259, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB80_33;
mov.b32 %r261, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB80_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r263, %f1;
shfl.sync.bfly.b32	%r264|%p24, %r263, 16, 31, -1;
mov.b32 %f69, %r264;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r265, %f70;
shfl.sync.bfly.b32	%r266|%p25, %r265, 8, 31, -1;
mov.b32 %f71, %r266;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r267, %f72;
shfl.sync.bfly.b32	%r268|%p26, %r267, 4, 31, -1;
mov.b32 %f73, %r268;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r269, %f74;
shfl.sync.bfly.b32	%r270|%p27, %r269, 2, 31, -1;
mov.b32 %f75, %r270;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r271, %f76;
shfl.sync.bfly.b32	%r272|%p28, %r271, 1, 31, -1;
mov.b32 %f77, %r272;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB80_35;
mov.b32 %r273, %f131;
shfl.sync.bfly.b32	%r274|%p29, %r273, 16, 31, -1;
mov.b32 %f78, %r274;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r275, %f79;
shfl.sync.bfly.b32	%r276|%p30, %r275, 8, 31, -1;
mov.b32 %f80, %r276;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r277, %f81;
shfl.sync.bfly.b32	%r278|%p31, %r277, 4, 31, -1;
mov.b32 %f82, %r278;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r279, %f83;
shfl.sync.bfly.b32	%r280|%p32, %r279, 2, 31, -1;
mov.b32 %f84, %r280;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r281, %f85;
shfl.sync.bfly.b32	%r282|%p33, %r281, 1, 31, -1;
mov.b32 %f86, %r282;
add.ftz.f32 %f131, %f85, %f86;
$L__BB80_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r283, %r9, 3;
and.b32 %r284, %r283, 124;
mov.u32 %r285, data_mmv;
add.s32 %r34, %r285, %r284;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB80_37;
st.shared.f32 [%r34+128], %f131;
$L__BB80_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB80_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r286, %f87;
shfl.sync.bfly.b32	%r287|%p37, %r286, 16, 31, -1;
mov.b32 %f88, %r287;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r288, %f89;
shfl.sync.bfly.b32	%r289|%p38, %r288, 8, 31, -1;
mov.b32 %f90, %r289;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r290, %f91;
shfl.sync.bfly.b32	%r291|%p39, %r290, 4, 31, -1;
mov.b32 %f92, %r291;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r292, %f93;
shfl.sync.bfly.b32	%r293|%p40, %r292, 2, 31, -1;
mov.b32 %f94, %r293;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r294, %f95;
shfl.sync.bfly.b32	%r295|%p41, %r294, 1, 31, -1;
mov.b32 %f96, %r295;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB80_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r296, %f97;
shfl.sync.bfly.b32	%r297|%p42, %r296, 16, 31, -1;
mov.b32 %f98, %r297;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r298, %f99;
shfl.sync.bfly.b32	%r299|%p43, %r298, 8, 31, -1;
mov.b32 %f100, %r299;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r300, %f101;
shfl.sync.bfly.b32	%r301|%p44, %r300, 4, 31, -1;
mov.b32 %f102, %r301;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r302, %f103;
shfl.sync.bfly.b32	%r303|%p45, %r302, 2, 31, -1;
mov.b32 %f104, %r303;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r304, %f105;
shfl.sync.bfly.b32	%r305|%p46, %r304, 1, 31, -1;
mov.b32 %f106, %r305;
add.ftz.f32 %f131, %f105, %f106;
$L__BB80_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB80_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB80_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB80_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB80_52;
@%p1 bra $L__BB80_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB80_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB80_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB80_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB80_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB80_52;
$L__BB80_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB80_52;
$L__BB80_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB80_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB80_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<319>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB82_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r308, %r57, %r40;
mov.u32 %r307, %r2;
mov.u32 %r309, %r2;
bra.uni $L__BB82_3;
$L__BB82_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r307, [%rd42];
rem.s32 %r309, %r2, %r37;
mov.u32 %r308, %r307;
$L__BB82_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r308, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r309, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB82_5;
mul.lo.s32 %r65, %r307, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB82_5:
@%p1 bra $L__BB82_7;
mul.lo.s32 %r66, %r307, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB82_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB82_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB82_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB82_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB82_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB82_23;
not.b32 %r163, %r9;
add.s32 %r164, %r36, %r163;
mul.hi.u32 %r165, %r164, -1431655765;
shr.u32 %r12, %r165, 7;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r164, 1344;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB82_15;
and.b32 %r166, %r13, 67108856;
neg.s32 %r310, %r166;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 3072;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 6144;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB82_14:
.pragma "nounroll";
ld.global.nc.u32 %r168, [%rd115+-3072];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-6144];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r169, {%rs82, %rs83};
{mul.f16x2 %r167,%r168,%r169;
}
mov.b32 %r171, {%rs149, %rs148};
{add.f16x2 %r170,%r171,%r167;
}
ld.global.nc.u32 %r174, [%rd115+-2304];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-4608];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r175, {%rs84, %rs85};
{mul.f16x2 %r173,%r174,%r175;
}
{add.f16x2 %r176,%r170,%r173;
}
ld.global.nc.u32 %r180, [%rd115+-1536];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-3072];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r181, {%rs86, %rs87};
{mul.f16x2 %r179,%r180,%r181;
}
{add.f16x2 %r182,%r176,%r179;
}
ld.global.nc.u32 %r186, [%rd115+-768];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-1536];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r187, {%rs88, %rs89};
{mul.f16x2 %r185,%r186,%r187;
}
{add.f16x2 %r188,%r182,%r185;
}
ld.global.nc.u32 %r192, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r193, {%rs90, %rs91};
{mul.f16x2 %r191,%r192,%r193;
}
{add.f16x2 %r194,%r188,%r191;
}
ld.global.nc.u32 %r198, [%rd115+768];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+1536];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r199, {%rs92, %rs93};
{mul.f16x2 %r197,%r198,%r199;
}
{add.f16x2 %r200,%r194,%r197;
}
ld.global.nc.u32 %r204, [%rd115+1536];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+3072];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r205, {%rs94, %rs95};
{mul.f16x2 %r203,%r204,%r205;
}
{add.f16x2 %r206,%r200,%r203;
}
ld.global.nc.u32 %r210, [%rd115+2304];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+4608];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r211, {%rs96, %rs97};
{mul.f16x2 %r209,%r210,%r211;
}
{add.f16x2 %r212,%r206,%r209;
}
mov.b32 {%rs149, %rs148}, %r212;
add.s32 %r312, %r312, 1536;
add.s32 %r310, %r310, 8;
add.s64 %rd115, %rd115, 6144;
add.s64 %rd114, %rd114, 12288;
setp.ne.s32 %p16, %r310, 0;
@%p16 bra $L__BB82_14;
$L__BB82_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB82_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB82_18;
mul.wide.u32 %rd89, %r312, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r216, [%rd90];
mul.wide.u32 %rd91, %r312, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r217, {%rs99, %rs100};
{mul.f16x2 %r215,%r216,%r217;
}
mov.b32 %r219, {%rs149, %rs148};
{add.f16x2 %r218,%r219,%r215;
}
ld.global.nc.u32 %r222, [%rd90+768];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+1536];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r223, {%rs101, %rs102};
{mul.f16x2 %r221,%r222,%r223;
}
{add.f16x2 %r224,%r218,%r221;
}
ld.global.nc.u32 %r228, [%rd90+1536];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+3072];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r229, {%rs103, %rs104};
{mul.f16x2 %r227,%r228,%r229;
}
{add.f16x2 %r230,%r224,%r227;
}
ld.global.nc.u32 %r234, [%rd90+2304];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+4608];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r235, {%rs105, %rs106};
{mul.f16x2 %r233,%r234,%r235;
}
{add.f16x2 %r236,%r230,%r233;
}
mov.b32 {%rs149, %rs148}, %r236;
add.s32 %r312, %r312, 768;
$L__BB82_18:
and.b32 %r239, %r13, 3;
setp.eq.s32 %p19, %r239, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB82_31;
setp.eq.s32 %p20, %r239, 1;
@%p20 bra $L__BB82_21;
mul.wide.u32 %rd93, %r312, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r241, [%rd94];
mul.wide.u32 %rd95, %r312, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r242, {%rs108, %rs109};
{mul.f16x2 %r240,%r241,%r242;
}
mov.b32 %r244, {%rs149, %rs148};
{add.f16x2 %r243,%r244,%r240;
}
ld.global.nc.u32 %r247, [%rd94+768];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+1536];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r248, {%rs110, %rs111};
{mul.f16x2 %r246,%r247,%r248;
}
{add.f16x2 %r249,%r243,%r246;
}
mov.b32 {%rs149, %rs148}, %r249;
add.s32 %r312, %r312, 384;
$L__BB82_21:
and.b32 %r252, %r12, 1;
setp.eq.b32 %p21, %r252, 1;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB82_31;
mul.wide.u32 %rd97, %r312, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r254, [%rd98];
mul.wide.u32 %rd99, %r312, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r255, {%rs112, %rs113};
{mul.f16x2 %r253,%r254,%r255;
}
mov.b32 %r257, {%rs149, %rs148};
{add.f16x2 %r256,%r257,%r253;
}
mov.b32 {%rs149, %rs148}, %r256;
mov.u16 %rs151, %rs150;
bra.uni $L__BB82_31;
$L__BB82_23:
not.b32 %r71, %r9;
add.s32 %r72, %r36, %r71;
mul.hi.u32 %r73, %r72, -1431655765;
shr.u32 %r25, %r73, 7;
setp.lt.u32 %p10, %r72, 576;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB82_26;
add.s32 %r74, %r25, 1;
and.b32 %r75, %r74, 67108860;
)PTX"
R"PTX(neg.s32 %r315, %r75;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 1536;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 3072;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB82_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd118+-1536];
ld.global.u32 %r83, [%rd117+-1536];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-3072];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r78, {%rs66, %rs67};
{mul.f16x2 %r76,%r77,%r78;
}
mov.b32 %r80, {%rs149, %rs148};
{add.f16x2 %r79,%r80,%r76;
}
{mul.f16x2 %r82,%r83,%r78;
}
mov.b32 %r86, {%rs151, %rs150};
{add.f16x2 %r85,%r86,%r82;
}
ld.global.nc.u32 %r89, [%rd118+-768];
ld.global.u32 %r95, [%rd117+-768];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-1536];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r90, {%rs68, %rs69};
{mul.f16x2 %r88,%r89,%r90;
}
{add.f16x2 %r91,%r79,%r88;
}
{mul.f16x2 %r94,%r95,%r90;
}
{add.f16x2 %r97,%r85,%r94;
}
ld.global.nc.u32 %r101, [%rd118];
ld.global.u32 %r107, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r102, {%rs70, %rs71};
{mul.f16x2 %r100,%r101,%r102;
}
{add.f16x2 %r103,%r91,%r100;
}
{mul.f16x2 %r106,%r107,%r102;
}
{add.f16x2 %r109,%r97,%r106;
}
ld.global.nc.u32 %r113, [%rd118+768];
ld.global.u32 %r119, [%rd117+768];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+1536];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r114, {%rs72, %rs73};
{mul.f16x2 %r112,%r113,%r114;
}
{add.f16x2 %r115,%r103,%r112;
}
mov.b32 {%rs149, %rs148}, %r115;
{mul.f16x2 %r118,%r119,%r114;
}
{add.f16x2 %r121,%r109,%r118;
}
mov.b32 {%rs151, %rs150}, %r121;
add.s32 %r317, %r317, 768;
add.s32 %r315, %r315, 4;
add.s64 %rd118, %rd118, 3072;
add.s64 %rd117, %rd117, 3072;
add.s64 %rd116, %rd116, 6144;
setp.ne.s32 %p11, %r315, 0;
@%p11 bra $L__BB82_25;
$L__BB82_26:
add.s64 %rd32, %rd10, %rd60;
add.s32 %r125, %r25, 1;
and.b32 %r124, %r125, 3;
setp.eq.s32 %p12, %r124, 0;
@%p12 bra $L__BB82_31;
setp.eq.s32 %p13, %r124, 1;
@%p13 bra $L__BB82_29;
mul.wide.u32 %rd71, %r317, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r317, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+768];
ld.global.u32 %r145, [%rd73+768];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+1536];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r317, %r317, 384;
$L__BB82_29:
and.b32 %r150, %r25, 1;
setp.eq.b32 %p14, %r150, 1;
@%p14 bra $L__BB82_31;
mul.wide.u32 %rd76, %r317, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r317, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB82_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r259, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB82_33;
mov.b32 %r261, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB82_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r263, %f1;
shfl.sync.bfly.b32	%r264|%p24, %r263, 16, 31, -1;
mov.b32 %f69, %r264;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r265, %f70;
shfl.sync.bfly.b32	%r266|%p25, %r265, 8, 31, -1;
mov.b32 %f71, %r266;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r267, %f72;
shfl.sync.bfly.b32	%r268|%p26, %r267, 4, 31, -1;
mov.b32 %f73, %r268;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r269, %f74;
shfl.sync.bfly.b32	%r270|%p27, %r269, 2, 31, -1;
mov.b32 %f75, %r270;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r271, %f76;
shfl.sync.bfly.b32	%r272|%p28, %r271, 1, 31, -1;
mov.b32 %f77, %r272;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB82_35;
mov.b32 %r273, %f131;
shfl.sync.bfly.b32	%r274|%p29, %r273, 16, 31, -1;
mov.b32 %f78, %r274;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r275, %f79;
shfl.sync.bfly.b32	%r276|%p30, %r275, 8, 31, -1;
mov.b32 %f80, %r276;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r277, %f81;
shfl.sync.bfly.b32	%r278|%p31, %r277, 4, 31, -1;
mov.b32 %f82, %r278;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r279, %f83;
shfl.sync.bfly.b32	%r280|%p32, %r279, 2, 31, -1;
mov.b32 %f84, %r280;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r281, %f85;
shfl.sync.bfly.b32	%r282|%p33, %r281, 1, 31, -1;
mov.b32 %f86, %r282;
add.ftz.f32 %f131, %f85, %f86;
$L__BB82_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r283, %r9, 3;
and.b32 %r284, %r283, 124;
mov.u32 %r285, data_mmv;
add.s32 %r34, %r285, %r284;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB82_37;
st.shared.f32 [%r34+128], %f131;
$L__BB82_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB82_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r286, %f87;
shfl.sync.bfly.b32	%r287|%p37, %r286, 16, 31, -1;
mov.b32 %f88, %r287;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r288, %f89;
shfl.sync.bfly.b32	%r289|%p38, %r288, 8, 31, -1;
mov.b32 %f90, %r289;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r290, %f91;
shfl.sync.bfly.b32	%r291|%p39, %r290, 4, 31, -1;
mov.b32 %f92, %r291;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r292, %f93;
shfl.sync.bfly.b32	%r293|%p40, %r292, 2, 31, -1;
mov.b32 %f94, %r293;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r294, %f95;
shfl.sync.bfly.b32	%r295|%p41, %r294, 1, 31, -1;
mov.b32 %f96, %r295;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB82_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r296, %f97;
shfl.sync.bfly.b32	%r297|%p42, %r296, 16, 31, -1;
mov.b32 %f98, %r297;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r298, %f99;
shfl.sync.bfly.b32	%r299|%p43, %r298, 8, 31, -1;
mov.b32 %f100, %r299;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r300, %f101;
shfl.sync.bfly.b32	%r301|%p44, %r300, 4, 31, -1;
mov.b32 %f102, %r301;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r302, %f103;
shfl.sync.bfly.b32	%r303|%p45, %r302, 2, 31, -1;
mov.b32 %f104, %r303;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r304, %f105;
shfl.sync.bfly.b32	%r305|%p46, %r304, 1, 31, -1;
mov.b32 %f106, %r305;
add.ftz.f32 %f131, %f105, %f106;
$L__BB82_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB82_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB82_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB82_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB82_52;
@%p1 bra $L__BB82_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB82_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB82_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB82_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB82_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB82_52;
$L__BB82_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB82_52;
$L__BB82_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB82_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB82_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<319>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB84_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r308, %r57, %r40;
mov.u32 %r307, %r2;
mov.u32 %r309, %r2;
bra.uni $L__BB84_3;
$L__BB84_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r307, [%rd42];
rem.s32 %r309, %r2, %r37;
mov.u32 %r308, %r307;
$L__BB84_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r308, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r309, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB84_5;
mul.lo.s32 %r65, %r307, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB84_5:
@%p1 bra $L__BB84_7;
mul.lo.s32 %r66, %r307, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB84_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB84_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB84_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB84_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB84_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB84_23;
not.b32 %r163, %r9;
add.s32 %r164, %r36, %r163;
shr.u32 %r165, %r164, 5;
mul.hi.u32 %r12, %r165, 613566757;
add.s32 %r13, %r12, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r164, 1568;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB84_15;
and.b32 %r166, %r13, 67108856;
neg.s32 %r310, %r166;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 3584;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 7168;
mov.u32 %r312, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB84_14:
.pragma "nounroll";
ld.global.nc.u32 %r168, [%rd115+-3584];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-7168];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r169, {%rs82, %rs83};
{mul.f16x2 %r167,%r168,%r169;
}
mov.b32 %r171, {%rs149, %rs148};
{add.f16x2 %r170,%r171,%r167;
}
ld.global.nc.u32 %r174, [%rd115+-2688];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-5376];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r175, {%rs84, %rs85};
{mul.f16x2 %r173,%r174,%r175;
}
{add.f16x2 %r176,%r170,%r173;
}
ld.global.nc.u32 %r180, [%rd115+-1792];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-3584];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r181, {%rs86, %rs87};
{mul.f16x2 %r179,%r180,%r181;
}
{add.f16x2 %r182,%r176,%r179;
}
ld.global.nc.u32 %r186, [%rd115+-896];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-1792];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r187, {%rs88, %rs89};
{mul.f16x2 %r185,%r186,%r187;
}
{add.f16x2 %r188,%r182,%r185;
}
ld.global.nc.u32 %r192, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r193, {%rs90, %rs91};
{mul.f16x2 %r191,%r192,%r193;
}
{add.f16x2 %r194,%r188,%r191;
}
ld.global.nc.u32 %r198, [%rd115+896];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+1792];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r199, {%rs92, %rs93};
{mul.f16x2 %r197,%r198,%r199;
}
{add.f16x2 %r200,%r194,%r197;
}
ld.global.nc.u32 %r204, [%rd115+1792];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+3584];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r205, {%rs94, %rs95};
{mul.f16x2 %r203,%r204,%r205;
}
{add.f16x2 %r206,%r200,%r203;
}
ld.global.nc.u32 %r210, [%rd115+2688];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+5376];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r211, {%rs96, %rs97};
{mul.f16x2 %r209,%r210,%r211;
}
{add.f16x2 %r212,%r206,%r209;
}
mov.b32 {%rs149, %rs148}, %r212;
add.s32 %r312, %r312, 1792;
add.s32 %r310, %r310, 8;
add.s64 %rd115, %rd115, 7168;
add.s64 %rd114, %rd114, 14336;
setp.ne.s32 %p16, %r310, 0;
@%p16 bra $L__BB84_14;
$L__BB84_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB84_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB84_18;
mul.wide.u32 %rd89, %r312, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r216, [%rd90];
mul.wide.u32 %rd91, %r312, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r217, {%rs99, %rs100};
{mul.f16x2 %r215,%r216,%r217;
}
mov.b32 %r219, {%rs149, %rs148};
{add.f16x2 %r218,%r219,%r215;
}
ld.global.nc.u32 %r222, [%rd90+896];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+1792];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r223, {%rs101, %rs102};
{mul.f16x2 %r221,%r222,%r223;
}
{add.f16x2 %r224,%r218,%r221;
}
ld.global.nc.u32 %r228, [%rd90+1792];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+3584];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r229, {%rs103, %rs104};
{mul.f16x2 %r227,%r228,%r229;
}
{add.f16x2 %r230,%r224,%r227;
}
ld.global.nc.u32 %r234, [%rd90+2688];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+5376];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r235, {%rs105, %rs106};
{mul.f16x2 %r233,%r234,%r235;
}
{add.f16x2 %r236,%r230,%r233;
}
mov.b32 {%rs149, %rs148}, %r236;
add.s32 %r312, %r312, 896;
$L__BB84_18:
and.b32 %r239, %r13, 3;
setp.eq.s32 %p19, %r239, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB84_31;
setp.eq.s32 %p20, %r239, 1;
@%p20 bra $L__BB84_21;
mul.wide.u32 %rd93, %r312, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r241, [%rd94];
mul.wide.u32 %rd95, %r312, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r242, {%rs108, %rs109};
{mul.f16x2 %r240,%r241,%r242;
}
mov.b32 %r244, {%rs149, %rs148};
{add.f16x2 %r243,%r244,%r240;
}
ld.global.nc.u32 %r247, [%rd94+896];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+1792];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r248, {%rs110, %rs111};
{mul.f16x2 %r246,%r247,%r248;
}
{add.f16x2 %r249,%r243,%r246;
}
mov.b32 {%rs149, %rs148}, %r249;
add.s32 %r312, %r312, 448;
$L__BB84_21:
and.b32 %r252, %r12, 1;
setp.eq.b32 %p21, %r252, 1;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB84_31;
mul.wide.u32 %rd97, %r312, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r254, [%rd98];
mul.wide.u32 %rd99, %r312, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r255, {%rs112, %rs113};
{mul.f16x2 %r253,%r254,%r255;
}
mov.b32 %r257, {%rs149, %rs148};
{add.f16x2 %r256,%r257,%r253;
}
mov.b32 {%rs149, %rs148}, %r256;
mov.u16 %rs151, %rs150;
bra.uni $L__BB84_31;
$L__BB84_23:
not.b32 %r71, %r9;
add.s32 %r72, %r36, %r71;
shr.u32 %r73, %r72, 5;
mul.hi.u32 %r25, %r73, 613566757;
setp.lt.u32 %p10, %r72, 672;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB84_26;
add.s32 %r74, %r25, 1;
and.b32 %r75, %r74, 67108860;
neg.s32 %r315, %r75;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 1792;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 3584;
mov.u32 %r317, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB84_25:
.pragma "nounroll";
ld.global.nc.u32 %r77, [%rd118+-1792];
ld.global.u32 %r83, [%rd117+-1792];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-3584];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r78, {%rs66, %rs67};
{mul.f16x2 %r76,%r77,%r78;
}
mov.b32 %r80, {%rs149, %rs148};
{add.f16x2 %r79,%r80,%r76;
}
{mul.f16x2 %r82,%r83,%r78;
}
mov.b32 %r86, {%rs151, %rs150};
{add.f16x2 %r85,%r86,%r82;
}
ld.global.nc.u32 %r89, [%rd118+-896];
ld.global.u32 %r95, [%rd117+-896];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-1792];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r90, {%rs68, %rs69};
{mul.f16x2 %r88,%r89,%r90;
}
{add.f16x2 %r91,%r79,%r88;
}
{mul.f16x2 %r94,%r95,%r90;
}
{add.f16x2 %r97,%r85,%r94;
}
ld.global.nc.u32 %r101, [%rd118];
ld.global.u32 %r107, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r102, {%rs70, %rs71};
{mul.f16x2 %r100,%r101,%r102;
}
{add.f16x2 %r103,%r91,%r100;
}
{mul.f16x2 %r106,%r107,%r102;
}
{add.f16x2 %r109,%r97,%r106;
}
ld.global.nc.u32 %r113, [%rd118+896];
ld.global.u32 %r119, [%rd117+896];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+1792];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r114, {%rs72, %rs73};
{mul.f16x2 %r112,%r113,%r114;
}
{add.f16x2 %r115,%r103,%r112;
}
mov.b32 {%rs149, %rs148}, %r115;
{mul.f16x2 %r118,%r119,%r114;
}
{add.f16x2 %r121,%r109,%r118;
}
mov.b32 {%rs151, %rs150}, %r121;
add.s32 %r317, %r317, 896;
add.s32 %r315, %r315, 4;
add.s64 %rd118, %rd118, 3584;
add.s64 %rd117, %rd117, 3584;
add.s64 %rd116, %rd116, 7168;
setp.ne.s32 %p11, %r315, 0;
@%p11 bra $L__BB84_25;
$L__BB84_26:
add.s64 %rd32, %rd10, %rd60;
add.s32 %r125, %r25, 1;
and.b32 %r124, %r125, 3;
setp.eq.s32 %p12, %r124, 0;
@%p12 bra $L__BB84_31;
setp.eq.s32 %p13, %r124, 1;
@%p13 bra $L__BB84_29;
mul.wide.u32 %rd71, %r317, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r317, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+896];
ld.global.u32 %r145, [%rd73+896];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+1792];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r317, %r317, 448;
$L__BB84_29:
and.b32 %r150, %r25, 1;
setp.eq.b32 %p14, %r150, 1;
@%p14 bra $L__BB84_31;
mul.wide.u32 %rd76, %r317, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r317, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB84_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r259, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB84_33;
mov.b32 %r261, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB84_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r263, %f1;
shfl.sync.bfly.b32	%r264|%p24, %r263, 16, 31, -1;
mov.b32 %f69, %r264;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r265, %f70;
shfl.sync.bfly.b32	%r266|%p25, %r265, 8, 31, -1;
mov.b32 %f71, %r266;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r267, %f72;
shfl.sync.bfly.b32	%r268|%p26, %r267, 4, 31, -1;
mov.b32 %f73, %r268;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r269, %f74;
shfl.sync.bfly.b32	%r270|%p27, %r269, 2, 31, -1;
mov.b32 %f75, %r270;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r271, %f76;
shfl.sync.bfly.b32	%r272|%p28, %r271, 1, 31, -1;
mov.b32 %f77, %r272;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB84_35;
mov.b32 %r273, %f131;
shfl.sync.bfly.b32	%r274|%p29, %r273, 16, 31, -1;
mov.b32 %f78, %r274;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r275, %f79;
shfl.sync.bfly.b32	%r276|%p30, %r275, 8, 31, -1;
mov.b32 %f80, %r276;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r277, %f81;
shfl.sync.bfly.b32	%r278|%p31, %r277, 4, 31, -1;
mov.b32 %f82, %r278;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r279, %f83;
shfl.sync.bfly.b32	%r280|%p32, %r279, 2, 31, -1;
mov.b32 %f84, %r280;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r281, %f85;
shfl.sync.bfly.b32	%r282|%p33, %r281, 1, 31, -1;
mov.b32 %f86, %r282;
add.ftz.f32 %f131, %f85, %f86;
$L__BB84_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r283, %r9, 3;
and.b32 %r284, %r283, 124;
mov.u32 %r285, data_mmv;
add.s32 %r34, %r285, %r284;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB84_37;
st.shared.f32 [%r34+128], %f131;
$L__BB84_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB84_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r286, %f87;
shfl.sync.bfly.b32	%r287|%p37, %r286, 16, 31, -1;
mov.b32 %f88, %r287;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r288, %f89;
shfl.sync.bfly.b32	%r289|%p38, %r288, 8, 31, -1;
mov.b32 %f90, %r289;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r290, %f91;
shfl.sync.bfly.b32	%r291|%p39, %r290, 4, 31, -1;
mov.b32 %f92, %r291;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r292, %f93;
shfl.sync.bfly.b32	%r293|%p40, %r292, 2, 31, -1;
mov.b32 %f94, %r293;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r294, %f95;
shfl.sync.bfly.b32	%r295|%p41, %r294, 1, 31, -1;
mov.b32 %f96, %r295;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB84_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r296, %f97;
shfl.sync.bfly.b32	%r297|%p42, %r296, 16, 31, -1;
mov.b32 %f98, %r297;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r298, %f99;
shfl.sync.bfly.b32	%r299|%p43, %r298, 8, 31, -1;
mov.b32 %f100, %r299;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r300, %f101;
shfl.sync.bfly.b32	%r301|%p44, %r300, 4, 31, -1;
mov.b32 %f102, %r301;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r302, %f103;
shfl.sync.bfly.b32	%r303|%p45, %r302, 2, 31, -1;
mov.b32 %f104, %r303;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r304, %f105;
shfl.sync.bfly.b32	%r305|%p46, %r304, 1, 31, -1;
mov.b32 %f106, %r305;
add.ftz.f32 %f131, %f105, %f106;
$L__BB84_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB84_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB84_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB84_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB84_52;
@%p1 bra $L__BB84_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB84_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB84_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB84_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB84_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB84_52;
$L__BB84_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB84_52;
$L__BB84_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB84_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB84_53:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<53>;
.reg .b16 %rs<152>;
.reg .b32 %r<318>;
.reg .b32 %f<137>;
.reg .b64 %rd<119>;
ld.param.u32 %r46, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+24];
ld.param.u64 %rd35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+8];
ld.param.u64 %rd34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3];
ld.param.u64 %rd36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3+16];
ld.param.u64 %rd38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd39, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd39;
cvta.to.global.u64 %rd2, %rd38;
cvta.to.global.u64 %rd113, %rd36;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p2, %rd33, 0;
@%p2 bra $L__BB86_2;
mul.hi.u32 %r56, %r2, %r39;
add.s32 %r57, %r56, %r2;
shr.u32 %r307, %r57, %r40;
mov.u32 %r306, %r2;
mov.u32 %r308, %r2;
bra.uni $L__BB86_3;
$L__BB86_2:
cvta.to.global.u64 %rd40, %rd33;
mul.wide.u32 %rd41, %r2, 4;
add.s64 %rd42, %rd40, %rd41;
ld.global.nc.u32 %r306, [%rd42];
rem.s32 %r308, %r2, %r37;
mov.u32 %r307, %r306;
$L__BB86_3:
mov.u32 %r58, %ctaid.z;
mul.hi.u32 %r59, %r58, %r45;
add.s32 %r60, %r59, %r58;
shr.u32 %r61, %r60, %r46;
mov.u32 %r9, %tid.x;
mul.wide.s32 %rd44, %r61, %r48;
mul.lo.s32 %r62, %r307, %r42;
cvt.s64.s32 %rd45, %r62;
mul.lo.s32 %r63, %r38, %r1;
cvt.s64.s32 %rd46, %r63;
add.s64 %rd47, %rd44, %rd46;
add.s64 %rd7, %rd47, %rd45;
cvt.u64.u32 %rd48, %r58;
cvt.s64.s32 %rd49, %r49;
mul.lo.s32 %r64, %r308, %r43;
cvt.s64.s32 %rd50, %r64;
mad.lo.s64 %rd8, %rd49, %rd48, %rd50;
cvt.s64.s32 %rd51, %r50;
mul.lo.s64 %rd9, %rd51, %rd48;
mul.lo.s32 %r10, %r44, %r2;
setp.eq.s64 %p3, %rd35, 0;
setp.eq.s64 %p4, %rd34, 0;
setp.eq.s64 %p5, %rd36, 0;
cvta.to.global.u64 %rd52, %rd35;
selp.b64 %rd10, 0, %rd52, %p3;
or.pred %p1, %p5, %p3;
mov.b64 %rd112, 0;
@%p4 bra $L__BB86_5;
mul.lo.s32 %r65, %r306, %r44;
cvt.s64.s32 %rd53, %r65;
add.s64 %rd54, %rd9, %rd53;
cvta.to.global.u64 %rd55, %rd34;
shl.b64 %rd56, %rd54, 2;
add.s64 %rd112, %rd55, %rd56;
$L__BB86_5:
@%p1 bra $L__BB86_7;
mul.lo.s32 %r66, %r306, %r44;
cvt.s64.s32 %rd57, %r66;
add.s64 %rd58, %rd9, %rd57;
shl.b64 %rd59, %rd58, 2;
add.s64 %rd113, %rd113, %rd59;
$L__BB86_7:
setp.gt.u32 %p6, %r9, 31;
shl.b32 %r67, %r9, 2;
mov.u32 %r68, data_mmv;
add.s32 %r11, %r68, %r67;
@%p6 bra $L__BB86_10;
setp.eq.s64 %p7, %rd35, 0;
mov.b32 %r69, 0;
st.shared.u32 [%r11], %r69;
@%p7 bra $L__BB86_10;
mov.b32 %r70, 0;
st.shared.u32 [%r11+128], %r70;
$L__BB86_10:
bar.sync 0;
mov.f32 %f19, 0f00000000;
{ cvt.rn.f16.f32 %rs150, %f19;}
setp.ge.s32 %p8, %r9, %r36;
mov.u16 %rs148, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs151, %rs150;
@%p8 bra $L__BB86_31;
shl.b64 %rd60, %rd7, 1;
add.s64 %rd15, %rd2, %rd60;
shl.b64 %rd61, %rd8, 2;
add.s64 %rd16, %rd1, %rd61;
setp.ne.s64 %p9, %rd35, 0;
@%p9 bra $L__BB86_23;
not.b32 %r163, %r9;
add.s32 %r12, %r36, %r163;
shr.u32 %r164, %r12, 8;
add.s32 %r13, %r164, 1;
and.b32 %r14, %r13, 7;
setp.lt.u32 %p15, %r12, 1792;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p15 bra $L__BB86_15;
and.b32 %r165, %r13, 33554424;
neg.s32 %r309, %r165;
mul.wide.u32 %rd81, %r9, 4;
add.s64 %rd83, %rd81, %rd60;
add.s64 %rd84, %rd83, %rd2;
add.s64 %rd115, %rd84, 4096;
mul.wide.u32 %rd85, %r9, 8;
add.s64 %rd87, %rd85, %rd61;
add.s64 %rd88, %rd87, %rd1;
add.s64 %rd114, %rd88, 8192;
mov.u32 %r311, %r9;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB86_14:
.pragma "nounroll";
ld.global.nc.u32 %r167, [%rd115+-4096];
ld.global.nc.v2.f32 {%f34, %f35}, [%rd114+-8192];
{ cvt.rn.f16.f32 %rs82, %f34;}
{ cvt.rn.f16.f32 %rs83, %f35;}
mov.b32 %r168, {%rs82, %rs83};
{mul.f16x2 %r166,%r167,%r168;
}
mov.b32 %r170, {%rs149, %rs148};
{add.f16x2 %r169,%r170,%r166;
}
ld.global.nc.u32 %r173, [%rd115+-3072];
ld.global.nc.v2.f32 {%f36, %f37}, [%rd114+-6144];
{ cvt.rn.f16.f32 %rs84, %f36;}
{ cvt.rn.f16.f32 %rs85, %f37;}
mov.b32 %r174, {%rs84, %rs85};
{mul.f16x2 %r172,%r173,%r174;
}
{add.f16x2 %r175,%r169,%r172;
}
ld.global.nc.u32 %r179, [%rd115+-2048];
ld.global.nc.v2.f32 {%f38, %f39}, [%rd114+-4096];
{ cvt.rn.f16.f32 %rs86, %f38;}
{ cvt.rn.f16.f32 %rs87, %f39;}
mov.b32 %r180, {%rs86, %rs87};
{mul.f16x2 %r178,%r179,%r180;
}
{add.f16x2 %r181,%r175,%r178;
}
ld.global.nc.u32 %r185, [%rd115+-1024];
ld.global.nc.v2.f32 {%f40, %f41}, [%rd114+-2048];
{ cvt.rn.f16.f32 %rs88, %f40;}
{ cvt.rn.f16.f32 %rs89, %f41;}
mov.b32 %r186, {%rs88, %rs89};
{mul.f16x2 %r184,%r185,%r186;
}
{add.f16x2 %r187,%r181,%r184;
}
ld.global.nc.u32 %r191, [%rd115];
ld.global.nc.v2.f32 {%f42, %f43}, [%rd114];
{ cvt.rn.f16.f32 %rs90, %f42;}
{ cvt.rn.f16.f32 %rs91, %f43;}
mov.b32 %r192, {%rs90, %rs91};
{mul.f16x2 %r190,%r191,%r192;
}
{add.f16x2 %r193,%r187,%r190;
}
ld.global.nc.u32 %r197, [%rd115+1024];
ld.global.nc.v2.f32 {%f44, %f45}, [%rd114+2048];
{ cvt.rn.f16.f32 %rs92, %f44;}
{ cvt.rn.f16.f32 %rs93, %f45;}
mov.b32 %r198, {%rs92, %rs93};
{mul.f16x2 %r196,%r197,%r198;
}
{add.f16x2 %r199,%r193,%r196;
}
ld.global.nc.u32 %r203, [%rd115+2048];
ld.global.nc.v2.f32 {%f46, %f47}, [%rd114+4096];
{ cvt.rn.f16.f32 %rs94, %f46;}
{ cvt.rn.f16.f32 %rs95, %f47;}
mov.b32 %r204, {%rs94, %rs95};
{mul.f16x2 %r202,%r203,%r204;
}
{add.f16x2 %r205,%r199,%r202;
}
ld.global.nc.u32 %r209, [%rd115+3072];
ld.global.nc.v2.f32 {%f48, %f49}, [%rd114+6144];
{ cvt.rn.f16.f32 %rs96, %f48;}
{ cvt.rn.f16.f32 %rs97, %f49;}
mov.b32 %r210, {%rs96, %rs97};
{mul.f16x2 %r208,%r209,%r210;
}
{add.f16x2 %r211,%r205,%r208;
}
mov.b32 {%rs149, %rs148}, %r211;
add.s32 %r311, %r311, 2048;
add.s32 %r309, %r309, 8;
add.s64 %rd115, %rd115, 8192;
add.s64 %rd114, %rd114, 16384;
setp.ne.s32 %p16, %r309, 0;
@%p16 bra $L__BB86_14;
$L__BB86_15:
setp.eq.s32 %p17, %r14, 0;
mov.u16 %rs151, %rs150;
@%p17 bra $L__BB86_31;
setp.lt.u32 %p18, %r14, 4;
@%p18 bra $L__BB86_18;
mul.wide.u32 %rd89, %r311, 4;
add.s64 %rd90, %rd15, %rd89;
ld.global.nc.u32 %r215, [%rd90];
mul.wide.u32 %rd91, %r311, 8;
add.s64 %rd92, %rd16, %rd91;
ld.global.nc.v2.f32 {%f50, %f51}, [%rd92];
{ cvt.rn.f16.f32 %rs99, %f50;}
{ cvt.rn.f16.f32 %rs100, %f51;}
mov.b32 %r216, {%rs99, %rs100};
{mul.f16x2 %r214,%r215,%r216;
}
mov.b32 %r218, {%rs149, %rs148};
{add.f16x2 %r217,%r218,%r214;
}
ld.global.nc.u32 %r221, [%rd90+1024];
ld.global.nc.v2.f32 {%f52, %f53}, [%rd92+2048];
{ cvt.rn.f16.f32 %rs101, %f52;}
{ cvt.rn.f16.f32 %rs102, %f53;}
mov.b32 %r222, {%rs101, %rs102};
{mul.f16x2 %r220,%r221,%r222;
}
{add.f16x2 %r223,%r217,%r220;
}
ld.global.nc.u32 %r227, [%rd90+2048];
ld.global.nc.v2.f32 {%f54, %f55}, [%rd92+4096];
{ cvt.rn.f16.f32 %rs103, %f54;}
{ cvt.rn.f16.f32 %rs104, %f55;}
mov.b32 %r228, {%rs103, %rs104};
{mul.f16x2 %r226,%r227,%r228;
}
{add.f16x2 %r229,%r223,%r226;
}
ld.global.nc.u32 %r233, [%rd90+3072];
ld.global.nc.v2.f32 {%f56, %f57}, [%rd92+6144];
{ cvt.rn.f16.f32 %rs105, %f56;}
{ cvt.rn.f16.f32 %rs106, %f57;}
mov.b32 %r234, {%rs105, %rs106};
{mul.f16x2 %r232,%r233,%r234;
}
{add.f16x2 %r235,%r229,%r232;
}
mov.b32 {%rs149, %rs148}, %r235;
add.s32 %r311, %r311, 1024;
$L__BB86_18:
and.b32 %r238, %r13, 3;
setp.eq.s32 %p19, %r238, 0;
mov.u16 %rs151, %rs150;
@%p19 bra $L__BB86_31;
setp.eq.s32 %p20, %r238, 1;
@%p20 bra $L__BB86_21;
mul.wide.u32 %rd93, %r311, 4;
add.s64 %rd94, %rd15, %rd93;
ld.global.nc.u32 %r240, [%rd94];
mul.wide.u32 %rd95, %r311, 8;
add.s64 %rd96, %rd16, %rd95;
ld.global.nc.v2.f32 {%f58, %f59}, [%rd96];
{ cvt.rn.f16.f32 %rs108, %f58;}
{ cvt.rn.f16.f32 %rs109, %f59;}
mov.b32 %r241, {%rs108, %rs109};
{mul.f16x2 %r239,%r240,%r241;
}
mov.b32 %r243, {%rs149, %rs148};
{add.f16x2 %r242,%r243,%r239;
}
ld.global.nc.u32 %r246, [%rd94+1024];
ld.global.nc.v2.f32 {%f60, %f61}, [%rd96+2048];
{ cvt.rn.f16.f32 %rs110, %f60;}
{ cvt.rn.f16.f32 %rs111, %f61;}
mov.b32 %r247, {%rs110, %rs111};
{mul.f16x2 %r245,%r246,%r247;
}
{add.f16x2 %r248,%r242,%r245;
}
mov.b32 {%rs149, %rs148}, %r248;
add.s32 %r311, %r311, 512;
$L__BB86_21:
and.b32 %r251, %r12, 256;
setp.ne.s32 %p21, %r251, 0;
mov.u16 %rs151, %rs150;
@%p21 bra $L__BB86_31;
mul.wide.u32 %rd97, %r311, 4;
add.s64 %rd98, %rd15, %rd97;
ld.global.nc.u32 %r253, [%rd98];
mul.wide.u32 %rd99, %r311, 8;
add.s64 %rd100, %rd16, %rd99;
ld.global.nc.v2.f32 {%f62, %f63}, [%rd100];
{ cvt.rn.f16.f32 %rs112, %f62;}
{ cvt.rn.f16.f32 %rs113, %f63;}
mov.b32 %r254, {%rs112, %rs113};
{mul.f16x2 %r252,%r253,%r254;
}
mov.b32 %r256, {%rs149, %rs148};
{add.f16x2 %r255,%r256,%r252;
}
mov.b32 {%rs149, %rs148}, %r255;
mov.u16 %rs151, %rs150;
bra.uni $L__BB86_31;
$L__BB86_23:
not.b32 %r71, %r9;
add.s32 %r25, %r36, %r71;
setp.lt.u32 %p10, %r25, 768;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
@%p10 bra $L__BB86_26;
shr.u32 %r72, %r25, 8;
add.s32 %r73, %r72, 1;
and.b32 %r74, %r73, 33554428;
neg.s32 %r314, %r74;
mul.wide.u32 %rd62, %r9, 4;
add.s64 %rd64, %rd62, %rd60;
add.s64 %rd65, %rd64, 2048;
add.s64 %rd118, %rd2, %rd65;
add.s64 %rd117, %rd10, %rd65;
mul.wide.u32 %rd66, %r9, 8;
add.s64 %rd68, %rd66, %rd61;
add.s64 %rd69, %rd68, %rd1;
add.s64 %rd116, %rd69, 4096;
mov.u32 %r316, %r9;
mov.u16 %rs151, %rs150;
mov.u16 %rs149, %rs150;
mov.u16 %rs148, %rs150;
$L__BB86_25:
.pragma "nounroll";
ld.global.nc.u32 %r76, [%rd118+-2048];
ld.global.u32 %r82, [%rd117+-2048];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd116+-4096];
{ cvt.rn.f16.f32 %rs66, %f20;}
{ cvt.rn.f16.f32 %rs67, %f21;}
mov.b32 %r77, {%rs66, %rs67};
{mul.f16x2 %r75,%r76,%r77;
}
mov.b32 %r79, {%rs149, %rs148};
{add.f16x2 %r78,%r79,%r75;
}
{mul.f16x2 %r81,%r82,%r77;
}
mov.b32 %r85, {%rs151, %rs150};
{add.f16x2 %r84,%r85,%r81;
}
ld.global.nc.u32 %r88, [%rd118+-1024];
ld.global.u32 %r94, [%rd117+-1024];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd116+-2048];
{ cvt.rn.f16.f32 %rs68, %f22;}
{ cvt.rn.f16.f32 %rs69, %f23;}
mov.b32 %r89, {%rs68, %rs69};
{mul.f16x2 %r87,%r88,%r89;
}
{add.f16x2 %r90,%r78,%r87;
}
{mul.f16x2 %r93,%r94,%r89;
}
{add.f16x2 %r96,%r84,%r93;
}
ld.global.nc.u32 %r100, [%rd118];
ld.global.u32 %r106, [%rd117];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd116];
{ cvt.rn.f16.f32 %rs70, %f24;}
{ cvt.rn.f16.f32 %rs71, %f25;}
mov.b32 %r101, {%rs70, %rs71};
{mul.f16x2 %r99,%r100,%r101;
}
{add.f16x2 %r102,%r90,%r99;
}
{mul.f16x2 %r105,%r106,%r101;
}
{add.f16x2 %r108,%r96,%r105;
}
ld.global.nc.u32 %r112, [%rd118+1024];
ld.global.u32 %r118, [%rd117+1024];
ld.global.nc.v2.f32 {%f26, %f27}, [%rd116+2048];
{ cvt.rn.f16.f32 %rs72, %f26;}
{ cvt.rn.f16.f32 %rs73, %f27;}
mov.b32 %r113, {%rs72, %rs73};
{mul.f16x2 %r111,%r112,%r113;
}
{add.f16x2 %r114,%r102,%r111;
}
mov.b32 {%rs149, %rs148}, %r114;
{mul.f16x2 %r117,%r118,%r113;
}
{add.f16x2 %r120,%r108,%r117;
}
mov.b32 {%rs151, %rs150}, %r120;
add.s32 %r316, %r316, 1024;
add.s32 %r314, %r314, 4;
add.s64 %rd118, %rd118, 4096;
add.s64 %rd117, %rd117, 4096;
add.s64 %rd116, %rd116, 8192;
setp.ne.s32 %p11, %r314, 0;
@%p11 bra $L__BB86_25;
$L__BB86_26:
add.s64 %rd32, %rd10, %rd60;
shr.u32 %r124, %r25, 8;
add.s32 %r125, %r124, 1;
and.b32 %r123, %r125, 3;
setp.eq.s32 %p12, %r123, 0;
@%p12 bra $L__BB86_31;
setp.eq.s32 %p13, %r123, 1;
@%p13 bra $L__BB86_29;
mul.wide.u32 %rd71, %r316, 4;
add.s64 %rd72, %rd15, %rd71;
ld.global.nc.u32 %r127, [%rd72];
add.s64 %rd73, %rd32, %rd71;
ld.global.u32 %r133, [%rd73];
mul.wide.u32 %rd74, %r316, 8;
add.s64 %rd75, %rd16, %rd74;
ld.global.nc.v2.f32 {%f28, %f29}, [%rd75];
{ cvt.rn.f16.f32 %rs75, %f28;}
{ cvt.rn.f16.f32 %rs76, %f29;}
mov.b32 %r128, {%rs75, %rs76};
{mul.f16x2 %r126,%r127,%r128;
}
mov.b32 %r130, {%rs149, %rs148};
{add.f16x2 %r129,%r130,%r126;
}
{mul.f16x2 %r132,%r133,%r128;
}
mov.b32 %r136, {%rs151, %rs150};
{add.f16x2 %r135,%r136,%r132;
}
ld.global.nc.u32 %r139, [%rd72+1024];
ld.global.u32 %r145, [%rd73+1024];
ld.global.nc.v2.f32 {%f30, %f31}, [%rd75+2048];
{ cvt.rn.f16.f32 %rs77, %f30;}
{ cvt.rn.f16.f32 %rs78, %f31;}
mov.b32 %r140, {%rs77, %rs78};
{mul.f16x2 %r138,%r139,%r140;
}
{add.f16x2 %r141,%r129,%r138;
}
mov.b32 {%rs149, %rs148}, %r141;
{mul.f16x2 %r144,%r145,%r140;
}
{add.f16x2 %r147,%r135,%r144;
}
mov.b32 {%rs151, %rs150}, %r147;
add.s32 %r316, %r316, 512;
$L__BB86_29:
and.b32 %r150, %r25, 256;
setp.ne.s32 %p14, %r150, 0;
@%p14 bra $L__BB86_31;
mul.wide.u32 %rd76, %r316, 4;
add.s64 %rd77, %rd15, %rd76;
ld.global.nc.u32 %r152, [%rd77];
add.s64 %rd78, %rd32, %rd76;
ld.global.u32 %r158, [%rd78];
mul.wide.u32 %rd79, %r316, 8;
add.s64 %rd80, %rd16, %rd79;
ld.global.nc.v2.f32 {%f32, %f33}, [%rd80];
{ cvt.rn.f16.f32 %rs79, %f32;}
{ cvt.rn.f16.f32 %rs80, %f33;}
mov.b32 %r153, {%rs79, %rs80};
{mul.f16x2 %r151,%r152,%r153;
}
mov.b32 %r155, {%rs149, %rs148};
{add.f16x2 %r154,%r155,%r151;
}
mov.b32 {%rs149, %rs148}, %r154;
{mul.f16x2 %r157,%r158,%r153;
}
mov.b32 %r161, {%rs151, %rs150};
{add.f16x2 %r160,%r161,%r157;
}
mov.b32 {%rs151, %rs150}, %r160;
$L__BB86_31:
setp.eq.s64 %p22, %rd35, 0;
mov.b32 %r258, {%rs149, %rs148};
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f64, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f65, high;}
add.ftz.f32 %f1, %f64, %f65;
mov.f32 %f131, 0f00000000;
@%p22 bra $L__BB86_33;
mov.b32 %r260, {%rs151, %rs150};
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f68, high;}
add.ftz.f32 %f131, %f67, %f68;
$L__BB86_33:
setp.eq.s64 %p23, %rd35, 0;
mov.b32 %r262, %f1;
shfl.sync.bfly.b32	%r263|%p24, %r262, 16, 31, -1;
mov.b32 %f69, %r263;
add.ftz.f32 %f70, %f1, %f69;
mov.b32 %r264, %f70;
shfl.sync.bfly.b32	%r265|%p25, %r264, 8, 31, -1;
mov.b32 %f71, %r265;
add.ftz.f32 %f72, %f70, %f71;
mov.b32 %r266, %f72;
shfl.sync.bfly.b32	%r267|%p26, %r266, 4, 31, -1;
mov.b32 %f73, %r267;
add.ftz.f32 %f74, %f72, %f73;
mov.b32 %r268, %f74;
shfl.sync.bfly.b32	%r269|%p27, %r268, 2, 31, -1;
mov.b32 %f75, %r269;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r270, %f76;
shfl.sync.bfly.b32	%r271|%p28, %r270, 1, 31, -1;
mov.b32 %f77, %r271;
add.ftz.f32 %f136, %f76, %f77;
@%p23 bra $L__BB86_35;
mov.b32 %r272, %f131;
shfl.sync.bfly.b32	%r273|%p29, %r272, 16, 31, -1;
mov.b32 %f78, %r273;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r274, %f79;
shfl.sync.bfly.b32	%r275|%p30, %r274, 8, 31, -1;
mov.b32 %f80, %r275;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r276, %f81;
shfl.sync.bfly.b32	%r277|%p31, %r276, 4, 31, -1;
mov.b32 %f82, %r277;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r278, %f83;
shfl.sync.bfly.b32	%r279|%p32, %r278, 2, 31, -1;
mov.b32 %f84, %r279;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r280, %f85;
shfl.sync.bfly.b32	%r281|%p33, %r280, 1, 31, -1;
mov.b32 %f86, %r281;
add.ftz.f32 %f131, %f85, %f86;
$L__BB86_35:
setp.eq.s64 %p34, %rd35, 0;
shr.u32 %r282, %r9, 3;
and.b32 %r283, %r282, 124;
mov.u32 %r284, data_mmv;
add.s32 %r34, %r284, %r283;
st.shared.f32 [%r34], %f136;
@%p34 bra $L__BB86_37;
st.shared.f32 [%r34+128], %f131;
$L__BB86_37:
setp.gt.u32 %p35, %r9, 31;
bar.sync 0;
@%p35 bra $L__BB86_40;
setp.eq.s64 %p36, %rd35, 0;
ld.shared.f32 %f87, [%r11];
mov.b32 %r285, %f87;
shfl.sync.bfly.b32	%r286|%p37, %r285, 16, 31, -1;
mov.b32 %f88, %r286;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r287, %f89;
shfl.sync.bfly.b32	%r288|%p38, %r287, 8, 31, -1;
mov.b32 %f90, %r288;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r289, %f91;
shfl.sync.bfly.b32	%r290|%p39, %r289, 4, 31, -1;
mov.b32 %f92, %r290;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r291, %f93;
shfl.sync.bfly.b32	%r292|%p40, %r291, 2, 31, -1;
mov.b32 %f94, %r292;
add.ftz.f32 %f95, %f93, %f94;
mov.b32 %r293, %f95;
shfl.sync.bfly.b32	%r294|%p41, %r293, 1, 31, -1;
mov.b32 %f96, %r294;
add.ftz.f32 %f136, %f95, %f96;
@%p36 bra $L__BB86_40;
ld.shared.f32 %f97, [%r11+128];
mov.b32 %r295, %f97;
shfl.sync.bfly.b32	%r296|%p42, %r295, 16, 31, -1;
mov.b32 %f98, %r296;
add.ftz.f32 %f99, %f97, %f98;
mov.b32 %r297, %f99;
shfl.sync.bfly.b32	%r298|%p43, %r297, 8, 31, -1;
mov.b32 %f100, %r298;
add.ftz.f32 %f101, %f99, %f100;
mov.b32 %r299, %f101;
shfl.sync.bfly.b32	%r300|%p44, %r299, 4, 31, -1;
mov.b32 %f102, %r300;
add.ftz.f32 %f103, %f101, %f102;
mov.b32 %r301, %f103;
shfl.sync.bfly.b32	%r302|%p45, %r301, 2, 31, -1;
mov.b32 %f104, %r302;
add.ftz.f32 %f105, %f103, %f104;
mov.b32 %r303, %f105;
shfl.sync.bfly.b32	%r304|%p46, %r303, 1, 31, -1;
mov.b32 %f106, %r304;
add.ftz.f32 %f131, %f105, %f106;
$L__BB86_40:
bar.sync 0;
setp.ne.s32 %p47, %r9, 0;
@%p47 bra $L__BB86_53;
setp.eq.s64 %p48, %rd34, 0;
@%p48 bra $L__BB86_43;
mul.wide.u32 %rd101, %r1, 4;
add.s64 %rd102, %rd112, %rd101;
ld.global.f32 %f107, [%rd102];
add.ftz.f32 %f136, %f136, %f107;
$L__BB86_43:
setp.eq.s64 %p49, %rd35, 0;
@%p49 bra $L__BB86_52;
@%p1 bra $L__BB86_46;
mul.wide.u32 %rd103, %r1, 4;
add.s64 %rd104, %rd113, %rd103;
ld.global.f32 %f108, [%rd104];
add.ftz.f32 %f131, %f131, %f108;
$L__BB86_46:
setp.eq.s32 %p50, %r35, 1;
@%p50 bra $L__BB86_50;
setp.eq.s32 %p51, %r35, 3;
@%p51 bra $L__BB86_51;
setp.ne.s32 %p52, %r35, 2;
@%p52 bra $L__BB86_52;
mul.ftz.f32 %f118, %f131, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f131, %f120;
mul.ftz.f32 %f136, %f136, %f121;
bra.uni $L__BB86_52;
$L__BB86_50:
mul.ftz.f32 %f122, %f131, 0f3F000000;
mul.ftz.f32 %f123, %f131, 0f3F4C422A;
mul.ftz.f32 %f124, %f131, 0f3D372713;
fma.rn.ftz.f32 %f125, %f131, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f123, %f125;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f136, %f136, %f129;
bra.uni $L__BB86_52;
$L__BB86_51:
min.ftz.f32 %f109, %f131, 0f40E00000;
min.ftz.f32 %f110, %f136, 0f40E00000;
max.ftz.f32 %f111, %f110, 0fC0E00000;
mul.ftz.f32 %f112, %f109, 0fBFD9DB23;
mul.ftz.f32 %f113, %f112, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f109, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f136, %f117, %f116;
$L__BB86_52:
cvt.u64.u32 %rd105, %r1;
cvt.s64.s32 %rd106, %r10;
add.s64 %rd107, %rd106, %rd105;
add.s64 %rd108, %rd107, %rd9;
cvta.to.global.u64 %rd109, %rd37;
shl.b64 %rd110, %rd108, 2;
add.s64 %rd111, %rd109, %rd110;
st.global.f32 [%rd111], %f136;
$L__BB86_53:
ret;
}
)PTX"
