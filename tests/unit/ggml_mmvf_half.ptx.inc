R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<13>;
.reg .b16 %rs<40>;
.reg .f32 %f<36>;
.reg .b32 %r<122>;
.reg .b64 %rd<65>;
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd18, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r18, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
mov.u32 %r117, %ctaid.y;
setp.eq.s64 %p1, %rd18, 0;
@%p1 bra $L__BB73_2;
cvta.to.global.u64 %rd20, %rd18;
mul.wide.s32 %rd21, %r117, 4;
add.s64 %rd22, %rd20, %rd21;
ld.global.nc.u32 %r116, [%rd22];
rem.s32 %r117, %r117, %r18;
bra.uni $L__BB73_3;
$L__BB73_2:
mul.hi.u32 %r33, %r117, %r21;
add.s32 %r34, %r33, %r117;
shr.u32 %r116, %r34, %r22;
$L__BB73_3:
mov.u32 %r35, %ctaid.z;
mul.hi.u32 %r36, %r35, %r27;
add.s32 %r37, %r36, %r35;
shr.u32 %r38, %r37, %r28;
cvt.s64.s32 %rd1, %r38;
mul.lo.s32 %r39, %r116, %r24;
cvt.s64.s32 %rd2, %r39;
mul.lo.s32 %r40, %r117, %r25;
cvt.s64.s32 %rd3, %r40;
mov.f32 %f3, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f3;}
{ cvt.rn.f16.f32 %rs38, %f3;}
mov.u32 %r41, %tid.x;
setp.ge.s32 %p2, %r41, %r17;
@%p2 bra $L__BB73_10;
not.b32 %r42, %r41;
add.s32 %r43, %r42, %r17;
shr.u32 %r44, %r43, 5;
add.s32 %r45, %r44, 1;
and.b32 %r46, %r45, 3;
setp.eq.s32 %p3, %r46, 0;
mov.u32 %r120, %r41;
@%p3 bra $L__BB73_7;
mov.u32 %r120, %tid.x;
mul.wide.s32 %rd23, %r120, 2;
mul.wide.s32 %rd24, %r35, %r31;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd26, %rd25, %rd3;
cvta.to.global.u64 %rd27, %rd17;
shl.b64 %rd28, %rd26, 2;
add.s64 %rd62, %rd27, %rd28;
cvt.s64.s32 %rd29, %r30;
mul.lo.s64 %rd30, %rd1, %rd29;
add.s64 %rd31, %rd23, %rd30;
add.s64 %rd32, %rd31, %rd2;
mov.u32 %r48, %ctaid.x;
mul.lo.s32 %r49, %r48, %r19;
cvt.s64.s32 %rd33, %r49;
add.s64 %rd34, %rd32, %rd33;
cvta.to.global.u64 %rd35, %rd16;
shl.b64 %rd36, %rd34, 1;
add.s64 %rd61, %rd35, %rd36;
not.b32 %r50, %r120;
add.s32 %r51, %r50, %r17;
shr.u32 %r52, %r51, 5;
add.s32 %r53, %r52, 1;
and.b32 %r119, %r53, 3;
$L__BB73_6:
.pragma "nounroll";
ld.global.nc.u32 %r55, [%rd61];
ld.global.nc.v2.f32 {%f6, %f7}, [%rd62];
{ cvt.rn.f16.f32 %rs21, %f7;}
{ cvt.rn.f16.f32 %rs20, %f6;}
mov.b32 %r56, {%rs20, %rs21};
{mul.f16x2 %r54,%r55,%r56;
}
mov.b32 %r58, {%rs39, %rs38};
{add.f16x2 %r57,%r58,%r54;
}
mov.b32 {%rs39, %rs38}, %r57;
add.s32 %r120, %r120, 32;
add.s64 %rd62, %rd62, 256;
add.s64 %rd61, %rd61, 128;
add.s32 %r119, %r119, -1;
setp.ne.s32 %p4, %r119, 0;
@%p4 bra $L__BB73_6;
$L__BB73_7:
setp.lt.u32 %p5, %r43, 96;
@%p5 bra $L__BB73_10;
mul.wide.s32 %rd37, %r120, 2;
cvt.s64.s32 %rd38, %r30;
mul.lo.s64 %rd39, %rd1, %rd38;
mov.u32 %r63, %ctaid.x;
mul.lo.s32 %r64, %r63, %r19;
cvt.s64.s32 %rd40, %r64;
cvta.to.global.u64 %rd41, %rd16;
add.s64 %rd42, %rd40, %rd2;
add.s64 %rd43, %rd42, %rd39;
add.s64 %rd44, %rd43, %rd37;
shl.b64 %rd45, %rd44, 1;
add.s64 %rd46, %rd41, %rd45;
add.s64 %rd64, %rd46, 256;
mul.wide.s32 %rd47, %r35, %r31;
cvta.to.global.u64 %rd48, %rd17;
add.s64 %rd49, %rd3, %rd47;
add.s64 %rd50, %rd49, %rd37;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd48, %rd51;
add.s64 %rd63, %rd52, 512;
$L__BB73_9:
ld.global.nc.u32 %r67, [%rd64+-256];
ld.global.nc.v2.f32 {%f16, %f17}, [%rd63+-512];
{ cvt.rn.f16.f32 %rs23, %f17;}
{ cvt.rn.f16.f32 %rs22, %f16;}
mov.b32 %r68, {%rs22, %rs23};
{mul.f16x2 %r66,%r67,%r68;
}
mov.b32 %r70, {%rs39, %rs38};
{add.f16x2 %r69,%r70,%r66;
}
ld.global.nc.u32 %r73, [%rd64+-128];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd63+-256];
{ cvt.rn.f16.f32 %rs25, %f19;}
{ cvt.rn.f16.f32 %rs24, %f18;}
mov.b32 %r74, {%rs24, %rs25};
{mul.f16x2 %r72,%r73,%r74;
}
{add.f16x2 %r75,%r69,%r72;
}
ld.global.nc.u32 %r79, [%rd64];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd63];
{ cvt.rn.f16.f32 %rs27, %f21;}
{ cvt.rn.f16.f32 %rs26, %f20;}
mov.b32 %r80, {%rs26, %rs27};
{mul.f16x2 %r78,%r79,%r80;
}
{add.f16x2 %r81,%r75,%r78;
}
ld.global.nc.u32 %r85, [%rd64+128];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd63+256];
{ cvt.rn.f16.f32 %rs29, %f23;}
{ cvt.rn.f16.f32 %rs28, %f22;}
mov.b32 %r86, {%rs28, %rs29};
{mul.f16x2 %r84,%r85,%r86;
}
{add.f16x2 %r87,%r81,%r84;
}
mov.b32 {%rs39, %rs38}, %r87;
add.s64 %rd64, %rd64, 512;
add.s64 %rd63, %rd63, 1024;
add.s32 %r120, %r120, 128;
setp.lt.s32 %p6, %r120, %r17;
@%p6 bra $L__BB73_9;
$L__BB73_10:
mov.u32 %r92, 1;
mov.b32 %r91, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f24, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f25, high;}
add.ftz.f32 %f26, %f24, %f25;
mov.b32 %r93, %f26;
mov.u32 %r94, 31;
mov.u32 %r95, 16;
mov.u32 %r96, -1;
shfl.sync.bfly.b32 %r97|%p7, %r93, %r95, %r94, %r96;
mov.b32 %f27, %r97;
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r98, %f28;
mov.u32 %r99, 8;
shfl.sync.bfly.b32 %r100|%p8, %r98, %r99, %r94, %r96;
mov.b32 %f29, %r100;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r101, %f30;
mov.u32 %r102, 4;
shfl.sync.bfly.b32 %r103|%p9, %r101, %r102, %r94, %r96;
mov.b32 %f31, %r103;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r104, %f32;
mov.u32 %r105, 2;
shfl.sync.bfly.b32 %r106|%p10, %r104, %r105, %r94, %r96;
mov.b32 %f33, %r106;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r107, %f34;
shfl.sync.bfly.b32 %r108|%p11, %r107, %r92, %r94, %r96;
mov.b32 %f35, %r108;
add.ftz.f32 %f1, %f34, %f35;
setp.gt.s32 %p12, %r41, 0;
@%p12 bra $L__BB73_12;
mov.u32 %r111, %ctaid.x;
mad.lo.s32 %r112, %r41, %r20, %r111;
cvt.s64.s32 %rd53, %r112;
mov.u32 %r113, %ctaid.y;
mul.lo.s32 %r114, %r113, %r26;
cvt.s64.s32 %rd54, %r114;
add.s64 %rd55, %rd54, %rd53;
mul.wide.s32 %rd56, %r32, %r35;
add.s64 %rd57, %rd55, %rd56;
cvta.to.global.u64 %rd58, %rd19;
shl.b64 %rd59, %rd57, 2;
add.s64 %rd60, %rd58, %rd59;
st.global.f32 [%rd60], %f1;
$L__BB73_12:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<64>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB75_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB75_3;
$L__BB75_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB75_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB75_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB75_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB75_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
shr.u32 %r48, %r10, 6;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB75_9;
mul.wide.s32 %rd29, %r8, 2;
mul.lo.s64 %rd30, %rd7, %rd8;
add.s64 %rd31, %rd29, %rd30;
add.s64 %rd32, %rd31, %rd9;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd61, %rd1, %rd33;
mul.lo.s64 %rd34, %rd3, %rd4;
add.s64 %rd35, %rd29, %rd34;
add.s64 %rd36, %rd35, %rd5;
add.s64 %rd37, %rd36, %rd6;
shl.b64 %rd38, %rd37, 1;
add.s64 %rd60, %rd2, %rd38;
mov.u32 %r129, %r8;
$L__BB75_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd60];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd61];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 64;
add.s64 %rd61, %rd61, 512;
add.s64 %rd60, %rd60, 256;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB75_8;
$L__BB75_9:
setp.lt.u32 %p6, %r10, 192;
@%p6 bra $L__BB75_12;
mul.wide.s32 %rd39, %r129, 2;
mul.lo.s64 %rd40, %rd3, %rd4;
add.s64 %rd41, %rd6, %rd5;
add.s64 %rd42, %rd41, %rd40;
add.s64 %rd43, %rd42, %rd39;
shl.b64 %rd44, %rd43, 1;
add.s64 %rd45, %rd2, %rd44;
add.s64 %rd63, %rd45, 512;
mul.lo.s64 %rd46, %rd7, %rd8;
add.s64 %rd47, %rd9, %rd46;
add.s64 %rd48, %rd47, %rd39;
shl.b64 %rd49, %rd48, 2;
add.s64 %rd50, %rd1, %rd49;
add.s64 %rd62, %rd50, 1024;
$L__BB75_11:
ld.global.nc.u32 %r57, [%rd63+-512];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd62+-1024];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd63+-256];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd62+-512];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd63];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd62];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd63+256];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd62+512];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd63, %rd63, 1024;
add.s64 %rd62, %rd62, 2048;
add.s32 %r129, %r129, 256;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB75_11;
$L__BB75_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB75_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB75_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB75_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd51, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd52, %r124;
add.s64 %rd53, %rd52, %rd51;
cvt.s64.s32 %rd54, %r34;
mul.lo.s64 %rd55, %rd54, %rd7;
add.s64 %rd56, %rd53, %rd55;
cvta.to.global.u64 %rd57, %rd23;
shl.b64 %rd58, %rd56, 2;
add.s64 %rd59, %rd57, %rd58;
st.global.f32 [%rd59], %f48;
$L__BB75_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<66>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB77_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB77_3;
$L__BB77_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB77_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB77_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB77_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB77_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
mul.wide.u32 %rd29, %r10, -1431655765;
shr.u64 %rd30, %rd29, 38;
cvt.u32.u64 %r48, %rd30;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB77_9;
mul.wide.s32 %rd31, %r8, 2;
mul.lo.s64 %rd32, %rd7, %rd8;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd9;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd63, %rd1, %rd35;
mul.lo.s64 %rd36, %rd3, %rd4;
add.s64 %rd37, %rd31, %rd36;
add.s64 %rd38, %rd37, %rd5;
add.s64 %rd39, %rd38, %rd6;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd62, %rd2, %rd40;
mov.u32 %r129, %r8;
$L__BB77_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd62];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd63];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 96;
add.s64 %rd63, %rd63, 768;
add.s64 %rd62, %rd62, 384;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB77_8;
$L__BB77_9:
setp.lt.u32 %p6, %r10, 288;
@%p6 bra $L__BB77_12;
mul.wide.s32 %rd41, %r129, 2;
mul.lo.s64 %rd42, %rd3, %rd4;
add.s64 %rd43, %rd6, %rd5;
add.s64 %rd44, %rd43, %rd42;
add.s64 %rd45, %rd44, %rd41;
shl.b64 %rd46, %rd45, 1;
add.s64 %rd47, %rd2, %rd46;
add.s64 %rd65, %rd47, 768;
mul.lo.s64 %rd48, %rd7, %rd8;
add.s64 %rd49, %rd9, %rd48;
add.s64 %rd50, %rd49, %rd41;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd64, %rd52, 1536;
$L__BB77_11:
ld.global.nc.u32 %r57, [%rd65+-768];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd64+-1536];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd65+-384];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd64+-768];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd65];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd64];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd65+384];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd64+768];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd65, %rd65, 1536;
add.s64 %rd64, %rd64, 3072;
add.s32 %r129, %r129, 384;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB77_11;
$L__BB77_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB77_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB77_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB77_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd53, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd54, %r124;
add.s64 %rd55, %rd54, %rd53;
cvt.s64.s32 %rd56, %r34;
mul.lo.s64 %rd57, %rd56, %rd7;
add.s64 %rd58, %rd55, %rd57;
cvta.to.global.u64 %rd59, %rd23;
shl.b64 %rd60, %rd58, 2;
add.s64 %rd61, %rd59, %rd60;
st.global.f32 [%rd61], %f48;
$L__BB77_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<64>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB79_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB79_3;
$L__BB79_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB79_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB79_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB79_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB79_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
shr.u32 %r48, %r10, 7;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB79_9;
mul.wide.s32 %rd29, %r8, 2;
mul.lo.s64 %rd30, %rd7, %rd8;
add.s64 %rd31, %rd29, %rd30;
add.s64 %rd32, %rd31, %rd9;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd61, %rd1, %rd33;
mul.lo.s64 %rd34, %rd3, %rd4;
add.s64 %rd35, %rd29, %rd34;
add.s64 %rd36, %rd35, %rd5;
add.s64 %rd37, %rd36, %rd6;
shl.b64 %rd38, %rd37, 1;
add.s64 %rd60, %rd2, %rd38;
mov.u32 %r129, %r8;
$L__BB79_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd60];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd61];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 128;
add.s64 %rd61, %rd61, 1024;
add.s64 %rd60, %rd60, 512;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB79_8;
$L__BB79_9:
setp.lt.u32 %p6, %r10, 384;
@%p6 bra $L__BB79_12;
mul.wide.s32 %rd39, %r129, 2;
mul.lo.s64 %rd40, %rd3, %rd4;
add.s64 %rd41, %rd6, %rd5;
add.s64 %rd42, %rd41, %rd40;
add.s64 %rd43, %rd42, %rd39;
shl.b64 %rd44, %rd43, 1;
add.s64 %rd45, %rd2, %rd44;
add.s64 %rd63, %rd45, 1024;
mul.lo.s64 %rd46, %rd7, %rd8;
add.s64 %rd47, %rd9, %rd46;
add.s64 %rd48, %rd47, %rd39;
shl.b64 %rd49, %rd48, 2;
add.s64 %rd50, %rd1, %rd49;
add.s64 %rd62, %rd50, 2048;
$L__BB79_11:
ld.global.nc.u32 %r57, [%rd63+-1024];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd62+-2048];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd63+-512];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd62+-1024];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd63];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd62];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd63+512];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd62+1024];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd63, %rd63, 2048;
add.s64 %rd62, %rd62, 4096;
add.s32 %r129, %r129, 512;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB79_11;
$L__BB79_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB79_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB79_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB79_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd51, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd52, %r124;
add.s64 %rd53, %rd52, %rd51;
cvt.s64.s32 %rd54, %r34;
mul.lo.s64 %rd55, %rd54, %rd7;
add.s64 %rd56, %rd53, %rd55;
cvta.to.global.u64 %rd57, %rd23;
shl.b64 %rd58, %rd56, 2;
add.s64 %rd59, %rd57, %rd58;
st.global.f32 [%rd59], %f48;
$L__BB79_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<66>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB81_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB81_3;
$L__BB81_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB81_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB81_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB81_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB81_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
mul.wide.u32 %rd29, %r10, -858993459;
shr.u64 %rd30, %rd29, 39;
cvt.u32.u64 %r48, %rd30;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB81_9;
mul.wide.s32 %rd31, %r8, 2;
mul.lo.s64 %rd32, %rd7, %rd8;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd9;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd63, %rd1, %rd35;
mul.lo.s64 %rd36, %rd3, %rd4;
add.s64 %rd37, %rd31, %rd36;
add.s64 %rd38, %rd37, %rd5;
add.s64 %rd39, %rd38, %rd6;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd62, %rd2, %rd40;
mov.u32 %r129, %r8;
$L__BB81_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd62];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd63];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 160;
add.s64 %rd63, %rd63, 1280;
add.s64 %rd62, %rd62, 640;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB81_8;
$L__BB81_9:
setp.lt.u32 %p6, %r10, 480;
@%p6 bra $L__BB81_12;
mul.wide.s32 %rd41, %r129, 2;
mul.lo.s64 %rd42, %rd3, %rd4;
add.s64 %rd43, %rd6, %rd5;
add.s64 %rd44, %rd43, %rd42;
add.s64 %rd45, %rd44, %rd41;
shl.b64 %rd46, %rd45, 1;
add.s64 %rd47, %rd2, %rd46;
add.s64 %rd65, %rd47, 1280;
mul.lo.s64 %rd48, %rd7, %rd8;
add.s64 %rd49, %rd9, %rd48;
add.s64 %rd50, %rd49, %rd41;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd64, %rd52, 2560;
$L__BB81_11:
ld.global.nc.u32 %r57, [%rd65+-1280];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd64+-2560];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd65+-640];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd64+-1280];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd65];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd64];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd65+640];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd64+1280];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd65, %rd65, 2560;
add.s64 %rd64, %rd64, 5120;
add.s32 %r129, %r129, 640;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB81_11;
$L__BB81_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB81_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB81_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB81_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd53, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd54, %r124;
add.s64 %rd55, %rd54, %rd53;
cvt.s64.s32 %rd56, %r34;
mul.lo.s64 %rd57, %rd56, %rd7;
add.s64 %rd58, %rd55, %rd57;
cvta.to.global.u64 %rd59, %rd23;
shl.b64 %rd60, %rd58, 2;
add.s64 %rd61, %rd59, %rd60;
st.global.f32 [%rd61], %f48;
$L__BB81_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<66>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB83_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB83_3;
$L__BB83_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB83_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB83_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB83_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB83_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
mul.wide.u32 %rd29, %r10, -1431655765;
shr.u64 %rd30, %rd29, 39;
cvt.u32.u64 %r48, %rd30;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB83_9;
mul.wide.s32 %rd31, %r8, 2;
mul.lo.s64 %rd32, %rd7, %rd8;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd9;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd63, %rd1, %rd35;
mul.lo.s64 %rd36, %rd3, %rd4;
add.s64 %rd37, %rd31, %rd36;
add.s64 %rd38, %rd37, %rd5;
add.s64 %rd39, %rd38, %rd6;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd62, %rd2, %rd40;
mov.u32 %r129, %r8;
$L__BB83_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd62];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd63];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 192;
add.s64 %rd63, %rd63, 1536;
add.s64 %rd62, %rd62, 768;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB83_8;
$L__BB83_9:
setp.lt.u32 %p6, %r10, 576;
@%p6 bra $L__BB83_12;
mul.wide.s32 %rd41, %r129, 2;
mul.lo.s64 %rd42, %rd3, %rd4;
add.s64 %rd43, %rd6, %rd5;
add.s64 %rd44, %rd43, %rd42;
add.s64 %rd45, %rd44, %rd41;
shl.b64 %rd46, %rd45, 1;
add.s64 %rd47, %rd2, %rd46;
add.s64 %rd65, %rd47, 1536;
mul.lo.s64 %rd48, %rd7, %rd8;
add.s64 %rd49, %rd9, %rd48;
add.s64 %rd50, %rd49, %rd41;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd64, %rd52, 3072;
$L__BB83_11:
ld.global.nc.u32 %r57, [%rd65+-1536];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd64+-3072];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd65+-768];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd64+-1536];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd65];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd64];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd65+768];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd64+1536];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd65, %rd65, 3072;
add.s64 %rd64, %rd64, 6144;
add.s32 %r129, %r129, 768;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB83_11;
$L__BB83_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB83_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB83_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB83_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd53, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd54, %r124;
add.s64 %rd55, %rd54, %rd53;
cvt.s64.s32 %rd56, %r34;
mul.lo.s64 %rd57, %rd56, %rd7;
add.s64 %rd58, %rd55, %rd57;
cvta.to.global.u64 %rd59, %rd23;
shl.b64 %rd60, %rd58, 2;
add.s64 %rd61, %rd59, %rd60;
st.global.f32 [%rd61], %f48;
$L__BB83_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<132>;
.reg .b64 %rd<66>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB85_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r126, [%rd28];
rem.s32 %r127, %r2, %r20;
bra.uni $L__BB85_3;
$L__BB85_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r126, %r36, %r24;
mov.u32 %r127, %r2;
$L__BB85_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r126, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r127, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB85_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB85_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB85_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
shr.u32 %r48, %r10, 5;
mul.wide.u32 %rd29, %r48, 613566757;
shr.u64 %rd30, %rd29, 32;
cvt.u32.u64 %r49, %rd30;
add.s32 %r50, %r49, 1;
and.b32 %r129, %r50, 3;
setp.eq.s32 %p4, %r129, 0;
mov.u32 %r130, %r8;
@%p4 bra $L__BB85_9;
mul.wide.s32 %rd31, %r8, 2;
mul.lo.s64 %rd32, %rd7, %rd8;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd9;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd63, %rd1, %rd35;
mul.lo.s64 %rd36, %rd3, %rd4;
add.s64 %rd37, %rd31, %rd36;
add.s64 %rd38, %rd37, %rd5;
add.s64 %rd39, %rd38, %rd6;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd62, %rd2, %rd40;
mov.u32 %r130, %r8;
$L__BB85_8:
.pragma "nounroll";
ld.global.nc.u32 %r52, [%rd62];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd63];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r53, {%rs20, %rs21};
{mul.f16x2 %r51,%r52,%r53;
}
mov.b32 %r55, {%rs39, %rs38};
{add.f16x2 %r54,%r55,%r51;
}
mov.b32 {%rs39, %rs38}, %r54;
add.s32 %r130, %r130, 224;
add.s64 %rd63, %rd63, 1792;
add.s64 %rd62, %rd62, 896;
add.s32 %r129, %r129, -1;
setp.ne.s32 %p5, %r129, 0;
@%p5 bra $L__BB85_8;
$L__BB85_9:
setp.lt.u32 %p6, %r10, 672;
@%p6 bra $L__BB85_12;
mul.wide.s32 %rd41, %r130, 2;
mul.lo.s64 %rd42, %rd3, %rd4;
add.s64 %rd43, %rd6, %rd5;
add.s64 %rd44, %rd43, %rd42;
add.s64 %rd45, %rd44, %rd41;
shl.b64 %rd46, %rd45, 1;
add.s64 %rd47, %rd2, %rd46;
add.s64 %rd65, %rd47, 1792;
mul.lo.s64 %rd48, %rd7, %rd8;
add.s64 %rd49, %rd9, %rd48;
add.s64 %rd50, %rd49, %rd41;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd64, %rd52, 3584;
$L__BB85_11:
ld.global.nc.u32 %r58, [%rd65+-1792];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd64+-3584];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r59, {%rs22, %rs23};
{mul.f16x2 %r57,%r58,%r59;
}
mov.b32 %r61, {%rs39, %rs38};
{add.f16x2 %r60,%r61,%r57;
}
ld.global.nc.u32 %r64, [%rd65+-896];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd64+-1792];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r65, {%rs24, %rs25};
{mul.f16x2 %r63,%r64,%r65;
}
{add.f16x2 %r66,%r60,%r63;
}
ld.global.nc.u32 %r70, [%rd65];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd64];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r71, {%rs26, %rs27};
{mul.f16x2 %r69,%r70,%r71;
}
{add.f16x2 %r72,%r66,%r69;
}
ld.global.nc.u32 %r76, [%rd65+896];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd64+1792];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r77, {%rs28, %rs29};
{mul.f16x2 %r75,%r76,%r77;
}
{add.f16x2 %r78,%r72,%r75;
}
mov.b32 {%rs39, %rs38}, %r78;
add.s64 %rd65, %rd65, 3584;
add.s64 %rd64, %rd64, 7168;
add.s32 %r130, %r130, 896;
setp.lt.s32 %p7, %r130, %r19;
@%p7 bra $L__BB85_11;
$L__BB85_12:
mov.u32 %r83, 1;
mov.b32 %r82, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r82;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r84, %f28;
mov.u32 %r85, 31;
mov.u32 %r86, 16;
mov.u32 %r87, -1;
shfl.sync.bfly.b32 %r88|%p8, %r84, %r86, %r85, %r87;
mov.b32 %f29, %r88;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r89, %f30;
mov.u32 %r90, 8;
shfl.sync.bfly.b32 %r91|%p9, %r89, %r90, %r85, %r87;
mov.b32 %f31, %r91;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r92, %f32;
mov.u32 %r93, 4;
shfl.sync.bfly.b32 %r94|%p10, %r92, %r93, %r85, %r87;
mov.b32 %f33, %r94;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r95, %f34;
mov.u32 %r96, 2;
shfl.sync.bfly.b32 %r97|%p11, %r95, %r96, %r85, %r87;
mov.b32 %f35, %r97;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r98, %f36;
shfl.sync.bfly.b32 %r99|%p12, %r98, %r83, %r85, %r87;
mov.b32 %f37, %r99;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r100, %r8, 31;
shr.u32 %r101, %r100, 27;
add.s32 %r102, %r8, %r101;
shr.s32 %r103, %r102, 5;
shl.b32 %r104, %r103, 2;
add.s32 %r106, %r45, %r104;
st.shared.f32 [%r106], %f48;
bar.sync 0;
@%p2 bra $L__BB85_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r107, %f38;
shfl.sync.bfly.b32 %r111|%p14, %r107, %r86, %r85, %r87;
mov.b32 %f39, %r111;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r112, %f40;
shfl.sync.bfly.b32 %r114|%p15, %r112, %r90, %r85, %r87;
mov.b32 %f41, %r114;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r115, %f42;
shfl.sync.bfly.b32 %r117|%p16, %r115, %r93, %r85, %r87;
mov.b32 %f43, %r117;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r118, %f44;
shfl.sync.bfly.b32 %r120|%p17, %r118, %r96, %r85, %r87;
mov.b32 %f45, %r120;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r121, %f46;
shfl.sync.bfly.b32 %r123|%p18, %r121, %r83, %r85, %r87;
mov.b32 %f47, %r123;
add.ftz.f32 %f48, %f46, %f47;
$L__BB85_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB85_16;
mad.lo.s32 %r124, %r8, %r22, %r1;
cvt.s64.s32 %rd53, %r124;
mul.lo.s32 %r125, %r2, %r28;
cvt.s64.s32 %rd54, %r125;
add.s64 %rd55, %rd54, %rd53;
cvt.s64.s32 %rd56, %r34;
mul.lo.s64 %rd57, %rd56, %rd7;
add.s64 %rd58, %rd55, %rd57;
cvta.to.global.u64 %rd59, %rd23;
shl.b64 %rd60, %rd58, 2;
add.s64 %rd61, %rd59, %rd60;
st.global.f32 [%rd61], %f48;
$L__BB85_16:
ret;
}
.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_8,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13,
.param .align 4 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14[12],
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16,
.param .u32 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17
)
{
.reg .pred %p<20>;
.reg .b16 %rs<40>;
.reg .f32 %f<49>;
.reg .b32 %r<131>;
.reg .b64 %rd<64>;
ld.param.u64 %rd24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r19, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r20, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r21, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r22, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_9];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
cvta.to.global.u64 %rd1, %rd25;
cvta.to.global.u64 %rd2, %rd24;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.eq.s64 %p1, %rd22, 0;
@%p1 bra $L__BB87_2;
cvta.to.global.u64 %rd26, %rd22;
mul.wide.s32 %rd27, %r2, 4;
add.s64 %rd28, %rd26, %rd27;
ld.global.nc.u32 %r125, [%rd28];
rem.s32 %r126, %r2, %r20;
bra.uni $L__BB87_3;
$L__BB87_2:
mul.hi.u32 %r35, %r2, %r23;
add.s32 %r36, %r35, %r2;
shr.u32 %r125, %r36, %r24;
mov.u32 %r126, %r2;
$L__BB87_3:
mov.u32 %r37, %ctaid.z;
mul.hi.u32 %r38, %r37, %r29;
add.s32 %r39, %r38, %r37;
shr.u32 %r40, %r39, %r30;
cvt.s64.s32 %rd3, %r40;
cvt.s64.s32 %rd4, %r32;
mul.lo.s32 %r41, %r125, %r26;
cvt.s64.s32 %rd5, %r41;
mul.lo.s32 %r42, %r1, %r21;
cvt.s64.s32 %rd6, %r42;
cvt.s64.s32 %rd7, %r37;
cvt.s64.s32 %rd8, %r33;
mul.lo.s32 %r43, %r126, %r27;
cvt.s64.s32 %rd9, %r43;
mov.u32 %r8, %tid.x;
setp.gt.s32 %p2, %r8, 31;
shl.b32 %r44, %r8, 2;
mov.u32 %r45, data_mmv;
add.s32 %r9, %r45, %r44;
@%p2 bra $L__BB87_5;
mov.u32 %r46, 0;
st.shared.u32 [%r9], %r46;
$L__BB87_5:
bar.sync 0;
mov.f32 %f5, 0f00000000;
{ cvt.rn.f16.f32 %rs39, %f5;}
{ cvt.rn.f16.f32 %rs38, %f5;}
setp.ge.s32 %p3, %r8, %r19;
@%p3 bra $L__BB87_12;
not.b32 %r47, %r8;
add.s32 %r10, %r47, %r19;
shr.u32 %r48, %r10, 8;
add.s32 %r49, %r48, 1;
and.b32 %r128, %r49, 3;
setp.eq.s32 %p4, %r128, 0;
mov.u32 %r129, %r8;
@%p4 bra $L__BB87_9;
mul.wide.s32 %rd29, %r8, 2;
mul.lo.s64 %rd30, %rd7, %rd8;
add.s64 %rd31, %rd29, %rd30;
add.s64 %rd32, %rd31, %rd9;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd61, %rd1, %rd33;
mul.lo.s64 %rd34, %rd3, %rd4;
add.s64 %rd35, %rd29, %rd34;
add.s64 %rd36, %rd35, %rd5;
add.s64 %rd37, %rd36, %rd6;
shl.b64 %rd38, %rd37, 1;
add.s64 %rd60, %rd2, %rd38;
mov.u32 %r129, %r8;
$L__BB87_8:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd60];
ld.global.nc.v2.f32 {%f8, %f9}, [%rd61];
{ cvt.rn.f16.f32 %rs21, %f9;}
{ cvt.rn.f16.f32 %rs20, %f8;}
mov.b32 %r52, {%rs20, %rs21};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs39, %rs38};
{add.f16x2 %r53,%r54,%r50;
}
mov.b32 {%rs39, %rs38}, %r53;
add.s32 %r129, %r129, 256;
add.s64 %rd61, %rd61, 2048;
add.s64 %rd60, %rd60, 1024;
add.s32 %r128, %r128, -1;
setp.ne.s32 %p5, %r128, 0;
@%p5 bra $L__BB87_8;
$L__BB87_9:
setp.lt.u32 %p6, %r10, 768;
@%p6 bra $L__BB87_12;
mul.wide.s32 %rd39, %r129, 2;
mul.lo.s64 %rd40, %rd3, %rd4;
add.s64 %rd41, %rd6, %rd5;
add.s64 %rd42, %rd41, %rd40;
add.s64 %rd43, %rd42, %rd39;
shl.b64 %rd44, %rd43, 1;
add.s64 %rd45, %rd2, %rd44;
add.s64 %rd63, %rd45, 2048;
mul.lo.s64 %rd46, %rd7, %rd8;
add.s64 %rd47, %rd9, %rd46;
add.s64 %rd48, %rd47, %rd39;
shl.b64 %rd49, %rd48, 2;
add.s64 %rd50, %rd1, %rd49;
add.s64 %rd62, %rd50, 4096;
$L__BB87_11:
ld.global.nc.u32 %r57, [%rd63+-2048];
ld.global.nc.v2.f32 {%f18, %f19}, [%rd62+-4096];
{ cvt.rn.f16.f32 %rs23, %f19;}
{ cvt.rn.f16.f32 %rs22, %f18;}
mov.b32 %r58, {%rs22, %rs23};
{mul.f16x2 %r56,%r57,%r58;
}
mov.b32 %r60, {%rs39, %rs38};
{add.f16x2 %r59,%r60,%r56;
}
ld.global.nc.u32 %r63, [%rd63+-1024];
ld.global.nc.v2.f32 {%f20, %f21}, [%rd62+-2048];
{ cvt.rn.f16.f32 %rs25, %f21;}
{ cvt.rn.f16.f32 %rs24, %f20;}
mov.b32 %r64, {%rs24, %rs25};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd63];
ld.global.nc.v2.f32 {%f22, %f23}, [%rd62];
{ cvt.rn.f16.f32 %rs27, %f23;}
{ cvt.rn.f16.f32 %rs26, %f22;}
mov.b32 %r70, {%rs26, %rs27};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd63+1024];
ld.global.nc.v2.f32 {%f24, %f25}, [%rd62+2048];
{ cvt.rn.f16.f32 %rs29, %f25;}
{ cvt.rn.f16.f32 %rs28, %f24;}
mov.b32 %r76, {%rs28, %rs29};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
mov.b32 {%rs39, %rs38}, %r77;
add.s64 %rd63, %rd63, 4096;
add.s64 %rd62, %rd62, 8192;
add.s32 %r129, %r129, 1024;
setp.lt.s32 %p7, %r129, %r19;
@%p7 bra $L__BB87_11;
$L__BB87_12:
mov.u32 %r82, 1;
mov.b32 %r81, {%rs39, %rs38};
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f26, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r81;
cvt.f32.f16 %f27, high;}
add.ftz.f32 %f28, %f26, %f27;
mov.b32 %r83, %f28;
mov.u32 %r84, 31;
mov.u32 %r85, 16;
mov.u32 %r86, -1;
shfl.sync.bfly.b32 %r87|%p8, %r83, %r85, %r84, %r86;
mov.b32 %f29, %r87;
add.ftz.f32 %f30, %f28, %f29;
mov.b32 %r88, %f30;
mov.u32 %r89, 8;
shfl.sync.bfly.b32 %r90|%p9, %r88, %r89, %r84, %r86;
mov.b32 %f31, %r90;
add.ftz.f32 %f32, %f30, %f31;
mov.b32 %r91, %f32;
mov.u32 %r92, 4;
shfl.sync.bfly.b32 %r93|%p10, %r91, %r92, %r84, %r86;
mov.b32 %f33, %r93;
add.ftz.f32 %f34, %f32, %f33;
mov.b32 %r94, %f34;
mov.u32 %r95, 2;
shfl.sync.bfly.b32 %r96|%p11, %r94, %r95, %r84, %r86;
mov.b32 %f35, %r96;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r97, %f36;
shfl.sync.bfly.b32 %r98|%p12, %r97, %r82, %r84, %r86;
mov.b32 %f37, %r98;
add.ftz.f32 %f48, %f36, %f37;
shr.s32 %r99, %r8, 31;
shr.u32 %r100, %r99, 27;
add.s32 %r101, %r8, %r100;
shr.s32 %r102, %r101, 5;
shl.b32 %r103, %r102, 2;
add.s32 %r105, %r45, %r103;
st.shared.f32 [%r105], %f48;
bar.sync 0;
@%p2 bra $L__BB87_14;
ld.shared.f32 %f38, [%r9];
mov.b32 %r106, %f38;
shfl.sync.bfly.b32 %r110|%p14, %r106, %r85, %r84, %r86;
mov.b32 %f39, %r110;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r111, %f40;
shfl.sync.bfly.b32 %r113|%p15, %r111, %r89, %r84, %r86;
mov.b32 %f41, %r113;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r114, %f42;
shfl.sync.bfly.b32 %r116|%p16, %r114, %r92, %r84, %r86;
mov.b32 %f43, %r116;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r117, %f44;
shfl.sync.bfly.b32 %r119|%p17, %r117, %r95, %r84, %r86;
mov.b32 %f45, %r119;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r120, %f46;
shfl.sync.bfly.b32 %r122|%p18, %r120, %r82, %r84, %r86;
mov.b32 %f47, %r122;
add.ftz.f32 %f48, %f46, %f47;
$L__BB87_14:
bar.sync 0;
setp.gt.s32 %p19, %r8, 0;
@%p19 bra $L__BB87_16;
mad.lo.s32 %r123, %r8, %r22, %r1;
cvt.s64.s32 %rd51, %r123;
mul.lo.s32 %r124, %r2, %r28;
cvt.s64.s32 %rd52, %r124;
add.s64 %rd53, %rd52, %rd51;
cvt.s64.s32 %rd54, %r34;
mul.lo.s64 %rd55, %rd54, %rd7;
add.s64 %rd56, %rd53, %rd55;
cvta.to.global.u64 %rd57, %rd23;
shl.b64 %rd58, %rd56, 2;
add.s64 %rd59, %rd57, %rd58;
st.global.f32 [%rd59], %f48;
$L__BB87_16:
ret;
}
)PTX"
