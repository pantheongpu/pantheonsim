R"PTX(.version 9.0
.target sm_120
.address_size 64

.extern .shared .align 16 .b8 data_mmv[];

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<16>;
.reg .b16 %rs<76>;
.reg .b32 %r<161>;
.reg .b32 %f<45>;
.reg .b64 %rd<59>;
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r23, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r29, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r35, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi32ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB73_2;
mul.hi.u32 %r38, %r2, %r26;
add.s32 %r39, %r38, %r2;
shr.u32 %r154, %r39, %r27;
mov.u32 %r155, %r2;
bra.uni $L__BB73_3;
$L__BB73_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r154, [%rd20];
rem.s32 %r155, %r2, %r24;
$L__BB73_3:
mov.u32 %r40, %ctaid.z;
mul.hi.u32 %r41, %r40, %r32;
add.s32 %r42, %r41, %r40;
shr.u32 %r43, %r42, %r33;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r43, %r35;
mul.lo.s32 %r44, %r154, %r29;
cvt.s64.s32 %rd22, %r44;
mul.lo.s32 %r45, %r25, %r1;
cvt.s64.s32 %rd23, %r45;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r40;
cvt.s64.s32 %rd25, %r36;
mul.lo.s32 %r46, %r155, %r30;
cvt.s64.s32 %rd26, %r46;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r31, %r2;
mov.f32 %f2, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f2;}
setp.ge.s32 %p2, %r8, %r23;
mov.u16 %rs75, %rs74;
@%p2 bra $L__BB73_15;
not.b32 %r47, %r8;
add.s32 %r10, %r23, %r47;
shr.u32 %r48, %r10, 5;
add.s32 %r11, %r48, 1;
and.b32 %r12, %r11, 7;
setp.lt.u32 %p3, %r10, 224;
mov.u32 %r158, %r8;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB73_7;
and.b32 %r49, %r11, 268435448;
neg.s32 %r156, %r49;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 512;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 1024;
mov.u32 %r158, %r8;
mov.u16 %rs75, %rs74;
$L__BB73_6:
.pragma "nounroll";
ld.global.nc.u32 %r51, [%rd58+-512];
ld.global.nc.v2.f32 {%f3, %f4}, [%rd57+-1024];
{ cvt.rn.f16.f32 %rs28, %f3;}
{ cvt.rn.f16.f32 %rs29, %f4;}
mov.b32 %r52, {%rs28, %rs29};
{mul.f16x2 %r50,%r51,%r52;
}
mov.b32 %r54, {%rs75, %rs74};
{add.f16x2 %r53,%r54,%r50;
}
ld.global.nc.u32 %r57, [%rd58+-384];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-768];
{ cvt.rn.f16.f32 %rs30, %f5;}
{ cvt.rn.f16.f32 %rs31, %f6;}
mov.b32 %r58, {%rs30, %rs31};
{mul.f16x2 %r56,%r57,%r58;
}
{add.f16x2 %r59,%r53,%r56;
}
ld.global.nc.u32 %r63, [%rd58+-256];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-512];
{ cvt.rn.f16.f32 %rs32, %f7;}
{ cvt.rn.f16.f32 %rs33, %f8;}
mov.b32 %r64, {%rs32, %rs33};
{mul.f16x2 %r62,%r63,%r64;
}
{add.f16x2 %r65,%r59,%r62;
}
ld.global.nc.u32 %r69, [%rd58+-128];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-256];
{ cvt.rn.f16.f32 %rs34, %f9;}
{ cvt.rn.f16.f32 %rs35, %f10;}
mov.b32 %r70, {%rs34, %rs35};
{mul.f16x2 %r68,%r69,%r70;
}
{add.f16x2 %r71,%r65,%r68;
}
ld.global.nc.u32 %r75, [%rd58];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f11;}
{ cvt.rn.f16.f32 %rs37, %f12;}
mov.b32 %r76, {%rs36, %rs37};
{mul.f16x2 %r74,%r75,%r76;
}
{add.f16x2 %r77,%r71,%r74;
}
ld.global.nc.u32 %r81, [%rd58+128];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57+256];
{ cvt.rn.f16.f32 %rs38, %f13;}
{ cvt.rn.f16.f32 %rs39, %f14;}
mov.b32 %r82, {%rs38, %rs39};
{mul.f16x2 %r80,%r81,%r82;
}
{add.f16x2 %r83,%r77,%r80;
}
ld.global.nc.u32 %r87, [%rd58+256];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+512];
{ cvt.rn.f16.f32 %rs40, %f15;}
{ cvt.rn.f16.f32 %rs41, %f16;}
mov.b32 %r88, {%rs40, %rs41};
{mul.f16x2 %r86,%r87,%r88;
}
{add.f16x2 %r89,%r83,%r86;
}
ld.global.nc.u32 %r93, [%rd58+384];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+768];
{ cvt.rn.f16.f32 %rs42, %f17;}
{ cvt.rn.f16.f32 %rs43, %f18;}
mov.b32 %r94, {%rs42, %rs43};
{mul.f16x2 %r92,%r93,%r94;
}
{add.f16x2 %r95,%r89,%r92;
}
mov.b32 {%rs75, %rs74}, %r95;
add.s32 %r158, %r158, 256;
add.s32 %r156, %r156, 8;
add.s64 %rd58, %rd58, 1024;
add.s64 %rd57, %rd57, 2048;
setp.ne.s32 %p4, %r156, 0;
@%p4 bra $L__BB73_6;
$L__BB73_7:
setp.eq.s32 %p5, %r12, 0;
@%p5 bra $L__BB73_15;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p6, %r12, 4;
@%p6 bra $L__BB73_10;
mul.wide.u32 %rd37, %r158, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r99, [%rd38];
mul.wide.u32 %rd39, %r158, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f19, %f20}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f19;}
{ cvt.rn.f16.f32 %rs46, %f20;}
mov.b32 %r100, {%rs45, %rs46};
{mul.f16x2 %r98,%r99,%r100;
}
mov.b32 %r102, {%rs75, %rs74};
{add.f16x2 %r101,%r102,%r98;
}
ld.global.nc.u32 %r105, [%rd38+128];
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40+256];
{ cvt.rn.f16.f32 %rs47, %f21;}
{ cvt.rn.f16.f32 %rs48, %f22;}
mov.b32 %r106, {%rs47, %rs48};
{mul.f16x2 %r104,%r105,%r106;
}
{add.f16x2 %r107,%r101,%r104;
}
ld.global.nc.u32 %r111, [%rd38+256];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+512];
{ cvt.rn.f16.f32 %rs49, %f23;}
{ cvt.rn.f16.f32 %rs50, %f24;}
mov.b32 %r112, {%rs49, %rs50};
{mul.f16x2 %r110,%r111,%r112;
}
{add.f16x2 %r113,%r107,%r110;
}
ld.global.nc.u32 %r117, [%rd38+384];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+768];
{ cvt.rn.f16.f32 %rs51, %f25;}
{ cvt.rn.f16.f32 %rs52, %f26;}
mov.b32 %r118, {%rs51, %rs52};
{mul.f16x2 %r116,%r117,%r118;
}
{add.f16x2 %r119,%r113,%r116;
}
mov.b32 {%rs75, %rs74}, %r119;
add.s32 %r158, %r158, 128;
$L__BB73_10:
and.b32 %r122, %r11, 3;
setp.eq.s32 %p7, %r122, 0;
@%p7 bra $L__BB73_15;
setp.eq.s32 %p8, %r122, 1;
@%p8 bra $L__BB73_13;
mul.wide.u32 %rd41, %r158, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r124, [%rd42];
mul.wide.u32 %rd43, %r158, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f27, %f28}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f27;}
{ cvt.rn.f16.f32 %rs55, %f28;}
mov.b32 %r125, {%rs54, %rs55};
{mul.f16x2 %r123,%r124,%r125;
}
mov.b32 %r127, {%rs75, %rs74};
{add.f16x2 %r126,%r127,%r123;
}
ld.global.nc.u32 %r130, [%rd42+128];
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44+256];
{ cvt.rn.f16.f32 %rs56, %f29;}
{ cvt.rn.f16.f32 %rs57, %f30;}
mov.b32 %r131, {%rs56, %rs57};
{mul.f16x2 %r129,%r130,%r131;
}
{add.f16x2 %r132,%r126,%r129;
}
mov.b32 {%rs75, %rs74}, %r132;
add.s32 %r158, %r158, 64;
$L__BB73_13:
and.b32 %r135, %r10, 32;
setp.ne.s32 %p9, %r135, 0;
@%p9 bra $L__BB73_15;
mul.wide.u32 %rd45, %r158, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r137, [%rd46];
mul.wide.u32 %rd47, %r158, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f31, %f32}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f31;}
{ cvt.rn.f16.f32 %rs59, %f32;}
mov.b32 %r138, {%rs58, %rs59};
{mul.f16x2 %r136,%r137,%r138;
}
mov.b32 %r140, {%rs75, %rs74};
{add.f16x2 %r139,%r140,%r136;
}
mov.b32 {%rs75, %rs74}, %r139;
$L__BB73_15:
mov.b32 %r142, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r142;
cvt.f32.f16 %f34, high;}
add.ftz.f32 %f35, %f33, %f34;
mov.b32 %r144, %f35;
shfl.sync.bfly.b32	%r145|%p10, %r144, 16, 31, -1;
mov.b32 %f36, %r145;
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r146, %f37;
shfl.sync.bfly.b32	%r147|%p11, %r146, 8, 31, -1;
mov.b32 %f38, %r147;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r148, %f39;
shfl.sync.bfly.b32	%r149|%p12, %r148, 4, 31, -1;
mov.b32 %f40, %r149;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r150, %f41;
shfl.sync.bfly.b32	%r151|%p13, %r150, 2, 31, -1;
mov.b32 %f42, %r151;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r152, %f43;
shfl.sync.bfly.b32	%r153|%p14, %r152, 1, 31, -1;
mov.b32 %f44, %r153;
add.ftz.f32 %f1, %f43, %f44;
setp.ne.s32 %p15, %r8, 0;
@%p15 bra $L__BB73_17;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r37;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f1;
$L__BB73_17:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<179>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi64ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB75_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r172, %r40, %r28;
mov.u32 %r173, %r2;
bra.uni $L__BB75_3;
$L__BB75_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r172, [%rd20];
rem.s32 %r173, %r2, %r25;
$L__BB75_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r172, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r173, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB75_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB75_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB75_17;
not.b32 %r51, %r8;
add.s32 %r11, %r24, %r51;
shr.u32 %r52, %r11, 6;
add.s32 %r12, %r52, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r11, 448;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB75_9;
and.b32 %r53, %r12, 134217720;
neg.s32 %r174, %r53;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 1024;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 2048;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
$L__BB75_8:
.pragma "nounroll";
ld.global.nc.u32 %r55, [%rd58+-1024];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-2048];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r56, {%rs28, %rs29};
{mul.f16x2 %r54,%r55,%r56;
}
mov.b32 %r58, {%rs75, %rs74};
{add.f16x2 %r57,%r58,%r54;
}
ld.global.nc.u32 %r61, [%rd58+-768];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-1536];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r62, {%rs30, %rs31};
{mul.f16x2 %r60,%r61,%r62;
}
{add.f16x2 %r63,%r57,%r60;
}
ld.global.nc.u32 %r67, [%rd58+-512];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-1024];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r68, {%rs32, %rs33};
{mul.f16x2 %r66,%r67,%r68;
}
{add.f16x2 %r69,%r63,%r66;
}
ld.global.nc.u32 %r73, [%rd58+-256];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-512];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r74, {%rs34, %rs35};
{mul.f16x2 %r72,%r73,%r74;
}
{add.f16x2 %r75,%r69,%r72;
}
ld.global.nc.u32 %r79, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r80, {%rs36, %rs37};
{mul.f16x2 %r78,%r79,%r80;
}
{add.f16x2 %r81,%r75,%r78;
}
ld.global.nc.u32 %r85, [%rd58+256];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+512];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r86, {%rs38, %rs39};
{mul.f16x2 %r84,%r85,%r86;
}
{add.f16x2 %r87,%r81,%r84;
}
ld.global.nc.u32 %r91, [%rd58+512];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+1024];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r92, {%rs40, %rs41};
{mul.f16x2 %r90,%r91,%r92;
}
{add.f16x2 %r93,%r87,%r90;
}
ld.global.nc.u32 %r97, [%rd58+768];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+1536];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r98, {%rs42, %rs43};
{mul.f16x2 %r96,%r97,%r98;
}
{add.f16x2 %r99,%r93,%r96;
}
mov.b32 {%rs75, %rs74}, %r99;
add.s32 %r176, %r176, 512;
add.s32 %r174, %r174, 8;
add.s64 %rd58, %rd58, 2048;
add.s64 %rd57, %rd57, 4096;
setp.ne.s32 %p5, %r174, 0;
@%p5 bra $L__BB75_8;
$L__BB75_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB75_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB75_12;
mul.wide.u32 %rd37, %r176, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r103, [%rd38];
mul.wide.u32 %rd39, %r176, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r104, {%rs45, %rs46};
{mul.f16x2 %r102,%r103,%r104;
}
mov.b32 %r106, {%rs75, %rs74};
{add.f16x2 %r105,%r106,%r102;
}
ld.global.nc.u32 %r109, [%rd38+256];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+512];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r110, {%rs47, %rs48};
{mul.f16x2 %r108,%r109,%r110;
}
{add.f16x2 %r111,%r105,%r108;
}
ld.global.nc.u32 %r115, [%rd38+512];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+1024];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r116, {%rs49, %rs50};
{mul.f16x2 %r114,%r115,%r116;
}
{add.f16x2 %r117,%r111,%r114;
}
ld.global.nc.u32 %r121, [%rd38+768];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+1536];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r122, {%rs51, %rs52};
{mul.f16x2 %r120,%r121,%r122;
}
{add.f16x2 %r123,%r117,%r120;
}
mov.b32 {%rs75, %rs74}, %r123;
add.s32 %r176, %r176, 256;
$L__BB75_12:
and.b32 %r126, %r12, 3;
setp.eq.s32 %p8, %r126, 0;
@%p8 bra $L__BB75_17;
setp.eq.s32 %p9, %r126, 1;
@%p9 bra $L__BB75_15;
mul.wide.u32 %rd41, %r176, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r128, [%rd42];
mul.wide.u32 %rd43, %r176, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r129, {%rs54, %rs55};
{mul.f16x2 %r127,%r128,%r129;
}
mov.b32 %r131, {%rs75, %rs74};
{add.f16x2 %r130,%r131,%r127;
}
ld.global.nc.u32 %r134, [%rd42+256];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+512];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r135, {%rs56, %rs57};
{mul.f16x2 %r133,%r134,%r135;
}
{add.f16x2 %r136,%r130,%r133;
}
mov.b32 {%rs75, %rs74}, %r136;
add.s32 %r176, %r176, 128;
$L__BB75_15:
and.b32 %r139, %r11, 64;
setp.ne.s32 %p10, %r139, 0;
@%p10 bra $L__BB75_17;
mul.wide.u32 %rd45, %r176, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r141, [%rd46];
mul.wide.u32 %rd47, %r176, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r142, {%rs58, %rs59};
{mul.f16x2 %r140,%r141,%r142;
}
mov.b32 %r144, {%rs75, %rs74};
{add.f16x2 %r143,%r144,%r140;
}
mov.b32 {%rs75, %rs74}, %r143;
$L__BB75_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r146, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r148, %f37;
shfl.sync.bfly.b32	%r149|%p12, %r148, 16, 31, -1;
mov.b32 %f38, %r149;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r150, %f39;
shfl.sync.bfly.b32	%r151|%p13, %r150, 8, 31, -1;
mov.b32 %f40, %r151;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r152, %f41;
shfl.sync.bfly.b32	%r153|%p14, %r152, 4, 31, -1;
mov.b32 %f42, %r153;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r154, %f43;
shfl.sync.bfly.b32	%r155|%p15, %r154, 2, 31, -1;
mov.b32 %f44, %r155;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r156, %f45;
shfl.sync.bfly.b32	%r157|%p16, %r156, 1, 31, -1;
mov.b32 %f46, %r157;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r158, %r8, 3;
and.b32 %r159, %r158, 124;
add.s32 %r161, %r49, %r159;
st.shared.f32 [%r161], %f57;
bar.sync 0;
@%p11 bra $L__BB75_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r162, %f47;
shfl.sync.bfly.b32	%r163|%p17, %r162, 16, 31, -1;
mov.b32 %f48, %r163;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r164, %f49;
shfl.sync.bfly.b32	%r165|%p18, %r164, 8, 31, -1;
mov.b32 %f50, %r165;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r166, %f51;
shfl.sync.bfly.b32	%r167|%p19, %r166, 4, 31, -1;
mov.b32 %f52, %r167;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r168, %f53;
shfl.sync.bfly.b32	%r169|%p20, %r168, 2, 31, -1;
mov.b32 %f54, %r169;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r170, %f55;
shfl.sync.bfly.b32	%r171|%p21, %r170, 1, 31, -1;
mov.b32 %f56, %r171;
add.ftz.f32 %f57, %f55, %f56;
$L__BB75_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB75_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB75_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<180>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi96ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB77_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r173, %r40, %r28;
mov.u32 %r174, %r2;
bra.uni $L__BB77_3;
$L__BB77_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r173, [%rd20];
rem.s32 %r174, %r2, %r25;
$L__BB77_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r173, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r174, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB77_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB77_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB77_17;
not.b32 %r51, %r8;
add.s32 %r52, %r24, %r51;
mul.hi.u32 %r53, %r52, -1431655765;
shr.u32 %r11, %r53, 6;
add.s32 %r12, %r11, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r52, 672;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB77_9;
and.b32 %r54, %r12, 134217720;
neg.s32 %r175, %r54;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 1536;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 3072;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
$L__BB77_8:
.pragma "nounroll";
ld.global.nc.u32 %r56, [%rd58+-1536];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-3072];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r57, {%rs28, %rs29};
{mul.f16x2 %r55,%r56,%r57;
}
mov.b32 %r59, {%rs75, %rs74};
{add.f16x2 %r58,%r59,%r55;
}
ld.global.nc.u32 %r62, [%rd58+-1152];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-2304];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r63, {%rs30, %rs31};
{mul.f16x2 %r61,%r62,%r63;
}
{add.f16x2 %r64,%r58,%r61;
}
ld.global.nc.u32 %r68, [%rd58+-768];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-1536];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r69, {%rs32, %rs33};
{mul.f16x2 %r67,%r68,%r69;
}
{add.f16x2 %r70,%r64,%r67;
}
ld.global.nc.u32 %r74, [%rd58+-384];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-768];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r75, {%rs34, %rs35};
{mul.f16x2 %r73,%r74,%r75;
}
{add.f16x2 %r76,%r70,%r73;
}
ld.global.nc.u32 %r80, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r81, {%rs36, %rs37};
{mul.f16x2 %r79,%r80,%r81;
}
{add.f16x2 %r82,%r76,%r79;
}
ld.global.nc.u32 %r86, [%rd58+384];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+768];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r87, {%rs38, %rs39};
{mul.f16x2 %r85,%r86,%r87;
}
{add.f16x2 %r88,%r82,%r85;
}
ld.global.nc.u32 %r92, [%rd58+768];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+1536];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r93, {%rs40, %rs41};
{mul.f16x2 %r91,%r92,%r93;
}
{add.f16x2 %r94,%r88,%r91;
}
ld.global.nc.u32 %r98, [%rd58+1152];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+2304];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r99, {%rs42, %rs43};
{mul.f16x2 %r97,%r98,%r99;
}
{add.f16x2 %r100,%r94,%r97;
}
mov.b32 {%rs75, %rs74}, %r100;
add.s32 %r177, %r177, 768;
add.s32 %r175, %r175, 8;
add.s64 %rd58, %rd58, 3072;
add.s64 %rd57, %rd57, 6144;
setp.ne.s32 %p5, %r175, 0;
@%p5 bra $L__BB77_8;
$L__BB77_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB77_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB77_12;
mul.wide.u32 %rd37, %r177, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r104, [%rd38];
mul.wide.u32 %rd39, %r177, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r105, {%rs45, %rs46};
{mul.f16x2 %r103,%r104,%r105;
}
mov.b32 %r107, {%rs75, %rs74};
{add.f16x2 %r106,%r107,%r103;
}
ld.global.nc.u32 %r110, [%rd38+384];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+768];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r111, {%rs47, %rs48};
{mul.f16x2 %r109,%r110,%r111;
}
{add.f16x2 %r112,%r106,%r109;
}
ld.global.nc.u32 %r116, [%rd38+768];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+1536];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r117, {%rs49, %rs50};
{mul.f16x2 %r115,%r116,%r117;
}
{add.f16x2 %r118,%r112,%r115;
}
ld.global.nc.u32 %r122, [%rd38+1152];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+2304];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r123, {%rs51, %rs52};
{mul.f16x2 %r121,%r122,%r123;
}
{add.f16x2 %r124,%r118,%r121;
}
mov.b32 {%rs75, %rs74}, %r124;
add.s32 %r177, %r177, 384;
$L__BB77_12:
and.b32 %r127, %r12, 3;
setp.eq.s32 %p8, %r127, 0;
@%p8 bra $L__BB77_17;
setp.eq.s32 %p9, %r127, 1;
@%p9 bra $L__BB77_15;
mul.wide.u32 %rd41, %r177, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r129, [%rd42];
mul.wide.u32 %rd43, %r177, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r130, {%rs54, %rs55};
{mul.f16x2 %r128,%r129,%r130;
}
mov.b32 %r132, {%rs75, %rs74};
{add.f16x2 %r131,%r132,%r128;
}
ld.global.nc.u32 %r135, [%rd42+384];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+768];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r136, {%rs56, %rs57};
{mul.f16x2 %r134,%r135,%r136;
}
{add.f16x2 %r137,%r131,%r134;
}
mov.b32 {%rs75, %rs74}, %r137;
add.s32 %r177, %r177, 192;
$L__BB77_15:
and.b32 %r140, %r11, 1;
setp.eq.b32 %p10, %r140, 1;
@%p10 bra $L__BB77_17;
mul.wide.u32 %rd45, %r177, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r142, [%rd46];
mul.wide.u32 %rd47, %r177, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r143, {%rs58, %rs59};
{mul.f16x2 %r141,%r142,%r143;
}
mov.b32 %r145, {%rs75, %rs74};
{add.f16x2 %r144,%r145,%r141;
}
mov.b32 {%rs75, %rs74}, %r144;
$L__BB77_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r147, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r149, %f37;
shfl.sync.bfly.b32	%r150|%p12, %r149, 16, 31, -1;
mov.b32 %f38, %r150;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r151, %f39;
shfl.sync.bfly.b32	%r152|%p13, %r151, 8, 31, -1;
mov.b32 %f40, %r152;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r153, %f41;
shfl.sync.bfly.b32	%r154|%p14, %r153, 4, 31, -1;
mov.b32 %f42, %r154;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r155, %f43;
shfl.sync.bfly.b32	%r156|%p15, %r155, 2, 31, -1;
mov.b32 %f44, %r156;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r157, %f45;
shfl.sync.bfly.b32	%r158|%p16, %r157, 1, 31, -1;
mov.b32 %f46, %r158;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r159, %r8, 3;
and.b32 %r160, %r159, 124;
add.s32 %r162, %r49, %r160;
st.shared.f32 [%r162], %f57;
bar.sync 0;
@%p11 bra $L__BB77_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r163, %f47;
shfl.sync.bfly.b32	%r164|%p17, %r163, 16, 31, -1;
mov.b32 %f48, %r164;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r165, %f49;
shfl.sync.bfly.b32	%r166|%p18, %r165, 8, 31, -1;
mov.b32 %f50, %r166;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r167, %f51;
shfl.sync.bfly.b32	%r168|%p19, %r167, 4, 31, -1;
mov.b32 %f52, %r168;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r169, %f53;
shfl.sync.bfly.b32	%r170|%p20, %r169, 2, 31, -1;
mov.b32 %f54, %r170;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r171, %f55;
shfl.sync.bfly.b32	%r172|%p21, %r171, 1, 31, -1;
mov.b32 %f56, %r172;
add.ftz.f32 %f57, %f55, %f56;
$L__BB77_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB77_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB77_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<179>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB79_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r172, %r40, %r28;
mov.u32 %r173, %r2;
bra.uni $L__BB79_3;
$L__BB79_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r172, [%rd20];
rem.s32 %r173, %r2, %r25;
$L__BB79_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r172, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r173, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB79_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB79_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB79_17;
not.b32 %r51, %r8;
add.s32 %r11, %r24, %r51;
shr.u32 %r52, %r11, 7;
add.s32 %r12, %r52, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r11, 896;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB79_9;
and.b32 %r53, %r12, 67108856;
neg.s32 %r174, %r53;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 2048;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 4096;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
$L__BB79_8:
.pragma "nounroll";
ld.global.nc.u32 %r55, [%rd58+-2048];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-4096];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r56, {%rs28, %rs29};
{mul.f16x2 %r54,%r55,%r56;
}
mov.b32 %r58, {%rs75, %rs74};
{add.f16x2 %r57,%r58,%r54;
}
ld.global.nc.u32 %r61, [%rd58+-1536];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-3072];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r62, {%rs30, %rs31};
{mul.f16x2 %r60,%r61,%r62;
}
{add.f16x2 %r63,%r57,%r60;
}
ld.global.nc.u32 %r67, [%rd58+-1024];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-2048];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r68, {%rs32, %rs33};
{mul.f16x2 %r66,%r67,%r68;
}
{add.f16x2 %r69,%r63,%r66;
}
ld.global.nc.u32 %r73, [%rd58+-512];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-1024];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r74, {%rs34, %rs35};
{mul.f16x2 %r72,%r73,%r74;
}
{add.f16x2 %r75,%r69,%r72;
}
ld.global.nc.u32 %r79, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r80, {%rs36, %rs37};
{mul.f16x2 %r78,%r79,%r80;
}
{add.f16x2 %r81,%r75,%r78;
}
ld.global.nc.u32 %r85, [%rd58+512];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+1024];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r86, {%rs38, %rs39};
{mul.f16x2 %r84,%r85,%r86;
}
{add.f16x2 %r87,%r81,%r84;
}
ld.global.nc.u32 %r91, [%rd58+1024];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+2048];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r92, {%rs40, %rs41};
{mul.f16x2 %r90,%r91,%r92;
}
{add.f16x2 %r93,%r87,%r90;
}
ld.global.nc.u32 %r97, [%rd58+1536];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+3072];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r98, {%rs42, %rs43};
{mul.f16x2 %r96,%r97,%r98;
}
{add.f16x2 %r99,%r93,%r96;
}
mov.b32 {%rs75, %rs74}, %r99;
add.s32 %r176, %r176, 1024;
add.s32 %r174, %r174, 8;
add.s64 %rd58, %rd58, 4096;
add.s64 %rd57, %rd57, 8192;
setp.ne.s32 %p5, %r174, 0;
@%p5 bra $L__BB79_8;
$L__BB79_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB79_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB79_12;
mul.wide.u32 %rd37, %r176, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r103, [%rd38];
mul.wide.u32 %rd39, %r176, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r104, {%rs45, %rs46};
{mul.f16x2 %r102,%r103,%r104;
}
mov.b32 %r106, {%rs75, %rs74};
{add.f16x2 %r105,%r106,%r102;
}
ld.global.nc.u32 %r109, [%rd38+512];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+1024];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r110, {%rs47, %rs48};
{mul.f16x2 %r108,%r109,%r110;
}
{add.f16x2 %r111,%r105,%r108;
}
ld.global.nc.u32 %r115, [%rd38+1024];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+2048];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r116, {%rs49, %rs50};
{mul.f16x2 %r114,%r115,%r116;
}
{add.f16x2 %r117,%r111,%r114;
}
ld.global.nc.u32 %r121, [%rd38+1536];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+3072];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r122, {%rs51, %rs52};
{mul.f16x2 %r120,%r121,%r122;
}
{add.f16x2 %r123,%r117,%r120;
}
mov.b32 {%rs75, %rs74}, %r123;
add.s32 %r176, %r176, 512;
$L__BB79_12:
and.b32 %r126, %r12, 3;
setp.eq.s32 %p8, %r126, 0;
@%p8 bra $L__BB79_17;
setp.eq.s32 %p9, %r126, 1;
@%p9 bra $L__BB79_15;
mul.wide.u32 %rd41, %r176, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r128, [%rd42];
mul.wide.u32 %rd43, %r176, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r129, {%rs54, %rs55};
{mul.f16x2 %r127,%r128,%r129;
}
mov.b32 %r131, {%rs75, %rs74};
{add.f16x2 %r130,%r131,%r127;
}
ld.global.nc.u32 %r134, [%rd42+512];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+1024];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r135, {%rs56, %rs57};
{mul.f16x2 %r133,%r134,%r135;
}
{add.f16x2 %r136,%r130,%r133;
}
mov.b32 {%rs75, %rs74}, %r136;
add.s32 %r176, %r176, 256;
$L__BB79_15:
and.b32 %r139, %r11, 128;
setp.ne.s32 %p10, %r139, 0;
@%p10 bra $L__BB79_17;
mul.wide.u32 %rd45, %r176, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r141, [%rd46];
mul.wide.u32 %rd47, %r176, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r142, {%rs58, %rs59};
{mul.f16x2 %r140,%r141,%r142;
}
mov.b32 %r144, {%rs75, %rs74};
{add.f16x2 %r143,%r144,%r140;
}
mov.b32 {%rs75, %rs74}, %r143;
$L__BB79_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r146, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r148, %f37;
shfl.sync.bfly.b32	%r149|%p12, %r148, 16, 31, -1;
mov.b32 %f38, %r149;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r150, %f39;
shfl.sync.bfly.b32	%r151|%p13, %r150, 8, 31, -1;
mov.b32 %f40, %r151;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r152, %f41;
shfl.sync.bfly.b32	%r153|%p14, %r152, 4, 31, -1;
mov.b32 %f42, %r153;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r154, %f43;
shfl.sync.bfly.b32	%r155|%p15, %r154, 2, 31, -1;
mov.b32 %f44, %r155;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r156, %f45;
shfl.sync.bfly.b32	%r157|%p16, %r156, 1, 31, -1;
mov.b32 %f46, %r157;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r158, %r8, 3;
and.b32 %r159, %r158, 124;
add.s32 %r161, %r49, %r159;
st.shared.f32 [%r161], %f57;
bar.sync 0;
@%p11 bra $L__BB79_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r162, %f47;
shfl.sync.bfly.b32	%r163|%p17, %r162, 16, 31, -1;
mov.b32 %f48, %r163;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r164, %f49;
shfl.sync.bfly.b32	%r165|%p18, %r164, 8, 31, -1;
mov.b32 %f50, %r165;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r166, %f51;
shfl.sync.bfly.b32	%r167|%p19, %r166, 4, 31, -1;
mov.b32 %f52, %r167;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r168, %f53;
shfl.sync.bfly.b32	%r169|%p20, %r168, 2, 31, -1;
mov.b32 %f54, %r169;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r170, %f55;
shfl.sync.bfly.b32	%r171|%p21, %r170, 1, 31, -1;
mov.b32 %f56, %r171;
add.ftz.f32 %f57, %f55, %f56;
$L__BB79_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB79_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB79_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<180>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi160ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB81_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r173, %r40, %r28;
mov.u32 %r174, %r2;
bra.uni $L__BB81_3;
$L__BB81_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r173, [%rd20];
rem.s32 %r174, %r2, %r25;
$L__BB81_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r173, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r174, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB81_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB81_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
)PTX"
R"PTX(setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB81_17;
not.b32 %r51, %r8;
add.s32 %r52, %r24, %r51;
mul.hi.u32 %r53, %r52, -858993459;
shr.u32 %r11, %r53, 7;
add.s32 %r12, %r11, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r52, 1120;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB81_9;
and.b32 %r54, %r12, 67108856;
neg.s32 %r175, %r54;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 2560;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 5120;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
$L__BB81_8:
.pragma "nounroll";
ld.global.nc.u32 %r56, [%rd58+-2560];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-5120];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r57, {%rs28, %rs29};
{mul.f16x2 %r55,%r56,%r57;
}
mov.b32 %r59, {%rs75, %rs74};
{add.f16x2 %r58,%r59,%r55;
}
ld.global.nc.u32 %r62, [%rd58+-1920];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-3840];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r63, {%rs30, %rs31};
{mul.f16x2 %r61,%r62,%r63;
}
{add.f16x2 %r64,%r58,%r61;
}
ld.global.nc.u32 %r68, [%rd58+-1280];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-2560];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r69, {%rs32, %rs33};
{mul.f16x2 %r67,%r68,%r69;
}
{add.f16x2 %r70,%r64,%r67;
}
ld.global.nc.u32 %r74, [%rd58+-640];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-1280];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r75, {%rs34, %rs35};
{mul.f16x2 %r73,%r74,%r75;
}
{add.f16x2 %r76,%r70,%r73;
}
ld.global.nc.u32 %r80, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r81, {%rs36, %rs37};
{mul.f16x2 %r79,%r80,%r81;
}
{add.f16x2 %r82,%r76,%r79;
}
ld.global.nc.u32 %r86, [%rd58+640];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+1280];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r87, {%rs38, %rs39};
{mul.f16x2 %r85,%r86,%r87;
}
{add.f16x2 %r88,%r82,%r85;
}
ld.global.nc.u32 %r92, [%rd58+1280];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+2560];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r93, {%rs40, %rs41};
{mul.f16x2 %r91,%r92,%r93;
}
{add.f16x2 %r94,%r88,%r91;
}
ld.global.nc.u32 %r98, [%rd58+1920];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+3840];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r99, {%rs42, %rs43};
{mul.f16x2 %r97,%r98,%r99;
}
{add.f16x2 %r100,%r94,%r97;
}
mov.b32 {%rs75, %rs74}, %r100;
add.s32 %r177, %r177, 1280;
add.s32 %r175, %r175, 8;
add.s64 %rd58, %rd58, 5120;
add.s64 %rd57, %rd57, 10240;
setp.ne.s32 %p5, %r175, 0;
@%p5 bra $L__BB81_8;
$L__BB81_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB81_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB81_12;
mul.wide.u32 %rd37, %r177, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r104, [%rd38];
mul.wide.u32 %rd39, %r177, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r105, {%rs45, %rs46};
{mul.f16x2 %r103,%r104,%r105;
}
mov.b32 %r107, {%rs75, %rs74};
{add.f16x2 %r106,%r107,%r103;
}
ld.global.nc.u32 %r110, [%rd38+640];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+1280];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r111, {%rs47, %rs48};
{mul.f16x2 %r109,%r110,%r111;
}
{add.f16x2 %r112,%r106,%r109;
}
ld.global.nc.u32 %r116, [%rd38+1280];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+2560];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r117, {%rs49, %rs50};
{mul.f16x2 %r115,%r116,%r117;
}
{add.f16x2 %r118,%r112,%r115;
}
ld.global.nc.u32 %r122, [%rd38+1920];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+3840];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r123, {%rs51, %rs52};
{mul.f16x2 %r121,%r122,%r123;
}
{add.f16x2 %r124,%r118,%r121;
}
mov.b32 {%rs75, %rs74}, %r124;
add.s32 %r177, %r177, 640;
$L__BB81_12:
and.b32 %r127, %r12, 3;
setp.eq.s32 %p8, %r127, 0;
@%p8 bra $L__BB81_17;
setp.eq.s32 %p9, %r127, 1;
@%p9 bra $L__BB81_15;
mul.wide.u32 %rd41, %r177, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r129, [%rd42];
mul.wide.u32 %rd43, %r177, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r130, {%rs54, %rs55};
{mul.f16x2 %r128,%r129,%r130;
}
mov.b32 %r132, {%rs75, %rs74};
{add.f16x2 %r131,%r132,%r128;
}
ld.global.nc.u32 %r135, [%rd42+640];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+1280];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r136, {%rs56, %rs57};
{mul.f16x2 %r134,%r135,%r136;
}
{add.f16x2 %r137,%r131,%r134;
}
mov.b32 {%rs75, %rs74}, %r137;
add.s32 %r177, %r177, 320;
$L__BB81_15:
and.b32 %r140, %r11, 1;
setp.eq.b32 %p10, %r140, 1;
@%p10 bra $L__BB81_17;
mul.wide.u32 %rd45, %r177, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r142, [%rd46];
mul.wide.u32 %rd47, %r177, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r143, {%rs58, %rs59};
{mul.f16x2 %r141,%r142,%r143;
}
mov.b32 %r145, {%rs75, %rs74};
{add.f16x2 %r144,%r145,%r141;
}
mov.b32 {%rs75, %rs74}, %r144;
$L__BB81_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r147, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r149, %f37;
shfl.sync.bfly.b32	%r150|%p12, %r149, 16, 31, -1;
mov.b32 %f38, %r150;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r151, %f39;
shfl.sync.bfly.b32	%r152|%p13, %r151, 8, 31, -1;
mov.b32 %f40, %r152;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r153, %f41;
shfl.sync.bfly.b32	%r154|%p14, %r153, 4, 31, -1;
mov.b32 %f42, %r154;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r155, %f43;
shfl.sync.bfly.b32	%r156|%p15, %r155, 2, 31, -1;
mov.b32 %f44, %r156;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r157, %f45;
shfl.sync.bfly.b32	%r158|%p16, %r157, 1, 31, -1;
mov.b32 %f46, %r158;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r159, %r8, 3;
and.b32 %r160, %r159, 124;
add.s32 %r162, %r49, %r160;
st.shared.f32 [%r162], %f57;
bar.sync 0;
@%p11 bra $L__BB81_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r163, %f47;
shfl.sync.bfly.b32	%r164|%p17, %r163, 16, 31, -1;
mov.b32 %f48, %r164;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r165, %f49;
shfl.sync.bfly.b32	%r166|%p18, %r165, 8, 31, -1;
mov.b32 %f50, %r166;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r167, %f51;
shfl.sync.bfly.b32	%r168|%p19, %r167, 4, 31, -1;
mov.b32 %f52, %r168;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r169, %f53;
shfl.sync.bfly.b32	%r170|%p20, %r169, 2, 31, -1;
mov.b32 %f54, %r170;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r171, %f55;
shfl.sync.bfly.b32	%r172|%p21, %r171, 1, 31, -1;
mov.b32 %f56, %r172;
add.ftz.f32 %f57, %f55, %f56;
$L__BB81_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB81_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB81_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<180>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi192ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB83_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r173, %r40, %r28;
mov.u32 %r174, %r2;
bra.uni $L__BB83_3;
$L__BB83_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r173, [%rd20];
rem.s32 %r174, %r2, %r25;
$L__BB83_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r173, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r174, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB83_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB83_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB83_17;
not.b32 %r51, %r8;
add.s32 %r52, %r24, %r51;
mul.hi.u32 %r53, %r52, -1431655765;
shr.u32 %r11, %r53, 7;
add.s32 %r12, %r11, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r52, 1344;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB83_9;
and.b32 %r54, %r12, 67108856;
neg.s32 %r175, %r54;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 3072;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 6144;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
$L__BB83_8:
.pragma "nounroll";
ld.global.nc.u32 %r56, [%rd58+-3072];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-6144];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r57, {%rs28, %rs29};
{mul.f16x2 %r55,%r56,%r57;
}
mov.b32 %r59, {%rs75, %rs74};
{add.f16x2 %r58,%r59,%r55;
}
ld.global.nc.u32 %r62, [%rd58+-2304];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-4608];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r63, {%rs30, %rs31};
{mul.f16x2 %r61,%r62,%r63;
}
{add.f16x2 %r64,%r58,%r61;
}
ld.global.nc.u32 %r68, [%rd58+-1536];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-3072];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r69, {%rs32, %rs33};
{mul.f16x2 %r67,%r68,%r69;
}
{add.f16x2 %r70,%r64,%r67;
}
ld.global.nc.u32 %r74, [%rd58+-768];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-1536];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r75, {%rs34, %rs35};
{mul.f16x2 %r73,%r74,%r75;
}
{add.f16x2 %r76,%r70,%r73;
}
ld.global.nc.u32 %r80, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r81, {%rs36, %rs37};
{mul.f16x2 %r79,%r80,%r81;
}
{add.f16x2 %r82,%r76,%r79;
}
ld.global.nc.u32 %r86, [%rd58+768];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+1536];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r87, {%rs38, %rs39};
{mul.f16x2 %r85,%r86,%r87;
}
{add.f16x2 %r88,%r82,%r85;
}
ld.global.nc.u32 %r92, [%rd58+1536];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+3072];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r93, {%rs40, %rs41};
{mul.f16x2 %r91,%r92,%r93;
}
{add.f16x2 %r94,%r88,%r91;
}
ld.global.nc.u32 %r98, [%rd58+2304];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+4608];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r99, {%rs42, %rs43};
{mul.f16x2 %r97,%r98,%r99;
}
{add.f16x2 %r100,%r94,%r97;
}
mov.b32 {%rs75, %rs74}, %r100;
add.s32 %r177, %r177, 1536;
add.s32 %r175, %r175, 8;
add.s64 %rd58, %rd58, 6144;
add.s64 %rd57, %rd57, 12288;
setp.ne.s32 %p5, %r175, 0;
@%p5 bra $L__BB83_8;
$L__BB83_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB83_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB83_12;
mul.wide.u32 %rd37, %r177, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r104, [%rd38];
mul.wide.u32 %rd39, %r177, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r105, {%rs45, %rs46};
{mul.f16x2 %r103,%r104,%r105;
}
mov.b32 %r107, {%rs75, %rs74};
{add.f16x2 %r106,%r107,%r103;
}
ld.global.nc.u32 %r110, [%rd38+768];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+1536];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r111, {%rs47, %rs48};
{mul.f16x2 %r109,%r110,%r111;
}
{add.f16x2 %r112,%r106,%r109;
}
ld.global.nc.u32 %r116, [%rd38+1536];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+3072];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r117, {%rs49, %rs50};
{mul.f16x2 %r115,%r116,%r117;
}
{add.f16x2 %r118,%r112,%r115;
}
ld.global.nc.u32 %r122, [%rd38+2304];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+4608];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r123, {%rs51, %rs52};
{mul.f16x2 %r121,%r122,%r123;
}
{add.f16x2 %r124,%r118,%r121;
}
mov.b32 {%rs75, %rs74}, %r124;
add.s32 %r177, %r177, 768;
$L__BB83_12:
and.b32 %r127, %r12, 3;
setp.eq.s32 %p8, %r127, 0;
@%p8 bra $L__BB83_17;
setp.eq.s32 %p9, %r127, 1;
@%p9 bra $L__BB83_15;
mul.wide.u32 %rd41, %r177, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r129, [%rd42];
mul.wide.u32 %rd43, %r177, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r130, {%rs54, %rs55};
{mul.f16x2 %r128,%r129,%r130;
}
mov.b32 %r132, {%rs75, %rs74};
{add.f16x2 %r131,%r132,%r128;
}
ld.global.nc.u32 %r135, [%rd42+768];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+1536];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r136, {%rs56, %rs57};
{mul.f16x2 %r134,%r135,%r136;
}
{add.f16x2 %r137,%r131,%r134;
}
mov.b32 {%rs75, %rs74}, %r137;
add.s32 %r177, %r177, 384;
$L__BB83_15:
and.b32 %r140, %r11, 1;
setp.eq.b32 %p10, %r140, 1;
@%p10 bra $L__BB83_17;
mul.wide.u32 %rd45, %r177, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r142, [%rd46];
mul.wide.u32 %rd47, %r177, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r143, {%rs58, %rs59};
{mul.f16x2 %r141,%r142,%r143;
}
mov.b32 %r145, {%rs75, %rs74};
{add.f16x2 %r144,%r145,%r141;
}
mov.b32 {%rs75, %rs74}, %r144;
$L__BB83_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r147, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r149, %f37;
shfl.sync.bfly.b32	%r150|%p12, %r149, 16, 31, -1;
mov.b32 %f38, %r150;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r151, %f39;
shfl.sync.bfly.b32	%r152|%p13, %r151, 8, 31, -1;
mov.b32 %f40, %r152;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r153, %f41;
shfl.sync.bfly.b32	%r154|%p14, %r153, 4, 31, -1;
mov.b32 %f42, %r154;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r155, %f43;
shfl.sync.bfly.b32	%r156|%p15, %r155, 2, 31, -1;
mov.b32 %f44, %r156;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r157, %f45;
shfl.sync.bfly.b32	%r158|%p16, %r157, 1, 31, -1;
mov.b32 %f46, %r158;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r159, %r8, 3;
and.b32 %r160, %r159, 124;
add.s32 %r162, %r49, %r160;
st.shared.f32 [%r162], %f57;
bar.sync 0;
@%p11 bra $L__BB83_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r163, %f47;
shfl.sync.bfly.b32	%r164|%p17, %r163, 16, 31, -1;
mov.b32 %f48, %r164;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r165, %f49;
shfl.sync.bfly.b32	%r166|%p18, %r165, 8, 31, -1;
mov.b32 %f50, %r166;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r167, %f51;
shfl.sync.bfly.b32	%r168|%p19, %r167, 4, 31, -1;
mov.b32 %f52, %r168;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r169, %f53;
shfl.sync.bfly.b32	%r170|%p20, %r169, 2, 31, -1;
mov.b32 %f54, %r170;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r171, %f55;
shfl.sync.bfly.b32	%r172|%p21, %r171, 1, 31, -1;
mov.b32 %f56, %r172;
add.ftz.f32 %f57, %f55, %f56;
$L__BB83_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB83_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB83_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<180>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB85_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r173, %r40, %r28;
mov.u32 %r174, %r2;
bra.uni $L__BB85_3;
$L__BB85_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r173, [%rd20];
rem.s32 %r174, %r2, %r25;
$L__BB85_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r173, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r174, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB85_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB85_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB85_17;
not.b32 %r51, %r8;
add.s32 %r52, %r24, %r51;
shr.u32 %r53, %r52, 5;
mul.hi.u32 %r11, %r53, 613566757;
add.s32 %r12, %r11, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r52, 1568;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB85_9;
and.b32 %r54, %r12, 67108856;
neg.s32 %r175, %r54;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 3584;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 7168;
mov.u32 %r177, %r8;
mov.u16 %rs75, %rs74;
$L__BB85_8:
.pragma "nounroll";
ld.global.nc.u32 %r56, [%rd58+-3584];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-7168];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r57, {%rs28, %rs29};
{mul.f16x2 %r55,%r56,%r57;
}
mov.b32 %r59, {%rs75, %rs74};
{add.f16x2 %r58,%r59,%r55;
}
ld.global.nc.u32 %r62, [%rd58+-2688];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-5376];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r63, {%rs30, %rs31};
{mul.f16x2 %r61,%r62,%r63;
}
{add.f16x2 %r64,%r58,%r61;
}
ld.global.nc.u32 %r68, [%rd58+-1792];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-3584];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r69, {%rs32, %rs33};
{mul.f16x2 %r67,%r68,%r69;
}
{add.f16x2 %r70,%r64,%r67;
}
ld.global.nc.u32 %r74, [%rd58+-896];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-1792];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r75, {%rs34, %rs35};
{mul.f16x2 %r73,%r74,%r75;
}
{add.f16x2 %r76,%r70,%r73;
}
ld.global.nc.u32 %r80, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r81, {%rs36, %rs37};
{mul.f16x2 %r79,%r80,%r81;
}
{add.f16x2 %r82,%r76,%r79;
}
ld.global.nc.u32 %r86, [%rd58+896];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+1792];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r87, {%rs38, %rs39};
{mul.f16x2 %r85,%r86,%r87;
}
{add.f16x2 %r88,%r82,%r85;
}
ld.global.nc.u32 %r92, [%rd58+1792];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+3584];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r93, {%rs40, %rs41};
{mul.f16x2 %r91,%r92,%r93;
}
{add.f16x2 %r94,%r88,%r91;
}
ld.global.nc.u32 %r98, [%rd58+2688];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+5376];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r99, {%rs42, %rs43};
{mul.f16x2 %r97,%r98,%r99;
}
{add.f16x2 %r100,%r94,%r97;
}
mov.b32 {%rs75, %rs74}, %r100;
add.s32 %r177, %r177, 1792;
add.s32 %r175, %r175, 8;
add.s64 %rd58, %rd58, 7168;
add.s64 %rd57, %rd57, 14336;
setp.ne.s32 %p5, %r175, 0;
@%p5 bra $L__BB85_8;
$L__BB85_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB85_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB85_12;
mul.wide.u32 %rd37, %r177, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r104, [%rd38];
mul.wide.u32 %rd39, %r177, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r105, {%rs45, %rs46};
{mul.f16x2 %r103,%r104,%r105;
}
mov.b32 %r107, {%rs75, %rs74};
{add.f16x2 %r106,%r107,%r103;
}
ld.global.nc.u32 %r110, [%rd38+896];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+1792];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r111, {%rs47, %rs48};
{mul.f16x2 %r109,%r110,%r111;
}
{add.f16x2 %r112,%r106,%r109;
}
ld.global.nc.u32 %r116, [%rd38+1792];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+3584];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r117, {%rs49, %rs50};
{mul.f16x2 %r115,%r116,%r117;
}
{add.f16x2 %r118,%r112,%r115;
}
ld.global.nc.u32 %r122, [%rd38+2688];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+5376];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r123, {%rs51, %rs52};
{mul.f16x2 %r121,%r122,%r123;
}
{add.f16x2 %r124,%r118,%r121;
}
mov.b32 {%rs75, %rs74}, %r124;
add.s32 %r177, %r177, 896;
$L__BB85_12:
and.b32 %r127, %r12, 3;
setp.eq.s32 %p8, %r127, 0;
@%p8 bra $L__BB85_17;
setp.eq.s32 %p9, %r127, 1;
@%p9 bra $L__BB85_15;
mul.wide.u32 %rd41, %r177, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r129, [%rd42];
mul.wide.u32 %rd43, %r177, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r130, {%rs54, %rs55};
{mul.f16x2 %r128,%r129,%r130;
}
mov.b32 %r132, {%rs75, %rs74};
{add.f16x2 %r131,%r132,%r128;
}
ld.global.nc.u32 %r135, [%rd42+896];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+1792];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r136, {%rs56, %rs57};
{mul.f16x2 %r134,%r135,%r136;
}
{add.f16x2 %r137,%r131,%r134;
}
mov.b32 {%rs75, %rs74}, %r137;
add.s32 %r177, %r177, 448;
$L__BB85_15:
and.b32 %r140, %r11, 1;
setp.eq.b32 %p10, %r140, 1;
@%p10 bra $L__BB85_17;
mul.wide.u32 %rd45, %r177, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r142, [%rd46];
mul.wide.u32 %rd47, %r177, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r143, {%rs58, %rs59};
{mul.f16x2 %r141,%r142,%r143;
}
mov.b32 %r145, {%rs75, %rs74};
{add.f16x2 %r144,%r145,%r141;
}
mov.b32 {%rs75, %rs74}, %r144;
$L__BB85_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r147, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r149, %f37;
shfl.sync.bfly.b32	%r150|%p12, %r149, 16, 31, -1;
mov.b32 %f38, %r150;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r151, %f39;
shfl.sync.bfly.b32	%r152|%p13, %r151, 8, 31, -1;
mov.b32 %f40, %r152;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r153, %f41;
shfl.sync.bfly.b32	%r154|%p14, %r153, 4, 31, -1;
mov.b32 %f42, %r154;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r155, %f43;
shfl.sync.bfly.b32	%r156|%p15, %r155, 2, 31, -1;
mov.b32 %f44, %r156;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r157, %f45;
shfl.sync.bfly.b32	%r158|%p16, %r157, 1, 31, -1;
mov.b32 %f46, %r158;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r159, %r8, 3;
and.b32 %r160, %r159, 124;
add.s32 %r162, %r49, %r160;
st.shared.f32 [%r162], %f57;
bar.sync 0;
@%p11 bra $L__BB85_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r163, %f47;
shfl.sync.bfly.b32	%r164|%p17, %r163, 16, 31, -1;
mov.b32 %f48, %r164;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r165, %f49;
shfl.sync.bfly.b32	%r166|%p18, %r165, 8, 31, -1;
mov.b32 %f50, %r166;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r167, %f51;
shfl.sync.bfly.b32	%r168|%p19, %r167, 4, 31, -1;
mov.b32 %f52, %r168;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r169, %f53;
shfl.sync.bfly.b32	%r170|%p20, %r169, 2, 31, -1;
mov.b32 %f54, %r170;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r171, %f55;
shfl.sync.bfly.b32	%r172|%p21, %r171, 1, 31, -1;
mov.b32 %f56, %r172;
add.ftz.f32 %f57, %f55, %f56;
$L__BB85_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB85_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB85_21:
ret;
}

.entry _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii(
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_3[32],
.param .u64 .ptr .align 1 _Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4,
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
.reg .pred %p<23>;
.reg .b16 %rs<76>;
.reg .b32 %r<179>;
.reg .b32 %f<58>;
.reg .b64 %rd<59>;
ld.param.u32 %r34, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14+4];
ld.param.u32 %r33, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_14];
ld.param.u32 %r28, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10+4];
ld.param.u32 %r27, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_10];
ld.param.u64 %rd16, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_0];
ld.param.u64 %rd17, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_1];
ld.param.u64 %rd14, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_2];
ld.param.u64 %rd15, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_4];
ld.param.u32 %r24, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_5];
ld.param.u32 %r25, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_6];
ld.param.u32 %r26, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_7];
ld.param.u32 %r30, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_11];
ld.param.u32 %r31, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_12];
ld.param.u32 %r32, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_13];
ld.param.u32 %r36, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_15];
ld.param.u32 %r37, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_16];
ld.param.u32 %r38, [_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii_param_17];
cvta.to.global.u64 %rd1, %rd17;
cvta.to.global.u64 %rd2, %rd16;
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ctaid.y;
setp.ne.s64 %p1, %rd14, 0;
@%p1 bra $L__BB87_2;
mul.hi.u32 %r39, %r2, %r27;
add.s32 %r40, %r39, %r2;
shr.u32 %r172, %r40, %r28;
mov.u32 %r173, %r2;
bra.uni $L__BB87_3;
$L__BB87_2:
cvta.to.global.u64 %rd18, %rd14;
mul.wide.u32 %rd19, %r2, 4;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.u32 %r172, [%rd20];
rem.s32 %r173, %r2, %r25;
$L__BB87_3:
mov.u32 %r41, %ctaid.z;
mul.hi.u32 %r42, %r41, %r33;
add.s32 %r43, %r42, %r41;
shr.u32 %r44, %r43, %r34;
mov.u32 %r8, %tid.x;
mul.wide.s32 %rd21, %r44, %r36;
mul.lo.s32 %r45, %r172, %r30;
cvt.s64.s32 %rd22, %r45;
mul.lo.s32 %r46, %r26, %r1;
cvt.s64.s32 %rd23, %r46;
add.s64 %rd24, %rd21, %rd23;
add.s64 %rd3, %rd24, %rd22;
cvt.u64.u32 %rd4, %r41;
cvt.s64.s32 %rd25, %r37;
mul.lo.s32 %r47, %r173, %r31;
cvt.s64.s32 %rd26, %r47;
mad.lo.s64 %rd5, %rd25, %rd4, %rd26;
mul.lo.s32 %r9, %r32, %r2;
setp.gt.u32 %p2, %r8, 31;
shl.b32 %r48, %r8, 2;
mov.u32 %r49, data_mmv;
add.s32 %r10, %r49, %r48;
@%p2 bra $L__BB87_5;
mov.b32 %r50, 0;
st.shared.u32 [%r10], %r50;
$L__BB87_5:
bar.sync 0;
mov.f32 %f4, 0f00000000;
{ cvt.rn.f16.f32 %rs74, %f4;}
setp.ge.s32 %p3, %r8, %r24;
mov.u16 %rs75, %rs74;
@%p3 bra $L__BB87_17;
not.b32 %r51, %r8;
add.s32 %r11, %r24, %r51;
shr.u32 %r52, %r11, 8;
add.s32 %r12, %r52, 1;
and.b32 %r13, %r12, 7;
setp.lt.u32 %p4, %r11, 1792;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
@%p4 bra $L__BB87_9;
and.b32 %r53, %r12, 33554424;
neg.s32 %r174, %r53;
mul.wide.u32 %rd27, %r8, 4;
shl.b64 %rd28, %rd3, 1;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd30, %rd29, %rd2;
add.s64 %rd58, %rd30, 4096;
mul.wide.u32 %rd31, %r8, 8;
shl.b64 %rd32, %rd5, 2;
add.s64 %rd33, %rd31, %rd32;
add.s64 %rd34, %rd33, %rd1;
add.s64 %rd57, %rd34, 8192;
mov.u32 %r176, %r8;
mov.u16 %rs75, %rs74;
$L__BB87_8:
.pragma "nounroll";
ld.global.nc.u32 %r55, [%rd58+-4096];
ld.global.nc.v2.f32 {%f5, %f6}, [%rd57+-8192];
{ cvt.rn.f16.f32 %rs28, %f5;}
{ cvt.rn.f16.f32 %rs29, %f6;}
mov.b32 %r56, {%rs28, %rs29};
{mul.f16x2 %r54,%r55,%r56;
}
mov.b32 %r58, {%rs75, %rs74};
{add.f16x2 %r57,%r58,%r54;
}
ld.global.nc.u32 %r61, [%rd58+-3072];
ld.global.nc.v2.f32 {%f7, %f8}, [%rd57+-6144];
{ cvt.rn.f16.f32 %rs30, %f7;}
{ cvt.rn.f16.f32 %rs31, %f8;}
mov.b32 %r62, {%rs30, %rs31};
{mul.f16x2 %r60,%r61,%r62;
}
{add.f16x2 %r63,%r57,%r60;
}
ld.global.nc.u32 %r67, [%rd58+-2048];
ld.global.nc.v2.f32 {%f9, %f10}, [%rd57+-4096];
{ cvt.rn.f16.f32 %rs32, %f9;}
{ cvt.rn.f16.f32 %rs33, %f10;}
mov.b32 %r68, {%rs32, %rs33};
{mul.f16x2 %r66,%r67,%r68;
}
{add.f16x2 %r69,%r63,%r66;
}
ld.global.nc.u32 %r73, [%rd58+-1024];
ld.global.nc.v2.f32 {%f11, %f12}, [%rd57+-2048];
{ cvt.rn.f16.f32 %rs34, %f11;}
{ cvt.rn.f16.f32 %rs35, %f12;}
mov.b32 %r74, {%rs34, %rs35};
{mul.f16x2 %r72,%r73,%r74;
}
{add.f16x2 %r75,%r69,%r72;
}
ld.global.nc.u32 %r79, [%rd58];
ld.global.nc.v2.f32 {%f13, %f14}, [%rd57];
{ cvt.rn.f16.f32 %rs36, %f13;}
{ cvt.rn.f16.f32 %rs37, %f14;}
mov.b32 %r80, {%rs36, %rs37};
{mul.f16x2 %r78,%r79,%r80;
}
{add.f16x2 %r81,%r75,%r78;
}
ld.global.nc.u32 %r85, [%rd58+1024];
ld.global.nc.v2.f32 {%f15, %f16}, [%rd57+2048];
{ cvt.rn.f16.f32 %rs38, %f15;}
{ cvt.rn.f16.f32 %rs39, %f16;}
mov.b32 %r86, {%rs38, %rs39};
{mul.f16x2 %r84,%r85,%r86;
}
{add.f16x2 %r87,%r81,%r84;
}
ld.global.nc.u32 %r91, [%rd58+2048];
ld.global.nc.v2.f32 {%f17, %f18}, [%rd57+4096];
{ cvt.rn.f16.f32 %rs40, %f17;}
{ cvt.rn.f16.f32 %rs41, %f18;}
mov.b32 %r92, {%rs40, %rs41};
{mul.f16x2 %r90,%r91,%r92;
}
{add.f16x2 %r93,%r87,%r90;
}
ld.global.nc.u32 %r97, [%rd58+3072];
ld.global.nc.v2.f32 {%f19, %f20}, [%rd57+6144];
{ cvt.rn.f16.f32 %rs42, %f19;}
{ cvt.rn.f16.f32 %rs43, %f20;}
mov.b32 %r98, {%rs42, %rs43};
{mul.f16x2 %r96,%r97,%r98;
}
{add.f16x2 %r99,%r93,%r96;
}
mov.b32 {%rs75, %rs74}, %r99;
add.s32 %r176, %r176, 2048;
add.s32 %r174, %r174, 8;
add.s64 %rd58, %rd58, 8192;
add.s64 %rd57, %rd57, 16384;
setp.ne.s32 %p5, %r174, 0;
@%p5 bra $L__BB87_8;
$L__BB87_9:
setp.eq.s32 %p6, %r13, 0;
@%p6 bra $L__BB87_17;
shl.b64 %rd35, %rd3, 1;
add.s64 %rd12, %rd2, %rd35;
shl.b64 %rd36, %rd5, 2;
add.s64 %rd13, %rd1, %rd36;
setp.lt.u32 %p7, %r13, 4;
@%p7 bra $L__BB87_12;
mul.wide.u32 %rd37, %r176, 4;
add.s64 %rd38, %rd12, %rd37;
ld.global.nc.u32 %r103, [%rd38];
mul.wide.u32 %rd39, %r176, 8;
add.s64 %rd40, %rd13, %rd39;
ld.global.nc.v2.f32 {%f21, %f22}, [%rd40];
{ cvt.rn.f16.f32 %rs45, %f21;}
{ cvt.rn.f16.f32 %rs46, %f22;}
mov.b32 %r104, {%rs45, %rs46};
{mul.f16x2 %r102,%r103,%r104;
}
mov.b32 %r106, {%rs75, %rs74};
{add.f16x2 %r105,%r106,%r102;
}
ld.global.nc.u32 %r109, [%rd38+1024];
ld.global.nc.v2.f32 {%f23, %f24}, [%rd40+2048];
{ cvt.rn.f16.f32 %rs47, %f23;}
{ cvt.rn.f16.f32 %rs48, %f24;}
mov.b32 %r110, {%rs47, %rs48};
{mul.f16x2 %r108,%r109,%r110;
}
{add.f16x2 %r111,%r105,%r108;
}
ld.global.nc.u32 %r115, [%rd38+2048];
ld.global.nc.v2.f32 {%f25, %f26}, [%rd40+4096];
{ cvt.rn.f16.f32 %rs49, %f25;}
{ cvt.rn.f16.f32 %rs50, %f26;}
mov.b32 %r116, {%rs49, %rs50};
{mul.f16x2 %r114,%r115,%r116;
}
{add.f16x2 %r117,%r111,%r114;
}
ld.global.nc.u32 %r121, [%rd38+3072];
ld.global.nc.v2.f32 {%f27, %f28}, [%rd40+6144];
{ cvt.rn.f16.f32 %rs51, %f27;}
{ cvt.rn.f16.f32 %rs52, %f28;}
mov.b32 %r122, {%rs51, %rs52};
{mul.f16x2 %r120,%r121,%r122;
}
{add.f16x2 %r123,%r117,%r120;
}
mov.b32 {%rs75, %rs74}, %r123;
add.s32 %r176, %r176, 1024;
$L__BB87_12:
and.b32 %r126, %r12, 3;
setp.eq.s32 %p8, %r126, 0;
@%p8 bra $L__BB87_17;
setp.eq.s32 %p9, %r126, 1;
@%p9 bra $L__BB87_15;
mul.wide.u32 %rd41, %r176, 4;
add.s64 %rd42, %rd12, %rd41;
ld.global.nc.u32 %r128, [%rd42];
mul.wide.u32 %rd43, %r176, 8;
add.s64 %rd44, %rd13, %rd43;
ld.global.nc.v2.f32 {%f29, %f30}, [%rd44];
{ cvt.rn.f16.f32 %rs54, %f29;}
{ cvt.rn.f16.f32 %rs55, %f30;}
mov.b32 %r129, {%rs54, %rs55};
{mul.f16x2 %r127,%r128,%r129;
}
mov.b32 %r131, {%rs75, %rs74};
{add.f16x2 %r130,%r131,%r127;
}
ld.global.nc.u32 %r134, [%rd42+1024];
ld.global.nc.v2.f32 {%f31, %f32}, [%rd44+2048];
{ cvt.rn.f16.f32 %rs56, %f31;}
{ cvt.rn.f16.f32 %rs57, %f32;}
mov.b32 %r135, {%rs56, %rs57};
{mul.f16x2 %r133,%r134,%r135;
}
{add.f16x2 %r136,%r130,%r133;
}
mov.b32 {%rs75, %rs74}, %r136;
add.s32 %r176, %r176, 512;
$L__BB87_15:
and.b32 %r139, %r11, 256;
setp.ne.s32 %p10, %r139, 0;
@%p10 bra $L__BB87_17;
mul.wide.u32 %rd45, %r176, 4;
add.s64 %rd46, %rd12, %rd45;
ld.global.nc.u32 %r141, [%rd46];
mul.wide.u32 %rd47, %r176, 8;
add.s64 %rd48, %rd13, %rd47;
ld.global.nc.v2.f32 {%f33, %f34}, [%rd48];
{ cvt.rn.f16.f32 %rs58, %f33;}
{ cvt.rn.f16.f32 %rs59, %f34;}
mov.b32 %r142, {%rs58, %rs59};
{mul.f16x2 %r140,%r141,%r142;
}
mov.b32 %r144, {%rs75, %rs74};
{add.f16x2 %r143,%r144,%r140;
}
mov.b32 {%rs75, %rs74}, %r143;
$L__BB87_17:
setp.gt.u32 %p11, %r8, 31;
mov.b32 %r146, {%rs75, %rs74};
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r146;
cvt.f32.f16 %f36, high;}
add.ftz.f32 %f37, %f35, %f36;
mov.b32 %r148, %f37;
shfl.sync.bfly.b32	%r149|%p12, %r148, 16, 31, -1;
mov.b32 %f38, %r149;
add.ftz.f32 %f39, %f37, %f38;
mov.b32 %r150, %f39;
shfl.sync.bfly.b32	%r151|%p13, %r150, 8, 31, -1;
mov.b32 %f40, %r151;
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r152, %f41;
shfl.sync.bfly.b32	%r153|%p14, %r152, 4, 31, -1;
mov.b32 %f42, %r153;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r154, %f43;
shfl.sync.bfly.b32	%r155|%p15, %r154, 2, 31, -1;
mov.b32 %f44, %r155;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r156, %f45;
shfl.sync.bfly.b32	%r157|%p16, %r156, 1, 31, -1;
mov.b32 %f46, %r157;
add.ftz.f32 %f57, %f45, %f46;
shr.u32 %r158, %r8, 3;
and.b32 %r159, %r158, 124;
add.s32 %r161, %r49, %r159;
st.shared.f32 [%r161], %f57;
bar.sync 0;
@%p11 bra $L__BB87_19;
ld.shared.f32 %f47, [%r10];
mov.b32 %r162, %f47;
shfl.sync.bfly.b32	%r163|%p17, %r162, 16, 31, -1;
mov.b32 %f48, %r163;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r164, %f49;
shfl.sync.bfly.b32	%r165|%p18, %r164, 8, 31, -1;
mov.b32 %f50, %r165;
add.ftz.f32 %f51, %f49, %f50;
mov.b32 %r166, %f51;
shfl.sync.bfly.b32	%r167|%p19, %r166, 4, 31, -1;
mov.b32 %f52, %r167;
add.ftz.f32 %f53, %f51, %f52;
mov.b32 %r168, %f53;
shfl.sync.bfly.b32	%r169|%p20, %r168, 2, 31, -1;
mov.b32 %f54, %r169;
add.ftz.f32 %f55, %f53, %f54;
mov.b32 %r170, %f55;
shfl.sync.bfly.b32	%r171|%p21, %r170, 1, 31, -1;
mov.b32 %f56, %r171;
add.ftz.f32 %f57, %f55, %f56;
$L__BB87_19:
bar.sync 0;
setp.ne.s32 %p22, %r8, 0;
@%p22 bra $L__BB87_21;
cvt.u64.u32 %rd49, %r1;
cvt.s64.s32 %rd50, %r9;
add.s64 %rd51, %rd50, %rd49;
cvt.s64.s32 %rd52, %r38;
mad.lo.s64 %rd53, %rd52, %rd4, %rd51;
cvta.to.global.u64 %rd54, %rd15;
shl.b64 %rd55, %rd53, 2;
add.s64 %rd56, %rd54, %rd55;
st.global.f32 [%rd56], %f57;
$L__BB87_21:
ret;
}
)PTX"
