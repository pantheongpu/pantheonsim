R"PTX(.version 9.0
.target sm_86
.address_size 64

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<42>;
.reg .b16 %rs<51>;
.reg .f32 %f<154>;
.reg .b32 %r<230>;
.reg .b64 %rd<108>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd30, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r52, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r52, %r2;
setp.ne.s64 %p3, %rd26, 0;
mov.u32 %r53, %nctaid.y;
add.s32 %r54, %r53, -1;
mov.u32 %r55, %ctaid.y;
setp.eq.s32 %p4, %r55, %r54;
and.pred %p1, %p4, %p3;
selp.b32 %r4, 0, %r55, %p1;
mov.u32 %r226, 0;
selp.b64 %rd31, %rd26, %rd30, %p1;
cvta.to.global.u64 %rd106, %rd31;
@%p1 bra $L__BB90_4;
setp.eq.s64 %p5, %rd20, 0;
@%p5 bra $L__BB90_3;
cvta.to.global.u64 %rd32, %rd20;
mul.wide.u32 %rd33, %r4, 4;
add.s64 %rd34, %rd32, %rd33;
ld.global.nc.u32 %r226, [%rd34];
bra.uni $L__BB90_4;
$L__BB90_3:
mul.hi.u32 %r56, %r4, %r39;
add.s32 %r57, %r56, %r4;
shr.u32 %r226, %r57, %r40;
$L__BB90_4:
setp.eq.s64 %p6, %rd20, 0;
mov.u32 %r227, %r4;
@%p6 bra $L__BB90_6;
mul.hi.u32 %r58, %r4, %r35;
add.s32 %r59, %r58, %r4;
shr.u32 %r60, %r59, %r36;
mul.lo.s32 %r61, %r60, %r37;
sub.s32 %r227, %r4, %r61;
$L__BB90_6:
selp.b64 %rd35, %rd27, %rd22, %p1;
cvta.to.global.u64 %rd107, %rd35;
or.b32 %r62, %r2, %r1;
setp.ne.s32 %p7, %r62, 0;
mov.f32 %f146, 0f00000000;
mov.f32 %f137, %f146;
mov.f32 %f138, %f146;
@%p7 bra $L__BB90_11;
setp.eq.s64 %p8, %rd21, 0;
mov.f32 %f137, 0f00000000;
mov.f32 %f138, %f137;
@%p8 bra $L__BB90_9;
cvta.to.global.u64 %rd36, %rd21;
mov.u32 %r63, %ctaid.z;
mul.lo.s32 %r64, %r63, %r50;
cvt.u64.u32 %rd37, %r64;
selp.b32 %r65, %r4, %r226, %p6;
mul.lo.s32 %r66, %r65, %r44;
cvt.u64.u32 %rd38, %r66;
mov.u32 %r67, %ctaid.x;
cvt.s64.s32 %rd39, %r67;
cvt.u64.u32 %rd40, %r2;
add.s64 %rd41, %rd40, %rd39;
add.s64 %rd42, %rd41, %rd37;
add.s64 %rd43, %rd42, %rd38;
shl.b64 %rd44, %rd43, 2;
add.s64 %rd45, %rd36, %rd44;
ld.global.f32 %f138, [%rd45];
$L__BB90_9:
setp.eq.s64 %p10, %rd23, 0;
setp.eq.s64 %p11, %rd22, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB90_11;
cvta.to.global.u64 %rd46, %rd23;
mov.u32 %r69, %ctaid.z;
mul.lo.s32 %r70, %r69, %r50;
cvt.u64.u32 %rd47, %r70;
selp.b32 %r71, %r4, %r226, %p6;
mul.lo.s32 %r72, %r71, %r44;
cvt.u64.u32 %rd48, %r72;
mov.u32 %r73, %ctaid.x;
cvt.s64.s32 %rd49, %r73;
cvt.u64.u32 %rd50, %r2;
add.s64 %rd51, %rd50, %rd49;
add.s64 %rd52, %rd51, %rd47;
add.s64 %rd53, %rd52, %rd48;
shl.b64 %rd54, %rd53, 2;
add.s64 %rd55, %rd46, %rd54;
ld.global.f32 %f137, [%rd55];
$L__BB90_11:
mov.u32 %r75, %ctaid.z;
mul.lo.s32 %r76, %r75, %r49;
cvt.u64.u32 %rd56, %r76;
mul.lo.s32 %r77, %r227, %r43;
cvt.u64.u32 %rd57, %r77;
add.s64 %rd6, %rd57, %rd56;
mul.hi.u32 %r78, %r75, %r45;
add.s32 %r79, %r78, %r75;
shr.u32 %r80, %r79, %r46;
mul.lo.s32 %r10, %r80, %r48;
mul.lo.s32 %r11, %r226, %r42;
shr.u32 %r81, %r34, 5;
shr.s32 %r82, %r3, 31;
shr.u32 %r83, %r82, 30;
add.s32 %r84, %r3, %r83;
shr.s32 %r229, %r84, 2;
setp.ge.s32 %p14, %r229, %r81;
mov.f32 %f149, %f146;
@%p14 bra $L__BB90_23;
and.b32 %r88, %r84, -4;
sub.s32 %r13, %r3, %r88;
not.b32 %r90, %r229;
add.s32 %r14, %r81, %r90;
and.b32 %r91, %r14, 32;
setp.ne.s32 %p15, %r91, 0;
mov.f32 %f149, 0f00000000;
mov.f32 %f146, %f149;
@%p15 bra $L__BB90_16;
cvta.to.global.u64 %rd58, %rd19;
cvt.u64.u32 %rd59, %r229;
add.s64 %rd60, %rd6, %rd59;
mov.u32 %r101, %ctaid.x;
mad.lo.s32 %r102, %r101, %r38, %r11;
add.s32 %r103, %r102, %r10;
add.s32 %r104, %r103, %r229;
cvt.s64.s32 %rd7, %r104;
mul.wide.s32 %rd61, %r104, 34;
add.s64 %rd62, %rd106, %rd61;
shl.b32 %r105, %r13, 2;
mul.wide.s32 %rd63, %r105, 2;
add.s64 %rd64, %rd62, %rd63;
mul.lo.s64 %rd65, %rd60, 36;
add.s64 %rd66, %rd58, %rd65;
add.s64 %rd67, %rd66, 4;
ld.global.nc.u16 %rs12, [%rd64+2];
or.b32 %r106, %r105, 1;
ld.global.nc.u16 %rs13, [%rd64+4];
mov.b32 %r94, {%rs12, %rs13};
shl.b32 %r107, %r13, 1;
mul.wide.s32 %rd68, %r107, 4;
add.s64 %rd69, %rd67, %rd68;
ld.global.nc.u32 %r15, [%rd69];
sub.s32 %r108, %r106, %r107;
ld.global.nc.u16 %rs14, [%rd64+6];
ld.global.nc.u16 %rs15, [%rd64+8];
mov.b32 %r98, {%rs14, %rs15};
mul.wide.s32 %rd70, %r108, 4;
add.s64 %rd71, %rd67, %rd70;
ld.global.nc.u32 %r16, [%rd71];
ld.global.nc.u16 %rs9, [%rd62];
{ cvt.f32.f16 %f51, %rs9;}
ld.global.nc.u32 %r17, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high}, %r17;
mov.b16 %rs10, low;}
{ cvt.f32.f16 %f52, %rs10;}
mov.u32 %r96, 0;
dp4a.s32.s32 %r93, %r94, %r15, %r96;
dp4a.s32.s32 %r97, %r98, %r16, %r93;
mul.ftz.f32 %f54, %f51, %f52;
cvt.rn.f32.s32 %f55, %r97;
fma.rn.ftz.f32 %f149, %f54, %f55, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.s64 %p16, %rd22, 0;
@%p16 bra $L__BB90_15;
mul.lo.s64 %rd72, %rd7, 34;
add.s64 %rd73, %rd107, %rd72;
add.s64 %rd75, %rd73, %rd63;
ld.global.u16 %rs19, [%rd75+2];
ld.global.u16 %rs20, [%rd75+4];
mov.b32 %r111, {%rs19, %rs20};
ld.global.u16 %rs21, [%rd75+6];
ld.global.u16 %rs22, [%rd75+8];
mov.b32 %r115, {%rs21, %rs22};
ld.global.u16 %rs16, [%rd73];
{ cvt.f32.f16 %f56, %rs16;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r17;
mov.b16 %rs17, low;}
{ cvt.f32.f16 %f57, %rs17;}
dp4a.s32.s32 %r110, %r111, %r15, %r96;
dp4a.s32.s32 %r114, %r115, %r16, %r110;
mul.ftz.f32 %f58, %f56, %f57;
cvt.rn.f32.s32 %f59, %r114;
fma.rn.ftz.f32 %f146, %f58, %f59, 0f00000000;
$L__BB90_15:
add.s32 %r229, %r229, 32;
$L__BB90_16:
and.b32 %r119, %r14, -32;
setp.eq.s32 %p17, %r119, 0;
@%p17 bra $L__BB90_23;
shl.b32 %r120, %r13, 2;
or.b32 %r121, %r120, 1;
shl.b32 %r122, %r13, 1;
cvt.s64.s32 %rd8, %r122;
sub.s32 %r123, %r121, %r122;
cvt.s64.s32 %rd9, %r123;
add.s32 %r124, %r229, %r10;
add.s32 %r125, %r124, %r11;
mov.u32 %r126, %ctaid.x;
mad.lo.s32 %r20, %r126, %r38, %r125;
mul.wide.s32 %rd76, %r20, 34;
mul.wide.s32 %rd77, %r120, 2;
add.s64 %rd78, %rd76, %rd77;
add.s64 %rd10, %rd78, 2;
cvta.to.global.u64 %rd11, %rd19;
$L__BB90_18:
cvt.u64.u32 %rd79, %r229;
add.s64 %rd80, %rd6, %rd79;
mul.lo.s64 %rd81, %rd80, 36;
add.s64 %rd82, %rd11, %rd81;
add.s64 %rd83, %rd82, 4;
add.s64 %rd14, %rd106, %rd10;
ld.global.nc.u16 %rs26, [%rd14];
ld.global.nc.u16 %rs27, [%rd14+2];
mov.b32 %r129, {%rs26, %rs27};
shl.b64 %rd84, %rd8, 2;
add.s64 %rd85, %rd83, %rd84;
ld.global.nc.u32 %r22, [%rd85];
ld.global.nc.u16 %rs28, [%rd14+4];
ld.global.nc.u16 %rs29, [%rd14+6];
mov.b32 %r133, {%rs28, %rs29};
shl.b64 %rd86, %rd9, 2;
add.s64 %rd87, %rd83, %rd86;
ld.global.nc.u32 %r23, [%rd87];
add.s64 %rd16, %rd106, %rd76;
ld.global.nc.u16 %rs23, [%rd16];
{ cvt.f32.f16 %f60, %rs23;}
ld.global.nc.u32 %r24, [%rd82];
{.reg .f16 low,high;
mov.b32 {low,high}, %r24;
mov.b16 %rs24, low;}
{ cvt.f32.f16 %f61, %rs24;}
mov.u32 %r131, 0;
dp4a.s32.s32 %r128, %r129, %r22, %r131;
dp4a.s32.s32 %r132, %r133, %r23, %r128;
mul.ftz.f32 %f62, %f60, %f61;
cvt.rn.f32.s32 %f63, %r132;
fma.rn.ftz.f32 %f15, %f62, %f63, %f149;
setp.eq.s64 %p18, %rd22, 0;
@%p18 bra $L__BB90_20;
add.s64 %rd88, %rd107, %rd10;
ld.global.u16 %rs33, [%rd88];
ld.global.u16 %rs34, [%rd88+2];
mov.b32 %r138, {%rs33, %rs34};
ld.global.u16 %rs35, [%rd88+4];
ld.global.u16 %rs36, [%rd88+6];
mov.b32 %r142, {%rs35, %rs36};
add.s64 %rd90, %rd107, %rd76;
ld.global.u16 %rs30, [%rd90];
{ cvt.f32.f16 %f64, %rs30;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r24;
mov.b16 %rs31, low;}
{ cvt.f32.f16 %f65, %rs31;}
dp4a.s32.s32 %r137, %r138, %r22, %r131;
dp4a.s32.s32 %r141, %r142, %r23, %r137;
mul.ftz.f32 %f66, %f64, %f65;
cvt.rn.f32.s32 %f67, %r141;
fma.rn.ftz.f32 %f146, %f66, %f67, %f146;
$L__BB90_20:
add.s32 %r154, %r229, 32;
cvt.u64.u32 %rd91, %r154;
add.s64 %rd92, %rd6, %rd91;
mul.lo.s64 %rd93, %rd92, 36;
add.s64 %rd94, %rd11, %rd93;
add.s64 %rd95, %rd94, 4;
ld.global.nc.u16 %rs40, [%rd14+1088];
ld.global.nc.u16 %rs41, [%rd14+1090];
mov.b32 %r147, {%rs40, %rs41};
add.s64 %rd97, %rd95, %rd84;
ld.global.nc.u32 %r25, [%rd97];
ld.global.nc.u16 %rs42, [%rd14+1092];
ld.global.nc.u16 %rs43, [%rd14+1094];
mov.b32 %r151, {%rs42, %rs43};
add.s64 %rd99, %rd95, %rd86;
ld.global.nc.u32 %r26, [%rd99];
ld.global.nc.u16 %rs37, [%rd16+1088];
{ cvt.f32.f16 %f68, %rs37;}
ld.global.nc.u32 %r27, [%rd94];
{.reg .f16 low,high;
mov.b32 {low,high}, %r27;
mov.b16 %rs38, low;}
{ cvt.f32.f16 %f69, %rs38;}
dp4a.s32.s32 %r146, %r147, %r25, %r131;
dp4a.s32.s32 %r150, %r151, %r26, %r146;
mul.ftz.f32 %f70, %f68, %f69;
cvt.rn.f32.s32 %f71, %r150;
fma.rn.ftz.f32 %f149, %f70, %f71, %f15;
@%p18 bra $L__BB90_22;
add.s64 %rd100, %rd107, %rd10;
ld.global.u16 %rs47, [%rd100+1088];
ld.global.u16 %rs48, [%rd100+1090];
mov.b32 %r157, {%rs47, %rs48};
ld.global.u16 %rs49, [%rd100+1092];
ld.global.u16 %rs50, [%rd100+1094];
mov.b32 %r161, {%rs49, %rs50};
add.s64 %rd101, %rd107, %rd76;
ld.global.u16 %rs44, [%rd101+1088];
{ cvt.f32.f16 %f72, %rs44;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r27;
mov.b16 %rs45, low;}
{ cvt.f32.f16 %f73, %rs45;}
mov.u32 %r159, 0;
dp4a.s32.s32 %r156, %r157, %r25, %r159;
dp4a.s32.s32 %r160, %r161, %r26, %r156;
mul.ftz.f32 %f74, %f72, %f73;
cvt.rn.f32.s32 %f75, %r160;
fma.rn.ftz.f32 %f146, %f74, %f75, %f146;
$L__BB90_22:
add.s64 %rd107, %rd107, 2176;
add.s64 %rd106, %rd106, 2176;
add.s32 %r229, %r229, 64;
setp.lt.s32 %p20, %r229, %r81;
@%p20 bra $L__BB90_18;
$L__BB90_23:
setp.eq.s32 %p21, %r1, 0;
@%p21 bra $L__BB90_26;
setp.eq.s64 %p22, %rd22, 0;
add.s32 %r29, %r1, -1;
shl.b32 %r168, %r1, 7;
mov.u32 %r169, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r170, %r169, %r168;
shl.b32 %r171, %r2, 2;
add.s32 %r172, %r170, %r171;
st.shared.f32 [%r172+-128], %f149;
@%p22 bra $L__BB90_26;
shl.b32 %r174, %r29, 7;
mov.u32 %r175, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r176, %r175, %r174;
add.s32 %r178, %r176, %r171;
st.shared.f32 [%r178], %f146;
$L__BB90_26:
setp.ne.s32 %p23, %r1, 0;
bar.sync 0;
@%p23 bra $L__BB90_45;
setp.ne.s64 %p24, %rd22, 0;
shl.b32 %r181, %r2, 2;
mov.u32 %r182, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r30, %r182, %r181;
ld.shared.f32 %f76, [%r30];
add.ftz.f32 %f23, %f149, %f76;
@%p24 bra $L__BB90_29;
bra.uni $L__BB90_28;
$L__BB90_29:
mov.u32 %r185, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r186, %r185, %r181;
ld.shared.f32 %f80, [%r186];
add.ftz.f32 %f81, %f146, %f80;
ld.shared.f32 %f82, [%r30+128];
add.ftz.f32 %f83, %f23, %f82;
ld.shared.f32 %f84, [%r186+128];
add.ftz.f32 %f85, %f81, %f84;
ld.shared.f32 %f86, [%r30+256];
add.ftz.f32 %f151, %f83, %f86;
ld.shared.f32 %f87, [%r186+256];
add.ftz.f32 %f146, %f85, %f87;
bra.uni $L__BB90_30;
$L__BB90_28:
ld.shared.f32 %f77, [%r30+128];
add.ftz.f32 %f78, %f23, %f77;
ld.shared.f32 %f79, [%r30+256];
add.ftz.f32 %f151, %f78, %f79;
$L__BB90_30:
mov.b32 %r187, %f151;
mov.u32 %r188, 31;
mov.u32 %r189, 16;
mov.u32 %r190, -1;
shfl.sync.bfly.b32 %r191|%p25, %r187, %r189, %r188, %r190;
mov.b32 %f88, %r191;
add.ftz.f32 %f89, %f151, %f88;
mov.b32 %r192, %f89;
mov.u32 %r193, 8;
shfl.sync.bfly.b32 %r194|%p26, %r192, %r193, %r188, %r190;
mov.b32 %f90, %r194;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r195, %f91;
mov.u32 %r196, 4;
shfl.sync.bfly.b32 %r197|%p27, %r195, %r196, %r188, %r190;
mov.b32 %f92, %r197;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r198, %f93;
mov.u32 %r199, 2;
shfl.sync.bfly.b32 %r200|%p28, %r198, %r199, %r188, %r190;
mov.b32 %f94, %r200;
add.ftz.f32 %f29, %f93, %f94;
mov.b32 %r201, %f29;
mov.u32 %r202, 1;
shfl.sync.bfly.b32 %r31|%p2, %r201, %r202, %r188, %r190;
setp.eq.s64 %p29, %rd22, 0;
@%p29 bra $L__BB90_32;
mov.b32 %r203, %f146;
shfl.sync.bfly.b32 %r207|%p30, %r203, %r189, %r188, %r190;
mov.b32 %f95, %r207;
add.ftz.f32 %f96, %f146, %f95;
mov.b32 %r208, %f96;
shfl.sync.bfly.b32 %r210|%p31, %r208, %r193, %r188, %r190;
mov.b32 %f97, %r210;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r211, %f98;
shfl.sync.bfly.b32 %r213|%p32, %r211, %r196, %r188, %r190;
mov.b32 %f99, %r213;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r214, %f100;
shfl.sync.bfly.b32 %r216|%p33, %r214, %r199, %r188, %r190;
mov.b32 %f101, %r216;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r217, %f102;
shfl.sync.bfly.b32 %r219|%p34, %r217, %r202, %r188, %r190;
mov.b32 %f103, %r219;
add.ftz.f32 %f146, %f102, %f103;
$L__BB90_32:
setp.ne.s32 %p35, %r2, 0;
mov.b32 %f104, %r31;
add.ftz.f32 %f32, %f29, %f104;
@%p35 bra $L__BB90_45;
add.ftz.f32 %f153, %f138, %f32;
@%p29 bra $L__BB90_44;
add.ftz.f32 %f34, %f137, %f146;
setp.gt.s32 %p37, %r32, 2;
@%p37 bra $L__BB90_38;
setp.eq.s32 %p40, %r32, 1;
@%p40 bra $L__BB90_42;
setp.eq.s32 %p41, %r32, 2;
@%p41 bra $L__BB90_37;
bra.uni $L__BB90_43;
$L__BB90_37:
mul.ftz.f32 %f124, %f34, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f125, %f124;
add.ftz.f32 %f126, %f125, 0f3F800000;
div.approx.ftz.f32 %f127, %f34, %f126;
mul.ftz.f32 %f153, %f153, %f127;
bra.uni $L__BB90_44;
$L__BB90_38:
setp.eq.s32 %p38, %r32, 3;
@%p38 bra $L__BB90_41;
setp.ne.s32 %p39, %r32, 6;
@%p39 bra $L__BB90_43;
min.ftz.f32 %f105, %f34, %f41;
neg.ftz.f32 %f106, %f41;
min.ftz.f32 %f107, %f153, %f41;
max.ftz.f32 %f108, %f107, %f106;
mul.ftz.f32 %f109, %f105, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f110, %f109;
add.ftz.f32 %f111, %f110, 0f3F800000;
div.approx.ftz.f32 %f112, %f105, %f111;
mul.ftz.f32 %f153, %f108, %f112;
bra.uni $L__BB90_44;
$L__BB90_42:
mul.ftz.f32 %f128, %f34, 0f3F000000;
mul.ftz.f32 %f129, %f34, 0f3D372713;
fma.rn.ftz.f32 %f130, %f34, %f129, 0f3F800000;
mul.ftz.f32 %f131, %f34, 0f3F4C422A;
mul.ftz.f32 %f132, %f131, %f130;
tanh.approx.f32 %f133, %f132;
add.ftz.f32 %f134, %f133, 0f3F800000;
mul.ftz.f32 %f135, %f128, %f134;
mul.ftz.f32 %f153, %f153, %f135;
bra.uni $L__BB90_44;
$L__BB90_41:
mov.f32 %f113, 0f40E00000;
min.ftz.f32 %f114, %f34, %f113;
min.ftz.f32 %f115, %f153, %f113;
mov.f32 %f116, 0fC0E00000;
max.ftz.f32 %f117, %f115, %f116;
mul.ftz.f32 %f118, %f114, 0f3FD9DB23;
mul.ftz.f32 %f119, %f118, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f120, %f119;
add.ftz.f32 %f121, %f120, 0f3F800000;
div.approx.ftz.f32 %f122, %f114, %f121;
add.ftz.f32 %f123, %f117, 0f3F800000;
mul.ftz.f32 %f153, %f123, %f122;
bra.uni $L__BB90_44;
$L__BB90_43:
mul.ftz.f32 %f153, %f153, %f34;
$L__BB90_44:
mov.u32 %r223, %ctaid.x;
mad.lo.s32 %r224, %r4, %r44, %r223;
mad.lo.s32 %r225, %r75, %r50, %r224;
selp.b64 %rd102, %rd28, %rd29, %p1;
cvta.to.global.u64 %rd103, %rd102;
mul.wide.u32 %rd104, %r225, 4;
add.s64 %rd105, %rd103, %rd104;
st.global.f32 [%rd105], %f153;
$L__BB90_45:
ret;
}
.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .f32 %f<56>;
.reg .b32 %r<163>;
.reg .b64 %rd<75>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd18;
cvta.to.global.u64 %rd74, %rd17;
mov.u32 %r1, %tid.y;
shl.b32 %r47, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r47, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r30, 5;
mov.u32 %r158, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB91_2;
cvta.to.global.u64 %rd19, %rd15;
mul.wide.u32 %rd20, %r158, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.u32 %r157, [%rd21];
mul.hi.u32 %r48, %r158, %r31;
add.s32 %r49, %r48, %r158;
shr.u32 %r50, %r49, %r32;
mul.lo.s32 %r51, %r50, %r33;
sub.s32 %r158, %r158, %r51;
bra.uni $L__BB91_3;
$L__BB91_2:
mul.hi.u32 %r52, %r158, %r35;
add.s32 %r53, %r52, %r158;
shr.u32 %r157, %r53, %r36;
$L__BB91_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r54, %r12, %r41;
add.s32 %r55, %r54, %r12;
shr.u32 %r56, %r55, %r42;
mul.lo.s32 %r57, %r12, %r45;
cvt.u64.u32 %rd22, %r57;
mul.lo.s32 %r58, %r158, %r39;
cvt.u64.u32 %rd23, %r58;
add.s64 %rd3, %rd23, %rd22;
mul.lo.s32 %r13, %r56, %r44;
mul.lo.s32 %r14, %r157, %r38;
mul.lo.s32 %r15, %r4, %r34;
shr.s32 %r59, %r3, 31;
shr.u32 %r60, %r59, 30;
add.s32 %r61, %r3, %r60;
shr.s32 %r161, %r61, 2;
setp.ge.s32 %p2, %r161, %r5;
mov.f32 %f55, 0f00000000;
@%p2 bra $L__BB91_10;
and.b32 %r65, %r61, -4;
sub.s32 %r17, %r3, %r65;
shl.b32 %r18, %r17, 1;
not.b32 %r66, %r161;
add.s32 %r19, %r5, %r66;
shr.u32 %r67, %r19, 5;
add.s32 %r68, %r67, 1;
and.b32 %r160, %r68, 3;
setp.eq.s32 %p3, %r160, 0;
mov.f32 %f55, 0f00000000;
@%p3 bra $L__BB91_7;
shl.b32 %r69, %r17, 2;
or.b32 %r70, %r69, 1;
sub.s32 %r71, %r70, %r18;
cvt.s64.s32 %rd4, %r71;
add.s32 %r72, %r161, %r13;
add.s32 %r73, %r72, %r14;
add.s32 %r74, %r73, %r15;
mul.wide.s32 %rd24, %r74, 34;
add.s64 %rd73, %rd74, %rd24;
mul.wide.s32 %rd25, %r69, 2;
or.b64 %rd6, %rd25, 2;
mov.f32 %f55, 0f00000000;
shl.b64 %rd34, %rd4, 2;
$L__BB91_6:
.pragma "nounroll";
cvt.u64.u32 %rd26, %r161;
add.s64 %rd27, %rd3, %rd26;
mul.lo.s64 %rd28, %rd27, 36;
add.s64 %rd29, %rd1, %rd28;
add.s64 %rd30, %rd29, 4;
add.s64 %rd31, %rd73, %rd6;
ld.global.nc.u16 %rs4, [%rd31];
ld.global.nc.u16 %rs5, [%rd31+2];
mov.b32 %r77, {%rs4, %rs5};
mul.wide.s32 %rd32, %r18, 4;
add.s64 %rd33, %rd30, %rd32;
ld.global.nc.u32 %r78, [%rd33];
ld.global.nc.u16 %rs6, [%rd31+4];
ld.global.nc.u16 %rs7, [%rd31+6];
mov.b32 %r81, {%rs6, %rs7};
add.s64 %rd35, %rd30, %rd34;
ld.global.nc.u32 %r82, [%rd35];
ld.global.nc.u16 %rs1, [%rd73];
{ cvt.f32.f16 %f13, %rs1;}
ld.global.nc.u32 %r75, [%rd29];
{.reg .f16 low,high;
mov.b32 {low,high}, %r75;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f14, %rs2;}
mov.u32 %r79, 0;
dp4a.s32.s32 %r76, %r77, %r78, %r79;
dp4a.s32.s32 %r80, %r81, %r82, %r76;
mul.ftz.f32 %f15, %f13, %f14;
cvt.rn.f32.s32 %f16, %r80;
fma.rn.ftz.f32 %f55, %f15, %f16, %f55;
add.s32 %r161, %r161, 32;
add.s64 %rd73, %rd73, 1088;
add.s32 %r160, %r160, -1;
setp.ne.s32 %p4, %r160, 0;
@%p4 bra $L__BB91_6;
$L__BB91_7:
setp.lt.u32 %p5, %r19, 96;
@%p5 bra $L__BB91_10;
shl.b32 %r85, %r17, 2;
or.b32 %r86, %r85, 1;
cvt.s64.s32 %rd9, %r18;
sub.s32 %r87, %r86, %r18;
cvt.s64.s32 %rd10, %r87;
add.s32 %r88, %r161, %r13;
add.s32 %r89, %r88, %r14;
add.s32 %r90, %r89, %r15;
mul.wide.s32 %rd36, %r85, 2;
mul.wide.s32 %rd11, %r90, 34;
add.s64 %rd37, %rd11, %rd36;
add.s64 %rd12, %rd37, 4;
shl.b64 %rd44, %rd9, 2;
shl.b64 %rd46, %rd10, 2;
$L__BB91_9:
cvt.u64.u32 %rd38, %r161;
add.s64 %rd39, %rd3, %rd38;
mul.lo.s64 %rd40, %rd39, 36;
add.s64 %rd41, %rd1, %rd40;
add.s64 %rd42, %rd41, 4;
add.s64 %rd43, %rd74, %rd12;
ld.global.nc.u16 %rs20, [%rd43+-2];
ld.global.nc.u16 %rs21, [%rd43];
mov.b32 %r93, {%rs20, %rs21};
add.s64 %rd45, %rd42, %rd44;
ld.global.nc.u32 %r94, [%rd45];
ld.global.nc.u16 %rs22, [%rd43+2];
ld.global.nc.u16 %rs23, [%rd43+4];
mov.b32 %r97, {%rs22, %rs23};
add.s64 %rd47, %rd42, %rd46;
ld.global.nc.u32 %r98, [%rd47];
add.s64 %rd48, %rd74, %rd11;
ld.global.nc.u16 %rs8, [%rd48];
{ cvt.f32.f16 %f17, %rs8;}
ld.global.nc.u32 %r91, [%rd41];
{.reg .f16 low,high;
mov.b32 {low,high}, %r91;
mov.b16 %rs9, low;}
{ cvt.f32.f16 %f18, %rs9;}
mov.u32 %r122, 0;
dp4a.s32.s32 %r92, %r93, %r94, %r122;
dp4a.s32.s32 %r96, %r97, %r98, %r92;
mul.ftz.f32 %f25, %f17, %f18;
cvt.rn.f32.s32 %f26, %r96;
fma.rn.ftz.f32 %f27, %f25, %f26, %f55;
add.s32 %r127, %r161, 32;
cvt.u64.u32 %rd49, %r127;
add.s64 %rd50, %rd3, %rd49;
mul.lo.s64 %rd51, %rd50, 36;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd53, %rd52, 4;
ld.global.nc.u16 %rs24, [%rd43+1086];
ld.global.nc.u16 %rs25, [%rd43+1088];
mov.b32 %r102, {%rs24, %rs25};
add.s64 %rd54, %rd53, %rd44;
ld.global.nc.u32 %r103, [%rd54];
ld.global.nc.u16 %rs26, [%rd43+1090];
ld.global.nc.u16 %rs27, [%rd43+1092];
mov.b32 %r106, {%rs26, %rs27};
add.s64 %rd55, %rd53, %rd46;
ld.global.nc.u32 %r107, [%rd55];
ld.global.nc.u16 %rs11, [%rd48+1088];
{ cvt.f32.f16 %f19, %rs11;}
ld.global.nc.u32 %r100, [%rd52];
{.reg .f16 low,high;
mov.b32 {low,high}, %r100;
mov.b16 %rs12, low;}
{ cvt.f32.f16 %f20, %rs12;}
dp4a.s32.s32 %r101, %r102, %r103, %r122;
dp4a.s32.s32 %r105, %r106, %r107, %r101;
mul.ftz.f32 %f28, %f19, %f20;
cvt.rn.f32.s32 %f29, %r105;
fma.rn.ftz.f32 %f30, %f28, %f29, %f27;
add.s32 %r128, %r161, 64;
cvt.u64.u32 %rd56, %r128;
add.s64 %rd57, %rd3, %rd56;
mul.lo.s64 %rd58, %rd57, 36;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd60, %rd59, 4;
ld.global.nc.u16 %rs28, [%rd43+2174];
ld.global.nc.u16 %rs29, [%rd43+2176];
mov.b32 %r111, {%rs28, %rs29};
add.s64 %rd61, %rd60, %rd44;
ld.global.nc.u32 %r112, [%rd61];
ld.global.nc.u16 %rs30, [%rd43+2178];
ld.global.nc.u16 %rs31, [%rd43+2180];
mov.b32 %r115, {%rs30, %rs31};
add.s64 %rd62, %rd60, %rd46;
ld.global.nc.u32 %r116, [%rd62];
ld.global.nc.u16 %rs14, [%rd48+2176];
{ cvt.f32.f16 %f21, %rs14;}
ld.global.nc.u32 %r109, [%rd59];
{.reg .f16 low,high;
mov.b32 {low,high}, %r109;
mov.b16 %rs15, low;}
{ cvt.f32.f16 %f22, %rs15;}
dp4a.s32.s32 %r110, %r111, %r112, %r122;
dp4a.s32.s32 %r114, %r115, %r116, %r110;
mul.ftz.f32 %f31, %f21, %f22;
cvt.rn.f32.s32 %f32, %r114;
fma.rn.ftz.f32 %f33, %f31, %f32, %f30;
add.s32 %r129, %r161, 96;
cvt.u64.u32 %rd63, %r129;
add.s64 %rd64, %rd3, %rd63;
mul.lo.s64 %rd65, %rd64, 36;
add.s64 %rd66, %rd1, %rd65;
add.s64 %rd67, %rd66, 4;
ld.global.nc.u16 %rs32, [%rd43+3262];
ld.global.nc.u16 %rs33, [%rd43+3264];
mov.b32 %r120, {%rs32, %rs33};
add.s64 %rd68, %rd67, %rd44;
ld.global.nc.u32 %r121, [%rd68];
ld.global.nc.u16 %rs34, [%rd43+3266];
ld.global.nc.u16 %rs35, [%rd43+3268];
mov.b32 %r124, {%rs34, %rs35};
add.s64 %rd69, %rd67, %rd46;
ld.global.nc.u32 %r125, [%rd69];
ld.global.nc.u16 %rs17, [%rd48+3264];
{ cvt.f32.f16 %f23, %rs17;}
ld.global.nc.u32 %r118, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high}, %r118;
mov.b16 %rs18, low;}
{ cvt.f32.f16 %f24, %rs18;}
dp4a.s32.s32 %r119, %r120, %r121, %r122;
dp4a.s32.s32 %r123, %r124, %r125, %r119;
mul.ftz.f32 %f34, %f23, %f24;
cvt.rn.f32.s32 %f35, %r123;
fma.rn.ftz.f32 %f55, %f34, %f35, %f33;
add.s64 %rd74, %rd74, 4352;
add.s32 %r161, %r161, 128;
setp.lt.s32 %p6, %r161, %r5;
@%p6 bra $L__BB91_9;
$L__BB91_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB91_12;
shl.b32 %r130, %r1, 7;
mov.u32 %r131, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r132, %r131, %r130;
shl.b32 %r133, %r2, 2;
add.s32 %r134, %r132, %r133;
st.shared.f32 [%r134+-128], %f55;
$L__BB91_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB91_15;
mov.u32 %r135, %ctaid.y;
mad.lo.s32 %r136, %r135, %r40, %r4;
mad.lo.s32 %r29, %r12, %r46, %r136;
shl.b32 %r137, %r2, 2;
mov.u32 %r138, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r139, %r138, %r137;
mov.u32 %r140, 2;
ld.shared.f32 %f36, [%r139];
add.ftz.f32 %f37, %f55, %f36;
ld.shared.f32 %f38, [%r139+128];
add.ftz.f32 %f39, %f37, %f38;
ld.shared.f32 %f40, [%r139+256];
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r141, %f41;
mov.u32 %r142, 31;
mov.u32 %r143, 16;
mov.u32 %r144, -1;
shfl.sync.bfly.b32 %r145|%p9, %r141, %r143, %r142, %r144;
mov.b32 %f42, %r145;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r146, %f43;
mov.u32 %r147, 8;
shfl.sync.bfly.b32 %r148|%p10, %r146, %r147, %r142, %r144;
mov.b32 %f44, %r148;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r149, %f45;
mov.u32 %r150, 4;
shfl.sync.bfly.b32 %r151|%p11, %r149, %r150, %r142, %r144;
mov.b32 %f46, %r151;
add.ftz.f32 %f47, %f45, %f46;
mov.b32 %r152, %f47;
shfl.sync.bfly.b32 %r153|%p12, %r152, %r140, %r142, %r144;
mov.b32 %f48, %r153;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r154, %f49;
mov.u32 %r155, 1;
shfl.sync.bfly.b32 %r156|%p13, %r154, %r155, %r142, %r144;
mov.b32 %f50, %r156;
add.ftz.f32 %f8, %f49, %f50;
setp.ne.s32 %p14, %r2, 0;
@%p14 bra $L__BB91_15;
cvta.to.global.u64 %rd70, %rd16;
mul.wide.u32 %rd71, %r29, 4;
add.s64 %rd72, %rd70, %rd71;
st.global.f32 [%rd72], %f8;
$L__BB91_15:
ret;
}
.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<42>;
.reg .b16 %rs<51>;
.reg .f32 %f<154>;
.reg .b32 %r<230>;
.reg .b64 %rd<108>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd30, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r48, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r52, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r52, %r2;
setp.ne.s64 %p3, %rd26, 0;
mov.u32 %r53, %nctaid.y;
add.s32 %r54, %r53, -1;
mov.u32 %r55, %ctaid.y;
setp.eq.s32 %p4, %r55, %r54;
and.pred %p1, %p4, %p3;
selp.b32 %r4, 0, %r55, %p1;
mov.u32 %r226, 0;
selp.b64 %rd31, %rd26, %rd30, %p1;
cvta.to.global.u64 %rd106, %rd31;
@%p1 bra $L__BB92_4;
setp.eq.s64 %p5, %rd20, 0;
@%p5 bra $L__BB92_3;
cvta.to.global.u64 %rd32, %rd20;
mul.wide.u32 %rd33, %r4, 4;
add.s64 %rd34, %rd32, %rd33;
ld.global.nc.u32 %r226, [%rd34];
bra.uni $L__BB92_4;
$L__BB92_3:
mul.hi.u32 %r56, %r4, %r39;
add.s32 %r57, %r56, %r4;
shr.u32 %r226, %r57, %r40;
$L__BB92_4:
setp.eq.s64 %p6, %rd20, 0;
mov.u32 %r227, %r4;
@%p6 bra $L__BB92_6;
mul.hi.u32 %r58, %r4, %r35;
add.s32 %r59, %r58, %r4;
shr.u32 %r60, %r59, %r36;
mul.lo.s32 %r61, %r60, %r37;
sub.s32 %r227, %r4, %r61;
$L__BB92_6:
selp.b64 %rd35, %rd27, %rd22, %p1;
cvta.to.global.u64 %rd107, %rd35;
or.b32 %r62, %r2, %r1;
setp.ne.s32 %p7, %r62, 0;
mov.f32 %f146, 0f00000000;
mov.f32 %f137, %f146;
mov.f32 %f138, %f146;
@%p7 bra $L__BB92_11;
setp.eq.s64 %p8, %rd21, 0;
mov.f32 %f137, 0f00000000;
mov.f32 %f138, %f137;
@%p8 bra $L__BB92_9;
cvta.to.global.u64 %rd36, %rd21;
mov.u32 %r63, %ctaid.z;
mul.lo.s32 %r64, %r63, %r50;
cvt.u64.u32 %rd37, %r64;
selp.b32 %r65, %r4, %r226, %p6;
mul.lo.s32 %r66, %r65, %r44;
cvt.u64.u32 %rd38, %r66;
mov.u32 %r67, %ctaid.x;
cvt.s64.s32 %rd39, %r67;
cvt.u64.u32 %rd40, %r2;
add.s64 %rd41, %rd40, %rd39;
add.s64 %rd42, %rd41, %rd37;
add.s64 %rd43, %rd42, %rd38;
shl.b64 %rd44, %rd43, 2;
add.s64 %rd45, %rd36, %rd44;
ld.global.f32 %f138, [%rd45];
$L__BB92_9:
setp.eq.s64 %p10, %rd23, 0;
setp.eq.s64 %p11, %rd22, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB92_11;
cvta.to.global.u64 %rd46, %rd23;
mov.u32 %r69, %ctaid.z;
mul.lo.s32 %r70, %r69, %r50;
cvt.u64.u32 %rd47, %r70;
selp.b32 %r71, %r4, %r226, %p6;
mul.lo.s32 %r72, %r71, %r44;
cvt.u64.u32 %rd48, %r72;
mov.u32 %r73, %ctaid.x;
cvt.s64.s32 %rd49, %r73;
cvt.u64.u32 %rd50, %r2;
add.s64 %rd51, %rd50, %rd49;
add.s64 %rd52, %rd51, %rd47;
add.s64 %rd53, %rd52, %rd48;
shl.b64 %rd54, %rd53, 2;
add.s64 %rd55, %rd46, %rd54;
ld.global.f32 %f137, [%rd55];
$L__BB92_11:
mov.u32 %r75, %ctaid.z;
mul.lo.s32 %r76, %r75, %r49;
cvt.u64.u32 %rd56, %r76;
mul.lo.s32 %r77, %r227, %r43;
cvt.u64.u32 %rd57, %r77;
add.s64 %rd6, %rd57, %rd56;
mul.hi.u32 %r78, %r75, %r45;
add.s32 %r79, %r78, %r75;
shr.u32 %r80, %r79, %r46;
mul.lo.s32 %r10, %r80, %r48;
mul.lo.s32 %r11, %r226, %r42;
shr.u32 %r81, %r34, 5;
shr.s32 %r82, %r3, 31;
shr.u32 %r83, %r82, 30;
add.s32 %r84, %r3, %r83;
shr.s32 %r229, %r84, 2;
setp.ge.s32 %p14, %r229, %r81;
mov.f32 %f149, %f146;
@%p14 bra $L__BB92_23;
and.b32 %r88, %r84, -4;
sub.s32 %r13, %r3, %r88;
not.b32 %r90, %r229;
add.s32 %r14, %r81, %r90;
and.b32 %r91, %r14, 32;
setp.ne.s32 %p15, %r91, 0;
mov.f32 %f149, 0f00000000;
mov.f32 %f146, %f149;
@%p15 bra $L__BB92_16;
cvta.to.global.u64 %rd58, %rd19;
cvt.u64.u32 %rd59, %r229;
add.s64 %rd60, %rd6, %rd59;
mov.u32 %r101, %ctaid.x;
mad.lo.s32 %r102, %r101, %r38, %r11;
add.s32 %r103, %r102, %r10;
add.s32 %r104, %r103, %r229;
cvt.s64.s32 %rd7, %r104;
mul.wide.s32 %rd61, %r104, 34;
add.s64 %rd62, %rd106, %rd61;
shl.b32 %r105, %r13, 2;
mul.wide.s32 %rd63, %r105, 2;
add.s64 %rd64, %rd62, %rd63;
mul.lo.s64 %rd65, %rd60, 36;
add.s64 %rd66, %rd58, %rd65;
add.s64 %rd67, %rd66, 4;
ld.global.nc.u16 %rs12, [%rd64+2];
or.b32 %r106, %r105, 1;
ld.global.nc.u16 %rs13, [%rd64+4];
mov.b32 %r94, {%rs12, %rs13};
shl.b32 %r107, %r13, 1;
mul.wide.s32 %rd68, %r107, 4;
add.s64 %rd69, %rd67, %rd68;
ld.global.nc.u32 %r15, [%rd69];
sub.s32 %r108, %r106, %r107;
ld.global.nc.u16 %rs14, [%rd64+6];
ld.global.nc.u16 %rs15, [%rd64+8];
mov.b32 %r98, {%rs14, %rs15};
mul.wide.s32 %rd70, %r108, 4;
add.s64 %rd71, %rd67, %rd70;
ld.global.nc.u32 %r16, [%rd71];
ld.global.nc.u16 %rs9, [%rd62];
{ cvt.f32.f16 %f51, %rs9;}
ld.global.nc.u32 %r17, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high}, %r17;
mov.b16 %rs10, low;}
{ cvt.f32.f16 %f52, %rs10;}
mov.u32 %r96, 0;
dp4a.s32.s32 %r93, %r94, %r15, %r96;
dp4a.s32.s32 %r97, %r98, %r16, %r93;
mul.ftz.f32 %f54, %f51, %f52;
cvt.rn.f32.s32 %f55, %r97;
fma.rn.ftz.f32 %f149, %f54, %f55, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.s64 %p16, %rd22, 0;
@%p16 bra $L__BB92_15;
mul.lo.s64 %rd72, %rd7, 34;
add.s64 %rd73, %rd107, %rd72;
add.s64 %rd75, %rd73, %rd63;
ld.global.u16 %rs19, [%rd75+2];
ld.global.u16 %rs20, [%rd75+4];
mov.b32 %r111, {%rs19, %rs20};
ld.global.u16 %rs21, [%rd75+6];
ld.global.u16 %rs22, [%rd75+8];
mov.b32 %r115, {%rs21, %rs22};
ld.global.u16 %rs16, [%rd73];
{ cvt.f32.f16 %f56, %rs16;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r17;
mov.b16 %rs17, low;}
{ cvt.f32.f16 %f57, %rs17;}
dp4a.s32.s32 %r110, %r111, %r15, %r96;
dp4a.s32.s32 %r114, %r115, %r16, %r110;
mul.ftz.f32 %f58, %f56, %f57;
cvt.rn.f32.s32 %f59, %r114;
fma.rn.ftz.f32 %f146, %f58, %f59, 0f00000000;
$L__BB92_15:
add.s32 %r229, %r229, 32;
$L__BB92_16:
and.b32 %r119, %r14, -32;
setp.eq.s32 %p17, %r119, 0;
@%p17 bra $L__BB92_23;
shl.b32 %r120, %r13, 2;
or.b32 %r121, %r120, 1;
shl.b32 %r122, %r13, 1;
cvt.s64.s32 %rd8, %r122;
sub.s32 %r123, %r121, %r122;
cvt.s64.s32 %rd9, %r123;
add.s32 %r124, %r229, %r10;
add.s32 %r125, %r124, %r11;
mov.u32 %r126, %ctaid.x;
mad.lo.s32 %r20, %r126, %r38, %r125;
mul.wide.s32 %rd76, %r20, 34;
mul.wide.s32 %rd77, %r120, 2;
add.s64 %rd78, %rd76, %rd77;
add.s64 %rd10, %rd78, 2;
cvta.to.global.u64 %rd11, %rd19;
$L__BB92_18:
cvt.u64.u32 %rd79, %r229;
add.s64 %rd80, %rd6, %rd79;
mul.lo.s64 %rd81, %rd80, 36;
add.s64 %rd82, %rd11, %rd81;
add.s64 %rd83, %rd82, 4;
add.s64 %rd14, %rd106, %rd10;
ld.global.nc.u16 %rs26, [%rd14];
ld.global.nc.u16 %rs27, [%rd14+2];
mov.b32 %r129, {%rs26, %rs27};
shl.b64 %rd84, %rd8, 2;
add.s64 %rd85, %rd83, %rd84;
ld.global.nc.u32 %r22, [%rd85];
ld.global.nc.u16 %rs28, [%rd14+4];
ld.global.nc.u16 %rs29, [%rd14+6];
mov.b32 %r133, {%rs28, %rs29};
shl.b64 %rd86, %rd9, 2;
add.s64 %rd87, %rd83, %rd86;
ld.global.nc.u32 %r23, [%rd87];
add.s64 %rd16, %rd106, %rd76;
ld.global.nc.u16 %rs23, [%rd16];
{ cvt.f32.f16 %f60, %rs23;}
ld.global.nc.u32 %r24, [%rd82];
{.reg .f16 low,high;
mov.b32 {low,high}, %r24;
mov.b16 %rs24, low;}
{ cvt.f32.f16 %f61, %rs24;}
mov.u32 %r131, 0;
dp4a.s32.s32 %r128, %r129, %r22, %r131;
dp4a.s32.s32 %r132, %r133, %r23, %r128;
mul.ftz.f32 %f62, %f60, %f61;
cvt.rn.f32.s32 %f63, %r132;
fma.rn.ftz.f32 %f15, %f62, %f63, %f149;
setp.eq.s64 %p18, %rd22, 0;
@%p18 bra $L__BB92_20;
add.s64 %rd88, %rd107, %rd10;
ld.global.u16 %rs33, [%rd88];
ld.global.u16 %rs34, [%rd88+2];
mov.b32 %r138, {%rs33, %rs34};
ld.global.u16 %rs35, [%rd88+4];
ld.global.u16 %rs36, [%rd88+6];
mov.b32 %r142, {%rs35, %rs36};
add.s64 %rd90, %rd107, %rd76;
ld.global.u16 %rs30, [%rd90];
{ cvt.f32.f16 %f64, %rs30;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r24;
mov.b16 %rs31, low;}
{ cvt.f32.f16 %f65, %rs31;}
dp4a.s32.s32 %r137, %r138, %r22, %r131;
dp4a.s32.s32 %r141, %r142, %r23, %r137;
mul.ftz.f32 %f66, %f64, %f65;
cvt.rn.f32.s32 %f67, %r141;
fma.rn.ftz.f32 %f146, %f66, %f67, %f146;
$L__BB92_20:
add.s32 %r154, %r229, 32;
cvt.u64.u32 %rd91, %r154;
add.s64 %rd92, %rd6, %rd91;
mul.lo.s64 %rd93, %rd92, 36;
add.s64 %rd94, %rd11, %rd93;
add.s64 %rd95, %rd94, 4;
ld.global.nc.u16 %rs40, [%rd14+1088];
ld.global.nc.u16 %rs41, [%rd14+1090];
mov.b32 %r147, {%rs40, %rs41};
add.s64 %rd97, %rd95, %rd84;
ld.global.nc.u32 %r25, [%rd97];
ld.global.nc.u16 %rs42, [%rd14+1092];
ld.global.nc.u16 %rs43, [%rd14+1094];
mov.b32 %r151, {%rs42, %rs43};
add.s64 %rd99, %rd95, %rd86;
ld.global.nc.u32 %r26, [%rd99];
ld.global.nc.u16 %rs37, [%rd16+1088];
{ cvt.f32.f16 %f68, %rs37;}
ld.global.nc.u32 %r27, [%rd94];
{.reg .f16 low,high;
mov.b32 {low,high}, %r27;
mov.b16 %rs38, low;}
{ cvt.f32.f16 %f69, %rs38;}
dp4a.s32.s32 %r146, %r147, %r25, %r131;
dp4a.s32.s32 %r150, %r151, %r26, %r146;
mul.ftz.f32 %f70, %f68, %f69;
cvt.rn.f32.s32 %f71, %r150;
fma.rn.ftz.f32 %f149, %f70, %f71, %f15;
@%p18 bra $L__BB92_22;
add.s64 %rd100, %rd107, %rd10;
ld.global.u16 %rs47, [%rd100+1088];
ld.global.u16 %rs48, [%rd100+1090];
mov.b32 %r157, {%rs47, %rs48};
ld.global.u16 %rs49, [%rd100+1092];
ld.global.u16 %rs50, [%rd100+1094];
mov.b32 %r161, {%rs49, %rs50};
add.s64 %rd101, %rd107, %rd76;
ld.global.u16 %rs44, [%rd101+1088];
{ cvt.f32.f16 %f72, %rs44;}
{.reg .f16 low,high;
mov.b32 {low,high}, %r27;
mov.b16 %rs45, low;}
{ cvt.f32.f16 %f73, %rs45;}
mov.u32 %r159, 0;
dp4a.s32.s32 %r156, %r157, %r25, %r159;
dp4a.s32.s32 %r160, %r161, %r26, %r156;
mul.ftz.f32 %f74, %f72, %f73;
cvt.rn.f32.s32 %f75, %r160;
fma.rn.ftz.f32 %f146, %f74, %f75, %f146;
$L__BB92_22:
add.s64 %rd107, %rd107, 2176;
add.s64 %rd106, %rd106, 2176;
add.s32 %r229, %r229, 64;
setp.lt.s32 %p20, %r229, %r81;
@%p20 bra $L__BB92_18;
$L__BB92_23:
setp.eq.s32 %p21, %r1, 0;
@%p21 bra $L__BB92_26;
setp.eq.s64 %p22, %rd22, 0;
add.s32 %r29, %r1, -1;
shl.b32 %r168, %r1, 7;
mov.u32 %r169, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r170, %r169, %r168;
shl.b32 %r171, %r2, 2;
add.s32 %r172, %r170, %r171;
st.shared.f32 [%r172+-128], %f149;
@%p22 bra $L__BB92_26;
shl.b32 %r174, %r29, 7;
mov.u32 %r175, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r176, %r175, %r174;
add.s32 %r178, %r176, %r171;
st.shared.f32 [%r178], %f146;
$L__BB92_26:
setp.ne.s32 %p23, %r1, 0;
bar.sync 0;
@%p23 bra $L__BB92_45;
setp.ne.s64 %p24, %rd22, 0;
shl.b32 %r181, %r2, 2;
mov.u32 %r182, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r30, %r182, %r181;
ld.shared.f32 %f76, [%r30];
add.ftz.f32 %f23, %f149, %f76;
@%p24 bra $L__BB92_29;
bra.uni $L__BB92_28;
$L__BB92_29:
mov.u32 %r185, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r186, %r185, %r181;
ld.shared.f32 %f80, [%r186];
add.ftz.f32 %f81, %f146, %f80;
ld.shared.f32 %f82, [%r30+128];
add.ftz.f32 %f83, %f23, %f82;
ld.shared.f32 %f84, [%r186+128];
add.ftz.f32 %f85, %f81, %f84;
ld.shared.f32 %f86, [%r30+256];
add.ftz.f32 %f151, %f83, %f86;
ld.shared.f32 %f87, [%r186+256];
add.ftz.f32 %f146, %f85, %f87;
bra.uni $L__BB92_30;
$L__BB92_28:
ld.shared.f32 %f77, [%r30+128];
add.ftz.f32 %f78, %f23, %f77;
ld.shared.f32 %f79, [%r30+256];
add.ftz.f32 %f151, %f78, %f79;
$L__BB92_30:
mov.b32 %r187, %f151;
mov.u32 %r188, 31;
mov.u32 %r189, 16;
mov.u32 %r190, -1;
shfl.sync.bfly.b32 %r191|%p25, %r187, %r189, %r188, %r190;
mov.b32 %f88, %r191;
add.ftz.f32 %f89, %f151, %f88;
mov.b32 %r192, %f89;
mov.u32 %r193, 8;
shfl.sync.bfly.b32 %r194|%p26, %r192, %r193, %r188, %r190;
mov.b32 %f90, %r194;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r195, %f91;
mov.u32 %r196, 4;
shfl.sync.bfly.b32 %r197|%p27, %r195, %r196, %r188, %r190;
mov.b32 %f92, %r197;
add.ftz.f32 %f93, %f91, %f92;
mov.b32 %r198, %f93;
mov.u32 %r199, 2;
shfl.sync.bfly.b32 %r200|%p28, %r198, %r199, %r188, %r190;
mov.b32 %f94, %r200;
add.ftz.f32 %f29, %f93, %f94;
mov.b32 %r201, %f29;
mov.u32 %r202, 1;
shfl.sync.bfly.b32 %r31|%p2, %r201, %r202, %r188, %r190;
setp.eq.s64 %p29, %rd22, 0;
@%p29 bra $L__BB92_32;
mov.b32 %r203, %f146;
shfl.sync.bfly.b32 %r207|%p30, %r203, %r189, %r188, %r190;
mov.b32 %f95, %r207;
add.ftz.f32 %f96, %f146, %f95;
mov.b32 %r208, %f96;
shfl.sync.bfly.b32 %r210|%p31, %r208, %r193, %r188, %r190;
mov.b32 %f97, %r210;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r211, %f98;
shfl.sync.bfly.b32 %r213|%p32, %r211, %r196, %r188, %r190;
mov.b32 %f99, %r213;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r214, %f100;
shfl.sync.bfly.b32 %r216|%p33, %r214, %r199, %r188, %r190;
mov.b32 %f101, %r216;
add.ftz.f32 %f102, %f100, %f101;
mov.b32 %r217, %f102;
shfl.sync.bfly.b32 %r219|%p34, %r217, %r202, %r188, %r190;
mov.b32 %f103, %r219;
add.ftz.f32 %f146, %f102, %f103;
$L__BB92_32:
setp.ne.s32 %p35, %r2, 0;
mov.b32 %f104, %r31;
add.ftz.f32 %f32, %f29, %f104;
@%p35 bra $L__BB92_45;
add.ftz.f32 %f153, %f138, %f32;
@%p29 bra $L__BB92_44;
add.ftz.f32 %f34, %f137, %f146;
setp.gt.s32 %p37, %r32, 2;
@%p37 bra $L__BB92_38;
setp.eq.s32 %p40, %r32, 1;
@%p40 bra $L__BB92_42;
setp.eq.s32 %p41, %r32, 2;
@%p41 bra $L__BB92_37;
bra.uni $L__BB92_43;
$L__BB92_37:
mul.ftz.f32 %f124, %f34, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f125, %f124;
add.ftz.f32 %f126, %f125, 0f3F800000;
div.approx.ftz.f32 %f127, %f34, %f126;
mul.ftz.f32 %f153, %f153, %f127;
bra.uni $L__BB92_44;
$L__BB92_38:
setp.eq.s32 %p38, %r32, 3;
@%p38 bra $L__BB92_41;
setp.ne.s32 %p39, %r32, 6;
@%p39 bra $L__BB92_43;
min.ftz.f32 %f105, %f34, %f41;
neg.ftz.f32 %f106, %f41;
min.ftz.f32 %f107, %f153, %f41;
max.ftz.f32 %f108, %f107, %f106;
mul.ftz.f32 %f109, %f105, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f110, %f109;
add.ftz.f32 %f111, %f110, 0f3F800000;
div.approx.ftz.f32 %f112, %f105, %f111;
mul.ftz.f32 %f153, %f108, %f112;
bra.uni $L__BB92_44;
$L__BB92_42:
mul.ftz.f32 %f128, %f34, 0f3F000000;
mul.ftz.f32 %f129, %f34, 0f3D372713;
fma.rn.ftz.f32 %f130, %f34, %f129, 0f3F800000;
mul.ftz.f32 %f131, %f34, 0f3F4C422A;
mul.ftz.f32 %f132, %f131, %f130;
tanh.approx.f32 %f133, %f132;
add.ftz.f32 %f134, %f133, 0f3F800000;
mul.ftz.f32 %f135, %f128, %f134;
mul.ftz.f32 %f153, %f153, %f135;
bra.uni $L__BB92_44;
$L__BB92_41:
mov.f32 %f113, 0f40E00000;
min.ftz.f32 %f114, %f34, %f113;
min.ftz.f32 %f115, %f153, %f113;
mov.f32 %f116, 0fC0E00000;
max.ftz.f32 %f117, %f115, %f116;
mul.ftz.f32 %f118, %f114, 0f3FD9DB23;
mul.ftz.f32 %f119, %f118, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f120, %f119;
add.ftz.f32 %f121, %f120, 0f3F800000;
div.approx.ftz.f32 %f122, %f114, %f121;
add.ftz.f32 %f123, %f117, 0f3F800000;
mul.ftz.f32 %f153, %f123, %f122;
bra.uni $L__BB92_44;
$L__BB92_43:
mul.ftz.f32 %f153, %f153, %f34;
$L__BB92_44:
mov.u32 %r223, %ctaid.x;
mad.lo.s32 %r224, %r4, %r44, %r223;
mad.lo.s32 %r225, %r75, %r50, %r224;
selp.b64 %rd102, %rd28, %rd29, %p1;
cvta.to.global.u64 %rd103, %rd102;
mul.wide.u32 %rd104, %r225, 4;
add.s64 %rd105, %rd103, %rd104;
st.global.f32 [%rd105], %f153;
$L__BB92_45:
ret;
}
.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3[80],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .f32 %f<56>;
.reg .b32 %r<163>;
.reg .b64 %rd<75>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd18;
cvta.to.global.u64 %rd74, %rd17;
mov.u32 %r1, %tid.y;
shl.b32 %r47, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r47, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r30, 5;
mov.u32 %r158, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB93_2;
cvta.to.global.u64 %rd19, %rd15;
mul.wide.u32 %rd20, %r158, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.u32 %r157, [%rd21];
mul.hi.u32 %r48, %r158, %r31;
add.s32 %r49, %r48, %r158;
shr.u32 %r50, %r49, %r32;
mul.lo.s32 %r51, %r50, %r33;
sub.s32 %r158, %r158, %r51;
bra.uni $L__BB93_3;
$L__BB93_2:
mul.hi.u32 %r52, %r158, %r35;
add.s32 %r53, %r52, %r158;
shr.u32 %r157, %r53, %r36;
$L__BB93_3:
mov.u32 %r12, %ctaid.z;
mul.hi.u32 %r54, %r12, %r41;
add.s32 %r55, %r54, %r12;
shr.u32 %r56, %r55, %r42;
mul.lo.s32 %r57, %r12, %r45;
cvt.u64.u32 %rd22, %r57;
mul.lo.s32 %r58, %r158, %r39;
cvt.u64.u32 %rd23, %r58;
add.s64 %rd3, %rd23, %rd22;
mul.lo.s32 %r13, %r56, %r44;
mul.lo.s32 %r14, %r157, %r38;
mul.lo.s32 %r15, %r4, %r34;
shr.s32 %r59, %r3, 31;
shr.u32 %r60, %r59, 30;
add.s32 %r61, %r3, %r60;
shr.s32 %r161, %r61, 2;
setp.ge.s32 %p2, %r161, %r5;
mov.f32 %f55, 0f00000000;
@%p2 bra $L__BB93_10;
and.b32 %r65, %r61, -4;
sub.s32 %r17, %r3, %r65;
shl.b32 %r18, %r17, 1;
not.b32 %r66, %r161;
add.s32 %r19, %r5, %r66;
shr.u32 %r67, %r19, 5;
add.s32 %r68, %r67, 1;
and.b32 %r160, %r68, 3;
setp.eq.s32 %p3, %r160, 0;
mov.f32 %f55, 0f00000000;
@%p3 bra $L__BB93_7;
shl.b32 %r69, %r17, 2;
or.b32 %r70, %r69, 1;
sub.s32 %r71, %r70, %r18;
cvt.s64.s32 %rd4, %r71;
add.s32 %r72, %r161, %r13;
add.s32 %r73, %r72, %r14;
add.s32 %r74, %r73, %r15;
mul.wide.s32 %rd24, %r74, 34;
add.s64 %rd73, %rd74, %rd24;
mul.wide.s32 %rd25, %r69, 2;
or.b64 %rd6, %rd25, 2;
mov.f32 %f55, 0f00000000;
shl.b64 %rd34, %rd4, 2;
$L__BB93_6:
.pragma "nounroll";
cvt.u64.u32 %rd26, %r161;
add.s64 %rd27, %rd3, %rd26;
mul.lo.s64 %rd28, %rd27, 36;
add.s64 %rd29, %rd1, %rd28;
add.s64 %rd30, %rd29, 4;
add.s64 %rd31, %rd73, %rd6;
ld.global.nc.u16 %rs4, [%rd31];
ld.global.nc.u16 %rs5, [%rd31+2];
mov.b32 %r77, {%rs4, %rs5};
mul.wide.s32 %rd32, %r18, 4;
add.s64 %rd33, %rd30, %rd32;
ld.global.nc.u32 %r78, [%rd33];
ld.global.nc.u16 %rs6, [%rd31+4];
ld.global.nc.u16 %rs7, [%rd31+6];
mov.b32 %r81, {%rs6, %rs7};
add.s64 %rd35, %rd30, %rd34;
ld.global.nc.u32 %r82, [%rd35];
ld.global.nc.u16 %rs1, [%rd73];
{ cvt.f32.f16 %f13, %rs1;}
ld.global.nc.u32 %r75, [%rd29];
{.reg .f16 low,high;
mov.b32 {low,high}, %r75;
mov.b16 %rs2, low;}
{ cvt.f32.f16 %f14, %rs2;}
mov.u32 %r79, 0;
dp4a.s32.s32 %r76, %r77, %r78, %r79;
dp4a.s32.s32 %r80, %r81, %r82, %r76;
mul.ftz.f32 %f15, %f13, %f14;
cvt.rn.f32.s32 %f16, %r80;
fma.rn.ftz.f32 %f55, %f15, %f16, %f55;
add.s32 %r161, %r161, 32;
add.s64 %rd73, %rd73, 1088;
add.s32 %r160, %r160, -1;
setp.ne.s32 %p4, %r160, 0;
@%p4 bra $L__BB93_6;
$L__BB93_7:
setp.lt.u32 %p5, %r19, 96;
@%p5 bra $L__BB93_10;
shl.b32 %r85, %r17, 2;
or.b32 %r86, %r85, 1;
cvt.s64.s32 %rd9, %r18;
sub.s32 %r87, %r86, %r18;
cvt.s64.s32 %rd10, %r87;
add.s32 %r88, %r161, %r13;
add.s32 %r89, %r88, %r14;
add.s32 %r90, %r89, %r15;
mul.wide.s32 %rd36, %r85, 2;
mul.wide.s32 %rd11, %r90, 34;
add.s64 %rd37, %rd11, %rd36;
add.s64 %rd12, %rd37, 4;
shl.b64 %rd44, %rd9, 2;
shl.b64 %rd46, %rd10, 2;
$L__BB93_9:
cvt.u64.u32 %rd38, %r161;
add.s64 %rd39, %rd3, %rd38;
mul.lo.s64 %rd40, %rd39, 36;
add.s64 %rd41, %rd1, %rd40;
add.s64 %rd42, %rd41, 4;
add.s64 %rd43, %rd74, %rd12;
ld.global.nc.u16 %rs20, [%rd43+-2];
ld.global.nc.u16 %rs21, [%rd43];
mov.b32 %r93, {%rs20, %rs21};
add.s64 %rd45, %rd42, %rd44;
ld.global.nc.u32 %r94, [%rd45];
ld.global.nc.u16 %rs22, [%rd43+2];
ld.global.nc.u16 %rs23, [%rd43+4];
mov.b32 %r97, {%rs22, %rs23};
add.s64 %rd47, %rd42, %rd46;
ld.global.nc.u32 %r98, [%rd47];
add.s64 %rd48, %rd74, %rd11;
ld.global.nc.u16 %rs8, [%rd48];
{ cvt.f32.f16 %f17, %rs8;}
ld.global.nc.u32 %r91, [%rd41];
{.reg .f16 low,high;
mov.b32 {low,high}, %r91;
mov.b16 %rs9, low;}
{ cvt.f32.f16 %f18, %rs9;}
mov.u32 %r122, 0;
dp4a.s32.s32 %r92, %r93, %r94, %r122;
dp4a.s32.s32 %r96, %r97, %r98, %r92;
mul.ftz.f32 %f25, %f17, %f18;
cvt.rn.f32.s32 %f26, %r96;
fma.rn.ftz.f32 %f27, %f25, %f26, %f55;
add.s32 %r127, %r161, 32;
cvt.u64.u32 %rd49, %r127;
add.s64 %rd50, %rd3, %rd49;
mul.lo.s64 %rd51, %rd50, 36;
add.s64 %rd52, %rd1, %rd51;
add.s64 %rd53, %rd52, 4;
ld.global.nc.u16 %rs24, [%rd43+1086];
ld.global.nc.u16 %rs25, [%rd43+1088];
mov.b32 %r102, {%rs24, %rs25};
add.s64 %rd54, %rd53, %rd44;
ld.global.nc.u32 %r103, [%rd54];
ld.global.nc.u16 %rs26, [%rd43+1090];
ld.global.nc.u16 %rs27, [%rd43+1092];
mov.b32 %r106, {%rs26, %rs27};
add.s64 %rd55, %rd53, %rd46;
ld.global.nc.u32 %r107, [%rd55];
ld.global.nc.u16 %rs11, [%rd48+1088];
{ cvt.f32.f16 %f19, %rs11;}
ld.global.nc.u32 %r100, [%rd52];
{.reg .f16 low,high;
mov.b32 {low,high}, %r100;
mov.b16 %rs12, low;}
{ cvt.f32.f16 %f20, %rs12;}
dp4a.s32.s32 %r101, %r102, %r103, %r122;
dp4a.s32.s32 %r105, %r106, %r107, %r101;
mul.ftz.f32 %f28, %f19, %f20;
cvt.rn.f32.s32 %f29, %r105;
fma.rn.ftz.f32 %f30, %f28, %f29, %f27;
add.s32 %r128, %r161, 64;
cvt.u64.u32 %rd56, %r128;
add.s64 %rd57, %rd3, %rd56;
mul.lo.s64 %rd58, %rd57, 36;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd60, %rd59, 4;
ld.global.nc.u16 %rs28, [%rd43+2174];
ld.global.nc.u16 %rs29, [%rd43+2176];
mov.b32 %r111, {%rs28, %rs29};
add.s64 %rd61, %rd60, %rd44;
ld.global.nc.u32 %r112, [%rd61];
ld.global.nc.u16 %rs30, [%rd43+2178];
ld.global.nc.u16 %rs31, [%rd43+2180];
mov.b32 %r115, {%rs30, %rs31};
add.s64 %rd62, %rd60, %rd46;
ld.global.nc.u32 %r116, [%rd62];
ld.global.nc.u16 %rs14, [%rd48+2176];
{ cvt.f32.f16 %f21, %rs14;}
ld.global.nc.u32 %r109, [%rd59];
{.reg .f16 low,high;
mov.b32 {low,high}, %r109;
mov.b16 %rs15, low;}
{ cvt.f32.f16 %f22, %rs15;}
dp4a.s32.s32 %r110, %r111, %r112, %r122;
dp4a.s32.s32 %r114, %r115, %r116, %r110;
mul.ftz.f32 %f31, %f21, %f22;
cvt.rn.f32.s32 %f32, %r114;
fma.rn.ftz.f32 %f33, %f31, %f32, %f30;
add.s32 %r129, %r161, 96;
cvt.u64.u32 %rd63, %r129;
add.s64 %rd64, %rd3, %rd63;
mul.lo.s64 %rd65, %rd64, 36;
add.s64 %rd66, %rd1, %rd65;
add.s64 %rd67, %rd66, 4;
ld.global.nc.u16 %rs32, [%rd43+3262];
ld.global.nc.u16 %rs33, [%rd43+3264];
mov.b32 %r120, {%rs32, %rs33};
add.s64 %rd68, %rd67, %rd44;
ld.global.nc.u32 %r121, [%rd68];
ld.global.nc.u16 %rs34, [%rd43+3266];
ld.global.nc.u16 %rs35, [%rd43+3268];
mov.b32 %r124, {%rs34, %rs35};
add.s64 %rd69, %rd67, %rd46;
ld.global.nc.u32 %r125, [%rd69];
ld.global.nc.u16 %rs17, [%rd48+3264];
{ cvt.f32.f16 %f23, %rs17;}
ld.global.nc.u32 %r118, [%rd66];
{.reg .f16 low,high;
mov.b32 {low,high}, %r118;
mov.b16 %rs18, low;}
{ cvt.f32.f16 %f24, %rs18;}
dp4a.s32.s32 %r119, %r120, %r121, %r122;
dp4a.s32.s32 %r123, %r124, %r125, %r119;
mul.ftz.f32 %f34, %f23, %f24;
cvt.rn.f32.s32 %f35, %r123;
fma.rn.ftz.f32 %f55, %f34, %f35, %f33;
add.s64 %rd74, %rd74, 4352;
add.s32 %r161, %r161, 128;
setp.lt.s32 %p6, %r161, %r5;
@%p6 bra $L__BB93_9;
$L__BB93_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB93_12;
shl.b32 %r130, %r1, 7;
mov.u32 %r131, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r132, %r131, %r130;
shl.b32 %r133, %r2, 2;
add.s32 %r134, %r132, %r133;
st.shared.f32 [%r134+-128], %f55;
$L__BB93_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB93_15;
mov.u32 %r135, %ctaid.y;
mad.lo.s32 %r136, %r135, %r40, %r4;
mad.lo.s32 %r29, %r12, %r46, %r136;
shl.b32 %r137, %r2, 2;
mov.u32 %r138, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r139, %r138, %r137;
mov.u32 %r140, 2;
ld.shared.f32 %f36, [%r139];
add.ftz.f32 %f37, %f55, %f36;
ld.shared.f32 %f38, [%r139+128];
add.ftz.f32 %f39, %f37, %f38;
ld.shared.f32 %f40, [%r139+256];
add.ftz.f32 %f41, %f39, %f40;
mov.b32 %r141, %f41;
mov.u32 %r142, 31;
mov.u32 %r143, 16;
mov.u32 %r144, -1;
shfl.sync.bfly.b32 %r145|%p9, %r141, %r143, %r142, %r144;
mov.b32 %f42, %r145;
add.ftz.f32 %f43, %f41, %f42;
mov.b32 %r146, %f43;
mov.u32 %r147, 8;
shfl.sync.bfly.b32 %r148|%p10, %r146, %r147, %r142, %r144;
mov.b32 %f44, %r148;
add.ftz.f32 %f45, %f43, %f44;
mov.b32 %r149, %f45;
mov.u32 %r150, 4;
shfl.sync.bfly.b32 %r151|%p11, %r149, %r150, %r142, %r144;
mov.b32 %f46, %r151;
add.ftz.f32 %f47, %f45, %f46;
mov.b32 %r152, %f47;
shfl.sync.bfly.b32 %r153|%p12, %r152, %r140, %r142, %r144;
mov.b32 %f48, %r153;
add.ftz.f32 %f49, %f47, %f48;
mov.b32 %r154, %f49;
mov.u32 %r155, 1;
shfl.sync.bfly.b32 %r156|%p13, %r154, %r155, %r142, %r144;
mov.b32 %f50, %r156;
add.ftz.f32 %f8, %f49, %f50;
setp.ne.s32 %p14, %r2, 0;
@%p14 bra $L__BB93_15;
cvta.to.global.u64 %rd70, %rd16;
mul.wide.u32 %rd71, %r29, 4;
add.s64 %rd72, %rd70, %rd71;
st.global.f32 [%rd72], %f8;
$L__BB93_15:
ret;
}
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<20>;
.reg .f32 %f<142>;
.reg .b32 %r<287>;
.reg .b64 %rd<80>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r49, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r49, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd23, 0;
mov.u32 %r50, %nctaid.y;
add.s32 %r51, %r50, -1;
mov.u32 %r52, %ctaid.y;
setp.eq.s32 %p4, %r52, %r51;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r52, %p1;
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
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r283, %r54, %r37;
$L__BB157_4:
setp.eq.s64 %p6, %rd17, 0;
mov.u32 %r284, %r5;
@%p6 bra $L__BB157_6;
mul.hi.u32 %r55, %r5, %r32;
add.s32 %r56, %r55, %r5;
shr.u32 %r57, %r56, %r33;
mul.lo.s32 %r58, %r57, %r34;
sub.s32 %r284, %r5, %r58;
$L__BB157_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd32, %rd24, %rd19, %p1;
cvta.to.global.u64 %rd3, %rd32;
selp.b32 %r12, %r5, %r283, %p6;
or.b32 %r59, %r2, %r1;
setp.ne.s32 %p8, %r59, 0;
mov.f32 %f136, 0f00000000;
mov.f32 %f131, %f136;
mov.f32 %f132, %f136;
@%p8 bra $L__BB157_11;
setp.eq.s64 %p9, %rd18, 0;
mov.f32 %f131, 0f00000000;
mov.f32 %f132, %f131;
@%p9 bra $L__BB157_9;
cvta.to.global.u64 %rd33, %rd18;
mul.lo.s32 %r60, %r11, %r47;
cvt.u64.u32 %rd34, %r60;
mul.lo.s32 %r61, %r12, %r41;
cvt.u64.u32 %rd35, %r61;
cvt.u64.u32 %rd36, %r2;
cvt.s64.s32 %rd37, %r4;
add.s64 %rd38, %rd36, %rd37;
add.s64 %rd39, %rd38, %rd34;
add.s64 %rd40, %rd39, %rd35;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd33, %rd41;
ld.global.f32 %f132, [%rd42];
$L__BB157_9:
setp.eq.s64 %p10, %rd20, 0;
setp.eq.s64 %p11, %rd19, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB157_11;
cvta.to.global.u64 %rd43, %rd20;
mul.lo.s32 %r62, %r11, %r47;
cvt.u64.u32 %rd44, %r62;
mul.lo.s32 %r63, %r12, %r41;
cvt.u64.u32 %rd45, %r63;
cvt.u64.u32 %rd46, %r2;
cvt.s64.s32 %rd47, %r4;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd44;
add.s64 %rd50, %rd49, %rd45;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd43, %rd51;
ld.global.f32 %f131, [%rd52];
$L__BB157_11:
shr.s32 %r64, %r3, 31;
shr.u32 %r65, %r64, 28;
add.s32 %r66, %r3, %r65;
shr.s32 %r286, %r66, 4;
shr.u32 %r67, %r31, 8;
setp.ge.s32 %p13, %r286, %r67;
mov.f32 %f135, %f136;
@%p13 bra $L__BB157_16;
and.b32 %r71, %r66, -16;
sub.s32 %r14, %r3, %r71;
shr.s32 %r72, %r14, 31;
shr.u32 %r73, %r72, 30;
add.s32 %r74, %r14, %r73;
shr.s32 %r75, %r74, 2;
shl.b32 %r76, %r75, 1;
shl.b32 %r77, %r75, 5;
and.b32 %r78, %r74, -4;
sub.s32 %r79, %r14, %r78;
shl.b32 %r80, %r79, 2;
add.s32 %r81, %r77, %r80;
cvt.s64.s32 %rd53, %r81;
cvt.s64.s32 %rd6, %r76;
cvt.s64.s32 %rd7, %r79;
shl.b32 %r285, %r286, 3;
add.s64 %rd54, %rd3, %rd53;
add.s64 %rd8, %rd54, 16;
mul.hi.u32 %r82, %r11, %r42;
add.s32 %r83, %r82, %r11;
shr.u32 %r84, %r83, %r43;
mad.lo.s32 %r85, %r84, %r45, %r286;
mad.lo.s32 %r86, %r283, %r39, %r85;
mad.lo.s32 %r87, %r4, %r35, %r86;
mul.wide.s32 %rd79, %r87, 144;
cvt.u64.u32 %rd55, %r76;
and.b64 %rd56, %rd55, 2;
or.b64 %rd57, %rd56, 8;
add.s64 %rd10, %rd3, %rd57;
add.s64 %rd58, %rd1, %rd53;
add.s64 %rd11, %rd58, 32;
add.s64 %rd12, %rd1, %rd57;
mul.lo.s32 %r88, %r284, %r40;
cvt.u64.u32 %rd59, %r88;
mul.lo.s32 %r89, %r11, %r46;
cvt.u64.u32 %rd60, %r89;
add.s64 %rd13, %rd59, %rd60;
mov.f32 %f135, 0f00000000;
cvta.to.global.u64 %rd61, %rd16;
shl.b64 %rd69, %rd7, 2;
mov.f32 %f136, %f135;
$L__BB157_13:
cvt.u64.u32 %rd62, %r285;
add.s64 %rd63, %rd13, %rd62;
add.s64 %rd64, %rd11, %rd79;
ld.global.nc.u32 %r126, [%rd64+-16];
ld.global.nc.u32 %r127, [%rd64];
add.s64 %rd65, %rd12, %rd79;
ld.global.nc.u16 %rs9, [%rd65+-4];
cvt.u32.u16 %r128, %rs9;
ld.global.nc.u16 %rs10, [%rd65];
cvt.u32.u16 %r129, %rs10;
ld.global.nc.u16 %rs11, [%rd65+4];
cvt.u32.u16 %r130, %rs11;
and.b32 %r131, %r128, 16191;
and.b32 %r132, %r130, 3855;
and.b32 %r133, %r128, 49344;
shr.u32 %r134, %r133, 2;
or.b32 %r135, %r132, %r134;
setp.gt.s32 %p14, %r14, 7;
and.b32 %r136, %r129, 16191;
shr.u32 %r137, %r130, 4;
and.b32 %r138, %r137, 3855;
and.b32 %r139, %r129, 49344;
shr.u32 %r140, %r139, 2;
or.b32 %r141, %r138, %r140;
add.s64 %rd66, %rd63, %rd6;
mul.lo.s64 %rd67, %rd66, 36;
add.s64 %rd68, %rd61, %rd67;
ld.global.nc.u32 %r18, [%rd68];
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f40, low;}
add.s64 %rd70, %rd68, %rd69;
ld.global.nc.u32 %r19, [%rd70+4];
ld.global.nc.u32 %r20, [%rd70+20];
ld.global.nc.u32 %r21, [%rd68+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f41, low;}
ld.global.nc.u32 %r22, [%rd70+40];
ld.global.nc.u32 %r23, [%rd70+56];
add.s64 %rd71, %rd1, %rd79;
and.b32 %r93, %r126, 252645135;
and.b32 %r97, %r127, 252645135;
mov.u32 %r119, 0;
dp4a.s32.s32 %r92, %r93, %r19, %r119;
dp4a.s32.s32 %r96, %r97, %r20, %r92;
mov.u32 %r121, 16843009;
dp4a.s32.s32 %r100, %r121, %r19, %r119;
dp4a.s32.s32 %r104, %r121, %r20, %r100;
selp.b32 %r142, %r135, %r131, %p14;
cvt.u16.u32 %rs12, %r142;
and.b32 %r143, %r142, 63;
mul.lo.s32 %r144, %r96, %r143;
cvt.rn.f32.s32 %f44, %r144;
fma.rn.ftz.f32 %f45, %f40, %f44, 0f00000000;
selp.b32 %r145, %r141, %r136, %p14;
cvt.u16.u32 %rs13, %r145;
and.b32 %r146, %r145, 63;
mul.lo.s32 %r147, %r104, %r146;
cvt.rn.f32.s32 %f46, %r147;
fma.rn.ftz.f32 %f47, %f40, %f46, 0f00000000;
shr.u32 %r148, %r126, 4;
and.b32 %r109, %r148, 252645135;
shr.u32 %r149, %r127, 4;
and.b32 %r113, %r149, 252645135;
dp4a.s32.s32 %r108, %r109, %r22, %r119;
dp4a.s32.s32 %r112, %r113, %r23, %r108;
dp4a.s32.s32 %r116, %r121, %r22, %r119;
dp4a.s32.s32 %r120, %r121, %r23, %r116;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r150, %rs14;
mul.lo.s32 %r151, %r112, %r150;
cvt.rn.f32.s32 %f48, %r151;
fma.rn.ftz.f32 %f49, %f41, %f48, %f45;
shr.u16 %rs15, %rs13, 8;
cvt.u32.u16 %r152, %rs15;
mul.lo.s32 %r153, %r120, %r152;
cvt.rn.f32.s32 %f50, %r153;
fma.rn.ftz.f32 %f51, %f41, %f50, %f47;
ld.global.nc.u32 %r124, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f42, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f43, high;}
mul.ftz.f32 %f52, %f49, %f42;
mul.ftz.f32 %f53, %f51, %f43;
sub.ftz.f32 %f54, %f52, %f53;
add.ftz.f32 %f136, %f136, %f54;
setp.eq.s64 %p15, %rd19, 0;
@%p15 bra $L__BB157_15;
add.s64 %rd72, %rd8, %rd79;
ld.global.u32 %r190, [%rd72];
ld.global.u32 %r191, [%rd72+16];
add.s64 %rd73, %rd10, %rd79;
ld.global.u16 %r192, [%rd73+-4];
ld.global.u16 %r193, [%rd73];
ld.global.u16 %r194, [%rd73+4];
and.b32 %r195, %r192, 16191;
and.b32 %r196, %r194, 3855;
and.b32 %r197, %r192, 49344;
shr.u32 %r198, %r197, 2;
or.b32 %r199, %r196, %r198;
and.b32 %r200, %r193, 16191;
shr.u32 %r201, %r194, 4;
and.b32 %r202, %r201, 3855;
and.b32 %r203, %r193, 49344;
shr.u32 %r204, %r203, 2;
or.b32 %r205, %r202, %r204;
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f56, low;}
add.s64 %rd74, %rd3, %rd79;
and.b32 %r157, %r190, 252645135;
and.b32 %r161, %r191, 252645135;
dp4a.s32.s32 %r156, %r157, %r19, %r119;
dp4a.s32.s32 %r160, %r161, %r20, %r156;
dp4a.s32.s32 %r164, %r121, %r19, %r119;
dp4a.s32.s32 %r168, %r121, %r20, %r164;
selp.b32 %r206, %r199, %r195, %p14;
cvt.u16.u32 %rs16, %r206;
and.b32 %r207, %r206, 63;
mul.lo.s32 %r208, %r160, %r207;
cvt.rn.f32.s32 %f59, %r208;
fma.rn.ftz.f32 %f60, %f55, %f59, 0f00000000;
selp.b32 %r209, %r205, %r200, %p14;
cvt.u16.u32 %rs17, %r209;
and.b32 %r210, %r209, 63;
mul.lo.s32 %r211, %r168, %r210;
cvt.rn.f32.s32 %f61, %r211;
fma.rn.ftz.f32 %f62, %f55, %f61, 0f00000000;
shr.u32 %r212, %r190, 4;
and.b32 %r173, %r212, 252645135;
shr.u32 %r213, %r191, 4;
and.b32 %r177, %r213, 252645135;
dp4a.s32.s32 %r172, %r173, %r22, %r119;
dp4a.s32.s32 %r176, %r177, %r23, %r172;
dp4a.s32.s32 %r180, %r121, %r22, %r119;
dp4a.s32.s32 %r184, %r121, %r23, %r180;
shr.u16 %rs18, %rs16, 8;
cvt.u32.u16 %r214, %rs18;
mul.lo.s32 %r215, %r176, %r214;
cvt.rn.f32.s32 %f63, %r215;
fma.rn.ftz.f32 %f64, %f56, %f63, %f60;
shr.u16 %rs19, %rs17, 8;
cvt.u32.u16 %r216, %rs19;
mul.lo.s32 %r217, %r184, %r216;
cvt.rn.f32.s32 %f65, %r217;
fma.rn.ftz.f32 %f66, %f56, %f65, %f62;
ld.global.u32 %r189, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f58, high;}
mul.ftz.f32 %f67, %f64, %f57;
mul.ftz.f32 %f68, %f66, %f58;
sub.ftz.f32 %f69, %f67, %f68;
add.ftz.f32 %f135, %f135, %f69;
$L__BB157_15:
add.s32 %r285, %r285, 64;
add.s64 %rd79, %rd79, 1152;
add.s32 %r286, %r286, 8;
setp.lt.s32 %p17, %r286, %r67;
@%p17 bra $L__BB157_13;
$L__BB157_16:
setp.eq.s32 %p18, %r1, 0;
@%p18 bra $L__BB157_19;
setp.eq.s64 %p19, %rd19, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r222, %r1, 7;
mov.u32 %r223, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r224, %r223, %r222;
shl.b32 %r225, %r2, 2;
add.s32 %r226, %r224, %r225;
st.shared.f32 [%r226+-128], %f136;
@%p19 bra $L__BB157_19;
shl.b32 %r228, %r26, 7;
mov.u32 %r229, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r230, %r229, %r228;
add.s32 %r232, %r230, %r225;
st.shared.f32 [%r232], %f135;
$L__BB157_19:
setp.ne.s32 %p20, %r1, 0;
bar.sync 0;
@%p20 bra $L__BB157_38;
setp.ne.s64 %p21, %rd19, 0;
shl.b32 %r235, %r2, 2;
mov.u32 %r236, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r27, %r236, %r235;
ld.shared.f32 %f70, [%r27];
add.ftz.f32 %f13, %f136, %f70;
@%p21 bra $L__BB157_22;
bra.uni $L__BB157_21;
$L__BB157_22:
mov.u32 %r239, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r240, %r239, %r235;
ld.shared.f32 %f74, [%r240];
add.ftz.f32 %f75, %f135, %f74;
ld.shared.f32 %f76, [%r27+128];
add.ftz.f32 %f77, %f13, %f76;
ld.shared.f32 %f78, [%r240+128];
add.ftz.f32 %f79, %f75, %f78;
ld.shared.f32 %f80, [%r27+256];
add.ftz.f32 %f139, %f77, %f80;
ld.shared.f32 %f81, [%r240+256];
add.ftz.f32 %f135, %f79, %f81;
bra.uni $L__BB157_23;
$L__BB157_21:
ld.shared.f32 %f71, [%r27+128];
add.ftz.f32 %f72, %f13, %f71;
ld.shared.f32 %f73, [%r27+256];
add.ftz.f32 %f139, %f72, %f73;
$L__BB157_23:
mov.b32 %r241, %f139;
mov.u32 %r242, 31;
mov.u32 %r243, 16;
mov.u32 %r244, -1;
shfl.sync.bfly.b32 %r245|%p22, %r241, %r243, %r242, %r244;
mov.b32 %f82, %r245;
add.ftz.f32 %f83, %f139, %f82;
mov.b32 %r246, %f83;
mov.u32 %r247, 8;
shfl.sync.bfly.b32 %r248|%p23, %r246, %r247, %r242, %r244;
mov.b32 %f84, %r248;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r249, %f85;
mov.u32 %r250, 4;
shfl.sync.bfly.b32 %r251|%p24, %r249, %r250, %r242, %r244;
mov.b32 %f86, %r251;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r252, %f87;
mov.u32 %r253, 2;
shfl.sync.bfly.b32 %r254|%p25, %r252, %r253, %r242, %r244;
mov.b32 %f88, %r254;
add.ftz.f32 %f19, %f87, %f88;
mov.b32 %r255, %f19;
mov.u32 %r256, 1;
shfl.sync.bfly.b32 %r28|%p2, %r255, %r256, %r242, %r244;
setp.eq.s64 %p26, %rd19, 0;
@%p26 bra $L__BB157_25;
mov.b32 %r257, %f135;
shfl.sync.bfly.b32 %r261|%p27, %r257, %r243, %r242, %r244;
mov.b32 %f89, %r261;
add.ftz.f32 %f90, %f135, %f89;
mov.b32 %r262, %f90;
shfl.sync.bfly.b32 %r264|%p28, %r262, %r247, %r242, %r244;
mov.b32 %f91, %r264;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r265, %f92;
shfl.sync.bfly.b32 %r267|%p29, %r265, %r250, %r242, %r244;
mov.b32 %f93, %r267;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r268, %f94;
shfl.sync.bfly.b32 %r270|%p30, %r268, %r253, %r242, %r244;
mov.b32 %f95, %r270;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r271, %f96;
shfl.sync.bfly.b32 %r273|%p31, %r271, %r256, %r242, %r244;
mov.b32 %f97, %r273;
add.ftz.f32 %f135, %f96, %f97;
$L__BB157_25:
setp.ne.s32 %p32, %r2, 0;
mov.b32 %f98, %r28;
add.ftz.f32 %f22, %f19, %f98;
@%p32 bra $L__BB157_38;
add.ftz.f32 %f141, %f132, %f22;
@%p26 bra $L__BB157_37;
add.ftz.f32 %f24, %f131, %f135;
setp.gt.s32 %p34, %r29, 2;
@%p34 bra $L__BB157_31;
setp.eq.s32 %p37, %r29, 1;
@%p37 bra $L__BB157_35;
setp.eq.s32 %p38, %r29, 2;
@%p38 bra $L__BB157_30;
bra.uni $L__BB157_36;
$L__BB157_30:
mul.ftz.f32 %f118, %f24, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f24, %f120;
mul.ftz.f32 %f141, %f141, %f121;
bra.uni $L__BB157_37;
$L__BB157_31:
setp.eq.s32 %p35, %r29, 3;
@%p35 bra $L__BB157_34;
setp.ne.s32 %p36, %r29, 6;
@%p36 bra $L__BB157_36;
min.ftz.f32 %f99, %f24, %f31;
neg.ftz.f32 %f100, %f31;
min.ftz.f32 %f101, %f141, %f31;
max.ftz.f32 %f102, %f101, %f100;
mul.ftz.f32 %f103, %f99, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f104, %f103;
add.ftz.f32 %f105, %f104, 0f3F800000;
div.approx.ftz.f32 %f106, %f99, %f105;
mul.ftz.f32 %f141, %f102, %f106;
bra.uni $L__BB157_37;
$L__BB157_35:
mul.ftz.f32 %f122, %f24, 0f3F000000;
mul.ftz.f32 %f123, %f24, 0f3D372713;
fma.rn.ftz.f32 %f124, %f24, %f123, 0f3F800000;
mul.ftz.f32 %f125, %f24, 0f3F4C422A;
mul.ftz.f32 %f126, %f125, %f124;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f141, %f141, %f129;
bra.uni $L__BB157_37;
$L__BB157_34:
mov.f32 %f107, 0f40E00000;
min.ftz.f32 %f108, %f24, %f107;
min.ftz.f32 %f109, %f141, %f107;
mov.f32 %f110, 0fC0E00000;
max.ftz.f32 %f111, %f109, %f110;
mul.ftz.f32 %f112, %f108, 0f3FD9DB23;
mul.ftz.f32 %f113, %f112, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f108, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f141, %f117, %f116;
bra.uni $L__BB157_37;
$L__BB157_36:
mul.ftz.f32 %f141, %f141, %f24;
$L__BB157_37:
ld.param.u32 %r282, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r281, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r280, %ctaid.z;
mad.lo.s32 %r278, %r5, %r282, %r4;
mad.lo.s32 %r279, %r280, %r281, %r278;
selp.b64 %rd75, %rd25, %rd26, %p1;
cvta.to.global.u64 %rd76, %rd75;
mul.wide.u32 %rd77, %r279, 4;
add.s64 %rd78, %rd76, %rd77;
st.global.f32 [%rd78], %f141;
$L__BB157_38:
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .f32 %f<76>;
.reg .b32 %r<312>;
.reg .b64 %rd<55>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd15;
cvta.to.global.u64 %rd54, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r44, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r44, %r2;
shr.u32 %r4, %r27, 8;
mov.u32 %r308, %ctaid.y;
setp.eq.s64 %p1, %rd12, 0;
@%p1 bra $L__BB158_2;
cvta.to.global.u64 %rd16, %rd12;
mul.wide.u32 %rd17, %r308, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r307, [%rd18];
mul.hi.u32 %r45, %r308, %r28;
add.s32 %r46, %r45, %r308;
shr.u32 %r47, %r46, %r29;
mul.lo.s32 %r48, %r47, %r30;
sub.s32 %r308, %r308, %r48;
bra.uni $L__BB158_3;
$L__BB158_2:
mul.hi.u32 %r49, %r308, %r32;
add.s32 %r50, %r49, %r308;
shr.u32 %r307, %r50, %r33;
$L__BB158_3:
mov.u32 %r11, %ctaid.z;
mul.hi.u32 %r51, %r11, %r38;
add.s32 %r52, %r51, %r11;
shr.u32 %r53, %r52, %r39;
mul.lo.s32 %r12, %r53, %r41;
mul.lo.s32 %r13, %r307, %r35;
mov.u32 %r54, %ctaid.x;
mul.lo.s32 %r14, %r54, %r31;
shr.s32 %r55, %r3, 31;
shr.u32 %r56, %r55, 28;
add.s32 %r57, %r3, %r56;
shr.s32 %r311, %r57, 4;
setp.ge.s32 %p2, %r311, %r4;
mov.f32 %f75, 0f00000000;
@%p2 bra $L__BB158_9;
mul.lo.s32 %r58, %r308, %r36;
cvt.u64.u32 %rd19, %r58;
and.b32 %r62, %r57, -16;
sub.s32 %r16, %r3, %r62;
shr.s32 %r63, %r16, 31;
shr.u32 %r64, %r63, 30;
add.s32 %r65, %r16, %r64;
shr.s32 %r66, %r65, 2;
shl.b32 %r67, %r66, 1;
shl.b32 %r68, %r66, 5;
and.b32 %r69, %r65, -4;
sub.s32 %r70, %r16, %r69;
shl.b32 %r71, %r70, 2;
add.s32 %r72, %r68, %r71;
cvt.s64.s32 %rd3, %r72;
and.b32 %r73, %r66, 1;
cvt.u64.u32 %rd4, %r73;
cvt.s64.s32 %rd20, %r67;
mul.lo.s32 %r74, %r11, %r42;
cvt.u64.u32 %rd21, %r74;
add.s64 %rd22, %rd21, %rd20;
add.s64 %rd5, %rd22, %rd19;
cvt.s64.s32 %rd6, %r70;
not.b32 %r75, %r311;
add.s32 %r17, %r4, %r75;
and.b32 %r76, %r17, 8;
setp.ne.s32 %p3, %r76, 0;
mov.f32 %f75, 0f00000000;
@%p3 bra $L__BB158_6;
setp.gt.s32 %p4, %r16, 7;
shl.b32 %r113, %r311, 3;
cvt.u64.u32 %rd23, %r113;
add.s32 %r114, %r13, %r14;
add.s32 %r115, %r114, %r12;
add.s32 %r116, %r115, %r311;
mul.wide.s32 %rd24, %r116, 144;
add.s64 %rd25, %rd54, %rd24;
add.s64 %rd26, %rd25, %rd3;
ld.global.nc.u32 %r117, [%rd26+16];
ld.global.nc.u32 %r118, [%rd26+32];
shl.b64 %rd27, %rd4, 1;
add.s64 %rd28, %rd25, %rd27;
ld.global.nc.u16 %rs1, [%rd28+4];
cvt.u32.u16 %r119, %rs1;
ld.global.nc.u16 %rs2, [%rd28+8];
cvt.u32.u16 %r120, %rs2;
ld.global.nc.u16 %rs3, [%rd28+12];
cvt.u32.u16 %r121, %rs3;
and.b32 %r122, %r119, 16191;
and.b32 %r123, %r121, 3855;
and.b32 %r124, %r119, 49344;
shr.u32 %r125, %r124, 2;
or.b32 %r126, %r123, %r125;
and.b32 %r127, %r120, 16191;
shr.u32 %r128, %r121, 4;
and.b32 %r129, %r128, 3855;
and.b32 %r130, %r120, 49344;
shr.u32 %r131, %r130, 2;
or.b32 %r132, %r129, %r131;
add.s64 %rd29, %rd5, %rd23;
mul.lo.s64 %rd30, %rd29, 36;
add.s64 %rd31, %rd1, %rd30;
ld.global.nc.u32 %r77, [%rd31];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f11, low;}
shl.b64 %rd32, %rd6, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r81, [%rd33+4];
ld.global.nc.u32 %r85, [%rd33+20];
ld.global.nc.u32 %r78, [%rd31+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f12, low;}
ld.global.nc.u32 %r97, [%rd33+40];
ld.global.nc.u32 %r101, [%rd33+56];
and.b32 %r80, %r117, 252645135;
and.b32 %r84, %r118, 252645135;
mov.u32 %r106, 0;
dp4a.s32.s32 %r79, %r80, %r81, %r106;
dp4a.s32.s32 %r83, %r84, %r85, %r79;
mov.u32 %r108, 16843009;
dp4a.s32.s32 %r87, %r108, %r81, %r106;
dp4a.s32.s32 %r91, %r108, %r85, %r87;
selp.b32 %r133, %r126, %r122, %p4;
cvt.u16.u32 %rs4, %r133;
and.b32 %r134, %r133, 63;
mul.lo.s32 %r135, %r83, %r134;
cvt.rn.f32.s32 %f15, %r135;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
selp.b32 %r136, %r132, %r127, %p4;
cvt.u16.u32 %rs5, %r136;
and.b32 %r137, %r136, 63;
mul.lo.s32 %r138, %r91, %r137;
cvt.rn.f32.s32 %f17, %r138;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r139, %r117, 4;
and.b32 %r96, %r139, 252645135;
shr.u32 %r140, %r118, 4;
and.b32 %r100, %r140, 252645135;
dp4a.s32.s32 %r95, %r96, %r97, %r106;
dp4a.s32.s32 %r99, %r100, %r101, %r95;
dp4a.s32.s32 %r103, %r108, %r97, %r106;
dp4a.s32.s32 %r107, %r108, %r101, %r103;
shr.u16 %rs6, %rs4, 8;
cvt.u32.u16 %r141, %rs6;
mul.lo.s32 %r142, %r99, %r141;
cvt.rn.f32.s32 %f19, %r142;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
shr.u16 %rs7, %rs5, 8;
cvt.u32.u16 %r143, %rs7;
mul.lo.s32 %r144, %r107, %r143;
cvt.rn.f32.s32 %f21, %r144;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r111, [%rd25];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f75, %f25, 0f00000000;
add.s32 %r311, %r311, 8;
$L__BB158_6:
and.b32 %r145, %r17, -8;
setp.eq.s32 %p5, %r145, 0;
@%p5 bra $L__BB158_9;
add.s32 %r146, %r311, %r12;
add.s32 %r147, %r146, %r13;
add.s32 %r148, %r147, %r14;
mul.wide.s32 %rd7, %r148, 144;
shl.b32 %r149, %r311, 3;
add.s32 %r310, %r149, 64;
shl.b64 %rd34, %rd4, 1;
or.b64 %rd35, %rd34, %rd7;
or.b64 %rd8, %rd35, 8;
add.s64 %rd36, %rd7, %rd3;
add.s64 %rd9, %rd36, 16;
$L__BB158_8:
add.s32 %r222, %r310, -64;
cvt.u64.u32 %rd37, %r222;
add.s64 %rd38, %rd54, %rd9;
ld.global.nc.u32 %r223, [%rd38];
ld.global.nc.u32 %r224, [%rd38+16];
add.s64 %rd39, %rd54, %rd8;
ld.global.nc.u16 %rs8, [%rd39+-4];
cvt.u32.u16 %r225, %rs8;
ld.global.nc.u16 %rs9, [%rd39];
cvt.u32.u16 %r226, %rs9;
ld.global.nc.u16 %rs10, [%rd39+4];
cvt.u32.u16 %r227, %rs10;
and.b32 %r228, %r225, 16191;
and.b32 %r229, %r227, 3855;
and.b32 %r230, %r225, 49344;
shr.u32 %r231, %r230, 2;
or.b32 %r232, %r229, %r231;
setp.gt.s32 %p6, %r16, 7;
and.b32 %r233, %r226, 16191;
shr.u32 %r234, %r227, 4;
and.b32 %r235, %r234, 3855;
and.b32 %r236, %r226, 49344;
shr.u32 %r237, %r236, 2;
or.b32 %r238, %r235, %r237;
add.s64 %rd40, %rd5, %rd37;
mul.lo.s64 %rd41, %rd40, 36;
add.s64 %rd42, %rd1, %rd41;
ld.global.nc.u32 %r150, [%rd42];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f26, low;}
shl.b64 %rd43, %rd6, 2;
add.s64 %rd44, %rd42, %rd43;
ld.global.nc.u32 %r154, [%rd44+4];
ld.global.nc.u32 %r158, [%rd44+20];
ld.global.nc.u32 %r151, [%rd42+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f27, low;}
ld.global.nc.u32 %r170, [%rd44+40];
ld.global.nc.u32 %r174, [%rd44+56];
add.s64 %rd45, %rd54, %rd7;
and.b32 %r153, %r223, 252645135;
and.b32 %r157, %r224, 252645135;
mov.u32 %r215, 0;
dp4a.s32.s32 %r152, %r153, %r154, %r215;
dp4a.s32.s32 %r156, %r157, %r158, %r152;
mov.u32 %r217, 16843009;
dp4a.s32.s32 %r160, %r217, %r154, %r215;
dp4a.s32.s32 %r164, %r217, %r158, %r160;
selp.b32 %r239, %r232, %r228, %p6;
cvt.u16.u32 %rs11, %r239;
and.b32 %r240, %r239, 63;
mul.lo.s32 %r241, %r156, %r240;
cvt.rn.f32.s32 %f34, %r241;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
selp.b32 %r242, %r238, %r233, %p6;
cvt.u16.u32 %rs12, %r242;
and.b32 %r243, %r242, 63;
mul.lo.s32 %r244, %r164, %r243;
cvt.rn.f32.s32 %f36, %r244;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r245, %r223, 4;
and.b32 %r169, %r245, 252645135;
shr.u32 %r246, %r224, 4;
and.b32 %r173, %r246, 252645135;
dp4a.s32.s32 %r168, %r169, %r170, %r215;
dp4a.s32.s32 %r172, %r173, %r174, %r168;
dp4a.s32.s32 %r176, %r217, %r170, %r215;
dp4a.s32.s32 %r180, %r217, %r174, %r176;
shr.u16 %rs13, %rs11, 8;
cvt.u32.u16 %r247, %rs13;
mul.lo.s32 %r248, %r172, %r247;
cvt.rn.f32.s32 %f38, %r248;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r249, %rs14;
mul.lo.s32 %r250, %r180, %r249;
cvt.rn.f32.s32 %f40, %r250;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r184, [%rd45];
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f75, %f44;
ld.global.nc.u32 %r251, [%rd38+1152];
ld.global.nc.u32 %r252, [%rd38+1168];
ld.global.nc.u16 %rs15, [%rd39+1148];
cvt.u32.u16 %r253, %rs15;
ld.global.nc.u16 %rs16, [%rd39+1152];
cvt.u32.u16 %r254, %rs16;
ld.global.nc.u16 %rs17, [%rd39+1156];
cvt.u32.u16 %r255, %rs17;
and.b32 %r256, %r253, 16191;
and.b32 %r257, %r255, 3855;
and.b32 %r258, %r253, 49344;
shr.u32 %r259, %r258, 2;
or.b32 %r260, %r257, %r259;
and.b32 %r261, %r254, 16191;
shr.u32 %r262, %r255, 4;
and.b32 %r263, %r262, 3855;
and.b32 %r264, %r254, 49344;
shr.u32 %r265, %r264, 2;
or.b32 %r266, %r263, %r265;
cvt.u64.u32 %rd46, %r310;
add.s64 %rd47, %rd5, %rd46;
mul.lo.s64 %rd48, %rd47, 36;
add.s64 %rd49, %rd1, %rd48;
ld.global.nc.u32 %r186, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f30, low;}
add.s64 %rd50, %rd49, %rd43;
ld.global.nc.u32 %r190, [%rd50+4];
ld.global.nc.u32 %r194, [%rd50+20];
ld.global.nc.u32 %r187, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f31, low;}
ld.global.nc.u32 %r206, [%rd50+40];
ld.global.nc.u32 %r210, [%rd50+56];
and.b32 %r189, %r251, 252645135;
and.b32 %r193, %r252, 252645135;
dp4a.s32.s32 %r188, %r189, %r190, %r215;
dp4a.s32.s32 %r192, %r193, %r194, %r188;
dp4a.s32.s32 %r196, %r217, %r190, %r215;
dp4a.s32.s32 %r200, %r217, %r194, %r196;
selp.b32 %r267, %r260, %r256, %p6;
cvt.u16.u32 %rs18, %r267;
and.b32 %r268, %r267, 63;
mul.lo.s32 %r269, %r192, %r268;
cvt.rn.f32.s32 %f46, %r269;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
selp.b32 %r270, %r266, %r261, %p6;
cvt.u16.u32 %rs19, %r270;
and.b32 %r271, %r270, 63;
mul.lo.s32 %r272, %r200, %r271;
cvt.rn.f32.s32 %f48, %r272;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r273, %r251, 4;
and.b32 %r205, %r273, 252645135;
shr.u32 %r274, %r252, 4;
and.b32 %r209, %r274, 252645135;
dp4a.s32.s32 %r204, %r205, %r206, %r215;
dp4a.s32.s32 %r208, %r209, %r210, %r204;
dp4a.s32.s32 %r212, %r217, %r206, %r215;
dp4a.s32.s32 %r216, %r217, %r210, %r212;
shr.u16 %rs20, %rs18, 8;
cvt.u32.u16 %r275, %rs20;
mul.lo.s32 %r276, %r208, %r275;
cvt.rn.f32.s32 %f50, %r276;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
shr.u16 %rs21, %rs19, 8;
cvt.u32.u16 %r277, %rs21;
mul.lo.s32 %r278, %r216, %r277;
cvt.rn.f32.s32 %f52, %r278;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r220, [%rd45+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f75, %f45, %f56;
add.s64 %rd54, %rd54, 2304;
add.s32 %r310, %r310, 128;
add.s32 %r311, %r311, 16;
setp.lt.s32 %p7, %r311, %r4;
@%p7 bra $L__BB158_8;
$L__BB158_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB158_11;
shl.b32 %r279, %r1, 7;
mov.u32 %r280, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r281, %r280, %r279;
shl.b32 %r282, %r2, 2;
add.s32 %r283, %r281, %r282;
st.shared.f32 [%r283+-128], %f75;
$L__BB158_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB158_14;
mov.u32 %r284, %ctaid.y;
mad.lo.s32 %r286, %r284, %r37, %r54;
mad.lo.s32 %r26, %r11, %r43, %r286;
shl.b32 %r287, %r2, 2;
mov.u32 %r288, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r289, %r288, %r287;
mov.u32 %r290, 2;
ld.shared.f32 %f57, [%r289];
add.ftz.f32 %f58, %f75, %f57;
ld.shared.f32 %f59, [%r289+128];
add.ftz.f32 %f60, %f58, %f59;
ld.shared.f32 %f61, [%r289+256];
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r291, %f62;
mov.u32 %r292, 31;
mov.u32 %r293, 16;
mov.u32 %r294, -1;
shfl.sync.bfly.b32 %r295|%p10, %r291, %r293, %r292, %r294;
mov.b32 %f63, %r295;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r296, %f64;
mov.u32 %r297, 8;
shfl.sync.bfly.b32 %r298|%p11, %r296, %r297, %r292, %r294;
mov.b32 %f65, %r298;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r299, %f66;
mov.u32 %r300, 4;
shfl.sync.bfly.b32 %r301|%p12, %r299, %r300, %r292, %r294;
mov.b32 %f67, %r301;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r302, %f68;
shfl.sync.bfly.b32 %r303|%p13, %r302, %r290, %r292, %r294;
mov.b32 %f69, %r303;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r304, %f70;
mov.u32 %r305, 1;
shfl.sync.bfly.b32 %r306|%p14, %r304, %r305, %r292, %r294;
mov.b32 %f71, %r306;
add.ftz.f32 %f7, %f70, %f71;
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<39>;
.reg .b16 %rs<20>;
.reg .f32 %f<142>;
.reg .b32 %r<287>;
.reg .b64 %rd<80>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+64];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.f32 %f31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r49, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r49, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd23, 0;
mov.u32 %r50, %nctaid.y;
add.s32 %r51, %r50, -1;
mov.u32 %r52, %ctaid.y;
setp.eq.s32 %p4, %r52, %r51;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r52, %p1;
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
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r283, %r54, %r37;
$L__BB159_4:
setp.eq.s64 %p6, %rd17, 0;
mov.u32 %r284, %r5;
@%p6 bra $L__BB159_6;
mul.hi.u32 %r55, %r5, %r32;
add.s32 %r56, %r55, %r5;
shr.u32 %r57, %r56, %r33;
mul.lo.s32 %r58, %r57, %r34;
sub.s32 %r284, %r5, %r58;
$L__BB159_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd32, %rd24, %rd19, %p1;
cvta.to.global.u64 %rd3, %rd32;
selp.b32 %r12, %r5, %r283, %p6;
or.b32 %r59, %r2, %r1;
setp.ne.s32 %p8, %r59, 0;
mov.f32 %f136, 0f00000000;
mov.f32 %f131, %f136;
mov.f32 %f132, %f136;
@%p8 bra $L__BB159_11;
setp.eq.s64 %p9, %rd18, 0;
mov.f32 %f131, 0f00000000;
mov.f32 %f132, %f131;
@%p9 bra $L__BB159_9;
cvta.to.global.u64 %rd33, %rd18;
mul.lo.s32 %r60, %r11, %r47;
cvt.u64.u32 %rd34, %r60;
mul.lo.s32 %r61, %r12, %r41;
cvt.u64.u32 %rd35, %r61;
cvt.u64.u32 %rd36, %r2;
cvt.s64.s32 %rd37, %r4;
add.s64 %rd38, %rd36, %rd37;
add.s64 %rd39, %rd38, %rd34;
add.s64 %rd40, %rd39, %rd35;
shl.b64 %rd41, %rd40, 2;
add.s64 %rd42, %rd33, %rd41;
ld.global.f32 %f132, [%rd42];
$L__BB159_9:
setp.eq.s64 %p10, %rd20, 0;
setp.eq.s64 %p11, %rd19, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB159_11;
cvta.to.global.u64 %rd43, %rd20;
mul.lo.s32 %r62, %r11, %r47;
cvt.u64.u32 %rd44, %r62;
mul.lo.s32 %r63, %r12, %r41;
cvt.u64.u32 %rd45, %r63;
cvt.u64.u32 %rd46, %r2;
cvt.s64.s32 %rd47, %r4;
add.s64 %rd48, %rd46, %rd47;
add.s64 %rd49, %rd48, %rd44;
add.s64 %rd50, %rd49, %rd45;
shl.b64 %rd51, %rd50, 2;
add.s64 %rd52, %rd43, %rd51;
ld.global.f32 %f131, [%rd52];
$L__BB159_11:
shr.s32 %r64, %r3, 31;
shr.u32 %r65, %r64, 28;
add.s32 %r66, %r3, %r65;
shr.s32 %r286, %r66, 4;
shr.u32 %r67, %r31, 8;
setp.ge.s32 %p13, %r286, %r67;
mov.f32 %f135, %f136;
@%p13 bra $L__BB159_16;
and.b32 %r71, %r66, -16;
sub.s32 %r14, %r3, %r71;
shr.s32 %r72, %r14, 31;
shr.u32 %r73, %r72, 30;
add.s32 %r74, %r14, %r73;
shr.s32 %r75, %r74, 2;
shl.b32 %r76, %r75, 1;
shl.b32 %r77, %r75, 5;
and.b32 %r78, %r74, -4;
sub.s32 %r79, %r14, %r78;
shl.b32 %r80, %r79, 2;
add.s32 %r81, %r77, %r80;
cvt.s64.s32 %rd53, %r81;
cvt.s64.s32 %rd6, %r76;
cvt.s64.s32 %rd7, %r79;
shl.b32 %r285, %r286, 3;
add.s64 %rd54, %rd3, %rd53;
add.s64 %rd8, %rd54, 16;
mul.hi.u32 %r82, %r11, %r42;
add.s32 %r83, %r82, %r11;
shr.u32 %r84, %r83, %r43;
mad.lo.s32 %r85, %r84, %r45, %r286;
mad.lo.s32 %r86, %r283, %r39, %r85;
mad.lo.s32 %r87, %r4, %r35, %r86;
mul.wide.s32 %rd79, %r87, 144;
cvt.u64.u32 %rd55, %r76;
and.b64 %rd56, %rd55, 2;
or.b64 %rd57, %rd56, 8;
add.s64 %rd10, %rd3, %rd57;
add.s64 %rd58, %rd1, %rd53;
add.s64 %rd11, %rd58, 32;
add.s64 %rd12, %rd1, %rd57;
mul.lo.s32 %r88, %r284, %r40;
cvt.u64.u32 %rd59, %r88;
mul.lo.s32 %r89, %r11, %r46;
cvt.u64.u32 %rd60, %r89;
add.s64 %rd13, %rd59, %rd60;
mov.f32 %f135, 0f00000000;
cvta.to.global.u64 %rd61, %rd16;
shl.b64 %rd69, %rd7, 2;
mov.f32 %f136, %f135;
$L__BB159_13:
cvt.u64.u32 %rd62, %r285;
add.s64 %rd63, %rd13, %rd62;
add.s64 %rd64, %rd11, %rd79;
ld.global.nc.u32 %r126, [%rd64+-16];
ld.global.nc.u32 %r127, [%rd64];
add.s64 %rd65, %rd12, %rd79;
ld.global.nc.u16 %rs9, [%rd65+-4];
cvt.u32.u16 %r128, %rs9;
ld.global.nc.u16 %rs10, [%rd65];
cvt.u32.u16 %r129, %rs10;
ld.global.nc.u16 %rs11, [%rd65+4];
cvt.u32.u16 %r130, %rs11;
and.b32 %r131, %r128, 16191;
and.b32 %r132, %r130, 3855;
and.b32 %r133, %r128, 49344;
shr.u32 %r134, %r133, 2;
or.b32 %r135, %r132, %r134;
setp.gt.s32 %p14, %r14, 7;
and.b32 %r136, %r129, 16191;
shr.u32 %r137, %r130, 4;
and.b32 %r138, %r137, 3855;
and.b32 %r139, %r129, 49344;
shr.u32 %r140, %r139, 2;
or.b32 %r141, %r138, %r140;
add.s64 %rd66, %rd63, %rd6;
mul.lo.s64 %rd67, %rd66, 36;
add.s64 %rd68, %rd61, %rd67;
ld.global.nc.u32 %r18, [%rd68];
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f40, low;}
add.s64 %rd70, %rd68, %rd69;
ld.global.nc.u32 %r19, [%rd70+4];
ld.global.nc.u32 %r20, [%rd70+20];
ld.global.nc.u32 %r21, [%rd68+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f41, low;}
ld.global.nc.u32 %r22, [%rd70+40];
ld.global.nc.u32 %r23, [%rd70+56];
add.s64 %rd71, %rd1, %rd79;
and.b32 %r93, %r126, 252645135;
and.b32 %r97, %r127, 252645135;
mov.u32 %r119, 0;
dp4a.s32.s32 %r92, %r93, %r19, %r119;
dp4a.s32.s32 %r96, %r97, %r20, %r92;
mov.u32 %r121, 16843009;
dp4a.s32.s32 %r100, %r121, %r19, %r119;
dp4a.s32.s32 %r104, %r121, %r20, %r100;
selp.b32 %r142, %r135, %r131, %p14;
cvt.u16.u32 %rs12, %r142;
and.b32 %r143, %r142, 63;
mul.lo.s32 %r144, %r96, %r143;
cvt.rn.f32.s32 %f44, %r144;
fma.rn.ftz.f32 %f45, %f40, %f44, 0f00000000;
selp.b32 %r145, %r141, %r136, %p14;
cvt.u16.u32 %rs13, %r145;
and.b32 %r146, %r145, 63;
mul.lo.s32 %r147, %r104, %r146;
cvt.rn.f32.s32 %f46, %r147;
fma.rn.ftz.f32 %f47, %f40, %f46, 0f00000000;
shr.u32 %r148, %r126, 4;
and.b32 %r109, %r148, 252645135;
shr.u32 %r149, %r127, 4;
and.b32 %r113, %r149, 252645135;
dp4a.s32.s32 %r108, %r109, %r22, %r119;
dp4a.s32.s32 %r112, %r113, %r23, %r108;
dp4a.s32.s32 %r116, %r121, %r22, %r119;
dp4a.s32.s32 %r120, %r121, %r23, %r116;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r150, %rs14;
mul.lo.s32 %r151, %r112, %r150;
cvt.rn.f32.s32 %f48, %r151;
fma.rn.ftz.f32 %f49, %f41, %f48, %f45;
shr.u16 %rs15, %rs13, 8;
cvt.u32.u16 %r152, %rs15;
mul.lo.s32 %r153, %r120, %r152;
cvt.rn.f32.s32 %f50, %r153;
fma.rn.ftz.f32 %f51, %f41, %f50, %f47;
ld.global.nc.u32 %r124, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f42, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f43, high;}
mul.ftz.f32 %f52, %f49, %f42;
mul.ftz.f32 %f53, %f51, %f43;
sub.ftz.f32 %f54, %f52, %f53;
add.ftz.f32 %f136, %f136, %f54;
setp.eq.s64 %p15, %rd19, 0;
@%p15 bra $L__BB159_15;
add.s64 %rd72, %rd8, %rd79;
ld.global.u32 %r190, [%rd72];
ld.global.u32 %r191, [%rd72+16];
add.s64 %rd73, %rd10, %rd79;
ld.global.u16 %r192, [%rd73+-4];
ld.global.u16 %r193, [%rd73];
ld.global.u16 %r194, [%rd73+4];
and.b32 %r195, %r192, 16191;
and.b32 %r196, %r194, 3855;
and.b32 %r197, %r192, 49344;
shr.u32 %r198, %r197, 2;
or.b32 %r199, %r196, %r198;
and.b32 %r200, %r193, 16191;
shr.u32 %r201, %r194, 4;
and.b32 %r202, %r201, 3855;
and.b32 %r203, %r193, 49344;
shr.u32 %r204, %r203, 2;
or.b32 %r205, %r202, %r204;
{.reg .f16 low,high;
mov.b32 {low,high},%r18;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r21;
cvt.f32.f16 %f56, low;}
add.s64 %rd74, %rd3, %rd79;
and.b32 %r157, %r190, 252645135;
and.b32 %r161, %r191, 252645135;
dp4a.s32.s32 %r156, %r157, %r19, %r119;
dp4a.s32.s32 %r160, %r161, %r20, %r156;
dp4a.s32.s32 %r164, %r121, %r19, %r119;
dp4a.s32.s32 %r168, %r121, %r20, %r164;
selp.b32 %r206, %r199, %r195, %p14;
cvt.u16.u32 %rs16, %r206;
and.b32 %r207, %r206, 63;
mul.lo.s32 %r208, %r160, %r207;
cvt.rn.f32.s32 %f59, %r208;
fma.rn.ftz.f32 %f60, %f55, %f59, 0f00000000;
selp.b32 %r209, %r205, %r200, %p14;
cvt.u16.u32 %rs17, %r209;
and.b32 %r210, %r209, 63;
mul.lo.s32 %r211, %r168, %r210;
cvt.rn.f32.s32 %f61, %r211;
fma.rn.ftz.f32 %f62, %f55, %f61, 0f00000000;
shr.u32 %r212, %r190, 4;
and.b32 %r173, %r212, 252645135;
shr.u32 %r213, %r191, 4;
and.b32 %r177, %r213, 252645135;
dp4a.s32.s32 %r172, %r173, %r22, %r119;
dp4a.s32.s32 %r176, %r177, %r23, %r172;
dp4a.s32.s32 %r180, %r121, %r22, %r119;
dp4a.s32.s32 %r184, %r121, %r23, %r180;
shr.u16 %rs18, %rs16, 8;
cvt.u32.u16 %r214, %rs18;
mul.lo.s32 %r215, %r176, %r214;
cvt.rn.f32.s32 %f63, %r215;
fma.rn.ftz.f32 %f64, %f56, %f63, %f60;
shr.u16 %rs19, %rs17, 8;
cvt.u32.u16 %r216, %rs19;
mul.lo.s32 %r217, %r184, %r216;
cvt.rn.f32.s32 %f65, %r217;
fma.rn.ftz.f32 %f66, %f56, %f65, %f62;
ld.global.u32 %r189, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f58, high;}
mul.ftz.f32 %f67, %f64, %f57;
mul.ftz.f32 %f68, %f66, %f58;
sub.ftz.f32 %f69, %f67, %f68;
add.ftz.f32 %f135, %f135, %f69;
$L__BB159_15:
add.s32 %r285, %r285, 64;
add.s64 %rd79, %rd79, 1152;
add.s32 %r286, %r286, 8;
setp.lt.s32 %p17, %r286, %r67;
@%p17 bra $L__BB159_13;
$L__BB159_16:
setp.eq.s32 %p18, %r1, 0;
@%p18 bra $L__BB159_19;
setp.eq.s64 %p19, %rd19, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r222, %r1, 7;
mov.u32 %r223, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r224, %r223, %r222;
shl.b32 %r225, %r2, 2;
add.s32 %r226, %r224, %r225;
st.shared.f32 [%r226+-128], %f136;
@%p19 bra $L__BB159_19;
shl.b32 %r228, %r26, 7;
mov.u32 %r229, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r230, %r229, %r228;
add.s32 %r232, %r230, %r225;
st.shared.f32 [%r232], %f135;
$L__BB159_19:
setp.ne.s32 %p20, %r1, 0;
bar.sync 0;
@%p20 bra $L__BB159_38;
setp.ne.s64 %p21, %rd19, 0;
shl.b32 %r235, %r2, 2;
mov.u32 %r236, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r27, %r236, %r235;
ld.shared.f32 %f70, [%r27];
add.ftz.f32 %f13, %f136, %f70;
@%p21 bra $L__BB159_22;
bra.uni $L__BB159_21;
$L__BB159_22:
mov.u32 %r239, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r240, %r239, %r235;
ld.shared.f32 %f74, [%r240];
add.ftz.f32 %f75, %f135, %f74;
ld.shared.f32 %f76, [%r27+128];
add.ftz.f32 %f77, %f13, %f76;
ld.shared.f32 %f78, [%r240+128];
add.ftz.f32 %f79, %f75, %f78;
ld.shared.f32 %f80, [%r27+256];
add.ftz.f32 %f139, %f77, %f80;
ld.shared.f32 %f81, [%r240+256];
add.ftz.f32 %f135, %f79, %f81;
bra.uni $L__BB159_23;
$L__BB159_21:
ld.shared.f32 %f71, [%r27+128];
add.ftz.f32 %f72, %f13, %f71;
ld.shared.f32 %f73, [%r27+256];
add.ftz.f32 %f139, %f72, %f73;
$L__BB159_23:
mov.b32 %r241, %f139;
mov.u32 %r242, 31;
mov.u32 %r243, 16;
mov.u32 %r244, -1;
shfl.sync.bfly.b32 %r245|%p22, %r241, %r243, %r242, %r244;
mov.b32 %f82, %r245;
add.ftz.f32 %f83, %f139, %f82;
mov.b32 %r246, %f83;
mov.u32 %r247, 8;
shfl.sync.bfly.b32 %r248|%p23, %r246, %r247, %r242, %r244;
mov.b32 %f84, %r248;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r249, %f85;
mov.u32 %r250, 4;
shfl.sync.bfly.b32 %r251|%p24, %r249, %r250, %r242, %r244;
mov.b32 %f86, %r251;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r252, %f87;
mov.u32 %r253, 2;
shfl.sync.bfly.b32 %r254|%p25, %r252, %r253, %r242, %r244;
mov.b32 %f88, %r254;
add.ftz.f32 %f19, %f87, %f88;
mov.b32 %r255, %f19;
mov.u32 %r256, 1;
shfl.sync.bfly.b32 %r28|%p2, %r255, %r256, %r242, %r244;
setp.eq.s64 %p26, %rd19, 0;
@%p26 bra $L__BB159_25;
mov.b32 %r257, %f135;
shfl.sync.bfly.b32 %r261|%p27, %r257, %r243, %r242, %r244;
mov.b32 %f89, %r261;
add.ftz.f32 %f90, %f135, %f89;
mov.b32 %r262, %f90;
shfl.sync.bfly.b32 %r264|%p28, %r262, %r247, %r242, %r244;
mov.b32 %f91, %r264;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r265, %f92;
shfl.sync.bfly.b32 %r267|%p29, %r265, %r250, %r242, %r244;
mov.b32 %f93, %r267;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r268, %f94;
shfl.sync.bfly.b32 %r270|%p30, %r268, %r253, %r242, %r244;
mov.b32 %f95, %r270;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r271, %f96;
shfl.sync.bfly.b32 %r273|%p31, %r271, %r256, %r242, %r244;
mov.b32 %f97, %r273;
add.ftz.f32 %f135, %f96, %f97;
$L__BB159_25:
setp.ne.s32 %p32, %r2, 0;
mov.b32 %f98, %r28;
add.ftz.f32 %f22, %f19, %f98;
@%p32 bra $L__BB159_38;
add.ftz.f32 %f141, %f132, %f22;
@%p26 bra $L__BB159_37;
add.ftz.f32 %f24, %f131, %f135;
setp.gt.s32 %p34, %r29, 2;
@%p34 bra $L__BB159_31;
setp.eq.s32 %p37, %r29, 1;
@%p37 bra $L__BB159_35;
setp.eq.s32 %p38, %r29, 2;
@%p38 bra $L__BB159_30;
bra.uni $L__BB159_36;
$L__BB159_30:
mul.ftz.f32 %f118, %f24, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f119, %f118;
add.ftz.f32 %f120, %f119, 0f3F800000;
div.approx.ftz.f32 %f121, %f24, %f120;
mul.ftz.f32 %f141, %f141, %f121;
bra.uni $L__BB159_37;
$L__BB159_31:
setp.eq.s32 %p35, %r29, 3;
@%p35 bra $L__BB159_34;
setp.ne.s32 %p36, %r29, 6;
@%p36 bra $L__BB159_36;
min.ftz.f32 %f99, %f24, %f31;
neg.ftz.f32 %f100, %f31;
min.ftz.f32 %f101, %f141, %f31;
max.ftz.f32 %f102, %f101, %f100;
mul.ftz.f32 %f103, %f99, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f104, %f103;
add.ftz.f32 %f105, %f104, 0f3F800000;
div.approx.ftz.f32 %f106, %f99, %f105;
mul.ftz.f32 %f141, %f102, %f106;
bra.uni $L__BB159_37;
$L__BB159_35:
mul.ftz.f32 %f122, %f24, 0f3F000000;
mul.ftz.f32 %f123, %f24, 0f3D372713;
fma.rn.ftz.f32 %f124, %f24, %f123, 0f3F800000;
mul.ftz.f32 %f125, %f24, 0f3F4C422A;
mul.ftz.f32 %f126, %f125, %f124;
tanh.approx.f32 %f127, %f126;
add.ftz.f32 %f128, %f127, 0f3F800000;
mul.ftz.f32 %f129, %f122, %f128;
mul.ftz.f32 %f141, %f141, %f129;
bra.uni $L__BB159_37;
$L__BB159_34:
mov.f32 %f107, 0f40E00000;
min.ftz.f32 %f108, %f24, %f107;
min.ftz.f32 %f109, %f141, %f107;
mov.f32 %f110, 0fC0E00000;
max.ftz.f32 %f111, %f109, %f110;
mul.ftz.f32 %f112, %f108, 0f3FD9DB23;
mul.ftz.f32 %f113, %f112, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f114, %f113;
add.ftz.f32 %f115, %f114, 0f3F800000;
div.approx.ftz.f32 %f116, %f108, %f115;
add.ftz.f32 %f117, %f111, 0f3F800000;
mul.ftz.f32 %f141, %f117, %f116;
bra.uni $L__BB159_37;
$L__BB159_36:
mul.ftz.f32 %f141, %f141, %f24;
$L__BB159_37:
ld.param.u32 %r282, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r281, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
mov.u32 %r280, %ctaid.z;
mad.lo.s32 %r278, %r5, %r282, %r4;
mad.lo.s32 %r279, %r280, %r281, %r278;
selp.b64 %rd75, %rd25, %rd26, %p1;
cvta.to.global.u64 %rd76, %rd75;
mul.wide.u32 %rd77, %r279, 4;
add.s64 %rd78, %rd76, %rd77;
st.global.f32 [%rd78], %f141;
$L__BB159_38:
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<16>;
.reg .b16 %rs<22>;
.reg .f32 %f<76>;
.reg .b32 %r<312>;
.reg .b64 %rd<55>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd12, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
cvta.to.global.u64 %rd1, %rd15;
cvta.to.global.u64 %rd54, %rd14;
mov.u32 %r1, %tid.y;
shl.b32 %r44, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r44, %r2;
shr.u32 %r4, %r27, 8;
mov.u32 %r308, %ctaid.y;
setp.eq.s64 %p1, %rd12, 0;
@%p1 bra $L__BB160_2;
cvta.to.global.u64 %rd16, %rd12;
mul.wide.u32 %rd17, %r308, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r307, [%rd18];
mul.hi.u32 %r45, %r308, %r28;
add.s32 %r46, %r45, %r308;
shr.u32 %r47, %r46, %r29;
mul.lo.s32 %r48, %r47, %r30;
sub.s32 %r308, %r308, %r48;
bra.uni $L__BB160_3;
$L__BB160_2:
mul.hi.u32 %r49, %r308, %r32;
add.s32 %r50, %r49, %r308;
shr.u32 %r307, %r50, %r33;
$L__BB160_3:
mov.u32 %r11, %ctaid.z;
mul.hi.u32 %r51, %r11, %r38;
add.s32 %r52, %r51, %r11;
shr.u32 %r53, %r52, %r39;
mul.lo.s32 %r12, %r53, %r41;
mul.lo.s32 %r13, %r307, %r35;
mov.u32 %r54, %ctaid.x;
mul.lo.s32 %r14, %r54, %r31;
shr.s32 %r55, %r3, 31;
shr.u32 %r56, %r55, 28;
add.s32 %r57, %r3, %r56;
shr.s32 %r311, %r57, 4;
setp.ge.s32 %p2, %r311, %r4;
mov.f32 %f75, 0f00000000;
@%p2 bra $L__BB160_9;
mul.lo.s32 %r58, %r308, %r36;
cvt.u64.u32 %rd19, %r58;
and.b32 %r62, %r57, -16;
sub.s32 %r16, %r3, %r62;
shr.s32 %r63, %r16, 31;
shr.u32 %r64, %r63, 30;
add.s32 %r65, %r16, %r64;
shr.s32 %r66, %r65, 2;
shl.b32 %r67, %r66, 1;
shl.b32 %r68, %r66, 5;
and.b32 %r69, %r65, -4;
sub.s32 %r70, %r16, %r69;
shl.b32 %r71, %r70, 2;
add.s32 %r72, %r68, %r71;
cvt.s64.s32 %rd3, %r72;
and.b32 %r73, %r66, 1;
cvt.u64.u32 %rd4, %r73;
cvt.s64.s32 %rd20, %r67;
mul.lo.s32 %r74, %r11, %r42;
cvt.u64.u32 %rd21, %r74;
add.s64 %rd22, %rd21, %rd20;
add.s64 %rd5, %rd22, %rd19;
cvt.s64.s32 %rd6, %r70;
not.b32 %r75, %r311;
add.s32 %r17, %r4, %r75;
and.b32 %r76, %r17, 8;
setp.ne.s32 %p3, %r76, 0;
mov.f32 %f75, 0f00000000;
@%p3 bra $L__BB160_6;
setp.gt.s32 %p4, %r16, 7;
shl.b32 %r113, %r311, 3;
cvt.u64.u32 %rd23, %r113;
add.s32 %r114, %r13, %r14;
add.s32 %r115, %r114, %r12;
add.s32 %r116, %r115, %r311;
mul.wide.s32 %rd24, %r116, 144;
add.s64 %rd25, %rd54, %rd24;
add.s64 %rd26, %rd25, %rd3;
ld.global.nc.u32 %r117, [%rd26+16];
ld.global.nc.u32 %r118, [%rd26+32];
shl.b64 %rd27, %rd4, 1;
add.s64 %rd28, %rd25, %rd27;
ld.global.nc.u16 %rs1, [%rd28+4];
cvt.u32.u16 %r119, %rs1;
ld.global.nc.u16 %rs2, [%rd28+8];
cvt.u32.u16 %r120, %rs2;
ld.global.nc.u16 %rs3, [%rd28+12];
cvt.u32.u16 %r121, %rs3;
and.b32 %r122, %r119, 16191;
and.b32 %r123, %r121, 3855;
and.b32 %r124, %r119, 49344;
shr.u32 %r125, %r124, 2;
or.b32 %r126, %r123, %r125;
and.b32 %r127, %r120, 16191;
shr.u32 %r128, %r121, 4;
and.b32 %r129, %r128, 3855;
and.b32 %r130, %r120, 49344;
shr.u32 %r131, %r130, 2;
or.b32 %r132, %r129, %r131;
add.s64 %rd29, %rd5, %rd23;
mul.lo.s64 %rd30, %rd29, 36;
add.s64 %rd31, %rd1, %rd30;
ld.global.nc.u32 %r77, [%rd31];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f11, low;}
shl.b64 %rd32, %rd6, 2;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r81, [%rd33+4];
ld.global.nc.u32 %r85, [%rd33+20];
ld.global.nc.u32 %r78, [%rd31+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f12, low;}
ld.global.nc.u32 %r97, [%rd33+40];
ld.global.nc.u32 %r101, [%rd33+56];
and.b32 %r80, %r117, 252645135;
and.b32 %r84, %r118, 252645135;
mov.u32 %r106, 0;
dp4a.s32.s32 %r79, %r80, %r81, %r106;
dp4a.s32.s32 %r83, %r84, %r85, %r79;
mov.u32 %r108, 16843009;
dp4a.s32.s32 %r87, %r108, %r81, %r106;
dp4a.s32.s32 %r91, %r108, %r85, %r87;
selp.b32 %r133, %r126, %r122, %p4;
cvt.u16.u32 %rs4, %r133;
and.b32 %r134, %r133, 63;
mul.lo.s32 %r135, %r83, %r134;
cvt.rn.f32.s32 %f15, %r135;
fma.rn.ftz.f32 %f16, %f11, %f15, 0f00000000;
selp.b32 %r136, %r132, %r127, %p4;
cvt.u16.u32 %rs5, %r136;
and.b32 %r137, %r136, 63;
mul.lo.s32 %r138, %r91, %r137;
cvt.rn.f32.s32 %f17, %r138;
fma.rn.ftz.f32 %f18, %f11, %f17, 0f00000000;
shr.u32 %r139, %r117, 4;
and.b32 %r96, %r139, 252645135;
shr.u32 %r140, %r118, 4;
and.b32 %r100, %r140, 252645135;
dp4a.s32.s32 %r95, %r96, %r97, %r106;
dp4a.s32.s32 %r99, %r100, %r101, %r95;
dp4a.s32.s32 %r103, %r108, %r97, %r106;
dp4a.s32.s32 %r107, %r108, %r101, %r103;
shr.u16 %rs6, %rs4, 8;
cvt.u32.u16 %r141, %rs6;
mul.lo.s32 %r142, %r99, %r141;
cvt.rn.f32.s32 %f19, %r142;
fma.rn.ftz.f32 %f20, %f12, %f19, %f16;
shr.u16 %rs7, %rs5, 8;
cvt.u32.u16 %r143, %rs7;
mul.lo.s32 %r144, %r107, %r143;
cvt.rn.f32.s32 %f21, %r144;
fma.rn.ftz.f32 %f22, %f12, %f21, %f18;
ld.global.nc.u32 %r111, [%rd25];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f13, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f14, high;}
mul.ftz.f32 %f23, %f20, %f13;
mul.ftz.f32 %f24, %f22, %f14;
sub.ftz.f32 %f25, %f23, %f24;
add.ftz.f32 %f75, %f25, 0f00000000;
add.s32 %r311, %r311, 8;
$L__BB160_6:
and.b32 %r145, %r17, -8;
setp.eq.s32 %p5, %r145, 0;
@%p5 bra $L__BB160_9;
add.s32 %r146, %r311, %r12;
add.s32 %r147, %r146, %r13;
add.s32 %r148, %r147, %r14;
mul.wide.s32 %rd7, %r148, 144;
shl.b32 %r149, %r311, 3;
add.s32 %r310, %r149, 64;
shl.b64 %rd34, %rd4, 1;
or.b64 %rd35, %rd34, %rd7;
or.b64 %rd8, %rd35, 8;
add.s64 %rd36, %rd7, %rd3;
add.s64 %rd9, %rd36, 16;
$L__BB160_8:
add.s32 %r222, %r310, -64;
cvt.u64.u32 %rd37, %r222;
add.s64 %rd38, %rd54, %rd9;
ld.global.nc.u32 %r223, [%rd38];
ld.global.nc.u32 %r224, [%rd38+16];
add.s64 %rd39, %rd54, %rd8;
ld.global.nc.u16 %rs8, [%rd39+-4];
cvt.u32.u16 %r225, %rs8;
ld.global.nc.u16 %rs9, [%rd39];
cvt.u32.u16 %r226, %rs9;
ld.global.nc.u16 %rs10, [%rd39+4];
cvt.u32.u16 %r227, %rs10;
and.b32 %r228, %r225, 16191;
and.b32 %r229, %r227, 3855;
and.b32 %r230, %r225, 49344;
shr.u32 %r231, %r230, 2;
or.b32 %r232, %r229, %r231;
setp.gt.s32 %p6, %r16, 7;
and.b32 %r233, %r226, 16191;
shr.u32 %r234, %r227, 4;
and.b32 %r235, %r234, 3855;
and.b32 %r236, %r226, 49344;
shr.u32 %r237, %r236, 2;
or.b32 %r238, %r235, %r237;
add.s64 %rd40, %rd5, %rd37;
mul.lo.s64 %rd41, %rd40, 36;
add.s64 %rd42, %rd1, %rd41;
ld.global.nc.u32 %r150, [%rd42];
{.reg .f16 low,high;
mov.b32 {low,high},%r150;
cvt.f32.f16 %f26, low;}
shl.b64 %rd43, %rd6, 2;
add.s64 %rd44, %rd42, %rd43;
ld.global.nc.u32 %r154, [%rd44+4];
ld.global.nc.u32 %r158, [%rd44+20];
ld.global.nc.u32 %r151, [%rd42+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f27, low;}
ld.global.nc.u32 %r170, [%rd44+40];
ld.global.nc.u32 %r174, [%rd44+56];
add.s64 %rd45, %rd54, %rd7;
and.b32 %r153, %r223, 252645135;
and.b32 %r157, %r224, 252645135;
mov.u32 %r215, 0;
dp4a.s32.s32 %r152, %r153, %r154, %r215;
dp4a.s32.s32 %r156, %r157, %r158, %r152;
mov.u32 %r217, 16843009;
dp4a.s32.s32 %r160, %r217, %r154, %r215;
dp4a.s32.s32 %r164, %r217, %r158, %r160;
selp.b32 %r239, %r232, %r228, %p6;
cvt.u16.u32 %rs11, %r239;
and.b32 %r240, %r239, 63;
mul.lo.s32 %r241, %r156, %r240;
cvt.rn.f32.s32 %f34, %r241;
fma.rn.ftz.f32 %f35, %f26, %f34, 0f00000000;
selp.b32 %r242, %r238, %r233, %p6;
cvt.u16.u32 %rs12, %r242;
and.b32 %r243, %r242, 63;
mul.lo.s32 %r244, %r164, %r243;
cvt.rn.f32.s32 %f36, %r244;
fma.rn.ftz.f32 %f37, %f26, %f36, 0f00000000;
shr.u32 %r245, %r223, 4;
and.b32 %r169, %r245, 252645135;
shr.u32 %r246, %r224, 4;
and.b32 %r173, %r246, 252645135;
dp4a.s32.s32 %r168, %r169, %r170, %r215;
dp4a.s32.s32 %r172, %r173, %r174, %r168;
dp4a.s32.s32 %r176, %r217, %r170, %r215;
dp4a.s32.s32 %r180, %r217, %r174, %r176;
shr.u16 %rs13, %rs11, 8;
cvt.u32.u16 %r247, %rs13;
mul.lo.s32 %r248, %r172, %r247;
cvt.rn.f32.s32 %f38, %r248;
fma.rn.ftz.f32 %f39, %f27, %f38, %f35;
shr.u16 %rs14, %rs12, 8;
cvt.u32.u16 %r249, %rs14;
mul.lo.s32 %r250, %r180, %r249;
cvt.rn.f32.s32 %f40, %r250;
fma.rn.ftz.f32 %f41, %f27, %f40, %f37;
ld.global.nc.u32 %r184, [%rd45];
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f28, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r184;
cvt.f32.f16 %f29, high;}
mul.ftz.f32 %f42, %f39, %f28;
mul.ftz.f32 %f43, %f41, %f29;
sub.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f75, %f44;
ld.global.nc.u32 %r251, [%rd38+1152];
ld.global.nc.u32 %r252, [%rd38+1168];
ld.global.nc.u16 %rs15, [%rd39+1148];
cvt.u32.u16 %r253, %rs15;
ld.global.nc.u16 %rs16, [%rd39+1152];
cvt.u32.u16 %r254, %rs16;
ld.global.nc.u16 %rs17, [%rd39+1156];
cvt.u32.u16 %r255, %rs17;
and.b32 %r256, %r253, 16191;
and.b32 %r257, %r255, 3855;
and.b32 %r258, %r253, 49344;
shr.u32 %r259, %r258, 2;
or.b32 %r260, %r257, %r259;
and.b32 %r261, %r254, 16191;
shr.u32 %r262, %r255, 4;
and.b32 %r263, %r262, 3855;
and.b32 %r264, %r254, 49344;
shr.u32 %r265, %r264, 2;
or.b32 %r266, %r263, %r265;
cvt.u64.u32 %rd46, %r310;
add.s64 %rd47, %rd5, %rd46;
mul.lo.s64 %rd48, %rd47, 36;
add.s64 %rd49, %rd1, %rd48;
ld.global.nc.u32 %r186, [%rd49];
{.reg .f16 low,high;
mov.b32 {low,high},%r186;
cvt.f32.f16 %f30, low;}
add.s64 %rd50, %rd49, %rd43;
ld.global.nc.u32 %r190, [%rd50+4];
ld.global.nc.u32 %r194, [%rd50+20];
ld.global.nc.u32 %r187, [%rd49+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f31, low;}
ld.global.nc.u32 %r206, [%rd50+40];
ld.global.nc.u32 %r210, [%rd50+56];
and.b32 %r189, %r251, 252645135;
and.b32 %r193, %r252, 252645135;
dp4a.s32.s32 %r188, %r189, %r190, %r215;
dp4a.s32.s32 %r192, %r193, %r194, %r188;
dp4a.s32.s32 %r196, %r217, %r190, %r215;
dp4a.s32.s32 %r200, %r217, %r194, %r196;
selp.b32 %r267, %r260, %r256, %p6;
cvt.u16.u32 %rs18, %r267;
and.b32 %r268, %r267, 63;
mul.lo.s32 %r269, %r192, %r268;
cvt.rn.f32.s32 %f46, %r269;
fma.rn.ftz.f32 %f47, %f30, %f46, 0f00000000;
selp.b32 %r270, %r266, %r261, %p6;
cvt.u16.u32 %rs19, %r270;
and.b32 %r271, %r270, 63;
mul.lo.s32 %r272, %r200, %r271;
cvt.rn.f32.s32 %f48, %r272;
fma.rn.ftz.f32 %f49, %f30, %f48, 0f00000000;
shr.u32 %r273, %r251, 4;
and.b32 %r205, %r273, 252645135;
shr.u32 %r274, %r252, 4;
and.b32 %r209, %r274, 252645135;
dp4a.s32.s32 %r204, %r205, %r206, %r215;
dp4a.s32.s32 %r208, %r209, %r210, %r204;
dp4a.s32.s32 %r212, %r217, %r206, %r215;
dp4a.s32.s32 %r216, %r217, %r210, %r212;
shr.u16 %rs20, %rs18, 8;
cvt.u32.u16 %r275, %rs20;
mul.lo.s32 %r276, %r208, %r275;
cvt.rn.f32.s32 %f50, %r276;
fma.rn.ftz.f32 %f51, %f31, %f50, %f47;
shr.u16 %rs21, %rs19, 8;
cvt.u32.u16 %r277, %rs21;
mul.lo.s32 %r278, %r216, %r277;
cvt.rn.f32.s32 %f52, %r278;
fma.rn.ftz.f32 %f53, %f31, %f52, %f49;
ld.global.nc.u32 %r220, [%rd45+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f32, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r220;
cvt.f32.f16 %f33, high;}
mul.ftz.f32 %f54, %f51, %f32;
mul.ftz.f32 %f55, %f53, %f33;
sub.ftz.f32 %f56, %f54, %f55;
add.ftz.f32 %f75, %f45, %f56;
add.s64 %rd54, %rd54, 2304;
add.s32 %r310, %r310, 128;
add.s32 %r311, %r311, 16;
setp.lt.s32 %p7, %r311, %r4;
@%p7 bra $L__BB160_8;
$L__BB160_9:
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB160_11;
shl.b32 %r279, %r1, 7;
mov.u32 %r280, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r281, %r280, %r279;
shl.b32 %r282, %r2, 2;
add.s32 %r283, %r281, %r282;
st.shared.f32 [%r283+-128], %f75;
$L__BB160_11:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB160_14;
mov.u32 %r284, %ctaid.y;
mad.lo.s32 %r286, %r284, %r37, %r54;
mad.lo.s32 %r26, %r11, %r43, %r286;
shl.b32 %r287, %r2, 2;
mov.u32 %r288, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r289, %r288, %r287;
mov.u32 %r290, 2;
ld.shared.f32 %f57, [%r289];
add.ftz.f32 %f58, %f75, %f57;
ld.shared.f32 %f59, [%r289+128];
add.ftz.f32 %f60, %f58, %f59;
ld.shared.f32 %f61, [%r289+256];
add.ftz.f32 %f62, %f60, %f61;
mov.b32 %r291, %f62;
mov.u32 %r292, 31;
mov.u32 %r293, 16;
mov.u32 %r294, -1;
shfl.sync.bfly.b32 %r295|%p10, %r291, %r293, %r292, %r294;
mov.b32 %f63, %r295;
add.ftz.f32 %f64, %f62, %f63;
mov.b32 %r296, %f64;
mov.u32 %r297, 8;
shfl.sync.bfly.b32 %r298|%p11, %r296, %r297, %r292, %r294;
mov.b32 %f65, %r298;
add.ftz.f32 %f66, %f64, %f65;
mov.b32 %r299, %f66;
mov.u32 %r300, 4;
shfl.sync.bfly.b32 %r301|%p12, %r299, %r300, %r292, %r294;
mov.b32 %f67, %r301;
add.ftz.f32 %f68, %f66, %f67;
mov.b32 %r302, %f68;
shfl.sync.bfly.b32 %r303|%p13, %r302, %r290, %r292, %r294;
mov.b32 %f69, %r303;
add.ftz.f32 %f70, %f68, %f69;
mov.b32 %r304, %f70;
mov.u32 %r305, 1;
shfl.sync.bfly.b32 %r306|%p14, %r304, %r305, %r292, %r294;
mov.b32 %f71, %r306;
add.ftz.f32 %f7, %f70, %f71;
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<29>;
.reg .f32 %f<127>;
.reg .b32 %r<297>;
.reg .b64 %rd<88>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r49, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r49, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd25, 0;
mov.u32 %r50, %nctaid.y;
add.s32 %r51, %r50, -1;
mov.u32 %r52, %ctaid.y;
setp.eq.s32 %p4, %r52, %r51;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r52, %p1;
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
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r293, %r54, %r37;
$L__BB187_4:
setp.eq.s64 %p6, %rd19, 0;
mov.u32 %r294, %r5;
@%p6 bra $L__BB187_6;
mul.hi.u32 %r55, %r5, %r32;
add.s32 %r56, %r55, %r5;
shr.u32 %r57, %r56, %r33;
mul.lo.s32 %r58, %r57, %r34;
sub.s32 %r294, %r5, %r58;
$L__BB187_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd34, %rd26, %rd21, %p1;
cvta.to.global.u64 %rd3, %rd34;
selp.b32 %r12, %r5, %r293, %p6;
or.b32 %r59, %r2, %r1;
setp.ne.s32 %p8, %r59, 0;
mov.f32 %f120, 0f00000000;
mov.f32 %f116, %f120;
mov.f32 %f117, %f120;
@%p8 bra $L__BB187_11;
setp.eq.s64 %p9, %rd20, 0;
mov.f32 %f116, 0f00000000;
mov.f32 %f117, %f116;
@%p9 bra $L__BB187_9;
cvta.to.global.u64 %rd35, %rd20;
mul.lo.s32 %r60, %r11, %r47;
cvt.u64.u32 %rd36, %r60;
mul.lo.s32 %r61, %r12, %r41;
cvt.u64.u32 %rd37, %r61;
cvt.u64.u32 %rd38, %r2;
cvt.s64.s32 %rd39, %r4;
add.s64 %rd40, %rd38, %rd39;
add.s64 %rd41, %rd40, %rd36;
add.s64 %rd42, %rd41, %rd37;
shl.b64 %rd43, %rd42, 2;
add.s64 %rd44, %rd35, %rd43;
ld.global.f32 %f117, [%rd44];
$L__BB187_9:
setp.eq.s64 %p10, %rd22, 0;
setp.eq.s64 %p11, %rd21, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB187_11;
cvta.to.global.u64 %rd45, %rd22;
mul.lo.s32 %r62, %r11, %r47;
cvt.u64.u32 %rd46, %r62;
mul.lo.s32 %r63, %r12, %r41;
cvt.u64.u32 %rd47, %r63;
cvt.u64.u32 %rd48, %r2;
cvt.s64.s32 %rd49, %r4;
add.s64 %rd50, %rd48, %rd49;
add.s64 %rd51, %rd50, %rd46;
add.s64 %rd52, %rd51, %rd47;
shl.b64 %rd53, %rd52, 2;
add.s64 %rd54, %rd45, %rd53;
ld.global.f32 %f116, [%rd54];
$L__BB187_11:
shr.s32 %r64, %r3, 31;
shr.u32 %r65, %r64, 28;
add.s32 %r66, %r3, %r65;
shr.s32 %r296, %r66, 4;
shr.u32 %r67, %r31, 8;
setp.ge.s32 %p13, %r296, %r67;
mov.f32 %f122, %f120;
@%p13 bra $L__BB187_16;
and.b32 %r71, %r66, -16;
sub.s32 %r72, %r3, %r71;
shl.b32 %r73, %r72, 1;
shr.s32 %r74, %r72, 31;
shr.u32 %r75, %r74, 29;
add.s32 %r76, %r72, %r75;
shr.s32 %r77, %r76, 3;
shl.b32 %r78, %r77, 2;
shr.s32 %r79, %r73, 31;
shr.u32 %r80, %r79, 28;
add.s32 %r81, %r73, %r80;
and.b32 %r82, %r81, -16;
sub.s32 %r83, %r73, %r82;
shr.s32 %r84, %r83, 31;
shr.u32 %r85, %r84, 29;
add.s32 %r86, %r83, %r85;
shr.s32 %r87, %r86, 3;
add.s32 %r88, %r87, %r78;
and.b32 %r89, %r76, -8;
shr.u32 %r90, %r84, 30;
add.s32 %r91, %r83, %r90;
shr.s32 %r92, %r91, 2;
add.s32 %r93, %r92, %r89;
shl.b32 %r14, %r87, 1;
shr.u32 %r94, %r79, 29;
add.s32 %r95, %r73, %r94;
and.b32 %r96, %r95, -8;
sub.s32 %r97, %r73, %r96;
add.s32 %r98, %r89, %r97;
cvt.s64.s32 %rd55, %r93;
shl.b32 %r99, %r72, 2;
shl.b32 %r100, %r98, 1;
cvt.s64.s32 %rd6, %r97;
cvt.s64.s32 %rd7, %r88;
shl.b32 %r295, %r296, 3;
mul.wide.s32 %rd56, %r99, 2;
add.s64 %rd57, %rd1, %rd56;
add.s64 %rd8, %rd57, 6;
mul.hi.u32 %r101, %r11, %r42;
add.s32 %r102, %r101, %r11;
shr.u32 %r103, %r102, %r43;
mad.lo.s32 %r104, %r103, %r45, %r296;
mad.lo.s32 %r105, %r293, %r39, %r104;
mad.lo.s32 %r106, %r4, %r35, %r105;
mul.wide.s32 %rd87, %r106, 210;
add.s64 %rd10, %rd3, %rd56;
mul.wide.s32 %rd58, %r100, 2;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd11, %rd59, 134;
add.s64 %rd60, %rd1, %rd55;
add.s64 %rd12, %rd60, 196;
add.s64 %rd61, %rd3, %rd58;
add.s64 %rd13, %rd61, 128;
add.s64 %rd62, %rd3, %rd55;
add.s64 %rd14, %rd62, 192;
mul.lo.s32 %r107, %r294, %r40;
cvt.u64.u32 %rd63, %r107;
mul.lo.s32 %r108, %r11, %r46;
cvt.u64.u32 %rd64, %r108;
add.s64 %rd15, %rd63, %rd64;
mov.f32 %f122, 0f00000000;
cvta.to.global.u64 %rd65, %rd18;
shl.b64 %rd73, %rd6, 2;
mov.f32 %f120, %f122;
$L__BB187_13:
cvt.u64.u32 %rd66, %r295;
add.s64 %rd67, %rd15, %rd66;
add.s64 %rd68, %rd8, %rd87;
ld.global.nc.u16 %rs10, [%rd68+-6];
ld.global.nc.u16 %rs11, [%rd68+-4];
mov.b32 %r143, {%rs10, %rs11};
add.s64 %rd69, %rd11, %rd87;
ld.global.nc.u16 %rs12, [%rd69+-6];
ld.global.nc.u16 %rs13, [%rd69+-4];
mov.b32 %r144, {%rs12, %rs13};
shr.s32 %r145, %r144, %r14;
ld.global.nc.u16 %rs14, [%rd68+-2];
ld.global.nc.u16 %rs15, [%rd68];
mov.b32 %r146, {%rs14, %rs15};
ld.global.nc.u16 %rs16, [%rd69+-2];
ld.global.nc.u16 %rs17, [%rd69];
mov.b32 %r147, {%rs16, %rs17};
shr.s32 %r148, %r147, %r14;
add.s64 %rd70, %rd67, %rd7;
mul.lo.s64 %rd71, %rd70, 36;
add.s64 %rd72, %rd65, %rd71;
add.s64 %rd74, %rd72, %rd73;
ld.global.nc.u32 %r18, [%rd74+4];
ld.global.nc.u32 %r19, [%rd74+8];
ld.global.nc.u32 %r20, [%rd72];
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f40, low;}
ld.global.nc.u32 %r21, [%rd74+76];
ld.global.nc.u32 %r22, [%rd74+80];
ld.global.nc.u32 %r23, [%rd72+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f41, low;}
add.s64 %rd75, %rd1, %rd87;
ld.global.nc.u16 %rs9, [%rd75+208];
{ cvt.f32.f16 %f42, %rs9;}
add.s64 %rd76, %rd12, %rd87;
ld.global.nc.u8 %rs18, [%rd76+-4];
cvt.u32.u16 %r149, %rs18;
cvt.s32.s8 %r150, %r149;
and.b32 %r151, %r143, 252645135;
shl.b32 %r152, %r145, 4;
and.b32 %r153, %r152, 808464432;
or.b32 %r112, %r153, %r151;
mov.u32 %r130, 0;
dp4a.s32.s32 %r111, %r112, %r18, %r130;
mov.u32 %r140, -522133280;
dp4a.s32.s32 %r115, %r140, %r18, %r111;
and.b32 %r154, %r146, 252645135;
shl.b32 %r155, %r148, 4;
and.b32 %r156, %r155, 808464432;
or.b32 %r120, %r156, %r154;
dp4a.s32.s32 %r119, %r120, %r19, %r115;
dp4a.s32.s32 %r123, %r140, %r19, %r119;
mul.lo.s32 %r157, %r123, %r150;
cvt.rn.f32.s32 %f43, %r157;
ld.global.nc.u8 %rs19, [%rd76];
cvt.u32.u16 %r158, %rs19;
cvt.s32.s8 %r159, %r158;
fma.rn.ftz.f32 %f44, %f40, %f43, 0f00000000;
shr.u32 %r160, %r143, 4;
and.b32 %r161, %r160, 252645135;
and.b32 %r162, %r145, 808464432;
or.b32 %r128, %r162, %r161;
dp4a.s32.s32 %r127, %r128, %r21, %r130;
dp4a.s32.s32 %r131, %r140, %r21, %r127;
shr.u32 %r163, %r146, 4;
and.b32 %r164, %r163, 252645135;
and.b32 %r165, %r148, 808464432;
or.b32 %r136, %r165, %r164;
dp4a.s32.s32 %r135, %r136, %r22, %r131;
dp4a.s32.s32 %r139, %r140, %r22, %r135;
mul.lo.s32 %r166, %r139, %r159;
cvt.rn.f32.s32 %f45, %r166;
fma.rn.ftz.f32 %f46, %f41, %f45, %f44;
fma.rn.ftz.f32 %f122, %f42, %f46, %f122;
setp.eq.s64 %p14, %rd21, 0;
@%p14 bra $L__BB187_15;
add.s64 %rd77, %rd10, %rd87;
ld.global.u16 %rs21, [%rd77];
ld.global.u16 %rs22, [%rd77+2];
mov.b32 %r201, {%rs21, %rs22};
add.s64 %rd78, %rd13, %rd87;
ld.global.u16 %rs23, [%rd78];
ld.global.u16 %rs24, [%rd78+2];
mov.b32 %r202, {%rs23, %rs24};
shr.s32 %r203, %r202, %r14;
ld.global.u16 %rs25, [%rd77+4];
ld.global.u16 %rs26, [%rd77+6];
mov.b32 %r204, {%rs25, %rs26};
ld.global.u16 %rs27, [%rd78+4];
ld.global.u16 %rs28, [%rd78+6];
mov.b32 %r205, {%rs27, %rs28};
shr.s32 %r206, %r205, %r14;
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f48, low;}
add.s64 %rd79, %rd3, %rd87;
ld.global.u16 %rs20, [%rd79+208];
{ cvt.f32.f16 %f49, %rs20;}
add.s64 %rd80, %rd14, %rd87;
ld.global.s8 %r207, [%rd80];
and.b32 %r208, %r201, 252645135;
shl.b32 %r209, %r203, 4;
and.b32 %r210, %r209, 808464432;
or.b32 %r170, %r210, %r208;
dp4a.s32.s32 %r169, %r170, %r18, %r130;
dp4a.s32.s32 %r173, %r140, %r18, %r169;
and.b32 %r211, %r204, 252645135;
shl.b32 %r212, %r206, 4;
and.b32 %r213, %r212, 808464432;
or.b32 %r178, %r213, %r211;
dp4a.s32.s32 %r177, %r178, %r19, %r173;
dp4a.s32.s32 %r181, %r140, %r19, %r177;
mul.lo.s32 %r214, %r181, %r207;
cvt.rn.f32.s32 %f50, %r214;
ld.global.s8 %r215, [%rd80+4];
fma.rn.ftz.f32 %f51, %f47, %f50, 0f00000000;
shr.u32 %r216, %r201, 4;
and.b32 %r217, %r216, 252645135;
and.b32 %r218, %r203, 808464432;
or.b32 %r186, %r218, %r217;
dp4a.s32.s32 %r185, %r186, %r21, %r130;
dp4a.s32.s32 %r189, %r140, %r21, %r185;
shr.u32 %r219, %r204, 4;
and.b32 %r220, %r219, 252645135;
and.b32 %r221, %r206, 808464432;
or.b32 %r194, %r221, %r220;
dp4a.s32.s32 %r193, %r194, %r22, %r189;
dp4a.s32.s32 %r197, %r140, %r22, %r193;
mul.lo.s32 %r222, %r197, %r215;
cvt.rn.f32.s32 %f52, %r222;
fma.rn.ftz.f32 %f53, %f48, %f52, %f51;
fma.rn.ftz.f32 %f120, %f49, %f53, %f120;
$L__BB187_15:
add.s32 %r295, %r295, 64;
add.s64 %rd87, %rd87, 1680;
add.s32 %r296, %r296, 8;
setp.lt.s32 %p15, %r296, %r67;
@%p15 bra $L__BB187_13;
$L__BB187_16:
setp.eq.s32 %p16, %r1, 0;
@%p16 bra $L__BB187_19;
setp.eq.s64 %p17, %rd21, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r227, %r1, 7;
mov.u32 %r228, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r229, %r228, %r227;
shl.b32 %r230, %r2, 2;
add.s32 %r231, %r229, %r230;
st.shared.f32 [%r231+-128], %f122;
@%p17 bra $L__BB187_19;
shl.b32 %r233, %r26, 7;
mov.u32 %r234, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r235, %r234, %r233;
add.s32 %r237, %r235, %r230;
st.shared.f32 [%r237], %f120;
$L__BB187_19:
setp.ne.s32 %p18, %r1, 0;
bar.sync 0;
@%p18 bra $L__BB187_38;
setp.ne.s64 %p19, %rd21, 0;
shl.b32 %r240, %r2, 2;
mov.u32 %r241, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r27, %r241, %r240;
ld.shared.f32 %f54, [%r27];
add.ftz.f32 %f13, %f122, %f54;
@%p19 bra $L__BB187_22;
bra.uni $L__BB187_21;
$L__BB187_22:
mov.u32 %r244, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r245, %r244, %r240;
ld.shared.f32 %f58, [%r245];
add.ftz.f32 %f59, %f120, %f58;
ld.shared.f32 %f60, [%r27+128];
add.ftz.f32 %f61, %f13, %f60;
ld.shared.f32 %f62, [%r245+128];
add.ftz.f32 %f63, %f59, %f62;
ld.shared.f32 %f64, [%r27+256];
add.ftz.f32 %f124, %f61, %f64;
ld.shared.f32 %f65, [%r245+256];
add.ftz.f32 %f120, %f63, %f65;
bra.uni $L__BB187_23;
$L__BB187_21:
ld.shared.f32 %f55, [%r27+128];
add.ftz.f32 %f56, %f13, %f55;
ld.shared.f32 %f57, [%r27+256];
add.ftz.f32 %f124, %f56, %f57;
$L__BB187_23:
mov.b32 %r246, %f124;
mov.u32 %r247, 31;
mov.u32 %r248, 16;
mov.u32 %r249, -1;
shfl.sync.bfly.b32 %r250|%p20, %r246, %r248, %r247, %r249;
mov.b32 %f66, %r250;
add.ftz.f32 %f67, %f124, %f66;
mov.b32 %r251, %f67;
mov.u32 %r252, 8;
shfl.sync.bfly.b32 %r253|%p21, %r251, %r252, %r247, %r249;
mov.b32 %f68, %r253;
add.ftz.f32 %f69, %f67, %f68;
mov.b32 %r254, %f69;
mov.u32 %r255, 4;
shfl.sync.bfly.b32 %r256|%p22, %r254, %r255, %r247, %r249;
mov.b32 %f70, %r256;
add.ftz.f32 %f71, %f69, %f70;
mov.b32 %r257, %f71;
mov.u32 %r258, 2;
shfl.sync.bfly.b32 %r259|%p23, %r257, %r258, %r247, %r249;
mov.b32 %f72, %r259;
add.ftz.f32 %f19, %f71, %f72;
mov.b32 %r260, %f19;
mov.u32 %r261, 1;
shfl.sync.bfly.b32 %r28|%p2, %r260, %r261, %r247, %r249;
setp.eq.s64 %p24, %rd21, 0;
@%p24 bra $L__BB187_25;
mov.b32 %r262, %f120;
shfl.sync.bfly.b32 %r266|%p25, %r262, %r248, %r247, %r249;
mov.b32 %f73, %r266;
add.ftz.f32 %f74, %f120, %f73;
mov.b32 %r267, %f74;
shfl.sync.bfly.b32 %r269|%p26, %r267, %r252, %r247, %r249;
mov.b32 %f75, %r269;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r270, %f76;
shfl.sync.bfly.b32 %r272|%p27, %r270, %r255, %r247, %r249;
mov.b32 %f77, %r272;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r273, %f78;
shfl.sync.bfly.b32 %r275|%p28, %r273, %r258, %r247, %r249;
mov.b32 %f79, %r275;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r276, %f80;
shfl.sync.bfly.b32 %r278|%p29, %r276, %r261, %r247, %r249;
mov.b32 %f81, %r278;
add.ftz.f32 %f120, %f80, %f81;
$L__BB187_25:
setp.ne.s32 %p30, %r2, 0;
mov.b32 %f82, %r28;
add.ftz.f32 %f22, %f19, %f82;
@%p30 bra $L__BB187_38;
add.ftz.f32 %f126, %f117, %f22;
@%p24 bra $L__BB187_37;
add.ftz.f32 %f24, %f116, %f120;
setp.gt.s32 %p32, %r29, 2;
@%p32 bra $L__BB187_31;
setp.eq.s32 %p35, %r29, 1;
@%p35 bra $L__BB187_35;
setp.eq.s32 %p36, %r29, 2;
@%p36 bra $L__BB187_30;
bra.uni $L__BB187_36;
$L__BB187_30:
mul.ftz.f32 %f102, %f24, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f24, %f104;
mul.ftz.f32 %f126, %f126, %f105;
bra.uni $L__BB187_37;
$L__BB187_31:
setp.eq.s32 %p33, %r29, 3;
@%p33 bra $L__BB187_34;
setp.ne.s32 %p34, %r29, 6;
@%p34 bra $L__BB187_36;
ld.param.f32 %f114, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
min.ftz.f32 %f83, %f24, %f114;
neg.ftz.f32 %f84, %f114;
min.ftz.f32 %f85, %f126, %f114;
max.ftz.f32 %f86, %f85, %f84;
mul.ftz.f32 %f87, %f83, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f88, %f87;
add.ftz.f32 %f89, %f88, 0f3F800000;
div.approx.ftz.f32 %f90, %f83, %f89;
mul.ftz.f32 %f126, %f86, %f90;
bra.uni $L__BB187_37;
$L__BB187_35:
mul.ftz.f32 %f106, %f24, 0f3F000000;
mul.ftz.f32 %f107, %f24, 0f3D372713;
fma.rn.ftz.f32 %f108, %f24, %f107, 0f3F800000;
mul.ftz.f32 %f109, %f24, 0f3F4C422A;
mul.ftz.f32 %f110, %f109, %f108;
tanh.approx.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
mul.ftz.f32 %f113, %f106, %f112;
mul.ftz.f32 %f126, %f126, %f113;
bra.uni $L__BB187_37;
$L__BB187_34:
mov.f32 %f91, 0f40E00000;
min.ftz.f32 %f92, %f24, %f91;
min.ftz.f32 %f93, %f126, %f91;
mov.f32 %f94, 0fC0E00000;
max.ftz.f32 %f95, %f93, %f94;
mul.ftz.f32 %f96, %f92, 0f3FD9DB23;
mul.ftz.f32 %f97, %f96, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f98, %f97;
add.ftz.f32 %f99, %f98, 0f3F800000;
div.approx.ftz.f32 %f100, %f92, %f99;
add.ftz.f32 %f101, %f95, 0f3F800000;
mul.ftz.f32 %f126, %f101, %f100;
bra.uni $L__BB187_37;
$L__BB187_36:
mul.ftz.f32 %f126, %f126, %f24;
$L__BB187_37:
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
st.global.f32 [%rd84], %f126;
$L__BB187_38:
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .f32 %f<31>;
.reg .b32 %r<179>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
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
shl.b32 %r37, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r37, %r2;
mov.u32 %r4, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB188_2;
cvta.to.global.u64 %rd17, %rd15;
mul.wide.u32 %rd18, %r4, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r175, [%rd19];
mul.hi.u32 %r38, %r4, %r21;
add.s32 %r39, %r38, %r4;
shr.u32 %r40, %r39, %r22;
mul.lo.s32 %r41, %r40, %r23;
sub.s32 %r176, %r4, %r41;
bra.uni $L__BB188_3;
$L__BB188_2:
mul.hi.u32 %r42, %r4, %r25;
add.s32 %r43, %r42, %r4;
shr.u32 %r175, %r43, %r26;
mov.u32 %r176, %r4;
$L__BB188_3:
mov.u32 %r10, %ctaid.z;
shr.s32 %r44, %r3, 31;
shr.u32 %r45, %r44, 28;
add.s32 %r46, %r3, %r45;
shr.s32 %r178, %r46, 4;
shr.u32 %r47, %r20, 8;
setp.ge.s32 %p2, %r178, %r47;
mov.f32 %f30, 0f00000000;
@%p2 bra $L__BB188_6;
cvta.to.global.u64 %rd20, %rd13;
and.b32 %r51, %r46, -16;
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
shl.b32 %r12, %r67, 1;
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
shl.b32 %r177, %r178, 3;
mul.hi.u32 %r81, %r10, %r31;
add.s32 %r82, %r81, %r10;
shr.u32 %r83, %r82, %r32;
mad.lo.s32 %r84, %r83, %r34, %r178;
mad.lo.s32 %r85, %r175, %r28, %r84;
mov.u32 %r86, %ctaid.x;
mad.lo.s32 %r87, %r86, %r24, %r85;
mul.wide.s32 %rd22, %r87, 210;
add.s64 %rd23, %rd22, %rd21;
add.s64 %rd24, %rd20, %rd23;
add.s64 %rd42, %rd24, 196;
add.s64 %rd41, %rd20, %rd22;
mul.wide.s32 %rd25, %r79, 2;
or.b64 %rd5, %rd25, 6;
mul.wide.s32 %rd26, %r80, 2;
add.s64 %rd6, %rd26, 128;
cvta.to.global.u64 %rd7, %rd14;
mul.lo.s32 %r88, %r176, %r29;
cvt.u64.u32 %rd27, %r88;
mul.lo.s32 %r89, %r10, %r35;
cvt.u64.u32 %rd28, %r89;
add.s64 %rd8, %rd27, %rd28;
mov.f32 %f30, 0f00000000;
shl.b64 %rd36, %rd1, 2;
$L__BB188_5:
cvt.u64.u32 %rd29, %r177;
add.s64 %rd30, %rd8, %rd29;
add.s64 %rd31, %rd41, %rd5;
ld.global.nc.u16 %rs2, [%rd31+-6];
ld.global.nc.u16 %rs3, [%rd31+-4];
mov.b32 %r124, {%rs2, %rs3};
add.s64 %rd32, %rd41, %rd6;
ld.global.nc.u16 %rs4, [%rd32];
ld.global.nc.u16 %rs5, [%rd32+2];
mov.b32 %r125, {%rs4, %rs5};
shr.s32 %r126, %r125, %r12;
ld.global.nc.u16 %rs6, [%rd31+-2];
ld.global.nc.u16 %rs7, [%rd31];
mov.b32 %r127, {%rs6, %rs7};
ld.global.nc.u16 %rs8, [%rd32+4];
ld.global.nc.u16 %rs9, [%rd32+6];
mov.b32 %r128, {%rs8, %rs9};
shr.s32 %r129, %r128, %r12;
add.s64 %rd33, %rd30, %rd2;
mul.lo.s64 %rd34, %rd33, 36;
add.s64 %rd35, %rd7, %rd34;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.u32 %r94, [%rd37+4];
ld.global.nc.u32 %r102, [%rd37+8];
ld.global.nc.u32 %r90, [%rd35];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r110, [%rd37+76];
ld.global.nc.u32 %r118, [%rd37+80];
ld.global.nc.u32 %r91, [%rd35+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd41+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd42+-4];
cvt.u32.u16 %r130, %rs10;
cvt.s32.s8 %r131, %r130;
and.b32 %r132, %r124, 252645135;
shl.b32 %r133, %r126, 4;
and.b32 %r134, %r133, 808464432;
or.b32 %r93, %r134, %r132;
mov.u32 %r111, 0;
dp4a.s32.s32 %r92, %r93, %r94, %r111;
mov.u32 %r121, -522133280;
dp4a.s32.s32 %r96, %r121, %r94, %r92;
and.b32 %r135, %r127, 252645135;
shl.b32 %r136, %r129, 4;
and.b32 %r137, %r136, 808464432;
or.b32 %r101, %r137, %r135;
dp4a.s32.s32 %r100, %r101, %r102, %r96;
dp4a.s32.s32 %r104, %r121, %r102, %r100;
mul.lo.s32 %r138, %r104, %r131;
cvt.rn.f32.s32 %f10, %r138;
ld.global.nc.u8 %rs11, [%rd42];
cvt.u32.u16 %r139, %rs11;
cvt.s32.s8 %r140, %r139;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r141, %r124, 4;
and.b32 %r142, %r141, 252645135;
and.b32 %r143, %r126, 808464432;
or.b32 %r109, %r143, %r142;
dp4a.s32.s32 %r108, %r109, %r110, %r111;
dp4a.s32.s32 %r112, %r121, %r110, %r108;
shr.u32 %r144, %r127, 4;
and.b32 %r145, %r144, 252645135;
and.b32 %r146, %r129, 808464432;
or.b32 %r117, %r146, %r145;
dp4a.s32.s32 %r116, %r117, %r118, %r112;
dp4a.s32.s32 %r120, %r121, %r118, %r116;
mul.lo.s32 %r147, %r120, %r140;
cvt.rn.f32.s32 %f12, %r147;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f30, %f9, %f13, %f30;
add.s32 %r177, %r177, 64;
add.s64 %rd42, %rd42, 1680;
add.s64 %rd41, %rd41, 1680;
add.s32 %r178, %r178, 8;
setp.lt.s32 %p3, %r178, %r47;
@%p3 bra $L__BB188_5;
$L__BB188_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB188_8;
shl.b32 %r148, %r1, 7;
mov.u32 %r149, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r150, %r149, %r148;
shl.b32 %r151, %r2, 2;
add.s32 %r152, %r150, %r151;
st.shared.f32 [%r152+-128], %f30;
$L__BB188_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB188_11;
mov.u32 %r153, %ctaid.x;
mad.lo.s32 %r154, %r4, %r30, %r153;
mad.lo.s32 %r19, %r10, %r36, %r154;
shl.b32 %r155, %r2, 2;
mov.u32 %r156, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r157, %r156, %r155;
mov.u32 %r158, 2;
ld.shared.f32 %f14, [%r157];
add.ftz.f32 %f15, %f30, %f14;
ld.shared.f32 %f16, [%r157+128];
add.ftz.f32 %f17, %f15, %f16;
ld.shared.f32 %f18, [%r157+256];
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r159, %f19;
mov.u32 %r160, 31;
mov.u32 %r161, 16;
mov.u32 %r162, -1;
shfl.sync.bfly.b32 %r163|%p6, %r159, %r161, %r160, %r162;
mov.b32 %f20, %r163;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r164, %f21;
mov.u32 %r165, 8;
shfl.sync.bfly.b32 %r166|%p7, %r164, %r165, %r160, %r162;
mov.b32 %f22, %r166;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r167, %f23;
mov.u32 %r168, 4;
shfl.sync.bfly.b32 %r169|%p8, %r167, %r168, %r160, %r162;
mov.b32 %f24, %r169;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r170, %f25;
shfl.sync.bfly.b32 %r171|%p9, %r170, %r158, %r160, %r162;
mov.b32 %f26, %r171;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r172, %f27;
mov.u32 %r173, 1;
shfl.sync.bfly.b32 %r174|%p10, %r172, %r173, %r160, %r162;
mov.b32 %f28, %r174;
add.ftz.f32 %f4, %f27, %f28;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB188_11;
cvta.to.global.u64 %rd38, %rd16;
mul.wide.u32 %rd39, %r19, 4;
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<41>;
.reg .b16 %rs<29>;
.reg .f32 %f<127>;
.reg .b32 %r<297>;
.reg .b64 %rd<88>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate[384];
ld.param.u64 %rd29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_7];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_11];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_12];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_13];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_15];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_16];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_17];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14+4];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_14];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_10];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+8];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6+4];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_6];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+56];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+48];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+40];
ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+16];
ld.param.u64 %rd21, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+8];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r49, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r49, %r2;
mov.u32 %r4, %ctaid.x;
setp.ne.s64 %p3, %rd25, 0;
mov.u32 %r50, %nctaid.y;
add.s32 %r51, %r50, -1;
mov.u32 %r52, %ctaid.y;
setp.eq.s32 %p4, %r52, %r51;
and.pred %p1, %p4, %p3;
selp.b32 %r5, 0, %r52, %p1;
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
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r293, %r54, %r37;
$L__BB189_4:
setp.eq.s64 %p6, %rd19, 0;
mov.u32 %r294, %r5;
@%p6 bra $L__BB189_6;
mul.hi.u32 %r55, %r5, %r32;
add.s32 %r56, %r55, %r5;
shr.u32 %r57, %r56, %r33;
mul.lo.s32 %r58, %r57, %r34;
sub.s32 %r294, %r5, %r58;
$L__BB189_6:
mov.u32 %r11, %ctaid.z;
selp.b64 %rd34, %rd26, %rd21, %p1;
cvta.to.global.u64 %rd3, %rd34;
selp.b32 %r12, %r5, %r293, %p6;
or.b32 %r59, %r2, %r1;
setp.ne.s32 %p8, %r59, 0;
mov.f32 %f120, 0f00000000;
mov.f32 %f116, %f120;
mov.f32 %f117, %f120;
@%p8 bra $L__BB189_11;
setp.eq.s64 %p9, %rd20, 0;
mov.f32 %f116, 0f00000000;
mov.f32 %f117, %f116;
@%p9 bra $L__BB189_9;
cvta.to.global.u64 %rd35, %rd20;
mul.lo.s32 %r60, %r11, %r47;
cvt.u64.u32 %rd36, %r60;
mul.lo.s32 %r61, %r12, %r41;
cvt.u64.u32 %rd37, %r61;
cvt.u64.u32 %rd38, %r2;
cvt.s64.s32 %rd39, %r4;
add.s64 %rd40, %rd38, %rd39;
add.s64 %rd41, %rd40, %rd36;
add.s64 %rd42, %rd41, %rd37;
shl.b64 %rd43, %rd42, 2;
add.s64 %rd44, %rd35, %rd43;
ld.global.f32 %f117, [%rd44];
$L__BB189_9:
setp.eq.s64 %p10, %rd22, 0;
setp.eq.s64 %p11, %rd21, 0;
or.pred %p12, %p10, %p11;
@%p12 bra $L__BB189_11;
cvta.to.global.u64 %rd45, %rd22;
mul.lo.s32 %r62, %r11, %r47;
cvt.u64.u32 %rd46, %r62;
mul.lo.s32 %r63, %r12, %r41;
cvt.u64.u32 %rd47, %r63;
cvt.u64.u32 %rd48, %r2;
cvt.s64.s32 %rd49, %r4;
add.s64 %rd50, %rd48, %rd49;
add.s64 %rd51, %rd50, %rd46;
add.s64 %rd52, %rd51, %rd47;
shl.b64 %rd53, %rd52, 2;
add.s64 %rd54, %rd45, %rd53;
ld.global.f32 %f116, [%rd54];
$L__BB189_11:
shr.s32 %r64, %r3, 31;
shr.u32 %r65, %r64, 28;
add.s32 %r66, %r3, %r65;
shr.s32 %r296, %r66, 4;
shr.u32 %r67, %r31, 8;
setp.ge.s32 %p13, %r296, %r67;
mov.f32 %f122, %f120;
@%p13 bra $L__BB189_16;
and.b32 %r71, %r66, -16;
sub.s32 %r72, %r3, %r71;
shl.b32 %r73, %r72, 1;
shr.s32 %r74, %r72, 31;
shr.u32 %r75, %r74, 29;
add.s32 %r76, %r72, %r75;
shr.s32 %r77, %r76, 3;
shl.b32 %r78, %r77, 2;
shr.s32 %r79, %r73, 31;
shr.u32 %r80, %r79, 28;
add.s32 %r81, %r73, %r80;
and.b32 %r82, %r81, -16;
sub.s32 %r83, %r73, %r82;
shr.s32 %r84, %r83, 31;
shr.u32 %r85, %r84, 29;
add.s32 %r86, %r83, %r85;
shr.s32 %r87, %r86, 3;
add.s32 %r88, %r87, %r78;
and.b32 %r89, %r76, -8;
shr.u32 %r90, %r84, 30;
add.s32 %r91, %r83, %r90;
shr.s32 %r92, %r91, 2;
add.s32 %r93, %r92, %r89;
shl.b32 %r14, %r87, 1;
shr.u32 %r94, %r79, 29;
add.s32 %r95, %r73, %r94;
and.b32 %r96, %r95, -8;
sub.s32 %r97, %r73, %r96;
add.s32 %r98, %r89, %r97;
cvt.s64.s32 %rd55, %r93;
shl.b32 %r99, %r72, 2;
shl.b32 %r100, %r98, 1;
cvt.s64.s32 %rd6, %r97;
cvt.s64.s32 %rd7, %r88;
shl.b32 %r295, %r296, 3;
mul.wide.s32 %rd56, %r99, 2;
add.s64 %rd57, %rd1, %rd56;
add.s64 %rd8, %rd57, 6;
mul.hi.u32 %r101, %r11, %r42;
add.s32 %r102, %r101, %r11;
shr.u32 %r103, %r102, %r43;
mad.lo.s32 %r104, %r103, %r45, %r296;
mad.lo.s32 %r105, %r293, %r39, %r104;
mad.lo.s32 %r106, %r4, %r35, %r105;
mul.wide.s32 %rd87, %r106, 210;
add.s64 %rd10, %rd3, %rd56;
mul.wide.s32 %rd58, %r100, 2;
add.s64 %rd59, %rd1, %rd58;
add.s64 %rd11, %rd59, 134;
add.s64 %rd60, %rd1, %rd55;
add.s64 %rd12, %rd60, 196;
add.s64 %rd61, %rd3, %rd58;
add.s64 %rd13, %rd61, 128;
add.s64 %rd62, %rd3, %rd55;
add.s64 %rd14, %rd62, 192;
mul.lo.s32 %r107, %r294, %r40;
cvt.u64.u32 %rd63, %r107;
mul.lo.s32 %r108, %r11, %r46;
cvt.u64.u32 %rd64, %r108;
add.s64 %rd15, %rd63, %rd64;
mov.f32 %f122, 0f00000000;
cvta.to.global.u64 %rd65, %rd18;
shl.b64 %rd73, %rd6, 2;
mov.f32 %f120, %f122;
$L__BB189_13:
cvt.u64.u32 %rd66, %r295;
add.s64 %rd67, %rd15, %rd66;
add.s64 %rd68, %rd8, %rd87;
ld.global.nc.u16 %rs10, [%rd68+-6];
ld.global.nc.u16 %rs11, [%rd68+-4];
mov.b32 %r143, {%rs10, %rs11};
add.s64 %rd69, %rd11, %rd87;
ld.global.nc.u16 %rs12, [%rd69+-6];
ld.global.nc.u16 %rs13, [%rd69+-4];
mov.b32 %r144, {%rs12, %rs13};
shr.s32 %r145, %r144, %r14;
ld.global.nc.u16 %rs14, [%rd68+-2];
ld.global.nc.u16 %rs15, [%rd68];
mov.b32 %r146, {%rs14, %rs15};
ld.global.nc.u16 %rs16, [%rd69+-2];
ld.global.nc.u16 %rs17, [%rd69];
mov.b32 %r147, {%rs16, %rs17};
shr.s32 %r148, %r147, %r14;
add.s64 %rd70, %rd67, %rd7;
mul.lo.s64 %rd71, %rd70, 36;
add.s64 %rd72, %rd65, %rd71;
add.s64 %rd74, %rd72, %rd73;
ld.global.nc.u32 %r18, [%rd74+4];
ld.global.nc.u32 %r19, [%rd74+8];
ld.global.nc.u32 %r20, [%rd72];
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f40, low;}
ld.global.nc.u32 %r21, [%rd74+76];
ld.global.nc.u32 %r22, [%rd74+80];
ld.global.nc.u32 %r23, [%rd72+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f41, low;}
add.s64 %rd75, %rd1, %rd87;
ld.global.nc.u16 %rs9, [%rd75+208];
{ cvt.f32.f16 %f42, %rs9;}
add.s64 %rd76, %rd12, %rd87;
ld.global.nc.u8 %rs18, [%rd76+-4];
cvt.u32.u16 %r149, %rs18;
cvt.s32.s8 %r150, %r149;
and.b32 %r151, %r143, 252645135;
shl.b32 %r152, %r145, 4;
and.b32 %r153, %r152, 808464432;
or.b32 %r112, %r153, %r151;
mov.u32 %r130, 0;
dp4a.s32.s32 %r111, %r112, %r18, %r130;
mov.u32 %r140, -522133280;
dp4a.s32.s32 %r115, %r140, %r18, %r111;
and.b32 %r154, %r146, 252645135;
shl.b32 %r155, %r148, 4;
and.b32 %r156, %r155, 808464432;
or.b32 %r120, %r156, %r154;
dp4a.s32.s32 %r119, %r120, %r19, %r115;
dp4a.s32.s32 %r123, %r140, %r19, %r119;
mul.lo.s32 %r157, %r123, %r150;
cvt.rn.f32.s32 %f43, %r157;
ld.global.nc.u8 %rs19, [%rd76];
cvt.u32.u16 %r158, %rs19;
cvt.s32.s8 %r159, %r158;
fma.rn.ftz.f32 %f44, %f40, %f43, 0f00000000;
shr.u32 %r160, %r143, 4;
and.b32 %r161, %r160, 252645135;
and.b32 %r162, %r145, 808464432;
or.b32 %r128, %r162, %r161;
dp4a.s32.s32 %r127, %r128, %r21, %r130;
dp4a.s32.s32 %r131, %r140, %r21, %r127;
shr.u32 %r163, %r146, 4;
and.b32 %r164, %r163, 252645135;
and.b32 %r165, %r148, 808464432;
or.b32 %r136, %r165, %r164;
dp4a.s32.s32 %r135, %r136, %r22, %r131;
dp4a.s32.s32 %r139, %r140, %r22, %r135;
mul.lo.s32 %r166, %r139, %r159;
cvt.rn.f32.s32 %f45, %r166;
fma.rn.ftz.f32 %f46, %f41, %f45, %f44;
fma.rn.ftz.f32 %f122, %f42, %f46, %f122;
setp.eq.s64 %p14, %rd21, 0;
@%p14 bra $L__BB189_15;
add.s64 %rd77, %rd10, %rd87;
ld.global.u16 %rs21, [%rd77];
ld.global.u16 %rs22, [%rd77+2];
mov.b32 %r201, {%rs21, %rs22};
add.s64 %rd78, %rd13, %rd87;
ld.global.u16 %rs23, [%rd78];
ld.global.u16 %rs24, [%rd78+2];
mov.b32 %r202, {%rs23, %rs24};
shr.s32 %r203, %r202, %r14;
ld.global.u16 %rs25, [%rd77+4];
ld.global.u16 %rs26, [%rd77+6];
mov.b32 %r204, {%rs25, %rs26};
ld.global.u16 %rs27, [%rd78+4];
ld.global.u16 %rs28, [%rd78+6];
mov.b32 %r205, {%rs27, %rs28};
shr.s32 %r206, %r205, %r14;
{.reg .f16 low,high;
mov.b32 {low,high},%r20;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r23;
cvt.f32.f16 %f48, low;}
add.s64 %rd79, %rd3, %rd87;
ld.global.u16 %rs20, [%rd79+208];
{ cvt.f32.f16 %f49, %rs20;}
add.s64 %rd80, %rd14, %rd87;
ld.global.s8 %r207, [%rd80];
and.b32 %r208, %r201, 252645135;
shl.b32 %r209, %r203, 4;
and.b32 %r210, %r209, 808464432;
or.b32 %r170, %r210, %r208;
dp4a.s32.s32 %r169, %r170, %r18, %r130;
dp4a.s32.s32 %r173, %r140, %r18, %r169;
and.b32 %r211, %r204, 252645135;
shl.b32 %r212, %r206, 4;
and.b32 %r213, %r212, 808464432;
or.b32 %r178, %r213, %r211;
dp4a.s32.s32 %r177, %r178, %r19, %r173;
dp4a.s32.s32 %r181, %r140, %r19, %r177;
mul.lo.s32 %r214, %r181, %r207;
cvt.rn.f32.s32 %f50, %r214;
ld.global.s8 %r215, [%rd80+4];
fma.rn.ftz.f32 %f51, %f47, %f50, 0f00000000;
shr.u32 %r216, %r201, 4;
and.b32 %r217, %r216, 252645135;
and.b32 %r218, %r203, 808464432;
or.b32 %r186, %r218, %r217;
dp4a.s32.s32 %r185, %r186, %r21, %r130;
dp4a.s32.s32 %r189, %r140, %r21, %r185;
shr.u32 %r219, %r204, 4;
and.b32 %r220, %r219, 252645135;
and.b32 %r221, %r206, 808464432;
or.b32 %r194, %r221, %r220;
dp4a.s32.s32 %r193, %r194, %r22, %r189;
dp4a.s32.s32 %r197, %r140, %r22, %r193;
mul.lo.s32 %r222, %r197, %r215;
cvt.rn.f32.s32 %f52, %r222;
fma.rn.ftz.f32 %f53, %f48, %f52, %f51;
fma.rn.ftz.f32 %f120, %f49, %f53, %f120;
$L__BB189_15:
add.s32 %r295, %r295, 64;
add.s64 %rd87, %rd87, 1680;
add.s32 %r296, %r296, 8;
setp.lt.s32 %p15, %r296, %r67;
@%p15 bra $L__BB189_13;
$L__BB189_16:
setp.eq.s32 %p16, %r1, 0;
@%p16 bra $L__BB189_19;
setp.eq.s64 %p17, %rd21, 0;
add.s32 %r26, %r1, -1;
shl.b32 %r227, %r1, 7;
mov.u32 %r228, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r229, %r228, %r227;
shl.b32 %r230, %r2, 2;
add.s32 %r231, %r229, %r230;
st.shared.f32 [%r231+-128], %f122;
@%p17 bra $L__BB189_19;
shl.b32 %r233, %r26, 7;
mov.u32 %r234, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r235, %r234, %r233;
add.s32 %r237, %r235, %r230;
st.shared.f32 [%r237], %f120;
$L__BB189_19:
setp.ne.s32 %p18, %r1, 0;
bar.sync 0;
@%p18 bra $L__BB189_38;
setp.ne.s64 %p19, %rd21, 0;
shl.b32 %r240, %r2, 2;
mov.u32 %r241, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r27, %r241, %r240;
ld.shared.f32 %f54, [%r27];
add.ftz.f32 %f13, %f122, %f54;
@%p19 bra $L__BB189_22;
bra.uni $L__BB189_21;
$L__BB189_22:
mov.u32 %r244, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE15tmp_shared_gate;
add.s32 %r245, %r244, %r240;
ld.shared.f32 %f58, [%r245];
add.ftz.f32 %f59, %f120, %f58;
ld.shared.f32 %f60, [%r27+128];
add.ftz.f32 %f61, %f13, %f60;
ld.shared.f32 %f62, [%r245+128];
add.ftz.f32 %f63, %f59, %f62;
ld.shared.f32 %f64, [%r27+256];
add.ftz.f32 %f124, %f61, %f64;
ld.shared.f32 %f65, [%r245+256];
add.ftz.f32 %f120, %f63, %f65;
bra.uni $L__BB189_23;
$L__BB189_21:
ld.shared.f32 %f55, [%r27+128];
add.ftz.f32 %f56, %f13, %f55;
ld.shared.f32 %f57, [%r27+256];
add.ftz.f32 %f124, %f56, %f57;
$L__BB189_23:
mov.b32 %r246, %f124;
mov.u32 %r247, 31;
mov.u32 %r248, 16;
mov.u32 %r249, -1;
shfl.sync.bfly.b32 %r250|%p20, %r246, %r248, %r247, %r249;
mov.b32 %f66, %r250;
add.ftz.f32 %f67, %f124, %f66;
mov.b32 %r251, %f67;
mov.u32 %r252, 8;
shfl.sync.bfly.b32 %r253|%p21, %r251, %r252, %r247, %r249;
mov.b32 %f68, %r253;
add.ftz.f32 %f69, %f67, %f68;
mov.b32 %r254, %f69;
mov.u32 %r255, 4;
shfl.sync.bfly.b32 %r256|%p22, %r254, %r255, %r247, %r249;
mov.b32 %f70, %r256;
add.ftz.f32 %f71, %f69, %f70;
mov.b32 %r257, %f71;
mov.u32 %r258, 2;
shfl.sync.bfly.b32 %r259|%p23, %r257, %r258, %r247, %r249;
mov.b32 %f72, %r259;
add.ftz.f32 %f19, %f71, %f72;
mov.b32 %r260, %f19;
mov.u32 %r261, 1;
shfl.sync.bfly.b32 %r28|%p2, %r260, %r261, %r247, %r249;
setp.eq.s64 %p24, %rd21, 0;
@%p24 bra $L__BB189_25;
mov.b32 %r262, %f120;
shfl.sync.bfly.b32 %r266|%p25, %r262, %r248, %r247, %r249;
mov.b32 %f73, %r266;
add.ftz.f32 %f74, %f120, %f73;
mov.b32 %r267, %f74;
shfl.sync.bfly.b32 %r269|%p26, %r267, %r252, %r247, %r249;
mov.b32 %f75, %r269;
add.ftz.f32 %f76, %f74, %f75;
mov.b32 %r270, %f76;
shfl.sync.bfly.b32 %r272|%p27, %r270, %r255, %r247, %r249;
mov.b32 %f77, %r272;
add.ftz.f32 %f78, %f76, %f77;
mov.b32 %r273, %f78;
shfl.sync.bfly.b32 %r275|%p28, %r273, %r258, %r247, %r249;
mov.b32 %f79, %r275;
add.ftz.f32 %f80, %f78, %f79;
mov.b32 %r276, %f80;
shfl.sync.bfly.b32 %r278|%p29, %r276, %r261, %r247, %r249;
mov.b32 %f81, %r278;
add.ftz.f32 %f120, %f80, %f81;
$L__BB189_25:
setp.ne.s32 %p30, %r2, 0;
mov.b32 %f82, %r28;
add.ftz.f32 %f22, %f19, %f82;
@%p30 bra $L__BB189_38;
add.ftz.f32 %f126, %f117, %f22;
@%p24 bra $L__BB189_37;
add.ftz.f32 %f24, %f116, %f120;
setp.gt.s32 %p32, %r29, 2;
@%p32 bra $L__BB189_31;
setp.eq.s32 %p35, %r29, 1;
@%p35 bra $L__BB189_35;
setp.eq.s32 %p36, %r29, 2;
@%p36 bra $L__BB189_30;
bra.uni $L__BB189_36;
$L__BB189_30:
mul.ftz.f32 %f102, %f24, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f103, %f102;
add.ftz.f32 %f104, %f103, 0f3F800000;
div.approx.ftz.f32 %f105, %f24, %f104;
mul.ftz.f32 %f126, %f126, %f105;
bra.uni $L__BB189_37;
$L__BB189_31:
setp.eq.s32 %p33, %r29, 3;
@%p33 bra $L__BB189_34;
setp.ne.s32 %p34, %r29, 6;
@%p34 bra $L__BB189_36;
ld.param.f32 %f114, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_3+44];
min.ftz.f32 %f83, %f24, %f114;
neg.ftz.f32 %f84, %f114;
min.ftz.f32 %f85, %f126, %f114;
max.ftz.f32 %f86, %f85, %f84;
mul.ftz.f32 %f87, %f83, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f88, %f87;
add.ftz.f32 %f89, %f88, 0f3F800000;
div.approx.ftz.f32 %f90, %f83, %f89;
mul.ftz.f32 %f126, %f86, %f90;
bra.uni $L__BB189_37;
$L__BB189_35:
mul.ftz.f32 %f106, %f24, 0f3F000000;
mul.ftz.f32 %f107, %f24, 0f3D372713;
fma.rn.ftz.f32 %f108, %f24, %f107, 0f3F800000;
mul.ftz.f32 %f109, %f24, 0f3F4C422A;
mul.ftz.f32 %f110, %f109, %f108;
tanh.approx.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
mul.ftz.f32 %f113, %f106, %f112;
mul.ftz.f32 %f126, %f126, %f113;
bra.uni $L__BB189_37;
$L__BB189_34:
mov.f32 %f91, 0f40E00000;
min.ftz.f32 %f92, %f24, %f91;
min.ftz.f32 %f93, %f126, %f91;
mov.f32 %f94, 0fC0E00000;
max.ftz.f32 %f95, %f93, %f94;
mul.ftz.f32 %f96, %f92, 0f3FD9DB23;
mul.ftz.f32 %f97, %f96, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f98, %f97;
add.ftz.f32 %f99, %f98, 0f3F800000;
div.approx.ftz.f32 %f100, %f92, %f99;
add.ftz.f32 %f101, %f95, 0f3F800000;
mul.ftz.f32 %f126, %f101, %f100;
bra.uni $L__BB189_37;
$L__BB189_36:
mul.ftz.f32 %f126, %f126, %f24;
$L__BB189_37:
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
st.global.f32 [%rd84], %f126;
$L__BB189_38:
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<12>;
.reg .b16 %rs<12>;
.reg .f32 %f<31>;
.reg .b32 %r<179>;
.reg .b64 %rd<43>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared[384];
ld.param.u64 %rd13, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_0];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_4];
ld.param.u32 %r20, [_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj_param_5];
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
shl.b32 %r37, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r37, %r2;
mov.u32 %r4, %ctaid.y;
setp.eq.s64 %p1, %rd15, 0;
@%p1 bra $L__BB190_2;
cvta.to.global.u64 %rd17, %rd15;
mul.wide.u32 %rd18, %r4, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r175, [%rd19];
mul.hi.u32 %r38, %r4, %r21;
add.s32 %r39, %r38, %r4;
shr.u32 %r40, %r39, %r22;
mul.lo.s32 %r41, %r40, %r23;
sub.s32 %r176, %r4, %r41;
bra.uni $L__BB190_3;
$L__BB190_2:
mul.hi.u32 %r42, %r4, %r25;
add.s32 %r43, %r42, %r4;
shr.u32 %r175, %r43, %r26;
mov.u32 %r176, %r4;
$L__BB190_3:
mov.u32 %r10, %ctaid.z;
shr.s32 %r44, %r3, 31;
shr.u32 %r45, %r44, 28;
add.s32 %r46, %r3, %r45;
shr.s32 %r178, %r46, 4;
shr.u32 %r47, %r20, 8;
setp.ge.s32 %p2, %r178, %r47;
mov.f32 %f30, 0f00000000;
@%p2 bra $L__BB190_6;
cvta.to.global.u64 %rd20, %rd13;
and.b32 %r51, %r46, -16;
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
shl.b32 %r12, %r67, 1;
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
shl.b32 %r177, %r178, 3;
mul.hi.u32 %r81, %r10, %r31;
add.s32 %r82, %r81, %r10;
shr.u32 %r83, %r82, %r32;
mad.lo.s32 %r84, %r83, %r34, %r178;
mad.lo.s32 %r85, %r175, %r28, %r84;
mov.u32 %r86, %ctaid.x;
mad.lo.s32 %r87, %r86, %r24, %r85;
mul.wide.s32 %rd22, %r87, 210;
add.s64 %rd23, %rd22, %rd21;
add.s64 %rd24, %rd20, %rd23;
add.s64 %rd42, %rd24, 196;
add.s64 %rd41, %rd20, %rd22;
mul.wide.s32 %rd25, %r79, 2;
or.b64 %rd5, %rd25, 6;
mul.wide.s32 %rd26, %r80, 2;
add.s64 %rd6, %rd26, 128;
cvta.to.global.u64 %rd7, %rd14;
mul.lo.s32 %r88, %r176, %r29;
cvt.u64.u32 %rd27, %r88;
mul.lo.s32 %r89, %r10, %r35;
cvt.u64.u32 %rd28, %r89;
add.s64 %rd8, %rd27, %rd28;
mov.f32 %f30, 0f00000000;
shl.b64 %rd36, %rd1, 2;
$L__BB190_5:
cvt.u64.u32 %rd29, %r177;
add.s64 %rd30, %rd8, %rd29;
add.s64 %rd31, %rd41, %rd5;
ld.global.nc.u16 %rs2, [%rd31+-6];
ld.global.nc.u16 %rs3, [%rd31+-4];
mov.b32 %r124, {%rs2, %rs3};
add.s64 %rd32, %rd41, %rd6;
ld.global.nc.u16 %rs4, [%rd32];
ld.global.nc.u16 %rs5, [%rd32+2];
mov.b32 %r125, {%rs4, %rs5};
shr.s32 %r126, %r125, %r12;
ld.global.nc.u16 %rs6, [%rd31+-2];
ld.global.nc.u16 %rs7, [%rd31];
mov.b32 %r127, {%rs6, %rs7};
ld.global.nc.u16 %rs8, [%rd32+4];
ld.global.nc.u16 %rs9, [%rd32+6];
mov.b32 %r128, {%rs8, %rs9};
shr.s32 %r129, %r128, %r12;
add.s64 %rd33, %rd30, %rd2;
mul.lo.s64 %rd34, %rd33, 36;
add.s64 %rd35, %rd7, %rd34;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.u32 %r94, [%rd37+4];
ld.global.nc.u32 %r102, [%rd37+8];
ld.global.nc.u32 %r90, [%rd35];
{.reg .f16 low,high;
mov.b32 {low,high},%r90;
cvt.f32.f16 %f7, low;}
ld.global.nc.u32 %r110, [%rd37+76];
ld.global.nc.u32 %r118, [%rd37+80];
ld.global.nc.u32 %r91, [%rd35+72];
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f8, low;}
ld.global.nc.u16 %rs1, [%rd41+208];
{ cvt.f32.f16 %f9, %rs1;}
ld.global.nc.u8 %rs10, [%rd42+-4];
cvt.u32.u16 %r130, %rs10;
cvt.s32.s8 %r131, %r130;
and.b32 %r132, %r124, 252645135;
shl.b32 %r133, %r126, 4;
and.b32 %r134, %r133, 808464432;
or.b32 %r93, %r134, %r132;
mov.u32 %r111, 0;
dp4a.s32.s32 %r92, %r93, %r94, %r111;
mov.u32 %r121, -522133280;
dp4a.s32.s32 %r96, %r121, %r94, %r92;
and.b32 %r135, %r127, 252645135;
shl.b32 %r136, %r129, 4;
and.b32 %r137, %r136, 808464432;
or.b32 %r101, %r137, %r135;
dp4a.s32.s32 %r100, %r101, %r102, %r96;
dp4a.s32.s32 %r104, %r121, %r102, %r100;
mul.lo.s32 %r138, %r104, %r131;
cvt.rn.f32.s32 %f10, %r138;
ld.global.nc.u8 %rs11, [%rd42];
cvt.u32.u16 %r139, %rs11;
cvt.s32.s8 %r140, %r139;
fma.rn.ftz.f32 %f11, %f7, %f10, 0f00000000;
shr.u32 %r141, %r124, 4;
and.b32 %r142, %r141, 252645135;
and.b32 %r143, %r126, 808464432;
or.b32 %r109, %r143, %r142;
dp4a.s32.s32 %r108, %r109, %r110, %r111;
dp4a.s32.s32 %r112, %r121, %r110, %r108;
shr.u32 %r144, %r127, 4;
and.b32 %r145, %r144, 252645135;
and.b32 %r146, %r129, 808464432;
or.b32 %r117, %r146, %r145;
dp4a.s32.s32 %r116, %r117, %r118, %r112;
dp4a.s32.s32 %r120, %r121, %r118, %r116;
mul.lo.s32 %r147, %r120, %r140;
cvt.rn.f32.s32 %f12, %r147;
fma.rn.ftz.f32 %f13, %f8, %f12, %f11;
fma.rn.ftz.f32 %f30, %f9, %f13, %f30;
add.s32 %r177, %r177, 64;
add.s64 %rd42, %rd42, 1680;
add.s64 %rd41, %rd41, 1680;
add.s32 %r178, %r178, 8;
setp.lt.s32 %p3, %r178, %r47;
@%p3 bra $L__BB190_5;
$L__BB190_6:
setp.eq.s32 %p4, %r1, 0;
@%p4 bra $L__BB190_8;
shl.b32 %r148, %r1, 7;
mov.u32 %r149, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r150, %r149, %r148;
shl.b32 %r151, %r2, 2;
add.s32 %r152, %r150, %r151;
st.shared.f32 [%r152+-128], %f30;
$L__BB190_8:
setp.ne.s32 %p5, %r1, 0;
bar.sync 0;
@%p5 bra $L__BB190_11;
mov.u32 %r153, %ctaid.x;
mad.lo.s32 %r154, %r4, %r30, %r153;
mad.lo.s32 %r19, %r10, %r36, %r154;
shl.b32 %r155, %r2, 2;
mov.u32 %r156, _ZZ13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjjE10tmp_shared;
add.s32 %r157, %r156, %r155;
mov.u32 %r158, 2;
ld.shared.f32 %f14, [%r157];
add.ftz.f32 %f15, %f30, %f14;
ld.shared.f32 %f16, [%r157+128];
add.ftz.f32 %f17, %f15, %f16;
ld.shared.f32 %f18, [%r157+256];
add.ftz.f32 %f19, %f17, %f18;
mov.b32 %r159, %f19;
mov.u32 %r160, 31;
mov.u32 %r161, 16;
mov.u32 %r162, -1;
shfl.sync.bfly.b32 %r163|%p6, %r159, %r161, %r160, %r162;
mov.b32 %f20, %r163;
add.ftz.f32 %f21, %f19, %f20;
mov.b32 %r164, %f21;
mov.u32 %r165, 8;
shfl.sync.bfly.b32 %r166|%p7, %r164, %r165, %r160, %r162;
mov.b32 %f22, %r166;
add.ftz.f32 %f23, %f21, %f22;
mov.b32 %r167, %f23;
mov.u32 %r168, 4;
shfl.sync.bfly.b32 %r169|%p8, %r167, %r168, %r160, %r162;
mov.b32 %f24, %r169;
add.ftz.f32 %f25, %f23, %f24;
mov.b32 %r170, %f25;
shfl.sync.bfly.b32 %r171|%p9, %r170, %r158, %r160, %r162;
mov.b32 %f26, %r171;
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r172, %f27;
mov.u32 %r173, 1;
shfl.sync.bfly.b32 %r174|%p10, %r172, %r173, %r160, %r162;
mov.b32 %f28, %r174;
add.ftz.f32 %f4, %f27, %f28;
setp.ne.s32 %p11, %r2, 0;
@%p11 bra $L__BB190_11;
cvta.to.global.u64 %rd38, %rd16;
mul.wide.u32 %rd39, %r19, 4;
add.s64 %rd40, %rd38, %rd39;
st.global.f32 [%rd40], %f4;
$L__BB190_11:
ret;
}

.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<36>;
.reg .b16 %rs<53>;
.reg .f32 %f<134>;
.reg .b32 %r<255>;
.reg .b64 %rd<76>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate[384];
ld.param.u64 %rd14, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+24];
ld.param.u64 %rd19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+16];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+8];
ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3];
mov.u32 %r1, %tid.y;
shl.b32 %r52, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r52, %r2;
mov.u32 %r4, %ctaid.x;
mov.u32 %r5, %ctaid.y;
setp.eq.s64 %p2, %rd16, 0;
@%p2 bra $L__BB72_2;
cvta.to.global.u64 %rd21, %rd16;
mul.wide.u32 %rd22, %r5, 4;
add.s64 %rd23, %rd21, %rd22;
ld.global.nc.u32 %r251, [%rd23];
mul.hi.u32 %r53, %r5, %r36;
add.s32 %r54, %r53, %r5;
shr.u32 %r55, %r54, %r37;
mul.lo.s32 %r56, %r55, %r38;
sub.s32 %r252, %r5, %r56;
bra.uni $L__BB72_3;
$L__BB72_2:
mul.hi.u32 %r57, %r5, %r40;
add.s32 %r58, %r57, %r5;
shr.u32 %r251, %r58, %r41;
mov.u32 %r252, %r5;
$L__BB72_3:
mov.u32 %r11, %ctaid.z;
setp.ne.s64 %p3, %rd19, 0;
setp.ne.s64 %p4, %rd18, 0;
and.pred %p1, %p3, %p4;
selp.b32 %r12, %r5, %r251, %p2;
setp.eq.s64 %p6, %rd17, 0;
mov.f32 %f124, 0f00000000;
mov.f32 %f123, %f124;
@%p6 bra $L__BB72_6;
or.b32 %r59, %r2, %r1;
setp.ne.s32 %p7, %r59, 0;
@%p7 bra $L__BB72_6;
cvta.to.global.u64 %rd24, %rd17;
cvt.u64.u32 %rd25, %r2;
cvt.s64.s32 %rd26, %r4;
add.s64 %rd27, %rd25, %rd26;
mul.lo.s32 %r60, %r11, %r51;
cvt.u64.u32 %rd28, %r60;
add.s64 %rd29, %rd27, %rd28;
mul.lo.s32 %r61, %r12, %r45;
cvt.u64.u32 %rd30, %r61;
add.s64 %rd31, %rd29, %rd30;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd24, %rd32;
ld.global.f32 %f123, [%rd33];
$L__BB72_6:
not.pred %p8, %p1;
@%p8 bra $L__BB72_9;
or.b32 %r62, %r2, %r1;
setp.ne.s32 %p9, %r62, 0;
@%p9 bra $L__BB72_9;
cvta.to.global.u64 %rd34, %rd19;
cvt.u64.u32 %rd35, %r2;
cvt.s64.s32 %rd36, %r4;
add.s64 %rd37, %rd35, %rd36;
mul.lo.s32 %r63, %r11, %r51;
cvt.u64.u32 %rd38, %r63;
add.s64 %rd39, %rd37, %rd38;
mul.lo.s32 %r64, %r12, %r45;
cvt.u64.u32 %rd40, %r64;
add.s64 %rd41, %rd39, %rd40;
shl.b64 %rd42, %rd41, 2;
add.s64 %rd43, %rd34, %rd42;
ld.global.f32 %f124, [%rd43];
$L__BB72_9:
shr.s32 %r65, %r3, 31;
shr.u32 %r66, %r65, 28;
add.s32 %r67, %r3, %r66;
shr.s32 %r254, %r67, 4;
shr.u32 %r68, %r35, 8;
setp.ge.s32 %p10, %r254, %r68;
mov.f32 %f128, 0f00000000;
mov.f32 %f127, %f128;
@%p10 bra $L__BB72_20;
and.b32 %r72, %r67, -16;
sub.s32 %r14, %r3, %r72;
shr.s32 %r73, %r14, 31;
shr.u32 %r74, %r73, 30;
add.s32 %r75, %r14, %r74;
shr.s32 %r15, %r75, 2;
shl.b32 %r76, %r15, 1;
shl.b32 %r77, %r15, 5;
and.b32 %r78, %r75, -4;
sub.s32 %r16, %r14, %r78;
shl.b32 %r79, %r16, 2;
add.s32 %r80, %r77, %r79;
cvt.s64.s32 %rd44, %r80;
cvt.s64.s32 %rd4, %r76;
shl.b32 %r253, %r254, 3;
cvta.to.global.u64 %rd45, %rd18;
add.s64 %rd46, %rd45, %rd44;
add.s64 %rd5, %rd46, 16;
mul.hi.u32 %r81, %r11, %r46;
add.s32 %r82, %r81, %r11;
shr.u32 %r83, %r82, %r47;
mad.lo.s32 %r84, %r83, %r49, %r254;
mad.lo.s32 %r85, %r251, %r43, %r84;
mad.lo.s32 %r86, %r4, %r39, %r85;
mul.wide.s32 %rd75, %r86, 144;
cvta.to.global.u64 %rd47, %rd14;
add.s64 %rd48, %rd47, %rd44;
add.s64 %rd7, %rd48, 32;
cvta.to.global.u64 %rd8, %rd15;
mul.lo.s32 %r87, %r252, %r44;
cvt.u64.u32 %rd49, %r87;
mul.lo.s32 %r88, %r11, %r50;
cvt.u64.u32 %rd50, %r88;
add.s64 %rd9, %rd49, %rd50;
mov.f32 %f127, 0f00000000;
mov.f32 %f128, %f127;
$L__BB72_11:
add.s64 %rd51, %rd7, %rd75;
ld.global.nc.u32 %r20, [%rd51+-16];
ld.global.nc.u32 %r21, [%rd51];
add.s32 %r89, %r15, -2;
mul.wide.s32 %rd52, %r89, 2;
add.s64 %rd54, %rd47, %rd52;
add.s64 %rd55, %rd54, %rd75;
add.s64 %rd11, %rd55, 4;
setp.lt.s32 %p11, %r14, 8;
@%p11 bra $L__BB72_13;
bra.uni $L__BB72_12;
$L__BB72_13:
ld.global.nc.u16 %rs31, [%rd11+4];
and.b16 %rs50, %rs31, 16191;
ld.global.nc.u16 %rs32, [%rd11+8];
and.b16 %rs49, %rs32, 16191;
bra.uni $L__BB72_14;
$L__BB72_12:
ld.global.nc.u16 %rs21, [%rd11+8];
and.b16 %rs22, %rs21, 3855;
ld.global.nc.u16 %rs23, [%rd11];
and.b16 %rs24, %rs23, -16192;
shr.u16 %rs25, %rs24, 2;
or.b16 %rs50, %rs25, %rs22;
shr.u16 %rs26, %rs21, 4;
and.b16 %rs27, %rs26, 3855;
ld.global.nc.u16 %rs28, [%rd11+4];
and.b16 %rs29, %rs28, -16192;
shr.u16 %rs30, %rs29, 2;
or.b16 %rs49, %rs30, %rs27;
$L__BB72_14:
cvt.u64.u32 %rd56, %r253;
add.s64 %rd57, %rd9, %rd56;
add.s64 %rd58, %rd57, %rd4;
mul.lo.s64 %rd59, %rd58, 36;
add.s64 %rd60, %rd8, %rd59;
ld.global.nc.u32 %r22, [%rd60];
{.reg .f16 low,high;
mov.b32 {low,high},%r22;
cvt.f32.f16 %f36, low;}
mul.wide.s32 %rd61, %r16, 4;
add.s64 %rd62, %rd60, %rd61;
ld.global.nc.u32 %r23, [%rd62+4];
ld.global.nc.u32 %r24, [%rd62+20];
ld.global.nc.u32 %r25, [%rd60+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r25;
cvt.f32.f16 %f37, low;}
ld.global.nc.u32 %r26, [%rd62+40];
ld.global.nc.u32 %r27, [%rd62+56];
add.s64 %rd64, %rd47, %rd75;
and.b32 %r93, %r20, 252645135;
mov.u32 %r119, 0;
dp4a.s32.s32 %r92, %r93, %r23, %r119;
and.b32 %r97, %r21, 252645135;
dp4a.s32.s32 %r96, %r97, %r24, %r92;
mov.u32 %r121, 16843009;
dp4a.s32.s32 %r100, %r121, %r23, %r119;
dp4a.s32.s32 %r104, %r121, %r24, %r100;
cvt.u32.u16 %r126, %rs50;
and.b32 %r127, %r126, 255;
mul.lo.s32 %r128, %r96, %r127;
cvt.rn.f32.s32 %f40, %r128;
fma.rn.ftz.f32 %f41, %f36, %f40, 0f00000000;
cvt.u32.u16 %r129, %rs49;
and.b32 %r130, %r129, 255;
mul.lo.s32 %r131, %r104, %r130;
cvt.rn.f32.s32 %f42, %r131;
fma.rn.ftz.f32 %f43, %f36, %f42, 0f00000000;
shr.u32 %r132, %r20, 4;
and.b32 %r109, %r132, 252645135;
shr.u32 %r133, %r21, 4;
and.b32 %r113, %r133, 252645135;
dp4a.s32.s32 %r108, %r109, %r26, %r119;
dp4a.s32.s32 %r112, %r113, %r27, %r108;
dp4a.s32.s32 %r116, %r121, %r26, %r119;
dp4a.s32.s32 %r120, %r121, %r27, %r116;
shr.u16 %rs33, %rs50, 8;
cvt.u32.u16 %r134, %rs33;
mul.lo.s32 %r135, %r112, %r134;
cvt.rn.f32.s32 %f44, %r135;
fma.rn.ftz.f32 %f45, %f37, %f44, %f41;
shr.u16 %rs34, %rs49, 8;
cvt.u32.u16 %r136, %rs34;
mul.lo.s32 %r137, %r120, %r136;
cvt.rn.f32.s32 %f46, %r137;
fma.rn.ftz.f32 %f47, %f37, %f46, %f43;
ld.global.nc.u32 %r124, [%rd64];
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f38, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r124;
cvt.f32.f16 %f39, high;}
mul.ftz.f32 %f48, %f45, %f38;
mul.ftz.f32 %f49, %f47, %f39;
sub.ftz.f32 %f50, %f48, %f49;
add.ftz.f32 %f128, %f128, %f50;
setp.eq.s64 %p12, %rd18, 0;
@%p12 bra $L__BB72_19;
add.s64 %rd65, %rd5, %rd75;
ld.global.u32 %r28, [%rd65];
ld.global.u32 %r29, [%rd65+16];
add.s64 %rd68, %rd45, %rd52;
add.s64 %rd69, %rd68, %rd75;
add.s64 %rd12, %rd69, 4;
@%p11 bra $L__BB72_17;
bra.uni $L__BB72_16;
$L__BB72_17:
ld.global.u16 %rs45, [%rd12+4];
and.b16 %rs51, %rs45, 16191;
ld.global.u16 %rs46, [%rd12+8];
and.b16 %rs52, %rs46, 16191;
bra.uni $L__BB72_18;
$L__BB72_16:
ld.global.u16 %rs35, [%rd12+8];
and.b16 %rs36, %rs35, 3855;
ld.global.u16 %rs37, [%rd12];
and.b16 %rs38, %rs37, -16192;
shr.u16 %rs39, %rs38, 2;
or.b16 %rs51, %rs39, %rs36;
shr.u16 %rs40, %rs35, 4;
and.b16 %rs41, %rs40, 3855;
ld.global.u16 %rs42, [%rd12+4];
and.b16 %rs43, %rs42, -16192;
shr.u16 %rs44, %rs43, 2;
or.b16 %rs52, %rs44, %rs41;
$L__BB72_18:
{.reg .f16 low,high;
mov.b32 {low,high},%r22;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r25;
cvt.f32.f16 %f52, low;}
add.s64 %rd71, %rd45, %rd75;
and.b32 %r142, %r28, 252645135;
mov.u32 %r168, 0;
dp4a.s32.s32 %r141, %r142, %r23, %r168;
and.b32 %r146, %r29, 252645135;
dp4a.s32.s32 %r145, %r146, %r24, %r141;
mov.u32 %r170, 16843009;
dp4a.s32.s32 %r149, %r170, %r23, %r168;
dp4a.s32.s32 %r153, %r170, %r24, %r149;
cvt.u32.u16 %r175, %rs51;
and.b32 %r176, %r175, 255;
mul.lo.s32 %r177, %r145, %r176;
cvt.rn.f32.s32 %f55, %r177;
fma.rn.ftz.f32 %f56, %f51, %f55, 0f00000000;
cvt.u32.u16 %r178, %rs52;
and.b32 %r179, %r178, 255;
mul.lo.s32 %r180, %r153, %r179;
cvt.rn.f32.s32 %f57, %r180;
fma.rn.ftz.f32 %f58, %f51, %f57, 0f00000000;
shr.u32 %r181, %r28, 4;
and.b32 %r158, %r181, 252645135;
shr.u32 %r182, %r29, 4;
and.b32 %r162, %r182, 252645135;
dp4a.s32.s32 %r157, %r158, %r26, %r168;
dp4a.s32.s32 %r161, %r162, %r27, %r157;
dp4a.s32.s32 %r165, %r170, %r26, %r168;
dp4a.s32.s32 %r169, %r170, %r27, %r165;
shr.u16 %rs47, %rs51, 8;
cvt.u32.u16 %r183, %rs47;
mul.lo.s32 %r184, %r161, %r183;
cvt.rn.f32.s32 %f59, %r184;
fma.rn.ftz.f32 %f60, %f52, %f59, %f56;
shr.u16 %rs48, %rs52, 8;
cvt.u32.u16 %r185, %rs48;
mul.lo.s32 %r186, %r169, %r185;
cvt.rn.f32.s32 %f61, %r186;
fma.rn.ftz.f32 %f62, %f52, %f61, %f58;
ld.global.u32 %r174, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f54, high;}
mul.ftz.f32 %f63, %f60, %f53;
mul.ftz.f32 %f64, %f62, %f54;
sub.ftz.f32 %f65, %f63, %f64;
add.ftz.f32 %f127, %f127, %f65;
$L__BB72_19:
add.s32 %r253, %r253, 64;
add.s64 %rd75, %rd75, 1152;
add.s32 %r254, %r254, 8;
setp.lt.s32 %p14, %r254, %r68;
@%p14 bra $L__BB72_11;
$L__BB72_20:
setp.eq.s32 %p15, %r1, 0;
@%p15 bra $L__BB72_23;
setp.eq.s64 %p16, %rd18, 0;
add.s32 %r32, %r1, -1;
shl.b32 %r191, %r1, 7;
mov.u32 %r192, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r193, %r192, %r191;
shl.b32 %r194, %r2, 2;
add.s32 %r195, %r193, %r194;
st.shared.f32 [%r195+-128], %f128;
@%p16 bra $L__BB72_23;
shl.b32 %r197, %r32, 7;
mov.u32 %r198, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r199, %r198, %r197;
add.s32 %r201, %r199, %r194;
st.shared.f32 [%r201], %f127;
$L__BB72_23:
setp.ne.s32 %p17, %r1, 0;
bar.sync 0;
@%p17 bra $L__BB72_39;
shl.b32 %r204, %r2, 2;
mov.u32 %r205, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r33, %r205, %r204;
ld.shared.f32 %f66, [%r33];
add.ftz.f32 %f12, %f128, %f66;
@%p4 bra $L__BB72_26;
bra.uni $L__BB72_25;
$L__BB72_26:
mov.u32 %r208, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r209, %r208, %r204;
ld.shared.f32 %f70, [%r209];
add.ftz.f32 %f71, %f127, %f70;
ld.shared.f32 %f72, [%r33+128];
add.ftz.f32 %f73, %f12, %f72;
ld.shared.f32 %f74, [%r209+128];
add.ftz.f32 %f75, %f71, %f74;
ld.shared.f32 %f76, [%r33+256];
add.ftz.f32 %f131, %f73, %f76;
ld.shared.f32 %f77, [%r209+256];
add.ftz.f32 %f127, %f75, %f77;
bra.uni $L__BB72_27;
$L__BB72_25:
ld.shared.f32 %f67, [%r33+128];
add.ftz.f32 %f68, %f12, %f67;
ld.shared.f32 %f69, [%r33+256];
add.ftz.f32 %f131, %f68, %f69;
$L__BB72_27:
mov.b32 %r210, %f131;
mov.u32 %r211, 31;
mov.u32 %r212, 16;
mov.u32 %r213, -1;
shfl.sync.bfly.b32 %r214|%p19, %r210, %r212, %r211, %r213;
mov.b32 %f78, %r214;
add.ftz.f32 %f79, %f131, %f78;
mov.b32 %r215, %f79;
mov.u32 %r216, 8;
shfl.sync.bfly.b32 %r217|%p20, %r215, %r216, %r211, %r213;
mov.b32 %f80, %r217;
add.ftz.f32 %f81, %f79, %f80;
mov.b32 %r218, %f81;
mov.u32 %r219, 4;
shfl.sync.bfly.b32 %r220|%p21, %r218, %r219, %r211, %r213;
mov.b32 %f82, %r220;
add.ftz.f32 %f83, %f81, %f82;
mov.b32 %r221, %f83;
mov.u32 %r222, 2;
shfl.sync.bfly.b32 %r223|%p22, %r221, %r222, %r211, %r213;
mov.b32 %f84, %r223;
add.ftz.f32 %f85, %f83, %f84;
mov.b32 %r224, %f85;
mov.u32 %r225, 1;
shfl.sync.bfly.b32 %r226|%p23, %r224, %r225, %r211, %r213;
mov.b32 %f86, %r226;
add.ftz.f32 %f18, %f85, %f86;
setp.eq.s64 %p24, %rd18, 0;
@%p24 bra $L__BB72_29;
mov.b32 %r227, %f127;
shfl.sync.bfly.b32 %r231|%p25, %r227, %r212, %r211, %r213;
mov.b32 %f87, %r231;
add.ftz.f32 %f88, %f127, %f87;
mov.b32 %r232, %f88;
shfl.sync.bfly.b32 %r234|%p26, %r232, %r216, %r211, %r213;
mov.b32 %f89, %r234;
add.ftz.f32 %f90, %f88, %f89;
mov.b32 %r235, %f90;
shfl.sync.bfly.b32 %r237|%p27, %r235, %r219, %r211, %r213;
mov.b32 %f91, %r237;
add.ftz.f32 %f92, %f90, %f91;
mov.b32 %r238, %f92;
shfl.sync.bfly.b32 %r240|%p28, %r238, %r222, %r211, %r213;
mov.b32 %f93, %r240;
add.ftz.f32 %f94, %f92, %f93;
mov.b32 %r241, %f94;
shfl.sync.bfly.b32 %r243|%p29, %r241, %r225, %r211, %r213;
mov.b32 %f95, %r243;
add.ftz.f32 %f127, %f94, %f95;
$L__BB72_29:
setp.ne.s32 %p30, %r2, 0;
@%p30 bra $L__BB72_39;
setp.ne.s64 %p31, %rd17, 0;
add.ftz.f32 %f96, %f123, %f18;
selp.f32 %f133, %f96, %f18, %p31;
@%p24 bra $L__BB72_38;
add.ftz.f32 %f97, %f124, %f127;
selp.f32 %f22, %f97, %f127, %p1;
setp.eq.s32 %p33, %r34, 1;
@%p33 bra $L__BB72_36;
setp.eq.s32 %p34, %r34, 2;
@%p34 bra $L__BB72_35;
setp.ne.s32 %p35, %r34, 3;
@%p35 bra $L__BB72_37;
mov.f32 %f98, 0f40E00000;
min.ftz.f32 %f99, %f22, %f98;
min.ftz.f32 %f100, %f133, %f98;
mov.f32 %f101, 0fC0E00000;
max.ftz.f32 %f102, %f100, %f101;
mul.ftz.f32 %f103, %f99, 0f3FD9DB23;
mul.ftz.f32 %f104, %f103, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f105, %f104;
add.ftz.f32 %f106, %f105, 0f3F800000;
div.approx.ftz.f32 %f107, %f99, %f106;
add.ftz.f32 %f108, %f102, 0f3F800000;
mul.ftz.f32 %f133, %f108, %f107;
bra.uni $L__BB72_38;
$L__BB72_36:
mul.ftz.f32 %f113, %f22, 0f3F000000;
mul.ftz.f32 %f114, %f22, 0f3D372713;
fma.rn.ftz.f32 %f115, %f22, %f114, 0f3F800000;
mul.ftz.f32 %f116, %f22, 0f3F4C422A;
mul.ftz.f32 %f117, %f116, %f115;
tanh.approx.f32 %f118, %f117;
add.ftz.f32 %f119, %f118, 0f3F800000;
mul.ftz.f32 %f120, %f113, %f119;
mul.ftz.f32 %f133, %f133, %f120;
bra.uni $L__BB72_38;
$L__BB72_35:
mul.ftz.f32 %f109, %f22, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f110, %f109;
add.ftz.f32 %f111, %f110, 0f3F800000;
div.approx.ftz.f32 %f112, %f22, %f111;
mul.ftz.f32 %f133, %f133, %f112;
bra.uni $L__BB72_38;
$L__BB72_37:
mul.ftz.f32 %f133, %f133, %f22;
$L__BB72_38:
cvta.to.global.u64 %rd72, %rd20;
mov.u32 %r247, %ctaid.y;
mad.lo.s32 %r249, %r247, %r45, %r4;
mad.lo.s32 %r250, %r11, %r51, %r249;
mul.wide.u32 %rd73, %r250, 4;
add.s64 %rd74, %rd72, %rd73;
st.global.f32 [%rd74], %f133;
$L__BB72_39:
ret;
}
.entry _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<13>;
.reg .b16 %rs<23>;
.reg .f32 %f<39>;
.reg .b32 %r<164>;
.reg .b64 %rd<37>;
.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];
ld.param.u64 %rd7, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd8, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd9, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd10, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r18, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r22, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r26, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r27, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r28, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r29, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r24, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r23, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r21, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r20, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r19, [_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
mov.u32 %r161, %ctaid.y;
setp.eq.s64 %p2, %rd9, 0;
@%p2 bra $L__BB73_2;
cvta.to.global.u64 %rd11, %rd9;
mul.wide.u32 %rd12, %r161, 4;
add.s64 %rd13, %rd11, %rd12;
ld.global.nc.u32 %r160, [%rd13];
mul.hi.u32 %r35, %r161, %r19;
add.s32 %r36, %r35, %r161;
shr.u32 %r37, %r36, %r20;
mul.lo.s32 %r38, %r37, %r21;
sub.s32 %r161, %r161, %r38;
bra.uni $L__BB73_3;
$L__BB73_2:
mul.hi.u32 %r39, %r161, %r23;
add.s32 %r40, %r39, %r161;
shr.u32 %r160, %r40, %r24;
$L__BB73_3:
mov.u32 %r41, %tid.x;
mov.u32 %r42, %tid.y;
shl.b32 %r43, %r42, 5;
add.s32 %r44, %r43, %r41;
shr.s32 %r45, %r44, 31;
shr.u32 %r46, %r45, 28;
add.s32 %r47, %r44, %r46;
shr.s32 %r163, %r47, 4;
shr.u32 %r48, %r18, 8;
setp.ge.s32 %p3, %r163, %r48;
mov.f32 %f38, 0f00000000;
@%p3 bra $L__BB73_9;
mov.u32 %r49, %ctaid.z;
mul.lo.s32 %r50, %r161, %r27;
cvt.u64.u32 %rd14, %r50;
mul.lo.s32 %r51, %r49, %r33;
cvt.u64.u32 %rd15, %r51;
and.b32 %r59, %r47, -16;
sub.s32 %r8, %r44, %r59;
shr.s32 %r60, %r8, 31;
shr.u32 %r61, %r60, 30;
add.s32 %r62, %r8, %r61;
shr.s32 %r63, %r62, 2;
shl.b32 %r64, %r63, 1;
shl.b32 %r65, %r63, 5;
and.b32 %r66, %r62, -4;
sub.s32 %r67, %r8, %r66;
shl.b32 %r68, %r67, 2;
add.s32 %r69, %r65, %r68;
cvt.s64.s32 %rd16, %r69;
cvt.s64.s32 %rd17, %r64;
add.s64 %rd18, %rd15, %rd17;
add.s64 %rd1, %rd18, %rd14;
cvt.s64.s32 %rd2, %r67;
add.s32 %r9, %r63, -2;
mul.hi.u32 %r70, %r49, %r29;
add.s32 %r71, %r70, %r49;
shr.u32 %r72, %r71, %r30;
mad.lo.s32 %r73, %r72, %r32, %r163;
mad.lo.s32 %r74, %r160, %r26, %r73;
mov.u32 %r75, %ctaid.x;
mad.lo.s32 %r76, %r75, %r22, %r74;
mul.wide.s32 %rd19, %r76, 144;
cvta.to.global.u64 %rd20, %rd7;
add.s64 %rd36, %rd20, %rd19;
shl.b32 %r162, %r163, 3;
add.s64 %rd4, %rd16, 16;
mov.f32 %f38, 0f00000000;
cvta.to.global.u64 %rd27, %rd8;
shl.b64 %rd31, %rd2, 2;
$L__BB73_5:
add.s64 %rd21, %rd36, %rd4;
ld.global.nc.u32 %r13, [%rd21];
ld.global.nc.u32 %r14, [%rd21+16];
setp.lt.s32 %p4, %r8, 8;
@%p4 bra $L__BB73_7;
bra.uni $L__BB73_6;
$L__BB73_7:
mul.wide.s32 %rd24, %r9, 2;
add.s64 %rd25, %rd36, %rd24;
ld.global.nc.u16 %rs17, [%rd25+8];
and.b16 %rs22, %rs17, 16191;
ld.global.nc.u16 %rs18, [%rd25+12];
and.b16 %rs21, %rs18, 16191;
bra.uni $L__BB73_8;
$L__BB73_6:
mul.wide.s32 %rd22, %r9, 2;
add.s64 %rd23, %rd36, %rd22;
ld.global.nc.u16 %rs7, [%rd23+12];
and.b16 %rs8, %rs7, 3855;
ld.global.nc.u16 %rs9, [%rd23+4];
and.b16 %rs10, %rs9, -16192;
shr.u16 %rs11, %rs10, 2;
or.b16 %rs22, %rs11, %rs8;
shr.u16 %rs12, %rs7, 4;
and.b16 %rs13, %rs12, 3855;
ld.global.nc.u16 %rs14, [%rd23+8];
and.b16 %rs15, %rs14, -16192;
shr.u16 %rs16, %rs15, 2;
or.b16 %rs21, %rs16, %rs13;
$L__BB73_8:
cvt.u64.u32 %rd26, %r162;
add.s64 %rd28, %rd1, %rd26;
mul.lo.s64 %rd29, %rd28, 36;
add.s64 %rd30, %rd27, %rd29;
ld.global.nc.u32 %r77, [%rd30];
{.reg .f16 low,high;
mov.b32 {low,high},%r77;
cvt.f32.f16 %f7, low;}
add.s64 %rd32, %rd30, %rd31;
ld.global.nc.u32 %r81, [%rd32+4];
ld.global.nc.u32 %r85, [%rd32+20];
ld.global.nc.u32 %r78, [%rd30+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r78;
cvt.f32.f16 %f8, low;}
ld.global.nc.u32 %r97, [%rd32+40];
ld.global.nc.u32 %r101, [%rd32+56];
and.b32 %r80, %r13, 252645135;
mov.u32 %r106, 0;
dp4a.s32.s32 %r79, %r80, %r81, %r106;
and.b32 %r84, %r14, 252645135;
dp4a.s32.s32 %r83, %r84, %r85, %r79;
mov.u32 %r108, 16843009;
dp4a.s32.s32 %r87, %r108, %r81, %r106;
dp4a.s32.s32 %r91, %r108, %r85, %r87;
cvt.u32.u16 %r113, %rs22;
and.b32 %r114, %r113, 255;
mul.lo.s32 %r115, %r83, %r114;
cvt.rn.f32.s32 %f11, %r115;
fma.rn.ftz.f32 %f12, %f7, %f11, 0f00000000;
cvt.u32.u16 %r116, %rs21;
and.b32 %r117, %r116, 255;
mul.lo.s32 %r118, %r91, %r117;
cvt.rn.f32.s32 %f13, %r118;
fma.rn.ftz.f32 %f14, %f7, %f13, 0f00000000;
shr.u32 %r119, %r13, 4;
and.b32 %r96, %r119, 252645135;
shr.u32 %r120, %r14, 4;
and.b32 %r100, %r120, 252645135;
dp4a.s32.s32 %r95, %r96, %r97, %r106;
dp4a.s32.s32 %r99, %r100, %r101, %r95;
dp4a.s32.s32 %r103, %r108, %r97, %r106;
dp4a.s32.s32 %r107, %r108, %r101, %r103;
shr.u16 %rs19, %rs22, 8;
cvt.u32.u16 %r121, %rs19;
mul.lo.s32 %r122, %r99, %r121;
cvt.rn.f32.s32 %f15, %r122;
fma.rn.ftz.f32 %f16, %f8, %f15, %f12;
shr.u16 %rs20, %rs21, 8;
cvt.u32.u16 %r123, %rs20;
mul.lo.s32 %r124, %r107, %r123;
cvt.rn.f32.s32 %f17, %r124;
fma.rn.ftz.f32 %f18, %f8, %f17, %f14;
ld.global.nc.u32 %r111, [%rd36];
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f9, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f10, high;}
mul.ftz.f32 %f19, %f16, %f9;
mul.ftz.f32 %f20, %f18, %f10;
sub.ftz.f32 %f21, %f19, %f20;
add.ftz.f32 %f38, %f38, %f21;
add.s64 %rd36, %rd36, 1152;
add.s32 %r162, %r162, 64;
add.s32 %r163, %r163, 8;
setp.lt.s32 %p5, %r163, %r48;
@%p5 bra $L__BB73_5;
$L__BB73_9:
setp.eq.s32 %p6, %r42, 0;
@%p6 bra $L__BB73_11;
shl.b32 %r129, %r42, 7;
mov.u32 %r130, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r131, %r130, %r129;
shl.b32 %r132, %r41, 2;
add.s32 %r133, %r131, %r132;
st.shared.f32 [%r133+-128], %f38;
$L__BB73_11:
setp.ne.s32 %p7, %r42, 0;
bar.sync 0;
@%p7 bra $L__BB73_14;
shl.b32 %r136, %r41, 2;
mov.u32 %r137, _ZZ13mul_mat_vec_qIL9ggml_type12ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r138, %r137, %r136;
mov.u32 %r139, 2;
ld.shared.f32 %f22, [%r138];
add.ftz.f32 %f23, %f38, %f22;
ld.shared.f32 %f24, [%r138+128];
add.ftz.f32 %f25, %f23, %f24;
ld.shared.f32 %f26, [%r138+256];
add.ftz.f32 %f27, %f25, %f26;
mov.b32 %r140, %f27;
mov.u32 %r141, 31;
mov.u32 %r142, 16;
mov.u32 %r143, -1;
shfl.sync.bfly.b32 %r144|%p8, %r140, %r142, %r141, %r143;
mov.b32 %f28, %r144;
add.ftz.f32 %f29, %f27, %f28;
mov.b32 %r145, %f29;
mov.u32 %r146, 8;
shfl.sync.bfly.b32 %r147|%p9, %r145, %r146, %r141, %r143;
mov.b32 %f30, %r147;
add.ftz.f32 %f31, %f29, %f30;
mov.b32 %r148, %f31;
mov.u32 %r149, 4;
shfl.sync.bfly.b32 %r150|%p10, %r148, %r149, %r141, %r143;
mov.b32 %f32, %r150;
add.ftz.f32 %f33, %f31, %f32;
mov.b32 %r151, %f33;
shfl.sync.bfly.b32 %r152|%p11, %r151, %r139, %r141, %r143;
mov.b32 %f34, %r152;
add.ftz.f32 %f4, %f33, %f34;
mov.b32 %r153, %f4;
mov.u32 %r154, 1;
shfl.sync.bfly.b32 %r17|%p1, %r153, %r154, %r141, %r143;
setp.ne.s32 %p12, %r41, 0;
@%p12 bra $L__BB73_14;
mov.u32 %r155, %ctaid.x;
mov.u32 %r156, %ctaid.y;
mad.lo.s32 %r157, %r156, %r28, %r155;
mov.u32 %r158, %ctaid.z;
mad.lo.s32 %r159, %r158, %r34, %r157;
cvta.to.global.u64 %rd33, %rd10;
mul.wide.u32 %rd34, %r159, 4;
add.s64 %rd35, %rd33, %rd34;
mov.b32 %f35, %r17;
add.ftz.f32 %f36, %f4, %f35;
st.global.f32 [%rd35], %f36;
$L__BB73_14:
ret;
}
)PTX"
