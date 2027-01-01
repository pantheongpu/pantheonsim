R"PTX(.version 9.0
.target sm_86
.address_size 64

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<15>;
.reg .b16 %rs<36>;
.reg .f32 %f<56>;
.reg .b32 %r<163>;
.reg .b64 %rd<75>;

.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];

ld.param.u64 %rd17, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd18, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd15, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd16, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r30, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r34, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
ld.param.u32 %r42, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r33, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r32, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r31, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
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
@%p1 bra $L__BB37_2;

cvta.to.global.u64 %rd19, %rd15;
mul.wide.u32 %rd20, %r158, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.u32 %r157, [%rd21];
mul.hi.u32 %r48, %r158, %r31;
add.s32 %r49, %r48, %r158;
shr.u32 %r50, %r49, %r32;
mul.lo.s32 %r51, %r50, %r33;
sub.s32 %r158, %r158, %r51;
bra.uni $L__BB37_3;

$L__BB37_2:
mul.hi.u32 %r52, %r158, %r35;
add.s32 %r53, %r52, %r158;
shr.u32 %r157, %r53, %r36;

$L__BB37_3:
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
@%p2 bra $L__BB37_10;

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
@%p3 bra $L__BB37_7;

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

$L__BB37_6:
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
@%p4 bra $L__BB37_6;

$L__BB37_7:
setp.lt.u32 %p5, %r19, 96;
@%p5 bra $L__BB37_10;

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

$L__BB37_9:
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
@%p6 bra $L__BB37_9;

$L__BB37_10:
setp.eq.s32 %p7, %r1, 0;
@%p7 bra $L__BB37_12;

shl.b32 %r130, %r1, 7;
mov.u32 %r131, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r132, %r131, %r130;
shl.b32 %r133, %r2, 2;
add.s32 %r134, %r132, %r133;
st.shared.f32 [%r134+-128], %f55;

$L__BB37_12:
setp.ne.s32 %p8, %r1, 0;
bar.sync 0;
@%p8 bra $L__BB37_15;

mov.u32 %r135, %ctaid.y;
mad.lo.s32 %r136, %r135, %r40, %r4;
mad.lo.s32 %r29, %r12, %r46, %r136;
shl.b32 %r137, %r2, 2;
mov.u32 %r138, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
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
@%p14 bra $L__BB37_15;

cvta.to.global.u64 %rd70, %rd16;
mul.wide.u32 %rd71, %r29, 4;
add.s64 %rd72, %rd70, %rd71;
st.global.f32 [%rd72], %f8;

$L__BB37_15:
ret;

}

.entry _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj(
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1,
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2,
.param .align 8 .b8 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3[32],
.param .u64 _Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4,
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
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<38>;
.reg .b16 %rs<51>;
.reg .f32 %f<146>;
.reg .b32 %r<213>;
.reg .b64 %rd<98>;

.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared[384];

.shared .align 4 .b8 _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate[384];

ld.param.u64 %rd22, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_0];
ld.param.u64 %rd28, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_1];
ld.param.u64 %rd23, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_2];
ld.param.u64 %rd27, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_4];
ld.param.u32 %r52, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_5];
ld.param.u32 %r39, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_7];
ld.param.u32 %r43, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_11];
ld.param.u32 %r44, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_12];
ld.param.u32 %r45, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r49, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_15];
ld.param.u32 %r50, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_16];
ld.param.u32 %r51, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
ld.param.u32 %r47, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14+4];
ld.param.u32 %r46, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_14];
ld.param.u32 %r41, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10+4];
ld.param.u32 %r40, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_10];
ld.param.u32 %r38, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+8];
ld.param.u32 %r37, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6+4];
ld.param.u32 %r36, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_6];
ld.param.u32 %r35, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+24];
ld.param.u64 %rd26, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+16];
ld.param.u64 %rd25, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3+8];
ld.param.u64 %rd24, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_3];
cvta.to.global.u64 %rd1, %rd28;
mov.u32 %r1, %tid.y;
shl.b32 %r53, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r53, %r2;
mov.u32 %r4, %ctaid.x;
shr.u32 %r5, %r52, 5;
mov.u32 %r6, %ctaid.y;
setp.eq.s64 %p2, %rd23, 0;
@%p2 bra $L__BB36_2;

cvta.to.global.u64 %rd29, %rd23;
mul.wide.u32 %rd30, %r6, 4;
add.s64 %rd31, %rd29, %rd30;
ld.global.nc.u32 %r209, [%rd31];
mul.hi.u32 %r54, %r6, %r36;
add.s32 %r55, %r54, %r6;
shr.u32 %r56, %r55, %r37;
mul.lo.s32 %r57, %r56, %r38;
sub.s32 %r210, %r6, %r57;
bra.uni $L__BB36_3;

$L__BB36_2:
mul.hi.u32 %r58, %r6, %r40;
add.s32 %r59, %r58, %r6;
shr.u32 %r209, %r59, %r41;
mov.u32 %r210, %r6;

$L__BB36_3:
mov.u32 %r12, %ctaid.z;
setp.ne.s64 %p3, %rd26, 0;
setp.ne.s64 %p4, %rd25, 0;
and.pred %p1, %p3, %p4;
selp.b32 %r13, %r6, %r209, %p2;
setp.eq.s64 %p6, %rd24, 0;
mov.f32 %f130, 0f00000000;
mov.f32 %f129, %f130;
@%p6 bra $L__BB36_6;

or.b32 %r60, %r2, %r1;
setp.ne.s32 %p7, %r60, 0;
@%p7 bra $L__BB36_6;

cvta.to.global.u64 %rd32, %rd24;
cvt.u64.u32 %rd33, %r2;
cvt.s64.s32 %rd34, %r4;
add.s64 %rd35, %rd33, %rd34;
mul.lo.s32 %r61, %r12, %r51;
cvt.u64.u32 %rd36, %r61;
add.s64 %rd37, %rd35, %rd36;
mul.lo.s32 %r62, %r13, %r45;
cvt.u64.u32 %rd38, %r62;
add.s64 %rd39, %rd37, %rd38;
shl.b64 %rd40, %rd39, 2;
add.s64 %rd41, %rd32, %rd40;
ld.global.f32 %f129, [%rd41];

$L__BB36_6:
not.pred %p8, %p1;
@%p8 bra $L__BB36_9;

or.b32 %r63, %r2, %r1;
setp.ne.s32 %p9, %r63, 0;
@%p9 bra $L__BB36_9;

cvta.to.global.u64 %rd42, %rd26;
cvt.u64.u32 %rd43, %r2;
cvt.s64.s32 %rd44, %r4;
add.s64 %rd45, %rd43, %rd44;
mul.lo.s32 %r64, %r12, %r51;
cvt.u64.u32 %rd46, %r64;
add.s64 %rd47, %rd45, %rd46;
mul.lo.s32 %r65, %r13, %r45;
cvt.u64.u32 %rd48, %r65;
add.s64 %rd49, %rd47, %rd48;
shl.b64 %rd50, %rd49, 2;
add.s64 %rd51, %rd42, %rd50;
ld.global.f32 %f130, [%rd51];

$L__BB36_9:
mul.lo.s32 %r66, %r12, %r50;
cvt.u64.u32 %rd52, %r66;
mul.lo.s32 %r67, %r210, %r44;
cvt.u64.u32 %rd53, %r67;
add.s64 %rd5, %rd53, %rd52;
mul.hi.u32 %r68, %r12, %r46;
add.s32 %r69, %r68, %r12;
shr.u32 %r70, %r69, %r47;
mul.lo.s32 %r14, %r70, %r49;
mul.lo.s32 %r15, %r209, %r43;
mul.lo.s32 %r16, %r4, %r39;
shr.s32 %r71, %r3, 31;
shr.u32 %r72, %r71, 30;
add.s32 %r73, %r3, %r72;
shr.s32 %r212, %r73, 2;
setp.ge.s32 %p10, %r212, %r5;
mov.f32 %f138, 0f00000000;
mov.f32 %f141, %f138;
@%p10 bra $L__BB36_21;

and.b32 %r77, %r73, -4;
sub.s32 %r18, %r3, %r77;
not.b32 %r78, %r212;
add.s32 %r19, %r5, %r78;
and.b32 %r79, %r19, 32;
setp.ne.s32 %p11, %r79, 0;
mov.f32 %f141, 0f00000000;
mov.f32 %f138, %f141;
@%p11 bra $L__BB36_14;

cvta.to.global.u64 %rd54, %rd22;
cvt.u64.u32 %rd55, %r212;
add.s64 %rd56, %rd5, %rd55;
add.s32 %r89, %r15, %r16;
add.s32 %r90, %r89, %r14;
add.s32 %r91, %r90, %r212;
cvt.s64.s32 %rd6, %r91;
mul.wide.s32 %rd57, %r91, 34;
add.s64 %rd58, %rd54, %rd57;
shl.b32 %r92, %r18, 2;
mul.wide.s32 %rd59, %r92, 2;
add.s64 %rd60, %rd58, %rd59;
mul.lo.s64 %rd61, %rd56, 36;
add.s64 %rd62, %rd1, %rd61;
add.s64 %rd63, %rd62, 4;
cvt.s64.s32 %rd7, %r92;
ld.global.nc.u16 %rs12, [%rd60+2];
or.b32 %r93, %r92, 1;
ld.global.nc.u16 %rs13, [%rd60+4];
mov.b32 %r82, {%rs12, %rs13};
shl.b32 %r94, %r18, 1;
mul.wide.s32 %rd64, %r94, 4;
add.s64 %rd65, %rd63, %rd64;
ld.global.nc.u32 %r20, [%rd65];
sub.s32 %r95, %r93, %r94;
ld.global.nc.u16 %rs14, [%rd60+6];
ld.global.nc.u16 %rs15, [%rd60+8];
mov.b32 %r86, {%rs14, %rs15};
mul.wide.s32 %rd66, %r95, 4;
add.s64 %rd67, %rd63, %rd66;
ld.global.nc.u32 %r21, [%rd67];
ld.global.nc.u16 %rs9, [%rd58];

{ cvt.f32.f16 %f47, %rs9;}


ld.global.nc.u32 %r22, [%rd62];

{.reg .f16 low,high;
mov.b32 {low,high}, %r22;
mov.b16 %rs10, low;}


{ cvt.f32.f16 %f48, %rs10;}


mov.u32 %r84, 0;

dp4a.s32.s32 %r81, %r82, %r20, %r84;


dp4a.s32.s32 %r85, %r86, %r21, %r81;

mul.ftz.f32 %f50, %f47, %f48;
cvt.rn.f32.s32 %f51, %r85;
fma.rn.ftz.f32 %f141, %f50, %f51, 0f00000000;
mov.f32 %f138, 0f00000000;
setp.eq.s64 %p12, %rd25, 0;
@%p12 bra $L__BB36_13;

cvta.to.global.u64 %rd68, %rd25;
mul.lo.s64 %rd69, %rd6, 34;
add.s64 %rd70, %rd68, %rd69;
shl.b64 %rd71, %rd7, 1;
add.s64 %rd72, %rd70, %rd71;
ld.global.u16 %rs19, [%rd72+2];
ld.global.u16 %rs20, [%rd72+4];
mov.b32 %r98, {%rs19, %rs20};
ld.global.u16 %rs21, [%rd72+6];
ld.global.u16 %rs22, [%rd72+8];
mov.b32 %r102, {%rs21, %rs22};
ld.global.u16 %rs16, [%rd70];

{ cvt.f32.f16 %f52, %rs16;}



{.reg .f16 low,high;
mov.b32 {low,high}, %r22;
mov.b16 %rs17, low;}


{ cvt.f32.f16 %f53, %rs17;}



dp4a.s32.s32 %r97, %r98, %r20, %r84;


dp4a.s32.s32 %r101, %r102, %r21, %r97;

mul.ftz.f32 %f54, %f52, %f53;
cvt.rn.f32.s32 %f55, %r101;
fma.rn.ftz.f32 %f138, %f54, %f55, 0f00000000;

$L__BB36_13:
add.s32 %r212, %r212, 32;

$L__BB36_14:
and.b32 %r105, %r19, -32;
setp.eq.s32 %p13, %r105, 0;
@%p13 bra $L__BB36_21;

shl.b32 %r106, %r18, 2;
or.b32 %r107, %r106, 1;
shl.b32 %r108, %r18, 1;
cvt.s64.s32 %rd8, %r108;
sub.s32 %r109, %r107, %r108;
cvt.s64.s32 %rd9, %r109;
add.s32 %r110, %r212, %r14;
add.s32 %r111, %r110, %r15;
add.s32 %r112, %r111, %r16;
mul.wide.s32 %rd10, %r112, 34;
mul.wide.s32 %rd73, %r106, 2;
add.s64 %rd74, %rd10, %rd73;
add.s64 %rd11, %rd74, 2;
cvta.to.global.u64 %rd96, %rd22;
cvta.to.global.u64 %rd97, %rd25;

$L__BB36_16:
cvt.u64.u32 %rd75, %r212;
add.s64 %rd76, %rd5, %rd75;
mul.lo.s64 %rd77, %rd76, 36;
add.s64 %rd78, %rd1, %rd77;
add.s64 %rd79, %rd78, 4;
add.s64 %rd16, %rd96, %rd11;
ld.global.nc.u16 %rs26, [%rd16];
ld.global.nc.u16 %rs27, [%rd16+2];
mov.b32 %r115, {%rs26, %rs27};
shl.b64 %rd80, %rd8, 2;
add.s64 %rd81, %rd79, %rd80;
ld.global.nc.u32 %r26, [%rd81];
ld.global.nc.u16 %rs28, [%rd16+4];
ld.global.nc.u16 %rs29, [%rd16+6];
mov.b32 %r119, {%rs28, %rs29};
shl.b64 %rd82, %rd9, 2;
add.s64 %rd83, %rd79, %rd82;
ld.global.nc.u32 %r27, [%rd83];
add.s64 %rd17, %rd96, %rd10;
ld.global.nc.u16 %rs23, [%rd17];

{ cvt.f32.f16 %f56, %rs23;}


ld.global.nc.u32 %r28, [%rd78];

{.reg .f16 low,high;
mov.b32 {low,high}, %r28;
mov.b16 %rs24, low;}


{ cvt.f32.f16 %f57, %rs24;}


mov.u32 %r117, 0;

dp4a.s32.s32 %r114, %r115, %r26, %r117;


dp4a.s32.s32 %r118, %r119, %r27, %r114;

mul.ftz.f32 %f58, %f56, %f57;
cvt.rn.f32.s32 %f59, %r118;
fma.rn.ftz.f32 %f14, %f58, %f59, %f141;
add.s64 %rd18, %rd97, %rd11;
add.s64 %rd19, %rd97, %rd10;
setp.eq.s64 %p14, %rd25, 0;
@%p14 bra $L__BB36_18;

ld.global.u16 %rs33, [%rd18];
ld.global.u16 %rs34, [%rd18+2];
mov.b32 %r124, {%rs33, %rs34};
ld.global.u16 %rs35, [%rd18+4];
ld.global.u16 %rs36, [%rd18+6];
mov.b32 %r128, {%rs35, %rs36};
ld.global.u16 %rs30, [%rd19];

{ cvt.f32.f16 %f60, %rs30;}



{.reg .f16 low,high;
mov.b32 {low,high}, %r28;
mov.b16 %rs31, low;}


{ cvt.f32.f16 %f61, %rs31;}



dp4a.s32.s32 %r123, %r124, %r26, %r117;


dp4a.s32.s32 %r127, %r128, %r27, %r123;

mul.ftz.f32 %f62, %f60, %f61;
cvt.rn.f32.s32 %f63, %r127;
fma.rn.ftz.f32 %f138, %f62, %f63, %f138;

$L__BB36_18:
add.s32 %r140, %r212, 32;
cvt.u64.u32 %rd84, %r140;
add.s64 %rd85, %rd5, %rd84;
mul.lo.s64 %rd86, %rd85, 36;
add.s64 %rd87, %rd1, %rd86;
add.s64 %rd88, %rd87, 4;
ld.global.nc.u16 %rs40, [%rd16+1088];
ld.global.nc.u16 %rs41, [%rd16+1090];
mov.b32 %r133, {%rs40, %rs41};
add.s64 %rd90, %rd88, %rd80;
ld.global.nc.u32 %r29, [%rd90];
ld.global.nc.u16 %rs42, [%rd16+1092];
ld.global.nc.u16 %rs43, [%rd16+1094];
mov.b32 %r137, {%rs42, %rs43};
add.s64 %rd92, %rd88, %rd82;
ld.global.nc.u32 %r30, [%rd92];
ld.global.nc.u16 %rs37, [%rd17+1088];

{ cvt.f32.f16 %f64, %rs37;}


ld.global.nc.u32 %r31, [%rd87];

{.reg .f16 low,high;
mov.b32 {low,high}, %r31;
mov.b16 %rs38, low;}


{ cvt.f32.f16 %f65, %rs38;}



dp4a.s32.s32 %r132, %r133, %r29, %r117;


dp4a.s32.s32 %r136, %r137, %r30, %r132;

mul.ftz.f32 %f66, %f64, %f65;
cvt.rn.f32.s32 %f67, %r136;
fma.rn.ftz.f32 %f141, %f66, %f67, %f14;
@%p14 bra $L__BB36_20;

ld.global.u16 %rs47, [%rd18+1088];
ld.global.u16 %rs48, [%rd18+1090];
mov.b32 %r143, {%rs47, %rs48};
ld.global.u16 %rs49, [%rd18+1092];
ld.global.u16 %rs50, [%rd18+1094];
mov.b32 %r147, {%rs49, %rs50};
ld.global.u16 %rs44, [%rd19+1088];

{ cvt.f32.f16 %f68, %rs44;}



{.reg .f16 low,high;
mov.b32 {low,high}, %r31;
mov.b16 %rs45, low;}


{ cvt.f32.f16 %f69, %rs45;}


mov.u32 %r145, 0;

dp4a.s32.s32 %r142, %r143, %r29, %r145;


dp4a.s32.s32 %r146, %r147, %r30, %r142;

mul.ftz.f32 %f70, %f68, %f69;
cvt.rn.f32.s32 %f71, %r146;
fma.rn.ftz.f32 %f138, %f70, %f71, %f138;

$L__BB36_20:
add.s64 %rd97, %rd97, 2176;
add.s64 %rd96, %rd96, 2176;
add.s32 %r212, %r212, 64;
setp.lt.s32 %p16, %r212, %r5;
@%p16 bra $L__BB36_16;

$L__BB36_21:
setp.eq.s32 %p17, %r1, 0;
@%p17 bra $L__BB36_24;

setp.eq.s64 %p18, %rd25, 0;
add.s32 %r33, %r1, -1;
shl.b32 %r150, %r1, 7;
mov.u32 %r151, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r152, %r151, %r150;
shl.b32 %r153, %r2, 2;
add.s32 %r154, %r152, %r153;
st.shared.f32 [%r154+-128], %f141;
@%p18 bra $L__BB36_24;

shl.b32 %r155, %r33, 7;
mov.u32 %r156, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r157, %r156, %r155;
add.s32 %r159, %r157, %r153;
st.shared.f32 [%r159], %f138;

$L__BB36_24:
setp.ne.s32 %p19, %r1, 0;
bar.sync 0;
@%p19 bra $L__BB36_40;

shl.b32 %r160, %r2, 2;
mov.u32 %r161, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE10tmp_shared;
add.s32 %r34, %r161, %r160;
ld.shared.f32 %f72, [%r34];
add.ftz.f32 %f22, %f141, %f72;
@%p4 bra $L__BB36_27;
bra.uni $L__BB36_26;

$L__BB36_27:
mov.u32 %r163, _ZZ13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjE15tmp_shared_gate;
add.s32 %r164, %r163, %r160;
ld.shared.f32 %f76, [%r164];
add.ftz.f32 %f77, %f138, %f76;
ld.shared.f32 %f78, [%r34+128];
add.ftz.f32 %f79, %f22, %f78;
ld.shared.f32 %f80, [%r164+128];
add.ftz.f32 %f81, %f77, %f80;
ld.shared.f32 %f82, [%r34+256];
add.ftz.f32 %f143, %f79, %f82;
ld.shared.f32 %f83, [%r164+256];
add.ftz.f32 %f138, %f81, %f83;
bra.uni $L__BB36_28;

$L__BB36_26:
ld.shared.f32 %f73, [%r34+128];
add.ftz.f32 %f74, %f22, %f73;
ld.shared.f32 %f75, [%r34+256];
add.ftz.f32 %f143, %f74, %f75;

$L__BB36_28:
mov.b32 %r165, %f143;
mov.u32 %r166, 31;
mov.u32 %r167, 16;
mov.u32 %r168, -1;
shfl.sync.bfly.b32 %r169|%p21, %r165, %r167, %r166, %r168;
mov.b32 %f84, %r169;
add.ftz.f32 %f85, %f143, %f84;
mov.b32 %r170, %f85;
mov.u32 %r171, 8;
shfl.sync.bfly.b32 %r172|%p22, %r170, %r171, %r166, %r168;
mov.b32 %f86, %r172;
add.ftz.f32 %f87, %f85, %f86;
mov.b32 %r173, %f87;
mov.u32 %r174, 4;
shfl.sync.bfly.b32 %r175|%p23, %r173, %r174, %r166, %r168;
mov.b32 %f88, %r175;
add.ftz.f32 %f89, %f87, %f88;
mov.b32 %r176, %f89;
mov.u32 %r177, 2;
shfl.sync.bfly.b32 %r178|%p24, %r176, %r177, %r166, %r168;
mov.b32 %f90, %r178;
add.ftz.f32 %f91, %f89, %f90;
mov.b32 %r179, %f91;
mov.u32 %r180, 1;
shfl.sync.bfly.b32 %r181|%p25, %r179, %r180, %r166, %r168;
mov.b32 %f92, %r181;
add.ftz.f32 %f28, %f91, %f92;
setp.eq.s64 %p26, %rd25, 0;
@%p26 bra $L__BB36_30;

mov.b32 %r182, %f138;
shfl.sync.bfly.b32 %r186|%p27, %r182, %r167, %r166, %r168;
mov.b32 %f93, %r186;
add.ftz.f32 %f94, %f138, %f93;
mov.b32 %r187, %f94;
shfl.sync.bfly.b32 %r189|%p28, %r187, %r171, %r166, %r168;
mov.b32 %f95, %r189;
add.ftz.f32 %f96, %f94, %f95;
mov.b32 %r190, %f96;
shfl.sync.bfly.b32 %r192|%p29, %r190, %r174, %r166, %r168;
mov.b32 %f97, %r192;
add.ftz.f32 %f98, %f96, %f97;
mov.b32 %r193, %f98;
shfl.sync.bfly.b32 %r195|%p30, %r193, %r177, %r166, %r168;
mov.b32 %f99, %r195;
add.ftz.f32 %f100, %f98, %f99;
mov.b32 %r196, %f100;
shfl.sync.bfly.b32 %r198|%p31, %r196, %r180, %r166, %r168;
mov.b32 %f101, %r198;
add.ftz.f32 %f138, %f100, %f101;

$L__BB36_30:
setp.ne.s32 %p32, %r2, 0;
@%p32 bra $L__BB36_40;

setp.ne.s64 %p33, %rd24, 0;
add.ftz.f32 %f102, %f129, %f28;
selp.f32 %f145, %f102, %f28, %p33;
@%p26 bra $L__BB36_39;

add.ftz.f32 %f103, %f130, %f138;
selp.f32 %f32, %f103, %f138, %p1;
setp.eq.s32 %p35, %r35, 1;
@%p35 bra $L__BB36_37;

setp.eq.s32 %p36, %r35, 2;
@%p36 bra $L__BB36_36;

setp.ne.s32 %p37, %r35, 3;
@%p37 bra $L__BB36_38;

mov.f32 %f104, 0f40E00000;
min.ftz.f32 %f105, %f32, %f104;
min.ftz.f32 %f106, %f145, %f104;
mov.f32 %f107, 0fC0E00000;
max.ftz.f32 %f108, %f106, %f107;
mul.ftz.f32 %f109, %f105, 0f3FD9DB23;
mul.ftz.f32 %f110, %f109, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
div.approx.ftz.f32 %f113, %f105, %f112;
add.ftz.f32 %f114, %f108, 0f3F800000;
mul.ftz.f32 %f145, %f114, %f113;
bra.uni $L__BB36_39;

$L__BB36_37:
mul.ftz.f32 %f119, %f32, 0f3F000000;
mul.ftz.f32 %f120, %f32, 0f3D372713;
fma.rn.ftz.f32 %f121, %f32, %f120, 0f3F800000;
mul.ftz.f32 %f122, %f32, 0f3F4C422A;
mul.ftz.f32 %f123, %f122, %f121;
tanh.approx.f32 %f124, %f123;
add.ftz.f32 %f125, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f119, %f125;
mul.ftz.f32 %f145, %f145, %f126;
bra.uni $L__BB36_39;

$L__BB36_36:
mul.ftz.f32 %f115, %f32, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
div.approx.ftz.f32 %f118, %f32, %f117;
mul.ftz.f32 %f145, %f145, %f118;
bra.uni $L__BB36_39;

$L__BB36_38:
mul.ftz.f32 %f145, %f32, %f145;

$L__BB36_39:
ld.param.u32 %r208, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_13];
ld.param.u32 %r207, [_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj_param_17];
mov.u32 %r206, %ctaid.z;
mov.u32 %r205, %ctaid.x;
cvta.to.global.u64 %rd93, %rd27;
mov.u32 %r201, %ctaid.y;
mad.lo.s32 %r203, %r201, %r208, %r205;
mad.lo.s32 %r204, %r206, %r207, %r203;
mul.wide.u32 %rd94, %r204, 4;
add.s64 %rd95, %rd93, %rd94;
st.global.f32 [%rd95], %f145;

$L__BB36_40:
ret;

}
)PTX"
