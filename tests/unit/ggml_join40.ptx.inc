R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 meta[];

.entry _Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi(
.param .u64 _Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_0,
.param .u64 _Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_1,
.param .u64 _Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_2,
.param .u32 _Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_3
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<109>;
.reg .b32 %r<104>;
.reg .b64 %rd<47>;
ld.param.u64 %rd19, [_Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_0];
ld.param.u64 %rd17, [_Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_1];
ld.param.u64 %rd18, [_Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_2];
ld.param.u32 %r51, [_Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi_param_3];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r52, %ctaid.z;
mov.u32 %r53, %nctaid.x;
mov.u32 %r54, %ctaid.x;
mad.lo.s32 %r55, %r52, %r53, %r54;
mov.u32 %r56, %nctaid.y;
mov.u32 %r57, %ctaid.y;
mad.lo.s32 %r1, %r55, %r56, %r57;
mul.lo.s32 %r2, %r1, %r51;
shl.b32 %r58, %r2, 7;
cvt.s64.s32 %rd2, %r58;
mov.u32 %r3, %tid.x;
shl.b32 %r4, %r51, 1;
setp.ge.s32 %p1, %r3, %r4;
@%p1 bra $L__BB8_7;
cvt.s64.s32 %rd3, %r2;
cvta.to.global.u64 %rd4, %rd17;
not.b32 %r59, %r3;
add.s32 %r5, %r4, %r59;
shr.u32 %r60, %r5, 7;
add.s32 %r61, %r60, 1;
and.b32 %r87, %r61, 3;
setp.eq.s32 %p2, %r87, 0;
mov.u32 %r88, %r3;
@%p2 bra $L__BB8_4;
shl.b32 %r62, %r3, 2;
mov.u32 %r63, meta;
add.s32 %r85, %r63, %r62;
shl.b64 %rd20, %rd3, 3;
add.s64 %rd21, %rd4, %rd20;
mul.wide.s32 %rd22, %r3, 4;
add.s64 %rd43, %rd21, %rd22;
mov.u32 %r88, %r3;
$L__BB8_3:
.pragma "nounroll";
ld.global.nc.f32 %f25, [%rd43];
st.shared.f32 [%r85], %f25;
add.s32 %r88, %r88, 128;
add.s32 %r85, %r85, 512;
add.s64 %rd43, %rd43, 512;
add.s32 %r87, %r87, -1;
setp.ne.s32 %p3, %r87, 0;
@%p3 bra $L__BB8_3;
$L__BB8_4:
setp.lt.u32 %p4, %r5, 384;
@%p4 bra $L__BB8_7;
shl.b32 %r64, %r88, 2;
mov.u32 %r65, meta;
add.s32 %r66, %r65, %r64;
add.s32 %r89, %r66, 1024;
shl.b64 %rd23, %rd3, 3;
add.s64 %rd24, %rd4, %rd23;
mul.wide.s32 %rd25, %r88, 4;
add.s64 %rd26, %rd24, %rd25;
add.s64 %rd44, %rd26, 1024;
$L__BB8_6:
ld.global.nc.f32 %f26, [%rd44+-1024];
st.shared.f32 [%r89+-1024], %f26;
ld.global.nc.f32 %f27, [%rd44+-512];
st.shared.f32 [%r89+-512], %f27;
ld.global.nc.f32 %f28, [%rd44];
st.shared.f32 [%r89], %f28;
ld.global.nc.f32 %f29, [%rd44+512];
st.shared.f32 [%r89+512], %f29;
add.s32 %r89, %r89, 2048;
add.s64 %rd44, %rd44, 2048;
add.s32 %r88, %r88, 512;
setp.lt.s32 %p5, %r88, %r4;
@%p5 bra $L__BB8_6;
$L__BB8_7:
bar.sync 0;
ld.shared.f32 %f97, [meta];
setp.lt.s32 %p6, %r51, 2;
@%p6 bra $L__BB8_14;
add.s32 %r68, %r51, -1;
and.b32 %r96, %r68, 3;
add.s32 %r69, %r51, -2;
setp.lt.u32 %p7, %r69, 3;
mov.u32 %r94, 1;
@%p7 bra $L__BB8_11;
sub.s32 %r91, %r51, %r96;
mov.u32 %r94, 1;
mov.u32 %r92, meta;
$L__BB8_10:
ld.shared.f32 %f31, [%r92+8];
max.ftz.f32 %f32, %f97, %f31;
ld.shared.f32 %f33, [%r92+16];
max.ftz.f32 %f34, %f32, %f33;
ld.shared.f32 %f35, [%r92+24];
max.ftz.f32 %f36, %f34, %f35;
add.s32 %r26, %r92, 32;
ld.shared.f32 %f37, [%r92+32];
max.ftz.f32 %f97, %f36, %f37;
add.s32 %r94, %r94, 4;
add.s32 %r91, %r91, -4;
setp.ne.s32 %p8, %r91, 1;
mov.u32 %r92, %r26;
@%p8 bra $L__BB8_10;
$L__BB8_11:
setp.eq.s32 %p9, %r96, 0;
@%p9 bra $L__BB8_14;
shl.b32 %r72, %r94, 3;
mov.u32 %r73, meta;
add.s32 %r95, %r73, %r72;
$L__BB8_13:
.pragma "nounroll";
ld.shared.f32 %f38, [%r95];
max.ftz.f32 %f97, %f97, %f38;
add.s32 %r95, %r95, 8;
add.s32 %r96, %r96, -1;
setp.ne.s32 %p10, %r96, 0;
@%p10 bra $L__BB8_13;
$L__BB8_14:
setp.lt.s32 %p11, %r51, 1;
mov.f32 %f108, 0f00000000;
mov.f32 %f106, %f108;
mov.f32 %f107, %f108;
@%p11 bra $L__BB8_21;
add.s32 %r75, %r51, -1;
and.b32 %r103, %r51, 3;
setp.lt.u32 %p12, %r75, 3;
mov.f32 %f107, 0f00000000;
mov.u32 %r101, 0;
mov.f32 %f106, %f107;
@%p12 bra $L__BB8_18;
sub.s32 %r100, %r51, %r103;
add.s32 %r78, %r3, 256;
cvt.s64.s32 %rd27, %r78;
add.s64 %rd28, %rd2, %rd27;
shl.b64 %rd29, %rd28, 2;
add.s64 %rd45, %rd1, %rd29;
add.s32 %r98, %r3, 384;
mov.f32 %f107, 0f00000000;
mov.u32 %r101, 0;
mov.u32 %r97, meta;
$L__BB8_17:
ld.shared.v4.f32 {%f46, %f47, %f48, %f49}, [%r97];
sub.ftz.f32 %f54, %f46, %f97;
mul.ftz.f32 %f55, %f54, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f56, %f55;
add.s32 %r79, %r98, -384;
cvt.s64.s32 %rd30, %r79;
add.s64 %rd31, %rd30, %rd2;
shl.b64 %rd32, %rd31, 2;
add.s64 %rd33, %rd1, %rd32;
ld.global.nc.f32 %f57, [%rd33];
fma.rn.ftz.f32 %f58, %f56, %f57, %f106;
fma.rn.ftz.f32 %f59, %f56, %f47, %f107;
sub.ftz.f32 %f60, %f48, %f97;
mul.ftz.f32 %f61, %f60, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f62, %f61;
ld.global.nc.f32 %f63, [%rd33+512];
fma.rn.ftz.f32 %f64, %f62, %f63, %f58;
fma.rn.ftz.f32 %f65, %f62, %f49, %f59;
ld.shared.v4.f32 {%f66, %f67, %f68, %f69}, [%r97+16];
sub.ftz.f32 %f74, %f66, %f97;
mul.ftz.f32 %f75, %f74, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f76, %f75;
ld.global.nc.f32 %f77, [%rd45];
fma.rn.ftz.f32 %f78, %f76, %f77, %f64;
fma.rn.ftz.f32 %f79, %f76, %f67, %f65;
sub.ftz.f32 %f80, %f68, %f97;
mul.ftz.f32 %f81, %f80, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f82, %f81;
ld.global.nc.f32 %f83, [%rd33+1536];
fma.rn.ftz.f32 %f106, %f82, %f83, %f78;
fma.rn.ftz.f32 %f107, %f82, %f69, %f79;
add.s32 %r101, %r101, 4;
add.s64 %rd45, %rd45, 2048;
add.s32 %r98, %r98, 512;
add.s32 %r97, %r97, 32;
add.s32 %r100, %r100, -4;
setp.ne.s32 %p13, %r100, 0;
@%p13 bra $L__BB8_17;
$L__BB8_18:
setp.eq.s32 %p14, %r103, 0;
@%p14 bra $L__BB8_21;
shl.b32 %r80, %r101, 7;
add.s32 %r81, %r3, %r80;
cvt.s64.s32 %rd34, %r81;
add.s64 %rd35, %rd2, %rd34;
shl.b64 %rd36, %rd35, 2;
add.s64 %rd46, %rd1, %rd36;
shl.b32 %r82, %r101, 3;
mov.u32 %r83, meta;
add.s32 %r102, %r83, %r82;
$L__BB8_20:
.pragma "nounroll";
ld.shared.v2.f32 {%f84, %f85}, [%r102];
sub.ftz.f32 %f88, %f84, %f97;
mul.ftz.f32 %f89, %f88, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f90, %f89;
ld.global.nc.f32 %f91, [%rd46];
fma.rn.ftz.f32 %f106, %f90, %f91, %f106;
fma.rn.ftz.f32 %f107, %f90, %f85, %f107;
add.s64 %rd46, %rd46, 512;
add.s32 %r102, %r102, 8;
add.s32 %r103, %r103, -1;
setp.ne.s32 %p15, %r103, 0;
@%p15 bra $L__BB8_20;
$L__BB8_21:
setp.eq.ftz.f32 %p16, %f107, 0f00000000;
setp.eq.ftz.f32 %p17, %f106, 0f00000000;
and.pred %p18, %p17, %p16;
@%p18 bra $L__BB8_23;
div.approx.ftz.f32 %f108, %f106, %f107;
$L__BB8_23:
cvt.s64.s32 %rd37, %r3;
shl.b32 %r84, %r1, 7;
cvt.s64.s32 %rd38, %r84;
add.s64 %rd39, %rd38, %rd37;
cvta.to.global.u64 %rd40, %rd18;
shl.b64 %rd41, %rd39, 2;
add.s64 %rd42, %rd40, %rd41;
st.global.f32 [%rd42], %f108;
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi16EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 4;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB12_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 8;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 5;
shl.b32 %r69, %r53, 4;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -32;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB12_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB12_9;
shl.b32 %r82, %r7, 5;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 5;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -64;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 7;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 12;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 11;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -8192;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB12_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB12_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB12_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB12_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB12_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -256;
add.s64 %rd55, %rd55, -16384;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB12_4;
$L__BB12_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB12_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 5;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 12;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 11;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 7;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -32;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB12_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB12_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB12_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB12_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB12_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-16384];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB12_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB12_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB12_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB12_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-32768];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-256];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB12_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB12_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB12_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB12_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-49152];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-512];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB12_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB12_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB12_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB12_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -16384;
add.s64 %rd58, %rd58, -65536;
add.s32 %r132, %r132, -128;
add.s64 %rd57, %rd57, -1024;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB12_11;
$L__BB12_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB12_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB12_30:
st.global.f32 [%rd1], %f151;
$L__BB12_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 3;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB25_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 8;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 4;
shl.b32 %r69, %r53, 3;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -16;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB25_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB25_9;
shl.b32 %r82, %r7, 4;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 4;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -32;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 6;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 11;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 10;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -4096;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB25_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB25_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB25_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB25_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB25_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -128;
add.s64 %rd55, %rd55, -8192;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB25_4;
$L__BB25_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB25_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 4;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 11;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 10;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 6;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -16;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB25_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB25_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB25_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB25_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB25_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-8192];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB25_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB25_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB25_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB25_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-16384];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-128];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB25_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB25_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB25_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB25_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-24576];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-256];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB25_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB25_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB25_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB25_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -8192;
add.s64 %rd58, %rd58, -32768;
add.s32 %r132, %r132, -64;
add.s64 %rd57, %rd57, -512;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB25_11;
$L__BB25_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB25_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB25_30:
st.global.f32 [%rd1], %f151;
$L__BB25_31:
ret;
}

.entry _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib(
.param .u64 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_0,
.param .u64 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_1,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_2,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_3,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_4,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_5,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_6,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_7,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_8,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_9,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_10,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_11,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_12,
.param .u64 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_13,
.param .f32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_14,
.param .f32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_15,
.param .f32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_16,
.param .align 4 .b8 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17[8],
.param .f32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_18,
.param .u64 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_19,
.param .u64 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_20,
.param .u32 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_21,
.param .u8 _Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_22
)
{
.reg .pred %p<8>;
.reg .b16 %rs<2>;
.reg .f32 %f<55>;
.reg .b32 %r<48>;
.reg .b64 %rd<22>;
ld.param.s8 %rs1, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_22];
ld.param.u64 %rd3, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_0];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_1];
ld.param.u32 %r20, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_2];
ld.param.u32 %r9, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_3];
ld.param.u32 %r10, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_4];
ld.param.u32 %r11, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_5];
ld.param.u32 %r12, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_6];
ld.param.u32 %r13, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_7];
ld.param.u32 %r14, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_8];
ld.param.u32 %r15, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_9];
ld.param.u32 %r16, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_10];
ld.param.u32 %r17, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_11];
ld.param.u32 %r18, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_12];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_13];
ld.param.f32 %f9, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_14];
ld.param.f32 %f10, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_15];
ld.param.f32 %f53, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_16];
ld.param.f32 %f14, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_18];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_19];
ld.param.u64 %rd7, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_20];
ld.param.u32 %r19, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_21];
ld.param.f32 %f13, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17+4];
ld.param.f32 %f12, [_Z9rope_normILb1ELb1EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17];
mov.u32 %r21, %ctaid.y;
mov.u32 %r22, %ntid.y;
mov.u32 %r23, %tid.y;
mad.lo.s32 %r24, %r22, %r21, %r23;
shl.b32 %r1, %r24, 1;
setp.ge.s32 %p1, %r1, %r20;
@%p1 bra $L__BB27_9;
mov.u32 %r25, %ntid.x;
mov.u32 %r26, %ctaid.x;
mov.u32 %r27, %tid.x;
mad.lo.s32 %r28, %r25, %r26, %r27;
mul.lo.s32 %r29, %r10, %r9;
div.s32 %r2, %r28, %r29;
mul.lo.s32 %r30, %r29, %r2;
sub.s32 %r3, %r28, %r30;
div.u32 %r4, %r3, %r9;
mul.lo.s32 %r31, %r2, %r16;
mad.lo.s32 %r47, %r4, %r15, %r31;
setp.eq.s32 %p2, %r19, 0;
@%p2 bra $L__BB27_3;
cvta.to.global.u64 %rd8, %rd7;
mul.wide.u32 %rd9, %r4, 8;
add.s64 %rd10, %rd8, %rd9;
ld.global.nc.u64 %rd11, [%rd10];
cvt.u32.u64 %r32, %rd11;
mul.lo.s32 %r47, %r32, %r19;
$L__BB27_3:
mul.lo.s32 %r33, %r4, %r9;
sub.s32 %r34, %r3, %r33;
add.s32 %r35, %r18, %r17;
setp.ge.s32 %p3, %r1, %r35;
setp.lt.s32 %p4, %r1, %r18;
or.pred %p5, %p4, %p3;
mad.lo.s32 %r36, %r2, %r13, %r1;
mad.lo.s32 %r37, %r4, %r12, %r36;
mad.lo.s32 %r38, %r34, %r11, %r37;
cvta.to.global.u64 %rd12, %rd3;
mul.wide.s32 %rd13, %r38, 4;
add.s64 %rd1, %rd12, %rd13;
mad.lo.s32 %r39, %r34, %r14, %r1;
add.s32 %r40, %r47, %r39;
cvta.to.global.u64 %rd14, %rd4;
mul.wide.s32 %rd15, %r40, 4;
add.s64 %rd2, %rd14, %rd15;
@%p5 bra $L__BB27_7;
bra.uni $L__BB27_4;
$L__BB27_7:
setp.ne.s16 %p7, %rs1, 0;
@%p7 bra $L__BB27_9;
ld.global.nc.u32 %r45, [%rd1+4];
ld.global.nc.u32 %r46, [%rd1];
st.global.v2.u32 [%rd2], {%r46, %r45};
bra.uni $L__BB27_9;
$L__BB27_4:
cvta.to.global.u64 %rd16, %rd5;
mul.wide.u32 %rd17, %r4, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r41, [%rd18];
cvt.rn.f32.s32 %f15, %r41;
sub.s32 %r42, %r1, %r18;
cvt.rn.f32.s32 %f16, %r42;
mov.f32 %f17, 0f40000000;
div.approx.ftz.f32 %f18, %f16, %f17;
lg2.approx.ftz.f32 %f19, %f14;
mul.ftz.f32 %f20, %f18, %f19;
ex2.approx.ftz.f32 %f21, %f20;
mul.ftz.f32 %f22, %f21, %f15;
shr.u32 %r43, %r42, 31;
add.s32 %r44, %r42, %r43;
shr.s32 %r8, %r44, 1;
cvta.to.global.u64 %rd19, %rd6;
mul.wide.s32 %rd20, %r8, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.f32 %f23, [%rd21];
div.approx.ftz.f32 %f1, %f22, %f23;
mul.ftz.f32 %f54, %f1, %f9;
setp.eq.ftz.f32 %p6, %f10, 0f00000000;
@%p6 bra $L__BB27_6;
cvt.rn.f32.s32 %f24, %r8;
sub.ftz.f32 %f25, %f24, %f12;
sub.ftz.f32 %f26, %f13, %f12;
mov.f32 %f27, 0f3A83126F;
max.ftz.f32 %f28, %f27, %f26;
div.approx.ftz.f32 %f29, %f25, %f28;
mov.f32 %f30, 0f00000000;
max.ftz.f32 %f31, %f30, %f29;
mov.f32 %f32, 0f3F800000;
min.ftz.f32 %f33, %f32, %f31;
sub.ftz.f32 %f34, %f32, %f33;
mul.ftz.f32 %f35, %f34, %f10;
sub.ftz.f32 %f36, %f32, %f35;
mul.ftz.f32 %f37, %f54, %f36;
fma.rn.ftz.f32 %f54, %f1, %f35, %f37;
rcp.approx.ftz.f32 %f38, %f9;
lg2.approx.ftz.f32 %f39, %f38;
mul.ftz.f32 %f40, %f39, 0f3F317218;
fma.rn.ftz.f32 %f41, %f40, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f53, %f41, %f53;
$L__BB27_6:
cos.approx.ftz.f32 %f42, %f54;
mul.ftz.f32 %f43, %f53, %f42;
sin.approx.ftz.f32 %f44, %f54;
mul.ftz.f32 %f45, %f53, %f44;
ld.global.nc.f32 %f46, [%rd1];
mul.ftz.f32 %f47, %f43, %f46;
ld.global.nc.f32 %f48, [%rd1+4];
mul.ftz.f32 %f49, %f45, %f48;
mul.ftz.f32 %f50, %f43, %f48;
fma.rn.ftz.f32 %f51, %f46, %f45, %f50;
sub.ftz.f32 %f52, %f47, %f49;
st.global.v2.f32 [%rd2], {%f52, %f51};
$L__BB27_9:
ret;
}

.entry _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib(
.param .u64 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_0,
.param .u64 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_1,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_2,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_3,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_4,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_5,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_6,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_7,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_8,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_9,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_10,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_11,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_12,
.param .u64 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_13,
.param .f32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_14,
.param .f32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_15,
.param .f32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_16,
.param .align 4 .b8 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17[8],
.param .f32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_18,
.param .u64 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_19,
.param .u64 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_20,
.param .u32 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_21,
.param .u8 _Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_22
)
{
.reg .pred %p<8>;
.reg .b16 %rs<6>;
.reg .f32 %f<57>;
.reg .b32 %r<46>;
.reg .b64 %rd<22>;
ld.param.s8 %rs1, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_22];
ld.param.u64 %rd3, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_0];
ld.param.u64 %rd4, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_1];
ld.param.u32 %r20, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_2];
ld.param.u32 %r9, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_3];
ld.param.u32 %r10, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_4];
ld.param.u32 %r11, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_5];
ld.param.u32 %r12, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_6];
ld.param.u32 %r13, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_7];
ld.param.u32 %r14, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_8];
ld.param.u32 %r15, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_9];
ld.param.u32 %r16, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_10];
ld.param.u32 %r17, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_11];
ld.param.u32 %r18, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_12];
ld.param.u64 %rd5, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_13];
ld.param.f32 %f9, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_14];
ld.param.f32 %f10, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_15];
ld.param.f32 %f55, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_16];
ld.param.f32 %f14, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_18];
ld.param.u64 %rd6, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_19];
ld.param.u64 %rd7, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_20];
ld.param.u32 %r19, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_21];
ld.param.f32 %f13, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17+4];
ld.param.f32 %f12, [_Z9rope_normILb1ELb1Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib_param_17];
mov.u32 %r21, %ctaid.y;
mov.u32 %r22, %ntid.y;
mov.u32 %r23, %tid.y;
mad.lo.s32 %r24, %r22, %r21, %r23;
shl.b32 %r1, %r24, 1;
setp.ge.s32 %p1, %r1, %r20;
@%p1 bra $L__BB29_9;
mov.u32 %r25, %ntid.x;
mov.u32 %r26, %ctaid.x;
mov.u32 %r27, %tid.x;
mad.lo.s32 %r28, %r25, %r26, %r27;
mul.lo.s32 %r29, %r10, %r9;
div.s32 %r2, %r28, %r29;
mul.lo.s32 %r30, %r29, %r2;
sub.s32 %r3, %r28, %r30;
div.u32 %r4, %r3, %r9;
mul.lo.s32 %r31, %r2, %r16;
mad.lo.s32 %r45, %r4, %r15, %r31;
setp.eq.s32 %p2, %r19, 0;
@%p2 bra $L__BB29_3;
cvta.to.global.u64 %rd8, %rd7;
mul.wide.u32 %rd9, %r4, 8;
add.s64 %rd10, %rd8, %rd9;
ld.global.nc.u64 %rd11, [%rd10];
cvt.u32.u64 %r32, %rd11;
mul.lo.s32 %r45, %r32, %r19;
$L__BB29_3:
mul.lo.s32 %r33, %r4, %r9;
sub.s32 %r34, %r3, %r33;
add.s32 %r35, %r18, %r17;
setp.ge.s32 %p3, %r1, %r35;
setp.lt.s32 %p4, %r1, %r18;
or.pred %p5, %p4, %p3;
mad.lo.s32 %r36, %r2, %r13, %r1;
mad.lo.s32 %r37, %r4, %r12, %r36;
mad.lo.s32 %r38, %r34, %r11, %r37;
cvta.to.global.u64 %rd12, %rd3;
mul.wide.s32 %rd13, %r38, 4;
add.s64 %rd1, %rd12, %rd13;
mad.lo.s32 %r39, %r34, %r14, %r1;
add.s32 %r40, %r45, %r39;
cvta.to.global.u64 %rd14, %rd4;
mul.wide.s32 %rd15, %r40, 2;
add.s64 %rd2, %rd14, %rd15;
@%p5 bra $L__BB29_7;
bra.uni $L__BB29_4;
$L__BB29_7:
setp.ne.s16 %p7, %rs1, 0;
@%p7 bra $L__BB29_9;
ld.global.nc.f32 %f53, [%rd1];
ld.global.nc.f32 %f54, [%rd1+4];
{ cvt.rn.f16.f32 %rs5, %f54;}
{ cvt.rn.f16.f32 %rs4, %f53;}
st.global.v2.u16 [%rd2], {%rs4, %rs5};
bra.uni $L__BB29_9;
$L__BB29_4:
cvta.to.global.u64 %rd16, %rd5;
mul.wide.u32 %rd17, %r4, 4;
add.s64 %rd18, %rd16, %rd17;
ld.global.nc.u32 %r41, [%rd18];
cvt.rn.f32.s32 %f15, %r41;
sub.s32 %r42, %r1, %r18;
cvt.rn.f32.s32 %f16, %r42;
mov.f32 %f17, 0f40000000;
div.approx.ftz.f32 %f18, %f16, %f17;
lg2.approx.ftz.f32 %f19, %f14;
mul.ftz.f32 %f20, %f18, %f19;
ex2.approx.ftz.f32 %f21, %f20;
mul.ftz.f32 %f22, %f21, %f15;
shr.u32 %r43, %r42, 31;
add.s32 %r44, %r42, %r43;
shr.s32 %r8, %r44, 1;
cvta.to.global.u64 %rd19, %rd6;
mul.wide.s32 %rd20, %r8, 4;
add.s64 %rd21, %rd19, %rd20;
ld.global.nc.f32 %f23, [%rd21];
div.approx.ftz.f32 %f1, %f22, %f23;
mul.ftz.f32 %f56, %f1, %f9;
setp.eq.ftz.f32 %p6, %f10, 0f00000000;
@%p6 bra $L__BB29_6;
cvt.rn.f32.s32 %f24, %r8;
sub.ftz.f32 %f25, %f24, %f12;
sub.ftz.f32 %f26, %f13, %f12;
mov.f32 %f27, 0f3A83126F;
max.ftz.f32 %f28, %f27, %f26;
div.approx.ftz.f32 %f29, %f25, %f28;
mov.f32 %f30, 0f00000000;
max.ftz.f32 %f31, %f30, %f29;
mov.f32 %f32, 0f3F800000;
min.ftz.f32 %f33, %f32, %f31;
sub.ftz.f32 %f34, %f32, %f33;
mul.ftz.f32 %f35, %f34, %f10;
sub.ftz.f32 %f36, %f32, %f35;
mul.ftz.f32 %f37, %f56, %f36;
fma.rn.ftz.f32 %f56, %f1, %f35, %f37;
rcp.approx.ftz.f32 %f38, %f9;
lg2.approx.ftz.f32 %f39, %f38;
mul.ftz.f32 %f40, %f39, 0f3F317218;
fma.rn.ftz.f32 %f41, %f40, 0f3DCCCCCD, 0f3F800000;
mul.ftz.f32 %f55, %f41, %f55;
$L__BB29_6:
cos.approx.ftz.f32 %f44, %f56;
mul.ftz.f32 %f45, %f55, %f44;
sin.approx.ftz.f32 %f46, %f56;
mul.ftz.f32 %f47, %f55, %f46;
ld.global.nc.f32 %f48, [%rd1];
mul.ftz.f32 %f49, %f45, %f48;
ld.global.nc.f32 %f50, [%rd1+4];
mul.ftz.f32 %f51, %f47, %f50;
sub.ftz.f32 %f42, %f49, %f51;
mul.ftz.f32 %f52, %f45, %f50;
fma.rn.ftz.f32 %f43, %f48, %f47, %f52;
{ cvt.rn.f16.f32 %rs3, %f43;}
{ cvt.rn.f16.f32 %rs2, %f42;}
st.global.v2.u16 [%rd2], {%rs2, %rs3};
$L__BB29_9:
ret;
}

.entry _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_(
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<54>;
.reg .f32 %f<145>;
.reg .b32 %r<316>;
.reg .b64 %rd<156>;
.shared .align 4 .b8 _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared[256];
ld.param.u64 %rd39, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0];
ld.param.u64 %rd40, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1];
ld.param.u64 %rd41, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2];
ld.param.u64 %rd42, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3];
ld.param.u32 %r63, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5];
ld.param.u32 %r50, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6];
ld.param.u32 %r51, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7];
ld.param.u32 %r55, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9];
ld.param.u32 %r59, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11];
ld.param.u32 %r62, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+8];
ld.param.u32 %r61, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+4];
ld.param.u32 %r60, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12];
ld.param.u32 %r58, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+8];
ld.param.u32 %r57, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+4];
ld.param.u32 %r56, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10];
ld.param.u32 %r54, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+8];
ld.param.u32 %r53, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+4];
ld.param.u32 %r52, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8];
ld.param.u32 %r49, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+8];
ld.param.u32 %r48, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+4];
ld.param.u32 %r47, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4];
add.s32 %r64, %r63, 127;
shr.s32 %r65, %r64, 31;
shr.u32 %r66, %r65, 25;
add.s32 %r67, %r64, %r66;
shr.s32 %r68, %r67, 7;
mov.u32 %r308, %ctaid.x;
mul.lo.s32 %r69, %r68, %r49;
mul.lo.s32 %r70, %r69, %r54;
mul.lo.s32 %r71, %r70, %r58;
mul.lo.s32 %r72, %r71, %r62;
cvt.u64.u32 %rd1, %r72;
mul.wide.u32 %rd2, %r72, %r308;
mov.u32 %r73, %nctaid.x;
cvt.u64.u32 %rd3, %r73;
and.b64 %rd43, %rd2, -4294967296;
setp.eq.s64 %p1, %rd43, 0;
@%p1 bra $L__BB71_2;
div.u64 %rd151, %rd2, %rd3;
bra.uni $L__BB71_3;
$L__BB71_2:
cvt.u32.u64 %r74, %rd3;
cvt.u32.u64 %r75, %rd2;
div.u32 %r76, %r75, %r74;
cvt.u64.u32 %rd151, %r76;
$L__BB71_3:
cvt.u32.u64 %r309, %rd151;
add.s32 %r77, %r308, 1;
cvt.u64.u32 %rd44, %r77;
mul.lo.s64 %rd7, %rd1, %rd44;
and.b64 %rd45, %rd7, -4294967296;
setp.eq.s64 %p2, %rd45, 0;
@%p2 bra $L__BB71_5;
div.u64 %rd152, %rd7, %rd3;
bra.uni $L__BB71_6;
$L__BB71_5:
cvt.u32.u64 %r78, %rd3;
cvt.u32.u64 %r79, %rd7;
div.u32 %r80, %r79, %r78;
cvt.u64.u32 %rd152, %r80;
$L__BB71_6:
cvt.u32.u64 %r81, %rd152;
setp.eq.s32 %p3, %r309, %r81;
mul.hi.u32 %r82, %r309, %r47;
add.s32 %r83, %r82, %r309;
shr.u32 %r9, %r83, %r48;
mul.lo.s32 %r84, %r9, %r49;
setp.eq.s32 %p4, %r84, %r309;
mul.hi.u32 %r85, %r81, %r47;
add.s32 %r86, %r85, %r81;
shr.u32 %r87, %r86, %r48;
setp.eq.s32 %p5, %r9, %r87;
setp.ne.s32 %p6, %r84, %r81;
and.pred %p7, %p5, %p6;
or.pred %p8, %p3, %p4;
or.pred %p9, %p8, %p7;
@%p9 bra $L__BB71_56;
bra.uni $L__BB71_7;
$L__BB71_56:
ret;
$L__BB71_7:
mov.f32 %f129, 0f00000000;
cvta.to.global.u64 %rd49, %rd42;
mov.f32 %f130, %f129;
mov.f32 %f131, %f129;
mov.f32 %f132, %f129;
mov.f32 %f133, %f129;
mov.f32 %f134, %f129;
mov.f32 %f135, %f129;
mov.f32 %f136, %f129;
mov.f32 %f137, %f129;
mov.f32 %f138, %f129;
mov.f32 %f139, %f129;
mov.f32 %f140, %f129;
mov.f32 %f141, %f129;
mov.f32 %f142, %f129;
mov.f32 %f143, %f129;
mov.f32 %f144, %f129;
$L__BB71_8:
add.s32 %r308, %r308, -1;
cvt.s64.s32 %rd46, %r308;
mul.lo.s64 %rd11, %rd46, %rd1;
and.b64 %rd47, %rd11, -4294967296;
setp.eq.s64 %p10, %rd47, 0;
@%p10 bra $L__BB71_10;
div.s64 %rd153, %rd11, %rd3;
bra.uni $L__BB71_11;
$L__BB71_10:
cvt.u32.u64 %r90, %rd11;
div.u32 %r91, %r90, %r73;
cvt.u64.u32 %rd153, %r91;
$L__BB71_11:
cvt.u32.u64 %r19, %rd153;
setp.eq.s32 %p11, %r309, %r19;
mov.u32 %r309, %r19;
@%p11 bra $L__BB71_8;
shl.b32 %r92, %r308, 13;
mov.u32 %r93, %ctaid.y;
shl.b32 %r94, %r93, 5;
mov.u32 %r95, %tid.x;
add.s32 %r96, %r94, %r95;
add.s32 %r97, %r92, %r96;
mov.u32 %r98, %tid.y;
shl.b32 %r99, %r98, 7;
add.s32 %r100, %r97, %r99;
mul.wide.s32 %rd50, %r100, 4;
add.s64 %rd51, %rd49, %rd50;
ld.global.nc.f32 %f49, [%rd51];
add.ftz.f32 %f144, %f49, %f144;
ld.global.nc.f32 %f50, [%rd51+2048];
add.ftz.f32 %f143, %f50, %f143;
ld.global.nc.f32 %f51, [%rd51+4096];
add.ftz.f32 %f142, %f51, %f142;
ld.global.nc.f32 %f52, [%rd51+6144];
add.ftz.f32 %f141, %f52, %f141;
ld.global.nc.f32 %f53, [%rd51+8192];
add.ftz.f32 %f140, %f53, %f140;
ld.global.nc.f32 %f54, [%rd51+10240];
add.ftz.f32 %f139, %f54, %f139;
ld.global.nc.f32 %f55, [%rd51+12288];
add.ftz.f32 %f138, %f55, %f138;
ld.global.nc.f32 %f56, [%rd51+14336];
add.ftz.f32 %f137, %f56, %f137;
ld.global.nc.f32 %f57, [%rd51+16384];
add.ftz.f32 %f136, %f57, %f136;
ld.global.nc.f32 %f58, [%rd51+18432];
add.ftz.f32 %f135, %f58, %f135;
ld.global.nc.f32 %f59, [%rd51+20480];
add.ftz.f32 %f134, %f59, %f134;
ld.global.nc.f32 %f60, [%rd51+22528];
add.ftz.f32 %f133, %f60, %f133;
ld.global.nc.f32 %f61, [%rd51+24576];
add.ftz.f32 %f132, %f61, %f132;
ld.global.nc.f32 %f62, [%rd51+26624];
add.ftz.f32 %f131, %f62, %f131;
ld.global.nc.f32 %f63, [%rd51+28672];
add.ftz.f32 %f130, %f63, %f130;
ld.global.nc.f32 %f64, [%rd51+30720];
add.ftz.f32 %f129, %f64, %f129;
mul.hi.u32 %r101, %r19, %r47;
add.s32 %r102, %r101, %r19;
shr.u32 %r103, %r102, %r48;
mul.lo.s32 %r104, %r103, %r49;
setp.ne.s32 %p12, %r104, %r19;
setp.ge.u32 %p13, %r103, %r9;
and.pred %p14, %p12, %p13;
mov.u32 %r309, %r19;
@%p14 bra $L__BB71_8;
mul.hi.u32 %r105, %r9, %r60;
add.s32 %r106, %r105, %r9;
shr.u32 %r107, %r106, %r61;
mul.lo.s32 %r108, %r107, %r62;
sub.s32 %r20, %r9, %r108;
mul.hi.u32 %r109, %r107, %r52;
add.s32 %r110, %r107, %r109;
shr.u32 %r111, %r110, %r53;
mul.lo.s32 %r112, %r111, %r54;
sub.s32 %r21, %r107, %r112;
mul.hi.u32 %r113, %r111, %r56;
add.s32 %r114, %r111, %r113;
shr.u32 %r22, %r114, %r57;
mul.lo.s32 %r115, %r22, %r58;
sub.s32 %r23, %r111, %r115;
setp.eq.s64 %p15, %rd39, 0;
@%p15 bra $L__BB71_39;
cvta.to.global.u64 %rd52, %rd40;
mul.wide.s32 %rd53, %r20, 16;
add.s64 %rd54, %rd52, %rd53;
ld.global.nc.u32 %r116, [%rd54+8];
ld.global.nc.u32 %r24, [%rd54+4];
sub.s32 %r25, %r116, %r24;
setp.lt.s32 %p16, %r25, 1;
@%p16 bra $L__BB71_56;
shl.b32 %r26, %r98, 5;
add.s32 %r313, %r26, %r95;
setp.gt.s32 %p17, %r313, 63;
@%p17 bra $L__BB71_22;
max.s32 %r119, %r313, -64;
add.s32 %r120, %r119, 127;
sub.s32 %r122, %r120, %r95;
sub.s32 %r28, %r122, %r26;
shr.u32 %r123, %r28, 7;
add.s32 %r124, %r123, 1;
and.b32 %r312, %r124, 3;
setp.eq.s32 %p18, %r312, 0;
@%p18 bra $L__BB71_19;
shl.b32 %r125, %r313, 2;
mov.u32 %r126, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r310, %r126, %r125;
add.s32 %r128, %r95, %r24;
add.s32 %r129, %r128, %r26;
cvta.to.global.u64 %rd55, %rd39;
mul.wide.s32 %rd56, %r129, 4;
add.s64 %rd154, %rd55, %rd56;
$L__BB71_18:
.pragma "nounroll";
ld.global.nc.u32 %r130, [%rd154];
st.shared.u32 [%r310], %r130;
add.s32 %r313, %r313, 128;
add.s32 %r310, %r310, 512;
add.s64 %rd154, %rd154, 512;
add.s32 %r312, %r312, -1;
setp.ne.s32 %p19, %r312, 0;
@%p19 bra $L__BB71_18;
$L__BB71_19:
setp.lt.u32 %p20, %r28, 384;
@%p20 bra $L__BB71_22;
add.s32 %r315, %r313, -512;
add.s32 %r131, %r313, %r24;
cvta.to.global.u64 %rd57, %rd39;
mul.wide.s32 %rd58, %r131, 4;
add.s64 %rd155, %rd57, %rd58;
shl.b32 %r132, %r313, 2;
mov.u32 %r133, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r134, %r133, %r132;
add.s32 %r314, %r134, 1024;
$L__BB71_21:
ld.global.nc.u32 %r135, [%rd155];
st.shared.u32 [%r314+-1024], %r135;
ld.global.nc.u32 %r136, [%rd155+512];
st.shared.u32 [%r314+-512], %r136;
ld.global.nc.u32 %r137, [%rd155+1024];
st.shared.u32 [%r314], %r137;
ld.global.nc.u32 %r138, [%rd155+1536];
st.shared.u32 [%r314+512], %r138;
add.s64 %rd155, %rd155, 2048;
add.s32 %r314, %r314, 2048;
add.s32 %r315, %r315, 512;
setp.lt.s32 %p21, %r315, -448;
@%p21 bra $L__BB71_21;
$L__BB71_22:
bar.sync 0;
shl.b32 %r139, %r22, 7;
cvt.s64.s32 %rd21, %r139;
setp.ge.s32 %p22, %r98, %r25;
@%p22 bra $L__BB71_56;
shl.b32 %r142, %r98, 2;
mov.u32 %r143, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r44, %r143, %r142;
ld.shared.u32 %r144, [%r44];
mad.lo.s32 %r149, %r144, %r51, %r96;
cvt.s64.s32 %rd59, %r149;
add.s64 %rd60, %rd59, %rd21;
cvta.to.global.u64 %rd61, %rd41;
shl.b64 %rd62, %rd60, 2;
add.s64 %rd63, %rd61, %rd62;
ld.global.f32 %f65, [%rd63];
add.ftz.f32 %f66, %f144, %f65;
st.global.f32 [%rd63], %f66;
add.s32 %r150, %r98, 4;
setp.ge.s32 %p23, %r150, %r25;
@%p23 bra $L__BB71_56;
ld.shared.u32 %r151, [%r44+16];
mad.lo.s32 %r156, %r151, %r51, %r96;
cvt.s64.s32 %rd64, %r156;
add.s64 %rd65, %rd64, %rd21;
shl.b64 %rd67, %rd65, 2;
add.s64 %rd68, %rd61, %rd67;
ld.global.f32 %f67, [%rd68];
add.ftz.f32 %f68, %f143, %f67;
st.global.f32 [%rd68], %f68;
add.s32 %r158, %r98, 8;
setp.ge.s32 %p24, %r158, %r25;
@%p24 bra $L__BB71_56;
ld.shared.u32 %r159, [%r44+32];
mad.lo.s32 %r164, %r159, %r51, %r96;
cvt.s64.s32 %rd69, %r164;
add.s64 %rd70, %rd69, %rd21;
shl.b64 %rd72, %rd70, 2;
add.s64 %rd73, %rd61, %rd72;
ld.global.f32 %f69, [%rd73];
add.ftz.f32 %f70, %f142, %f69;
st.global.f32 [%rd73], %f70;
add.s32 %r166, %r98, 12;
setp.ge.s32 %p25, %r166, %r25;
@%p25 bra $L__BB71_56;
ld.shared.u32 %r167, [%r44+48];
mad.lo.s32 %r172, %r167, %r51, %r96;
cvt.s64.s32 %rd74, %r172;
add.s64 %rd75, %rd74, %rd21;
shl.b64 %rd77, %rd75, 2;
add.s64 %rd78, %rd61, %rd77;
ld.global.f32 %f71, [%rd78];
add.ftz.f32 %f72, %f141, %f71;
st.global.f32 [%rd78], %f72;
add.s32 %r174, %r98, 16;
setp.ge.s32 %p26, %r174, %r25;
@%p26 bra $L__BB71_56;
ld.shared.u32 %r175, [%r44+64];
mad.lo.s32 %r180, %r175, %r51, %r96;
cvt.s64.s32 %rd79, %r180;
add.s64 %rd80, %rd79, %rd21;
shl.b64 %rd82, %rd80, 2;
add.s64 %rd83, %rd61, %rd82;
ld.global.f32 %f73, [%rd83];
add.ftz.f32 %f74, %f140, %f73;
st.global.f32 [%rd83], %f74;
add.s32 %r182, %r98, 20;
setp.ge.s32 %p27, %r182, %r25;
@%p27 bra $L__BB71_56;
ld.shared.u32 %r183, [%r44+80];
mad.lo.s32 %r188, %r183, %r51, %r96;
cvt.s64.s32 %rd84, %r188;
add.s64 %rd85, %rd84, %rd21;
shl.b64 %rd87, %rd85, 2;
add.s64 %rd88, %rd61, %rd87;
ld.global.f32 %f75, [%rd88];
add.ftz.f32 %f76, %f139, %f75;
st.global.f32 [%rd88], %f76;
add.s32 %r190, %r98, 24;
setp.ge.s32 %p28, %r190, %r25;
@%p28 bra $L__BB71_56;
ld.shared.u32 %r191, [%r44+96];
mad.lo.s32 %r196, %r191, %r51, %r96;
cvt.s64.s32 %rd89, %r196;
add.s64 %rd90, %rd89, %rd21;
shl.b64 %rd92, %rd90, 2;
add.s64 %rd93, %rd61, %rd92;
ld.global.f32 %f77, [%rd93];
add.ftz.f32 %f78, %f138, %f77;
st.global.f32 [%rd93], %f78;
add.s32 %r198, %r98, 28;
setp.ge.s32 %p29, %r198, %r25;
@%p29 bra $L__BB71_56;
ld.shared.u32 %r199, [%r44+112];
mad.lo.s32 %r204, %r199, %r51, %r96;
cvt.s64.s32 %rd94, %r204;
add.s64 %rd95, %rd94, %rd21;
shl.b64 %rd97, %rd95, 2;
add.s64 %rd98, %rd61, %rd97;
ld.global.f32 %f79, [%rd98];
add.ftz.f32 %f80, %f137, %f79;
st.global.f32 [%rd98], %f80;
add.s32 %r206, %r98, 32;
setp.ge.s32 %p30, %r206, %r25;
@%p30 bra $L__BB71_56;
ld.shared.u32 %r207, [%r44+128];
mad.lo.s32 %r212, %r207, %r51, %r96;
cvt.s64.s32 %rd99, %r212;
add.s64 %rd100, %rd99, %rd21;
shl.b64 %rd102, %rd100, 2;
add.s64 %rd103, %rd61, %rd102;
ld.global.f32 %f81, [%rd103];
add.ftz.f32 %f82, %f136, %f81;
st.global.f32 [%rd103], %f82;
add.s32 %r214, %r98, 36;
setp.ge.s32 %p31, %r214, %r25;
@%p31 bra $L__BB71_56;
ld.shared.u32 %r215, [%r44+144];
mad.lo.s32 %r220, %r215, %r51, %r96;
cvt.s64.s32 %rd104, %r220;
add.s64 %rd105, %rd104, %rd21;
shl.b64 %rd107, %rd105, 2;
add.s64 %rd108, %rd61, %rd107;
ld.global.f32 %f83, [%rd108];
add.ftz.f32 %f84, %f135, %f83;
st.global.f32 [%rd108], %f84;
add.s32 %r222, %r98, 40;
setp.ge.s32 %p32, %r222, %r25;
)PTX"
R"PTX(@%p32 bra $L__BB71_56;
ld.shared.u32 %r223, [%r44+160];
mad.lo.s32 %r228, %r223, %r51, %r96;
cvt.s64.s32 %rd109, %r228;
add.s64 %rd110, %rd109, %rd21;
shl.b64 %rd112, %rd110, 2;
add.s64 %rd113, %rd61, %rd112;
ld.global.f32 %f85, [%rd113];
add.ftz.f32 %f86, %f134, %f85;
st.global.f32 [%rd113], %f86;
add.s32 %r230, %r98, 44;
setp.ge.s32 %p33, %r230, %r25;
@%p33 bra $L__BB71_56;
ld.shared.u32 %r231, [%r44+176];
mad.lo.s32 %r236, %r231, %r51, %r96;
cvt.s64.s32 %rd114, %r236;
add.s64 %rd115, %rd114, %rd21;
shl.b64 %rd117, %rd115, 2;
add.s64 %rd118, %rd61, %rd117;
ld.global.f32 %f87, [%rd118];
add.ftz.f32 %f88, %f133, %f87;
st.global.f32 [%rd118], %f88;
add.s32 %r238, %r98, 48;
setp.ge.s32 %p34, %r238, %r25;
@%p34 bra $L__BB71_56;
ld.shared.u32 %r239, [%r44+192];
mad.lo.s32 %r244, %r239, %r51, %r96;
cvt.s64.s32 %rd119, %r244;
add.s64 %rd120, %rd119, %rd21;
shl.b64 %rd122, %rd120, 2;
add.s64 %rd123, %rd61, %rd122;
ld.global.f32 %f89, [%rd123];
add.ftz.f32 %f90, %f132, %f89;
st.global.f32 [%rd123], %f90;
add.s32 %r246, %r98, 52;
setp.ge.s32 %p35, %r246, %r25;
@%p35 bra $L__BB71_56;
ld.shared.u32 %r247, [%r44+208];
mad.lo.s32 %r252, %r247, %r51, %r96;
cvt.s64.s32 %rd124, %r252;
add.s64 %rd125, %rd124, %rd21;
shl.b64 %rd127, %rd125, 2;
add.s64 %rd128, %rd61, %rd127;
ld.global.f32 %f91, [%rd128];
add.ftz.f32 %f92, %f131, %f91;
st.global.f32 [%rd128], %f92;
add.s32 %r254, %r98, 56;
setp.ge.s32 %p36, %r254, %r25;
@%p36 bra $L__BB71_56;
ld.shared.u32 %r255, [%r44+224];
mad.lo.s32 %r260, %r255, %r51, %r96;
cvt.s64.s32 %rd129, %r260;
add.s64 %rd130, %rd129, %rd21;
shl.b64 %rd132, %rd130, 2;
add.s64 %rd133, %rd61, %rd132;
ld.global.f32 %f93, [%rd133];
add.ftz.f32 %f94, %f130, %f93;
st.global.f32 [%rd133], %f94;
add.s32 %r262, %r98, 60;
setp.ge.s32 %p37, %r262, %r25;
@%p37 bra $L__BB71_56;
ld.shared.u32 %r263, [%r44+240];
mad.lo.s32 %r268, %r263, %r51, %r96;
cvt.s64.s32 %rd134, %r268;
add.s64 %rd135, %rd134, %rd21;
shl.b64 %rd137, %rd135, 2;
add.s64 %rd138, %rd61, %rd137;
ld.global.f32 %f95, [%rd138];
add.ftz.f32 %f96, %f129, %f95;
st.global.f32 [%rd138], %f96;
bra.uni $L__BB71_56;
$L__BB71_39:
mul.wide.s32 %rd139, %r23, %r59;
mul.wide.s32 %rd140, %r21, %r55;
mul.wide.s32 %rd141, %r51, %r20;
shl.b64 %rd142, %rd141, 6;
shl.b32 %r269, %r22, 7;
cvt.s64.s32 %rd143, %r269;
shl.b32 %r270, %r20, 6;
sub.s32 %r46, %r50, %r270;
add.s64 %rd144, %rd140, %rd142;
add.s64 %rd145, %rd144, %rd143;
add.s64 %rd22, %rd145, %rd139;
setp.ge.s32 %p38, %r98, %r46;
@%p38 bra $L__BB71_56;
mad.lo.s32 %r277, %r98, %r51, %r96;
cvt.s64.s32 %rd146, %r277;
add.s64 %rd147, %rd22, %rd146;
cvta.to.global.u64 %rd148, %rd41;
shl.b64 %rd149, %rd147, 2;
add.s64 %rd23, %rd148, %rd149;
ld.global.f32 %f97, [%rd23];
add.ftz.f32 %f98, %f144, %f97;
st.global.f32 [%rd23], %f98;
add.s32 %r278, %r98, 4;
setp.ge.s32 %p39, %r278, %r46;
@%p39 bra $L__BB71_56;
shl.b32 %r279, %r51, 2;
mul.wide.s32 %rd24, %r279, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f99, [%rd25];
add.ftz.f32 %f100, %f143, %f99;
st.global.f32 [%rd25], %f100;
add.s32 %r281, %r98, 8;
setp.ge.s32 %p40, %r281, %r46;
@%p40 bra $L__BB71_56;
add.s64 %rd26, %rd25, %rd24;
ld.global.f32 %f101, [%rd26];
add.ftz.f32 %f102, %f142, %f101;
st.global.f32 [%rd26], %f102;
add.s32 %r283, %r98, 12;
setp.ge.s32 %p41, %r283, %r46;
@%p41 bra $L__BB71_56;
add.s64 %rd27, %rd26, %rd24;
ld.global.f32 %f103, [%rd27];
add.ftz.f32 %f104, %f141, %f103;
st.global.f32 [%rd27], %f104;
add.s32 %r285, %r98, 16;
setp.ge.s32 %p42, %r285, %r46;
@%p42 bra $L__BB71_56;
add.s64 %rd28, %rd27, %rd24;
ld.global.f32 %f105, [%rd28];
add.ftz.f32 %f106, %f140, %f105;
st.global.f32 [%rd28], %f106;
add.s32 %r287, %r98, 20;
setp.ge.s32 %p43, %r287, %r46;
@%p43 bra $L__BB71_56;
add.s64 %rd29, %rd28, %rd24;
ld.global.f32 %f107, [%rd29];
add.ftz.f32 %f108, %f139, %f107;
st.global.f32 [%rd29], %f108;
add.s32 %r289, %r98, 24;
setp.ge.s32 %p44, %r289, %r46;
@%p44 bra $L__BB71_56;
add.s64 %rd30, %rd29, %rd24;
ld.global.f32 %f109, [%rd30];
add.ftz.f32 %f110, %f138, %f109;
st.global.f32 [%rd30], %f110;
add.s32 %r291, %r98, 28;
setp.ge.s32 %p45, %r291, %r46;
@%p45 bra $L__BB71_56;
add.s64 %rd31, %rd30, %rd24;
ld.global.f32 %f111, [%rd31];
add.ftz.f32 %f112, %f137, %f111;
st.global.f32 [%rd31], %f112;
add.s32 %r293, %r98, 32;
setp.ge.s32 %p46, %r293, %r46;
@%p46 bra $L__BB71_56;
add.s64 %rd32, %rd31, %rd24;
ld.global.f32 %f113, [%rd32];
add.ftz.f32 %f114, %f136, %f113;
st.global.f32 [%rd32], %f114;
add.s32 %r295, %r98, 36;
setp.ge.s32 %p47, %r295, %r46;
@%p47 bra $L__BB71_56;
add.s64 %rd33, %rd32, %rd24;
ld.global.f32 %f115, [%rd33];
add.ftz.f32 %f116, %f135, %f115;
st.global.f32 [%rd33], %f116;
add.s32 %r297, %r98, 40;
setp.ge.s32 %p48, %r297, %r46;
@%p48 bra $L__BB71_56;
add.s64 %rd34, %rd33, %rd24;
ld.global.f32 %f117, [%rd34];
add.ftz.f32 %f118, %f134, %f117;
st.global.f32 [%rd34], %f118;
add.s32 %r299, %r98, 44;
setp.ge.s32 %p49, %r299, %r46;
@%p49 bra $L__BB71_56;
add.s64 %rd35, %rd34, %rd24;
ld.global.f32 %f119, [%rd35];
add.ftz.f32 %f120, %f133, %f119;
st.global.f32 [%rd35], %f120;
add.s32 %r301, %r98, 48;
setp.ge.s32 %p50, %r301, %r46;
@%p50 bra $L__BB71_56;
add.s64 %rd36, %rd35, %rd24;
ld.global.f32 %f121, [%rd36];
add.ftz.f32 %f122, %f132, %f121;
st.global.f32 [%rd36], %f122;
add.s32 %r303, %r98, 52;
setp.ge.s32 %p51, %r303, %r46;
@%p51 bra $L__BB71_56;
add.s64 %rd37, %rd36, %rd24;
ld.global.f32 %f123, [%rd37];
add.ftz.f32 %f124, %f131, %f123;
st.global.f32 [%rd37], %f124;
add.s32 %r305, %r98, 56;
setp.ge.s32 %p52, %r305, %r46;
@%p52 bra $L__BB71_56;
add.s64 %rd38, %rd37, %rd24;
ld.global.f32 %f125, [%rd38];
add.ftz.f32 %f126, %f130, %f125;
st.global.f32 [%rd38], %f126;
add.s32 %r307, %r98, 60;
setp.ge.s32 %p53, %r307, %r46;
@%p53 bra $L__BB71_56;
add.s64 %rd150, %rd38, %rd24;
ld.global.f32 %f127, [%rd150];
add.ftz.f32 %f128, %f129, %f127;
st.global.f32 [%rd150], %f128;
bra.uni $L__BB71_56;
}

.entry _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_(
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<62>;
.reg .f32 %f<181>;
.reg .b32 %r<270>;
.reg .b64 %rd<180>;
.shared .align 4 .b8 _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared[320];
ld.param.u64 %rd43, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0];
ld.param.u64 %rd44, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1];
ld.param.u64 %rd45, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2];
ld.param.u64 %rd46, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3];
ld.param.u32 %r64, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5];
ld.param.u32 %r51, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6];
ld.param.u32 %r52, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7];
ld.param.u32 %r56, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9];
ld.param.u32 %r60, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11];
ld.param.u32 %r63, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+8];
ld.param.u32 %r62, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+4];
ld.param.u32 %r61, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12];
ld.param.u32 %r59, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+8];
ld.param.u32 %r58, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+4];
ld.param.u32 %r57, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10];
ld.param.u32 %r55, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+8];
ld.param.u32 %r54, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+4];
ld.param.u32 %r53, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8];
ld.param.u32 %r50, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+8];
ld.param.u32 %r49, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+4];
ld.param.u32 %r48, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4];
mov.u32 %r65, %ctaid.y;
shl.b32 %r66, %r65, 5;
mov.u32 %r67, %tid.x;
add.s32 %r1, %r66, %r67;
add.s32 %r68, %r64, 127;
shr.s32 %r69, %r68, 31;
shr.u32 %r70, %r69, 25;
add.s32 %r71, %r68, %r70;
shr.s32 %r72, %r71, 7;
mov.u32 %r262, %ctaid.x;
mul.lo.s32 %r73, %r72, %r50;
mul.lo.s32 %r74, %r73, %r55;
mul.lo.s32 %r75, %r74, %r59;
mul.lo.s32 %r76, %r75, %r63;
cvt.u64.u32 %rd1, %r76;
mul.wide.u32 %rd2, %r76, %r262;
mov.u32 %r77, %nctaid.x;
cvt.u64.u32 %rd3, %r77;
and.b64 %rd47, %rd2, -4294967296;
setp.eq.s64 %p1, %rd47, 0;
@%p1 bra $L__BB77_2;
div.u64 %rd175, %rd2, %rd3;
bra.uni $L__BB77_3;
$L__BB77_2:
cvt.u32.u64 %r78, %rd3;
cvt.u32.u64 %r79, %rd2;
div.u32 %r80, %r79, %r78;
cvt.u64.u32 %rd175, %r80;
$L__BB77_3:
cvt.u32.u64 %r263, %rd175;
add.s32 %r81, %r262, 1;
cvt.u64.u32 %rd48, %r81;
mul.lo.s64 %rd7, %rd1, %rd48;
and.b64 %rd49, %rd7, -4294967296;
setp.eq.s64 %p2, %rd49, 0;
@%p2 bra $L__BB77_5;
div.u64 %rd176, %rd7, %rd3;
bra.uni $L__BB77_6;
$L__BB77_5:
cvt.u32.u64 %r82, %rd3;
cvt.u32.u64 %r83, %rd7;
div.u32 %r84, %r83, %r82;
cvt.u64.u32 %rd176, %r84;
$L__BB77_6:
cvt.u32.u64 %r85, %rd176;
setp.eq.s32 %p3, %r263, %r85;
mul.hi.u32 %r86, %r263, %r48;
add.s32 %r87, %r86, %r263;
shr.u32 %r10, %r87, %r49;
mul.lo.s32 %r88, %r10, %r50;
setp.eq.s32 %p4, %r88, %r263;
mul.hi.u32 %r89, %r85, %r48;
add.s32 %r90, %r89, %r85;
shr.u32 %r91, %r90, %r49;
setp.eq.s32 %p5, %r10, %r91;
setp.ne.s32 %p6, %r88, %r85;
and.pred %p7, %p5, %p6;
or.pred %p8, %p3, %p4;
or.pred %p9, %p8, %p7;
@%p9 bra $L__BB77_64;
bra.uni $L__BB77_7;
$L__BB77_64:
ret;
$L__BB77_7:
mov.f32 %f161, 0f00000000;
cvta.to.global.u64 %rd53, %rd46;
mov.f32 %f162, %f161;
mov.f32 %f163, %f161;
mov.f32 %f164, %f161;
mov.f32 %f165, %f161;
mov.f32 %f166, %f161;
mov.f32 %f167, %f161;
mov.f32 %f168, %f161;
mov.f32 %f169, %f161;
mov.f32 %f170, %f161;
mov.f32 %f171, %f161;
mov.f32 %f172, %f161;
mov.f32 %f173, %f161;
mov.f32 %f174, %f161;
mov.f32 %f175, %f161;
mov.f32 %f176, %f161;
mov.f32 %f177, %f161;
mov.f32 %f178, %f161;
mov.f32 %f179, %f161;
mov.f32 %f180, %f161;
$L__BB77_8:
add.s32 %r262, %r262, -1;
cvt.s64.s32 %rd50, %r262;
mul.lo.s64 %rd11, %rd50, %rd1;
and.b64 %rd51, %rd11, -4294967296;
setp.eq.s64 %p10, %rd51, 0;
@%p10 bra $L__BB77_10;
div.s64 %rd177, %rd11, %rd3;
bra.uni $L__BB77_11;
$L__BB77_10:
cvt.u32.u64 %r94, %rd11;
div.u32 %r95, %r94, %r77;
cvt.u64.u32 %rd177, %r95;
$L__BB77_11:
cvt.u32.u64 %r20, %rd177;
setp.eq.s32 %p11, %r263, %r20;
mov.u32 %r263, %r20;
@%p11 bra $L__BB77_8;
mad.lo.s32 %r96, %r262, 10240, %r1;
mov.u32 %r97, %tid.y;
shl.b32 %r98, %r97, 7;
add.s32 %r99, %r96, %r98;
mul.wide.s32 %rd54, %r99, 4;
add.s64 %rd55, %rd53, %rd54;
ld.global.nc.f32 %f61, [%rd55];
add.ftz.f32 %f180, %f61, %f180;
ld.global.nc.f32 %f62, [%rd55+2048];
add.ftz.f32 %f179, %f62, %f179;
ld.global.nc.f32 %f63, [%rd55+4096];
add.ftz.f32 %f178, %f63, %f178;
ld.global.nc.f32 %f64, [%rd55+6144];
add.ftz.f32 %f177, %f64, %f177;
ld.global.nc.f32 %f65, [%rd55+8192];
add.ftz.f32 %f176, %f65, %f176;
ld.global.nc.f32 %f66, [%rd55+10240];
add.ftz.f32 %f175, %f66, %f175;
ld.global.nc.f32 %f67, [%rd55+12288];
add.ftz.f32 %f174, %f67, %f174;
ld.global.nc.f32 %f68, [%rd55+14336];
add.ftz.f32 %f173, %f68, %f173;
ld.global.nc.f32 %f69, [%rd55+16384];
add.ftz.f32 %f172, %f69, %f172;
ld.global.nc.f32 %f70, [%rd55+18432];
add.ftz.f32 %f171, %f70, %f171;
ld.global.nc.f32 %f71, [%rd55+20480];
add.ftz.f32 %f170, %f71, %f170;
ld.global.nc.f32 %f72, [%rd55+22528];
add.ftz.f32 %f169, %f72, %f169;
ld.global.nc.f32 %f73, [%rd55+24576];
add.ftz.f32 %f168, %f73, %f168;
ld.global.nc.f32 %f74, [%rd55+26624];
add.ftz.f32 %f167, %f74, %f167;
ld.global.nc.f32 %f75, [%rd55+28672];
add.ftz.f32 %f166, %f75, %f166;
ld.global.nc.f32 %f76, [%rd55+30720];
add.ftz.f32 %f165, %f76, %f165;
ld.global.nc.f32 %f77, [%rd55+32768];
add.ftz.f32 %f164, %f77, %f164;
ld.global.nc.f32 %f78, [%rd55+34816];
add.ftz.f32 %f163, %f78, %f163;
ld.global.nc.f32 %f79, [%rd55+36864];
add.ftz.f32 %f162, %f79, %f162;
ld.global.nc.f32 %f80, [%rd55+38912];
add.ftz.f32 %f161, %f80, %f161;
mul.hi.u32 %r100, %r20, %r48;
add.s32 %r101, %r100, %r20;
shr.u32 %r102, %r101, %r49;
mul.lo.s32 %r103, %r102, %r50;
setp.ne.s32 %p12, %r103, %r20;
setp.ge.u32 %p13, %r102, %r10;
and.pred %p14, %p12, %p13;
mov.u32 %r263, %r20;
@%p14 bra $L__BB77_8;
mul.hi.u32 %r104, %r10, %r61;
add.s32 %r105, %r104, %r10;
shr.u32 %r106, %r105, %r62;
mul.lo.s32 %r107, %r106, %r63;
sub.s32 %r21, %r10, %r107;
mul.hi.u32 %r108, %r106, %r53;
add.s32 %r109, %r106, %r108;
shr.u32 %r110, %r109, %r54;
mul.lo.s32 %r111, %r110, %r55;
sub.s32 %r22, %r106, %r111;
mul.hi.u32 %r112, %r110, %r57;
add.s32 %r113, %r110, %r112;
shr.u32 %r23, %r113, %r58;
mul.lo.s32 %r114, %r23, %r59;
sub.s32 %r24, %r110, %r114;
setp.eq.s64 %p15, %rd43, 0;
@%p15 bra $L__BB77_43;
cvta.to.global.u64 %rd56, %rd44;
mul.wide.s32 %rd57, %r21, 16;
add.s64 %rd58, %rd56, %rd57;
ld.global.nc.u32 %r115, [%rd58+8];
ld.global.nc.u32 %r25, [%rd58+4];
sub.s32 %r26, %r115, %r25;
setp.lt.s32 %p16, %r26, 1;
@%p16 bra $L__BB77_64;
shl.b32 %r27, %r97, 5;
add.s32 %r267, %r27, %r67;
setp.gt.s32 %p17, %r267, 79;
@%p17 bra $L__BB77_22;
max.s32 %r118, %r267, -48;
add.s32 %r119, %r118, 127;
sub.s32 %r121, %r119, %r67;
sub.s32 %r29, %r121, %r27;
shr.u32 %r122, %r29, 7;
add.s32 %r123, %r122, 1;
and.b32 %r266, %r123, 3;
setp.eq.s32 %p18, %r266, 0;
@%p18 bra $L__BB77_19;
shl.b32 %r124, %r267, 2;
mov.u32 %r125, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r264, %r125, %r124;
add.s32 %r127, %r67, %r25;
add.s32 %r128, %r127, %r27;
cvta.to.global.u64 %rd59, %rd43;
mul.wide.s32 %rd60, %r128, 4;
add.s64 %rd178, %rd59, %rd60;
$L__BB77_18:
.pragma "nounroll";
ld.global.nc.u32 %r129, [%rd178];
st.shared.u32 [%r264], %r129;
add.s32 %r267, %r267, 128;
add.s32 %r264, %r264, 512;
add.s64 %rd178, %rd178, 512;
add.s32 %r266, %r266, -1;
setp.ne.s32 %p19, %r266, 0;
@%p19 bra $L__BB77_18;
$L__BB77_19:
setp.lt.u32 %p20, %r29, 384;
@%p20 bra $L__BB77_22;
add.s32 %r269, %r267, -512;
add.s32 %r130, %r267, %r25;
cvta.to.global.u64 %rd61, %rd43;
mul.wide.s32 %rd62, %r130, 4;
add.s64 %rd179, %rd61, %rd62;
shl.b32 %r131, %r267, 2;
mov.u32 %r132, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r133, %r132, %r131;
add.s32 %r268, %r133, 1024;
$L__BB77_21:
ld.global.nc.u32 %r134, [%rd179];
st.shared.u32 [%r268+-1024], %r134;
ld.global.nc.u32 %r135, [%rd179+512];
st.shared.u32 [%r268+-512], %r135;
ld.global.nc.u32 %r136, [%rd179+1024];
st.shared.u32 [%r268], %r136;
ld.global.nc.u32 %r137, [%rd179+1536];
st.shared.u32 [%r268+512], %r137;
add.s64 %rd179, %rd179, 2048;
add.s32 %r268, %r268, 2048;
add.s32 %r269, %r269, 512;
setp.lt.s32 %p21, %r269, -432;
@%p21 bra $L__BB77_21;
$L__BB77_22:
bar.sync 0;
shl.b32 %r138, %r23, 7;
cvt.s64.s32 %rd21, %r138;
setp.ge.s32 %p22, %r97, %r26;
@%p22 bra $L__BB77_64;
shl.b32 %r141, %r97, 2;
mov.u32 %r142, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type12ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r45, %r142, %r141;
ld.shared.u32 %r143, [%r45];
mad.lo.s32 %r144, %r143, %r52, %r1;
cvt.s64.s32 %rd63, %r144;
add.s64 %rd64, %rd63, %rd21;
cvta.to.global.u64 %rd65, %rd45;
shl.b64 %rd66, %rd64, 2;
add.s64 %rd67, %rd65, %rd66;
ld.global.f32 %f81, [%rd67];
add.ftz.f32 %f82, %f180, %f81;
st.global.f32 [%rd67], %f82;
add.s32 %r145, %r97, 4;
setp.ge.s32 %p23, %r145, %r26;
@%p23 bra $L__BB77_64;
ld.shared.u32 %r146, [%r45+16];
mad.lo.s32 %r147, %r146, %r52, %r1;
cvt.s64.s32 %rd68, %r147;
add.s64 %rd69, %rd68, %rd21;
shl.b64 %rd71, %rd69, 2;
add.s64 %rd72, %rd65, %rd71;
ld.global.f32 %f83, [%rd72];
add.ftz.f32 %f84, %f179, %f83;
st.global.f32 [%rd72], %f84;
add.s32 %r149, %r97, 8;
setp.ge.s32 %p24, %r149, %r26;
@%p24 bra $L__BB77_64;
ld.shared.u32 %r150, [%r45+32];
mad.lo.s32 %r151, %r150, %r52, %r1;
cvt.s64.s32 %rd73, %r151;
add.s64 %rd74, %rd73, %rd21;
shl.b64 %rd76, %rd74, 2;
add.s64 %rd77, %rd65, %rd76;
ld.global.f32 %f85, [%rd77];
add.ftz.f32 %f86, %f178, %f85;
st.global.f32 [%rd77], %f86;
add.s32 %r153, %r97, 12;
setp.ge.s32 %p25, %r153, %r26;
@%p25 bra $L__BB77_64;
ld.shared.u32 %r154, [%r45+48];
mad.lo.s32 %r155, %r154, %r52, %r1;
cvt.s64.s32 %rd78, %r155;
add.s64 %rd79, %rd78, %rd21;
shl.b64 %rd81, %rd79, 2;
add.s64 %rd82, %rd65, %rd81;
ld.global.f32 %f87, [%rd82];
add.ftz.f32 %f88, %f177, %f87;
st.global.f32 [%rd82], %f88;
add.s32 %r157, %r97, 16;
setp.ge.s32 %p26, %r157, %r26;
@%p26 bra $L__BB77_64;
ld.shared.u32 %r158, [%r45+64];
mad.lo.s32 %r159, %r158, %r52, %r1;
cvt.s64.s32 %rd83, %r159;
add.s64 %rd84, %rd83, %rd21;
shl.b64 %rd86, %rd84, 2;
add.s64 %rd87, %rd65, %rd86;
ld.global.f32 %f89, [%rd87];
add.ftz.f32 %f90, %f176, %f89;
st.global.f32 [%rd87], %f90;
add.s32 %r161, %r97, 20;
setp.ge.s32 %p27, %r161, %r26;
@%p27 bra $L__BB77_64;
ld.shared.u32 %r162, [%r45+80];
mad.lo.s32 %r163, %r162, %r52, %r1;
cvt.s64.s32 %rd88, %r163;
add.s64 %rd89, %rd88, %rd21;
shl.b64 %rd91, %rd89, 2;
add.s64 %rd92, %rd65, %rd91;
ld.global.f32 %f91, [%rd92];
add.ftz.f32 %f92, %f175, %f91;
st.global.f32 [%rd92], %f92;
add.s32 %r165, %r97, 24;
setp.ge.s32 %p28, %r165, %r26;
@%p28 bra $L__BB77_64;
ld.shared.u32 %r166, [%r45+96];
mad.lo.s32 %r167, %r166, %r52, %r1;
cvt.s64.s32 %rd93, %r167;
add.s64 %rd94, %rd93, %rd21;
shl.b64 %rd96, %rd94, 2;
add.s64 %rd97, %rd65, %rd96;
ld.global.f32 %f93, [%rd97];
add.ftz.f32 %f94, %f174, %f93;
st.global.f32 [%rd97], %f94;
add.s32 %r169, %r97, 28;
setp.ge.s32 %p29, %r169, %r26;
@%p29 bra $L__BB77_64;
ld.shared.u32 %r170, [%r45+112];
mad.lo.s32 %r171, %r170, %r52, %r1;
cvt.s64.s32 %rd98, %r171;
add.s64 %rd99, %rd98, %rd21;
shl.b64 %rd101, %rd99, 2;
add.s64 %rd102, %rd65, %rd101;
ld.global.f32 %f95, [%rd102];
add.ftz.f32 %f96, %f173, %f95;
st.global.f32 [%rd102], %f96;
add.s32 %r173, %r97, 32;
setp.ge.s32 %p30, %r173, %r26;
@%p30 bra $L__BB77_64;
ld.shared.u32 %r174, [%r45+128];
mad.lo.s32 %r175, %r174, %r52, %r1;
cvt.s64.s32 %rd103, %r175;
add.s64 %rd104, %rd103, %rd21;
shl.b64 %rd106, %rd104, 2;
add.s64 %rd107, %rd65, %rd106;
ld.global.f32 %f97, [%rd107];
add.ftz.f32 %f98, %f172, %f97;
st.global.f32 [%rd107], %f98;
add.s32 %r177, %r97, 36;
setp.ge.s32 %p31, %r177, %r26;
@%p31 bra $L__BB77_64;
ld.shared.u32 %r178, [%r45+144];
mad.lo.s32 %r179, %r178, %r52, %r1;
cvt.s64.s32 %rd108, %r179;
add.s64 %rd109, %rd108, %rd21;
shl.b64 %rd111, %rd109, 2;
add.s64 %rd112, %rd65, %rd111;
ld.global.f32 %f99, [%rd112];
add.ftz.f32 %f100, %f171, %f99;
st.global.f32 [%rd112], %f100;
add.s32 %r181, %r97, 40;
setp.ge.s32 %p32, %r181, %r26;
@%p32 bra $L__BB77_64;
ld.shared.u32 %r182, [%r45+160];
mad.lo.s32 %r183, %r182, %r52, %r1;
cvt.s64.s32 %rd113, %r183;
add.s64 %rd114, %rd113, %rd21;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd65, %rd116;
ld.global.f32 %f101, [%rd117];
add.ftz.f32 %f102, %f170, %f101;
st.global.f32 [%rd117], %f102;
add.s32 %r185, %r97, 44;
setp.ge.s32 %p33, %r185, %r26;
@%p33 bra $L__BB77_64;
ld.shared.u32 %r186, [%r45+176];
mad.lo.s32 %r187, %r186, %r52, %r1;
cvt.s64.s32 %rd118, %r187;
add.s64 %rd119, %rd118, %rd21;
shl.b64 %rd121, %rd119, 2;
add.s64 %rd122, %rd65, %rd121;
ld.global.f32 %f103, [%rd122];
add.ftz.f32 %f104, %f169, %f103;
st.global.f32 [%rd122], %f104;
add.s32 %r189, %r97, 48;
setp.ge.s32 %p34, %r189, %r26;
@%p34 bra $L__BB77_64;
ld.shared.u32 %r190, [%r45+192];
mad.lo.s32 %r191, %r190, %r52, %r1;
cvt.s64.s32 %rd123, %r191;
add.s64 %rd124, %rd123, %rd21;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd65, %rd126;
ld.global.f32 %f105, [%rd127];
add.ftz.f32 %f106, %f168, %f105;
st.global.f32 [%rd127], %f106;
add.s32 %r193, %r97, 52;
setp.ge.s32 %p35, %r193, %r26;
@%p35 bra $L__BB77_64;
ld.shared.u32 %r194, [%r45+208];
mad.lo.s32 %r195, %r194, %r52, %r1;
cvt.s64.s32 %rd128, %r195;
add.s64 %rd129, %rd128, %rd21;
shl.b64 %rd131, %rd129, 2;
add.s64 %rd132, %rd65, %rd131;
ld.global.f32 %f107, [%rd132];
add.ftz.f32 %f108, %f167, %f107;
st.global.f32 [%rd132], %f108;
add.s32 %r197, %r97, 56;
setp.ge.s32 %p36, %r197, %r26;
@%p36 bra $L__BB77_64;
ld.shared.u32 %r198, [%r45+224];
mad.lo.s32 %r199, %r198, %r52, %r1;
cvt.s64.s32 %rd133, %r199;
add.s64 %rd134, %rd133, %rd21;
shl.b64 %rd136, %rd134, 2;
add.s64 %rd137, %rd65, %rd136;
ld.global.f32 %f109, [%rd137];
add.ftz.f32 %f110, %f166, %f109;
st.global.f32 [%rd137], %f110;
add.s32 %r201, %r97, 60;
setp.ge.s32 %p37, %r201, %r26;
@%p37 bra $L__BB77_64;
ld.shared.u32 %r202, [%r45+240];
mad.lo.s32 %r203, %r202, %r52, %r1;
cvt.s64.s32 %rd138, %r203;
add.s64 %rd139, %rd138, %rd21;
shl.b64 %rd141, %rd139, 2;
add.s64 %rd142, %rd65, %rd141;
ld.global.f32 %f111, [%rd142];
add.ftz.f32 %f112, %f165, %f111;
st.global.f32 [%rd142], %f112;
add.s32 %r205, %r97, 64;
setp.ge.s32 %p38, %r205, %r26;
@%p38 bra $L__BB77_64;
ld.shared.u32 %r206, [%r45+256];
mad.lo.s32 %r207, %r206, %r52, %r1;
cvt.s64.s32 %rd143, %r207;
add.s64 %rd144, %rd143, %rd21;
shl.b64 %rd146, %rd144, 2;
add.s64 %rd147, %rd65, %rd146;
ld.global.f32 %f113, [%rd147];
add.ftz.f32 %f114, %f164, %f113;
st.global.f32 [%rd147], %f114;
add.s32 %r209, %r97, 68;
setp.ge.s32 %p39, %r209, %r26;
@%p39 bra $L__BB77_64;
ld.shared.u32 %r210, [%r45+272];
mad.lo.s32 %r211, %r210, %r52, %r1;
cvt.s64.s32 %rd148, %r211;
add.s64 %rd149, %rd148, %rd21;
shl.b64 %rd151, %rd149, 2;
add.s64 %rd152, %rd65, %rd151;
ld.global.f32 %f115, [%rd152];
add.ftz.f32 %f116, %f163, %f115;
st.global.f32 [%rd152], %f116;
add.s32 %r213, %r97, 72;
setp.ge.s32 %p40, %r213, %r26;
@%p40 bra $L__BB77_64;
ld.shared.u32 %r214, [%r45+288];
mad.lo.s32 %r215, %r214, %r52, %r1;
cvt.s64.s32 %rd153, %r215;
add.s64 %rd154, %rd153, %rd21;
shl.b64 %rd156, %rd154, 2;
add.s64 %rd157, %rd65, %rd156;
ld.global.f32 %f117, [%rd157];
add.ftz.f32 %f118, %f162, %f117;
st.global.f32 [%rd157], %f118;
add.s32 %r217, %r97, 76;
setp.ge.s32 %p41, %r217, %r26;
@%p41 bra $L__BB77_64;
ld.shared.u32 %r218, [%r45+304];
mad.lo.s32 %r219, %r218, %r52, %r1;
cvt.s64.s32 %rd158, %r219;
add.s64 %rd159, %rd158, %rd21;
shl.b64 %rd161, %rd159, 2;
add.s64 %rd162, %rd65, %rd161;
ld.global.f32 %f119, [%rd162];
add.ftz.f32 %f120, %f161, %f119;
st.global.f32 [%rd162], %f120;
bra.uni $L__BB77_64;
$L__BB77_43:
mul.wide.s32 %rd163, %r24, %r60;
mul.wide.s32 %rd164, %r22, %r56;
mul.wide.s32 %rd165, %r52, %r21;
mul.lo.s64 %rd166, %rd165, 80;
shl.b32 %r220, %r23, 7;
cvt.s64.s32 %rd167, %r220;
mad.lo.s32 %r47, %r21, -80, %r51;
add.s64 %rd168, %rd164, %rd166;
add.s64 %rd169, %rd168, %rd167;
add.s64 %rd22, %rd169, %rd163;
setp.ge.s32 %p42, %r97, %r47;
@%p42 bra $L__BB77_64;
mad.lo.s32 %r223, %r97, %r52, %r1;
cvt.s64.s32 %rd170, %r223;
add.s64 %rd171, %rd22, %rd170;
cvta.to.global.u64 %rd172, %rd45;
shl.b64 %rd173, %rd171, 2;
add.s64 %rd23, %rd172, %rd173;
ld.global.f32 %f121, [%rd23];
add.ftz.f32 %f122, %f180, %f121;
st.global.f32 [%rd23], %f122;
add.s32 %r224, %r97, 4;
setp.ge.s32 %p43, %r224, %r47;
@%p43 bra $L__BB77_64;
shl.b32 %r225, %r52, 2;
mul.wide.s32 %rd24, %r225, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f123, [%rd25];
add.ftz.f32 %f124, %f179, %f123;
st.global.f32 [%rd25], %f124;
add.s32 %r227, %r97, 8;
setp.ge.s32 %p44, %r227, %r47;
@%p44 bra $L__BB77_64;
add.s64 %rd26, %rd25, %rd24;
ld.global.f32 %f125, [%rd26];
add.ftz.f32 %f126, %f178, %f125;
st.global.f32 [%rd26], %f126;
add.s32 %r229, %r97, 12;
setp.ge.s32 %p45, %r229, %r47;
@%p45 bra $L__BB77_64;
add.s64 %rd27, %rd26, %rd24;
ld.global.f32 %f127, [%rd27];
add.ftz.f32 %f128, %f177, %f127;
st.global.f32 [%rd27], %f128;
add.s32 %r231, %r97, 16;
setp.ge.s32 %p46, %r231, %r47;
@%p46 bra $L__BB77_64;
add.s64 %rd28, %rd27, %rd24;
ld.global.f32 %f129, [%rd28];
add.ftz.f32 %f130, %f176, %f129;
st.global.f32 [%rd28], %f130;
add.s32 %r233, %r97, 20;
setp.ge.s32 %p47, %r233, %r47;
@%p47 bra $L__BB77_64;
add.s64 %rd29, %rd28, %rd24;
ld.global.f32 %f131, [%rd29];
add.ftz.f32 %f132, %f175, %f131;
st.global.f32 [%rd29], %f132;
add.s32 %r235, %r97, 24;
setp.ge.s32 %p48, %r235, %r47;
@%p48 bra $L__BB77_64;
add.s64 %rd30, %rd29, %rd24;
ld.global.f32 %f133, [%rd30];
add.ftz.f32 %f134, %f174, %f133;
st.global.f32 [%rd30], %f134;
add.s32 %r237, %r97, 28;
setp.ge.s32 %p49, %r237, %r47;
@%p49 bra $L__BB77_64;
add.s64 %rd31, %rd30, %rd24;
ld.global.f32 %f135, [%rd31];
add.ftz.f32 %f136, %f173, %f135;
st.global.f32 [%rd31], %f136;
add.s32 %r239, %r97, 32;
setp.ge.s32 %p50, %r239, %r47;
@%p50 bra $L__BB77_64;
add.s64 %rd32, %rd31, %rd24;
ld.global.f32 %f137, [%rd32];
add.ftz.f32 %f138, %f172, %f137;
st.global.f32 [%rd32], %f138;
add.s32 %r241, %r97, 36;
setp.ge.s32 %p51, %r241, %r47;
@%p51 bra $L__BB77_64;
add.s64 %rd33, %rd32, %rd24;
ld.global.f32 %f139, [%rd33];
add.ftz.f32 %f140, %f171, %f139;
st.global.f32 [%rd33], %f140;
add.s32 %r243, %r97, 40;
setp.ge.s32 %p52, %r243, %r47;
@%p52 bra $L__BB77_64;
add.s64 %rd34, %rd33, %rd24;
ld.global.f32 %f141, [%rd34];
add.ftz.f32 %f142, %f170, %f141;
st.global.f32 [%rd34], %f142;
add.s32 %r245, %r97, 44;
setp.ge.s32 %p53, %r245, %r47;
@%p53 bra $L__BB77_64;
add.s64 %rd35, %rd34, %rd24;
ld.global.f32 %f143, [%rd35];
add.ftz.f32 %f144, %f169, %f143;
st.global.f32 [%rd35], %f144;
add.s32 %r247, %r97, 48;
setp.ge.s32 %p54, %r247, %r47;
@%p54 bra $L__BB77_64;
add.s64 %rd36, %rd35, %rd24;
ld.global.f32 %f145, [%rd36];
add.ftz.f32 %f146, %f168, %f145;
st.global.f32 [%rd36], %f146;
add.s32 %r249, %r97, 52;
setp.ge.s32 %p55, %r249, %r47;
@%p55 bra $L__BB77_64;
add.s64 %rd37, %rd36, %rd24;
ld.global.f32 %f147, [%rd37];
add.ftz.f32 %f148, %f167, %f147;
st.global.f32 [%rd37], %f148;
add.s32 %r251, %r97, 56;
setp.ge.s32 %p56, %r251, %r47;
@%p56 bra $L__BB77_64;
add.s64 %rd38, %rd37, %rd24;
ld.global.f32 %f149, [%rd38];
add.ftz.f32 %f150, %f166, %f149;
st.global.f32 [%rd38], %f150;
add.s32 %r253, %r97, 60;
setp.ge.s32 %p57, %r253, %r47;
@%p57 bra $L__BB77_64;
add.s64 %rd39, %rd38, %rd24;
ld.global.f32 %f151, [%rd39];
add.ftz.f32 %f152, %f165, %f151;
st.global.f32 [%rd39], %f152;
add.s32 %r255, %r97, 64;
setp.ge.s32 %p58, %r255, %r47;
@%p58 bra $L__BB77_64;
add.s64 %rd40, %rd39, %rd24;
ld.global.f32 %f153, [%rd40];
add.ftz.f32 %f154, %f164, %f153;
st.global.f32 [%rd40], %f154;
add.s32 %r257, %r97, 68;
setp.ge.s32 %p59, %r257, %r47;
@%p59 bra $L__BB77_64;
add.s64 %rd41, %rd40, %rd24;
ld.global.f32 %f155, [%rd41];
add.ftz.f32 %f156, %f163, %f155;
st.global.f32 [%rd41], %f156;
add.s32 %r259, %r97, 72;
setp.ge.s32 %p60, %r259, %r47;
@%p60 bra $L__BB77_64;
add.s64 %rd42, %rd41, %rd24;
ld.global.f32 %f157, [%rd42];
add.ftz.f32 %f158, %f162, %f157;
st.global.f32 [%rd42], %f158;
add.s32 %r261, %r97, 76;
setp.ge.s32 %p61, %r261, %r47;
@%p61 bra $L__BB77_64;
add.s64 %rd174, %rd42, %rd24;
ld.global.f32 %f159, [%rd174];
add.ftz.f32 %f160, %f161, %f159;
st.global.f32 [%rd174], %f160;
bra.uni $L__BB77_64;
}

.entry _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_(
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<54>;
.reg .f32 %f<145>;
.reg .b32 %r<316>;
.reg .b64 %rd<156>;
.shared .align 4 .b8 _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared[256];
ld.param.u64 %rd39, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0];
ld.param.u64 %rd40, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1];
ld.param.u64 %rd41, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2];
ld.param.u64 %rd42, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3];
ld.param.u32 %r63, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5];
ld.param.u32 %r50, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6];
ld.param.u32 %r51, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7];
ld.param.u32 %r55, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9];
ld.param.u32 %r59, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11];
ld.param.u32 %r62, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+8];
ld.param.u32 %r61, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+4];
ld.param.u32 %r60, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12];
ld.param.u32 %r58, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+8];
ld.param.u32 %r57, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+4];
ld.param.u32 %r56, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10];
ld.param.u32 %r54, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+8];
ld.param.u32 %r53, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+4];
ld.param.u32 %r52, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8];
ld.param.u32 %r49, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+8];
ld.param.u32 %r48, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+4];
ld.param.u32 %r47, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4];
add.s32 %r64, %r63, 127;
shr.s32 %r65, %r64, 31;
shr.u32 %r66, %r65, 25;
add.s32 %r67, %r64, %r66;
shr.s32 %r68, %r67, 7;
mov.u32 %r308, %ctaid.x;
mul.lo.s32 %r69, %r68, %r49;
mul.lo.s32 %r70, %r69, %r54;
mul.lo.s32 %r71, %r70, %r58;
mul.lo.s32 %r72, %r71, %r62;
cvt.u64.u32 %rd1, %r72;
mul.wide.u32 %rd2, %r72, %r308;
mov.u32 %r73, %nctaid.x;
cvt.u64.u32 %rd3, %r73;
and.b64 %rd43, %rd2, -4294967296;
setp.eq.s64 %p1, %rd43, 0;
@%p1 bra $L__BB71_2;
div.u64 %rd151, %rd2, %rd3;
bra.uni $L__BB71_3;
$L__BB71_2:
cvt.u32.u64 %r74, %rd3;
cvt.u32.u64 %r75, %rd2;
div.u32 %r76, %r75, %r74;
cvt.u64.u32 %rd151, %r76;
$L__BB71_3:
cvt.u32.u64 %r309, %rd151;
add.s32 %r77, %r308, 1;
cvt.u64.u32 %rd44, %r77;
mul.lo.s64 %rd7, %rd1, %rd44;
and.b64 %rd45, %rd7, -4294967296;
setp.eq.s64 %p2, %rd45, 0;
@%p2 bra $L__BB71_5;
div.u64 %rd152, %rd7, %rd3;
bra.uni $L__BB71_6;
$L__BB71_5:
cvt.u32.u64 %r78, %rd3;
cvt.u32.u64 %r79, %rd7;
div.u32 %r80, %r79, %r78;
cvt.u64.u32 %rd152, %r80;
$L__BB71_6:
cvt.u32.u64 %r81, %rd152;
setp.eq.s32 %p3, %r309, %r81;
mul.hi.u32 %r82, %r309, %r47;
add.s32 %r83, %r82, %r309;
shr.u32 %r9, %r83, %r48;
mul.lo.s32 %r84, %r9, %r49;
setp.eq.s32 %p4, %r84, %r309;
mul.hi.u32 %r85, %r81, %r47;
add.s32 %r86, %r85, %r81;
shr.u32 %r87, %r86, %r48;
setp.eq.s32 %p5, %r9, %r87;
setp.ne.s32 %p6, %r84, %r81;
and.pred %p7, %p5, %p6;
or.pred %p8, %p3, %p4;
or.pred %p9, %p8, %p7;
@%p9 bra $L__BB71_56;
bra.uni $L__BB71_7;
$L__BB71_56:
ret;
$L__BB71_7:
mov.f32 %f129, 0f00000000;
cvta.to.global.u64 %rd49, %rd42;
mov.f32 %f130, %f129;
mov.f32 %f131, %f129;
mov.f32 %f132, %f129;
mov.f32 %f133, %f129;
mov.f32 %f134, %f129;
mov.f32 %f135, %f129;
mov.f32 %f136, %f129;
mov.f32 %f137, %f129;
mov.f32 %f138, %f129;
mov.f32 %f139, %f129;
mov.f32 %f140, %f129;
mov.f32 %f141, %f129;
mov.f32 %f142, %f129;
mov.f32 %f143, %f129;
mov.f32 %f144, %f129;
$L__BB71_8:
add.s32 %r308, %r308, -1;
cvt.s64.s32 %rd46, %r308;
mul.lo.s64 %rd11, %rd46, %rd1;
and.b64 %rd47, %rd11, -4294967296;
setp.eq.s64 %p10, %rd47, 0;
@%p10 bra $L__BB71_10;
div.s64 %rd153, %rd11, %rd3;
bra.uni $L__BB71_11;
$L__BB71_10:
cvt.u32.u64 %r90, %rd11;
div.u32 %r91, %r90, %r73;
cvt.u64.u32 %rd153, %r91;
$L__BB71_11:
cvt.u32.u64 %r19, %rd153;
setp.eq.s32 %p11, %r309, %r19;
mov.u32 %r309, %r19;
@%p11 bra $L__BB71_8;
shl.b32 %r92, %r308, 13;
mov.u32 %r93, %ctaid.y;
shl.b32 %r94, %r93, 5;
mov.u32 %r95, %tid.x;
add.s32 %r96, %r94, %r95;
add.s32 %r97, %r92, %r96;
mov.u32 %r98, %tid.y;
shl.b32 %r99, %r98, 7;
add.s32 %r100, %r97, %r99;
mul.wide.s32 %rd50, %r100, 4;
add.s64 %rd51, %rd49, %rd50;
ld.global.nc.f32 %f49, [%rd51];
add.ftz.f32 %f144, %f49, %f144;
ld.global.nc.f32 %f50, [%rd51+2048];
add.ftz.f32 %f143, %f50, %f143;
ld.global.nc.f32 %f51, [%rd51+4096];
add.ftz.f32 %f142, %f51, %f142;
ld.global.nc.f32 %f52, [%rd51+6144];
add.ftz.f32 %f141, %f52, %f141;
ld.global.nc.f32 %f53, [%rd51+8192];
add.ftz.f32 %f140, %f53, %f140;
ld.global.nc.f32 %f54, [%rd51+10240];
add.ftz.f32 %f139, %f54, %f139;
ld.global.nc.f32 %f55, [%rd51+12288];
add.ftz.f32 %f138, %f55, %f138;
ld.global.nc.f32 %f56, [%rd51+14336];
add.ftz.f32 %f137, %f56, %f137;
ld.global.nc.f32 %f57, [%rd51+16384];
add.ftz.f32 %f136, %f57, %f136;
ld.global.nc.f32 %f58, [%rd51+18432];
add.ftz.f32 %f135, %f58, %f135;
ld.global.nc.f32 %f59, [%rd51+20480];
add.ftz.f32 %f134, %f59, %f134;
ld.global.nc.f32 %f60, [%rd51+22528];
add.ftz.f32 %f133, %f60, %f133;
ld.global.nc.f32 %f61, [%rd51+24576];
add.ftz.f32 %f132, %f61, %f132;
ld.global.nc.f32 %f62, [%rd51+26624];
add.ftz.f32 %f131, %f62, %f131;
ld.global.nc.f32 %f63, [%rd51+28672];
add.ftz.f32 %f130, %f63, %f130;
ld.global.nc.f32 %f64, [%rd51+30720];
add.ftz.f32 %f129, %f64, %f129;
mul.hi.u32 %r101, %r19, %r47;
add.s32 %r102, %r101, %r19;
shr.u32 %r103, %r102, %r48;
mul.lo.s32 %r104, %r103, %r49;
setp.ne.s32 %p12, %r104, %r19;
setp.ge.u32 %p13, %r103, %r9;
and.pred %p14, %p12, %p13;
mov.u32 %r309, %r19;
@%p14 bra $L__BB71_8;
mul.hi.u32 %r105, %r9, %r60;
add.s32 %r106, %r105, %r9;
shr.u32 %r107, %r106, %r61;
mul.lo.s32 %r108, %r107, %r62;
sub.s32 %r20, %r9, %r108;
mul.hi.u32 %r109, %r107, %r52;
add.s32 %r110, %r107, %r109;
shr.u32 %r111, %r110, %r53;
mul.lo.s32 %r112, %r111, %r54;
sub.s32 %r21, %r107, %r112;
mul.hi.u32 %r113, %r111, %r56;
add.s32 %r114, %r111, %r113;
shr.u32 %r22, %r114, %r57;
mul.lo.s32 %r115, %r22, %r58;
sub.s32 %r23, %r111, %r115;
setp.eq.s64 %p15, %rd39, 0;
@%p15 bra $L__BB71_39;
cvta.to.global.u64 %rd52, %rd40;
mul.wide.s32 %rd53, %r20, 16;
add.s64 %rd54, %rd52, %rd53;
ld.global.nc.u32 %r116, [%rd54+8];
ld.global.nc.u32 %r24, [%rd54+4];
sub.s32 %r25, %r116, %r24;
setp.lt.s32 %p16, %r25, 1;
@%p16 bra $L__BB71_56;
shl.b32 %r26, %r98, 5;
add.s32 %r313, %r26, %r95;
setp.gt.s32 %p17, %r313, 63;
@%p17 bra $L__BB71_22;
max.s32 %r119, %r313, -64;
add.s32 %r120, %r119, 127;
sub.s32 %r122, %r120, %r95;
sub.s32 %r28, %r122, %r26;
shr.u32 %r123, %r28, 7;
add.s32 %r124, %r123, 1;
and.b32 %r312, %r124, 3;
setp.eq.s32 %p18, %r312, 0;
@%p18 bra $L__BB71_19;
shl.b32 %r125, %r313, 2;
mov.u32 %r126, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r310, %r126, %r125;
add.s32 %r128, %r95, %r24;
add.s32 %r129, %r128, %r26;
cvta.to.global.u64 %rd55, %rd39;
mul.wide.s32 %rd56, %r129, 4;
add.s64 %rd154, %rd55, %rd56;
$L__BB71_18:
.pragma "nounroll";
ld.global.nc.u32 %r130, [%rd154];
st.shared.u32 [%r310], %r130;
add.s32 %r313, %r313, 128;
add.s32 %r310, %r310, 512;
add.s64 %rd154, %rd154, 512;
add.s32 %r312, %r312, -1;
setp.ne.s32 %p19, %r312, 0;
@%p19 bra $L__BB71_18;
$L__BB71_19:
setp.lt.u32 %p20, %r28, 384;
@%p20 bra $L__BB71_22;
add.s32 %r315, %r313, -512;
add.s32 %r131, %r313, %r24;
cvta.to.global.u64 %rd57, %rd39;
mul.wide.s32 %rd58, %r131, 4;
add.s64 %rd155, %rd57, %rd58;
shl.b32 %r132, %r313, 2;
mov.u32 %r133, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r134, %r133, %r132;
add.s32 %r314, %r134, 1024;
$L__BB71_21:
ld.global.nc.u32 %r135, [%rd155];
st.shared.u32 [%r314+-1024], %r135;
ld.global.nc.u32 %r136, [%rd155+512];
st.shared.u32 [%r314+-512], %r136;
ld.global.nc.u32 %r137, [%rd155+1024];
st.shared.u32 [%r314], %r137;
ld.global.nc.u32 %r138, [%rd155+1536];
st.shared.u32 [%r314+512], %r138;
add.s64 %rd155, %rd155, 2048;
add.s32 %r314, %r314, 2048;
add.s32 %r315, %r315, 512;
setp.lt.s32 %p21, %r315, -448;
@%p21 bra $L__BB71_21;
$L__BB71_22:
bar.sync 0;
shl.b32 %r139, %r22, 7;
cvt.s64.s32 %rd21, %r139;
setp.ge.s32 %p22, %r98, %r25;
@%p22 bra $L__BB71_56;
shl.b32 %r142, %r98, 2;
mov.u32 %r143, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi64ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r44, %r143, %r142;
ld.shared.u32 %r144, [%r44];
mad.lo.s32 %r149, %r144, %r51, %r96;
cvt.s64.s32 %rd59, %r149;
add.s64 %rd60, %rd59, %rd21;
cvta.to.global.u64 %rd61, %rd41;
shl.b64 %rd62, %rd60, 2;
add.s64 %rd63, %rd61, %rd62;
ld.global.f32 %f65, [%rd63];
add.ftz.f32 %f66, %f144, %f65;
st.global.f32 [%rd63], %f66;
add.s32 %r150, %r98, 4;
setp.ge.s32 %p23, %r150, %r25;
@%p23 bra $L__BB71_56;
ld.shared.u32 %r151, [%r44+16];
mad.lo.s32 %r156, %r151, %r51, %r96;
cvt.s64.s32 %rd64, %r156;
add.s64 %rd65, %rd64, %rd21;
shl.b64 %rd67, %rd65, 2;
add.s64 %rd68, %rd61, %rd67;
ld.global.f32 %f67, [%rd68];
add.ftz.f32 %f68, %f143, %f67;
st.global.f32 [%rd68], %f68;
add.s32 %r158, %r98, 8;
setp.ge.s32 %p24, %r158, %r25;
@%p24 bra $L__BB71_56;
ld.shared.u32 %r159, [%r44+32];
mad.lo.s32 %r164, %r159, %r51, %r96;
cvt.s64.s32 %rd69, %r164;
add.s64 %rd70, %rd69, %rd21;
shl.b64 %rd72, %rd70, 2;
add.s64 %rd73, %rd61, %rd72;
ld.global.f32 %f69, [%rd73];
add.ftz.f32 %f70, %f142, %f69;
st.global.f32 [%rd73], %f70;
add.s32 %r166, %r98, 12;
setp.ge.s32 %p25, %r166, %r25;
@%p25 bra $L__BB71_56;
ld.shared.u32 %r167, [%r44+48];
mad.lo.s32 %r172, %r167, %r51, %r96;
cvt.s64.s32 %rd74, %r172;
add.s64 %rd75, %rd74, %rd21;
shl.b64 %rd77, %rd75, 2;
add.s64 %rd78, %rd61, %rd77;
ld.global.f32 %f71, [%rd78];
add.ftz.f32 %f72, %f141, %f71;
st.global.f32 [%rd78], %f72;
add.s32 %r174, %r98, 16;
setp.ge.s32 %p26, %r174, %r25;
@%p26 bra $L__BB71_56;
ld.shared.u32 %r175, [%r44+64];
mad.lo.s32 %r180, %r175, %r51, %r96;
cvt.s64.s32 %rd79, %r180;
add.s64 %rd80, %rd79, %rd21;
shl.b64 %rd82, %rd80, 2;
add.s64 %rd83, %rd61, %rd82;
ld.global.f32 %f73, [%rd83];
add.ftz.f32 %f74, %f140, %f73;
st.global.f32 [%rd83], %f74;
add.s32 %r182, %r98, 20;
setp.ge.s32 %p27, %r182, %r25;
@%p27 bra $L__BB71_56;
ld.shared.u32 %r183, [%r44+80];
mad.lo.s32 %r188, %r183, %r51, %r96;
cvt.s64.s32 %rd84, %r188;
add.s64 %rd85, %rd84, %rd21;
shl.b64 %rd87, %rd85, 2;
add.s64 %rd88, %rd61, %rd87;
ld.global.f32 %f75, [%rd88];
add.ftz.f32 %f76, %f139, %f75;
st.global.f32 [%rd88], %f76;
add.s32 %r190, %r98, 24;
setp.ge.s32 %p28, %r190, %r25;
@%p28 bra $L__BB71_56;
ld.shared.u32 %r191, [%r44+96];
mad.lo.s32 %r196, %r191, %r51, %r96;
cvt.s64.s32 %rd89, %r196;
add.s64 %rd90, %rd89, %rd21;
shl.b64 %rd92, %rd90, 2;
add.s64 %rd93, %rd61, %rd92;
ld.global.f32 %f77, [%rd93];
add.ftz.f32 %f78, %f138, %f77;
st.global.f32 [%rd93], %f78;
add.s32 %r198, %r98, 28;
setp.ge.s32 %p29, %r198, %r25;
@%p29 bra $L__BB71_56;
ld.shared.u32 %r199, [%r44+112];
mad.lo.s32 %r204, %r199, %r51, %r96;
cvt.s64.s32 %rd94, %r204;
add.s64 %rd95, %rd94, %rd21;
shl.b64 %rd97, %rd95, 2;
add.s64 %rd98, %rd61, %rd97;
ld.global.f32 %f79, [%rd98];
add.ftz.f32 %f80, %f137, %f79;
st.global.f32 [%rd98], %f80;
add.s32 %r206, %r98, 32;
setp.ge.s32 %p30, %r206, %r25;
@%p30 bra $L__BB71_56;
ld.shared.u32 %r207, [%r44+128];
mad.lo.s32 %r212, %r207, %r51, %r96;
cvt.s64.s32 %rd99, %r212;
add.s64 %rd100, %rd99, %rd21;
shl.b64 %rd102, %rd100, 2;
add.s64 %rd103, %rd61, %rd102;
ld.global.f32 %f81, [%rd103];
add.ftz.f32 %f82, %f136, %f81;
st.global.f32 [%rd103], %f82;
add.s32 %r214, %r98, 36;
setp.ge.s32 %p31, %r214, %r25;
@%p31 bra $L__BB71_56;
ld.shared.u32 %r215, [%r44+144];
mad.lo.s32 %r220, %r215, %r51, %r96;
cvt.s64.s32 %rd104, %r220;
add.s64 %rd105, %rd104, %rd21;
shl.b64 %rd107, %rd105, 2;
add.s64 %rd108, %rd61, %rd107;
ld.global.f32 %f83, [%rd108];
add.ftz.f32 %f84, %f135, %f83;
st.global.f32 [%rd108], %f84;
add.s32 %r222, %r98, 40;
setp.ge.s32 %p32, %r222, %r25;
@%p32 bra $L__BB71_56;
ld.shared.u32 %r223, [%r44+160];
mad.lo.s32 %r228, %r223, %r51, %r96;
cvt.s64.s32 %rd109, %r228;
add.s64 %rd110, %rd109, %rd21;
shl.b64 %rd112, %rd110, 2;
add.s64 %rd113, %rd61, %rd112;
ld.global.f32 %f85, [%rd113];
add.ftz.f32 %f86, %f134, %f85;
st.global.f32 [%rd113], %f86;
add.s32 %r230, %r98, 44;
setp.ge.s32 %p33, %r230, %r25;
@%p33 bra $L__BB71_56;
ld.shared.u32 %r231, [%r44+176];
mad.lo.s32 %r236, %r231, %r51, %r96;
cvt.s64.s32 %rd114, %r236;
add.s64 %rd115, %rd114, %rd21;
shl.b64 %rd117, %rd115, 2;
add.s64 %rd118, %rd61, %rd117;
ld.global.f32 %f87, [%rd118];
add.ftz.f32 %f88, %f133, %f87;
st.global.f32 [%rd118], %f88;
add.s32 %r238, %r98, 48;
setp.ge.s32 %p34, %r238, %r25;
@%p34 bra $L__BB71_56;
ld.shared.u32 %r239, [%r44+192];
mad.lo.s32 %r244, %r239, %r51, %r96;
cvt.s64.s32 %rd119, %r244;
add.s64 %rd120, %rd119, %rd21;
shl.b64 %rd122, %rd120, 2;
add.s64 %rd123, %rd61, %rd122;
ld.global.f32 %f89, [%rd123];
add.ftz.f32 %f90, %f132, %f89;
st.global.f32 [%rd123], %f90;
add.s32 %r246, %r98, 52;
setp.ge.s32 %p35, %r246, %r25;
@%p35 bra $L__BB71_56;
ld.shared.u32 %r247, [%r44+208];
mad.lo.s32 %r252, %r247, %r51, %r96;
cvt.s64.s32 %rd124, %r252;
add.s64 %rd125, %rd124, %rd21;
shl.b64 %rd127, %rd125, 2;
add.s64 %rd128, %rd61, %rd127;
ld.global.f32 %f91, [%rd128];
add.ftz.f32 %f92, %f131, %f91;
st.global.f32 [%rd128], %f92;
add.s32 %r254, %r98, 56;
setp.ge.s32 %p36, %r254, %r25;
@%p36 bra $L__BB71_56;
ld.shared.u32 %r255, [%r44+224];
mad.lo.s32 %r260, %r255, %r51, %r96;
cvt.s64.s32 %rd129, %r260;
add.s64 %rd130, %rd129, %rd21;
shl.b64 %rd132, %rd130, 2;
add.s64 %rd133, %rd61, %rd132;
ld.global.f32 %f93, [%rd133];
add.ftz.f32 %f94, %f130, %f93;
st.global.f32 [%rd133], %f94;
add.s32 %r262, %r98, 60;
setp.ge.s32 %p37, %r262, %r25;
@%p37 bra $L__BB71_56;
ld.shared.u32 %r263, [%r44+240];
mad.lo.s32 %r268, %r263, %r51, %r96;
cvt.s64.s32 %rd134, %r268;
add.s64 %rd135, %rd134, %rd21;
shl.b64 %rd137, %rd135, 2;
add.s64 %rd138, %rd61, %rd137;
ld.global.f32 %f95, [%rd138];
add.ftz.f32 %f96, %f129, %f95;
st.global.f32 [%rd138], %f96;
bra.uni $L__BB71_56;
$L__BB71_39:
mul.wide.s32 %rd139, %r23, %r59;
mul.wide.s32 %rd140, %r21, %r55;
mul.wide.s32 %rd141, %r51, %r20;
shl.b64 %rd142, %rd141, 6;
shl.b32 %r269, %r22, 7;
cvt.s64.s32 %rd143, %r269;
shl.b32 %r270, %r20, 6;
sub.s32 %r46, %r50, %r270;
add.s64 %rd144, %rd140, %rd142;
add.s64 %rd145, %rd144, %rd143;
add.s64 %rd22, %rd145, %rd139;
setp.ge.s32 %p38, %r98, %r46;
@%p38 bra $L__BB71_56;
mad.lo.s32 %r277, %r98, %r51, %r96;
cvt.s64.s32 %rd146, %r277;
add.s64 %rd147, %rd22, %rd146;
cvta.to.global.u64 %rd148, %rd41;
shl.b64 %rd149, %rd147, 2;
add.s64 %rd23, %rd148, %rd149;
ld.global.f32 %f97, [%rd23];
add.ftz.f32 %f98, %f144, %f97;
st.global.f32 [%rd23], %f98;
add.s32 %r278, %r98, 4;
setp.ge.s32 %p39, %r278, %r46;
@%p39 bra $L__BB71_56;
shl.b32 %r279, %r51, 2;
mul.wide.s32 %rd24, %r279, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f99, [%rd25];
add.ftz.f32 %f100, %f143, %f99;
st.global.f32 [%rd25], %f100;
add.s32 %r281, %r98, 8;
setp.ge.s32 %p40, %r281, %r46;
@%p40 bra $L__BB71_56;
add.s64 %rd26, %rd25, %rd24;
ld.global.f32 %f101, [%rd26];
add.ftz.f32 %f102, %f142, %f101;
st.global.f32 [%rd26], %f102;
add.s32 %r283, %r98, 12;
setp.ge.s32 %p41, %r283, %r46;
@%p41 bra $L__BB71_56;
add.s64 %rd27, %rd26, %rd24;
ld.global.f32 %f103, [%rd27];
add.ftz.f32 %f104, %f141, %f103;
st.global.f32 [%rd27], %f104;
add.s32 %r285, %r98, 16;
setp.ge.s32 %p42, %r285, %r46;
@%p42 bra $L__BB71_56;
add.s64 %rd28, %rd27, %rd24;
ld.global.f32 %f105, [%rd28];
add.ftz.f32 %f106, %f140, %f105;
st.global.f32 [%rd28], %f106;
add.s32 %r287, %r98, 20;
setp.ge.s32 %p43, %r287, %r46;
@%p43 bra $L__BB71_56;
add.s64 %rd29, %rd28, %rd24;
ld.global.f32 %f107, [%rd29];
add.ftz.f32 %f108, %f139, %f107;
st.global.f32 [%rd29], %f108;
add.s32 %r289, %r98, 24;
setp.ge.s32 %p44, %r289, %r46;
@%p44 bra $L__BB71_56;
add.s64 %rd30, %rd29, %rd24;
ld.global.f32 %f109, [%rd30];
add.ftz.f32 %f110, %f138, %f109;
st.global.f32 [%rd30], %f110;
add.s32 %r291, %r98, 28;
setp.ge.s32 %p45, %r291, %r46;
@%p45 bra $L__BB71_56;
add.s64 %rd31, %rd30, %rd24;
ld.global.f32 %f111, [%rd31];
add.ftz.f32 %f112, %f137, %f111;
st.global.f32 [%rd31], %f112;
add.s32 %r293, %r98, 32;
setp.ge.s32 %p46, %r293, %r46;
@%p46 bra $L__BB71_56;
add.s64 %rd32, %rd31, %rd24;
ld.global.f32 %f113, [%rd32];
add.ftz.f32 %f114, %f136, %f113;
st.global.f32 [%rd32], %f114;
add.s32 %r295, %r98, 36;
setp.ge.s32 %p47, %r295, %r46;
@%p47 bra $L__BB71_56;
add.s64 %rd33, %rd32, %rd24;
ld.global.f32 %f115, [%rd33];
add.ftz.f32 %f116, %f135, %f115;
st.global.f32 [%rd33], %f116;
add.s32 %r297, %r98, 40;
setp.ge.s32 %p48, %r297, %r46;
@%p48 bra $L__BB71_56;
add.s64 %rd34, %rd33, %rd24;
ld.global.f32 %f117, [%rd34];
add.ftz.f32 %f118, %f134, %f117;
st.global.f32 [%rd34], %f118;
add.s32 %r299, %r98, 44;
setp.ge.s32 %p49, %r299, %r46;
@%p49 bra $L__BB71_56;
add.s64 %rd35, %rd34, %rd24;
ld.global.f32 %f119, [%rd35];
add.ftz.f32 %f120, %f133, %f119;
st.global.f32 [%rd35], %f120;
add.s32 %r301, %r98, 48;
setp.ge.s32 %p50, %r301, %r46;
@%p50 bra $L__BB71_56;
add.s64 %rd36, %rd35, %rd24;
ld.global.f32 %f121, [%rd36];
add.ftz.f32 %f122, %f132, %f121;
st.global.f32 [%rd36], %f122;
add.s32 %r303, %r98, 52;
setp.ge.s32 %p51, %r303, %r46;
@%p51 bra $L__BB71_56;
add.s64 %rd37, %rd36, %rd24;
ld.global.f32 %f123, [%rd37];
add.ftz.f32 %f124, %f131, %f123;
st.global.f32 [%rd37], %f124;
add.s32 %r305, %r98, 56;
setp.ge.s32 %p52, %r305, %r46;
@%p52 bra $L__BB71_56;
add.s64 %rd38, %rd37, %rd24;
ld.global.f32 %f125, [%rd38];
add.ftz.f32 %f126, %f130, %f125;
st.global.f32 [%rd38], %f126;
add.s32 %r307, %r98, 60;
setp.ge.s32 %p53, %r307, %r46;
@%p53 bra $L__BB71_56;
add.s64 %rd150, %rd38, %rd24;
ld.global.f32 %f127, [%rd150];
add.ftz.f32 %f128, %f129, %f127;
st.global.f32 [%rd150], %f128;
bra.uni $L__BB71_56;
}

.entry _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_(
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2,
.param .u64 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6,
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10[12],
.param .u32 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11,
.param .align 4 .b8 _Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<62>;
.reg .f32 %f<181>;
.reg .b32 %r<270>;
.reg .b64 %rd<180>;
.shared .align 4 .b8 _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared[320];
ld.param.u64 %rd43, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_0];
ld.param.u64 %rd44, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_1];
ld.param.u64 %rd45, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_2];
ld.param.u64 %rd46, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_3];
ld.param.u32 %r64, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_5];
ld.param.u32 %r51, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_6];
ld.param.u32 %r52, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_7];
ld.param.u32 %r56, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_9];
ld.param.u32 %r60, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_11];
ld.param.u32 %r63, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+8];
ld.param.u32 %r62, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12+4];
ld.param.u32 %r61, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_12];
ld.param.u32 %r59, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+8];
ld.param.u32 %r58, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10+4];
ld.param.u32 %r57, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_10];
ld.param.u32 %r55, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+8];
ld.param.u32 %r54, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8+4];
ld.param.u32 %r53, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_8];
ld.param.u32 %r50, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+8];
ld.param.u32 %r49, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4+4];
ld.param.u32 %r48, [_Z24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8__param_4];
mov.u32 %r65, %ctaid.y;
shl.b32 %r66, %r65, 5;
mov.u32 %r67, %tid.x;
add.s32 %r1, %r66, %r67;
add.s32 %r68, %r64, 127;
shr.s32 %r69, %r68, 31;
shr.u32 %r70, %r69, 25;
add.s32 %r71, %r68, %r70;
shr.s32 %r72, %r71, 7;
mov.u32 %r262, %ctaid.x;
mul.lo.s32 %r73, %r72, %r50;
mul.lo.s32 %r74, %r73, %r55;
mul.lo.s32 %r75, %r74, %r59;
mul.lo.s32 %r76, %r75, %r63;
cvt.u64.u32 %rd1, %r76;
mul.wide.u32 %rd2, %r76, %r262;
mov.u32 %r77, %nctaid.x;
cvt.u64.u32 %rd3, %r77;
and.b64 %rd47, %rd2, -4294967296;
setp.eq.s64 %p1, %rd47, 0;
@%p1 bra $L__BB77_2;
div.u64 %rd175, %rd2, %rd3;
bra.uni $L__BB77_3;
$L__BB77_2:
cvt.u32.u64 %r78, %rd3;
cvt.u32.u64 %r79, %rd2;
div.u32 %r80, %r79, %r78;
cvt.u64.u32 %rd175, %r80;
$L__BB77_3:
cvt.u32.u64 %r263, %rd175;
add.s32 %r81, %r262, 1;
cvt.u64.u32 %rd48, %r81;
mul.lo.s64 %rd7, %rd1, %rd48;
and.b64 %rd49, %rd7, -4294967296;
setp.eq.s64 %p2, %rd49, 0;
@%p2 bra $L__BB77_5;
div.u64 %rd176, %rd7, %rd3;
bra.uni $L__BB77_6;
$L__BB77_5:
cvt.u32.u64 %r82, %rd3;
cvt.u32.u64 %r83, %rd7;
div.u32 %r84, %r83, %r82;
cvt.u64.u32 %rd176, %r84;
$L__BB77_6:
cvt.u32.u64 %r85, %rd176;
setp.eq.s32 %p3, %r263, %r85;
mul.hi.u32 %r86, %r263, %r48;
add.s32 %r87, %r86, %r263;
shr.u32 %r10, %r87, %r49;
mul.lo.s32 %r88, %r10, %r50;
setp.eq.s32 %p4, %r88, %r263;
mul.hi.u32 %r89, %r85, %r48;
add.s32 %r90, %r89, %r85;
shr.u32 %r91, %r90, %r49;
setp.eq.s32 %p5, %r10, %r91;
setp.ne.s32 %p6, %r88, %r85;
and.pred %p7, %p5, %p6;
or.pred %p8, %p3, %p4;
or.pred %p9, %p8, %p7;
@%p9 bra $L__BB77_64;
bra.uni $L__BB77_7;
$L__BB77_64:
ret;
$L__BB77_7:
mov.f32 %f161, 0f00000000;
cvta.to.global.u64 %rd53, %rd46;
mov.f32 %f162, %f161;
mov.f32 %f163, %f161;
mov.f32 %f164, %f161;
mov.f32 %f165, %f161;
mov.f32 %f166, %f161;
mov.f32 %f167, %f161;
mov.f32 %f168, %f161;
mov.f32 %f169, %f161;
mov.f32 %f170, %f161;
mov.f32 %f171, %f161;
mov.f32 %f172, %f161;
mov.f32 %f173, %f161;
mov.f32 %f174, %f161;
mov.f32 %f175, %f161;
mov.f32 %f176, %f161;
mov.f32 %f177, %f161;
mov.f32 %f178, %f161;
mov.f32 %f179, %f161;
mov.f32 %f180, %f161;
$L__BB77_8:
add.s32 %r262, %r262, -1;
cvt.s64.s32 %rd50, %r262;
mul.lo.s64 %rd11, %rd50, %rd1;
)PTX"
R"PTX(and.b64 %rd51, %rd11, -4294967296;
setp.eq.s64 %p10, %rd51, 0;
@%p10 bra $L__BB77_10;
div.s64 %rd177, %rd11, %rd3;
bra.uni $L__BB77_11;
$L__BB77_10:
cvt.u32.u64 %r94, %rd11;
div.u32 %r95, %r94, %r77;
cvt.u64.u32 %rd177, %r95;
$L__BB77_11:
cvt.u32.u64 %r20, %rd177;
setp.eq.s32 %p11, %r263, %r20;
mov.u32 %r263, %r20;
@%p11 bra $L__BB77_8;
mad.lo.s32 %r96, %r262, 10240, %r1;
mov.u32 %r97, %tid.y;
shl.b32 %r98, %r97, 7;
add.s32 %r99, %r96, %r98;
mul.wide.s32 %rd54, %r99, 4;
add.s64 %rd55, %rd53, %rd54;
ld.global.nc.f32 %f61, [%rd55];
add.ftz.f32 %f180, %f61, %f180;
ld.global.nc.f32 %f62, [%rd55+2048];
add.ftz.f32 %f179, %f62, %f179;
ld.global.nc.f32 %f63, [%rd55+4096];
add.ftz.f32 %f178, %f63, %f178;
ld.global.nc.f32 %f64, [%rd55+6144];
add.ftz.f32 %f177, %f64, %f177;
ld.global.nc.f32 %f65, [%rd55+8192];
add.ftz.f32 %f176, %f65, %f176;
ld.global.nc.f32 %f66, [%rd55+10240];
add.ftz.f32 %f175, %f66, %f175;
ld.global.nc.f32 %f67, [%rd55+12288];
add.ftz.f32 %f174, %f67, %f174;
ld.global.nc.f32 %f68, [%rd55+14336];
add.ftz.f32 %f173, %f68, %f173;
ld.global.nc.f32 %f69, [%rd55+16384];
add.ftz.f32 %f172, %f69, %f172;
ld.global.nc.f32 %f70, [%rd55+18432];
add.ftz.f32 %f171, %f70, %f171;
ld.global.nc.f32 %f71, [%rd55+20480];
add.ftz.f32 %f170, %f71, %f170;
ld.global.nc.f32 %f72, [%rd55+22528];
add.ftz.f32 %f169, %f72, %f169;
ld.global.nc.f32 %f73, [%rd55+24576];
add.ftz.f32 %f168, %f73, %f168;
ld.global.nc.f32 %f74, [%rd55+26624];
add.ftz.f32 %f167, %f74, %f167;
ld.global.nc.f32 %f75, [%rd55+28672];
add.ftz.f32 %f166, %f75, %f166;
ld.global.nc.f32 %f76, [%rd55+30720];
add.ftz.f32 %f165, %f76, %f165;
ld.global.nc.f32 %f77, [%rd55+32768];
add.ftz.f32 %f164, %f77, %f164;
ld.global.nc.f32 %f78, [%rd55+34816];
add.ftz.f32 %f163, %f78, %f163;
ld.global.nc.f32 %f79, [%rd55+36864];
add.ftz.f32 %f162, %f79, %f162;
ld.global.nc.f32 %f80, [%rd55+38912];
add.ftz.f32 %f161, %f80, %f161;
mul.hi.u32 %r100, %r20, %r48;
add.s32 %r101, %r100, %r20;
shr.u32 %r102, %r101, %r49;
mul.lo.s32 %r103, %r102, %r50;
setp.ne.s32 %p12, %r103, %r20;
setp.ge.u32 %p13, %r102, %r10;
and.pred %p14, %p12, %p13;
mov.u32 %r263, %r20;
@%p14 bra $L__BB77_8;
mul.hi.u32 %r104, %r10, %r61;
add.s32 %r105, %r104, %r10;
shr.u32 %r106, %r105, %r62;
mul.lo.s32 %r107, %r106, %r63;
sub.s32 %r21, %r10, %r107;
mul.hi.u32 %r108, %r106, %r53;
add.s32 %r109, %r106, %r108;
shr.u32 %r110, %r109, %r54;
mul.lo.s32 %r111, %r110, %r55;
sub.s32 %r22, %r106, %r111;
mul.hi.u32 %r112, %r110, %r57;
add.s32 %r113, %r110, %r112;
shr.u32 %r23, %r113, %r58;
mul.lo.s32 %r114, %r23, %r59;
sub.s32 %r24, %r110, %r114;
setp.eq.s64 %p15, %rd43, 0;
@%p15 bra $L__BB77_43;
cvta.to.global.u64 %rd56, %rd44;
mul.wide.s32 %rd57, %r21, 16;
add.s64 %rd58, %rd56, %rd57;
ld.global.nc.u32 %r115, [%rd58+8];
ld.global.nc.u32 %r25, [%rd58+4];
sub.s32 %r26, %r115, %r25;
setp.lt.s32 %p16, %r26, 1;
@%p16 bra $L__BB77_64;
shl.b32 %r27, %r97, 5;
add.s32 %r267, %r27, %r67;
setp.gt.s32 %p17, %r267, 79;
@%p17 bra $L__BB77_22;
max.s32 %r118, %r267, -48;
add.s32 %r119, %r118, 127;
sub.s32 %r121, %r119, %r67;
sub.s32 %r29, %r121, %r27;
shr.u32 %r122, %r29, 7;
add.s32 %r123, %r122, 1;
and.b32 %r266, %r123, 3;
setp.eq.s32 %p18, %r266, 0;
@%p18 bra $L__BB77_19;
shl.b32 %r124, %r267, 2;
mov.u32 %r125, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r264, %r125, %r124;
add.s32 %r127, %r67, %r25;
add.s32 %r128, %r127, %r27;
cvta.to.global.u64 %rd59, %rd43;
mul.wide.s32 %rd60, %r128, 4;
add.s64 %rd178, %rd59, %rd60;
$L__BB77_18:
.pragma "nounroll";
ld.global.nc.u32 %r129, [%rd178];
st.shared.u32 [%r264], %r129;
add.s32 %r267, %r267, 128;
add.s32 %r264, %r264, 512;
add.s64 %rd178, %rd178, 512;
add.s32 %r266, %r266, -1;
setp.ne.s32 %p19, %r266, 0;
@%p19 bra $L__BB77_18;
$L__BB77_19:
setp.lt.u32 %p20, %r29, 384;
@%p20 bra $L__BB77_22;
add.s32 %r269, %r267, -512;
add.s32 %r130, %r267, %r25;
cvta.to.global.u64 %rd61, %rd43;
mul.wide.s32 %rd62, %r130, 4;
add.s64 %rd179, %rd61, %rd62;
shl.b32 %r131, %r267, 2;
mov.u32 %r132, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r133, %r132, %r131;
add.s32 %r268, %r133, 1024;
$L__BB77_21:
ld.global.nc.u32 %r134, [%rd179];
st.shared.u32 [%r268+-1024], %r134;
ld.global.nc.u32 %r135, [%rd179+512];
st.shared.u32 [%r268+-512], %r135;
ld.global.nc.u32 %r136, [%rd179+1024];
st.shared.u32 [%r268], %r136;
ld.global.nc.u32 %r137, [%rd179+1536];
st.shared.u32 [%r268+512], %r137;
add.s64 %rd179, %rd179, 2048;
add.s32 %r268, %r268, 2048;
add.s32 %r269, %r269, 512;
setp.lt.s32 %p21, %r269, -432;
@%p21 bra $L__BB77_21;
$L__BB77_22:
bar.sync 0;
shl.b32 %r138, %r23, 7;
cvt.s64.s32 %rd21, %r138;
setp.ge.s32 %p22, %r97, %r26;
@%p22 bra $L__BB77_64;
shl.b32 %r141, %r97, 2;
mov.u32 %r142, _ZZ24mul_mat_q_stream_k_fixupIL9ggml_type14ELi80ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_E14ids_dst_shared;
add.s32 %r45, %r142, %r141;
ld.shared.u32 %r143, [%r45];
mad.lo.s32 %r144, %r143, %r52, %r1;
cvt.s64.s32 %rd63, %r144;
add.s64 %rd64, %rd63, %rd21;
cvta.to.global.u64 %rd65, %rd45;
shl.b64 %rd66, %rd64, 2;
add.s64 %rd67, %rd65, %rd66;
ld.global.f32 %f81, [%rd67];
add.ftz.f32 %f82, %f180, %f81;
st.global.f32 [%rd67], %f82;
add.s32 %r145, %r97, 4;
setp.ge.s32 %p23, %r145, %r26;
@%p23 bra $L__BB77_64;
ld.shared.u32 %r146, [%r45+16];
mad.lo.s32 %r147, %r146, %r52, %r1;
cvt.s64.s32 %rd68, %r147;
add.s64 %rd69, %rd68, %rd21;
shl.b64 %rd71, %rd69, 2;
add.s64 %rd72, %rd65, %rd71;
ld.global.f32 %f83, [%rd72];
add.ftz.f32 %f84, %f179, %f83;
st.global.f32 [%rd72], %f84;
add.s32 %r149, %r97, 8;
setp.ge.s32 %p24, %r149, %r26;
@%p24 bra $L__BB77_64;
ld.shared.u32 %r150, [%r45+32];
mad.lo.s32 %r151, %r150, %r52, %r1;
cvt.s64.s32 %rd73, %r151;
add.s64 %rd74, %rd73, %rd21;
shl.b64 %rd76, %rd74, 2;
add.s64 %rd77, %rd65, %rd76;
ld.global.f32 %f85, [%rd77];
add.ftz.f32 %f86, %f178, %f85;
st.global.f32 [%rd77], %f86;
add.s32 %r153, %r97, 12;
setp.ge.s32 %p25, %r153, %r26;
@%p25 bra $L__BB77_64;
ld.shared.u32 %r154, [%r45+48];
mad.lo.s32 %r155, %r154, %r52, %r1;
cvt.s64.s32 %rd78, %r155;
add.s64 %rd79, %rd78, %rd21;
shl.b64 %rd81, %rd79, 2;
add.s64 %rd82, %rd65, %rd81;
ld.global.f32 %f87, [%rd82];
add.ftz.f32 %f88, %f177, %f87;
st.global.f32 [%rd82], %f88;
add.s32 %r157, %r97, 16;
setp.ge.s32 %p26, %r157, %r26;
@%p26 bra $L__BB77_64;
ld.shared.u32 %r158, [%r45+64];
mad.lo.s32 %r159, %r158, %r52, %r1;
cvt.s64.s32 %rd83, %r159;
add.s64 %rd84, %rd83, %rd21;
shl.b64 %rd86, %rd84, 2;
add.s64 %rd87, %rd65, %rd86;
ld.global.f32 %f89, [%rd87];
add.ftz.f32 %f90, %f176, %f89;
st.global.f32 [%rd87], %f90;
add.s32 %r161, %r97, 20;
setp.ge.s32 %p27, %r161, %r26;
@%p27 bra $L__BB77_64;
ld.shared.u32 %r162, [%r45+80];
mad.lo.s32 %r163, %r162, %r52, %r1;
cvt.s64.s32 %rd88, %r163;
add.s64 %rd89, %rd88, %rd21;
shl.b64 %rd91, %rd89, 2;
add.s64 %rd92, %rd65, %rd91;
ld.global.f32 %f91, [%rd92];
add.ftz.f32 %f92, %f175, %f91;
st.global.f32 [%rd92], %f92;
add.s32 %r165, %r97, 24;
setp.ge.s32 %p28, %r165, %r26;
@%p28 bra $L__BB77_64;
ld.shared.u32 %r166, [%r45+96];
mad.lo.s32 %r167, %r166, %r52, %r1;
cvt.s64.s32 %rd93, %r167;
add.s64 %rd94, %rd93, %rd21;
shl.b64 %rd96, %rd94, 2;
add.s64 %rd97, %rd65, %rd96;
ld.global.f32 %f93, [%rd97];
add.ftz.f32 %f94, %f174, %f93;
st.global.f32 [%rd97], %f94;
add.s32 %r169, %r97, 28;
setp.ge.s32 %p29, %r169, %r26;
@%p29 bra $L__BB77_64;
ld.shared.u32 %r170, [%r45+112];
mad.lo.s32 %r171, %r170, %r52, %r1;
cvt.s64.s32 %rd98, %r171;
add.s64 %rd99, %rd98, %rd21;
shl.b64 %rd101, %rd99, 2;
add.s64 %rd102, %rd65, %rd101;
ld.global.f32 %f95, [%rd102];
add.ftz.f32 %f96, %f173, %f95;
st.global.f32 [%rd102], %f96;
add.s32 %r173, %r97, 32;
setp.ge.s32 %p30, %r173, %r26;
@%p30 bra $L__BB77_64;
ld.shared.u32 %r174, [%r45+128];
mad.lo.s32 %r175, %r174, %r52, %r1;
cvt.s64.s32 %rd103, %r175;
add.s64 %rd104, %rd103, %rd21;
shl.b64 %rd106, %rd104, 2;
add.s64 %rd107, %rd65, %rd106;
ld.global.f32 %f97, [%rd107];
add.ftz.f32 %f98, %f172, %f97;
st.global.f32 [%rd107], %f98;
add.s32 %r177, %r97, 36;
setp.ge.s32 %p31, %r177, %r26;
@%p31 bra $L__BB77_64;
ld.shared.u32 %r178, [%r45+144];
mad.lo.s32 %r179, %r178, %r52, %r1;
cvt.s64.s32 %rd108, %r179;
add.s64 %rd109, %rd108, %rd21;
shl.b64 %rd111, %rd109, 2;
add.s64 %rd112, %rd65, %rd111;
ld.global.f32 %f99, [%rd112];
add.ftz.f32 %f100, %f171, %f99;
st.global.f32 [%rd112], %f100;
add.s32 %r181, %r97, 40;
setp.ge.s32 %p32, %r181, %r26;
@%p32 bra $L__BB77_64;
ld.shared.u32 %r182, [%r45+160];
mad.lo.s32 %r183, %r182, %r52, %r1;
cvt.s64.s32 %rd113, %r183;
add.s64 %rd114, %rd113, %rd21;
shl.b64 %rd116, %rd114, 2;
add.s64 %rd117, %rd65, %rd116;
ld.global.f32 %f101, [%rd117];
add.ftz.f32 %f102, %f170, %f101;
st.global.f32 [%rd117], %f102;
add.s32 %r185, %r97, 44;
setp.ge.s32 %p33, %r185, %r26;
@%p33 bra $L__BB77_64;
ld.shared.u32 %r186, [%r45+176];
mad.lo.s32 %r187, %r186, %r52, %r1;
cvt.s64.s32 %rd118, %r187;
add.s64 %rd119, %rd118, %rd21;
shl.b64 %rd121, %rd119, 2;
add.s64 %rd122, %rd65, %rd121;
ld.global.f32 %f103, [%rd122];
add.ftz.f32 %f104, %f169, %f103;
st.global.f32 [%rd122], %f104;
add.s32 %r189, %r97, 48;
setp.ge.s32 %p34, %r189, %r26;
@%p34 bra $L__BB77_64;
ld.shared.u32 %r190, [%r45+192];
mad.lo.s32 %r191, %r190, %r52, %r1;
cvt.s64.s32 %rd123, %r191;
add.s64 %rd124, %rd123, %rd21;
shl.b64 %rd126, %rd124, 2;
add.s64 %rd127, %rd65, %rd126;
ld.global.f32 %f105, [%rd127];
add.ftz.f32 %f106, %f168, %f105;
st.global.f32 [%rd127], %f106;
add.s32 %r193, %r97, 52;
setp.ge.s32 %p35, %r193, %r26;
@%p35 bra $L__BB77_64;
ld.shared.u32 %r194, [%r45+208];
mad.lo.s32 %r195, %r194, %r52, %r1;
cvt.s64.s32 %rd128, %r195;
add.s64 %rd129, %rd128, %rd21;
shl.b64 %rd131, %rd129, 2;
add.s64 %rd132, %rd65, %rd131;
ld.global.f32 %f107, [%rd132];
add.ftz.f32 %f108, %f167, %f107;
st.global.f32 [%rd132], %f108;
add.s32 %r197, %r97, 56;
setp.ge.s32 %p36, %r197, %r26;
@%p36 bra $L__BB77_64;
ld.shared.u32 %r198, [%r45+224];
mad.lo.s32 %r199, %r198, %r52, %r1;
cvt.s64.s32 %rd133, %r199;
add.s64 %rd134, %rd133, %rd21;
shl.b64 %rd136, %rd134, 2;
add.s64 %rd137, %rd65, %rd136;
ld.global.f32 %f109, [%rd137];
add.ftz.f32 %f110, %f166, %f109;
st.global.f32 [%rd137], %f110;
add.s32 %r201, %r97, 60;
setp.ge.s32 %p37, %r201, %r26;
@%p37 bra $L__BB77_64;
ld.shared.u32 %r202, [%r45+240];
mad.lo.s32 %r203, %r202, %r52, %r1;
cvt.s64.s32 %rd138, %r203;
add.s64 %rd139, %rd138, %rd21;
shl.b64 %rd141, %rd139, 2;
add.s64 %rd142, %rd65, %rd141;
ld.global.f32 %f111, [%rd142];
add.ftz.f32 %f112, %f165, %f111;
st.global.f32 [%rd142], %f112;
add.s32 %r205, %r97, 64;
setp.ge.s32 %p38, %r205, %r26;
@%p38 bra $L__BB77_64;
ld.shared.u32 %r206, [%r45+256];
mad.lo.s32 %r207, %r206, %r52, %r1;
cvt.s64.s32 %rd143, %r207;
add.s64 %rd144, %rd143, %rd21;
shl.b64 %rd146, %rd144, 2;
add.s64 %rd147, %rd65, %rd146;
ld.global.f32 %f113, [%rd147];
add.ftz.f32 %f114, %f164, %f113;
st.global.f32 [%rd147], %f114;
add.s32 %r209, %r97, 68;
setp.ge.s32 %p39, %r209, %r26;
@%p39 bra $L__BB77_64;
ld.shared.u32 %r210, [%r45+272];
mad.lo.s32 %r211, %r210, %r52, %r1;
cvt.s64.s32 %rd148, %r211;
add.s64 %rd149, %rd148, %rd21;
shl.b64 %rd151, %rd149, 2;
add.s64 %rd152, %rd65, %rd151;
ld.global.f32 %f115, [%rd152];
add.ftz.f32 %f116, %f163, %f115;
st.global.f32 [%rd152], %f116;
add.s32 %r213, %r97, 72;
setp.ge.s32 %p40, %r213, %r26;
@%p40 bra $L__BB77_64;
ld.shared.u32 %r214, [%r45+288];
mad.lo.s32 %r215, %r214, %r52, %r1;
cvt.s64.s32 %rd153, %r215;
add.s64 %rd154, %rd153, %rd21;
shl.b64 %rd156, %rd154, 2;
add.s64 %rd157, %rd65, %rd156;
ld.global.f32 %f117, [%rd157];
add.ftz.f32 %f118, %f162, %f117;
st.global.f32 [%rd157], %f118;
add.s32 %r217, %r97, 76;
setp.ge.s32 %p41, %r217, %r26;
@%p41 bra $L__BB77_64;
ld.shared.u32 %r218, [%r45+304];
mad.lo.s32 %r219, %r218, %r52, %r1;
cvt.s64.s32 %rd158, %r219;
add.s64 %rd159, %rd158, %rd21;
shl.b64 %rd161, %rd159, 2;
add.s64 %rd162, %rd65, %rd161;
ld.global.f32 %f119, [%rd162];
add.ftz.f32 %f120, %f161, %f119;
st.global.f32 [%rd162], %f120;
bra.uni $L__BB77_64;
$L__BB77_43:
mul.wide.s32 %rd163, %r24, %r60;
mul.wide.s32 %rd164, %r22, %r56;
mul.wide.s32 %rd165, %r52, %r21;
mul.lo.s64 %rd166, %rd165, 80;
shl.b32 %r220, %r23, 7;
cvt.s64.s32 %rd167, %r220;
mad.lo.s32 %r47, %r21, -80, %r51;
add.s64 %rd168, %rd164, %rd166;
add.s64 %rd169, %rd168, %rd167;
add.s64 %rd22, %rd169, %rd163;
setp.ge.s32 %p42, %r97, %r47;
@%p42 bra $L__BB77_64;
mad.lo.s32 %r223, %r97, %r52, %r1;
cvt.s64.s32 %rd170, %r223;
add.s64 %rd171, %rd22, %rd170;
cvta.to.global.u64 %rd172, %rd45;
shl.b64 %rd173, %rd171, 2;
add.s64 %rd23, %rd172, %rd173;
ld.global.f32 %f121, [%rd23];
add.ftz.f32 %f122, %f180, %f121;
st.global.f32 [%rd23], %f122;
add.s32 %r224, %r97, 4;
setp.ge.s32 %p43, %r224, %r47;
@%p43 bra $L__BB77_64;
shl.b32 %r225, %r52, 2;
mul.wide.s32 %rd24, %r225, 4;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f123, [%rd25];
add.ftz.f32 %f124, %f179, %f123;
st.global.f32 [%rd25], %f124;
add.s32 %r227, %r97, 8;
setp.ge.s32 %p44, %r227, %r47;
@%p44 bra $L__BB77_64;
add.s64 %rd26, %rd25, %rd24;
ld.global.f32 %f125, [%rd26];
add.ftz.f32 %f126, %f178, %f125;
st.global.f32 [%rd26], %f126;
add.s32 %r229, %r97, 12;
setp.ge.s32 %p45, %r229, %r47;
@%p45 bra $L__BB77_64;
add.s64 %rd27, %rd26, %rd24;
ld.global.f32 %f127, [%rd27];
add.ftz.f32 %f128, %f177, %f127;
st.global.f32 [%rd27], %f128;
add.s32 %r231, %r97, 16;
setp.ge.s32 %p46, %r231, %r47;
@%p46 bra $L__BB77_64;
add.s64 %rd28, %rd27, %rd24;
ld.global.f32 %f129, [%rd28];
add.ftz.f32 %f130, %f176, %f129;
st.global.f32 [%rd28], %f130;
add.s32 %r233, %r97, 20;
setp.ge.s32 %p47, %r233, %r47;
@%p47 bra $L__BB77_64;
add.s64 %rd29, %rd28, %rd24;
ld.global.f32 %f131, [%rd29];
add.ftz.f32 %f132, %f175, %f131;
st.global.f32 [%rd29], %f132;
add.s32 %r235, %r97, 24;
setp.ge.s32 %p48, %r235, %r47;
@%p48 bra $L__BB77_64;
add.s64 %rd30, %rd29, %rd24;
ld.global.f32 %f133, [%rd30];
add.ftz.f32 %f134, %f174, %f133;
st.global.f32 [%rd30], %f134;
add.s32 %r237, %r97, 28;
setp.ge.s32 %p49, %r237, %r47;
@%p49 bra $L__BB77_64;
add.s64 %rd31, %rd30, %rd24;
ld.global.f32 %f135, [%rd31];
add.ftz.f32 %f136, %f173, %f135;
st.global.f32 [%rd31], %f136;
add.s32 %r239, %r97, 32;
setp.ge.s32 %p50, %r239, %r47;
@%p50 bra $L__BB77_64;
add.s64 %rd32, %rd31, %rd24;
ld.global.f32 %f137, [%rd32];
add.ftz.f32 %f138, %f172, %f137;
st.global.f32 [%rd32], %f138;
add.s32 %r241, %r97, 36;
setp.ge.s32 %p51, %r241, %r47;
@%p51 bra $L__BB77_64;
add.s64 %rd33, %rd32, %rd24;
ld.global.f32 %f139, [%rd33];
add.ftz.f32 %f140, %f171, %f139;
st.global.f32 [%rd33], %f140;
add.s32 %r243, %r97, 40;
setp.ge.s32 %p52, %r243, %r47;
@%p52 bra $L__BB77_64;
add.s64 %rd34, %rd33, %rd24;
ld.global.f32 %f141, [%rd34];
add.ftz.f32 %f142, %f170, %f141;
st.global.f32 [%rd34], %f142;
add.s32 %r245, %r97, 44;
setp.ge.s32 %p53, %r245, %r47;
@%p53 bra $L__BB77_64;
add.s64 %rd35, %rd34, %rd24;
ld.global.f32 %f143, [%rd35];
add.ftz.f32 %f144, %f169, %f143;
st.global.f32 [%rd35], %f144;
add.s32 %r247, %r97, 48;
setp.ge.s32 %p54, %r247, %r47;
@%p54 bra $L__BB77_64;
add.s64 %rd36, %rd35, %rd24;
ld.global.f32 %f145, [%rd36];
add.ftz.f32 %f146, %f168, %f145;
st.global.f32 [%rd36], %f146;
add.s32 %r249, %r97, 52;
setp.ge.s32 %p55, %r249, %r47;
@%p55 bra $L__BB77_64;
add.s64 %rd37, %rd36, %rd24;
ld.global.f32 %f147, [%rd37];
add.ftz.f32 %f148, %f167, %f147;
st.global.f32 [%rd37], %f148;
add.s32 %r251, %r97, 56;
setp.ge.s32 %p56, %r251, %r47;
@%p56 bra $L__BB77_64;
add.s64 %rd38, %rd37, %rd24;
ld.global.f32 %f149, [%rd38];
add.ftz.f32 %f150, %f166, %f149;
st.global.f32 [%rd38], %f150;
add.s32 %r253, %r97, 60;
setp.ge.s32 %p57, %r253, %r47;
@%p57 bra $L__BB77_64;
add.s64 %rd39, %rd38, %rd24;
ld.global.f32 %f151, [%rd39];
add.ftz.f32 %f152, %f165, %f151;
st.global.f32 [%rd39], %f152;
add.s32 %r255, %r97, 64;
setp.ge.s32 %p58, %r255, %r47;
@%p58 bra $L__BB77_64;
add.s64 %rd40, %rd39, %rd24;
ld.global.f32 %f153, [%rd40];
add.ftz.f32 %f154, %f164, %f153;
st.global.f32 [%rd40], %f154;
add.s32 %r257, %r97, 68;
setp.ge.s32 %p59, %r257, %r47;
@%p59 bra $L__BB77_64;
add.s64 %rd41, %rd40, %rd24;
ld.global.f32 %f155, [%rd41];
add.ftz.f32 %f156, %f163, %f155;
st.global.f32 [%rd41], %f156;
add.s32 %r259, %r97, 72;
setp.ge.s32 %p60, %r259, %r47;
@%p60 bra $L__BB77_64;
add.s64 %rd42, %rd41, %rd24;
ld.global.f32 %f157, [%rd42];
add.ftz.f32 %f158, %f162, %f157;
st.global.f32 [%rd42], %f158;
add.s32 %r261, %r97, 76;
setp.ge.s32 %p61, %r261, %r47;
@%p61 bra $L__BB77_64;
add.s64 %rd174, %rd42, %rd24;
ld.global.f32 %f159, [%rd174];
add.ftz.f32 %f160, %f161, %f159;
st.global.f32 [%rd174], %f160;
bra.uni $L__BB77_64;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<147>;
.reg .b32 %r<110>;
.reg .b64 %rd<46>;
ld.param.u64 %rd17, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd18, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r38, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r39, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r40, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
cvta.to.global.u64 %rd1, %rd18;
mov.u32 %r41, %ctaid.z;
mov.u32 %r1, %ctaid.y;
add.s32 %r2, %r1, %r41;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r4, %r31;
shl.b32 %r42, %r29, 3;
cvt.s64.s32 %rd2, %r42;
mul.hi.u32 %r43, %r4, %r40;
add.s32 %r44, %r43, %r4;
shr.u32 %r6, %r44, %r39;
mul.lo.s32 %r45, %r6, %r38;
sub.s32 %r46, %r4, %r45;
mul.hi.u32 %r47, %r46, %r37;
add.s32 %r48, %r46, %r47;
shr.u32 %r7, %r48, %r36;
mul.lo.s32 %r49, %r7, %r35;
sub.s32 %r50, %r46, %r49;
mul.hi.u32 %r51, %r50, %r34;
add.s32 %r52, %r50, %r51;
shr.u32 %r53, %r52, %r33;
mul.lo.s32 %r54, %r53, %r32;
sub.s32 %r8, %r50, %r54;
shl.b32 %r55, %r8, 1;
add.s32 %r56, %r55, %r1;
setp.ge.s32 %p1, %r56, %r27;
add.s32 %r9, %r53, %r41;
setp.ge.s32 %p2, %r9, %r30;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB23_31;
add.s32 %r57, %r5, %r31;
cvta.to.global.u64 %rd19, %rd17;
shl.b32 %r58, %r28, 8;
mad.lo.s32 %r59, %r6, %r27, %r1;
mad.lo.s32 %r60, %r7, %r30, %r9;
mad.lo.s32 %r61, %r59, %r28, %r60;
shl.b32 %r62, %r61, 7;
mad.lo.s32 %r63, %r58, %r8, %r3;
add.s32 %r64, %r63, %r62;
mul.wide.s32 %rd20, %r64, 4;
add.s64 %rd3, %rd19, %rd20;
ld.global.f32 %f144, [%rd3];
shl.b32 %r65, %r57, 1;
add.s32 %r66, %r2, %r65;
add.s32 %r67, %r66, -2;
mul.wide.s32 %rd21, %r67, 8;
add.s64 %rd22, %rd1, %rd21;
ld.global.nc.v2.f32 {%f134, %f145}, [%rd22];
add.s32 %r106, %r57, -2;
setp.lt.s32 %p4, %r106, %r5;
@%p4 bra $L__BB23_28;
not.b32 %r68, %r5;
add.s32 %r69, %r4, 1;
mov.u32 %r70, 1;
mul.lo.s32 %r11, %r69, %r31;
sub.s32 %r71, %r70, %r11;
max.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, %r11;
and.b32 %r105, %r73, 3;
setp.eq.s32 %p5, %r105, 0;
@%p5 bra $L__BB23_9;
shl.b32 %r74, %r11, 1;
add.s32 %r75, %r2, %r74;
shl.b32 %r76, %r29, 1;
add.s32 %r77, %r75, %r76;
add.s32 %r78, %r77, -4;
mul.wide.s32 %rd23, %r78, 8;
add.s64 %rd43, %rd1, %rd23;
shl.b32 %r79, %r11, 8;
add.s32 %r80, %r3, %r79;
shl.b32 %r81, %r2, 7;
add.s32 %r82, %r80, %r81;
add.s32 %r83, %r82, -512;
mul.wide.s32 %rd24, %r83, 4;
shl.b64 %rd25, %rd2, 2;
add.s64 %rd26, %rd25, %rd24;
add.s64 %rd42, %rd1, %rd26;
mov.f32 %f124, %f134;
$L__BB23_4:
.pragma "nounroll";
ld.global.nc.f32 %f7, [%rd42];
ld.global.nc.v2.f32 {%f83, %f84}, [%rd43];
max.ftz.f32 %f134, %f124, %f83;
sub.ftz.f32 %f11, %f124, %f134;
sub.ftz.f32 %f12, %f83, %f134;
setp.ltu.ftz.f32 %p6, %f11, 0fC1A00000;
mov.f32 %f127, 0f00000000;
mov.f32 %f126, %f127;
@%p6 bra $L__BB23_6;
mul.ftz.f32 %f85, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f126, %f85;
$L__BB23_6:
setp.ltu.ftz.f32 %p7, %f12, 0fC1A00000;
@%p7 bra $L__BB23_8;
mul.ftz.f32 %f87, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f127, %f87;
$L__BB23_8:
mul.ftz.f32 %f88, %f7, %f127;
fma.rn.ftz.f32 %f144, %f144, %f126, %f88;
mul.ftz.f32 %f89, %f84, %f127;
fma.rn.ftz.f32 %f145, %f145, %f126, %f89;
add.s32 %r106, %r106, -1;
add.s64 %rd43, %rd43, -16;
add.s64 %rd42, %rd42, -1024;
add.s32 %r105, %r105, -1;
setp.ne.s32 %p8, %r105, 0;
mov.f32 %f124, %f134;
@%p8 bra $L__BB23_4;
$L__BB23_9:
add.s32 %r93, %r73, -1;
setp.lt.u32 %p9, %r93, 3;
@%p9 bra $L__BB23_28;
add.s32 %r109, %r106, 1;
add.s32 %r94, %r106, %r29;
shl.b32 %r95, %r94, 1;
add.s32 %r99, %r2, %r95;
shl.b32 %r101, %r106, 8;
add.s32 %r102, %r3, %r101;
shl.b32 %r103, %r2, 7;
add.s32 %r108, %r102, %r103;
mul.wide.s32 %rd27, %r108, 4;
shl.b64 %rd28, %rd2, 2;
add.s64 %rd29, %rd28, %rd27;
add.s64 %rd45, %rd1, %rd29;
add.s32 %r107, %r99, -2;
mul.wide.s32 %rd30, %r99, 8;
add.s64 %rd44, %rd1, %rd30;
$L__BB23_11:
ld.global.nc.f32 %f27, [%rd45];
ld.global.nc.v2.f32 {%f91, %f92}, [%rd44];
max.ftz.f32 %f30, %f134, %f91;
sub.ftz.f32 %f31, %f134, %f30;
sub.ftz.f32 %f32, %f91, %f30;
setp.ltu.ftz.f32 %p10, %f31, 0fC1A00000;
mov.f32 %f137, 0f00000000;
mov.f32 %f136, %f137;
@%p10 bra $L__BB23_13;
mul.ftz.f32 %f93, %f31, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f136, %f93;
$L__BB23_13:
setp.ltu.ftz.f32 %p11, %f32, 0fC1A00000;
@%p11 bra $L__BB23_15;
mul.ftz.f32 %f95, %f32, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f137, %f95;
$L__BB23_15:
mul.ftz.f32 %f97, %f27, %f137;
fma.rn.ftz.f32 %f37, %f144, %f136, %f97;
mul.ftz.f32 %f98, %f92, %f137;
fma.rn.ftz.f32 %f38, %f145, %f136, %f98;
cvt.s64.s32 %rd31, %r108;
add.s64 %rd32, %rd31, %rd2;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd14, %rd1, %rd33;
ld.global.nc.f32 %f39, [%rd14+-1024];
mul.wide.s32 %rd34, %r107, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f99, %f100}, [%rd35];
max.ftz.f32 %f42, %f30, %f99;
sub.ftz.f32 %f43, %f30, %f42;
sub.ftz.f32 %f44, %f99, %f42;
setp.ltu.ftz.f32 %p12, %f43, 0fC1A00000;
mov.f32 %f139, 0f00000000;
mov.f32 %f138, %f139;
@%p12 bra $L__BB23_17;
mul.ftz.f32 %f101, %f43, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f138, %f101;
$L__BB23_17:
setp.ltu.ftz.f32 %p13, %f44, 0fC1A00000;
@%p13 bra $L__BB23_19;
mul.ftz.f32 %f103, %f44, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f139, %f103;
$L__BB23_19:
mul.ftz.f32 %f105, %f39, %f139;
fma.rn.ftz.f32 %f49, %f37, %f138, %f105;
mul.ftz.f32 %f106, %f100, %f139;
fma.rn.ftz.f32 %f50, %f38, %f138, %f106;
ld.global.nc.f32 %f51, [%rd14+-2048];
ld.global.nc.v2.f32 {%f107, %f108}, [%rd35+-16];
max.ftz.f32 %f54, %f42, %f107;
sub.ftz.f32 %f55, %f42, %f54;
sub.ftz.f32 %f56, %f107, %f54;
setp.ltu.ftz.f32 %p14, %f55, 0fC1A00000;
mov.f32 %f141, 0f00000000;
mov.f32 %f140, %f141;
@%p14 bra $L__BB23_21;
mul.ftz.f32 %f109, %f55, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f140, %f109;
$L__BB23_21:
setp.ltu.ftz.f32 %p15, %f56, 0fC1A00000;
@%p15 bra $L__BB23_23;
mul.ftz.f32 %f111, %f56, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f111;
$L__BB23_23:
mul.ftz.f32 %f113, %f51, %f141;
fma.rn.ftz.f32 %f61, %f49, %f140, %f113;
mul.ftz.f32 %f114, %f108, %f141;
fma.rn.ftz.f32 %f62, %f50, %f140, %f114;
ld.global.nc.f32 %f63, [%rd14+-3072];
ld.global.nc.v2.f32 {%f115, %f116}, [%rd35+-32];
max.ftz.f32 %f134, %f54, %f115;
sub.ftz.f32 %f67, %f54, %f134;
sub.ftz.f32 %f68, %f115, %f134;
setp.ltu.ftz.f32 %p16, %f67, 0fC1A00000;
mov.f32 %f143, 0f00000000;
mov.f32 %f142, %f143;
@%p16 bra $L__BB23_25;
mul.ftz.f32 %f117, %f67, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f117;
$L__BB23_25:
setp.ltu.ftz.f32 %p17, %f68, 0fC1A00000;
@%p17 bra $L__BB23_27;
mul.ftz.f32 %f119, %f68, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f119;
$L__BB23_27:
mul.ftz.f32 %f120, %f63, %f143;
fma.rn.ftz.f32 %f144, %f61, %f142, %f120;
mul.ftz.f32 %f121, %f116, %f143;
fma.rn.ftz.f32 %f145, %f62, %f142, %f121;
add.s32 %r108, %r108, -1024;
add.s64 %rd45, %rd45, -4096;
add.s32 %r107, %r107, -8;
add.s64 %rd44, %rd44, -64;
add.s32 %r109, %r109, -4;
setp.gt.s32 %p18, %r109, %r5;
@%p18 bra $L__BB23_11;
$L__BB23_28:
setp.eq.ftz.f32 %p19, %f145, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.ftz.f32 %p20, %f144, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB23_30;
div.approx.ftz.f32 %f146, %f144, %f145;
$L__BB23_30:
st.global.f32 [%rd3], %f146;
$L__BB23_31:
ret;
}

.entry _Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi(
.param .u64 _Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_0,
.param .u64 _Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_1,
.param .u64 _Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_2,
.param .u32 _Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_3
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<19>;
.reg .f32 %f<109>;
.reg .b32 %r<115>;
.reg .b64 %rd<48>;
ld.param.u64 %rd18, [_Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_0];
ld.param.u64 %rd16, [_Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_1];
ld.param.u64 %rd17, [_Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_2];
ld.param.u32 %r51, [_Z26flash_attn_combine_resultsILi256EEvPKfPK6float2Pfi_param_3];
cvta.to.global.u64 %rd1, %rd18;
mov.u32 %r52, %ctaid.z;
mov.u32 %r53, %nctaid.x;
mov.u32 %r54, %ctaid.x;
mad.lo.s32 %r55, %r52, %r53, %r54;
mov.u32 %r56, %nctaid.y;
mov.u32 %r57, %ctaid.y;
mad.lo.s32 %r1, %r55, %r56, %r57;
mul.lo.s32 %r2, %r1, %r51;
shl.b32 %r58, %r2, 8;
cvt.s64.s32 %rd2, %r58;
mov.u32 %r59, %tid.x;
shl.b32 %r60, %r51, 1;
setp.ge.s32 %p1, %r59, %r60;
@%p1 bra $L__BB30_7;
cvt.s64.s32 %rd3, %r2;
not.b32 %r61, %r59;
add.s32 %r63, %r60, %r61;
shr.u32 %r64, %r63, 8;
add.s32 %r65, %r64, 1;
and.b32 %r98, %r65, 3;
setp.eq.s32 %p2, %r98, 0;
mov.u32 %r99, %r59;
@%p2 bra $L__BB30_4;
mov.u32 %r99, %tid.x;
shl.b32 %r66, %r99, 2;
mov.u32 %r67, meta;
add.s32 %r96, %r67, %r66;
cvta.to.global.u64 %rd19, %rd16;
shl.b64 %rd20, %rd3, 3;
add.s64 %rd21, %rd19, %rd20;
mul.wide.s32 %rd22, %r99, 4;
add.s64 %rd44, %rd21, %rd22;
$L__BB30_3:
.pragma "nounroll";
ld.global.nc.f32 %f25, [%rd44];
st.shared.f32 [%r96], %f25;
add.s32 %r99, %r99, 256;
add.s32 %r96, %r96, 1024;
add.s64 %rd44, %rd44, 1024;
add.s32 %r98, %r98, -1;
setp.ne.s32 %p3, %r98, 0;
@%p3 bra $L__BB30_3;
$L__BB30_4:
setp.lt.u32 %p4, %r63, 768;
@%p4 bra $L__BB30_7;
shl.b32 %r72, %r99, 2;
mov.u32 %r73, meta;
add.s32 %r74, %r73, %r72;
add.s32 %r100, %r74, 2048;
cvta.to.global.u64 %rd23, %rd16;
shl.b64 %rd24, %rd3, 3;
add.s64 %rd25, %rd23, %rd24;
mul.wide.s32 %rd26, %r99, 4;
add.s64 %rd27, %rd25, %rd26;
add.s64 %rd45, %rd27, 2048;
$L__BB30_6:
ld.global.nc.f32 %f26, [%rd45+-2048];
st.shared.f32 [%r100+-2048], %f26;
ld.global.nc.f32 %f27, [%rd45+-1024];
st.shared.f32 [%r100+-1024], %f27;
ld.global.nc.f32 %f28, [%rd45];
st.shared.f32 [%r100], %f28;
ld.global.nc.f32 %f29, [%rd45+1024];
st.shared.f32 [%r100+1024], %f29;
add.s32 %r100, %r100, 4096;
add.s64 %rd45, %rd45, 4096;
add.s32 %r99, %r99, 1024;
setp.lt.s32 %p5, %r99, %r60;
@%p5 bra $L__BB30_6;
$L__BB30_7:
bar.sync 0;
ld.shared.f32 %f97, [meta];
setp.lt.s32 %p6, %r51, 2;
@%p6 bra $L__BB30_14;
add.s32 %r76, %r51, -1;
and.b32 %r107, %r76, 3;
add.s32 %r77, %r51, -2;
setp.lt.u32 %p7, %r77, 3;
mov.u32 %r105, 1;
@%p7 bra $L__BB30_11;
sub.s32 %r102, %r51, %r107;
mov.u32 %r105, 1;
mov.u32 %r103, meta;
$L__BB30_10:
ld.shared.f32 %f31, [%r103+8];
max.ftz.f32 %f32, %f97, %f31;
ld.shared.f32 %f33, [%r103+16];
max.ftz.f32 %f34, %f32, %f33;
ld.shared.f32 %f35, [%r103+24];
max.ftz.f32 %f36, %f34, %f35;
add.s32 %r26, %r103, 32;
ld.shared.f32 %f37, [%r103+32];
max.ftz.f32 %f97, %f36, %f37;
add.s32 %r105, %r105, 4;
add.s32 %r102, %r102, -4;
setp.ne.s32 %p8, %r102, 1;
mov.u32 %r103, %r26;
@%p8 bra $L__BB30_10;
$L__BB30_11:
setp.eq.s32 %p9, %r107, 0;
@%p9 bra $L__BB30_14;
shl.b32 %r80, %r105, 3;
mov.u32 %r81, meta;
add.s32 %r106, %r81, %r80;
$L__BB30_13:
.pragma "nounroll";
ld.shared.f32 %f38, [%r106];
max.ftz.f32 %f97, %f97, %f38;
add.s32 %r106, %r106, 8;
add.s32 %r107, %r107, -1;
setp.ne.s32 %p10, %r107, 0;
@%p10 bra $L__BB30_13;
$L__BB30_14:
setp.lt.s32 %p11, %r51, 1;
mov.f32 %f108, 0f00000000;
mov.f32 %f106, %f108;
mov.f32 %f107, %f108;
@%p11 bra $L__BB30_21;
add.s32 %r83, %r51, -1;
and.b32 %r114, %r51, 3;
setp.lt.u32 %p12, %r83, 3;
mov.f32 %f107, 0f00000000;
mov.u32 %r112, 0;
mov.f32 %f106, %f107;
@%p12 bra $L__BB30_18;
sub.s32 %r111, %r51, %r114;
add.s32 %r87, %r59, 512;
cvt.s64.s32 %rd28, %r87;
add.s64 %rd29, %rd2, %rd28;
shl.b64 %rd30, %rd29, 2;
add.s64 %rd46, %rd1, %rd30;
add.s32 %r109, %r59, 768;
mov.f32 %f107, 0f00000000;
mov.u32 %r112, 0;
mov.u32 %r108, meta;
$L__BB30_17:
ld.shared.v4.f32 {%f46, %f47, %f48, %f49}, [%r108];
sub.ftz.f32 %f54, %f46, %f97;
mul.ftz.f32 %f55, %f54, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f56, %f55;
add.s32 %r88, %r109, -768;
cvt.s64.s32 %rd31, %r88;
add.s64 %rd32, %rd31, %rd2;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd34, %rd1, %rd33;
ld.global.nc.f32 %f57, [%rd34];
fma.rn.ftz.f32 %f58, %f56, %f57, %f106;
fma.rn.ftz.f32 %f59, %f56, %f47, %f107;
sub.ftz.f32 %f60, %f48, %f97;
mul.ftz.f32 %f61, %f60, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f62, %f61;
ld.global.nc.f32 %f63, [%rd34+1024];
fma.rn.ftz.f32 %f64, %f62, %f63, %f58;
fma.rn.ftz.f32 %f65, %f62, %f49, %f59;
ld.shared.v4.f32 {%f66, %f67, %f68, %f69}, [%r108+16];
sub.ftz.f32 %f74, %f66, %f97;
mul.ftz.f32 %f75, %f74, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f76, %f75;
ld.global.nc.f32 %f77, [%rd46];
fma.rn.ftz.f32 %f78, %f76, %f77, %f64;
fma.rn.ftz.f32 %f79, %f76, %f67, %f65;
sub.ftz.f32 %f80, %f68, %f97;
mul.ftz.f32 %f81, %f80, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f82, %f81;
ld.global.nc.f32 %f83, [%rd34+3072];
fma.rn.ftz.f32 %f106, %f82, %f83, %f78;
fma.rn.ftz.f32 %f107, %f82, %f69, %f79;
add.s32 %r112, %r112, 4;
add.s64 %rd46, %rd46, 4096;
add.s32 %r109, %r109, 1024;
add.s32 %r108, %r108, 32;
add.s32 %r111, %r111, -4;
setp.ne.s32 %p13, %r111, 0;
@%p13 bra $L__BB30_17;
$L__BB30_18:
setp.eq.s32 %p14, %r114, 0;
@%p14 bra $L__BB30_21;
shl.b32 %r89, %r112, 8;
add.s32 %r91, %r59, %r89;
cvt.s64.s32 %rd35, %r91;
add.s64 %rd36, %rd2, %rd35;
shl.b64 %rd37, %rd36, 2;
add.s64 %rd47, %rd1, %rd37;
shl.b32 %r92, %r112, 3;
mov.u32 %r93, meta;
add.s32 %r113, %r93, %r92;
$L__BB30_20:
.pragma "nounroll";
ld.shared.v2.f32 {%f84, %f85}, [%r113];
sub.ftz.f32 %f88, %f84, %f97;
mul.ftz.f32 %f89, %f88, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f90, %f89;
ld.global.nc.f32 %f91, [%rd47];
fma.rn.ftz.f32 %f106, %f90, %f91, %f106;
fma.rn.ftz.f32 %f107, %f90, %f85, %f107;
add.s64 %rd47, %rd47, 1024;
add.s32 %r113, %r113, 8;
add.s32 %r114, %r114, -1;
setp.ne.s32 %p15, %r114, 0;
@%p15 bra $L__BB30_20;
$L__BB30_21:
setp.eq.ftz.f32 %p16, %f107, 0f00000000;
setp.eq.ftz.f32 %p17, %f106, 0f00000000;
and.pred %p18, %p17, %p16;
@%p18 bra $L__BB30_23;
div.approx.ftz.f32 %f108, %f106, %f107;
$L__BB30_23:
cvt.s64.s32 %rd38, %r59;
shl.b32 %r95, %r1, 8;
cvt.s64.s32 %rd39, %r95;
add.s64 %rd40, %rd39, %rd38;
cvta.to.global.u64 %rd41, %rd17;
shl.b64 %rd42, %rd40, 2;
add.s64 %rd43, %rd41, %rd42;
st.global.f32 [%rd43], %f108;
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<147>;
.reg .b32 %r<112>;
.reg .b64 %rd<46>;
ld.param.u64 %rd18, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd19, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r38, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r39, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r40, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r41, %ctaid.z;
mov.u32 %r1, %ctaid.y;
add.s32 %r2, %r1, %r41;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r4, %r31;
shl.b32 %r42, %r29, 3;
cvt.s64.s32 %rd2, %r42;
mul.hi.u32 %r43, %r4, %r40;
add.s32 %r44, %r43, %r4;
shr.u32 %r6, %r44, %r39;
mul.lo.s32 %r45, %r6, %r38;
sub.s32 %r46, %r4, %r45;
mul.hi.u32 %r47, %r46, %r37;
add.s32 %r48, %r46, %r47;
shr.u32 %r7, %r48, %r36;
mul.lo.s32 %r49, %r7, %r35;
sub.s32 %r50, %r46, %r49;
mul.hi.u32 %r51, %r50, %r34;
add.s32 %r52, %r50, %r51;
shr.u32 %r53, %r52, %r33;
mul.lo.s32 %r54, %r53, %r32;
sub.s32 %r8, %r50, %r54;
shl.b32 %r55, %r8, 1;
add.s32 %r56, %r55, %r1;
setp.ge.s32 %p1, %r56, %r27;
add.s32 %r9, %r53, %r41;
setp.ge.s32 %p2, %r9, %r30;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB33_31;
add.s32 %r57, %r5, %r31;
cvta.to.global.u64 %rd20, %rd18;
shl.b32 %r58, %r28, 9;
mad.lo.s32 %r59, %r6, %r27, %r1;
mad.lo.s32 %r60, %r7, %r30, %r9;
mad.lo.s32 %r61, %r59, %r28, %r60;
shl.b32 %r62, %r61, 8;
mad.lo.s32 %r63, %r58, %r8, %r3;
add.s32 %r64, %r63, %r62;
mul.wide.s32 %rd21, %r64, 4;
add.s64 %rd3, %rd20, %rd21;
ld.global.f32 %f144, [%rd3];
shl.b32 %r65, %r57, 1;
add.s32 %r66, %r2, %r65;
add.s32 %r67, %r66, -2;
mul.wide.s32 %rd22, %r67, 8;
add.s64 %rd23, %rd1, %rd22;
ld.global.nc.v2.f32 {%f134, %f145}, [%rd23];
add.s32 %r108, %r57, -2;
setp.lt.s32 %p4, %r108, %r5;
@%p4 bra $L__BB33_28;
not.b32 %r68, %r5;
add.s32 %r69, %r4, 1;
mov.u32 %r70, 1;
mul.lo.s32 %r11, %r69, %r31;
sub.s32 %r71, %r70, %r11;
max.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, %r11;
and.b32 %r107, %r73, 3;
setp.eq.s32 %p5, %r107, 0;
@%p5 bra $L__BB33_9;
shl.b32 %r74, %r11, 1;
add.s32 %r75, %r2, %r74;
shl.b32 %r76, %r29, 1;
add.s32 %r77, %r75, %r76;
add.s32 %r78, %r77, -4;
mul.wide.s32 %rd24, %r78, 8;
add.s64 %rd43, %rd1, %rd24;
shl.b32 %r79, %r11, 9;
add.s32 %r80, %r3, %r79;
shl.b32 %r81, %r2, 8;
add.s32 %r82, %r80, %r81;
add.s32 %r83, %r82, -1024;
mul.wide.s32 %rd25, %r83, 4;
shl.b64 %rd26, %rd2, 2;
add.s64 %rd27, %rd26, %rd25;
add.s64 %rd42, %rd1, %rd27;
mov.f32 %f124, %f134;
$L__BB33_4:
.pragma "nounroll";
ld.global.nc.f32 %f7, [%rd42];
ld.global.nc.v2.f32 {%f83, %f84}, [%rd43];
max.ftz.f32 %f134, %f124, %f83;
sub.ftz.f32 %f11, %f124, %f134;
sub.ftz.f32 %f12, %f83, %f134;
setp.ltu.ftz.f32 %p6, %f11, 0fC1A00000;
mov.f32 %f127, 0f00000000;
mov.f32 %f126, %f127;
@%p6 bra $L__BB33_6;
mul.ftz.f32 %f85, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f126, %f85;
$L__BB33_6:
setp.ltu.ftz.f32 %p7, %f12, 0fC1A00000;
@%p7 bra $L__BB33_8;
mul.ftz.f32 %f87, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f127, %f87;
$L__BB33_8:
mul.ftz.f32 %f88, %f7, %f127;
fma.rn.ftz.f32 %f144, %f144, %f126, %f88;
mul.ftz.f32 %f89, %f84, %f127;
fma.rn.ftz.f32 %f145, %f145, %f126, %f89;
add.s32 %r108, %r108, -1;
add.s64 %rd43, %rd43, -16;
add.s64 %rd42, %rd42, -2048;
add.s32 %r107, %r107, -1;
setp.ne.s32 %p8, %r107, 0;
mov.f32 %f124, %f134;
@%p8 bra $L__BB33_4;
$L__BB33_9:
add.s32 %r93, %r73, -1;
setp.lt.u32 %p9, %r93, 3;
@%p9 bra $L__BB33_28;
add.s32 %r111, %r108, 1;
add.s32 %r94, %r108, %r29;
shl.b32 %r95, %r94, 1;
add.s32 %r99, %r2, %r95;
shl.b32 %r101, %r108, 9;
add.s32 %r102, %r3, %r101;
shl.b32 %r103, %r2, 8;
add.s32 %r110, %r102, %r103;
mul.wide.s32 %rd28, %r110, 4;
shl.b64 %rd29, %rd2, 2;
add.s64 %rd30, %rd29, %rd28;
add.s64 %rd45, %rd1, %rd30;
add.s32 %r109, %r99, -2;
mul.wide.s32 %rd31, %r99, 8;
add.s64 %rd44, %rd1, %rd31;
$L__BB33_11:
ld.global.nc.f32 %f27, [%rd45];
ld.global.nc.v2.f32 {%f91, %f92}, [%rd44];
max.ftz.f32 %f30, %f134, %f91;
sub.ftz.f32 %f31, %f134, %f30;
sub.ftz.f32 %f32, %f91, %f30;
setp.ltu.ftz.f32 %p10, %f31, 0fC1A00000;
mov.f32 %f137, 0f00000000;
mov.f32 %f136, %f137;
@%p10 bra $L__BB33_13;
mul.ftz.f32 %f93, %f31, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f136, %f93;
$L__BB33_13:
setp.ltu.ftz.f32 %p11, %f32, 0fC1A00000;
@%p11 bra $L__BB33_15;
mul.ftz.f32 %f95, %f32, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f137, %f95;
$L__BB33_15:
mul.ftz.f32 %f97, %f27, %f137;
fma.rn.ftz.f32 %f37, %f144, %f136, %f97;
mul.ftz.f32 %f98, %f92, %f137;
fma.rn.ftz.f32 %f38, %f145, %f136, %f98;
cvt.s64.s32 %rd32, %r110;
add.s64 %rd33, %rd32, %rd2;
shl.b64 %rd34, %rd33, 2;
add.s64 %rd15, %rd1, %rd34;
ld.global.nc.f32 %f39, [%rd15+-2048];
mul.wide.s32 %rd35, %r109, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f99, %f100}, [%rd36];
max.ftz.f32 %f42, %f30, %f99;
sub.ftz.f32 %f43, %f30, %f42;
sub.ftz.f32 %f44, %f99, %f42;
setp.ltu.ftz.f32 %p12, %f43, 0fC1A00000;
mov.f32 %f139, 0f00000000;
mov.f32 %f138, %f139;
@%p12 bra $L__BB33_17;
mul.ftz.f32 %f101, %f43, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f138, %f101;
$L__BB33_17:
setp.ltu.ftz.f32 %p13, %f44, 0fC1A00000;
@%p13 bra $L__BB33_19;
mul.ftz.f32 %f103, %f44, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f139, %f103;
$L__BB33_19:
mul.ftz.f32 %f105, %f39, %f139;
fma.rn.ftz.f32 %f49, %f37, %f138, %f105;
mul.ftz.f32 %f106, %f100, %f139;
fma.rn.ftz.f32 %f50, %f38, %f138, %f106;
ld.global.nc.f32 %f51, [%rd15+-4096];
ld.global.nc.v2.f32 {%f107, %f108}, [%rd36+-16];
max.ftz.f32 %f54, %f42, %f107;
sub.ftz.f32 %f55, %f42, %f54;
sub.ftz.f32 %f56, %f107, %f54;
setp.ltu.ftz.f32 %p14, %f55, 0fC1A00000;
mov.f32 %f141, 0f00000000;
mov.f32 %f140, %f141;
@%p14 bra $L__BB33_21;
mul.ftz.f32 %f109, %f55, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f140, %f109;
$L__BB33_21:
setp.ltu.ftz.f32 %p15, %f56, 0fC1A00000;
@%p15 bra $L__BB33_23;
mul.ftz.f32 %f111, %f56, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f111;
$L__BB33_23:
mul.ftz.f32 %f113, %f51, %f141;
fma.rn.ftz.f32 %f61, %f49, %f140, %f113;
mul.ftz.f32 %f114, %f108, %f141;
fma.rn.ftz.f32 %f62, %f50, %f140, %f114;
ld.global.nc.f32 %f63, [%rd15+-6144];
ld.global.nc.v2.f32 {%f115, %f116}, [%rd36+-32];
max.ftz.f32 %f134, %f54, %f115;
sub.ftz.f32 %f67, %f54, %f134;
sub.ftz.f32 %f68, %f115, %f134;
setp.ltu.ftz.f32 %p16, %f67, 0fC1A00000;
mov.f32 %f143, 0f00000000;
mov.f32 %f142, %f143;
@%p16 bra $L__BB33_25;
mul.ftz.f32 %f117, %f67, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f117;
$L__BB33_25:
setp.ltu.ftz.f32 %p17, %f68, 0fC1A00000;
@%p17 bra $L__BB33_27;
mul.ftz.f32 %f119, %f68, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f119;
$L__BB33_27:
mul.ftz.f32 %f120, %f63, %f143;
fma.rn.ftz.f32 %f144, %f61, %f142, %f120;
mul.ftz.f32 %f121, %f116, %f143;
fma.rn.ftz.f32 %f145, %f62, %f142, %f121;
add.s32 %r110, %r110, -2048;
add.s64 %rd45, %rd45, -8192;
add.s32 %r109, %r109, -8;
add.s64 %rd44, %rd44, -64;
add.s32 %r111, %r111, -4;
setp.gt.s32 %p18, %r111, %r5;
@%p18 bra $L__BB33_11;
$L__BB33_28:
setp.eq.ftz.f32 %p19, %f145, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.ftz.f32 %p20, %f144, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB33_30;
div.approx.ftz.f32 %f146, %f144, %f145;
$L__BB33_30:
st.global.f32 [%rd3], %f146;
$L__BB33_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<147>;
.reg .b32 %r<110>;
.reg .b64 %rd<46>;
ld.param.u64 %rd17, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd18, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r38, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r39, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r40, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
cvta.to.global.u64 %rd1, %rd18;
mov.u32 %r41, %ctaid.z;
mov.u32 %r1, %ctaid.y;
add.s32 %r2, %r1, %r41;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r4, %r31;
shl.b32 %r42, %r29, 6;
cvt.s64.s32 %rd2, %r42;
mul.hi.u32 %r43, %r4, %r40;
add.s32 %r44, %r43, %r4;
shr.u32 %r6, %r44, %r39;
mul.lo.s32 %r45, %r6, %r38;
sub.s32 %r46, %r4, %r45;
mul.hi.u32 %r47, %r46, %r37;
add.s32 %r48, %r46, %r47;
shr.u32 %r7, %r48, %r36;
mul.lo.s32 %r49, %r7, %r35;
sub.s32 %r50, %r46, %r49;
mul.hi.u32 %r51, %r50, %r34;
add.s32 %r52, %r50, %r51;
shr.u32 %r53, %r52, %r33;
mul.lo.s32 %r54, %r53, %r32;
sub.s32 %r8, %r50, %r54;
shl.b32 %r55, %r8, 4;
add.s32 %r56, %r55, %r1;
setp.ge.s32 %p1, %r56, %r27;
add.s32 %r9, %r53, %r41;
setp.ge.s32 %p2, %r9, %r30;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB7_31;
add.s32 %r57, %r5, %r31;
cvta.to.global.u64 %rd19, %rd17;
shl.b32 %r58, %r28, 11;
mad.lo.s32 %r59, %r6, %r27, %r1;
mad.lo.s32 %r60, %r7, %r30, %r9;
mad.lo.s32 %r61, %r59, %r28, %r60;
shl.b32 %r62, %r61, 7;
mad.lo.s32 %r63, %r58, %r8, %r3;
add.s32 %r64, %r63, %r62;
mul.wide.s32 %rd20, %r64, 4;
add.s64 %rd3, %rd19, %rd20;
ld.global.f32 %f144, [%rd3];
shl.b32 %r65, %r57, 4;
add.s32 %r66, %r2, %r65;
add.s32 %r67, %r66, -16;
mul.wide.s32 %rd21, %r67, 8;
add.s64 %rd22, %rd1, %rd21;
ld.global.nc.v2.f32 {%f134, %f145}, [%rd22];
add.s32 %r106, %r57, -2;
setp.lt.s32 %p4, %r106, %r5;
@%p4 bra $L__BB7_28;
not.b32 %r68, %r5;
add.s32 %r69, %r4, 1;
mov.u32 %r70, 1;
mul.lo.s32 %r11, %r69, %r31;
sub.s32 %r71, %r70, %r11;
max.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, %r11;
and.b32 %r105, %r73, 3;
setp.eq.s32 %p5, %r105, 0;
@%p5 bra $L__BB7_9;
shl.b32 %r74, %r11, 4;
add.s32 %r75, %r2, %r74;
shl.b32 %r76, %r29, 4;
add.s32 %r77, %r75, %r76;
add.s32 %r78, %r77, -32;
mul.wide.s32 %rd23, %r78, 8;
add.s64 %rd43, %rd1, %rd23;
shl.b32 %r79, %r11, 11;
add.s32 %r80, %r3, %r79;
shl.b32 %r81, %r2, 7;
add.s32 %r82, %r80, %r81;
add.s32 %r83, %r82, -4096;
mul.wide.s32 %rd24, %r83, 4;
shl.b64 %rd25, %rd2, 2;
add.s64 %rd26, %rd25, %rd24;
add.s64 %rd42, %rd1, %rd26;
mov.f32 %f124, %f134;
$L__BB7_4:
.pragma "nounroll";
ld.global.nc.f32 %f7, [%rd42];
ld.global.nc.v2.f32 {%f83, %f84}, [%rd43];
max.ftz.f32 %f134, %f124, %f83;
sub.ftz.f32 %f11, %f124, %f134;
sub.ftz.f32 %f12, %f83, %f134;
setp.ltu.ftz.f32 %p6, %f11, 0fC1A00000;
mov.f32 %f127, 0f00000000;
mov.f32 %f126, %f127;
@%p6 bra $L__BB7_6;
mul.ftz.f32 %f85, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f126, %f85;
$L__BB7_6:
setp.ltu.ftz.f32 %p7, %f12, 0fC1A00000;
@%p7 bra $L__BB7_8;
mul.ftz.f32 %f87, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f127, %f87;
$L__BB7_8:
mul.ftz.f32 %f88, %f7, %f127;
fma.rn.ftz.f32 %f144, %f144, %f126, %f88;
mul.ftz.f32 %f89, %f84, %f127;
fma.rn.ftz.f32 %f145, %f145, %f126, %f89;
add.s32 %r106, %r106, -1;
add.s64 %rd43, %rd43, -128;
add.s64 %rd42, %rd42, -8192;
add.s32 %r105, %r105, -1;
setp.ne.s32 %p8, %r105, 0;
mov.f32 %f124, %f134;
@%p8 bra $L__BB7_4;
$L__BB7_9:
add.s32 %r93, %r73, -1;
setp.lt.u32 %p9, %r93, 3;
@%p9 bra $L__BB7_28;
add.s32 %r109, %r106, 1;
add.s32 %r94, %r106, %r29;
shl.b32 %r95, %r94, 4;
add.s32 %r99, %r2, %r95;
shl.b32 %r101, %r106, 11;
add.s32 %r102, %r3, %r101;
shl.b32 %r103, %r2, 7;
add.s32 %r108, %r102, %r103;
mul.wide.s32 %rd27, %r108, 4;
shl.b64 %rd28, %rd2, 2;
add.s64 %rd29, %rd28, %rd27;
add.s64 %rd45, %rd1, %rd29;
add.s32 %r107, %r99, -16;
mul.wide.s32 %rd30, %r99, 8;
add.s64 %rd44, %rd1, %rd30;
$L__BB7_11:
ld.global.nc.f32 %f27, [%rd45];
ld.global.nc.v2.f32 {%f91, %f92}, [%rd44];
max.ftz.f32 %f30, %f134, %f91;
sub.ftz.f32 %f31, %f134, %f30;
sub.ftz.f32 %f32, %f91, %f30;
setp.ltu.ftz.f32 %p10, %f31, 0fC1A00000;
mov.f32 %f137, 0f00000000;
mov.f32 %f136, %f137;
@%p10 bra $L__BB7_13;
mul.ftz.f32 %f93, %f31, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f136, %f93;
$L__BB7_13:
setp.ltu.ftz.f32 %p11, %f32, 0fC1A00000;
@%p11 bra $L__BB7_15;
mul.ftz.f32 %f95, %f32, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f137, %f95;
$L__BB7_15:
mul.ftz.f32 %f97, %f27, %f137;
fma.rn.ftz.f32 %f37, %f144, %f136, %f97;
mul.ftz.f32 %f98, %f92, %f137;
fma.rn.ftz.f32 %f38, %f145, %f136, %f98;
cvt.s64.s32 %rd31, %r108;
add.s64 %rd32, %rd31, %rd2;
shl.b64 %rd33, %rd32, 2;
add.s64 %rd14, %rd1, %rd33;
ld.global.nc.f32 %f39, [%rd14+-8192];
mul.wide.s32 %rd34, %r107, 8;
add.s64 %rd35, %rd1, %rd34;
ld.global.nc.v2.f32 {%f99, %f100}, [%rd35];
max.ftz.f32 %f42, %f30, %f99;
sub.ftz.f32 %f43, %f30, %f42;
sub.ftz.f32 %f44, %f99, %f42;
setp.ltu.ftz.f32 %p12, %f43, 0fC1A00000;
mov.f32 %f139, 0f00000000;
mov.f32 %f138, %f139;
@%p12 bra $L__BB7_17;
mul.ftz.f32 %f101, %f43, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f138, %f101;
$L__BB7_17:
setp.ltu.ftz.f32 %p13, %f44, 0fC1A00000;
@%p13 bra $L__BB7_19;
mul.ftz.f32 %f103, %f44, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f139, %f103;
$L__BB7_19:
mul.ftz.f32 %f105, %f39, %f139;
fma.rn.ftz.f32 %f49, %f37, %f138, %f105;
mul.ftz.f32 %f106, %f100, %f139;
fma.rn.ftz.f32 %f50, %f38, %f138, %f106;
ld.global.nc.f32 %f51, [%rd14+-16384];
ld.global.nc.v2.f32 {%f107, %f108}, [%rd35+-128];
max.ftz.f32 %f54, %f42, %f107;
sub.ftz.f32 %f55, %f42, %f54;
sub.ftz.f32 %f56, %f107, %f54;
setp.ltu.ftz.f32 %p14, %f55, 0fC1A00000;
mov.f32 %f141, 0f00000000;
mov.f32 %f140, %f141;
@%p14 bra $L__BB7_21;
mul.ftz.f32 %f109, %f55, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f140, %f109;
$L__BB7_21:
setp.ltu.ftz.f32 %p15, %f56, 0fC1A00000;
@%p15 bra $L__BB7_23;
mul.ftz.f32 %f111, %f56, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f111;
$L__BB7_23:
mul.ftz.f32 %f113, %f51, %f141;
fma.rn.ftz.f32 %f61, %f49, %f140, %f113;
mul.ftz.f32 %f114, %f108, %f141;
fma.rn.ftz.f32 %f62, %f50, %f140, %f114;
ld.global.nc.f32 %f63, [%rd14+-24576];
ld.global.nc.v2.f32 {%f115, %f116}, [%rd35+-256];
max.ftz.f32 %f134, %f54, %f115;
sub.ftz.f32 %f67, %f54, %f134;
sub.ftz.f32 %f68, %f115, %f134;
setp.ltu.ftz.f32 %p16, %f67, 0fC1A00000;
mov.f32 %f143, 0f00000000;
mov.f32 %f142, %f143;
@%p16 bra $L__BB7_25;
mul.ftz.f32 %f117, %f67, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f117;
$L__BB7_25:
setp.ltu.ftz.f32 %p17, %f68, 0fC1A00000;
@%p17 bra $L__BB7_27;
mul.ftz.f32 %f119, %f68, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f119;
$L__BB7_27:
mul.ftz.f32 %f120, %f63, %f143;
fma.rn.ftz.f32 %f144, %f61, %f142, %f120;
mul.ftz.f32 %f121, %f116, %f143;
fma.rn.ftz.f32 %f145, %f62, %f142, %f121;
add.s32 %r108, %r108, -8192;
add.s64 %rd45, %rd45, -32768;
add.s32 %r107, %r107, -64;
add.s64 %rd44, %rd44, -512;
add.s32 %r109, %r109, -4;
setp.gt.s32 %p18, %r109, %r5;
@%p18 bra $L__BB7_11;
$L__BB7_28:
setp.eq.ftz.f32 %p19, %f145, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.ftz.f32 %p20, %f144, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB7_30;
div.approx.ftz.f32 %f146, %f144, %f145;
$L__BB7_30:
st.global.f32 [%rd3], %f146;
$L__BB7_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 2;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB43_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 8;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 3;
shl.b32 %r69, %r53, 2;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -8;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB43_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB43_9;
shl.b32 %r82, %r7, 3;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 3;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -16;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 5;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 10;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 9;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -2048;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB43_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB43_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB43_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB43_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB43_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -64;
add.s64 %rd55, %rd55, -4096;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB43_4;
$L__BB43_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB43_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 3;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 10;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 9;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 5;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -8;
mul.wide.s32 %rd30, %r116, 8;
)PTX"
R"PTX(add.s64 %rd57, %rd18, %rd30;
$L__BB43_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB43_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB43_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB43_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB43_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-4096];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB43_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB43_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB43_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB43_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-8192];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-64];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB43_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB43_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB43_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB43_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-12288];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-128];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB43_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB43_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB43_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB43_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -4096;
add.s64 %rd58, %rd58, -16384;
add.s32 %r132, %r132, -32;
add.s64 %rd57, %rd57, -256;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB43_11;
$L__BB43_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB43_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB43_30:
st.global.f32 [%rd1], %f151;
$L__BB43_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 1;
shl.b32 %r52, %r4, 4;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB49_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 11;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 5;
shl.b32 %r69, %r53, 1;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -32;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB49_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB49_9;
shl.b32 %r82, %r7, 5;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 5;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -64;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 7;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 12;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 8;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -8192;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB49_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB49_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB49_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB49_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB49_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -256;
add.s64 %rd55, %rd55, -16384;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB49_4;
$L__BB49_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB49_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 5;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 12;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 8;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 7;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -32;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB49_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB49_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB49_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB49_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB49_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-16384];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB49_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB49_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB49_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB49_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-32768];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-256];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB49_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB49_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB49_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB49_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-49152];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-512];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB49_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB49_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB49_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB49_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -16384;
add.s64 %rd58, %rd58, -65536;
add.s32 %r132, %r132, -128;
add.s64 %rd57, %rd57, -1024;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB49_11;
$L__BB49_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB49_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB49_30:
st.global.f32 [%rd1], %f151;
$L__BB49_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 1;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB58_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 8;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 2;
shl.b32 %r69, %r53, 1;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -4;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB58_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB58_9;
shl.b32 %r82, %r7, 2;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 2;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -8;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 4;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 9;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 8;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -1024;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB58_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB58_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB58_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB58_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB58_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -32;
add.s64 %rd55, %rd55, -2048;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB58_4;
$L__BB58_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB58_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 2;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 9;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 8;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 4;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -4;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB58_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB58_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB58_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB58_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB58_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-2048];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB58_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB58_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB58_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB58_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-4096];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-32];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB58_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB58_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB58_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB58_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-6144];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-64];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB58_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB58_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB58_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB58_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -2048;
add.s64 %rd58, %rd58, -8192;
add.s32 %r132, %r132, -16;
add.s64 %rd57, %rd57, -128;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB58_11;
$L__BB58_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB58_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB58_30:
st.global.f32 [%rd1], %f151;
$L__BB58_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi8EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 3;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB7_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 9;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 4;
shl.b32 %r69, %r53, 3;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -16;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB7_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB7_9;
shl.b32 %r82, %r7, 4;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 4;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -32;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 6;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 12;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 11;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -8192;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB7_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB7_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB7_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB7_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB7_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -128;
add.s64 %rd55, %rd55, -16384;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB7_4;
$L__BB7_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB7_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 4;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 12;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 11;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 6;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -16;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB7_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB7_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB7_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB7_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB7_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-16384];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB7_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB7_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB7_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB7_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-32768];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-128];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB7_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB7_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB7_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB7_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-49152];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-256];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB7_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB7_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB7_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB7_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -16384;
add.s64 %rd58, %rd58, -65536;
add.s32 %r132, %r132, -64;
add.s64 %rd57, %rd57, -512;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB7_11;
$L__BB7_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB7_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB7_30:
st.global.f32 [%rd1], %f151;
$L__BB7_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 2;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB21_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 9;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 3;
shl.b32 %r69, %r53, 2;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -8;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB21_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB21_9;
shl.b32 %r82, %r7, 3;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 3;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -16;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 5;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 11;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 10;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -4096;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB21_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB21_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB21_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB21_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB21_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -64;
add.s64 %rd55, %rd55, -8192;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB21_4;
$L__BB21_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB21_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 3;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 11;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 10;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 5;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -8;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB21_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB21_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB21_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB21_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB21_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-8192];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB21_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB21_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB21_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB21_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-16384];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-64];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB21_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB21_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB21_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB21_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-24576];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-128];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB21_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB21_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB21_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB21_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -8192;
add.s64 %rd58, %rd58, -32768;
add.s32 %r132, %r132, -32;
add.s64 %rd57, %rd57, -256;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB21_11;
$L__BB21_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB21_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB21_30:
st.global.f32 [%rd1], %f151;
$L__BB21_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 1;
shl.b32 %r52, %r4, 4;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB28_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 12;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 5;
shl.b32 %r69, %r53, 1;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -32;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB28_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB28_9;
shl.b32 %r82, %r7, 5;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 5;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -64;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 7;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 13;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 9;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -16384;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB28_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB28_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB28_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB28_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB28_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -256;
add.s64 %rd55, %rd55, -32768;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB28_4;
$L__BB28_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB28_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 5;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 13;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 9;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 7;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -32;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB28_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB28_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB28_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB28_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB28_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-32768];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB28_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB28_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB28_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB28_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-65536];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-256];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB28_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB28_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB28_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB28_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-98304];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-512];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB28_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB28_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB28_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB28_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -32768;
add.s64 %rd58, %rd58, -131072;
add.s32 %r132, %r132, -128;
add.s64 %rd57, %rd57, -1024;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB28_11;
$L__BB28_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB28_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB28_30:
st.global.f32 [%rd1], %f151;
$L__BB28_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi2EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 1;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB37_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 9;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 2;
shl.b32 %r69, %r53, 1;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -4;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB37_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB37_9;
shl.b32 %r82, %r7, 2;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 2;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -8;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 4;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 10;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 9;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
)PTX"
R"PTX(add.s32 %r98, %r97, -2048;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB37_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB37_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB37_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB37_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB37_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -32;
add.s64 %rd55, %rd55, -4096;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB37_4;
$L__BB37_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB37_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 2;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 10;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 9;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 4;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -4;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB37_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB37_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB37_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB37_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB37_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-4096];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB37_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB37_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB37_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB37_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-8192];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-32];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB37_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB37_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB37_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB37_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-12288];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-64];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB37_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB37_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB37_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB37_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -4096;
add.s64 %rd58, %rd58, -16384;
add.s32 %r132, %r132, -16;
add.s64 %rd57, %rd57, -128;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB37_11;
$L__BB37_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB37_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB37_30:
st.global.f32 [%rd1], %f151;
$L__BB37_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<147>;
.reg .b32 %r<112>;
.reg .b64 %rd<46>;
ld.param.u64 %rd18, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd19, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r38, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r39, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r40, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi1EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
cvta.to.global.u64 %rd1, %rd19;
mov.u32 %r41, %ctaid.z;
mov.u32 %r1, %ctaid.y;
add.s32 %r2, %r1, %r41;
mov.u32 %r3, %tid.x;
mov.u32 %r4, %ctaid.x;
mul.lo.s32 %r5, %r4, %r31;
shl.b32 %r42, %r29, 6;
cvt.s64.s32 %rd2, %r42;
mul.hi.u32 %r43, %r4, %r40;
add.s32 %r44, %r43, %r4;
shr.u32 %r6, %r44, %r39;
mul.lo.s32 %r45, %r6, %r38;
sub.s32 %r46, %r4, %r45;
mul.hi.u32 %r47, %r46, %r37;
add.s32 %r48, %r46, %r47;
shr.u32 %r7, %r48, %r36;
mul.lo.s32 %r49, %r7, %r35;
sub.s32 %r50, %r46, %r49;
mul.hi.u32 %r51, %r50, %r34;
add.s32 %r52, %r50, %r51;
shr.u32 %r53, %r52, %r33;
mul.lo.s32 %r54, %r53, %r32;
sub.s32 %r8, %r50, %r54;
shl.b32 %r55, %r8, 4;
add.s32 %r56, %r55, %r1;
setp.ge.s32 %p1, %r56, %r27;
add.s32 %r9, %r53, %r41;
setp.ge.s32 %p2, %r9, %r30;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB47_31;
add.s32 %r57, %r5, %r31;
cvta.to.global.u64 %rd20, %rd18;
shl.b32 %r58, %r28, 12;
mad.lo.s32 %r59, %r6, %r27, %r1;
mad.lo.s32 %r60, %r7, %r30, %r9;
mad.lo.s32 %r61, %r59, %r28, %r60;
shl.b32 %r62, %r61, 8;
mad.lo.s32 %r63, %r58, %r8, %r3;
add.s32 %r64, %r63, %r62;
mul.wide.s32 %rd21, %r64, 4;
add.s64 %rd3, %rd20, %rd21;
ld.global.f32 %f144, [%rd3];
shl.b32 %r65, %r57, 4;
add.s32 %r66, %r2, %r65;
add.s32 %r67, %r66, -16;
mul.wide.s32 %rd22, %r67, 8;
add.s64 %rd23, %rd1, %rd22;
ld.global.nc.v2.f32 {%f134, %f145}, [%rd23];
add.s32 %r108, %r57, -2;
setp.lt.s32 %p4, %r108, %r5;
@%p4 bra $L__BB47_28;
not.b32 %r68, %r5;
add.s32 %r69, %r4, 1;
mov.u32 %r70, 1;
mul.lo.s32 %r11, %r69, %r31;
sub.s32 %r71, %r70, %r11;
max.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, %r11;
and.b32 %r107, %r73, 3;
setp.eq.s32 %p5, %r107, 0;
@%p5 bra $L__BB47_9;
shl.b32 %r74, %r11, 4;
add.s32 %r75, %r2, %r74;
shl.b32 %r76, %r29, 4;
add.s32 %r77, %r75, %r76;
add.s32 %r78, %r77, -32;
mul.wide.s32 %rd24, %r78, 8;
add.s64 %rd43, %rd1, %rd24;
shl.b32 %r79, %r11, 12;
add.s32 %r80, %r3, %r79;
shl.b32 %r81, %r2, 8;
add.s32 %r82, %r80, %r81;
add.s32 %r83, %r82, -8192;
mul.wide.s32 %rd25, %r83, 4;
shl.b64 %rd26, %rd2, 2;
add.s64 %rd27, %rd26, %rd25;
add.s64 %rd42, %rd1, %rd27;
mov.f32 %f124, %f134;
$L__BB47_4:
.pragma "nounroll";
ld.global.nc.f32 %f7, [%rd42];
ld.global.nc.v2.f32 {%f83, %f84}, [%rd43];
max.ftz.f32 %f134, %f124, %f83;
sub.ftz.f32 %f11, %f124, %f134;
sub.ftz.f32 %f12, %f83, %f134;
setp.ltu.ftz.f32 %p6, %f11, 0fC1A00000;
mov.f32 %f127, 0f00000000;
mov.f32 %f126, %f127;
@%p6 bra $L__BB47_6;
mul.ftz.f32 %f85, %f11, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f126, %f85;
$L__BB47_6:
setp.ltu.ftz.f32 %p7, %f12, 0fC1A00000;
@%p7 bra $L__BB47_8;
mul.ftz.f32 %f87, %f12, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f127, %f87;
$L__BB47_8:
mul.ftz.f32 %f88, %f7, %f127;
fma.rn.ftz.f32 %f144, %f144, %f126, %f88;
mul.ftz.f32 %f89, %f84, %f127;
fma.rn.ftz.f32 %f145, %f145, %f126, %f89;
add.s32 %r108, %r108, -1;
add.s64 %rd43, %rd43, -128;
add.s64 %rd42, %rd42, -16384;
add.s32 %r107, %r107, -1;
setp.ne.s32 %p8, %r107, 0;
mov.f32 %f124, %f134;
@%p8 bra $L__BB47_4;
$L__BB47_9:
add.s32 %r93, %r73, -1;
setp.lt.u32 %p9, %r93, 3;
@%p9 bra $L__BB47_28;
add.s32 %r111, %r108, 1;
add.s32 %r94, %r108, %r29;
shl.b32 %r95, %r94, 4;
add.s32 %r99, %r2, %r95;
shl.b32 %r101, %r108, 12;
add.s32 %r102, %r3, %r101;
shl.b32 %r103, %r2, 8;
add.s32 %r110, %r102, %r103;
mul.wide.s32 %rd28, %r110, 4;
shl.b64 %rd29, %rd2, 2;
add.s64 %rd30, %rd29, %rd28;
add.s64 %rd45, %rd1, %rd30;
add.s32 %r109, %r99, -16;
mul.wide.s32 %rd31, %r99, 8;
add.s64 %rd44, %rd1, %rd31;
$L__BB47_11:
ld.global.nc.f32 %f27, [%rd45];
ld.global.nc.v2.f32 {%f91, %f92}, [%rd44];
max.ftz.f32 %f30, %f134, %f91;
sub.ftz.f32 %f31, %f134, %f30;
sub.ftz.f32 %f32, %f91, %f30;
setp.ltu.ftz.f32 %p10, %f31, 0fC1A00000;
mov.f32 %f137, 0f00000000;
mov.f32 %f136, %f137;
@%p10 bra $L__BB47_13;
mul.ftz.f32 %f93, %f31, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f136, %f93;
$L__BB47_13:
setp.ltu.ftz.f32 %p11, %f32, 0fC1A00000;
@%p11 bra $L__BB47_15;
mul.ftz.f32 %f95, %f32, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f137, %f95;
$L__BB47_15:
mul.ftz.f32 %f97, %f27, %f137;
fma.rn.ftz.f32 %f37, %f144, %f136, %f97;
mul.ftz.f32 %f98, %f92, %f137;
fma.rn.ftz.f32 %f38, %f145, %f136, %f98;
cvt.s64.s32 %rd32, %r110;
add.s64 %rd33, %rd32, %rd2;
shl.b64 %rd34, %rd33, 2;
add.s64 %rd15, %rd1, %rd34;
ld.global.nc.f32 %f39, [%rd15+-16384];
mul.wide.s32 %rd35, %r109, 8;
add.s64 %rd36, %rd1, %rd35;
ld.global.nc.v2.f32 {%f99, %f100}, [%rd36];
max.ftz.f32 %f42, %f30, %f99;
sub.ftz.f32 %f43, %f30, %f42;
sub.ftz.f32 %f44, %f99, %f42;
setp.ltu.ftz.f32 %p12, %f43, 0fC1A00000;
mov.f32 %f139, 0f00000000;
mov.f32 %f138, %f139;
@%p12 bra $L__BB47_17;
mul.ftz.f32 %f101, %f43, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f138, %f101;
$L__BB47_17:
setp.ltu.ftz.f32 %p13, %f44, 0fC1A00000;
@%p13 bra $L__BB47_19;
mul.ftz.f32 %f103, %f44, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f139, %f103;
$L__BB47_19:
mul.ftz.f32 %f105, %f39, %f139;
fma.rn.ftz.f32 %f49, %f37, %f138, %f105;
mul.ftz.f32 %f106, %f100, %f139;
fma.rn.ftz.f32 %f50, %f38, %f138, %f106;
ld.global.nc.f32 %f51, [%rd15+-32768];
ld.global.nc.v2.f32 {%f107, %f108}, [%rd36+-128];
max.ftz.f32 %f54, %f42, %f107;
sub.ftz.f32 %f55, %f42, %f54;
sub.ftz.f32 %f56, %f107, %f54;
setp.ltu.ftz.f32 %p14, %f55, 0fC1A00000;
mov.f32 %f141, 0f00000000;
mov.f32 %f140, %f141;
@%p14 bra $L__BB47_21;
mul.ftz.f32 %f109, %f55, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f140, %f109;
$L__BB47_21:
setp.ltu.ftz.f32 %p15, %f56, 0fC1A00000;
@%p15 bra $L__BB47_23;
mul.ftz.f32 %f111, %f56, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f111;
$L__BB47_23:
mul.ftz.f32 %f113, %f51, %f141;
fma.rn.ftz.f32 %f61, %f49, %f140, %f113;
mul.ftz.f32 %f114, %f108, %f141;
fma.rn.ftz.f32 %f62, %f50, %f140, %f114;
ld.global.nc.f32 %f63, [%rd15+-49152];
ld.global.nc.v2.f32 {%f115, %f116}, [%rd36+-256];
max.ftz.f32 %f134, %f54, %f115;
sub.ftz.f32 %f67, %f54, %f134;
sub.ftz.f32 %f68, %f115, %f134;
setp.ltu.ftz.f32 %p16, %f67, 0fC1A00000;
mov.f32 %f143, 0f00000000;
mov.f32 %f142, %f143;
@%p16 bra $L__BB47_25;
mul.ftz.f32 %f117, %f67, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f117;
$L__BB47_25:
setp.ltu.ftz.f32 %p17, %f68, 0fC1A00000;
@%p17 bra $L__BB47_27;
mul.ftz.f32 %f119, %f68, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f119;
$L__BB47_27:
mul.ftz.f32 %f120, %f63, %f143;
fma.rn.ftz.f32 %f144, %f61, %f142, %f120;
mul.ftz.f32 %f121, %f116, %f143;
fma.rn.ftz.f32 %f145, %f62, %f142, %f121;
add.s32 %r110, %r110, -16384;
add.s64 %rd45, %rd45, -65536;
add.s32 %r109, %r109, -64;
add.s64 %rd44, %rd44, -512;
add.s32 %r111, %r111, -4;
setp.gt.s32 %p18, %r111, %r5;
@%p18 bra $L__BB47_11;
$L__BB47_28:
setp.eq.ftz.f32 %p19, %f145, 0f00000000;
mov.f32 %f146, 0f00000000;
setp.eq.ftz.f32 %p20, %f144, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB47_30;
div.approx.ftz.f32 %f146, %f144, %f145;
$L__BB47_30:
st.global.f32 [%rd3], %f146;
$L__BB47_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi128ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 2;
shl.b32 %r52, %r4, 4;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB33_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 11;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 7;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 6;
shl.b32 %r69, %r53, 2;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -64;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB33_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB33_9;
shl.b32 %r82, %r7, 6;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 6;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -128;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 8;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 13;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 9;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 7;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -16384;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB33_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB33_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB33_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB33_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB33_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -512;
add.s64 %rd55, %rd55, -32768;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB33_4;
$L__BB33_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB33_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 6;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 13;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 9;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 7;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 8;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -64;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB33_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB33_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB33_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB33_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB33_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-32768];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB33_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB33_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB33_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB33_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-65536];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-512];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB33_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB33_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB33_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB33_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-98304];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-1024];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB33_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB33_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB33_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB33_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -32768;
add.s64 %rd58, %rd58, -131072;
add.s32 %r132, %r132, -256;
add.s64 %rd57, %rd57, -2048;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB33_11;
$L__BB33_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB33_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB33_30:
st.global.f32 [%rd1], %f151;
$L__BB33_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi16ELi4EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 2;
shl.b32 %r52, %r4, 4;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB38_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 12;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 6;
shl.b32 %r69, %r53, 2;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -64;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB38_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB38_9;
shl.b32 %r82, %r7, 6;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 6;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -128;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 8;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 14;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 10;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -32768;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB38_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB38_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB38_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB38_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB38_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -512;
add.s64 %rd55, %rd55, -65536;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB38_4;
$L__BB38_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB38_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 6;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 14;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 10;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 8;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -64;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB38_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB38_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB38_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB38_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB38_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-65536];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB38_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB38_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB38_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB38_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-131072];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-512];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB38_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB38_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB38_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB38_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-196608];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-1024];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB38_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB38_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB38_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB38_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -65536;
add.s64 %rd58, %rd58, -262144;
add.s32 %r132, %r132, -256;
add.s64 %rd57, %rd57, -2048;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB38_11;
$L__BB38_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB38_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB38_30:
st.global.f32 [%rd1], %f151;
$L__BB38_31:
ret;
}

.entry _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4_(
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_0,
.param .u64 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_1,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_2,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_3,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_4,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_5,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_6,
.param .u32 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_7,
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_8[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_9[12],
.param .align 4 .b8 _Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_10[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<22>;
.reg .f32 %f<152>;
.reg .b32 %r<135>;
.reg .b64 %rd<59>;
ld.param.u64 %rd14, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_0];
ld.param.u64 %rd15, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_1];
ld.param.u32 %r24, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_2];
ld.param.u32 %r25, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_3];
ld.param.u32 %r26, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_5];
ld.param.u32 %r27, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_6];
ld.param.u32 %r28, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_7];
ld.param.u32 %r29, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_10+8];
ld.param.u32 %r30, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_10+4];
ld.param.u32 %r31, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_10];
ld.param.u32 %r32, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_9+8];
ld.param.u32 %r33, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_9+4];
ld.param.u32 %r34, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_9];
ld.param.u32 %r35, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_8+8];
ld.param.u32 %r36, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_8+4];
ld.param.u32 %r37, [_Z33flash_attn_stream_k_fixup_uniformILi256ELi2ELi32EEvPfPK6float2iiiiii5uint3S4_S4__param_8];
mov.u32 %r38, %ctaid.x;
mul.lo.s32 %r1, %r38, %r28;
mul.hi.u32 %r39, %r38, %r37;
add.s32 %r40, %r39, %r38;
shr.u32 %r2, %r40, %r36;
mul.lo.s32 %r41, %r2, %r35;
sub.s32 %r42, %r38, %r41;
mul.hi.u32 %r43, %r42, %r34;
add.s32 %r44, %r42, %r43;
shr.u32 %r3, %r44, %r33;
mul.lo.s32 %r45, %r3, %r32;
sub.s32 %r46, %r42, %r45;
mul.hi.u32 %r47, %r46, %r31;
add.s32 %r48, %r46, %r47;
shr.u32 %r49, %r48, %r30;
mul.lo.s32 %r50, %r49, %r29;
sub.s32 %r4, %r46, %r50;
shl.b32 %r51, %r49, 5;
shl.b32 %r52, %r4, 1;
mov.u32 %r53, %ctaid.y;
add.s32 %r54, %r52, %r53;
setp.ge.s32 %p1, %r54, %r24;
mov.u32 %r55, %ctaid.z;
add.s32 %r5, %r51, %r55;
setp.ge.s32 %p2, %r5, %r27;
or.pred %p3, %p2, %p1;
@%p3 bra $L__BB3_31;
cvta.to.global.u64 %rd16, %rd14;
shl.b32 %r56, %r25, 9;
mad.lo.s32 %r58, %r2, %r24, %r53;
mad.lo.s32 %r59, %r3, %r27, %r5;
mad.lo.s32 %r60, %r58, %r25, %r59;
shl.b32 %r61, %r60, 8;
mov.u32 %r62, %tid.x;
mad.lo.s32 %r63, %r56, %r4, %r62;
add.s32 %r64, %r63, %r61;
mul.wide.s32 %rd17, %r64, 4;
add.s64 %rd1, %rd16, %rd17;
ld.global.f32 %f149, [%rd1];
add.s32 %r67, %r1, %r28;
shl.b32 %r68, %r67, 6;
shl.b32 %r69, %r53, 5;
add.s32 %r71, %r69, %r55;
add.s32 %r72, %r71, %r68;
add.s32 %r73, %r72, -64;
cvta.to.global.u64 %rd18, %rd15;
mul.wide.s32 %rd19, %r73, 8;
add.s64 %rd20, %rd18, %rd19;
ld.global.nc.v2.f32 {%f139, %f150}, [%rd20];
add.s32 %r131, %r67, -2;
setp.lt.s32 %p4, %r131, %r1;
@%p4 bra $L__BB3_28;
not.b32 %r74, %r1;
add.s32 %r76, %r38, 1;
mov.u32 %r77, 1;
mul.lo.s32 %r7, %r76, %r28;
sub.s32 %r78, %r77, %r7;
max.s32 %r79, %r78, %r74;
add.s32 %r80, %r79, %r7;
and.b32 %r130, %r80, 3;
setp.eq.s32 %p5, %r130, 0;
@%p5 bra $L__BB3_9;
shl.b32 %r82, %r7, 6;
add.s32 %r83, %r55, %r82;
shl.b32 %r84, %r26, 6;
add.s32 %r85, %r83, %r84;
add.s32 %r88, %r85, %r69;
add.s32 %r89, %r88, -128;
mul.wide.s32 %rd22, %r89, 8;
add.s64 %rd56, %rd18, %rd22;
shl.b32 %r90, %r26, 8;
mul.wide.s32 %rd23, %r90, 4;
shl.b32 %r92, %r7, 14;
add.s32 %r93, %r62, %r92;
shl.b32 %r94, %r53, 13;
add.s32 %r95, %r93, %r94;
shl.b32 %r96, %r55, 8;
add.s32 %r97, %r95, %r96;
add.s32 %r98, %r97, -32768;
mul.wide.s32 %rd24, %r98, 4;
add.s64 %rd25, %rd23, %rd24;
add.s64 %rd55, %rd18, %rd25;
add.s32 %r131, %r67, -2;
mov.f32 %f129, %f139;
$L__BB3_4:
.pragma "nounroll";
ld.global.nc.f32 %f11, [%rd55];
ld.global.nc.v2.f32 {%f86, %f87}, [%rd56];
max.ftz.f32 %f139, %f129, %f86;
sub.ftz.f32 %f15, %f129, %f139;
setp.ltu.ftz.f32 %p6, %f15, 0fC1A00000;
mov.f32 %f132, 0f00000000;
mov.f32 %f131, %f132;
@%p6 bra $L__BB3_6;
mul.ftz.f32 %f88, %f15, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f131, %f88;
$L__BB3_6:
sub.ftz.f32 %f90, %f86, %f139;
setp.ltu.ftz.f32 %p7, %f90, 0fC1A00000;
@%p7 bra $L__BB3_8;
mul.ftz.f32 %f92, %f90, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f132, %f92;
$L__BB3_8:
mul.ftz.f32 %f93, %f11, %f132;
fma.rn.ftz.f32 %f149, %f149, %f131, %f93;
mul.ftz.f32 %f94, %f87, %f132;
fma.rn.ftz.f32 %f150, %f150, %f131, %f94;
add.s32 %r131, %r131, -1;
add.s64 %rd56, %rd56, -512;
add.s64 %rd55, %rd55, -65536;
add.s32 %r130, %r130, -1;
setp.ne.s32 %p8, %r130, 0;
mov.f32 %f129, %f139;
@%p8 bra $L__BB3_4;
$L__BB3_9:
add.s32 %r109, %r80, -1;
setp.lt.u32 %p9, %r109, 3;
@%p9 bra $L__BB3_28;
add.s32 %r134, %r131, 1;
add.s32 %r110, %r131, %r26;
shl.b32 %r111, %r110, 6;
add.s32 %r113, %r55, %r111;
add.s32 %r116, %r113, %r69;
shl.b32 %r118, %r131, 14;
add.s32 %r119, %r62, %r118;
shl.b32 %r120, %r53, 13;
add.s32 %r121, %r119, %r120;
shl.b32 %r122, %r55, 8;
add.s32 %r133, %r121, %r122;
shl.b32 %r123, %r26, 8;
mul.wide.s32 %rd27, %r123, 4;
mul.wide.s32 %rd28, %r133, 4;
add.s64 %rd29, %rd27, %rd28;
add.s64 %rd58, %rd18, %rd29;
add.s32 %r132, %r116, -64;
mul.wide.s32 %rd30, %r116, 8;
add.s64 %rd57, %rd18, %rd30;
$L__BB3_11:
ld.global.nc.f32 %f30, [%rd58];
ld.global.nc.v2.f32 {%f96, %f97}, [%rd57];
max.ftz.f32 %f33, %f139, %f96;
sub.ftz.f32 %f34, %f139, %f33;
sub.ftz.f32 %f35, %f96, %f33;
setp.ltu.ftz.f32 %p10, %f34, 0fC1A00000;
mov.f32 %f142, 0f00000000;
mov.f32 %f141, %f142;
@%p10 bra $L__BB3_13;
mul.ftz.f32 %f98, %f34, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f141, %f98;
$L__BB3_13:
setp.ltu.ftz.f32 %p11, %f35, 0fC1A00000;
@%p11 bra $L__BB3_15;
mul.ftz.f32 %f100, %f35, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f142, %f100;
$L__BB3_15:
mul.ftz.f32 %f102, %f30, %f142;
fma.rn.ftz.f32 %f40, %f149, %f141, %f102;
mul.ftz.f32 %f103, %f97, %f142;
fma.rn.ftz.f32 %f41, %f150, %f141, %f103;
cvt.s64.s32 %rd32, %r123;
cvt.s64.s32 %rd33, %r133;
add.s64 %rd34, %rd33, %rd32;
shl.b64 %rd35, %rd34, 2;
add.s64 %rd36, %rd18, %rd35;
ld.global.nc.f32 %f42, [%rd36+-65536];
mul.wide.s32 %rd37, %r132, 8;
add.s64 %rd38, %rd18, %rd37;
ld.global.nc.v2.f32 {%f104, %f105}, [%rd38];
max.ftz.f32 %f45, %f33, %f104;
sub.ftz.f32 %f46, %f33, %f45;
sub.ftz.f32 %f47, %f104, %f45;
setp.ltu.ftz.f32 %p12, %f46, 0fC1A00000;
mov.f32 %f144, 0f00000000;
mov.f32 %f143, %f144;
@%p12 bra $L__BB3_17;
mul.ftz.f32 %f106, %f46, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f143, %f106;
$L__BB3_17:
setp.ltu.ftz.f32 %p13, %f47, 0fC1A00000;
@%p13 bra $L__BB3_19;
mul.ftz.f32 %f108, %f47, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f144, %f108;
$L__BB3_19:
mul.ftz.f32 %f110, %f42, %f144;
fma.rn.ftz.f32 %f52, %f40, %f143, %f110;
mul.ftz.f32 %f111, %f105, %f144;
fma.rn.ftz.f32 %f53, %f41, %f143, %f111;
ld.global.nc.f32 %f54, [%rd36+-131072];
ld.global.nc.v2.f32 {%f112, %f113}, [%rd38+-512];
max.ftz.f32 %f57, %f45, %f112;
sub.ftz.f32 %f58, %f45, %f57;
sub.ftz.f32 %f59, %f112, %f57;
setp.ltu.ftz.f32 %p14, %f58, 0fC1A00000;
mov.f32 %f146, 0f00000000;
mov.f32 %f145, %f146;
@%p14 bra $L__BB3_21;
mul.ftz.f32 %f114, %f58, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f145, %f114;
$L__BB3_21:
setp.ltu.ftz.f32 %p15, %f59, 0fC1A00000;
@%p15 bra $L__BB3_23;
mul.ftz.f32 %f116, %f59, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f146, %f116;
$L__BB3_23:
mul.ftz.f32 %f118, %f54, %f146;
fma.rn.ftz.f32 %f64, %f52, %f145, %f118;
mul.ftz.f32 %f119, %f113, %f146;
fma.rn.ftz.f32 %f65, %f53, %f145, %f119;
ld.global.nc.f32 %f66, [%rd36+-196608];
ld.global.nc.v2.f32 {%f120, %f121}, [%rd38+-1024];
max.ftz.f32 %f139, %f57, %f120;
sub.ftz.f32 %f70, %f57, %f139;
sub.ftz.f32 %f71, %f120, %f139;
setp.ltu.ftz.f32 %p16, %f70, 0fC1A00000;
mov.f32 %f148, 0f00000000;
mov.f32 %f147, %f148;
@%p16 bra $L__BB3_25;
mul.ftz.f32 %f122, %f70, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f147, %f122;
$L__BB3_25:
setp.ltu.ftz.f32 %p17, %f71, 0fC1A00000;
@%p17 bra $L__BB3_27;
mul.ftz.f32 %f124, %f71, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f148, %f124;
$L__BB3_27:
mul.ftz.f32 %f125, %f66, %f148;
fma.rn.ftz.f32 %f149, %f64, %f147, %f125;
mul.ftz.f32 %f126, %f121, %f148;
fma.rn.ftz.f32 %f150, %f65, %f147, %f126;
add.s32 %r133, %r133, -65536;
add.s64 %rd58, %rd58, -262144;
add.s32 %r132, %r132, -256;
add.s64 %rd57, %rd57, -2048;
add.s32 %r134, %r134, -4;
setp.gt.s32 %p18, %r134, %r1;
@%p18 bra $L__BB3_11;
$L__BB3_28:
setp.eq.ftz.f32 %p19, %f150, 0f00000000;
mov.f32 %f151, 0f00000000;
setp.eq.ftz.f32 %p20, %f149, 0f00000000;
and.pred %p21, %p20, %p19;
@%p21 bra $L__BB3_30;
div.approx.ftz.f32 %f151, %f149, %f150;
$L__BB3_30:
st.global.f32 [%rd1], %f151;
$L__BB3_31:
ret;
}
)PTX"
