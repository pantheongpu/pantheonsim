R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 s_sum[];

.entry _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3(
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_0,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_1,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_2,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_3,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_4,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_5,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_6,
.param .u32 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_7,
.param .align 4 .b8 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8[12]
)
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<10>;
.reg .b16 %rs<3>;
.reg .f32 %f<29>;
.reg .b32 %r<38>;
.reg .b64 %rd<49>;
ld.param.u64 %rd5, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_0];
ld.param.u64 %rd6, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_1];
ld.param.u64 %rd7, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_2];
ld.param.u64 %rd8, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_3];
ld.param.u64 %rd9, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_4];
ld.param.u64 %rd10, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_5];
ld.param.u64 %rd11, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_6];
ld.param.u32 %r3, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_7];
ld.param.u32 %r6, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8+8];
ld.param.u32 %r5, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8+4];
ld.param.u32 %r4, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8];
mov.u32 %r7, %ntid.x;
mov.u32 %r8, %ctaid.x;
mul.wide.u32 %rd12, %r7, %r8;
mov.u32 %r9, %tid.x;
cvt.u64.u32 %rd13, %r9;
add.s64 %rd1, %rd12, %rd13;
setp.ge.s64 %p1, %rd1, %rd11;
@%p1 bra $L__BB1_7;
mov.u32 %r1, %ctaid.z;
cvt.u64.u32 %rd2, %r1;
mov.u32 %r10, %ctaid.y;
cvt.u64.u32 %rd14, %r10;
mul.wide.u32 %rd15, %r3, %r1;
add.s64 %rd16, %rd15, %rd14;
mul.lo.s64 %rd17, %rd16, %rd11;
add.s64 %rd3, %rd17, %rd1;
shr.s64 %rd18, %rd3, 63;
shr.u64 %rd19, %rd18, 59;
add.s64 %rd20, %rd3, %rd19;
shr.s64 %rd4, %rd20, 5;
setp.ge.s64 %p2, %rd1, %rd7;
mov.f32 %f28, 0f00000000;
mov.f32 %f27, %f28;
@%p2 bra $L__BB1_3;
mul.hi.u32 %r11, %r1, %r4;
add.s32 %r12, %r11, %r1;
shr.u32 %r13, %r12, %r5;
cvt.u64.u32 %rd21, %r13;
mul.lo.s64 %rd22, %rd21, %rd10;
mul.lo.s64 %rd24, %rd14, %rd8;
add.s64 %rd28, %rd24, %rd1;
add.s64 %rd29, %rd28, %rd22;
mul.wide.u32 %rd30, %r13, %r6;
sub.s64 %rd31, %rd2, %rd30;
mul.lo.s64 %rd32, %rd31, %rd9;
add.s64 %rd33, %rd29, %rd32;
cvta.to.global.u64 %rd34, %rd5;
shl.b64 %rd35, %rd33, 2;
add.s64 %rd36, %rd34, %rd35;
ld.global.nc.f32 %f27, [%rd36];
$L__BB1_3:
abs.ftz.f32 %f8, %f27;
mov.b32 %r18, %f8;
mov.u32 %r19, 31;
mov.u32 %r20, 16;
mov.u32 %r21, -1;
shfl.sync.bfly.b32 %r22|%p3, %r18, %r20, %r19, %r21;
mov.b32 %f9, %r22;
max.ftz.f32 %f10, %f8, %f9;
mov.b32 %r23, %f10;
mov.u32 %r24, 8;
shfl.sync.bfly.b32 %r25|%p4, %r23, %r24, %r19, %r21;
mov.b32 %f11, %r25;
max.ftz.f32 %f12, %f10, %f11;
mov.b32 %r26, %f12;
mov.u32 %r27, 4;
shfl.sync.bfly.b32 %r28|%p5, %r26, %r27, %r19, %r21;
mov.b32 %f13, %r28;
max.ftz.f32 %f14, %f12, %f13;
mov.b32 %r29, %f14;
mov.u32 %r30, 2;
shfl.sync.bfly.b32 %r31|%p6, %r29, %r30, %r19, %r21;
mov.b32 %f15, %r31;
max.ftz.f32 %f16, %f14, %f15;
mov.b32 %r32, %f16;
mov.u32 %r33, 1;
shfl.sync.bfly.b32 %r34|%p7, %r32, %r33, %r19, %r21;
mov.b32 %f17, %r34;
max.ftz.f32 %f18, %f16, %f17;
mov.f32 %f19, 0f42FE0000;
div.approx.ftz.f32 %f3, %f18, %f19;
setp.eq.ftz.f32 %p8, %f18, 0f00000000;
@%p8 bra $L__BB1_5;
div.approx.ftz.f32 %f20, %f27, %f3;
mov.f32 %f21, 0f3F000000;
copysign.f32 %f22, %f20, %f21;
add.rz.ftz.f32 %f23, %f20, %f22;
cvt.rzi.f32.f32 %f28, %f23;
$L__BB1_5:
and.b64 %rd40, %rd20, -32;
sub.s64 %rd41, %rd3, %rd40;
cvta.to.global.u64 %rd42, %rd6;
cvt.rzi.ftz.s32.f32 %r35, %f28;
cvt.s32.s8 %r36, %r35;
redux.sync.add.s32 %r2, %r36, %r21;
mul.lo.s64 %rd43, %rd4, 36;
add.s64 %rd44, %rd42, %rd43;
add.s64 %rd45, %rd44, %rd41;
st.global.u8 [%rd45+4], %r35;
setp.gt.s64 %p9, %rd41, 0;
@%p9 bra $L__BB1_7;
cvt.rn.f32.s32 %f26, %r2;
mul.ftz.f32 %f25, %f3, %f26;
{ cvt.rn.f16.f32 %rs2, %f25;}
{ cvt.rn.f16.f32 %rs1, %f3;}
st.global.v2.u16 [%rd44], {%rs1, %rs2};
$L__BB1_7:
ret;
}

.entry _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii(
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_0,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_1,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_2,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_3,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_4,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_5,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_6,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_7,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_8,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_9,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_10
)
{
.reg .pred %p<8>;
.reg .b16 %rs<5>;
.reg .f32 %f<54>;
.reg .b32 %r<31>;
.reg .b64 %rd<55>;
ld.param.u64 %rd7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_0];
ld.param.u64 %rd8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_1];
ld.param.u64 %rd13, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_2];
ld.param.u64 %rd9, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_3];
ld.param.u64 %rd10, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_4];
ld.param.u64 %rd11, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_5];
ld.param.u64 %rd12, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_6];
ld.param.u64 %rd14, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_7];
ld.param.u32 %r5, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_8];
ld.param.u32 %r6, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_9];
cvta.to.global.u64 %rd1, %rd13;
mov.u32 %r7, %ntid.x;
cvt.u64.u32 %rd2, %r7;
mov.u32 %r8, %ctaid.y;
mul.wide.u32 %rd15, %r7, %r8;
mov.u32 %r9, %tid.x;
cvt.u64.u32 %rd16, %r9;
add.s64 %rd3, %rd15, %rd16;
shl.b64 %rd4, %rd3, 2;
setp.ge.s64 %p1, %rd4, %rd14;
@%p1 bra $L__BB5_7;
mov.u32 %r1, %ctaid.z;
mov.u32 %r2, %ctaid.x;
setp.eq.s64 %p2, %rd8, 0;
mov.u32 %r30, %r2;
@%p2 bra $L__BB5_3;
cvta.to.global.u64 %rd17, %rd8;
mul.wide.u32 %rd18, %r2, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r30, [%rd19];
$L__BB5_3:
and.b64 %rd5, %rd4, 124;
setp.ge.s64 %p3, %rd4, %rd9;
mov.f32 %f50, 0f00000000;
mov.f32 %f51, %f50;
mov.f32 %f52, %f50;
mov.f32 %f53, %f50;
@%p3 bra $L__BB5_5;
div.u32 %r10, %r1, %r6;
mul.lo.s32 %r11, %r10, %r6;
sub.s32 %r12, %r1, %r11;
cvt.u64.u32 %rd20, %r12;
mul.lo.s64 %rd21, %rd20, %rd11;
add.s64 %rd22, %rd21, %rd4;
cvt.u64.u32 %rd23, %r10;
mul.lo.s64 %rd24, %rd23, %rd12;
add.s64 %rd25, %rd22, %rd24;
cvt.u64.u32 %rd26, %r30;
mul.lo.s64 %rd27, %rd26, %rd10;
add.s64 %rd28, %rd25, %rd27;
shr.s64 %rd29, %rd28, 63;
shr.u64 %rd30, %rd29, 62;
add.s64 %rd31, %rd28, %rd30;
cvta.to.global.u64 %rd32, %rd7;
shl.b64 %rd33, %rd31, 2;
and.b64 %rd34, %rd33, -16;
add.s64 %rd35, %rd32, %rd34;
ld.global.nc.v4.f32 {%f50, %f51, %f52, %f53}, [%rd35];
$L__BB5_5:
abs.ftz.f32 %f18, %f51;
abs.ftz.f32 %f19, %f50;
max.ftz.f32 %f20, %f19, %f18;
abs.ftz.f32 %f21, %f52;
max.ftz.f32 %f22, %f20, %f21;
abs.ftz.f32 %f23, %f53;
max.ftz.f32 %f24, %f22, %f23;
mov.b32 %r13, %f24;
mov.u32 %r14, 31;
mov.u32 %r15, 4;
mov.u32 %r16, -1;
shfl.sync.bfly.b32 %r17|%p4, %r13, %r15, %r14, %r16;
mov.b32 %f25, %r17;
max.ftz.f32 %f26, %f24, %f25;
mov.b32 %r18, %f26;
mov.u32 %r19, 2;
shfl.sync.bfly.b32 %r20|%p5, %r18, %r19, %r14, %r16;
mov.b32 %f27, %r20;
max.ftz.f32 %f28, %f26, %f27;
mov.b32 %r21, %f28;
mov.u32 %r22, 1;
shfl.sync.bfly.b32 %r23|%p6, %r21, %r22, %r14, %r16;
mov.b32 %f29, %r23;
max.ftz.f32 %f30, %f28, %f29;
mov.f32 %f31, 0f42FE0000;
div.approx.ftz.f32 %f9, %f31, %f30;
mul.ftz.f32 %f32, %f50, %f9;
mov.f32 %f33, 0f3F000000;
copysign.f32 %f34, %f32, %f33;
add.rz.ftz.f32 %f35, %f32, %f34;
cvt.rzi.f32.f32 %f36, %f35;
cvt.rzi.ftz.s32.f32 %r24, %f36;
mul.ftz.f32 %f37, %f51, %f9;
copysign.f32 %f38, %f37, %f33;
add.rz.ftz.f32 %f39, %f37, %f38;
cvt.rzi.f32.f32 %f40, %f39;
cvt.rzi.ftz.s32.f32 %r25, %f40;
mul.ftz.f32 %f41, %f52, %f9;
copysign.f32 %f42, %f41, %f33;
add.rz.ftz.f32 %f43, %f41, %f42;
cvt.rzi.f32.f32 %f44, %f43;
cvt.rzi.ftz.s32.f32 %r26, %f44;
mul.ftz.f32 %f45, %f53, %f9;
copysign.f32 %f46, %f45, %f33;
add.rz.ftz.f32 %f47, %f45, %f46;
cvt.rzi.f32.f32 %f48, %f47;
cvt.rzi.ftz.s32.f32 %r27, %f48;
mov.u32 %r28, %nctaid.x;
mov.u32 %r29, %nctaid.y;
mul.wide.u32 %rd36, %r28, %r29;
mul.lo.s64 %rd37, %rd36, %rd2;
shr.u64 %rd38, %rd37, 5;
cvt.u64.u32 %rd39, %r1;
mul.lo.s64 %rd40, %rd38, %rd39;
cvt.s64.s32 %rd41, %r5;
shr.u64 %rd42, %rd3, 5;
mul.lo.s64 %rd43, %rd42, %rd41;
cvt.u64.u32 %rd44, %r2;
add.s64 %rd45, %rd40, %rd44;
add.s64 %rd6, %rd45, %rd43;
mul.lo.s64 %rd46, %rd6, 144;
add.s64 %rd47, %rd1, %rd46;
add.s64 %rd48, %rd47, %rd5;
cvt.u16.u32 %rs1, %r27;
cvt.u16.u32 %rs2, %r26;
cvt.u16.u32 %rs3, %r25;
cvt.u16.u32 %rs4, %r24;
st.global.v4.u8 [%rd48+16], {%rs4, %rs3, %rs2, %rs1};
and.b64 %rd49, %rd3, 7;
setp.ne.s64 %p7, %rd49, 0;
@%p7 bra $L__BB5_7;
shr.u64 %rd52, %rd5, 3;
and.b64 %rd53, %rd52, 12;
add.s64 %rd54, %rd47, %rd53;
rcp.approx.ftz.f32 %f49, %f9;
st.global.f32 [%rd54], %f49;
$L__BB5_7:
ret;
}

.entry _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii(
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_0,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_1,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_2,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_3,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_4,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_5,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_6,
.param .u64 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_7,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_8,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_9,
.param .u32 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_10
)
{
.reg .pred %p<11>;
.reg .b16 %rs<7>;
.reg .f32 %f<56>;
.reg .b32 %r<44>;
.reg .b64 %rd<55>;
ld.param.u64 %rd7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_0];
ld.param.u64 %rd8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_1];
ld.param.u64 %rd13, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_2];
ld.param.u64 %rd9, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_3];
ld.param.u64 %rd10, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_4];
ld.param.u64 %rd11, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_5];
ld.param.u64 %rd12, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_6];
ld.param.u64 %rd14, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_7];
ld.param.u32 %r6, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_8];
ld.param.u32 %r7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_9];
cvta.to.global.u64 %rd1, %rd13;
mov.u32 %r8, %ntid.x;
cvt.u64.u32 %rd2, %r8;
mov.u32 %r9, %ctaid.y;
mul.wide.u32 %rd15, %r8, %r9;
mov.u32 %r10, %tid.x;
cvt.u64.u32 %rd16, %r10;
add.s64 %rd3, %rd15, %rd16;
shl.b64 %rd4, %rd3, 2;
setp.ge.s64 %p1, %rd4, %rd14;
@%p1 bra $L__BB6_7;
mov.u32 %r1, %ctaid.z;
mov.u32 %r2, %ctaid.x;
setp.eq.s64 %p2, %rd8, 0;
mov.u32 %r43, %r2;
@%p2 bra $L__BB6_3;
cvta.to.global.u64 %rd17, %rd8;
mul.wide.u32 %rd18, %r2, 4;
add.s64 %rd19, %rd17, %rd18;
ld.global.nc.u32 %r43, [%rd19];
$L__BB6_3:
and.b64 %rd5, %rd4, 124;
setp.ge.s64 %p3, %rd4, %rd9;
mov.f32 %f52, 0f00000000;
mov.f32 %f53, %f52;
mov.f32 %f54, %f52;
mov.f32 %f55, %f52;
@%p3 bra $L__BB6_5;
div.u32 %r11, %r1, %r7;
mul.lo.s32 %r12, %r11, %r7;
sub.s32 %r13, %r1, %r12;
cvt.u64.u32 %rd20, %r13;
mul.lo.s64 %rd21, %rd20, %rd11;
add.s64 %rd22, %rd21, %rd4;
cvt.u64.u32 %rd23, %r11;
mul.lo.s64 %rd24, %rd23, %rd12;
add.s64 %rd25, %rd22, %rd24;
cvt.u64.u32 %rd26, %r43;
mul.lo.s64 %rd27, %rd26, %rd10;
add.s64 %rd28, %rd25, %rd27;
shr.s64 %rd29, %rd28, 63;
shr.u64 %rd30, %rd29, 62;
add.s64 %rd31, %rd28, %rd30;
cvta.to.global.u64 %rd32, %rd7;
shl.b64 %rd33, %rd31, 2;
and.b64 %rd34, %rd33, -16;
add.s64 %rd35, %rd32, %rd34;
ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd35];
$L__BB6_5:
abs.ftz.f32 %f18, %f53;
abs.ftz.f32 %f19, %f52;
max.ftz.f32 %f20, %f19, %f18;
abs.ftz.f32 %f21, %f54;
max.ftz.f32 %f22, %f20, %f21;
abs.ftz.f32 %f23, %f55;
max.ftz.f32 %f24, %f22, %f23;
mov.b32 %r14, %f24;
mov.u32 %r15, 31;
mov.u32 %r16, 4;
mov.u32 %r17, -1;
shfl.sync.bfly.b32 %r18|%p4, %r14, %r16, %r15, %r17;
mov.b32 %f25, %r18;
max.ftz.f32 %f26, %f24, %f25;
mov.b32 %r19, %f26;
mov.u32 %r20, 2;
shfl.sync.bfly.b32 %r21|%p5, %r19, %r20, %r15, %r17;
mov.b32 %f27, %r21;
max.ftz.f32 %f28, %f26, %f27;
mov.b32 %r22, %f28;
mov.u32 %r23, 1;
shfl.sync.bfly.b32 %r24|%p6, %r22, %r23, %r15, %r17;
mov.b32 %f29, %r24;
max.ftz.f32 %f30, %f28, %f29;
mov.f32 %f31, 0f42FE0000;
div.approx.ftz.f32 %f9, %f31, %f30;
mul.ftz.f32 %f32, %f52, %f9;
mov.f32 %f33, 0f3F000000;
copysign.f32 %f34, %f32, %f33;
add.rz.ftz.f32 %f35, %f32, %f34;
cvt.rzi.f32.f32 %f36, %f35;
cvt.rzi.ftz.s32.f32 %r25, %f36;
mul.ftz.f32 %f37, %f53, %f9;
copysign.f32 %f38, %f37, %f33;
add.rz.ftz.f32 %f39, %f37, %f38;
cvt.rzi.f32.f32 %f40, %f39;
cvt.rzi.ftz.s32.f32 %r26, %f40;
mul.ftz.f32 %f41, %f54, %f9;
copysign.f32 %f42, %f41, %f33;
add.rz.ftz.f32 %f43, %f41, %f42;
cvt.rzi.f32.f32 %f44, %f43;
cvt.rzi.ftz.s32.f32 %r27, %f44;
mul.ftz.f32 %f45, %f55, %f9;
copysign.f32 %f46, %f45, %f33;
add.rz.ftz.f32 %f47, %f45, %f46;
cvt.rzi.f32.f32 %f48, %f47;
cvt.rzi.ftz.s32.f32 %r28, %f48;
cvt.s32.s8 %r29, %r25;
cvt.s32.s8 %r30, %r26;
add.s32 %r31, %r30, %r29;
cvt.s32.s8 %r32, %r27;
add.s32 %r33, %r31, %r32;
cvt.s32.s8 %r34, %r28;
add.s32 %r35, %r33, %r34;
shfl.sync.bfly.b32 %r36|%p7, %r35, %r16, %r15, %r17;
add.s32 %r37, %r36, %r35;
shfl.sync.bfly.b32 %r38|%p8, %r37, %r20, %r15, %r17;
add.s32 %r39, %r38, %r37;
shfl.sync.bfly.b32 %r40|%p9, %r39, %r23, %r15, %r17;
add.s32 %r5, %r40, %r39;
mov.u32 %r41, %nctaid.x;
mov.u32 %r42, %nctaid.y;
mul.wide.u32 %rd36, %r41, %r42;
mul.lo.s64 %rd37, %rd36, %rd2;
shr.u64 %rd38, %rd37, 5;
cvt.u64.u32 %rd39, %r1;
mul.lo.s64 %rd40, %rd38, %rd39;
cvt.s64.s32 %rd41, %r6;
shr.u64 %rd42, %rd3, 5;
mul.lo.s64 %rd43, %rd42, %rd41;
cvt.u64.u32 %rd44, %r2;
add.s64 %rd45, %rd40, %rd44;
add.s64 %rd6, %rd45, %rd43;
mul.lo.s64 %rd46, %rd6, 144;
add.s64 %rd47, %rd1, %rd46;
add.s64 %rd48, %rd47, %rd5;
cvt.u16.u32 %rs1, %r28;
cvt.u16.u32 %rs2, %r27;
cvt.u16.u32 %rs3, %r26;
cvt.u16.u32 %rs4, %r25;
st.global.v4.u8 [%rd48+16], {%rs4, %rs3, %rs2, %rs1};
and.b64 %rd49, %rd3, 7;
setp.ne.s64 %p10, %rd49, 0;
@%p10 bra $L__BB6_7;
rcp.approx.ftz.f32 %f49, %f9;
cvt.rn.f32.s32 %f51, %r5;
mul.ftz.f32 %f50, %f49, %f51;
shr.u64 %rd52, %rd5, 3;
and.b64 %rd53, %rd52, 12;
add.s64 %rd54, %rd47, %rd53;
{ cvt.rn.f16.f32 %rs6, %f50;}
{ cvt.rn.f16.f32 %rs5, %f49;}
st.global.v2.u16 [%rd54], {%rs5, %rs6};
$L__BB6_7:
ret;
}

.entry _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_18,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_19,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_20,
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_21[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_22[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_23[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_24[12],
.param .f32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_25
)
{
.reg .pred %p<19>;
.reg .f32 %f<94>;
.reg .b32 %r<125>;
.reg .b64 %rd<46>;
ld.param.u64 %rd9, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
ld.param.u64 %rd10, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u32 %r27, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r28, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd11, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
ld.param.u64 %rd14, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9];
ld.param.u32 %r31, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+8];
ld.param.u32 %r30, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+4];
ld.param.u32 %r29, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14];
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r123, %ctaid.z;
setp.ge.s32 %p1, %r123, %r28;
@%p1 bra $L__BB75_12;
mov.u32 %r4, %ctaid.y;
cvt.s64.s32 %rd18, %r1;
mul.lo.s64 %rd1, %rd18, %rd11;
cvt.s64.s32 %rd2, %r2;
shr.u32 %r41, %r2, 3;
and.b32 %r42, %r41, 536870908;
mov.u32 %r43, s_sum;
add.s32 %r16, %r43, %r42;
and.b32 %r17, %r2, 31;
shl.b32 %r44, %r2, 2;
and.b32 %r45, %r44, 124;
add.s32 %r18, %r43, %r45;
cvta.to.global.u64 %rd3, %rd14;
cvta.to.global.u64 %rd4, %rd10;
cvta.to.global.u64 %rd5, %rd9;
mul.hi.u32 %r46, %r1, %r29;
add.s32 %r47, %r46, %r1;
shr.u32 %r48, %r47, %r30;
mul.lo.s32 %r49, %r48, %r31;
sub.s32 %r50, %r1, %r49;
$L__BB75_2:
setp.ge.s32 %p2, %r4, %r27;
@%p2 bra $L__BB75_11;
ld.param.u64 %rd43, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10];
ld.param.u64 %rd42, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12];
ld.param.u32 %r109, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+8];
ld.param.u32 %r108, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+4];
ld.param.u32 %r107, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16];
ld.param.u64 %rd41, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
cvt.s64.s32 %rd19, %r123;
mul.lo.s64 %rd20, %rd19, %rd41;
add.s64 %rd6, %rd20, %rd1;
mul.hi.u32 %r51, %r123, %r107;
add.s32 %r52, %r51, %r123;
shr.u32 %r53, %r52, %r108;
mul.lo.s32 %r54, %r53, %r109;
sub.s32 %r55, %r123, %r54;
cvt.u64.u32 %rd21, %r55;
mul.lo.s64 %rd7, %rd21, %rd42;
cvt.u64.u32 %rd22, %r50;
mul.lo.s64 %rd8, %rd22, %rd43;
mov.u32 %r124, %r4;
$L__BB75_4:
ld.param.u32 %r115, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
mov.u32 %r114, %tid.x;
shr.s32 %r113, %r115, 31;
shr.u32 %r112, %r113, 30;
add.s32 %r111, %r115, %r112;
shr.s32 %r110, %r111, 2;
setp.ge.s32 %p3, %r114, %r110;
mov.f32 %f89, 0f00000000;
@%p3 bra $L__BB75_6;
ld.param.u64 %rd44, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
cvt.s64.s32 %rd23, %r124;
mul.lo.s64 %rd24, %rd23, %rd44;
add.s64 %rd25, %rd6, %rd24;
shl.b64 %rd26, %rd25, 2;
add.s64 %rd27, %rd5, %rd26;
shl.b64 %rd28, %rd2, 4;
add.s64 %rd29, %rd27, %rd28;
ld.global.v4.f32 {%f85, %f86, %f87, %f88}, [%rd29];
mul.ftz.f32 %f33, %f86, %f86;
fma.rn.ftz.f32 %f34, %f85, %f85, %f33;
fma.rn.ftz.f32 %f35, %f87, %f87, %f34;
fma.rn.ftz.f32 %f36, %f88, %f88, %f35;
add.ftz.f32 %f89, %f36, 0f00000000;
$L__BB75_6:
mov.b32 %r56, %f89;
mov.u32 %r57, 31;
mov.u32 %r58, 16;
mov.u32 %r59, -1;
shfl.sync.bfly.b32 %r60|%p4, %r56, %r58, %r57, %r59;
mov.b32 %f37, %r60;
add.ftz.f32 %f38, %f89, %f37;
mov.b32 %r61, %f38;
mov.u32 %r62, 8;
shfl.sync.bfly.b32 %r63|%p5, %r61, %r62, %r57, %r59;
mov.b32 %f39, %r63;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r64, %f40;
mov.u32 %r65, 4;
shfl.sync.bfly.b32 %r66|%p6, %r64, %r65, %r57, %r59;
mov.b32 %f41, %r66;
add.ftz.f32 %f42, %f40, %f41;
mov.b32 %r67, %f42;
mov.u32 %r68, 2;
shfl.sync.bfly.b32 %r69|%p7, %r67, %r68, %r57, %r59;
mov.b32 %f43, %r69;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r70, %f44;
mov.u32 %r71, 1;
shfl.sync.bfly.b32 %r72|%p8, %r70, %r71, %r57, %r59;
mov.b32 %f45, %r72;
add.ftz.f32 %f20, %f44, %f45;
setp.ne.s32 %p9, %r17, 0;
@%p9 bra $L__BB75_8;
st.shared.f32 [%r16], %f20;
$L__BB75_8:
ld.param.u32 %r103, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
shr.s32 %r102, %r103, 31;
shr.u32 %r101, %r102, 30;
add.s32 %r100, %r103, %r101;
shr.s32 %r99, %r100, 2;
mov.u32 %r98, %tid.x;
setp.ge.s32 %p18, %r98, %r99;
bar.sync 0;
ld.shared.f32 %f46, [%r18];
mov.b32 %r73, %f46;
shfl.sync.bfly.b32 %r77|%p11, %r73, %r58, %r57, %r59;
mov.b32 %f47, %r77;
add.ftz.f32 %f48, %f46, %f47;
mov.b32 %r78, %f48;
shfl.sync.bfly.b32 %r80|%p12, %r78, %r62, %r57, %r59;
mov.b32 %f49, %r80;
add.ftz.f32 %f50, %f48, %f49;
mov.b32 %r81, %f50;
shfl.sync.bfly.b32 %r83|%p13, %r81, %r65, %r57, %r59;
mov.b32 %f51, %r83;
add.ftz.f32 %f52, %f50, %f51;
mov.b32 %r84, %f52;
shfl.sync.bfly.b32 %r86|%p14, %r84, %r68, %r57, %r59;
mov.b32 %f53, %r86;
add.ftz.f32 %f54, %f52, %f53;
mov.b32 %r87, %f54;
shfl.sync.bfly.b32 %r89|%p15, %r87, %r71, %r57, %r59;
mov.b32 %f55, %r89;
add.ftz.f32 %f21, %f54, %f55;
@%p18 bra $L__BB75_10;
ld.param.u32 %r122, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
mov.u32 %r121, %nctaid.x;
mul.lo.s32 %r120, %r123, %r27;
ld.param.u64 %rd45, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11];
ld.param.u32 %r119, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+8];
ld.param.u32 %r118, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+4];
ld.param.u32 %r117, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15];
ld.param.f32 %f76, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
cvt.rn.f32.s32 %f75, %r122;
mov.u32 %r116, %ctaid.x;
div.approx.ftz.f32 %f56, %f21, %f75;
add.ftz.f32 %f57, %f56, %f76;
rsqrt.approx.ftz.f32 %f58, %f57;
mul.hi.u32 %r90, %r124, %r117;
add.s32 %r91, %r90, %r124;
shr.u32 %r92, %r91, %r118;
mul.lo.s32 %r93, %r92, %r119;
sub.s32 %r94, %r124, %r93;
cvt.u64.u32 %rd30, %r94;
mul.lo.s64 %rd31, %rd30, %rd45;
add.s64 %rd32, %rd31, %rd8;
add.s64 %rd33, %rd32, %rd7;
shl.b64 %rd34, %rd33, 2;
add.s64 %rd35, %rd3, %rd34;
shl.b64 %rd36, %rd2, 4;
add.s64 %rd37, %rd35, %rd36;
ld.global.v4.f32 {%f59, %f60, %f61, %f62}, [%rd37];
mul.ftz.f32 %f67, %f85, %f58;
mul.ftz.f32 %f68, %f86, %f58;
mul.ftz.f32 %f69, %f87, %f58;
mul.ftz.f32 %f70, %f88, %f58;
add.s32 %r95, %r124, %r120;
mad.lo.s32 %r96, %r95, %r121, %r116;
mul.lo.s32 %r97, %r96, %r122;
mul.wide.s32 %rd38, %r97, 4;
add.s64 %rd39, %rd4, %rd38;
add.s64 %rd40, %rd39, %rd36;
mul.ftz.f32 %f71, %f70, %f62;
mul.ftz.f32 %f72, %f69, %f61;
mul.ftz.f32 %f73, %f68, %f60;
mul.ftz.f32 %f74, %f67, %f59;
st.global.v4.f32 [%rd40], {%f74, %f73, %f72, %f71};
$L__BB75_10:
mov.u32 %r104, %nctaid.y;
bar.sync 0;
add.s32 %r124, %r124, %r104;
setp.lt.s32 %p16, %r124, %r27;
@%p16 bra $L__BB75_4;
$L__BB75_11:
ld.param.u32 %r106, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
mov.u32 %r105, %nctaid.z;
add.s32 %r123, %r123, %r105;
setp.lt.s32 %p17, %r123, %r106;
@%p17 bra $L__BB75_2;
$L__BB75_12:
ret;
}
.visible .entry _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args(
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_0,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_1,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_2,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_3,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_4,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_5,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_6,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_7,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_8,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_9,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_10,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_11,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_12,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_13,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_14,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_15,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_16,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_17,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_18,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_19,
.param .align 4 .b8 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20[12],
.param .align 4 .b8 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_21[12],
.param .f32 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_22,
.param .u64 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_23,
.param .u32 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_24,
.param .align 8 .b8 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_25[208]
)
.maxntid 128, 1, 1
.minnctapersm 2
{
.reg .pred %p<10>;
.reg .f32 %f<200>;
.reg .b32 %r<83>;
.reg .b64 %rd<115>;
ld.param.u64 %rd18, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_0];
ld.param.u64 %rd19, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_1];
ld.param.u64 %rd20, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_2];
ld.param.u64 %rd21, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_3];
ld.param.u64 %rd22, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_4];
ld.param.u64 %rd36, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_5];
ld.param.u64 %rd23, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_6];
ld.param.u64 %rd25, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_8];
ld.param.u64 %rd26, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_9];
ld.param.u64 %rd27, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_11];
ld.param.u64 %rd28, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_12];
ld.param.u64 %rd29, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_13];
ld.param.u64 %rd30, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_14];
ld.param.u64 %rd31, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_15];
ld.param.u64 %rd32, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_16];
ld.param.u64 %rd33, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_17];
ld.param.u64 %rd34, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_18];
ld.param.u64 %rd35, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_19];
ld.param.u32 %r5, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_21+4];
ld.param.u32 %r4, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_21];
ld.param.u32 %r7, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20+8];
ld.param.u32 %r8, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20+4];
ld.param.u32 %r9, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20];
cvta.to.global.u64 %rd37, %rd36;
mov.u32 %r10, %tid.x;
shr.s32 %r11, %r10, 31;
shr.u32 %r12, %r11, 29;
add.s32 %r13, %r10, %r12;
shr.s32 %r1, %r13, 3;
and.b32 %r14, %r13, -8;
sub.s32 %r15, %r10, %r14;
mov.u32 %r16, %ntid.y;
mov.u32 %r17, %ctaid.z;
mov.u32 %r18, %tid.y;
mad.lo.s32 %r19, %r17, %r16, %r18;
shl.b32 %r20, %r19, 2;
add.s32 %r21, %r20, %r1;
mov.u32 %r22, %ctaid.x;
mul.hi.u32 %r23, %r22, %r9;
add.s32 %r24, %r23, %r22;
shr.u32 %r25, %r24, %r8;
mul.lo.s32 %r26, %r25, %r7;
mov.u32 %r27, %ctaid.y;
mul.hi.u32 %r28, %r27, %r4;
add.s32 %r2, %r28, %r27;
cvt.u64.u32 %rd38, %r27;
mul.lo.s64 %rd39, %rd38, %rd25;
shl.b64 %rd40, %rd39, 14;
shl.b32 %r29, %r22, 14;
cvt.u64.u32 %rd41, %r29;
shl.b32 %r30, %r21, 7;
cvt.s64.s32 %rd42, %r30;
add.s64 %rd43, %rd42, %rd41;
add.s64 %rd44, %rd43, %rd40;
cvt.s64.s32 %rd45, %r15;
add.s64 %rd46, %rd44, %rd45;
shl.b64 %rd47, %rd46, 2;
add.s64 %rd48, %rd37, %rd47;
ld.global.f32 %f184, [%rd48];
ld.global.f32 %f185, [%rd48+32];
ld.global.f32 %f186, [%rd48+64];
ld.global.f32 %f187, [%rd48+96];
ld.global.f32 %f188, [%rd48+128];
ld.global.f32 %f189, [%rd48+160];
ld.global.f32 %f190, [%rd48+192];
ld.global.f32 %f191, [%rd48+224];
ld.global.f32 %f192, [%rd48+256];
ld.global.f32 %f193, [%rd48+288];
ld.global.f32 %f194, [%rd48+320];
ld.global.f32 %f195, [%rd48+352];
ld.global.f32 %f196, [%rd48+384];
ld.global.f32 %f197, [%rd48+416];
ld.global.f32 %f198, [%rd48+448];
ld.global.f32 %f199, [%rd48+480];
sub.s32 %r3, %r22, %r26;
setp.lt.s64 %p1, %rd26, 1;
@%p1 bra $L__BB23_5;
shr.u32 %r31, %r2, %r5;
cvt.u64.u32 %rd50, %r31;
cvt.s64.s32 %rd51, %r21;
mul.lo.s64 %rd53, %rd35, %rd38;
cvt.u64.u32 %rd54, %r22;
mul.lo.s64 %rd55, %rd33, %rd54;
add.s64 %rd56, %rd53, %rd55;
cvta.to.global.u64 %rd57, %rd21;
shl.b64 %rd58, %rd56, 2;
add.s64 %rd114, %rd57, %rd58;
cvta.to.global.u64 %rd59, %rd22;
add.s64 %rd113, %rd59, %rd58;
mul.lo.s64 %rd60, %rd32, %rd38;
mul.lo.s64 %rd61, %rd30, %rd54;
add.s64 %rd62, %rd60, %rd61;
add.s64 %rd63, %rd62, %rd51;
cvta.to.global.u64 %rd64, %rd20;
shl.b64 %rd65, %rd63, 2;
add.s64 %rd112, %rd64, %rd65;
mul.lo.s64 %rd66, %rd29, %rd50;
shl.b64 %rd67, %rd66, 2;
cvt.u64.u32 %rd68, %r3;
mul.lo.s64 %rd69, %rd27, %rd68;
shl.b64 %rd70, %rd69, 2;
add.s64 %rd111, %rd67, %rd70;
mul.lo.s64 %rd72, %rd39, %rd26;
add.s64 %rd73, %rd72, %rd54;
shl.b64 %rd74, %rd73, 7;
add.s64 %rd75, %rd74, %rd51;
cvta.to.global.u64 %rd76, %rd23;
shl.b64 %rd77, %rd75, 2;
add.s64 %rd109, %rd76, %rd77;
mov.u64 %rd110, 0;
cvta.to.global.u64 %rd78, %rd19;
cvta.to.global.u64 %rd81, %rd18;
shl.b64 %rd85, %rd34, 2;
shl.b64 %rd86, %rd31, 2;
shl.b64 %rd87, %rd28, 2;
$L__BB23_2:
shl.b32 %r40, %r1, 3;
sub.s32 %r42, %r10, %r40;
mul.wide.s32 %rd79, %r42, 4;
add.s64 %rd80, %rd78, %rd79;
add.s64 %rd82, %rd81, %rd79;
setp.ne.s32 %p2, %r42, 0;
ld.global.f32 %f67, [%rd113];
add.s64 %rd83, %rd80, %rd111;
add.s64 %rd84, %rd82, %rd111;
ld.global.f32 %f68, [%rd84];
ld.global.f32 %f69, [%rd84+32];
ld.global.f32 %f70, [%rd84+64];
ld.global.f32 %f71, [%rd84+96];
ld.global.f32 %f72, [%rd84+128];
ld.global.f32 %f73, [%rd84+160];
ld.global.f32 %f74, [%rd84+192];
ld.global.f32 %f75, [%rd84+224];
ld.global.f32 %f76, [%rd84+256];
ld.global.f32 %f77, [%rd84+288];
ld.global.f32 %f78, [%rd84+320];
ld.global.f32 %f79, [%rd84+352];
ld.global.f32 %f80, [%rd84+384];
ld.global.f32 %f81, [%rd84+416];
ld.global.f32 %f82, [%rd84+448];
ld.global.f32 %f83, [%rd84+480];
ld.global.f32 %f84, [%rd114];
mul.ftz.f32 %f85, %f84, 0f3FB8AA3B;
ld.global.f32 %f86, [%rd83];
fma.rn.ftz.f32 %f87, %f184, %f86, 0f00000000;
ld.global.f32 %f88, [%rd83+32];
fma.rn.ftz.f32 %f89, %f185, %f88, %f87;
ld.global.f32 %f90, [%rd83+64];
fma.rn.ftz.f32 %f91, %f186, %f90, %f89;
ld.global.f32 %f92, [%rd83+96];
fma.rn.ftz.f32 %f93, %f187, %f92, %f91;
ld.global.f32 %f94, [%rd83+128];
fma.rn.ftz.f32 %f95, %f188, %f94, %f93;
ld.global.f32 %f96, [%rd83+160];
fma.rn.ftz.f32 %f97, %f189, %f96, %f95;
ld.global.f32 %f98, [%rd83+192];
fma.rn.ftz.f32 %f99, %f190, %f98, %f97;
ld.global.f32 %f100, [%rd83+224];
fma.rn.ftz.f32 %f101, %f191, %f100, %f99;
ld.global.f32 %f102, [%rd83+256];
fma.rn.ftz.f32 %f103, %f192, %f102, %f101;
ld.global.f32 %f104, [%rd83+288];
fma.rn.ftz.f32 %f105, %f193, %f104, %f103;
ld.global.f32 %f106, [%rd83+320];
fma.rn.ftz.f32 %f107, %f194, %f106, %f105;
ld.global.f32 %f108, [%rd83+352];
fma.rn.ftz.f32 %f109, %f195, %f108, %f107;
ld.global.f32 %f110, [%rd83+384];
fma.rn.ftz.f32 %f111, %f196, %f110, %f109;
ld.global.f32 %f112, [%rd83+416];
fma.rn.ftz.f32 %f113, %f197, %f112, %f111;
ld.global.f32 %f114, [%rd83+448];
fma.rn.ftz.f32 %f115, %f198, %f114, %f113;
ld.global.f32 %f116, [%rd83+480];
fma.rn.ftz.f32 %f117, %f199, %f116, %f115;
mov.b32 %r43, %f117;
mov.u32 %r44, 6175;
mov.u32 %r45, 4;
mov.u32 %r46, -1;
shfl.sync.bfly.b32 %r47|%p3, %r43, %r45, %r44, %r46;
mov.b32 %f118, %r47;
add.ftz.f32 %f119, %f117, %f118;
mov.b32 %r48, %f119;
mov.u32 %r49, 2;
shfl.sync.bfly.b32 %r50|%p4, %r48, %r49, %r44, %r46;
mov.b32 %f120, %r50;
add.ftz.f32 %f121, %f119, %f120;
mov.b32 %r51, %f121;
mov.u32 %r52, 1;
shfl.sync.bfly.b32 %r53|%p5, %r51, %r52, %r44, %r46;
mov.b32 %f122, %r53;
add.ftz.f32 %f123, %f121, %f122;
ex2.approx.ftz.f32 %f124, %f85;
mul.ftz.f32 %f125, %f124, %f123;
ld.global.f32 %f126, [%rd112];
sub.ftz.f32 %f127, %f126, %f125;
mul.ftz.f32 %f128, %f67, %f127;
mul.ftz.f32 %f129, %f128, %f86;
fma.rn.ftz.f32 %f184, %f124, %f184, %f129;
fma.rn.ftz.f32 %f130, %f184, %f68, 0f00000000;
mul.ftz.f32 %f131, %f128, %f88;
fma.rn.ftz.f32 %f185, %f124, %f185, %f131;
fma.rn.ftz.f32 %f132, %f185, %f69, %f130;
mul.ftz.f32 %f133, %f128, %f90;
fma.rn.ftz.f32 %f186, %f124, %f186, %f133;
fma.rn.ftz.f32 %f134, %f186, %f70, %f132;
mul.ftz.f32 %f135, %f128, %f92;
fma.rn.ftz.f32 %f187, %f124, %f187, %f135;
fma.rn.ftz.f32 %f136, %f187, %f71, %f134;
mul.ftz.f32 %f137, %f128, %f94;
fma.rn.ftz.f32 %f188, %f124, %f188, %f137;
fma.rn.ftz.f32 %f138, %f188, %f72, %f136;
mul.ftz.f32 %f139, %f128, %f96;
fma.rn.ftz.f32 %f189, %f124, %f189, %f139;
fma.rn.ftz.f32 %f140, %f189, %f73, %f138;
mul.ftz.f32 %f141, %f128, %f98;
fma.rn.ftz.f32 %f190, %f124, %f190, %f141;
fma.rn.ftz.f32 %f142, %f190, %f74, %f140;
mul.ftz.f32 %f143, %f128, %f100;
fma.rn.ftz.f32 %f191, %f124, %f191, %f143;
fma.rn.ftz.f32 %f144, %f191, %f75, %f142;
mul.ftz.f32 %f145, %f128, %f102;
fma.rn.ftz.f32 %f192, %f124, %f192, %f145;
fma.rn.ftz.f32 %f146, %f192, %f76, %f144;
mul.ftz.f32 %f147, %f128, %f104;
fma.rn.ftz.f32 %f193, %f124, %f193, %f147;
fma.rn.ftz.f32 %f148, %f193, %f77, %f146;
mul.ftz.f32 %f149, %f128, %f106;
fma.rn.ftz.f32 %f194, %f124, %f194, %f149;
fma.rn.ftz.f32 %f150, %f194, %f78, %f148;
mul.ftz.f32 %f151, %f128, %f108;
fma.rn.ftz.f32 %f195, %f124, %f195, %f151;
fma.rn.ftz.f32 %f152, %f195, %f79, %f150;
mul.ftz.f32 %f153, %f128, %f110;
fma.rn.ftz.f32 %f196, %f124, %f196, %f153;
fma.rn.ftz.f32 %f154, %f196, %f80, %f152;
mul.ftz.f32 %f155, %f128, %f112;
fma.rn.ftz.f32 %f197, %f124, %f197, %f155;
fma.rn.ftz.f32 %f156, %f197, %f81, %f154;
mul.ftz.f32 %f157, %f128, %f114;
fma.rn.ftz.f32 %f198, %f124, %f198, %f157;
fma.rn.ftz.f32 %f158, %f198, %f82, %f156;
mul.ftz.f32 %f159, %f128, %f116;
fma.rn.ftz.f32 %f199, %f124, %f199, %f159;
fma.rn.ftz.f32 %f160, %f199, %f83, %f158;
mov.b32 %r54, %f160;
shfl.sync.bfly.b32 %r55|%p6, %r54, %r45, %r44, %r46;
mov.b32 %f161, %r55;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r56, %f162;
shfl.sync.bfly.b32 %r57|%p7, %r56, %r49, %r44, %r46;
mov.b32 %f163, %r57;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r58, %f164;
shfl.sync.bfly.b32 %r59|%p8, %r58, %r52, %r44, %r46;
mov.b32 %f165, %r59;
add.ftz.f32 %f49, %f164, %f165;
@%p2 bra $L__BB23_4;
ld.param.f32 %f167, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_22];
mul.ftz.f32 %f166, %f49, %f167;
st.global.f32 [%rd109], %f166;
$L__BB23_4:
ld.param.u64 %rd104, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_8];
ld.param.u64 %rd103, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_9];
add.s64 %rd114, %rd114, %rd85;
add.s64 %rd113, %rd113, %rd85;
add.s64 %rd112, %rd112, %rd86;
add.s64 %rd111, %rd111, %rd87;
shl.b64 %rd88, %rd104, 9;
add.s64 %rd109, %rd109, %rd88;
add.s64 %rd110, %rd110, 1;
setp.lt.s64 %p9, %rd110, %rd103;
@%p9 bra $L__BB23_2;
$L__BB23_5:
ld.param.u64 %rd108, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_7];
mov.u32 %r82, %tid.y;
mov.u32 %r81, %ntid.y;
mov.u32 %r80, %ctaid.z;
mad.lo.s32 %r79, %r80, %r81, %r82;
shl.b32 %r78, %r79, 2;
add.s32 %r77, %r78, %r1;
shl.b32 %r76, %r77, 7;
mov.u32 %r75, %ctaid.y;
ld.param.u64 %rd107, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_8];
cvt.u64.u32 %rd106, %r75;
mul.lo.s64 %rd105, %rd106, %rd107;
mov.u32 %r74, %ctaid.x;
shl.b32 %r60, %r1, 3;
sub.s32 %r62, %r10, %r60;
add.s32 %r70, %r76, %r62;
cvt.s64.s32 %rd89, %r70;
cvt.u64.u32 %rd92, %r74;
add.s64 %rd93, %rd105, %rd92;
shl.b64 %rd94, %rd93, 14;
add.s64 %rd95, %rd94, %rd89;
cvta.to.global.u64 %rd96, %rd108;
shl.b64 %rd97, %rd95, 2;
add.s64 %rd98, %rd96, %rd97;
st.global.f32 [%rd98], %f184;
add.s32 %r73, %r70, 8;
cvt.s64.s32 %rd99, %r73;
add.s64 %rd100, %rd94, %rd99;
shl.b64 %rd101, %rd100, 2;
add.s64 %rd102, %rd96, %rd101;
st.global.f32 [%rd102], %f185;
st.global.f32 [%rd102+32], %f186;
st.global.f32 [%rd102+64], %f187;
st.global.f32 [%rd102+96], %f188;
st.global.f32 [%rd102+128], %f189;
st.global.f32 [%rd102+160], %f190;
st.global.f32 [%rd102+192], %f191;
st.global.f32 [%rd102+224], %f192;
st.global.f32 [%rd102+256], %f193;
st.global.f32 [%rd102+288], %f194;
st.global.f32 [%rd102+320], %f195;
st.global.f32 [%rd102+352], %f196;
st.global.f32 [%rd102+384], %f197;
st.global.f32 [%rd102+416], %f198;
st.global.f32 [%rd102+448], %f199;
ret;
}
)PTX"
