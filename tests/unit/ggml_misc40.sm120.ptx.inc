R"PTX(.version 9.0
.target sm_120a
.address_size 64

.extern .shared .align 16 .b8 s_sum[];

.entry _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3(
.param .u64 .ptr .align 1 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_0,
.param .u64 .ptr .align 1 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_1,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_2,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_3,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_4,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_5,
.param .u64 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_6,
.param .u32 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_7,
.param .align 4 .b8 _Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<10>;
.reg .b16 %rs<3>;
.reg .b32 %r<28>;
.reg .b32 %f<29>;
.reg .b64 %rd<31>;
ld.param.u32 %r5, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8+8];
ld.param.u32 %r4, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8+4];
ld.param.u32 %r3, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_8];
ld.param.u64 %rd7, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_0];
ld.param.u64 %rd8, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_1];
ld.param.u64 %rd9, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_2];
ld.param.u64 %rd10, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_3];
ld.param.u64 %rd11, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_4];
ld.param.u64 %rd12, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_5];
ld.param.u64 %rd13, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_6];
ld.param.u32 %r2, [_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3_param_7];
griddepcontrol.launch_dependents;
mov.u32 %r6, %ntid.x;
mov.u32 %r7, %ctaid.x;
mul.wide.u32 %rd14, %r6, %r7;
mov.u32 %r8, %tid.x;
cvt.u64.u32 %rd15, %r8;
add.s64 %rd1, %rd14, %rd15;
setp.ge.s64 %p1, %rd1, %rd13;
@%p1 bra $L__BB1_7;
mov.u32 %r9, %ctaid.z;
mul.hi.u32 %r10, %r9, %r3;
add.s32 %r11, %r10, %r9;
shr.u32 %r12, %r11, %r4;
cvt.u64.u32 %rd2, %r12;
cvt.u64.u32 %rd16, %r9;
mul.wide.u32 %rd17, %r12, %r5;
sub.s64 %rd3, %rd16, %rd17;
mov.u32 %r13, %ctaid.y;
cvt.u64.u32 %rd4, %r13;
mul.wide.u32 %rd18, %r2, %r9;
add.s64 %rd19, %rd18, %rd4;
mad.lo.s64 %rd5, %rd19, %rd13, %rd1;
griddepcontrol.wait;
setp.ge.s64 %p2, %rd1, %rd9;
mov.f32 %f27, 0f00000000;
@%p2 bra $L__BB1_3;
mad.lo.s64 %rd20, %rd10, %rd4, %rd1;
mad.lo.s64 %rd21, %rd12, %rd2, %rd20;
mad.lo.s64 %rd22, %rd3, %rd11, %rd21;
cvta.to.global.u64 %rd23, %rd7;
shl.b64 %rd24, %rd22, 2;
add.s64 %rd25, %rd23, %rd24;
ld.global.f32 %f27, [%rd25];
$L__BB1_3:
abs.ftz.f32 %f8, %f27;
mov.b32 %r14, %f8;
shfl.sync.bfly.b32	%r15|%p3, %r14, 16, 31, -1;
mov.b32 %f9, %r15;
max.ftz.f32 %f10, %f8, %f9;
mov.b32 %r16, %f10;
shfl.sync.bfly.b32	%r17|%p4, %r16, 8, 31, -1;
mov.b32 %f11, %r17;
max.ftz.f32 %f12, %f10, %f11;
mov.b32 %r18, %f12;
shfl.sync.bfly.b32	%r19|%p5, %r18, 4, 31, -1;
mov.b32 %f13, %r19;
max.ftz.f32 %f14, %f12, %f13;
mov.b32 %r20, %f14;
shfl.sync.bfly.b32	%r21|%p6, %r20, 2, 31, -1;
mov.b32 %f15, %r21;
max.ftz.f32 %f16, %f14, %f15;
mov.b32 %r22, %f16;
shfl.sync.bfly.b32	%r23|%p7, %r22, 1, 31, -1;
mov.b32 %f17, %r23;
max.ftz.f32 %f18, %f16, %f17;
mov.f32 %f19, 0f42FE0000;
div.approx.ftz.f32 %f3, %f18, %f19;
setp.eq.ftz.f32 %p8, %f18, 0f00000000;
mov.f32 %f28, 0f00000000;
@%p8 bra $L__BB1_5;
div.approx.ftz.f32 %f20, %f27, %f3;
mov.f32 %f21, 0f3F000000;
copysign.f32 %f22, %f20, %f21;
add.rz.ftz.f32 %f23, %f20, %f22;
cvt.rzi.f32.f32 %f28, %f23;
$L__BB1_5:
and.b64 %rd26, %rd5, 31;
cvt.rzi.ftz.s32.f32 %r24, %f28;
cvt.s32.s8 %r25, %r24;
mov.b32 %r26, -1;
redux.sync.add.s32 %r1, %r25, %r26;
cvta.to.global.u64 %rd27, %rd8;
shr.u64 %rd28, %rd5, 5;
mad.lo.s64 %rd29, %rd28, 36, %rd27;
add.s64 %rd6, %rd29, 4;
add.s64 %rd30, %rd6, %rd26;
st.global.u8 [%rd30], %r24;
setp.ne.s64 %p9, %rd26, 0;
@%p9 bra $L__BB1_7;
{ cvt.rn.f16.f32 %rs1, %f3;}
cvt.rn.f32.s32 %f26, %r1;
mul.ftz.f32 %f25, %f3, %f26;
{ cvt.rn.f16.f32 %rs2, %f25;}
mov.b32 %r27, {%rs1, %rs2};
st.global.u32 [%rd6+-4], %r27;
$L__BB1_7:
ret;
}

.entry _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii(
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_0,
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_1,
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_2,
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
.reg .b32 %r<32>;
.reg .b32 %f<47>;
.reg .b64 %rd<47>;
ld.param.u64 %rd7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_0];
ld.param.u64 %rd8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_1];
ld.param.u64 %rd9, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_2];
ld.param.u64 %rd10, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_3];
ld.param.u64 %rd11, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_4];
ld.param.u64 %rd12, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_5];
ld.param.u64 %rd13, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_6];
ld.param.u64 %rd14, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_7];
ld.param.u32 %r7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_8];
ld.param.u32 %r8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii_param_9];
mov.u32 %r1, %ntid.x;
mov.u32 %r9, %ctaid.y;
mov.u32 %r10, %tid.x;
mad.lo.s32 %r11, %r1, %r9, %r10;
shl.b32 %r12, %r11, 2;
cvt.u64.u32 %rd1, %r12;
setp.le.s64 %p1, %rd14, %rd1;
@%p1 bra $L__BB5_8;
griddepcontrol.wait;
mov.u32 %r2, %ctaid.z;
rem.u32 %r3, %r2, %r8;
setp.eq.s64 %p2, %rd8, 0;
@%p2 bra $L__BB5_3;
mov.u32 %r13, %ctaid.x;
cvta.to.global.u64 %rd15, %rd8;
mul.wide.u32 %rd16, %r13, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.nc.u32 %r31, [%rd17];
bra.uni $L__BB5_4;
$L__BB5_3:
mov.u32 %r31, %ctaid.x;
$L__BB5_4:
cvt.u64.u32 %rd18, %r31;
div.u32 %r14, %r2, %r8;
cvt.u64.u32 %rd19, %r14;
mul.lo.s64 %rd2, %rd13, %rd19;
cvt.u64.u32 %rd20, %r3;
mul.lo.s64 %rd3, %rd12, %rd20;
mul.lo.s64 %rd4, %rd11, %rd18;
and.b64 %rd5, %rd1, 124;
setp.le.s64 %p3, %rd10, %rd1;
mov.f32 %f43, 0f00000000;
mov.f32 %f44, %f43;
mov.f32 %f45, %f43;
mov.f32 %f46, %f43;
@%p3 bra $L__BB5_6;
add.s64 %rd21, %rd3, %rd1;
add.s64 %rd22, %rd21, %rd2;
add.s64 %rd23, %rd22, %rd4;
shr.s64 %rd24, %rd23, 63;
shr.u64 %rd25, %rd24, 62;
add.s64 %rd26, %rd23, %rd25;
cvta.to.global.u64 %rd27, %rd7;
shl.b64 %rd28, %rd26, 2;
and.b64 %rd29, %rd28, -16;
add.s64 %rd30, %rd27, %rd29;
ld.global.nc.v4.f32 {%f43, %f44, %f45, %f46}, [%rd30];
$L__BB5_6:
abs.ftz.f32 %f11, %f43;
abs.ftz.f32 %f12, %f44;
max.ftz.f32 %f13, %f11, %f12;
abs.ftz.f32 %f14, %f45;
max.ftz.f32 %f15, %f13, %f14;
abs.ftz.f32 %f16, %f46;
max.ftz.f32 %f17, %f15, %f16;
mov.b32 %r15, %f17;
shfl.sync.bfly.b32	%r16|%p4, %r15, 4, 31, -1;
mov.b32 %f18, %r16;
max.ftz.f32 %f19, %f17, %f18;
mov.b32 %r17, %f19;
shfl.sync.bfly.b32	%r18|%p5, %r17, 2, 31, -1;
mov.b32 %f20, %r18;
max.ftz.f32 %f21, %f19, %f20;
mov.b32 %r19, %f21;
shfl.sync.bfly.b32	%r20|%p6, %r19, 1, 31, -1;
mov.b32 %f22, %r20;
max.ftz.f32 %f23, %f21, %f22;
mov.f32 %f24, 0f42FE0000;
div.approx.ftz.f32 %f9, %f24, %f23;
mul.ftz.f32 %f25, %f43, %f9;
mov.f32 %f26, 0f3F000000;
copysign.f32 %f27, %f25, %f26;
add.rz.ftz.f32 %f28, %f25, %f27;
cvt.rzi.f32.f32 %f29, %f28;
cvt.rzi.ftz.s32.f32 %r21, %f29;
mul.ftz.f32 %f30, %f44, %f9;
copysign.f32 %f31, %f30, %f26;
add.rz.ftz.f32 %f32, %f30, %f31;
cvt.rzi.f32.f32 %f33, %f32;
cvt.rzi.ftz.s32.f32 %r22, %f33;
mul.ftz.f32 %f34, %f45, %f9;
copysign.f32 %f35, %f34, %f26;
add.rz.ftz.f32 %f36, %f34, %f35;
cvt.rzi.f32.f32 %f37, %f36;
cvt.rzi.ftz.s32.f32 %r23, %f37;
mul.ftz.f32 %f38, %f46, %f9;
copysign.f32 %f39, %f38, %f26;
add.rz.ftz.f32 %f40, %f38, %f39;
cvt.rzi.f32.f32 %f41, %f40;
cvt.rzi.ftz.s32.f32 %r24, %f41;
cvt.u64.u32 %rd31, %r2;
mov.u32 %r25, %nctaid.x;
mov.u32 %r26, %nctaid.y;
mul.wide.u32 %rd32, %r25, %r26;
cvt.u64.u32 %rd33, %r1;
mul.lo.s64 %rd34, %rd32, %rd33;
shr.u64 %rd35, %rd34, 5;
cvt.s64.s32 %rd36, %r7;
shr.u64 %rd37, %rd1, 7;
mov.u32 %r27, %ctaid.x;
cvt.u64.u32 %rd38, %r27;
mad.lo.s64 %rd39, %rd35, %rd31, %rd38;
mad.lo.s64 %rd40, %rd37, %rd36, %rd39;
cvta.to.global.u64 %rd41, %rd9;
mad.lo.s64 %rd42, %rd40, 144, %rd41;
add.s64 %rd6, %rd42, 16;
add.s64 %rd43, %rd6, %rd5;
prmt.b32 %r28, %r23, %r24, 0x3340U;
prmt.b32 %r29, %r21, %r22, 0x3340U;
prmt.b32 %r30, %r29, %r28, 0x5410U;
st.global.u32 [%rd43], %r30;
and.b64 %rd44, %rd1, 28;
setp.ne.s64 %p7, %rd44, 0;
@%p7 bra $L__BB5_8;
rcp.approx.ftz.f32 %f42, %f9;
shr.u64 %rd45, %rd5, 3;
add.s64 %rd46, %rd45, %rd6;
st.global.f32 [%rd46+-16], %f42;
$L__BB5_8:
ret;
}

.entry _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii(
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_0,
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_1,
.param .u64 .ptr .align 1 _Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_2,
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
.reg .b16 %rs<3>;
.reg .b32 %r<46>;
.reg .b32 %f<49>;
.reg .b64 %rd<47>;
ld.param.u64 %rd7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_0];
ld.param.u64 %rd8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_1];
ld.param.u64 %rd9, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_2];
ld.param.u64 %rd10, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_3];
ld.param.u64 %rd11, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_4];
ld.param.u64 %rd12, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_5];
ld.param.u64 %rd13, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_6];
ld.param.u64 %rd14, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_7];
ld.param.u32 %r7, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_8];
ld.param.u32 %r8, [_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii_param_9];
mov.u32 %r1, %ntid.x;
mov.u32 %r9, %ctaid.y;
mov.u32 %r10, %tid.x;
mad.lo.s32 %r11, %r1, %r9, %r10;
shl.b32 %r12, %r11, 2;
cvt.u64.u32 %rd1, %r12;
setp.le.s64 %p1, %rd14, %rd1;
@%p1 bra $L__BB6_8;
griddepcontrol.wait;
mov.u32 %r2, %ctaid.z;
rem.u32 %r3, %r2, %r8;
setp.eq.s64 %p2, %rd8, 0;
@%p2 bra $L__BB6_3;
mov.u32 %r13, %ctaid.x;
cvta.to.global.u64 %rd15, %rd8;
mul.wide.u32 %rd16, %r13, 4;
add.s64 %rd17, %rd15, %rd16;
ld.global.nc.u32 %r45, [%rd17];
bra.uni $L__BB6_4;
$L__BB6_3:
mov.u32 %r45, %ctaid.x;
$L__BB6_4:
cvt.u64.u32 %rd18, %r45;
div.u32 %r14, %r2, %r8;
cvt.u64.u32 %rd19, %r14;
mul.lo.s64 %rd2, %rd13, %rd19;
cvt.u64.u32 %rd20, %r3;
mul.lo.s64 %rd3, %rd12, %rd20;
mul.lo.s64 %rd4, %rd11, %rd18;
and.b64 %rd5, %rd1, 124;
setp.le.s64 %p3, %rd10, %rd1;
mov.f32 %f45, 0f00000000;
mov.f32 %f46, %f45;
mov.f32 %f47, %f45;
mov.f32 %f48, %f45;
@%p3 bra $L__BB6_6;
add.s64 %rd21, %rd3, %rd1;
add.s64 %rd22, %rd21, %rd2;
add.s64 %rd23, %rd22, %rd4;
shr.s64 %rd24, %rd23, 63;
shr.u64 %rd25, %rd24, 62;
add.s64 %rd26, %rd23, %rd25;
cvta.to.global.u64 %rd27, %rd7;
shl.b64 %rd28, %rd26, 2;
and.b64 %rd29, %rd28, -16;
add.s64 %rd30, %rd27, %rd29;
ld.global.nc.v4.f32 {%f45, %f46, %f47, %f48}, [%rd30];
$L__BB6_6:
abs.ftz.f32 %f12, %f45;
abs.ftz.f32 %f13, %f46;
max.ftz.f32 %f14, %f12, %f13;
abs.ftz.f32 %f15, %f47;
max.ftz.f32 %f16, %f14, %f15;
abs.ftz.f32 %f17, %f48;
max.ftz.f32 %f18, %f16, %f17;
mov.b32 %r15, %f18;
shfl.sync.bfly.b32	%r16|%p4, %r15, 4, 31, -1;
mov.b32 %f19, %r16;
max.ftz.f32 %f20, %f18, %f19;
mov.b32 %r17, %f20;
shfl.sync.bfly.b32	%r18|%p5, %r17, 2, 31, -1;
mov.b32 %f21, %r18;
max.ftz.f32 %f22, %f20, %f21;
mov.b32 %r19, %f22;
shfl.sync.bfly.b32	%r20|%p6, %r19, 1, 31, -1;
mov.b32 %f23, %r20;
max.ftz.f32 %f24, %f22, %f23;
mov.f32 %f25, 0f42FE0000;
div.approx.ftz.f32 %f9, %f25, %f24;
mul.ftz.f32 %f26, %f45, %f9;
mov.f32 %f27, 0f3F000000;
copysign.f32 %f28, %f26, %f27;
add.rz.ftz.f32 %f29, %f26, %f28;
cvt.rzi.f32.f32 %f30, %f29;
cvt.rzi.ftz.s32.f32 %r21, %f30;
mul.ftz.f32 %f31, %f46, %f9;
copysign.f32 %f32, %f31, %f27;
add.rz.ftz.f32 %f33, %f31, %f32;
cvt.rzi.f32.f32 %f34, %f33;
cvt.rzi.ftz.s32.f32 %r22, %f34;
mul.ftz.f32 %f35, %f47, %f9;
copysign.f32 %f36, %f35, %f27;
add.rz.ftz.f32 %f37, %f35, %f36;
cvt.rzi.f32.f32 %f38, %f37;
cvt.rzi.ftz.s32.f32 %r23, %f38;
mul.ftz.f32 %f39, %f48, %f9;
copysign.f32 %f40, %f39, %f27;
add.rz.ftz.f32 %f41, %f39, %f40;
cvt.rzi.f32.f32 %f42, %f41;
cvt.rzi.ftz.s32.f32 %r24, %f42;
cvt.s32.s8 %r25, %r21;
cvt.s32.s8 %r26, %r22;
add.s32 %r27, %r25, %r26;
cvt.s32.s8 %r28, %r23;
add.s32 %r29, %r27, %r28;
cvt.s32.s8 %r30, %r24;
add.s32 %r31, %r29, %r30;
shfl.sync.bfly.b32	%r32|%p7, %r31, 4, 31, -1;
add.s32 %r33, %r32, %r31;
shfl.sync.bfly.b32	%r34|%p8, %r33, 2, 31, -1;
add.s32 %r35, %r34, %r33;
shfl.sync.bfly.b32	%r36|%p9, %r35, 1, 31, -1;
add.s32 %r37, %r36, %r35;
cvt.rn.f32.s32 %f10, %r37;
cvt.u64.u32 %rd31, %r2;
mov.u32 %r38, %nctaid.x;
mov.u32 %r39, %nctaid.y;
mul.wide.u32 %rd32, %r38, %r39;
cvt.u64.u32 %rd33, %r1;
mul.lo.s64 %rd34, %rd32, %rd33;
shr.u64 %rd35, %rd34, 5;
cvt.s64.s32 %rd36, %r7;
shr.u64 %rd37, %rd1, 7;
mov.u32 %r40, %ctaid.x;
cvt.u64.u32 %rd38, %r40;
mad.lo.s64 %rd39, %rd35, %rd31, %rd38;
mad.lo.s64 %rd40, %rd37, %rd36, %rd39;
cvta.to.global.u64 %rd41, %rd9;
mad.lo.s64 %rd42, %rd40, 144, %rd41;
add.s64 %rd6, %rd42, 16;
add.s64 %rd43, %rd6, %rd5;
prmt.b32 %r41, %r23, %r24, 0x3340U;
prmt.b32 %r42, %r21, %r22, 0x3340U;
prmt.b32 %r43, %r42, %r41, 0x5410U;
st.global.u32 [%rd43], %r43;
and.b64 %rd44, %rd1, 28;
setp.ne.s64 %p10, %rd44, 0;
@%p10 bra $L__BB6_8;
rcp.approx.ftz.f32 %f43, %f9;
{ cvt.rn.f16.f32 %rs1, %f43;}
mul.ftz.f32 %f44, %f43, %f10;
{ cvt.rn.f16.f32 %rs2, %f44;}
shr.u64 %rd45, %rd5, 3;
add.s64 %rd46, %rd45, %rd6;
mov.b32 %r44, {%rs1, %rs2};
st.global.u32 [%rd46+-16], %r44;
$L__BB6_8:
ret;
}

.entry _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f(
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3,
.param .u32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7,
.param .f32 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8,
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11,
.param .u64 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12,
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_13[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15[12],
.param .align 4 .b8 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16[12],
.param .u64 .ptr .align 1 _Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_17,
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
.reg .pred %p<18>;
.reg .b32 %r<76>;
.reg .b32 %f<84>;
.reg .b64 %rd<42>;
ld.param.u32 %r25, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+8];
ld.param.u32 %r24, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16+4];
ld.param.u32 %r23, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_16];
ld.param.u32 %r22, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+8];
ld.param.u32 %r21, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15+4];
ld.param.u32 %r20, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_15];
ld.param.u32 %r19, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+8];
ld.param.u32 %r18, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14+4];
ld.param.u32 %r17, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_14];
ld.param.u32 %r14, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_2];
ld.param.u32 %r15, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_3];
ld.param.u32 %r16, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_4];
ld.param.u64 %rd11, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_6];
ld.param.f32 %f26, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_8];
ld.param.u64 %rd15, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_11];
griddepcontrol.launch_dependents;
mov.u32 %r1, %ctaid.x;
griddepcontrol.wait;
mov.u32 %r74, %ctaid.z;
setp.ge.s32 %p1, %r74, %r16;
@%p1 bra $L__BB75_12;
ld.param.u64 %rd40, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_10];
ld.param.u64 %rd39, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_9];
ld.param.u64 %rd37, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_5];
ld.param.u64 %rd36, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_1];
ld.param.u64 %rd35, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_0];
mov.u32 %r3, %tid.x;
cvta.to.global.u64 %rd17, %rd39;
cvta.to.global.u64 %rd18, %rd36;
cvta.to.global.u64 %rd19, %rd35;
mov.u32 %r4, %ctaid.y;
cvt.u64.u32 %rd20, %r1;
mul.lo.s64 %rd1, %rd37, %rd20;
mul.hi.u32 %r26, %r1, %r17;
add.s32 %r27, %r26, %r1;
shr.u32 %r28, %r27, %r18;
mul.lo.s32 %r29, %r28, %r19;
sub.s32 %r30, %r1, %r29;
cvt.u64.u32 %rd21, %r30;
mul.lo.s64 %rd2, %rd40, %rd21;
shr.s32 %r31, %r14, 31;
shr.u32 %r32, %r31, 30;
add.s32 %r33, %r14, %r32;
shr.s32 %r5, %r33, 2;
mul.wide.u32 %rd22, %r3, 16;
add.s64 %rd3, %rd19, %rd22;
and.b32 %r6, %r3, 31;
cvt.rn.f32.s32 %f1, %r14;
add.s64 %rd4, %rd17, %rd22;
add.s64 %rd5, %rd18, %rd22;
mov.u32 %r7, %nctaid.y;
mov.u32 %r8, %nctaid.x;
$L__BB75_2:
setp.ge.s32 %p2, %r4, %r15;
@%p2 bra $L__BB75_11;
ld.param.u64 %rd41, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_12];
ld.param.u64 %rd38, [_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f_param_7];
cvt.s64.s32 %rd23, %r74;
mad.lo.s64 %rd6, %rd38, %rd23, %rd1;
mul.lo.s32 %r10, %r74, %r15;
mul.hi.u32 %r34, %r74, %r23;
add.s32 %r35, %r34, %r74;
shr.u32 %r36, %r35, %r24;
mul.lo.s32 %r37, %r36, %r25;
sub.s32 %r38, %r74, %r37;
cvt.u64.u32 %rd24, %r38;
mad.lo.s64 %rd7, %rd41, %rd24, %rd2;
mov.u32 %r75, %r4;
$L__BB75_4:
setp.ge.s32 %p3, %r3, %r5;
mov.f32 %f79, 0f00000000;
@%p3 bra $L__BB75_6;
cvt.s64.s32 %rd25, %r75;
mad.lo.s64 %rd26, %rd11, %rd25, %rd6;
shl.b64 %rd27, %rd26, 2;
add.s64 %rd28, %rd3, %rd27;
ld.global.v4.f32 {%f78, %f77, %f76, %f75}, [%rd28];
mul.ftz.f32 %f29, %f77, %f77;
fma.rn.ftz.f32 %f30, %f78, %f78, %f29;
fma.rn.ftz.f32 %f31, %f76, %f76, %f30;
fma.rn.ftz.f32 %f32, %f75, %f75, %f31;
add.ftz.f32 %f79, %f32, 0f00000000;
$L__BB75_6:
setp.ne.s32 %p4, %r6, 0;
mov.b32 %r39, %f79;
shfl.sync.bfly.b32	%r40|%p5, %r39, 16, 31, -1;
mov.b32 %f33, %r40;
add.ftz.f32 %f34, %f79, %f33;
mov.b32 %r41, %f34;
shfl.sync.bfly.b32	%r42|%p6, %r41, 8, 31, -1;
mov.b32 %f35, %r42;
add.ftz.f32 %f36, %f34, %f35;
mov.b32 %r43, %f36;
shfl.sync.bfly.b32	%r44|%p7, %r43, 4, 31, -1;
mov.b32 %f37, %r44;
add.ftz.f32 %f38, %f36, %f37;
mov.b32 %r45, %f38;
shfl.sync.bfly.b32	%r46|%p8, %r45, 2, 31, -1;
mov.b32 %f39, %r46;
add.ftz.f32 %f40, %f38, %f39;
mov.b32 %r47, %f40;
shfl.sync.bfly.b32	%r48|%p9, %r47, 1, 31, -1;
mov.b32 %f41, %r48;
add.ftz.f32 %f20, %f40, %f41;
@%p4 bra $L__BB75_8;
shr.u32 %r49, %r3, 3;
mov.u32 %r50, s_sum;
add.s32 %r51, %r50, %r49;
st.shared.f32 [%r51], %f20;
$L__BB75_8:
bar.sync 0;
shl.b32 %r52, %r6, 2;
mov.u32 %r53, s_sum;
add.s32 %r54, %r53, %r52;
ld.shared.f32 %f42, [%r54];
mov.b32 %r55, %f42;
shfl.sync.bfly.b32	%r56|%p11, %r55, 16, 31, -1;
mov.b32 %f43, %r56;
add.ftz.f32 %f44, %f42, %f43;
mov.b32 %r57, %f44;
shfl.sync.bfly.b32	%r58|%p12, %r57, 8, 31, -1;
mov.b32 %f45, %r58;
add.ftz.f32 %f46, %f44, %f45;
mov.b32 %r59, %f46;
shfl.sync.bfly.b32	%r60|%p13, %r59, 4, 31, -1;
mov.b32 %f47, %r60;
add.ftz.f32 %f48, %f46, %f47;
mov.b32 %r61, %f48;
shfl.sync.bfly.b32	%r62|%p14, %r61, 2, 31, -1;
mov.b32 %f49, %r62;
add.ftz.f32 %f50, %f48, %f49;
mov.b32 %r63, %f50;
shfl.sync.bfly.b32	%r64|%p15, %r63, 1, 31, -1;
mov.b32 %f51, %r64;
add.ftz.f32 %f52, %f50, %f51;
div.approx.ftz.f32 %f21, %f52, %f1;
@%p3 bra $L__BB75_10;
add.s32 %r65, %r75, %r10;
mad.lo.s32 %r66, %r65, %r8, %r1;
mul.lo.s32 %r67, %r66, %r14;
add.ftz.f32 %f53, %f26, %f21;
rsqrt.approx.ftz.f32 %f54, %f53;
mul.ftz.f32 %f55, %f78, %f54;
mul.ftz.f32 %f56, %f77, %f54;
mul.ftz.f32 %f57, %f76, %f54;
mul.ftz.f32 %f58, %f75, %f54;
mul.hi.u32 %r68, %r75, %r20;
add.s32 %r69, %r68, %r75;
shr.u32 %r70, %r69, %r21;
mul.lo.s32 %r71, %r70, %r22;
sub.s32 %r72, %r75, %r71;
cvt.u64.u32 %rd29, %r72;
mad.lo.s64 %rd30, %rd15, %rd29, %rd7;
shl.b64 %rd31, %rd30, 2;
add.s64 %rd32, %rd4, %rd31;
ld.global.v4.f32 {%f59, %f60, %f61, %f62}, [%rd32];
mul.ftz.f32 %f63, %f55, %f59;
mul.ftz.f32 %f64, %f56, %f60;
mul.ftz.f32 %f65, %f57, %f61;
mul.ftz.f32 %f66, %f58, %f62;
mul.wide.s32 %rd33, %r67, 4;
add.s64 %rd34, %rd5, %rd33;
st.global.v4.f32 [%rd34], {%f63, %f64, %f65, %f66};
$L__BB75_10:
bar.sync 0;
add.s32 %r75, %r75, %r7;
setp.lt.s32 %p16, %r75, %r15;
@%p16 bra $L__BB75_4;
$L__BB75_11:
mov.u32 %r73, %nctaid.z;
add.s32 %r74, %r74, %r73;
setp.lt.s32 %p17, %r74, %r16;
@%p17 bra $L__BB75_2;
$L__BB75_12:
ret;
}
.visible .entry _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args(
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_0,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_1,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_2,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_3,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_4,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_5,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_6,
.param .u64 .ptr .align 1 _Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_7,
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
.maxntid 128
.minnctapersm 2
{
.reg .pred %p<10>;
.reg .b32 %r<42>;
.reg .b32 %f<199>;
.reg .b64 %rd<90>;
ld.param.u64 %rd28, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_0];
ld.param.u32 %r5, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_21+4];
ld.param.u32 %r6, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_21];
ld.param.u32 %r7, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20+8];
ld.param.u32 %r8, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20+4];
ld.param.u32 %r9, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_20];
ld.param.u64 %rd29, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_1];
ld.param.u64 %rd30, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_2];
ld.param.u64 %rd31, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_3];
ld.param.u64 %rd32, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_4];
ld.param.u64 %rd45, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_5];
ld.param.u64 %rd33, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_6];
ld.param.u64 %rd46, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_7];
ld.param.u64 %rd34, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_8];
ld.param.u64 %rd35, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_9];
ld.param.u64 %rd36, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_11];
ld.param.u64 %rd37, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_12];
ld.param.u64 %rd38, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_13];
ld.param.u64 %rd39, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_14];
ld.param.u64 %rd40, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_15];
ld.param.u64 %rd41, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_16];
ld.param.u64 %rd42, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_17];
ld.param.u64 %rd43, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_18];
ld.param.u64 %rd44, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_19];
ld.param.f32 %f66, [_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args_param_22];
cvta.to.global.u64 %rd47, %rd46;
mov.u32 %r10, %ctaid.x;
mov.u32 %r11, %ctaid.y;
mov.u32 %r12, %tid.x;
shr.u32 %r13, %r12, 3;
and.b32 %r14, %r12, 7;
mov.u32 %r15, %ctaid.z;
mov.u32 %r16, %ntid.y;
mov.u32 %r17, %tid.y;
mad.lo.s32 %r18, %r15, %r16, %r17;
shl.b32 %r19, %r18, 2;
add.s32 %r1, %r19, %r13;
mul.hi.u32 %r20, %r10, %r9;
add.s32 %r21, %r20, %r10;
shr.u32 %r22, %r21, %r8;
mul.lo.s32 %r23, %r22, %r7;
sub.s32 %r2, %r10, %r23;
mul.hi.u32 %r24, %r11, %r6;
add.s32 %r25, %r24, %r11;
shr.u32 %r3, %r25, %r5;
cvt.u64.u32 %rd1, %r11;
mul.lo.s64 %rd48, %rd34, %rd1;
shl.b64 %rd49, %rd48, 14;
shl.b32 %r26, %r10, 14;
cvt.u64.u32 %rd50, %r26;
cvt.u64.u32 %rd2, %r10;
add.s64 %rd51, %rd48, %rd2;
shl.b64 %rd52, %rd51, 16;
add.s64 %rd3, %rd47, %rd52;
shl.b32 %r4, %r1, 7;
cvt.u64.u32 %rd53, %r4;
mad.lo.s64 %rd4, %rd48, %rd35, %rd2;
griddepcontrol.wait;
add.s64 %rd54, %rd53, %rd50;
add.s64 %rd55, %rd54, %rd49;
cvta.to.global.u64 %rd56, %rd45;
cvt.u64.u32 %rd5, %r14;
or.b64 %rd57, %rd55, %rd5;
shl.b64 %rd58, %rd57, 2;
add.s64 %rd59, %rd56, %rd58;
ld.global.f32 %f183, [%rd59];
ld.global.f32 %f184, [%rd59+32];
ld.global.f32 %f185, [%rd59+64];
ld.global.f32 %f186, [%rd59+96];
ld.global.f32 %f187, [%rd59+128];
ld.global.f32 %f188, [%rd59+160];
ld.global.f32 %f189, [%rd59+192];
ld.global.f32 %f190, [%rd59+224];
ld.global.f32 %f191, [%rd59+256];
ld.global.f32 %f192, [%rd59+288];
ld.global.f32 %f193, [%rd59+320];
ld.global.f32 %f194, [%rd59+352];
ld.global.f32 %f195, [%rd59+384];
ld.global.f32 %f196, [%rd59+416];
ld.global.f32 %f197, [%rd59+448];
ld.global.f32 %f198, [%rd59+480];
setp.lt.s64 %p1, %rd35, 1;
@%p1 bra $L__BB23_5;
cvt.u64.u32 %rd61, %r3;
cvt.u64.u32 %rd62, %r2;
mul.lo.s64 %rd63, %rd36, %rd62;
mul.lo.s64 %rd64, %rd39, %rd2;
mul.lo.s64 %rd65, %rd42, %rd2;
cvt.u64.u32 %rd66, %r1;
shl.b64 %rd6, %rd34, 9;
mul.wide.u32 %rd67, %r1, 4;
shl.b64 %rd68, %rd4, 9;
add.s64 %rd69, %rd68, %rd67;
cvta.to.global.u64 %rd70, %rd33;
add.s64 %rd88, %rd70, %rd69;
mad.lo.s64 %rd71, %rd44, %rd1, %rd65;
shl.b64 %rd87, %rd71, 2;
shl.b64 %rd9, %rd43, 2;
mad.lo.s64 %rd72, %rd41, %rd1, %rd64;
add.s64 %rd73, %rd72, %rd66;
shl.b64 %rd74, %rd73, 2;
cvta.to.global.u64 %rd75, %rd30;
add.s64 %rd86, %rd75, %rd74;
shl.b64 %rd11, %rd40, 2;
mad.lo.s64 %rd76, %rd38, %rd61, %rd63;
add.s64 %rd77, %rd76, %rd5;
shl.b64 %rd78, %rd77, 2;
add.s64 %rd85, %rd78, 256;
shl.b64 %rd13, %rd37, 2;
cvta.to.global.u64 %rd14, %rd32;
cvta.to.global.u64 %rd15, %rd31;
cvta.to.global.u64 %rd16, %rd29;
cvta.to.global.u64 %rd17, %rd28;
mov.b64 %rd89, 0;
cvt.u32.u64 %r27, %rd5;
$L__BB23_2:
setp.ne.s32 %p2, %r27, 0;
add.s64 %rd79, %rd14, %rd87;
add.s64 %rd80, %rd15, %rd87;
ld.global.f32 %f67, [%rd79];
add.s64 %rd81, %rd16, %rd85;
ld.global.f32 %f68, [%rd81+-256];
add.s64 %rd82, %rd17, %rd85;
ld.global.f32 %f69, [%rd82+-256];
ld.global.f32 %f70, [%rd81+-224];
ld.global.f32 %f71, [%rd82+-224];
ld.global.f32 %f72, [%rd81+-192];
ld.global.f32 %f73, [%rd82+-192];
ld.global.f32 %f74, [%rd81+-160];
ld.global.f32 %f75, [%rd82+-160];
ld.global.f32 %f76, [%rd81+-128];
ld.global.f32 %f77, [%rd82+-128];
ld.global.f32 %f78, [%rd81+-96];
ld.global.f32 %f79, [%rd82+-96];
ld.global.f32 %f80, [%rd81+-64];
ld.global.f32 %f81, [%rd82+-64];
ld.global.f32 %f82, [%rd81+-32];
ld.global.f32 %f83, [%rd82+-32];
ld.global.f32 %f84, [%rd81];
ld.global.f32 %f85, [%rd82];
ld.global.f32 %f86, [%rd81+32];
ld.global.f32 %f87, [%rd82+32];
ld.global.f32 %f88, [%rd81+64];
ld.global.f32 %f89, [%rd82+64];
ld.global.f32 %f90, [%rd81+96];
ld.global.f32 %f91, [%rd82+96];
ld.global.f32 %f92, [%rd81+128];
ld.global.f32 %f93, [%rd82+128];
ld.global.f32 %f94, [%rd81+160];
ld.global.f32 %f95, [%rd82+160];
ld.global.f32 %f96, [%rd81+192];
ld.global.f32 %f97, [%rd82+192];
ld.global.f32 %f98, [%rd81+224];
ld.global.f32 %f99, [%rd82+224];
ld.global.f32 %f100, [%rd80];
mul.ftz.f32 %f101, %f100, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f102, %f101;
fma.rn.ftz.f32 %f103, %f183, %f68, 0f00000000;
fma.rn.ftz.f32 %f104, %f184, %f70, %f103;
fma.rn.ftz.f32 %f105, %f185, %f72, %f104;
fma.rn.ftz.f32 %f106, %f186, %f74, %f105;
fma.rn.ftz.f32 %f107, %f187, %f76, %f106;
fma.rn.ftz.f32 %f108, %f188, %f78, %f107;
fma.rn.ftz.f32 %f109, %f189, %f80, %f108;
fma.rn.ftz.f32 %f110, %f190, %f82, %f109;
fma.rn.ftz.f32 %f111, %f191, %f84, %f110;
fma.rn.ftz.f32 %f112, %f192, %f86, %f111;
fma.rn.ftz.f32 %f113, %f193, %f88, %f112;
fma.rn.ftz.f32 %f114, %f194, %f90, %f113;
fma.rn.ftz.f32 %f115, %f195, %f92, %f114;
fma.rn.ftz.f32 %f116, %f196, %f94, %f115;
fma.rn.ftz.f32 %f117, %f197, %f96, %f116;
fma.rn.ftz.f32 %f118, %f198, %f98, %f117;
mov.b32 %r28, %f118;
shfl.sync.bfly.b32	%r29|%p3, %r28, 4, 6175, -1;
mov.b32 %f119, %r29;
add.ftz.f32 %f120, %f118, %f119;
mov.b32 %r30, %f120;
shfl.sync.bfly.b32	%r31|%p4, %r30, 2, 6175, -1;
mov.b32 %f121, %r31;
add.ftz.f32 %f122, %f120, %f121;
mov.b32 %r32, %f122;
shfl.sync.bfly.b32	%r33|%p5, %r32, 1, 6175, -1;
mov.b32 %f123, %r33;
add.ftz.f32 %f124, %f122, %f123;
ld.global.f32 %f125, [%rd86];
mul.ftz.f32 %f126, %f102, %f124;
sub.ftz.f32 %f127, %f125, %f126;
mul.ftz.f32 %f128, %f67, %f127;
mul.ftz.f32 %f129, %f128, %f68;
fma.rn.ftz.f32 %f183, %f102, %f183, %f129;
fma.rn.ftz.f32 %f130, %f183, %f69, 0f00000000;
mul.ftz.f32 %f131, %f128, %f70;
fma.rn.ftz.f32 %f184, %f102, %f184, %f131;
fma.rn.ftz.f32 %f132, %f184, %f71, %f130;
mul.ftz.f32 %f133, %f128, %f72;
fma.rn.ftz.f32 %f185, %f102, %f185, %f133;
fma.rn.ftz.f32 %f134, %f185, %f73, %f132;
mul.ftz.f32 %f135, %f128, %f74;
fma.rn.ftz.f32 %f186, %f102, %f186, %f135;
fma.rn.ftz.f32 %f136, %f186, %f75, %f134;
mul.ftz.f32 %f137, %f128, %f76;
fma.rn.ftz.f32 %f187, %f102, %f187, %f137;
fma.rn.ftz.f32 %f138, %f187, %f77, %f136;
mul.ftz.f32 %f139, %f128, %f78;
fma.rn.ftz.f32 %f188, %f102, %f188, %f139;
fma.rn.ftz.f32 %f140, %f188, %f79, %f138;
mul.ftz.f32 %f141, %f128, %f80;
fma.rn.ftz.f32 %f189, %f102, %f189, %f141;
fma.rn.ftz.f32 %f142, %f189, %f81, %f140;
mul.ftz.f32 %f143, %f128, %f82;
fma.rn.ftz.f32 %f190, %f102, %f190, %f143;
fma.rn.ftz.f32 %f144, %f190, %f83, %f142;
mul.ftz.f32 %f145, %f128, %f84;
fma.rn.ftz.f32 %f191, %f102, %f191, %f145;
fma.rn.ftz.f32 %f146, %f191, %f85, %f144;
mul.ftz.f32 %f147, %f128, %f86;
fma.rn.ftz.f32 %f192, %f102, %f192, %f147;
fma.rn.ftz.f32 %f148, %f192, %f87, %f146;
mul.ftz.f32 %f149, %f128, %f88;
fma.rn.ftz.f32 %f193, %f102, %f193, %f149;
fma.rn.ftz.f32 %f150, %f193, %f89, %f148;
mul.ftz.f32 %f151, %f128, %f90;
fma.rn.ftz.f32 %f194, %f102, %f194, %f151;
fma.rn.ftz.f32 %f152, %f194, %f91, %f150;
mul.ftz.f32 %f153, %f128, %f92;
fma.rn.ftz.f32 %f195, %f102, %f195, %f153;
fma.rn.ftz.f32 %f154, %f195, %f93, %f152;
mul.ftz.f32 %f155, %f128, %f94;
fma.rn.ftz.f32 %f196, %f102, %f196, %f155;
fma.rn.ftz.f32 %f156, %f196, %f95, %f154;
mul.ftz.f32 %f157, %f128, %f96;
fma.rn.ftz.f32 %f197, %f102, %f197, %f157;
fma.rn.ftz.f32 %f158, %f197, %f97, %f156;
mul.ftz.f32 %f159, %f128, %f98;
fma.rn.ftz.f32 %f198, %f102, %f198, %f159;
fma.rn.ftz.f32 %f160, %f198, %f99, %f158;
mov.b32 %r34, %f160;
shfl.sync.bfly.b32	%r35|%p6, %r34, 4, 6175, -1;
mov.b32 %f161, %r35;
add.ftz.f32 %f162, %f160, %f161;
mov.b32 %r36, %f162;
shfl.sync.bfly.b32	%r37|%p7, %r36, 2, 6175, -1;
mov.b32 %f163, %r37;
add.ftz.f32 %f164, %f162, %f163;
mov.b32 %r38, %f164;
shfl.sync.bfly.b32	%r39|%p8, %r38, 1, 6175, -1;
mov.b32 %f165, %r39;
add.ftz.f32 %f65, %f164, %f165;
@%p2 bra $L__BB23_4;
mul.ftz.f32 %f166, %f66, %f65;
st.global.f32 [%rd88], %f166;
$L__BB23_4:
add.s64 %rd89, %rd89, 1;
add.s64 %rd88, %rd88, %rd6;
add.s64 %rd87, %rd87, %rd9;
add.s64 %rd86, %rd86, %rd11;
add.s64 %rd85, %rd85, %rd13;
setp.gt.s64 %p9, %rd35, %rd89;
@%p9 bra $L__BB23_2;
$L__BB23_5:
cvt.u32.u64 %r40, %rd5;
add.s32 %r41, %r40, %r4;
mul.wide.u32 %rd83, %r41, 4;
add.s64 %rd84, %rd3, %rd83;
st.global.f32 [%rd84], %f183;
st.global.f32 [%rd84+32], %f184;
st.global.f32 [%rd84+64], %f185;
st.global.f32 [%rd84+96], %f186;
st.global.f32 [%rd84+128], %f187;
st.global.f32 [%rd84+160], %f188;
st.global.f32 [%rd84+192], %f189;
st.global.f32 [%rd84+224], %f190;
st.global.f32 [%rd84+256], %f191;
st.global.f32 [%rd84+288], %f192;
st.global.f32 [%rd84+320], %f193;
st.global.f32 [%rd84+352], %f194;
st.global.f32 [%rd84+384], %f195;
st.global.f32 [%rd84+416], %f196;
st.global.f32 [%rd84+448], %f197;
st.global.f32 [%rd84+480], %f198;
ret;
}
)PTX"
