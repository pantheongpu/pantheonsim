R"PTX(.version 9.0
.target sm_120a
.address_size 64

.extern .shared .align 16 .b8 data_mul_mat_q[];
.extern .shared .align 16 .b8 ids_dst_shared[];
.extern .shared .align 16 .b8 data_mmq_few[];

.entry _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi(
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_0,
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_1,
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_2,
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_3,
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_4,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_5,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_6,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_7,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_8,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_9,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_10,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_11,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_12,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_13,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_14,
.param .u32 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_15,
.param .u8 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_16,
.param .u64 .ptr .align 1 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_17
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<25>;
.reg .b16 %rs<92>;
.reg .b32 %r<1293>;
.reg .b32 %f<371>;
.reg .b64 %rd<171>;
ld.param.u64 %rd26, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_0];
ld.param.u64 %rd28, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_1];
ld.param.u64 %rd29, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_4];
ld.param.u32 %r350, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_5];
ld.param.u32 %r351, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_6];
ld.param.u32 %r352, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_7];
ld.param.u64 %rd27, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_8];
ld.param.u32 %r353, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_9];
ld.param.u32 %r355, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_10];
ld.param.u64 %rd30, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_11];
ld.param.s32 %rd31, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_12];
ld.param.u32 %r356, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_13];
ld.param.u64 %rd32, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_14];
ld.param.u32 %r354, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_15];
ld.param.s8 %rs1, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_16];
cvta.to.global.u64 %rd1, %rd28;
cvta.to.global.u64 %rd2, %rd29;
mov.u32 %r1, %tid.y;
mul.lo.s32 %r2, %r1, 9216;
mov.u32 %r357, %ctaid.x;
shl.b32 %r3, %r357, 4;
shl.b32 %r1228, %r1, 1;
mov.u32 %r358, %ctaid.y;
mov.u32 %r5, %ctaid.z;
mov.u32 %r359, %nctaid.y;
div.s32 %r360, %r5, %r356;
cvt.s64.s32 %rd33, %r360;
mul.lo.s64 %rd34, %rd32, %rd33;
div.s32 %r361, %r358, %r355;
cvt.s64.s32 %rd35, %r361;
mad.lo.s64 %rd3, %rd30, %rd35, %rd34;
cvt.u64.u32 %rd36, %r358;
mul.lo.s64 %rd4, %rd31, %rd36;
mul.lo.s32 %r362, %r5, %r359;
cvt.u64.u32 %rd37, %r362;
add.s64 %rd38, %rd37, %rd36;
cvt.s64.s32 %rd39, %r350;
mul.lo.s64 %rd40, %rd38, %rd39;
mul.lo.s64 %rd5, %rd40, 2304;
setp.ne.s16 %p1, %rs1, 0;
@%p1 bra $L__BB21_2;
griddepcontrol.wait;
$L__BB21_2:
setp.ge.s32 %p2, %r1228, %r350;
@%p2 bra $L__BB21_4;
add.s64 %rd50, %rd26, %rd3;
mul.lo.s32 %r372, %r1, 288;
cvt.u64.u32 %rd51, %r372;
add.s32 %r373, %r351, -1;
mov.u32 %r374, %tid.x;
mov.u32 %r375, data_mmq_few;
add.s32 %r376, %r375, %r2;
cvt.u16.u32 %rs2, %r374;
mul.hi.u16 %rs3, %rs2, 3641;
cvt.u32.u16 %r377, %rs3;
mul.lo.s16 %rs4, %rs3, 18;
sub.s16 %rs5, %rs2, %rs4;
add.s32 %r378, %r3, %r377;
min.s32 %r379, %r378, %r373;
cvt.s64.s32 %rd52, %r379;
mul.wide.u16 %r380, %rs3, 288;
add.s32 %r381, %r380, %r376;
shl.b16 %rs6, %rs5, 4;
cvt.u32.u16 %r382, %rs6;
add.s32 %r363, %r381, %r382;
cvt.u64.u16 %rd53, %rs6;
add.s64 %rd54, %rd53, %rd51;
mad.lo.s64 %rd55, %rd27, %rd52, %rd54;
add.s64 %rd41, %rd50, %rd55;
cp.async.cg.shared.global [%r363], [%rd41], 16;
add.s16 %rs7, %rs2, 32;
mul.hi.u16 %rs8, %rs7, 3641;
cvt.u32.u16 %r383, %rs8;
mul.lo.s16 %rs9, %rs8, 18;
sub.s16 %rs10, %rs7, %rs9;
add.s32 %r384, %r3, %r383;
min.s32 %r385, %r384, %r373;
cvt.s64.s32 %rd56, %r385;
mul.wide.u16 %r386, %rs8, 288;
add.s32 %r387, %r386, %r376;
shl.b16 %rs11, %rs10, 4;
cvt.u32.u16 %r388, %rs11;
add.s32 %r364, %r387, %r388;
cvt.u64.u16 %rd57, %rs11;
add.s64 %rd58, %rd57, %rd51;
mad.lo.s64 %rd59, %rd27, %rd56, %rd58;
add.s64 %rd42, %rd50, %rd59;
cp.async.cg.shared.global [%r364], [%rd42], 16;
add.s16 %rs12, %rs2, 64;
mul.hi.u16 %rs13, %rs12, 3641;
cvt.u32.u16 %r389, %rs13;
mul.lo.s16 %rs14, %rs13, 18;
sub.s16 %rs15, %rs12, %rs14;
add.s32 %r390, %r3, %r389;
min.s32 %r391, %r390, %r373;
cvt.s64.s32 %rd60, %r391;
mul.wide.u16 %r392, %rs13, 288;
add.s32 %r393, %r392, %r376;
shl.b16 %rs16, %rs15, 4;
cvt.u32.u16 %r394, %rs16;
add.s32 %r365, %r393, %r394;
cvt.u64.u16 %rd61, %rs16;
add.s64 %rd62, %rd61, %rd51;
mad.lo.s64 %rd63, %rd27, %rd60, %rd62;
add.s64 %rd43, %rd50, %rd63;
cp.async.cg.shared.global [%r365], [%rd43], 16;
add.s16 %rs17, %rs2, 96;
mul.hi.u16 %rs18, %rs17, 3641;
cvt.u32.u16 %r395, %rs18;
mul.lo.s16 %rs19, %rs18, 18;
sub.s16 %rs20, %rs17, %rs19;
add.s32 %r396, %r3, %r395;
min.s32 %r397, %r396, %r373;
cvt.s64.s32 %rd64, %r397;
mul.wide.u16 %r398, %rs18, 288;
add.s32 %r399, %r398, %r376;
shl.b16 %rs21, %rs20, 4;
cvt.u32.u16 %r400, %rs21;
add.s32 %r366, %r399, %r400;
cvt.u64.u16 %rd65, %rs21;
add.s64 %rd66, %rd65, %rd51;
mad.lo.s64 %rd67, %rd27, %rd64, %rd66;
add.s64 %rd44, %rd50, %rd67;
cp.async.cg.shared.global [%r366], [%rd44], 16;
add.s16 %rs22, %rs2, 128;
mul.hi.u16 %rs23, %rs22, 3641;
cvt.u32.u16 %r401, %rs23;
mul.lo.s16 %rs24, %rs23, 18;
sub.s16 %rs25, %rs22, %rs24;
add.s32 %r402, %r3, %r401;
min.s32 %r403, %r402, %r373;
cvt.s64.s32 %rd68, %r403;
mul.wide.u16 %r404, %rs23, 288;
add.s32 %r405, %r404, %r376;
shl.b16 %rs26, %rs25, 4;
cvt.u32.u16 %r406, %rs26;
add.s32 %r367, %r405, %r406;
cvt.u64.u16 %rd69, %rs26;
add.s64 %rd70, %rd69, %rd51;
mad.lo.s64 %rd71, %rd27, %rd68, %rd70;
add.s64 %rd45, %rd50, %rd71;
cp.async.cg.shared.global [%r367], [%rd45], 16;
add.s16 %rs27, %rs2, 160;
mul.hi.u16 %rs28, %rs27, 3641;
cvt.u32.u16 %r407, %rs28;
mul.lo.s16 %rs29, %rs28, 18;
sub.s16 %rs30, %rs27, %rs29;
add.s32 %r408, %r3, %r407;
min.s32 %r409, %r408, %r373;
cvt.s64.s32 %rd72, %r409;
mul.wide.u16 %r410, %rs28, 288;
add.s32 %r411, %r410, %r376;
shl.b16 %rs31, %rs30, 4;
cvt.u32.u16 %r412, %rs31;
add.s32 %r368, %r411, %r412;
cvt.u64.u16 %rd73, %rs31;
add.s64 %rd74, %rd73, %rd51;
mad.lo.s64 %rd75, %rd27, %rd72, %rd74;
add.s64 %rd46, %rd50, %rd75;
cp.async.cg.shared.global [%r368], [%rd46], 16;
add.s16 %rs32, %rs2, 192;
mul.hi.u16 %rs33, %rs32, 3641;
cvt.u32.u16 %r413, %rs33;
mul.lo.s16 %rs34, %rs33, 18;
sub.s16 %rs35, %rs32, %rs34;
add.s32 %r414, %r3, %r413;
min.s32 %r415, %r414, %r373;
cvt.s64.s32 %rd76, %r415;
mul.wide.u16 %r416, %rs33, 288;
add.s32 %r417, %r416, %r376;
shl.b16 %rs36, %rs35, 4;
cvt.u32.u16 %r418, %rs36;
add.s32 %r369, %r417, %r418;
cvt.u64.u16 %rd77, %rs36;
add.s64 %rd78, %rd77, %rd51;
mad.lo.s64 %rd79, %rd27, %rd76, %rd78;
add.s64 %rd47, %rd50, %rd79;
cp.async.cg.shared.global [%r369], [%rd47], 16;
add.s16 %rs37, %rs2, 224;
mul.hi.u16 %rs38, %rs37, 3641;
cvt.u32.u16 %r419, %rs38;
mul.lo.s16 %rs39, %rs38, 18;
sub.s16 %rs40, %rs37, %rs39;
add.s32 %r420, %r3, %r419;
min.s32 %r421, %r420, %r373;
cvt.s64.s32 %rd80, %r421;
mul.wide.u16 %r422, %rs38, 288;
add.s32 %r423, %r422, %r376;
shl.b16 %rs41, %rs40, 4;
cvt.u32.u16 %r424, %rs41;
add.s32 %r370, %r423, %r424;
cvt.u64.u16 %rd81, %rs41;
add.s64 %rd82, %rd81, %rd51;
mad.lo.s64 %rd83, %rd27, %rd80, %rd82;
add.s64 %rd48, %rd50, %rd83;
cp.async.cg.shared.global [%r370], [%rd48], 16;
add.s16 %rs42, %rs2, 256;
mul.hi.u16 %rs43, %rs42, 3641;
cvt.u32.u16 %r425, %rs43;
mul.lo.s16 %rs44, %rs43, 18;
sub.s16 %rs45, %rs42, %rs44;
add.s32 %r426, %r3, %r425;
min.s32 %r427, %r426, %r373;
cvt.s64.s32 %rd84, %r427;
mul.wide.u16 %r428, %rs43, 288;
add.s32 %r429, %r428, %r376;
shl.b16 %rs46, %rs45, 4;
cvt.u32.u16 %r430, %rs46;
add.s32 %r371, %r429, %r430;
cvt.u64.u16 %rd85, %rs46;
add.s64 %rd86, %rd85, %rd51;
mad.lo.s64 %rd87, %rd27, %rd84, %rd86;
add.s64 %rd49, %rd50, %rd87;
cp.async.cg.shared.global [%r371], [%rd49], 16;
$L__BB21_4:
setp.eq.s16 %p3, %rs1, 0;
cp.async.commit_group;
@%p3 bra $L__BB21_6;
griddepcontrol.wait;
$L__BB21_6:
setp.ge.s32 %p4, %r1228, %r350;
@%p4 bra $L__BB21_8;
mov.u32 %r432, %tid.x;
mul.lo.s32 %r433, %r1, 4608;
cvt.u64.u32 %rd88, %r433;
add.s64 %rd89, %rd1, %rd5;
add.s64 %rd90, %rd89, %rd88;
mul.wide.u32 %rd91, %r432, 16;
add.s64 %rd92, %rd90, %rd91;
ld.global.v4.u32 {%r1260, %r1259, %r1258, %r1257}, [%rd92];
ld.global.v4.u32 {%r1256, %r1255, %r1254, %r1253}, [%rd92+512];
ld.global.v4.u32 {%r1252, %r1251, %r1250, %r1249}, [%rd92+1024];
ld.global.v4.u32 {%r1248, %r1247, %r1246, %r1245}, [%rd92+1536];
shl.b32 %r434, %r432, 6;
cvt.u64.u32 %rd93, %r434;
and.b64 %rd94, %rd93, 192;
add.s64 %rd95, %rd90, %rd94;
ld.global.v4.u32 {%r1244, %r1243, %r1242, %r1241}, [%rd95+2048];
ld.global.v4.u32 {%r1240, %r1239, %r1238, %r1237}, [%rd95+2064];
ld.global.v4.u32 {%r1236, %r1235, %r1234, %r1233}, [%rd95+2080];
ld.global.v4.u32 {%r1232, %r1231, %r1230, %r1229}, [%rd95+2096];
ld.global.v4.u32 {%r1292, %r1291, %r1290, %r1289}, [%rd92+2304];
ld.global.v4.u32 {%r1288, %r1287, %r1286, %r1285}, [%rd92+2816];
ld.global.v4.u32 {%r1284, %r1283, %r1282, %r1281}, [%rd92+3328];
ld.global.v4.u32 {%r1280, %r1279, %r1278, %r1277}, [%rd92+3840];
ld.global.v4.u32 {%r1276, %r1275, %r1274, %r1273}, [%rd95+4352];
ld.global.v4.u32 {%r1272, %r1271, %r1270, %r1269}, [%rd95+4368];
ld.global.v4.u32 {%r1268, %r1267, %r1266, %r1265}, [%rd95+4384];
ld.global.v4.u32 {%r1264, %r1263, %r1262, %r1261}, [%rd95+4400];
$L__BB21_8:
setp.ge.s32 %p5, %r1228, %r350;
mov.f32 %f367, 0f00000000;
mov.f32 %f368, %f367;
mov.f32 %f369, %f367;
mov.f32 %f370, %f367;
@%p5 bra $L__BB21_17;
mov.u32 %r436, %tid.x;
add.s32 %r437, %r351, -1;
shr.u32 %r438, %r436, 2;
mul.lo.s32 %r134, %r438, 288;
and.b32 %r135, %r436, 3;
not.b32 %r439, %r1228;
add.s32 %r440, %r350, %r439;
shr.u32 %r441, %r440, 3;
cvt.u16.u32 %rs47, %r436;
mul.hi.u16 %rs48, %rs47, 3641;
cvt.u32.u16 %r442, %rs48;
mul.lo.s16 %rs49, %rs48, 18;
sub.s16 %rs50, %rs47, %rs49;
add.s32 %r443, %r3, %r442;
min.s32 %r444, %r443, %r437;
cvt.s64.s32 %rd96, %r444;
mul.wide.u16 %r445, %rs48, 288;
shl.b16 %rs51, %rs50, 4;
cvt.u32.u16 %r446, %rs51;
add.s32 %r136, %r445, %r446;
cvt.u64.u16 %rd97, %rs51;
add.s16 %rs52, %rs47, 32;
mul.hi.u16 %rs53, %rs52, 3641;
cvt.u32.u16 %r447, %rs53;
mul.lo.s16 %rs54, %rs53, 18;
sub.s16 %rs55, %rs52, %rs54;
add.s32 %r448, %r3, %r447;
min.s32 %r449, %r448, %r437;
cvt.s64.s32 %rd98, %r449;
mul.wide.u16 %r450, %rs53, 288;
shl.b16 %rs56, %rs55, 4;
cvt.u32.u16 %r451, %rs56;
add.s32 %r137, %r450, %r451;
cvt.u64.u16 %rd99, %rs56;
add.s16 %rs57, %rs47, 64;
mul.hi.u16 %rs58, %rs57, 3641;
cvt.u32.u16 %r452, %rs58;
mul.lo.s16 %rs59, %rs58, 18;
sub.s16 %rs60, %rs57, %rs59;
add.s32 %r453, %r3, %r452;
min.s32 %r454, %r453, %r437;
cvt.s64.s32 %rd100, %r454;
mul.wide.u16 %r455, %rs58, 288;
shl.b16 %rs61, %rs60, 4;
cvt.u32.u16 %r456, %rs61;
add.s32 %r138, %r455, %r456;
cvt.u64.u16 %rd101, %rs61;
add.s16 %rs62, %rs47, 96;
mul.hi.u16 %rs63, %rs62, 3641;
cvt.u32.u16 %r457, %rs63;
mul.lo.s16 %rs64, %rs63, 18;
sub.s16 %rs65, %rs62, %rs64;
add.s32 %r458, %r3, %r457;
min.s32 %r459, %r458, %r437;
cvt.s64.s32 %rd102, %r459;
mul.wide.u16 %r460, %rs63, 288;
shl.b16 %rs66, %rs65, 4;
cvt.u32.u16 %r461, %rs66;
add.s32 %r139, %r460, %r461;
cvt.u64.u16 %rd103, %rs66;
add.s16 %rs67, %rs47, 128;
mul.hi.u16 %rs68, %rs67, 3641;
cvt.u32.u16 %r462, %rs68;
mul.lo.s16 %rs69, %rs68, 18;
sub.s16 %rs70, %rs67, %rs69;
add.s32 %r463, %r3, %r462;
min.s32 %r464, %r463, %r437;
cvt.s64.s32 %rd104, %r464;
mul.wide.u16 %r465, %rs68, 288;
shl.b16 %rs71, %rs70, 4;
cvt.u32.u16 %r466, %rs71;
add.s32 %r140, %r465, %r466;
cvt.u64.u16 %rd105, %rs71;
add.s16 %rs72, %rs47, 160;
mul.hi.u16 %rs73, %rs72, 3641;
cvt.u32.u16 %r467, %rs73;
mul.lo.s16 %rs74, %rs73, 18;
sub.s16 %rs75, %rs72, %rs74;
add.s32 %r468, %r3, %r467;
min.s32 %r469, %r468, %r437;
cvt.s64.s32 %rd106, %r469;
mul.wide.u16 %r470, %rs73, 288;
shl.b16 %rs76, %rs75, 4;
cvt.u32.u16 %r471, %rs76;
add.s32 %r141, %r470, %r471;
cvt.u64.u16 %rd107, %rs76;
add.s16 %rs77, %rs47, 192;
mul.hi.u16 %rs78, %rs77, 3641;
cvt.u32.u16 %r472, %rs78;
mul.lo.s16 %rs79, %rs78, 18;
sub.s16 %rs80, %rs77, %rs79;
add.s32 %r473, %r3, %r472;
min.s32 %r474, %r473, %r437;
cvt.s64.s32 %rd108, %r474;
mul.wide.u16 %r475, %rs78, 288;
shl.b16 %rs81, %rs80, 4;
cvt.u32.u16 %r476, %rs81;
add.s32 %r142, %r475, %r476;
cvt.u64.u16 %rd109, %rs81;
add.s16 %rs82, %rs47, 224;
mul.hi.u16 %rs83, %rs82, 3641;
cvt.u32.u16 %r477, %rs83;
mul.lo.s16 %rs84, %rs83, 18;
sub.s16 %rs85, %rs82, %rs84;
add.s32 %r478, %r3, %r477;
min.s32 %r479, %r478, %r437;
cvt.s64.s32 %rd110, %r479;
mul.wide.u16 %r480, %rs83, 288;
shl.b16 %rs86, %rs85, 4;
cvt.u32.u16 %r481, %rs86;
add.s32 %r143, %r480, %r481;
cvt.u64.u16 %rd111, %rs86;
add.s16 %rs87, %rs47, 256;
mul.hi.u16 %rs88, %rs87, 3641;
cvt.u32.u16 %r482, %rs88;
mul.lo.s16 %rs89, %rs88, 18;
sub.s16 %rs90, %rs87, %rs89;
add.s32 %r483, %r3, %r482;
min.s32 %r484, %r483, %r437;
cvt.s64.s32 %rd112, %r484;
mul.wide.u16 %r485, %rs88, 288;
shl.b16 %rs91, %rs90, 4;
cvt.u32.u16 %r486, %rs91;
add.s32 %r144, %r485, %r486;
cvt.u64.u16 %rd113, %rs91;
neg.s32 %r1162, %r441;
mad.lo.s64 %rd114, %rd27, %rd96, %rd97;
add.s64 %rd6, %rd114, 1152;
mul.wide.u32 %rd115, %r1, 288;
add.s64 %rd116, %rd3, %rd115;
add.s64 %rd170, %rd26, %rd116;
mad.lo.s64 %rd117, %rd27, %rd98, %rd99;
add.s64 %rd8, %rd117, 1152;
mad.lo.s64 %rd118, %rd27, %rd100, %rd101;
add.s64 %rd9, %rd118, 1152;
mad.lo.s64 %rd119, %rd27, %rd102, %rd103;
add.s64 %rd10, %rd119, 1152;
mul.wide.u32 %rd120, %r1, 4608;
add.s64 %rd121, %rd5, %rd120;
mul.wide.u32 %rd122, %r135, 64;
add.s64 %rd123, %rd121, %rd122;
add.s64 %rd124, %rd123, %rd1;
add.s64 %rd169, %rd124, 22832;
mad.lo.s64 %rd125, %rd27, %rd104, %rd105;
add.s64 %rd12, %rd125, 1152;
mad.lo.s64 %rd126, %rd27, %rd106, %rd107;
add.s64 %rd13, %rd126, 1152;
mad.lo.s64 %rd127, %rd27, %rd108, %rd109;
add.s64 %rd14, %rd127, 1152;
mad.lo.s64 %rd128, %rd27, %rd110, %rd111;
add.s64 %rd15, %rd128, 1152;
mad.lo.s64 %rd129, %rd27, %rd112, %rd113;
add.s64 %rd16, %rd129, 1152;
mul.wide.u32 %rd130, %r436, 16;
add.s64 %rd131, %rd121, %rd130;
add.s64 %rd132, %rd131, %rd1;
add.s64 %rd168, %rd132, 22272;
mov.f32 %f367, 0f00000000;
mov.b32 %r1163, -1;
$L__BB21_10:
add.s32 %r1163, %r1163, 1;
add.s32 %r1228, %r1228, 8;
setp.ge.s32 %p6, %r1228, %r350;
@%p6 bra $L__BB21_12;
not.b32 %r496, %r1163;
and.b32 %r497, %r496, 1;
mad.lo.s32 %r498, %r497, 4608, %r2;
mov.u32 %r499, data_mmq_few;
add.s32 %r500, %r499, %r498;
add.s32 %r487, %r136, %r500;
add.s64 %rd133, %rd170, %rd6;
cp.async.cg.shared.global [%r487], [%rd133], 16;
add.s32 %r488, %r137, %r500;
add.s64 %rd134, %rd170, %rd8;
cp.async.cg.shared.global [%r488], [%rd134], 16;
add.s32 %r489, %r138, %r500;
add.s64 %rd135, %rd170, %rd9;
cp.async.cg.shared.global [%r489], [%rd135], 16;
add.s32 %r490, %r139, %r500;
add.s64 %rd136, %rd170, %rd10;
cp.async.cg.shared.global [%r490], [%rd136], 16;
add.s32 %r491, %r140, %r500;
add.s64 %rd137, %rd170, %rd12;
cp.async.cg.shared.global [%r491], [%rd137], 16;
add.s32 %r492, %r141, %r500;
add.s64 %rd138, %rd170, %rd13;
cp.async.cg.shared.global [%r492], [%rd138], 16;
add.s32 %r493, %r142, %r500;
add.s64 %rd139, %rd170, %rd14;
cp.async.cg.shared.global [%r493], [%rd139], 16;
add.s32 %r494, %r143, %r500;
add.s64 %rd140, %rd170, %rd15;
cp.async.cg.shared.global [%r494], [%rd140], 16;
add.s32 %r495, %r144, %r500;
add.s64 %rd141, %rd170, %rd16;
cp.async.cg.shared.global [%r495], [%rd141], 16;
$L__BB21_12:
setp.ge.s32 %p7, %r1228, %r350;
cp.async.commit_group;
cp.async.wait_group 1;
bar.warp.sync -1;
and.b32 %r649, %r1163, 1;
setp.eq.b32 %p8, %r649, 1;
selp.b32 %r650, 4608, 0, %p8;
add.s32 %r651, %r650, %r2;
add.s32 %r652, %r651, %r134;
mov.u32 %r653, data_mmq_few;
add.s32 %r215, %r653, %r652;
shl.b32 %r654, %r135, 2;
add.s32 %r216, %r215, %r654;
ld.shared.u32 %r655, [%r216+16];
ld.shared.u32 %r656, [%r216+32];
ld.shared.u32 %r657, [%r216+48];
ld.shared.u32 %r658, [%r216+64];
ld.shared.u32 %r659, [%r216+80];
ld.shared.u32 %r660, [%r216+96];
ld.shared.u32 %r661, [%r216+112];
ld.shared.u32 %r662, [%r216+128];
ld.shared.v4.u32 {%r502, %r663, %r664, %r665}, [%r215];
and.b32 %r666, %r665, 252645135;
shr.u32 %r667, %r663, 2;
and.b32 %r668, %r667, 808464432;
or.b32 %r669, %r666, %r668;
shr.u32 %r670, %r665, 4;
and.b32 %r671, %r670, 252645135;
shr.u32 %r672, %r664, 2;
and.b32 %r673, %r672, 808464432;
or.b32 %r674, %r671, %r673;
{.reg .f16 low,high;
mov.b32 {low,high},%r502;
cvt.f32.f16 %f23, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r502;
cvt.f32.f16 %f24, high;}
ld.shared.u32 %r675, [%r216+2320];
ld.shared.u32 %r676, [%r216+2336];
ld.shared.u32 %r677, [%r216+2352];
ld.shared.u32 %r678, [%r216+2368];
ld.shared.u32 %r679, [%r216+2384];
ld.shared.u32 %r680, [%r216+2400];
ld.shared.u32 %r681, [%r216+2416];
ld.shared.u32 %r682, [%r216+2432];
ld.shared.v4.u32 {%r504, %r683, %r684, %r685}, [%r215+2304];
and.b32 %r686, %r685, 252645135;
shr.u32 %r687, %r683, 2;
and.b32 %r688, %r687, 808464432;
or.b32 %r689, %r686, %r688;
shr.u32 %r690, %r685, 4;
and.b32 %r691, %r690, 252645135;
shr.u32 %r692, %r684, 2;
and.b32 %r693, %r692, 808464432;
or.b32 %r694, %r691, %r693;
{.reg .f16 low,high;
mov.b32 {low,high},%r504;
cvt.f32.f16 %f25, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r504;
cvt.f32.f16 %f26, high;}
and.b32 %r509, %r655, 252645135;
and.b32 %r511, %r656, 252645135;
and.b32 %r510, %r675, 252645135;
and.b32 %r512, %r676, 252645135;
and.b32 %r695, %r663, 63;
and.b32 %r696, %r683, 63;
and.b32 %r697, %r664, 63;
cvt.rn.f32.u32 %f59, %r697;
and.b32 %r698, %r684, 63;
cvt.rn.f32.u32 %f60, %r698;
mov.b32 %r631, 0;
mov.u32 %r505, %r631;
mov.u32 %r506, %r631;
mov.u32 %r507, %r631;
mov.u32 %r508, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r505, %r506, %r507, %r508}, {%r509, %r510, %r511, %r512}, {%r1260, %r1259}, {%r505, %r506, %r507, %r508};
{.reg .f16 low,high;
mov.b32 {low,high},%r1244;
cvt.f32.f16 %f27, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1243;
cvt.f32.f16 %f28, low;}
mul.lo.s32 %r699, %r505, %r695;
cvt.rn.f32.s32 %f61, %r699;
fma.rn.ftz.f32 %f62, %f27, %f61, 0f00000000;
mul.lo.s32 %r700, %r506, %r695;
cvt.rn.f32.s32 %f63, %r700;
fma.rn.ftz.f32 %f64, %f28, %f63, 0f00000000;
mul.lo.s32 %r701, %r507, %r696;
cvt.rn.f32.s32 %f65, %r701;
fma.rn.ftz.f32 %f66, %f27, %f65, 0f00000000;
mul.lo.s32 %r702, %r508, %r696;
cvt.rn.f32.s32 %f67, %r702;
fma.rn.ftz.f32 %f68, %f28, %f67, 0f00000000;
{.reg .f16 low,high;
mov.b32 {low,high},%r1244;
cvt.f32.f16 %f29, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1243;
cvt.f32.f16 %f30, high;}
fma.rn.ftz.f32 %f69, %f29, %f59, 0f00000000;
fma.rn.ftz.f32 %f70, %f30, %f59, 0f00000000;
fma.rn.ftz.f32 %f71, %f29, %f60, 0f00000000;
fma.rn.ftz.f32 %f72, %f30, %f60, 0f00000000;
shr.u32 %r703, %r655, 4;
and.b32 %r527, %r703, 252645135;
shr.u32 %r704, %r656, 4;
and.b32 %r529, %r704, 252645135;
shr.u32 %r705, %r675, 4;
and.b32 %r528, %r705, 252645135;
shr.u32 %r706, %r676, 4;
and.b32 %r530, %r706, 252645135;
shr.u32 %r707, %r663, 8;
and.b32 %r708, %r707, 63;
shr.u32 %r709, %r683, 8;
and.b32 %r710, %r709, 63;
shr.u32 %r711, %r664, 8;
and.b32 %r712, %r711, 63;
cvt.rn.f32.u32 %f73, %r712;
shr.u32 %r713, %r684, 8;
and.b32 %r714, %r713, 63;
cvt.rn.f32.u32 %f74, %r714;
mov.u32 %r523, %r631;
mov.u32 %r524, %r631;
mov.u32 %r525, %r631;
mov.u32 %r526, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r523, %r524, %r525, %r526}, {%r527, %r528, %r529, %r530}, {%r1258, %r1257}, {%r523, %r524, %r525, %r526};
{.reg .f16 low,high;
mov.b32 {low,high},%r1242;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1241;
cvt.f32.f16 %f32, low;}
mul.lo.s32 %r715, %r523, %r708;
cvt.rn.f32.s32 %f75, %r715;
fma.rn.ftz.f32 %f76, %f31, %f75, %f62;
mul.lo.s32 %r716, %r524, %r708;
cvt.rn.f32.s32 %f77, %r716;
fma.rn.ftz.f32 %f78, %f32, %f77, %f64;
mul.lo.s32 %r717, %r525, %r710;
cvt.rn.f32.s32 %f79, %r717;
fma.rn.ftz.f32 %f80, %f31, %f79, %f66;
mul.lo.s32 %r718, %r526, %r710;
cvt.rn.f32.s32 %f81, %r718;
fma.rn.ftz.f32 %f82, %f32, %f81, %f68;
{.reg .f16 low,high;
mov.b32 {low,high},%r1242;
cvt.f32.f16 %f33, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1241;
cvt.f32.f16 %f34, high;}
fma.rn.ftz.f32 %f83, %f33, %f73, %f69;
fma.rn.ftz.f32 %f84, %f34, %f73, %f70;
fma.rn.ftz.f32 %f85, %f33, %f74, %f71;
fma.rn.ftz.f32 %f86, %f34, %f74, %f72;
and.b32 %r545, %r657, 252645135;
and.b32 %r547, %r658, 252645135;
and.b32 %r546, %r677, 252645135;
and.b32 %r548, %r678, 252645135;
shr.u32 %r719, %r663, 16;
and.b32 %r720, %r719, 63;
shr.u32 %r721, %r683, 16;
and.b32 %r722, %r721, 63;
shr.u32 %r723, %r664, 16;
and.b32 %r724, %r723, 63;
cvt.rn.f32.u32 %f87, %r724;
shr.u32 %r725, %r684, 16;
and.b32 %r726, %r725, 63;
cvt.rn.f32.u32 %f88, %r726;
mov.u32 %r541, %r631;
mov.u32 %r542, %r631;
mov.u32 %r543, %r631;
mov.u32 %r544, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r541, %r542, %r543, %r544}, {%r545, %r546, %r547, %r548}, {%r1256, %r1255}, {%r541, %r542, %r543, %r544};
{.reg .f16 low,high;
mov.b32 {low,high},%r1240;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1239;
cvt.f32.f16 %f36, low;}
mul.lo.s32 %r727, %r541, %r720;
cvt.rn.f32.s32 %f89, %r727;
fma.rn.ftz.f32 %f90, %f35, %f89, %f76;
mul.lo.s32 %r728, %r542, %r720;
cvt.rn.f32.s32 %f91, %r728;
fma.rn.ftz.f32 %f92, %f36, %f91, %f78;
mul.lo.s32 %r729, %r543, %r722;
cvt.rn.f32.s32 %f93, %r729;
fma.rn.ftz.f32 %f94, %f35, %f93, %f80;
mul.lo.s32 %r730, %r544, %r722;
cvt.rn.f32.s32 %f95, %r730;
fma.rn.ftz.f32 %f96, %f36, %f95, %f82;
{.reg .f16 low,high;
mov.b32 {low,high},%r1240;
cvt.f32.f16 %f37, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1239;
cvt.f32.f16 %f38, high;}
fma.rn.ftz.f32 %f97, %f37, %f87, %f83;
fma.rn.ftz.f32 %f98, %f38, %f87, %f84;
fma.rn.ftz.f32 %f99, %f37, %f88, %f85;
fma.rn.ftz.f32 %f100, %f38, %f88, %f86;
shr.u32 %r731, %r657, 4;
and.b32 %r563, %r731, 252645135;
shr.u32 %r732, %r658, 4;
and.b32 %r565, %r732, 252645135;
shr.u32 %r733, %r677, 4;
and.b32 %r564, %r733, 252645135;
shr.u32 %r734, %r678, 4;
and.b32 %r566, %r734, 252645135;
shr.u32 %r735, %r663, 24;
and.b32 %r736, %r735, 63;
shr.u32 %r737, %r683, 24;
and.b32 %r738, %r737, 63;
shr.u32 %r739, %r664, 24;
and.b32 %r740, %r739, 63;
cvt.rn.f32.u32 %f101, %r740;
shr.u32 %r741, %r684, 24;
and.b32 %r742, %r741, 63;
cvt.rn.f32.u32 %f102, %r742;
mov.u32 %r559, %r631;
mov.u32 %r560, %r631;
mov.u32 %r561, %r631;
mov.u32 %r562, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r559, %r560, %r561, %r562}, {%r563, %r564, %r565, %r566}, {%r1254, %r1253}, {%r559, %r560, %r561, %r562};
{.reg .f16 low,high;
mov.b32 {low,high},%r1238;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1237;
cvt.f32.f16 %f40, low;}
mul.lo.s32 %r743, %r559, %r736;
cvt.rn.f32.s32 %f103, %r743;
fma.rn.ftz.f32 %f104, %f39, %f103, %f90;
mul.lo.s32 %r744, %r560, %r736;
cvt.rn.f32.s32 %f105, %r744;
fma.rn.ftz.f32 %f106, %f40, %f105, %f92;
mul.lo.s32 %r745, %r561, %r738;
cvt.rn.f32.s32 %f107, %r745;
fma.rn.ftz.f32 %f108, %f39, %f107, %f94;
mul.lo.s32 %r746, %r562, %r738;
cvt.rn.f32.s32 %f109, %r746;
fma.rn.ftz.f32 %f110, %f40, %f109, %f96;
{.reg .f16 low,high;
mov.b32 {low,high},%r1238;
cvt.f32.f16 %f41, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1237;
cvt.f32.f16 %f42, high;}
fma.rn.ftz.f32 %f111, %f41, %f101, %f97;
fma.rn.ftz.f32 %f112, %f42, %f101, %f98;
fma.rn.ftz.f32 %f113, %f41, %f102, %f99;
fma.rn.ftz.f32 %f114, %f42, %f102, %f100;
and.b32 %r581, %r659, 252645135;
and.b32 %r583, %r660, 252645135;
and.b32 %r582, %r679, 252645135;
and.b32 %r584, %r680, 252645135;
and.b32 %r747, %r669, 63;
and.b32 %r748, %r689, 63;
and.b32 %r749, %r674, 63;
cvt.rn.f32.u32 %f115, %r749;
and.b32 %r750, %r694, 63;
cvt.rn.f32.u32 %f116, %r750;
mov.u32 %r577, %r631;
mov.u32 %r578, %r631;
mov.u32 %r579, %r631;
mov.u32 %r580, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r577, %r578, %r579, %r580}, {%r581, %r582, %r583, %r584}, {%r1252, %r1251}, {%r577, %r578, %r579, %r580};
{.reg .f16 low,high;
mov.b32 {low,high},%r1236;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1235;
cvt.f32.f16 %f44, low;}
mul.lo.s32 %r751, %r577, %r747;
cvt.rn.f32.s32 %f117, %r751;
fma.rn.ftz.f32 %f118, %f43, %f117, %f104;
mul.lo.s32 %r752, %r578, %r747;
cvt.rn.f32.s32 %f119, %r752;
fma.rn.ftz.f32 %f120, %f44, %f119, %f106;
mul.lo.s32 %r753, %r579, %r748;
cvt.rn.f32.s32 %f121, %r753;
fma.rn.ftz.f32 %f122, %f43, %f121, %f108;
mul.lo.s32 %r754, %r580, %r748;
cvt.rn.f32.s32 %f123, %r754;
fma.rn.ftz.f32 %f124, %f44, %f123, %f110;
{.reg .f16 low,high;
mov.b32 {low,high},%r1236;
cvt.f32.f16 %f45, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1235;
cvt.f32.f16 %f46, high;}
fma.rn.ftz.f32 %f125, %f45, %f115, %f111;
fma.rn.ftz.f32 %f126, %f46, %f115, %f112;
fma.rn.ftz.f32 %f127, %f45, %f116, %f113;
fma.rn.ftz.f32 %f128, %f46, %f116, %f114;
shr.u32 %r755, %r659, 4;
and.b32 %r599, %r755, 252645135;
shr.u32 %r756, %r660, 4;
and.b32 %r601, %r756, 252645135;
shr.u32 %r757, %r679, 4;
and.b32 %r600, %r757, 252645135;
shr.u32 %r758, %r680, 4;
and.b32 %r602, %r758, 252645135;
shr.u32 %r759, %r669, 8;
and.b32 %r760, %r759, 63;
shr.u32 %r761, %r689, 8;
and.b32 %r762, %r761, 63;
shr.u32 %r763, %r674, 8;
and.b32 %r764, %r763, 63;
cvt.rn.f32.u32 %f129, %r764;
shr.u32 %r765, %r694, 8;
and.b32 %r766, %r765, 63;
cvt.rn.f32.u32 %f130, %r766;
mov.u32 %r595, %r631;
mov.u32 %r596, %r631;
mov.u32 %r597, %r631;
mov.u32 %r598, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r595, %r596, %r597, %r598}, {%r599, %r600, %r601, %r602}, {%r1250, %r1249}, {%r595, %r596, %r597, %r598};
{.reg .f16 low,high;
mov.b32 {low,high},%r1234;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1233;
cvt.f32.f16 %f48, low;}
mul.lo.s32 %r767, %r595, %r760;
cvt.rn.f32.s32 %f131, %r767;
fma.rn.ftz.f32 %f132, %f47, %f131, %f118;
mul.lo.s32 %r768, %r596, %r760;
cvt.rn.f32.s32 %f133, %r768;
fma.rn.ftz.f32 %f134, %f48, %f133, %f120;
mul.lo.s32 %r769, %r597, %r762;
cvt.rn.f32.s32 %f135, %r769;
fma.rn.ftz.f32 %f136, %f47, %f135, %f122;
mul.lo.s32 %r770, %r598, %r762;
cvt.rn.f32.s32 %f137, %r770;
fma.rn.ftz.f32 %f138, %f48, %f137, %f124;
{.reg .f16 low,high;
mov.b32 {low,high},%r1234;
cvt.f32.f16 %f49, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1233;
cvt.f32.f16 %f50, high;}
fma.rn.ftz.f32 %f139, %f49, %f129, %f125;
fma.rn.ftz.f32 %f140, %f50, %f129, %f126;
fma.rn.ftz.f32 %f141, %f49, %f130, %f127;
fma.rn.ftz.f32 %f142, %f50, %f130, %f128;
and.b32 %r617, %r661, 252645135;
and.b32 %r619, %r662, 252645135;
and.b32 %r618, %r681, 252645135;
and.b32 %r620, %r682, 252645135;
shr.u32 %r771, %r669, 16;
and.b32 %r772, %r771, 63;
shr.u32 %r773, %r689, 16;
and.b32 %r774, %r773, 63;
shr.u32 %r775, %r674, 16;
and.b32 %r776, %r775, 63;
cvt.rn.f32.u32 %f143, %r776;
shr.u32 %r777, %r694, 16;
and.b32 %r778, %r777, 63;
cvt.rn.f32.u32 %f144, %r778;
mov.u32 %r613, %r631;
mov.u32 %r614, %r631;
mov.u32 %r615, %r631;
mov.u32 %r616, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r613, %r614, %r615, %r616}, {%r617, %r618, %r619, %r620}, {%r1248, %r1247}, {%r613, %r614, %r615, %r616};
{.reg .f16 low,high;
mov.b32 {low,high},%r1232;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1231;
cvt.f32.f16 %f52, low;}
mul.lo.s32 %r779, %r613, %r772;
cvt.rn.f32.s32 %f145, %r779;
fma.rn.ftz.f32 %f146, %f51, %f145, %f132;
mul.lo.s32 %r780, %r614, %r772;
cvt.rn.f32.s32 %f147, %r780;
fma.rn.ftz.f32 %f148, %f52, %f147, %f134;
mul.lo.s32 %r781, %r615, %r774;
cvt.rn.f32.s32 %f149, %r781;
fma.rn.ftz.f32 %f150, %f51, %f149, %f136;
mul.lo.s32 %r782, %r616, %r774;
cvt.rn.f32.s32 %f151, %r782;
fma.rn.ftz.f32 %f152, %f52, %f151, %f138;
{.reg .f16 low,high;
mov.b32 {low,high},%r1232;
cvt.f32.f16 %f53, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1231;
cvt.f32.f16 %f54, high;}
fma.rn.ftz.f32 %f153, %f53, %f143, %f139;
fma.rn.ftz.f32 %f154, %f54, %f143, %f140;
fma.rn.ftz.f32 %f155, %f53, %f144, %f141;
fma.rn.ftz.f32 %f156, %f54, %f144, %f142;
shr.u32 %r783, %r661, 4;
and.b32 %r635, %r783, 252645135;
shr.u32 %r784, %r662, 4;
and.b32 %r637, %r784, 252645135;
shr.u32 %r785, %r681, 4;
and.b32 %r636, %r785, 252645135;
shr.u32 %r786, %r682, 4;
and.b32 %r638, %r786, 252645135;
shr.u32 %r787, %r669, 24;
shr.u32 %r788, %r689, 24;
shr.u32 %r789, %r674, 24;
cvt.rn.f32.u32 %f157, %r789;
shr.u32 %r790, %r694, 24;
cvt.rn.f32.u32 %f158, %r790;
mov.u32 %r632, %r631;
mov.u32 %r633, %r631;
mov.u32 %r634, %r631;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r631, %r632, %r633, %r634}, {%r635, %r636, %r637, %r638}, {%r1246, %r1245}, {%r631, %r632, %r633, %r634};
{.reg .f16 low,high;
mov.b32 {low,high},%r1230;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1229;
cvt.f32.f16 %f56, low;}
mul.lo.s32 %r791, %r631, %r787;
cvt.rn.f32.s32 %f159, %r791;
fma.rn.ftz.f32 %f160, %f55, %f159, %f146;
mul.lo.s32 %r792, %r632, %r787;
cvt.rn.f32.s32 %f161, %r792;
fma.rn.ftz.f32 %f162, %f56, %f161, %f148;
mul.lo.s32 %r793, %r633, %r788;
cvt.rn.f32.s32 %f163, %r793;
fma.rn.ftz.f32 %f164, %f55, %f163, %f150;
mul.lo.s32 %r794, %r634, %r788;
cvt.rn.f32.s32 %f165, %r794;
fma.rn.ftz.f32 %f166, %f56, %f165, %f152;
{.reg .f16 low,high;
mov.b32 {low,high},%r1230;
cvt.f32.f16 %f57, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1229;
cvt.f32.f16 %f58, high;}
fma.rn.ftz.f32 %f167, %f57, %f157, %f153;
fma.rn.ftz.f32 %f168, %f58, %f157, %f154;
fma.rn.ftz.f32 %f169, %f57, %f158, %f155;
fma.rn.ftz.f32 %f170, %f58, %f158, %f156;
mul.ftz.f32 %f171, %f23, %f160;
mul.ftz.f32 %f172, %f24, %f167;
sub.ftz.f32 %f173, %f171, %f172;
add.ftz.f32 %f5, %f370, %f173;
mul.ftz.f32 %f174, %f23, %f162;
mul.ftz.f32 %f175, %f24, %f168;
sub.ftz.f32 %f176, %f174, %f175;
add.ftz.f32 %f6, %f369, %f176;
mul.ftz.f32 %f177, %f25, %f164;
mul.ftz.f32 %f178, %f26, %f169;
sub.ftz.f32 %f179, %f177, %f178;
add.ftz.f32 %f7, %f368, %f179;
mul.ftz.f32 %f180, %f25, %f166;
mul.ftz.f32 %f181, %f26, %f170;
sub.ftz.f32 %f182, %f180, %f181;
add.ftz.f32 %f8, %f367, %f182;
@%p7 bra $L__BB21_14;
ld.global.v4.u32 {%r1260, %r1259, %r1258, %r1257}, [%rd168+-3840];
ld.global.v4.u32 {%r1256, %r1255, %r1254, %r1253}, [%rd168+-3328];
ld.global.v4.u32 {%r1252, %r1251, %r1250, %r1249}, [%rd168+-2816];
ld.global.v4.u32 {%r1248, %r1247, %r1246, %r1245}, [%rd168+-2304];
ld.global.v4.u32 {%r1244, %r1243, %r1242, %r1241}, [%rd169+-2352];
ld.global.v4.u32 {%r1240, %r1239, %r1238, %r1237}, [%rd169+-2336];
ld.global.v4.u32 {%r1236, %r1235, %r1234, %r1233}, [%rd169+-2320];
ld.global.v4.u32 {%r1232, %r1231, %r1230, %r1229}, [%rd169+-2304];
$L__BB21_14:
setp.ge.s32 %p9, %r1228, %r350;
ld.shared.u32 %r943, [%r216+160];
ld.shared.u32 %r944, [%r216+176];
ld.shared.u32 %r945, [%r216+192];
ld.shared.u32 %r946, [%r216+208];
ld.shared.u32 %r947, [%r216+224];
ld.shared.u32 %r948, [%r216+240];
ld.shared.u32 %r949, [%r216+256];
ld.shared.u32 %r950, [%r216+272];
ld.shared.v4.u32 {%r796, %r951, %r952, %r953}, [%r215+144];
and.b32 %r954, %r953, 252645135;
shr.u32 %r955, %r951, 2;
and.b32 %r956, %r955, 808464432;
or.b32 %r957, %r954, %r956;
shr.u32 %r958, %r953, 4;
and.b32 %r959, %r958, 252645135;
shr.u32 %r960, %r952, 2;
and.b32 %r961, %r960, 808464432;
or.b32 %r962, %r959, %r961;
{.reg .f16 low,high;
mov.b32 {low,high},%r796;
cvt.f32.f16 %f183, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r796;
cvt.f32.f16 %f184, high;}
ld.shared.u32 %r963, [%r216+2464];
ld.shared.u32 %r964, [%r216+2480];
ld.shared.u32 %r965, [%r216+2496];
ld.shared.u32 %r966, [%r216+2512];
ld.shared.u32 %r967, [%r216+2528];
ld.shared.u32 %r968, [%r216+2544];
ld.shared.u32 %r969, [%r216+2560];
ld.shared.u32 %r970, [%r216+2576];
ld.shared.v4.u32 {%r798, %r971, %r972, %r973}, [%r215+2448];
and.b32 %r974, %r973, 252645135;
shr.u32 %r975, %r971, 2;
and.b32 %r976, %r975, 808464432;
or.b32 %r977, %r974, %r976;
shr.u32 %r978, %r973, 4;
and.b32 %r979, %r978, 252645135;
shr.u32 %r980, %r972, 2;
and.b32 %r981, %r980, 808464432;
or.b32 %r982, %r979, %r981;
{.reg .f16 low,high;
mov.b32 {low,high},%r798;
cvt.f32.f16 %f185, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r798;
cvt.f32.f16 %f186, high;}
and.b32 %r803, %r943, 252645135;
and.b32 %r805, %r944, 252645135;
and.b32 %r804, %r963, 252645135;
and.b32 %r806, %r964, 252645135;
and.b32 %r983, %r951, 63;
and.b32 %r984, %r971, 63;
and.b32 %r985, %r952, 63;
cvt.rn.f32.u32 %f219, %r985;
and.b32 %r986, %r972, 63;
cvt.rn.f32.u32 %f220, %r986;
mov.b32 %r925, 0;
mov.u32 %r799, %r925;
mov.u32 %r800, %r925;
mov.u32 %r801, %r925;
mov.u32 %r802, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r799, %r800, %r801, %r802}, {%r803, %r804, %r805, %r806}, {%r1292, %r1291}, {%r799, %r800, %r801, %r802};
{.reg .f16 low,high;
mov.b32 {low,high},%r1276;
cvt.f32.f16 %f187, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1275;
cvt.f32.f16 %f188, low;}
mul.lo.s32 %r987, %r799, %r983;
cvt.rn.f32.s32 %f221, %r987;
fma.rn.ftz.f32 %f222, %f187, %f221, 0f00000000;
mul.lo.s32 %r988, %r800, %r983;
cvt.rn.f32.s32 %f223, %r988;
fma.rn.ftz.f32 %f224, %f188, %f223, 0f00000000;
mul.lo.s32 %r989, %r801, %r984;
cvt.rn.f32.s32 %f225, %r989;
fma.rn.ftz.f32 %f226, %f187, %f225, 0f00000000;
mul.lo.s32 %r990, %r802, %r984;
cvt.rn.f32.s32 %f227, %r990;
fma.rn.ftz.f32 %f228, %f188, %f227, 0f00000000;
{.reg .f16 low,high;
mov.b32 {low,high},%r1276;
cvt.f32.f16 %f189, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1275;
cvt.f32.f16 %f190, high;}
fma.rn.ftz.f32 %f229, %f189, %f219, 0f00000000;
fma.rn.ftz.f32 %f230, %f190, %f219, 0f00000000;
fma.rn.ftz.f32 %f231, %f189, %f220, 0f00000000;
fma.rn.ftz.f32 %f232, %f190, %f220, 0f00000000;
shr.u32 %r991, %r943, 4;
and.b32 %r821, %r991, 252645135;
shr.u32 %r992, %r944, 4;
and.b32 %r823, %r992, 252645135;
shr.u32 %r993, %r963, 4;
and.b32 %r822, %r993, 252645135;
shr.u32 %r994, %r964, 4;
and.b32 %r824, %r994, 252645135;
shr.u32 %r995, %r951, 8;
and.b32 %r996, %r995, 63;
shr.u32 %r997, %r971, 8;
and.b32 %r998, %r997, 63;
shr.u32 %r999, %r952, 8;
and.b32 %r1000, %r999, 63;
cvt.rn.f32.u32 %f233, %r1000;
shr.u32 %r1001, %r972, 8;
and.b32 %r1002, %r1001, 63;
cvt.rn.f32.u32 %f234, %r1002;
mov.u32 %r817, %r925;
mov.u32 %r818, %r925;
mov.u32 %r819, %r925;
mov.u32 %r820, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r817, %r818, %r819, %r820}, {%r821, %r822, %r823, %r824}, {%r1290, %r1289}, {%r817, %r818, %r819, %r820};
{.reg .f16 low,high;
mov.b32 {low,high},%r1274;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1273;
cvt.f32.f16 %f192, low;}
mul.lo.s32 %r1003, %r817, %r996;
cvt.rn.f32.s32 %f235, %r1003;
fma.rn.ftz.f32 %f236, %f191, %f235, %f222;
mul.lo.s32 %r1004, %r818, %r996;
cvt.rn.f32.s32 %f237, %r1004;
fma.rn.ftz.f32 %f238, %f192, %f237, %f224;
mul.lo.s32 %r1005, %r819, %r998;
cvt.rn.f32.s32 %f239, %r1005;
fma.rn.ftz.f32 %f240, %f191, %f239, %f226;
mul.lo.s32 %r1006, %r820, %r998;
cvt.rn.f32.s32 %f241, %r1006;
fma.rn.ftz.f32 %f242, %f192, %f241, %f228;
{.reg .f16 low,high;
mov.b32 {low,high},%r1274;
cvt.f32.f16 %f193, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1273;
cvt.f32.f16 %f194, high;}
fma.rn.ftz.f32 %f243, %f193, %f233, %f229;
fma.rn.ftz.f32 %f244, %f194, %f233, %f230;
fma.rn.ftz.f32 %f245, %f193, %f234, %f231;
fma.rn.ftz.f32 %f246, %f194, %f234, %f232;
and.b32 %r839, %r945, 252645135;
and.b32 %r841, %r946, 252645135;
and.b32 %r840, %r965, 252645135;
and.b32 %r842, %r966, 252645135;
shr.u32 %r1007, %r951, 16;
and.b32 %r1008, %r1007, 63;
shr.u32 %r1009, %r971, 16;
and.b32 %r1010, %r1009, 63;
shr.u32 %r1011, %r952, 16;
and.b32 %r1012, %r1011, 63;
cvt.rn.f32.u32 %f247, %r1012;
shr.u32 %r1013, %r972, 16;
and.b32 %r1014, %r1013, 63;
cvt.rn.f32.u32 %f248, %r1014;
mov.u32 %r835, %r925;
mov.u32 %r836, %r925;
mov.u32 %r837, %r925;
mov.u32 %r838, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r835, %r836, %r837, %r838}, {%r839, %r840, %r841, %r842}, {%r1288, %r1287}, {%r835, %r836, %r837, %r838};
{.reg .f16 low,high;
mov.b32 {low,high},%r1272;
cvt.f32.f16 %f195, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1271;
cvt.f32.f16 %f196, low;}
mul.lo.s32 %r1015, %r835, %r1008;
cvt.rn.f32.s32 %f249, %r1015;
fma.rn.ftz.f32 %f250, %f195, %f249, %f236;
mul.lo.s32 %r1016, %r836, %r1008;
cvt.rn.f32.s32 %f251, %r1016;
fma.rn.ftz.f32 %f252, %f196, %f251, %f238;
mul.lo.s32 %r1017, %r837, %r1010;
cvt.rn.f32.s32 %f253, %r1017;
fma.rn.ftz.f32 %f254, %f195, %f253, %f240;
mul.lo.s32 %r1018, %r838, %r1010;
cvt.rn.f32.s32 %f255, %r1018;
fma.rn.ftz.f32 %f256, %f196, %f255, %f242;
{.reg .f16 low,high;
mov.b32 {low,high},%r1272;
cvt.f32.f16 %f197, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1271;
cvt.f32.f16 %f198, high;}
fma.rn.ftz.f32 %f257, %f197, %f247, %f243;
fma.rn.ftz.f32 %f258, %f198, %f247, %f244;
fma.rn.ftz.f32 %f259, %f197, %f248, %f245;
fma.rn.ftz.f32 %f260, %f198, %f248, %f246;
shr.u32 %r1019, %r945, 4;
and.b32 %r857, %r1019, 252645135;
shr.u32 %r1020, %r946, 4;
and.b32 %r859, %r1020, 252645135;
shr.u32 %r1021, %r965, 4;
and.b32 %r858, %r1021, 252645135;
shr.u32 %r1022, %r966, 4;
and.b32 %r860, %r1022, 252645135;
shr.u32 %r1023, %r951, 24;
and.b32 %r1024, %r1023, 63;
shr.u32 %r1025, %r971, 24;
and.b32 %r1026, %r1025, 63;
shr.u32 %r1027, %r952, 24;
and.b32 %r1028, %r1027, 63;
cvt.rn.f32.u32 %f261, %r1028;
shr.u32 %r1029, %r972, 24;
and.b32 %r1030, %r1029, 63;
cvt.rn.f32.u32 %f262, %r1030;
mov.u32 %r853, %r925;
mov.u32 %r854, %r925;
mov.u32 %r855, %r925;
mov.u32 %r856, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r853, %r854, %r855, %r856}, {%r857, %r858, %r859, %r860}, {%r1286, %r1285}, {%r853, %r854, %r855, %r856};
{.reg .f16 low,high;
mov.b32 {low,high},%r1270;
cvt.f32.f16 %f199, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1269;
cvt.f32.f16 %f200, low;}
mul.lo.s32 %r1031, %r853, %r1024;
cvt.rn.f32.s32 %f263, %r1031;
fma.rn.ftz.f32 %f264, %f199, %f263, %f250;
mul.lo.s32 %r1032, %r854, %r1024;
cvt.rn.f32.s32 %f265, %r1032;
fma.rn.ftz.f32 %f266, %f200, %f265, %f252;
mul.lo.s32 %r1033, %r855, %r1026;
cvt.rn.f32.s32 %f267, %r1033;
fma.rn.ftz.f32 %f268, %f199, %f267, %f254;
mul.lo.s32 %r1034, %r856, %r1026;
cvt.rn.f32.s32 %f269, %r1034;
fma.rn.ftz.f32 %f270, %f200, %f269, %f256;
{.reg .f16 low,high;
mov.b32 {low,high},%r1270;
cvt.f32.f16 %f201, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1269;
cvt.f32.f16 %f202, high;}
fma.rn.ftz.f32 %f271, %f201, %f261, %f257;
fma.rn.ftz.f32 %f272, %f202, %f261, %f258;
fma.rn.ftz.f32 %f273, %f201, %f262, %f259;
fma.rn.ftz.f32 %f274, %f202, %f262, %f260;
and.b32 %r875, %r947, 252645135;
and.b32 %r877, %r948, 252645135;
and.b32 %r876, %r967, 252645135;
and.b32 %r878, %r968, 252645135;
and.b32 %r1035, %r957, 63;
and.b32 %r1036, %r977, 63;
and.b32 %r1037, %r962, 63;
cvt.rn.f32.u32 %f275, %r1037;
and.b32 %r1038, %r982, 63;
cvt.rn.f32.u32 %f276, %r1038;
mov.u32 %r871, %r925;
mov.u32 %r872, %r925;
mov.u32 %r873, %r925;
mov.u32 %r874, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r871, %r872, %r873, %r874}, {%r875, %r876, %r877, %r878}, {%r1284, %r1283}, {%r871, %r872, %r873, %r874};
{.reg .f16 low,high;
mov.b32 {low,high},%r1268;
cvt.f32.f16 %f203, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1267;
cvt.f32.f16 %f204, low;}
mul.lo.s32 %r1039, %r871, %r1035;
cvt.rn.f32.s32 %f277, %r1039;
fma.rn.ftz.f32 %f278, %f203, %f277, %f264;
mul.lo.s32 %r1040, %r872, %r1035;
cvt.rn.f32.s32 %f279, %r1040;
fma.rn.ftz.f32 %f280, %f204, %f279, %f266;
mul.lo.s32 %r1041, %r873, %r1036;
cvt.rn.f32.s32 %f281, %r1041;
fma.rn.ftz.f32 %f282, %f203, %f281, %f268;
mul.lo.s32 %r1042, %r874, %r1036;
cvt.rn.f32.s32 %f283, %r1042;
fma.rn.ftz.f32 %f284, %f204, %f283, %f270;
{.reg .f16 low,high;
mov.b32 {low,high},%r1268;
cvt.f32.f16 %f205, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1267;
cvt.f32.f16 %f206, high;}
fma.rn.ftz.f32 %f285, %f205, %f275, %f271;
fma.rn.ftz.f32 %f286, %f206, %f275, %f272;
fma.rn.ftz.f32 %f287, %f205, %f276, %f273;
fma.rn.ftz.f32 %f288, %f206, %f276, %f274;
shr.u32 %r1043, %r947, 4;
and.b32 %r893, %r1043, 252645135;
shr.u32 %r1044, %r948, 4;
and.b32 %r895, %r1044, 252645135;
shr.u32 %r1045, %r967, 4;
and.b32 %r894, %r1045, 252645135;
shr.u32 %r1046, %r968, 4;
and.b32 %r896, %r1046, 252645135;
shr.u32 %r1047, %r957, 8;
and.b32 %r1048, %r1047, 63;
shr.u32 %r1049, %r977, 8;
and.b32 %r1050, %r1049, 63;
shr.u32 %r1051, %r962, 8;
and.b32 %r1052, %r1051, 63;
cvt.rn.f32.u32 %f289, %r1052;
shr.u32 %r1053, %r982, 8;
and.b32 %r1054, %r1053, 63;
cvt.rn.f32.u32 %f290, %r1054;
mov.u32 %r889, %r925;
mov.u32 %r890, %r925;
mov.u32 %r891, %r925;
mov.u32 %r892, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r889, %r890, %r891, %r892}, {%r893, %r894, %r895, %r896}, {%r1282, %r1281}, {%r889, %r890, %r891, %r892};
{.reg .f16 low,high;
mov.b32 {low,high},%r1266;
cvt.f32.f16 %f207, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1265;
cvt.f32.f16 %f208, low;}
mul.lo.s32 %r1055, %r889, %r1048;
cvt.rn.f32.s32 %f291, %r1055;
fma.rn.ftz.f32 %f292, %f207, %f291, %f278;
mul.lo.s32 %r1056, %r890, %r1048;
cvt.rn.f32.s32 %f293, %r1056;
fma.rn.ftz.f32 %f294, %f208, %f293, %f280;
mul.lo.s32 %r1057, %r891, %r1050;
cvt.rn.f32.s32 %f295, %r1057;
fma.rn.ftz.f32 %f296, %f207, %f295, %f282;
mul.lo.s32 %r1058, %r892, %r1050;
cvt.rn.f32.s32 %f297, %r1058;
fma.rn.ftz.f32 %f298, %f208, %f297, %f284;
{.reg .f16 low,high;
mov.b32 {low,high},%r1266;
cvt.f32.f16 %f209, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1265;
cvt.f32.f16 %f210, high;}
fma.rn.ftz.f32 %f299, %f209, %f289, %f285;
fma.rn.ftz.f32 %f300, %f210, %f289, %f286;
fma.rn.ftz.f32 %f301, %f209, %f290, %f287;
fma.rn.ftz.f32 %f302, %f210, %f290, %f288;
and.b32 %r911, %r949, 252645135;
and.b32 %r913, %r950, 252645135;
and.b32 %r912, %r969, 252645135;
and.b32 %r914, %r970, 252645135;
shr.u32 %r1059, %r957, 16;
and.b32 %r1060, %r1059, 63;
shr.u32 %r1061, %r977, 16;
and.b32 %r1062, %r1061, 63;
shr.u32 %r1063, %r962, 16;
and.b32 %r1064, %r1063, 63;
cvt.rn.f32.u32 %f303, %r1064;
shr.u32 %r1065, %r982, 16;
and.b32 %r1066, %r1065, 63;
cvt.rn.f32.u32 %f304, %r1066;
mov.u32 %r907, %r925;
mov.u32 %r908, %r925;
mov.u32 %r909, %r925;
mov.u32 %r910, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r907, %r908, %r909, %r910}, {%r911, %r912, %r913, %r914}, {%r1280, %r1279}, {%r907, %r908, %r909, %r910};
{.reg .f16 low,high;
mov.b32 {low,high},%r1264;
cvt.f32.f16 %f211, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1263;
cvt.f32.f16 %f212, low;}
mul.lo.s32 %r1067, %r907, %r1060;
cvt.rn.f32.s32 %f305, %r1067;
fma.rn.ftz.f32 %f306, %f211, %f305, %f292;
mul.lo.s32 %r1068, %r908, %r1060;
cvt.rn.f32.s32 %f307, %r1068;
fma.rn.ftz.f32 %f308, %f212, %f307, %f294;
mul.lo.s32 %r1069, %r909, %r1062;
cvt.rn.f32.s32 %f309, %r1069;
fma.rn.ftz.f32 %f310, %f211, %f309, %f296;
mul.lo.s32 %r1070, %r910, %r1062;
cvt.rn.f32.s32 %f311, %r1070;
fma.rn.ftz.f32 %f312, %f212, %f311, %f298;
{.reg .f16 low,high;
mov.b32 {low,high},%r1264;
cvt.f32.f16 %f213, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1263;
cvt.f32.f16 %f214, high;}
fma.rn.ftz.f32 %f313, %f213, %f303, %f299;
fma.rn.ftz.f32 %f314, %f214, %f303, %f300;
fma.rn.ftz.f32 %f315, %f213, %f304, %f301;
fma.rn.ftz.f32 %f316, %f214, %f304, %f302;
shr.u32 %r1071, %r949, 4;
and.b32 %r929, %r1071, 252645135;
shr.u32 %r1072, %r950, 4;
and.b32 %r931, %r1072, 252645135;
shr.u32 %r1073, %r969, 4;
and.b32 %r930, %r1073, 252645135;
shr.u32 %r1074, %r970, 4;
and.b32 %r932, %r1074, 252645135;
shr.u32 %r1075, %r957, 24;
shr.u32 %r1076, %r977, 24;
shr.u32 %r1077, %r962, 24;
cvt.rn.f32.u32 %f317, %r1077;
shr.u32 %r1078, %r982, 24;
cvt.rn.f32.u32 %f318, %r1078;
mov.u32 %r926, %r925;
mov.u32 %r927, %r925;
mov.u32 %r928, %r925;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r925, %r926, %r927, %r928}, {%r929, %r930, %r931, %r932}, {%r1278, %r1277}, {%r925, %r926, %r927, %r928};
{.reg .f16 low,high;
mov.b32 {low,high},%r1262;
cvt.f32.f16 %f215, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1261;
cvt.f32.f16 %f216, low;}
mul.lo.s32 %r1079, %r925, %r1075;
cvt.rn.f32.s32 %f319, %r1079;
fma.rn.ftz.f32 %f320, %f215, %f319, %f306;
mul.lo.s32 %r1080, %r926, %r1075;
cvt.rn.f32.s32 %f321, %r1080;
fma.rn.ftz.f32 %f322, %f216, %f321, %f308;
mul.lo.s32 %r1081, %r927, %r1076;
cvt.rn.f32.s32 %f323, %r1081;
fma.rn.ftz.f32 %f324, %f215, %f323, %f310;
mul.lo.s32 %r1082, %r928, %r1076;
cvt.rn.f32.s32 %f325, %r1082;
fma.rn.ftz.f32 %f326, %f216, %f325, %f312;
{.reg .f16 low,high;
mov.b32 {low,high},%r1262;
cvt.f32.f16 %f217, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1261;
cvt.f32.f16 %f218, high;}
fma.rn.ftz.f32 %f327, %f217, %f317, %f313;
fma.rn.ftz.f32 %f328, %f218, %f317, %f314;
fma.rn.ftz.f32 %f329, %f217, %f318, %f315;
fma.rn.ftz.f32 %f330, %f218, %f318, %f316;
mul.ftz.f32 %f331, %f183, %f320;
mul.ftz.f32 %f332, %f184, %f327;
sub.ftz.f32 %f333, %f331, %f332;
add.ftz.f32 %f370, %f5, %f333;
mul.ftz.f32 %f334, %f183, %f322;
mul.ftz.f32 %f335, %f184, %f328;
sub.ftz.f32 %f336, %f334, %f335;
add.ftz.f32 %f369, %f6, %f336;
mul.ftz.f32 %f337, %f185, %f324;
mul.ftz.f32 %f338, %f186, %f329;
sub.ftz.f32 %f339, %f337, %f338;
add.ftz.f32 %f368, %f7, %f339;
mul.ftz.f32 %f340, %f185, %f326;
mul.ftz.f32 %f341, %f186, %f330;
sub.ftz.f32 %f342, %f340, %f341;
add.ftz.f32 %f367, %f8, %f342;
@%p9 bra $L__BB21_16;
ld.global.v4.u32 {%r1292, %r1291, %r1290, %r1289}, [%rd168+-1536];
ld.global.v4.u32 {%r1288, %r1287, %r1286, %r1285}, [%rd168+-1024];
ld.global.v4.u32 {%r1284, %r1283, %r1282, %r1281}, [%rd168+-512];
ld.global.v4.u32 {%r1280, %r1279, %r1278, %r1277}, [%rd168];
ld.global.v4.u32 {%r1276, %r1275, %r1274, %r1273}, [%rd169+-48];
ld.global.v4.u32 {%r1272, %r1271, %r1270, %r1269}, [%rd169+-32];
ld.global.v4.u32 {%r1268, %r1267, %r1266, %r1265}, [%rd169+-16];
ld.global.v4.u32 {%r1264, %r1263, %r1262, %r1261}, [%rd169];
$L__BB21_16:
bar.warp.sync -1;
add.s32 %r1162, %r1162, 1;
add.s64 %rd170, %rd170, 1152;
add.s64 %rd169, %rd169, 18432;
add.s64 %rd168, %rd168, 18432;
setp.ne.s32 %p10, %r1162, 1;
@%p10 bra $L__BB21_10;
$L__BB21_17:
cp.async.wait_all;
griddepcontrol.launch_dependents;
bar.sync 0;
setp.eq.s32 %p11, %r1, 0;
@%p11 bra $L__BB21_19;
shl.b32 %r1083, %r1, 9;
mov.u32 %r1084, %tid.x;
shl.b32 %r1085, %r1084, 2;
or.b32 %r1086, %r1083, %r1085;
mov.u32 %r1087, data_mmq_few;
add.s32 %r1088, %r1086, %r1087;
st.shared.f32 [%r1088+-512], %f370;
st.shared.f32 [%r1088+-384], %f369;
st.shared.f32 [%r1088+-256], %f368;
st.shared.f32 [%r1088+-128], %f367;
$L__BB21_19:
setp.ne.s32 %p12, %r1, 0;
bar.sync 0;
@%p12 bra $L__BB21_28;
mov.u32 %r1089, %tid.x;
shl.b32 %r1091, %r1089, 2;
mov.u32 %r1092, data_mmq_few;
add.s32 %r1093, %r1092, %r1091;
ld.shared.f32 %f343, [%r1093];
add.ftz.f32 %f344, %f343, %f370;
ld.shared.f32 %f345, [%r1093+128];
add.ftz.f32 %f346, %f345, %f369;
ld.shared.f32 %f347, [%r1093+256];
add.ftz.f32 %f348, %f347, %f368;
ld.shared.f32 %f349, [%r1093+384];
add.ftz.f32 %f350, %f349, %f367;
ld.shared.f32 %f351, [%r1093+512];
add.ftz.f32 %f352, %f351, %f344;
ld.shared.f32 %f353, [%r1093+640];
add.ftz.f32 %f354, %f353, %f346;
ld.shared.f32 %f355, [%r1093+768];
add.ftz.f32 %f356, %f355, %f348;
ld.shared.f32 %f357, [%r1093+896];
add.ftz.f32 %f358, %f357, %f350;
ld.shared.f32 %f359, [%r1093+1024];
add.ftz.f32 %f17, %f359, %f352;
ld.shared.f32 %f360, [%r1093+1152];
add.ftz.f32 %f18, %f360, %f354;
ld.shared.f32 %f361, [%r1093+1280];
add.ftz.f32 %f19, %f361, %f356;
ld.shared.f32 %f362, [%r1093+1408];
add.ftz.f32 %f20, %f362, %f358;
shr.u32 %r1094, %r1089, 2;
add.s32 %r346, %r3, %r1094;
shl.b32 %r1095, %r1089, 1;
and.b32 %r347, %r1095, 6;
cvt.s64.s32 %rd24, %r353;
cvt.s64.s32 %rd142, %r354;
cvt.u64.u32 %rd143, %r5;
mad.lo.s64 %rd25, %rd142, %rd143, %rd4;
setp.ge.s32 %p13, %r346, %r351;
setp.ge.s32 %p14, %r347, %r352;
or.pred %p15, %p13, %p14;
@%p15 bra $L__BB21_22;
cvt.u64.u32 %rd144, %r347;
cvt.s64.s32 %rd145, %r346;
mad.lo.s64 %rd146, %rd144, %rd24, %rd25;
add.s64 %rd147, %rd146, %rd145;
shl.b64 %rd148, %rd147, 2;
add.s64 %rd149, %rd2, %rd148;
st.global.f32 [%rd149], %f17;
$L__BB21_22:
setp.ge.s32 %p16, %r346, %r351;
add.s32 %r348, %r347, 1;
setp.ge.s32 %p17, %r348, %r352;
or.pred %p18, %p16, %p17;
@%p18 bra $L__BB21_24;
cvt.u64.u32 %rd150, %r348;
cvt.s64.s32 %rd151, %r346;
mad.lo.s64 %rd152, %rd150, %rd24, %rd25;
add.s64 %rd153, %rd152, %rd151;
shl.b64 %rd154, %rd153, 2;
add.s64 %rd155, %rd2, %rd154;
st.global.f32 [%rd155], %f18;
$L__BB21_24:
setp.ge.s32 %p19, %r347, %r352;
add.s32 %r349, %r346, 8;
setp.ge.s32 %p20, %r349, %r351;
or.pred %p21, %p20, %p19;
@%p21 bra $L__BB21_26;
cvt.u64.u32 %rd156, %r347;
cvt.s64.s32 %rd157, %r349;
mad.lo.s64 %rd158, %rd156, %rd24, %rd25;
add.s64 %rd159, %rd158, %rd157;
shl.b64 %rd160, %rd159, 2;
add.s64 %rd161, %rd2, %rd160;
st.global.f32 [%rd161], %f19;
$L__BB21_26:
setp.ge.s32 %p22, %r349, %r351;
setp.ge.s32 %p23, %r348, %r352;
or.pred %p24, %p22, %p23;
@%p24 bra $L__BB21_28;
cvt.u64.u32 %rd162, %r348;
cvt.s64.s32 %rd163, %r349;
mad.lo.s64 %rd164, %rd162, %rd24, %rd25;
add.s64 %rd165, %rd164, %rd163;
shl.b64 %rd166, %rd165, 2;
add.s64 %rd167, %rd2, %rd166;
st.global.f32 [%rd167], %f20;
$L__BB21_28:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<31>;
.reg .b16 %rs<15>;
.reg .b32 %r<580>;
.reg .b32 %f<281>;
.reg .b64 %rd<184>;
ld.param.u32 %r66, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r65, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r60, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r59, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u64 %rd44, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u32 %r1, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
ld.param.u32 %r2, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r3, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r4, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u64 %rd45, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1];
ld.param.u64 %rd46, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd47, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd48, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd49, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r54, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
ld.param.f32 %f14, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9];
ld.param.u32 %r55, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
)PTX"
R"PTX(ld.param.u32 %r56, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r57, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r58, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r62, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r63, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r64, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r68, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r69, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r70, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
cvta.to.global.u64 %rd1, %rd49;
mov.u32 %r5, %tid.y;
shl.b32 %r71, %r5, 5;
mov.u32 %r6, %tid.x;
add.s32 %r7, %r71, %r6;
setp.gt.u32 %p1, %r7, 7;
shl.b32 %r72, %r7, 2;
mov.u32 %r73, ids_dst_shared;
add.s32 %r8, %r73, %r72;
@%p1 bra $L__BB48_2;
st.shared.u32 [%r8], %r7;
$L__BB48_2:
bar.sync 0;
mov.u32 %r74, %ctaid.z;
mul.hi.u32 %r75, %r74, %r2;
add.s32 %r76, %r75, %r74;
shr.u32 %r9, %r76, %r3;
mul.lo.s32 %r77, %r9, %r4;
sub.s32 %r572, %r74, %r77;
mov.u32 %r11, %ctaid.x;
shl.b32 %r573, %r11, 3;
add.s32 %r78, %r573, 8;
min.s32 %r574, %r78, %r55;
mul.lo.s32 %r79, %r572, %r63;
mad.lo.s32 %r575, %r69, %r9, %r79;
mul.wide.s32 %rd50, %r70, %r9;
mul.wide.s32 %rd51, %r572, %r64;
cvt.u64.u32 %rd52, %r11;
cvt.s64.s32 %rd53, %r58;
mul.lo.s64 %rd54, %rd52, %rd53;
shl.b64 %rd55, %rd54, 3;
add.s64 %rd56, %rd51, %rd55;
add.s64 %rd183, %rd56, %rd50;
setp.eq.s64 %p2, %rd47, 0;
@%p2 bra $L__BB48_7;
cvta.to.global.u64 %rd57, %rd48;
mul.wide.u32 %rd58, %r11, 16;
add.s64 %rd59, %rd57, %rd58;
ld.global.nc.u32 %r572, [%rd59];
ld.global.nc.u32 %r573, [%rd59+4];
ld.global.nc.u32 %r574, [%rd59+8];
setp.eq.s32 %p3, %r573, %r574;
@%p3 bra $L__BB48_35;
setp.gt.u32 %p4, %r7, 7;
@%p4 bra $L__BB48_6;
add.s32 %r80, %r573, %r7;
cvta.to.global.u64 %rd60, %rd47;
mul.wide.s32 %rd61, %r80, 4;
add.s64 %rd62, %rd60, %rd61;
ld.global.nc.u32 %r81, [%rd62];
st.shared.u32 [%r8], %r81;
$L__BB48_6:
bar.sync 0;
mov.b64 %rd183, 0;
mov.b32 %r575, 0;
$L__BB48_7:
mad.lo.s32 %r83, %r573, 36, %r575;
mov.u32 %r84, %ctaid.y;
shl.b32 %r85, %r84, 6;
cvt.u64.u32 %rd64, %r85;
add.s64 %rd4, %rd183, %rd64;
mul.hi.u32 %r86, %r9, %r65;
add.s32 %r87, %r86, %r9;
shr.u32 %r88, %r87, %r66;
mul.lo.s32 %r22, %r88, %r68;
mul.hi.u32 %r89, %r572, %r59;
add.s32 %r90, %r89, %r572;
shr.u32 %r91, %r90, %r60;
mul.lo.s32 %r23, %r91, %r62;
mul.lo.s32 %r24, %r56, %r85;
cvta.to.global.u64 %rd65, %rd46;
mul.wide.s32 %rd66, %r83, 4;
add.s64 %rd5, %rd65, %rd66;
sub.s32 %r25, %r574, %r573;
setp.lt.s32 %p5, %r1, 1;
mov.f32 %f9, 0f00000000;
mov.f32 %f10, %f9;
mov.f32 %f11, %f9;
mov.f32 %f12, %f9;
@%p5 bra $L__BB48_10;
cvta.to.global.u64 %rd67, %rd45;
cvta.to.global.u64 %rd68, %rd44;
add.s32 %r93, %r22, %r24;
add.s32 %r577, %r93, %r23;
and.b32 %r94, %r5, 7;
shl.b32 %r95, %r6, 1;
and.b32 %r96, %r95, 2032;
and.b32 %r97, %r6, 7;
or.b32 %r98, %r96, %r97;
shl.b32 %r99, %r5, 4;
shr.u32 %r100, %r6, 1;
add.s32 %r101, %r99, %r100;
and.b32 %r102, %r101, 127;
and.b32 %r103, %r6, 16;
setp.eq.s32 %p6, %r103, 0;
selp.b64 %rd69, %rd68, %rd67, %p6;
cvt.u16.u32 %rs3, %r100;
cvt.u16.u32 %rs4, %r99;
add.s16 %rs5, %rs4, %rs3;
shr.u16 %rs6, %rs5, 1;
cvt.u32.u16 %r104, %rs6;
and.b32 %r105, %r104, 56;
and.b32 %r106, %r100, 7;
or.b32 %r107, %r105, %r106;
mul.lo.s32 %r108, %r56, %r107;
cvt.s64.s32 %rd6, %r108;
and.b32 %r27, %r95, 2;
shl.b32 %r109, %r6, 2;
and.b32 %r28, %r109, 4;
mov.f32 %f16, 0f3F800000;
{ cvt.rn.f16.f32 %rs1, %f16;}
mov.f32 %f17, 0fBF800000;
{ cvt.rn.f16.f32 %rs2, %f17;}
mov.b32 %r29, {%rs1, %rs2};
mad.lo.s32 %r110, %r102, 76, %r28;
and.b32 %r111, %r6, 15;
shr.u32 %r112, %r6, 2;
and.b32 %r113, %r112, 252;
mad.lo.s32 %r114, %r5, 1216, %r113;
mad.lo.s32 %r115, %r111, 76, %r114;
add.s32 %r116, %r112, %r99;
shl.b32 %r117, %r6, 3;
and.b32 %r118, %r117, 8160;
add.s32 %r119, %r118, %r6;
and.b32 %r120, %r95, 6;
and.b32 %r121, %r5, 8;
setp.eq.s32 %p7, %r121, 0;
selp.b64 %rd70, %rd68, %rd67, %p7;
shr.u32 %r122, %r5, 1;
and.b32 %r123, %r122, 504;
or.b32 %r124, %r123, %r94;
mul.lo.s32 %r125, %r124, %r56;
cvt.s64.s32 %rd7, %r125;
mad.lo.s32 %r126, %r5, 76, %r98;
shl.b32 %r127, %r126, 2;
mov.u32 %r128, data_mul_mat_q;
add.s32 %r129, %r128, %r127;
add.s32 %r30, %r129, 2080;
add.s32 %r130, %r5, 8;
selp.b64 %rd71, %rd67, %rd68, %p7;
shr.u32 %r131, %r130, 1;
and.b32 %r132, %r131, 1016;
or.b32 %r133, %r132, %r94;
mul.lo.s32 %r134, %r133, %r56;
cvt.s64.s32 %rd8, %r134;
add.s32 %r135, %r5, 16;
shr.u32 %r136, %r135, 1;
and.b32 %r137, %r136, 1016;
or.b32 %r138, %r137, %r94;
mul.lo.s32 %r139, %r138, %r56;
cvt.s64.s32 %rd9, %r139;
add.s32 %r140, %r5, 24;
and.b32 %r141, %r140, 8;
setp.eq.s32 %p8, %r141, 0;
selp.b64 %rd72, %rd68, %rd67, %p8;
shr.u32 %r142, %r140, 1;
and.b32 %r143, %r142, 1016;
or.b32 %r144, %r143, %r94;
mul.lo.s32 %r145, %r144, %r56;
cvt.s64.s32 %rd10, %r145;
add.s32 %r146, %r5, 32;
shr.u32 %r147, %r146, 1;
and.b32 %r148, %r147, 1016;
or.b32 %r149, %r148, %r94;
mul.lo.s32 %r150, %r149, %r56;
cvt.s64.s32 %rd11, %r150;
add.s32 %r151, %r5, 40;
and.b32 %r152, %r151, 8;
setp.eq.s32 %p9, %r152, 0;
selp.b64 %rd73, %rd68, %rd67, %p9;
shr.u32 %r153, %r151, 1;
and.b32 %r154, %r153, 1016;
or.b32 %r155, %r154, %r94;
mul.lo.s32 %r156, %r155, %r56;
cvt.s64.s32 %rd12, %r156;
add.s32 %r157, %r5, 48;
shr.u32 %r158, %r157, 1;
and.b32 %r159, %r158, 1016;
or.b32 %r160, %r159, %r94;
mul.lo.s32 %r161, %r160, %r56;
cvt.s64.s32 %rd13, %r161;
add.s32 %r162, %r5, 56;
and.b32 %r163, %r162, 8;
setp.eq.s32 %p10, %r163, 0;
selp.b64 %rd74, %rd68, %rd67, %p10;
shr.u32 %r164, %r162, 1;
and.b32 %r165, %r164, 1016;
or.b32 %r166, %r165, %r94;
mul.lo.s32 %r167, %r166, %r56;
cvt.s64.s32 %rd14, %r167;
add.s32 %r168, %r5, 64;
shr.u32 %r169, %r168, 1;
and.b32 %r170, %r169, 1016;
or.b32 %r171, %r170, %r94;
mul.lo.s32 %r172, %r171, %r56;
cvt.s64.s32 %rd15, %r172;
add.s32 %r173, %r5, 72;
and.b32 %r174, %r173, 8;
setp.eq.s32 %p11, %r174, 0;
selp.b64 %rd75, %rd68, %rd67, %p11;
shr.u32 %r175, %r173, 1;
and.b32 %r176, %r175, 1016;
or.b32 %r177, %r176, %r94;
mul.lo.s32 %r178, %r177, %r56;
cvt.s64.s32 %rd16, %r178;
add.s32 %r179, %r5, 80;
shr.u32 %r180, %r179, 1;
and.b32 %r181, %r180, 1016;
or.b32 %r182, %r181, %r94;
mul.lo.s32 %r183, %r182, %r56;
cvt.s64.s32 %rd17, %r183;
add.s32 %r184, %r5, 88;
and.b32 %r185, %r184, 8;
setp.eq.s32 %p12, %r185, 0;
selp.b64 %rd76, %rd68, %rd67, %p12;
shr.u32 %r186, %r184, 1;
and.b32 %r187, %r186, 1016;
or.b32 %r188, %r187, %r94;
mul.lo.s32 %r189, %r188, %r56;
cvt.s64.s32 %rd18, %r189;
add.s32 %r190, %r5, 96;
shr.u32 %r191, %r190, 1;
and.b32 %r192, %r191, 1016;
or.b32 %r193, %r192, %r94;
mul.lo.s32 %r194, %r193, %r56;
cvt.s64.s32 %rd19, %r194;
add.s32 %r195, %r5, 104;
and.b32 %r196, %r195, 8;
setp.eq.s32 %p13, %r196, 0;
selp.b64 %rd77, %rd68, %rd67, %p13;
shr.u32 %r197, %r195, 1;
and.b32 %r198, %r197, 1016;
or.b32 %r199, %r198, %r94;
mul.lo.s32 %r200, %r199, %r56;
cvt.s64.s32 %rd20, %r200;
add.s32 %r201, %r5, 112;
shr.u32 %r202, %r201, 1;
and.b32 %r203, %r202, 1016;
or.b32 %r204, %r203, %r94;
mul.lo.s32 %r205, %r204, %r56;
cvt.s64.s32 %rd21, %r205;
add.s32 %r206, %r5, 120;
and.b32 %r207, %r206, 8;
setp.eq.s32 %p14, %r207, 0;
selp.b64 %rd78, %rd68, %rd67, %p14;
shr.u32 %r208, %r206, 1;
and.b32 %r209, %r208, 1016;
or.b32 %r210, %r209, %r94;
mul.lo.s32 %r211, %r210, %r56;
cvt.s64.s32 %rd22, %r211;
shl.b32 %r212, %r110, 2;
add.s32 %r213, %r128, 2336;
add.s32 %r31, %r213, %r212;
cvt.u64.u32 %rd23, %r7;
add.s32 %r215, %r128, 32;
add.s32 %r32, %r215, %r72;
mul.wide.u32 %rd79, %r115, 4;
cvt.u64.u32 %rd80, %r128;
cvta.shared.u64 %rd81, %rd80;
add.s64 %rd82, %rd81, %rd79;
add.s64 %rd24, %rd82, 2080;
add.s64 %rd25, %rd82, 2112;
add.s64 %rd26, %rd82, 2144;
add.s64 %rd27, %rd82, 2176;
mad.lo.s32 %r33, %r116, 304, %r213;
shl.b32 %r216, %r119, 2;
add.s32 %r217, %r128, %r216;
add.s32 %r34, %r217, 48;
mad.lo.s32 %r35, %r120, 144, %r215;
add.s64 %rd28, %rd82, 2208;
add.s64 %rd29, %rd82, 2240;
add.s64 %rd30, %rd82, 2272;
add.s64 %rd31, %rd82, 2304;
neg.s32 %r579, %r1;
mul.lo.s32 %r578, %r57, 36;
mul.lo.s32 %r38, %r57, 72;
cvt.u64.u32 %rd83, %r117;
and.b64 %rd84, %rd83, 8;
add.s64 %rd35, %rd69, 4;
add.s64 %rd32, %rd35, %rd84;
mul.wide.u32 %rd85, %r6, 4;
add.s64 %rd86, %rd85, 16;
add.s64 %rd33, %rd70, %rd86;
and.b64 %rd87, %rd85, 4;
add.s64 %rd88, %rd87, %rd69;
add.s64 %rd34, %rd88, 8;
add.s64 %rd36, %rd78, %rd86;
add.s64 %rd37, %rd77, %rd86;
add.s64 %rd38, %rd76, %rd86;
add.s64 %rd39, %rd75, %rd86;
add.s64 %rd40, %rd74, %rd86;
add.s64 %rd41, %rd73, %rd86;
add.s64 %rd42, %rd72, %rd86;
add.s64 %rd43, %rd71, %rd86;
mov.f32 %f9, 0f00000000;
mov.b32 %r576, 0;
$L__BB48_9:
cvt.s64.s32 %rd97, %r577;
add.s64 %rd98, %rd6, %rd97;
mul.lo.s64 %rd99, %rd98, 144;
add.s64 %rd100, %rd32, %rd99;
add.s64 %rd101, %rd7, %rd97;
mad.lo.s64 %rd102, %rd101, 144, %rd33;
add.s64 %rd103, %rd34, %rd99;
add.s64 %rd104, %rd35, %rd99;
add.s64 %rd105, %rd22, %rd97;
mad.lo.s64 %rd106, %rd105, 144, %rd36;
add.s64 %rd107, %rd21, %rd97;
mad.lo.s64 %rd108, %rd107, 144, %rd33;
add.s64 %rd109, %rd20, %rd97;
mad.lo.s64 %rd110, %rd109, 144, %rd37;
add.s64 %rd111, %rd19, %rd97;
mad.lo.s64 %rd112, %rd111, 144, %rd33;
add.s64 %rd113, %rd18, %rd97;
mad.lo.s64 %rd114, %rd113, 144, %rd38;
add.s64 %rd115, %rd17, %rd97;
mad.lo.s64 %rd116, %rd115, 144, %rd33;
add.s64 %rd117, %rd16, %rd97;
mad.lo.s64 %rd118, %rd117, 144, %rd39;
add.s64 %rd119, %rd15, %rd97;
mad.lo.s64 %rd120, %rd119, 144, %rd33;
add.s64 %rd121, %rd14, %rd97;
mad.lo.s64 %rd122, %rd121, 144, %rd40;
add.s64 %rd123, %rd13, %rd97;
mad.lo.s64 %rd124, %rd123, 144, %rd33;
add.s64 %rd125, %rd12, %rd97;
mad.lo.s64 %rd126, %rd125, 144, %rd41;
add.s64 %rd127, %rd11, %rd97;
mad.lo.s64 %rd128, %rd127, 144, %rd33;
add.s64 %rd129, %rd10, %rd97;
mad.lo.s64 %rd130, %rd129, 144, %rd42;
add.s64 %rd131, %rd9, %rd97;
mad.lo.s64 %rd132, %rd131, 144, %rd33;
add.s64 %rd133, %rd8, %rd97;
mad.lo.s64 %rd134, %rd133, 144, %rd43;
ld.global.nc.u32 %r449, [%rd102];
and.b32 %r450, %r449, 252645135;
st.shared.u32 [%r30], %r450;
shr.u32 %r451, %r449, 4;
and.b32 %r452, %r451, 252645135;
st.shared.u32 [%r30+32], %r452;
ld.global.nc.u32 %r453, [%rd134];
and.b32 %r454, %r453, 252645135;
st.shared.u32 [%r30+2432], %r454;
shr.u32 %r455, %r453, 4;
and.b32 %r456, %r455, 252645135;
st.shared.u32 [%r30+2464], %r456;
ld.global.nc.u32 %r457, [%rd132];
and.b32 %r458, %r457, 252645135;
st.shared.u32 [%r30+4864], %r458;
shr.u32 %r459, %r457, 4;
and.b32 %r460, %r459, 252645135;
st.shared.u32 [%r30+4896], %r460;
ld.global.nc.u32 %r461, [%rd130];
and.b32 %r462, %r461, 252645135;
st.shared.u32 [%r30+7296], %r462;
shr.u32 %r463, %r461, 4;
and.b32 %r464, %r463, 252645135;
st.shared.u32 [%r30+7328], %r464;
ld.global.nc.u32 %r465, [%rd128];
and.b32 %r466, %r465, 252645135;
st.shared.u32 [%r30+9728], %r466;
shr.u32 %r467, %r465, 4;
and.b32 %r468, %r467, 252645135;
st.shared.u32 [%r30+9760], %r468;
ld.global.nc.u32 %r469, [%rd126];
and.b32 %r470, %r469, 252645135;
st.shared.u32 [%r30+12160], %r470;
shr.u32 %r471, %r469, 4;
and.b32 %r472, %r471, 252645135;
st.shared.u32 [%r30+12192], %r472;
ld.global.nc.u32 %r473, [%rd124];
and.b32 %r474, %r473, 252645135;
st.shared.u32 [%r30+14592], %r474;
shr.u32 %r475, %r473, 4;
and.b32 %r476, %r475, 252645135;
st.shared.u32 [%r30+14624], %r476;
ld.global.nc.u32 %r477, [%rd122];
and.b32 %r478, %r477, 252645135;
st.shared.u32 [%r30+17024], %r478;
shr.u32 %r479, %r477, 4;
and.b32 %r480, %r479, 252645135;
st.shared.u32 [%r30+17056], %r480;
ld.global.nc.u32 %r481, [%rd120];
and.b32 %r482, %r481, 252645135;
st.shared.u32 [%r30+19456], %r482;
shr.u32 %r483, %r481, 4;
and.b32 %r484, %r483, 252645135;
st.shared.u32 [%r30+19488], %r484;
ld.global.nc.u32 %r485, [%rd118];
and.b32 %r486, %r485, 252645135;
st.shared.u32 [%r30+21888], %r486;
shr.u32 %r487, %r485, 4;
and.b32 %r488, %r487, 252645135;
st.shared.u32 [%r30+21920], %r488;
ld.global.nc.u32 %r489, [%rd116];
and.b32 %r490, %r489, 252645135;
st.shared.u32 [%r30+24320], %r490;
shr.u32 %r491, %r489, 4;
and.b32 %r492, %r491, 252645135;
st.shared.u32 [%r30+24352], %r492;
ld.global.nc.u32 %r493, [%rd114];
and.b32 %r494, %r493, 252645135;
st.shared.u32 [%r30+26752], %r494;
shr.u32 %r495, %r493, 4;
and.b32 %r496, %r495, 252645135;
st.shared.u32 [%r30+26784], %r496;
ld.global.nc.u32 %r497, [%rd112];
and.b32 %r498, %r497, 252645135;
st.shared.u32 [%r30+29184], %r498;
shr.u32 %r499, %r497, 4;
and.b32 %r500, %r499, 252645135;
st.shared.u32 [%r30+29216], %r500;
ld.global.nc.u32 %r501, [%rd110];
and.b32 %r502, %r501, 252645135;
st.shared.u32 [%r30+31616], %r502;
shr.u32 %r503, %r501, 4;
and.b32 %r504, %r503, 252645135;
st.shared.u32 [%r30+31648], %r504;
ld.global.nc.u32 %r505, [%rd108];
and.b32 %r506, %r505, 252645135;
st.shared.u32 [%r30+34048], %r506;
shr.u32 %r507, %r505, 4;
and.b32 %r508, %r507, 252645135;
st.shared.u32 [%r30+34080], %r508;
ld.global.nc.u32 %r509, [%rd106];
and.b32 %r510, %r509, 252645135;
st.shared.u32 [%r30+36480], %r510;
shr.u32 %r511, %r509, 4;
and.b32 %r512, %r511, 252645135;
st.shared.u32 [%r30+36512], %r512;
ld.global.nc.u32 %r513, [%rd100];
and.b32 %r514, %r513, 252645135;
ld.global.nc.u32 %r515, [%rd104];
shr.s32 %r516, %r515, %r27;
and.b32 %r517, %r516, 808464432;
or.b32 %r518, %r517, %r514;
shr.u32 %r519, %r518, 8;
shr.u32 %r520, %r518, 16;
shr.u32 %r236, %r518, 24;
ld.global.nc.u32 %r521, [%rd103];
shr.s32 %r522, %r521, %r28;
and.b32 %r523, %r522, 252645135;
ld.global.nc.u32 %r524, [%rd104+4];
shr.s32 %r525, %r524, %r27;
and.b32 %r526, %r525, 808464432;
or.b32 %r527, %r526, %r523;
shr.u32 %r528, %r527, 8;
shr.u32 %r529, %r527, 16;
shr.u32 %r237, %r527, 24;
ld.global.nc.u32 %r219, [%rd104+-4];
{mul.f16x2 %r218,%r219,%r29;
}
and.b32 %r221, %r518, 63;
cvt.rn.f16.s32 %rs7, %r221;
and.b32 %r222, %r527, 63;
cvt.rn.f16.s32 %rs8, %r222;
mov.b32 %r225, {%rs7, %rs8};
{mul.f16x2 %r223,%r218,%r225;
}
and.b32 %r226, %r519, 63;
cvt.rn.f16.s32 %rs9, %r226;
and.b32 %r227, %r528, 63;
cvt.rn.f16.s32 %rs10, %r227;
mov.b32 %r230, {%rs9, %rs10};
{mul.f16x2 %r228,%r218,%r230;
}
and.b32 %r231, %r520, 63;
cvt.rn.f16.s32 %rs11, %r231;
and.b32 %r232, %r529, 63;
cvt.rn.f16.s32 %rs12, %r232;
mov.b32 %r235, {%rs11, %rs12};
{mul.f16x2 %r233,%r218,%r235;
}
cvt.rn.f16.s32 %rs13, %r236;
cvt.rn.f16.s32 %rs14, %r237;
mov.b32 %r240, {%rs13, %rs14};
{mul.f16x2 %r238,%r218,%r240;
}
st.shared.v4.u32 [%r31], {%r223, %r228, %r233, %r238};
cvt.s64.s32 %rd135, %r576;
add.s64 %rd136, %rd23, %rd135;
shl.b64 %rd137, %rd136, 2;
add.s64 %rd138, %rd5, %rd137;
ld.global.nc.u32 %r530, [%rd138];
st.shared.u32 [%r32], %r530;
ld.global.nc.u32 %r531, [%rd138+1024];
st.shared.u32 [%r32+1024], %r531;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r241, %r242, %r243, %r244}, [%rd24];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r245, %r246, %r247, %r248}, [%rd25];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r249, %r250, %r251, %r252}, [%rd26];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r253, %r254, %r255, %r256}, [%rd27];
ld.shared.v4.u32 {%r258, %r260, %r262, %r264}, [%r33];
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f19, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r258;
cvt.f32.f16 %f20, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f21, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r260;
cvt.f32.f16 %f22, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r262;
cvt.f32.f16 %f23, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r262;
cvt.f32.f16 %f24, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r264;
cvt.f32.f16 %f25, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r264;
cvt.f32.f16 %f26, high;}
ld.shared.v4.u32 {%r266, %r268, %r270, %r272}, [%r33+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r266;
cvt.f32.f16 %f27, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r266;
cvt.f32.f16 %f28, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r268;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r268;
cvt.f32.f16 %f30, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r270;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r270;
cvt.f32.f16 %f32, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r272;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r272;
cvt.f32.f16 %f34, high;}
ld.shared.u32 %r285, [%r34];
ld.shared.u32 %r286, [%r34+16];
ld.shared.v4.u32 {%r274, %r292, %r310, %r328}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r274;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r274;
cvt.f32.f16 %f36, high;}
ld.shared.v4.u32 {%r276, %r294, %r312, %r330}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r276;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r276;
cvt.f32.f16 %f38, high;}
mov.b32 %r435, 0;
mov.u32 %r277, %r435;
mov.u32 %r278, %r435;
mov.u32 %r279, %r435;
mov.u32 %r280, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r277, %r278, %r279, %r280}, {%r241, %r242, %r243, %r244}, {%r285, %r286}, {%r277, %r278, %r279, %r280};
mul.ftz.f32 %f83, %f19, %f35;
cvt.rn.f32.s32 %f84, %r277;
fma.rn.ftz.f32 %f85, %f83, %f84, %f12;
fma.rn.ftz.f32 %f86, %f20, %f36, %f85;
mul.ftz.f32 %f87, %f19, %f37;
cvt.rn.f32.s32 %f88, %r278;
fma.rn.ftz.f32 %f89, %f87, %f88, %f11;
fma.rn.ftz.f32 %f90, %f20, %f38, %f89;
mul.ftz.f32 %f91, %f27, %f35;
cvt.rn.f32.s32 %f92, %r279;
fma.rn.ftz.f32 %f93, %f91, %f92, %f10;
fma.rn.ftz.f32 %f94, %f28, %f36, %f93;
mul.ftz.f32 %f95, %f27, %f37;
cvt.rn.f32.s32 %f96, %r280;
fma.rn.ftz.f32 %f97, %f95, %f96, %f9;
fma.rn.ftz.f32 %f98, %f28, %f38, %f97;
ld.shared.u32 %r303, [%r34+32];
ld.shared.u32 %r304, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r292;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r292;
cvt.f32.f16 %f40, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r294;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r294;
cvt.f32.f16 %f42, high;}
mov.u32 %r295, %r435;
mov.u32 %r296, %r435;
mov.u32 %r297, %r435;
mov.u32 %r298, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r295, %r296, %r297, %r298}, {%r245, %r246, %r247, %r248}, {%r303, %r304}, {%r295, %r296, %r297, %r298};
mul.ftz.f32 %f99, %f21, %f39;
cvt.rn.f32.s32 %f100, %r295;
fma.rn.ftz.f32 %f101, %f99, %f100, %f86;
fma.rn.ftz.f32 %f102, %f22, %f40, %f101;
mul.ftz.f32 %f103, %f21, %f41;
cvt.rn.f32.s32 %f104, %r296;
fma.rn.ftz.f32 %f105, %f103, %f104, %f90;
fma.rn.ftz.f32 %f106, %f22, %f42, %f105;
mul.ftz.f32 %f107, %f29, %f39;
cvt.rn.f32.s32 %f108, %r297;
fma.rn.ftz.f32 %f109, %f107, %f108, %f94;
fma.rn.ftz.f32 %f110, %f30, %f40, %f109;
mul.ftz.f32 %f111, %f29, %f41;
cvt.rn.f32.s32 %f112, %r298;
fma.rn.ftz.f32 %f113, %f111, %f112, %f98;
fma.rn.ftz.f32 %f114, %f30, %f42, %f113;
ld.shared.u32 %r321, [%r34+64];
ld.shared.u32 %r322, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r310;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r310;
cvt.f32.f16 %f44, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r312;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r312;
cvt.f32.f16 %f46, high;}
mov.u32 %r313, %r435;
mov.u32 %r314, %r435;
mov.u32 %r315, %r435;
mov.u32 %r316, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r313, %r314, %r315, %r316}, {%r249, %r250, %r251, %r252}, {%r321, %r322}, {%r313, %r314, %r315, %r316};
mul.ftz.f32 %f115, %f23, %f43;
cvt.rn.f32.s32 %f116, %r313;
fma.rn.ftz.f32 %f117, %f115, %f116, %f102;
fma.rn.ftz.f32 %f118, %f24, %f44, %f117;
mul.ftz.f32 %f119, %f23, %f45;
cvt.rn.f32.s32 %f120, %r314;
fma.rn.ftz.f32 %f121, %f119, %f120, %f106;
fma.rn.ftz.f32 %f122, %f24, %f46, %f121;
mul.ftz.f32 %f123, %f31, %f43;
cvt.rn.f32.s32 %f124, %r315;
fma.rn.ftz.f32 %f125, %f123, %f124, %f110;
fma.rn.ftz.f32 %f126, %f32, %f44, %f125;
mul.ftz.f32 %f127, %f31, %f45;
cvt.rn.f32.s32 %f128, %r316;
fma.rn.ftz.f32 %f129, %f127, %f128, %f114;
fma.rn.ftz.f32 %f130, %f32, %f46, %f129;
ld.shared.u32 %r339, [%r34+96];
ld.shared.u32 %r340, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r328;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r328;
cvt.f32.f16 %f48, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r330;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r330;
cvt.f32.f16 %f50, high;}
mov.u32 %r331, %r435;
mov.u32 %r332, %r435;
mov.u32 %r333, %r435;
mov.u32 %r334, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r331, %r332, %r333, %r334}, {%r253, %r254, %r255, %r256}, {%r339, %r340}, {%r331, %r332, %r333, %r334};
mul.ftz.f32 %f131, %f25, %f47;
cvt.rn.f32.s32 %f132, %r331;
fma.rn.ftz.f32 %f133, %f131, %f132, %f118;
fma.rn.ftz.f32 %f134, %f26, %f48, %f133;
mul.ftz.f32 %f135, %f25, %f49;
cvt.rn.f32.s32 %f136, %r332;
fma.rn.ftz.f32 %f137, %f135, %f136, %f122;
fma.rn.ftz.f32 %f138, %f26, %f50, %f137;
mul.ftz.f32 %f139, %f33, %f47;
cvt.rn.f32.s32 %f140, %r333;
fma.rn.ftz.f32 %f141, %f139, %f140, %f126;
fma.rn.ftz.f32 %f142, %f34, %f48, %f141;
mul.ftz.f32 %f143, %f33, %f49;
cvt.rn.f32.s32 %f144, %r334;
fma.rn.ftz.f32 %f145, %f143, %f144, %f130;
fma.rn.ftz.f32 %f146, %f34, %f50, %f145;
bar.sync 0;
cvt.s64.s32 %rd139, %r578;
add.s64 %rd140, %rd23, %rd139;
shl.b64 %rd141, %rd140, 2;
add.s64 %rd142, %rd5, %rd141;
ld.global.nc.u32 %r532, [%rd142];
st.shared.u32 [%r32], %r532;
ld.global.nc.u32 %r533, [%rd142+1024];
st.shared.u32 [%r32+1024], %r533;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r345, %r346, %r347, %r348}, [%rd28];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r349, %r350, %r351, %r352}, [%rd29];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r353, %r354, %r355, %r356}, [%rd30];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r357, %r358, %r359, %r360}, [%rd31];
ld.shared.v4.u32 {%r362, %r364, %r366, %r368}, [%r33+16];
{.reg .f16 low,high;
mov.b32 {low,high},%r362;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r362;
cvt.f32.f16 %f52, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r364;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r364;
cvt.f32.f16 %f54, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r366;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r366;
cvt.f32.f16 %f56, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r368;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r368;
cvt.f32.f16 %f58, high;}
ld.shared.v4.u32 {%r370, %r372, %r374, %r376}, [%r33+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r370;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r370;
cvt.f32.f16 %f60, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r372;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r372;
cvt.f32.f16 %f62, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r374;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r374;
cvt.f32.f16 %f64, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r376;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r376;
cvt.f32.f16 %f66, high;}
ld.shared.u32 %r389, [%r34];
ld.shared.u32 %r390, [%r34+16];
ld.shared.v4.u32 {%r378, %r396, %r414, %r432}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r378;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r378;
cvt.f32.f16 %f68, high;}
ld.shared.v4.u32 {%r380, %r398, %r416, %r434}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r380;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r380;
cvt.f32.f16 %f70, high;}
mov.u32 %r381, %r435;
mov.u32 %r382, %r435;
mov.u32 %r383, %r435;
mov.u32 %r384, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r381, %r382, %r383, %r384}, {%r345, %r346, %r347, %r348}, {%r389, %r390}, {%r381, %r382, %r383, %r384};
mul.ftz.f32 %f147, %f51, %f67;
cvt.rn.f32.s32 %f148, %r381;
fma.rn.ftz.f32 %f149, %f147, %f148, %f134;
fma.rn.ftz.f32 %f150, %f52, %f68, %f149;
mul.ftz.f32 %f151, %f51, %f69;
cvt.rn.f32.s32 %f152, %r382;
fma.rn.ftz.f32 %f153, %f151, %f152, %f138;
fma.rn.ftz.f32 %f154, %f52, %f70, %f153;
mul.ftz.f32 %f155, %f59, %f67;
cvt.rn.f32.s32 %f156, %r383;
fma.rn.ftz.f32 %f157, %f155, %f156, %f142;
fma.rn.ftz.f32 %f158, %f60, %f68, %f157;
mul.ftz.f32 %f159, %f59, %f69;
cvt.rn.f32.s32 %f160, %r384;
fma.rn.ftz.f32 %f161, %f159, %f160, %f146;
fma.rn.ftz.f32 %f162, %f60, %f70, %f161;
ld.shared.u32 %r407, [%r34+32];
ld.shared.u32 %r408, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r396;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r396;
cvt.f32.f16 %f72, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r398;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r398;
cvt.f32.f16 %f74, high;}
mov.u32 %r399, %r435;
mov.u32 %r400, %r435;
mov.u32 %r401, %r435;
mov.u32 %r402, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r399, %r400, %r401, %r402}, {%r349, %r350, %r351, %r352}, {%r407, %r408}, {%r399, %r400, %r401, %r402};
mul.ftz.f32 %f163, %f53, %f71;
cvt.rn.f32.s32 %f164, %r399;
fma.rn.ftz.f32 %f165, %f163, %f164, %f150;
fma.rn.ftz.f32 %f166, %f54, %f72, %f165;
mul.ftz.f32 %f167, %f53, %f73;
cvt.rn.f32.s32 %f168, %r400;
fma.rn.ftz.f32 %f169, %f167, %f168, %f154;
fma.rn.ftz.f32 %f170, %f54, %f74, %f169;
mul.ftz.f32 %f171, %f61, %f71;
cvt.rn.f32.s32 %f172, %r401;
fma.rn.ftz.f32 %f173, %f171, %f172, %f158;
fma.rn.ftz.f32 %f174, %f62, %f72, %f173;
mul.ftz.f32 %f175, %f61, %f73;
cvt.rn.f32.s32 %f176, %r402;
fma.rn.ftz.f32 %f177, %f175, %f176, %f162;
fma.rn.ftz.f32 %f178, %f62, %f74, %f177;
ld.shared.u32 %r425, [%r34+64];
ld.shared.u32 %r426, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r414;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r414;
cvt.f32.f16 %f76, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r416;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r416;
cvt.f32.f16 %f78, high;}
mov.u32 %r417, %r435;
mov.u32 %r418, %r435;
mov.u32 %r419, %r435;
mov.u32 %r420, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r417, %r418, %r419, %r420}, {%r353, %r354, %r355, %r356}, {%r425, %r426}, {%r417, %r418, %r419, %r420};
mul.ftz.f32 %f179, %f55, %f75;
cvt.rn.f32.s32 %f180, %r417;
fma.rn.ftz.f32 %f181, %f179, %f180, %f166;
fma.rn.ftz.f32 %f182, %f56, %f76, %f181;
mul.ftz.f32 %f183, %f55, %f77;
cvt.rn.f32.s32 %f184, %r418;
fma.rn.ftz.f32 %f185, %f183, %f184, %f170;
fma.rn.ftz.f32 %f186, %f56, %f78, %f185;
mul.ftz.f32 %f187, %f63, %f75;
cvt.rn.f32.s32 %f188, %r419;
fma.rn.ftz.f32 %f189, %f187, %f188, %f174;
fma.rn.ftz.f32 %f190, %f64, %f76, %f189;
mul.ftz.f32 %f191, %f63, %f77;
cvt.rn.f32.s32 %f192, %r420;
fma.rn.ftz.f32 %f193, %f191, %f192, %f178;
fma.rn.ftz.f32 %f194, %f64, %f78, %f193;
ld.shared.u32 %r443, [%r34+96];
ld.shared.u32 %r444, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r432;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r432;
cvt.f32.f16 %f80, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r434;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r434;
cvt.f32.f16 %f82, high;}
mov.u32 %r436, %r435;
mov.u32 %r437, %r435;
mov.u32 %r438, %r435;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r435, %r436, %r437, %r438}, {%r357, %r358, %r359, %r360}, {%r443, %r444}, {%r435, %r436, %r437, %r438};
mul.ftz.f32 %f195, %f57, %f79;
cvt.rn.f32.s32 %f196, %r435;
fma.rn.ftz.f32 %f197, %f195, %f196, %f182;
fma.rn.ftz.f32 %f12, %f58, %f80, %f197;
mul.ftz.f32 %f198, %f57, %f81;
cvt.rn.f32.s32 %f199, %r436;
fma.rn.ftz.f32 %f200, %f198, %f199, %f186;
fma.rn.ftz.f32 %f11, %f58, %f82, %f200;
mul.ftz.f32 %f201, %f65, %f79;
cvt.rn.f32.s32 %f202, %r437;
fma.rn.ftz.f32 %f203, %f201, %f202, %f190;
fma.rn.ftz.f32 %f10, %f66, %f80, %f203;
mul.ftz.f32 %f204, %f65, %f81;
cvt.rn.f32.s32 %f205, %r438;
fma.rn.ftz.f32 %f206, %f204, %f205, %f194;
fma.rn.ftz.f32 %f9, %f66, %f82, %f206;
bar.sync 0;
add.s32 %r579, %r579, 1;
setp.ne.s32 %p15, %r579, 0;
add.s32 %r578, %r578, %r38;
add.s32 %r577, %r577, 1;
add.s32 %r576, %r576, %r38;
@%p15 bra $L__BB48_9;
$L__BB48_10:
shl.b32 %r534, %r6, 1;
and.b32 %r47, %r534, 6;
shl.b32 %r535, %r5, 3;
shr.u32 %r536, %r6, 2;
add.s32 %r48, %r535, %r536;
neg.ftz.f32 %f13, %f14;
setp.gt.s32 %p16, %r54, 2;
@%p16 bra $L__BB48_17;
setp.eq.s32 %p19, %r54, 1;
@%p19 bra $L__BB48_23;
setp.eq.s32 %p20, %r54, 2;
@%p20 bra $L__BB48_13;
bra.uni $L__BB48_31;
$L__BB48_13:
setp.ge.s32 %p25, %r47, %r25;
shl.b32 %r551, %r47, 2;
add.s32 %r50, %r73, %r551;
@%p25 bra $L__BB48_15;
mul.ftz.f32 %f243, %f10, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f244, %f243;
add.ftz.f32 %f245, %f244, 0f3F800000;
div.approx.ftz.f32 %f246, %f10, %f245;
mul.ftz.f32 %f247, %f12, %f246;
ld.shared.u32 %r553, [%r50];
mad.lo.s32 %r554, %r553, %r58, %r48;
cvt.s64.s32 %rd159, %r554;
add.s64 %rd160, %rd4, %rd159;
shl.b64 %rd161, %rd160, 2;
add.s64 %rd162, %rd1, %rd161;
st.global.f32 [%rd162], %f247;
$L__BB48_15:
add.s32 %r555, %r47, 1;
setp.ge.s32 %p26, %r555, %r25;
@%p26 bra $L__BB48_35;
mul.ftz.f32 %f248, %f9, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f249, %f248;
add.ftz.f32 %f250, %f249, 0f3F800000;
div.approx.ftz.f32 %f251, %f9, %f250;
mul.ftz.f32 %f252, %f11, %f251;
ld.shared.u32 %r556, [%r50+4];
mad.lo.s32 %r557, %r556, %r58, %r48;
cvt.s64.s32 %rd163, %r557;
add.s64 %rd164, %rd4, %rd163;
shl.b64 %rd165, %rd164, 2;
add.s64 %rd166, %rd1, %rd165;
st.global.f32 [%rd166], %f252;
bra.uni $L__BB48_35;
$L__BB48_17:
setp.eq.s32 %p17, %r54, 3;
@%p17 bra $L__BB48_27;
setp.eq.s32 %p18, %r54, 6;
@%p18 bra $L__BB48_19;
bra.uni $L__BB48_31;
$L__BB48_19:
setp.ge.s32 %p21, %r47, %r25;
shl.b32 %r537, %r47, 2;
add.s32 %r52, %r73, %r537;
@%p21 bra $L__BB48_21;
min.ftz.f32 %f207, %f10, %f14;
min.ftz.f32 %f208, %f12, %f14;
max.ftz.f32 %f209, %f208, %f13;
mul.ftz.f32 %f210, %f207, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f211, %f210;
add.ftz.f32 %f212, %f211, 0f3F800000;
div.approx.ftz.f32 %f213, %f207, %f212;
mul.ftz.f32 %f214, %f209, %f213;
ld.shared.u32 %r539, [%r52];
mad.lo.s32 %r540, %r539, %r58, %r48;
cvt.s64.s32 %rd143, %r540;
add.s64 %rd144, %rd4, %rd143;
shl.b64 %rd145, %rd144, 2;
add.s64 %rd146, %rd1, %rd145;
st.global.f32 [%rd146], %f214;
$L__BB48_21:
add.s32 %r541, %r47, 1;
setp.ge.s32 %p22, %r541, %r25;
@%p22 bra $L__BB48_35;
min.ftz.f32 %f215, %f9, %f14;
min.ftz.f32 %f216, %f11, %f14;
max.ftz.f32 %f217, %f216, %f13;
mul.ftz.f32 %f218, %f215, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f219, %f218;
add.ftz.f32 %f220, %f219, 0f3F800000;
div.approx.ftz.f32 %f221, %f215, %f220;
mul.ftz.f32 %f222, %f217, %f221;
ld.shared.u32 %r542, [%r52+4];
mad.lo.s32 %r543, %r542, %r58, %r48;
cvt.s64.s32 %rd147, %r543;
add.s64 %rd148, %rd4, %rd147;
shl.b64 %rd149, %rd148, 2;
add.s64 %rd150, %rd1, %rd149;
st.global.f32 [%rd150], %f222;
bra.uni $L__BB48_35;
$L__BB48_23:
setp.ge.s32 %p27, %r47, %r25;
shl.b32 %r558, %r47, 2;
add.s32 %r49, %r73, %r558;
@%p27 bra $L__BB48_25;
mul.ftz.f32 %f253, %f10, 0f3F000000;
mul.ftz.f32 %f254, %f10, 0f3F4C422A;
mul.ftz.f32 %f255, %f10, 0f3D372713;
fma.rn.ftz.f32 %f256, %f10, %f255, 0f3F800000;
mul.ftz.f32 %f257, %f254, %f256;
tanh.approx.f32 %f258, %f257;
add.ftz.f32 %f259, %f258, 0f3F800000;
mul.ftz.f32 %f260, %f253, %f259;
mul.ftz.f32 %f261, %f12, %f260;
ld.shared.u32 %r560, [%r49];
mad.lo.s32 %r561, %r560, %r58, %r48;
cvt.s64.s32 %rd167, %r561;
add.s64 %rd168, %rd4, %rd167;
shl.b64 %rd169, %rd168, 2;
add.s64 %rd170, %rd1, %rd169;
st.global.f32 [%rd170], %f261;
$L__BB48_25:
add.s32 %r562, %r47, 1;
setp.ge.s32 %p28, %r562, %r25;
@%p28 bra $L__BB48_35;
mul.ftz.f32 %f262, %f9, 0f3F000000;
mul.ftz.f32 %f263, %f9, 0f3F4C422A;
mul.ftz.f32 %f264, %f9, 0f3D372713;
fma.rn.ftz.f32 %f265, %f9, %f264, 0f3F800000;
mul.ftz.f32 %f266, %f263, %f265;
tanh.approx.f32 %f267, %f266;
add.ftz.f32 %f268, %f267, 0f3F800000;
mul.ftz.f32 %f269, %f262, %f268;
mul.ftz.f32 %f270, %f11, %f269;
ld.shared.u32 %r563, [%r49+4];
mad.lo.s32 %r564, %r563, %r58, %r48;
cvt.s64.s32 %rd171, %r564;
add.s64 %rd172, %rd4, %rd171;
shl.b64 %rd173, %rd172, 2;
add.s64 %rd174, %rd1, %rd173;
st.global.f32 [%rd174], %f270;
bra.uni $L__BB48_35;
$L__BB48_27:
setp.ge.s32 %p23, %r47, %r25;
shl.b32 %r544, %r47, 2;
add.s32 %r51, %r73, %r544;
@%p23 bra $L__BB48_29;
min.ftz.f32 %f223, %f10, 0f40E00000;
min.ftz.f32 %f224, %f12, 0f40E00000;
max.ftz.f32 %f225, %f224, 0fC0E00000;
mul.ftz.f32 %f226, %f223, 0fBFD9DB23;
mul.ftz.f32 %f227, %f226, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f228, %f227;
add.ftz.f32 %f229, %f228, 0f3F800000;
div.approx.ftz.f32 %f230, %f223, %f229;
add.ftz.f32 %f231, %f225, 0f3F800000;
mul.ftz.f32 %f232, %f231, %f230;
ld.shared.u32 %r546, [%r51];
mad.lo.s32 %r547, %r546, %r58, %r48;
cvt.s64.s32 %rd151, %r547;
add.s64 %rd152, %rd4, %rd151;
shl.b64 %rd153, %rd152, 2;
add.s64 %rd154, %rd1, %rd153;
st.global.f32 [%rd154], %f232;
$L__BB48_29:
add.s32 %r548, %r47, 1;
setp.ge.s32 %p24, %r548, %r25;
@%p24 bra $L__BB48_35;
min.ftz.f32 %f233, %f9, 0f40E00000;
min.ftz.f32 %f234, %f11, 0f40E00000;
max.ftz.f32 %f235, %f234, 0fC0E00000;
mul.ftz.f32 %f236, %f233, 0fBFD9DB23;
mul.ftz.f32 %f237, %f236, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f238, %f237;
add.ftz.f32 %f239, %f238, 0f3F800000;
div.approx.ftz.f32 %f240, %f233, %f239;
add.ftz.f32 %f241, %f235, 0f3F800000;
mul.ftz.f32 %f242, %f241, %f240;
ld.shared.u32 %r549, [%r51+4];
mad.lo.s32 %r550, %r549, %r58, %r48;
cvt.s64.s32 %rd155, %r550;
add.s64 %rd156, %rd4, %rd155;
shl.b64 %rd157, %rd156, 2;
add.s64 %rd158, %rd1, %rd157;
st.global.f32 [%rd158], %f242;
bra.uni $L__BB48_35;
$L__BB48_31:
setp.ge.s32 %p29, %r47, %r25;
shl.b32 %r565, %r47, 2;
add.s32 %r53, %r73, %r565;
@%p29 bra $L__BB48_33;
mul.ftz.f32 %f271, %f12, %f10;
ld.shared.u32 %r567, [%r53];
mad.lo.s32 %r568, %r567, %r58, %r48;
cvt.s64.s32 %rd175, %r568;
add.s64 %rd176, %rd4, %rd175;
shl.b64 %rd177, %rd176, 2;
add.s64 %rd178, %rd1, %rd177;
st.global.f32 [%rd178], %f271;
$L__BB48_33:
add.s32 %r569, %r47, 1;
setp.ge.s32 %p30, %r569, %r25;
@%p30 bra $L__BB48_35;
mul.ftz.f32 %f272, %f11, %f9;
ld.shared.u32 %r570, [%r53+4];
mad.lo.s32 %r571, %r570, %r58, %r48;
cvt.s64.s32 %rd179, %r571;
add.s64 %rd180, %rd4, %rd179;
shl.b64 %rd181, %rd180, 2;
add.s64 %rd182, %rd1, %rd181;
st.global.f32 [%rd182], %f272;
$L__BB48_35:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<28>;
.reg .b16 %rs<21>;
.reg .b32 %r<1009>;
.reg .b32 %f<425>;
.reg .b64 %rd<265>;
ld.param.u32 %r129, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r128, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r123, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r122, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u32 %r1, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12];
ld.param.u32 %r2, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+4];
ld.param.u32 %r3, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
ld.param.u32 %r4, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r5, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r6, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u32 %r7, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24];
ld.param.u32 %r8, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24+4];
ld.param.u32 %r9, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24+8];
ld.param.u32 %r10, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28];
ld.param.u32 %r11, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28+4];
ld.param.u32 %r12, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28+8];
ld.param.u64 %rd85, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u64 %rd86, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd83, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd87, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd88, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u64 %rd84, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6];
ld.param.u32 %r134, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13];
ld.param.u32 %r118, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r119, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r120, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r121, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r125, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r126, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r127, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r131, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r132, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r133, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
cvta.to.global.u64 %rd1, %rd88;
cvta.to.global.u64 %rd2, %rd85;
cvta.to.global.u64 %rd3, %rd86;
cvta.to.global.u64 %rd4, %rd87;
add.s32 %r13, %r134, 127;
mov.u32 %r14, %tid.y;
shl.b32 %r135, %r14, 5;
mov.u32 %r15, %tid.x;
add.s32 %r16, %r135, %r15;
setp.gt.u32 %p4, %r16, 7;
shl.b32 %r136, %r16, 2;
mov.u32 %r137, ids_dst_shared;
add.s32 %r17, %r137, %r136;
@%p4 bra $L__BB96_2;
st.shared.u32 [%r17], %r16;
$L__BB96_2:
bar.sync 0;
mov.u32 %r18, %ctaid.x;
shr.s32 %r138, %r13, 31;
shr.u32 %r139, %r138, 25;
add.s32 %r140, %r13, %r139;
shr.s32 %r141, %r140, 7;
mul.lo.s32 %r142, %r141, %r3;
mul.lo.s32 %r143, %r142, %r6;
mul.lo.s32 %r144, %r143, %r9;
mul.lo.s32 %r19, %r144, %r12;
mul.wide.u32 %rd5, %r19, %r18;
mov.u32 %r145, %nctaid.x;
cvt.u64.u32 %rd6, %r145;
and.b64 %rd89, %rd5, 9223372032559808512;
setp.ne.s64 %p5, %rd89, 0;
@%p5 bra $L__BB96_4;
cvt.u32.u64 %r146, %rd6;
cvt.u32.u64 %r147, %rd5;
div.u32 %r148, %r147, %r146;
cvt.u64.u32 %rd262, %r148;
bra.uni $L__BB96_5;
$L__BB96_4:
div.u64 %rd262, %rd5, %rd6;
$L__BB96_5:
cvt.u32.u64 %r988, %rd262;
add.s32 %r149, %r18, 1;
mul.wide.u32 %rd10, %r19, %r149;
and.b64 %rd90, %rd10, 9223372032559808512;
setp.ne.s64 %p6, %rd90, 0;
@%p6 bra $L__BB96_7;
cvt.u32.u64 %r150, %rd6;
cvt.u32.u64 %r151, %rd10;
div.u32 %r152, %r151, %r150;
cvt.u64.u32 %rd263, %r152;
bra.uni $L__BB96_8;
$L__BB96_7:
div.u64 %rd263, %rd10, %rd6;
$L__BB96_8:
cvt.u32.u64 %r21, %rd263;
mul.hi.u32 %r153, %r988, %r1;
add.s32 %r154, %r153, %r988;
shr.u32 %r155, %r154, %r2;
mul.lo.s32 %r157, %r155, %r3;
sub.s32 %r987, %r988, %r157;
sub.s32 %r158, %r21, %r157;
min.u32 %r1001, %r3, %r158;
setp.lt.s32 %p27, %r988, %r21;
setp.ge.s32 %p7, %r988, %r21;
setp.gt.u32 %p8, %r3, %r158;
mov.u32 %r160, data_mul_mat_q;
add.s32 %r161, %r160, %r136;
add.s32 %r24, %r161, 32;
or.pred %p9, %p7, %p8;
@%p9 bra $L__BB96_29;
mul.wide.s32 %rd14, %r121, 8;
shl.b32 %r162, %r15, 1;
and.b32 %r163, %r162, 2032;
and.b32 %r164, %r15, 7;
or.b32 %r165, %r163, %r164;
shl.b32 %r166, %r14, 4;
shr.u32 %r167, %r15, 1;
add.s32 %r168, %r166, %r167;
and.b32 %r169, %r168, 127;
mul.lo.s32 %r170, %r119, %r169;
cvt.s64.s32 %rd15, %r170;
and.b32 %r29, %r162, 2;
shl.b32 %r171, %r15, 2;
and.b32 %r30, %r171, 4;
mad.lo.s32 %r172, %r169, 76, %r30;
and.b32 %r173, %r15, 15;
shr.u32 %r174, %r15, 2;
and.b32 %r175, %r174, 252;
mad.lo.s32 %r176, %r14, 1216, %r175;
mad.lo.s32 %r177, %r173, 76, %r176;
add.s32 %r31, %r174, %r166;
shl.b32 %r178, %r15, 3;
and.b32 %r179, %r178, 8160;
add.s32 %r180, %r179, %r15;
and.b32 %r32, %r162, 6;
mul.lo.s32 %r181, %r14, %r119;
cvt.s64.s32 %rd16, %r181;
mad.lo.s32 %r182, %r14, 76, %r165;
shl.b32 %r183, %r182, 2;
add.s32 %r185, %r160, %r183;
add.s32 %r33, %r185, 2080;
shl.b32 %r186, %r119, 3;
add.s32 %r187, %r181, %r186;
cvt.s64.s32 %rd17, %r187;
shl.b32 %r188, %r119, 4;
add.s32 %r189, %r188, %r181;
cvt.s64.s32 %rd18, %r189;
add.s32 %r190, %r189, %r186;
cvt.s64.s32 %rd19, %r190;
shl.b32 %r191, %r119, 5;
add.s32 %r192, %r191, %r181;
cvt.s64.s32 %rd20, %r192;
add.s32 %r193, %r192, %r186;
cvt.s64.s32 %rd21, %r193;
add.s32 %r194, %r188, %r192;
cvt.s64.s32 %rd22, %r194;
add.s32 %r195, %r194, %r186;
cvt.s64.s32 %rd23, %r195;
shl.b32 %r196, %r119, 6;
add.s32 %r197, %r196, %r181;
cvt.s64.s32 %rd24, %r197;
add.s32 %r198, %r197, %r186;
cvt.s64.s32 %rd25, %r198;
add.s32 %r199, %r188, %r197;
cvt.s64.s32 %rd26, %r199;
add.s32 %r200, %r199, %r186;
cvt.s64.s32 %rd27, %r200;
add.s32 %r201, %r191, %r197;
cvt.s64.s32 %rd28, %r201;
add.s32 %r202, %r201, %r186;
cvt.s64.s32 %rd29, %r202;
add.s32 %r203, %r188, %r201;
cvt.s64.s32 %rd30, %r203;
add.s32 %r204, %r203, %r186;
cvt.s64.s32 %rd31, %r204;
shl.b32 %r205, %r172, 2;
add.s32 %r206, %r160, 2336;
add.s32 %r34, %r206, %r205;
cvt.u64.u32 %rd32, %r16;
mul.wide.u32 %rd91, %r177, 4;
cvt.u64.u32 %rd92, %r160;
cvta.shared.u64 %rd93, %rd92;
add.s64 %rd94, %rd93, %rd91;
add.s64 %rd33, %rd94, 2080;
add.s64 %rd34, %rd94, 2112;
add.s64 %rd35, %rd94, 2144;
add.s64 %rd36, %rd94, 2176;
mad.lo.s32 %r35, %r31, 304, %r206;
shl.b32 %r207, %r180, 2;
add.s32 %r208, %r160, %r207;
add.s32 %r36, %r208, 48;
mad.lo.s32 %r209, %r32, 144, %r160;
add.s32 %r37, %r209, 32;
add.s64 %rd37, %rd94, 2208;
add.s64 %rd38, %rd94, 2240;
add.s64 %rd39, %rd94, 2272;
add.s64 %rd40, %rd94, 2304;
and.b32 %r210, %r178, 24;
add.s32 %r38, %r137, %r210;
or.b32 %r39, %r32, 1;
neg.s32 %r40, %r3;
mul.lo.s32 %r41, %r120, 72;
cvt.u64.u32 %rd95, %r178;
and.b64 %rd96, %rd95, 8;
add.s64 %rd44, %rd2, 4;
add.s64 %rd41, %rd44, %rd96;
mul.wide.u32 %rd97, %r15, 4;
add.s64 %rd98, %rd97, %rd2;
add.s64 %rd42, %rd98, 16;
and.b64 %rd99, %rd97, 4;
add.s64 %rd100, %rd99, %rd2;
add.s64 %rd43, %rd100, 8;
cvta.to.global.u64 %rd45, %rd83;
$L__BB96_10:
setp.eq.s64 %p10, %rd83, 0;
mul.hi.u32 %r212, %r988, %r1;
add.s32 %r213, %r212, %r988;
shr.u32 %r214, %r213, %r2;
mul.hi.u32 %r215, %r214, %r10;
add.s32 %r216, %r215, %r214;
shr.u32 %r217, %r216, %r11;
mul.lo.s32 %r218, %r217, %r12;
sub.s32 %r219, %r214, %r218;
mul.hi.u32 %r220, %r217, %r4;
add.s32 %r221, %r220, %r217;
shr.u32 %r222, %r221, %r5;
mul.lo.s32 %r223, %r222, %r6;
sub.s32 %r989, %r217, %r223;
mul.hi.u32 %r224, %r222, %r7;
add.s32 %r225, %r224, %r222;
shr.u32 %r45, %r225, %r8;
mul.lo.s32 %r226, %r45, %r9;
sub.s32 %r46, %r222, %r226;
shl.b32 %r990, %r219, 3;
add.s32 %r227, %r990, 8;
min.s32 %r991, %r227, %r118;
mul.lo.s32 %r228, %r989, %r126;
mad.lo.s32 %r992, %r46, %r132, %r228;
mul.wide.s32 %rd101, %r46, %r133;
mul.wide.s32 %rd102, %r989, %r127;
cvt.s64.s32 %rd46, %r219;
mad.lo.s64 %rd103, %rd14, %rd46, %rd102;
add.s64 %rd264, %rd103, %rd101;
@%p10 bra $L__BB96_16;
shl.b64 %rd104, %rd46, 4;
add.s64 %rd105, %rd4, %rd104;
ld.global.nc.u32 %r989, [%rd105];
ld.global.nc.u32 %r990, [%rd105+4];
ld.global.nc.u32 %r991, [%rd105+8];
setp.ne.s32 %p11, %r990, %r991;
@%p11 bra $L__BB96_13;
add.s32 %r232, %r988, %r3;
mul.hi.u32 %r233, %r232, %r1;
add.s32 %r234, %r233, %r232;
shr.u32 %r235, %r234, %r2;
mul.lo.s32 %r988, %r235, %r3;
sub.s32 %r236, %r21, %r988;
min.u32 %r1001, %r3, %r236;
bra.uni $L__BB96_28;
$L__BB96_13:
setp.gt.u32 %p12, %r16, 7;
bar.sync 0;
@%p12 bra $L__BB96_15;
add.s32 %r229, %r990, %r16;
mul.wide.s32 %rd106, %r229, 4;
add.s64 %rd107, %rd45, %rd106;
ld.global.nc.u32 %r230, [%rd107];
st.shared.u32 [%r17], %r230;
$L__BB96_15:
bar.sync 0;
mov.b64 %rd264, 0;
mov.b32 %r992, 0;
$L__BB96_16:
mad.lo.s32 %r237, %r990, 36, %r992;
shl.b32 %r238, %r45, 7;
cvt.s64.s32 %rd109, %r238;
add.s64 %rd49, %rd264, %rd109;
mul.hi.u32 %r239, %r46, %r128;
add.s32 %r240, %r239, %r46;
shr.u32 %r241, %r240, %r129;
mul.lo.s32 %r59, %r241, %r131;
mul.hi.u32 %r242, %r989, %r122;
add.s32 %r243, %r242, %r989;
shr.u32 %r244, %r243, %r123;
mul.lo.s32 %r60, %r244, %r125;
mul.lo.s32 %r61, %r238, %r119;
cvt.s64.s32 %rd50, %r237;
sub.s32 %r62, %r991, %r990;
setp.ge.s32 %p13, %r987, %r3;
mov.f32 %f413, 0f00000000;
mov.f32 %f414, %f413;
mov.f32 %f415, %f413;
mov.f32 %f416, %f413;
@%p13 bra $L__BB96_19;
shl.b64 %rd110, %rd50, 2;
add.s64 %rd51, %rd3, %rd110;
mov.f32 %f26, 0f3F800000;
{ cvt.rn.f16.f32 %rs1, %f26;}
mov.f32 %f27, 0fBF800000;
{ cvt.rn.f16.f32 %rs2, %f27;}
mov.b32 %r63, {%rs1, %rs2};
add.s32 %r996, %r40, %r987;
mad.lo.s32 %r245, %r987, 72, 36;
mul.lo.s32 %r995, %r120, %r245;
add.s32 %r246, %r987, %r61;
add.s32 %r247, %r246, %r59;
add.s32 %r994, %r247, %r60;
mul.lo.s32 %r993, %r41, %r987;
mov.f32 %f413, 0f00000000;
$L__BB96_18:
cvt.s64.s32 %rd119, %r994;
add.s64 %rd120, %rd15, %rd119;
mul.lo.s64 %rd121, %rd120, 144;
add.s64 %rd122, %rd41, %rd121;
add.s64 %rd123, %rd16, %rd119;
mad.lo.s64 %rd124, %rd123, 144, %rd42;
add.s64 %rd125, %rd43, %rd121;
add.s64 %rd126, %rd44, %rd121;
add.s64 %rd127, %rd31, %rd119;
mad.lo.s64 %rd128, %rd127, 144, %rd42;
add.s64 %rd129, %rd30, %rd119;
mad.lo.s64 %rd130, %rd129, 144, %rd42;
add.s64 %rd131, %rd29, %rd119;
mad.lo.s64 %rd132, %rd131, 144, %rd42;
add.s64 %rd133, %rd28, %rd119;
mad.lo.s64 %rd134, %rd133, 144, %rd42;
add.s64 %rd135, %rd27, %rd119;
mad.lo.s64 %rd136, %rd135, 144, %rd42;
add.s64 %rd137, %rd26, %rd119;
mad.lo.s64 %rd138, %rd137, 144, %rd42;
add.s64 %rd139, %rd25, %rd119;
mad.lo.s64 %rd140, %rd139, 144, %rd42;
add.s64 %rd141, %rd24, %rd119;
mad.lo.s64 %rd142, %rd141, 144, %rd42;
add.s64 %rd143, %rd23, %rd119;
mad.lo.s64 %rd144, %rd143, 144, %rd42;
add.s64 %rd145, %rd22, %rd119;
mad.lo.s64 %rd146, %rd145, 144, %rd42;
add.s64 %rd147, %rd21, %rd119;
mad.lo.s64 %rd148, %rd147, 144, %rd42;
add.s64 %rd149, %rd20, %rd119;
mad.lo.s64 %rd150, %rd149, 144, %rd42;
add.s64 %rd151, %rd19, %rd119;
mad.lo.s64 %rd152, %rd151, 144, %rd42;
add.s64 %rd153, %rd18, %rd119;
mad.lo.s64 %rd154, %rd153, 144, %rd42;
add.s64 %rd155, %rd17, %rd119;
mad.lo.s64 %rd156, %rd155, 144, %rd42;
ld.global.nc.u32 %r479, [%rd124];
and.b32 %r480, %r479, 252645135;
st.shared.u32 [%r33], %r480;
shr.u32 %r481, %r479, 4;
and.b32 %r482, %r481, 252645135;
st.shared.u32 [%r33+32], %r482;
ld.global.nc.u32 %r483, [%rd156];
and.b32 %r484, %r483, 252645135;
st.shared.u32 [%r33+2432], %r484;
shr.u32 %r485, %r483, 4;
and.b32 %r486, %r485, 252645135;
st.shared.u32 [%r33+2464], %r486;
ld.global.nc.u32 %r487, [%rd154];
and.b32 %r488, %r487, 252645135;
st.shared.u32 [%r33+4864], %r488;
shr.u32 %r489, %r487, 4;
and.b32 %r490, %r489, 252645135;
st.shared.u32 [%r33+4896], %r490;
ld.global.nc.u32 %r491, [%rd152];
and.b32 %r492, %r491, 252645135;
st.shared.u32 [%r33+7296], %r492;
shr.u32 %r493, %r491, 4;
and.b32 %r494, %r493, 252645135;
st.shared.u32 [%r33+7328], %r494;
ld.global.nc.u32 %r495, [%rd150];
and.b32 %r496, %r495, 252645135;
st.shared.u32 [%r33+9728], %r496;
shr.u32 %r497, %r495, 4;
and.b32 %r498, %r497, 252645135;
st.shared.u32 [%r33+9760], %r498;
ld.global.nc.u32 %r499, [%rd148];
and.b32 %r500, %r499, 252645135;
st.shared.u32 [%r33+12160], %r500;
shr.u32 %r501, %r499, 4;
and.b32 %r502, %r501, 252645135;
st.shared.u32 [%r33+12192], %r502;
ld.global.nc.u32 %r503, [%rd146];
and.b32 %r504, %r503, 252645135;
st.shared.u32 [%r33+14592], %r504;
shr.u32 %r505, %r503, 4;
and.b32 %r506, %r505, 252645135;
st.shared.u32 [%r33+14624], %r506;
ld.global.nc.u32 %r507, [%rd144];
and.b32 %r508, %r507, 252645135;
st.shared.u32 [%r33+17024], %r508;
shr.u32 %r509, %r507, 4;
and.b32 %r510, %r509, 252645135;
st.shared.u32 [%r33+17056], %r510;
ld.global.nc.u32 %r511, [%rd142];
and.b32 %r512, %r511, 252645135;
st.shared.u32 [%r33+19456], %r512;
shr.u32 %r513, %r511, 4;
and.b32 %r514, %r513, 252645135;
st.shared.u32 [%r33+19488], %r514;
ld.global.nc.u32 %r515, [%rd140];
and.b32 %r516, %r515, 252645135;
st.shared.u32 [%r33+21888], %r516;
shr.u32 %r517, %r515, 4;
and.b32 %r518, %r517, 252645135;
st.shared.u32 [%r33+21920], %r518;
ld.global.nc.u32 %r519, [%rd138];
and.b32 %r520, %r519, 252645135;
st.shared.u32 [%r33+24320], %r520;
shr.u32 %r521, %r519, 4;
and.b32 %r522, %r521, 252645135;
st.shared.u32 [%r33+24352], %r522;
ld.global.nc.u32 %r523, [%rd136];
and.b32 %r524, %r523, 252645135;
st.shared.u32 [%r33+26752], %r524;
shr.u32 %r525, %r523, 4;
and.b32 %r526, %r525, 252645135;
st.shared.u32 [%r33+26784], %r526;
ld.global.nc.u32 %r527, [%rd134];
and.b32 %r528, %r527, 252645135;
st.shared.u32 [%r33+29184], %r528;
shr.u32 %r529, %r527, 4;
and.b32 %r530, %r529, 252645135;
st.shared.u32 [%r33+29216], %r530;
ld.global.nc.u32 %r531, [%rd132];
and.b32 %r532, %r531, 252645135;
st.shared.u32 [%r33+31616], %r532;
shr.u32 %r533, %r531, 4;
and.b32 %r534, %r533, 252645135;
st.shared.u32 [%r33+31648], %r534;
ld.global.nc.u32 %r535, [%rd130];
and.b32 %r536, %r535, 252645135;
st.shared.u32 [%r33+34048], %r536;
shr.u32 %r537, %r535, 4;
and.b32 %r538, %r537, 252645135;
st.shared.u32 [%r33+34080], %r538;
ld.global.nc.u32 %r539, [%rd128];
and.b32 %r540, %r539, 252645135;
st.shared.u32 [%r33+36480], %r540;
shr.u32 %r541, %r539, 4;
and.b32 %r542, %r541, 252645135;
st.shared.u32 [%r33+36512], %r542;
ld.global.nc.u32 %r543, [%rd122];
and.b32 %r544, %r543, 252645135;
ld.global.nc.u32 %r545, [%rd126];
shr.s32 %r546, %r545, %r29;
and.b32 %r547, %r546, 808464432;
or.b32 %r548, %r547, %r544;
shr.u32 %r549, %r548, 8;
shr.u32 %r550, %r548, 16;
shr.u32 %r266, %r548, 24;
ld.global.nc.u32 %r551, [%rd125];
shr.s32 %r552, %r551, %r30;
and.b32 %r553, %r552, 252645135;
ld.global.nc.u32 %r554, [%rd126+4];
shr.s32 %r555, %r554, %r29;
and.b32 %r556, %r555, 808464432;
or.b32 %r557, %r556, %r553;
shr.u32 %r558, %r557, 8;
shr.u32 %r559, %r557, 16;
shr.u32 %r267, %r557, 24;
ld.global.nc.u32 %r249, [%rd126+-4];
{mul.f16x2 %r248,%r249,%r63;
}
and.b32 %r251, %r548, 63;
cvt.rn.f16.s32 %rs3, %r251;
and.b32 %r252, %r557, 63;
cvt.rn.f16.s32 %rs4, %r252;
mov.b32 %r255, {%rs3, %rs4};
{mul.f16x2 %r253,%r248,%r255;
}
and.b32 %r256, %r549, 63;
cvt.rn.f16.s32 %rs5, %r256;
and.b32 %r257, %r558, 63;
cvt.rn.f16.s32 %rs6, %r257;
mov.b32 %r260, {%rs5, %rs6};
{mul.f16x2 %r258,%r248,%r260;
}
and.b32 %r261, %r550, 63;
cvt.rn.f16.s32 %rs7, %r261;
and.b32 %r262, %r559, 63;
cvt.rn.f16.s32 %rs8, %r262;
mov.b32 %r265, {%rs7, %rs8};
{mul.f16x2 %r263,%r248,%r265;
}
cvt.rn.f16.s32 %rs9, %r266;
cvt.rn.f16.s32 %rs10, %r267;
mov.b32 %r270, {%rs9, %rs10};
{mul.f16x2 %r268,%r248,%r270;
}
)PTX"
R"PTX(st.shared.v4.u32 [%r34], {%r253, %r258, %r263, %r268};
cvt.s64.s32 %rd157, %r993;
add.s64 %rd158, %rd32, %rd157;
shl.b64 %rd159, %rd158, 2;
add.s64 %rd160, %rd51, %rd159;
ld.global.nc.u32 %r560, [%rd160];
st.shared.u32 [%r24], %r560;
ld.global.nc.u32 %r561, [%rd160+1024];
st.shared.u32 [%r24+1024], %r561;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r271, %r272, %r273, %r274}, [%rd33];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r275, %r276, %r277, %r278}, [%rd34];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r279, %r280, %r281, %r282}, [%rd35];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r283, %r284, %r285, %r286}, [%rd36];
ld.shared.v4.u32 {%r288, %r290, %r292, %r294}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r288;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r288;
cvt.f32.f16 %f30, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r290;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r290;
cvt.f32.f16 %f32, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r292;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r292;
cvt.f32.f16 %f34, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r294;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r294;
cvt.f32.f16 %f36, high;}
ld.shared.v4.u32 {%r296, %r298, %r300, %r302}, [%r35+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r296;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r296;
cvt.f32.f16 %f38, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r298;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r298;
cvt.f32.f16 %f40, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r300;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r300;
cvt.f32.f16 %f42, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r302;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r302;
cvt.f32.f16 %f44, high;}
ld.shared.u32 %r315, [%r36];
ld.shared.u32 %r316, [%r36+16];
ld.shared.v4.u32 {%r304, %r322, %r340, %r358}, [%r37];
{.reg .f16 low,high;
mov.b32 {low,high},%r304;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r304;
cvt.f32.f16 %f46, high;}
ld.shared.v4.u32 {%r306, %r324, %r342, %r360}, [%r37+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r306;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r306;
cvt.f32.f16 %f48, high;}
mov.b32 %r465, 0;
mov.u32 %r307, %r465;
mov.u32 %r308, %r465;
mov.u32 %r309, %r465;
mov.u32 %r310, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r307, %r308, %r309, %r310}, {%r271, %r272, %r273, %r274}, {%r315, %r316}, {%r307, %r308, %r309, %r310};
mul.ftz.f32 %f93, %f29, %f45;
cvt.rn.f32.s32 %f94, %r307;
fma.rn.ftz.f32 %f95, %f93, %f94, %f416;
fma.rn.ftz.f32 %f96, %f30, %f46, %f95;
mul.ftz.f32 %f97, %f29, %f47;
cvt.rn.f32.s32 %f98, %r308;
fma.rn.ftz.f32 %f99, %f97, %f98, %f415;
fma.rn.ftz.f32 %f100, %f30, %f48, %f99;
mul.ftz.f32 %f101, %f37, %f45;
cvt.rn.f32.s32 %f102, %r309;
fma.rn.ftz.f32 %f103, %f101, %f102, %f414;
fma.rn.ftz.f32 %f104, %f38, %f46, %f103;
mul.ftz.f32 %f105, %f37, %f47;
cvt.rn.f32.s32 %f106, %r310;
fma.rn.ftz.f32 %f107, %f105, %f106, %f413;
fma.rn.ftz.f32 %f108, %f38, %f48, %f107;
ld.shared.u32 %r333, [%r36+32];
ld.shared.u32 %r334, [%r36+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r322;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r322;
cvt.f32.f16 %f50, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r324;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r324;
cvt.f32.f16 %f52, high;}
mov.u32 %r325, %r465;
mov.u32 %r326, %r465;
mov.u32 %r327, %r465;
mov.u32 %r328, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r325, %r326, %r327, %r328}, {%r275, %r276, %r277, %r278}, {%r333, %r334}, {%r325, %r326, %r327, %r328};
mul.ftz.f32 %f109, %f31, %f49;
cvt.rn.f32.s32 %f110, %r325;
fma.rn.ftz.f32 %f111, %f109, %f110, %f96;
fma.rn.ftz.f32 %f112, %f32, %f50, %f111;
mul.ftz.f32 %f113, %f31, %f51;
cvt.rn.f32.s32 %f114, %r326;
fma.rn.ftz.f32 %f115, %f113, %f114, %f100;
fma.rn.ftz.f32 %f116, %f32, %f52, %f115;
mul.ftz.f32 %f117, %f39, %f49;
cvt.rn.f32.s32 %f118, %r327;
fma.rn.ftz.f32 %f119, %f117, %f118, %f104;
fma.rn.ftz.f32 %f120, %f40, %f50, %f119;
mul.ftz.f32 %f121, %f39, %f51;
cvt.rn.f32.s32 %f122, %r328;
fma.rn.ftz.f32 %f123, %f121, %f122, %f108;
fma.rn.ftz.f32 %f124, %f40, %f52, %f123;
ld.shared.u32 %r351, [%r36+64];
ld.shared.u32 %r352, [%r36+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r340;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r340;
cvt.f32.f16 %f54, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r342;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r342;
cvt.f32.f16 %f56, high;}
mov.u32 %r343, %r465;
mov.u32 %r344, %r465;
mov.u32 %r345, %r465;
mov.u32 %r346, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r343, %r344, %r345, %r346}, {%r279, %r280, %r281, %r282}, {%r351, %r352}, {%r343, %r344, %r345, %r346};
mul.ftz.f32 %f125, %f33, %f53;
cvt.rn.f32.s32 %f126, %r343;
fma.rn.ftz.f32 %f127, %f125, %f126, %f112;
fma.rn.ftz.f32 %f128, %f34, %f54, %f127;
mul.ftz.f32 %f129, %f33, %f55;
cvt.rn.f32.s32 %f130, %r344;
fma.rn.ftz.f32 %f131, %f129, %f130, %f116;
fma.rn.ftz.f32 %f132, %f34, %f56, %f131;
mul.ftz.f32 %f133, %f41, %f53;
cvt.rn.f32.s32 %f134, %r345;
fma.rn.ftz.f32 %f135, %f133, %f134, %f120;
fma.rn.ftz.f32 %f136, %f42, %f54, %f135;
mul.ftz.f32 %f137, %f41, %f55;
cvt.rn.f32.s32 %f138, %r346;
fma.rn.ftz.f32 %f139, %f137, %f138, %f124;
fma.rn.ftz.f32 %f140, %f42, %f56, %f139;
ld.shared.u32 %r369, [%r36+96];
ld.shared.u32 %r370, [%r36+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r358;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r358;
cvt.f32.f16 %f58, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r360;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r360;
cvt.f32.f16 %f60, high;}
mov.u32 %r361, %r465;
mov.u32 %r362, %r465;
mov.u32 %r363, %r465;
mov.u32 %r364, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r361, %r362, %r363, %r364}, {%r283, %r284, %r285, %r286}, {%r369, %r370}, {%r361, %r362, %r363, %r364};
mul.ftz.f32 %f141, %f35, %f57;
cvt.rn.f32.s32 %f142, %r361;
fma.rn.ftz.f32 %f143, %f141, %f142, %f128;
fma.rn.ftz.f32 %f144, %f36, %f58, %f143;
mul.ftz.f32 %f145, %f35, %f59;
cvt.rn.f32.s32 %f146, %r362;
fma.rn.ftz.f32 %f147, %f145, %f146, %f132;
fma.rn.ftz.f32 %f148, %f36, %f60, %f147;
mul.ftz.f32 %f149, %f43, %f57;
cvt.rn.f32.s32 %f150, %r363;
fma.rn.ftz.f32 %f151, %f149, %f150, %f136;
fma.rn.ftz.f32 %f152, %f44, %f58, %f151;
mul.ftz.f32 %f153, %f43, %f59;
cvt.rn.f32.s32 %f154, %r364;
fma.rn.ftz.f32 %f155, %f153, %f154, %f140;
fma.rn.ftz.f32 %f156, %f44, %f60, %f155;
bar.sync 0;
cvt.s64.s32 %rd161, %r995;
add.s64 %rd162, %rd32, %rd161;
shl.b64 %rd163, %rd162, 2;
add.s64 %rd164, %rd51, %rd163;
ld.global.nc.u32 %r562, [%rd164];
st.shared.u32 [%r24], %r562;
ld.global.nc.u32 %r563, [%rd164+1024];
st.shared.u32 [%r24+1024], %r563;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r375, %r376, %r377, %r378}, [%rd37];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r379, %r380, %r381, %r382}, [%rd38];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r383, %r384, %r385, %r386}, [%rd39];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r387, %r388, %r389, %r390}, [%rd40];
ld.shared.v4.u32 {%r392, %r394, %r396, %r398}, [%r35+16];
{.reg .f16 low,high;
mov.b32 {low,high},%r392;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r392;
cvt.f32.f16 %f62, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r394;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r394;
cvt.f32.f16 %f64, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r396;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r396;
cvt.f32.f16 %f66, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r398;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r398;
cvt.f32.f16 %f68, high;}
ld.shared.v4.u32 {%r400, %r402, %r404, %r406}, [%r35+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r400;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r400;
cvt.f32.f16 %f70, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r402;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r402;
cvt.f32.f16 %f72, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r404;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r404;
cvt.f32.f16 %f74, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r406;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r406;
cvt.f32.f16 %f76, high;}
ld.shared.u32 %r419, [%r36];
ld.shared.u32 %r420, [%r36+16];
ld.shared.v4.u32 {%r408, %r426, %r444, %r462}, [%r37];
{.reg .f16 low,high;
mov.b32 {low,high},%r408;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r408;
cvt.f32.f16 %f78, high;}
ld.shared.v4.u32 {%r410, %r428, %r446, %r464}, [%r37+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r410;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r410;
cvt.f32.f16 %f80, high;}
mov.u32 %r411, %r465;
mov.u32 %r412, %r465;
mov.u32 %r413, %r465;
mov.u32 %r414, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r411, %r412, %r413, %r414}, {%r375, %r376, %r377, %r378}, {%r419, %r420}, {%r411, %r412, %r413, %r414};
mul.ftz.f32 %f157, %f61, %f77;
cvt.rn.f32.s32 %f158, %r411;
fma.rn.ftz.f32 %f159, %f157, %f158, %f144;
fma.rn.ftz.f32 %f160, %f62, %f78, %f159;
mul.ftz.f32 %f161, %f61, %f79;
cvt.rn.f32.s32 %f162, %r412;
fma.rn.ftz.f32 %f163, %f161, %f162, %f148;
fma.rn.ftz.f32 %f164, %f62, %f80, %f163;
mul.ftz.f32 %f165, %f69, %f77;
cvt.rn.f32.s32 %f166, %r413;
fma.rn.ftz.f32 %f167, %f165, %f166, %f152;
fma.rn.ftz.f32 %f168, %f70, %f78, %f167;
mul.ftz.f32 %f169, %f69, %f79;
cvt.rn.f32.s32 %f170, %r414;
fma.rn.ftz.f32 %f171, %f169, %f170, %f156;
fma.rn.ftz.f32 %f172, %f70, %f80, %f171;
ld.shared.u32 %r437, [%r36+32];
ld.shared.u32 %r438, [%r36+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r426;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r426;
cvt.f32.f16 %f82, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r428;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r428;
cvt.f32.f16 %f84, high;}
mov.u32 %r429, %r465;
mov.u32 %r430, %r465;
mov.u32 %r431, %r465;
mov.u32 %r432, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r429, %r430, %r431, %r432}, {%r379, %r380, %r381, %r382}, {%r437, %r438}, {%r429, %r430, %r431, %r432};
mul.ftz.f32 %f173, %f63, %f81;
cvt.rn.f32.s32 %f174, %r429;
fma.rn.ftz.f32 %f175, %f173, %f174, %f160;
fma.rn.ftz.f32 %f176, %f64, %f82, %f175;
mul.ftz.f32 %f177, %f63, %f83;
cvt.rn.f32.s32 %f178, %r430;
fma.rn.ftz.f32 %f179, %f177, %f178, %f164;
fma.rn.ftz.f32 %f180, %f64, %f84, %f179;
mul.ftz.f32 %f181, %f71, %f81;
cvt.rn.f32.s32 %f182, %r431;
fma.rn.ftz.f32 %f183, %f181, %f182, %f168;
fma.rn.ftz.f32 %f184, %f72, %f82, %f183;
mul.ftz.f32 %f185, %f71, %f83;
cvt.rn.f32.s32 %f186, %r432;
fma.rn.ftz.f32 %f187, %f185, %f186, %f172;
fma.rn.ftz.f32 %f188, %f72, %f84, %f187;
ld.shared.u32 %r455, [%r36+64];
ld.shared.u32 %r456, [%r36+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r444;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r444;
cvt.f32.f16 %f86, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r446;
cvt.f32.f16 %f87, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r446;
cvt.f32.f16 %f88, high;}
mov.u32 %r447, %r465;
mov.u32 %r448, %r465;
mov.u32 %r449, %r465;
mov.u32 %r450, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r447, %r448, %r449, %r450}, {%r383, %r384, %r385, %r386}, {%r455, %r456}, {%r447, %r448, %r449, %r450};
mul.ftz.f32 %f189, %f65, %f85;
cvt.rn.f32.s32 %f190, %r447;
fma.rn.ftz.f32 %f191, %f189, %f190, %f176;
fma.rn.ftz.f32 %f192, %f66, %f86, %f191;
mul.ftz.f32 %f193, %f65, %f87;
cvt.rn.f32.s32 %f194, %r448;
fma.rn.ftz.f32 %f195, %f193, %f194, %f180;
fma.rn.ftz.f32 %f196, %f66, %f88, %f195;
mul.ftz.f32 %f197, %f73, %f85;
cvt.rn.f32.s32 %f198, %r449;
fma.rn.ftz.f32 %f199, %f197, %f198, %f184;
fma.rn.ftz.f32 %f200, %f74, %f86, %f199;
mul.ftz.f32 %f201, %f73, %f87;
cvt.rn.f32.s32 %f202, %r450;
fma.rn.ftz.f32 %f203, %f201, %f202, %f188;
fma.rn.ftz.f32 %f204, %f74, %f88, %f203;
ld.shared.u32 %r473, [%r36+96];
ld.shared.u32 %r474, [%r36+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r462;
cvt.f32.f16 %f89, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r462;
cvt.f32.f16 %f90, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r464;
cvt.f32.f16 %f91, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r464;
cvt.f32.f16 %f92, high;}
mov.u32 %r466, %r465;
mov.u32 %r467, %r465;
mov.u32 %r468, %r465;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r465, %r466, %r467, %r468}, {%r387, %r388, %r389, %r390}, {%r473, %r474}, {%r465, %r466, %r467, %r468};
mul.ftz.f32 %f205, %f67, %f89;
cvt.rn.f32.s32 %f206, %r465;
fma.rn.ftz.f32 %f207, %f205, %f206, %f192;
fma.rn.ftz.f32 %f416, %f68, %f90, %f207;
mul.ftz.f32 %f208, %f67, %f91;
cvt.rn.f32.s32 %f209, %r466;
fma.rn.ftz.f32 %f210, %f208, %f209, %f196;
fma.rn.ftz.f32 %f415, %f68, %f92, %f210;
mul.ftz.f32 %f211, %f75, %f89;
cvt.rn.f32.s32 %f212, %r467;
fma.rn.ftz.f32 %f213, %f211, %f212, %f200;
fma.rn.ftz.f32 %f414, %f76, %f90, %f213;
mul.ftz.f32 %f214, %f75, %f91;
cvt.rn.f32.s32 %f215, %r468;
fma.rn.ftz.f32 %f216, %f214, %f215, %f204;
fma.rn.ftz.f32 %f413, %f76, %f92, %f216;
bar.sync 0;
add.s32 %r996, %r996, 1;
setp.ne.s32 %p14, %r996, 0;
add.s32 %r995, %r995, %r41;
add.s32 %r994, %r994, 1;
add.s32 %r993, %r993, %r41;
@%p14 bra $L__BB96_18;
$L__BB96_19:
setp.ge.s32 %p15, %r32, %r62;
@%p15 bra $L__BB96_21;
ld.shared.u32 %r564, [%r38];
mad.lo.s32 %r565, %r564, %r121, %r31;
cvt.s64.s32 %rd165, %r565;
add.s64 %rd166, %rd49, %rd165;
shl.b64 %rd167, %rd166, 2;
add.s64 %rd168, %rd1, %rd167;
st.global.f32 [%rd168], %f416;
$L__BB96_21:
setp.ge.s32 %p16, %r39, %r62;
@%p16 bra $L__BB96_23;
ld.shared.u32 %r566, [%r38+4];
mad.lo.s32 %r567, %r566, %r121, %r31;
cvt.s64.s32 %rd169, %r567;
add.s64 %rd170, %rd49, %rd169;
shl.b64 %rd171, %rd170, 2;
add.s64 %rd172, %rd1, %rd171;
st.global.f32 [%rd172], %f415;
$L__BB96_23:
setp.ge.s32 %p17, %r32, %r62;
@%p17 bra $L__BB96_25;
ld.shared.u32 %r568, [%r38];
mul.lo.s32 %r569, %r568, %r121;
cvt.s64.s32 %rd173, %r569;
cvt.u64.u32 %rd174, %r31;
add.s64 %rd175, %rd174, %rd173;
add.s64 %rd176, %rd49, %rd175;
shl.b64 %rd177, %rd176, 2;
add.s64 %rd178, %rd1, %rd177;
st.global.f32 [%rd178+32], %f414;
$L__BB96_25:
setp.ge.s32 %p18, %r39, %r62;
@%p18 bra $L__BB96_27;
ld.shared.u32 %r570, [%r38+4];
mul.lo.s32 %r571, %r570, %r121;
cvt.s64.s32 %rd179, %r571;
cvt.u64.u32 %rd180, %r31;
add.s64 %rd181, %rd180, %rd179;
add.s64 %rd182, %rd49, %rd181;
shl.b64 %rd183, %rd182, 2;
add.s64 %rd184, %rd1, %rd183;
st.global.f32 [%rd184+32], %f413;
$L__BB96_27:
add.s32 %r572, %r988, %r3;
mul.hi.u32 %r573, %r572, %r1;
add.s32 %r574, %r573, %r572;
shr.u32 %r575, %r574, %r2;
mul.lo.s32 %r988, %r575, %r3;
sub.s32 %r576, %r21, %r988;
min.u32 %r1001, %r3, %r576;
$L__BB96_28:
setp.lt.s32 %p27, %r988, %r21;
setp.eq.s32 %p19, %r1001, %r3;
and.pred %p20, %p27, %p19;
mov.b32 %r987, 0;
@%p20 bra $L__BB96_10;
$L__BB96_29:
not.pred %p21, %p27;
@%p21 bra $L__BB96_39;
mul.hi.u32 %r578, %r988, %r1;
add.s32 %r579, %r578, %r988;
shr.u32 %r580, %r579, %r2;
mul.hi.u32 %r581, %r580, %r10;
add.s32 %r582, %r581, %r580;
shr.u32 %r583, %r582, %r11;
mul.lo.s32 %r584, %r583, %r12;
sub.s32 %r83, %r580, %r584;
mul.hi.u32 %r585, %r583, %r4;
add.s32 %r586, %r585, %r583;
shr.u32 %r587, %r586, %r5;
mul.lo.s32 %r588, %r587, %r6;
sub.s32 %r1002, %r583, %r588;
mul.hi.u32 %r589, %r587, %r7;
add.s32 %r590, %r589, %r587;
shr.u32 %r85, %r590, %r8;
mul.lo.s32 %r591, %r85, %r9;
sub.s32 %r86, %r587, %r591;
shl.b32 %r1003, %r83, 3;
mul.lo.s32 %r592, %r1002, %r126;
mad.lo.s32 %r1004, %r86, %r132, %r592;
setp.eq.s64 %p22, %rd83, 0;
@%p22 bra $L__BB96_35;
mul.wide.s32 %rd185, %r83, 16;
add.s64 %rd186, %rd4, %rd185;
ld.global.nc.u32 %r1002, [%rd186];
ld.global.nc.u32 %r1003, [%rd186+4];
ld.global.nc.u32 %r593, [%rd186+8];
setp.eq.s32 %p23, %r1003, %r593;
@%p23 bra $L__BB96_39;
setp.gt.u32 %p24, %r16, 7;
bar.sync 0;
@%p24 bra $L__BB96_34;
st.shared.u32 [%r17], %r16;
$L__BB96_34:
bar.sync 0;
mov.b32 %r1004, 0;
$L__BB96_35:
mad.lo.s32 %r595, %r1003, 36, %r1004;
mul.hi.u32 %r596, %r86, %r128;
add.s32 %r597, %r596, %r86;
shr.u32 %r598, %r597, %r129;
mul.lo.s32 %r94, %r598, %r131;
mul.hi.u32 %r599, %r1002, %r122;
add.s32 %r600, %r599, %r1002;
shr.u32 %r601, %r600, %r123;
mul.lo.s32 %r95, %r601, %r125;
mul.lo.s32 %r602, %r119, %r85;
shl.b32 %r96, %r602, 7;
mul.wide.s32 %rd187, %r595, 4;
add.s64 %rd52, %rd3, %rd187;
setp.ge.s32 %p25, %r987, %r1001;
mov.f32 %f421, 0f00000000;
mov.f32 %f422, %f421;
mov.f32 %f423, %f421;
mov.f32 %f424, %f421;
@%p25 bra $L__BB96_38;
shl.b32 %r603, %r15, 1;
and.b32 %r604, %r603, 2032;
and.b32 %r605, %r15, 7;
or.b32 %r606, %r604, %r605;
shl.b32 %r607, %r14, 4;
shr.u32 %r608, %r15, 1;
add.s32 %r609, %r607, %r608;
and.b32 %r610, %r609, 127;
mul.lo.s32 %r611, %r119, %r610;
cvt.s64.s32 %rd53, %r611;
and.b32 %r97, %r603, 2;
shl.b32 %r612, %r15, 2;
and.b32 %r98, %r612, 4;
mov.f32 %f218, 0f3F800000;
{ cvt.rn.f16.f32 %rs11, %f218;}
mov.f32 %f219, 0fBF800000;
{ cvt.rn.f16.f32 %rs12, %f219;}
mov.b32 %r99, {%rs11, %rs12};
mad.lo.s32 %r613, %r610, 76, %r98;
and.b32 %r614, %r15, 15;
shr.u32 %r615, %r15, 2;
and.b32 %r616, %r615, 252;
mad.lo.s32 %r617, %r14, 1216, %r616;
mad.lo.s32 %r618, %r614, 76, %r617;
add.s32 %r619, %r615, %r607;
shl.b32 %r620, %r15, 3;
and.b32 %r621, %r620, 8160;
add.s32 %r622, %r621, %r15;
and.b32 %r623, %r603, 6;
mul.lo.s32 %r624, %r14, %r119;
cvt.s64.s32 %rd54, %r624;
mad.lo.s32 %r625, %r14, 76, %r606;
shl.b32 %r626, %r625, 2;
add.s32 %r628, %r160, %r626;
add.s32 %r100, %r628, 2080;
shl.b32 %r629, %r119, 3;
add.s32 %r630, %r624, %r629;
cvt.s64.s32 %rd55, %r630;
shl.b32 %r631, %r119, 4;
add.s32 %r632, %r631, %r624;
cvt.s64.s32 %rd56, %r632;
add.s32 %r633, %r632, %r629;
cvt.s64.s32 %rd57, %r633;
shl.b32 %r634, %r119, 5;
add.s32 %r635, %r634, %r624;
cvt.s64.s32 %rd58, %r635;
add.s32 %r636, %r635, %r629;
cvt.s64.s32 %rd59, %r636;
add.s32 %r637, %r631, %r635;
cvt.s64.s32 %rd60, %r637;
add.s32 %r638, %r637, %r629;
cvt.s64.s32 %rd61, %r638;
shl.b32 %r639, %r119, 6;
add.s32 %r640, %r639, %r624;
cvt.s64.s32 %rd62, %r640;
add.s32 %r641, %r640, %r629;
cvt.s64.s32 %rd63, %r641;
add.s32 %r642, %r631, %r640;
cvt.s64.s32 %rd64, %r642;
add.s32 %r643, %r642, %r629;
cvt.s64.s32 %rd65, %r643;
add.s32 %r644, %r634, %r640;
cvt.s64.s32 %rd66, %r644;
add.s32 %r645, %r644, %r629;
cvt.s64.s32 %rd67, %r645;
add.s32 %r646, %r631, %r644;
cvt.s64.s32 %rd68, %r646;
add.s32 %r647, %r646, %r629;
cvt.s64.s32 %rd69, %r647;
shl.b32 %r648, %r613, 2;
add.s32 %r649, %r160, 2336;
add.s32 %r101, %r649, %r648;
cvt.u64.u32 %rd70, %r16;
mul.wide.u32 %rd188, %r618, 4;
cvt.u64.u32 %rd189, %r160;
cvta.shared.u64 %rd190, %rd189;
add.s64 %rd191, %rd190, %rd188;
add.s64 %rd71, %rd191, 2080;
add.s64 %rd72, %rd191, 2112;
add.s64 %rd73, %rd191, 2144;
add.s64 %rd74, %rd191, 2176;
mad.lo.s32 %r102, %r619, 304, %r649;
shl.b32 %r650, %r622, 2;
add.s32 %r651, %r160, %r650;
add.s32 %r103, %r651, 48;
mad.lo.s32 %r652, %r623, 144, %r160;
add.s32 %r104, %r652, 32;
add.s64 %rd75, %rd191, 2208;
add.s64 %rd76, %rd191, 2240;
add.s64 %rd77, %rd191, 2272;
add.s64 %rd78, %rd191, 2304;
sub.s32 %r1008, %r987, %r1001;
mul.lo.s32 %r653, %r987, 72;
add.s32 %r654, %r653, 36;
mul.lo.s32 %r1007, %r120, %r654;
mul.lo.s32 %r107, %r120, 72;
cvt.u64.u32 %rd192, %r620;
and.b64 %rd193, %rd192, 8;
add.s64 %rd82, %rd2, 4;
add.s64 %rd79, %rd82, %rd193;
add.s32 %r655, %r987, %r96;
add.s32 %r656, %r655, %r94;
add.s32 %r1006, %r656, %r95;
mul.lo.s32 %r1005, %r653, %r120;
mul.wide.u32 %rd194, %r15, 4;
add.s64 %rd195, %rd194, %rd2;
add.s64 %rd80, %rd195, 16;
and.b64 %rd196, %rd194, 4;
add.s64 %rd197, %rd196, %rd2;
add.s64 %rd81, %rd197, 8;
mov.f32 %f421, 0f00000000;
$L__BB96_37:
cvt.s64.s32 %rd206, %r1006;
add.s64 %rd207, %rd53, %rd206;
mul.lo.s64 %rd208, %rd207, 144;
add.s64 %rd209, %rd79, %rd208;
add.s64 %rd210, %rd54, %rd206;
mad.lo.s64 %rd211, %rd210, 144, %rd80;
add.s64 %rd212, %rd81, %rd208;
add.s64 %rd213, %rd82, %rd208;
add.s64 %rd214, %rd69, %rd206;
mad.lo.s64 %rd215, %rd214, 144, %rd80;
add.s64 %rd216, %rd68, %rd206;
mad.lo.s64 %rd217, %rd216, 144, %rd80;
add.s64 %rd218, %rd67, %rd206;
mad.lo.s64 %rd219, %rd218, 144, %rd80;
add.s64 %rd220, %rd66, %rd206;
mad.lo.s64 %rd221, %rd220, 144, %rd80;
add.s64 %rd222, %rd65, %rd206;
mad.lo.s64 %rd223, %rd222, 144, %rd80;
add.s64 %rd224, %rd64, %rd206;
mad.lo.s64 %rd225, %rd224, 144, %rd80;
add.s64 %rd226, %rd63, %rd206;
mad.lo.s64 %rd227, %rd226, 144, %rd80;
add.s64 %rd228, %rd62, %rd206;
mad.lo.s64 %rd229, %rd228, 144, %rd80;
add.s64 %rd230, %rd61, %rd206;
mad.lo.s64 %rd231, %rd230, 144, %rd80;
add.s64 %rd232, %rd60, %rd206;
mad.lo.s64 %rd233, %rd232, 144, %rd80;
add.s64 %rd234, %rd59, %rd206;
mad.lo.s64 %rd235, %rd234, 144, %rd80;
add.s64 %rd236, %rd58, %rd206;
mad.lo.s64 %rd237, %rd236, 144, %rd80;
add.s64 %rd238, %rd57, %rd206;
mad.lo.s64 %rd239, %rd238, 144, %rd80;
add.s64 %rd240, %rd56, %rd206;
mad.lo.s64 %rd241, %rd240, 144, %rd80;
add.s64 %rd242, %rd55, %rd206;
mad.lo.s64 %rd243, %rd242, 144, %rd80;
ld.global.nc.u32 %r888, [%rd211];
and.b32 %r889, %r888, 252645135;
st.shared.u32 [%r100], %r889;
shr.u32 %r890, %r888, 4;
and.b32 %r891, %r890, 252645135;
st.shared.u32 [%r100+32], %r891;
ld.global.nc.u32 %r892, [%rd243];
and.b32 %r893, %r892, 252645135;
st.shared.u32 [%r100+2432], %r893;
shr.u32 %r894, %r892, 4;
and.b32 %r895, %r894, 252645135;
st.shared.u32 [%r100+2464], %r895;
ld.global.nc.u32 %r896, [%rd241];
and.b32 %r897, %r896, 252645135;
st.shared.u32 [%r100+4864], %r897;
shr.u32 %r898, %r896, 4;
and.b32 %r899, %r898, 252645135;
st.shared.u32 [%r100+4896], %r899;
ld.global.nc.u32 %r900, [%rd239];
and.b32 %r901, %r900, 252645135;
st.shared.u32 [%r100+7296], %r901;
shr.u32 %r902, %r900, 4;
and.b32 %r903, %r902, 252645135;
st.shared.u32 [%r100+7328], %r903;
ld.global.nc.u32 %r904, [%rd237];
and.b32 %r905, %r904, 252645135;
st.shared.u32 [%r100+9728], %r905;
shr.u32 %r906, %r904, 4;
and.b32 %r907, %r906, 252645135;
st.shared.u32 [%r100+9760], %r907;
ld.global.nc.u32 %r908, [%rd235];
and.b32 %r909, %r908, 252645135;
st.shared.u32 [%r100+12160], %r909;
shr.u32 %r910, %r908, 4;
and.b32 %r911, %r910, 252645135;
st.shared.u32 [%r100+12192], %r911;
ld.global.nc.u32 %r912, [%rd233];
and.b32 %r913, %r912, 252645135;
st.shared.u32 [%r100+14592], %r913;
shr.u32 %r914, %r912, 4;
and.b32 %r915, %r914, 252645135;
st.shared.u32 [%r100+14624], %r915;
ld.global.nc.u32 %r916, [%rd231];
and.b32 %r917, %r916, 252645135;
st.shared.u32 [%r100+17024], %r917;
shr.u32 %r918, %r916, 4;
and.b32 %r919, %r918, 252645135;
st.shared.u32 [%r100+17056], %r919;
ld.global.nc.u32 %r920, [%rd229];
and.b32 %r921, %r920, 252645135;
st.shared.u32 [%r100+19456], %r921;
shr.u32 %r922, %r920, 4;
and.b32 %r923, %r922, 252645135;
st.shared.u32 [%r100+19488], %r923;
ld.global.nc.u32 %r924, [%rd227];
and.b32 %r925, %r924, 252645135;
st.shared.u32 [%r100+21888], %r925;
shr.u32 %r926, %r924, 4;
and.b32 %r927, %r926, 252645135;
st.shared.u32 [%r100+21920], %r927;
ld.global.nc.u32 %r928, [%rd225];
and.b32 %r929, %r928, 252645135;
st.shared.u32 [%r100+24320], %r929;
shr.u32 %r930, %r928, 4;
and.b32 %r931, %r930, 252645135;
st.shared.u32 [%r100+24352], %r931;
ld.global.nc.u32 %r932, [%rd223];
and.b32 %r933, %r932, 252645135;
st.shared.u32 [%r100+26752], %r933;
shr.u32 %r934, %r932, 4;
and.b32 %r935, %r934, 252645135;
st.shared.u32 [%r100+26784], %r935;
ld.global.nc.u32 %r936, [%rd221];
and.b32 %r937, %r936, 252645135;
st.shared.u32 [%r100+29184], %r937;
shr.u32 %r938, %r936, 4;
and.b32 %r939, %r938, 252645135;
st.shared.u32 [%r100+29216], %r939;
ld.global.nc.u32 %r940, [%rd219];
and.b32 %r941, %r940, 252645135;
st.shared.u32 [%r100+31616], %r941;
shr.u32 %r942, %r940, 4;
and.b32 %r943, %r942, 252645135;
st.shared.u32 [%r100+31648], %r943;
ld.global.nc.u32 %r944, [%rd217];
and.b32 %r945, %r944, 252645135;
st.shared.u32 [%r100+34048], %r945;
shr.u32 %r946, %r944, 4;
and.b32 %r947, %r946, 252645135;
st.shared.u32 [%r100+34080], %r947;
ld.global.nc.u32 %r948, [%rd215];
and.b32 %r949, %r948, 252645135;
st.shared.u32 [%r100+36480], %r949;
shr.u32 %r950, %r948, 4;
and.b32 %r951, %r950, 252645135;
st.shared.u32 [%r100+36512], %r951;
ld.global.nc.u32 %r952, [%rd209];
and.b32 %r953, %r952, 252645135;
ld.global.nc.u32 %r954, [%rd213];
shr.s32 %r955, %r954, %r97;
and.b32 %r956, %r955, 808464432;
or.b32 %r957, %r956, %r953;
shr.u32 %r958, %r957, 8;
shr.u32 %r959, %r957, 16;
shr.u32 %r675, %r957, 24;
ld.global.nc.u32 %r960, [%rd212];
shr.s32 %r961, %r960, %r98;
and.b32 %r962, %r961, 252645135;
ld.global.nc.u32 %r963, [%rd213+4];
shr.s32 %r964, %r963, %r97;
and.b32 %r965, %r964, 808464432;
or.b32 %r966, %r965, %r962;
shr.u32 %r967, %r966, 8;
shr.u32 %r968, %r966, 16;
shr.u32 %r676, %r966, 24;
ld.global.nc.u32 %r658, [%rd213+-4];
{mul.f16x2 %r657,%r658,%r99;
}
and.b32 %r660, %r957, 63;
cvt.rn.f16.s32 %rs13, %r660;
and.b32 %r661, %r966, 63;
cvt.rn.f16.s32 %rs14, %r661;
mov.b32 %r664, {%rs13, %rs14};
{mul.f16x2 %r662,%r657,%r664;
}
and.b32 %r665, %r958, 63;
cvt.rn.f16.s32 %rs15, %r665;
and.b32 %r666, %r967, 63;
cvt.rn.f16.s32 %rs16, %r666;
mov.b32 %r669, {%rs15, %rs16};
{mul.f16x2 %r667,%r657,%r669;
}
and.b32 %r670, %r959, 63;
cvt.rn.f16.s32 %rs17, %r670;
and.b32 %r671, %r968, 63;
cvt.rn.f16.s32 %rs18, %r671;
mov.b32 %r674, {%rs17, %rs18};
{mul.f16x2 %r672,%r657,%r674;
}
cvt.rn.f16.s32 %rs19, %r675;
cvt.rn.f16.s32 %rs20, %r676;
mov.b32 %r679, {%rs19, %rs20};
{mul.f16x2 %r677,%r657,%r679;
}
st.shared.v4.u32 [%r101], {%r662, %r667, %r672, %r677};
cvt.s64.s32 %rd244, %r1005;
add.s64 %rd245, %rd70, %rd244;
shl.b64 %rd246, %rd245, 2;
add.s64 %rd247, %rd52, %rd246;
ld.global.nc.u32 %r969, [%rd247];
st.shared.u32 [%r24], %r969;
ld.global.nc.u32 %r970, [%rd247+1024];
st.shared.u32 [%r24+1024], %r970;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r680, %r681, %r682, %r683}, [%rd71];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r684, %r685, %r686, %r687}, [%rd72];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r688, %r689, %r690, %r691}, [%rd73];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r692, %r693, %r694, %r695}, [%rd74];
ld.shared.v4.u32 {%r697, %r699, %r701, %r703}, [%r102];
{.reg .f16 low,high;
mov.b32 {low,high},%r697;
cvt.f32.f16 %f221, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r697;
cvt.f32.f16 %f222, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r699;
cvt.f32.f16 %f223, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r699;
cvt.f32.f16 %f224, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r701;
cvt.f32.f16 %f225, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r701;
cvt.f32.f16 %f226, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r703;
cvt.f32.f16 %f227, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r703;
cvt.f32.f16 %f228, high;}
ld.shared.v4.u32 {%r705, %r707, %r709, %r711}, [%r102+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r705;
cvt.f32.f16 %f229, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r705;
cvt.f32.f16 %f230, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r707;
cvt.f32.f16 %f231, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r707;
cvt.f32.f16 %f232, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r709;
cvt.f32.f16 %f233, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r709;
cvt.f32.f16 %f234, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r711;
cvt.f32.f16 %f235, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r711;
cvt.f32.f16 %f236, high;}
ld.shared.u32 %r724, [%r103];
ld.shared.u32 %r725, [%r103+16];
ld.shared.v4.u32 {%r713, %r731, %r749, %r767}, [%r104];
{.reg .f16 low,high;
mov.b32 {low,high},%r713;
cvt.f32.f16 %f237, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r713;
cvt.f32.f16 %f238, high;}
ld.shared.v4.u32 {%r715, %r733, %r751, %r769}, [%r104+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r715;
cvt.f32.f16 %f239, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r715;
cvt.f32.f16 %f240, high;}
mov.b32 %r874, 0;
mov.u32 %r716, %r874;
mov.u32 %r717, %r874;
mov.u32 %r718, %r874;
mov.u32 %r719, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r716, %r717, %r718, %r719}, {%r680, %r681, %r682, %r683}, {%r724, %r725}, {%r716, %r717, %r718, %r719};
mul.ftz.f32 %f285, %f221, %f237;
cvt.rn.f32.s32 %f286, %r716;
fma.rn.ftz.f32 %f287, %f285, %f286, %f421;
fma.rn.ftz.f32 %f288, %f222, %f238, %f287;
mul.ftz.f32 %f289, %f221, %f239;
cvt.rn.f32.s32 %f290, %r717;
fma.rn.ftz.f32 %f291, %f289, %f290, %f422;
fma.rn.ftz.f32 %f292, %f222, %f240, %f291;
mul.ftz.f32 %f293, %f229, %f237;
cvt.rn.f32.s32 %f294, %r718;
fma.rn.ftz.f32 %f295, %f293, %f294, %f423;
fma.rn.ftz.f32 %f296, %f230, %f238, %f295;
mul.ftz.f32 %f297, %f229, %f239;
cvt.rn.f32.s32 %f298, %r719;
fma.rn.ftz.f32 %f299, %f297, %f298, %f424;
fma.rn.ftz.f32 %f300, %f230, %f240, %f299;
ld.shared.u32 %r742, [%r103+32];
ld.shared.u32 %r743, [%r103+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r731;
cvt.f32.f16 %f241, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r731;
cvt.f32.f16 %f242, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r733;
cvt.f32.f16 %f243, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r733;
cvt.f32.f16 %f244, high;}
mov.u32 %r734, %r874;
mov.u32 %r735, %r874;
mov.u32 %r736, %r874;
mov.u32 %r737, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r734, %r735, %r736, %r737}, {%r684, %r685, %r686, %r687}, {%r742, %r743}, {%r734, %r735, %r736, %r737};
mul.ftz.f32 %f301, %f223, %f241;
cvt.rn.f32.s32 %f302, %r734;
fma.rn.ftz.f32 %f303, %f301, %f302, %f288;
fma.rn.ftz.f32 %f304, %f224, %f242, %f303;
mul.ftz.f32 %f305, %f223, %f243;
cvt.rn.f32.s32 %f306, %r735;
fma.rn.ftz.f32 %f307, %f305, %f306, %f292;
fma.rn.ftz.f32 %f308, %f224, %f244, %f307;
mul.ftz.f32 %f309, %f231, %f241;
cvt.rn.f32.s32 %f310, %r736;
fma.rn.ftz.f32 %f311, %f309, %f310, %f296;
fma.rn.ftz.f32 %f312, %f232, %f242, %f311;
mul.ftz.f32 %f313, %f231, %f243;
cvt.rn.f32.s32 %f314, %r737;
fma.rn.ftz.f32 %f315, %f313, %f314, %f300;
fma.rn.ftz.f32 %f316, %f232, %f244, %f315;
ld.shared.u32 %r760, [%r103+64];
ld.shared.u32 %r761, [%r103+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r749;
cvt.f32.f16 %f245, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r749;
cvt.f32.f16 %f246, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r751;
cvt.f32.f16 %f247, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r751;
cvt.f32.f16 %f248, high;}
mov.u32 %r752, %r874;
mov.u32 %r753, %r874;
mov.u32 %r754, %r874;
mov.u32 %r755, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r752, %r753, %r754, %r755}, {%r688, %r689, %r690, %r691}, {%r760, %r761}, {%r752, %r753, %r754, %r755};
mul.ftz.f32 %f317, %f225, %f245;
cvt.rn.f32.s32 %f318, %r752;
fma.rn.ftz.f32 %f319, %f317, %f318, %f304;
fma.rn.ftz.f32 %f320, %f226, %f246, %f319;
mul.ftz.f32 %f321, %f225, %f247;
cvt.rn.f32.s32 %f322, %r753;
fma.rn.ftz.f32 %f323, %f321, %f322, %f308;
fma.rn.ftz.f32 %f324, %f226, %f248, %f323;
mul.ftz.f32 %f325, %f233, %f245;
cvt.rn.f32.s32 %f326, %r754;
fma.rn.ftz.f32 %f327, %f325, %f326, %f312;
fma.rn.ftz.f32 %f328, %f234, %f246, %f327;
mul.ftz.f32 %f329, %f233, %f247;
cvt.rn.f32.s32 %f330, %r755;
fma.rn.ftz.f32 %f331, %f329, %f330, %f316;
fma.rn.ftz.f32 %f332, %f234, %f248, %f331;
ld.shared.u32 %r778, [%r103+96];
ld.shared.u32 %r779, [%r103+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r767;
cvt.f32.f16 %f249, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r767;
cvt.f32.f16 %f250, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r769;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r769;
cvt.f32.f16 %f252, high;}
mov.u32 %r770, %r874;
mov.u32 %r771, %r874;
mov.u32 %r772, %r874;
mov.u32 %r773, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r770, %r771, %r772, %r773}, {%r692, %r693, %r694, %r695}, {%r778, %r779}, {%r770, %r771, %r772, %r773};
mul.ftz.f32 %f333, %f227, %f249;
cvt.rn.f32.s32 %f334, %r770;
fma.rn.ftz.f32 %f335, %f333, %f334, %f320;
fma.rn.ftz.f32 %f336, %f228, %f250, %f335;
mul.ftz.f32 %f337, %f227, %f251;
cvt.rn.f32.s32 %f338, %r771;
fma.rn.ftz.f32 %f339, %f337, %f338, %f324;
fma.rn.ftz.f32 %f340, %f228, %f252, %f339;
mul.ftz.f32 %f341, %f235, %f249;
cvt.rn.f32.s32 %f342, %r772;
fma.rn.ftz.f32 %f343, %f341, %f342, %f328;
fma.rn.ftz.f32 %f344, %f236, %f250, %f343;
mul.ftz.f32 %f345, %f235, %f251;
cvt.rn.f32.s32 %f346, %r773;
fma.rn.ftz.f32 %f347, %f345, %f346, %f332;
fma.rn.ftz.f32 %f348, %f236, %f252, %f347;
bar.sync 0;
cvt.s64.s32 %rd248, %r1007;
add.s64 %rd249, %rd70, %rd248;
shl.b64 %rd250, %rd249, 2;
add.s64 %rd251, %rd52, %rd250;
ld.global.nc.u32 %r971, [%rd251];
st.shared.u32 [%r24], %r971;
ld.global.nc.u32 %r972, [%rd251+1024];
st.shared.u32 [%r24+1024], %r972;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r784, %r785, %r786, %r787}, [%rd75];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r788, %r789, %r790, %r791}, [%rd76];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r792, %r793, %r794, %r795}, [%rd77];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r796, %r797, %r798, %r799}, [%rd78];
ld.shared.v4.u32 {%r801, %r803, %r805, %r807}, [%r102+16];
{.reg .f16 low,high;
mov.b32 {low,high},%r801;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r801;
cvt.f32.f16 %f254, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r803;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r803;
cvt.f32.f16 %f256, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r805;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r805;
cvt.f32.f16 %f258, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r807;
cvt.f32.f16 %f259, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r807;
cvt.f32.f16 %f260, high;}
ld.shared.v4.u32 {%r809, %r811, %r813, %r815}, [%r102+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r809;
cvt.f32.f16 %f261, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r809;
cvt.f32.f16 %f262, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r811;
cvt.f32.f16 %f263, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r811;
cvt.f32.f16 %f264, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r813;
cvt.f32.f16 %f265, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r813;
cvt.f32.f16 %f266, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r815;
cvt.f32.f16 %f267, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r815;
cvt.f32.f16 %f268, high;}
ld.shared.u32 %r828, [%r103];
ld.shared.u32 %r829, [%r103+16];
ld.shared.v4.u32 {%r817, %r835, %r853, %r871}, [%r104];
{.reg .f16 low,high;
mov.b32 {low,high},%r817;
cvt.f32.f16 %f269, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r817;
cvt.f32.f16 %f270, high;}
ld.shared.v4.u32 {%r819, %r837, %r855, %r873}, [%r104+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r819;
cvt.f32.f16 %f271, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r819;
cvt.f32.f16 %f272, high;}
mov.u32 %r820, %r874;
mov.u32 %r821, %r874;
mov.u32 %r822, %r874;
mov.u32 %r823, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r820, %r821, %r822, %r823}, {%r784, %r785, %r786, %r787}, {%r828, %r829}, {%r820, %r821, %r822, %r823};
mul.ftz.f32 %f349, %f253, %f269;
cvt.rn.f32.s32 %f350, %r820;
fma.rn.ftz.f32 %f351, %f349, %f350, %f336;
fma.rn.ftz.f32 %f352, %f254, %f270, %f351;
mul.ftz.f32 %f353, %f253, %f271;
cvt.rn.f32.s32 %f354, %r821;
fma.rn.ftz.f32 %f355, %f353, %f354, %f340;
fma.rn.ftz.f32 %f356, %f254, %f272, %f355;
mul.ftz.f32 %f357, %f261, %f269;
cvt.rn.f32.s32 %f358, %r822;
fma.rn.ftz.f32 %f359, %f357, %f358, %f344;
fma.rn.ftz.f32 %f360, %f262, %f270, %f359;
mul.ftz.f32 %f361, %f261, %f271;
cvt.rn.f32.s32 %f362, %r823;
fma.rn.ftz.f32 %f363, %f361, %f362, %f348;
fma.rn.ftz.f32 %f364, %f262, %f272, %f363;
ld.shared.u32 %r846, [%r103+32];
ld.shared.u32 %r847, [%r103+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r835;
cvt.f32.f16 %f273, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r835;
cvt.f32.f16 %f274, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r837;
cvt.f32.f16 %f275, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r837;
cvt.f32.f16 %f276, high;}
mov.u32 %r838, %r874;
mov.u32 %r839, %r874;
mov.u32 %r840, %r874;
mov.u32 %r841, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r838, %r839, %r840, %r841}, {%r788, %r789, %r790, %r791}, {%r846, %r847}, {%r838, %r839, %r840, %r841};
mul.ftz.f32 %f365, %f255, %f273;
cvt.rn.f32.s32 %f366, %r838;
fma.rn.ftz.f32 %f367, %f365, %f366, %f352;
fma.rn.ftz.f32 %f368, %f256, %f274, %f367;
mul.ftz.f32 %f369, %f255, %f275;
cvt.rn.f32.s32 %f370, %r839;
fma.rn.ftz.f32 %f371, %f369, %f370, %f356;
fma.rn.ftz.f32 %f372, %f256, %f276, %f371;
mul.ftz.f32 %f373, %f263, %f273;
cvt.rn.f32.s32 %f374, %r840;
fma.rn.ftz.f32 %f375, %f373, %f374, %f360;
fma.rn.ftz.f32 %f376, %f264, %f274, %f375;
mul.ftz.f32 %f377, %f263, %f275;
cvt.rn.f32.s32 %f378, %r841;
fma.rn.ftz.f32 %f379, %f377, %f378, %f364;
fma.rn.ftz.f32 %f380, %f264, %f276, %f379;
ld.shared.u32 %r864, [%r103+64];
ld.shared.u32 %r865, [%r103+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r853;
cvt.f32.f16 %f277, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r853;
cvt.f32.f16 %f278, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r855;
cvt.f32.f16 %f279, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r855;
cvt.f32.f16 %f280, high;}
mov.u32 %r856, %r874;
mov.u32 %r857, %r874;
mov.u32 %r858, %r874;
mov.u32 %r859, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r856, %r857, %r858, %r859}, {%r792, %r793, %r794, %r795}, {%r864, %r865}, {%r856, %r857, %r858, %r859};
mul.ftz.f32 %f381, %f257, %f277;
cvt.rn.f32.s32 %f382, %r856;
fma.rn.ftz.f32 %f383, %f381, %f382, %f368;
fma.rn.ftz.f32 %f384, %f258, %f278, %f383;
mul.ftz.f32 %f385, %f257, %f279;
cvt.rn.f32.s32 %f386, %r857;
fma.rn.ftz.f32 %f387, %f385, %f386, %f372;
fma.rn.ftz.f32 %f388, %f258, %f280, %f387;
mul.ftz.f32 %f389, %f265, %f277;
cvt.rn.f32.s32 %f390, %r858;
fma.rn.ftz.f32 %f391, %f389, %f390, %f376;
fma.rn.ftz.f32 %f392, %f266, %f278, %f391;
mul.ftz.f32 %f393, %f265, %f279;
cvt.rn.f32.s32 %f394, %r859;
fma.rn.ftz.f32 %f395, %f393, %f394, %f380;
fma.rn.ftz.f32 %f396, %f266, %f280, %f395;
ld.shared.u32 %r882, [%r103+96];
ld.shared.u32 %r883, [%r103+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r871;
cvt.f32.f16 %f281, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r871;
cvt.f32.f16 %f282, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r873;
cvt.f32.f16 %f283, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r873;
cvt.f32.f16 %f284, high;}
mov.u32 %r875, %r874;
mov.u32 %r876, %r874;
mov.u32 %r877, %r874;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r874, %r875, %r876, %r877}, {%r796, %r797, %r798, %r799}, {%r882, %r883}, {%r874, %r875, %r876, %r877};
mul.ftz.f32 %f397, %f259, %f281;
cvt.rn.f32.s32 %f398, %r874;
fma.rn.ftz.f32 %f399, %f397, %f398, %f384;
fma.rn.ftz.f32 %f421, %f260, %f282, %f399;
mul.ftz.f32 %f400, %f259, %f283;
cvt.rn.f32.s32 %f401, %r875;
fma.rn.ftz.f32 %f402, %f400, %f401, %f388;
fma.rn.ftz.f32 %f422, %f260, %f284, %f402;
mul.ftz.f32 %f403, %f267, %f281;
cvt.rn.f32.s32 %f404, %r876;
fma.rn.ftz.f32 %f405, %f403, %f404, %f392;
fma.rn.ftz.f32 %f423, %f268, %f282, %f405;
mul.ftz.f32 %f406, %f267, %f283;
cvt.rn.f32.s32 %f407, %r877;
fma.rn.ftz.f32 %f408, %f406, %f407, %f396;
fma.rn.ftz.f32 %f424, %f268, %f284, %f408;
bar.sync 0;
add.s32 %r1008, %r1008, 1;
setp.ne.s32 %p26, %r1008, 0;
add.s32 %r1007, %r1007, %r107;
add.s32 %r1006, %r1006, 1;
add.s32 %r1005, %r1005, %r107;
@%p26 bra $L__BB96_37;
$L__BB96_38:
cvta.to.global.u64 %rd252, %rd84;
shl.b32 %r973, %r14, 4;
shr.u32 %r974, %r15, 2;
add.s32 %r975, %r974, %r973;
shl.b32 %r976, %r18, 10;
cvt.u64.u32 %rd253, %r976;
shl.b32 %r977, %r15, 3;
and.b32 %r978, %r977, 24;
add.s32 %r980, %r137, %r978;
ld.shared.v2.u32 {%r981, %r982}, [%r980];
shl.b32 %r983, %r981, 7;
add.s32 %r984, %r983, %r975;
cvt.s64.s32 %rd254, %r984;
add.s64 %rd255, %rd254, %rd253;
shl.b64 %rd256, %rd255, 2;
add.s64 %rd257, %rd252, %rd256;
st.global.f32 [%rd257], %f421;
shl.b32 %r985, %r982, 7;
add.s32 %r986, %r985, %r975;
cvt.s64.s32 %rd258, %r986;
add.s64 %rd259, %rd258, %rd253;
shl.b64 %rd260, %rd259, 2;
add.s64 %rd261, %rd252, %rd260;
st.global.f32 [%rd261], %f422;
st.global.f32 [%rd257+32], %f423;
st.global.f32 [%rd261+32], %f424;
$L__BB96_39:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<11>;
.reg .b16 %rs<11>;
.reg .b32 %r<479>;
.reg .b32 %f<213>;
.reg .b64 %rd<144>;
ld.param.u32 %r62, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r61, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r56, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r55, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u64 %rd36, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u32 %r1, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
ld.param.u32 %r2, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r3, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r4, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u64 %rd37, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd38, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd39, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd40, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r51, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r52, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r53, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r54, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r58, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r59, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r60, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r64, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r65, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r66, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
cvta.to.global.u64 %rd1, %rd40;
mov.u32 %r5, %tid.y;
shl.b32 %r67, %r5, 5;
mov.u32 %r6, %tid.x;
add.s32 %r7, %r67, %r6;
setp.gt.u32 %p1, %r7, 7;
shl.b32 %r68, %r7, 2;
mov.u32 %r69, ids_dst_shared;
add.s32 %r8, %r69, %r68;
@%p1 bra $L__BB97_2;
st.shared.u32 [%r8], %r7;
$L__BB97_2:
bar.sync 0;
mov.u32 %r70, %ctaid.z;
mul.hi.u32 %r71, %r70, %r2;
add.s32 %r72, %r71, %r70;
shr.u32 %r9, %r72, %r3;
mul.lo.s32 %r73, %r9, %r4;
sub.s32 %r471, %r70, %r73;
mov.u32 %r11, %ctaid.x;
shl.b32 %r472, %r11, 3;
add.s32 %r74, %r472, 8;
min.s32 %r473, %r74, %r51;
mul.lo.s32 %r75, %r471, %r59;
mad.lo.s32 %r474, %r65, %r9, %r75;
mul.wide.s32 %rd41, %r66, %r9;
mul.wide.s32 %rd42, %r471, %r60;
cvt.u64.u32 %rd43, %r11;
cvt.s64.s32 %rd44, %r54;
mul.lo.s64 %rd45, %rd43, %rd44;
shl.b64 %rd46, %rd45, 3;
add.s64 %rd47, %rd42, %rd46;
add.s64 %rd143, %rd47, %rd41;
setp.eq.s64 %p2, %rd38, 0;
@%p2 bra $L__BB97_7;
cvta.to.global.u64 %rd48, %rd39;
mul.wide.u32 %rd49, %r11, 16;
add.s64 %rd50, %rd48, %rd49;
ld.global.nc.u32 %r471, [%rd50];
ld.global.nc.u32 %r472, [%rd50+4];
ld.global.nc.u32 %r473, [%rd50+8];
setp.eq.s32 %p3, %r472, %r473;
@%p3 bra $L__BB97_18;
setp.gt.u32 %p4, %r7, 7;
@%p4 bra $L__BB97_6;
add.s32 %r76, %r472, %r7;
cvta.to.global.u64 %rd51, %rd38;
mul.wide.s32 %rd52, %r76, 4;
add.s64 %rd53, %rd51, %rd52;
ld.global.nc.u32 %r77, [%rd53];
st.shared.u32 [%r8], %r77;
$L__BB97_6:
bar.sync 0;
mov.b64 %rd143, 0;
mov.b32 %r474, 0;
$L__BB97_7:
mad.lo.s32 %r79, %r472, 36, %r474;
mov.u32 %r80, %ctaid.y;
shl.b32 %r81, %r80, 7;
cvt.u64.u32 %rd55, %r81;
add.s64 %rd4, %rd143, %rd55;
mul.hi.u32 %r82, %r9, %r61;
add.s32 %r83, %r82, %r9;
shr.u32 %r84, %r83, %r62;
mul.lo.s32 %r22, %r84, %r64;
mul.hi.u32 %r85, %r471, %r55;
add.s32 %r86, %r85, %r471;
shr.u32 %r87, %r86, %r56;
mul.lo.s32 %r23, %r87, %r58;
mul.lo.s32 %r24, %r52, %r81;
cvta.to.global.u64 %rd56, %rd37;
mul.wide.s32 %rd57, %r79, 4;
add.s64 %rd5, %rd56, %rd57;
sub.s32 %r25, %r473, %r472;
setp.lt.s32 %p5, %r1, 1;
mov.f32 %f209, 0f00000000;
mov.f32 %f210, %f209;
mov.f32 %f211, %f209;
mov.f32 %f212, %f209;
@%p5 bra $L__BB97_10;
cvta.to.global.u64 %rd58, %rd36;
add.s32 %r89, %r22, %r24;
add.s32 %r476, %r89, %r23;
shl.b32 %r90, %r6, 1;
and.b32 %r91, %r90, 2032;
and.b32 %r92, %r6, 7;
or.b32 %r93, %r91, %r92;
shl.b32 %r94, %r5, 4;
shr.u32 %r95, %r6, 1;
add.s32 %r96, %r94, %r95;
and.b32 %r97, %r96, 127;
mul.lo.s32 %r98, %r52, %r97;
cvt.s64.s32 %rd6, %r98;
and.b32 %r27, %r90, 2;
shl.b32 %r99, %r6, 2;
and.b32 %r28, %r99, 4;
mov.f32 %f14, 0f3F800000;
{ cvt.rn.f16.f32 %rs1, %f14;}
mov.f32 %f15, 0fBF800000;
{ cvt.rn.f16.f32 %rs2, %f15;}
mov.b32 %r29, {%rs1, %rs2};
mad.lo.s32 %r100, %r97, 76, %r28;
and.b32 %r101, %r6, 15;
shr.u32 %r102, %r6, 2;
and.b32 %r103, %r102, 252;
mad.lo.s32 %r104, %r5, 1216, %r103;
mad.lo.s32 %r105, %r101, 76, %r104;
add.s32 %r106, %r102, %r94;
shl.b32 %r107, %r6, 3;
and.b32 %r108, %r107, 8160;
add.s32 %r109, %r108, %r6;
and.b32 %r110, %r90, 6;
mul.lo.s32 %r111, %r5, %r52;
cvt.s64.s32 %rd7, %r111;
mad.lo.s32 %r112, %r5, 76, %r93;
shl.b32 %r113, %r112, 2;
mov.u32 %r114, data_mul_mat_q;
add.s32 %r115, %r114, %r113;
add.s32 %r30, %r115, 2080;
shl.b32 %r116, %r52, 3;
add.s32 %r117, %r111, %r116;
cvt.s64.s32 %rd8, %r117;
shl.b32 %r118, %r52, 4;
add.s32 %r119, %r118, %r111;
cvt.s64.s32 %rd9, %r119;
add.s32 %r120, %r119, %r116;
cvt.s64.s32 %rd10, %r120;
shl.b32 %r121, %r52, 5;
add.s32 %r122, %r121, %r111;
cvt.s64.s32 %rd11, %r122;
add.s32 %r123, %r122, %r116;
cvt.s64.s32 %rd12, %r123;
add.s32 %r124, %r118, %r122;
cvt.s64.s32 %rd13, %r124;
add.s32 %r125, %r124, %r116;
cvt.s64.s32 %rd14, %r125;
shl.b32 %r126, %r52, 6;
add.s32 %r127, %r126, %r111;
cvt.s64.s32 %rd15, %r127;
add.s32 %r128, %r127, %r116;
cvt.s64.s32 %rd16, %r128;
add.s32 %r129, %r118, %r127;
cvt.s64.s32 %rd17, %r129;
add.s32 %r130, %r129, %r116;
cvt.s64.s32 %rd18, %r130;
add.s32 %r131, %r121, %r127;
cvt.s64.s32 %rd19, %r131;
add.s32 %r132, %r131, %r116;
cvt.s64.s32 %rd20, %r132;
add.s32 %r133, %r118, %r131;
cvt.s64.s32 %rd21, %r133;
add.s32 %r134, %r133, %r116;
cvt.s64.s32 %rd22, %r134;
shl.b32 %r135, %r100, 2;
add.s32 %r136, %r114, 2336;
add.s32 %r31, %r136, %r135;
cvt.u64.u32 %rd23, %r7;
add.s32 %r138, %r114, 32;
add.s32 %r32, %r138, %r68;
mul.wide.u32 %rd59, %r105, 4;
cvt.u64.u32 %rd60, %r114;
cvta.shared.u64 %rd61, %rd60;
add.s64 %rd62, %rd61, %rd59;
add.s64 %rd24, %rd62, 2080;
add.s64 %rd25, %rd62, 2112;
add.s64 %rd26, %rd62, 2144;
add.s64 %rd27, %rd62, 2176;
mad.lo.s32 %r33, %r106, 304, %r136;
shl.b32 %r139, %r109, 2;
add.s32 %r140, %r114, %r139;
add.s32 %r34, %r140, 48;
mad.lo.s32 %r35, %r110, 144, %r138;
add.s64 %rd28, %rd62, 2208;
add.s64 %rd29, %rd62, 2240;
add.s64 %rd30, %rd62, 2272;
add.s64 %rd31, %rd62, 2304;
neg.s32 %r478, %r1;
mul.lo.s32 %r477, %r53, 36;
mul.lo.s32 %r38, %r53, 72;
cvt.u64.u32 %rd63, %r107;
and.b64 %rd64, %rd63, 8;
add.s64 %rd35, %rd58, 4;
add.s64 %rd32, %rd35, %rd64;
mul.wide.u32 %rd65, %r6, 4;
add.s64 %rd66, %rd65, %rd58;
add.s64 %rd33, %rd66, 16;
and.b64 %rd67, %rd65, 4;
add.s64 %rd68, %rd67, %rd58;
add.s64 %rd34, %rd68, 8;
mov.f32 %f209, 0f00000000;
mov.b32 %r475, 0;
$L__BB97_9:
cvt.s64.s32 %rd77, %r476;
add.s64 %rd78, %rd6, %rd77;
mul.lo.s64 %rd79, %rd78, 144;
add.s64 %rd80, %rd32, %rd79;
add.s64 %rd81, %rd7, %rd77;
mad.lo.s64 %rd82, %rd81, 144, %rd33;
add.s64 %rd83, %rd34, %rd79;
add.s64 %rd84, %rd35, %rd79;
add.s64 %rd85, %rd22, %rd77;
mad.lo.s64 %rd86, %rd85, 144, %rd33;
add.s64 %rd87, %rd21, %rd77;
mad.lo.s64 %rd88, %rd87, 144, %rd33;
add.s64 %rd89, %rd20, %rd77;
mad.lo.s64 %rd90, %rd89, 144, %rd33;
add.s64 %rd91, %rd19, %rd77;
mad.lo.s64 %rd92, %rd91, 144, %rd33;
add.s64 %rd93, %rd18, %rd77;
mad.lo.s64 %rd94, %rd93, 144, %rd33;
add.s64 %rd95, %rd17, %rd77;
mad.lo.s64 %rd96, %rd95, 144, %rd33;
add.s64 %rd97, %rd16, %rd77;
mad.lo.s64 %rd98, %rd97, 144, %rd33;
add.s64 %rd99, %rd15, %rd77;
mad.lo.s64 %rd100, %rd99, 144, %rd33;
add.s64 %rd101, %rd14, %rd77;
mad.lo.s64 %rd102, %rd101, 144, %rd33;
add.s64 %rd103, %rd13, %rd77;
mad.lo.s64 %rd104, %rd103, 144, %rd33;
add.s64 %rd105, %rd12, %rd77;
mad.lo.s64 %rd106, %rd105, 144, %rd33;
add.s64 %rd107, %rd11, %rd77;
mad.lo.s64 %rd108, %rd107, 144, %rd33;
add.s64 %rd109, %rd10, %rd77;
mad.lo.s64 %rd110, %rd109, 144, %rd33;
add.s64 %rd111, %rd9, %rd77;
mad.lo.s64 %rd112, %rd111, 144, %rd33;
add.s64 %rd113, %rd8, %rd77;
mad.lo.s64 %rd114, %rd113, 144, %rd33;
ld.global.nc.u32 %r372, [%rd82];
and.b32 %r373, %r372, 252645135;
st.shared.u32 [%r30], %r373;
shr.u32 %r374, %r372, 4;
and.b32 %r375, %r374, 252645135;
st.shared.u32 [%r30+32], %r375;
ld.global.nc.u32 %r376, [%rd114];
and.b32 %r377, %r376, 252645135;
st.shared.u32 [%r30+2432], %r377;
shr.u32 %r378, %r376, 4;
and.b32 %r379, %r378, 252645135;
st.shared.u32 [%r30+2464], %r379;
ld.global.nc.u32 %r380, [%rd112];
and.b32 %r381, %r380, 252645135;
st.shared.u32 [%r30+4864], %r381;
shr.u32 %r382, %r380, 4;
and.b32 %r383, %r382, 252645135;
st.shared.u32 [%r30+4896], %r383;
ld.global.nc.u32 %r384, [%rd110];
and.b32 %r385, %r384, 252645135;
st.shared.u32 [%r30+7296], %r385;
shr.u32 %r386, %r384, 4;
and.b32 %r387, %r386, 252645135;
st.shared.u32 [%r30+7328], %r387;
ld.global.nc.u32 %r388, [%rd108];
and.b32 %r389, %r388, 252645135;
st.shared.u32 [%r30+9728], %r389;
shr.u32 %r390, %r388, 4;
and.b32 %r391, %r390, 252645135;
st.shared.u32 [%r30+9760], %r391;
ld.global.nc.u32 %r392, [%rd106];
and.b32 %r393, %r392, 252645135;
st.shared.u32 [%r30+12160], %r393;
shr.u32 %r394, %r392, 4;
and.b32 %r395, %r394, 252645135;
st.shared.u32 [%r30+12192], %r395;
ld.global.nc.u32 %r396, [%rd104];
and.b32 %r397, %r396, 252645135;
st.shared.u32 [%r30+14592], %r397;
shr.u32 %r398, %r396, 4;
and.b32 %r399, %r398, 252645135;
st.shared.u32 [%r30+14624], %r399;
ld.global.nc.u32 %r400, [%rd102];
and.b32 %r401, %r400, 252645135;
st.shared.u32 [%r30+17024], %r401;
shr.u32 %r402, %r400, 4;
and.b32 %r403, %r402, 252645135;
st.shared.u32 [%r30+17056], %r403;
ld.global.nc.u32 %r404, [%rd100];
and.b32 %r405, %r404, 252645135;
st.shared.u32 [%r30+19456], %r405;
shr.u32 %r406, %r404, 4;
and.b32 %r407, %r406, 252645135;
st.shared.u32 [%r30+19488], %r407;
ld.global.nc.u32 %r408, [%rd98];
and.b32 %r409, %r408, 252645135;
st.shared.u32 [%r30+21888], %r409;
shr.u32 %r410, %r408, 4;
and.b32 %r411, %r410, 252645135;
st.shared.u32 [%r30+21920], %r411;
ld.global.nc.u32 %r412, [%rd96];
and.b32 %r413, %r412, 252645135;
st.shared.u32 [%r30+24320], %r413;
shr.u32 %r414, %r412, 4;
and.b32 %r415, %r414, 252645135;
st.shared.u32 [%r30+24352], %r415;
ld.global.nc.u32 %r416, [%rd94];
and.b32 %r417, %r416, 252645135;
st.shared.u32 [%r30+26752], %r417;
shr.u32 %r418, %r416, 4;
and.b32 %r419, %r418, 252645135;
st.shared.u32 [%r30+26784], %r419;
ld.global.nc.u32 %r420, [%rd92];
and.b32 %r421, %r420, 252645135;
st.shared.u32 [%r30+29184], %r421;
shr.u32 %r422, %r420, 4;
and.b32 %r423, %r422, 252645135;
st.shared.u32 [%r30+29216], %r423;
ld.global.nc.u32 %r424, [%rd90];
and.b32 %r425, %r424, 252645135;
st.shared.u32 [%r30+31616], %r425;
shr.u32 %r426, %r424, 4;
and.b32 %r427, %r426, 252645135;
st.shared.u32 [%r30+31648], %r427;
ld.global.nc.u32 %r428, [%rd88];
and.b32 %r429, %r428, 252645135;
st.shared.u32 [%r30+34048], %r429;
shr.u32 %r430, %r428, 4;
and.b32 %r431, %r430, 252645135;
st.shared.u32 [%r30+34080], %r431;
ld.global.nc.u32 %r432, [%rd86];
and.b32 %r433, %r432, 252645135;
st.shared.u32 [%r30+36480], %r433;
shr.u32 %r434, %r432, 4;
and.b32 %r435, %r434, 252645135;
st.shared.u32 [%r30+36512], %r435;
ld.global.nc.u32 %r436, [%rd80];
and.b32 %r437, %r436, 252645135;
ld.global.nc.u32 %r438, [%rd84];
shr.s32 %r439, %r438, %r27;
and.b32 %r440, %r439, 808464432;
or.b32 %r441, %r440, %r437;
shr.u32 %r442, %r441, 8;
shr.u32 %r443, %r441, 16;
shr.u32 %r159, %r441, 24;
ld.global.nc.u32 %r444, [%rd83];
shr.s32 %r445, %r444, %r28;
and.b32 %r446, %r445, 252645135;
ld.global.nc.u32 %r447, [%rd84+4];
)PTX"
R"PTX(shr.s32 %r448, %r447, %r27;
and.b32 %r449, %r448, 808464432;
or.b32 %r450, %r449, %r446;
shr.u32 %r451, %r450, 8;
shr.u32 %r452, %r450, 16;
shr.u32 %r160, %r450, 24;
ld.global.nc.u32 %r142, [%rd84+-4];
{mul.f16x2 %r141,%r142,%r29;
}
and.b32 %r144, %r441, 63;
cvt.rn.f16.s32 %rs3, %r144;
and.b32 %r145, %r450, 63;
cvt.rn.f16.s32 %rs4, %r145;
mov.b32 %r148, {%rs3, %rs4};
{mul.f16x2 %r146,%r141,%r148;
}
and.b32 %r149, %r442, 63;
cvt.rn.f16.s32 %rs5, %r149;
and.b32 %r150, %r451, 63;
cvt.rn.f16.s32 %rs6, %r150;
mov.b32 %r153, {%rs5, %rs6};
{mul.f16x2 %r151,%r141,%r153;
}
and.b32 %r154, %r443, 63;
cvt.rn.f16.s32 %rs7, %r154;
and.b32 %r155, %r452, 63;
cvt.rn.f16.s32 %rs8, %r155;
mov.b32 %r158, {%rs7, %rs8};
{mul.f16x2 %r156,%r141,%r158;
}
cvt.rn.f16.s32 %rs9, %r159;
cvt.rn.f16.s32 %rs10, %r160;
mov.b32 %r163, {%rs9, %rs10};
{mul.f16x2 %r161,%r141,%r163;
}
st.shared.v4.u32 [%r31], {%r146, %r151, %r156, %r161};
cvt.s64.s32 %rd115, %r475;
add.s64 %rd116, %rd23, %rd115;
shl.b64 %rd117, %rd116, 2;
add.s64 %rd118, %rd5, %rd117;
ld.global.nc.u32 %r453, [%rd118];
st.shared.u32 [%r32], %r453;
ld.global.nc.u32 %r454, [%rd118+1024];
st.shared.u32 [%r32+1024], %r454;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r164, %r165, %r166, %r167}, [%rd24];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r168, %r169, %r170, %r171}, [%rd25];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r172, %r173, %r174, %r175}, [%rd26];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r176, %r177, %r178, %r179}, [%rd27];
ld.shared.v4.u32 {%r181, %r183, %r185, %r187}, [%r33];
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f17, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f18, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f19, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f20, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f21, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f22, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f23, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f24, high;}
ld.shared.v4.u32 {%r189, %r191, %r193, %r195}, [%r33+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f25, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f26, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f27, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f28, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f30, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f32, high;}
ld.shared.u32 %r208, [%r34];
ld.shared.u32 %r209, [%r34+16];
ld.shared.v4.u32 {%r197, %r215, %r233, %r251}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f34, high;}
ld.shared.v4.u32 {%r199, %r217, %r235, %r253}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f36, high;}
mov.b32 %r358, 0;
mov.u32 %r200, %r358;
mov.u32 %r201, %r358;
mov.u32 %r202, %r358;
mov.u32 %r203, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r200, %r201, %r202, %r203}, {%r164, %r165, %r166, %r167}, {%r208, %r209}, {%r200, %r201, %r202, %r203};
mul.ftz.f32 %f81, %f17, %f33;
cvt.rn.f32.s32 %f82, %r200;
fma.rn.ftz.f32 %f83, %f81, %f82, %f212;
fma.rn.ftz.f32 %f84, %f18, %f34, %f83;
mul.ftz.f32 %f85, %f17, %f35;
cvt.rn.f32.s32 %f86, %r201;
fma.rn.ftz.f32 %f87, %f85, %f86, %f211;
fma.rn.ftz.f32 %f88, %f18, %f36, %f87;
mul.ftz.f32 %f89, %f25, %f33;
cvt.rn.f32.s32 %f90, %r202;
fma.rn.ftz.f32 %f91, %f89, %f90, %f210;
fma.rn.ftz.f32 %f92, %f26, %f34, %f91;
mul.ftz.f32 %f93, %f25, %f35;
cvt.rn.f32.s32 %f94, %r203;
fma.rn.ftz.f32 %f95, %f93, %f94, %f209;
fma.rn.ftz.f32 %f96, %f26, %f36, %f95;
ld.shared.u32 %r226, [%r34+32];
ld.shared.u32 %r227, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f38, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f40, high;}
mov.u32 %r218, %r358;
mov.u32 %r219, %r358;
mov.u32 %r220, %r358;
mov.u32 %r221, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r218, %r219, %r220, %r221}, {%r168, %r169, %r170, %r171}, {%r226, %r227}, {%r218, %r219, %r220, %r221};
mul.ftz.f32 %f97, %f19, %f37;
cvt.rn.f32.s32 %f98, %r218;
fma.rn.ftz.f32 %f99, %f97, %f98, %f84;
fma.rn.ftz.f32 %f100, %f20, %f38, %f99;
mul.ftz.f32 %f101, %f19, %f39;
cvt.rn.f32.s32 %f102, %r219;
fma.rn.ftz.f32 %f103, %f101, %f102, %f88;
fma.rn.ftz.f32 %f104, %f20, %f40, %f103;
mul.ftz.f32 %f105, %f27, %f37;
cvt.rn.f32.s32 %f106, %r220;
fma.rn.ftz.f32 %f107, %f105, %f106, %f92;
fma.rn.ftz.f32 %f108, %f28, %f38, %f107;
mul.ftz.f32 %f109, %f27, %f39;
cvt.rn.f32.s32 %f110, %r221;
fma.rn.ftz.f32 %f111, %f109, %f110, %f96;
fma.rn.ftz.f32 %f112, %f28, %f40, %f111;
ld.shared.u32 %r244, [%r34+64];
ld.shared.u32 %r245, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f42, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r235;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r235;
cvt.f32.f16 %f44, high;}
mov.u32 %r236, %r358;
mov.u32 %r237, %r358;
mov.u32 %r238, %r358;
mov.u32 %r239, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r236, %r237, %r238, %r239}, {%r172, %r173, %r174, %r175}, {%r244, %r245}, {%r236, %r237, %r238, %r239};
mul.ftz.f32 %f113, %f21, %f41;
cvt.rn.f32.s32 %f114, %r236;
fma.rn.ftz.f32 %f115, %f113, %f114, %f100;
fma.rn.ftz.f32 %f116, %f22, %f42, %f115;
mul.ftz.f32 %f117, %f21, %f43;
cvt.rn.f32.s32 %f118, %r237;
fma.rn.ftz.f32 %f119, %f117, %f118, %f104;
fma.rn.ftz.f32 %f120, %f22, %f44, %f119;
mul.ftz.f32 %f121, %f29, %f41;
cvt.rn.f32.s32 %f122, %r238;
fma.rn.ftz.f32 %f123, %f121, %f122, %f108;
fma.rn.ftz.f32 %f124, %f30, %f42, %f123;
mul.ftz.f32 %f125, %f29, %f43;
cvt.rn.f32.s32 %f126, %r239;
fma.rn.ftz.f32 %f127, %f125, %f126, %f112;
fma.rn.ftz.f32 %f128, %f30, %f44, %f127;
ld.shared.u32 %r262, [%r34+96];
ld.shared.u32 %r263, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f46, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f48, high;}
mov.u32 %r254, %r358;
mov.u32 %r255, %r358;
mov.u32 %r256, %r358;
mov.u32 %r257, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r254, %r255, %r256, %r257}, {%r176, %r177, %r178, %r179}, {%r262, %r263}, {%r254, %r255, %r256, %r257};
mul.ftz.f32 %f129, %f23, %f45;
cvt.rn.f32.s32 %f130, %r254;
fma.rn.ftz.f32 %f131, %f129, %f130, %f116;
fma.rn.ftz.f32 %f132, %f24, %f46, %f131;
mul.ftz.f32 %f133, %f23, %f47;
cvt.rn.f32.s32 %f134, %r255;
fma.rn.ftz.f32 %f135, %f133, %f134, %f120;
fma.rn.ftz.f32 %f136, %f24, %f48, %f135;
mul.ftz.f32 %f137, %f31, %f45;
cvt.rn.f32.s32 %f138, %r256;
fma.rn.ftz.f32 %f139, %f137, %f138, %f124;
fma.rn.ftz.f32 %f140, %f32, %f46, %f139;
mul.ftz.f32 %f141, %f31, %f47;
cvt.rn.f32.s32 %f142, %r257;
fma.rn.ftz.f32 %f143, %f141, %f142, %f128;
fma.rn.ftz.f32 %f144, %f32, %f48, %f143;
bar.sync 0;
cvt.s64.s32 %rd119, %r477;
add.s64 %rd120, %rd23, %rd119;
shl.b64 %rd121, %rd120, 2;
add.s64 %rd122, %rd5, %rd121;
ld.global.nc.u32 %r455, [%rd122];
st.shared.u32 [%r32], %r455;
ld.global.nc.u32 %r456, [%rd122+1024];
st.shared.u32 [%r32+1024], %r456;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r268, %r269, %r270, %r271}, [%rd28];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r272, %r273, %r274, %r275}, [%rd29];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r276, %r277, %r278, %r279}, [%rd30];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r280, %r281, %r282, %r283}, [%rd31];
ld.shared.v4.u32 {%r285, %r287, %r289, %r291}, [%r33+16];
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f50, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f52, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f54, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f56, high;}
ld.shared.v4.u32 {%r293, %r295, %r297, %r299}, [%r33+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f58, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f60, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f62, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f64, high;}
ld.shared.u32 %r312, [%r34];
ld.shared.u32 %r313, [%r34+16];
ld.shared.v4.u32 {%r301, %r319, %r337, %r355}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f66, high;}
ld.shared.v4.u32 {%r303, %r321, %r339, %r357}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f68, high;}
mov.u32 %r304, %r358;
mov.u32 %r305, %r358;
mov.u32 %r306, %r358;
mov.u32 %r307, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r304, %r305, %r306, %r307}, {%r268, %r269, %r270, %r271}, {%r312, %r313}, {%r304, %r305, %r306, %r307};
mul.ftz.f32 %f145, %f49, %f65;
cvt.rn.f32.s32 %f146, %r304;
fma.rn.ftz.f32 %f147, %f145, %f146, %f132;
fma.rn.ftz.f32 %f148, %f50, %f66, %f147;
mul.ftz.f32 %f149, %f49, %f67;
cvt.rn.f32.s32 %f150, %r305;
fma.rn.ftz.f32 %f151, %f149, %f150, %f136;
fma.rn.ftz.f32 %f152, %f50, %f68, %f151;
mul.ftz.f32 %f153, %f57, %f65;
cvt.rn.f32.s32 %f154, %r306;
fma.rn.ftz.f32 %f155, %f153, %f154, %f140;
fma.rn.ftz.f32 %f156, %f58, %f66, %f155;
mul.ftz.f32 %f157, %f57, %f67;
cvt.rn.f32.s32 %f158, %r307;
fma.rn.ftz.f32 %f159, %f157, %f158, %f144;
fma.rn.ftz.f32 %f160, %f58, %f68, %f159;
ld.shared.u32 %r330, [%r34+32];
ld.shared.u32 %r331, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f70, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f72, high;}
mov.u32 %r322, %r358;
mov.u32 %r323, %r358;
mov.u32 %r324, %r358;
mov.u32 %r325, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r322, %r323, %r324, %r325}, {%r272, %r273, %r274, %r275}, {%r330, %r331}, {%r322, %r323, %r324, %r325};
mul.ftz.f32 %f161, %f51, %f69;
cvt.rn.f32.s32 %f162, %r322;
fma.rn.ftz.f32 %f163, %f161, %f162, %f148;
fma.rn.ftz.f32 %f164, %f52, %f70, %f163;
mul.ftz.f32 %f165, %f51, %f71;
cvt.rn.f32.s32 %f166, %r323;
fma.rn.ftz.f32 %f167, %f165, %f166, %f152;
fma.rn.ftz.f32 %f168, %f52, %f72, %f167;
mul.ftz.f32 %f169, %f59, %f69;
cvt.rn.f32.s32 %f170, %r324;
fma.rn.ftz.f32 %f171, %f169, %f170, %f156;
fma.rn.ftz.f32 %f172, %f60, %f70, %f171;
mul.ftz.f32 %f173, %f59, %f71;
cvt.rn.f32.s32 %f174, %r325;
fma.rn.ftz.f32 %f175, %f173, %f174, %f160;
fma.rn.ftz.f32 %f176, %f60, %f72, %f175;
ld.shared.u32 %r348, [%r34+64];
ld.shared.u32 %r349, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f74, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f76, high;}
mov.u32 %r340, %r358;
mov.u32 %r341, %r358;
mov.u32 %r342, %r358;
mov.u32 %r343, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r340, %r341, %r342, %r343}, {%r276, %r277, %r278, %r279}, {%r348, %r349}, {%r340, %r341, %r342, %r343};
mul.ftz.f32 %f177, %f53, %f73;
cvt.rn.f32.s32 %f178, %r340;
fma.rn.ftz.f32 %f179, %f177, %f178, %f164;
fma.rn.ftz.f32 %f180, %f54, %f74, %f179;
mul.ftz.f32 %f181, %f53, %f75;
cvt.rn.f32.s32 %f182, %r341;
fma.rn.ftz.f32 %f183, %f181, %f182, %f168;
fma.rn.ftz.f32 %f184, %f54, %f76, %f183;
mul.ftz.f32 %f185, %f61, %f73;
cvt.rn.f32.s32 %f186, %r342;
fma.rn.ftz.f32 %f187, %f185, %f186, %f172;
fma.rn.ftz.f32 %f188, %f62, %f74, %f187;
mul.ftz.f32 %f189, %f61, %f75;
cvt.rn.f32.s32 %f190, %r343;
fma.rn.ftz.f32 %f191, %f189, %f190, %f176;
fma.rn.ftz.f32 %f192, %f62, %f76, %f191;
ld.shared.u32 %r366, [%r34+96];
ld.shared.u32 %r367, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f78, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f80, high;}
mov.u32 %r359, %r358;
mov.u32 %r360, %r358;
mov.u32 %r361, %r358;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r358, %r359, %r360, %r361}, {%r280, %r281, %r282, %r283}, {%r366, %r367}, {%r358, %r359, %r360, %r361};
mul.ftz.f32 %f193, %f55, %f77;
cvt.rn.f32.s32 %f194, %r358;
fma.rn.ftz.f32 %f195, %f193, %f194, %f180;
fma.rn.ftz.f32 %f212, %f56, %f78, %f195;
mul.ftz.f32 %f196, %f55, %f79;
cvt.rn.f32.s32 %f197, %r359;
fma.rn.ftz.f32 %f198, %f196, %f197, %f184;
fma.rn.ftz.f32 %f211, %f56, %f80, %f198;
mul.ftz.f32 %f199, %f63, %f77;
cvt.rn.f32.s32 %f200, %r360;
fma.rn.ftz.f32 %f201, %f199, %f200, %f188;
fma.rn.ftz.f32 %f210, %f64, %f78, %f201;
mul.ftz.f32 %f202, %f63, %f79;
cvt.rn.f32.s32 %f203, %r361;
fma.rn.ftz.f32 %f204, %f202, %f203, %f192;
fma.rn.ftz.f32 %f209, %f64, %f80, %f204;
bar.sync 0;
add.s32 %r478, %r478, 1;
setp.ne.s32 %p6, %r478, 0;
add.s32 %r477, %r477, %r38;
add.s32 %r476, %r476, 1;
add.s32 %r475, %r475, %r38;
@%p6 bra $L__BB97_9;
$L__BB97_10:
shl.b32 %r457, %r5, 4;
shl.b32 %r458, %r6, 1;
and.b32 %r47, %r458, 6;
shr.u32 %r459, %r6, 2;
add.s32 %r48, %r457, %r459;
setp.ge.s32 %p7, %r47, %r25;
shl.b32 %r460, %r6, 3;
and.b32 %r461, %r460, 24;
add.s32 %r49, %r69, %r461;
@%p7 bra $L__BB97_12;
ld.shared.u32 %r463, [%r49];
mad.lo.s32 %r464, %r463, %r54, %r48;
cvt.s64.s32 %rd123, %r464;
add.s64 %rd124, %rd4, %rd123;
shl.b64 %rd125, %rd124, 2;
add.s64 %rd126, %rd1, %rd125;
st.global.f32 [%rd126], %f212;
$L__BB97_12:
add.s32 %r50, %r47, 1;
setp.ge.s32 %p8, %r50, %r25;
@%p8 bra $L__BB97_14;
ld.shared.u32 %r465, [%r49+4];
mad.lo.s32 %r466, %r465, %r54, %r48;
cvt.s64.s32 %rd127, %r466;
add.s64 %rd128, %rd4, %rd127;
shl.b64 %rd129, %rd128, 2;
add.s64 %rd130, %rd1, %rd129;
st.global.f32 [%rd130], %f211;
$L__BB97_14:
setp.ge.s32 %p9, %r47, %r25;
@%p9 bra $L__BB97_16;
ld.shared.u32 %r467, [%r49];
mul.lo.s32 %r468, %r467, %r54;
cvt.s64.s32 %rd131, %r468;
cvt.u64.u32 %rd132, %r48;
add.s64 %rd133, %rd132, %rd131;
add.s64 %rd134, %rd4, %rd133;
shl.b64 %rd135, %rd134, 2;
add.s64 %rd136, %rd1, %rd135;
st.global.f32 [%rd136+32], %f210;
$L__BB97_16:
setp.ge.s32 %p10, %r50, %r25;
@%p10 bra $L__BB97_18;
ld.shared.u32 %r469, [%r49+4];
mul.lo.s32 %r470, %r469, %r54;
cvt.s64.s32 %rd137, %r470;
cvt.u64.u32 %rd138, %r48;
add.s64 %rd139, %rd138, %rd137;
add.s64 %rd140, %rd4, %rd139;
shl.b64 %rd141, %rd140, 2;
add.s64 %rd142, %rd1, %rd141;
st.global.f32 [%rd142+32], %f209;
$L__BB97_18:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 .ptr .align 1 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23[12],
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24[12],
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27,
.param .align 4 .b8 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28[12]
)
.maxntid 256
.minnctapersm 1
{
.reg .pred %p<23>;
.reg .b16 %rs<11>;
.reg .b32 %r<947>;
.reg .b32 %f<741>;
.reg .b64 %rd<204>;
ld.param.u32 %r68, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r67, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r62, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r61, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u64 %rd36, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u32 %r1, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
ld.param.u32 %r2, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r3, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r4, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u64 %rd37, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd38, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd39, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd40, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r57, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r58, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r59, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r60, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r64, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r65, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r66, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r70, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r71, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r72, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
cvta.to.global.u64 %rd1, %rd40;
mov.u32 %r5, %tid.y;
shl.b32 %r73, %r5, 5;
mov.u32 %r6, %tid.x;
add.s32 %r7, %r73, %r6;
setp.gt.u32 %p1, %r7, 31;
shl.b32 %r74, %r7, 2;
mov.u32 %r75, ids_dst_shared;
add.s32 %r8, %r75, %r74;
@%p1 bra $L__BB103_2;
st.shared.u32 [%r8], %r7;
$L__BB103_2:
bar.sync 0;
mov.u32 %r76, %ctaid.z;
mul.hi.u32 %r77, %r76, %r2;
add.s32 %r78, %r77, %r76;
shr.u32 %r9, %r78, %r3;
mul.lo.s32 %r79, %r9, %r4;
sub.s32 %r939, %r76, %r79;
mov.u32 %r11, %ctaid.x;
shl.b32 %r940, %r11, 5;
add.s32 %r80, %r940, 32;
min.s32 %r941, %r80, %r57;
mul.lo.s32 %r81, %r939, %r65;
mad.lo.s32 %r942, %r71, %r9, %r81;
mul.wide.s32 %rd41, %r72, %r9;
mul.wide.s32 %rd42, %r939, %r66;
cvt.u64.u32 %rd43, %r11;
cvt.s64.s32 %rd44, %r60;
mul.lo.s64 %rd45, %rd43, %rd44;
shl.b64 %rd46, %rd45, 5;
add.s64 %rd47, %rd42, %rd46;
add.s64 %rd203, %rd47, %rd41;
setp.eq.s64 %p2, %rd38, 0;
@%p2 bra $L__BB103_7;
cvta.to.global.u64 %rd48, %rd39;
mul.wide.u32 %rd49, %r11, 16;
add.s64 %rd50, %rd48, %rd49;
ld.global.nc.u32 %r939, [%rd50];
ld.global.nc.u32 %r940, [%rd50+4];
ld.global.nc.u32 %r941, [%rd50+8];
setp.eq.s32 %p3, %r940, %r941;
@%p3 bra $L__BB103_42;
setp.gt.u32 %p4, %r7, 31;
@%p4 bra $L__BB103_6;
add.s32 %r82, %r940, %r7;
cvta.to.global.u64 %rd51, %rd38;
mul.wide.s32 %rd52, %r82, 4;
add.s64 %rd53, %rd51, %rd52;
ld.global.nc.u32 %r83, [%rd53];
st.shared.u32 [%r8], %r83;
$L__BB103_6:
bar.sync 0;
mov.b64 %rd203, 0;
mov.b32 %r942, 0;
$L__BB103_7:
mad.lo.s32 %r85, %r940, 36, %r942;
mov.u32 %r86, %ctaid.y;
shl.b32 %r87, %r86, 7;
cvt.u64.u32 %rd55, %r87;
add.s64 %rd4, %rd203, %rd55;
mul.hi.u32 %r88, %r9, %r67;
add.s32 %r89, %r88, %r9;
shr.u32 %r90, %r89, %r68;
mul.lo.s32 %r22, %r90, %r70;
mul.hi.u32 %r91, %r939, %r61;
add.s32 %r92, %r91, %r939;
shr.u32 %r93, %r92, %r62;
mul.lo.s32 %r23, %r93, %r64;
mul.lo.s32 %r24, %r58, %r87;
cvta.to.global.u64 %rd56, %rd37;
mul.wide.s32 %rd57, %r85, 4;
add.s64 %rd5, %rd56, %rd57;
sub.s32 %r25, %r941, %r940;
setp.lt.s32 %p5, %r1, 1;
mov.f32 %f725, 0f00000000;
mov.f32 %f726, %f725;
mov.f32 %f727, %f725;
mov.f32 %f728, %f725;
mov.f32 %f729, %f725;
mov.f32 %f730, %f725;
mov.f32 %f731, %f725;
mov.f32 %f732, %f725;
mov.f32 %f733, %f725;
mov.f32 %f734, %f725;
mov.f32 %f735, %f725;
mov.f32 %f736, %f725;
mov.f32 %f737, %f725;
mov.f32 %f738, %f725;
mov.f32 %f739, %f725;
mov.f32 %f740, %f725;
@%p5 bra $L__BB103_10;
cvta.to.global.u64 %rd58, %rd36;
add.s32 %r95, %r22, %r24;
add.s32 %r944, %r95, %r23;
shl.b32 %r96, %r6, 1;
and.b32 %r97, %r96, 2032;
and.b32 %r98, %r6, 7;
or.b32 %r99, %r97, %r98;
shl.b32 %r100, %r5, 4;
shr.u32 %r101, %r6, 1;
add.s32 %r102, %r100, %r101;
and.b32 %r103, %r102, 127;
mul.lo.s32 %r104, %r58, %r103;
cvt.s64.s32 %rd6, %r104;
and.b32 %r27, %r96, 2;
shl.b32 %r105, %r6, 2;
and.b32 %r28, %r105, 4;
mov.f32 %f50, 0f3F800000;
{ cvt.rn.f16.f32 %rs1, %f50;}
mov.f32 %f51, 0fBF800000;
{ cvt.rn.f16.f32 %rs2, %f51;}
mov.b32 %r29, {%rs1, %rs2};
mad.lo.s32 %r106, %r103, 76, %r28;
and.b32 %r107, %r6, 15;
shr.u32 %r108, %r6, 2;
and.b32 %r109, %r108, 252;
mad.lo.s32 %r110, %r5, 1216, %r109;
mad.lo.s32 %r111, %r107, 76, %r110;
add.s32 %r112, %r108, %r100;
and.b32 %r113, %r96, 6;
mul.lo.s32 %r114, %r5, %r58;
cvt.s64.s32 %rd7, %r114;
mad.lo.s32 %r115, %r5, 76, %r99;
shl.b32 %r116, %r115, 2;
mov.u32 %r117, data_mul_mat_q;
add.s32 %r118, %r117, %r116;
add.s32 %r30, %r118, 5248;
shl.b32 %r119, %r58, 3;
add.s32 %r120, %r114, %r119;
cvt.s64.s32 %rd8, %r120;
shl.b32 %r121, %r58, 4;
add.s32 %r122, %r121, %r114;
cvt.s64.s32 %rd9, %r122;
add.s32 %r123, %r122, %r119;
cvt.s64.s32 %rd10, %r123;
shl.b32 %r124, %r58, 5;
add.s32 %r125, %r124, %r114;
cvt.s64.s32 %rd11, %r125;
add.s32 %r126, %r125, %r119;
cvt.s64.s32 %rd12, %r126;
add.s32 %r127, %r121, %r125;
cvt.s64.s32 %rd13, %r127;
add.s32 %r128, %r127, %r119;
cvt.s64.s32 %rd14, %r128;
shl.b32 %r129, %r58, 6;
add.s32 %r130, %r129, %r114;
cvt.s64.s32 %rd15, %r130;
add.s32 %r131, %r130, %r119;
cvt.s64.s32 %rd16, %r131;
add.s32 %r132, %r121, %r130;
cvt.s64.s32 %rd17, %r132;
add.s32 %r133, %r132, %r119;
cvt.s64.s32 %rd18, %r133;
add.s32 %r134, %r124, %r130;
cvt.s64.s32 %rd19, %r134;
add.s32 %r135, %r134, %r119;
cvt.s64.s32 %rd20, %r135;
add.s32 %r136, %r121, %r134;
cvt.s64.s32 %rd21, %r136;
add.s32 %r137, %r136, %r119;
cvt.s64.s32 %rd22, %r137;
shl.b32 %r138, %r106, 2;
add.s32 %r139, %r117, 5504;
add.s32 %r31, %r139, %r138;
cvt.u64.u32 %rd23, %r7;
add.s32 %r141, %r117, 128;
add.s32 %r32, %r141, %r74;
mul.wide.u32 %rd59, %r111, 4;
cvt.u64.u32 %rd60, %r117;
cvta.shared.u64 %rd61, %rd60;
add.s64 %rd62, %rd61, %rd59;
add.s64 %rd24, %rd62, 5248;
add.s64 %rd25, %rd62, 5280;
add.s64 %rd26, %rd62, 5312;
add.s64 %rd27, %rd62, 5344;
mad.lo.s32 %r33, %r112, 304, %r139;
shl.b32 %r142, %r108, 5;
add.s32 %r143, %r142, %r6;
shl.b32 %r144, %r143, 2;
add.s32 %r145, %r117, %r144;
add.s32 %r34, %r145, 144;
mad.lo.s32 %r35, %r113, 144, %r141;
add.s64 %rd28, %rd62, 5376;
add.s64 %rd29, %rd62, 5408;
add.s64 %rd30, %rd62, 5440;
add.s64 %rd31, %rd62, 5472;
neg.s32 %r946, %r1;
mul.lo.s32 %r945, %r59, 36;
mul.lo.s32 %r38, %r59, 72;
shl.b32 %r146, %r6, 3;
cvt.u64.u32 %rd63, %r146;
and.b64 %rd64, %rd63, 8;
add.s64 %rd35, %rd58, 4;
add.s64 %rd32, %rd35, %rd64;
mul.wide.u32 %rd65, %r6, 4;
add.s64 %rd66, %rd65, %rd58;
add.s64 %rd33, %rd66, 16;
and.b64 %rd67, %rd65, 4;
add.s64 %rd68, %rd67, %rd58;
add.s64 %rd34, %rd68, 8;
mov.f32 %f725, 0f00000000;
mov.b32 %r943, 0;
$L__BB103_9:
cvt.s64.s32 %rd77, %r944;
add.s64 %rd78, %rd6, %rd77;
mul.lo.s64 %rd79, %rd78, 144;
add.s64 %rd80, %rd32, %rd79;
add.s64 %rd81, %rd7, %rd77;
mad.lo.s64 %rd82, %rd81, 144, %rd33;
add.s64 %rd83, %rd34, %rd79;
add.s64 %rd84, %rd35, %rd79;
add.s64 %rd85, %rd22, %rd77;
mad.lo.s64 %rd86, %rd85, 144, %rd33;
add.s64 %rd87, %rd21, %rd77;
mad.lo.s64 %rd88, %rd87, 144, %rd33;
add.s64 %rd89, %rd20, %rd77;
mad.lo.s64 %rd90, %rd89, 144, %rd33;
add.s64 %rd91, %rd19, %rd77;
mad.lo.s64 %rd92, %rd91, 144, %rd33;
add.s64 %rd93, %rd18, %rd77;
mad.lo.s64 %rd94, %rd93, 144, %rd33;
add.s64 %rd95, %rd17, %rd77;
mad.lo.s64 %rd96, %rd95, 144, %rd33;
add.s64 %rd97, %rd16, %rd77;
mad.lo.s64 %rd98, %rd97, 144, %rd33;
add.s64 %rd99, %rd15, %rd77;
mad.lo.s64 %rd100, %rd99, 144, %rd33;
add.s64 %rd101, %rd14, %rd77;
mad.lo.s64 %rd102, %rd101, 144, %rd33;
add.s64 %rd103, %rd13, %rd77;
mad.lo.s64 %rd104, %rd103, 144, %rd33;
add.s64 %rd105, %rd12, %rd77;
mad.lo.s64 %rd106, %rd105, 144, %rd33;
add.s64 %rd107, %rd11, %rd77;
mad.lo.s64 %rd108, %rd107, 144, %rd33;
add.s64 %rd109, %rd10, %rd77;
mad.lo.s64 %rd110, %rd109, 144, %rd33;
add.s64 %rd111, %rd9, %rd77;
mad.lo.s64 %rd112, %rd111, 144, %rd33;
add.s64 %rd113, %rd8, %rd77;
mad.lo.s64 %rd114, %rd113, 144, %rd33;
ld.global.nc.u32 %r810, [%rd82];
and.b32 %r811, %r810, 252645135;
st.shared.u32 [%r30], %r811;
shr.u32 %r812, %r810, 4;
and.b32 %r813, %r812, 252645135;
st.shared.u32 [%r30+32], %r813;
ld.global.nc.u32 %r814, [%rd114];
and.b32 %r815, %r814, 252645135;
st.shared.u32 [%r30+2432], %r815;
shr.u32 %r816, %r814, 4;
and.b32 %r817, %r816, 252645135;
st.shared.u32 [%r30+2464], %r817;
ld.global.nc.u32 %r818, [%rd112];
and.b32 %r819, %r818, 252645135;
st.shared.u32 [%r30+4864], %r819;
shr.u32 %r820, %r818, 4;
and.b32 %r821, %r820, 252645135;
st.shared.u32 [%r30+4896], %r821;
ld.global.nc.u32 %r822, [%rd110];
and.b32 %r823, %r822, 252645135;
st.shared.u32 [%r30+7296], %r823;
shr.u32 %r824, %r822, 4;
and.b32 %r825, %r824, 252645135;
st.shared.u32 [%r30+7328], %r825;
ld.global.nc.u32 %r826, [%rd108];
and.b32 %r827, %r826, 252645135;
st.shared.u32 [%r30+9728], %r827;
shr.u32 %r828, %r826, 4;
and.b32 %r829, %r828, 252645135;
st.shared.u32 [%r30+9760], %r829;
ld.global.nc.u32 %r830, [%rd106];
and.b32 %r831, %r830, 252645135;
st.shared.u32 [%r30+12160], %r831;
shr.u32 %r832, %r830, 4;
and.b32 %r833, %r832, 252645135;
st.shared.u32 [%r30+12192], %r833;
ld.global.nc.u32 %r834, [%rd104];
and.b32 %r835, %r834, 252645135;
st.shared.u32 [%r30+14592], %r835;
shr.u32 %r836, %r834, 4;
and.b32 %r837, %r836, 252645135;
st.shared.u32 [%r30+14624], %r837;
ld.global.nc.u32 %r838, [%rd102];
and.b32 %r839, %r838, 252645135;
st.shared.u32 [%r30+17024], %r839;
shr.u32 %r840, %r838, 4;
and.b32 %r841, %r840, 252645135;
st.shared.u32 [%r30+17056], %r841;
ld.global.nc.u32 %r842, [%rd100];
and.b32 %r843, %r842, 252645135;
st.shared.u32 [%r30+19456], %r843;
shr.u32 %r844, %r842, 4;
and.b32 %r845, %r844, 252645135;
st.shared.u32 [%r30+19488], %r845;
ld.global.nc.u32 %r846, [%rd98];
and.b32 %r847, %r846, 252645135;
st.shared.u32 [%r30+21888], %r847;
shr.u32 %r848, %r846, 4;
and.b32 %r849, %r848, 252645135;
st.shared.u32 [%r30+21920], %r849;
ld.global.nc.u32 %r850, [%rd96];
and.b32 %r851, %r850, 252645135;
st.shared.u32 [%r30+24320], %r851;
shr.u32 %r852, %r850, 4;
and.b32 %r853, %r852, 252645135;
st.shared.u32 [%r30+24352], %r853;
ld.global.nc.u32 %r854, [%rd94];
and.b32 %r855, %r854, 252645135;
st.shared.u32 [%r30+26752], %r855;
shr.u32 %r856, %r854, 4;
and.b32 %r857, %r856, 252645135;
st.shared.u32 [%r30+26784], %r857;
ld.global.nc.u32 %r858, [%rd92];
and.b32 %r859, %r858, 252645135;
st.shared.u32 [%r30+29184], %r859;
shr.u32 %r860, %r858, 4;
and.b32 %r861, %r860, 252645135;
st.shared.u32 [%r30+29216], %r861;
ld.global.nc.u32 %r862, [%rd90];
and.b32 %r863, %r862, 252645135;
st.shared.u32 [%r30+31616], %r863;
shr.u32 %r864, %r862, 4;
and.b32 %r865, %r864, 252645135;
st.shared.u32 [%r30+31648], %r865;
ld.global.nc.u32 %r866, [%rd88];
and.b32 %r867, %r866, 252645135;
st.shared.u32 [%r30+34048], %r867;
shr.u32 %r868, %r866, 4;
and.b32 %r869, %r868, 252645135;
st.shared.u32 [%r30+34080], %r869;
ld.global.nc.u32 %r870, [%rd86];
and.b32 %r871, %r870, 252645135;
st.shared.u32 [%r30+36480], %r871;
shr.u32 %r872, %r870, 4;
and.b32 %r873, %r872, 252645135;
st.shared.u32 [%r30+36512], %r873;
ld.global.nc.u32 %r874, [%rd80];
and.b32 %r875, %r874, 252645135;
ld.global.nc.u32 %r876, [%rd84];
shr.s32 %r877, %r876, %r27;
and.b32 %r878, %r877, 808464432;
or.b32 %r879, %r878, %r875;
shr.u32 %r880, %r879, 8;
shr.u32 %r881, %r879, 16;
shr.u32 %r165, %r879, 24;
ld.global.nc.u32 %r882, [%rd83];
shr.s32 %r883, %r882, %r28;
and.b32 %r884, %r883, 252645135;
ld.global.nc.u32 %r885, [%rd84+4];
shr.s32 %r886, %r885, %r27;
and.b32 %r887, %r886, 808464432;
or.b32 %r888, %r887, %r884;
shr.u32 %r889, %r888, 8;
shr.u32 %r890, %r888, 16;
shr.u32 %r166, %r888, 24;
ld.global.nc.u32 %r148, [%rd84+-4];
{mul.f16x2 %r147,%r148,%r29;
}
and.b32 %r150, %r879, 63;
cvt.rn.f16.s32 %rs3, %r150;
and.b32 %r151, %r888, 63;
cvt.rn.f16.s32 %rs4, %r151;
mov.b32 %r154, {%rs3, %rs4};
{mul.f16x2 %r152,%r147,%r154;
}
and.b32 %r155, %r880, 63;
cvt.rn.f16.s32 %rs5, %r155;
and.b32 %r156, %r889, 63;
cvt.rn.f16.s32 %rs6, %r156;
mov.b32 %r159, {%rs5, %rs6};
{mul.f16x2 %r157,%r147,%r159;
}
and.b32 %r160, %r881, 63;
cvt.rn.f16.s32 %rs7, %r160;
and.b32 %r161, %r890, 63;
cvt.rn.f16.s32 %rs8, %r161;
mov.b32 %r164, {%rs7, %rs8};
{mul.f16x2 %r162,%r147,%r164;
}
cvt.rn.f16.s32 %rs9, %r165;
cvt.rn.f16.s32 %rs10, %r166;
mov.b32 %r169, {%rs9, %rs10};
{mul.f16x2 %r167,%r147,%r169;
}
st.shared.v4.u32 [%r31], {%r152, %r157, %r162, %r167};
cvt.s64.s32 %rd115, %r943;
add.s64 %rd116, %rd23, %rd115;
shl.b64 %rd117, %rd116, 2;
add.s64 %rd118, %rd5, %rd117;
ld.global.nc.u32 %r891, [%rd118];
st.shared.u32 [%r32], %r891;
ld.global.nc.u32 %r892, [%rd118+1024];
st.shared.u32 [%r32+1024], %r892;
ld.global.nc.u32 %r893, [%rd118+2048];
st.shared.u32 [%r32+2048], %r893;
ld.global.nc.u32 %r894, [%rd118+3072];
st.shared.u32 [%r32+3072], %r894;
ld.global.nc.u32 %r895, [%rd118+4096];
st.shared.u32 [%r32+4096], %r895;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r170, %r171, %r172, %r173}, [%rd24];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r174, %r175, %r176, %r177}, [%rd25];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r178, %r179, %r180, %r181}, [%rd26];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r182, %r183, %r184, %r185}, [%rd27];
ld.shared.v4.u32 {%r187, %r189, %r191, %r193}, [%r33];
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f54, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f56, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f58, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f60, high;}
ld.shared.v4.u32 {%r195, %r197, %r199, %r201}, [%r33+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f62, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f64, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f66, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f68, high;}
ld.shared.u32 %r214, [%r34];
ld.shared.u32 %r215, [%r34+16];
ld.shared.v4.u32 {%r203, %r221, %r239, %r257}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f70, high;}
ld.shared.v4.u32 {%r205, %r223, %r241, %r259}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f72, high;}
mov.b32 %r796, 0;
mov.u32 %r206, %r796;
mov.u32 %r207, %r796;
mov.u32 %r208, %r796;
mov.u32 %r209, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r206, %r207, %r208, %r209}, {%r170, %r171, %r172, %r173}, {%r214, %r215}, {%r206, %r207, %r208, %r209};
mul.ftz.f32 %f213, %f53, %f69;
cvt.rn.f32.s32 %f214, %r206;
fma.rn.ftz.f32 %f215, %f213, %f214, %f740;
fma.rn.ftz.f32 %f216, %f54, %f70, %f215;
mul.ftz.f32 %f217, %f53, %f71;
cvt.rn.f32.s32 %f218, %r207;
fma.rn.ftz.f32 %f219, %f217, %f218, %f739;
fma.rn.ftz.f32 %f220, %f54, %f72, %f219;
mul.ftz.f32 %f221, %f61, %f69;
cvt.rn.f32.s32 %f222, %r208;
fma.rn.ftz.f32 %f223, %f221, %f222, %f738;
fma.rn.ftz.f32 %f224, %f62, %f70, %f223;
mul.ftz.f32 %f225, %f61, %f71;
cvt.rn.f32.s32 %f226, %r209;
fma.rn.ftz.f32 %f227, %f225, %f226, %f737;
fma.rn.ftz.f32 %f228, %f62, %f72, %f227;
ld.shared.u32 %r232, [%r34+32];
ld.shared.u32 %r233, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f74, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f76, high;}
mov.u32 %r224, %r796;
mov.u32 %r225, %r796;
mov.u32 %r226, %r796;
mov.u32 %r227, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r224, %r225, %r226, %r227}, {%r174, %r175, %r176, %r177}, {%r232, %r233}, {%r224, %r225, %r226, %r227};
mul.ftz.f32 %f229, %f55, %f73;
cvt.rn.f32.s32 %f230, %r224;
fma.rn.ftz.f32 %f231, %f229, %f230, %f216;
fma.rn.ftz.f32 %f232, %f56, %f74, %f231;
mul.ftz.f32 %f233, %f55, %f75;
cvt.rn.f32.s32 %f234, %r225;
fma.rn.ftz.f32 %f235, %f233, %f234, %f220;
fma.rn.ftz.f32 %f236, %f56, %f76, %f235;
mul.ftz.f32 %f237, %f63, %f73;
cvt.rn.f32.s32 %f238, %r226;
fma.rn.ftz.f32 %f239, %f237, %f238, %f224;
fma.rn.ftz.f32 %f240, %f64, %f74, %f239;
mul.ftz.f32 %f241, %f63, %f75;
cvt.rn.f32.s32 %f242, %r227;
fma.rn.ftz.f32 %f243, %f241, %f242, %f228;
fma.rn.ftz.f32 %f244, %f64, %f76, %f243;
ld.shared.u32 %r250, [%r34+64];
ld.shared.u32 %r251, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f78, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f80, high;}
mov.u32 %r242, %r796;
mov.u32 %r243, %r796;
mov.u32 %r244, %r796;
mov.u32 %r245, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r242, %r243, %r244, %r245}, {%r178, %r179, %r180, %r181}, {%r250, %r251}, {%r242, %r243, %r244, %r245};
mul.ftz.f32 %f245, %f57, %f77;
cvt.rn.f32.s32 %f246, %r242;
fma.rn.ftz.f32 %f247, %f245, %f246, %f232;
fma.rn.ftz.f32 %f248, %f58, %f78, %f247;
mul.ftz.f32 %f249, %f57, %f79;
cvt.rn.f32.s32 %f250, %r243;
fma.rn.ftz.f32 %f251, %f249, %f250, %f236;
fma.rn.ftz.f32 %f252, %f58, %f80, %f251;
mul.ftz.f32 %f253, %f65, %f77;
cvt.rn.f32.s32 %f254, %r244;
fma.rn.ftz.f32 %f255, %f253, %f254, %f240;
fma.rn.ftz.f32 %f256, %f66, %f78, %f255;
mul.ftz.f32 %f257, %f65, %f79;
cvt.rn.f32.s32 %f258, %r245;
fma.rn.ftz.f32 %f259, %f257, %f258, %f244;
fma.rn.ftz.f32 %f260, %f66, %f80, %f259;
ld.shared.u32 %r268, [%r34+96];
ld.shared.u32 %r269, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f82, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f84, high;}
mov.u32 %r260, %r796;
mov.u32 %r261, %r796;
mov.u32 %r262, %r796;
mov.u32 %r263, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r260, %r261, %r262, %r263}, {%r182, %r183, %r184, %r185}, {%r268, %r269}, {%r260, %r261, %r262, %r263};
mul.ftz.f32 %f261, %f59, %f81;
cvt.rn.f32.s32 %f262, %r260;
fma.rn.ftz.f32 %f263, %f261, %f262, %f248;
fma.rn.ftz.f32 %f264, %f60, %f82, %f263;
mul.ftz.f32 %f265, %f59, %f83;
cvt.rn.f32.s32 %f266, %r261;
fma.rn.ftz.f32 %f267, %f265, %f266, %f252;
fma.rn.ftz.f32 %f268, %f60, %f84, %f267;
mul.ftz.f32 %f269, %f67, %f81;
cvt.rn.f32.s32 %f270, %r262;
fma.rn.ftz.f32 %f271, %f269, %f270, %f256;
fma.rn.ftz.f32 %f272, %f68, %f82, %f271;
mul.ftz.f32 %f273, %f67, %f83;
cvt.rn.f32.s32 %f274, %r263;
fma.rn.ftz.f32 %f275, %f273, %f274, %f260;
fma.rn.ftz.f32 %f276, %f68, %f84, %f275;
ld.shared.u32 %r286, [%r34+1152];
ld.shared.u32 %r287, [%r34+1168];
ld.shared.v4.u32 {%r275, %r293, %r311, %r329}, [%r35+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f86, high;}
ld.shared.v4.u32 {%r277, %r295, %r313, %r331}, [%r35+1296];
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f87, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f88, high;}
mov.u32 %r278, %r796;
mov.u32 %r279, %r796;
mov.u32 %r280, %r796;
mov.u32 %r281, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r278, %r279, %r280, %r281}, {%r170, %r171, %r172, %r173}, {%r286, %r287}, {%r278, %r279, %r280, %r281};
mul.ftz.f32 %f277, %f53, %f85;
cvt.rn.f32.s32 %f278, %r278;
fma.rn.ftz.f32 %f279, %f277, %f278, %f736;
fma.rn.ftz.f32 %f280, %f54, %f86, %f279;
mul.ftz.f32 %f281, %f53, %f87;
cvt.rn.f32.s32 %f282, %r279;
fma.rn.ftz.f32 %f283, %f281, %f282, %f735;
fma.rn.ftz.f32 %f284, %f54, %f88, %f283;
mul.ftz.f32 %f285, %f61, %f85;
cvt.rn.f32.s32 %f286, %r280;
fma.rn.ftz.f32 %f287, %f285, %f286, %f734;
fma.rn.ftz.f32 %f288, %f62, %f86, %f287;
mul.ftz.f32 %f289, %f61, %f87;
cvt.rn.f32.s32 %f290, %r281;
fma.rn.ftz.f32 %f291, %f289, %f290, %f733;
fma.rn.ftz.f32 %f292, %f62, %f88, %f291;
ld.shared.u32 %r304, [%r34+1184];
ld.shared.u32 %r305, [%r34+1200];
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f89, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f90, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f91, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f92, high;}
mov.u32 %r296, %r796;
mov.u32 %r297, %r796;
mov.u32 %r298, %r796;
mov.u32 %r299, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r296, %r297, %r298, %r299}, {%r174, %r175, %r176, %r177}, {%r304, %r305}, {%r296, %r297, %r298, %r299};
mul.ftz.f32 %f293, %f55, %f89;
cvt.rn.f32.s32 %f294, %r296;
fma.rn.ftz.f32 %f295, %f293, %f294, %f280;
fma.rn.ftz.f32 %f296, %f56, %f90, %f295;
mul.ftz.f32 %f297, %f55, %f91;
cvt.rn.f32.s32 %f298, %r297;
fma.rn.ftz.f32 %f299, %f297, %f298, %f284;
fma.rn.ftz.f32 %f300, %f56, %f92, %f299;
mul.ftz.f32 %f301, %f63, %f89;
cvt.rn.f32.s32 %f302, %r298;
fma.rn.ftz.f32 %f303, %f301, %f302, %f288;
fma.rn.ftz.f32 %f304, %f64, %f90, %f303;
mul.ftz.f32 %f305, %f63, %f91;
cvt.rn.f32.s32 %f306, %r299;
fma.rn.ftz.f32 %f307, %f305, %f306, %f292;
fma.rn.ftz.f32 %f308, %f64, %f92, %f307;
ld.shared.u32 %r322, [%r34+1216];
ld.shared.u32 %r323, [%r34+1232];
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f93, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f94, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f95, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f96, high;}
mov.u32 %r314, %r796;
mov.u32 %r315, %r796;
mov.u32 %r316, %r796;
mov.u32 %r317, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r314, %r315, %r316, %r317}, {%r178, %r179, %r180, %r181}, {%r322, %r323}, {%r314, %r315, %r316, %r317};
mul.ftz.f32 %f309, %f57, %f93;
cvt.rn.f32.s32 %f310, %r314;
fma.rn.ftz.f32 %f311, %f309, %f310, %f296;
fma.rn.ftz.f32 %f312, %f58, %f94, %f311;
mul.ftz.f32 %f313, %f57, %f95;
cvt.rn.f32.s32 %f314, %r315;
fma.rn.ftz.f32 %f315, %f313, %f314, %f300;
fma.rn.ftz.f32 %f316, %f58, %f96, %f315;
mul.ftz.f32 %f317, %f65, %f93;
cvt.rn.f32.s32 %f318, %r316;
fma.rn.ftz.f32 %f319, %f317, %f318, %f304;
fma.rn.ftz.f32 %f320, %f66, %f94, %f319;
mul.ftz.f32 %f321, %f65, %f95;
cvt.rn.f32.s32 %f322, %r317;
fma.rn.ftz.f32 %f323, %f321, %f322, %f308;
fma.rn.ftz.f32 %f324, %f66, %f96, %f323;
ld.shared.u32 %r340, [%r34+1248];
ld.shared.u32 %r341, [%r34+1264];
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f97, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f98, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f99, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f100, high;}
mov.u32 %r332, %r796;
mov.u32 %r333, %r796;
mov.u32 %r334, %r796;
mov.u32 %r335, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r332, %r333, %r334, %r335}, {%r182, %r183, %r184, %r185}, {%r340, %r341}, {%r332, %r333, %r334, %r335};
mul.ftz.f32 %f325, %f59, %f97;
cvt.rn.f32.s32 %f326, %r332;
fma.rn.ftz.f32 %f327, %f325, %f326, %f312;
fma.rn.ftz.f32 %f328, %f60, %f98, %f327;
mul.ftz.f32 %f329, %f59, %f99;
cvt.rn.f32.s32 %f330, %r333;
fma.rn.ftz.f32 %f331, %f329, %f330, %f316;
fma.rn.ftz.f32 %f332, %f60, %f100, %f331;
mul.ftz.f32 %f333, %f67, %f97;
cvt.rn.f32.s32 %f334, %r334;
fma.rn.ftz.f32 %f335, %f333, %f334, %f320;
fma.rn.ftz.f32 %f336, %f68, %f98, %f335;
mul.ftz.f32 %f337, %f67, %f99;
cvt.rn.f32.s32 %f338, %r335;
fma.rn.ftz.f32 %f339, %f337, %f338, %f324;
fma.rn.ftz.f32 %f340, %f68, %f100, %f339;
ld.shared.u32 %r358, [%r34+2304];
ld.shared.u32 %r359, [%r34+2320];
ld.shared.v4.u32 {%r347, %r365, %r383, %r401}, [%r35+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r347;
cvt.f32.f16 %f101, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r347;
cvt.f32.f16 %f102, high;}
ld.shared.v4.u32 {%r349, %r367, %r385, %r403}, [%r35+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r349;
cvt.f32.f16 %f103, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r349;
cvt.f32.f16 %f104, high;}
mov.u32 %r350, %r796;
mov.u32 %r351, %r796;
mov.u32 %r352, %r796;
mov.u32 %r353, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r350, %r351, %r352, %r353}, {%r170, %r171, %r172, %r173}, {%r358, %r359}, {%r350, %r351, %r352, %r353};
mul.ftz.f32 %f341, %f53, %f101;
cvt.rn.f32.s32 %f342, %r350;
fma.rn.ftz.f32 %f343, %f341, %f342, %f732;
fma.rn.ftz.f32 %f344, %f54, %f102, %f343;
mul.ftz.f32 %f345, %f53, %f103;
cvt.rn.f32.s32 %f346, %r351;
fma.rn.ftz.f32 %f347, %f345, %f346, %f731;
fma.rn.ftz.f32 %f348, %f54, %f104, %f347;
mul.ftz.f32 %f349, %f61, %f101;
cvt.rn.f32.s32 %f350, %r352;
fma.rn.ftz.f32 %f351, %f349, %f350, %f730;
fma.rn.ftz.f32 %f352, %f62, %f102, %f351;
mul.ftz.f32 %f353, %f61, %f103;
cvt.rn.f32.s32 %f354, %r353;
fma.rn.ftz.f32 %f355, %f353, %f354, %f729;
fma.rn.ftz.f32 %f356, %f62, %f104, %f355;
ld.shared.u32 %r376, [%r34+2336];
ld.shared.u32 %r377, [%r34+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f105, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f106, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f107, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f108, high;}
mov.u32 %r368, %r796;
mov.u32 %r369, %r796;
mov.u32 %r370, %r796;
mov.u32 %r371, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r368, %r369, %r370, %r371}, {%r174, %r175, %r176, %r177}, {%r376, %r377}, {%r368, %r369, %r370, %r371};
mul.ftz.f32 %f357, %f55, %f105;
cvt.rn.f32.s32 %f358, %r368;
fma.rn.ftz.f32 %f359, %f357, %f358, %f344;
fma.rn.ftz.f32 %f360, %f56, %f106, %f359;
mul.ftz.f32 %f361, %f55, %f107;
cvt.rn.f32.s32 %f362, %r369;
fma.rn.ftz.f32 %f363, %f361, %f362, %f348;
fma.rn.ftz.f32 %f364, %f56, %f108, %f363;
mul.ftz.f32 %f365, %f63, %f105;
cvt.rn.f32.s32 %f366, %r370;
fma.rn.ftz.f32 %f367, %f365, %f366, %f352;
fma.rn.ftz.f32 %f368, %f64, %f106, %f367;
mul.ftz.f32 %f369, %f63, %f107;
cvt.rn.f32.s32 %f370, %r371;
fma.rn.ftz.f32 %f371, %f369, %f370, %f356;
fma.rn.ftz.f32 %f372, %f64, %f108, %f371;
ld.shared.u32 %r394, [%r34+2368];
ld.shared.u32 %r395, [%r34+2384];
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f109, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f110, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f111, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f112, high;}
mov.u32 %r386, %r796;
mov.u32 %r387, %r796;
mov.u32 %r388, %r796;
mov.u32 %r389, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r386, %r387, %r388, %r389}, {%r178, %r179, %r180, %r181}, {%r394, %r395}, {%r386, %r387, %r388, %r389};
mul.ftz.f32 %f373, %f57, %f109;
cvt.rn.f32.s32 %f374, %r386;
fma.rn.ftz.f32 %f375, %f373, %f374, %f360;
fma.rn.ftz.f32 %f376, %f58, %f110, %f375;
mul.ftz.f32 %f377, %f57, %f111;
cvt.rn.f32.s32 %f378, %r387;
fma.rn.ftz.f32 %f379, %f377, %f378, %f364;
fma.rn.ftz.f32 %f380, %f58, %f112, %f379;
mul.ftz.f32 %f381, %f65, %f109;
cvt.rn.f32.s32 %f382, %r388;
fma.rn.ftz.f32 %f383, %f381, %f382, %f368;
fma.rn.ftz.f32 %f384, %f66, %f110, %f383;
mul.ftz.f32 %f385, %f65, %f111;
cvt.rn.f32.s32 %f386, %r389;
fma.rn.ftz.f32 %f387, %f385, %f386, %f372;
fma.rn.ftz.f32 %f388, %f66, %f112, %f387;
ld.shared.u32 %r412, [%r34+2400];
ld.shared.u32 %r413, [%r34+2416];
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f113, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f114, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f115, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f116, high;}
mov.u32 %r404, %r796;
mov.u32 %r405, %r796;
mov.u32 %r406, %r796;
mov.u32 %r407, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r404, %r405, %r406, %r407}, {%r182, %r183, %r184, %r185}, {%r412, %r413}, {%r404, %r405, %r406, %r407};
mul.ftz.f32 %f389, %f59, %f113;
cvt.rn.f32.s32 %f390, %r404;
fma.rn.ftz.f32 %f391, %f389, %f390, %f376;
fma.rn.ftz.f32 %f392, %f60, %f114, %f391;
mul.ftz.f32 %f393, %f59, %f115;
cvt.rn.f32.s32 %f394, %r405;
fma.rn.ftz.f32 %f395, %f393, %f394, %f380;
fma.rn.ftz.f32 %f396, %f60, %f116, %f395;
mul.ftz.f32 %f397, %f67, %f113;
cvt.rn.f32.s32 %f398, %r406;
fma.rn.ftz.f32 %f399, %f397, %f398, %f384;
fma.rn.ftz.f32 %f400, %f68, %f114, %f399;
mul.ftz.f32 %f401, %f67, %f115;
cvt.rn.f32.s32 %f402, %r407;
fma.rn.ftz.f32 %f403, %f401, %f402, %f388;
fma.rn.ftz.f32 %f404, %f68, %f116, %f403;
ld.shared.u32 %r430, [%r34+3456];
ld.shared.u32 %r431, [%r34+3472];
ld.shared.v4.u32 {%r419, %r437, %r455, %r473}, [%r35+3456];
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f117, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f118, high;}
ld.shared.v4.u32 {%r421, %r439, %r457, %r475}, [%r35+3600];
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f119, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f120, high;}
mov.u32 %r422, %r796;
mov.u32 %r423, %r796;
mov.u32 %r424, %r796;
mov.u32 %r425, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r422, %r423, %r424, %r425}, {%r170, %r171, %r172, %r173}, {%r430, %r431}, {%r422, %r423, %r424, %r425};
mul.ftz.f32 %f405, %f53, %f117;
cvt.rn.f32.s32 %f406, %r422;
fma.rn.ftz.f32 %f407, %f405, %f406, %f728;
fma.rn.ftz.f32 %f408, %f54, %f118, %f407;
mul.ftz.f32 %f409, %f53, %f119;
cvt.rn.f32.s32 %f410, %r423;
fma.rn.ftz.f32 %f411, %f409, %f410, %f727;
fma.rn.ftz.f32 %f412, %f54, %f120, %f411;
mul.ftz.f32 %f413, %f61, %f117;
cvt.rn.f32.s32 %f414, %r424;
fma.rn.ftz.f32 %f415, %f413, %f414, %f726;
fma.rn.ftz.f32 %f416, %f62, %f118, %f415;
mul.ftz.f32 %f417, %f61, %f119;
cvt.rn.f32.s32 %f418, %r425;
fma.rn.ftz.f32 %f419, %f417, %f418, %f725;
fma.rn.ftz.f32 %f420, %f62, %f120, %f419;
ld.shared.u32 %r448, [%r34+3488];
ld.shared.u32 %r449, [%r34+3504];
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f121, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f122, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f123, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f124, high;}
mov.u32 %r440, %r796;
mov.u32 %r441, %r796;
mov.u32 %r442, %r796;
mov.u32 %r443, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r440, %r441, %r442, %r443}, {%r174, %r175, %r176, %r177}, {%r448, %r449}, {%r440, %r441, %r442, %r443};
mul.ftz.f32 %f421, %f55, %f121;
cvt.rn.f32.s32 %f422, %r440;
fma.rn.ftz.f32 %f423, %f421, %f422, %f408;
fma.rn.ftz.f32 %f424, %f56, %f122, %f423;
mul.ftz.f32 %f425, %f55, %f123;
cvt.rn.f32.s32 %f426, %r441;
fma.rn.ftz.f32 %f427, %f425, %f426, %f412;
fma.rn.ftz.f32 %f428, %f56, %f124, %f427;
mul.ftz.f32 %f429, %f63, %f121;
cvt.rn.f32.s32 %f430, %r442;
fma.rn.ftz.f32 %f431, %f429, %f430, %f416;
fma.rn.ftz.f32 %f432, %f64, %f122, %f431;
mul.ftz.f32 %f433, %f63, %f123;
cvt.rn.f32.s32 %f434, %r443;
fma.rn.ftz.f32 %f435, %f433, %f434, %f420;
fma.rn.ftz.f32 %f436, %f64, %f124, %f435;
ld.shared.u32 %r466, [%r34+3520];
ld.shared.u32 %r467, [%r34+3536];
{.reg .f16 low,high;
mov.b32 {low,high},%r455;
cvt.f32.f16 %f125, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r455;
cvt.f32.f16 %f126, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r457;
cvt.f32.f16 %f127, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r457;
cvt.f32.f16 %f128, high;}
mov.u32 %r458, %r796;
mov.u32 %r459, %r796;
mov.u32 %r460, %r796;
mov.u32 %r461, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r458, %r459, %r460, %r461}, {%r178, %r179, %r180, %r181}, {%r466, %r467}, {%r458, %r459, %r460, %r461};
mul.ftz.f32 %f437, %f57, %f125;
cvt.rn.f32.s32 %f438, %r458;
fma.rn.ftz.f32 %f439, %f437, %f438, %f424;
fma.rn.ftz.f32 %f440, %f58, %f126, %f439;
mul.ftz.f32 %f441, %f57, %f127;
cvt.rn.f32.s32 %f442, %r459;
fma.rn.ftz.f32 %f443, %f441, %f442, %f428;
fma.rn.ftz.f32 %f444, %f58, %f128, %f443;
mul.ftz.f32 %f445, %f65, %f125;
cvt.rn.f32.s32 %f446, %r460;
fma.rn.ftz.f32 %f447, %f445, %f446, %f432;
fma.rn.ftz.f32 %f448, %f66, %f126, %f447;
mul.ftz.f32 %f449, %f65, %f127;
cvt.rn.f32.s32 %f450, %r461;
fma.rn.ftz.f32 %f451, %f449, %f450, %f436;
fma.rn.ftz.f32 %f452, %f66, %f128, %f451;
ld.shared.u32 %r484, [%r34+3552];
ld.shared.u32 %r485, [%r34+3568];
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f129, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f130, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f131, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f132, high;}
mov.u32 %r476, %r796;
mov.u32 %r477, %r796;
mov.u32 %r478, %r796;
mov.u32 %r479, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r476, %r477, %r478, %r479}, {%r182, %r183, %r184, %r185}, {%r484, %r485}, {%r476, %r477, %r478, %r479};
mul.ftz.f32 %f453, %f59, %f129;
cvt.rn.f32.s32 %f454, %r476;
fma.rn.ftz.f32 %f455, %f453, %f454, %f440;
fma.rn.ftz.f32 %f456, %f60, %f130, %f455;
mul.ftz.f32 %f457, %f59, %f131;
cvt.rn.f32.s32 %f458, %r477;
fma.rn.ftz.f32 %f459, %f457, %f458, %f444;
fma.rn.ftz.f32 %f460, %f60, %f132, %f459;
mul.ftz.f32 %f461, %f67, %f129;
cvt.rn.f32.s32 %f462, %r478;
fma.rn.ftz.f32 %f463, %f461, %f462, %f448;
fma.rn.ftz.f32 %f464, %f68, %f130, %f463;
mul.ftz.f32 %f465, %f67, %f131;
cvt.rn.f32.s32 %f466, %r479;
fma.rn.ftz.f32 %f467, %f465, %f466, %f452;
fma.rn.ftz.f32 %f468, %f68, %f132, %f467;
bar.sync 0;
cvt.s64.s32 %rd119, %r945;
add.s64 %rd120, %rd23, %rd119;
shl.b64 %rd121, %rd120, 2;
add.s64 %rd122, %rd5, %rd121;
ld.global.nc.u32 %r896, [%rd122];
st.shared.u32 [%r32], %r896;
ld.global.nc.u32 %r897, [%rd122+1024];
st.shared.u32 [%r32+1024], %r897;
ld.global.nc.u32 %r898, [%rd122+2048];
st.shared.u32 [%r32+2048], %r898;
ld.global.nc.u32 %r899, [%rd122+3072];
st.shared.u32 [%r32+3072], %r899;
ld.global.nc.u32 %r900, [%rd122+4096];
st.shared.u32 [%r32+4096], %r900;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r490, %r491, %r492, %r493}, [%rd28];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r494, %r495, %r496, %r497}, [%rd29];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r498, %r499, %r500, %r501}, [%rd30];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r502, %r503, %r504, %r505}, [%rd31];
ld.shared.v4.u32 {%r507, %r509, %r511, %r513}, [%r33+16];
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f133, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f134, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r509;
cvt.f32.f16 %f135, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r509;
cvt.f32.f16 %f136, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r511;
cvt.f32.f16 %f137, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r511;
cvt.f32.f16 %f138, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f139, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f140, high;}
ld.shared.v4.u32 {%r515, %r517, %r519, %r521}, [%r33+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
cvt.f32.f16 %f141, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
)PTX"
R"PTX(cvt.f32.f16 %f142, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r517;
cvt.f32.f16 %f143, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r517;
cvt.f32.f16 %f144, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r519;
cvt.f32.f16 %f145, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r519;
cvt.f32.f16 %f146, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r521;
cvt.f32.f16 %f147, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r521;
cvt.f32.f16 %f148, high;}
ld.shared.u32 %r534, [%r34];
ld.shared.u32 %r535, [%r34+16];
ld.shared.v4.u32 {%r523, %r541, %r559, %r577}, [%r35];
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f149, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f150, high;}
ld.shared.v4.u32 {%r525, %r543, %r561, %r579}, [%r35+144];
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f151, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f152, high;}
mov.u32 %r526, %r796;
mov.u32 %r527, %r796;
mov.u32 %r528, %r796;
mov.u32 %r529, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r526, %r527, %r528, %r529}, {%r490, %r491, %r492, %r493}, {%r534, %r535}, {%r526, %r527, %r528, %r529};
mul.ftz.f32 %f469, %f133, %f149;
cvt.rn.f32.s32 %f470, %r526;
fma.rn.ftz.f32 %f471, %f469, %f470, %f264;
fma.rn.ftz.f32 %f472, %f134, %f150, %f471;
mul.ftz.f32 %f473, %f133, %f151;
cvt.rn.f32.s32 %f474, %r527;
fma.rn.ftz.f32 %f475, %f473, %f474, %f268;
fma.rn.ftz.f32 %f476, %f134, %f152, %f475;
mul.ftz.f32 %f477, %f141, %f149;
cvt.rn.f32.s32 %f478, %r528;
fma.rn.ftz.f32 %f479, %f477, %f478, %f272;
fma.rn.ftz.f32 %f480, %f142, %f150, %f479;
mul.ftz.f32 %f481, %f141, %f151;
cvt.rn.f32.s32 %f482, %r529;
fma.rn.ftz.f32 %f483, %f481, %f482, %f276;
fma.rn.ftz.f32 %f484, %f142, %f152, %f483;
ld.shared.u32 %r552, [%r34+32];
ld.shared.u32 %r553, [%r34+48];
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f153, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f154, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f155, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f156, high;}
mov.u32 %r544, %r796;
mov.u32 %r545, %r796;
mov.u32 %r546, %r796;
mov.u32 %r547, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r544, %r545, %r546, %r547}, {%r494, %r495, %r496, %r497}, {%r552, %r553}, {%r544, %r545, %r546, %r547};
mul.ftz.f32 %f485, %f135, %f153;
cvt.rn.f32.s32 %f486, %r544;
fma.rn.ftz.f32 %f487, %f485, %f486, %f472;
fma.rn.ftz.f32 %f488, %f136, %f154, %f487;
mul.ftz.f32 %f489, %f135, %f155;
cvt.rn.f32.s32 %f490, %r545;
fma.rn.ftz.f32 %f491, %f489, %f490, %f476;
fma.rn.ftz.f32 %f492, %f136, %f156, %f491;
mul.ftz.f32 %f493, %f143, %f153;
cvt.rn.f32.s32 %f494, %r546;
fma.rn.ftz.f32 %f495, %f493, %f494, %f480;
fma.rn.ftz.f32 %f496, %f144, %f154, %f495;
mul.ftz.f32 %f497, %f143, %f155;
cvt.rn.f32.s32 %f498, %r547;
fma.rn.ftz.f32 %f499, %f497, %f498, %f484;
fma.rn.ftz.f32 %f500, %f144, %f156, %f499;
ld.shared.u32 %r570, [%r34+64];
ld.shared.u32 %r571, [%r34+80];
{.reg .f16 low,high;
mov.b32 {low,high},%r559;
cvt.f32.f16 %f157, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r559;
cvt.f32.f16 %f158, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r561;
cvt.f32.f16 %f159, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r561;
cvt.f32.f16 %f160, high;}
mov.u32 %r562, %r796;
mov.u32 %r563, %r796;
mov.u32 %r564, %r796;
mov.u32 %r565, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r562, %r563, %r564, %r565}, {%r498, %r499, %r500, %r501}, {%r570, %r571}, {%r562, %r563, %r564, %r565};
mul.ftz.f32 %f501, %f137, %f157;
cvt.rn.f32.s32 %f502, %r562;
fma.rn.ftz.f32 %f503, %f501, %f502, %f488;
fma.rn.ftz.f32 %f504, %f138, %f158, %f503;
mul.ftz.f32 %f505, %f137, %f159;
cvt.rn.f32.s32 %f506, %r563;
fma.rn.ftz.f32 %f507, %f505, %f506, %f492;
fma.rn.ftz.f32 %f508, %f138, %f160, %f507;
mul.ftz.f32 %f509, %f145, %f157;
cvt.rn.f32.s32 %f510, %r564;
fma.rn.ftz.f32 %f511, %f509, %f510, %f496;
fma.rn.ftz.f32 %f512, %f146, %f158, %f511;
mul.ftz.f32 %f513, %f145, %f159;
cvt.rn.f32.s32 %f514, %r565;
fma.rn.ftz.f32 %f515, %f513, %f514, %f500;
fma.rn.ftz.f32 %f516, %f146, %f160, %f515;
ld.shared.u32 %r588, [%r34+96];
ld.shared.u32 %r589, [%r34+112];
{.reg .f16 low,high;
mov.b32 {low,high},%r577;
cvt.f32.f16 %f161, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r577;
cvt.f32.f16 %f162, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r579;
cvt.f32.f16 %f163, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r579;
cvt.f32.f16 %f164, high;}
mov.u32 %r580, %r796;
mov.u32 %r581, %r796;
mov.u32 %r582, %r796;
mov.u32 %r583, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r580, %r581, %r582, %r583}, {%r502, %r503, %r504, %r505}, {%r588, %r589}, {%r580, %r581, %r582, %r583};
mul.ftz.f32 %f517, %f139, %f161;
cvt.rn.f32.s32 %f518, %r580;
fma.rn.ftz.f32 %f519, %f517, %f518, %f504;
fma.rn.ftz.f32 %f740, %f140, %f162, %f519;
mul.ftz.f32 %f520, %f139, %f163;
cvt.rn.f32.s32 %f521, %r581;
fma.rn.ftz.f32 %f522, %f520, %f521, %f508;
fma.rn.ftz.f32 %f739, %f140, %f164, %f522;
mul.ftz.f32 %f523, %f147, %f161;
cvt.rn.f32.s32 %f524, %r582;
fma.rn.ftz.f32 %f525, %f523, %f524, %f512;
fma.rn.ftz.f32 %f738, %f148, %f162, %f525;
mul.ftz.f32 %f526, %f147, %f163;
cvt.rn.f32.s32 %f527, %r583;
fma.rn.ftz.f32 %f528, %f526, %f527, %f516;
fma.rn.ftz.f32 %f737, %f148, %f164, %f528;
ld.shared.u32 %r606, [%r34+1152];
ld.shared.u32 %r607, [%r34+1168];
ld.shared.v4.u32 {%r595, %r613, %r631, %r649}, [%r35+1152];
{.reg .f16 low,high;
mov.b32 {low,high},%r595;
cvt.f32.f16 %f165, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r595;
cvt.f32.f16 %f166, high;}
ld.shared.v4.u32 {%r597, %r615, %r633, %r651}, [%r35+1296];
{.reg .f16 low,high;
mov.b32 {low,high},%r597;
cvt.f32.f16 %f167, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r597;
cvt.f32.f16 %f168, high;}
mov.u32 %r598, %r796;
mov.u32 %r599, %r796;
mov.u32 %r600, %r796;
mov.u32 %r601, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r598, %r599, %r600, %r601}, {%r490, %r491, %r492, %r493}, {%r606, %r607}, {%r598, %r599, %r600, %r601};
mul.ftz.f32 %f529, %f133, %f165;
cvt.rn.f32.s32 %f530, %r598;
fma.rn.ftz.f32 %f531, %f529, %f530, %f328;
fma.rn.ftz.f32 %f532, %f134, %f166, %f531;
mul.ftz.f32 %f533, %f133, %f167;
cvt.rn.f32.s32 %f534, %r599;
fma.rn.ftz.f32 %f535, %f533, %f534, %f332;
fma.rn.ftz.f32 %f536, %f134, %f168, %f535;
mul.ftz.f32 %f537, %f141, %f165;
cvt.rn.f32.s32 %f538, %r600;
fma.rn.ftz.f32 %f539, %f537, %f538, %f336;
fma.rn.ftz.f32 %f540, %f142, %f166, %f539;
mul.ftz.f32 %f541, %f141, %f167;
cvt.rn.f32.s32 %f542, %r601;
fma.rn.ftz.f32 %f543, %f541, %f542, %f340;
fma.rn.ftz.f32 %f544, %f142, %f168, %f543;
ld.shared.u32 %r624, [%r34+1184];
ld.shared.u32 %r625, [%r34+1200];
{.reg .f16 low,high;
mov.b32 {low,high},%r613;
cvt.f32.f16 %f169, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r613;
cvt.f32.f16 %f170, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r615;
cvt.f32.f16 %f171, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r615;
cvt.f32.f16 %f172, high;}
mov.u32 %r616, %r796;
mov.u32 %r617, %r796;
mov.u32 %r618, %r796;
mov.u32 %r619, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r616, %r617, %r618, %r619}, {%r494, %r495, %r496, %r497}, {%r624, %r625}, {%r616, %r617, %r618, %r619};
mul.ftz.f32 %f545, %f135, %f169;
cvt.rn.f32.s32 %f546, %r616;
fma.rn.ftz.f32 %f547, %f545, %f546, %f532;
fma.rn.ftz.f32 %f548, %f136, %f170, %f547;
mul.ftz.f32 %f549, %f135, %f171;
cvt.rn.f32.s32 %f550, %r617;
fma.rn.ftz.f32 %f551, %f549, %f550, %f536;
fma.rn.ftz.f32 %f552, %f136, %f172, %f551;
mul.ftz.f32 %f553, %f143, %f169;
cvt.rn.f32.s32 %f554, %r618;
fma.rn.ftz.f32 %f555, %f553, %f554, %f540;
fma.rn.ftz.f32 %f556, %f144, %f170, %f555;
mul.ftz.f32 %f557, %f143, %f171;
cvt.rn.f32.s32 %f558, %r619;
fma.rn.ftz.f32 %f559, %f557, %f558, %f544;
fma.rn.ftz.f32 %f560, %f144, %f172, %f559;
ld.shared.u32 %r642, [%r34+1216];
ld.shared.u32 %r643, [%r34+1232];
{.reg .f16 low,high;
mov.b32 {low,high},%r631;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r631;
cvt.f32.f16 %f174, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r633;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r633;
cvt.f32.f16 %f176, high;}
mov.u32 %r634, %r796;
mov.u32 %r635, %r796;
mov.u32 %r636, %r796;
mov.u32 %r637, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r634, %r635, %r636, %r637}, {%r498, %r499, %r500, %r501}, {%r642, %r643}, {%r634, %r635, %r636, %r637};
mul.ftz.f32 %f561, %f137, %f173;
cvt.rn.f32.s32 %f562, %r634;
fma.rn.ftz.f32 %f563, %f561, %f562, %f548;
fma.rn.ftz.f32 %f564, %f138, %f174, %f563;
mul.ftz.f32 %f565, %f137, %f175;
cvt.rn.f32.s32 %f566, %r635;
fma.rn.ftz.f32 %f567, %f565, %f566, %f552;
fma.rn.ftz.f32 %f568, %f138, %f176, %f567;
mul.ftz.f32 %f569, %f145, %f173;
cvt.rn.f32.s32 %f570, %r636;
fma.rn.ftz.f32 %f571, %f569, %f570, %f556;
fma.rn.ftz.f32 %f572, %f146, %f174, %f571;
mul.ftz.f32 %f573, %f145, %f175;
cvt.rn.f32.s32 %f574, %r637;
fma.rn.ftz.f32 %f575, %f573, %f574, %f560;
fma.rn.ftz.f32 %f576, %f146, %f176, %f575;
ld.shared.u32 %r660, [%r34+1248];
ld.shared.u32 %r661, [%r34+1264];
{.reg .f16 low,high;
mov.b32 {low,high},%r649;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r649;
cvt.f32.f16 %f178, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r651;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r651;
cvt.f32.f16 %f180, high;}
mov.u32 %r652, %r796;
mov.u32 %r653, %r796;
mov.u32 %r654, %r796;
mov.u32 %r655, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r652, %r653, %r654, %r655}, {%r502, %r503, %r504, %r505}, {%r660, %r661}, {%r652, %r653, %r654, %r655};
mul.ftz.f32 %f577, %f139, %f177;
cvt.rn.f32.s32 %f578, %r652;
fma.rn.ftz.f32 %f579, %f577, %f578, %f564;
fma.rn.ftz.f32 %f736, %f140, %f178, %f579;
mul.ftz.f32 %f580, %f139, %f179;
cvt.rn.f32.s32 %f581, %r653;
fma.rn.ftz.f32 %f582, %f580, %f581, %f568;
fma.rn.ftz.f32 %f735, %f140, %f180, %f582;
mul.ftz.f32 %f583, %f147, %f177;
cvt.rn.f32.s32 %f584, %r654;
fma.rn.ftz.f32 %f585, %f583, %f584, %f572;
fma.rn.ftz.f32 %f734, %f148, %f178, %f585;
mul.ftz.f32 %f586, %f147, %f179;
cvt.rn.f32.s32 %f587, %r655;
fma.rn.ftz.f32 %f588, %f586, %f587, %f576;
fma.rn.ftz.f32 %f733, %f148, %f180, %f588;
ld.shared.u32 %r678, [%r34+2304];
ld.shared.u32 %r679, [%r34+2320];
ld.shared.v4.u32 {%r667, %r685, %r703, %r721}, [%r35+2304];
{.reg .f16 low,high;
mov.b32 {low,high},%r667;
cvt.f32.f16 %f181, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r667;
cvt.f32.f16 %f182, high;}
ld.shared.v4.u32 {%r669, %r687, %r705, %r723}, [%r35+2448];
{.reg .f16 low,high;
mov.b32 {low,high},%r669;
cvt.f32.f16 %f183, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r669;
cvt.f32.f16 %f184, high;}
mov.u32 %r670, %r796;
mov.u32 %r671, %r796;
mov.u32 %r672, %r796;
mov.u32 %r673, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r670, %r671, %r672, %r673}, {%r490, %r491, %r492, %r493}, {%r678, %r679}, {%r670, %r671, %r672, %r673};
mul.ftz.f32 %f589, %f133, %f181;
cvt.rn.f32.s32 %f590, %r670;
fma.rn.ftz.f32 %f591, %f589, %f590, %f392;
fma.rn.ftz.f32 %f592, %f134, %f182, %f591;
mul.ftz.f32 %f593, %f133, %f183;
cvt.rn.f32.s32 %f594, %r671;
fma.rn.ftz.f32 %f595, %f593, %f594, %f396;
fma.rn.ftz.f32 %f596, %f134, %f184, %f595;
mul.ftz.f32 %f597, %f141, %f181;
cvt.rn.f32.s32 %f598, %r672;
fma.rn.ftz.f32 %f599, %f597, %f598, %f400;
fma.rn.ftz.f32 %f600, %f142, %f182, %f599;
mul.ftz.f32 %f601, %f141, %f183;
cvt.rn.f32.s32 %f602, %r673;
fma.rn.ftz.f32 %f603, %f601, %f602, %f404;
fma.rn.ftz.f32 %f604, %f142, %f184, %f603;
ld.shared.u32 %r696, [%r34+2336];
ld.shared.u32 %r697, [%r34+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r685;
cvt.f32.f16 %f185, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r685;
cvt.f32.f16 %f186, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r687;
cvt.f32.f16 %f187, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r687;
cvt.f32.f16 %f188, high;}
mov.u32 %r688, %r796;
mov.u32 %r689, %r796;
mov.u32 %r690, %r796;
mov.u32 %r691, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r688, %r689, %r690, %r691}, {%r494, %r495, %r496, %r497}, {%r696, %r697}, {%r688, %r689, %r690, %r691};
mul.ftz.f32 %f605, %f135, %f185;
cvt.rn.f32.s32 %f606, %r688;
fma.rn.ftz.f32 %f607, %f605, %f606, %f592;
fma.rn.ftz.f32 %f608, %f136, %f186, %f607;
mul.ftz.f32 %f609, %f135, %f187;
cvt.rn.f32.s32 %f610, %r689;
fma.rn.ftz.f32 %f611, %f609, %f610, %f596;
fma.rn.ftz.f32 %f612, %f136, %f188, %f611;
mul.ftz.f32 %f613, %f143, %f185;
cvt.rn.f32.s32 %f614, %r690;
fma.rn.ftz.f32 %f615, %f613, %f614, %f600;
fma.rn.ftz.f32 %f616, %f144, %f186, %f615;
mul.ftz.f32 %f617, %f143, %f187;
cvt.rn.f32.s32 %f618, %r691;
fma.rn.ftz.f32 %f619, %f617, %f618, %f604;
fma.rn.ftz.f32 %f620, %f144, %f188, %f619;
ld.shared.u32 %r714, [%r34+2368];
ld.shared.u32 %r715, [%r34+2384];
{.reg .f16 low,high;
mov.b32 {low,high},%r703;
cvt.f32.f16 %f189, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r703;
cvt.f32.f16 %f190, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r705;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r705;
cvt.f32.f16 %f192, high;}
mov.u32 %r706, %r796;
mov.u32 %r707, %r796;
mov.u32 %r708, %r796;
mov.u32 %r709, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r706, %r707, %r708, %r709}, {%r498, %r499, %r500, %r501}, {%r714, %r715}, {%r706, %r707, %r708, %r709};
mul.ftz.f32 %f621, %f137, %f189;
cvt.rn.f32.s32 %f622, %r706;
fma.rn.ftz.f32 %f623, %f621, %f622, %f608;
fma.rn.ftz.f32 %f624, %f138, %f190, %f623;
mul.ftz.f32 %f625, %f137, %f191;
cvt.rn.f32.s32 %f626, %r707;
fma.rn.ftz.f32 %f627, %f625, %f626, %f612;
fma.rn.ftz.f32 %f628, %f138, %f192, %f627;
mul.ftz.f32 %f629, %f145, %f189;
cvt.rn.f32.s32 %f630, %r708;
fma.rn.ftz.f32 %f631, %f629, %f630, %f616;
fma.rn.ftz.f32 %f632, %f146, %f190, %f631;
mul.ftz.f32 %f633, %f145, %f191;
cvt.rn.f32.s32 %f634, %r709;
fma.rn.ftz.f32 %f635, %f633, %f634, %f620;
fma.rn.ftz.f32 %f636, %f146, %f192, %f635;
ld.shared.u32 %r732, [%r34+2400];
ld.shared.u32 %r733, [%r34+2416];
{.reg .f16 low,high;
mov.b32 {low,high},%r721;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r721;
cvt.f32.f16 %f194, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r723;
cvt.f32.f16 %f195, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r723;
cvt.f32.f16 %f196, high;}
mov.u32 %r724, %r796;
mov.u32 %r725, %r796;
mov.u32 %r726, %r796;
mov.u32 %r727, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r724, %r725, %r726, %r727}, {%r502, %r503, %r504, %r505}, {%r732, %r733}, {%r724, %r725, %r726, %r727};
mul.ftz.f32 %f637, %f139, %f193;
cvt.rn.f32.s32 %f638, %r724;
fma.rn.ftz.f32 %f639, %f637, %f638, %f624;
fma.rn.ftz.f32 %f732, %f140, %f194, %f639;
mul.ftz.f32 %f640, %f139, %f195;
cvt.rn.f32.s32 %f641, %r725;
fma.rn.ftz.f32 %f642, %f640, %f641, %f628;
fma.rn.ftz.f32 %f731, %f140, %f196, %f642;
mul.ftz.f32 %f643, %f147, %f193;
cvt.rn.f32.s32 %f644, %r726;
fma.rn.ftz.f32 %f645, %f643, %f644, %f632;
fma.rn.ftz.f32 %f730, %f148, %f194, %f645;
mul.ftz.f32 %f646, %f147, %f195;
cvt.rn.f32.s32 %f647, %r727;
fma.rn.ftz.f32 %f648, %f646, %f647, %f636;
fma.rn.ftz.f32 %f729, %f148, %f196, %f648;
ld.shared.u32 %r750, [%r34+3456];
ld.shared.u32 %r751, [%r34+3472];
ld.shared.v4.u32 {%r739, %r757, %r775, %r793}, [%r35+3456];
{.reg .f16 low,high;
mov.b32 {low,high},%r739;
cvt.f32.f16 %f197, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r739;
cvt.f32.f16 %f198, high;}
ld.shared.v4.u32 {%r741, %r759, %r777, %r795}, [%r35+3600];
{.reg .f16 low,high;
mov.b32 {low,high},%r741;
cvt.f32.f16 %f199, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r741;
cvt.f32.f16 %f200, high;}
mov.u32 %r742, %r796;
mov.u32 %r743, %r796;
mov.u32 %r744, %r796;
mov.u32 %r745, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r742, %r743, %r744, %r745}, {%r490, %r491, %r492, %r493}, {%r750, %r751}, {%r742, %r743, %r744, %r745};
mul.ftz.f32 %f649, %f133, %f197;
cvt.rn.f32.s32 %f650, %r742;
fma.rn.ftz.f32 %f651, %f649, %f650, %f456;
fma.rn.ftz.f32 %f652, %f134, %f198, %f651;
mul.ftz.f32 %f653, %f133, %f199;
cvt.rn.f32.s32 %f654, %r743;
fma.rn.ftz.f32 %f655, %f653, %f654, %f460;
fma.rn.ftz.f32 %f656, %f134, %f200, %f655;
mul.ftz.f32 %f657, %f141, %f197;
cvt.rn.f32.s32 %f658, %r744;
fma.rn.ftz.f32 %f659, %f657, %f658, %f464;
fma.rn.ftz.f32 %f660, %f142, %f198, %f659;
mul.ftz.f32 %f661, %f141, %f199;
cvt.rn.f32.s32 %f662, %r745;
fma.rn.ftz.f32 %f663, %f661, %f662, %f468;
fma.rn.ftz.f32 %f664, %f142, %f200, %f663;
ld.shared.u32 %r768, [%r34+3488];
ld.shared.u32 %r769, [%r34+3504];
{.reg .f16 low,high;
mov.b32 {low,high},%r757;
cvt.f32.f16 %f201, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r757;
cvt.f32.f16 %f202, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r759;
cvt.f32.f16 %f203, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r759;
cvt.f32.f16 %f204, high;}
mov.u32 %r760, %r796;
mov.u32 %r761, %r796;
mov.u32 %r762, %r796;
mov.u32 %r763, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r760, %r761, %r762, %r763}, {%r494, %r495, %r496, %r497}, {%r768, %r769}, {%r760, %r761, %r762, %r763};
mul.ftz.f32 %f665, %f135, %f201;
cvt.rn.f32.s32 %f666, %r760;
fma.rn.ftz.f32 %f667, %f665, %f666, %f652;
fma.rn.ftz.f32 %f668, %f136, %f202, %f667;
mul.ftz.f32 %f669, %f135, %f203;
cvt.rn.f32.s32 %f670, %r761;
fma.rn.ftz.f32 %f671, %f669, %f670, %f656;
fma.rn.ftz.f32 %f672, %f136, %f204, %f671;
mul.ftz.f32 %f673, %f143, %f201;
cvt.rn.f32.s32 %f674, %r762;
fma.rn.ftz.f32 %f675, %f673, %f674, %f660;
fma.rn.ftz.f32 %f676, %f144, %f202, %f675;
mul.ftz.f32 %f677, %f143, %f203;
cvt.rn.f32.s32 %f678, %r763;
fma.rn.ftz.f32 %f679, %f677, %f678, %f664;
fma.rn.ftz.f32 %f680, %f144, %f204, %f679;
ld.shared.u32 %r786, [%r34+3520];
ld.shared.u32 %r787, [%r34+3536];
{.reg .f16 low,high;
mov.b32 {low,high},%r775;
cvt.f32.f16 %f205, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r775;
cvt.f32.f16 %f206, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r777;
cvt.f32.f16 %f207, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r777;
cvt.f32.f16 %f208, high;}
mov.u32 %r778, %r796;
mov.u32 %r779, %r796;
mov.u32 %r780, %r796;
mov.u32 %r781, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r778, %r779, %r780, %r781}, {%r498, %r499, %r500, %r501}, {%r786, %r787}, {%r778, %r779, %r780, %r781};
mul.ftz.f32 %f681, %f137, %f205;
cvt.rn.f32.s32 %f682, %r778;
fma.rn.ftz.f32 %f683, %f681, %f682, %f668;
fma.rn.ftz.f32 %f684, %f138, %f206, %f683;
mul.ftz.f32 %f685, %f137, %f207;
cvt.rn.f32.s32 %f686, %r779;
fma.rn.ftz.f32 %f687, %f685, %f686, %f672;
fma.rn.ftz.f32 %f688, %f138, %f208, %f687;
mul.ftz.f32 %f689, %f145, %f205;
cvt.rn.f32.s32 %f690, %r780;
fma.rn.ftz.f32 %f691, %f689, %f690, %f676;
fma.rn.ftz.f32 %f692, %f146, %f206, %f691;
mul.ftz.f32 %f693, %f145, %f207;
cvt.rn.f32.s32 %f694, %r781;
fma.rn.ftz.f32 %f695, %f693, %f694, %f680;
fma.rn.ftz.f32 %f696, %f146, %f208, %f695;
ld.shared.u32 %r804, [%r34+3552];
ld.shared.u32 %r805, [%r34+3568];
{.reg .f16 low,high;
mov.b32 {low,high},%r793;
cvt.f32.f16 %f209, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r793;
cvt.f32.f16 %f210, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r795;
cvt.f32.f16 %f211, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r795;
cvt.f32.f16 %f212, high;}
mov.u32 %r797, %r796;
mov.u32 %r798, %r796;
mov.u32 %r799, %r796;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r796, %r797, %r798, %r799}, {%r502, %r503, %r504, %r505}, {%r804, %r805}, {%r796, %r797, %r798, %r799};
mul.ftz.f32 %f697, %f139, %f209;
cvt.rn.f32.s32 %f698, %r796;
fma.rn.ftz.f32 %f699, %f697, %f698, %f684;
fma.rn.ftz.f32 %f728, %f140, %f210, %f699;
mul.ftz.f32 %f700, %f139, %f211;
cvt.rn.f32.s32 %f701, %r797;
fma.rn.ftz.f32 %f702, %f700, %f701, %f688;
fma.rn.ftz.f32 %f727, %f140, %f212, %f702;
mul.ftz.f32 %f703, %f147, %f209;
cvt.rn.f32.s32 %f704, %r798;
fma.rn.ftz.f32 %f705, %f703, %f704, %f692;
fma.rn.ftz.f32 %f726, %f148, %f210, %f705;
mul.ftz.f32 %f706, %f147, %f211;
cvt.rn.f32.s32 %f707, %r799;
fma.rn.ftz.f32 %f708, %f706, %f707, %f696;
fma.rn.ftz.f32 %f725, %f148, %f212, %f708;
bar.sync 0;
add.s32 %r946, %r946, 1;
setp.ne.s32 %p6, %r946, 0;
add.s32 %r945, %r945, %r38;
add.s32 %r944, %r944, 1;
add.s32 %r943, %r943, %r38;
@%p6 bra $L__BB103_9;
$L__BB103_10:
shl.b32 %r901, %r5, 4;
shl.b32 %r902, %r6, 1;
and.b32 %r47, %r902, 6;
shr.u32 %r903, %r6, 2;
add.s32 %r48, %r901, %r903;
setp.ge.s32 %p7, %r47, %r25;
shl.b32 %r904, %r6, 3;
and.b32 %r905, %r904, 24;
add.s32 %r49, %r75, %r905;
@%p7 bra $L__BB103_12;
ld.shared.u32 %r907, [%r49];
mad.lo.s32 %r908, %r907, %r60, %r48;
cvt.s64.s32 %rd123, %r908;
add.s64 %rd124, %rd4, %rd123;
shl.b64 %rd125, %rd124, 2;
add.s64 %rd126, %rd1, %rd125;
st.global.f32 [%rd126], %f740;
$L__BB103_12:
add.s32 %r50, %r47, 1;
setp.ge.s32 %p8, %r50, %r25;
@%p8 bra $L__BB103_14;
ld.shared.u32 %r909, [%r49+4];
mad.lo.s32 %r910, %r909, %r60, %r48;
cvt.s64.s32 %rd127, %r910;
add.s64 %rd128, %rd4, %rd127;
shl.b64 %rd129, %rd128, 2;
add.s64 %rd130, %rd1, %rd129;
st.global.f32 [%rd130], %f739;
$L__BB103_14:
setp.ge.s32 %p9, %r47, %r25;
@%p9 bra $L__BB103_16;
ld.shared.u32 %r911, [%r49];
mul.lo.s32 %r912, %r911, %r60;
cvt.s64.s32 %rd131, %r912;
cvt.u64.u32 %rd132, %r48;
add.s64 %rd133, %rd132, %rd131;
add.s64 %rd134, %rd4, %rd133;
shl.b64 %rd135, %rd134, 2;
add.s64 %rd136, %rd1, %rd135;
st.global.f32 [%rd136+32], %f738;
$L__BB103_16:
setp.ge.s32 %p10, %r50, %r25;
@%p10 bra $L__BB103_18;
ld.shared.u32 %r913, [%r49+4];
mul.lo.s32 %r914, %r913, %r60;
cvt.s64.s32 %rd137, %r914;
cvt.u64.u32 %rd138, %r48;
add.s64 %rd139, %rd138, %rd137;
add.s64 %rd140, %rd4, %rd139;
shl.b64 %rd141, %rd140, 2;
add.s64 %rd142, %rd1, %rd141;
st.global.f32 [%rd142+32], %f737;
$L__BB103_18:
or.b32 %r51, %r47, 8;
setp.ge.s32 %p11, %r51, %r25;
@%p11 bra $L__BB103_20;
ld.shared.u32 %r915, [%r49+32];
mad.lo.s32 %r916, %r915, %r60, %r48;
cvt.s64.s32 %rd143, %r916;
add.s64 %rd144, %rd4, %rd143;
shl.b64 %rd145, %rd144, 2;
add.s64 %rd146, %rd1, %rd145;
st.global.f32 [%rd146], %f736;
$L__BB103_20:
add.s32 %r52, %r47, 9;
setp.ge.s32 %p12, %r52, %r25;
@%p12 bra $L__BB103_22;
ld.shared.u32 %r917, [%r49+36];
mad.lo.s32 %r918, %r917, %r60, %r48;
cvt.s64.s32 %rd147, %r918;
add.s64 %rd148, %rd4, %rd147;
shl.b64 %rd149, %rd148, 2;
add.s64 %rd150, %rd1, %rd149;
st.global.f32 [%rd150], %f735;
$L__BB103_22:
setp.ge.s32 %p13, %r51, %r25;
@%p13 bra $L__BB103_24;
ld.shared.u32 %r919, [%r49+32];
mul.lo.s32 %r920, %r919, %r60;
cvt.s64.s32 %rd151, %r920;
cvt.u64.u32 %rd152, %r48;
add.s64 %rd153, %rd152, %rd151;
add.s64 %rd154, %rd4, %rd153;
shl.b64 %rd155, %rd154, 2;
add.s64 %rd156, %rd1, %rd155;
st.global.f32 [%rd156+32], %f734;
$L__BB103_24:
setp.ge.s32 %p14, %r52, %r25;
@%p14 bra $L__BB103_26;
ld.shared.u32 %r921, [%r49+36];
mul.lo.s32 %r922, %r921, %r60;
cvt.s64.s32 %rd157, %r922;
cvt.u64.u32 %rd158, %r48;
add.s64 %rd159, %rd158, %rd157;
add.s64 %rd160, %rd4, %rd159;
shl.b64 %rd161, %rd160, 2;
add.s64 %rd162, %rd1, %rd161;
st.global.f32 [%rd162+32], %f733;
$L__BB103_26:
or.b32 %r53, %r47, 16;
setp.ge.s32 %p15, %r53, %r25;
@%p15 bra $L__BB103_28;
ld.shared.u32 %r923, [%r49+64];
mad.lo.s32 %r924, %r923, %r60, %r48;
cvt.s64.s32 %rd163, %r924;
add.s64 %rd164, %rd4, %rd163;
shl.b64 %rd165, %rd164, 2;
add.s64 %rd166, %rd1, %rd165;
st.global.f32 [%rd166], %f732;
$L__BB103_28:
add.s32 %r54, %r47, 17;
setp.ge.s32 %p16, %r54, %r25;
@%p16 bra $L__BB103_30;
ld.shared.u32 %r925, [%r49+68];
mad.lo.s32 %r926, %r925, %r60, %r48;
cvt.s64.s32 %rd167, %r926;
add.s64 %rd168, %rd4, %rd167;
shl.b64 %rd169, %rd168, 2;
add.s64 %rd170, %rd1, %rd169;
st.global.f32 [%rd170], %f731;
$L__BB103_30:
setp.ge.s32 %p17, %r53, %r25;
@%p17 bra $L__BB103_32;
ld.shared.u32 %r927, [%r49+64];
mul.lo.s32 %r928, %r927, %r60;
cvt.s64.s32 %rd171, %r928;
cvt.u64.u32 %rd172, %r48;
add.s64 %rd173, %rd172, %rd171;
add.s64 %rd174, %rd4, %rd173;
shl.b64 %rd175, %rd174, 2;
add.s64 %rd176, %rd1, %rd175;
st.global.f32 [%rd176+32], %f730;
$L__BB103_32:
setp.ge.s32 %p18, %r54, %r25;
@%p18 bra $L__BB103_34;
ld.shared.u32 %r929, [%r49+68];
mul.lo.s32 %r930, %r929, %r60;
cvt.s64.s32 %rd177, %r930;
cvt.u64.u32 %rd178, %r48;
add.s64 %rd179, %rd178, %rd177;
add.s64 %rd180, %rd4, %rd179;
shl.b64 %rd181, %rd180, 2;
add.s64 %rd182, %rd1, %rd181;
st.global.f32 [%rd182+32], %f729;
$L__BB103_34:
or.b32 %r55, %r47, 24;
setp.ge.s32 %p19, %r55, %r25;
@%p19 bra $L__BB103_36;
ld.shared.u32 %r931, [%r49+96];
mad.lo.s32 %r932, %r931, %r60, %r48;
cvt.s64.s32 %rd183, %r932;
add.s64 %rd184, %rd4, %rd183;
shl.b64 %rd185, %rd184, 2;
add.s64 %rd186, %rd1, %rd185;
st.global.f32 [%rd186], %f728;
$L__BB103_36:
add.s32 %r56, %r47, 25;
setp.ge.s32 %p20, %r56, %r25;
@%p20 bra $L__BB103_38;
ld.shared.u32 %r933, [%r49+100];
mad.lo.s32 %r934, %r933, %r60, %r48;
cvt.s64.s32 %rd187, %r934;
add.s64 %rd188, %rd4, %rd187;
shl.b64 %rd189, %rd188, 2;
add.s64 %rd190, %rd1, %rd189;
st.global.f32 [%rd190], %f727;
$L__BB103_38:
setp.ge.s32 %p21, %r55, %r25;
@%p21 bra $L__BB103_40;
ld.shared.u32 %r935, [%r49+96];
mul.lo.s32 %r936, %r935, %r60;
cvt.s64.s32 %rd191, %r936;
cvt.u64.u32 %rd192, %r48;
add.s64 %rd193, %rd192, %rd191;
add.s64 %rd194, %rd4, %rd193;
shl.b64 %rd195, %rd194, 2;
add.s64 %rd196, %rd1, %rd195;
st.global.f32 [%rd196+32], %f726;
$L__BB103_40:
setp.ge.s32 %p22, %r56, %r25;
@%p22 bra $L__BB103_42;
ld.shared.u32 %r937, [%r49+100];
mul.lo.s32 %r938, %r937, %r60;
cvt.s64.s32 %rd197, %r938;
cvt.u64.u32 %rd198, %r48;
add.s64 %rd199, %rd198, %rd197;
add.s64 %rd200, %rd4, %rd199;
shl.b64 %rd201, %rd200, 2;
add.s64 %rd202, %rd1, %rd201;
st.global.f32 [%rd202+32], %f725;
$L__BB103_42:
ret;
}
)PTX"
