R"PTX(.version 9.0
.target sm_86
.address_size 64

.extern .shared .align 16 .b8 data_mul_mat_q[];
.extern .shared .align 16 .b8 ids_dst_shared[];
.extern .shared .align 16 .b8 data_mmq_few[];

.entry _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi(
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_0,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_1,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_2,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_3,
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_4,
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
.param .u64 _Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_17
)
.maxntid 128, 1, 1
.minnctapersm 1
{
.reg .pred %p<23>;
.reg .f32 %f<377>;
.reg .b32 %r<1565>;
.reg .b64 %rd<176>;
ld.param.u64 %rd26, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_0];
ld.param.u64 %rd29, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_1];
ld.param.u32 %r353, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_5];
ld.param.u32 %r354, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_6];
ld.param.u64 %rd28, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_8];
ld.param.u32 %r359, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_10];
ld.param.u64 %rd30, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_11];
ld.param.u32 %r360, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_13];
ld.param.u64 %rd31, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_14];
cvta.to.global.u64 %rd1, %rd29;
mov.u32 %r1, %tid.y;
mov.u32 %r361, %ctaid.x;
shl.b32 %r2, %r361, 4;
shl.b32 %r3, %r1, 1;
mov.u32 %r362, %ctaid.z;
div.s32 %r363, %r362, %r360;
cvt.s64.s32 %rd32, %r363;
mul.lo.s64 %rd2, %rd32, %rd31;
mov.u32 %r364, %ctaid.y;
div.s32 %r365, %r364, %r359;
cvt.s64.s32 %rd33, %r365;
mul.lo.s64 %rd3, %rd33, %rd30;
cvt.s64.s32 %rd34, %r364;
mov.u32 %r366, %nctaid.y;
mul.wide.s32 %rd35, %r362, %r366;
add.s64 %rd36, %rd35, %rd34;
cvt.s64.s32 %rd37, %r353;
mul.lo.s64 %rd38, %rd36, %rd37;
mul.lo.s64 %rd4, %rd38, 144;
setp.ge.s32 %p1, %r3, %r353;
@%p1 bra $L__BB21_2;
mov.u32 %r376, data_mmq_few;
mad.lo.s32 %r377, %r1, 9216, %r376;
mul.wide.s32 %rd48, %r3, 144;
add.s64 %rd49, %rd3, %rd2;
add.s64 %rd50, %rd49, %rd48;
mov.u32 %r378, %tid.x;
mul.hi.s32 %r379, %r378, 954437177;
shr.u32 %r380, %r379, 31;
shr.s32 %r381, %r379, 2;
add.s32 %r382, %r381, %r380;
mul.lo.s32 %r383, %r382, 18;
sub.s32 %r384, %r378, %r383;
add.s32 %r385, %r382, %r2;
add.s32 %r386, %r354, -1;
min.s32 %r387, %r385, %r386;
cvt.s64.s32 %rd51, %r387;
mul.lo.s64 %rd52, %rd51, %rd28;
mad.lo.s32 %r388, %r382, 288, %r377;
shl.b32 %r389, %r384, 4;
add.s32 %r367, %r388, %r389;
cvt.s64.s32 %rd53, %r389;
add.s64 %rd54, %rd50, %rd53;
add.s64 %rd55, %rd54, %rd52;
add.s64 %rd39, %rd26, %rd55;
cp.async.cg.shared.global [%r367], [%rd39], 16;
add.s32 %r390, %r378, 32;
mul.hi.s32 %r391, %r390, 954437177;
shr.u32 %r392, %r391, 31;
shr.s32 %r393, %r391, 2;
add.s32 %r394, %r393, %r392;
mul.lo.s32 %r395, %r394, 18;
sub.s32 %r396, %r390, %r395;
add.s32 %r397, %r394, %r2;
min.s32 %r398, %r397, %r386;
cvt.s64.s32 %rd56, %r398;
mul.lo.s64 %rd57, %rd56, %rd28;
mad.lo.s32 %r399, %r394, 288, %r377;
shl.b32 %r400, %r396, 4;
add.s32 %r368, %r399, %r400;
cvt.s64.s32 %rd58, %r400;
add.s64 %rd59, %rd50, %rd58;
add.s64 %rd60, %rd59, %rd57;
add.s64 %rd40, %rd26, %rd60;
cp.async.cg.shared.global [%r368], [%rd40], 16;
add.s32 %r401, %r378, 64;
mul.hi.s32 %r402, %r401, 954437177;
shr.u32 %r403, %r402, 31;
shr.s32 %r404, %r402, 2;
add.s32 %r405, %r404, %r403;
mul.lo.s32 %r406, %r405, 18;
sub.s32 %r407, %r401, %r406;
add.s32 %r408, %r405, %r2;
min.s32 %r409, %r408, %r386;
cvt.s64.s32 %rd61, %r409;
mul.lo.s64 %rd62, %rd61, %rd28;
mad.lo.s32 %r410, %r405, 288, %r377;
shl.b32 %r411, %r407, 4;
add.s32 %r369, %r410, %r411;
cvt.s64.s32 %rd63, %r411;
add.s64 %rd64, %rd50, %rd63;
add.s64 %rd65, %rd64, %rd62;
add.s64 %rd41, %rd26, %rd65;
cp.async.cg.shared.global [%r369], [%rd41], 16;
add.s32 %r412, %r378, 96;
mul.hi.s32 %r413, %r412, 954437177;
shr.u32 %r414, %r413, 31;
shr.s32 %r415, %r413, 2;
add.s32 %r416, %r415, %r414;
mul.lo.s32 %r417, %r416, 18;
sub.s32 %r418, %r412, %r417;
add.s32 %r419, %r416, %r2;
min.s32 %r420, %r419, %r386;
cvt.s64.s32 %rd66, %r420;
mul.lo.s64 %rd67, %rd66, %rd28;
mad.lo.s32 %r421, %r416, 288, %r377;
shl.b32 %r422, %r418, 4;
add.s32 %r370, %r421, %r422;
cvt.s64.s32 %rd68, %r422;
add.s64 %rd69, %rd50, %rd68;
add.s64 %rd70, %rd69, %rd67;
add.s64 %rd42, %rd26, %rd70;
cp.async.cg.shared.global [%r370], [%rd42], 16;
add.s32 %r423, %r378, 128;
mul.hi.s32 %r424, %r423, 954437177;
shr.u32 %r425, %r424, 31;
shr.s32 %r426, %r424, 2;
add.s32 %r427, %r426, %r425;
mul.lo.s32 %r428, %r427, 18;
sub.s32 %r429, %r423, %r428;
add.s32 %r430, %r427, %r2;
min.s32 %r431, %r430, %r386;
cvt.s64.s32 %rd71, %r431;
mul.lo.s64 %rd72, %rd71, %rd28;
mad.lo.s32 %r432, %r427, 288, %r377;
shl.b32 %r433, %r429, 4;
add.s32 %r371, %r432, %r433;
cvt.s64.s32 %rd73, %r433;
add.s64 %rd74, %rd50, %rd73;
add.s64 %rd75, %rd74, %rd72;
add.s64 %rd43, %rd26, %rd75;
cp.async.cg.shared.global [%r371], [%rd43], 16;
add.s32 %r434, %r378, 160;
mul.hi.s32 %r435, %r434, 954437177;
shr.u32 %r436, %r435, 31;
shr.s32 %r437, %r435, 2;
add.s32 %r438, %r437, %r436;
mul.lo.s32 %r439, %r438, 18;
sub.s32 %r440, %r434, %r439;
add.s32 %r441, %r438, %r2;
min.s32 %r442, %r441, %r386;
cvt.s64.s32 %rd76, %r442;
mul.lo.s64 %rd77, %rd76, %rd28;
mad.lo.s32 %r443, %r438, 288, %r377;
shl.b32 %r444, %r440, 4;
add.s32 %r372, %r443, %r444;
cvt.s64.s32 %rd78, %r444;
add.s64 %rd79, %rd50, %rd78;
add.s64 %rd80, %rd79, %rd77;
add.s64 %rd44, %rd26, %rd80;
cp.async.cg.shared.global [%r372], [%rd44], 16;
add.s32 %r445, %r378, 192;
mul.hi.s32 %r446, %r445, 954437177;
shr.u32 %r447, %r446, 31;
shr.s32 %r448, %r446, 2;
add.s32 %r449, %r448, %r447;
mul.lo.s32 %r450, %r449, 18;
sub.s32 %r451, %r445, %r450;
add.s32 %r452, %r449, %r2;
min.s32 %r453, %r452, %r386;
cvt.s64.s32 %rd81, %r453;
mul.lo.s64 %rd82, %rd81, %rd28;
mad.lo.s32 %r454, %r449, 288, %r377;
shl.b32 %r455, %r451, 4;
add.s32 %r373, %r454, %r455;
cvt.s64.s32 %rd83, %r455;
add.s64 %rd84, %rd50, %rd83;
add.s64 %rd85, %rd84, %rd82;
add.s64 %rd45, %rd26, %rd85;
cp.async.cg.shared.global [%r373], [%rd45], 16;
add.s32 %r456, %r378, 224;
mul.hi.s32 %r457, %r456, 954437177;
shr.u32 %r458, %r457, 31;
shr.s32 %r459, %r457, 2;
add.s32 %r460, %r459, %r458;
mul.lo.s32 %r461, %r460, 18;
sub.s32 %r462, %r456, %r461;
add.s32 %r463, %r460, %r2;
min.s32 %r464, %r463, %r386;
cvt.s64.s32 %rd86, %r464;
mul.lo.s64 %rd87, %rd86, %rd28;
mad.lo.s32 %r465, %r460, 288, %r377;
shl.b32 %r466, %r462, 4;
add.s32 %r374, %r465, %r466;
cvt.s64.s32 %rd88, %r466;
add.s64 %rd89, %rd50, %rd88;
add.s64 %rd90, %rd89, %rd87;
add.s64 %rd46, %rd26, %rd90;
cp.async.cg.shared.global [%r374], [%rd46], 16;
add.s32 %r467, %r378, 256;
mul.hi.s32 %r468, %r467, 954437177;
shr.u32 %r469, %r468, 31;
shr.s32 %r470, %r468, 2;
add.s32 %r471, %r470, %r469;
mul.lo.s32 %r472, %r471, 18;
sub.s32 %r473, %r467, %r472;
add.s32 %r474, %r471, %r2;
min.s32 %r475, %r474, %r386;
cvt.s64.s32 %rd91, %r475;
mul.lo.s64 %rd92, %rd91, %rd28;
mad.lo.s32 %r476, %r471, 288, %r377;
shl.b32 %r477, %r473, 4;
add.s32 %r375, %r476, %r477;
cvt.s64.s32 %rd93, %r477;
add.s64 %rd94, %rd50, %rd93;
add.s64 %rd95, %rd94, %rd92;
add.s64 %rd47, %rd26, %rd95;
cp.async.cg.shared.global [%r375], [%rd47], 16;
$L__BB21_2:
cp.async.commit_group;
@%p1 bra $L__BB21_4;
mov.u32 %r479, %tid.x;
shl.b32 %r480, %r479, 2;
and.b32 %r481, %r480, 12;
mul.wide.s32 %rd96, %r3, 144;
add.s64 %rd97, %rd96, %rd4;
cvt.u64.u32 %rd98, %r479;
add.s64 %rd99, %rd97, %rd98;
shl.b64 %rd100, %rd99, 4;
add.s64 %rd101, %rd1, %rd100;
ld.global.nc.v4.u32 {%r1532, %r1531, %r1530, %r1529}, [%rd101];
ld.global.nc.v4.u32 {%r1528, %r1527, %r1526, %r1525}, [%rd101+512];
ld.global.nc.v4.u32 {%r1524, %r1523, %r1522, %r1521}, [%rd101+1024];
ld.global.nc.v4.u32 {%r1520, %r1519, %r1518, %r1517}, [%rd101+1536];
cvt.u64.u32 %rd102, %r481;
add.s64 %rd103, %rd97, %rd102;
shl.b64 %rd104, %rd103, 4;
add.s64 %rd105, %rd1, %rd104;
ld.global.nc.v4.u32 {%r1516, %r1515, %r1514, %r1513}, [%rd105+2048];
ld.global.nc.v4.u32 {%r1512, %r1511, %r1510, %r1509}, [%rd105+2064];
ld.global.nc.v4.u32 {%r1508, %r1507, %r1506, %r1505}, [%rd105+2080];
ld.global.nc.v4.u32 {%r1504, %r1503, %r1502, %r1501}, [%rd105+2096];
ld.global.nc.v4.u32 {%r1564, %r1563, %r1562, %r1561}, [%rd101+2304];
ld.global.nc.v4.u32 {%r1560, %r1559, %r1558, %r1557}, [%rd101+2816];
ld.global.nc.v4.u32 {%r1556, %r1555, %r1554, %r1553}, [%rd101+3328];
ld.global.nc.v4.u32 {%r1552, %r1551, %r1550, %r1549}, [%rd101+3840];
ld.global.nc.v4.u32 {%r1548, %r1547, %r1546, %r1545}, [%rd105+4352];
ld.global.nc.v4.u32 {%r1544, %r1543, %r1542, %r1541}, [%rd105+4368];
ld.global.nc.v4.u32 {%r1540, %r1539, %r1538, %r1537}, [%rd105+4384];
ld.global.nc.v4.u32 {%r1536, %r1535, %r1534, %r1533}, [%rd105+4400];
$L__BB21_4:
mov.f32 %f373, 0f00000000;
mov.f32 %f374, %f373;
mov.f32 %f375, %f373;
mov.f32 %f376, %f373;
@%p1 bra $L__BB21_13;
mov.u32 %r547, %tid.x;
mul.hi.s32 %r548, %r547, 954437177;
shr.u32 %r549, %r548, 31;
shr.s32 %r550, %r548, 2;
add.s32 %r551, %r550, %r549;
mul.lo.s32 %r552, %r551, 18;
sub.s32 %r553, %r547, %r552;
add.s32 %r554, %r551, %r2;
add.s32 %r555, %r354, -1;
min.s32 %r556, %r554, %r555;
cvt.s64.s32 %rd106, %r556;
mul.lo.s32 %r132, %r551, 288;
shl.b32 %r133, %r553, 4;
cvt.s64.s32 %rd107, %r133;
add.s32 %r557, %r547, 32;
mul.hi.s32 %r558, %r557, 954437177;
shr.u32 %r559, %r558, 31;
shr.s32 %r560, %r558, 2;
add.s32 %r561, %r560, %r559;
mul.lo.s32 %r562, %r561, 18;
sub.s32 %r563, %r557, %r562;
add.s32 %r564, %r561, %r2;
min.s32 %r565, %r564, %r555;
cvt.s64.s32 %rd108, %r565;
mul.lo.s32 %r134, %r561, 288;
shl.b32 %r135, %r563, 4;
cvt.s64.s32 %rd109, %r135;
add.s32 %r566, %r547, 64;
mul.hi.s32 %r567, %r566, 954437177;
shr.u32 %r568, %r567, 31;
shr.s32 %r569, %r567, 2;
add.s32 %r570, %r569, %r568;
mul.lo.s32 %r571, %r570, 18;
sub.s32 %r572, %r566, %r571;
add.s32 %r573, %r570, %r2;
min.s32 %r574, %r573, %r555;
cvt.s64.s32 %rd110, %r574;
mul.lo.s32 %r136, %r570, 288;
shl.b32 %r137, %r572, 4;
cvt.s64.s32 %rd111, %r137;
add.s32 %r575, %r547, 96;
mul.hi.s32 %r576, %r575, 954437177;
shr.u32 %r577, %r576, 31;
shr.s32 %r578, %r576, 2;
add.s32 %r579, %r578, %r577;
mul.lo.s32 %r580, %r579, 18;
sub.s32 %r581, %r575, %r580;
add.s32 %r582, %r579, %r2;
min.s32 %r583, %r582, %r555;
cvt.s64.s32 %rd112, %r583;
mul.lo.s32 %r138, %r579, 288;
shl.b32 %r139, %r581, 4;
cvt.s64.s32 %rd113, %r139;
add.s32 %r584, %r547, 128;
mul.hi.s32 %r585, %r584, 954437177;
shr.u32 %r586, %r585, 31;
shr.s32 %r587, %r585, 2;
add.s32 %r588, %r587, %r586;
mul.lo.s32 %r589, %r588, 18;
sub.s32 %r590, %r584, %r589;
add.s32 %r591, %r588, %r2;
min.s32 %r592, %r591, %r555;
cvt.s64.s32 %rd114, %r592;
mul.lo.s32 %r140, %r588, 288;
shl.b32 %r141, %r590, 4;
cvt.s64.s32 %rd115, %r141;
add.s32 %r593, %r547, 160;
mul.hi.s32 %r594, %r593, 954437177;
shr.u32 %r595, %r594, 31;
shr.s32 %r596, %r594, 2;
add.s32 %r597, %r596, %r595;
mul.lo.s32 %r598, %r597, 18;
sub.s32 %r599, %r593, %r598;
add.s32 %r600, %r597, %r2;
min.s32 %r601, %r600, %r555;
cvt.s64.s32 %rd116, %r601;
mul.lo.s32 %r142, %r597, 288;
shl.b32 %r143, %r599, 4;
cvt.s64.s32 %rd117, %r143;
add.s32 %r602, %r547, 192;
mul.hi.s32 %r603, %r602, 954437177;
shr.u32 %r604, %r603, 31;
shr.s32 %r605, %r603, 2;
add.s32 %r606, %r605, %r604;
mul.lo.s32 %r607, %r606, 18;
sub.s32 %r608, %r602, %r607;
add.s32 %r609, %r606, %r2;
min.s32 %r610, %r609, %r555;
cvt.s64.s32 %rd118, %r610;
mul.lo.s32 %r144, %r606, 288;
shl.b32 %r145, %r608, 4;
cvt.s64.s32 %rd119, %r145;
add.s32 %r611, %r547, 224;
mul.hi.s32 %r612, %r611, 954437177;
shr.u32 %r613, %r612, 31;
shr.s32 %r614, %r612, 2;
add.s32 %r615, %r614, %r613;
mul.lo.s32 %r616, %r615, 18;
sub.s32 %r617, %r611, %r616;
add.s32 %r618, %r615, %r2;
min.s32 %r619, %r618, %r555;
cvt.s64.s32 %rd120, %r619;
mul.lo.s32 %r146, %r615, 288;
shl.b32 %r147, %r617, 4;
cvt.s64.s32 %rd121, %r147;
add.s32 %r620, %r547, 256;
mul.hi.s32 %r621, %r620, 954437177;
shr.u32 %r622, %r621, 31;
shr.s32 %r623, %r621, 2;
add.s32 %r624, %r623, %r622;
mul.lo.s32 %r625, %r624, 18;
sub.s32 %r626, %r620, %r625;
add.s32 %r627, %r624, %r2;
min.s32 %r628, %r627, %r555;
cvt.s64.s32 %rd122, %r628;
mul.lo.s32 %r148, %r624, 288;
shl.b32 %r149, %r626, 4;
cvt.s64.s32 %rd123, %r149;
shl.b64 %rd124, %rd4, 4;
add.s64 %rd175, %rd1, %rd124;
mul.lo.s64 %rd125, %rd28, %rd106;
add.s64 %rd6, %rd125, %rd107;
add.s32 %r1435, %r3, 8;
mul.wide.s32 %rd126, %r1435, 144;
add.s64 %rd127, %rd126, %rd2;
add.s64 %rd128, %rd127, %rd3;
add.s64 %rd174, %rd26, %rd128;
mul.lo.s64 %rd129, %rd28, %rd108;
add.s64 %rd8, %rd129, %rd109;
mul.lo.s64 %rd130, %rd28, %rd110;
add.s64 %rd9, %rd130, %rd111;
mul.lo.s64 %rd131, %rd28, %rd122;
add.s64 %rd10, %rd131, %rd123;
mul.lo.s64 %rd132, %rd28, %rd120;
add.s64 %rd11, %rd132, %rd121;
mul.lo.s64 %rd133, %rd28, %rd118;
add.s64 %rd12, %rd133, %rd119;
mul.lo.s64 %rd134, %rd28, %rd116;
add.s64 %rd13, %rd134, %rd117;
mul.lo.s64 %rd135, %rd28, %rd114;
add.s64 %rd14, %rd135, %rd115;
mul.lo.s64 %rd136, %rd28, %rd112;
add.s64 %rd15, %rd136, %rd113;
mov.u32 %r1500, 0;
mov.f32 %f373, 0f00000000;
$L__BB21_6:
setp.lt.s32 %p4, %r1435, %r353;
@%p4 bra $L__BB21_7;
bra.uni $L__BB21_8;
$L__BB21_7:
mul.lo.s32 %r639, %r1, 9216;
not.b32 %r640, %r1500;
and.b32 %r641, %r640, 1;
mad.lo.s32 %r642, %r641, 4608, %r639;
mov.u32 %r643, data_mmq_few;
add.s32 %r644, %r643, %r642;
add.s32 %r645, %r132, %r644;
add.s32 %r629, %r645, %r133;
add.s64 %rd137, %rd174, %rd6;
cp.async.cg.shared.global [%r629], [%rd137], 16;
add.s32 %r646, %r134, %r644;
add.s32 %r630, %r646, %r135;
add.s64 %rd138, %rd174, %rd8;
cp.async.cg.shared.global [%r630], [%rd138], 16;
add.s32 %r647, %r136, %r644;
add.s32 %r631, %r647, %r137;
add.s64 %rd139, %rd174, %rd9;
cp.async.cg.shared.global [%r631], [%rd139], 16;
add.s32 %r648, %r138, %r644;
add.s32 %r632, %r648, %r139;
add.s64 %rd140, %rd174, %rd15;
cp.async.cg.shared.global [%r632], [%rd140], 16;
add.s32 %r649, %r140, %r644;
add.s32 %r633, %r649, %r141;
add.s64 %rd141, %rd174, %rd14;
cp.async.cg.shared.global [%r633], [%rd141], 16;
add.s32 %r650, %r142, %r644;
add.s32 %r634, %r650, %r143;
add.s64 %rd142, %rd174, %rd13;
cp.async.cg.shared.global [%r634], [%rd142], 16;
add.s32 %r651, %r144, %r644;
add.s32 %r635, %r651, %r145;
add.s64 %rd143, %rd174, %rd12;
cp.async.cg.shared.global [%r635], [%rd143], 16;
add.s32 %r652, %r146, %r644;
add.s32 %r636, %r652, %r147;
add.s64 %rd144, %rd174, %rd11;
cp.async.cg.shared.global [%r636], [%rd144], 16;
add.s32 %r653, %r148, %r644;
add.s32 %r637, %r653, %r149;
add.s64 %rd145, %rd174, %rd10;
cp.async.cg.shared.global [%r637], [%rd145], 16;
$L__BB21_8:
setp.ge.s32 %p5, %r1435, %r353;
cp.async.commit_group;
cp.async.wait_group 1;
bar.warp.sync -1;
and.b32 %r802, %r1500, 1;
mul.lo.s32 %r803, %r802, 4608;
cvt.u64.u32 %rd146, %r803;
shr.u32 %r805, %r547, 2;
mul.lo.s32 %r806, %r805, 288;
cvt.u64.u32 %rd147, %r806;
mul.lo.s32 %r808, %r1, 9216;
cvt.u64.u32 %rd148, %r808;
add.s64 %rd149, %rd147, %rd148;
add.s64 %rd150, %rd149, %rd146;
cvt.u32.u64 %r809, %rd150;
mov.u32 %r810, data_mmq_few;
add.s32 %r218, %r810, %r809;
shl.b32 %r811, %r547, 2;
and.b32 %r812, %r811, 12;
add.s32 %r813, %r218, %r812;
ld.shared.u32 %r814, [%r813+16];
mov.u32 %r1127, 0;
ld.shared.u32 %r815, [%r813+32];
ld.shared.u32 %r816, [%r813+48];
ld.shared.u32 %r817, [%r813+64];
ld.shared.u32 %r818, [%r813+80];
ld.shared.u32 %r819, [%r813+96];
ld.shared.u32 %r820, [%r813+112];
ld.shared.u32 %r821, [%r813+128];
ld.shared.v4.u32 {%r822, %r823, %r824, %r825}, [%r218];
and.b32 %r829, %r823, 1056964608;
and.b32 %r830, %r825, 252645135;
shr.u32 %r831, %r823, 2;
and.b32 %r832, %r831, 808464432;
or.b32 %r833, %r832, %r830;
and.b32 %r834, %r824, 1056964608;
shr.u32 %r835, %r825, 4;
and.b32 %r836, %r835, 252645135;
shr.u32 %r837, %r824, 2;
and.b32 %r838, %r837, 808464432;
or.b32 %r839, %r836, %r838;
{.reg .f16 low,high;
mov.b32 {low,high},%r822;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r822;
cvt.f32.f16 %f30, high;}
ld.shared.u32 %r840, [%r813+2320];
ld.shared.u32 %r841, [%r813+2336];
ld.shared.u32 %r842, [%r813+2352];
ld.shared.u32 %r843, [%r813+2368];
ld.shared.u32 %r844, [%r813+2384];
ld.shared.u32 %r845, [%r813+2400];
ld.shared.u32 %r846, [%r813+2416];
ld.shared.u32 %r847, [%r813+2432];
ld.shared.v4.u32 {%r848, %r849, %r850, %r851}, [%r218+2304];
and.b32 %r855, %r849, 1056964608;
and.b32 %r856, %r851, 252645135;
shr.u32 %r857, %r849, 2;
and.b32 %r858, %r857, 808464432;
or.b32 %r859, %r858, %r856;
and.b32 %r860, %r850, 1056964608;
shr.u32 %r861, %r851, 4;
and.b32 %r862, %r861, 252645135;
shr.u32 %r863, %r850, 2;
and.b32 %r864, %r863, 808464432;
or.b32 %r865, %r862, %r864;
{.reg .f16 low,high;
mov.b32 {low,high},%r848;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r848;
cvt.f32.f16 %f32, high;}
and.b32 %r662, %r814, 252645135;
and.b32 %r664, %r815, 252645135;
and.b32 %r663, %r840, 252645135;
and.b32 %r665, %r841, 252645135;
and.b32 %r866, %r823, 63;
and.b32 %r867, %r849, 63;
and.b32 %r868, %r824, 63;
cvt.rn.f32.s32 %f65, %r868;
and.b32 %r869, %r850, 63;
cvt.rn.f32.s32 %f66, %r869;
mov.u32 %r658, %r1127;
mov.u32 %r659, %r1127;
mov.u32 %r660, %r1127;
mov.u32 %r661, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r658, %r659, %r660, %r661}, {%r662, %r663, %r664, %r665}, {%r1532, %r1531}, {%r658, %r659, %r660, %r661};
{.reg .f16 low,high;
mov.b32 {low,high},%r1516;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1515;
cvt.f32.f16 %f34, low;}
mul.lo.s32 %r870, %r658, %r866;
cvt.rn.f32.s32 %f67, %r870;
fma.rn.ftz.f32 %f68, %f33, %f67, 0f00000000;
mul.lo.s32 %r871, %r659, %r866;
cvt.rn.f32.s32 %f69, %r871;
fma.rn.ftz.f32 %f70, %f34, %f69, 0f00000000;
mul.lo.s32 %r872, %r660, %r867;
cvt.rn.f32.s32 %f71, %r872;
fma.rn.ftz.f32 %f72, %f33, %f71, 0f00000000;
mul.lo.s32 %r873, %r661, %r867;
cvt.rn.f32.s32 %f73, %r873;
fma.rn.ftz.f32 %f74, %f34, %f73, 0f00000000;
{.reg .f16 low,high;
mov.b32 {low,high},%r1516;
cvt.f32.f16 %f35, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1515;
cvt.f32.f16 %f36, high;}
fma.rn.ftz.f32 %f75, %f35, %f65, 0f00000000;
fma.rn.ftz.f32 %f76, %f36, %f65, 0f00000000;
fma.rn.ftz.f32 %f77, %f35, %f66, 0f00000000;
fma.rn.ftz.f32 %f78, %f36, %f66, 0f00000000;
shr.u32 %r874, %r814, 4;
and.b32 %r680, %r874, 252645135;
shr.u32 %r875, %r815, 4;
and.b32 %r682, %r875, 252645135;
shr.u32 %r876, %r840, 4;
and.b32 %r681, %r876, 252645135;
shr.u32 %r877, %r841, 4;
and.b32 %r683, %r877, 252645135;
shr.u32 %r878, %r823, 8;
and.b32 %r879, %r878, 63;
shr.u32 %r880, %r849, 8;
and.b32 %r881, %r880, 63;
shr.u32 %r882, %r824, 8;
and.b32 %r883, %r882, 63;
cvt.rn.f32.s32 %f79, %r883;
shr.u32 %r884, %r850, 8;
and.b32 %r885, %r884, 63;
cvt.rn.f32.s32 %f80, %r885;
mov.u32 %r676, %r1127;
mov.u32 %r677, %r1127;
mov.u32 %r678, %r1127;
mov.u32 %r679, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r676, %r677, %r678, %r679}, {%r680, %r681, %r682, %r683}, {%r1530, %r1529}, {%r676, %r677, %r678, %r679};
{.reg .f16 low,high;
mov.b32 {low,high},%r1514;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1513;
cvt.f32.f16 %f38, low;}
mul.lo.s32 %r886, %r676, %r879;
cvt.rn.f32.s32 %f81, %r886;
fma.rn.ftz.f32 %f82, %f37, %f81, %f68;
mul.lo.s32 %r887, %r677, %r879;
cvt.rn.f32.s32 %f83, %r887;
fma.rn.ftz.f32 %f84, %f38, %f83, %f70;
mul.lo.s32 %r888, %r678, %r881;
cvt.rn.f32.s32 %f85, %r888;
fma.rn.ftz.f32 %f86, %f37, %f85, %f72;
mul.lo.s32 %r889, %r679, %r881;
cvt.rn.f32.s32 %f87, %r889;
fma.rn.ftz.f32 %f88, %f38, %f87, %f74;
{.reg .f16 low,high;
mov.b32 {low,high},%r1514;
cvt.f32.f16 %f39, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1513;
cvt.f32.f16 %f40, high;}
fma.rn.ftz.f32 %f89, %f39, %f79, %f75;
fma.rn.ftz.f32 %f90, %f40, %f79, %f76;
fma.rn.ftz.f32 %f91, %f39, %f80, %f77;
fma.rn.ftz.f32 %f92, %f40, %f80, %f78;
and.b32 %r698, %r816, 252645135;
and.b32 %r700, %r817, 252645135;
and.b32 %r699, %r842, 252645135;
and.b32 %r701, %r843, 252645135;
shr.u32 %r890, %r823, 16;
and.b32 %r891, %r890, 63;
shr.u32 %r892, %r849, 16;
and.b32 %r893, %r892, 63;
shr.u32 %r894, %r824, 16;
and.b32 %r895, %r894, 63;
cvt.rn.f32.s32 %f93, %r895;
shr.u32 %r896, %r850, 16;
and.b32 %r897, %r896, 63;
cvt.rn.f32.s32 %f94, %r897;
mov.u32 %r694, %r1127;
mov.u32 %r695, %r1127;
mov.u32 %r696, %r1127;
mov.u32 %r697, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r694, %r695, %r696, %r697}, {%r698, %r699, %r700, %r701}, {%r1528, %r1527}, {%r694, %r695, %r696, %r697};
{.reg .f16 low,high;
mov.b32 {low,high},%r1512;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1511;
cvt.f32.f16 %f42, low;}
mul.lo.s32 %r898, %r694, %r891;
cvt.rn.f32.s32 %f95, %r898;
fma.rn.ftz.f32 %f96, %f41, %f95, %f82;
mul.lo.s32 %r899, %r695, %r891;
cvt.rn.f32.s32 %f97, %r899;
fma.rn.ftz.f32 %f98, %f42, %f97, %f84;
mul.lo.s32 %r900, %r696, %r893;
cvt.rn.f32.s32 %f99, %r900;
fma.rn.ftz.f32 %f100, %f41, %f99, %f86;
mul.lo.s32 %r901, %r697, %r893;
cvt.rn.f32.s32 %f101, %r901;
fma.rn.ftz.f32 %f102, %f42, %f101, %f88;
{.reg .f16 low,high;
mov.b32 {low,high},%r1512;
cvt.f32.f16 %f43, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1511;
cvt.f32.f16 %f44, high;}
fma.rn.ftz.f32 %f103, %f43, %f93, %f89;
fma.rn.ftz.f32 %f104, %f44, %f93, %f90;
fma.rn.ftz.f32 %f105, %f43, %f94, %f91;
fma.rn.ftz.f32 %f106, %f44, %f94, %f92;
shr.u32 %r902, %r816, 4;
and.b32 %r716, %r902, 252645135;
shr.u32 %r903, %r817, 4;
and.b32 %r718, %r903, 252645135;
shr.u32 %r904, %r842, 4;
and.b32 %r717, %r904, 252645135;
shr.u32 %r905, %r843, 4;
and.b32 %r719, %r905, 252645135;
shr.u32 %r906, %r829, 24;
shr.u32 %r907, %r855, 24;
shr.u32 %r908, %r834, 24;
cvt.rn.f32.s32 %f107, %r908;
shr.u32 %r909, %r860, 24;
cvt.rn.f32.s32 %f108, %r909;
mov.u32 %r712, %r1127;
mov.u32 %r713, %r1127;
mov.u32 %r714, %r1127;
mov.u32 %r715, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r712, %r713, %r714, %r715}, {%r716, %r717, %r718, %r719}, {%r1526, %r1525}, {%r712, %r713, %r714, %r715};
{.reg .f16 low,high;
mov.b32 {low,high},%r1510;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1509;
cvt.f32.f16 %f46, low;}
mul.lo.s32 %r910, %r712, %r906;
cvt.rn.f32.s32 %f109, %r910;
fma.rn.ftz.f32 %f110, %f45, %f109, %f96;
mul.lo.s32 %r911, %r713, %r906;
cvt.rn.f32.s32 %f111, %r911;
fma.rn.ftz.f32 %f112, %f46, %f111, %f98;
mul.lo.s32 %r912, %r714, %r907;
cvt.rn.f32.s32 %f113, %r912;
fma.rn.ftz.f32 %f114, %f45, %f113, %f100;
mul.lo.s32 %r913, %r715, %r907;
cvt.rn.f32.s32 %f115, %r913;
fma.rn.ftz.f32 %f116, %f46, %f115, %f102;
{.reg .f16 low,high;
mov.b32 {low,high},%r1510;
cvt.f32.f16 %f47, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1509;
cvt.f32.f16 %f48, high;}
fma.rn.ftz.f32 %f117, %f47, %f107, %f103;
fma.rn.ftz.f32 %f118, %f48, %f107, %f104;
fma.rn.ftz.f32 %f119, %f47, %f108, %f105;
fma.rn.ftz.f32 %f120, %f48, %f108, %f106;
and.b32 %r734, %r818, 252645135;
and.b32 %r736, %r819, 252645135;
and.b32 %r735, %r844, 252645135;
and.b32 %r737, %r845, 252645135;
and.b32 %r914, %r833, 63;
and.b32 %r915, %r859, 63;
and.b32 %r916, %r839, 63;
cvt.rn.f32.s32 %f121, %r916;
and.b32 %r917, %r865, 63;
cvt.rn.f32.s32 %f122, %r917;
mov.u32 %r730, %r1127;
mov.u32 %r731, %r1127;
mov.u32 %r732, %r1127;
mov.u32 %r733, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r730, %r731, %r732, %r733}, {%r734, %r735, %r736, %r737}, {%r1524, %r1523}, {%r730, %r731, %r732, %r733};
{.reg .f16 low,high;
mov.b32 {low,high},%r1508;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1507;
cvt.f32.f16 %f50, low;}
mul.lo.s32 %r918, %r730, %r914;
cvt.rn.f32.s32 %f123, %r918;
fma.rn.ftz.f32 %f124, %f49, %f123, %f110;
mul.lo.s32 %r919, %r731, %r914;
cvt.rn.f32.s32 %f125, %r919;
fma.rn.ftz.f32 %f126, %f50, %f125, %f112;
mul.lo.s32 %r920, %r732, %r915;
cvt.rn.f32.s32 %f127, %r920;
fma.rn.ftz.f32 %f128, %f49, %f127, %f114;
mul.lo.s32 %r921, %r733, %r915;
cvt.rn.f32.s32 %f129, %r921;
fma.rn.ftz.f32 %f130, %f50, %f129, %f116;
{.reg .f16 low,high;
mov.b32 {low,high},%r1508;
cvt.f32.f16 %f51, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1507;
cvt.f32.f16 %f52, high;}
fma.rn.ftz.f32 %f131, %f51, %f121, %f117;
fma.rn.ftz.f32 %f132, %f52, %f121, %f118;
fma.rn.ftz.f32 %f133, %f51, %f122, %f119;
fma.rn.ftz.f32 %f134, %f52, %f122, %f120;
shr.u32 %r922, %r818, 4;
and.b32 %r752, %r922, 252645135;
shr.u32 %r923, %r819, 4;
and.b32 %r754, %r923, 252645135;
shr.u32 %r924, %r844, 4;
and.b32 %r753, %r924, 252645135;
shr.u32 %r925, %r845, 4;
and.b32 %r755, %r925, 252645135;
shr.u32 %r926, %r833, 8;
and.b32 %r927, %r926, 63;
shr.u32 %r928, %r859, 8;
and.b32 %r929, %r928, 63;
shr.u32 %r930, %r839, 8;
and.b32 %r931, %r930, 63;
cvt.rn.f32.s32 %f135, %r931;
shr.u32 %r932, %r865, 8;
and.b32 %r933, %r932, 63;
cvt.rn.f32.s32 %f136, %r933;
mov.u32 %r748, %r1127;
mov.u32 %r749, %r1127;
mov.u32 %r750, %r1127;
mov.u32 %r751, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r748, %r749, %r750, %r751}, {%r752, %r753, %r754, %r755}, {%r1522, %r1521}, {%r748, %r749, %r750, %r751};
{.reg .f16 low,high;
mov.b32 {low,high},%r1506;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1505;
cvt.f32.f16 %f54, low;}
mul.lo.s32 %r934, %r748, %r927;
cvt.rn.f32.s32 %f137, %r934;
fma.rn.ftz.f32 %f138, %f53, %f137, %f124;
mul.lo.s32 %r935, %r749, %r927;
cvt.rn.f32.s32 %f139, %r935;
fma.rn.ftz.f32 %f140, %f54, %f139, %f126;
mul.lo.s32 %r936, %r750, %r929;
cvt.rn.f32.s32 %f141, %r936;
fma.rn.ftz.f32 %f142, %f53, %f141, %f128;
mul.lo.s32 %r937, %r751, %r929;
cvt.rn.f32.s32 %f143, %r937;
fma.rn.ftz.f32 %f144, %f54, %f143, %f130;
{.reg .f16 low,high;
mov.b32 {low,high},%r1506;
cvt.f32.f16 %f55, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1505;
cvt.f32.f16 %f56, high;}
fma.rn.ftz.f32 %f145, %f55, %f135, %f131;
fma.rn.ftz.f32 %f146, %f56, %f135, %f132;
fma.rn.ftz.f32 %f147, %f55, %f136, %f133;
fma.rn.ftz.f32 %f148, %f56, %f136, %f134;
and.b32 %r770, %r820, 252645135;
and.b32 %r772, %r821, 252645135;
and.b32 %r771, %r846, 252645135;
and.b32 %r773, %r847, 252645135;
shr.u32 %r938, %r833, 16;
and.b32 %r939, %r938, 63;
shr.u32 %r940, %r859, 16;
and.b32 %r941, %r940, 63;
shr.u32 %r942, %r839, 16;
and.b32 %r943, %r942, 63;
cvt.rn.f32.s32 %f149, %r943;
shr.u32 %r944, %r865, 16;
and.b32 %r945, %r944, 63;
cvt.rn.f32.s32 %f150, %r945;
mov.u32 %r766, %r1127;
mov.u32 %r767, %r1127;
mov.u32 %r768, %r1127;
mov.u32 %r769, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r766, %r767, %r768, %r769}, {%r770, %r771, %r772, %r773}, {%r1520, %r1519}, {%r766, %r767, %r768, %r769};
{.reg .f16 low,high;
mov.b32 {low,high},%r1504;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1503;
cvt.f32.f16 %f58, low;}
mul.lo.s32 %r946, %r766, %r939;
cvt.rn.f32.s32 %f151, %r946;
fma.rn.ftz.f32 %f152, %f57, %f151, %f138;
mul.lo.s32 %r947, %r767, %r939;
cvt.rn.f32.s32 %f153, %r947;
fma.rn.ftz.f32 %f154, %f58, %f153, %f140;
mul.lo.s32 %r948, %r768, %r941;
cvt.rn.f32.s32 %f155, %r948;
fma.rn.ftz.f32 %f156, %f57, %f155, %f142;
mul.lo.s32 %r949, %r769, %r941;
cvt.rn.f32.s32 %f157, %r949;
fma.rn.ftz.f32 %f158, %f58, %f157, %f144;
{.reg .f16 low,high;
mov.b32 {low,high},%r1504;
cvt.f32.f16 %f59, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1503;
cvt.f32.f16 %f60, high;}
fma.rn.ftz.f32 %f159, %f59, %f149, %f145;
fma.rn.ftz.f32 %f160, %f60, %f149, %f146;
fma.rn.ftz.f32 %f161, %f59, %f150, %f147;
fma.rn.ftz.f32 %f162, %f60, %f150, %f148;
shr.u32 %r950, %r820, 4;
and.b32 %r788, %r950, 252645135;
shr.u32 %r951, %r821, 4;
and.b32 %r790, %r951, 252645135;
shr.u32 %r952, %r846, 4;
and.b32 %r789, %r952, 252645135;
shr.u32 %r953, %r847, 4;
and.b32 %r791, %r953, 252645135;
shr.u32 %r954, %r833, 24;
shr.u32 %r955, %r859, 24;
shr.u32 %r956, %r839, 24;
cvt.rn.f32.s32 %f163, %r956;
shr.u32 %r957, %r865, 24;
cvt.rn.f32.s32 %f164, %r957;
mov.u32 %r784, %r1127;
mov.u32 %r785, %r1127;
mov.u32 %r786, %r1127;
mov.u32 %r787, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r784, %r785, %r786, %r787}, {%r788, %r789, %r790, %r791}, {%r1518, %r1517}, {%r784, %r785, %r786, %r787};
{.reg .f16 low,high;
mov.b32 {low,high},%r1502;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1501;
cvt.f32.f16 %f62, low;}
mul.lo.s32 %r958, %r784, %r954;
cvt.rn.f32.s32 %f165, %r958;
fma.rn.ftz.f32 %f166, %f61, %f165, %f152;
mul.lo.s32 %r959, %r785, %r954;
cvt.rn.f32.s32 %f167, %r959;
fma.rn.ftz.f32 %f168, %f62, %f167, %f154;
mul.lo.s32 %r960, %r786, %r955;
cvt.rn.f32.s32 %f169, %r960;
fma.rn.ftz.f32 %f170, %f61, %f169, %f156;
mul.lo.s32 %r961, %r787, %r955;
cvt.rn.f32.s32 %f171, %r961;
fma.rn.ftz.f32 %f172, %f62, %f171, %f158;
{.reg .f16 low,high;
mov.b32 {low,high},%r1502;
cvt.f32.f16 %f63, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1501;
cvt.f32.f16 %f64, high;}
fma.rn.ftz.f32 %f173, %f63, %f163, %f159;
fma.rn.ftz.f32 %f174, %f64, %f163, %f160;
fma.rn.ftz.f32 %f175, %f63, %f164, %f161;
fma.rn.ftz.f32 %f176, %f64, %f164, %f162;
mul.ftz.f32 %f177, %f29, %f166;
mul.ftz.f32 %f178, %f30, %f173;
sub.ftz.f32 %f179, %f177, %f178;
add.ftz.f32 %f5, %f376, %f179;
mul.ftz.f32 %f180, %f29, %f168;
mul.ftz.f32 %f181, %f30, %f174;
sub.ftz.f32 %f182, %f180, %f181;
add.ftz.f32 %f6, %f375, %f182;
mul.ftz.f32 %f183, %f31, %f170;
mul.ftz.f32 %f184, %f32, %f175;
sub.ftz.f32 %f185, %f183, %f184;
add.ftz.f32 %f7, %f374, %f185;
mul.ftz.f32 %f186, %f31, %f172;
mul.ftz.f32 %f187, %f32, %f176;
sub.ftz.f32 %f188, %f186, %f187;
add.ftz.f32 %f8, %f373, %f188;
mul.wide.u32 %rd151, %r547, 16;
add.s32 %r963, %r3, 8;
mul.wide.s32 %rd152, %r963, 2304;
add.s64 %rd153, %rd151, %rd152;
add.s64 %rd18, %rd175, %rd153;
and.b32 %r964, %r547, 3;
mul.wide.u32 %rd154, %r964, 64;
or.b64 %rd155, %rd154, %rd152;
add.s64 %rd156, %rd175, %rd155;
add.s64 %rd19, %rd156, 2048;
@%p5 bra $L__BB21_10;
ld.global.nc.v4.u32 {%r1532, %r1531, %r1530, %r1529}, [%rd18];
ld.global.nc.v4.u32 {%r1528, %r1527, %r1526, %r1525}, [%rd18+512];
ld.global.nc.v4.u32 {%r1524, %r1523, %r1522, %r1521}, [%rd18+1024];
ld.global.nc.v4.u32 {%r1520, %r1519, %r1518, %r1517}, [%rd18+1536];
ld.global.nc.v4.u32 {%r1516, %r1515, %r1514, %r1513}, [%rd19];
ld.global.nc.v4.u32 {%r1512, %r1511, %r1510, %r1509}, [%rd19+16];
ld.global.nc.v4.u32 {%r1508, %r1507, %r1506, %r1505}, [%rd19+32];
ld.global.nc.v4.u32 {%r1504, %r1503, %r1502, %r1501}, [%rd19+48];
$L__BB21_10:
add.s32 %r1344, %r813, 16;
ld.shared.u32 %r1145, [%r1344+144];
add.s32 %r1345, %r813, 16;
ld.shared.u32 %r1146, [%r1345+160];
add.s32 %r1346, %r813, 16;
ld.shared.u32 %r1147, [%r1346+176];
add.s32 %r1347, %r813, 16;
ld.shared.u32 %r1148, [%r1347+192];
add.s32 %r1348, %r813, 16;
ld.shared.u32 %r1149, [%r1348+208];
add.s32 %r1349, %r813, 16;
ld.shared.u32 %r1150, [%r1349+224];
add.s32 %r1350, %r813, 16;
ld.shared.u32 %r1151, [%r1350+240];
add.s32 %r1351, %r813, 16;
ld.shared.u32 %r1152, [%r1351+256];
ld.shared.v4.u32 {%r1153, %r1154, %r1155, %r1156}, [%r218+144];
and.b32 %r1160, %r1154, 1056964608;
and.b32 %r1161, %r1156, 252645135;
shr.u32 %r1162, %r1154, 2;
and.b32 %r1163, %r1162, 808464432;
or.b32 %r1164, %r1163, %r1161;
and.b32 %r1165, %r1155, 1056964608;
shr.u32 %r1166, %r1156, 4;
and.b32 %r1167, %r1166, 252645135;
shr.u32 %r1168, %r1155, 2;
and.b32 %r1169, %r1168, 808464432;
or.b32 %r1170, %r1167, %r1169;
{.reg .f16 low,high;
mov.b32 {low,high},%r1153;
cvt.f32.f16 %f189, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1153;
cvt.f32.f16 %f190, high;}
add.s32 %r1352, %r813, 16;
ld.shared.u32 %r1171, [%r1352+2448];
add.s32 %r1353, %r813, 16;
ld.shared.u32 %r1172, [%r1353+2464];
add.s32 %r1354, %r813, 16;
ld.shared.u32 %r1173, [%r1354+2480];
add.s32 %r1355, %r813, 16;
ld.shared.u32 %r1174, [%r1355+2496];
add.s32 %r1356, %r813, 16;
ld.shared.u32 %r1175, [%r1356+2512];
add.s32 %r1357, %r813, 16;
ld.shared.u32 %r1176, [%r1357+2528];
add.s32 %r1358, %r813, 16;
ld.shared.u32 %r1177, [%r1358+2544];
add.s32 %r1359, %r813, 16;
ld.shared.u32 %r1178, [%r1359+2560];
ld.shared.v4.u32 {%r1179, %r1180, %r1181, %r1182}, [%r218+2448];
and.b32 %r1186, %r1180, 1056964608;
and.b32 %r1187, %r1182, 252645135;
shr.u32 %r1188, %r1180, 2;
and.b32 %r1189, %r1188, 808464432;
or.b32 %r1190, %r1189, %r1187;
and.b32 %r1191, %r1181, 1056964608;
shr.u32 %r1192, %r1182, 4;
and.b32 %r1193, %r1192, 252645135;
shr.u32 %r1194, %r1181, 2;
and.b32 %r1195, %r1194, 808464432;
or.b32 %r1196, %r1193, %r1195;
{.reg .f16 low,high;
mov.b32 {low,high},%r1179;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1179;
cvt.f32.f16 %f192, high;}
and.b32 %r1005, %r1145, 252645135;
and.b32 %r1007, %r1146, 252645135;
and.b32 %r1006, %r1171, 252645135;
and.b32 %r1008, %r1172, 252645135;
and.b32 %r1197, %r1154, 63;
and.b32 %r1198, %r1180, 63;
and.b32 %r1199, %r1155, 63;
cvt.rn.f32.s32 %f225, %r1199;
and.b32 %r1200, %r1181, 63;
cvt.rn.f32.s32 %f226, %r1200;
mov.u32 %r1001, %r1127;
mov.u32 %r1002, %r1127;
mov.u32 %r1003, %r1127;
mov.u32 %r1004, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1001, %r1002, %r1003, %r1004}, {%r1005, %r1006, %r1007, %r1008}, {%r1564, %r1563}, {%r1001, %r1002, %r1003, %r1004};
{.reg .f16 low,high;
mov.b32 {low,high},%r1548;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1547;
cvt.f32.f16 %f194, low;}
mul.lo.s32 %r1201, %r1001, %r1197;
cvt.rn.f32.s32 %f227, %r1201;
fma.rn.ftz.f32 %f228, %f193, %f227, 0f00000000;
mul.lo.s32 %r1202, %r1002, %r1197;
cvt.rn.f32.s32 %f229, %r1202;
fma.rn.ftz.f32 %f230, %f194, %f229, 0f00000000;
mul.lo.s32 %r1203, %r1003, %r1198;
cvt.rn.f32.s32 %f231, %r1203;
fma.rn.ftz.f32 %f232, %f193, %f231, 0f00000000;
mul.lo.s32 %r1204, %r1004, %r1198;
cvt.rn.f32.s32 %f233, %r1204;
fma.rn.ftz.f32 %f234, %f194, %f233, 0f00000000;
{.reg .f16 low,high;
mov.b32 {low,high},%r1548;
cvt.f32.f16 %f195, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1547;
cvt.f32.f16 %f196, high;}
fma.rn.ftz.f32 %f235, %f195, %f225, 0f00000000;
fma.rn.ftz.f32 %f236, %f196, %f225, 0f00000000;
fma.rn.ftz.f32 %f237, %f195, %f226, 0f00000000;
fma.rn.ftz.f32 %f238, %f196, %f226, 0f00000000;
shr.u32 %r1205, %r1145, 4;
and.b32 %r1023, %r1205, 252645135;
shr.u32 %r1206, %r1146, 4;
and.b32 %r1025, %r1206, 252645135;
shr.u32 %r1207, %r1171, 4;
and.b32 %r1024, %r1207, 252645135;
shr.u32 %r1208, %r1172, 4;
and.b32 %r1026, %r1208, 252645135;
shr.u32 %r1209, %r1154, 8;
and.b32 %r1210, %r1209, 63;
shr.u32 %r1211, %r1180, 8;
and.b32 %r1212, %r1211, 63;
shr.u32 %r1213, %r1155, 8;
and.b32 %r1214, %r1213, 63;
cvt.rn.f32.s32 %f239, %r1214;
shr.u32 %r1215, %r1181, 8;
and.b32 %r1216, %r1215, 63;
cvt.rn.f32.s32 %f240, %r1216;
mov.u32 %r1019, %r1127;
mov.u32 %r1020, %r1127;
mov.u32 %r1021, %r1127;
mov.u32 %r1022, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1019, %r1020, %r1021, %r1022}, {%r1023, %r1024, %r1025, %r1026}, {%r1562, %r1561}, {%r1019, %r1020, %r1021, %r1022};
{.reg .f16 low,high;
mov.b32 {low,high},%r1546;
cvt.f32.f16 %f197, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1545;
cvt.f32.f16 %f198, low;}
mul.lo.s32 %r1217, %r1019, %r1210;
cvt.rn.f32.s32 %f241, %r1217;
fma.rn.ftz.f32 %f242, %f197, %f241, %f228;
mul.lo.s32 %r1218, %r1020, %r1210;
cvt.rn.f32.s32 %f243, %r1218;
fma.rn.ftz.f32 %f244, %f198, %f243, %f230;
mul.lo.s32 %r1219, %r1021, %r1212;
cvt.rn.f32.s32 %f245, %r1219;
fma.rn.ftz.f32 %f246, %f197, %f245, %f232;
mul.lo.s32 %r1220, %r1022, %r1212;
cvt.rn.f32.s32 %f247, %r1220;
fma.rn.ftz.f32 %f248, %f198, %f247, %f234;
{.reg .f16 low,high;
mov.b32 {low,high},%r1546;
cvt.f32.f16 %f199, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1545;
cvt.f32.f16 %f200, high;}
fma.rn.ftz.f32 %f249, %f199, %f239, %f235;
fma.rn.ftz.f32 %f250, %f200, %f239, %f236;
fma.rn.ftz.f32 %f251, %f199, %f240, %f237;
fma.rn.ftz.f32 %f252, %f200, %f240, %f238;
and.b32 %r1041, %r1147, 252645135;
and.b32 %r1043, %r1148, 252645135;
and.b32 %r1042, %r1173, 252645135;
and.b32 %r1044, %r1174, 252645135;
shr.u32 %r1221, %r1154, 16;
and.b32 %r1222, %r1221, 63;
shr.u32 %r1223, %r1180, 16;
and.b32 %r1224, %r1223, 63;
shr.u32 %r1225, %r1155, 16;
and.b32 %r1226, %r1225, 63;
cvt.rn.f32.s32 %f253, %r1226;
shr.u32 %r1227, %r1181, 16;
and.b32 %r1228, %r1227, 63;
cvt.rn.f32.s32 %f254, %r1228;
mov.u32 %r1037, %r1127;
mov.u32 %r1038, %r1127;
mov.u32 %r1039, %r1127;
mov.u32 %r1040, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1037, %r1038, %r1039, %r1040}, {%r1041, %r1042, %r1043, %r1044}, {%r1560, %r1559}, {%r1037, %r1038, %r1039, %r1040};
{.reg .f16 low,high;
mov.b32 {low,high},%r1544;
cvt.f32.f16 %f201, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1543;
cvt.f32.f16 %f202, low;}
mul.lo.s32 %r1229, %r1037, %r1222;
cvt.rn.f32.s32 %f255, %r1229;
fma.rn.ftz.f32 %f256, %f201, %f255, %f242;
mul.lo.s32 %r1230, %r1038, %r1222;
cvt.rn.f32.s32 %f257, %r1230;
fma.rn.ftz.f32 %f258, %f202, %f257, %f244;
mul.lo.s32 %r1231, %r1039, %r1224;
cvt.rn.f32.s32 %f259, %r1231;
fma.rn.ftz.f32 %f260, %f201, %f259, %f246;
mul.lo.s32 %r1232, %r1040, %r1224;
cvt.rn.f32.s32 %f261, %r1232;
fma.rn.ftz.f32 %f262, %f202, %f261, %f248;
{.reg .f16 low,high;
mov.b32 {low,high},%r1544;
cvt.f32.f16 %f203, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1543;
cvt.f32.f16 %f204, high;}
fma.rn.ftz.f32 %f263, %f203, %f253, %f249;
fma.rn.ftz.f32 %f264, %f204, %f253, %f250;
fma.rn.ftz.f32 %f265, %f203, %f254, %f251;
fma.rn.ftz.f32 %f266, %f204, %f254, %f252;
shr.u32 %r1233, %r1147, 4;
and.b32 %r1059, %r1233, 252645135;
shr.u32 %r1234, %r1148, 4;
and.b32 %r1061, %r1234, 252645135;
shr.u32 %r1235, %r1173, 4;
and.b32 %r1060, %r1235, 252645135;
shr.u32 %r1236, %r1174, 4;
and.b32 %r1062, %r1236, 252645135;
shr.u32 %r1237, %r1160, 24;
shr.u32 %r1238, %r1186, 24;
shr.u32 %r1239, %r1165, 24;
cvt.rn.f32.s32 %f267, %r1239;
shr.u32 %r1240, %r1191, 24;
cvt.rn.f32.s32 %f268, %r1240;
mov.u32 %r1055, %r1127;
mov.u32 %r1056, %r1127;
mov.u32 %r1057, %r1127;
mov.u32 %r1058, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1055, %r1056, %r1057, %r1058}, {%r1059, %r1060, %r1061, %r1062}, {%r1558, %r1557}, {%r1055, %r1056, %r1057, %r1058};
{.reg .f16 low,high;
mov.b32 {low,high},%r1542;
cvt.f32.f16 %f205, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1541;
cvt.f32.f16 %f206, low;}
mul.lo.s32 %r1241, %r1055, %r1237;
cvt.rn.f32.s32 %f269, %r1241;
fma.rn.ftz.f32 %f270, %f205, %f269, %f256;
mul.lo.s32 %r1242, %r1056, %r1237;
cvt.rn.f32.s32 %f271, %r1242;
fma.rn.ftz.f32 %f272, %f206, %f271, %f258;
mul.lo.s32 %r1243, %r1057, %r1238;
cvt.rn.f32.s32 %f273, %r1243;
fma.rn.ftz.f32 %f274, %f205, %f273, %f260;
mul.lo.s32 %r1244, %r1058, %r1238;
cvt.rn.f32.s32 %f275, %r1244;
fma.rn.ftz.f32 %f276, %f206, %f275, %f262;
{.reg .f16 low,high;
mov.b32 {low,high},%r1542;
cvt.f32.f16 %f207, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1541;
cvt.f32.f16 %f208, high;}
fma.rn.ftz.f32 %f277, %f207, %f267, %f263;
fma.rn.ftz.f32 %f278, %f208, %f267, %f264;
fma.rn.ftz.f32 %f279, %f207, %f268, %f265;
fma.rn.ftz.f32 %f280, %f208, %f268, %f266;
and.b32 %r1077, %r1149, 252645135;
and.b32 %r1079, %r1150, 252645135;
and.b32 %r1078, %r1175, 252645135;
and.b32 %r1080, %r1176, 252645135;
and.b32 %r1245, %r1164, 63;
and.b32 %r1246, %r1190, 63;
and.b32 %r1247, %r1170, 63;
cvt.rn.f32.s32 %f281, %r1247;
and.b32 %r1248, %r1196, 63;
cvt.rn.f32.s32 %f282, %r1248;
mov.u32 %r1073, %r1127;
mov.u32 %r1074, %r1127;
mov.u32 %r1075, %r1127;
mov.u32 %r1076, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1073, %r1074, %r1075, %r1076}, {%r1077, %r1078, %r1079, %r1080}, {%r1556, %r1555}, {%r1073, %r1074, %r1075, %r1076};
{.reg .f16 low,high;
mov.b32 {low,high},%r1540;
cvt.f32.f16 %f209, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1539;
cvt.f32.f16 %f210, low;}
mul.lo.s32 %r1249, %r1073, %r1245;
cvt.rn.f32.s32 %f283, %r1249;
fma.rn.ftz.f32 %f284, %f209, %f283, %f270;
mul.lo.s32 %r1250, %r1074, %r1245;
cvt.rn.f32.s32 %f285, %r1250;
fma.rn.ftz.f32 %f286, %f210, %f285, %f272;
mul.lo.s32 %r1251, %r1075, %r1246;
cvt.rn.f32.s32 %f287, %r1251;
fma.rn.ftz.f32 %f288, %f209, %f287, %f274;
mul.lo.s32 %r1252, %r1076, %r1246;
cvt.rn.f32.s32 %f289, %r1252;
fma.rn.ftz.f32 %f290, %f210, %f289, %f276;
{.reg .f16 low,high;
mov.b32 {low,high},%r1540;
cvt.f32.f16 %f211, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1539;
cvt.f32.f16 %f212, high;}
fma.rn.ftz.f32 %f291, %f211, %f281, %f277;
fma.rn.ftz.f32 %f292, %f212, %f281, %f278;
fma.rn.ftz.f32 %f293, %f211, %f282, %f279;
fma.rn.ftz.f32 %f294, %f212, %f282, %f280;
shr.u32 %r1253, %r1149, 4;
and.b32 %r1095, %r1253, 252645135;
shr.u32 %r1254, %r1150, 4;
and.b32 %r1097, %r1254, 252645135;
shr.u32 %r1255, %r1175, 4;
and.b32 %r1096, %r1255, 252645135;
shr.u32 %r1256, %r1176, 4;
and.b32 %r1098, %r1256, 252645135;
shr.u32 %r1257, %r1164, 8;
and.b32 %r1258, %r1257, 63;
shr.u32 %r1259, %r1190, 8;
and.b32 %r1260, %r1259, 63;
shr.u32 %r1261, %r1170, 8;
and.b32 %r1262, %r1261, 63;
cvt.rn.f32.s32 %f295, %r1262;
shr.u32 %r1263, %r1196, 8;
and.b32 %r1264, %r1263, 63;
cvt.rn.f32.s32 %f296, %r1264;
mov.u32 %r1091, %r1127;
mov.u32 %r1092, %r1127;
mov.u32 %r1093, %r1127;
mov.u32 %r1094, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1091, %r1092, %r1093, %r1094}, {%r1095, %r1096, %r1097, %r1098}, {%r1554, %r1553}, {%r1091, %r1092, %r1093, %r1094};
{.reg .f16 low,high;
mov.b32 {low,high},%r1538;
cvt.f32.f16 %f213, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1537;
cvt.f32.f16 %f214, low;}
mul.lo.s32 %r1265, %r1091, %r1258;
cvt.rn.f32.s32 %f297, %r1265;
fma.rn.ftz.f32 %f298, %f213, %f297, %f284;
mul.lo.s32 %r1266, %r1092, %r1258;
cvt.rn.f32.s32 %f299, %r1266;
fma.rn.ftz.f32 %f300, %f214, %f299, %f286;
mul.lo.s32 %r1267, %r1093, %r1260;
cvt.rn.f32.s32 %f301, %r1267;
fma.rn.ftz.f32 %f302, %f213, %f301, %f288;
mul.lo.s32 %r1268, %r1094, %r1260;
cvt.rn.f32.s32 %f303, %r1268;
fma.rn.ftz.f32 %f304, %f214, %f303, %f290;
{.reg .f16 low,high;
mov.b32 {low,high},%r1538;
cvt.f32.f16 %f215, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1537;
cvt.f32.f16 %f216, high;}
fma.rn.ftz.f32 %f305, %f215, %f295, %f291;
fma.rn.ftz.f32 %f306, %f216, %f295, %f292;
fma.rn.ftz.f32 %f307, %f215, %f296, %f293;
fma.rn.ftz.f32 %f308, %f216, %f296, %f294;
and.b32 %r1113, %r1151, 252645135;
and.b32 %r1115, %r1152, 252645135;
and.b32 %r1114, %r1177, 252645135;
and.b32 %r1116, %r1178, 252645135;
shr.u32 %r1269, %r1164, 16;
and.b32 %r1270, %r1269, 63;
shr.u32 %r1271, %r1190, 16;
and.b32 %r1272, %r1271, 63;
shr.u32 %r1273, %r1170, 16;
and.b32 %r1274, %r1273, 63;
cvt.rn.f32.s32 %f309, %r1274;
shr.u32 %r1275, %r1196, 16;
and.b32 %r1276, %r1275, 63;
cvt.rn.f32.s32 %f310, %r1276;
mov.u32 %r1109, %r1127;
mov.u32 %r1110, %r1127;
mov.u32 %r1111, %r1127;
mov.u32 %r1112, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1109, %r1110, %r1111, %r1112}, {%r1113, %r1114, %r1115, %r1116}, {%r1552, %r1551}, {%r1109, %r1110, %r1111, %r1112};
{.reg .f16 low,high;
mov.b32 {low,high},%r1536;
cvt.f32.f16 %f217, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1535;
cvt.f32.f16 %f218, low;}
mul.lo.s32 %r1277, %r1109, %r1270;
cvt.rn.f32.s32 %f311, %r1277;
fma.rn.ftz.f32 %f312, %f217, %f311, %f298;
mul.lo.s32 %r1278, %r1110, %r1270;
cvt.rn.f32.s32 %f313, %r1278;
fma.rn.ftz.f32 %f314, %f218, %f313, %f300;
mul.lo.s32 %r1279, %r1111, %r1272;
cvt.rn.f32.s32 %f315, %r1279;
fma.rn.ftz.f32 %f316, %f217, %f315, %f302;
mul.lo.s32 %r1280, %r1112, %r1272;
cvt.rn.f32.s32 %f317, %r1280;
fma.rn.ftz.f32 %f318, %f218, %f317, %f304;
{.reg .f16 low,high;
mov.b32 {low,high},%r1536;
cvt.f32.f16 %f219, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1535;
cvt.f32.f16 %f220, high;}
fma.rn.ftz.f32 %f319, %f219, %f309, %f305;
fma.rn.ftz.f32 %f320, %f220, %f309, %f306;
fma.rn.ftz.f32 %f321, %f219, %f310, %f307;
fma.rn.ftz.f32 %f322, %f220, %f310, %f308;
shr.u32 %r1281, %r1151, 4;
and.b32 %r1131, %r1281, 252645135;
shr.u32 %r1282, %r1152, 4;
and.b32 %r1133, %r1282, 252645135;
shr.u32 %r1283, %r1177, 4;
and.b32 %r1132, %r1283, 252645135;
shr.u32 %r1284, %r1178, 4;
and.b32 %r1134, %r1284, 252645135;
shr.u32 %r1285, %r1164, 24;
shr.u32 %r1286, %r1190, 24;
shr.u32 %r1287, %r1170, 24;
cvt.rn.f32.s32 %f323, %r1287;
shr.u32 %r1288, %r1196, 24;
cvt.rn.f32.s32 %f324, %r1288;
mov.u32 %r1128, %r1127;
mov.u32 %r1129, %r1127;
mov.u32 %r1130, %r1127;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1127, %r1128, %r1129, %r1130}, {%r1131, %r1132, %r1133, %r1134}, {%r1550, %r1549}, {%r1127, %r1128, %r1129, %r1130};
{.reg .f16 low,high;
mov.b32 {low,high},%r1534;
cvt.f32.f16 %f221, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1533;
cvt.f32.f16 %f222, low;}
mul.lo.s32 %r1289, %r1127, %r1285;
cvt.rn.f32.s32 %f325, %r1289;
fma.rn.ftz.f32 %f326, %f221, %f325, %f312;
mul.lo.s32 %r1290, %r1128, %r1285;
cvt.rn.f32.s32 %f327, %r1290;
fma.rn.ftz.f32 %f328, %f222, %f327, %f314;
mul.lo.s32 %r1291, %r1129, %r1286;
cvt.rn.f32.s32 %f329, %r1291;
fma.rn.ftz.f32 %f330, %f221, %f329, %f316;
mul.lo.s32 %r1292, %r1130, %r1286;
cvt.rn.f32.s32 %f331, %r1292;
fma.rn.ftz.f32 %f332, %f222, %f331, %f318;
{.reg .f16 low,high;
mov.b32 {low,high},%r1534;
cvt.f32.f16 %f223, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r1533;
cvt.f32.f16 %f224, high;}
fma.rn.ftz.f32 %f333, %f223, %f323, %f319;
fma.rn.ftz.f32 %f334, %f224, %f323, %f320;
fma.rn.ftz.f32 %f335, %f223, %f324, %f321;
fma.rn.ftz.f32 %f336, %f224, %f324, %f322;
mul.ftz.f32 %f337, %f189, %f326;
mul.ftz.f32 %f338, %f190, %f333;
sub.ftz.f32 %f339, %f337, %f338;
add.ftz.f32 %f376, %f5, %f339;
mul.ftz.f32 %f340, %f189, %f328;
mul.ftz.f32 %f341, %f190, %f334;
sub.ftz.f32 %f342, %f340, %f341;
add.ftz.f32 %f375, %f6, %f342;
mul.ftz.f32 %f343, %f191, %f330;
mul.ftz.f32 %f344, %f192, %f335;
sub.ftz.f32 %f345, %f343, %f344;
add.ftz.f32 %f374, %f7, %f345;
mul.ftz.f32 %f346, %f191, %f332;
mul.ftz.f32 %f347, %f192, %f336;
sub.ftz.f32 %f348, %f346, %f347;
add.ftz.f32 %f373, %f8, %f348;
@%p5 bra $L__BB21_12;
ld.global.nc.v4.u32 {%r1564, %r1563, %r1562, %r1561}, [%rd18+2304];
ld.global.nc.v4.u32 {%r1560, %r1559, %r1558, %r1557}, [%rd18+2816];
ld.global.nc.v4.u32 {%r1556, %r1555, %r1554, %r1553}, [%rd18+3328];
ld.global.nc.v4.u32 {%r1552, %r1551, %r1550, %r1549}, [%rd18+3840];
ld.global.nc.v4.u32 {%r1548, %r1547, %r1546, %r1545}, [%rd19+2304];
ld.global.nc.v4.u32 {%r1544, %r1543, %r1542, %r1541}, [%rd19+2320];
ld.global.nc.v4.u32 {%r1540, %r1539, %r1538, %r1537}, [%rd19+2336];
ld.global.nc.v4.u32 {%r1536, %r1535, %r1534, %r1533}, [%rd19+2352];
$L__BB21_12:
setp.lt.s32 %p22, %r1435, %r353;
bar.warp.sync -1;
add.s32 %r1500, %r1500, 1;
add.s32 %r1435, %r1435, 8;
add.s64 %rd175, %rd175, 18432;
add.s64 %rd174, %rd174, 1152;
@%p22 bra $L__BB21_6;
$L__BB21_13:
cp.async.wait_all;
bar.sync 0;
setp.eq.s32 %p8, %r1, 0;
@%p8 bra $L__BB21_15;
mov.u32 %r1326, %tid.x;
shl.b32 %r1328, %r1, 7;
add.s32 %r1329, %r1326, %r1328;
shl.b32 %r1330, %r1329, 2;
mov.u32 %r1331, data_mmq_few;
add.s32 %r1332, %r1331, %r1330;
st.shared.f32 [%r1332+-512], %f376;
st.shared.f32 [%r1332+-384], %f375;
st.shared.f32 [%r1332+-256], %f374;
st.shared.f32 [%r1332+-128], %f373;
$L__BB21_15:
setp.ne.s32 %p9, %r1, 0;
bar.sync 0;
@%p9 bra $L__BB21_24;
ld.param.u64 %rd173, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_4];
ld.param.u32 %r1368, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_9];
ld.param.u32 %r1367, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_7];
mov.u32 %r1366, %ctaid.y;
ld.param.u32 %r1365, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_12];
mov.u32 %r1364, %ctaid.z;
ld.param.u32 %r1363, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_15];
ld.param.u32 %r1362, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_6];
mov.u32 %r1361, %ctaid.x;
shl.b32 %r1360, %r1361, 4;
mov.u32 %r1334, %tid.x;
shl.b32 %r1335, %r1334, 2;
mov.u32 %r1336, data_mmq_few;
add.s32 %r1337, %r1336, %r1335;
ld.shared.f32 %f349, [%r1337];
add.ftz.f32 %f350, %f349, %f376;
ld.shared.f32 %f351, [%r1337+128];
add.ftz.f32 %f352, %f351, %f375;
ld.shared.f32 %f353, [%r1337+256];
add.ftz.f32 %f354, %f353, %f374;
ld.shared.f32 %f355, [%r1337+384];
add.ftz.f32 %f356, %f355, %f373;
ld.shared.f32 %f357, [%r1337+512];
add.ftz.f32 %f358, %f357, %f350;
ld.shared.f32 %f359, [%r1337+640];
add.ftz.f32 %f360, %f359, %f352;
ld.shared.f32 %f361, [%r1337+768];
add.ftz.f32 %f362, %f361, %f354;
ld.shared.f32 %f363, [%r1337+896];
add.ftz.f32 %f364, %f363, %f356;
ld.shared.f32 %f365, [%r1337+1024];
add.ftz.f32 %f17, %f365, %f358;
ld.shared.f32 %f366, [%r1337+1152];
add.ftz.f32 %f18, %f366, %f360;
ld.shared.f32 %f367, [%r1337+1280];
add.ftz.f32 %f19, %f367, %f362;
ld.shared.f32 %f368, [%r1337+1408];
add.ftz.f32 %f20, %f368, %f364;
shr.u32 %r1338, %r1334, 2;
add.s32 %r349, %r1360, %r1338;
shl.b32 %r1341, %r1334, 1;
and.b32 %r350, %r1341, 6;
mul.wide.s32 %rd157, %r1363, %r1364;
mul.wide.s32 %rd158, %r1365, %r1366;
add.s64 %rd22, %rd157, %rd158;
setp.ge.s32 %p10, %r349, %r1362;
setp.ge.s32 %p11, %r350, %r1367;
cvt.u64.u32 %rd159, %r350;
cvt.s64.s32 %rd23, %r1368;
mul.lo.s64 %rd160, %rd159, %rd23;
cvt.s64.s32 %rd161, %r349;
add.s64 %rd162, %rd22, %rd160;
add.s64 %rd163, %rd162, %rd161;
cvta.to.global.u64 %rd164, %rd173;
shl.b64 %rd165, %rd163, 2;
add.s64 %rd24, %rd164, %rd165;
or.pred %p12, %p11, %p10;
@%p12 bra $L__BB21_18;
st.global.f32 [%rd24], %f17;
$L__BB21_18:
ld.param.u32 %r1369, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_7];
add.s32 %r351, %r350, 1;
setp.ge.s32 %p14, %r351, %r1369;
cvt.u64.u32 %rd166, %r351;
mul.lo.s64 %rd167, %rd166, %rd23;
add.s64 %rd168, %rd22, %rd167;
add.s64 %rd170, %rd168, %rd161;
shl.b64 %rd172, %rd170, 2;
add.s64 %rd25, %rd164, %rd172;
or.pred %p15, %p14, %p10;
@%p15 bra $L__BB21_20;
st.global.f32 [%rd25], %f18;
$L__BB21_20:
ld.param.u32 %r1370, [_Z13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi_param_6];
add.s32 %r352, %r349, 8;
setp.ge.s32 %p17, %r352, %r1370;
or.pred %p18, %p11, %p17;
@%p18 bra $L__BB21_22;
st.global.f32 [%rd24+32], %f19;
$L__BB21_22:
or.pred %p21, %p14, %p17;
@%p21 bra $L__BB21_24;
st.global.f32 [%rd25+32], %f20;
$L__BB21_24:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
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
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<36>;
.reg .b16 %rs<11>;
.reg .f32 %f<298>;
.reg .b32 %r<750>;
.reg .b64 %rd<202>;
ld.param.u64 %rd48, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u64 %rd49, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1];
ld.param.u64 %rd50, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd51, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd52, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd53, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r32, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r33, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r34, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r35, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r42, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r43, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
)PTX"
R"PTX(ld.param.u32 %r44, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r48, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r49, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r50, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
ld.param.u32 %r46, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r45, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r41, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u32 %r40, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r39, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r37, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r36, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u32 %r31, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
mov.u32 %r1, %tid.y;
shl.b32 %r51, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r51, %r2;
setp.gt.s32 %p1, %r3, 7;
shl.b32 %r52, %r3, 2;
mov.u32 %r53, ids_dst_shared;
add.s32 %r4, %r53, %r52;
@%p1 bra $L__BB48_2;
st.shared.u32 [%r4], %r3;
$L__BB48_2:
bar.sync 0;
mov.u32 %r54, %ctaid.z;
mul.hi.u32 %r55, %r54, %r39;
add.s32 %r56, %r55, %r54;
shr.u32 %r5, %r56, %r40;
mul.lo.s32 %r57, %r5, %r41;
sub.s32 %r745, %r54, %r57;
mov.u32 %r58, %ctaid.x;
shl.b32 %r746, %r58, 3;
add.s32 %r59, %r746, 8;
min.s32 %r747, %r59, %r32;
mul.lo.s32 %r60, %r5, %r49;
mad.lo.s32 %r748, %r745, %r43, %r60;
mul.wide.s32 %rd54, %r5, %r50;
mul.wide.s32 %rd55, %r745, %r44;
cvt.s64.s32 %rd1, %r58;
mul.wide.s32 %rd56, %r58, %r35;
shl.b64 %rd57, %rd56, 3;
add.s64 %rd58, %rd54, %rd57;
add.s64 %rd201, %rd58, %rd55;
setp.eq.s64 %p2, %rd51, 0;
@%p2 bra $L__BB48_7;
cvta.to.global.u64 %rd59, %rd52;
shl.b64 %rd60, %rd1, 4;
add.s64 %rd3, %rd59, %rd60;
ld.global.nc.u32 %r747, [%rd3+8];
ld.global.nc.u32 %r746, [%rd3+4];
setp.eq.s32 %p3, %r746, %r747;
@%p3 bra $L__BB48_35;
ld.global.nc.u32 %r745, [%rd3];
@%p1 bra $L__BB48_6;
add.s32 %r61, %r746, %r3;
cvta.to.global.u64 %rd61, %rd51;
mul.wide.s32 %rd62, %r61, 4;
add.s64 %rd63, %rd61, %rd62;
ld.global.nc.u32 %r62, [%rd63];
st.shared.u32 [%r4], %r62;
$L__BB48_6:
bar.sync 0;
mov.u64 %rd201, 0;
mov.u32 %r748, 0;
$L__BB48_7:
mov.u32 %r64, %ctaid.y;
shl.b32 %r18, %r64, 6;
cvt.s64.s32 %rd65, %r18;
add.s64 %rd5, %rd201, %rd65;
sub.s32 %r19, %r747, %r746;
setp.gt.s32 %p5, %r31, 0;
@%p5 bra $L__BB48_9;
bra.uni $L__BB48_8;
$L__BB48_9:
cvta.to.global.u64 %rd66, %rd49;
cvta.to.global.u64 %rd67, %rd48;
mad.lo.s32 %r66, %r746, 36, %r748;
cvt.s64.s32 %rd6, %r66;
mul.lo.s32 %r67, %r18, %r33;
mul.hi.u32 %r68, %r5, %r45;
add.s32 %r69, %r68, %r5;
shr.u32 %r70, %r69, %r46;
mad.lo.s32 %r71, %r70, %r48, %r67;
mul.hi.u32 %r72, %r745, %r36;
add.s32 %r73, %r72, %r745;
shr.u32 %r74, %r73, %r37;
mad.lo.s32 %r20, %r74, %r42, %r71;
shr.u32 %r75, %r2, 1;
shl.b32 %r76, %r1, 4;
add.s32 %r77, %r76, %r75;
and.b32 %r78, %r77, 127;
shr.u32 %r79, %r78, 4;
and.b32 %r80, %r77, 7;
bfi.b32 %r81, %r79, %r80, 3, 29;
mul.lo.s32 %r82, %r81, %r33;
cvt.s64.s32 %rd7, %r82;
shl.b32 %r83, %r2, 2;
and.b32 %r84, %r83, 4;
mad.lo.s32 %r85, %r78, 76, %r84;
mul.lo.s32 %r86, %r1, 1216;
cvt.s64.s32 %rd68, %r86;
and.b32 %r87, %r2, 15;
shr.u32 %r88, %r2, 2;
and.b32 %r89, %r88, 1073741820;
mad.lo.s32 %r90, %r87, 76, %r89;
cvt.u64.u32 %rd69, %r90;
shr.s32 %r91, %r1, 31;
shr.u32 %r92, %r91, 29;
add.s32 %r93, %r1, %r92;
shr.u32 %r94, %r93, 3;
and.b32 %r95, %r94, 1;
setp.eq.b32 %p6, %r95, 1;
mov.u32 %r65, 0;
selp.b64 %rd8, %rd66, %rd67, %p6;
shr.u32 %r96, %r91, 28;
add.s32 %r97, %r1, %r96;
shr.s32 %r98, %r97, 4;
shl.b32 %r99, %r98, 3;
and.b32 %r100, %r93, -8;
sub.s32 %r101, %r1, %r100;
add.s32 %r102, %r99, %r101;
mul.lo.s32 %r103, %r102, %r33;
cvt.s64.s32 %rd9, %r103;
shr.s32 %r104, %r2, 31;
shr.u32 %r105, %r104, 29;
add.s32 %r106, %r2, %r105;
shl.b32 %r107, %r106, 1;
and.b32 %r108, %r107, 1073741808;
and.b32 %r109, %r106, -8;
sub.s32 %r110, %r2, %r109;
mad.lo.s32 %r111, %r1, 76, %r110;
add.s32 %r112, %r111, %r108;
shl.b32 %r113, %r112, 2;
mov.u32 %r114, data_mul_mat_q;
add.s32 %r115, %r114, %r113;
add.s32 %r116, %r1, 8;
shr.s32 %r117, %r116, 31;
shr.u32 %r118, %r117, 29;
add.s32 %r119, %r116, %r118;
shr.u32 %r120, %r119, 3;
and.b32 %r121, %r120, 1;
setp.eq.b32 %p7, %r121, 1;
selp.b64 %rd10, %rd66, %rd67, %p7;
shr.u32 %r122, %r117, 28;
add.s32 %r123, %r116, %r122;
shr.s32 %r124, %r123, 4;
shl.b32 %r125, %r124, 3;
and.b32 %r126, %r119, -8;
sub.s32 %r127, %r116, %r126;
add.s32 %r128, %r125, %r127;
mul.lo.s32 %r129, %r128, %r33;
cvt.s64.s32 %rd11, %r129;
add.s32 %r130, %r1, 16;
shr.s32 %r131, %r130, 31;
shr.u32 %r132, %r131, 29;
add.s32 %r133, %r130, %r132;
shr.u32 %r134, %r133, 3;
and.b32 %r135, %r134, 1;
setp.eq.b32 %p8, %r135, 1;
selp.b64 %rd12, %rd66, %rd67, %p8;
shr.u32 %r136, %r131, 28;
add.s32 %r137, %r130, %r136;
shr.s32 %r138, %r137, 4;
shl.b32 %r139, %r138, 3;
and.b32 %r140, %r133, -8;
sub.s32 %r141, %r130, %r140;
add.s32 %r142, %r139, %r141;
mul.lo.s32 %r143, %r142, %r33;
cvt.s64.s32 %rd13, %r143;
add.s32 %r144, %r1, 24;
shr.s32 %r145, %r144, 31;
shr.u32 %r146, %r145, 29;
add.s32 %r147, %r144, %r146;
shr.u32 %r148, %r147, 3;
and.b32 %r149, %r148, 1;
setp.eq.b32 %p9, %r149, 1;
selp.b64 %rd14, %rd66, %rd67, %p9;
shr.u32 %r150, %r145, 28;
add.s32 %r151, %r144, %r150;
shr.s32 %r152, %r151, 4;
shl.b32 %r153, %r152, 3;
and.b32 %r154, %r147, -8;
sub.s32 %r155, %r144, %r154;
add.s32 %r156, %r153, %r155;
mul.lo.s32 %r157, %r156, %r33;
cvt.s64.s32 %rd15, %r157;
add.s32 %r158, %r1, 32;
shr.s32 %r159, %r158, 31;
shr.u32 %r160, %r159, 29;
add.s32 %r161, %r158, %r160;
shr.u32 %r162, %r161, 3;
and.b32 %r163, %r162, 1;
setp.eq.b32 %p10, %r163, 1;
selp.b64 %rd16, %rd66, %rd67, %p10;
shr.u32 %r164, %r159, 28;
add.s32 %r165, %r158, %r164;
shr.s32 %r166, %r165, 4;
shl.b32 %r167, %r166, 3;
and.b32 %r168, %r161, -8;
sub.s32 %r169, %r158, %r168;
add.s32 %r170, %r167, %r169;
mul.lo.s32 %r171, %r170, %r33;
cvt.s64.s32 %rd17, %r171;
add.s32 %r172, %r1, 40;
shr.s32 %r173, %r172, 31;
shr.u32 %r174, %r173, 29;
add.s32 %r175, %r172, %r174;
shr.u32 %r176, %r175, 3;
and.b32 %r177, %r176, 1;
setp.eq.b32 %p11, %r177, 1;
selp.b64 %rd18, %rd66, %rd67, %p11;
shr.u32 %r178, %r173, 28;
add.s32 %r179, %r172, %r178;
shr.s32 %r180, %r179, 4;
shl.b32 %r181, %r180, 3;
and.b32 %r182, %r175, -8;
sub.s32 %r183, %r172, %r182;
add.s32 %r184, %r181, %r183;
mul.lo.s32 %r185, %r184, %r33;
cvt.s64.s32 %rd19, %r185;
add.s32 %r186, %r1, 48;
shr.s32 %r187, %r186, 31;
shr.u32 %r188, %r187, 29;
add.s32 %r189, %r186, %r188;
shr.u32 %r190, %r189, 3;
and.b32 %r191, %r190, 1;
setp.eq.b32 %p12, %r191, 1;
selp.b64 %rd20, %rd66, %rd67, %p12;
shr.u32 %r192, %r187, 28;
add.s32 %r193, %r186, %r192;
shr.s32 %r194, %r193, 4;
shl.b32 %r195, %r194, 3;
and.b32 %r196, %r189, -8;
sub.s32 %r197, %r186, %r196;
add.s32 %r198, %r195, %r197;
mul.lo.s32 %r199, %r198, %r33;
cvt.s64.s32 %rd21, %r199;
add.s32 %r200, %r1, 56;
shr.s32 %r201, %r200, 31;
shr.u32 %r202, %r201, 29;
add.s32 %r203, %r200, %r202;
shr.u32 %r204, %r203, 3;
and.b32 %r205, %r204, 1;
setp.eq.b32 %p13, %r205, 1;
selp.b64 %rd22, %rd66, %rd67, %p13;
shr.u32 %r206, %r201, 28;
add.s32 %r207, %r200, %r206;
shr.s32 %r208, %r207, 4;
shl.b32 %r209, %r208, 3;
and.b32 %r210, %r203, -8;
sub.s32 %r211, %r200, %r210;
add.s32 %r212, %r209, %r211;
mul.lo.s32 %r213, %r212, %r33;
cvt.s64.s32 %rd23, %r213;
add.s32 %r214, %r1, 64;
shr.s32 %r215, %r214, 31;
shr.u32 %r216, %r215, 29;
add.s32 %r217, %r214, %r216;
shr.u32 %r218, %r217, 3;
and.b32 %r219, %r218, 1;
setp.eq.b32 %p14, %r219, 1;
selp.b64 %rd24, %rd66, %rd67, %p14;
shr.u32 %r220, %r215, 28;
add.s32 %r221, %r214, %r220;
shr.s32 %r222, %r221, 4;
shl.b32 %r223, %r222, 3;
and.b32 %r224, %r217, -8;
sub.s32 %r225, %r214, %r224;
add.s32 %r226, %r223, %r225;
mul.lo.s32 %r227, %r226, %r33;
cvt.s64.s32 %rd25, %r227;
add.s32 %r228, %r1, 72;
shr.s32 %r229, %r228, 31;
shr.u32 %r230, %r229, 29;
add.s32 %r231, %r228, %r230;
shr.u32 %r232, %r231, 3;
and.b32 %r233, %r232, 1;
setp.eq.b32 %p15, %r233, 1;
selp.b64 %rd26, %rd66, %rd67, %p15;
shr.u32 %r234, %r229, 28;
add.s32 %r235, %r228, %r234;
shr.s32 %r236, %r235, 4;
shl.b32 %r237, %r236, 3;
and.b32 %r238, %r231, -8;
sub.s32 %r239, %r228, %r238;
add.s32 %r240, %r237, %r239;
mul.lo.s32 %r241, %r240, %r33;
cvt.s64.s32 %rd27, %r241;
add.s32 %r242, %r1, 80;
shr.s32 %r243, %r242, 31;
shr.u32 %r244, %r243, 29;
add.s32 %r245, %r242, %r244;
shr.u32 %r246, %r245, 3;
and.b32 %r247, %r246, 1;
setp.eq.b32 %p16, %r247, 1;
selp.b64 %rd28, %rd66, %rd67, %p16;
shr.u32 %r248, %r243, 28;
add.s32 %r249, %r242, %r248;
shr.s32 %r250, %r249, 4;
shl.b32 %r251, %r250, 3;
and.b32 %r252, %r245, -8;
sub.s32 %r253, %r242, %r252;
add.s32 %r254, %r251, %r253;
mul.lo.s32 %r255, %r254, %r33;
cvt.s64.s32 %rd29, %r255;
add.s32 %r256, %r1, 88;
shr.s32 %r257, %r256, 31;
shr.u32 %r258, %r257, 29;
add.s32 %r259, %r256, %r258;
shr.u32 %r260, %r259, 3;
and.b32 %r261, %r260, 1;
setp.eq.b32 %p17, %r261, 1;
selp.b64 %rd30, %rd66, %rd67, %p17;
shr.u32 %r262, %r257, 28;
add.s32 %r263, %r256, %r262;
shr.s32 %r264, %r263, 4;
shl.b32 %r265, %r264, 3;
and.b32 %r266, %r259, -8;
sub.s32 %r267, %r256, %r266;
add.s32 %r268, %r265, %r267;
mul.lo.s32 %r269, %r268, %r33;
cvt.s64.s32 %rd31, %r269;
add.s32 %r270, %r1, 96;
shr.s32 %r271, %r270, 31;
shr.u32 %r272, %r271, 29;
add.s32 %r273, %r270, %r272;
shr.u32 %r274, %r273, 3;
and.b32 %r275, %r274, 1;
setp.eq.b32 %p18, %r275, 1;
selp.b64 %rd32, %rd66, %rd67, %p18;
shr.u32 %r276, %r271, 28;
add.s32 %r277, %r270, %r276;
shr.s32 %r278, %r277, 4;
shl.b32 %r279, %r278, 3;
and.b32 %r280, %r273, -8;
sub.s32 %r281, %r270, %r280;
add.s32 %r282, %r279, %r281;
mul.lo.s32 %r283, %r282, %r33;
cvt.s64.s32 %rd33, %r283;
add.s32 %r284, %r1, 104;
shr.s32 %r285, %r284, 31;
shr.u32 %r286, %r285, 29;
add.s32 %r287, %r284, %r286;
shr.u32 %r288, %r287, 3;
and.b32 %r289, %r288, 1;
setp.eq.b32 %p19, %r289, 1;
selp.b64 %rd34, %rd66, %rd67, %p19;
shr.u32 %r290, %r285, 28;
add.s32 %r291, %r284, %r290;
shr.s32 %r292, %r291, 4;
shl.b32 %r293, %r292, 3;
and.b32 %r294, %r287, -8;
sub.s32 %r295, %r284, %r294;
add.s32 %r296, %r293, %r295;
mul.lo.s32 %r297, %r296, %r33;
cvt.s64.s32 %rd35, %r297;
add.s32 %r298, %r1, 112;
shr.s32 %r299, %r298, 31;
shr.u32 %r300, %r299, 29;
add.s32 %r301, %r298, %r300;
shr.u32 %r302, %r301, 3;
and.b32 %r303, %r302, 1;
setp.eq.b32 %p20, %r303, 1;
selp.b64 %rd36, %rd66, %rd67, %p20;
shr.u32 %r304, %r299, 28;
add.s32 %r305, %r298, %r304;
shr.s32 %r306, %r305, 4;
shl.b32 %r307, %r306, 3;
and.b32 %r308, %r301, -8;
sub.s32 %r309, %r298, %r308;
add.s32 %r310, %r307, %r309;
mul.lo.s32 %r311, %r310, %r33;
cvt.s64.s32 %rd37, %r311;
add.s32 %r312, %r1, 120;
shr.s32 %r313, %r312, 31;
shr.u32 %r314, %r313, 29;
add.s32 %r315, %r312, %r314;
shr.u32 %r316, %r315, 3;
and.b32 %r317, %r316, 1;
setp.eq.b32 %p21, %r317, 1;
selp.b64 %rd38, %rd66, %rd67, %p21;
shr.u32 %r318, %r313, 28;
add.s32 %r319, %r312, %r318;
shr.s32 %r320, %r319, 4;
shl.b32 %r321, %r320, 3;
and.b32 %r322, %r315, -8;
sub.s32 %r323, %r312, %r322;
add.s32 %r324, %r321, %r323;
mul.lo.s32 %r325, %r324, %r33;
cvt.s64.s32 %rd39, %r325;
shl.b32 %r326, %r85, 2;
add.s32 %r22, %r114, %r326;
add.s64 %rd70, %rd69, %rd68;
shl.b64 %rd71, %rd70, 2;
{ .reg .b64 %tmp;
cvt.u64.u32 %tmp, %r114;
cvta.shared.u64 %rd72, %tmp; }
add.s64 %rd73, %rd72, %rd71;
add.s64 %rd40, %rd73, 2080;
add.s64 %rd41, %rd73, 2112;
add.s64 %rd42, %rd73, 2144;
add.s64 %rd43, %rd73, 2176;
add.s64 %rd44, %rd73, 2208;
add.s64 %rd45, %rd73, 2240;
add.s64 %rd46, %rd73, 2272;
add.s64 %rd47, %rd73, 2304;
mov.f32 %f9, 0f00000000;
cvta.to.global.u64 %rd163, %rd50;
mov.f32 %f10, %f9;
mov.f32 %f11, %f9;
mov.f32 %f12, %f9;
mov.u32 %r749, %r65;
$L__BB48_10:
and.b32 %r563, %r77, 8;
setp.eq.s32 %p22, %r563, 0;
selp.b64 %rd84, %rd67, %rd66, %p22;
add.s32 %r564, %r20, %r749;
cvt.s64.s32 %rd85, %r564;
add.s64 %rd86, %rd9, %rd85;
mul.lo.s64 %rd87, %rd86, 144;
add.s64 %rd88, %rd8, %rd87;
mul.wide.s32 %rd89, %r2, 4;
add.s64 %rd90, %rd88, %rd89;
ld.global.nc.u32 %r565, [%rd90+16];
and.b32 %r566, %r565, 252645135;
add.s32 %r699, %r115, 2080;
st.shared.u32 [%r699], %r566;
shr.u32 %r567, %r565, 4;
and.b32 %r568, %r567, 252645135;
add.s32 %r700, %r115, 2080;
st.shared.u32 [%r700+32], %r568;
add.s64 %rd91, %rd11, %rd85;
mul.lo.s64 %rd92, %rd91, 144;
add.s64 %rd93, %rd10, %rd92;
add.s64 %rd94, %rd93, %rd89;
ld.global.nc.u32 %r569, [%rd94+16];
and.b32 %r570, %r569, 252645135;
add.s32 %r701, %r115, 2080;
st.shared.u32 [%r701+2432], %r570;
shr.u32 %r571, %r569, 4;
and.b32 %r572, %r571, 252645135;
add.s32 %r702, %r115, 2080;
st.shared.u32 [%r702+2464], %r572;
add.s64 %rd95, %rd13, %rd85;
mul.lo.s64 %rd96, %rd95, 144;
add.s64 %rd97, %rd12, %rd96;
add.s64 %rd98, %rd97, %rd89;
ld.global.nc.u32 %r573, [%rd98+16];
and.b32 %r574, %r573, 252645135;
add.s32 %r703, %r115, 2080;
st.shared.u32 [%r703+4864], %r574;
shr.u32 %r575, %r573, 4;
and.b32 %r576, %r575, 252645135;
add.s32 %r704, %r115, 2080;
st.shared.u32 [%r704+4896], %r576;
add.s64 %rd99, %rd15, %rd85;
mul.lo.s64 %rd100, %rd99, 144;
add.s64 %rd101, %rd14, %rd100;
add.s64 %rd102, %rd101, %rd89;
ld.global.nc.u32 %r577, [%rd102+16];
and.b32 %r578, %r577, 252645135;
add.s32 %r705, %r115, 2080;
st.shared.u32 [%r705+7296], %r578;
shr.u32 %r579, %r577, 4;
and.b32 %r580, %r579, 252645135;
add.s32 %r706, %r115, 2080;
st.shared.u32 [%r706+7328], %r580;
add.s64 %rd103, %rd17, %rd85;
mul.lo.s64 %rd104, %rd103, 144;
add.s64 %rd105, %rd16, %rd104;
add.s64 %rd106, %rd105, %rd89;
ld.global.nc.u32 %r581, [%rd106+16];
and.b32 %r582, %r581, 252645135;
add.s32 %r707, %r115, 2080;
st.shared.u32 [%r707+9728], %r582;
shr.u32 %r583, %r581, 4;
and.b32 %r584, %r583, 252645135;
add.s32 %r708, %r115, 2080;
st.shared.u32 [%r708+9760], %r584;
add.s64 %rd107, %rd19, %rd85;
mul.lo.s64 %rd108, %rd107, 144;
add.s64 %rd109, %rd18, %rd108;
add.s64 %rd110, %rd109, %rd89;
ld.global.nc.u32 %r585, [%rd110+16];
and.b32 %r586, %r585, 252645135;
add.s32 %r709, %r115, 2080;
st.shared.u32 [%r709+12160], %r586;
shr.u32 %r587, %r585, 4;
and.b32 %r588, %r587, 252645135;
add.s32 %r710, %r115, 2080;
st.shared.u32 [%r710+12192], %r588;
add.s64 %rd111, %rd21, %rd85;
mul.lo.s64 %rd112, %rd111, 144;
add.s64 %rd113, %rd20, %rd112;
add.s64 %rd114, %rd113, %rd89;
ld.global.nc.u32 %r589, [%rd114+16];
and.b32 %r590, %r589, 252645135;
add.s32 %r711, %r115, 2080;
st.shared.u32 [%r711+14592], %r590;
shr.u32 %r591, %r589, 4;
and.b32 %r592, %r591, 252645135;
add.s32 %r712, %r115, 2080;
st.shared.u32 [%r712+14624], %r592;
add.s64 %rd115, %rd23, %rd85;
mul.lo.s64 %rd116, %rd115, 144;
add.s64 %rd117, %rd22, %rd116;
add.s64 %rd118, %rd117, %rd89;
ld.global.nc.u32 %r593, [%rd118+16];
and.b32 %r594, %r593, 252645135;
add.s32 %r713, %r115, 2080;
st.shared.u32 [%r713+17024], %r594;
shr.u32 %r595, %r593, 4;
and.b32 %r596, %r595, 252645135;
add.s32 %r714, %r115, 2080;
st.shared.u32 [%r714+17056], %r596;
add.s64 %rd119, %rd25, %rd85;
mul.lo.s64 %rd120, %rd119, 144;
add.s64 %rd121, %rd24, %rd120;
add.s64 %rd122, %rd121, %rd89;
ld.global.nc.u32 %r597, [%rd122+16];
and.b32 %r598, %r597, 252645135;
add.s32 %r715, %r115, 2080;
st.shared.u32 [%r715+19456], %r598;
shr.u32 %r599, %r597, 4;
and.b32 %r600, %r599, 252645135;
add.s32 %r716, %r115, 2080;
st.shared.u32 [%r716+19488], %r600;
add.s64 %rd123, %rd27, %rd85;
mul.lo.s64 %rd124, %rd123, 144;
add.s64 %rd125, %rd26, %rd124;
add.s64 %rd126, %rd125, %rd89;
ld.global.nc.u32 %r601, [%rd126+16];
and.b32 %r602, %r601, 252645135;
add.s32 %r717, %r115, 2080;
st.shared.u32 [%r717+21888], %r602;
shr.u32 %r603, %r601, 4;
and.b32 %r604, %r603, 252645135;
add.s32 %r718, %r115, 2080;
st.shared.u32 [%r718+21920], %r604;
add.s64 %rd127, %rd29, %rd85;
mul.lo.s64 %rd128, %rd127, 144;
add.s64 %rd129, %rd28, %rd128;
add.s64 %rd130, %rd129, %rd89;
ld.global.nc.u32 %r605, [%rd130+16];
and.b32 %r606, %r605, 252645135;
add.s32 %r719, %r115, 2080;
st.shared.u32 [%r719+24320], %r606;
shr.u32 %r607, %r605, 4;
and.b32 %r608, %r607, 252645135;
add.s32 %r720, %r115, 2080;
st.shared.u32 [%r720+24352], %r608;
add.s64 %rd131, %rd31, %rd85;
mul.lo.s64 %rd132, %rd131, 144;
add.s64 %rd133, %rd30, %rd132;
add.s64 %rd134, %rd133, %rd89;
ld.global.nc.u32 %r609, [%rd134+16];
and.b32 %r610, %r609, 252645135;
add.s32 %r721, %r115, 2080;
st.shared.u32 [%r721+26752], %r610;
shr.u32 %r611, %r609, 4;
and.b32 %r612, %r611, 252645135;
add.s32 %r722, %r115, 2080;
st.shared.u32 [%r722+26784], %r612;
add.s64 %rd135, %rd33, %rd85;
mul.lo.s64 %rd136, %rd135, 144;
add.s64 %rd137, %rd32, %rd136;
add.s64 %rd138, %rd137, %rd89;
ld.global.nc.u32 %r613, [%rd138+16];
and.b32 %r614, %r613, 252645135;
add.s32 %r723, %r115, 2080;
st.shared.u32 [%r723+29184], %r614;
shr.u32 %r615, %r613, 4;
and.b32 %r616, %r615, 252645135;
add.s32 %r724, %r115, 2080;
st.shared.u32 [%r724+29216], %r616;
add.s64 %rd139, %rd35, %rd85;
mul.lo.s64 %rd140, %rd139, 144;
add.s64 %rd141, %rd34, %rd140;
add.s64 %rd142, %rd141, %rd89;
ld.global.nc.u32 %r617, [%rd142+16];
and.b32 %r618, %r617, 252645135;
add.s32 %r725, %r115, 2080;
st.shared.u32 [%r725+31616], %r618;
shr.u32 %r619, %r617, 4;
and.b32 %r620, %r619, 252645135;
add.s32 %r726, %r115, 2080;
st.shared.u32 [%r726+31648], %r620;
add.s64 %rd143, %rd37, %rd85;
mul.lo.s64 %rd144, %rd143, 144;
add.s64 %rd145, %rd36, %rd144;
add.s64 %rd146, %rd145, %rd89;
ld.global.nc.u32 %r621, [%rd146+16];
and.b32 %r622, %r621, 252645135;
add.s32 %r727, %r115, 2080;
st.shared.u32 [%r727+34048], %r622;
shr.u32 %r623, %r621, 4;
and.b32 %r624, %r623, 252645135;
add.s32 %r728, %r115, 2080;
st.shared.u32 [%r728+34080], %r624;
add.s64 %rd147, %rd39, %rd85;
mul.lo.s64 %rd148, %rd147, 144;
add.s64 %rd149, %rd38, %rd148;
add.s64 %rd150, %rd149, %rd89;
ld.global.nc.u32 %r625, [%rd150+16];
and.b32 %r626, %r625, 252645135;
add.s32 %r729, %r115, 2080;
st.shared.u32 [%r729+36480], %r626;
shr.u32 %r627, %r625, 4;
and.b32 %r628, %r627, 252645135;
add.s32 %r730, %r115, 2080;
st.shared.u32 [%r730+36512], %r628;
add.s64 %rd151, %rd85, %rd7;
mul.lo.s64 %rd152, %rd151, 144;
add.s64 %rd153, %rd84, %rd152;
add.s64 %rd154, %rd153, 4;
and.b32 %r629, %r2, 1;
add.s32 %r630, %r629, %r629;
mul.wide.u32 %rd155, %r630, 4;
add.s64 %rd156, %rd154, %rd155;
ld.global.nc.u32 %r631, [%rd156];
and.b32 %r632, %r631, 252645135;
shl.b32 %r633, %r2, 1;
and.b32 %r634, %r633, 2;
ld.global.nc.u32 %r635, [%rd153+4];
shr.s32 %r636, %r635, %r634;
and.b32 %r637, %r636, 808464432;
or.b32 %r638, %r637, %r632;
shr.u32 %r639, %r638, 8;
shr.u32 %r640, %r638, 16;
shr.u32 %r345, %r638, 24;
add.s32 %r641, %r629, 1;
mul.wide.u32 %rd157, %r641, 4;
add.s64 %rd158, %rd154, %rd157;
ld.global.nc.u32 %r644, [%rd158];
shr.s32 %r645, %r644, %r84;
and.b32 %r646, %r645, 252645135;
ld.global.nc.u32 %r647, [%rd153+8];
shr.s32 %r648, %r647, %r634;
and.b32 %r649, %r648, 808464432;
or.b32 %r650, %r649, %r646;
shr.u32 %r651, %r650, 8;
shr.u32 %r652, %r650, 16;
shr.u32 %r346, %r650, 24;
mov.f32 %f31, 0f3F800000;
mov.f32 %f32, 0fBF800000;
ld.global.nc.u32 %r328, [%rd153];
{ cvt.rn.f16.f32 %rs2, %f32;}
{ cvt.rn.f16.f32 %rs1, %f31;}
mov.b32 %r329, {%rs1, %rs2};
{mul.f16x2 %r327,%r328,%r329;
}
and.b32 %r330, %r638, 63;
and.b32 %r331, %r650, 63;
cvt.rn.f16.s32 %rs4, %r331;
cvt.rn.f16.s32 %rs3, %r330;
mov.b32 %r334, {%rs3, %rs4};
{mul.f16x2 %r332,%r327,%r334;
}
st.shared.u32 [%r22+2336], %r332;
and.b32 %r335, %r639, 63;
and.b32 %r336, %r651, 63;
cvt.rn.f16.s32 %rs6, %r336;
cvt.rn.f16.s32 %rs5, %r335;
mov.b32 %r339, {%rs5, %rs6};
{mul.f16x2 %r337,%r327,%r339;
}
st.shared.u32 [%r22+2340], %r337;
and.b32 %r340, %r640, 63;
and.b32 %r341, %r652, 63;
cvt.rn.f16.s32 %rs8, %r341;
cvt.rn.f16.s32 %rs7, %r340;
mov.b32 %r344, {%rs7, %rs8};
{mul.f16x2 %r342,%r327,%r344;
}
st.shared.u32 [%r22+2344], %r342;
cvt.rn.f16.s32 %rs10, %r346;
cvt.rn.f16.s32 %rs9, %r345;
mov.b32 %r349, {%rs9, %rs10};
{mul.f16x2 %r347,%r327,%r349;
}
st.shared.u32 [%r22+2348], %r347;
mul.lo.s32 %r653, %r34, %r749;
mul.lo.s32 %r654, %r653, 72;
cvt.s64.s32 %rd159, %r654;
add.s64 %rd160, %rd159, %rd6;
cvt.s64.s32 %rd161, %r3;
add.s64 %rd162, %rd160, %rd161;
shl.b64 %rd164, %rd162, 2;
add.s64 %rd165, %rd163, %rd164;
ld.global.nc.u32 %r657, [%rd165];
add.s32 %r660, %r114, %r52;
st.shared.u32 [%r660+32], %r657;
ld.global.nc.u32 %r661, [%rd165+1024];
st.shared.u32 [%r660+1056], %r661;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r350, %r351, %r352, %r353}, [%rd40];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r354, %r355, %r356, %r357}, [%rd41];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r358, %r359, %r360, %r361}, [%rd42];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r362, %r363, %r364, %r365}, [%rd43];
add.s32 %r663, %r76, %r88;
mad.lo.s32 %r664, %r663, 304, %r114;
ld.shared.u32 %r367, [%r664+2336];
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f34, high;}
ld.shared.u32 %r369, [%r664+2340];
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f36, high;}
ld.shared.u32 %r371, [%r664+2344];
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f38, high;}
ld.shared.u32 %r373, [%r664+2348];
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f40, high;}
ld.shared.u32 %r375, [%r664+4768];
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f42, high;}
ld.shared.u32 %r377, [%r664+4772];
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f44, high;}
ld.shared.u32 %r379, [%r664+4776];
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f46, high;}
ld.shared.u32 %r381, [%r664+4780];
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f48, high;}
mul.lo.s32 %r665, %r88, 36;
and.b32 %r666, %r2, 3;
or.b32 %r667, %r666, %r665;
shl.b32 %r668, %r667, 2;
add.s32 %r669, %r114, %r668;
ld.shared.u32 %r394, [%r669+48];
ld.shared.u32 %r395, [%r669+64];
mad.lo.s32 %r670, %r666, 288, %r114;
ld.shared.u32 %r383, [%r670+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f50, high;}
ld.shared.u32 %r385, [%r670+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f52, high;}
mov.u32 %r386, %r65;
mov.u32 %r387, %r65;
mov.u32 %r388, %r65;
mov.u32 %r389, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r386, %r387, %r388, %r389}, {%r350, %r351, %r352, %r353}, {%r394, %r395}, {%r386, %r387, %r388, %r389};
mul.ftz.f32 %f97, %f33, %f49;
cvt.rn.f32.s32 %f98, %r386;
fma.rn.ftz.f32 %f99, %f97, %f98, %f12;
fma.rn.ftz.f32 %f100, %f34, %f50, %f99;
mul.ftz.f32 %f101, %f33, %f51;
cvt.rn.f32.s32 %f102, %r387;
fma.rn.ftz.f32 %f103, %f101, %f102, %f11;
fma.rn.ftz.f32 %f104, %f34, %f52, %f103;
mul.ftz.f32 %f105, %f41, %f49;
cvt.rn.f32.s32 %f106, %r388;
fma.rn.ftz.f32 %f107, %f105, %f106, %f10;
fma.rn.ftz.f32 %f108, %f42, %f50, %f107;
mul.ftz.f32 %f109, %f41, %f51;
cvt.rn.f32.s32 %f110, %r389;
fma.rn.ftz.f32 %f111, %f109, %f110, %f9;
fma.rn.ftz.f32 %f112, %f42, %f52, %f111;
ld.shared.u32 %r412, [%r669+80];
ld.shared.u32 %r413, [%r669+96];
ld.shared.u32 %r401, [%r670+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f54, high;}
ld.shared.u32 %r403, [%r670+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f56, high;}
mov.u32 %r404, %r65;
mov.u32 %r405, %r65;
mov.u32 %r406, %r65;
mov.u32 %r407, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r404, %r405, %r406, %r407}, {%r354, %r355, %r356, %r357}, {%r412, %r413}, {%r404, %r405, %r406, %r407};
mul.ftz.f32 %f113, %f35, %f53;
cvt.rn.f32.s32 %f114, %r404;
fma.rn.ftz.f32 %f115, %f113, %f114, %f100;
fma.rn.ftz.f32 %f116, %f36, %f54, %f115;
mul.ftz.f32 %f117, %f35, %f55;
cvt.rn.f32.s32 %f118, %r405;
fma.rn.ftz.f32 %f119, %f117, %f118, %f104;
fma.rn.ftz.f32 %f120, %f36, %f56, %f119;
mul.ftz.f32 %f121, %f43, %f53;
cvt.rn.f32.s32 %f122, %r406;
fma.rn.ftz.f32 %f123, %f121, %f122, %f108;
fma.rn.ftz.f32 %f124, %f44, %f54, %f123;
mul.ftz.f32 %f125, %f43, %f55;
cvt.rn.f32.s32 %f126, %r407;
fma.rn.ftz.f32 %f127, %f125, %f126, %f112;
fma.rn.ftz.f32 %f128, %f44, %f56, %f127;
ld.shared.u32 %r430, [%r669+112];
ld.shared.u32 %r431, [%r669+128];
ld.shared.u32 %r419, [%r670+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f58, high;}
ld.shared.u32 %r421, [%r670+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f60, high;}
mov.u32 %r422, %r65;
mov.u32 %r423, %r65;
mov.u32 %r424, %r65;
mov.u32 %r425, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r422, %r423, %r424, %r425}, {%r358, %r359, %r360, %r361}, {%r430, %r431}, {%r422, %r423, %r424, %r425};
mul.ftz.f32 %f129, %f37, %f57;
cvt.rn.f32.s32 %f130, %r422;
fma.rn.ftz.f32 %f131, %f129, %f130, %f116;
fma.rn.ftz.f32 %f132, %f38, %f58, %f131;
mul.ftz.f32 %f133, %f37, %f59;
cvt.rn.f32.s32 %f134, %r423;
fma.rn.ftz.f32 %f135, %f133, %f134, %f120;
fma.rn.ftz.f32 %f136, %f38, %f60, %f135;
mul.ftz.f32 %f137, %f45, %f57;
cvt.rn.f32.s32 %f138, %r424;
fma.rn.ftz.f32 %f139, %f137, %f138, %f124;
fma.rn.ftz.f32 %f140, %f46, %f58, %f139;
mul.ftz.f32 %f141, %f45, %f59;
cvt.rn.f32.s32 %f142, %r425;
fma.rn.ftz.f32 %f143, %f141, %f142, %f128;
fma.rn.ftz.f32 %f144, %f46, %f60, %f143;
ld.shared.u32 %r448, [%r669+144];
ld.shared.u32 %r449, [%r669+160];
ld.shared.u32 %r437, [%r670+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f62, high;}
ld.shared.u32 %r439, [%r670+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f64, high;}
mov.u32 %r440, %r65;
mov.u32 %r441, %r65;
mov.u32 %r442, %r65;
mov.u32 %r443, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r440, %r441, %r442, %r443}, {%r362, %r363, %r364, %r365}, {%r448, %r449}, {%r440, %r441, %r442, %r443};
mul.ftz.f32 %f145, %f39, %f61;
cvt.rn.f32.s32 %f146, %r440;
fma.rn.ftz.f32 %f147, %f145, %f146, %f132;
fma.rn.ftz.f32 %f148, %f40, %f62, %f147;
mul.ftz.f32 %f149, %f39, %f63;
cvt.rn.f32.s32 %f150, %r441;
fma.rn.ftz.f32 %f151, %f149, %f150, %f136;
fma.rn.ftz.f32 %f152, %f40, %f64, %f151;
mul.ftz.f32 %f153, %f47, %f61;
cvt.rn.f32.s32 %f154, %r442;
fma.rn.ftz.f32 %f155, %f153, %f154, %f140;
fma.rn.ftz.f32 %f156, %f48, %f62, %f155;
mul.ftz.f32 %f157, %f47, %f63;
cvt.rn.f32.s32 %f158, %r443;
fma.rn.ftz.f32 %f159, %f157, %f158, %f144;
fma.rn.ftz.f32 %f160, %f48, %f64, %f159;
bar.sync 0;
mad.lo.s32 %r671, %r749, 72, 36;
mul.lo.s32 %r672, %r671, %r34;
cvt.s64.s32 %rd166, %r672;
add.s64 %rd167, %rd166, %rd6;
add.s64 %rd168, %rd167, %rd161;
shl.b64 %rd169, %rd168, 2;
add.s64 %rd170, %rd163, %rd169;
ld.global.nc.u32 %r673, [%rd170];
st.shared.u32 [%r660+32], %r673;
ld.global.nc.u32 %r674, [%rd170+1024];
st.shared.u32 [%r660+1056], %r674;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r454, %r455, %r456, %r457}, [%rd44];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r458, %r459, %r460, %r461}, [%rd45];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r462, %r463, %r464, %r465}, [%rd46];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r466, %r467, %r468, %r469}, [%rd47];
ld.shared.u32 %r471, [%r664+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r471;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r471;
cvt.f32.f16 %f66, high;}
ld.shared.u32 %r473, [%r664+2356];
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f68, high;}
ld.shared.u32 %r475, [%r664+2360];
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f70, high;}
ld.shared.u32 %r477, [%r664+2364];
{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f72, high;}
ld.shared.u32 %r479, [%r664+4784];
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f74, high;}
ld.shared.u32 %r481, [%r664+4788];
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f76, high;}
ld.shared.u32 %r483, [%r664+4792];
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f78, high;}
ld.shared.u32 %r485, [%r664+4796];
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f80, high;}
ld.shared.u32 %r498, [%r669+48];
ld.shared.u32 %r499, [%r669+64];
ld.shared.u32 %r487, [%r670+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f82, high;}
ld.shared.u32 %r489, [%r670+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f84, high;}
mov.u32 %r490, %r65;
mov.u32 %r491, %r65;
mov.u32 %r492, %r65;
mov.u32 %r493, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r490, %r491, %r492, %r493}, {%r454, %r455, %r456, %r457}, {%r498, %r499}, {%r490, %r491, %r492, %r493};
mul.ftz.f32 %f161, %f65, %f81;
cvt.rn.f32.s32 %f162, %r490;
fma.rn.ftz.f32 %f163, %f161, %f162, %f148;
fma.rn.ftz.f32 %f164, %f66, %f82, %f163;
mul.ftz.f32 %f165, %f65, %f83;
cvt.rn.f32.s32 %f166, %r491;
fma.rn.ftz.f32 %f167, %f165, %f166, %f152;
fma.rn.ftz.f32 %f168, %f66, %f84, %f167;
mul.ftz.f32 %f169, %f73, %f81;
cvt.rn.f32.s32 %f170, %r492;
fma.rn.ftz.f32 %f171, %f169, %f170, %f156;
fma.rn.ftz.f32 %f172, %f74, %f82, %f171;
mul.ftz.f32 %f173, %f73, %f83;
cvt.rn.f32.s32 %f174, %r493;
fma.rn.ftz.f32 %f175, %f173, %f174, %f160;
fma.rn.ftz.f32 %f176, %f74, %f84, %f175;
ld.shared.u32 %r516, [%r669+80];
ld.shared.u32 %r517, [%r669+96];
ld.shared.u32 %r505, [%r670+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r505;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r505;
cvt.f32.f16 %f86, high;}
ld.shared.u32 %r507, [%r670+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f87, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f88, high;}
mov.u32 %r508, %r65;
mov.u32 %r509, %r65;
mov.u32 %r510, %r65;
mov.u32 %r511, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r508, %r509, %r510, %r511}, {%r458, %r459, %r460, %r461}, {%r516, %r517}, {%r508, %r509, %r510, %r511};
mul.ftz.f32 %f177, %f67, %f85;
cvt.rn.f32.s32 %f178, %r508;
fma.rn.ftz.f32 %f179, %f177, %f178, %f164;
fma.rn.ftz.f32 %f180, %f68, %f86, %f179;
mul.ftz.f32 %f181, %f67, %f87;
cvt.rn.f32.s32 %f182, %r509;
fma.rn.ftz.f32 %f183, %f181, %f182, %f168;
fma.rn.ftz.f32 %f184, %f68, %f88, %f183;
mul.ftz.f32 %f185, %f75, %f85;
cvt.rn.f32.s32 %f186, %r510;
fma.rn.ftz.f32 %f187, %f185, %f186, %f172;
fma.rn.ftz.f32 %f188, %f76, %f86, %f187;
mul.ftz.f32 %f189, %f75, %f87;
cvt.rn.f32.s32 %f190, %r511;
fma.rn.ftz.f32 %f191, %f189, %f190, %f176;
fma.rn.ftz.f32 %f192, %f76, %f88, %f191;
ld.shared.u32 %r534, [%r669+112];
ld.shared.u32 %r535, [%r669+128];
ld.shared.u32 %r523, [%r670+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f89, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f90, high;}
ld.shared.u32 %r525, [%r670+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f91, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f92, high;}
mov.u32 %r526, %r65;
mov.u32 %r527, %r65;
mov.u32 %r528, %r65;
mov.u32 %r529, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r526, %r527, %r528, %r529}, {%r462, %r463, %r464, %r465}, {%r534, %r535}, {%r526, %r527, %r528, %r529};
mul.ftz.f32 %f193, %f69, %f89;
cvt.rn.f32.s32 %f194, %r526;
fma.rn.ftz.f32 %f195, %f193, %f194, %f180;
fma.rn.ftz.f32 %f196, %f70, %f90, %f195;
mul.ftz.f32 %f197, %f69, %f91;
cvt.rn.f32.s32 %f198, %r527;
fma.rn.ftz.f32 %f199, %f197, %f198, %f184;
fma.rn.ftz.f32 %f200, %f70, %f92, %f199;
mul.ftz.f32 %f201, %f77, %f89;
cvt.rn.f32.s32 %f202, %r528;
fma.rn.ftz.f32 %f203, %f201, %f202, %f188;
fma.rn.ftz.f32 %f204, %f78, %f90, %f203;
mul.ftz.f32 %f205, %f77, %f91;
cvt.rn.f32.s32 %f206, %r529;
fma.rn.ftz.f32 %f207, %f205, %f206, %f192;
fma.rn.ftz.f32 %f208, %f78, %f92, %f207;
ld.shared.u32 %r552, [%r669+144];
ld.shared.u32 %r553, [%r669+160];
ld.shared.u32 %r541, [%r670+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f93, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f94, high;}
ld.shared.u32 %r543, [%r670+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f95, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f96, high;}
mov.u32 %r544, %r65;
mov.u32 %r545, %r65;
mov.u32 %r546, %r65;
mov.u32 %r547, %r65;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r544, %r545, %r546, %r547}, {%r466, %r467, %r468, %r469}, {%r552, %r553}, {%r544, %r545, %r546, %r547};
mul.ftz.f32 %f209, %f71, %f93;
cvt.rn.f32.s32 %f210, %r544;
fma.rn.ftz.f32 %f211, %f209, %f210, %f196;
fma.rn.ftz.f32 %f12, %f72, %f94, %f211;
mul.ftz.f32 %f212, %f71, %f95;
cvt.rn.f32.s32 %f213, %r545;
fma.rn.ftz.f32 %f214, %f212, %f213, %f200;
fma.rn.ftz.f32 %f11, %f72, %f96, %f214;
mul.ftz.f32 %f215, %f79, %f93;
cvt.rn.f32.s32 %f216, %r546;
fma.rn.ftz.f32 %f217, %f215, %f216, %f204;
fma.rn.ftz.f32 %f10, %f80, %f94, %f217;
mul.ftz.f32 %f218, %f79, %f95;
cvt.rn.f32.s32 %f219, %r547;
fma.rn.ftz.f32 %f220, %f218, %f219, %f208;
fma.rn.ftz.f32 %f9, %f80, %f96, %f220;
bar.sync 0;
add.s32 %r749, %r749, 1;
setp.lt.s32 %p23, %r749, %r31;
@%p23 bra $L__BB48_10;
bra.uni $L__BB48_11;
$L__BB48_8:
mov.f32 %f9, 0f00000000;
mov.f32 %f10, %f9;
mov.f32 %f11, %f9;
mov.f32 %f12, %f9;
$L__BB48_11:
ld.param.u32 %r733, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
mov.u32 %r732, ids_dst_shared;
ld.param.f32 %f285, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9];
mov.u32 %r731, %tid.y;
shr.u32 %r677, %r2, 2;
shl.b32 %r678, %r2, 1;
and.b32 %r25, %r678, 6;
shl.b32 %r679, %r731, 4;
shr.s32 %r680, %r679, 1;
add.s32 %r26, %r680, %r677;
neg.ftz.f32 %f13, %f285;
shl.b32 %r681, %r2, 3;
and.b32 %r682, %r681, 24;
add.s32 %r27, %r732, %r682;
setp.eq.s32 %p24, %r733, 1;
@%p24 bra $L__BB48_17;
ld.param.u32 %r734, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
setp.ne.s32 %p25, %r734, 2;
@%p25 bra $L__BB48_21;
setp.ge.s32 %p26, %r25, %r19;
@%p26 bra $L__BB48_15;
ld.param.u32 %r742, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
mul.ftz.f32 %f221, %f10, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f222, %f221;
add.ftz.f32 %f223, %f222, 0f3F800000;
div.approx.ftz.f32 %f224, %f10, %f223;
mul.ftz.f32 %f225, %f12, %f224;
ld.shared.u32 %r684, [%r27];
mad.lo.s32 %r685, %r684, %r742, %r26;
cvt.s64.s32 %rd171, %r685;
add.s64 %rd172, %rd5, %rd171;
cvta.to.global.u64 %rd173, %rd53;
shl.b64 %rd174, %rd172, 2;
add.s64 %rd175, %rd173, %rd174;
st.global.f32 [%rd175], %f225;
$L__BB48_15:
add.s32 %r686, %r25, 1;
setp.ge.s32 %p27, %r686, %r19;
@%p27 bra $L__BB48_35;
ld.param.u32 %r741, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
mul.ftz.f32 %f226, %f9, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f227, %f226;
add.ftz.f32 %f228, %f227, 0f3F800000;
div.approx.ftz.f32 %f229, %f9, %f228;
mul.ftz.f32 %f230, %f11, %f229;
ld.shared.u32 %r687, [%r27+4];
mad.lo.s32 %r688, %r687, %r741, %r26;
cvt.s64.s32 %rd176, %r688;
add.s64 %rd177, %rd5, %rd176;
cvta.to.global.u64 %rd178, %rd53;
shl.b64 %rd179, %rd177, 2;
add.s64 %rd180, %rd178, %rd179;
st.global.f32 [%rd180], %f230;
bra.uni $L__BB48_35;
$L__BB48_17:
setp.ge.s32 %p28, %r25, %r19;
@%p28 bra $L__BB48_19;
ld.param.u32 %r744, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
mul.ftz.f32 %f231, %f10, 0f3F000000;
mul.ftz.f32 %f232, %f10, 0f3D372713;
fma.rn.ftz.f32 %f233, %f10, %f232, 0f3F800000;
mul.ftz.f32 %f234, %f10, 0f3F4C422A;
mul.ftz.f32 %f235, %f234, %f233;
tanh.approx.f32 %f236, %f235;
add.ftz.f32 %f237, %f236, 0f3F800000;
mul.ftz.f32 %f238, %f231, %f237;
mul.ftz.f32 %f239, %f12, %f238;
ld.shared.u32 %r689, [%r27];
mad.lo.s32 %r690, %r689, %r744, %r26;
cvt.s64.s32 %rd181, %r690;
add.s64 %rd182, %rd5, %rd181;
cvta.to.global.u64 %rd183, %rd53;
shl.b64 %rd184, %rd182, 2;
add.s64 %rd185, %rd183, %rd184;
st.global.f32 [%rd185], %f239;
$L__BB48_19:
add.s32 %r691, %r25, 1;
setp.ge.s32 %p29, %r691, %r19;
@%p29 bra $L__BB48_35;
ld.param.u32 %r743, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
mul.ftz.f32 %f240, %f9, 0f3F000000;
mul.ftz.f32 %f241, %f9, 0f3D372713;
fma.rn.ftz.f32 %f242, %f9, %f241, 0f3F800000;
mul.ftz.f32 %f243, %f9, 0f3F4C422A;
mul.ftz.f32 %f244, %f243, %f242;
tanh.approx.f32 %f245, %f244;
add.ftz.f32 %f246, %f245, 0f3F800000;
mul.ftz.f32 %f247, %f240, %f246;
mul.ftz.f32 %f248, %f11, %f247;
ld.shared.u32 %r692, [%r27+4];
mad.lo.s32 %r693, %r692, %r743, %r26;
cvt.s64.s32 %rd186, %r693;
add.s64 %rd187, %rd5, %rd186;
cvta.to.global.u64 %rd188, %rd53;
shl.b64 %rd189, %rd187, 2;
add.s64 %rd190, %rd188, %rd189;
st.global.f32 [%rd190], %f248;
bra.uni $L__BB48_35;
$L__BB48_21:
setp.ge.s32 %p30, %r25, %r19;
@%p30 bra $L__BB48_28;
ld.param.u32 %r738, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
setp.eq.s32 %p31, %r738, 3;
@%p31 bra $L__BB48_25;
ld.param.u32 %r739, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
setp.ne.s32 %p32, %r739, 6;
@%p32 bra $L__BB48_26;
ld.param.f32 %f287, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9];
min.ftz.f32 %f249, %f10, %f287;
min.ftz.f32 %f250, %f12, %f287;
max.ftz.f32 %f251, %f250, %f13;
mul.ftz.f32 %f252, %f249, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f253, %f252;
add.ftz.f32 %f254, %f253, 0f3F800000;
div.approx.ftz.f32 %f255, %f249, %f254;
mul.ftz.f32 %f296, %f251, %f255;
bra.uni $L__BB48_27;
$L__BB48_25:
mov.f32 %f256, 0f40E00000;
min.ftz.f32 %f257, %f10, %f256;
min.ftz.f32 %f258, %f12, %f256;
mov.f32 %f259, 0fC0E00000;
max.ftz.f32 %f260, %f258, %f259;
mul.ftz.f32 %f261, %f257, 0f3FD9DB23;
mul.ftz.f32 %f262, %f261, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f263, %f262;
add.ftz.f32 %f264, %f263, 0f3F800000;
div.approx.ftz.f32 %f265, %f257, %f264;
add.ftz.f32 %f266, %f260, 0f3F800000;
mul.ftz.f32 %f296, %f266, %f265;
bra.uni $L__BB48_27;
$L__BB48_26:
mul.ftz.f32 %f296, %f12, %f10;
$L__BB48_27:
ld.param.u32 %r740, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r694, [%r27];
mad.lo.s32 %r695, %r694, %r740, %r26;
cvt.s64.s32 %rd191, %r695;
add.s64 %rd192, %rd5, %rd191;
cvta.to.global.u64 %rd193, %rd53;
shl.b64 %rd194, %rd192, 2;
add.s64 %rd195, %rd193, %rd194;
st.global.f32 [%rd195], %f296;
$L__BB48_28:
add.s32 %r696, %r25, 1;
setp.ge.s32 %p33, %r696, %r19;
@%p33 bra $L__BB48_35;
ld.param.u32 %r735, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
setp.eq.s32 %p34, %r735, 3;
@%p34 bra $L__BB48_32;
ld.param.u32 %r736, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8];
setp.ne.s32 %p35, %r736, 6;
@%p35 bra $L__BB48_33;
ld.param.f32 %f286, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9];
min.ftz.f32 %f267, %f9, %f286;
min.ftz.f32 %f268, %f11, %f286;
max.ftz.f32 %f269, %f268, %f13;
mul.ftz.f32 %f270, %f267, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f271, %f270;
add.ftz.f32 %f272, %f271, 0f3F800000;
div.approx.ftz.f32 %f273, %f267, %f272;
mul.ftz.f32 %f297, %f269, %f273;
bra.uni $L__BB48_34;
$L__BB48_32:
mov.f32 %f274, 0f40E00000;
min.ftz.f32 %f275, %f9, %f274;
min.ftz.f32 %f276, %f11, %f274;
mov.f32 %f277, 0fC0E00000;
max.ftz.f32 %f278, %f276, %f277;
mul.ftz.f32 %f279, %f275, 0f3FD9DB23;
mul.ftz.f32 %f280, %f279, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f281, %f280;
add.ftz.f32 %f282, %f281, 0f3F800000;
div.approx.ftz.f32 %f283, %f275, %f282;
add.ftz.f32 %f284, %f278, 0f3F800000;
mul.ftz.f32 %f297, %f284, %f283;
bra.uni $L__BB48_34;
$L__BB48_33:
mul.ftz.f32 %f297, %f11, %f9;
$L__BB48_34:
ld.param.u32 %r737, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r697, [%r27+4];
mad.lo.s32 %r698, %r697, %r737, %r26;
cvt.s64.s32 %rd196, %r698;
add.s64 %rd197, %rd5, %rd196;
cvta.to.global.u64 %rd198, %rd53;
shl.b64 %rd199, %rd197, 2;
add.s64 %rd200, %rd198, %rd199;
st.global.f32 [%rd200], %f297;
$L__BB48_35:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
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
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<28>;
.reg .b16 %rs<21>;
.reg .f32 %f<437>;
.reg .b32 %r<1136>;
.reg .b64 %rd<219>;
ld.param.u64 %rd47, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u64 %rd48, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd49, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd50, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd51, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r89, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_13];
ld.param.u32 %r90, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r91, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r92, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r93, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r100, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r101, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r102, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r109, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r110, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r111, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
ld.param.u32 %r114, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28+8];
ld.param.u32 %r113, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28+4];
ld.param.u32 %r112, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_28];
ld.param.u32 %r108, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24+8];
ld.param.u32 %r107, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24+4];
ld.param.u32 %r106, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_24];
ld.param.u32 %r104, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r103, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r99, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u32 %r98, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r97, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r95, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r94, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u32 %r88, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
ld.param.u32 %r87, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+4];
ld.param.u32 %r86, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12];
mov.u32 %r1, %tid.y;
shl.b32 %r115, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r115, %r2;
setp.gt.s32 %p4, %r3, 7;
shl.b32 %r116, %r3, 2;
mov.u32 %r117, ids_dst_shared;
add.s32 %r4, %r117, %r116;
@%p4 bra $L__BB96_2;
st.shared.u32 [%r4], %r3;
$L__BB96_2:
bar.sync 0;
mov.u32 %r9, %ctaid.x;
add.s32 %r118, %r89, 127;
shr.s32 %r119, %r118, 31;
shr.u32 %r120, %r119, 25;
add.s32 %r121, %r118, %r120;
shr.s32 %r122, %r121, 7;
mul.lo.s32 %r123, %r122, %r88;
mul.lo.s32 %r124, %r123, %r99;
mul.lo.s32 %r125, %r124, %r108;
mul.lo.s32 %r126, %r125, %r114;
cvt.u64.u32 %rd1, %r126;
mul.wide.u32 %rd2, %r126, %r9;
mov.u32 %r127, %nctaid.x;
cvt.u64.u32 %rd3, %r127;
and.b64 %rd53, %rd2, -4294967296;
setp.eq.s64 %p5, %rd53, 0;
@%p5 bra $L__BB96_4;
div.u64 %rd215, %rd2, %rd3;
bra.uni $L__BB96_5;
$L__BB96_4:
cvt.u32.u64 %r128, %rd3;
cvt.u32.u64 %r129, %rd2;
div.u32 %r130, %r129, %r128;
cvt.u64.u32 %rd215, %r130;
$L__BB96_5:
cvt.u32.u64 %r1121, %rd215;
add.s32 %r131, %r9, 1;
cvt.u64.u32 %rd54, %r131;
mul.lo.s64 %rd7, %rd1, %rd54;
and.b64 %rd55, %rd7, -4294967296;
setp.eq.s64 %p6, %rd55, 0;
@%p6 bra $L__BB96_7;
div.u64 %rd216, %rd7, %rd3;
bra.uni $L__BB96_8;
$L__BB96_7:
cvt.u32.u64 %r132, %rd3;
cvt.u32.u64 %r133, %rd7;
div.u32 %r134, %r133, %r132;
cvt.u64.u32 %rd216, %r134;
$L__BB96_8:
mul.hi.u32 %r135, %r1121, %r86;
add.s32 %r136, %r135, %r1121;
shr.u32 %r137, %r136, %r87;
mul.lo.s32 %r138, %r137, %r88;
sub.s32 %r1126, %r1121, %r138;
cvt.u32.u64 %r20, %rd216;
sub.s32 %r139, %r20, %r1121;
add.s32 %r140, %r139, %r1126;
min.u32 %r1129, %r88, %r140;
setp.gt.s32 %p27, %r20, %r1121;
setp.le.s32 %p7, %r20, %r1121;
setp.gt.u32 %p8, %r88, %r140;
shl.b32 %r141, %r2, 2;
and.b32 %r142, %r141, 4;
shl.b32 %r143, %r1, 4;
shr.u32 %r144, %r2, 1;
add.s32 %r145, %r143, %r144;
and.b32 %r22, %r145, 127;
mad.lo.s32 %r146, %r22, 76, %r142;
shl.b32 %r147, %r146, 2;
mov.u32 %r148, data_mul_mat_q;
add.s32 %r23, %r148, %r147;
or.pred %p9, %p7, %p8;
@%p9 bra $L__BB96_28;
shr.s32 %r149, %r2, 31;
shr.u32 %r150, %r149, 29;
add.s32 %r151, %r2, %r150;
shl.b32 %r152, %r151, 1;
and.b32 %r153, %r152, 1073741808;
and.b32 %r154, %r151, -8;
sub.s32 %r155, %r2, %r154;
mul.lo.s32 %r156, %r22, %r91;
cvt.s64.s32 %rd11, %r156;
mul.lo.s32 %r158, %r1, 1216;
cvt.s64.s32 %rd56, %r158;
and.b32 %r159, %r2, 15;
shr.u32 %r160, %r2, 2;
and.b32 %r161, %r160, 1073741820;
mad.lo.s32 %r162, %r159, 76, %r161;
cvt.u64.u32 %rd57, %r162;
mad.lo.s32 %r163, %r1, 76, %r155;
add.s32 %r164, %r163, %r153;
shl.b32 %r165, %r164, 2;
add.s32 %r167, %r148, %r165;
add.s64 %rd58, %rd57, %rd56;
shl.b64 %rd59, %rd58, 2;
{ .reg .b64 %tmp;
cvt.u64.u32 %tmp, %r148;
cvta.shared.u64 %rd60, %tmp; }
add.s64 %rd61, %rd60, %rd59;
add.s64 %rd12, %rd61, 2080;
add.s64 %rd13, %rd61, 2112;
add.s64 %rd14, %rd61, 2144;
add.s64 %rd15, %rd61, 2176;
add.s64 %rd16, %rd61, 2208;
add.s64 %rd17, %rd61, 2240;
add.s64 %rd18, %rd61, 2272;
add.s64 %rd19, %rd61, 2304;
add.s32 %r549, %r148, %r116;
$L__BB96_10:
mul.hi.u32 %r168, %r1121, %r86;
add.s32 %r169, %r168, %r1121;
shr.u32 %r170, %r169, %r87;
mul.hi.u32 %r171, %r170, %r112;
add.s32 %r172, %r170, %r171;
shr.u32 %r173, %r172, %r113;
mul.lo.s32 %r174, %r173, %r114;
sub.s32 %r175, %r170, %r174;
mul.hi.u32 %r176, %r173, %r97;
add.s32 %r177, %r173, %r176;
shr.u32 %r178, %r177, %r98;
mul.lo.s32 %r179, %r178, %r99;
sub.s32 %r1122, %r173, %r179;
mul.hi.u32 %r180, %r178, %r106;
add.s32 %r181, %r178, %r180;
shr.u32 %r32, %r181, %r107;
mul.lo.s32 %r182, %r32, %r108;
sub.s32 %r33, %r178, %r182;
shl.b32 %r1123, %r175, 3;
add.s32 %r183, %r1123, 8;
min.s32 %r1124, %r183, %r90;
mul.lo.s32 %r184, %r1122, %r101;
mad.lo.s32 %r1125, %r33, %r110, %r184;
mul.wide.s32 %rd62, %r33, %r111;
mul.wide.s32 %rd63, %r1122, %r102;
cvt.s64.s32 %rd20, %r175;
mul.wide.s32 %rd64, %r93, %r175;
shl.b64 %rd65, %rd64, 3;
add.s64 %rd66, %rd63, %rd65;
add.s64 %rd217, %rd66, %rd62;
setp.eq.s64 %p10, %rd49, 0;
@%p10 bra $L__BB96_15;
cvta.to.global.u64 %rd67, %rd50;
shl.b64 %rd68, %rd20, 4;
add.s64 %rd22, %rd67, %rd68;
ld.global.nc.u32 %r1124, [%rd22+8];
ld.global.nc.u32 %r1123, [%rd22+4];
setp.eq.s32 %p11, %r1123, %r1124;
@%p11 bra $L__BB96_26;
ld.global.nc.u32 %r1122, [%rd22];
bar.sync 0;
@%p4 bra $L__BB96_14;
add.s32 %r193, %r1123, %r3;
cvta.to.global.u64 %rd69, %rd49;
mul.wide.s32 %rd70, %r193, 4;
add.s64 %rd71, %rd69, %rd70;
ld.global.nc.u32 %r194, [%rd71];
)PTX"
R"PTX(st.shared.u32 [%r4], %r194;
$L__BB96_14:
bar.sync 0;
mov.u64 %rd217, 0;
mov.u32 %r1125, 0;
$L__BB96_15:
mad.lo.s32 %r44, %r1123, 36, %r1125;
shl.b32 %r45, %r32, 7;
cvt.s64.s32 %rd73, %r45;
add.s64 %rd24, %rd217, %rd73;
sub.s32 %r46, %r1124, %r1123;
setp.ge.s32 %p13, %r1126, %r88;
mov.f32 %f425, 0f00000000;
mov.f32 %f426, %f425;
mov.f32 %f427, %f425;
mov.f32 %f428, %f425;
@%p13 bra $L__BB96_18;
cvt.s64.s32 %rd25, %r44;
mul.lo.s32 %r199, %r45, %r91;
mul.hi.u32 %r200, %r33, %r103;
add.s32 %r201, %r200, %r33;
shr.u32 %r202, %r201, %r104;
mad.lo.s32 %r203, %r202, %r109, %r199;
mul.hi.u32 %r204, %r1122, %r94;
add.s32 %r205, %r204, %r1122;
shr.u32 %r206, %r205, %r95;
mad.lo.s32 %r47, %r206, %r100, %r203;
mov.f32 %f425, 0f00000000;
$L__BB96_17:
mul.lo.s32 %r1119, %r160, 36;
and.b32 %r1118, %r2, 3;
or.b32 %r1117, %r1118, %r1119;
shl.b32 %r1116, %r1117, 2;
add.s32 %r1115, %r148, %r1116;
and.b32 %r1114, %r2, 3;
add.s32 %r1113, %r143, %r160;
mad.lo.s32 %r1112, %r1113, 304, %r148;
and.b32 %r1111, %r2, 1;
and.b32 %r1110, %r2, 1;
add.s32 %r1109, %r1110, %r1110;
cvt.u64.u32 %rd214, %r1109;
cvta.to.global.u64 %rd82, %rd47;
add.s32 %r450, %r47, %r1126;
cvt.s64.s32 %rd83, %r450;
mul.lo.s32 %r452, %r1, %r91;
cvt.s64.s32 %rd84, %r452;
add.s64 %rd85, %rd84, %rd83;
mul.lo.s64 %rd86, %rd85, 144;
add.s64 %rd87, %rd82, %rd86;
mul.wide.s32 %rd88, %r2, 4;
add.s64 %rd89, %rd87, %rd88;
add.s64 %rd90, %rd89, 16;
ld.global.nc.u32 %r454, [%rd89+16];
and.b32 %r455, %r454, 252645135;
mov.u32 %r436, 0;
add.s32 %r1039, %r167, 2080;
st.shared.u32 [%r1039], %r455;
shr.u32 %r456, %r454, 4;
and.b32 %r457, %r456, 252645135;
add.s32 %r1040, %r167, 2080;
st.shared.u32 [%r1040+32], %r457;
shl.b32 %r458, %r91, 3;
mul.wide.s32 %rd91, %r458, 144;
add.s64 %rd92, %rd90, %rd91;
ld.global.nc.u32 %r459, [%rd92];
and.b32 %r460, %r459, 252645135;
add.s32 %r1041, %r167, 2080;
st.shared.u32 [%r1041+2432], %r460;
shr.u32 %r461, %r459, 4;
and.b32 %r462, %r461, 252645135;
add.s32 %r1042, %r167, 2080;
st.shared.u32 [%r1042+2464], %r462;
add.s64 %rd93, %rd92, %rd91;
ld.global.nc.u32 %r463, [%rd93];
and.b32 %r464, %r463, 252645135;
add.s32 %r1043, %r167, 2080;
st.shared.u32 [%r1043+4864], %r464;
shr.u32 %r465, %r463, 4;
and.b32 %r466, %r465, 252645135;
add.s32 %r1044, %r167, 2080;
st.shared.u32 [%r1044+4896], %r466;
add.s64 %rd94, %rd93, %rd91;
ld.global.nc.u32 %r467, [%rd94];
and.b32 %r468, %r467, 252645135;
add.s32 %r1045, %r167, 2080;
st.shared.u32 [%r1045+7296], %r468;
shr.u32 %r469, %r467, 4;
and.b32 %r470, %r469, 252645135;
add.s32 %r1046, %r167, 2080;
st.shared.u32 [%r1046+7328], %r470;
add.s64 %rd95, %rd94, %rd91;
ld.global.nc.u32 %r471, [%rd95];
and.b32 %r472, %r471, 252645135;
add.s32 %r1047, %r167, 2080;
st.shared.u32 [%r1047+9728], %r472;
shr.u32 %r473, %r471, 4;
and.b32 %r474, %r473, 252645135;
add.s32 %r1048, %r167, 2080;
st.shared.u32 [%r1048+9760], %r474;
add.s64 %rd96, %rd95, %rd91;
ld.global.nc.u32 %r475, [%rd96];
and.b32 %r476, %r475, 252645135;
add.s32 %r1049, %r167, 2080;
st.shared.u32 [%r1049+12160], %r476;
shr.u32 %r477, %r475, 4;
and.b32 %r478, %r477, 252645135;
add.s32 %r1050, %r167, 2080;
st.shared.u32 [%r1050+12192], %r478;
add.s64 %rd97, %rd96, %rd91;
ld.global.nc.u32 %r479, [%rd97];
and.b32 %r480, %r479, 252645135;
add.s32 %r1051, %r167, 2080;
st.shared.u32 [%r1051+14592], %r480;
shr.u32 %r481, %r479, 4;
and.b32 %r482, %r481, 252645135;
add.s32 %r1052, %r167, 2080;
st.shared.u32 [%r1052+14624], %r482;
add.s64 %rd98, %rd97, %rd91;
ld.global.nc.u32 %r483, [%rd98];
and.b32 %r484, %r483, 252645135;
add.s32 %r1053, %r167, 2080;
st.shared.u32 [%r1053+17024], %r484;
shr.u32 %r485, %r483, 4;
and.b32 %r486, %r485, 252645135;
add.s32 %r1054, %r167, 2080;
st.shared.u32 [%r1054+17056], %r486;
add.s64 %rd99, %rd98, %rd91;
ld.global.nc.u32 %r487, [%rd99];
and.b32 %r488, %r487, 252645135;
add.s32 %r1055, %r167, 2080;
st.shared.u32 [%r1055+19456], %r488;
shr.u32 %r489, %r487, 4;
and.b32 %r490, %r489, 252645135;
add.s32 %r1056, %r167, 2080;
st.shared.u32 [%r1056+19488], %r490;
add.s64 %rd100, %rd99, %rd91;
ld.global.nc.u32 %r491, [%rd100];
and.b32 %r492, %r491, 252645135;
add.s32 %r1057, %r167, 2080;
st.shared.u32 [%r1057+21888], %r492;
shr.u32 %r493, %r491, 4;
and.b32 %r494, %r493, 252645135;
add.s32 %r1058, %r167, 2080;
st.shared.u32 [%r1058+21920], %r494;
add.s64 %rd101, %rd100, %rd91;
ld.global.nc.u32 %r495, [%rd101];
and.b32 %r496, %r495, 252645135;
add.s32 %r1059, %r167, 2080;
st.shared.u32 [%r1059+24320], %r496;
shr.u32 %r497, %r495, 4;
and.b32 %r498, %r497, 252645135;
add.s32 %r1060, %r167, 2080;
st.shared.u32 [%r1060+24352], %r498;
add.s64 %rd102, %rd101, %rd91;
ld.global.nc.u32 %r499, [%rd102];
and.b32 %r500, %r499, 252645135;
add.s32 %r1061, %r167, 2080;
st.shared.u32 [%r1061+26752], %r500;
shr.u32 %r501, %r499, 4;
and.b32 %r502, %r501, 252645135;
add.s32 %r1062, %r167, 2080;
st.shared.u32 [%r1062+26784], %r502;
add.s64 %rd103, %rd102, %rd91;
ld.global.nc.u32 %r503, [%rd103];
and.b32 %r504, %r503, 252645135;
add.s32 %r1063, %r167, 2080;
st.shared.u32 [%r1063+29184], %r504;
shr.u32 %r505, %r503, 4;
and.b32 %r506, %r505, 252645135;
add.s32 %r1064, %r167, 2080;
st.shared.u32 [%r1064+29216], %r506;
add.s64 %rd104, %rd103, %rd91;
ld.global.nc.u32 %r507, [%rd104];
and.b32 %r508, %r507, 252645135;
add.s32 %r1065, %r167, 2080;
st.shared.u32 [%r1065+31616], %r508;
shr.u32 %r509, %r507, 4;
and.b32 %r510, %r509, 252645135;
add.s32 %r1066, %r167, 2080;
st.shared.u32 [%r1066+31648], %r510;
add.s64 %rd105, %rd104, %rd91;
ld.global.nc.u32 %r511, [%rd105];
and.b32 %r512, %r511, 252645135;
add.s32 %r1067, %r167, 2080;
st.shared.u32 [%r1067+34048], %r512;
shr.u32 %r513, %r511, 4;
and.b32 %r514, %r513, 252645135;
add.s32 %r1068, %r167, 2080;
st.shared.u32 [%r1068+34080], %r514;
add.s64 %rd106, %rd105, %rd91;
ld.global.nc.u32 %r515, [%rd106];
and.b32 %r516, %r515, 252645135;
add.s32 %r1069, %r167, 2080;
st.shared.u32 [%r1069+36480], %r516;
shr.u32 %r517, %r515, 4;
and.b32 %r518, %r517, 252645135;
add.s32 %r1070, %r167, 2080;
st.shared.u32 [%r1070+36512], %r518;
add.s64 %rd107, %rd83, %rd11;
mul.lo.s64 %rd108, %rd107, 144;
add.s64 %rd109, %rd82, %rd108;
add.s64 %rd110, %rd109, 4;
shl.b64 %rd111, %rd214, 2;
add.s64 %rd112, %rd110, %rd111;
ld.global.nc.u32 %r519, [%rd112];
and.b32 %r520, %r519, 252645135;
shl.b32 %r522, %r2, 1;
and.b32 %r523, %r522, 2;
ld.global.nc.u32 %r524, [%rd109+4];
shr.s32 %r525, %r524, %r523;
and.b32 %r526, %r525, 808464432;
or.b32 %r527, %r526, %r520;
shr.u32 %r528, %r527, 8;
shr.u32 %r529, %r527, 16;
shr.u32 %r237, %r527, 24;
add.s32 %r530, %r1110, 1;
mul.wide.u32 %rd113, %r530, 4;
add.s64 %rd114, %rd110, %rd113;
ld.global.nc.u32 %r533, [%rd114];
shr.s32 %r534, %r533, %r142;
and.b32 %r535, %r534, 252645135;
ld.global.nc.u32 %r536, [%rd109+8];
shr.s32 %r537, %r536, %r523;
and.b32 %r538, %r537, 808464432;
or.b32 %r539, %r538, %r535;
shr.u32 %r540, %r539, 8;
shr.u32 %r541, %r539, 16;
shr.u32 %r238, %r539, 24;
mov.f32 %f33, 0f3F800000;
mov.f32 %f34, 0fBF800000;
ld.global.nc.u32 %r220, [%rd109];
{ cvt.rn.f16.f32 %rs2, %f34;}
{ cvt.rn.f16.f32 %rs1, %f33;}
mov.b32 %r221, {%rs1, %rs2};
{mul.f16x2 %r219,%r220,%r221;
}
and.b32 %r222, %r527, 63;
and.b32 %r223, %r539, 63;
cvt.rn.f16.s32 %rs4, %r223;
cvt.rn.f16.s32 %rs3, %r222;
mov.b32 %r226, {%rs3, %rs4};
{mul.f16x2 %r224,%r219,%r226;
}
st.shared.u32 [%r23+2336], %r224;
and.b32 %r227, %r528, 63;
and.b32 %r228, %r540, 63;
cvt.rn.f16.s32 %rs6, %r228;
cvt.rn.f16.s32 %rs5, %r227;
mov.b32 %r231, {%rs5, %rs6};
{mul.f16x2 %r229,%r219,%r231;
}
st.shared.u32 [%r23+2340], %r229;
and.b32 %r232, %r529, 63;
and.b32 %r233, %r541, 63;
cvt.rn.f16.s32 %rs8, %r233;
cvt.rn.f16.s32 %rs7, %r232;
mov.b32 %r236, {%rs7, %rs8};
{mul.f16x2 %r234,%r219,%r236;
}
st.shared.u32 [%r23+2344], %r234;
cvt.rn.f16.s32 %rs10, %r238;
cvt.rn.f16.s32 %rs9, %r237;
mov.b32 %r241, {%rs9, %rs10};
{mul.f16x2 %r239,%r219,%r241;
}
st.shared.u32 [%r23+2348], %r239;
mul.lo.s32 %r542, %r92, %r1126;
mul.lo.s32 %r543, %r542, 72;
cvt.s64.s32 %rd115, %r543;
add.s64 %rd116, %rd115, %rd25;
cvt.s64.s32 %rd117, %r3;
add.s64 %rd118, %rd116, %rd117;
cvta.to.global.u64 %rd119, %rd48;
shl.b64 %rd120, %rd118, 2;
add.s64 %rd121, %rd119, %rd120;
ld.global.nc.u32 %r546, [%rd121];
st.shared.u32 [%r549+32], %r546;
ld.global.nc.u32 %r550, [%rd121+1024];
st.shared.u32 [%r549+1056], %r550;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r242, %r243, %r244, %r245}, [%rd12];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r246, %r247, %r248, %r249}, [%rd13];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r250, %r251, %r252, %r253}, [%rd14];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r254, %r255, %r256, %r257}, [%rd15];
ld.shared.u32 %r259, [%r1112+2336];
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f36, high;}
ld.shared.u32 %r261, [%r1112+2340];
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f38, high;}
ld.shared.u32 %r263, [%r1112+2344];
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f40, high;}
ld.shared.u32 %r265, [%r1112+2348];
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f42, high;}
ld.shared.u32 %r267, [%r1112+4768];
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f44, high;}
ld.shared.u32 %r269, [%r1112+4772];
{.reg .f16 low,high;
mov.b32 {low,high},%r269;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r269;
cvt.f32.f16 %f46, high;}
ld.shared.u32 %r271, [%r1112+4776];
{.reg .f16 low,high;
mov.b32 {low,high},%r271;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r271;
cvt.f32.f16 %f48, high;}
ld.shared.u32 %r273, [%r1112+4780];
{.reg .f16 low,high;
mov.b32 {low,high},%r273;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r273;
cvt.f32.f16 %f50, high;}
ld.shared.u32 %r286, [%r1115+48];
ld.shared.u32 %r287, [%r1115+64];
mad.lo.s32 %r552, %r1114, 288, %r148;
ld.shared.u32 %r275, [%r552+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f52, high;}
ld.shared.u32 %r277, [%r552+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f54, high;}
mov.u32 %r278, %r436;
mov.u32 %r279, %r436;
mov.u32 %r280, %r436;
mov.u32 %r281, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r278, %r279, %r280, %r281}, {%r242, %r243, %r244, %r245}, {%r286, %r287}, {%r278, %r279, %r280, %r281};
mul.ftz.f32 %f99, %f35, %f51;
cvt.rn.f32.s32 %f100, %r278;
fma.rn.ftz.f32 %f101, %f99, %f100, %f428;
fma.rn.ftz.f32 %f102, %f36, %f52, %f101;
mul.ftz.f32 %f103, %f35, %f53;
cvt.rn.f32.s32 %f104, %r279;
fma.rn.ftz.f32 %f105, %f103, %f104, %f427;
fma.rn.ftz.f32 %f106, %f36, %f54, %f105;
mul.ftz.f32 %f107, %f43, %f51;
cvt.rn.f32.s32 %f108, %r280;
fma.rn.ftz.f32 %f109, %f107, %f108, %f426;
fma.rn.ftz.f32 %f110, %f44, %f52, %f109;
mul.ftz.f32 %f111, %f43, %f53;
cvt.rn.f32.s32 %f112, %r281;
fma.rn.ftz.f32 %f113, %f111, %f112, %f425;
fma.rn.ftz.f32 %f114, %f44, %f54, %f113;
ld.shared.u32 %r304, [%r1115+80];
ld.shared.u32 %r305, [%r1115+96];
ld.shared.u32 %r293, [%r552+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f56, high;}
ld.shared.u32 %r295, [%r552+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f58, high;}
mov.u32 %r296, %r436;
mov.u32 %r297, %r436;
mov.u32 %r298, %r436;
mov.u32 %r299, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r296, %r297, %r298, %r299}, {%r246, %r247, %r248, %r249}, {%r304, %r305}, {%r296, %r297, %r298, %r299};
mul.ftz.f32 %f115, %f37, %f55;
cvt.rn.f32.s32 %f116, %r296;
fma.rn.ftz.f32 %f117, %f115, %f116, %f102;
fma.rn.ftz.f32 %f118, %f38, %f56, %f117;
mul.ftz.f32 %f119, %f37, %f57;
cvt.rn.f32.s32 %f120, %r297;
fma.rn.ftz.f32 %f121, %f119, %f120, %f106;
fma.rn.ftz.f32 %f122, %f38, %f58, %f121;
mul.ftz.f32 %f123, %f45, %f55;
cvt.rn.f32.s32 %f124, %r298;
fma.rn.ftz.f32 %f125, %f123, %f124, %f110;
fma.rn.ftz.f32 %f126, %f46, %f56, %f125;
mul.ftz.f32 %f127, %f45, %f57;
cvt.rn.f32.s32 %f128, %r299;
fma.rn.ftz.f32 %f129, %f127, %f128, %f114;
fma.rn.ftz.f32 %f130, %f46, %f58, %f129;
ld.shared.u32 %r322, [%r1115+112];
ld.shared.u32 %r323, [%r1115+128];
ld.shared.u32 %r311, [%r552+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f60, high;}
ld.shared.u32 %r313, [%r552+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f62, high;}
mov.u32 %r314, %r436;
mov.u32 %r315, %r436;
mov.u32 %r316, %r436;
mov.u32 %r317, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r314, %r315, %r316, %r317}, {%r250, %r251, %r252, %r253}, {%r322, %r323}, {%r314, %r315, %r316, %r317};
mul.ftz.f32 %f131, %f39, %f59;
cvt.rn.f32.s32 %f132, %r314;
fma.rn.ftz.f32 %f133, %f131, %f132, %f118;
fma.rn.ftz.f32 %f134, %f40, %f60, %f133;
mul.ftz.f32 %f135, %f39, %f61;
cvt.rn.f32.s32 %f136, %r315;
fma.rn.ftz.f32 %f137, %f135, %f136, %f122;
fma.rn.ftz.f32 %f138, %f40, %f62, %f137;
mul.ftz.f32 %f139, %f47, %f59;
cvt.rn.f32.s32 %f140, %r316;
fma.rn.ftz.f32 %f141, %f139, %f140, %f126;
fma.rn.ftz.f32 %f142, %f48, %f60, %f141;
mul.ftz.f32 %f143, %f47, %f61;
cvt.rn.f32.s32 %f144, %r317;
fma.rn.ftz.f32 %f145, %f143, %f144, %f130;
fma.rn.ftz.f32 %f146, %f48, %f62, %f145;
ld.shared.u32 %r340, [%r1115+144];
ld.shared.u32 %r341, [%r1115+160];
ld.shared.u32 %r329, [%r552+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f64, high;}
ld.shared.u32 %r331, [%r552+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f66, high;}
mov.u32 %r332, %r436;
mov.u32 %r333, %r436;
mov.u32 %r334, %r436;
mov.u32 %r335, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r332, %r333, %r334, %r335}, {%r254, %r255, %r256, %r257}, {%r340, %r341}, {%r332, %r333, %r334, %r335};
mul.ftz.f32 %f147, %f41, %f63;
cvt.rn.f32.s32 %f148, %r332;
fma.rn.ftz.f32 %f149, %f147, %f148, %f134;
fma.rn.ftz.f32 %f150, %f42, %f64, %f149;
mul.ftz.f32 %f151, %f41, %f65;
cvt.rn.f32.s32 %f152, %r333;
fma.rn.ftz.f32 %f153, %f151, %f152, %f138;
fma.rn.ftz.f32 %f154, %f42, %f66, %f153;
mul.ftz.f32 %f155, %f49, %f63;
cvt.rn.f32.s32 %f156, %r334;
fma.rn.ftz.f32 %f157, %f155, %f156, %f142;
fma.rn.ftz.f32 %f158, %f50, %f64, %f157;
mul.ftz.f32 %f159, %f49, %f65;
cvt.rn.f32.s32 %f160, %r335;
fma.rn.ftz.f32 %f161, %f159, %f160, %f146;
fma.rn.ftz.f32 %f162, %f50, %f66, %f161;
bar.sync 0;
mad.lo.s32 %r553, %r1126, 72, 36;
mul.lo.s32 %r554, %r553, %r92;
cvt.s64.s32 %rd122, %r554;
add.s64 %rd123, %rd122, %rd25;
add.s64 %rd124, %rd123, %rd117;
shl.b64 %rd125, %rd124, 2;
add.s64 %rd126, %rd119, %rd125;
ld.global.nc.u32 %r555, [%rd126];
st.shared.u32 [%r549+32], %r555;
ld.global.nc.u32 %r556, [%rd126+1024];
st.shared.u32 [%r549+1056], %r556;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r346, %r347, %r348, %r349}, [%rd16];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r350, %r351, %r352, %r353}, [%rd17];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r354, %r355, %r356, %r357}, [%rd18];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r358, %r359, %r360, %r361}, [%rd19];
ld.shared.u32 %r363, [%r1112+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f68, high;}
ld.shared.u32 %r365, [%r1112+2356];
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f70, high;}
ld.shared.u32 %r367, [%r1112+2360];
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f72, high;}
ld.shared.u32 %r369, [%r1112+2364];
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f74, high;}
ld.shared.u32 %r371, [%r1112+4784];
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f76, high;}
ld.shared.u32 %r373, [%r1112+4788];
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f78, high;}
ld.shared.u32 %r375, [%r1112+4792];
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f80, high;}
ld.shared.u32 %r377, [%r1112+4796];
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f82, high;}
ld.shared.u32 %r390, [%r1115+48];
ld.shared.u32 %r391, [%r1115+64];
ld.shared.u32 %r379, [%r552+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f84, high;}
ld.shared.u32 %r381, [%r552+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f86, high;}
mov.u32 %r382, %r436;
mov.u32 %r383, %r436;
mov.u32 %r384, %r436;
mov.u32 %r385, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r382, %r383, %r384, %r385}, {%r346, %r347, %r348, %r349}, {%r390, %r391}, {%r382, %r383, %r384, %r385};
mul.ftz.f32 %f163, %f67, %f83;
cvt.rn.f32.s32 %f164, %r382;
fma.rn.ftz.f32 %f165, %f163, %f164, %f150;
fma.rn.ftz.f32 %f166, %f68, %f84, %f165;
mul.ftz.f32 %f167, %f67, %f85;
cvt.rn.f32.s32 %f168, %r383;
fma.rn.ftz.f32 %f169, %f167, %f168, %f154;
fma.rn.ftz.f32 %f170, %f68, %f86, %f169;
mul.ftz.f32 %f171, %f75, %f83;
cvt.rn.f32.s32 %f172, %r384;
fma.rn.ftz.f32 %f173, %f171, %f172, %f158;
fma.rn.ftz.f32 %f174, %f76, %f84, %f173;
mul.ftz.f32 %f175, %f75, %f85;
cvt.rn.f32.s32 %f176, %r385;
fma.rn.ftz.f32 %f177, %f175, %f176, %f162;
fma.rn.ftz.f32 %f178, %f76, %f86, %f177;
ld.shared.u32 %r408, [%r1115+80];
ld.shared.u32 %r409, [%r1115+96];
ld.shared.u32 %r397, [%r552+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r397;
cvt.f32.f16 %f87, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r397;
cvt.f32.f16 %f88, high;}
ld.shared.u32 %r399, [%r552+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r399;
cvt.f32.f16 %f89, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r399;
cvt.f32.f16 %f90, high;}
mov.u32 %r400, %r436;
mov.u32 %r401, %r436;
mov.u32 %r402, %r436;
mov.u32 %r403, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r400, %r401, %r402, %r403}, {%r350, %r351, %r352, %r353}, {%r408, %r409}, {%r400, %r401, %r402, %r403};
mul.ftz.f32 %f179, %f69, %f87;
cvt.rn.f32.s32 %f180, %r400;
fma.rn.ftz.f32 %f181, %f179, %f180, %f166;
fma.rn.ftz.f32 %f182, %f70, %f88, %f181;
mul.ftz.f32 %f183, %f69, %f89;
cvt.rn.f32.s32 %f184, %r401;
fma.rn.ftz.f32 %f185, %f183, %f184, %f170;
fma.rn.ftz.f32 %f186, %f70, %f90, %f185;
mul.ftz.f32 %f187, %f77, %f87;
cvt.rn.f32.s32 %f188, %r402;
fma.rn.ftz.f32 %f189, %f187, %f188, %f174;
fma.rn.ftz.f32 %f190, %f78, %f88, %f189;
mul.ftz.f32 %f191, %f77, %f89;
cvt.rn.f32.s32 %f192, %r403;
fma.rn.ftz.f32 %f193, %f191, %f192, %f178;
fma.rn.ftz.f32 %f194, %f78, %f90, %f193;
ld.shared.u32 %r426, [%r1115+112];
ld.shared.u32 %r427, [%r1115+128];
ld.shared.u32 %r415, [%r552+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r415;
cvt.f32.f16 %f91, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r415;
cvt.f32.f16 %f92, high;}
ld.shared.u32 %r417, [%r552+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r417;
cvt.f32.f16 %f93, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r417;
cvt.f32.f16 %f94, high;}
mov.u32 %r418, %r436;
mov.u32 %r419, %r436;
mov.u32 %r420, %r436;
mov.u32 %r421, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r418, %r419, %r420, %r421}, {%r354, %r355, %r356, %r357}, {%r426, %r427}, {%r418, %r419, %r420, %r421};
mul.ftz.f32 %f195, %f71, %f91;
cvt.rn.f32.s32 %f196, %r418;
fma.rn.ftz.f32 %f197, %f195, %f196, %f182;
fma.rn.ftz.f32 %f198, %f72, %f92, %f197;
mul.ftz.f32 %f199, %f71, %f93;
cvt.rn.f32.s32 %f200, %r419;
fma.rn.ftz.f32 %f201, %f199, %f200, %f186;
fma.rn.ftz.f32 %f202, %f72, %f94, %f201;
mul.ftz.f32 %f203, %f79, %f91;
cvt.rn.f32.s32 %f204, %r420;
fma.rn.ftz.f32 %f205, %f203, %f204, %f190;
fma.rn.ftz.f32 %f206, %f80, %f92, %f205;
mul.ftz.f32 %f207, %f79, %f93;
cvt.rn.f32.s32 %f208, %r421;
fma.rn.ftz.f32 %f209, %f207, %f208, %f194;
fma.rn.ftz.f32 %f210, %f80, %f94, %f209;
ld.shared.u32 %r444, [%r1115+144];
ld.shared.u32 %r445, [%r1115+160];
ld.shared.u32 %r433, [%r552+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r433;
cvt.f32.f16 %f95, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r433;
cvt.f32.f16 %f96, high;}
ld.shared.u32 %r435, [%r552+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r435;
cvt.f32.f16 %f97, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r435;
cvt.f32.f16 %f98, high;}
mov.u32 %r437, %r436;
mov.u32 %r438, %r436;
mov.u32 %r439, %r436;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r436, %r437, %r438, %r439}, {%r358, %r359, %r360, %r361}, {%r444, %r445}, {%r436, %r437, %r438, %r439};
mul.ftz.f32 %f211, %f73, %f95;
cvt.rn.f32.s32 %f212, %r436;
fma.rn.ftz.f32 %f213, %f211, %f212, %f198;
fma.rn.ftz.f32 %f428, %f74, %f96, %f213;
mul.ftz.f32 %f214, %f73, %f97;
cvt.rn.f32.s32 %f215, %r437;
fma.rn.ftz.f32 %f216, %f214, %f215, %f202;
fma.rn.ftz.f32 %f427, %f74, %f98, %f216;
mul.ftz.f32 %f217, %f81, %f95;
cvt.rn.f32.s32 %f218, %r438;
fma.rn.ftz.f32 %f219, %f217, %f218, %f206;
fma.rn.ftz.f32 %f426, %f82, %f96, %f219;
mul.ftz.f32 %f220, %f81, %f97;
cvt.rn.f32.s32 %f221, %r439;
fma.rn.ftz.f32 %f222, %f220, %f221, %f210;
fma.rn.ftz.f32 %f425, %f82, %f98, %f222;
bar.sync 0;
add.s32 %r1126, %r1126, 1;
setp.lt.s32 %p14, %r1126, %r88;
@%p14 bra $L__BB96_17;
$L__BB96_18:
shl.b32 %r558, %r2, 1;
and.b32 %r559, %r558, 6;
setp.ge.s32 %p15, %r559, %r46;
@%p15 bra $L__BB96_20;
shl.b32 %r561, %r2, 3;
and.b32 %r562, %r561, 24;
add.s32 %r564, %r117, %r562;
ld.shared.u32 %r565, [%r564];
add.s32 %r569, %r143, %r160;
mad.lo.s32 %r570, %r565, %r93, %r569;
cvt.s64.s32 %rd127, %r570;
add.s64 %rd128, %rd24, %rd127;
cvta.to.global.u64 %rd129, %rd51;
shl.b64 %rd130, %rd128, 2;
add.s64 %rd131, %rd129, %rd130;
st.global.f32 [%rd131], %f428;
$L__BB96_20:
or.b32 %r574, %r559, 1;
setp.ge.s32 %p16, %r574, %r46;
@%p16 bra $L__BB96_22;
shl.b32 %r576, %r2, 3;
and.b32 %r577, %r576, 24;
add.s32 %r579, %r117, %r577;
ld.shared.u32 %r580, [%r579+4];
add.s32 %r584, %r143, %r160;
mad.lo.s32 %r585, %r580, %r93, %r584;
cvt.s64.s32 %rd132, %r585;
add.s64 %rd133, %rd24, %rd132;
cvta.to.global.u64 %rd134, %rd51;
shl.b64 %rd135, %rd133, 2;
add.s64 %rd136, %rd134, %rd135;
st.global.f32 [%rd136], %f427;
$L__BB96_22:
@%p15 bra $L__BB96_24;
shl.b32 %r590, %r2, 3;
and.b32 %r591, %r590, 24;
add.s32 %r593, %r117, %r591;
ld.shared.u32 %r594, [%r593];
add.s32 %r598, %r143, %r160;
mad.lo.s32 %r599, %r594, %r93, %r598;
add.s32 %r600, %r599, 8;
cvt.s64.s32 %rd137, %r600;
add.s64 %rd138, %rd24, %rd137;
cvta.to.global.u64 %rd139, %rd51;
shl.b64 %rd140, %rd138, 2;
add.s64 %rd141, %rd139, %rd140;
st.global.f32 [%rd141], %f426;
$L__BB96_24:
@%p16 bra $L__BB96_26;
shl.b32 %r606, %r2, 3;
and.b32 %r607, %r606, 24;
add.s32 %r609, %r117, %r607;
ld.shared.u32 %r610, [%r609+4];
add.s32 %r614, %r143, %r160;
mad.lo.s32 %r615, %r610, %r93, %r614;
add.s32 %r616, %r615, 8;
cvt.s64.s32 %rd142, %r616;
add.s64 %rd143, %rd24, %rd142;
cvta.to.global.u64 %rd144, %rd51;
shl.b64 %rd145, %rd143, 2;
add.s64 %rd146, %rd144, %rd145;
st.global.f32 [%rd146], %f425;
$L__BB96_26:
add.s32 %r618, %r1121, %r88;
mul.hi.u32 %r619, %r618, %r86;
add.s32 %r620, %r619, %r618;
shr.u32 %r621, %r620, %r87;
mul.lo.s32 %r1121, %r621, %r88;
sub.s32 %r53, %r20, %r1121;
setp.lt.s32 %p27, %r1121, %r20;
setp.le.u32 %p19, %r88, %r53;
and.pred %p20, %p27, %p19;
mov.u32 %r1126, 0;
@%p20 bra $L__BB96_10;
min.u32 %r1129, %r88, %r53;
mov.u32 %r1126, 0;
$L__BB96_28:
not.pred %p21, %p27;
@%p21 bra $L__BB96_39;
mul.hi.u32 %r623, %r1121, %r86;
add.s32 %r624, %r623, %r1121;
shr.u32 %r625, %r624, %r87;
mul.hi.u32 %r626, %r625, %r112;
add.s32 %r627, %r625, %r626;
shr.u32 %r628, %r627, %r113;
mul.lo.s32 %r629, %r628, %r114;
sub.s32 %r58, %r625, %r629;
mul.hi.u32 %r630, %r628, %r97;
add.s32 %r631, %r628, %r630;
shr.u32 %r632, %r631, %r98;
mul.lo.s32 %r633, %r632, %r99;
sub.s32 %r1130, %r628, %r633;
mul.hi.u32 %r634, %r632, %r106;
add.s32 %r635, %r632, %r634;
shr.u32 %r60, %r635, %r107;
mul.lo.s32 %r636, %r60, %r108;
sub.s32 %r61, %r632, %r636;
shl.b32 %r1131, %r58, 3;
mul.lo.s32 %r637, %r1130, %r101;
mad.lo.s32 %r1132, %r61, %r110, %r637;
setp.eq.s64 %p22, %rd49, 0;
@%p22 bra $L__BB96_34;
cvta.to.global.u64 %rd147, %rd50;
mul.wide.s32 %rd148, %r58, 16;
add.s64 %rd27, %rd147, %rd148;
ld.global.nc.u32 %r638, [%rd27+8];
ld.global.nc.u32 %r1131, [%rd27+4];
setp.eq.s32 %p23, %r1131, %r638;
@%p23 bra $L__BB96_39;
ld.global.nc.u32 %r1130, [%rd27];
bar.sync 0;
@%p4 bra $L__BB96_33;
st.shared.u32 [%r4], %r3;
$L__BB96_33:
bar.sync 0;
mov.u32 %r1132, 0;
$L__BB96_34:
mad.lo.s32 %r69, %r1131, 36, %r1132;
setp.lt.s32 %p25, %r1126, %r1129;
@%p25 bra $L__BB96_36;
bra.uni $L__BB96_35;
$L__BB96_36:
shl.b32 %r1108, %r3, 2;
shr.u32 %r1107, %r2, 1;
shl.b32 %r1106, %r1, 4;
add.s32 %r1105, %r1106, %r1107;
and.b32 %r1104, %r1105, 127;
cvt.s64.s32 %rd28, %r69;
shr.s32 %r652, %r2, 31;
shr.u32 %r653, %r652, 29;
add.s32 %r654, %r2, %r653;
shl.b32 %r655, %r654, 1;
and.b32 %r656, %r655, 1073741808;
and.b32 %r657, %r654, -8;
sub.s32 %r658, %r2, %r657;
mul.lo.s32 %r664, %r1104, %r91;
and.b32 %r665, %r2, 1;
add.s32 %r666, %r665, %r665;
shl.b32 %r667, %r2, 1;
and.b32 %r70, %r667, 2;
add.s32 %r668, %r665, 1;
mul.lo.s32 %r670, %r1, 1216;
cvt.s64.s32 %rd149, %r670;
and.b32 %r671, %r2, 15;
shr.u32 %r672, %r2, 2;
and.b32 %r673, %r672, 1073741820;
mad.lo.s32 %r674, %r671, 76, %r673;
cvt.u64.u32 %rd150, %r674;
mul.lo.s32 %r675, %r1, %r91;
mad.lo.s32 %r676, %r1, 76, %r658;
add.s32 %r677, %r676, %r656;
shl.b32 %r678, %r677, 2;
add.s32 %r680, %r148, %r678;
cvt.s64.s32 %rd29, %r3;
add.s64 %rd151, %rd150, %rd149;
shl.b64 %rd152, %rd151, 2;
{ .reg .b64 %tmp;
cvt.u64.u32 %tmp, %r148;
cvta.shared.u64 %rd153, %tmp; }
add.s64 %rd154, %rd153, %rd152;
add.s64 %rd30, %rd154, 2080;
add.s64 %rd31, %rd154, 2112;
add.s64 %rd32, %rd154, 2144;
add.s64 %rd33, %rd154, 2176;
add.s64 %rd34, %rd154, 2208;
add.s64 %rd35, %rd154, 2240;
add.s64 %rd36, %rd154, 2272;
add.s64 %rd37, %rd154, 2304;
mad.lo.s32 %r683, %r1126, 72, 36;
mul.lo.s32 %r1134, %r92, %r683;
mul.lo.s32 %r74, %r92, 72;
mul.lo.s32 %r684, %r1126, %r92;
mul.lo.s32 %r1133, %r684, 72;
mul.wide.s32 %rd155, %r675, 144;
shl.b32 %r685, %r91, 7;
mad.lo.s32 %r686, %r685, %r60, %r1126;
mul.hi.u32 %r687, %r61, %r103;
add.s32 %r688, %r687, %r61;
shr.u32 %r689, %r688, %r104;
mad.lo.s32 %r690, %r689, %r109, %r686;
mul.hi.u32 %r691, %r1130, %r94;
add.s32 %r692, %r691, %r1130;
shr.u32 %r693, %r692, %r95;
mad.lo.s32 %r694, %r693, %r100, %r690;
mul.wide.s32 %rd156, %r694, 144;
add.s64 %rd157, %rd155, %rd156;
mul.wide.s32 %rd158, %r2, 4;
add.s64 %rd38, %rd157, %rd158;
mul.wide.u32 %rd159, %r668, 4;
mul.wide.s32 %rd160, %r664, 144;
add.s64 %rd161, %rd159, %rd160;
add.s64 %rd162, %rd161, %rd156;
add.s64 %rd39, %rd162, -4;
add.s64 %rd40, %rd160, %rd156;
mul.wide.u32 %rd163, %r666, 4;
or.b64 %rd164, %rd163, %rd160;
add.s64 %rd41, %rd164, %rd156;
shl.b32 %r695, %r91, 3;
mul.wide.s32 %rd42, %r695, 144;
cvta.to.global.u64 %rd218, %rd47;
cvta.to.global.u64 %rd44, %rd48;
and.b32 %r696, %r2, 3;
mad.lo.s32 %r76, %r696, 288, %r148;
add.s32 %r77, %r148, %r1108;
mul.lo.s32 %r698, %r672, 36;
or.b32 %r699, %r696, %r698;
shl.b32 %r700, %r699, 2;
add.s32 %r78, %r148, %r700;
add.s32 %r701, %r1106, %r672;
mad.lo.s32 %r79, %r701, 304, %r148;
mov.f32 %f433, 0f00000000;
mov.f32 %f434, %f433;
mov.f32 %f435, %f433;
mov.f32 %f436, %f433;
$L__BB96_37:
add.s64 %rd173, %rd218, %rd38;
add.s64 %rd174, %rd173, 16;
ld.global.nc.u32 %r933, [%rd173+16];
and.b32 %r934, %r933, 252645135;
mov.u32 %r919, 0;
add.s32 %r1071, %r680, 2080;
st.shared.u32 [%r1071], %r934;
shr.u32 %r935, %r933, 4;
and.b32 %r936, %r935, 252645135;
add.s32 %r1072, %r680, 2080;
st.shared.u32 [%r1072+32], %r936;
add.s64 %rd175, %rd174, %rd42;
ld.global.nc.u32 %r937, [%rd175];
and.b32 %r938, %r937, 252645135;
add.s32 %r1073, %r680, 2080;
st.shared.u32 [%r1073+2432], %r938;
shr.u32 %r939, %r937, 4;
and.b32 %r940, %r939, 252645135;
add.s32 %r1074, %r680, 2080;
st.shared.u32 [%r1074+2464], %r940;
add.s64 %rd176, %rd175, %rd42;
ld.global.nc.u32 %r941, [%rd176];
and.b32 %r942, %r941, 252645135;
add.s32 %r1075, %r680, 2080;
st.shared.u32 [%r1075+4864], %r942;
shr.u32 %r943, %r941, 4;
and.b32 %r944, %r943, 252645135;
add.s32 %r1076, %r680, 2080;
st.shared.u32 [%r1076+4896], %r944;
add.s64 %rd177, %rd176, %rd42;
ld.global.nc.u32 %r945, [%rd177];
and.b32 %r946, %r945, 252645135;
add.s32 %r1077, %r680, 2080;
st.shared.u32 [%r1077+7296], %r946;
shr.u32 %r947, %r945, 4;
and.b32 %r948, %r947, 252645135;
add.s32 %r1078, %r680, 2080;
st.shared.u32 [%r1078+7328], %r948;
add.s64 %rd178, %rd177, %rd42;
ld.global.nc.u32 %r949, [%rd178];
and.b32 %r950, %r949, 252645135;
add.s32 %r1079, %r680, 2080;
st.shared.u32 [%r1079+9728], %r950;
shr.u32 %r951, %r949, 4;
and.b32 %r952, %r951, 252645135;
add.s32 %r1080, %r680, 2080;
st.shared.u32 [%r1080+9760], %r952;
add.s64 %rd179, %rd178, %rd42;
ld.global.nc.u32 %r953, [%rd179];
and.b32 %r954, %r953, 252645135;
add.s32 %r1081, %r680, 2080;
st.shared.u32 [%r1081+12160], %r954;
shr.u32 %r955, %r953, 4;
and.b32 %r956, %r955, 252645135;
add.s32 %r1082, %r680, 2080;
st.shared.u32 [%r1082+12192], %r956;
add.s64 %rd180, %rd179, %rd42;
ld.global.nc.u32 %r957, [%rd180];
and.b32 %r958, %r957, 252645135;
add.s32 %r1083, %r680, 2080;
st.shared.u32 [%r1083+14592], %r958;
shr.u32 %r959, %r957, 4;
and.b32 %r960, %r959, 252645135;
add.s32 %r1084, %r680, 2080;
st.shared.u32 [%r1084+14624], %r960;
add.s64 %rd181, %rd180, %rd42;
ld.global.nc.u32 %r961, [%rd181];
and.b32 %r962, %r961, 252645135;
add.s32 %r1085, %r680, 2080;
st.shared.u32 [%r1085+17024], %r962;
shr.u32 %r963, %r961, 4;
and.b32 %r964, %r963, 252645135;
add.s32 %r1086, %r680, 2080;
st.shared.u32 [%r1086+17056], %r964;
add.s64 %rd182, %rd181, %rd42;
ld.global.nc.u32 %r965, [%rd182];
and.b32 %r966, %r965, 252645135;
add.s32 %r1087, %r680, 2080;
st.shared.u32 [%r1087+19456], %r966;
shr.u32 %r967, %r965, 4;
and.b32 %r968, %r967, 252645135;
add.s32 %r1088, %r680, 2080;
st.shared.u32 [%r1088+19488], %r968;
add.s64 %rd183, %rd182, %rd42;
ld.global.nc.u32 %r969, [%rd183];
and.b32 %r970, %r969, 252645135;
add.s32 %r1089, %r680, 2080;
st.shared.u32 [%r1089+21888], %r970;
shr.u32 %r971, %r969, 4;
and.b32 %r972, %r971, 252645135;
add.s32 %r1090, %r680, 2080;
st.shared.u32 [%r1090+21920], %r972;
add.s64 %rd184, %rd183, %rd42;
ld.global.nc.u32 %r973, [%rd184];
and.b32 %r974, %r973, 252645135;
add.s32 %r1091, %r680, 2080;
st.shared.u32 [%r1091+24320], %r974;
shr.u32 %r975, %r973, 4;
and.b32 %r976, %r975, 252645135;
add.s32 %r1092, %r680, 2080;
st.shared.u32 [%r1092+24352], %r976;
add.s64 %rd185, %rd184, %rd42;
ld.global.nc.u32 %r977, [%rd185];
and.b32 %r978, %r977, 252645135;
add.s32 %r1093, %r680, 2080;
st.shared.u32 [%r1093+26752], %r978;
shr.u32 %r979, %r977, 4;
and.b32 %r980, %r979, 252645135;
add.s32 %r1094, %r680, 2080;
st.shared.u32 [%r1094+26784], %r980;
add.s64 %rd186, %rd185, %rd42;
ld.global.nc.u32 %r981, [%rd186];
and.b32 %r982, %r981, 252645135;
add.s32 %r1095, %r680, 2080;
st.shared.u32 [%r1095+29184], %r982;
shr.u32 %r983, %r981, 4;
and.b32 %r984, %r983, 252645135;
add.s32 %r1096, %r680, 2080;
st.shared.u32 [%r1096+29216], %r984;
add.s64 %rd187, %rd186, %rd42;
ld.global.nc.u32 %r985, [%rd187];
and.b32 %r986, %r985, 252645135;
add.s32 %r1097, %r680, 2080;
st.shared.u32 [%r1097+31616], %r986;
shr.u32 %r987, %r985, 4;
and.b32 %r988, %r987, 252645135;
add.s32 %r1098, %r680, 2080;
st.shared.u32 [%r1098+31648], %r988;
add.s64 %rd188, %rd187, %rd42;
ld.global.nc.u32 %r989, [%rd188];
and.b32 %r990, %r989, 252645135;
add.s32 %r1099, %r680, 2080;
st.shared.u32 [%r1099+34048], %r990;
shr.u32 %r991, %r989, 4;
and.b32 %r992, %r991, 252645135;
add.s32 %r1100, %r680, 2080;
st.shared.u32 [%r1100+34080], %r992;
add.s64 %rd189, %rd188, %rd42;
ld.global.nc.u32 %r993, [%rd189];
and.b32 %r994, %r993, 252645135;
add.s32 %r1101, %r680, 2080;
st.shared.u32 [%r1101+36480], %r994;
shr.u32 %r995, %r993, 4;
and.b32 %r996, %r995, 252645135;
add.s32 %r1102, %r680, 2080;
st.shared.u32 [%r1102+36512], %r996;
add.s64 %rd190, %rd218, %rd40;
add.s64 %rd191, %rd218, %rd41;
ld.global.nc.u32 %r997, [%rd191+4];
and.b32 %r998, %r997, 252645135;
ld.global.nc.u32 %r999, [%rd190+4];
shr.s32 %r1000, %r999, %r70;
and.b32 %r1001, %r1000, 808464432;
or.b32 %r1002, %r1001, %r998;
shr.u32 %r1003, %r1002, 8;
shr.u32 %r1004, %r1002, 16;
shr.u32 %r720, %r1002, 24;
add.s64 %rd192, %rd218, %rd39;
ld.global.nc.u32 %r1005, [%rd192+8];
shr.s32 %r1006, %r1005, %r142;
and.b32 %r1007, %r1006, 252645135;
ld.global.nc.u32 %r1008, [%rd190+8];
shr.s32 %r1009, %r1008, %r70;
and.b32 %r1010, %r1009, 808464432;
or.b32 %r1011, %r1010, %r1007;
shr.u32 %r1012, %r1011, 8;
shr.u32 %r1013, %r1011, 16;
shr.u32 %r721, %r1011, 24;
mov.f32 %f231, 0f3F800000;
mov.f32 %f232, 0fBF800000;
ld.global.nc.u32 %r703, [%rd190];
{ cvt.rn.f16.f32 %rs12, %f232;}
{ cvt.rn.f16.f32 %rs11, %f231;}
mov.b32 %r704, {%rs11, %rs12};
{mul.f16x2 %r702,%r703,%r704;
}
and.b32 %r705, %r1002, 63;
and.b32 %r706, %r1011, 63;
cvt.rn.f16.s32 %rs14, %r706;
cvt.rn.f16.s32 %rs13, %r705;
mov.b32 %r709, {%rs13, %rs14};
{mul.f16x2 %r707,%r702,%r709;
}
st.shared.u32 [%r23+2336], %r707;
and.b32 %r710, %r1003, 63;
and.b32 %r711, %r1012, 63;
cvt.rn.f16.s32 %rs16, %r711;
cvt.rn.f16.s32 %rs15, %r710;
mov.b32 %r714, {%rs15, %rs16};
{mul.f16x2 %r712,%r702,%r714;
}
st.shared.u32 [%r23+2340], %r712;
and.b32 %r715, %r1004, 63;
and.b32 %r716, %r1013, 63;
cvt.rn.f16.s32 %rs18, %r716;
cvt.rn.f16.s32 %rs17, %r715;
mov.b32 %r719, {%rs17, %rs18};
{mul.f16x2 %r717,%r702,%r719;
}
st.shared.u32 [%r23+2344], %r717;
cvt.rn.f16.s32 %rs20, %r721;
cvt.rn.f16.s32 %rs19, %r720;
mov.b32 %r724, {%rs19, %rs20};
{mul.f16x2 %r722,%r702,%r724;
}
st.shared.u32 [%r23+2348], %r722;
cvt.s64.s32 %rd193, %r1133;
add.s64 %rd194, %rd193, %rd28;
add.s64 %rd195, %rd194, %rd29;
shl.b64 %rd196, %rd195, 2;
add.s64 %rd197, %rd44, %rd196;
ld.global.nc.u32 %r1014, [%rd197];
st.shared.u32 [%r77+32], %r1014;
ld.global.nc.u32 %r1015, [%rd197+1024];
st.shared.u32 [%r77+1056], %r1015;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r725, %r726, %r727, %r728}, [%rd30];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r729, %r730, %r731, %r732}, [%rd31];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r733, %r734, %r735, %r736}, [%rd32];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r737, %r738, %r739, %r740}, [%rd33];
ld.shared.u32 %r742, [%r79+2336];
{.reg .f16 low,high;
mov.b32 {low,high},%r742;
cvt.f32.f16 %f233, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r742;
cvt.f32.f16 %f234, high;}
ld.shared.u32 %r744, [%r79+2340];
{.reg .f16 low,high;
mov.b32 {low,high},%r744;
cvt.f32.f16 %f235, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r744;
cvt.f32.f16 %f236, high;}
ld.shared.u32 %r746, [%r79+2344];
{.reg .f16 low,high;
mov.b32 {low,high},%r746;
cvt.f32.f16 %f237, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r746;
cvt.f32.f16 %f238, high;}
ld.shared.u32 %r748, [%r79+2348];
{.reg .f16 low,high;
mov.b32 {low,high},%r748;
cvt.f32.f16 %f239, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r748;
cvt.f32.f16 %f240, high;}
ld.shared.u32 %r750, [%r79+4768];
{.reg .f16 low,high;
mov.b32 {low,high},%r750;
cvt.f32.f16 %f241, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r750;
cvt.f32.f16 %f242, high;}
ld.shared.u32 %r752, [%r79+4772];
{.reg .f16 low,high;
mov.b32 {low,high},%r752;
cvt.f32.f16 %f243, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r752;
cvt.f32.f16 %f244, high;}
ld.shared.u32 %r754, [%r79+4776];
{.reg .f16 low,high;
mov.b32 {low,high},%r754;
cvt.f32.f16 %f245, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r754;
cvt.f32.f16 %f246, high;}
ld.shared.u32 %r756, [%r79+4780];
{.reg .f16 low,high;
mov.b32 {low,high},%r756;
cvt.f32.f16 %f247, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r756;
cvt.f32.f16 %f248, high;}
ld.shared.u32 %r769, [%r78+48];
ld.shared.u32 %r770, [%r78+64];
ld.shared.u32 %r758, [%r76+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r758;
cvt.f32.f16 %f249, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r758;
cvt.f32.f16 %f250, high;}
ld.shared.u32 %r760, [%r76+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r760;
cvt.f32.f16 %f251, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r760;
cvt.f32.f16 %f252, high;}
mov.u32 %r761, %r919;
mov.u32 %r762, %r919;
mov.u32 %r763, %r919;
mov.u32 %r764, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r761, %r762, %r763, %r764}, {%r725, %r726, %r727, %r728}, {%r769, %r770}, {%r761, %r762, %r763, %r764};
mul.ftz.f32 %f297, %f233, %f249;
cvt.rn.f32.s32 %f298, %r761;
fma.rn.ftz.f32 %f299, %f297, %f298, %f436;
fma.rn.ftz.f32 %f300, %f234, %f250, %f299;
mul.ftz.f32 %f301, %f233, %f251;
cvt.rn.f32.s32 %f302, %r762;
fma.rn.ftz.f32 %f303, %f301, %f302, %f435;
fma.rn.ftz.f32 %f304, %f234, %f252, %f303;
mul.ftz.f32 %f305, %f241, %f249;
cvt.rn.f32.s32 %f306, %r763;
fma.rn.ftz.f32 %f307, %f305, %f306, %f434;
fma.rn.ftz.f32 %f308, %f242, %f250, %f307;
mul.ftz.f32 %f309, %f241, %f251;
cvt.rn.f32.s32 %f310, %r764;
fma.rn.ftz.f32 %f311, %f309, %f310, %f433;
fma.rn.ftz.f32 %f312, %f242, %f252, %f311;
ld.shared.u32 %r787, [%r78+80];
ld.shared.u32 %r788, [%r78+96];
ld.shared.u32 %r776, [%r76+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r776;
cvt.f32.f16 %f253, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r776;
cvt.f32.f16 %f254, high;}
ld.shared.u32 %r778, [%r76+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r778;
cvt.f32.f16 %f255, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r778;
cvt.f32.f16 %f256, high;}
mov.u32 %r779, %r919;
mov.u32 %r780, %r919;
mov.u32 %r781, %r919;
mov.u32 %r782, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r779, %r780, %r781, %r782}, {%r729, %r730, %r731, %r732}, {%r787, %r788}, {%r779, %r780, %r781, %r782};
mul.ftz.f32 %f313, %f235, %f253;
cvt.rn.f32.s32 %f314, %r779;
fma.rn.ftz.f32 %f315, %f313, %f314, %f300;
fma.rn.ftz.f32 %f316, %f236, %f254, %f315;
mul.ftz.f32 %f317, %f235, %f255;
cvt.rn.f32.s32 %f318, %r780;
fma.rn.ftz.f32 %f319, %f317, %f318, %f304;
fma.rn.ftz.f32 %f320, %f236, %f256, %f319;
mul.ftz.f32 %f321, %f243, %f253;
cvt.rn.f32.s32 %f322, %r781;
fma.rn.ftz.f32 %f323, %f321, %f322, %f308;
fma.rn.ftz.f32 %f324, %f244, %f254, %f323;
mul.ftz.f32 %f325, %f243, %f255;
cvt.rn.f32.s32 %f326, %r782;
fma.rn.ftz.f32 %f327, %f325, %f326, %f312;
fma.rn.ftz.f32 %f328, %f244, %f256, %f327;
ld.shared.u32 %r805, [%r78+112];
ld.shared.u32 %r806, [%r78+128];
ld.shared.u32 %r794, [%r76+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r794;
cvt.f32.f16 %f257, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r794;
cvt.f32.f16 %f258, high;}
ld.shared.u32 %r796, [%r76+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r796;
cvt.f32.f16 %f259, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r796;
cvt.f32.f16 %f260, high;}
mov.u32 %r797, %r919;
mov.u32 %r798, %r919;
mov.u32 %r799, %r919;
mov.u32 %r800, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r797, %r798, %r799, %r800}, {%r733, %r734, %r735, %r736}, {%r805, %r806}, {%r797, %r798, %r799, %r800};
mul.ftz.f32 %f329, %f237, %f257;
cvt.rn.f32.s32 %f330, %r797;
fma.rn.ftz.f32 %f331, %f329, %f330, %f316;
fma.rn.ftz.f32 %f332, %f238, %f258, %f331;
mul.ftz.f32 %f333, %f237, %f259;
cvt.rn.f32.s32 %f334, %r798;
fma.rn.ftz.f32 %f335, %f333, %f334, %f320;
fma.rn.ftz.f32 %f336, %f238, %f260, %f335;
mul.ftz.f32 %f337, %f245, %f257;
cvt.rn.f32.s32 %f338, %r799;
fma.rn.ftz.f32 %f339, %f337, %f338, %f324;
fma.rn.ftz.f32 %f340, %f246, %f258, %f339;
mul.ftz.f32 %f341, %f245, %f259;
cvt.rn.f32.s32 %f342, %r800;
fma.rn.ftz.f32 %f343, %f341, %f342, %f328;
fma.rn.ftz.f32 %f344, %f246, %f260, %f343;
ld.shared.u32 %r823, [%r78+144];
ld.shared.u32 %r824, [%r78+160];
ld.shared.u32 %r812, [%r76+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r812;
cvt.f32.f16 %f261, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r812;
cvt.f32.f16 %f262, high;}
ld.shared.u32 %r814, [%r76+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r814;
cvt.f32.f16 %f263, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r814;
cvt.f32.f16 %f264, high;}
mov.u32 %r815, %r919;
mov.u32 %r816, %r919;
mov.u32 %r817, %r919;
mov.u32 %r818, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r815, %r816, %r817, %r818}, {%r737, %r738, %r739, %r740}, {%r823, %r824}, {%r815, %r816, %r817, %r818};
mul.ftz.f32 %f345, %f239, %f261;
cvt.rn.f32.s32 %f346, %r815;
fma.rn.ftz.f32 %f347, %f345, %f346, %f332;
fma.rn.ftz.f32 %f348, %f240, %f262, %f347;
mul.ftz.f32 %f349, %f239, %f263;
cvt.rn.f32.s32 %f350, %r816;
fma.rn.ftz.f32 %f351, %f349, %f350, %f336;
fma.rn.ftz.f32 %f352, %f240, %f264, %f351;
mul.ftz.f32 %f353, %f247, %f261;
cvt.rn.f32.s32 %f354, %r817;
fma.rn.ftz.f32 %f355, %f353, %f354, %f340;
fma.rn.ftz.f32 %f356, %f248, %f262, %f355;
mul.ftz.f32 %f357, %f247, %f263;
cvt.rn.f32.s32 %f358, %r818;
fma.rn.ftz.f32 %f359, %f357, %f358, %f344;
fma.rn.ftz.f32 %f360, %f248, %f264, %f359;
bar.sync 0;
cvt.s64.s32 %rd198, %r1134;
add.s64 %rd199, %rd198, %rd28;
add.s64 %rd200, %rd199, %rd29;
shl.b64 %rd201, %rd200, 2;
add.s64 %rd202, %rd44, %rd201;
ld.global.nc.u32 %r1016, [%rd202];
st.shared.u32 [%r77+32], %r1016;
ld.global.nc.u32 %r1017, [%rd202+1024];
st.shared.u32 [%r77+1056], %r1017;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r829, %r830, %r831, %r832}, [%rd34];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r833, %r834, %r835, %r836}, [%rd35];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r837, %r838, %r839, %r840}, [%rd36];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r841, %r842, %r843, %r844}, [%rd37];
ld.shared.u32 %r846, [%r79+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r846;
cvt.f32.f16 %f265, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r846;
cvt.f32.f16 %f266, high;}
ld.shared.u32 %r848, [%r79+2356];
{.reg .f16 low,high;
mov.b32 {low,high},%r848;
cvt.f32.f16 %f267, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r848;
cvt.f32.f16 %f268, high;}
ld.shared.u32 %r850, [%r79+2360];
{.reg .f16 low,high;
mov.b32 {low,high},%r850;
cvt.f32.f16 %f269, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r850;
cvt.f32.f16 %f270, high;}
ld.shared.u32 %r852, [%r79+2364];
{.reg .f16 low,high;
mov.b32 {low,high},%r852;
cvt.f32.f16 %f271, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r852;
cvt.f32.f16 %f272, high;}
ld.shared.u32 %r854, [%r79+4784];
{.reg .f16 low,high;
mov.b32 {low,high},%r854;
cvt.f32.f16 %f273, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r854;
cvt.f32.f16 %f274, high;}
ld.shared.u32 %r856, [%r79+4788];
{.reg .f16 low,high;
mov.b32 {low,high},%r856;
cvt.f32.f16 %f275, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r856;
cvt.f32.f16 %f276, high;}
ld.shared.u32 %r858, [%r79+4792];
{.reg .f16 low,high;
mov.b32 {low,high},%r858;
cvt.f32.f16 %f277, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r858;
cvt.f32.f16 %f278, high;}
ld.shared.u32 %r860, [%r79+4796];
{.reg .f16 low,high;
mov.b32 {low,high},%r860;
cvt.f32.f16 %f279, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r860;
cvt.f32.f16 %f280, high;}
ld.shared.u32 %r873, [%r78+48];
ld.shared.u32 %r874, [%r78+64];
ld.shared.u32 %r862, [%r76+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r862;
cvt.f32.f16 %f281, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r862;
cvt.f32.f16 %f282, high;}
ld.shared.u32 %r864, [%r76+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r864;
cvt.f32.f16 %f283, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r864;
cvt.f32.f16 %f284, high;}
mov.u32 %r865, %r919;
mov.u32 %r866, %r919;
mov.u32 %r867, %r919;
mov.u32 %r868, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r865, %r866, %r867, %r868}, {%r829, %r830, %r831, %r832}, {%r873, %r874}, {%r865, %r866, %r867, %r868};
mul.ftz.f32 %f361, %f265, %f281;
cvt.rn.f32.s32 %f362, %r865;
fma.rn.ftz.f32 %f363, %f361, %f362, %f348;
fma.rn.ftz.f32 %f364, %f266, %f282, %f363;
mul.ftz.f32 %f365, %f265, %f283;
cvt.rn.f32.s32 %f366, %r866;
fma.rn.ftz.f32 %f367, %f365, %f366, %f352;
fma.rn.ftz.f32 %f368, %f266, %f284, %f367;
mul.ftz.f32 %f369, %f273, %f281;
cvt.rn.f32.s32 %f370, %r867;
fma.rn.ftz.f32 %f371, %f369, %f370, %f356;
fma.rn.ftz.f32 %f372, %f274, %f282, %f371;
mul.ftz.f32 %f373, %f273, %f283;
cvt.rn.f32.s32 %f374, %r868;
fma.rn.ftz.f32 %f375, %f373, %f374, %f360;
fma.rn.ftz.f32 %f376, %f274, %f284, %f375;
ld.shared.u32 %r891, [%r78+80];
ld.shared.u32 %r892, [%r78+96];
ld.shared.u32 %r880, [%r76+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r880;
cvt.f32.f16 %f285, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r880;
cvt.f32.f16 %f286, high;}
ld.shared.u32 %r882, [%r76+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r882;
cvt.f32.f16 %f287, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r882;
cvt.f32.f16 %f288, high;}
mov.u32 %r883, %r919;
mov.u32 %r884, %r919;
mov.u32 %r885, %r919;
mov.u32 %r886, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r883, %r884, %r885, %r886}, {%r833, %r834, %r835, %r836}, {%r891, %r892}, {%r883, %r884, %r885, %r886};
mul.ftz.f32 %f377, %f267, %f285;
cvt.rn.f32.s32 %f378, %r883;
fma.rn.ftz.f32 %f379, %f377, %f378, %f364;
fma.rn.ftz.f32 %f380, %f268, %f286, %f379;
mul.ftz.f32 %f381, %f267, %f287;
cvt.rn.f32.s32 %f382, %r884;
fma.rn.ftz.f32 %f383, %f381, %f382, %f368;
fma.rn.ftz.f32 %f384, %f268, %f288, %f383;
mul.ftz.f32 %f385, %f275, %f285;
cvt.rn.f32.s32 %f386, %r885;
fma.rn.ftz.f32 %f387, %f385, %f386, %f372;
fma.rn.ftz.f32 %f388, %f276, %f286, %f387;
mul.ftz.f32 %f389, %f275, %f287;
cvt.rn.f32.s32 %f390, %r886;
fma.rn.ftz.f32 %f391, %f389, %f390, %f376;
fma.rn.ftz.f32 %f392, %f276, %f288, %f391;
ld.shared.u32 %r909, [%r78+112];
ld.shared.u32 %r910, [%r78+128];
ld.shared.u32 %r898, [%r76+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r898;
cvt.f32.f16 %f289, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r898;
cvt.f32.f16 %f290, high;}
ld.shared.u32 %r900, [%r76+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r900;
cvt.f32.f16 %f291, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r900;
cvt.f32.f16 %f292, high;}
mov.u32 %r901, %r919;
mov.u32 %r902, %r919;
mov.u32 %r903, %r919;
mov.u32 %r904, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r901, %r902, %r903, %r904}, {%r837, %r838, %r839, %r840}, {%r909, %r910}, {%r901, %r902, %r903, %r904};
mul.ftz.f32 %f393, %f269, %f289;
cvt.rn.f32.s32 %f394, %r901;
fma.rn.ftz.f32 %f395, %f393, %f394, %f380;
fma.rn.ftz.f32 %f396, %f270, %f290, %f395;
mul.ftz.f32 %f397, %f269, %f291;
cvt.rn.f32.s32 %f398, %r902;
fma.rn.ftz.f32 %f399, %f397, %f398, %f384;
fma.rn.ftz.f32 %f400, %f270, %f292, %f399;
mul.ftz.f32 %f401, %f277, %f289;
cvt.rn.f32.s32 %f402, %r903;
fma.rn.ftz.f32 %f403, %f401, %f402, %f388;
fma.rn.ftz.f32 %f404, %f278, %f290, %f403;
mul.ftz.f32 %f405, %f277, %f291;
cvt.rn.f32.s32 %f406, %r904;
fma.rn.ftz.f32 %f407, %f405, %f406, %f392;
fma.rn.ftz.f32 %f408, %f278, %f292, %f407;
ld.shared.u32 %r927, [%r78+144];
ld.shared.u32 %r928, [%r78+160];
ld.shared.u32 %r916, [%r76+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r916;
cvt.f32.f16 %f293, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r916;
cvt.f32.f16 %f294, high;}
ld.shared.u32 %r918, [%r76+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r918;
cvt.f32.f16 %f295, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r918;
cvt.f32.f16 %f296, high;}
mov.u32 %r920, %r919;
mov.u32 %r921, %r919;
mov.u32 %r922, %r919;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r919, %r920, %r921, %r922}, {%r841, %r842, %r843, %r844}, {%r927, %r928}, {%r919, %r920, %r921, %r922};
mul.ftz.f32 %f409, %f271, %f293;
cvt.rn.f32.s32 %f410, %r919;
fma.rn.ftz.f32 %f411, %f409, %f410, %f396;
fma.rn.ftz.f32 %f436, %f272, %f294, %f411;
mul.ftz.f32 %f412, %f271, %f295;
cvt.rn.f32.s32 %f413, %r920;
fma.rn.ftz.f32 %f414, %f412, %f413, %f400;
fma.rn.ftz.f32 %f435, %f272, %f296, %f414;
mul.ftz.f32 %f415, %f279, %f293;
cvt.rn.f32.s32 %f416, %r921;
fma.rn.ftz.f32 %f417, %f415, %f416, %f404;
fma.rn.ftz.f32 %f434, %f280, %f294, %f417;
mul.ftz.f32 %f418, %f279, %f295;
cvt.rn.f32.s32 %f419, %r922;
fma.rn.ftz.f32 %f420, %f418, %f419, %f408;
fma.rn.ftz.f32 %f433, %f280, %f296, %f420;
bar.sync 0;
add.s32 %r1134, %r1134, %r74;
add.s32 %r1133, %r1133, %r74;
add.s64 %rd218, %rd218, 144;
add.s32 %r1126, %r1126, 1;
setp.lt.s32 %p26, %r1126, %r1129;
@%p26 bra $L__BB96_37;
bra.uni $L__BB96_38;
$L__BB96_35:
mov.f32 %f433, 0f00000000;
mov.f32 %f434, %f433;
mov.f32 %f435, %f433;
mov.f32 %f436, %f433;
$L__BB96_38:
ld.param.u64 %rd213, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6];
mov.u32 %r1103, %ctaid.x;
shr.u32 %r1019, %r2, 2;
add.s32 %r1022, %r143, %r1019;
shl.b32 %r1024, %r1103, 10;
cvt.u64.u32 %rd203, %r1024;
shl.b32 %r1025, %r2, 3;
and.b32 %r1026, %r1025, 24;
add.s32 %r1028, %r117, %r1026;
ld.shared.v2.u32 {%r1029, %r1030}, [%r1028];
shl.b32 %r1033, %r1029, 7;
add.s32 %r1034, %r1022, %r1033;
cvt.s64.s32 %rd204, %r1034;
add.s64 %rd205, %rd204, %rd203;
cvta.to.global.u64 %rd206, %rd213;
shl.b64 %rd207, %rd205, 2;
add.s64 %rd208, %rd206, %rd207;
st.global.f32 [%rd208], %f436;
shl.b32 %r1035, %r1030, 7;
add.s32 %r1036, %r1022, %r1035;
cvt.s64.s32 %rd209, %r1036;
add.s64 %rd210, %rd209, %rd203;
shl.b64 %rd211, %rd210, 2;
add.s64 %rd212, %rd206, %rd211;
st.global.f32 [%rd212], %f435;
st.global.f32 [%rd208+32], %f434;
st.global.f32 [%rd212+32], %f433;
$L__BB96_39:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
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
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<11>;
.reg .b16 %rs<11>;
.reg .f32 %f<219>;
.reg .b32 %r<506>;
.reg .b64 %rd<122>;
ld.param.u64 %rd23, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u64 %rd24, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd25, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd26, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u32 %r42, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r43, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r44, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r45, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r52, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r53, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r54, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r58, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r59, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r60, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
ld.param.u32 %r56, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r55, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r51, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u32 %r50, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r49, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r47, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r46, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u32 %r41, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
mov.u32 %r1, %tid.y;
shl.b32 %r61, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r61, %r2;
setp.gt.s32 %p1, %r3, 7;
shl.b32 %r62, %r3, 2;
mov.u32 %r63, ids_dst_shared;
)PTX"
R"PTX(add.s32 %r4, %r63, %r62;
@%p1 bra $L__BB97_2;
st.shared.u32 [%r4], %r3;
$L__BB97_2:
bar.sync 0;
mov.u32 %r64, %ctaid.z;
mul.hi.u32 %r65, %r64, %r49;
add.s32 %r66, %r65, %r64;
shr.u32 %r5, %r66, %r50;
mul.lo.s32 %r67, %r5, %r51;
sub.s32 %r499, %r64, %r67;
mov.u32 %r7, %ctaid.y;
mov.u32 %r68, %ctaid.x;
shl.b32 %r500, %r68, 3;
add.s32 %r69, %r500, 8;
min.s32 %r501, %r69, %r42;
mul.lo.s32 %r70, %r5, %r59;
mad.lo.s32 %r502, %r499, %r53, %r70;
mul.wide.s32 %rd28, %r5, %r60;
mul.wide.s32 %rd29, %r499, %r54;
cvt.s64.s32 %rd1, %r68;
mul.wide.s32 %rd30, %r68, %r45;
shl.b64 %rd31, %rd30, 3;
add.s64 %rd32, %rd28, %rd31;
add.s64 %rd120, %rd32, %rd29;
setp.eq.s64 %p2, %rd25, 0;
@%p2 bra $L__BB97_7;
cvta.to.global.u64 %rd33, %rd26;
shl.b64 %rd34, %rd1, 4;
add.s64 %rd3, %rd33, %rd34;
ld.global.nc.u32 %r501, [%rd3+8];
ld.global.nc.u32 %r500, [%rd3+4];
setp.eq.s32 %p3, %r500, %r501;
@%p3 bra $L__BB97_19;
ld.global.nc.u32 %r499, [%rd3];
@%p1 bra $L__BB97_6;
add.s32 %r71, %r500, %r3;
cvta.to.global.u64 %rd35, %rd25;
mul.wide.s32 %rd36, %r71, 4;
add.s64 %rd37, %rd35, %rd36;
ld.global.nc.u32 %r72, [%rd37];
st.shared.u32 [%r4], %r72;
$L__BB97_6:
bar.sync 0;
mov.u64 %rd120, 0;
mov.u32 %r502, 0;
$L__BB97_7:
mad.lo.s32 %r19, %r500, 36, %r502;
shl.b32 %r74, %r7, 7;
cvt.s64.s32 %rd39, %r74;
add.s64 %rd5, %rd120, %rd39;
sub.s32 %r20, %r501, %r500;
setp.gt.s32 %p5, %r41, 0;
@%p5 bra $L__BB97_9;
bra.uni $L__BB97_8;
$L__BB97_9:
cvt.s64.s32 %rd6, %r19;
shr.s32 %r77, %r2, 31;
shr.u32 %r78, %r77, 29;
add.s32 %r79, %r2, %r78;
shl.b32 %r80, %r79, 1;
and.b32 %r81, %r80, 1073741808;
and.b32 %r82, %r79, -8;
sub.s32 %r83, %r2, %r82;
shr.u32 %r84, %r2, 1;
shl.b32 %r85, %r1, 4;
add.s32 %r86, %r85, %r84;
and.b32 %r87, %r86, 127;
mul.lo.s32 %r88, %r87, %r43;
mov.u32 %r76, 0;
and.b32 %r89, %r2, 1;
add.s32 %r90, %r89, %r89;
add.s32 %r91, %r89, 1;
shl.b32 %r92, %r2, 2;
and.b32 %r21, %r92, 4;
mad.lo.s32 %r93, %r87, 76, %r21;
mul.lo.s32 %r94, %r1, 1216;
cvt.s64.s32 %rd40, %r94;
and.b32 %r95, %r2, 15;
shr.u32 %r96, %r2, 2;
and.b32 %r97, %r96, 1073741820;
mad.lo.s32 %r98, %r95, 76, %r97;
cvt.u64.u32 %rd41, %r98;
add.s32 %r99, %r85, %r96;
mul.lo.s32 %r100, %r96, 36;
and.b32 %r101, %r2, 3;
or.b32 %r102, %r101, %r100;
mul.lo.s32 %r103, %r1, %r43;
mad.lo.s32 %r104, %r1, 76, %r83;
add.s32 %r105, %r104, %r81;
shl.b32 %r106, %r105, 2;
mov.u32 %r107, data_mul_mat_q;
add.s32 %r108, %r107, %r106;
shl.b32 %r109, %r93, 2;
add.s32 %r23, %r107, %r109;
cvt.s64.s32 %rd7, %r3;
add.s32 %r24, %r107, %r62;
add.s64 %rd42, %rd41, %rd40;
shl.b64 %rd43, %rd42, 2;
{ .reg .b64 %tmp;
cvt.u64.u32 %tmp, %r107;
cvta.shared.u64 %rd44, %tmp; }
add.s64 %rd45, %rd44, %rd43;
add.s64 %rd8, %rd45, 2080;
add.s64 %rd9, %rd45, 2112;
add.s64 %rd10, %rd45, 2144;
add.s64 %rd11, %rd45, 2176;
mad.lo.s32 %r25, %r99, 304, %r107;
shl.b32 %r111, %r102, 2;
add.s32 %r26, %r107, %r111;
mad.lo.s32 %r27, %r101, 288, %r107;
add.s64 %rd12, %rd45, 2208;
add.s64 %rd13, %rd45, 2240;
add.s64 %rd14, %rd45, 2272;
add.s64 %rd15, %rd45, 2304;
mul.lo.s32 %r504, %r44, 36;
mul.wide.s32 %rd46, %r103, 144;
mul.lo.s32 %r112, %r7, %r43;
shl.b32 %r113, %r112, 7;
mul.hi.u32 %r114, %r5, %r55;
add.s32 %r115, %r114, %r5;
shr.u32 %r116, %r115, %r56;
mad.lo.s32 %r117, %r116, %r58, %r113;
mul.hi.u32 %r118, %r499, %r46;
add.s32 %r119, %r118, %r499;
shr.u32 %r120, %r119, %r47;
mad.lo.s32 %r121, %r120, %r52, %r117;
mul.wide.s32 %rd47, %r121, 144;
add.s64 %rd48, %rd46, %rd47;
mul.wide.s32 %rd49, %r2, 4;
add.s64 %rd16, %rd48, %rd49;
mul.wide.u32 %rd50, %r91, 4;
mul.wide.s32 %rd51, %r88, 144;
add.s64 %rd52, %rd50, %rd51;
add.s64 %rd53, %rd52, %rd47;
add.s64 %rd17, %rd53, -4;
add.s64 %rd18, %rd51, %rd47;
mul.wide.u32 %rd54, %r90, 4;
or.b64 %rd55, %rd54, %rd51;
add.s64 %rd19, %rd55, %rd47;
cvta.to.global.u64 %rd121, %rd23;
mov.f32 %f215, 0f00000000;
cvta.to.global.u64 %rd88, %rd24;
mov.u32 %r503, %r76;
mov.f32 %f216, %f215;
mov.f32 %f217, %f215;
mov.f32 %f218, %f215;
mov.u32 %r505, %r76;
$L__BB97_10:
add.s64 %rd64, %rd121, %rd16;
add.s64 %rd65, %rd64, 16;
ld.global.nc.u32 %r353, [%rd64+16];
and.b32 %r354, %r353, 252645135;
add.s32 %r461, %r108, 2080;
st.shared.u32 [%r461], %r354;
shr.u32 %r355, %r353, 4;
and.b32 %r356, %r355, 252645135;
add.s32 %r462, %r108, 2080;
st.shared.u32 [%r462+32], %r356;
shl.b32 %r357, %r43, 3;
mul.wide.s32 %rd66, %r357, 144;
add.s64 %rd67, %rd65, %rd66;
ld.global.nc.u32 %r358, [%rd67];
and.b32 %r359, %r358, 252645135;
add.s32 %r463, %r108, 2080;
st.shared.u32 [%r463+2432], %r359;
shr.u32 %r360, %r358, 4;
and.b32 %r361, %r360, 252645135;
add.s32 %r464, %r108, 2080;
st.shared.u32 [%r464+2464], %r361;
add.s64 %rd68, %rd67, %rd66;
ld.global.nc.u32 %r362, [%rd68];
and.b32 %r363, %r362, 252645135;
add.s32 %r465, %r108, 2080;
st.shared.u32 [%r465+4864], %r363;
shr.u32 %r364, %r362, 4;
and.b32 %r365, %r364, 252645135;
add.s32 %r466, %r108, 2080;
st.shared.u32 [%r466+4896], %r365;
add.s64 %rd69, %rd68, %rd66;
ld.global.nc.u32 %r366, [%rd69];
and.b32 %r367, %r366, 252645135;
add.s32 %r467, %r108, 2080;
st.shared.u32 [%r467+7296], %r367;
shr.u32 %r368, %r366, 4;
and.b32 %r369, %r368, 252645135;
add.s32 %r468, %r108, 2080;
st.shared.u32 [%r468+7328], %r369;
add.s64 %rd70, %rd69, %rd66;
ld.global.nc.u32 %r370, [%rd70];
and.b32 %r371, %r370, 252645135;
add.s32 %r469, %r108, 2080;
st.shared.u32 [%r469+9728], %r371;
shr.u32 %r372, %r370, 4;
and.b32 %r373, %r372, 252645135;
add.s32 %r470, %r108, 2080;
st.shared.u32 [%r470+9760], %r373;
add.s64 %rd71, %rd70, %rd66;
ld.global.nc.u32 %r374, [%rd71];
and.b32 %r375, %r374, 252645135;
add.s32 %r471, %r108, 2080;
st.shared.u32 [%r471+12160], %r375;
shr.u32 %r376, %r374, 4;
and.b32 %r377, %r376, 252645135;
add.s32 %r472, %r108, 2080;
st.shared.u32 [%r472+12192], %r377;
add.s64 %rd72, %rd71, %rd66;
ld.global.nc.u32 %r378, [%rd72];
and.b32 %r379, %r378, 252645135;
add.s32 %r473, %r108, 2080;
st.shared.u32 [%r473+14592], %r379;
shr.u32 %r380, %r378, 4;
and.b32 %r381, %r380, 252645135;
add.s32 %r474, %r108, 2080;
st.shared.u32 [%r474+14624], %r381;
add.s64 %rd73, %rd72, %rd66;
ld.global.nc.u32 %r382, [%rd73];
and.b32 %r383, %r382, 252645135;
add.s32 %r475, %r108, 2080;
st.shared.u32 [%r475+17024], %r383;
shr.u32 %r384, %r382, 4;
and.b32 %r385, %r384, 252645135;
add.s32 %r476, %r108, 2080;
st.shared.u32 [%r476+17056], %r385;
add.s64 %rd74, %rd73, %rd66;
ld.global.nc.u32 %r386, [%rd74];
and.b32 %r387, %r386, 252645135;
add.s32 %r477, %r108, 2080;
st.shared.u32 [%r477+19456], %r387;
shr.u32 %r388, %r386, 4;
and.b32 %r389, %r388, 252645135;
add.s32 %r478, %r108, 2080;
st.shared.u32 [%r478+19488], %r389;
add.s64 %rd75, %rd74, %rd66;
ld.global.nc.u32 %r390, [%rd75];
and.b32 %r391, %r390, 252645135;
add.s32 %r479, %r108, 2080;
st.shared.u32 [%r479+21888], %r391;
shr.u32 %r392, %r390, 4;
and.b32 %r393, %r392, 252645135;
add.s32 %r480, %r108, 2080;
st.shared.u32 [%r480+21920], %r393;
add.s64 %rd76, %rd75, %rd66;
ld.global.nc.u32 %r394, [%rd76];
and.b32 %r395, %r394, 252645135;
add.s32 %r481, %r108, 2080;
st.shared.u32 [%r481+24320], %r395;
shr.u32 %r396, %r394, 4;
and.b32 %r397, %r396, 252645135;
add.s32 %r482, %r108, 2080;
st.shared.u32 [%r482+24352], %r397;
add.s64 %rd77, %rd76, %rd66;
ld.global.nc.u32 %r398, [%rd77];
and.b32 %r399, %r398, 252645135;
add.s32 %r483, %r108, 2080;
st.shared.u32 [%r483+26752], %r399;
shr.u32 %r400, %r398, 4;
and.b32 %r401, %r400, 252645135;
add.s32 %r484, %r108, 2080;
st.shared.u32 [%r484+26784], %r401;
add.s64 %rd78, %rd77, %rd66;
ld.global.nc.u32 %r402, [%rd78];
and.b32 %r403, %r402, 252645135;
add.s32 %r485, %r108, 2080;
st.shared.u32 [%r485+29184], %r403;
shr.u32 %r404, %r402, 4;
and.b32 %r405, %r404, 252645135;
add.s32 %r486, %r108, 2080;
st.shared.u32 [%r486+29216], %r405;
add.s64 %rd79, %rd78, %rd66;
ld.global.nc.u32 %r406, [%rd79];
and.b32 %r407, %r406, 252645135;
add.s32 %r487, %r108, 2080;
st.shared.u32 [%r487+31616], %r407;
shr.u32 %r408, %r406, 4;
and.b32 %r409, %r408, 252645135;
add.s32 %r488, %r108, 2080;
st.shared.u32 [%r488+31648], %r409;
add.s64 %rd80, %rd79, %rd66;
ld.global.nc.u32 %r410, [%rd80];
and.b32 %r411, %r410, 252645135;
add.s32 %r489, %r108, 2080;
st.shared.u32 [%r489+34048], %r411;
shr.u32 %r412, %r410, 4;
and.b32 %r413, %r412, 252645135;
add.s32 %r490, %r108, 2080;
st.shared.u32 [%r490+34080], %r413;
add.s64 %rd81, %rd80, %rd66;
ld.global.nc.u32 %r414, [%rd81];
and.b32 %r415, %r414, 252645135;
add.s32 %r491, %r108, 2080;
st.shared.u32 [%r491+36480], %r415;
shr.u32 %r416, %r414, 4;
and.b32 %r417, %r416, 252645135;
add.s32 %r492, %r108, 2080;
st.shared.u32 [%r492+36512], %r417;
add.s64 %rd82, %rd121, %rd18;
add.s64 %rd83, %rd121, %rd19;
ld.global.nc.u32 %r418, [%rd83+4];
and.b32 %r419, %r418, 252645135;
shl.b32 %r421, %r2, 1;
and.b32 %r422, %r421, 2;
ld.global.nc.u32 %r423, [%rd82+4];
shr.s32 %r424, %r423, %r422;
and.b32 %r425, %r424, 808464432;
or.b32 %r426, %r425, %r419;
shr.u32 %r427, %r426, 8;
shr.u32 %r428, %r426, 16;
shr.u32 %r140, %r426, 24;
add.s64 %rd84, %rd121, %rd17;
ld.global.nc.u32 %r429, [%rd84+8];
shr.s32 %r430, %r429, %r21;
and.b32 %r431, %r430, 252645135;
ld.global.nc.u32 %r432, [%rd82+8];
shr.s32 %r433, %r432, %r422;
and.b32 %r434, %r433, 808464432;
or.b32 %r435, %r434, %r431;
shr.u32 %r436, %r435, 8;
shr.u32 %r437, %r435, 16;
shr.u32 %r141, %r435, 24;
mov.f32 %f21, 0f3F800000;
mov.f32 %f22, 0fBF800000;
ld.global.nc.u32 %r123, [%rd82];
{ cvt.rn.f16.f32 %rs2, %f22;}
{ cvt.rn.f16.f32 %rs1, %f21;}
mov.b32 %r124, {%rs1, %rs2};
{mul.f16x2 %r122,%r123,%r124;
}
and.b32 %r125, %r426, 63;
and.b32 %r126, %r435, 63;
cvt.rn.f16.s32 %rs4, %r126;
cvt.rn.f16.s32 %rs3, %r125;
mov.b32 %r129, {%rs3, %rs4};
{mul.f16x2 %r127,%r122,%r129;
}
st.shared.u32 [%r23+2336], %r127;
and.b32 %r130, %r427, 63;
and.b32 %r131, %r436, 63;
cvt.rn.f16.s32 %rs6, %r131;
cvt.rn.f16.s32 %rs5, %r130;
mov.b32 %r134, {%rs5, %rs6};
{mul.f16x2 %r132,%r122,%r134;
}
st.shared.u32 [%r23+2340], %r132;
and.b32 %r135, %r428, 63;
and.b32 %r136, %r437, 63;
cvt.rn.f16.s32 %rs8, %r136;
cvt.rn.f16.s32 %rs7, %r135;
mov.b32 %r139, {%rs7, %rs8};
{mul.f16x2 %r137,%r122,%r139;
}
st.shared.u32 [%r23+2344], %r137;
cvt.rn.f16.s32 %rs10, %r141;
cvt.rn.f16.s32 %rs9, %r140;
mov.b32 %r144, {%rs9, %rs10};
{mul.f16x2 %r142,%r122,%r144;
}
st.shared.u32 [%r23+2348], %r142;
cvt.s64.s32 %rd85, %r503;
add.s64 %rd86, %rd85, %rd6;
add.s64 %rd87, %rd86, %rd7;
shl.b64 %rd89, %rd87, 2;
add.s64 %rd90, %rd88, %rd89;
ld.global.nc.u32 %r438, [%rd90];
st.shared.u32 [%r24+32], %r438;
ld.global.nc.u32 %r439, [%rd90+1024];
st.shared.u32 [%r24+1056], %r439;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r145, %r146, %r147, %r148}, [%rd8];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r149, %r150, %r151, %r152}, [%rd9];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r153, %r154, %r155, %r156}, [%rd10];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r157, %r158, %r159, %r160}, [%rd11];
ld.shared.u32 %r162, [%r25+2336];
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f23, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r162;
cvt.f32.f16 %f24, high;}
ld.shared.u32 %r164, [%r25+2340];
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f25, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r164;
cvt.f32.f16 %f26, high;}
ld.shared.u32 %r166, [%r25+2344];
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f27, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r166;
cvt.f32.f16 %f28, high;}
ld.shared.u32 %r168, [%r25+2348];
{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f29, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r168;
cvt.f32.f16 %f30, high;}
ld.shared.u32 %r170, [%r25+4768];
{.reg .f16 low,high;
mov.b32 {low,high},%r170;
cvt.f32.f16 %f31, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r170;
cvt.f32.f16 %f32, high;}
ld.shared.u32 %r172, [%r25+4772];
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f33, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r172;
cvt.f32.f16 %f34, high;}
ld.shared.u32 %r174, [%r25+4776];
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f35, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r174;
cvt.f32.f16 %f36, high;}
ld.shared.u32 %r176, [%r25+4780];
{.reg .f16 low,high;
mov.b32 {low,high},%r176;
cvt.f32.f16 %f37, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r176;
cvt.f32.f16 %f38, high;}
ld.shared.u32 %r189, [%r26+48];
ld.shared.u32 %r190, [%r26+64];
ld.shared.u32 %r178, [%r27+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r178;
cvt.f32.f16 %f39, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r178;
cvt.f32.f16 %f40, high;}
ld.shared.u32 %r180, [%r27+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r180;
cvt.f32.f16 %f41, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r180;
cvt.f32.f16 %f42, high;}
mov.u32 %r181, %r76;
mov.u32 %r182, %r76;
mov.u32 %r183, %r76;
mov.u32 %r184, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r181, %r182, %r183, %r184}, {%r145, %r146, %r147, %r148}, {%r189, %r190}, {%r181, %r182, %r183, %r184};
mul.ftz.f32 %f87, %f23, %f39;
cvt.rn.f32.s32 %f88, %r181;
fma.rn.ftz.f32 %f89, %f87, %f88, %f218;
fma.rn.ftz.f32 %f90, %f24, %f40, %f89;
mul.ftz.f32 %f91, %f23, %f41;
cvt.rn.f32.s32 %f92, %r182;
fma.rn.ftz.f32 %f93, %f91, %f92, %f217;
fma.rn.ftz.f32 %f94, %f24, %f42, %f93;
mul.ftz.f32 %f95, %f31, %f39;
cvt.rn.f32.s32 %f96, %r183;
fma.rn.ftz.f32 %f97, %f95, %f96, %f216;
fma.rn.ftz.f32 %f98, %f32, %f40, %f97;
mul.ftz.f32 %f99, %f31, %f41;
cvt.rn.f32.s32 %f100, %r184;
fma.rn.ftz.f32 %f101, %f99, %f100, %f215;
fma.rn.ftz.f32 %f102, %f32, %f42, %f101;
ld.shared.u32 %r207, [%r26+80];
ld.shared.u32 %r208, [%r26+96];
ld.shared.u32 %r196, [%r27+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r196;
cvt.f32.f16 %f43, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r196;
cvt.f32.f16 %f44, high;}
ld.shared.u32 %r198, [%r27+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r198;
cvt.f32.f16 %f45, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r198;
cvt.f32.f16 %f46, high;}
mov.u32 %r199, %r76;
mov.u32 %r200, %r76;
mov.u32 %r201, %r76;
mov.u32 %r202, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r199, %r200, %r201, %r202}, {%r149, %r150, %r151, %r152}, {%r207, %r208}, {%r199, %r200, %r201, %r202};
mul.ftz.f32 %f103, %f25, %f43;
cvt.rn.f32.s32 %f104, %r199;
fma.rn.ftz.f32 %f105, %f103, %f104, %f90;
fma.rn.ftz.f32 %f106, %f26, %f44, %f105;
mul.ftz.f32 %f107, %f25, %f45;
cvt.rn.f32.s32 %f108, %r200;
fma.rn.ftz.f32 %f109, %f107, %f108, %f94;
fma.rn.ftz.f32 %f110, %f26, %f46, %f109;
mul.ftz.f32 %f111, %f33, %f43;
cvt.rn.f32.s32 %f112, %r201;
fma.rn.ftz.f32 %f113, %f111, %f112, %f98;
fma.rn.ftz.f32 %f114, %f34, %f44, %f113;
mul.ftz.f32 %f115, %f33, %f45;
cvt.rn.f32.s32 %f116, %r202;
fma.rn.ftz.f32 %f117, %f115, %f116, %f102;
fma.rn.ftz.f32 %f118, %f34, %f46, %f117;
ld.shared.u32 %r225, [%r26+112];
ld.shared.u32 %r226, [%r26+128];
ld.shared.u32 %r214, [%r27+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f47, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r214;
cvt.f32.f16 %f48, high;}
ld.shared.u32 %r216, [%r27+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r216;
cvt.f32.f16 %f49, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r216;
cvt.f32.f16 %f50, high;}
mov.u32 %r217, %r76;
mov.u32 %r218, %r76;
mov.u32 %r219, %r76;
mov.u32 %r220, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r217, %r218, %r219, %r220}, {%r153, %r154, %r155, %r156}, {%r225, %r226}, {%r217, %r218, %r219, %r220};
mul.ftz.f32 %f119, %f27, %f47;
cvt.rn.f32.s32 %f120, %r217;
fma.rn.ftz.f32 %f121, %f119, %f120, %f106;
fma.rn.ftz.f32 %f122, %f28, %f48, %f121;
mul.ftz.f32 %f123, %f27, %f49;
cvt.rn.f32.s32 %f124, %r218;
fma.rn.ftz.f32 %f125, %f123, %f124, %f110;
fma.rn.ftz.f32 %f126, %f28, %f50, %f125;
mul.ftz.f32 %f127, %f35, %f47;
cvt.rn.f32.s32 %f128, %r219;
fma.rn.ftz.f32 %f129, %f127, %f128, %f114;
fma.rn.ftz.f32 %f130, %f36, %f48, %f129;
mul.ftz.f32 %f131, %f35, %f49;
cvt.rn.f32.s32 %f132, %r220;
fma.rn.ftz.f32 %f133, %f131, %f132, %f118;
fma.rn.ftz.f32 %f134, %f36, %f50, %f133;
ld.shared.u32 %r243, [%r26+144];
ld.shared.u32 %r244, [%r26+160];
ld.shared.u32 %r232, [%r27+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f51, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r232;
cvt.f32.f16 %f52, high;}
ld.shared.u32 %r234, [%r27+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f53, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r234;
cvt.f32.f16 %f54, high;}
mov.u32 %r235, %r76;
mov.u32 %r236, %r76;
mov.u32 %r237, %r76;
mov.u32 %r238, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r235, %r236, %r237, %r238}, {%r157, %r158, %r159, %r160}, {%r243, %r244}, {%r235, %r236, %r237, %r238};
mul.ftz.f32 %f135, %f29, %f51;
cvt.rn.f32.s32 %f136, %r235;
fma.rn.ftz.f32 %f137, %f135, %f136, %f122;
fma.rn.ftz.f32 %f138, %f30, %f52, %f137;
mul.ftz.f32 %f139, %f29, %f53;
cvt.rn.f32.s32 %f140, %r236;
fma.rn.ftz.f32 %f141, %f139, %f140, %f126;
fma.rn.ftz.f32 %f142, %f30, %f54, %f141;
mul.ftz.f32 %f143, %f37, %f51;
cvt.rn.f32.s32 %f144, %r237;
fma.rn.ftz.f32 %f145, %f143, %f144, %f130;
fma.rn.ftz.f32 %f146, %f38, %f52, %f145;
mul.ftz.f32 %f147, %f37, %f53;
cvt.rn.f32.s32 %f148, %r238;
fma.rn.ftz.f32 %f149, %f147, %f148, %f134;
fma.rn.ftz.f32 %f150, %f38, %f54, %f149;
bar.sync 0;
cvt.s64.s32 %rd91, %r504;
add.s64 %rd92, %rd91, %rd6;
add.s64 %rd93, %rd92, %rd7;
shl.b64 %rd94, %rd93, 2;
add.s64 %rd95, %rd88, %rd94;
ld.global.nc.u32 %r440, [%rd95];
st.shared.u32 [%r24+32], %r440;
ld.global.nc.u32 %r441, [%rd95+1024];
st.shared.u32 [%r24+1056], %r441;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r249, %r250, %r251, %r252}, [%rd12];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r253, %r254, %r255, %r256}, [%rd13];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r257, %r258, %r259, %r260}, [%rd14];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r261, %r262, %r263, %r264}, [%rd15];
ld.shared.u32 %r266, [%r25+2352];
{.reg .f16 low,high;
mov.b32 {low,high},%r266;
cvt.f32.f16 %f55, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r266;
cvt.f32.f16 %f56, high;}
ld.shared.u32 %r268, [%r25+2356];
{.reg .f16 low,high;
mov.b32 {low,high},%r268;
cvt.f32.f16 %f57, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r268;
cvt.f32.f16 %f58, high;}
ld.shared.u32 %r270, [%r25+2360];
{.reg .f16 low,high;
mov.b32 {low,high},%r270;
cvt.f32.f16 %f59, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r270;
cvt.f32.f16 %f60, high;}
ld.shared.u32 %r272, [%r25+2364];
{.reg .f16 low,high;
mov.b32 {low,high},%r272;
cvt.f32.f16 %f61, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r272;
cvt.f32.f16 %f62, high;}
ld.shared.u32 %r274, [%r25+4784];
{.reg .f16 low,high;
mov.b32 {low,high},%r274;
cvt.f32.f16 %f63, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r274;
cvt.f32.f16 %f64, high;}
ld.shared.u32 %r276, [%r25+4788];
{.reg .f16 low,high;
mov.b32 {low,high},%r276;
cvt.f32.f16 %f65, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r276;
cvt.f32.f16 %f66, high;}
ld.shared.u32 %r278, [%r25+4792];
{.reg .f16 low,high;
mov.b32 {low,high},%r278;
cvt.f32.f16 %f67, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r278;
cvt.f32.f16 %f68, high;}
ld.shared.u32 %r280, [%r25+4796];
{.reg .f16 low,high;
mov.b32 {low,high},%r280;
cvt.f32.f16 %f69, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r280;
cvt.f32.f16 %f70, high;}
ld.shared.u32 %r293, [%r26+48];
ld.shared.u32 %r294, [%r26+64];
ld.shared.u32 %r282, [%r27+32];
{.reg .f16 low,high;
mov.b32 {low,high},%r282;
cvt.f32.f16 %f71, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r282;
cvt.f32.f16 %f72, high;}
ld.shared.u32 %r284, [%r27+176];
{.reg .f16 low,high;
mov.b32 {low,high},%r284;
cvt.f32.f16 %f73, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r284;
cvt.f32.f16 %f74, high;}
mov.u32 %r285, %r76;
mov.u32 %r286, %r76;
mov.u32 %r287, %r76;
mov.u32 %r288, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r285, %r286, %r287, %r288}, {%r249, %r250, %r251, %r252}, {%r293, %r294}, {%r285, %r286, %r287, %r288};
mul.ftz.f32 %f151, %f55, %f71;
cvt.rn.f32.s32 %f152, %r285;
fma.rn.ftz.f32 %f153, %f151, %f152, %f138;
fma.rn.ftz.f32 %f154, %f56, %f72, %f153;
mul.ftz.f32 %f155, %f55, %f73;
cvt.rn.f32.s32 %f156, %r286;
fma.rn.ftz.f32 %f157, %f155, %f156, %f142;
fma.rn.ftz.f32 %f158, %f56, %f74, %f157;
mul.ftz.f32 %f159, %f63, %f71;
cvt.rn.f32.s32 %f160, %r287;
fma.rn.ftz.f32 %f161, %f159, %f160, %f146;
fma.rn.ftz.f32 %f162, %f64, %f72, %f161;
mul.ftz.f32 %f163, %f63, %f73;
cvt.rn.f32.s32 %f164, %r288;
fma.rn.ftz.f32 %f165, %f163, %f164, %f150;
fma.rn.ftz.f32 %f166, %f64, %f74, %f165;
ld.shared.u32 %r311, [%r26+80];
ld.shared.u32 %r312, [%r26+96];
ld.shared.u32 %r300, [%r27+36];
{.reg .f16 low,high;
mov.b32 {low,high},%r300;
cvt.f32.f16 %f75, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r300;
cvt.f32.f16 %f76, high;}
ld.shared.u32 %r302, [%r27+180];
{.reg .f16 low,high;
mov.b32 {low,high},%r302;
cvt.f32.f16 %f77, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r302;
cvt.f32.f16 %f78, high;}
mov.u32 %r303, %r76;
mov.u32 %r304, %r76;
mov.u32 %r305, %r76;
mov.u32 %r306, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r303, %r304, %r305, %r306}, {%r253, %r254, %r255, %r256}, {%r311, %r312}, {%r303, %r304, %r305, %r306};
mul.ftz.f32 %f167, %f57, %f75;
cvt.rn.f32.s32 %f168, %r303;
fma.rn.ftz.f32 %f169, %f167, %f168, %f154;
fma.rn.ftz.f32 %f170, %f58, %f76, %f169;
mul.ftz.f32 %f171, %f57, %f77;
cvt.rn.f32.s32 %f172, %r304;
fma.rn.ftz.f32 %f173, %f171, %f172, %f158;
fma.rn.ftz.f32 %f174, %f58, %f78, %f173;
mul.ftz.f32 %f175, %f65, %f75;
cvt.rn.f32.s32 %f176, %r305;
fma.rn.ftz.f32 %f177, %f175, %f176, %f162;
fma.rn.ftz.f32 %f178, %f66, %f76, %f177;
mul.ftz.f32 %f179, %f65, %f77;
cvt.rn.f32.s32 %f180, %r306;
fma.rn.ftz.f32 %f181, %f179, %f180, %f166;
fma.rn.ftz.f32 %f182, %f66, %f78, %f181;
ld.shared.u32 %r329, [%r26+112];
ld.shared.u32 %r330, [%r26+128];
ld.shared.u32 %r318, [%r27+40];
{.reg .f16 low,high;
mov.b32 {low,high},%r318;
cvt.f32.f16 %f79, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r318;
cvt.f32.f16 %f80, high;}
ld.shared.u32 %r320, [%r27+184];
{.reg .f16 low,high;
mov.b32 {low,high},%r320;
cvt.f32.f16 %f81, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r320;
cvt.f32.f16 %f82, high;}
mov.u32 %r321, %r76;
mov.u32 %r322, %r76;
mov.u32 %r323, %r76;
mov.u32 %r324, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r321, %r322, %r323, %r324}, {%r257, %r258, %r259, %r260}, {%r329, %r330}, {%r321, %r322, %r323, %r324};
mul.ftz.f32 %f183, %f59, %f79;
cvt.rn.f32.s32 %f184, %r321;
fma.rn.ftz.f32 %f185, %f183, %f184, %f170;
fma.rn.ftz.f32 %f186, %f60, %f80, %f185;
mul.ftz.f32 %f187, %f59, %f81;
cvt.rn.f32.s32 %f188, %r322;
fma.rn.ftz.f32 %f189, %f187, %f188, %f174;
fma.rn.ftz.f32 %f190, %f60, %f82, %f189;
mul.ftz.f32 %f191, %f67, %f79;
cvt.rn.f32.s32 %f192, %r323;
fma.rn.ftz.f32 %f193, %f191, %f192, %f178;
fma.rn.ftz.f32 %f194, %f68, %f80, %f193;
mul.ftz.f32 %f195, %f67, %f81;
cvt.rn.f32.s32 %f196, %r324;
fma.rn.ftz.f32 %f197, %f195, %f196, %f182;
fma.rn.ftz.f32 %f198, %f68, %f82, %f197;
ld.shared.u32 %r347, [%r26+144];
ld.shared.u32 %r348, [%r26+160];
ld.shared.u32 %r336, [%r27+44];
{.reg .f16 low,high;
mov.b32 {low,high},%r336;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r336;
cvt.f32.f16 %f84, high;}
ld.shared.u32 %r338, [%r27+188];
{.reg .f16 low,high;
mov.b32 {low,high},%r338;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r338;
cvt.f32.f16 %f86, high;}
mov.u32 %r339, %r76;
mov.u32 %r340, %r76;
mov.u32 %r341, %r76;
mov.u32 %r342, %r76;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r339, %r340, %r341, %r342}, {%r261, %r262, %r263, %r264}, {%r347, %r348}, {%r339, %r340, %r341, %r342};
mul.ftz.f32 %f199, %f61, %f83;
cvt.rn.f32.s32 %f200, %r339;
fma.rn.ftz.f32 %f201, %f199, %f200, %f186;
fma.rn.ftz.f32 %f218, %f62, %f84, %f201;
mul.ftz.f32 %f202, %f61, %f85;
cvt.rn.f32.s32 %f203, %r340;
fma.rn.ftz.f32 %f204, %f202, %f203, %f190;
fma.rn.ftz.f32 %f217, %f62, %f86, %f204;
mul.ftz.f32 %f205, %f69, %f83;
cvt.rn.f32.s32 %f206, %r341;
fma.rn.ftz.f32 %f207, %f205, %f206, %f194;
fma.rn.ftz.f32 %f216, %f70, %f84, %f207;
mul.ftz.f32 %f208, %f69, %f85;
cvt.rn.f32.s32 %f209, %r342;
fma.rn.ftz.f32 %f210, %f208, %f209, %f198;
fma.rn.ftz.f32 %f215, %f70, %f86, %f210;
bar.sync 0;
mul.lo.s32 %r442, %r44, 72;
add.s32 %r504, %r504, %r442;
add.s32 %r503, %r503, %r442;
add.s64 %rd121, %rd121, 144;
add.s32 %r505, %r505, 1;
setp.lt.s32 %p6, %r505, %r41;
@%p6 bra $L__BB97_10;
bra.uni $L__BB97_11;
$L__BB97_8:
mov.f32 %f215, 0f00000000;
mov.f32 %f216, %f215;
mov.f32 %f217, %f215;
mov.f32 %f218, %f215;
$L__BB97_11:
mov.u32 %r494, ids_dst_shared;
mov.u32 %r493, %tid.y;
shr.u32 %r444, %r2, 2;
shl.b32 %r446, %r493, 4;
add.s32 %r35, %r446, %r444;
shl.b32 %r447, %r2, 1;
and.b32 %r36, %r447, 6;
setp.ge.s32 %p7, %r36, %r20;
shl.b32 %r448, %r2, 3;
and.b32 %r449, %r448, 24;
add.s32 %r37, %r494, %r449;
@%p7 bra $L__BB97_13;
ld.param.u64 %rd119, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r498, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r451, [%r37];
mad.lo.s32 %r452, %r451, %r498, %r35;
cvt.s64.s32 %rd96, %r452;
add.s64 %rd97, %rd5, %rd96;
cvta.to.global.u64 %rd98, %rd119;
shl.b64 %rd99, %rd97, 2;
add.s64 %rd100, %rd98, %rd99;
st.global.f32 [%rd100], %f218;
$L__BB97_13:
add.s32 %r38, %r36, 1;
setp.ge.s32 %p8, %r38, %r20;
@%p8 bra $L__BB97_15;
ld.param.u64 %rd118, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r497, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r453, [%r37+4];
mad.lo.s32 %r454, %r453, %r497, %r35;
cvt.s64.s32 %rd101, %r454;
add.s64 %rd102, %rd5, %rd101;
cvta.to.global.u64 %rd103, %rd118;
shl.b64 %rd104, %rd102, 2;
add.s64 %rd105, %rd103, %rd104;
st.global.f32 [%rd105], %f217;
$L__BB97_15:
@%p7 bra $L__BB97_17;
ld.param.u64 %rd117, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r496, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r455, [%r37];
mad.lo.s32 %r456, %r455, %r496, %r35;
add.s32 %r457, %r456, 8;
cvt.s64.s32 %rd106, %r457;
add.s64 %rd107, %rd5, %rd106;
cvta.to.global.u64 %rd108, %rd117;
shl.b64 %rd109, %rd107, 2;
add.s64 %rd110, %rd108, %rd109;
st.global.f32 [%rd110], %f216;
$L__BB97_17:
@%p8 bra $L__BB97_19;
ld.param.u64 %rd116, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r495, [_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.shared.u32 %r458, [%r37+4];
mad.lo.s32 %r459, %r458, %r495, %r35;
add.s32 %r460, %r459, 8;
cvt.s64.s32 %rd111, %r460;
add.s64 %rd112, %rd5, %rd111;
cvta.to.global.u64 %rd113, %rd116;
shl.b64 %rd114, %rd112, 2;
add.s64 %rd115, %rd113, %rd114;
st.global.f32 [%rd115], %f215;
$L__BB97_19:
ret;
}

.entry _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_(
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_1,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_6,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_7,
.param .u32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_8,
.param .f32 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_9,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_10,
.param .u64 _Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_11,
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
.maxntid 256, 1, 1
.minnctapersm 1
{
.reg .pred %p<23>;
.reg .b16 %rs<11>;
.reg .f32 %f<771>;
.reg .b32 %r<975>;
.reg .b64 %rd<175>;
ld.param.u64 %rd19, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_0];
ld.param.u64 %rd20, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_2];
ld.param.u64 %rd21, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_3];
ld.param.u64 %rd22, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_4];
ld.param.u64 %rd23, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_5];
ld.param.u32 %r42, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_14];
ld.param.u32 %r43, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_15];
ld.param.u32 %r44, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_16];
ld.param.u32 %r45, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_17];
ld.param.u32 %r52, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_20];
ld.param.u32 %r53, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_21];
ld.param.u32 %r54, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_22];
ld.param.u32 %r58, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_25];
ld.param.u32 %r59, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_26];
ld.param.u32 %r60, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_27];
ld.param.u32 %r56, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23+4];
ld.param.u32 %r55, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_23];
ld.param.u32 %r51, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+8];
ld.param.u32 %r50, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19+4];
ld.param.u32 %r49, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_19];
ld.param.u32 %r47, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18+4];
ld.param.u32 %r46, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_18];
ld.param.u32 %r41, [_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD__param_12+8];
mov.u32 %r1, %tid.y;
shl.b32 %r61, %r1, 5;
mov.u32 %r2, %tid.x;
add.s32 %r3, %r61, %r2;
setp.gt.s32 %p1, %r3, 31;
shl.b32 %r62, %r3, 2;
mov.u32 %r63, ids_dst_shared;
add.s32 %r4, %r63, %r62;
@%p1 bra $L__BB103_2;
st.shared.u32 [%r4], %r3;
$L__BB103_2:
bar.sync 0;
mov.u32 %r64, %ctaid.z;
mul.hi.u32 %r65, %r64, %r49;
add.s32 %r66, %r65, %r64;
shr.u32 %r5, %r66, %r50;
mul.lo.s32 %r67, %r5, %r51;
sub.s32 %r970, %r64, %r67;
mov.u32 %r68, %ctaid.x;
shl.b32 %r971, %r68, 5;
add.s32 %r69, %r971, 32;
min.s32 %r972, %r69, %r42;
mul.lo.s32 %r70, %r5, %r59;
mad.lo.s32 %r973, %r970, %r53, %r70;
mul.wide.s32 %rd24, %r5, %r60;
mul.wide.s32 %rd25, %r970, %r54;
cvt.s64.s32 %rd1, %r68;
mul.wide.s32 %rd26, %r68, %r45;
shl.b64 %rd27, %rd26, 5;
add.s64 %rd28, %rd24, %rd27;
add.s64 %rd174, %rd28, %rd25;
setp.eq.s64 %p2, %rd21, 0;
@%p2 bra $L__BB103_7;
cvta.to.global.u64 %rd29, %rd22;
shl.b64 %rd30, %rd1, 4;
add.s64 %rd3, %rd29, %rd30;
ld.global.nc.u32 %r972, [%rd3+8];
ld.global.nc.u32 %r971, [%rd3+4];
setp.eq.s32 %p3, %r971, %r972;
@%p3 bra $L__BB103_43;
ld.global.nc.u32 %r970, [%rd3];
@%p1 bra $L__BB103_6;
add.s32 %r71, %r971, %r3;
cvta.to.global.u64 %rd31, %rd21;
mul.wide.s32 %rd32, %r71, 4;
add.s64 %rd33, %rd31, %rd32;
ld.global.nc.u32 %r72, [%rd33];
st.shared.u32 [%r4], %r72;
$L__BB103_6:
bar.sync 0;
mov.u64 %rd174, 0;
mov.u32 %r973, 0;
$L__BB103_7:
mad.lo.s32 %r18, %r971, 36, %r973;
mov.u32 %r74, %ctaid.y;
shl.b32 %r19, %r74, 7;
cvt.s64.s32 %rd35, %r19;
add.s64 %rd5, %rd174, %rd35;
sub.s32 %r20, %r972, %r971;
setp.gt.s32 %p5, %r41, 0;
@%p5 bra $L__BB103_9;
bra.uni $L__BB103_8;
$L__BB103_9:
cvt.s64.s32 %rd6, %r18;
mul.lo.s32 %r76, %r19, %r43;
mul.hi.u32 %r77, %r5, %r55;
add.s32 %r78, %r77, %r5;
shr.u32 %r79, %r78, %r56;
mad.lo.s32 %r80, %r79, %r58, %r76;
mul.hi.u32 %r81, %r970, %r46;
add.s32 %r82, %r81, %r970;
shr.u32 %r83, %r82, %r47;
mad.lo.s32 %r21, %r83, %r52, %r80;
shr.s32 %r84, %r2, 31;
shr.u32 %r85, %r84, 29;
add.s32 %r86, %r2, %r85;
shl.b32 %r87, %r86, 1;
and.b32 %r88, %r87, 1073741808;
and.b32 %r89, %r86, -8;
sub.s32 %r90, %r2, %r89;
shr.u32 %r91, %r2, 1;
shl.b32 %r92, %r1, 4;
add.s32 %r93, %r92, %r91;
and.b32 %r94, %r93, 127;
mul.lo.s32 %r95, %r94, %r43;
cvt.s64.s32 %rd7, %r95;
mov.u32 %r75, 0;
and.b32 %r96, %r2, 1;
add.s32 %r97, %r96, %r96;
cvt.u64.u32 %rd8, %r97;
add.s32 %r98, %r96, 1;
cvt.u64.u32 %rd9, %r98;
shl.b32 %r99, %r2, 2;
and.b32 %r100, %r99, 4;
mad.lo.s32 %r101, %r94, 76, %r100;
mul.lo.s32 %r102, %r1, 1216;
cvt.s64.s32 %rd36, %r102;
and.b32 %r103, %r2, 15;
shr.u32 %r104, %r2, 2;
and.b32 %r105, %r104, 1073741820;
mad.lo.s32 %r106, %r103, 76, %r105;
cvt.u64.u32 %rd37, %r106;
add.s32 %r107, %r92, %r104;
mad.lo.s32 %r108, %r1, 76, %r90;
add.s32 %r109, %r108, %r88;
shl.b32 %r110, %r109, 2;
mov.u32 %r111, data_mul_mat_q;
add.s32 %r112, %r111, %r110;
shl.b32 %r113, %r101, 2;
add.s32 %r23, %r111, %r113;
cvt.s64.s32 %rd10, %r3;
add.s32 %r24, %r111, %r62;
add.s64 %rd38, %rd37, %rd36;
shl.b64 %rd39, %rd38, 2;
{ .reg .b64 %tmp;
cvt.u64.u32 %tmp, %r111;
cvta.shared.u64 %rd40, %tmp; }
add.s64 %rd41, %rd40, %rd39;
add.s64 %rd11, %rd41, 5248;
add.s64 %rd12, %rd41, 5280;
add.s64 %rd13, %rd41, 5312;
add.s64 %rd14, %rd41, 5344;
mad.lo.s32 %r25, %r107, 304, %r111;
mul.lo.s32 %r115, %r104, 36;
and.b32 %r116, %r2, 3;
or.b32 %r117, %r116, %r115;
shl.b32 %r118, %r117, 2;
add.s32 %r26, %r111, %r118;
add.s64 %rd15, %rd41, 5376;
add.s64 %rd16, %rd41, 5408;
add.s64 %rd17, %rd41, 5440;
add.s64 %rd18, %rd41, 5472;
mov.f32 %f755, 0f00000000;
cvta.to.global.u64 %rd50, %rd19;
shl.b64 %rd79, %rd8, 2;
shl.b64 %rd81, %rd9, 2;
cvta.to.global.u64 %rd86, %rd20;
mov.f32 %f756, %f755;
mov.f32 %f757, %f755;
mov.f32 %f758, %f755;
mov.f32 %f759, %f755;
mov.f32 %f760, %f755;
mov.f32 %f761, %f755;
mov.f32 %f762, %f755;
mov.f32 %f763, %f755;
mov.f32 %f764, %f755;
mov.f32 %f765, %f755;
mov.f32 %f766, %f755;
mov.f32 %f767, %f755;
mov.f32 %f768, %f755;
mov.f32 %f769, %f755;
mov.f32 %f770, %f755;
mov.u32 %r974, %r75;
$L__BB103_10:
add.s32 %r782, %r21, %r974;
cvt.s64.s32 %rd51, %r782;
mul.lo.s32 %r784, %r1, %r43;
cvt.s64.s32 %rd52, %r784;
add.s64 %rd53, %rd52, %rd51;
mul.lo.s64 %rd54, %rd53, 144;
add.s64 %rd55, %rd50, %rd54;
mul.wide.s32 %rd56, %r2, 4;
add.s64 %rd57, %rd55, %rd56;
add.s64 %rd58, %rd57, 16;
ld.global.nc.u32 %r786, [%rd57+16];
and.b32 %r787, %r786, 252645135;
add.s32 %r937, %r112, 5248;
st.shared.u32 [%r937], %r787;
shr.u32 %r788, %r786, 4;
and.b32 %r789, %r788, 252645135;
add.s32 %r938, %r112, 5248;
st.shared.u32 [%r938+32], %r789;
shl.b32 %r790, %r43, 3;
mul.wide.s32 %rd59, %r790, 144;
add.s64 %rd60, %rd58, %rd59;
ld.global.nc.u32 %r791, [%rd60];
and.b32 %r792, %r791, 252645135;
add.s32 %r939, %r112, 5248;
st.shared.u32 [%r939+2432], %r792;
shr.u32 %r793, %r791, 4;
and.b32 %r794, %r793, 252645135;
add.s32 %r940, %r112, 5248;
st.shared.u32 [%r940+2464], %r794;
add.s64 %rd61, %rd60, %rd59;
ld.global.nc.u32 %r795, [%rd61];
and.b32 %r796, %r795, 252645135;
add.s32 %r941, %r112, 5248;
st.shared.u32 [%r941+4864], %r796;
shr.u32 %r797, %r795, 4;
and.b32 %r798, %r797, 252645135;
add.s32 %r942, %r112, 5248;
st.shared.u32 [%r942+4896], %r798;
add.s64 %rd62, %rd61, %rd59;
ld.global.nc.u32 %r799, [%rd62];
and.b32 %r800, %r799, 252645135;
add.s32 %r943, %r112, 5248;
st.shared.u32 [%r943+7296], %r800;
shr.u32 %r801, %r799, 4;
and.b32 %r802, %r801, 252645135;
add.s32 %r944, %r112, 5248;
st.shared.u32 [%r944+7328], %r802;
add.s64 %rd63, %rd62, %rd59;
ld.global.nc.u32 %r803, [%rd63];
and.b32 %r804, %r803, 252645135;
add.s32 %r945, %r112, 5248;
st.shared.u32 [%r945+9728], %r804;
shr.u32 %r805, %r803, 4;
and.b32 %r806, %r805, 252645135;
add.s32 %r946, %r112, 5248;
st.shared.u32 [%r946+9760], %r806;
add.s64 %rd64, %rd63, %rd59;
ld.global.nc.u32 %r807, [%rd64];
and.b32 %r808, %r807, 252645135;
add.s32 %r947, %r112, 5248;
st.shared.u32 [%r947+12160], %r808;
shr.u32 %r809, %r807, 4;
and.b32 %r810, %r809, 252645135;
add.s32 %r948, %r112, 5248;
st.shared.u32 [%r948+12192], %r810;
add.s64 %rd65, %rd64, %rd59;
ld.global.nc.u32 %r811, [%rd65];
and.b32 %r812, %r811, 252645135;
add.s32 %r949, %r112, 5248;
st.shared.u32 [%r949+14592], %r812;
shr.u32 %r813, %r811, 4;
and.b32 %r814, %r813, 252645135;
add.s32 %r950, %r112, 5248;
st.shared.u32 [%r950+14624], %r814;
add.s64 %rd66, %rd65, %rd59;
ld.global.nc.u32 %r815, [%rd66];
and.b32 %r816, %r815, 252645135;
add.s32 %r951, %r112, 5248;
st.shared.u32 [%r951+17024], %r816;
shr.u32 %r817, %r815, 4;
and.b32 %r818, %r817, 252645135;
add.s32 %r952, %r112, 5248;
st.shared.u32 [%r952+17056], %r818;
add.s64 %rd67, %rd66, %rd59;
ld.global.nc.u32 %r819, [%rd67];
and.b32 %r820, %r819, 252645135;
add.s32 %r953, %r112, 5248;
st.shared.u32 [%r953+19456], %r820;
shr.u32 %r821, %r819, 4;
and.b32 %r822, %r821, 252645135;
add.s32 %r954, %r112, 5248;
st.shared.u32 [%r954+19488], %r822;
add.s64 %rd68, %rd67, %rd59;
ld.global.nc.u32 %r823, [%rd68];
and.b32 %r824, %r823, 252645135;
add.s32 %r955, %r112, 5248;
st.shared.u32 [%r955+21888], %r824;
shr.u32 %r825, %r823, 4;
and.b32 %r826, %r825, 252645135;
add.s32 %r956, %r112, 5248;
st.shared.u32 [%r956+21920], %r826;
add.s64 %rd69, %rd68, %rd59;
ld.global.nc.u32 %r827, [%rd69];
and.b32 %r828, %r827, 252645135;
add.s32 %r957, %r112, 5248;
st.shared.u32 [%r957+24320], %r828;
shr.u32 %r829, %r827, 4;
and.b32 %r830, %r829, 252645135;
add.s32 %r958, %r112, 5248;
st.shared.u32 [%r958+24352], %r830;
add.s64 %rd70, %rd69, %rd59;
ld.global.nc.u32 %r831, [%rd70];
and.b32 %r832, %r831, 252645135;
add.s32 %r959, %r112, 5248;
st.shared.u32 [%r959+26752], %r832;
shr.u32 %r833, %r831, 4;
and.b32 %r834, %r833, 252645135;
add.s32 %r960, %r112, 5248;
st.shared.u32 [%r960+26784], %r834;
add.s64 %rd71, %rd70, %rd59;
ld.global.nc.u32 %r835, [%rd71];
and.b32 %r836, %r835, 252645135;
add.s32 %r961, %r112, 5248;
st.shared.u32 [%r961+29184], %r836;
shr.u32 %r837, %r835, 4;
and.b32 %r838, %r837, 252645135;
add.s32 %r962, %r112, 5248;
st.shared.u32 [%r962+29216], %r838;
add.s64 %rd72, %rd71, %rd59;
ld.global.nc.u32 %r839, [%rd72];
and.b32 %r840, %r839, 252645135;
add.s32 %r963, %r112, 5248;
st.shared.u32 [%r963+31616], %r840;
shr.u32 %r841, %r839, 4;
and.b32 %r842, %r841, 252645135;
add.s32 %r964, %r112, 5248;
st.shared.u32 [%r964+31648], %r842;
add.s64 %rd73, %rd72, %rd59;
ld.global.nc.u32 %r843, [%rd73];
and.b32 %r844, %r843, 252645135;
add.s32 %r965, %r112, 5248;
st.shared.u32 [%r965+34048], %r844;
shr.u32 %r845, %r843, 4;
and.b32 %r846, %r845, 252645135;
add.s32 %r966, %r112, 5248;
st.shared.u32 [%r966+34080], %r846;
add.s64 %rd74, %rd73, %rd59;
ld.global.nc.u32 %r847, [%rd74];
and.b32 %r848, %r847, 252645135;
add.s32 %r967, %r112, 5248;
st.shared.u32 [%r967+36480], %r848;
shr.u32 %r849, %r847, 4;
and.b32 %r850, %r849, 252645135;
add.s32 %r968, %r112, 5248;
st.shared.u32 [%r968+36512], %r850;
add.s64 %rd75, %rd51, %rd7;
mul.lo.s64 %rd76, %rd75, 144;
add.s64 %rd77, %rd50, %rd76;
add.s64 %rd78, %rd77, 4;
add.s64 %rd80, %rd78, %rd79;
ld.global.nc.u32 %r851, [%rd80];
and.b32 %r852, %r851, 252645135;
shl.b32 %r853, %r2, 1;
and.b32 %r854, %r853, 2;
ld.global.nc.u32 %r855, [%rd77+4];
shr.s32 %r856, %r855, %r854;
and.b32 %r857, %r856, 808464432;
or.b32 %r858, %r857, %r852;
shr.u32 %r859, %r858, 8;
shr.u32 %r860, %r858, 16;
shr.u32 %r137, %r858, 24;
add.s64 %rd82, %rd78, %rd81;
ld.global.nc.u32 %r863, [%rd82];
shr.s32 %r864, %r863, %r100;
and.b32 %r865, %r864, 252645135;
ld.global.nc.u32 %r866, [%rd77+8];
shr.s32 %r867, %r866, %r854;
and.b32 %r868, %r867, 808464432;
or.b32 %r869, %r868, %r865;
shr.u32 %r870, %r869, 8;
shr.u32 %r871, %r869, 16;
shr.u32 %r138, %r869, 24;
mov.f32 %f81, 0f3F800000;
mov.f32 %f82, 0fBF800000;
ld.global.nc.u32 %r120, [%rd77];
{ cvt.rn.f16.f32 %rs2, %f82;}
{ cvt.rn.f16.f32 %rs1, %f81;}
mov.b32 %r121, {%rs1, %rs2};
{mul.f16x2 %r119,%r120,%r121;
}
and.b32 %r122, %r858, 63;
and.b32 %r123, %r869, 63;
cvt.rn.f16.s32 %rs4, %r123;
cvt.rn.f16.s32 %rs3, %r122;
mov.b32 %r126, {%rs3, %rs4};
{mul.f16x2 %r124,%r119,%r126;
}
st.shared.u32 [%r23+5504], %r124;
and.b32 %r127, %r859, 63;
and.b32 %r128, %r870, 63;
cvt.rn.f16.s32 %rs6, %r128;
cvt.rn.f16.s32 %rs5, %r127;
mov.b32 %r131, {%rs5, %rs6};
{mul.f16x2 %r129,%r119,%r131;
}
st.shared.u32 [%r23+5508], %r129;
and.b32 %r132, %r860, 63;
and.b32 %r133, %r871, 63;
cvt.rn.f16.s32 %rs8, %r133;
cvt.rn.f16.s32 %rs7, %r132;
mov.b32 %r136, {%rs7, %rs8};
{mul.f16x2 %r134,%r119,%r136;
}
st.shared.u32 [%r23+5512], %r134;
cvt.rn.f16.s32 %rs10, %r138;
cvt.rn.f16.s32 %rs9, %r137;
mov.b32 %r141, {%rs9, %rs10};
{mul.f16x2 %r139,%r119,%r141;
}
st.shared.u32 [%r23+5516], %r139;
mul.lo.s32 %r872, %r44, %r974;
mul.lo.s32 %r873, %r872, 72;
cvt.s64.s32 %rd83, %r873;
add.s64 %rd84, %rd83, %rd6;
add.s64 %rd85, %rd84, %rd10;
shl.b64 %rd87, %rd85, 2;
add.s64 %rd88, %rd86, %rd87;
ld.global.nc.u32 %r874, [%rd88];
st.shared.u32 [%r24+128], %r874;
ld.global.nc.u32 %r875, [%rd88+1024];
st.shared.u32 [%r24+1152], %r875;
ld.global.nc.u32 %r876, [%rd88+2048];
st.shared.u32 [%r24+2176], %r876;
ld.global.nc.u32 %r877, [%rd88+3072];
st.shared.u32 [%r24+3200], %r877;
ld.global.nc.u32 %r878, [%rd88+4096];
st.shared.u32 [%r24+4224], %r878;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r142, %r143, %r144, %r145}, [%rd11];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r146, %r147, %r148, %r149}, [%rd12];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r150, %r151, %r152, %r153}, [%rd13];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r154, %r155, %r156, %r157}, [%rd14];
ld.shared.u32 %r159, [%r25+5504];
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f83, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f84, high;}
ld.shared.u32 %r161, [%r25+5508];
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f85, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f86, high;}
ld.shared.u32 %r163, [%r25+5512];
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f87, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f88, high;}
ld.shared.u32 %r165, [%r25+5516];
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f89, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f90, high;}
ld.shared.u32 %r167, [%r25+7936];
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f91, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f92, high;}
ld.shared.u32 %r169, [%r25+7940];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f93, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f94, high;}
ld.shared.u32 %r171, [%r25+7944];
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f95, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f96, high;}
ld.shared.u32 %r173, [%r25+7948];
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f97, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f98, high;}
ld.shared.u32 %r186, [%r26+144];
ld.shared.u32 %r187, [%r26+160];
mad.lo.s32 %r881, %r116, 288, %r111;
ld.shared.u32 %r175, [%r881+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f99, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f100, high;}
ld.shared.u32 %r177, [%r881+272];
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f101, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f102, high;}
mov.u32 %r178, %r75;
mov.u32 %r179, %r75;
mov.u32 %r180, %r75;
mov.u32 %r181, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r178, %r179, %r180, %r181}, {%r142, %r143, %r144, %r145}, {%r186, %r187}, {%r178, %r179, %r180, %r181};
mul.ftz.f32 %f243, %f83, %f99;
cvt.rn.f32.s32 %f244, %r178;
fma.rn.ftz.f32 %f245, %f243, %f244, %f770;
fma.rn.ftz.f32 %f246, %f84, %f100, %f245;
mul.ftz.f32 %f247, %f83, %f101;
cvt.rn.f32.s32 %f248, %r179;
fma.rn.ftz.f32 %f249, %f247, %f248, %f769;
fma.rn.ftz.f32 %f250, %f84, %f102, %f249;
mul.ftz.f32 %f251, %f91, %f99;
cvt.rn.f32.s32 %f252, %r180;
fma.rn.ftz.f32 %f253, %f251, %f252, %f768;
fma.rn.ftz.f32 %f254, %f92, %f100, %f253;
mul.ftz.f32 %f255, %f91, %f101;
cvt.rn.f32.s32 %f256, %r181;
fma.rn.ftz.f32 %f257, %f255, %f256, %f767;
fma.rn.ftz.f32 %f258, %f92, %f102, %f257;
ld.shared.u32 %r204, [%r26+176];
ld.shared.u32 %r205, [%r26+192];
ld.shared.u32 %r193, [%r881+132];
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f103, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r193;
cvt.f32.f16 %f104, high;}
ld.shared.u32 %r195, [%r881+276];
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f105, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f106, high;}
mov.u32 %r196, %r75;
mov.u32 %r197, %r75;
mov.u32 %r198, %r75;
mov.u32 %r199, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r196, %r197, %r198, %r199}, {%r146, %r147, %r148, %r149}, {%r204, %r205}, {%r196, %r197, %r198, %r199};
mul.ftz.f32 %f259, %f85, %f103;
cvt.rn.f32.s32 %f260, %r196;
fma.rn.ftz.f32 %f261, %f259, %f260, %f246;
fma.rn.ftz.f32 %f262, %f86, %f104, %f261;
mul.ftz.f32 %f263, %f85, %f105;
cvt.rn.f32.s32 %f264, %r197;
fma.rn.ftz.f32 %f265, %f263, %f264, %f250;
fma.rn.ftz.f32 %f266, %f86, %f106, %f265;
mul.ftz.f32 %f267, %f93, %f103;
cvt.rn.f32.s32 %f268, %r198;
fma.rn.ftz.f32 %f269, %f267, %f268, %f254;
fma.rn.ftz.f32 %f270, %f94, %f104, %f269;
mul.ftz.f32 %f271, %f93, %f105;
cvt.rn.f32.s32 %f272, %r199;
fma.rn.ftz.f32 %f273, %f271, %f272, %f258;
fma.rn.ftz.f32 %f274, %f94, %f106, %f273;
ld.shared.u32 %r222, [%r26+208];
ld.shared.u32 %r223, [%r26+224];
ld.shared.u32 %r211, [%r881+136];
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f107, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f108, high;}
ld.shared.u32 %r213, [%r881+280];
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f109, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f110, high;}
mov.u32 %r214, %r75;
mov.u32 %r215, %r75;
mov.u32 %r216, %r75;
mov.u32 %r217, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r214, %r215, %r216, %r217}, {%r150, %r151, %r152, %r153}, {%r222, %r223}, {%r214, %r215, %r216, %r217};
mul.ftz.f32 %f275, %f87, %f107;
cvt.rn.f32.s32 %f276, %r214;
fma.rn.ftz.f32 %f277, %f275, %f276, %f262;
fma.rn.ftz.f32 %f278, %f88, %f108, %f277;
mul.ftz.f32 %f279, %f87, %f109;
cvt.rn.f32.s32 %f280, %r215;
fma.rn.ftz.f32 %f281, %f279, %f280, %f266;
fma.rn.ftz.f32 %f282, %f88, %f110, %f281;
mul.ftz.f32 %f283, %f95, %f107;
cvt.rn.f32.s32 %f284, %r216;
fma.rn.ftz.f32 %f285, %f283, %f284, %f270;
fma.rn.ftz.f32 %f286, %f96, %f108, %f285;
mul.ftz.f32 %f287, %f95, %f109;
cvt.rn.f32.s32 %f288, %r217;
fma.rn.ftz.f32 %f289, %f287, %f288, %f274;
fma.rn.ftz.f32 %f290, %f96, %f110, %f289;
ld.shared.u32 %r240, [%r26+240];
ld.shared.u32 %r241, [%r26+256];
ld.shared.u32 %r229, [%r881+140];
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f111, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f112, high;}
ld.shared.u32 %r231, [%r881+284];
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f113, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f114, high;}
mov.u32 %r232, %r75;
mov.u32 %r233, %r75;
mov.u32 %r234, %r75;
mov.u32 %r235, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r232, %r233, %r234, %r235}, {%r154, %r155, %r156, %r157}, {%r240, %r241}, {%r232, %r233, %r234, %r235};
mul.ftz.f32 %f291, %f89, %f111;
cvt.rn.f32.s32 %f292, %r232;
fma.rn.ftz.f32 %f293, %f291, %f292, %f278;
fma.rn.ftz.f32 %f294, %f90, %f112, %f293;
mul.ftz.f32 %f295, %f89, %f113;
cvt.rn.f32.s32 %f296, %r233;
fma.rn.ftz.f32 %f297, %f295, %f296, %f282;
fma.rn.ftz.f32 %f298, %f90, %f114, %f297;
mul.ftz.f32 %f299, %f97, %f111;
cvt.rn.f32.s32 %f300, %r234;
fma.rn.ftz.f32 %f301, %f299, %f300, %f286;
fma.rn.ftz.f32 %f302, %f98, %f112, %f301;
mul.ftz.f32 %f303, %f97, %f113;
cvt.rn.f32.s32 %f304, %r235;
fma.rn.ftz.f32 %f305, %f303, %f304, %f290;
fma.rn.ftz.f32 %f306, %f98, %f114, %f305;
ld.shared.u32 %r258, [%r26+1296];
ld.shared.u32 %r259, [%r26+1312];
ld.shared.u32 %r247, [%r881+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f115, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f116, high;}
ld.shared.u32 %r249, [%r881+1424];
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f117, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f118, high;}
mov.u32 %r250, %r75;
mov.u32 %r251, %r75;
mov.u32 %r252, %r75;
mov.u32 %r253, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r250, %r251, %r252, %r253}, {%r142, %r143, %r144, %r145}, {%r258, %r259}, {%r250, %r251, %r252, %r253};
mul.ftz.f32 %f307, %f83, %f115;
cvt.rn.f32.s32 %f308, %r250;
fma.rn.ftz.f32 %f309, %f307, %f308, %f766;
fma.rn.ftz.f32 %f310, %f84, %f116, %f309;
mul.ftz.f32 %f311, %f83, %f117;
cvt.rn.f32.s32 %f312, %r251;
fma.rn.ftz.f32 %f313, %f311, %f312, %f765;
fma.rn.ftz.f32 %f314, %f84, %f118, %f313;
mul.ftz.f32 %f315, %f91, %f115;
cvt.rn.f32.s32 %f316, %r252;
fma.rn.ftz.f32 %f317, %f315, %f316, %f764;
fma.rn.ftz.f32 %f318, %f92, %f116, %f317;
mul.ftz.f32 %f319, %f91, %f117;
cvt.rn.f32.s32 %f320, %r253;
fma.rn.ftz.f32 %f321, %f319, %f320, %f763;
fma.rn.ftz.f32 %f322, %f92, %f118, %f321;
ld.shared.u32 %r276, [%r26+1328];
ld.shared.u32 %r277, [%r26+1344];
ld.shared.u32 %r265, [%r881+1284];
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f119, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f120, high;}
ld.shared.u32 %r267, [%r881+1428];
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f121, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f122, high;}
mov.u32 %r268, %r75;
mov.u32 %r269, %r75;
mov.u32 %r270, %r75;
mov.u32 %r271, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r268, %r269, %r270, %r271}, {%r146, %r147, %r148, %r149}, {%r276, %r277}, {%r268, %r269, %r270, %r271};
mul.ftz.f32 %f323, %f85, %f119;
cvt.rn.f32.s32 %f324, %r268;
fma.rn.ftz.f32 %f325, %f323, %f324, %f310;
fma.rn.ftz.f32 %f326, %f86, %f120, %f325;
mul.ftz.f32 %f327, %f85, %f121;
cvt.rn.f32.s32 %f328, %r269;
fma.rn.ftz.f32 %f329, %f327, %f328, %f314;
fma.rn.ftz.f32 %f330, %f86, %f122, %f329;
mul.ftz.f32 %f331, %f93, %f119;
cvt.rn.f32.s32 %f332, %r270;
fma.rn.ftz.f32 %f333, %f331, %f332, %f318;
fma.rn.ftz.f32 %f334, %f94, %f120, %f333;
mul.ftz.f32 %f335, %f93, %f121;
cvt.rn.f32.s32 %f336, %r271;
fma.rn.ftz.f32 %f337, %f335, %f336, %f322;
fma.rn.ftz.f32 %f338, %f94, %f122, %f337;
ld.shared.u32 %r294, [%r26+1360];
ld.shared.u32 %r295, [%r26+1376];
ld.shared.u32 %r283, [%r881+1288];
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f123, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f124, high;}
ld.shared.u32 %r285, [%r881+1432];
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f125, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f126, high;}
mov.u32 %r286, %r75;
mov.u32 %r287, %r75;
mov.u32 %r288, %r75;
mov.u32 %r289, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r286, %r287, %r288, %r289}, {%r150, %r151, %r152, %r153}, {%r294, %r295}, {%r286, %r287, %r288, %r289};
mul.ftz.f32 %f339, %f87, %f123;
cvt.rn.f32.s32 %f340, %r286;
fma.rn.ftz.f32 %f341, %f339, %f340, %f326;
fma.rn.ftz.f32 %f342, %f88, %f124, %f341;
mul.ftz.f32 %f343, %f87, %f125;
cvt.rn.f32.s32 %f344, %r287;
fma.rn.ftz.f32 %f345, %f343, %f344, %f330;
fma.rn.ftz.f32 %f346, %f88, %f126, %f345;
mul.ftz.f32 %f347, %f95, %f123;
cvt.rn.f32.s32 %f348, %r288;
fma.rn.ftz.f32 %f349, %f347, %f348, %f334;
fma.rn.ftz.f32 %f350, %f96, %f124, %f349;
mul.ftz.f32 %f351, %f95, %f125;
cvt.rn.f32.s32 %f352, %r289;
fma.rn.ftz.f32 %f353, %f351, %f352, %f338;
fma.rn.ftz.f32 %f354, %f96, %f126, %f353;
ld.shared.u32 %r312, [%r26+1392];
ld.shared.u32 %r313, [%r26+1408];
ld.shared.u32 %r301, [%r881+1292];
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f127, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f128, high;}
ld.shared.u32 %r303, [%r881+1436];
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f129, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f130, high;}
mov.u32 %r304, %r75;
mov.u32 %r305, %r75;
mov.u32 %r306, %r75;
mov.u32 %r307, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r304, %r305, %r306, %r307}, {%r154, %r155, %r156, %r157}, {%r312, %r313}, {%r304, %r305, %r306, %r307};
mul.ftz.f32 %f355, %f89, %f127;
cvt.rn.f32.s32 %f356, %r304;
fma.rn.ftz.f32 %f357, %f355, %f356, %f342;
fma.rn.ftz.f32 %f358, %f90, %f128, %f357;
mul.ftz.f32 %f359, %f89, %f129;
cvt.rn.f32.s32 %f360, %r305;
)PTX"
R"PTX(fma.rn.ftz.f32 %f361, %f359, %f360, %f346;
fma.rn.ftz.f32 %f362, %f90, %f130, %f361;
mul.ftz.f32 %f363, %f97, %f127;
cvt.rn.f32.s32 %f364, %r306;
fma.rn.ftz.f32 %f365, %f363, %f364, %f350;
fma.rn.ftz.f32 %f366, %f98, %f128, %f365;
mul.ftz.f32 %f367, %f97, %f129;
cvt.rn.f32.s32 %f368, %r307;
fma.rn.ftz.f32 %f369, %f367, %f368, %f354;
fma.rn.ftz.f32 %f370, %f98, %f130, %f369;
ld.shared.u32 %r330, [%r26+2448];
ld.shared.u32 %r331, [%r26+2464];
ld.shared.u32 %r319, [%r881+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f131, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f132, high;}
ld.shared.u32 %r321, [%r881+2576];
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f133, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f134, high;}
mov.u32 %r322, %r75;
mov.u32 %r323, %r75;
mov.u32 %r324, %r75;
mov.u32 %r325, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r322, %r323, %r324, %r325}, {%r142, %r143, %r144, %r145}, {%r330, %r331}, {%r322, %r323, %r324, %r325};
mul.ftz.f32 %f371, %f83, %f131;
cvt.rn.f32.s32 %f372, %r322;
fma.rn.ftz.f32 %f373, %f371, %f372, %f762;
fma.rn.ftz.f32 %f374, %f84, %f132, %f373;
mul.ftz.f32 %f375, %f83, %f133;
cvt.rn.f32.s32 %f376, %r323;
fma.rn.ftz.f32 %f377, %f375, %f376, %f761;
fma.rn.ftz.f32 %f378, %f84, %f134, %f377;
mul.ftz.f32 %f379, %f91, %f131;
cvt.rn.f32.s32 %f380, %r324;
fma.rn.ftz.f32 %f381, %f379, %f380, %f760;
fma.rn.ftz.f32 %f382, %f92, %f132, %f381;
mul.ftz.f32 %f383, %f91, %f133;
cvt.rn.f32.s32 %f384, %r325;
fma.rn.ftz.f32 %f385, %f383, %f384, %f759;
fma.rn.ftz.f32 %f386, %f92, %f134, %f385;
ld.shared.u32 %r348, [%r26+2480];
ld.shared.u32 %r349, [%r26+2496];
ld.shared.u32 %r337, [%r881+2436];
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f135, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f136, high;}
ld.shared.u32 %r339, [%r881+2580];
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f137, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f138, high;}
mov.u32 %r340, %r75;
mov.u32 %r341, %r75;
mov.u32 %r342, %r75;
mov.u32 %r343, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r340, %r341, %r342, %r343}, {%r146, %r147, %r148, %r149}, {%r348, %r349}, {%r340, %r341, %r342, %r343};
mul.ftz.f32 %f387, %f85, %f135;
cvt.rn.f32.s32 %f388, %r340;
fma.rn.ftz.f32 %f389, %f387, %f388, %f374;
fma.rn.ftz.f32 %f390, %f86, %f136, %f389;
mul.ftz.f32 %f391, %f85, %f137;
cvt.rn.f32.s32 %f392, %r341;
fma.rn.ftz.f32 %f393, %f391, %f392, %f378;
fma.rn.ftz.f32 %f394, %f86, %f138, %f393;
mul.ftz.f32 %f395, %f93, %f135;
cvt.rn.f32.s32 %f396, %r342;
fma.rn.ftz.f32 %f397, %f395, %f396, %f382;
fma.rn.ftz.f32 %f398, %f94, %f136, %f397;
mul.ftz.f32 %f399, %f93, %f137;
cvt.rn.f32.s32 %f400, %r343;
fma.rn.ftz.f32 %f401, %f399, %f400, %f386;
fma.rn.ftz.f32 %f402, %f94, %f138, %f401;
ld.shared.u32 %r366, [%r26+2512];
ld.shared.u32 %r367, [%r26+2528];
ld.shared.u32 %r355, [%r881+2440];
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f139, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f140, high;}
ld.shared.u32 %r357, [%r881+2584];
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f141, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f142, high;}
mov.u32 %r358, %r75;
mov.u32 %r359, %r75;
mov.u32 %r360, %r75;
mov.u32 %r361, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r358, %r359, %r360, %r361}, {%r150, %r151, %r152, %r153}, {%r366, %r367}, {%r358, %r359, %r360, %r361};
mul.ftz.f32 %f403, %f87, %f139;
cvt.rn.f32.s32 %f404, %r358;
fma.rn.ftz.f32 %f405, %f403, %f404, %f390;
fma.rn.ftz.f32 %f406, %f88, %f140, %f405;
mul.ftz.f32 %f407, %f87, %f141;
cvt.rn.f32.s32 %f408, %r359;
fma.rn.ftz.f32 %f409, %f407, %f408, %f394;
fma.rn.ftz.f32 %f410, %f88, %f142, %f409;
mul.ftz.f32 %f411, %f95, %f139;
cvt.rn.f32.s32 %f412, %r360;
fma.rn.ftz.f32 %f413, %f411, %f412, %f398;
fma.rn.ftz.f32 %f414, %f96, %f140, %f413;
mul.ftz.f32 %f415, %f95, %f141;
cvt.rn.f32.s32 %f416, %r361;
fma.rn.ftz.f32 %f417, %f415, %f416, %f402;
fma.rn.ftz.f32 %f418, %f96, %f142, %f417;
ld.shared.u32 %r384, [%r26+2544];
ld.shared.u32 %r385, [%r26+2560];
ld.shared.u32 %r373, [%r881+2444];
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f143, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f144, high;}
ld.shared.u32 %r375, [%r881+2588];
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f145, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f146, high;}
mov.u32 %r376, %r75;
mov.u32 %r377, %r75;
mov.u32 %r378, %r75;
mov.u32 %r379, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r376, %r377, %r378, %r379}, {%r154, %r155, %r156, %r157}, {%r384, %r385}, {%r376, %r377, %r378, %r379};
mul.ftz.f32 %f419, %f89, %f143;
cvt.rn.f32.s32 %f420, %r376;
fma.rn.ftz.f32 %f421, %f419, %f420, %f406;
fma.rn.ftz.f32 %f422, %f90, %f144, %f421;
mul.ftz.f32 %f423, %f89, %f145;
cvt.rn.f32.s32 %f424, %r377;
fma.rn.ftz.f32 %f425, %f423, %f424, %f410;
fma.rn.ftz.f32 %f426, %f90, %f146, %f425;
mul.ftz.f32 %f427, %f97, %f143;
cvt.rn.f32.s32 %f428, %r378;
fma.rn.ftz.f32 %f429, %f427, %f428, %f414;
fma.rn.ftz.f32 %f430, %f98, %f144, %f429;
mul.ftz.f32 %f431, %f97, %f145;
cvt.rn.f32.s32 %f432, %r379;
fma.rn.ftz.f32 %f433, %f431, %f432, %f418;
fma.rn.ftz.f32 %f434, %f98, %f146, %f433;
ld.shared.u32 %r402, [%r26+3600];
ld.shared.u32 %r403, [%r26+3616];
ld.shared.u32 %r391, [%r881+3584];
{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f147, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f148, high;}
ld.shared.u32 %r393, [%r881+3728];
{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f149, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f150, high;}
mov.u32 %r394, %r75;
mov.u32 %r395, %r75;
mov.u32 %r396, %r75;
mov.u32 %r397, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r394, %r395, %r396, %r397}, {%r142, %r143, %r144, %r145}, {%r402, %r403}, {%r394, %r395, %r396, %r397};
mul.ftz.f32 %f435, %f83, %f147;
cvt.rn.f32.s32 %f436, %r394;
fma.rn.ftz.f32 %f437, %f435, %f436, %f758;
fma.rn.ftz.f32 %f438, %f84, %f148, %f437;
mul.ftz.f32 %f439, %f83, %f149;
cvt.rn.f32.s32 %f440, %r395;
fma.rn.ftz.f32 %f441, %f439, %f440, %f757;
fma.rn.ftz.f32 %f442, %f84, %f150, %f441;
mul.ftz.f32 %f443, %f91, %f147;
cvt.rn.f32.s32 %f444, %r396;
fma.rn.ftz.f32 %f445, %f443, %f444, %f756;
fma.rn.ftz.f32 %f446, %f92, %f148, %f445;
mul.ftz.f32 %f447, %f91, %f149;
cvt.rn.f32.s32 %f448, %r397;
fma.rn.ftz.f32 %f449, %f447, %f448, %f755;
fma.rn.ftz.f32 %f450, %f92, %f150, %f449;
ld.shared.u32 %r420, [%r26+3632];
ld.shared.u32 %r421, [%r26+3648];
ld.shared.u32 %r409, [%r881+3588];
{.reg .f16 low,high;
mov.b32 {low,high},%r409;
cvt.f32.f16 %f151, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r409;
cvt.f32.f16 %f152, high;}
ld.shared.u32 %r411, [%r881+3732];
{.reg .f16 low,high;
mov.b32 {low,high},%r411;
cvt.f32.f16 %f153, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r411;
cvt.f32.f16 %f154, high;}
mov.u32 %r412, %r75;
mov.u32 %r413, %r75;
mov.u32 %r414, %r75;
mov.u32 %r415, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r412, %r413, %r414, %r415}, {%r146, %r147, %r148, %r149}, {%r420, %r421}, {%r412, %r413, %r414, %r415};
mul.ftz.f32 %f451, %f85, %f151;
cvt.rn.f32.s32 %f452, %r412;
fma.rn.ftz.f32 %f453, %f451, %f452, %f438;
fma.rn.ftz.f32 %f454, %f86, %f152, %f453;
mul.ftz.f32 %f455, %f85, %f153;
cvt.rn.f32.s32 %f456, %r413;
fma.rn.ftz.f32 %f457, %f455, %f456, %f442;
fma.rn.ftz.f32 %f458, %f86, %f154, %f457;
mul.ftz.f32 %f459, %f93, %f151;
cvt.rn.f32.s32 %f460, %r414;
fma.rn.ftz.f32 %f461, %f459, %f460, %f446;
fma.rn.ftz.f32 %f462, %f94, %f152, %f461;
mul.ftz.f32 %f463, %f93, %f153;
cvt.rn.f32.s32 %f464, %r415;
fma.rn.ftz.f32 %f465, %f463, %f464, %f450;
fma.rn.ftz.f32 %f466, %f94, %f154, %f465;
ld.shared.u32 %r438, [%r26+3664];
ld.shared.u32 %r439, [%r26+3680];
ld.shared.u32 %r427, [%r881+3592];
{.reg .f16 low,high;
mov.b32 {low,high},%r427;
cvt.f32.f16 %f155, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r427;
cvt.f32.f16 %f156, high;}
ld.shared.u32 %r429, [%r881+3736];
{.reg .f16 low,high;
mov.b32 {low,high},%r429;
cvt.f32.f16 %f157, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r429;
cvt.f32.f16 %f158, high;}
mov.u32 %r430, %r75;
mov.u32 %r431, %r75;
mov.u32 %r432, %r75;
mov.u32 %r433, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r430, %r431, %r432, %r433}, {%r150, %r151, %r152, %r153}, {%r438, %r439}, {%r430, %r431, %r432, %r433};
mul.ftz.f32 %f467, %f87, %f155;
cvt.rn.f32.s32 %f468, %r430;
fma.rn.ftz.f32 %f469, %f467, %f468, %f454;
fma.rn.ftz.f32 %f470, %f88, %f156, %f469;
mul.ftz.f32 %f471, %f87, %f157;
cvt.rn.f32.s32 %f472, %r431;
fma.rn.ftz.f32 %f473, %f471, %f472, %f458;
fma.rn.ftz.f32 %f474, %f88, %f158, %f473;
mul.ftz.f32 %f475, %f95, %f155;
cvt.rn.f32.s32 %f476, %r432;
fma.rn.ftz.f32 %f477, %f475, %f476, %f462;
fma.rn.ftz.f32 %f478, %f96, %f156, %f477;
mul.ftz.f32 %f479, %f95, %f157;
cvt.rn.f32.s32 %f480, %r433;
fma.rn.ftz.f32 %f481, %f479, %f480, %f466;
fma.rn.ftz.f32 %f482, %f96, %f158, %f481;
ld.shared.u32 %r456, [%r26+3696];
ld.shared.u32 %r457, [%r26+3712];
ld.shared.u32 %r445, [%r881+3596];
{.reg .f16 low,high;
mov.b32 {low,high},%r445;
cvt.f32.f16 %f159, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r445;
cvt.f32.f16 %f160, high;}
ld.shared.u32 %r447, [%r881+3740];
{.reg .f16 low,high;
mov.b32 {low,high},%r447;
cvt.f32.f16 %f161, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r447;
cvt.f32.f16 %f162, high;}
mov.u32 %r448, %r75;
mov.u32 %r449, %r75;
mov.u32 %r450, %r75;
mov.u32 %r451, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r448, %r449, %r450, %r451}, {%r154, %r155, %r156, %r157}, {%r456, %r457}, {%r448, %r449, %r450, %r451};
mul.ftz.f32 %f483, %f89, %f159;
cvt.rn.f32.s32 %f484, %r448;
fma.rn.ftz.f32 %f485, %f483, %f484, %f470;
fma.rn.ftz.f32 %f486, %f90, %f160, %f485;
mul.ftz.f32 %f487, %f89, %f161;
cvt.rn.f32.s32 %f488, %r449;
fma.rn.ftz.f32 %f489, %f487, %f488, %f474;
fma.rn.ftz.f32 %f490, %f90, %f162, %f489;
mul.ftz.f32 %f491, %f97, %f159;
cvt.rn.f32.s32 %f492, %r450;
fma.rn.ftz.f32 %f493, %f491, %f492, %f478;
fma.rn.ftz.f32 %f494, %f98, %f160, %f493;
mul.ftz.f32 %f495, %f97, %f161;
cvt.rn.f32.s32 %f496, %r451;
fma.rn.ftz.f32 %f497, %f495, %f496, %f482;
fma.rn.ftz.f32 %f498, %f98, %f162, %f497;
bar.sync 0;
mad.lo.s32 %r882, %r974, 72, 36;
mul.lo.s32 %r883, %r882, %r44;
cvt.s64.s32 %rd89, %r883;
add.s64 %rd90, %rd89, %rd6;
add.s64 %rd91, %rd90, %rd10;
shl.b64 %rd92, %rd91, 2;
add.s64 %rd93, %rd86, %rd92;
ld.global.nc.u32 %r884, [%rd93];
st.shared.u32 [%r24+128], %r884;
ld.global.nc.u32 %r885, [%rd93+1024];
st.shared.u32 [%r24+1152], %r885;
ld.global.nc.u32 %r886, [%rd93+2048];
st.shared.u32 [%r24+2176], %r886;
ld.global.nc.u32 %r887, [%rd93+3072];
st.shared.u32 [%r24+3200], %r887;
ld.global.nc.u32 %r888, [%rd93+4096];
st.shared.u32 [%r24+4224], %r888;
bar.sync 0;
ldmatrix.sync.aligned.m8n8.x4.b16 {%r462, %r463, %r464, %r465}, [%rd15];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r466, %r467, %r468, %r469}, [%rd16];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r470, %r471, %r472, %r473}, [%rd17];
ldmatrix.sync.aligned.m8n8.x4.b16 {%r474, %r475, %r476, %r477}, [%rd18];
ld.shared.u32 %r479, [%r25+5520];
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f163, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f164, high;}
ld.shared.u32 %r481, [%r25+5524];
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f165, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f166, high;}
ld.shared.u32 %r483, [%r25+5528];
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f167, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f168, high;}
ld.shared.u32 %r485, [%r25+5532];
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f169, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f170, high;}
ld.shared.u32 %r487, [%r25+7952];
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f171, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f172, high;}
ld.shared.u32 %r489, [%r25+7956];
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f173, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f174, high;}
ld.shared.u32 %r491, [%r25+7960];
{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f175, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f176, high;}
ld.shared.u32 %r493, [%r25+7964];
{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f177, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f178, high;}
ld.shared.u32 %r506, [%r26+144];
ld.shared.u32 %r507, [%r26+160];
ld.shared.u32 %r495, [%r881+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f179, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f180, high;}
ld.shared.u32 %r497, [%r881+272];
{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f181, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f182, high;}
mov.u32 %r498, %r75;
mov.u32 %r499, %r75;
mov.u32 %r500, %r75;
mov.u32 %r501, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r498, %r499, %r500, %r501}, {%r462, %r463, %r464, %r465}, {%r506, %r507}, {%r498, %r499, %r500, %r501};
mul.ftz.f32 %f499, %f163, %f179;
cvt.rn.f32.s32 %f500, %r498;
fma.rn.ftz.f32 %f501, %f499, %f500, %f294;
fma.rn.ftz.f32 %f502, %f164, %f180, %f501;
mul.ftz.f32 %f503, %f163, %f181;
cvt.rn.f32.s32 %f504, %r499;
fma.rn.ftz.f32 %f505, %f503, %f504, %f298;
fma.rn.ftz.f32 %f506, %f164, %f182, %f505;
mul.ftz.f32 %f507, %f171, %f179;
cvt.rn.f32.s32 %f508, %r500;
fma.rn.ftz.f32 %f509, %f507, %f508, %f302;
fma.rn.ftz.f32 %f510, %f172, %f180, %f509;
mul.ftz.f32 %f511, %f171, %f181;
cvt.rn.f32.s32 %f512, %r501;
fma.rn.ftz.f32 %f513, %f511, %f512, %f306;
fma.rn.ftz.f32 %f514, %f172, %f182, %f513;
ld.shared.u32 %r524, [%r26+176];
ld.shared.u32 %r525, [%r26+192];
ld.shared.u32 %r513, [%r881+132];
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f183, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f184, high;}
ld.shared.u32 %r515, [%r881+276];
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
cvt.f32.f16 %f185, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
cvt.f32.f16 %f186, high;}
mov.u32 %r516, %r75;
mov.u32 %r517, %r75;
mov.u32 %r518, %r75;
mov.u32 %r519, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r516, %r517, %r518, %r519}, {%r466, %r467, %r468, %r469}, {%r524, %r525}, {%r516, %r517, %r518, %r519};
mul.ftz.f32 %f515, %f165, %f183;
cvt.rn.f32.s32 %f516, %r516;
fma.rn.ftz.f32 %f517, %f515, %f516, %f502;
fma.rn.ftz.f32 %f518, %f166, %f184, %f517;
mul.ftz.f32 %f519, %f165, %f185;
cvt.rn.f32.s32 %f520, %r517;
fma.rn.ftz.f32 %f521, %f519, %f520, %f506;
fma.rn.ftz.f32 %f522, %f166, %f186, %f521;
mul.ftz.f32 %f523, %f173, %f183;
cvt.rn.f32.s32 %f524, %r518;
fma.rn.ftz.f32 %f525, %f523, %f524, %f510;
fma.rn.ftz.f32 %f526, %f174, %f184, %f525;
mul.ftz.f32 %f527, %f173, %f185;
cvt.rn.f32.s32 %f528, %r519;
fma.rn.ftz.f32 %f529, %f527, %f528, %f514;
fma.rn.ftz.f32 %f530, %f174, %f186, %f529;
ld.shared.u32 %r542, [%r26+208];
ld.shared.u32 %r543, [%r26+224];
ld.shared.u32 %r531, [%r881+136];
{.reg .f16 low,high;
mov.b32 {low,high},%r531;
cvt.f32.f16 %f187, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r531;
cvt.f32.f16 %f188, high;}
ld.shared.u32 %r533, [%r881+280];
{.reg .f16 low,high;
mov.b32 {low,high},%r533;
cvt.f32.f16 %f189, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r533;
cvt.f32.f16 %f190, high;}
mov.u32 %r534, %r75;
mov.u32 %r535, %r75;
mov.u32 %r536, %r75;
mov.u32 %r537, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r534, %r535, %r536, %r537}, {%r470, %r471, %r472, %r473}, {%r542, %r543}, {%r534, %r535, %r536, %r537};
mul.ftz.f32 %f531, %f167, %f187;
cvt.rn.f32.s32 %f532, %r534;
fma.rn.ftz.f32 %f533, %f531, %f532, %f518;
fma.rn.ftz.f32 %f534, %f168, %f188, %f533;
mul.ftz.f32 %f535, %f167, %f189;
cvt.rn.f32.s32 %f536, %r535;
fma.rn.ftz.f32 %f537, %f535, %f536, %f522;
fma.rn.ftz.f32 %f538, %f168, %f190, %f537;
mul.ftz.f32 %f539, %f175, %f187;
cvt.rn.f32.s32 %f540, %r536;
fma.rn.ftz.f32 %f541, %f539, %f540, %f526;
fma.rn.ftz.f32 %f542, %f176, %f188, %f541;
mul.ftz.f32 %f543, %f175, %f189;
cvt.rn.f32.s32 %f544, %r537;
fma.rn.ftz.f32 %f545, %f543, %f544, %f530;
fma.rn.ftz.f32 %f546, %f176, %f190, %f545;
ld.shared.u32 %r560, [%r26+240];
ld.shared.u32 %r561, [%r26+256];
ld.shared.u32 %r549, [%r881+140];
{.reg .f16 low,high;
mov.b32 {low,high},%r549;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r549;
cvt.f32.f16 %f192, high;}
ld.shared.u32 %r551, [%r881+284];
{.reg .f16 low,high;
mov.b32 {low,high},%r551;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r551;
cvt.f32.f16 %f194, high;}
mov.u32 %r552, %r75;
mov.u32 %r553, %r75;
mov.u32 %r554, %r75;
mov.u32 %r555, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r552, %r553, %r554, %r555}, {%r474, %r475, %r476, %r477}, {%r560, %r561}, {%r552, %r553, %r554, %r555};
mul.ftz.f32 %f547, %f169, %f191;
cvt.rn.f32.s32 %f548, %r552;
fma.rn.ftz.f32 %f549, %f547, %f548, %f534;
fma.rn.ftz.f32 %f770, %f170, %f192, %f549;
mul.ftz.f32 %f550, %f169, %f193;
cvt.rn.f32.s32 %f551, %r553;
fma.rn.ftz.f32 %f552, %f550, %f551, %f538;
fma.rn.ftz.f32 %f769, %f170, %f194, %f552;
mul.ftz.f32 %f553, %f177, %f191;
cvt.rn.f32.s32 %f554, %r554;
fma.rn.ftz.f32 %f555, %f553, %f554, %f542;
fma.rn.ftz.f32 %f768, %f178, %f192, %f555;
mul.ftz.f32 %f556, %f177, %f193;
cvt.rn.f32.s32 %f557, %r555;
fma.rn.ftz.f32 %f558, %f556, %f557, %f546;
fma.rn.ftz.f32 %f767, %f178, %f194, %f558;
ld.shared.u32 %r578, [%r26+1296];
ld.shared.u32 %r579, [%r26+1312];
ld.shared.u32 %r567, [%r881+1280];
{.reg .f16 low,high;
mov.b32 {low,high},%r567;
cvt.f32.f16 %f195, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r567;
cvt.f32.f16 %f196, high;}
ld.shared.u32 %r569, [%r881+1424];
{.reg .f16 low,high;
mov.b32 {low,high},%r569;
cvt.f32.f16 %f197, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r569;
cvt.f32.f16 %f198, high;}
mov.u32 %r570, %r75;
mov.u32 %r571, %r75;
mov.u32 %r572, %r75;
mov.u32 %r573, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r570, %r571, %r572, %r573}, {%r462, %r463, %r464, %r465}, {%r578, %r579}, {%r570, %r571, %r572, %r573};
mul.ftz.f32 %f559, %f163, %f195;
cvt.rn.f32.s32 %f560, %r570;
fma.rn.ftz.f32 %f561, %f559, %f560, %f358;
fma.rn.ftz.f32 %f562, %f164, %f196, %f561;
mul.ftz.f32 %f563, %f163, %f197;
cvt.rn.f32.s32 %f564, %r571;
fma.rn.ftz.f32 %f565, %f563, %f564, %f362;
fma.rn.ftz.f32 %f566, %f164, %f198, %f565;
mul.ftz.f32 %f567, %f171, %f195;
cvt.rn.f32.s32 %f568, %r572;
fma.rn.ftz.f32 %f569, %f567, %f568, %f366;
fma.rn.ftz.f32 %f570, %f172, %f196, %f569;
mul.ftz.f32 %f571, %f171, %f197;
cvt.rn.f32.s32 %f572, %r573;
fma.rn.ftz.f32 %f573, %f571, %f572, %f370;
fma.rn.ftz.f32 %f574, %f172, %f198, %f573;
ld.shared.u32 %r596, [%r26+1328];
ld.shared.u32 %r597, [%r26+1344];
ld.shared.u32 %r585, [%r881+1284];
{.reg .f16 low,high;
mov.b32 {low,high},%r585;
cvt.f32.f16 %f199, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r585;
cvt.f32.f16 %f200, high;}
ld.shared.u32 %r587, [%r881+1428];
{.reg .f16 low,high;
mov.b32 {low,high},%r587;
cvt.f32.f16 %f201, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r587;
cvt.f32.f16 %f202, high;}
mov.u32 %r588, %r75;
mov.u32 %r589, %r75;
mov.u32 %r590, %r75;
mov.u32 %r591, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r588, %r589, %r590, %r591}, {%r466, %r467, %r468, %r469}, {%r596, %r597}, {%r588, %r589, %r590, %r591};
mul.ftz.f32 %f575, %f165, %f199;
cvt.rn.f32.s32 %f576, %r588;
fma.rn.ftz.f32 %f577, %f575, %f576, %f562;
fma.rn.ftz.f32 %f578, %f166, %f200, %f577;
mul.ftz.f32 %f579, %f165, %f201;
cvt.rn.f32.s32 %f580, %r589;
fma.rn.ftz.f32 %f581, %f579, %f580, %f566;
fma.rn.ftz.f32 %f582, %f166, %f202, %f581;
mul.ftz.f32 %f583, %f173, %f199;
cvt.rn.f32.s32 %f584, %r590;
fma.rn.ftz.f32 %f585, %f583, %f584, %f570;
fma.rn.ftz.f32 %f586, %f174, %f200, %f585;
mul.ftz.f32 %f587, %f173, %f201;
cvt.rn.f32.s32 %f588, %r591;
fma.rn.ftz.f32 %f589, %f587, %f588, %f574;
fma.rn.ftz.f32 %f590, %f174, %f202, %f589;
ld.shared.u32 %r614, [%r26+1360];
ld.shared.u32 %r615, [%r26+1376];
ld.shared.u32 %r603, [%r881+1288];
{.reg .f16 low,high;
mov.b32 {low,high},%r603;
cvt.f32.f16 %f203, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r603;
cvt.f32.f16 %f204, high;}
ld.shared.u32 %r605, [%r881+1432];
{.reg .f16 low,high;
mov.b32 {low,high},%r605;
cvt.f32.f16 %f205, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r605;
cvt.f32.f16 %f206, high;}
mov.u32 %r606, %r75;
mov.u32 %r607, %r75;
mov.u32 %r608, %r75;
mov.u32 %r609, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r606, %r607, %r608, %r609}, {%r470, %r471, %r472, %r473}, {%r614, %r615}, {%r606, %r607, %r608, %r609};
mul.ftz.f32 %f591, %f167, %f203;
cvt.rn.f32.s32 %f592, %r606;
fma.rn.ftz.f32 %f593, %f591, %f592, %f578;
fma.rn.ftz.f32 %f594, %f168, %f204, %f593;
mul.ftz.f32 %f595, %f167, %f205;
cvt.rn.f32.s32 %f596, %r607;
fma.rn.ftz.f32 %f597, %f595, %f596, %f582;
fma.rn.ftz.f32 %f598, %f168, %f206, %f597;
mul.ftz.f32 %f599, %f175, %f203;
cvt.rn.f32.s32 %f600, %r608;
fma.rn.ftz.f32 %f601, %f599, %f600, %f586;
fma.rn.ftz.f32 %f602, %f176, %f204, %f601;
mul.ftz.f32 %f603, %f175, %f205;
cvt.rn.f32.s32 %f604, %r609;
fma.rn.ftz.f32 %f605, %f603, %f604, %f590;
fma.rn.ftz.f32 %f606, %f176, %f206, %f605;
ld.shared.u32 %r632, [%r26+1392];
ld.shared.u32 %r633, [%r26+1408];
ld.shared.u32 %r621, [%r881+1292];
{.reg .f16 low,high;
mov.b32 {low,high},%r621;
cvt.f32.f16 %f207, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r621;
cvt.f32.f16 %f208, high;}
ld.shared.u32 %r623, [%r881+1436];
{.reg .f16 low,high;
mov.b32 {low,high},%r623;
cvt.f32.f16 %f209, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r623;
cvt.f32.f16 %f210, high;}
mov.u32 %r624, %r75;
mov.u32 %r625, %r75;
mov.u32 %r626, %r75;
mov.u32 %r627, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r624, %r625, %r626, %r627}, {%r474, %r475, %r476, %r477}, {%r632, %r633}, {%r624, %r625, %r626, %r627};
mul.ftz.f32 %f607, %f169, %f207;
cvt.rn.f32.s32 %f608, %r624;
fma.rn.ftz.f32 %f609, %f607, %f608, %f594;
fma.rn.ftz.f32 %f766, %f170, %f208, %f609;
mul.ftz.f32 %f610, %f169, %f209;
cvt.rn.f32.s32 %f611, %r625;
fma.rn.ftz.f32 %f612, %f610, %f611, %f598;
fma.rn.ftz.f32 %f765, %f170, %f210, %f612;
mul.ftz.f32 %f613, %f177, %f207;
cvt.rn.f32.s32 %f614, %r626;
fma.rn.ftz.f32 %f615, %f613, %f614, %f602;
fma.rn.ftz.f32 %f764, %f178, %f208, %f615;
mul.ftz.f32 %f616, %f177, %f209;
cvt.rn.f32.s32 %f617, %r627;
fma.rn.ftz.f32 %f618, %f616, %f617, %f606;
fma.rn.ftz.f32 %f763, %f178, %f210, %f618;
ld.shared.u32 %r650, [%r26+2448];
ld.shared.u32 %r651, [%r26+2464];
ld.shared.u32 %r639, [%r881+2432];
{.reg .f16 low,high;
mov.b32 {low,high},%r639;
cvt.f32.f16 %f211, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r639;
cvt.f32.f16 %f212, high;}
ld.shared.u32 %r641, [%r881+2576];
{.reg .f16 low,high;
mov.b32 {low,high},%r641;
cvt.f32.f16 %f213, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r641;
cvt.f32.f16 %f214, high;}
mov.u32 %r642, %r75;
mov.u32 %r643, %r75;
mov.u32 %r644, %r75;
mov.u32 %r645, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r642, %r643, %r644, %r645}, {%r462, %r463, %r464, %r465}, {%r650, %r651}, {%r642, %r643, %r644, %r645};
mul.ftz.f32 %f619, %f163, %f211;
cvt.rn.f32.s32 %f620, %r642;
fma.rn.ftz.f32 %f621, %f619, %f620, %f422;
fma.rn.ftz.f32 %f622, %f164, %f212, %f621;
mul.ftz.f32 %f623, %f163, %f213;
cvt.rn.f32.s32 %f624, %r643;
fma.rn.ftz.f32 %f625, %f623, %f624, %f426;
fma.rn.ftz.f32 %f626, %f164, %f214, %f625;
mul.ftz.f32 %f627, %f171, %f211;
cvt.rn.f32.s32 %f628, %r644;
fma.rn.ftz.f32 %f629, %f627, %f628, %f430;
fma.rn.ftz.f32 %f630, %f172, %f212, %f629;
mul.ftz.f32 %f631, %f171, %f213;
cvt.rn.f32.s32 %f632, %r645;
fma.rn.ftz.f32 %f633, %f631, %f632, %f434;
fma.rn.ftz.f32 %f634, %f172, %f214, %f633;
ld.shared.u32 %r668, [%r26+2480];
ld.shared.u32 %r669, [%r26+2496];
ld.shared.u32 %r657, [%r881+2436];
{.reg .f16 low,high;
mov.b32 {low,high},%r657;
cvt.f32.f16 %f215, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r657;
cvt.f32.f16 %f216, high;}
ld.shared.u32 %r659, [%r881+2580];
{.reg .f16 low,high;
mov.b32 {low,high},%r659;
cvt.f32.f16 %f217, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r659;
cvt.f32.f16 %f218, high;}
mov.u32 %r660, %r75;
mov.u32 %r661, %r75;
mov.u32 %r662, %r75;
mov.u32 %r663, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r660, %r661, %r662, %r663}, {%r466, %r467, %r468, %r469}, {%r668, %r669}, {%r660, %r661, %r662, %r663};
mul.ftz.f32 %f635, %f165, %f215;
cvt.rn.f32.s32 %f636, %r660;
fma.rn.ftz.f32 %f637, %f635, %f636, %f622;
fma.rn.ftz.f32 %f638, %f166, %f216, %f637;
mul.ftz.f32 %f639, %f165, %f217;
cvt.rn.f32.s32 %f640, %r661;
fma.rn.ftz.f32 %f641, %f639, %f640, %f626;
fma.rn.ftz.f32 %f642, %f166, %f218, %f641;
mul.ftz.f32 %f643, %f173, %f215;
cvt.rn.f32.s32 %f644, %r662;
fma.rn.ftz.f32 %f645, %f643, %f644, %f630;
fma.rn.ftz.f32 %f646, %f174, %f216, %f645;
mul.ftz.f32 %f647, %f173, %f217;
cvt.rn.f32.s32 %f648, %r663;
fma.rn.ftz.f32 %f649, %f647, %f648, %f634;
fma.rn.ftz.f32 %f650, %f174, %f218, %f649;
ld.shared.u32 %r686, [%r26+2512];
ld.shared.u32 %r687, [%r26+2528];
ld.shared.u32 %r675, [%r881+2440];
{.reg .f16 low,high;
mov.b32 {low,high},%r675;
cvt.f32.f16 %f219, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r675;
cvt.f32.f16 %f220, high;}
ld.shared.u32 %r677, [%r881+2584];
{.reg .f16 low,high;
mov.b32 {low,high},%r677;
cvt.f32.f16 %f221, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r677;
cvt.f32.f16 %f222, high;}
mov.u32 %r678, %r75;
mov.u32 %r679, %r75;
mov.u32 %r680, %r75;
mov.u32 %r681, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r678, %r679, %r680, %r681}, {%r470, %r471, %r472, %r473}, {%r686, %r687}, {%r678, %r679, %r680, %r681};
mul.ftz.f32 %f651, %f167, %f219;
cvt.rn.f32.s32 %f652, %r678;
fma.rn.ftz.f32 %f653, %f651, %f652, %f638;
fma.rn.ftz.f32 %f654, %f168, %f220, %f653;
mul.ftz.f32 %f655, %f167, %f221;
cvt.rn.f32.s32 %f656, %r679;
fma.rn.ftz.f32 %f657, %f655, %f656, %f642;
fma.rn.ftz.f32 %f658, %f168, %f222, %f657;
mul.ftz.f32 %f659, %f175, %f219;
cvt.rn.f32.s32 %f660, %r680;
fma.rn.ftz.f32 %f661, %f659, %f660, %f646;
fma.rn.ftz.f32 %f662, %f176, %f220, %f661;
mul.ftz.f32 %f663, %f175, %f221;
cvt.rn.f32.s32 %f664, %r681;
fma.rn.ftz.f32 %f665, %f663, %f664, %f650;
fma.rn.ftz.f32 %f666, %f176, %f222, %f665;
ld.shared.u32 %r704, [%r26+2544];
ld.shared.u32 %r705, [%r26+2560];
ld.shared.u32 %r693, [%r881+2444];
{.reg .f16 low,high;
mov.b32 {low,high},%r693;
cvt.f32.f16 %f223, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r693;
cvt.f32.f16 %f224, high;}
ld.shared.u32 %r695, [%r881+2588];
{.reg .f16 low,high;
mov.b32 {low,high},%r695;
cvt.f32.f16 %f225, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r695;
cvt.f32.f16 %f226, high;}
mov.u32 %r696, %r75;
mov.u32 %r697, %r75;
mov.u32 %r698, %r75;
mov.u32 %r699, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r696, %r697, %r698, %r699}, {%r474, %r475, %r476, %r477}, {%r704, %r705}, {%r696, %r697, %r698, %r699};
mul.ftz.f32 %f667, %f169, %f223;
cvt.rn.f32.s32 %f668, %r696;
fma.rn.ftz.f32 %f669, %f667, %f668, %f654;
fma.rn.ftz.f32 %f762, %f170, %f224, %f669;
mul.ftz.f32 %f670, %f169, %f225;
cvt.rn.f32.s32 %f671, %r697;
fma.rn.ftz.f32 %f672, %f670, %f671, %f658;
fma.rn.ftz.f32 %f761, %f170, %f226, %f672;
mul.ftz.f32 %f673, %f177, %f223;
cvt.rn.f32.s32 %f674, %r698;
fma.rn.ftz.f32 %f675, %f673, %f674, %f662;
fma.rn.ftz.f32 %f760, %f178, %f224, %f675;
mul.ftz.f32 %f676, %f177, %f225;
cvt.rn.f32.s32 %f677, %r699;
fma.rn.ftz.f32 %f678, %f676, %f677, %f666;
fma.rn.ftz.f32 %f759, %f178, %f226, %f678;
ld.shared.u32 %r722, [%r26+3600];
ld.shared.u32 %r723, [%r26+3616];
ld.shared.u32 %r711, [%r881+3584];
{.reg .f16 low,high;
mov.b32 {low,high},%r711;
cvt.f32.f16 %f227, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r711;
cvt.f32.f16 %f228, high;}
ld.shared.u32 %r713, [%r881+3728];
{.reg .f16 low,high;
mov.b32 {low,high},%r713;
cvt.f32.f16 %f229, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r713;
cvt.f32.f16 %f230, high;}
mov.u32 %r714, %r75;
mov.u32 %r715, %r75;
mov.u32 %r716, %r75;
mov.u32 %r717, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r714, %r715, %r716, %r717}, {%r462, %r463, %r464, %r465}, {%r722, %r723}, {%r714, %r715, %r716, %r717};
mul.ftz.f32 %f679, %f163, %f227;
cvt.rn.f32.s32 %f680, %r714;
fma.rn.ftz.f32 %f681, %f679, %f680, %f486;
fma.rn.ftz.f32 %f682, %f164, %f228, %f681;
mul.ftz.f32 %f683, %f163, %f229;
cvt.rn.f32.s32 %f684, %r715;
fma.rn.ftz.f32 %f685, %f683, %f684, %f490;
fma.rn.ftz.f32 %f686, %f164, %f230, %f685;
mul.ftz.f32 %f687, %f171, %f227;
cvt.rn.f32.s32 %f688, %r716;
fma.rn.ftz.f32 %f689, %f687, %f688, %f494;
fma.rn.ftz.f32 %f690, %f172, %f228, %f689;
mul.ftz.f32 %f691, %f171, %f229;
cvt.rn.f32.s32 %f692, %r717;
fma.rn.ftz.f32 %f693, %f691, %f692, %f498;
fma.rn.ftz.f32 %f694, %f172, %f230, %f693;
ld.shared.u32 %r740, [%r26+3632];
ld.shared.u32 %r741, [%r26+3648];
ld.shared.u32 %r729, [%r881+3588];
{.reg .f16 low,high;
mov.b32 {low,high},%r729;
cvt.f32.f16 %f231, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r729;
cvt.f32.f16 %f232, high;}
ld.shared.u32 %r731, [%r881+3732];
{.reg .f16 low,high;
mov.b32 {low,high},%r731;
cvt.f32.f16 %f233, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r731;
cvt.f32.f16 %f234, high;}
mov.u32 %r732, %r75;
mov.u32 %r733, %r75;
mov.u32 %r734, %r75;
mov.u32 %r735, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r732, %r733, %r734, %r735}, {%r466, %r467, %r468, %r469}, {%r740, %r741}, {%r732, %r733, %r734, %r735};
mul.ftz.f32 %f695, %f165, %f231;
cvt.rn.f32.s32 %f696, %r732;
fma.rn.ftz.f32 %f697, %f695, %f696, %f682;
fma.rn.ftz.f32 %f698, %f166, %f232, %f697;
mul.ftz.f32 %f699, %f165, %f233;
cvt.rn.f32.s32 %f700, %r733;
fma.rn.ftz.f32 %f701, %f699, %f700, %f686;
fma.rn.ftz.f32 %f702, %f166, %f234, %f701;
mul.ftz.f32 %f703, %f173, %f231;
cvt.rn.f32.s32 %f704, %r734;
fma.rn.ftz.f32 %f705, %f703, %f704, %f690;
fma.rn.ftz.f32 %f706, %f174, %f232, %f705;
mul.ftz.f32 %f707, %f173, %f233;
cvt.rn.f32.s32 %f708, %r735;
fma.rn.ftz.f32 %f709, %f707, %f708, %f694;
fma.rn.ftz.f32 %f710, %f174, %f234, %f709;
ld.shared.u32 %r758, [%r26+3664];
ld.shared.u32 %r759, [%r26+3680];
ld.shared.u32 %r747, [%r881+3592];
{.reg .f16 low,high;
mov.b32 {low,high},%r747;
cvt.f32.f16 %f235, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r747;
cvt.f32.f16 %f236, high;}
ld.shared.u32 %r749, [%r881+3736];
{.reg .f16 low,high;
mov.b32 {low,high},%r749;
cvt.f32.f16 %f237, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r749;
cvt.f32.f16 %f238, high;}
mov.u32 %r750, %r75;
mov.u32 %r751, %r75;
mov.u32 %r752, %r75;
mov.u32 %r753, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r750, %r751, %r752, %r753}, {%r470, %r471, %r472, %r473}, {%r758, %r759}, {%r750, %r751, %r752, %r753};
mul.ftz.f32 %f711, %f167, %f235;
cvt.rn.f32.s32 %f712, %r750;
fma.rn.ftz.f32 %f713, %f711, %f712, %f698;
fma.rn.ftz.f32 %f714, %f168, %f236, %f713;
mul.ftz.f32 %f715, %f167, %f237;
cvt.rn.f32.s32 %f716, %r751;
fma.rn.ftz.f32 %f717, %f715, %f716, %f702;
fma.rn.ftz.f32 %f718, %f168, %f238, %f717;
mul.ftz.f32 %f719, %f175, %f235;
cvt.rn.f32.s32 %f720, %r752;
fma.rn.ftz.f32 %f721, %f719, %f720, %f706;
fma.rn.ftz.f32 %f722, %f176, %f236, %f721;
mul.ftz.f32 %f723, %f175, %f237;
cvt.rn.f32.s32 %f724, %r753;
fma.rn.ftz.f32 %f725, %f723, %f724, %f710;
fma.rn.ftz.f32 %f726, %f176, %f238, %f725;
ld.shared.u32 %r776, [%r26+3696];
ld.shared.u32 %r777, [%r26+3712];
ld.shared.u32 %r765, [%r881+3596];
{.reg .f16 low,high;
mov.b32 {low,high},%r765;
cvt.f32.f16 %f239, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r765;
cvt.f32.f16 %f240, high;}
ld.shared.u32 %r767, [%r881+3740];
{.reg .f16 low,high;
mov.b32 {low,high},%r767;
cvt.f32.f16 %f241, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r767;
cvt.f32.f16 %f242, high;}
mov.u32 %r768, %r75;
mov.u32 %r769, %r75;
mov.u32 %r770, %r75;
mov.u32 %r771, %r75;
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r768, %r769, %r770, %r771}, {%r474, %r475, %r476, %r477}, {%r776, %r777}, {%r768, %r769, %r770, %r771};
mul.ftz.f32 %f727, %f169, %f239;
cvt.rn.f32.s32 %f728, %r768;
fma.rn.ftz.f32 %f729, %f727, %f728, %f714;
fma.rn.ftz.f32 %f758, %f170, %f240, %f729;
mul.ftz.f32 %f730, %f169, %f241;
cvt.rn.f32.s32 %f731, %r769;
fma.rn.ftz.f32 %f732, %f730, %f731, %f718;
fma.rn.ftz.f32 %f757, %f170, %f242, %f732;
mul.ftz.f32 %f733, %f177, %f239;
cvt.rn.f32.s32 %f734, %r770;
fma.rn.ftz.f32 %f735, %f733, %f734, %f722;
fma.rn.ftz.f32 %f756, %f178, %f240, %f735;
mul.ftz.f32 %f736, %f177, %f241;
cvt.rn.f32.s32 %f737, %r771;
fma.rn.ftz.f32 %f738, %f736, %f737, %f726;
fma.rn.ftz.f32 %f755, %f178, %f242, %f738;
bar.sync 0;
add.s32 %r974, %r974, 1;
setp.lt.s32 %p6, %r974, %r41;
@%p6 bra $L__BB103_10;
bra.uni $L__BB103_11;
$L__BB103_8:
mov.f32 %f755, 0f00000000;
mov.f32 %f756, %f755;
mov.f32 %f757, %f755;
mov.f32 %f758, %f755;
mov.f32 %f759, %f755;
mov.f32 %f760, %f755;
mov.f32 %f761, %f755;
mov.f32 %f762, %f755;
mov.f32 %f763, %f755;
mov.f32 %f764, %f755;
mov.f32 %f765, %f755;
mov.f32 %f766, %f755;
mov.f32 %f767, %f755;
mov.f32 %f768, %f755;
mov.f32 %f769, %f755;
mov.f32 %f770, %f755;
$L__BB103_11:
mov.u32 %r969, ids_dst_shared;
shr.u32 %r890, %r2, 2;
shl.b32 %r892, %r1, 4;
add.s32 %r29, %r892, %r890;
shl.b32 %r893, %r2, 1;
and.b32 %r30, %r893, 6;
setp.ge.s32 %p7, %r30, %r20;
shl.b32 %r894, %r2, 3;
and.b32 %r895, %r894, 24;
add.s32 %r31, %r969, %r895;
@%p7 bra $L__BB103_13;
ld.shared.u32 %r897, [%r31];
mad.lo.s32 %r898, %r897, %r45, %r29;
cvt.s64.s32 %rd94, %r898;
add.s64 %rd95, %rd5, %rd94;
cvta.to.global.u64 %rd96, %rd23;
shl.b64 %rd97, %rd95, 2;
add.s64 %rd98, %rd96, %rd97;
st.global.f32 [%rd98], %f770;
$L__BB103_13:
add.s32 %r32, %r30, 1;
setp.ge.s32 %p8, %r32, %r20;
@%p8 bra $L__BB103_15;
ld.shared.u32 %r899, [%r31+4];
mad.lo.s32 %r900, %r899, %r45, %r29;
cvt.s64.s32 %rd99, %r900;
add.s64 %rd100, %rd5, %rd99;
cvta.to.global.u64 %rd101, %rd23;
shl.b64 %rd102, %rd100, 2;
add.s64 %rd103, %rd101, %rd102;
st.global.f32 [%rd103], %f769;
$L__BB103_15:
@%p7 bra $L__BB103_17;
ld.shared.u32 %r901, [%r31];
mad.lo.s32 %r902, %r901, %r45, %r29;
add.s32 %r903, %r902, 8;
cvt.s64.s32 %rd104, %r903;
add.s64 %rd105, %rd5, %rd104;
cvta.to.global.u64 %rd106, %rd23;
shl.b64 %rd107, %rd105, 2;
add.s64 %rd108, %rd106, %rd107;
st.global.f32 [%rd108], %f768;
$L__BB103_17:
@%p8 bra $L__BB103_19;
ld.shared.u32 %r904, [%r31+4];
mad.lo.s32 %r905, %r904, %r45, %r29;
add.s32 %r906, %r905, 8;
cvt.s64.s32 %rd109, %r906;
add.s64 %rd110, %rd5, %rd109;
cvta.to.global.u64 %rd111, %rd23;
shl.b64 %rd112, %rd110, 2;
add.s64 %rd113, %rd111, %rd112;
st.global.f32 [%rd113], %f767;
$L__BB103_19:
or.b32 %r33, %r30, 8;
setp.ge.s32 %p11, %r33, %r20;
@%p11 bra $L__BB103_21;
ld.shared.u32 %r907, [%r31+32];
mad.lo.s32 %r908, %r907, %r45, %r29;
cvt.s64.s32 %rd114, %r908;
add.s64 %rd115, %rd5, %rd114;
cvta.to.global.u64 %rd116, %rd23;
shl.b64 %rd117, %rd115, 2;
add.s64 %rd118, %rd116, %rd117;
st.global.f32 [%rd118], %f766;
$L__BB103_21:
add.s32 %r34, %r30, 9;
setp.ge.s32 %p12, %r34, %r20;
@%p12 bra $L__BB103_23;
ld.shared.u32 %r909, [%r31+36];
mad.lo.s32 %r910, %r909, %r45, %r29;
cvt.s64.s32 %rd119, %r910;
add.s64 %rd120, %rd5, %rd119;
cvta.to.global.u64 %rd121, %rd23;
shl.b64 %rd122, %rd120, 2;
add.s64 %rd123, %rd121, %rd122;
st.global.f32 [%rd123], %f765;
$L__BB103_23:
@%p11 bra $L__BB103_25;
ld.shared.u32 %r911, [%r31+32];
mad.lo.s32 %r912, %r911, %r45, %r29;
add.s32 %r913, %r912, 8;
cvt.s64.s32 %rd124, %r913;
add.s64 %rd125, %rd5, %rd124;
cvta.to.global.u64 %rd126, %rd23;
shl.b64 %rd127, %rd125, 2;
add.s64 %rd128, %rd126, %rd127;
st.global.f32 [%rd128], %f764;
$L__BB103_25:
@%p12 bra $L__BB103_27;
ld.shared.u32 %r914, [%r31+36];
mad.lo.s32 %r915, %r914, %r45, %r29;
add.s32 %r916, %r915, 8;
cvt.s64.s32 %rd129, %r916;
add.s64 %rd130, %rd5, %rd129;
cvta.to.global.u64 %rd131, %rd23;
shl.b64 %rd132, %rd130, 2;
add.s64 %rd133, %rd131, %rd132;
st.global.f32 [%rd133], %f763;
$L__BB103_27:
or.b32 %r35, %r30, 16;
setp.ge.s32 %p15, %r35, %r20;
@%p15 bra $L__BB103_29;
ld.shared.u32 %r917, [%r31+64];
mad.lo.s32 %r918, %r917, %r45, %r29;
cvt.s64.s32 %rd134, %r918;
add.s64 %rd135, %rd5, %rd134;
cvta.to.global.u64 %rd136, %rd23;
shl.b64 %rd137, %rd135, 2;
add.s64 %rd138, %rd136, %rd137;
st.global.f32 [%rd138], %f762;
$L__BB103_29:
add.s32 %r36, %r30, 17;
setp.ge.s32 %p16, %r36, %r20;
@%p16 bra $L__BB103_31;
ld.shared.u32 %r919, [%r31+68];
mad.lo.s32 %r920, %r919, %r45, %r29;
cvt.s64.s32 %rd139, %r920;
add.s64 %rd140, %rd5, %rd139;
cvta.to.global.u64 %rd141, %rd23;
shl.b64 %rd142, %rd140, 2;
add.s64 %rd143, %rd141, %rd142;
st.global.f32 [%rd143], %f761;
$L__BB103_31:
@%p15 bra $L__BB103_33;
ld.shared.u32 %r921, [%r31+64];
mad.lo.s32 %r922, %r921, %r45, %r29;
add.s32 %r923, %r922, 8;
cvt.s64.s32 %rd144, %r923;
add.s64 %rd145, %rd5, %rd144;
cvta.to.global.u64 %rd146, %rd23;
shl.b64 %rd147, %rd145, 2;
add.s64 %rd148, %rd146, %rd147;
st.global.f32 [%rd148], %f760;
$L__BB103_33:
@%p16 bra $L__BB103_35;
ld.shared.u32 %r924, [%r31+68];
mad.lo.s32 %r925, %r924, %r45, %r29;
add.s32 %r926, %r925, 8;
cvt.s64.s32 %rd149, %r926;
add.s64 %rd150, %rd5, %rd149;
cvta.to.global.u64 %rd151, %rd23;
shl.b64 %rd152, %rd150, 2;
add.s64 %rd153, %rd151, %rd152;
st.global.f32 [%rd153], %f759;
$L__BB103_35:
or.b32 %r37, %r30, 24;
setp.ge.s32 %p19, %r37, %r20;
@%p19 bra $L__BB103_37;
ld.shared.u32 %r927, [%r31+96];
mad.lo.s32 %r928, %r927, %r45, %r29;
cvt.s64.s32 %rd154, %r928;
add.s64 %rd155, %rd5, %rd154;
cvta.to.global.u64 %rd156, %rd23;
shl.b64 %rd157, %rd155, 2;
add.s64 %rd158, %rd156, %rd157;
st.global.f32 [%rd158], %f758;
$L__BB103_37:
add.s32 %r38, %r30, 25;
setp.ge.s32 %p20, %r38, %r20;
@%p20 bra $L__BB103_39;
ld.shared.u32 %r929, [%r31+100];
mad.lo.s32 %r930, %r929, %r45, %r29;
cvt.s64.s32 %rd159, %r930;
add.s64 %rd160, %rd5, %rd159;
cvta.to.global.u64 %rd161, %rd23;
shl.b64 %rd162, %rd160, 2;
add.s64 %rd163, %rd161, %rd162;
st.global.f32 [%rd163], %f757;
$L__BB103_39:
@%p19 bra $L__BB103_41;
ld.shared.u32 %r931, [%r31+96];
mad.lo.s32 %r932, %r931, %r45, %r29;
add.s32 %r933, %r932, 8;
cvt.s64.s32 %rd164, %r933;
add.s64 %rd165, %rd5, %rd164;
cvta.to.global.u64 %rd166, %rd23;
shl.b64 %rd167, %rd165, 2;
add.s64 %rd168, %rd166, %rd167;
st.global.f32 [%rd168], %f756;
$L__BB103_41:
@%p20 bra $L__BB103_43;
ld.shared.u32 %r934, [%r31+100];
mad.lo.s32 %r935, %r934, %r45, %r29;
add.s32 %r936, %r935, 8;
cvt.s64.s32 %rd169, %r936;
add.s64 %rd170, %rd5, %rd169;
cvta.to.global.u64 %rd171, %rd23;
shl.b64 %rd172, %rd170, 2;
add.s64 %rd173, %rd171, %rd172;
st.global.f32 [%rd173], %f755;
$L__BB103_43:
ret;
}
)PTX"
