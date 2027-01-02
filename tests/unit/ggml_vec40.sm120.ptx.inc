R"PTX(.version 9.0
.target sm_120a
.address_size 64

.entry _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed(
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_6,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13,
.param .f32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_14,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_15,
.param .align 4 .b8 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16[12],
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_18,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_22,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_25,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_32,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34,
.param .u32 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36,
.param .u64 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37,
.param .align 8 .b8 _Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_38[40]
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<80>;
.reg .b16 %rs<9>;
.reg .b32 %r<323>;
.reg .b32 %f<585>;
.reg .b64 %rd<107>;
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ[4096];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared[128];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared[128];
ld.param.u64 %rd21, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0];
ld.param.u32 %r1, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16+8];
ld.param.u64 %rd22, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1];
ld.param.u64 %rd23, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2];
ld.param.u64 %rd24, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3];
ld.param.u64 %rd25, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4];
ld.param.u64 %rd26, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5];
ld.param.u64 %rd27, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7];
ld.param.u64 %rd28, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8];
ld.param.f32 %f110, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9];
ld.param.f32 %f111, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10];
ld.param.f32 %f112, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11];
ld.param.f32 %f113, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12];
ld.param.u32 %r39, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13];
ld.param.u32 %r40, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17];
ld.param.u32 %r49, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19];
ld.param.u32 %r50, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20];
ld.param.u32 %r51, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21];
ld.param.u32 %r321, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23];
ld.param.u32 %r52, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24];
ld.param.u32 %r42, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26];
ld.param.u32 %r43, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27];
ld.param.u64 %rd29, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28];
ld.param.u32 %r44, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29];
ld.param.u32 %r45, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30];
ld.param.u64 %rd30, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31];
ld.param.u32 %r46, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33];
ld.param.u32 %r47, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34];
ld.param.u32 %r48, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35];
ld.param.u64 %rd31, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36];
ld.param.u64 %rd32, [_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37];
griddepcontrol.launch_dependents;
mov.u32 %r2, %ctaid.x;
mov.u32 %r53, %ctaid.z;
div.u32 %r3, %r53, %r40;
mul.lo.s32 %r54, %r3, %r40;
sub.s32 %r4, %r53, %r54;
div.s32 %r5, %r40, %r52;
mul.lo.s32 %r55, %r49, %r2;
mad.lo.s32 %r56, %r3, %r51, %r55;
mad.lo.s32 %r6, %r4, %r50, %r56;
setp.eq.s64 %p1, %rd24, 0;
mov.b64 %rd103, 0;
@%p1 bra $L__BB0_2;
cvta.to.global.u64 %rd34, %rd24;
rem.s32 %r57, %r3, %r47;
cvt.u64.u32 %rd35, %r57;
rem.s32 %r58, %r4, %r46;
cvt.s64.s32 %rd36, %r58;
mul.lo.s32 %r59, %r48, %r2;
cvt.s64.s32 %rd37, %r59;
mad.lo.s64 %rd38, %rd32, %rd35, %rd37;
mad.lo.s64 %rd39, %rd31, %rd36, %rd38;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd103, %rd34, %rd40;
$L__BB0_2:
setp.le.ftz.f32 %p2, %f111, 0f00000000;
mov.f32 %f542, 0f3F800000;
@%p2 bra $L__BB0_4;
setp.lt.u32 %p3, %r4, %r39;
selp.f32 %f115, %f112, %f113, %p3;
sub.s32 %r60, %r4, %r39;
shl.b32 %r61, %r60, 1;
selp.b32 %r62, %r4, %r61, %p3;
add.s32 %r63, %r62, 1;
cvt.rn.f32.s32 %f116, %r63;
lg2.approx.ftz.f32 %f117, %f115;
mul.ftz.f32 %f118, %f117, %f116;
ex2.approx.ftz.f32 %f542, %f118;
$L__BB0_4:
mov.u32 %r7, %tid.y;
shl.b32 %r8, %r7, 5;
mov.u32 %r9, %tid.x;
add.s32 %r10, %r8, %r9;
griddepcontrol.wait;
shl.b32 %r11, %r9, 2;
and.b32 %r64, %r11, 28;
cvt.u64.u32 %rd3, %r64;
cvt.s64.s32 %rd41, %r6;
add.s64 %rd42, %rd41, %rd3;
cvta.to.global.u64 %rd43, %rd21;
shl.b64 %rd44, %rd42, 3;
add.s64 %rd45, %rd43, %rd44;
ld.global.v4.f32 {%f119, %f120, %f121, %f122}, [%rd45];
ld.global.v4.f32 {%f123, %f124, %f125, %f126}, [%rd45+16];
mul.ftz.f32 %f3, %f110, %f119;
mul.ftz.f32 %f4, %f110, %f120;
mul.ftz.f32 %f5, %f110, %f121;
mul.ftz.f32 %f6, %f110, %f122;
mul.ftz.f32 %f7, %f110, %f123;
mul.ftz.f32 %f8, %f110, %f124;
mul.ftz.f32 %f9, %f110, %f125;
mul.ftz.f32 %f10, %f110, %f126;
setp.eq.s64 %p4, %rd26, 0;
@%p4 bra $L__BB0_6;
mov.u32 %r65, %nctaid.x;
mad.lo.s32 %r66, %r3, %r65, %r2;
cvta.to.global.u64 %rd46, %rd26;
mul.wide.u32 %rd47, %r66, 4;
add.s64 %rd48, %rd46, %rd47;
ld.global.u32 %r321, [%rd48];
$L__BB0_6:
cvt.u64.u32 %rd49, %r3;
div.s32 %r67, %r4, %r5;
mov.u32 %r14, %ctaid.y;
shl.b32 %r322, %r14, 7;
mul.lo.s32 %r68, %r42, %r322;
cvt.u64.u32 %rd50, %r68;
mad.lo.s64 %rd51, %rd29, %rd49, %rd50;
mul.lo.s32 %r69, %r67, %r43;
cvt.s64.s32 %rd52, %r69;
add.s64 %rd53, %rd51, %rd52;
cvta.to.global.u64 %rd54, %rd22;
add.s64 %rd106, %rd54, %rd53;
mul.lo.s32 %r70, %r44, %r322;
cvt.u64.u32 %rd55, %r70;
mad.lo.s64 %rd56, %rd30, %rd49, %rd55;
mul.lo.s32 %r71, %r67, %r45;
cvt.s64.s32 %rd57, %r71;
add.s64 %rd58, %rd56, %rd57;
cvta.to.global.u64 %rd59, %rd23;
add.s64 %rd105, %rd59, %rd58;
setp.ge.s32 %p5, %r322, %r321;
shl.b32 %r72, %r10, 2;
mov.u32 %r73, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r16, %r73, %r72;
mov.f32 %f581, 0fFEFFFFFF;
mov.f32 %f562, 0f00000000;
mov.f32 %f563, %f562;
mov.f32 %f564, %f562;
mov.f32 %f565, %f562;
mov.f32 %f566, %f562;
mov.f32 %f567, %f562;
mov.f32 %f568, %f562;
mov.f32 %f569, %f562;
mov.f32 %f571, %f562;
@%p5 bra $L__BB0_25;
and.b32 %r74, %r9, 120;
add.s32 %r17, %r8, %r74;
and.b32 %r18, %r9, 7;
shr.u32 %r75, %r9, 3;
add.s32 %r76, %r75, %r8;
shl.b32 %r77, %r9, 3;
and.b32 %r19, %r77, 56;
mov.u32 %r78, %nctaid.y;
shl.b32 %r20, %r78, 7;
mul.lo.s32 %r21, %r42, %r20;
mul.lo.s32 %r22, %r44, %r20;
mul.lo.s32 %r23, %r17, %r42;
mul.lo.s32 %r24, %r76, %r44;
shl.b32 %r79, %r76, 2;
add.s32 %r25, %r73, %r79;
shl.b32 %r81, %r44, 2;
add.s32 %r26, %r24, %r81;
shl.b32 %r82, %r44, 3;
add.s32 %r27, %r82, %r24;
add.s32 %r28, %r27, %r81;
shl.b32 %r83, %r44, 4;
add.s32 %r29, %r83, %r24;
add.s32 %r30, %r29, %r81;
add.s32 %r31, %r82, %r29;
add.s32 %r32, %r31, %r81;
mul.wide.u32 %rd60, %r322, 2;
add.s64 %rd104, %rd103, %rd60;
mov.f32 %f553, 0fFEFFFFFF;
mov.f32 %f562, 0f00000000;
cvt.s64.s32 %rd61, %r23;
shl.b64 %rd62, %rd3, 2;
$L__BB0_8:
setp.eq.s64 %p6, %rd24, 0;
add.s64 %rd63, %rd106, %rd62;
add.s64 %rd10, %rd63, %rd61;
ld.global.v4.u32 {%r85, %r87, %r89, %r91}, [%rd10];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f132, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f133, high;}
fma.rn.ftz.f32 %f140, %f132, %f3, 0f00000000;
fma.rn.ftz.f32 %f141, %f133, %f4, %f140;
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f134, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f135, high;}
fma.rn.ftz.f32 %f142, %f134, %f5, %f141;
fma.rn.ftz.f32 %f143, %f135, %f6, %f142;
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f136, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f137, high;}
fma.rn.ftz.f32 %f144, %f136, %f7, %f143;
fma.rn.ftz.f32 %f145, %f137, %f8, %f144;
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f138, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f139, high;}
fma.rn.ftz.f32 %f146, %f138, %f9, %f145;
fma.rn.ftz.f32 %f147, %f139, %f10, %f146;
mov.b32 %r92, %f147;
shfl.sync.bfly.b32	%r93|%p7, %r92, 4, 6175, -1;
mov.b32 %f148, %r93;
add.ftz.f32 %f149, %f147, %f148;
mov.b32 %r94, %f149;
shfl.sync.bfly.b32	%r95|%p8, %r94, 2, 6175, -1;
mov.b32 %f150, %r95;
add.ftz.f32 %f151, %f149, %f150;
mov.b32 %r96, %f151;
shfl.sync.bfly.b32	%r97|%p9, %r96, 1, 6175, -1;
mov.b32 %f152, %r97;
add.ftz.f32 %f554, %f151, %f152;
mul.wide.u32 %rd64, %r17, 2;
add.s64 %rd11, %rd104, %rd64;
@%p6 bra $L__BB0_10;
ld.global.u16 %rs1, [%rd11];
{ cvt.f32.f16 %f153, %rs1;}
fma.rn.ftz.f32 %f554, %f542, %f153, %f554;
$L__BB0_10:
setp.eq.s64 %p10, %rd24, 0;
cvt.s64.s32 %rd65, %r42;
add.s64 %rd12, %rd10, %rd65;
ld.global.v4.u32 {%r99, %r101, %r103, %r105}, [%rd12];
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f154, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f155, high;}
fma.rn.ftz.f32 %f162, %f154, %f3, 0f00000000;
fma.rn.ftz.f32 %f163, %f155, %f4, %f162;
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f156, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f157, high;}
fma.rn.ftz.f32 %f164, %f156, %f5, %f163;
fma.rn.ftz.f32 %f165, %f157, %f6, %f164;
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f158, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f159, high;}
fma.rn.ftz.f32 %f166, %f158, %f7, %f165;
fma.rn.ftz.f32 %f167, %f159, %f8, %f166;
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f160, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f161, high;}
fma.rn.ftz.f32 %f168, %f160, %f9, %f167;
fma.rn.ftz.f32 %f169, %f161, %f10, %f168;
mov.b32 %r106, %f169;
shfl.sync.bfly.b32	%r107|%p11, %r106, 4, 6175, -1;
mov.b32 %f170, %r107;
add.ftz.f32 %f171, %f169, %f170;
mov.b32 %r108, %f171;
shfl.sync.bfly.b32	%r109|%p12, %r108, 2, 6175, -1;
mov.b32 %f172, %r109;
add.ftz.f32 %f173, %f171, %f172;
mov.b32 %r110, %f173;
shfl.sync.bfly.b32	%r111|%p13, %r110, 1, 6175, -1;
mov.b32 %f174, %r111;
add.ftz.f32 %f555, %f173, %f174;
@%p10 bra $L__BB0_12;
ld.global.u16 %rs2, [%rd11+2];
{ cvt.f32.f16 %f175, %rs2;}
fma.rn.ftz.f32 %f555, %f542, %f175, %f555;
$L__BB0_12:
setp.eq.s32 %p14, %r18, 1;
setp.eq.s64 %p15, %rd24, 0;
add.ftz.f32 %f184, %f555, 0f40051340;
add.ftz.f32 %f185, %f554, 0f40051340;
max.ftz.f32 %f186, %f553, %f185;
max.ftz.f32 %f28, %f186, %f184;
setp.eq.s32 %p16, %r18, 0;
selp.f32 %f187, %f554, %f551, %p16;
selp.f32 %f29, %f555, %f187, %p14;
add.s64 %rd13, %rd12, %rd65;
ld.global.v4.u32 {%r113, %r115, %r117, %r119}, [%rd13];
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f176, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f177, high;}
fma.rn.ftz.f32 %f188, %f176, %f3, 0f00000000;
fma.rn.ftz.f32 %f189, %f177, %f4, %f188;
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f178, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f179, high;}
fma.rn.ftz.f32 %f190, %f178, %f5, %f189;
fma.rn.ftz.f32 %f191, %f179, %f6, %f190;
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f180, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f181, high;}
fma.rn.ftz.f32 %f192, %f180, %f7, %f191;
fma.rn.ftz.f32 %f193, %f181, %f8, %f192;
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f182, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f183, high;}
fma.rn.ftz.f32 %f194, %f182, %f9, %f193;
fma.rn.ftz.f32 %f195, %f183, %f10, %f194;
mov.b32 %r120, %f195;
shfl.sync.bfly.b32	%r121|%p17, %r120, 4, 6175, -1;
mov.b32 %f196, %r121;
add.ftz.f32 %f197, %f195, %f196;
mov.b32 %r122, %f197;
shfl.sync.bfly.b32	%r123|%p18, %r122, 2, 6175, -1;
mov.b32 %f198, %r123;
add.ftz.f32 %f199, %f197, %f198;
mov.b32 %r124, %f199;
shfl.sync.bfly.b32	%r125|%p19, %r124, 1, 6175, -1;
mov.b32 %f200, %r125;
add.ftz.f32 %f556, %f199, %f200;
@%p15 bra $L__BB0_14;
ld.global.u16 %rs3, [%rd11+4];
{ cvt.f32.f16 %f201, %rs3;}
fma.rn.ftz.f32 %f556, %f542, %f201, %f556;
$L__BB0_14:
setp.eq.s32 %p20, %r18, 2;
setp.eq.s64 %p21, %rd24, 0;
add.ftz.f32 %f210, %f556, 0f40051340;
max.ftz.f32 %f33, %f28, %f210;
selp.f32 %f34, %f556, %f29, %p20;
add.s64 %rd14, %rd13, %rd65;
ld.global.v4.u32 {%r127, %r129, %r131, %r133}, [%rd14];
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f202, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f203, high;}
fma.rn.ftz.f32 %f211, %f202, %f3, 0f00000000;
fma.rn.ftz.f32 %f212, %f203, %f4, %f211;
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f204, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f205, high;}
fma.rn.ftz.f32 %f213, %f204, %f5, %f212;
fma.rn.ftz.f32 %f214, %f205, %f6, %f213;
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f206, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f207, high;}
fma.rn.ftz.f32 %f215, %f206, %f7, %f214;
fma.rn.ftz.f32 %f216, %f207, %f8, %f215;
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f208, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f209, high;}
fma.rn.ftz.f32 %f217, %f208, %f9, %f216;
fma.rn.ftz.f32 %f218, %f209, %f10, %f217;
mov.b32 %r134, %f218;
shfl.sync.bfly.b32	%r135|%p22, %r134, 4, 6175, -1;
mov.b32 %f219, %r135;
add.ftz.f32 %f220, %f218, %f219;
mov.b32 %r136, %f220;
shfl.sync.bfly.b32	%r137|%p23, %r136, 2, 6175, -1;
mov.b32 %f221, %r137;
add.ftz.f32 %f222, %f220, %f221;
mov.b32 %r138, %f222;
shfl.sync.bfly.b32	%r139|%p24, %r138, 1, 6175, -1;
mov.b32 %f223, %r139;
add.ftz.f32 %f557, %f222, %f223;
@%p21 bra $L__BB0_16;
ld.global.u16 %rs4, [%rd11+6];
{ cvt.f32.f16 %f224, %rs4;}
fma.rn.ftz.f32 %f557, %f542, %f224, %f557;
$L__BB0_16:
setp.eq.s32 %p25, %r18, 3;
setp.eq.s64 %p26, %rd24, 0;
add.ftz.f32 %f233, %f557, 0f40051340;
max.ftz.f32 %f38, %f33, %f233;
selp.f32 %f39, %f557, %f34, %p25;
add.s64 %rd15, %rd14, %rd65;
ld.global.v4.u32 {%r141, %r143, %r145, %r147}, [%rd15];
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f225, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f226, high;}
fma.rn.ftz.f32 %f234, %f225, %f3, 0f00000000;
fma.rn.ftz.f32 %f235, %f226, %f4, %f234;
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f227, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f228, high;}
fma.rn.ftz.f32 %f236, %f227, %f5, %f235;
fma.rn.ftz.f32 %f237, %f228, %f6, %f236;
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f229, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f230, high;}
fma.rn.ftz.f32 %f238, %f229, %f7, %f237;
fma.rn.ftz.f32 %f239, %f230, %f8, %f238;
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f231, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f232, high;}
fma.rn.ftz.f32 %f240, %f231, %f9, %f239;
fma.rn.ftz.f32 %f241, %f232, %f10, %f240;
mov.b32 %r148, %f241;
shfl.sync.bfly.b32	%r149|%p27, %r148, 4, 6175, -1;
mov.b32 %f242, %r149;
add.ftz.f32 %f243, %f241, %f242;
mov.b32 %r150, %f243;
shfl.sync.bfly.b32	%r151|%p28, %r150, 2, 6175, -1;
mov.b32 %f244, %r151;
add.ftz.f32 %f245, %f243, %f244;
mov.b32 %r152, %f245;
shfl.sync.bfly.b32	%r153|%p29, %r152, 1, 6175, -1;
mov.b32 %f246, %r153;
add.ftz.f32 %f558, %f245, %f246;
@%p26 bra $L__BB0_18;
ld.global.u16 %rs5, [%rd11+8];
{ cvt.f32.f16 %f247, %rs5;}
fma.rn.ftz.f32 %f558, %f542, %f247, %f558;
$L__BB0_18:
setp.eq.s32 %p30, %r18, 4;
setp.eq.s64 %p31, %rd24, 0;
add.ftz.f32 %f256, %f558, 0f40051340;
max.ftz.f32 %f43, %f38, %f256;
selp.f32 %f44, %f558, %f39, %p30;
add.s64 %rd16, %rd15, %rd65;
ld.global.v4.u32 {%r155, %r157, %r159, %r161}, [%rd16];
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f248, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f249, high;}
fma.rn.ftz.f32 %f257, %f248, %f3, 0f00000000;
fma.rn.ftz.f32 %f258, %f249, %f4, %f257;
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f250, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f251, high;}
fma.rn.ftz.f32 %f259, %f250, %f5, %f258;
fma.rn.ftz.f32 %f260, %f251, %f6, %f259;
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f252, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f253, high;}
fma.rn.ftz.f32 %f261, %f252, %f7, %f260;
fma.rn.ftz.f32 %f262, %f253, %f8, %f261;
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f254, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f255, high;}
fma.rn.ftz.f32 %f263, %f254, %f9, %f262;
fma.rn.ftz.f32 %f264, %f255, %f10, %f263;
mov.b32 %r162, %f264;
shfl.sync.bfly.b32	%r163|%p32, %r162, 4, 6175, -1;
mov.b32 %f265, %r163;
add.ftz.f32 %f266, %f264, %f265;
mov.b32 %r164, %f266;
shfl.sync.bfly.b32	%r165|%p33, %r164, 2, 6175, -1;
mov.b32 %f267, %r165;
add.ftz.f32 %f268, %f266, %f267;
mov.b32 %r166, %f268;
shfl.sync.bfly.b32	%r167|%p34, %r166, 1, 6175, -1;
mov.b32 %f269, %r167;
add.ftz.f32 %f559, %f268, %f269;
@%p31 bra $L__BB0_20;
ld.global.u16 %rs6, [%rd11+10];
{ cvt.f32.f16 %f270, %rs6;}
fma.rn.ftz.f32 %f559, %f542, %f270, %f559;
$L__BB0_20:
setp.eq.s32 %p35, %r18, 5;
setp.eq.s64 %p36, %rd24, 0;
add.ftz.f32 %f279, %f559, 0f40051340;
max.ftz.f32 %f48, %f43, %f279;
selp.f32 %f49, %f559, %f44, %p35;
add.s64 %rd17, %rd16, %rd65;
ld.global.v4.u32 {%r169, %r171, %r173, %r175}, [%rd17];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f271, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f272, high;}
fma.rn.ftz.f32 %f280, %f271, %f3, 0f00000000;
fma.rn.ftz.f32 %f281, %f272, %f4, %f280;
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f273, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f274, high;}
fma.rn.ftz.f32 %f282, %f273, %f5, %f281;
fma.rn.ftz.f32 %f283, %f274, %f6, %f282;
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f275, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f276, high;}
fma.rn.ftz.f32 %f284, %f275, %f7, %f283;
fma.rn.ftz.f32 %f285, %f276, %f8, %f284;
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f277, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f278, high;}
fma.rn.ftz.f32 %f286, %f277, %f9, %f285;
fma.rn.ftz.f32 %f287, %f278, %f10, %f286;
mov.b32 %r176, %f287;
shfl.sync.bfly.b32	%r177|%p37, %r176, 4, 6175, -1;
mov.b32 %f288, %r177;
add.ftz.f32 %f289, %f287, %f288;
mov.b32 %r178, %f289;
shfl.sync.bfly.b32	%r179|%p38, %r178, 2, 6175, -1;
mov.b32 %f290, %r179;
add.ftz.f32 %f291, %f289, %f290;
mov.b32 %r180, %f291;
shfl.sync.bfly.b32	%r181|%p39, %r180, 1, 6175, -1;
mov.b32 %f292, %r181;
add.ftz.f32 %f560, %f291, %f292;
@%p36 bra $L__BB0_22;
ld.global.u16 %rs7, [%rd11+12];
{ cvt.f32.f16 %f293, %rs7;}
fma.rn.ftz.f32 %f560, %f542, %f293, %f560;
$L__BB0_22:
setp.eq.s32 %p40, %r18, 6;
setp.eq.s64 %p41, %rd24, 0;
add.ftz.f32 %f302, %f560, 0f40051340;
max.ftz.f32 %f53, %f48, %f302;
selp.f32 %f54, %f560, %f49, %p40;
add.s64 %rd72, %rd17, %rd65;
ld.global.v4.u32 {%r183, %r185, %r187, %r189}, [%rd72];
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f294, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f295, high;}
fma.rn.ftz.f32 %f303, %f294, %f3, 0f00000000;
fma.rn.ftz.f32 %f304, %f295, %f4, %f303;
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f296, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f297, high;}
fma.rn.ftz.f32 %f305, %f296, %f5, %f304;
fma.rn.ftz.f32 %f306, %f297, %f6, %f305;
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f298, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f299, high;}
fma.rn.ftz.f32 %f307, %f298, %f7, %f306;
fma.rn.ftz.f32 %f308, %f299, %f8, %f307;
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f300, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f301, high;}
fma.rn.ftz.f32 %f309, %f300, %f9, %f308;
fma.rn.ftz.f32 %f310, %f301, %f10, %f309;
mov.b32 %r190, %f310;
shfl.sync.bfly.b32	%r191|%p42, %r190, 4, 6175, -1;
mov.b32 %f311, %r191;
add.ftz.f32 %f312, %f310, %f311;
mov.b32 %r192, %f312;
shfl.sync.bfly.b32	%r193|%p43, %r192, 2, 6175, -1;
mov.b32 %f313, %r193;
add.ftz.f32 %f314, %f312, %f313;
mov.b32 %r194, %f314;
shfl.sync.bfly.b32	%r195|%p44, %r194, 1, 6175, -1;
mov.b32 %f315, %r195;
add.ftz.f32 %f561, %f314, %f315;
@%p41 bra $L__BB0_24;
ld.global.u16 %rs8, [%rd11+14];
{ cvt.f32.f16 %f316, %rs8;}
fma.rn.ftz.f32 %f561, %f542, %f316, %f561;
$L__BB0_24:
cvt.s64.s32 %rd73, %r32;
cvt.s64.s32 %rd74, %r31;
cvt.s64.s32 %rd75, %r30;
cvt.s64.s32 %rd76, %r29;
cvt.s64.s32 %rd77, %r28;
cvt.s64.s32 %rd78, %r27;
cvt.s64.s32 %rd79, %r26;
cvt.s64.s32 %rd80, %r24;
setp.eq.s32 %p45, %r18, 7;
cvt.u64.u32 %rd81, %r22;
cvt.u64.u32 %rd82, %r21;
add.ftz.f32 %f381, %f561, 0f40051340;
max.ftz.f32 %f382, %f53, %f381;
selp.f32 %f383, %f561, %f54, %p45;
mov.b32 %r260, %f382;
shfl.sync.bfly.b32	%r261|%p46, %r260, 8, 31, -1;
mov.b32 %f384, %r261;
max.ftz.f32 %f385, %f382, %f384;
mov.b32 %r262, %f385;
shfl.sync.bfly.b32	%r263|%p47, %r262, 16, 31, -1;
mov.b32 %f386, %r263;
max.ftz.f32 %f581, %f385, %f386;
sub.ftz.f32 %f387, %f553, %f581;
mul.ftz.f32 %f388, %f387, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f389, %f388;
sub.ftz.f32 %f390, %f383, %f581;
mul.ftz.f32 %f391, %f390, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f551, %f391;
fma.rn.ftz.f32 %f571, %f571, %f389, %f551;
st.shared.f32 [%r16], %f551;
bar.warp.sync -1;
mul.wide.u32 %rd83, %r19, 2;
add.s64 %rd84, %rd105, %rd83;
ld.shared.f32 %f392, [%r25];
add.s64 %rd85, %rd84, %rd80;
ld.global.v4.u32 {%r197, %r199, %r201, %r203}, [%rd85];
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f317, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f318, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f319, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f320, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f321, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f322, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f323, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f324, high;}
mul.ftz.f32 %f393, %f392, %f317;
fma.rn.ftz.f32 %f394, %f389, %f565, %f393;
mul.ftz.f32 %f395, %f392, %f318;
fma.rn.ftz.f32 %f396, %f389, %f564, %f395;
mul.ftz.f32 %f397, %f392, %f319;
fma.rn.ftz.f32 %f398, %f389, %f563, %f397;
mul.ftz.f32 %f399, %f392, %f320;
fma.rn.ftz.f32 %f400, %f389, %f562, %f399;
mul.ftz.f32 %f401, %f392, %f321;
fma.rn.ftz.f32 %f402, %f389, %f566, %f401;
mul.ftz.f32 %f403, %f392, %f322;
fma.rn.ftz.f32 %f404, %f389, %f567, %f403;
mul.ftz.f32 %f405, %f392, %f323;
fma.rn.ftz.f32 %f406, %f389, %f568, %f405;
mul.ftz.f32 %f407, %f392, %f324;
fma.rn.ftz.f32 %f408, %f389, %f569, %f407;
ld.shared.f32 %f409, [%r25+16];
add.s64 %rd86, %rd84, %rd79;
ld.global.v4.u32 {%r205, %r207, %r209, %r211}, [%rd86];
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f325, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f326, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f327, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f328, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f329, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f330, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f331, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f332, high;}
fma.rn.ftz.f32 %f410, %f409, %f325, %f394;
fma.rn.ftz.f32 %f411, %f409, %f326, %f396;
fma.rn.ftz.f32 %f412, %f409, %f327, %f398;
fma.rn.ftz.f32 %f413, %f409, %f328, %f400;
fma.rn.ftz.f32 %f414, %f409, %f329, %f402;
fma.rn.ftz.f32 %f415, %f409, %f330, %f404;
fma.rn.ftz.f32 %f416, %f409, %f331, %f406;
fma.rn.ftz.f32 %f417, %f409, %f332, %f408;
ld.shared.f32 %f418, [%r25+32];
add.s64 %rd87, %rd84, %rd78;
ld.global.v4.u32 {%r213, %r215, %r217, %r219}, [%rd87];
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f333, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f334, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f335, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f336, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f337, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f338, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f339, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f340, high;}
fma.rn.ftz.f32 %f419, %f418, %f333, %f410;
fma.rn.ftz.f32 %f420, %f418, %f334, %f411;
fma.rn.ftz.f32 %f421, %f418, %f335, %f412;
fma.rn.ftz.f32 %f422, %f418, %f336, %f413;
fma.rn.ftz.f32 %f423, %f418, %f337, %f414;
fma.rn.ftz.f32 %f424, %f418, %f338, %f415;
fma.rn.ftz.f32 %f425, %f418, %f339, %f416;
fma.rn.ftz.f32 %f426, %f418, %f340, %f417;
ld.shared.f32 %f427, [%r25+48];
add.s64 %rd88, %rd84, %rd77;
ld.global.v4.u32 {%r221, %r223, %r225, %r227}, [%rd88];
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f341, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f342, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f343, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f344, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f345, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f346, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f347, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f348, high;}
fma.rn.ftz.f32 %f428, %f427, %f341, %f419;
fma.rn.ftz.f32 %f429, %f427, %f342, %f420;
fma.rn.ftz.f32 %f430, %f427, %f343, %f421;
fma.rn.ftz.f32 %f431, %f427, %f344, %f422;
fma.rn.ftz.f32 %f432, %f427, %f345, %f423;
fma.rn.ftz.f32 %f433, %f427, %f346, %f424;
fma.rn.ftz.f32 %f434, %f427, %f347, %f425;
fma.rn.ftz.f32 %f435, %f427, %f348, %f426;
ld.shared.f32 %f436, [%r25+64];
add.s64 %rd89, %rd84, %rd76;
ld.global.v4.u32 {%r229, %r231, %r233, %r235}, [%rd89];
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f349, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f350, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f351, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f352, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f353, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r233;
cvt.f32.f16 %f354, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r235;
cvt.f32.f16 %f355, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r235;
cvt.f32.f16 %f356, high;}
fma.rn.ftz.f32 %f437, %f436, %f349, %f428;
fma.rn.ftz.f32 %f438, %f436, %f350, %f429;
fma.rn.ftz.f32 %f439, %f436, %f351, %f430;
fma.rn.ftz.f32 %f440, %f436, %f352, %f431;
fma.rn.ftz.f32 %f441, %f436, %f353, %f432;
fma.rn.ftz.f32 %f442, %f436, %f354, %f433;
fma.rn.ftz.f32 %f443, %f436, %f355, %f434;
fma.rn.ftz.f32 %f444, %f436, %f356, %f435;
ld.shared.f32 %f445, [%r25+80];
add.s64 %rd90, %rd84, %rd75;
ld.global.v4.u32 {%r237, %r239, %r241, %r243}, [%rd90];
{.reg .f16 low,high;
mov.b32 {low,high},%r237;
cvt.f32.f16 %f357, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r237;
cvt.f32.f16 %f358, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f359, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f360, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f361, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f362, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f363, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f364, high;}
fma.rn.ftz.f32 %f446, %f445, %f357, %f437;
fma.rn.ftz.f32 %f447, %f445, %f358, %f438;
fma.rn.ftz.f32 %f448, %f445, %f359, %f439;
fma.rn.ftz.f32 %f449, %f445, %f360, %f440;
fma.rn.ftz.f32 %f450, %f445, %f361, %f441;
fma.rn.ftz.f32 %f451, %f445, %f362, %f442;
fma.rn.ftz.f32 %f452, %f445, %f363, %f443;
fma.rn.ftz.f32 %f453, %f445, %f364, %f444;
ld.shared.f32 %f454, [%r25+96];
add.s64 %rd91, %rd84, %rd74;
ld.global.v4.u32 {%r245, %r247, %r249, %r251}, [%rd91];
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f365, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f366, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f367, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f368, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f369, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f370, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f371, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f372, high;}
fma.rn.ftz.f32 %f455, %f454, %f365, %f446;
fma.rn.ftz.f32 %f456, %f454, %f366, %f447;
fma.rn.ftz.f32 %f457, %f454, %f367, %f448;
fma.rn.ftz.f32 %f458, %f454, %f368, %f449;
fma.rn.ftz.f32 %f459, %f454, %f369, %f450;
fma.rn.ftz.f32 %f460, %f454, %f370, %f451;
fma.rn.ftz.f32 %f461, %f454, %f371, %f452;
fma.rn.ftz.f32 %f462, %f454, %f372, %f453;
ld.shared.f32 %f463, [%r25+112];
add.s64 %rd92, %rd84, %rd73;
ld.global.v4.u32 {%r253, %r255, %r257, %r259}, [%rd92];
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f373, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f374, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r255;
cvt.f32.f16 %f375, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r255;
cvt.f32.f16 %f376, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f377, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f378, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f379, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f380, high;}
fma.rn.ftz.f32 %f565, %f463, %f373, %f455;
fma.rn.ftz.f32 %f564, %f463, %f374, %f456;
fma.rn.ftz.f32 %f563, %f463, %f375, %f457;
fma.rn.ftz.f32 %f562, %f463, %f376, %f458;
fma.rn.ftz.f32 %f566, %f463, %f377, %f459;
fma.rn.ftz.f32 %f567, %f463, %f378, %f460;
fma.rn.ftz.f32 %f568, %f463, %f379, %f461;
fma.rn.ftz.f32 %f569, %f463, %f380, %f462;
bar.warp.sync -1;
add.s32 %r322, %r322, %r20;
add.s64 %rd106, %rd106, %rd82;
add.s64 %rd105, %rd105, %rd81;
mul.wide.u32 %rd93, %r20, 2;
add.s64 %rd104, %rd104, %rd93;
setp.lt.s32 %p48, %r322, %r321;
mov.f32 %f553, %f581;
@%p48 bra $L__BB0_8;
$L__BB0_25:
setp.eq.s64 %p49, %rd25, 0;
setp.ne.s32 %p50, %r14, 0;
or.pred %p51, %p50, %p49;
@%p51 bra $L__BB0_30;
cvta.to.global.u64 %rd94, %rd25;
mul.wide.s32 %rd95, %r4, 4;
add.s64 %rd96, %rd94, %rd95;
ld.global.f32 %f79, [%rd96];
setp.ne.s32 %p52, %r7, 0;
@%p52 bra $L__BB0_30;
max.ftz.f32 %f80, %f79, %f581;
sub.ftz.f32 %f465, %f581, %f80;
mul.ftz.f32 %f81, %f465, 0f3FB8AA3B;
setp.ne.s32 %p53, %r9, 0;
mov.f32 %f572, 0f00000000;
@%p53 bra $L__BB0_29;
sub.ftz.f32 %f466, %f79, %f80;
mul.ftz.f32 %f467, %f466, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f572, %f467;
$L__BB0_29:
ex2.approx.ftz.f32 %f468, %f81;
fma.rn.ftz.f32 %f571, %f571, %f468, %f572;
mul.ftz.f32 %f565, %f468, %f565;
mul.ftz.f32 %f564, %f468, %f564;
mul.ftz.f32 %f563, %f468, %f563;
mul.ftz.f32 %f562, %f468, %f562;
mul.ftz.f32 %f566, %f468, %f566;
mul.ftz.f32 %f567, %f468, %f567;
mul.ftz.f32 %f568, %f468, %f568;
mul.ftz.f32 %f569, %f468, %f569;
mov.f32 %f581, %f80;
$L__BB0_30:
setp.ne.s32 %p54, %r7, 0;
mov.u32 %r265, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared;
add.s32 %r35, %r265, %r11;
mov.u32 %r266, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r36, %r266, %r11;
@%p54 bra $L__BB0_32;
mov.b32 %r267, -16777217;
st.shared.u32 [%r35], %r267;
mov.b32 %r268, 0;
st.shared.u32 [%r36], %r268;
$L__BB0_32:
bar.sync 0;
setp.ne.s32 %p55, %r9, 0;
@%p55 bra $L__BB0_34;
shl.b32 %r269, %r7, 2;
add.s32 %r271, %r265, %r269;
st.shared.f32 [%r271], %f581;
$L__BB0_34:
setp.ne.s32 %p56, %r9, 0;
cvt.u32.u64 %r272, %rd3;
bar.sync 0;
ld.shared.f32 %f469, [%r35];
mov.b32 %r273, %f469;
shfl.sync.bfly.b32	%r274|%p57, %r273, 16, 31, -1;
mov.b32 %f470, %r274;
max.ftz.f32 %f471, %f469, %f470;
mov.b32 %r275, %f471;
shfl.sync.bfly.b32	%r276|%p58, %r275, 8, 31, -1;
mov.b32 %f472, %r276;
max.ftz.f32 %f473, %f471, %f472;
mov.b32 %r277, %f473;
shfl.sync.bfly.b32	%r278|%p59, %r277, 4, 31, -1;
mov.b32 %f474, %r278;
max.ftz.f32 %f475, %f473, %f474;
mov.b32 %r279, %f475;
shfl.sync.bfly.b32	%r280|%p60, %r279, 2, 31, -1;
mov.b32 %f476, %r280;
max.ftz.f32 %f477, %f475, %f476;
mov.b32 %r281, %f477;
shfl.sync.bfly.b32	%r282|%p61, %r281, 1, 31, -1;
mov.b32 %f478, %r282;
max.ftz.f32 %f103, %f477, %f478;
sub.ftz.f32 %f479, %f581, %f103;
shl.b32 %r283, %r7, 7;
and.b32 %r284, %r11, 480;
add.s32 %r285, %r284, %r283;
mul.ftz.f32 %f480, %f479, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f481, %f480;
mul.ftz.f32 %f482, %f481, %f565;
mul.ftz.f32 %f483, %f481, %f564;
mul.ftz.f32 %f484, %f481, %f563;
mul.ftz.f32 %f485, %f481, %f562;
mul.ftz.f32 %f486, %f481, %f566;
mul.ftz.f32 %f487, %f481, %f567;
mul.ftz.f32 %f488, %f481, %f568;
mul.ftz.f32 %f489, %f481, %f569;
or.b32 %r286, %r285, %r272;
shl.b32 %r287, %r286, 3;
mov.u32 %r288, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r289, %r288, %r287;
st.shared.v4.f32 [%r289], {%f482, %f483, %f484, %f485};
st.shared.v4.f32 [%r289+16], {%f486, %f487, %f488, %f489};
mul.ftz.f32 %f490, %f571, %f481;
mov.b32 %r290, %f490;
shfl.sync.bfly.b32	%r291|%p62, %r290, 16, 31, -1;
mov.b32 %f491, %r291;
add.ftz.f32 %f492, %f490, %f491;
mov.b32 %r292, %f492;
shfl.sync.bfly.b32	%r293|%p63, %r292, 8, 31, -1;
mov.b32 %f493, %r293;
add.ftz.f32 %f494, %f492, %f493;
mov.b32 %r294, %f494;
shfl.sync.bfly.b32	%r295|%p64, %r294, 4, 31, -1;
mov.b32 %f495, %r295;
add.ftz.f32 %f496, %f494, %f495;
mov.b32 %r296, %f496;
shfl.sync.bfly.b32	%r297|%p65, %r296, 2, 31, -1;
mov.b32 %f497, %r297;
add.ftz.f32 %f498, %f496, %f497;
mov.b32 %r298, %f498;
shfl.sync.bfly.b32	%r299|%p66, %r298, 1, 31, -1;
mov.b32 %f499, %r299;
add.ftz.f32 %f584, %f498, %f499;
@%p56 bra $L__BB0_36;
shl.b32 %r300, %r7, 2;
mov.u32 %r301, _ZZ18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r302, %r301, %r300;
st.shared.f32 [%r302], %f584;
$L__BB0_36:
bar.sync 0;
setp.gt.u32 %p67, %r10, 63;
@%p67 bra $L__BB0_41;
ld.shared.f32 %f500, [%r36];
mov.b32 %r303, %f500;
shfl.sync.bfly.b32	%r304|%p68, %r303, 16, 31, -1;
mov.b32 %f501, %r304;
add.ftz.f32 %f502, %f500, %f501;
mov.b32 %r305, %f502;
shfl.sync.bfly.b32	%r306|%p69, %r305, 8, 31, -1;
mov.b32 %f503, %r306;
add.ftz.f32 %f504, %f502, %f503;
mov.b32 %r307, %f504;
shfl.sync.bfly.b32	%r308|%p70, %r307, 4, 31, -1;
mov.b32 %f505, %r308;
add.ftz.f32 %f506, %f504, %f505;
mov.b32 %r309, %f506;
shfl.sync.bfly.b32	%r310|%p71, %r309, 2, 31, -1;
mov.b32 %f507, %r310;
add.ftz.f32 %f508, %f506, %f507;
mov.b32 %r311, %f508;
shfl.sync.bfly.b32	%r312|%p72, %r311, 1, 31, -1;
mov.b32 %f509, %r312;
add.ftz.f32 %f584, %f508, %f509;
ld.shared.f32 %f510, [%r16];
add.ftz.f32 %f511, %f510, 0f00000000;
ld.shared.f32 %f512, [%r16+256];
add.ftz.f32 %f513, %f511, %f512;
ld.shared.f32 %f514, [%r16+512];
add.ftz.f32 %f515, %f513, %f514;
ld.shared.f32 %f516, [%r16+768];
add.ftz.f32 %f517, %f515, %f516;
ld.shared.f32 %f518, [%r16+1024];
add.ftz.f32 %f519, %f517, %f518;
ld.shared.f32 %f520, [%r16+1280];
add.ftz.f32 %f521, %f519, %f520;
ld.shared.f32 %f522, [%r16+1536];
add.ftz.f32 %f523, %f521, %f522;
ld.shared.f32 %f524, [%r16+1792];
add.ftz.f32 %f525, %f523, %f524;
ld.shared.f32 %f526, [%r16+2048];
add.ftz.f32 %f527, %f525, %f526;
ld.shared.f32 %f528, [%r16+2304];
add.ftz.f32 %f529, %f527, %f528;
ld.shared.f32 %f530, [%r16+2560];
add.ftz.f32 %f531, %f529, %f530;
ld.shared.f32 %f532, [%r16+2816];
add.ftz.f32 %f533, %f531, %f532;
ld.shared.f32 %f534, [%r16+3072];
add.ftz.f32 %f535, %f533, %f534;
ld.shared.f32 %f536, [%r16+3328];
add.ftz.f32 %f537, %f535, %f536;
ld.shared.f32 %f538, [%r16+3584];
add.ftz.f32 %f539, %f537, %f538;
ld.shared.f32 %f540, [%r16+3840];
add.ftz.f32 %f106, %f539, %f540;
mov.u32 %r37, %nctaid.y;
setp.ne.s32 %p73, %r37, 1;
mov.f32 %f583, %f106;
@%p73 bra $L__BB0_40;
setp.eq.ftz.f32 %p74, %f106, 0f00000000;
setp.eq.ftz.f32 %p75, %f584, 0f00000000;
and.pred %p76, %p74, %p75;
mov.f32 %f583, 0f00000000;
@%p76 bra $L__BB0_40;
div.approx.ftz.f32 %f583, %f106, %f584;
$L__BB0_40:
mad.lo.s32 %r313, %r3, %r1, %r2;
mad.lo.s32 %r314, %r313, %r40, %r4;
mad.lo.s32 %r315, %r314, %r37, %r14;
shl.b32 %r316, %r315, 6;
add.s32 %r317, %r316, %r10;
cvta.to.global.u64 %rd97, %rd27;
mul.wide.u32 %rd98, %r317, 4;
add.s64 %rd99, %rd97, %rd98;
st.global.f32 [%rd99], %f583;
$L__BB0_41:
mov.u32 %r38, %nctaid.y;
setp.eq.s32 %p77, %r38, 1;
setp.ne.s32 %p78, %r10, 0;
or.pred %p79, %p77, %p78;
@%p79 bra $L__BB0_43;
mad.lo.s32 %r318, %r3, %r1, %r2;
mad.lo.s32 %r319, %r318, %r40, %r4;
mad.lo.s32 %r320, %r319, %r38, %r14;
cvta.to.global.u64 %rd100, %rd28;
mul.wide.u32 %rd101, %r320, 8;
add.s64 %rd102, %rd100, %rd101;
st.global.v2.f32 [%rd102], {%f103, %f584};
$L__BB0_43:
ret;
}

.entry _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed(
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_6,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8,
.param .f32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9,
.param .f32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10,
.param .f32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11,
.param .f32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13,
.param .f32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_14,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_15,
.param .align 4 .b8 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16[12],
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_18,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_22,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_25,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27,
.param .u64 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30,
.param .u64 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_32,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34,
.param .u32 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35,
.param .u64 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36,
.param .u64 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37,
.param .align 8 .b8 _Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_38[40]
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<79>;
.reg .b16 %rs<9>;
.reg .b32 %r<449>;
.reg .b32 %f<927>;
.reg .b64 %rd<128>;
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ[8192];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared[128];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared[128];
ld.param.u64 %rd21, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0];
ld.param.u32 %r1, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16+8];
ld.param.u64 %rd22, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1];
ld.param.u64 %rd23, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2];
ld.param.u64 %rd24, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3];
ld.param.u64 %rd25, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4];
ld.param.u64 %rd26, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5];
ld.param.u64 %rd27, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7];
ld.param.u64 %rd28, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8];
ld.param.f32 %f157, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9];
ld.param.f32 %f158, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10];
ld.param.f32 %f159, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11];
ld.param.f32 %f160, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12];
ld.param.u32 %r38, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13];
ld.param.u32 %r39, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17];
ld.param.u32 %r48, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19];
ld.param.u32 %r49, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20];
ld.param.u32 %r50, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21];
ld.param.u32 %r447, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23];
)PTX"
R"PTX(ld.param.u32 %r51, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24];
ld.param.u32 %r41, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26];
ld.param.u32 %r42, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27];
ld.param.u64 %rd29, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28];
ld.param.u32 %r43, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29];
ld.param.u32 %r44, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30];
ld.param.u64 %rd30, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31];
ld.param.u32 %r45, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33];
ld.param.u32 %r46, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34];
ld.param.u32 %r47, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35];
ld.param.u64 %rd31, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36];
ld.param.u64 %rd32, [_Z18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37];
griddepcontrol.launch_dependents;
mov.u32 %r2, %ctaid.x;
mov.u32 %r52, %ctaid.z;
div.u32 %r3, %r52, %r39;
mul.lo.s32 %r53, %r3, %r39;
sub.s32 %r4, %r52, %r53;
div.s32 %r5, %r39, %r51;
mul.lo.s32 %r54, %r48, %r2;
mad.lo.s32 %r55, %r3, %r50, %r54;
mad.lo.s32 %r6, %r4, %r49, %r55;
setp.eq.s64 %p1, %rd24, 0;
mov.b64 %rd124, 0;
@%p1 bra $L__BB14_2;
cvta.to.global.u64 %rd34, %rd24;
rem.s32 %r56, %r3, %r46;
cvt.u64.u32 %rd35, %r56;
rem.s32 %r57, %r4, %r45;
cvt.s64.s32 %rd36, %r57;
mul.lo.s32 %r58, %r47, %r2;
cvt.s64.s32 %rd37, %r58;
mad.lo.s64 %rd38, %rd32, %rd35, %rd37;
mad.lo.s64 %rd39, %rd31, %rd36, %rd38;
shl.b64 %rd40, %rd39, 1;
add.s64 %rd124, %rd34, %rd40;
$L__BB14_2:
setp.le.ftz.f32 %p2, %f158, 0f00000000;
mov.f32 %f861, 0f3F800000;
@%p2 bra $L__BB14_4;
setp.lt.u32 %p3, %r4, %r38;
selp.f32 %f162, %f159, %f160, %p3;
sub.s32 %r59, %r4, %r38;
shl.b32 %r60, %r59, 1;
selp.b32 %r61, %r4, %r60, %p3;
add.s32 %r62, %r61, 1;
cvt.rn.f32.s32 %f163, %r62;
lg2.approx.ftz.f32 %f164, %f162;
mul.ftz.f32 %f165, %f164, %f163;
ex2.approx.ftz.f32 %f861, %f165;
$L__BB14_4:
mov.u32 %r7, %tid.y;
shl.b32 %r8, %r7, 5;
mov.u32 %r9, %tid.x;
add.s32 %r10, %r8, %r9;
griddepcontrol.wait;
shl.b32 %r63, %r9, 2;
and.b32 %r64, %r63, 28;
cvt.u64.u32 %rd3, %r64;
cvt.s64.s32 %rd41, %r6;
add.s64 %rd42, %rd41, %rd3;
cvta.to.global.u64 %rd43, %rd21;
shl.b64 %rd44, %rd42, 3;
add.s64 %rd45, %rd43, %rd44;
ld.global.v4.f32 {%f166, %f167, %f168, %f169}, [%rd45];
ld.global.v4.f32 {%f170, %f171, %f172, %f173}, [%rd45+16];
ld.global.v4.f32 {%f174, %f175, %f176, %f177}, [%rd45+256];
ld.global.v4.f32 {%f178, %f179, %f180, %f181}, [%rd45+272];
mul.ftz.f32 %f3, %f157, %f166;
mul.ftz.f32 %f4, %f157, %f167;
mul.ftz.f32 %f5, %f157, %f168;
mul.ftz.f32 %f6, %f157, %f169;
mul.ftz.f32 %f7, %f157, %f170;
mul.ftz.f32 %f8, %f157, %f171;
mul.ftz.f32 %f9, %f157, %f172;
mul.ftz.f32 %f10, %f157, %f173;
mul.ftz.f32 %f11, %f157, %f174;
mul.ftz.f32 %f12, %f157, %f175;
mul.ftz.f32 %f13, %f157, %f176;
mul.ftz.f32 %f14, %f157, %f177;
mul.ftz.f32 %f15, %f157, %f178;
mul.ftz.f32 %f16, %f157, %f179;
mul.ftz.f32 %f17, %f157, %f180;
mul.ftz.f32 %f18, %f157, %f181;
setp.eq.s64 %p4, %rd26, 0;
@%p4 bra $L__BB14_6;
mov.u32 %r65, %nctaid.x;
mad.lo.s32 %r66, %r3, %r65, %r2;
cvta.to.global.u64 %rd46, %rd26;
mul.wide.u32 %rd47, %r66, 4;
add.s64 %rd48, %rd46, %rd47;
ld.global.u32 %r447, [%rd48];
$L__BB14_6:
cvt.u64.u32 %rd49, %r3;
div.s32 %r67, %r4, %r5;
mov.u32 %r13, %ctaid.y;
shl.b32 %r448, %r13, 7;
mul.lo.s32 %r68, %r41, %r448;
cvt.u64.u32 %rd50, %r68;
mad.lo.s64 %rd51, %rd29, %rd49, %rd50;
mul.lo.s32 %r69, %r67, %r42;
cvt.s64.s32 %rd52, %r69;
add.s64 %rd53, %rd51, %rd52;
cvta.to.global.u64 %rd54, %rd22;
add.s64 %rd127, %rd54, %rd53;
mul.lo.s32 %r70, %r43, %r448;
cvt.u64.u32 %rd55, %r70;
mad.lo.s64 %rd56, %rd30, %rd49, %rd55;
mul.lo.s32 %r71, %r67, %r44;
cvt.s64.s32 %rd57, %r71;
add.s64 %rd58, %rd56, %rd57;
cvta.to.global.u64 %rd59, %rd23;
add.s64 %rd126, %rd59, %rd58;
setp.ge.s32 %p5, %r448, %r447;
shl.b32 %r72, %r10, 2;
mov.u32 %r73, _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r15, %r73, %r72;
mov.f32 %f924, 0fFEFFFFFF;
mov.f32 %f889, 0f00000000;
mov.f32 %f890, %f889;
mov.f32 %f891, %f889;
mov.f32 %f892, %f889;
mov.f32 %f893, %f889;
mov.f32 %f894, %f889;
mov.f32 %f895, %f889;
mov.f32 %f896, %f889;
mov.f32 %f897, %f889;
mov.f32 %f898, %f889;
mov.f32 %f899, %f889;
mov.f32 %f900, %f889;
mov.f32 %f901, %f889;
mov.f32 %f902, %f889;
mov.f32 %f903, %f889;
mov.f32 %f904, %f889;
mov.f32 %f906, %f889;
@%p5 bra $L__BB14_25;
and.b32 %r74, %r9, 120;
add.s32 %r16, %r8, %r74;
and.b32 %r17, %r9, 7;
shr.u32 %r75, %r9, 3;
add.s32 %r76, %r75, %r8;
shl.b32 %r77, %r9, 3;
and.b32 %r18, %r77, 56;
mov.u32 %r78, %nctaid.y;
shl.b32 %r19, %r78, 7;
mul.lo.s32 %r20, %r41, %r19;
mul.lo.s32 %r21, %r43, %r19;
mul.lo.s32 %r22, %r16, %r41;
mul.lo.s32 %r23, %r76, %r43;
shl.b32 %r79, %r76, 2;
add.s32 %r24, %r73, %r79;
shl.b32 %r81, %r43, 2;
add.s32 %r25, %r23, %r81;
shl.b32 %r82, %r43, 3;
add.s32 %r26, %r82, %r23;
add.s32 %r27, %r26, %r81;
shl.b32 %r83, %r43, 4;
add.s32 %r28, %r83, %r23;
add.s32 %r29, %r28, %r81;
add.s32 %r30, %r82, %r28;
add.s32 %r31, %r30, %r81;
mul.wide.u32 %rd60, %r448, 2;
add.s64 %rd125, %rd124, %rd60;
mov.f32 %f880, 0fFEFFFFFF;
mov.f32 %f889, 0f00000000;
cvt.s64.s32 %rd61, %r22;
shl.b64 %rd62, %rd3, 2;
$L__BB14_8:
setp.eq.s64 %p6, %rd24, 0;
add.s64 %rd10, %rd127, %rd61;
add.s64 %rd63, %rd10, %rd62;
ld.global.v4.u32 {%r85, %r87, %r89, %r91}, [%rd63];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f187, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f188, high;}
fma.rn.ftz.f32 %f203, %f187, %f3, 0f00000000;
fma.rn.ftz.f32 %f204, %f188, %f4, %f203;
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f189, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f190, high;}
fma.rn.ftz.f32 %f205, %f189, %f5, %f204;
fma.rn.ftz.f32 %f206, %f190, %f6, %f205;
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f191, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f192, high;}
fma.rn.ftz.f32 %f207, %f191, %f7, %f206;
fma.rn.ftz.f32 %f208, %f192, %f8, %f207;
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f193, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f194, high;}
fma.rn.ftz.f32 %f209, %f193, %f9, %f208;
fma.rn.ftz.f32 %f210, %f194, %f10, %f209;
ld.global.v4.u32 {%r93, %r95, %r97, %r99}, [%rd63+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f195, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f196, high;}
fma.rn.ftz.f32 %f211, %f195, %f11, %f210;
fma.rn.ftz.f32 %f212, %f196, %f12, %f211;
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f197, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f198, high;}
fma.rn.ftz.f32 %f213, %f197, %f13, %f212;
fma.rn.ftz.f32 %f214, %f198, %f14, %f213;
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f199, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f200, high;}
fma.rn.ftz.f32 %f215, %f199, %f15, %f214;
fma.rn.ftz.f32 %f216, %f200, %f16, %f215;
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f201, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f202, high;}
fma.rn.ftz.f32 %f217, %f201, %f17, %f216;
fma.rn.ftz.f32 %f218, %f202, %f18, %f217;
mov.b32 %r100, %f218;
shfl.sync.bfly.b32	%r101|%p7, %r100, 4, 6175, -1;
mov.b32 %f219, %r101;
add.ftz.f32 %f220, %f218, %f219;
mov.b32 %r102, %f220;
shfl.sync.bfly.b32	%r103|%p8, %r102, 2, 6175, -1;
mov.b32 %f221, %r103;
add.ftz.f32 %f222, %f220, %f221;
mov.b32 %r104, %f222;
shfl.sync.bfly.b32	%r105|%p9, %r104, 1, 6175, -1;
mov.b32 %f223, %r105;
add.ftz.f32 %f881, %f222, %f223;
mul.wide.u32 %rd64, %r16, 2;
add.s64 %rd11, %rd125, %rd64;
@%p6 bra $L__BB14_10;
ld.global.u16 %rs1, [%rd11];
{ cvt.f32.f16 %f224, %rs1;}
fma.rn.ftz.f32 %f881, %f861, %f224, %f881;
$L__BB14_10:
setp.eq.s64 %p10, %rd24, 0;
cvt.s64.s32 %rd65, %r41;
add.s64 %rd12, %rd10, %rd65;
add.s64 %rd67, %rd12, %rd62;
ld.global.v4.u32 {%r107, %r109, %r111, %r113}, [%rd67];
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f225, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f226, high;}
fma.rn.ftz.f32 %f241, %f225, %f3, 0f00000000;
fma.rn.ftz.f32 %f242, %f226, %f4, %f241;
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f227, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f228, high;}
fma.rn.ftz.f32 %f243, %f227, %f5, %f242;
fma.rn.ftz.f32 %f244, %f228, %f6, %f243;
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f229, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f230, high;}
fma.rn.ftz.f32 %f245, %f229, %f7, %f244;
fma.rn.ftz.f32 %f246, %f230, %f8, %f245;
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f231, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f232, high;}
fma.rn.ftz.f32 %f247, %f231, %f9, %f246;
fma.rn.ftz.f32 %f248, %f232, %f10, %f247;
ld.global.v4.u32 {%r115, %r117, %r119, %r121}, [%rd67+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f233, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f234, high;}
fma.rn.ftz.f32 %f249, %f233, %f11, %f248;
fma.rn.ftz.f32 %f250, %f234, %f12, %f249;
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f235, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r117;
cvt.f32.f16 %f236, high;}
fma.rn.ftz.f32 %f251, %f235, %f13, %f250;
fma.rn.ftz.f32 %f252, %f236, %f14, %f251;
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f237, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r119;
cvt.f32.f16 %f238, high;}
fma.rn.ftz.f32 %f253, %f237, %f15, %f252;
fma.rn.ftz.f32 %f254, %f238, %f16, %f253;
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f239, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r121;
cvt.f32.f16 %f240, high;}
fma.rn.ftz.f32 %f255, %f239, %f17, %f254;
fma.rn.ftz.f32 %f256, %f240, %f18, %f255;
mov.b32 %r122, %f256;
shfl.sync.bfly.b32	%r123|%p11, %r122, 4, 6175, -1;
mov.b32 %f257, %r123;
add.ftz.f32 %f258, %f256, %f257;
mov.b32 %r124, %f258;
shfl.sync.bfly.b32	%r125|%p12, %r124, 2, 6175, -1;
mov.b32 %f259, %r125;
add.ftz.f32 %f260, %f258, %f259;
mov.b32 %r126, %f260;
shfl.sync.bfly.b32	%r127|%p13, %r126, 1, 6175, -1;
mov.b32 %f261, %r127;
add.ftz.f32 %f882, %f260, %f261;
@%p10 bra $L__BB14_12;
ld.global.u16 %rs2, [%rd11+2];
{ cvt.f32.f16 %f262, %rs2;}
fma.rn.ftz.f32 %f882, %f861, %f262, %f882;
$L__BB14_12:
setp.eq.s32 %p14, %r17, 1;
setp.eq.s64 %p15, %rd24, 0;
add.ftz.f32 %f279, %f882, 0f40051340;
add.ftz.f32 %f280, %f881, 0f40051340;
max.ftz.f32 %f281, %f880, %f280;
max.ftz.f32 %f44, %f281, %f279;
setp.eq.s32 %p16, %r17, 0;
selp.f32 %f282, %f881, %f878, %p16;
selp.f32 %f45, %f882, %f282, %p14;
add.s64 %rd13, %rd12, %rd65;
add.s64 %rd70, %rd13, %rd62;
ld.global.v4.u32 {%r129, %r131, %r133, %r135}, [%rd70];
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f263, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f264, high;}
fma.rn.ftz.f32 %f283, %f263, %f3, 0f00000000;
fma.rn.ftz.f32 %f284, %f264, %f4, %f283;
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f265, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f266, high;}
fma.rn.ftz.f32 %f285, %f265, %f5, %f284;
fma.rn.ftz.f32 %f286, %f266, %f6, %f285;
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f267, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f268, high;}
fma.rn.ftz.f32 %f287, %f267, %f7, %f286;
fma.rn.ftz.f32 %f288, %f268, %f8, %f287;
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f269, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f270, high;}
fma.rn.ftz.f32 %f289, %f269, %f9, %f288;
fma.rn.ftz.f32 %f290, %f270, %f10, %f289;
ld.global.v4.u32 {%r137, %r139, %r141, %r143}, [%rd70+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f271, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f272, high;}
fma.rn.ftz.f32 %f291, %f271, %f11, %f290;
fma.rn.ftz.f32 %f292, %f272, %f12, %f291;
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f273, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f274, high;}
fma.rn.ftz.f32 %f293, %f273, %f13, %f292;
fma.rn.ftz.f32 %f294, %f274, %f14, %f293;
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f275, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f276, high;}
fma.rn.ftz.f32 %f295, %f275, %f15, %f294;
fma.rn.ftz.f32 %f296, %f276, %f16, %f295;
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f277, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f278, high;}
fma.rn.ftz.f32 %f297, %f277, %f17, %f296;
fma.rn.ftz.f32 %f298, %f278, %f18, %f297;
mov.b32 %r144, %f298;
shfl.sync.bfly.b32	%r145|%p17, %r144, 4, 6175, -1;
mov.b32 %f299, %r145;
add.ftz.f32 %f300, %f298, %f299;
mov.b32 %r146, %f300;
shfl.sync.bfly.b32	%r147|%p18, %r146, 2, 6175, -1;
mov.b32 %f301, %r147;
add.ftz.f32 %f302, %f300, %f301;
mov.b32 %r148, %f302;
shfl.sync.bfly.b32	%r149|%p19, %r148, 1, 6175, -1;
mov.b32 %f303, %r149;
add.ftz.f32 %f883, %f302, %f303;
@%p15 bra $L__BB14_14;
ld.global.u16 %rs3, [%rd11+4];
{ cvt.f32.f16 %f304, %rs3;}
fma.rn.ftz.f32 %f883, %f861, %f304, %f883;
$L__BB14_14:
setp.eq.s32 %p20, %r17, 2;
setp.eq.s64 %p21, %rd24, 0;
add.ftz.f32 %f321, %f883, 0f40051340;
max.ftz.f32 %f49, %f44, %f321;
selp.f32 %f50, %f883, %f45, %p20;
add.s64 %rd14, %rd13, %rd65;
add.s64 %rd73, %rd14, %rd62;
ld.global.v4.u32 {%r151, %r153, %r155, %r157}, [%rd73];
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f305, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f306, high;}
fma.rn.ftz.f32 %f322, %f305, %f3, 0f00000000;
fma.rn.ftz.f32 %f323, %f306, %f4, %f322;
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f307, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f308, high;}
fma.rn.ftz.f32 %f324, %f307, %f5, %f323;
fma.rn.ftz.f32 %f325, %f308, %f6, %f324;
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f309, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r155;
cvt.f32.f16 %f310, high;}
fma.rn.ftz.f32 %f326, %f309, %f7, %f325;
fma.rn.ftz.f32 %f327, %f310, %f8, %f326;
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f311, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r157;
cvt.f32.f16 %f312, high;}
fma.rn.ftz.f32 %f328, %f311, %f9, %f327;
fma.rn.ftz.f32 %f329, %f312, %f10, %f328;
ld.global.v4.u32 {%r159, %r161, %r163, %r165}, [%rd73+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f313, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r159;
cvt.f32.f16 %f314, high;}
fma.rn.ftz.f32 %f330, %f313, %f11, %f329;
fma.rn.ftz.f32 %f331, %f314, %f12, %f330;
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f315, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f316, high;}
fma.rn.ftz.f32 %f332, %f315, %f13, %f331;
fma.rn.ftz.f32 %f333, %f316, %f14, %f332;
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f317, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f318, high;}
fma.rn.ftz.f32 %f334, %f317, %f15, %f333;
fma.rn.ftz.f32 %f335, %f318, %f16, %f334;
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f319, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f320, high;}
fma.rn.ftz.f32 %f336, %f319, %f17, %f335;
fma.rn.ftz.f32 %f337, %f320, %f18, %f336;
mov.b32 %r166, %f337;
shfl.sync.bfly.b32	%r167|%p22, %r166, 4, 6175, -1;
mov.b32 %f338, %r167;
add.ftz.f32 %f339, %f337, %f338;
mov.b32 %r168, %f339;
shfl.sync.bfly.b32	%r169|%p23, %r168, 2, 6175, -1;
mov.b32 %f340, %r169;
add.ftz.f32 %f341, %f339, %f340;
mov.b32 %r170, %f341;
shfl.sync.bfly.b32	%r171|%p24, %r170, 1, 6175, -1;
mov.b32 %f342, %r171;
add.ftz.f32 %f884, %f341, %f342;
@%p21 bra $L__BB14_16;
ld.global.u16 %rs4, [%rd11+6];
{ cvt.f32.f16 %f343, %rs4;}
fma.rn.ftz.f32 %f884, %f861, %f343, %f884;
$L__BB14_16:
setp.eq.s32 %p25, %r17, 3;
setp.eq.s64 %p26, %rd24, 0;
add.ftz.f32 %f360, %f884, 0f40051340;
max.ftz.f32 %f54, %f49, %f360;
selp.f32 %f55, %f884, %f50, %p25;
add.s64 %rd15, %rd14, %rd65;
add.s64 %rd76, %rd15, %rd62;
ld.global.v4.u32 {%r173, %r175, %r177, %r179}, [%rd76];
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f344, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f345, high;}
fma.rn.ftz.f32 %f361, %f344, %f3, 0f00000000;
fma.rn.ftz.f32 %f362, %f345, %f4, %f361;
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f346, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f347, high;}
fma.rn.ftz.f32 %f363, %f346, %f5, %f362;
fma.rn.ftz.f32 %f364, %f347, %f6, %f363;
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f348, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f349, high;}
fma.rn.ftz.f32 %f365, %f348, %f7, %f364;
fma.rn.ftz.f32 %f366, %f349, %f8, %f365;
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f350, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f351, high;}
fma.rn.ftz.f32 %f367, %f350, %f9, %f366;
fma.rn.ftz.f32 %f368, %f351, %f10, %f367;
ld.global.v4.u32 {%r181, %r183, %r185, %r187}, [%rd76+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f352, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f353, high;}
fma.rn.ftz.f32 %f369, %f352, %f11, %f368;
fma.rn.ftz.f32 %f370, %f353, %f12, %f369;
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f354, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f355, high;}
fma.rn.ftz.f32 %f371, %f354, %f13, %f370;
fma.rn.ftz.f32 %f372, %f355, %f14, %f371;
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f356, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f357, high;}
fma.rn.ftz.f32 %f373, %f356, %f15, %f372;
fma.rn.ftz.f32 %f374, %f357, %f16, %f373;
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f358, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f359, high;}
fma.rn.ftz.f32 %f375, %f358, %f17, %f374;
fma.rn.ftz.f32 %f376, %f359, %f18, %f375;
mov.b32 %r188, %f376;
shfl.sync.bfly.b32	%r189|%p27, %r188, 4, 6175, -1;
mov.b32 %f377, %r189;
add.ftz.f32 %f378, %f376, %f377;
mov.b32 %r190, %f378;
shfl.sync.bfly.b32	%r191|%p28, %r190, 2, 6175, -1;
mov.b32 %f379, %r191;
add.ftz.f32 %f380, %f378, %f379;
mov.b32 %r192, %f380;
shfl.sync.bfly.b32	%r193|%p29, %r192, 1, 6175, -1;
mov.b32 %f381, %r193;
add.ftz.f32 %f885, %f380, %f381;
@%p26 bra $L__BB14_18;
ld.global.u16 %rs5, [%rd11+8];
{ cvt.f32.f16 %f382, %rs5;}
fma.rn.ftz.f32 %f885, %f861, %f382, %f885;
$L__BB14_18:
setp.eq.s32 %p30, %r17, 4;
setp.eq.s64 %p31, %rd24, 0;
add.ftz.f32 %f399, %f885, 0f40051340;
max.ftz.f32 %f59, %f54, %f399;
selp.f32 %f60, %f885, %f55, %p30;
add.s64 %rd16, %rd15, %rd65;
add.s64 %rd79, %rd16, %rd62;
ld.global.v4.u32 {%r195, %r197, %r199, %r201}, [%rd79];
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f383, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r195;
cvt.f32.f16 %f384, high;}
fma.rn.ftz.f32 %f400, %f383, %f3, 0f00000000;
fma.rn.ftz.f32 %f401, %f384, %f4, %f400;
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f385, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r197;
cvt.f32.f16 %f386, high;}
fma.rn.ftz.f32 %f402, %f385, %f5, %f401;
fma.rn.ftz.f32 %f403, %f386, %f6, %f402;
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f387, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f388, high;}
fma.rn.ftz.f32 %f404, %f387, %f7, %f403;
fma.rn.ftz.f32 %f405, %f388, %f8, %f404;
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f389, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f390, high;}
fma.rn.ftz.f32 %f406, %f389, %f9, %f405;
fma.rn.ftz.f32 %f407, %f390, %f10, %f406;
ld.global.v4.u32 {%r203, %r205, %r207, %r209}, [%rd79+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f391, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f392, high;}
fma.rn.ftz.f32 %f408, %f391, %f11, %f407;
fma.rn.ftz.f32 %f409, %f392, %f12, %f408;
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f393, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f394, high;}
fma.rn.ftz.f32 %f410, %f393, %f13, %f409;
fma.rn.ftz.f32 %f411, %f394, %f14, %f410;
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f395, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f396, high;}
fma.rn.ftz.f32 %f412, %f395, %f15, %f411;
fma.rn.ftz.f32 %f413, %f396, %f16, %f412;
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f397, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f398, high;}
fma.rn.ftz.f32 %f414, %f397, %f17, %f413;
fma.rn.ftz.f32 %f415, %f398, %f18, %f414;
mov.b32 %r210, %f415;
shfl.sync.bfly.b32	%r211|%p32, %r210, 4, 6175, -1;
mov.b32 %f416, %r211;
add.ftz.f32 %f417, %f415, %f416;
mov.b32 %r212, %f417;
shfl.sync.bfly.b32	%r213|%p33, %r212, 2, 6175, -1;
mov.b32 %f418, %r213;
add.ftz.f32 %f419, %f417, %f418;
mov.b32 %r214, %f419;
shfl.sync.bfly.b32	%r215|%p34, %r214, 1, 6175, -1;
mov.b32 %f420, %r215;
add.ftz.f32 %f886, %f419, %f420;
@%p31 bra $L__BB14_20;
ld.global.u16 %rs6, [%rd11+10];
{ cvt.f32.f16 %f421, %rs6;}
fma.rn.ftz.f32 %f886, %f861, %f421, %f886;
$L__BB14_20:
setp.eq.s32 %p35, %r17, 5;
setp.eq.s64 %p36, %rd24, 0;
add.ftz.f32 %f438, %f886, 0f40051340;
max.ftz.f32 %f64, %f59, %f438;
selp.f32 %f65, %f886, %f60, %p35;
add.s64 %rd17, %rd16, %rd65;
add.s64 %rd82, %rd17, %rd62;
ld.global.v4.u32 {%r217, %r219, %r221, %r223}, [%rd82];
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f422, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f423, high;}
fma.rn.ftz.f32 %f439, %f422, %f3, 0f00000000;
fma.rn.ftz.f32 %f440, %f423, %f4, %f439;
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f424, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f425, high;}
fma.rn.ftz.f32 %f441, %f424, %f5, %f440;
fma.rn.ftz.f32 %f442, %f425, %f6, %f441;
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f426, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f427, high;}
fma.rn.ftz.f32 %f443, %f426, %f7, %f442;
fma.rn.ftz.f32 %f444, %f427, %f8, %f443;
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f428, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f429, high;}
fma.rn.ftz.f32 %f445, %f428, %f9, %f444;
fma.rn.ftz.f32 %f446, %f429, %f10, %f445;
ld.global.v4.u32 {%r225, %r227, %r229, %r231}, [%rd82+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f430, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f431, high;}
fma.rn.ftz.f32 %f447, %f430, %f11, %f446;
fma.rn.ftz.f32 %f448, %f431, %f12, %f447;
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f432, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f433, high;}
fma.rn.ftz.f32 %f449, %f432, %f13, %f448;
fma.rn.ftz.f32 %f450, %f433, %f14, %f449;
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f434, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f435, high;}
fma.rn.ftz.f32 %f451, %f434, %f15, %f450;
fma.rn.ftz.f32 %f452, %f435, %f16, %f451;
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f436, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r231;
cvt.f32.f16 %f437, high;}
fma.rn.ftz.f32 %f453, %f436, %f17, %f452;
fma.rn.ftz.f32 %f454, %f437, %f18, %f453;
mov.b32 %r232, %f454;
shfl.sync.bfly.b32	%r233|%p37, %r232, 4, 6175, -1;
mov.b32 %f455, %r233;
add.ftz.f32 %f456, %f454, %f455;
mov.b32 %r234, %f456;
shfl.sync.bfly.b32	%r235|%p38, %r234, 2, 6175, -1;
mov.b32 %f457, %r235;
add.ftz.f32 %f458, %f456, %f457;
mov.b32 %r236, %f458;
shfl.sync.bfly.b32	%r237|%p39, %r236, 1, 6175, -1;
mov.b32 %f459, %r237;
add.ftz.f32 %f887, %f458, %f459;
@%p36 bra $L__BB14_22;
ld.global.u16 %rs7, [%rd11+12];
{ cvt.f32.f16 %f460, %rs7;}
fma.rn.ftz.f32 %f887, %f861, %f460, %f887;
$L__BB14_22:
setp.eq.s32 %p40, %r17, 6;
setp.eq.s64 %p41, %rd24, 0;
add.ftz.f32 %f477, %f887, 0f40051340;
max.ftz.f32 %f69, %f64, %f477;
selp.f32 %f70, %f887, %f65, %p40;
add.s64 %rd84, %rd17, %rd65;
add.s64 %rd86, %rd84, %rd62;
ld.global.v4.u32 {%r239, %r241, %r243, %r245}, [%rd86];
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f461, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f462, high;}
fma.rn.ftz.f32 %f478, %f461, %f3, 0f00000000;
fma.rn.ftz.f32 %f479, %f462, %f4, %f478;
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f463, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f464, high;}
fma.rn.ftz.f32 %f480, %f463, %f5, %f479;
fma.rn.ftz.f32 %f481, %f464, %f6, %f480;
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f465, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f466, high;}
fma.rn.ftz.f32 %f482, %f465, %f7, %f481;
fma.rn.ftz.f32 %f483, %f466, %f8, %f482;
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f467, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f468, high;}
fma.rn.ftz.f32 %f484, %f467, %f9, %f483;
fma.rn.ftz.f32 %f485, %f468, %f10, %f484;
ld.global.v4.u32 {%r247, %r249, %r251, %r253}, [%rd86+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f469, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f470, high;}
fma.rn.ftz.f32 %f486, %f469, %f11, %f485;
fma.rn.ftz.f32 %f487, %f470, %f12, %f486;
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f471, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f472, high;}
fma.rn.ftz.f32 %f488, %f471, %f13, %f487;
fma.rn.ftz.f32 %f489, %f472, %f14, %f488;
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f473, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f474, high;}
fma.rn.ftz.f32 %f490, %f473, %f15, %f489;
fma.rn.ftz.f32 %f491, %f474, %f16, %f490;
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f475, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f476, high;}
fma.rn.ftz.f32 %f492, %f475, %f17, %f491;
fma.rn.ftz.f32 %f493, %f476, %f18, %f492;
mov.b32 %r254, %f493;
shfl.sync.bfly.b32	%r255|%p42, %r254, 4, 6175, -1;
mov.b32 %f494, %r255;
add.ftz.f32 %f495, %f493, %f494;
mov.b32 %r256, %f495;
shfl.sync.bfly.b32	%r257|%p43, %r256, 2, 6175, -1;
mov.b32 %f496, %r257;
add.ftz.f32 %f497, %f495, %f496;
mov.b32 %r258, %f497;
shfl.sync.bfly.b32	%r259|%p44, %r258, 1, 6175, -1;
mov.b32 %f498, %r259;
add.ftz.f32 %f888, %f497, %f498;
@%p41 bra $L__BB14_24;
ld.global.u16 %rs8, [%rd11+14];
{ cvt.f32.f16 %f499, %rs8;}
fma.rn.ftz.f32 %f888, %f861, %f499, %f888;
$L__BB14_24:
cvt.s64.s32 %rd87, %r31;
cvt.s64.s32 %rd88, %r30;
cvt.s64.s32 %rd89, %r29;
cvt.s64.s32 %rd90, %r28;
cvt.s64.s32 %rd91, %r27;
cvt.s64.s32 %rd92, %r26;
cvt.s64.s32 %rd93, %r25;
cvt.s64.s32 %rd94, %r23;
setp.eq.s32 %p45, %r17, 7;
cvt.u64.u32 %rd95, %r21;
cvt.u64.u32 %rd96, %r20;
add.ftz.f32 %f628, %f888, 0f40051340;
max.ftz.f32 %f629, %f69, %f628;
selp.f32 %f630, %f888, %f70, %p45;
mov.b32 %r388, %f629;
shfl.sync.bfly.b32	%r389|%p46, %r388, 8, 31, -1;
mov.b32 %f631, %r389;
max.ftz.f32 %f632, %f629, %f631;
mov.b32 %r390, %f632;
shfl.sync.bfly.b32	%r391|%p47, %r390, 16, 31, -1;
mov.b32 %f633, %r391;
max.ftz.f32 %f924, %f632, %f633;
sub.ftz.f32 %f634, %f880, %f924;
mul.ftz.f32 %f635, %f634, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f636, %f635;
sub.ftz.f32 %f637, %f630, %f924;
mul.ftz.f32 %f638, %f637, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f878, %f638;
fma.rn.ftz.f32 %f906, %f906, %f636, %f878;
st.shared.f32 [%r15], %f878;
bar.warp.sync -1;
add.s64 %rd97, %rd126, %rd94;
ld.shared.f32 %f639, [%r24];
mul.wide.u32 %rd98, %r18, 2;
add.s64 %rd99, %rd97, %rd98;
ld.global.v4.u32 {%r261, %r263, %r265, %r267}, [%rd99];
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f500, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f501, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f502, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f503, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f504, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f505, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f506, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f507, high;}
mul.ftz.f32 %f640, %f639, %f500;
fma.rn.ftz.f32 %f641, %f636, %f900, %f640;
mul.ftz.f32 %f642, %f639, %f501;
fma.rn.ftz.f32 %f643, %f636, %f899, %f642;
mul.ftz.f32 %f644, %f639, %f502;
fma.rn.ftz.f32 %f645, %f636, %f898, %f644;
mul.ftz.f32 %f646, %f639, %f503;
fma.rn.ftz.f32 %f647, %f636, %f897, %f646;
mul.ftz.f32 %f648, %f639, %f504;
fma.rn.ftz.f32 %f649, %f636, %f896, %f648;
mul.ftz.f32 %f650, %f639, %f505;
fma.rn.ftz.f32 %f651, %f636, %f895, %f650;
mul.ftz.f32 %f652, %f639, %f506;
fma.rn.ftz.f32 %f653, %f636, %f894, %f652;
mul.ftz.f32 %f654, %f639, %f507;
fma.rn.ftz.f32 %f655, %f636, %f893, %f654;
ld.global.v4.u32 {%r269, %r271, %r273, %r275}, [%rd99+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r269;
cvt.f32.f16 %f508, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r269;
cvt.f32.f16 %f509, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r271;
cvt.f32.f16 %f510, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r271;
cvt.f32.f16 %f511, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r273;
cvt.f32.f16 %f512, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r273;
cvt.f32.f16 %f513, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f514, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f515, high;}
mul.ftz.f32 %f656, %f639, %f508;
fma.rn.ftz.f32 %f657, %f636, %f892, %f656;
mul.ftz.f32 %f658, %f639, %f509;
fma.rn.ftz.f32 %f659, %f636, %f891, %f658;
mul.ftz.f32 %f660, %f639, %f510;
fma.rn.ftz.f32 %f661, %f636, %f890, %f660;
mul.ftz.f32 %f662, %f639, %f511;
fma.rn.ftz.f32 %f663, %f636, %f889, %f662;
mul.ftz.f32 %f664, %f639, %f512;
fma.rn.ftz.f32 %f665, %f636, %f901, %f664;
mul.ftz.f32 %f666, %f639, %f513;
fma.rn.ftz.f32 %f667, %f636, %f902, %f666;
mul.ftz.f32 %f668, %f639, %f514;
fma.rn.ftz.f32 %f669, %f636, %f903, %f668;
mul.ftz.f32 %f670, %f639, %f515;
fma.rn.ftz.f32 %f671, %f636, %f904, %f670;
add.s64 %rd100, %rd126, %rd93;
ld.shared.f32 %f672, [%r24+16];
add.s64 %rd101, %rd100, %rd98;
ld.global.v4.u32 {%r277, %r279, %r281, %r283}, [%rd101];
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f516, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f517, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r279;
cvt.f32.f16 %f518, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r279;
cvt.f32.f16 %f519, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r281;
cvt.f32.f16 %f520, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r281;
cvt.f32.f16 %f521, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f522, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f523, high;}
fma.rn.ftz.f32 %f673, %f672, %f516, %f641;
fma.rn.ftz.f32 %f674, %f672, %f517, %f643;
fma.rn.ftz.f32 %f675, %f672, %f518, %f645;
fma.rn.ftz.f32 %f676, %f672, %f519, %f647;
fma.rn.ftz.f32 %f677, %f672, %f520, %f649;
fma.rn.ftz.f32 %f678, %f672, %f521, %f651;
fma.rn.ftz.f32 %f679, %f672, %f522, %f653;
fma.rn.ftz.f32 %f680, %f672, %f523, %f655;
ld.global.v4.u32 {%r285, %r287, %r289, %r291}, [%rd101+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f524, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f525, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f526, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f527, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f528, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f529, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f530, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f531, high;}
fma.rn.ftz.f32 %f681, %f672, %f524, %f657;
fma.rn.ftz.f32 %f682, %f672, %f525, %f659;
fma.rn.ftz.f32 %f683, %f672, %f526, %f661;
fma.rn.ftz.f32 %f684, %f672, %f527, %f663;
fma.rn.ftz.f32 %f685, %f672, %f528, %f665;
fma.rn.ftz.f32 %f686, %f672, %f529, %f667;
fma.rn.ftz.f32 %f687, %f672, %f530, %f669;
fma.rn.ftz.f32 %f688, %f672, %f531, %f671;
add.s64 %rd102, %rd126, %rd92;
ld.shared.f32 %f689, [%r24+32];
add.s64 %rd103, %rd102, %rd98;
ld.global.v4.u32 {%r293, %r295, %r297, %r299}, [%rd103];
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f532, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f533, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f534, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f535, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f536, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f537, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f538, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f539, high;}
fma.rn.ftz.f32 %f690, %f689, %f532, %f673;
fma.rn.ftz.f32 %f691, %f689, %f533, %f674;
fma.rn.ftz.f32 %f692, %f689, %f534, %f675;
fma.rn.ftz.f32 %f693, %f689, %f535, %f676;
fma.rn.ftz.f32 %f694, %f689, %f536, %f677;
fma.rn.ftz.f32 %f695, %f689, %f537, %f678;
fma.rn.ftz.f32 %f696, %f689, %f538, %f679;
fma.rn.ftz.f32 %f697, %f689, %f539, %f680;
ld.global.v4.u32 {%r301, %r303, %r305, %r307}, [%rd103+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f540, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f541, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f542, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f543, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r305;
cvt.f32.f16 %f544, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r305;
cvt.f32.f16 %f545, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r307;
cvt.f32.f16 %f546, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r307;
cvt.f32.f16 %f547, high;}
fma.rn.ftz.f32 %f698, %f689, %f540, %f681;
fma.rn.ftz.f32 %f699, %f689, %f541, %f682;
fma.rn.ftz.f32 %f700, %f689, %f542, %f683;
fma.rn.ftz.f32 %f701, %f689, %f543, %f684;
fma.rn.ftz.f32 %f702, %f689, %f544, %f685;
fma.rn.ftz.f32 %f703, %f689, %f545, %f686;
fma.rn.ftz.f32 %f704, %f689, %f546, %f687;
fma.rn.ftz.f32 %f705, %f689, %f547, %f688;
add.s64 %rd104, %rd126, %rd91;
ld.shared.f32 %f706, [%r24+48];
add.s64 %rd105, %rd104, %rd98;
ld.global.v4.u32 {%r309, %r311, %r313, %r315}, [%rd105];
{.reg .f16 low,high;
mov.b32 {low,high},%r309;
cvt.f32.f16 %f548, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r309;
cvt.f32.f16 %f549, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f550, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r311;
cvt.f32.f16 %f551, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f552, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f553, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f554, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f555, high;}
fma.rn.ftz.f32 %f707, %f706, %f548, %f690;
fma.rn.ftz.f32 %f708, %f706, %f549, %f691;
fma.rn.ftz.f32 %f709, %f706, %f550, %f692;
fma.rn.ftz.f32 %f710, %f706, %f551, %f693;
fma.rn.ftz.f32 %f711, %f706, %f552, %f694;
fma.rn.ftz.f32 %f712, %f706, %f553, %f695;
fma.rn.ftz.f32 %f713, %f706, %f554, %f696;
fma.rn.ftz.f32 %f714, %f706, %f555, %f697;
ld.global.v4.u32 {%r317, %r319, %r321, %r323}, [%rd105+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f556, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f557, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f558, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f559, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f560, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f561, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r323;
cvt.f32.f16 %f562, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r323;
cvt.f32.f16 %f563, high;}
fma.rn.ftz.f32 %f715, %f706, %f556, %f698;
fma.rn.ftz.f32 %f716, %f706, %f557, %f699;
fma.rn.ftz.f32 %f717, %f706, %f558, %f700;
fma.rn.ftz.f32 %f718, %f706, %f559, %f701;
fma.rn.ftz.f32 %f719, %f706, %f560, %f702;
fma.rn.ftz.f32 %f720, %f706, %f561, %f703;
fma.rn.ftz.f32 %f721, %f706, %f562, %f704;
fma.rn.ftz.f32 %f722, %f706, %f563, %f705;
add.s64 %rd106, %rd126, %rd90;
ld.shared.f32 %f723, [%r24+64];
add.s64 %rd107, %rd106, %rd98;
ld.global.v4.u32 {%r325, %r327, %r329, %r331}, [%rd107];
{.reg .f16 low,high;
mov.b32 {low,high},%r325;
cvt.f32.f16 %f564, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r325;
cvt.f32.f16 %f565, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r327;
cvt.f32.f16 %f566, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r327;
cvt.f32.f16 %f567, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f568, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f569, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f570, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f571, high;}
fma.rn.ftz.f32 %f724, %f723, %f564, %f707;
fma.rn.ftz.f32 %f725, %f723, %f565, %f708;
fma.rn.ftz.f32 %f726, %f723, %f566, %f709;
fma.rn.ftz.f32 %f727, %f723, %f567, %f710;
fma.rn.ftz.f32 %f728, %f723, %f568, %f711;
fma.rn.ftz.f32 %f729, %f723, %f569, %f712;
fma.rn.ftz.f32 %f730, %f723, %f570, %f713;
fma.rn.ftz.f32 %f731, %f723, %f571, %f714;
ld.global.v4.u32 {%r333, %r335, %r337, %r339}, [%rd107+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f572, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f573, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r335;
cvt.f32.f16 %f574, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r335;
cvt.f32.f16 %f575, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f576, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f577, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f578, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f579, high;}
fma.rn.ftz.f32 %f732, %f723, %f572, %f715;
fma.rn.ftz.f32 %f733, %f723, %f573, %f716;
fma.rn.ftz.f32 %f734, %f723, %f574, %f717;
fma.rn.ftz.f32 %f735, %f723, %f575, %f718;
fma.rn.ftz.f32 %f736, %f723, %f576, %f719;
fma.rn.ftz.f32 %f737, %f723, %f577, %f720;
fma.rn.ftz.f32 %f738, %f723, %f578, %f721;
fma.rn.ftz.f32 %f739, %f723, %f579, %f722;
add.s64 %rd108, %rd126, %rd89;
ld.shared.f32 %f740, [%r24+80];
add.s64 %rd109, %rd108, %rd98;
ld.global.v4.u32 {%r341, %r343, %r345, %r347}, [%rd109];
{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f580, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f581, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f582, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f583, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r345;
cvt.f32.f16 %f584, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r345;
cvt.f32.f16 %f585, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r347;
cvt.f32.f16 %f586, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r347;
cvt.f32.f16 %f587, high;}
fma.rn.ftz.f32 %f741, %f740, %f580, %f724;
fma.rn.ftz.f32 %f742, %f740, %f581, %f725;
fma.rn.ftz.f32 %f743, %f740, %f582, %f726;
fma.rn.ftz.f32 %f744, %f740, %f583, %f727;
fma.rn.ftz.f32 %f745, %f740, %f584, %f728;
fma.rn.ftz.f32 %f746, %f740, %f585, %f729;
fma.rn.ftz.f32 %f747, %f740, %f586, %f730;
fma.rn.ftz.f32 %f748, %f740, %f587, %f731;
ld.global.v4.u32 {%r349, %r351, %r353, %r355}, [%rd109+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r349;
cvt.f32.f16 %f588, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r349;
cvt.f32.f16 %f589, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f590, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f591, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f592, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f593, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f594, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f595, high;}
fma.rn.ftz.f32 %f749, %f740, %f588, %f732;
fma.rn.ftz.f32 %f750, %f740, %f589, %f733;
fma.rn.ftz.f32 %f751, %f740, %f590, %f734;
fma.rn.ftz.f32 %f752, %f740, %f591, %f735;
fma.rn.ftz.f32 %f753, %f740, %f592, %f736;
fma.rn.ftz.f32 %f754, %f740, %f593, %f737;
fma.rn.ftz.f32 %f755, %f740, %f594, %f738;
fma.rn.ftz.f32 %f756, %f740, %f595, %f739;
add.s64 %rd110, %rd126, %rd88;
ld.shared.f32 %f757, [%r24+96];
add.s64 %rd111, %rd110, %rd98;
ld.global.v4.u32 {%r357, %r359, %r361, %r363}, [%rd111];
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f596, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f597, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r359;
cvt.f32.f16 %f598, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r359;
cvt.f32.f16 %f599, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f600, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f601, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f602, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f603, high;}
fma.rn.ftz.f32 %f758, %f757, %f596, %f741;
fma.rn.ftz.f32 %f759, %f757, %f597, %f742;
fma.rn.ftz.f32 %f760, %f757, %f598, %f743;
fma.rn.ftz.f32 %f761, %f757, %f599, %f744;
fma.rn.ftz.f32 %f762, %f757, %f600, %f745;
fma.rn.ftz.f32 %f763, %f757, %f601, %f746;
fma.rn.ftz.f32 %f764, %f757, %f602, %f747;
fma.rn.ftz.f32 %f765, %f757, %f603, %f748;
ld.global.v4.u32 {%r365, %r367, %r369, %r371}, [%rd111+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f604, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f605, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f606, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f607, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f608, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f609, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f610, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f611, high;}
fma.rn.ftz.f32 %f766, %f757, %f604, %f749;
fma.rn.ftz.f32 %f767, %f757, %f605, %f750;
fma.rn.ftz.f32 %f768, %f757, %f606, %f751;
fma.rn.ftz.f32 %f769, %f757, %f607, %f752;
fma.rn.ftz.f32 %f770, %f757, %f608, %f753;
fma.rn.ftz.f32 %f771, %f757, %f609, %f754;
fma.rn.ftz.f32 %f772, %f757, %f610, %f755;
fma.rn.ftz.f32 %f773, %f757, %f611, %f756;
add.s64 %rd112, %rd126, %rd87;
ld.shared.f32 %f774, [%r24+112];
add.s64 %rd113, %rd112, %rd98;
ld.global.v4.u32 {%r373, %r375, %r377, %r379}, [%rd113];
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f612, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f613, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f614, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f615, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f616, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f617, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f618, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f619, high;}
fma.rn.ftz.f32 %f900, %f774, %f612, %f758;
fma.rn.ftz.f32 %f899, %f774, %f613, %f759;
fma.rn.ftz.f32 %f898, %f774, %f614, %f760;
fma.rn.ftz.f32 %f897, %f774, %f615, %f761;
fma.rn.ftz.f32 %f896, %f774, %f616, %f762;
fma.rn.ftz.f32 %f895, %f774, %f617, %f763;
fma.rn.ftz.f32 %f894, %f774, %f618, %f764;
fma.rn.ftz.f32 %f893, %f774, %f619, %f765;
ld.global.v4.u32 {%r381, %r383, %r385, %r387}, [%rd113+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f620, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f621, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f622, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r383;
cvt.f32.f16 %f623, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f624, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r385;
cvt.f32.f16 %f625, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r387;
cvt.f32.f16 %f626, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r387;
cvt.f32.f16 %f627, high;}
fma.rn.ftz.f32 %f892, %f774, %f620, %f766;
fma.rn.ftz.f32 %f891, %f774, %f621, %f767;
fma.rn.ftz.f32 %f890, %f774, %f622, %f768;
fma.rn.ftz.f32 %f889, %f774, %f623, %f769;
fma.rn.ftz.f32 %f901, %f774, %f624, %f770;
fma.rn.ftz.f32 %f902, %f774, %f625, %f771;
fma.rn.ftz.f32 %f903, %f774, %f626, %f772;
fma.rn.ftz.f32 %f904, %f774, %f627, %f773;
bar.warp.sync -1;
add.s32 %r448, %r448, %r19;
add.s64 %rd127, %rd127, %rd96;
add.s64 %rd126, %rd126, %rd95;
mul.wide.u32 %rd114, %r19, 2;
add.s64 %rd125, %rd125, %rd114;
setp.lt.s32 %p48, %r448, %r447;
mov.f32 %f880, %f924;
@%p48 bra $L__BB14_8;
$L__BB14_25:
setp.eq.s64 %p49, %rd25, 0;
setp.ne.s32 %p50, %r13, 0;
or.pred %p51, %p50, %p49;
@%p51 bra $L__BB14_30;
cvta.to.global.u64 %rd115, %rd25;
mul.wide.s32 %rd116, %r4, 4;
add.s64 %rd117, %rd115, %rd116;
ld.global.f32 %f111, [%rd117];
setp.ne.s32 %p52, %r7, 0;
@%p52 bra $L__BB14_30;
max.ftz.f32 %f112, %f111, %f924;
sub.ftz.f32 %f776, %f924, %f112;
mul.ftz.f32 %f113, %f776, 0f3FB8AA3B;
setp.ne.s32 %p53, %r9, 0;
mov.f32 %f907, 0f00000000;
@%p53 bra $L__BB14_29;
sub.ftz.f32 %f777, %f111, %f112;
mul.ftz.f32 %f778, %f777, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f907, %f778;
$L__BB14_29:
ex2.approx.ftz.f32 %f779, %f113;
fma.rn.ftz.f32 %f906, %f906, %f779, %f907;
mul.ftz.f32 %f900, %f779, %f900;
mul.ftz.f32 %f899, %f779, %f899;
mul.ftz.f32 %f898, %f779, %f898;
mul.ftz.f32 %f897, %f779, %f897;
mul.ftz.f32 %f896, %f779, %f896;
mul.ftz.f32 %f895, %f779, %f895;
mul.ftz.f32 %f894, %f779, %f894;
mul.ftz.f32 %f893, %f779, %f893;
mul.ftz.f32 %f892, %f779, %f892;
mul.ftz.f32 %f891, %f779, %f891;
mul.ftz.f32 %f890, %f779, %f890;
mul.ftz.f32 %f889, %f779, %f889;
mul.ftz.f32 %f901, %f779, %f901;
mul.ftz.f32 %f902, %f779, %f902;
mul.ftz.f32 %f903, %f779, %f903;
mul.ftz.f32 %f904, %f779, %f904;
mov.f32 %f924, %f112;
$L__BB14_30:
setp.ne.s32 %p54, %r7, 0;
mov.u32 %r393, _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared;
add.s32 %r34, %r393, %r63;
mov.u32 %r394, _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r35, %r394, %r63;
@%p54 bra $L__BB14_32;
mov.b32 %r395, -16777217;
st.shared.u32 [%r34], %r395;
mov.b32 %r396, 0;
st.shared.u32 [%r35], %r396;
$L__BB14_32:
bar.sync 0;
setp.ne.s32 %p55, %r9, 0;
@%p55 bra $L__BB14_34;
shl.b32 %r397, %r7, 2;
add.s32 %r399, %r393, %r397;
st.shared.f32 [%r399], %f924;
$L__BB14_34:
setp.ne.s32 %p56, %r9, 0;
bar.sync 0;
ld.shared.f32 %f780, [%r34];
mov.b32 %r400, %f780;
shfl.sync.bfly.b32	%r401|%p57, %r400, 16, 31, -1;
mov.b32 %f781, %r401;
max.ftz.f32 %f782, %f780, %f781;
mov.b32 %r402, %f782;
shfl.sync.bfly.b32	%r403|%p58, %r402, 8, 31, -1;
mov.b32 %f783, %r403;
max.ftz.f32 %f784, %f782, %f783;
mov.b32 %r404, %f784;
shfl.sync.bfly.b32	%r405|%p59, %r404, 4, 31, -1;
mov.b32 %f785, %r405;
max.ftz.f32 %f786, %f784, %f785;
mov.b32 %r406, %f786;
shfl.sync.bfly.b32	%r407|%p60, %r406, 2, 31, -1;
mov.b32 %f787, %r407;
max.ftz.f32 %f788, %f786, %f787;
mov.b32 %r408, %f788;
shfl.sync.bfly.b32	%r409|%p61, %r408, 1, 31, -1;
mov.b32 %f789, %r409;
max.ftz.f32 %f151, %f788, %f789;
sub.ftz.f32 %f790, %f924, %f151;
mul.ftz.f32 %f791, %f790, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f792, %f791;
shl.b32 %r410, %r9, 3;
and.b32 %r411, %r410, 960;
shl.b32 %r412, %r7, 8;
mul.ftz.f32 %f793, %f792, %f900;
mul.ftz.f32 %f794, %f792, %f899;
mul.ftz.f32 %f795, %f792, %f898;
mul.ftz.f32 %f796, %f792, %f897;
mul.ftz.f32 %f797, %f792, %f896;
mul.ftz.f32 %f798, %f792, %f895;
mul.ftz.f32 %f799, %f792, %f894;
mul.ftz.f32 %f800, %f792, %f893;
mul.ftz.f32 %f801, %f792, %f892;
mul.ftz.f32 %f802, %f792, %f891;
mul.ftz.f32 %f803, %f792, %f890;
mul.ftz.f32 %f804, %f792, %f889;
mul.ftz.f32 %f805, %f792, %f901;
mul.ftz.f32 %f806, %f792, %f902;
mul.ftz.f32 %f807, %f792, %f903;
mul.ftz.f32 %f808, %f792, %f904;
add.s32 %r413, %r411, %r412;
shl.b32 %r414, %r413, 3;
shl.b32 %r415, %r9, 5;
and.b32 %r416, %r415, 224;
or.b32 %r417, %r416, %r414;
mov.u32 %r418, _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r419, %r418, %r417;
st.shared.v4.f32 [%r419], {%f793, %f794, %f795, %f796};
st.shared.v4.f32 [%r419+16], {%f797, %f798, %f799, %f800};
st.shared.v4.f32 [%r419+256], {%f801, %f802, %f803, %f804};
st.shared.v4.f32 [%r419+272], {%f805, %f806, %f807, %f808};
mul.ftz.f32 %f809, %f906, %f792;
mov.b32 %r420, %f809;
shfl.sync.bfly.b32	%r421|%p62, %r420, 16, 31, -1;
mov.b32 %f810, %r421;
add.ftz.f32 %f811, %f809, %f810;
mov.b32 %r422, %f811;
shfl.sync.bfly.b32	%r423|%p63, %r422, 8, 31, -1;
mov.b32 %f812, %r423;
add.ftz.f32 %f813, %f811, %f812;
mov.b32 %r424, %f813;
shfl.sync.bfly.b32	%r425|%p64, %r424, 4, 31, -1;
mov.b32 %f814, %r425;
add.ftz.f32 %f815, %f813, %f814;
mov.b32 %r426, %f815;
shfl.sync.bfly.b32	%r427|%p65, %r426, 2, 31, -1;
mov.b32 %f816, %r427;
add.ftz.f32 %f817, %f815, %f816;
mov.b32 %r428, %f817;
shfl.sync.bfly.b32	%r429|%p66, %r428, 1, 31, -1;
mov.b32 %f818, %r429;
add.ftz.f32 %f152, %f817, %f818;
@%p56 bra $L__BB14_36;
shl.b32 %r430, %r7, 2;
mov.u32 %r431, _ZZ18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r432, %r431, %r430;
st.shared.f32 [%r432], %f152;
$L__BB14_36:
bar.sync 0;
ld.shared.f32 %f819, [%r35];
mov.b32 %r433, %f819;
shfl.sync.bfly.b32	%r434|%p67, %r433, 16, 31, -1;
mov.b32 %f820, %r434;
add.ftz.f32 %f821, %f819, %f820;
mov.b32 %r435, %f821;
shfl.sync.bfly.b32	%r436|%p68, %r435, 8, 31, -1;
mov.b32 %f822, %r436;
add.ftz.f32 %f823, %f821, %f822;
mov.b32 %r437, %f823;
shfl.sync.bfly.b32	%r438|%p69, %r437, 4, 31, -1;
mov.b32 %f824, %r438;
add.ftz.f32 %f825, %f823, %f824;
mov.b32 %r439, %f825;
shfl.sync.bfly.b32	%r440|%p70, %r439, 2, 31, -1;
mov.b32 %f826, %r440;
add.ftz.f32 %f827, %f825, %f826;
mov.b32 %r441, %f827;
shfl.sync.bfly.b32	%r442|%p71, %r441, 1, 31, -1;
mov.b32 %f828, %r442;
add.ftz.f32 %f153, %f827, %f828;
ld.shared.f32 %f829, [%r15];
add.ftz.f32 %f830, %f829, 0f00000000;
ld.shared.f32 %f831, [%r15+512];
add.ftz.f32 %f832, %f830, %f831;
ld.shared.f32 %f833, [%r15+1024];
add.ftz.f32 %f834, %f832, %f833;
ld.shared.f32 %f835, [%r15+1536];
add.ftz.f32 %f836, %f834, %f835;
ld.shared.f32 %f837, [%r15+2048];
add.ftz.f32 %f838, %f836, %f837;
ld.shared.f32 %f839, [%r15+2560];
add.ftz.f32 %f840, %f838, %f839;
ld.shared.f32 %f841, [%r15+3072];
add.ftz.f32 %f842, %f840, %f841;
ld.shared.f32 %f843, [%r15+3584];
add.ftz.f32 %f844, %f842, %f843;
ld.shared.f32 %f845, [%r15+4096];
add.ftz.f32 %f846, %f844, %f845;
ld.shared.f32 %f847, [%r15+4608];
add.ftz.f32 %f848, %f846, %f847;
ld.shared.f32 %f849, [%r15+5120];
add.ftz.f32 %f850, %f848, %f849;
ld.shared.f32 %f851, [%r15+5632];
add.ftz.f32 %f852, %f850, %f851;
ld.shared.f32 %f853, [%r15+6144];
add.ftz.f32 %f854, %f852, %f853;
ld.shared.f32 %f855, [%r15+6656];
add.ftz.f32 %f856, %f854, %f855;
ld.shared.f32 %f857, [%r15+7168];
add.ftz.f32 %f858, %f856, %f857;
ld.shared.f32 %f859, [%r15+7680];
add.ftz.f32 %f154, %f858, %f859;
mov.u32 %r36, %nctaid.y;
setp.ne.s32 %p72, %r36, 1;
mov.f32 %f926, %f154;
@%p72 bra $L__BB14_39;
setp.eq.ftz.f32 %p73, %f154, 0f00000000;
setp.eq.ftz.f32 %p74, %f153, 0f00000000;
and.pred %p75, %p73, %p74;
mov.f32 %f926, 0f00000000;
@%p75 bra $L__BB14_39;
div.approx.ftz.f32 %f926, %f154, %f153;
$L__BB14_39:
mad.lo.s32 %r443, %r3, %r1, %r2;
mad.lo.s32 %r444, %r443, %r39, %r4;
mad.lo.s32 %r37, %r444, %r36, %r13;
shl.b32 %r445, %r37, 7;
add.s32 %r446, %r445, %r10;
cvta.to.global.u64 %rd118, %rd27;
mul.wide.u32 %rd119, %r446, 4;
add.s64 %rd120, %rd118, %rd119;
st.global.f32 [%rd120], %f926;
setp.eq.s32 %p76, %r36, 1;
setp.ne.s32 %p77, %r10, 0;
or.pred %p78, %p76, %p77;
@%p78 bra $L__BB14_41;
cvta.to.global.u64 %rd121, %rd28;
mul.wide.u32 %rd122, %r37, 8;
add.s64 %rd123, %rd121, %rd122;
st.global.v2.f32 [%rd123], {%f151, %f153};
$L__BB14_41:
ret;
}

.entry _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed(
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_6,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7,
.param .u64 .ptr .align 1 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8,
.param .f32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9,
.param .f32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10,
.param .f32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11,
.param .f32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13,
.param .f32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_14,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_15,
.param .align 4 .b8 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16[12],
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_18,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_22,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_25,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27,
.param .u64 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30,
)PTX"
R"PTX(.param .u64 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_32,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34,
.param .u32 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35,
.param .u64 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36,
.param .u64 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37,
.param .align 8 .b8 _Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_38[40]
)
.maxntid 128
.minnctapersm 1
{
.reg .pred %p<83>;
.reg .b16 %rs<9>;
.reg .b32 %r<705>;
.reg .b32 %f<1651>;
.reg .b64 %rd<128>;
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ[16384];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared[128];
.shared .align 4 .b8 _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared[128];
ld.param.u64 %rd22, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_0];
ld.param.u32 %r1, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_16+8];
ld.param.u64 %rd23, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_1];
ld.param.u64 %rd24, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_2];
ld.param.u64 %rd25, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_3];
ld.param.u64 %rd26, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_4];
ld.param.u64 %rd27, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_5];
ld.param.u64 %rd28, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_7];
ld.param.u64 %rd29, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_8];
ld.param.f32 %f256, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_9];
ld.param.f32 %f257, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_10];
ld.param.f32 %f258, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_11];
ld.param.f32 %f259, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_12];
ld.param.u32 %r38, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_13];
ld.param.u32 %r39, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_17];
ld.param.u32 %r48, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_19];
ld.param.u32 %r49, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_20];
ld.param.u32 %r50, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_21];
ld.param.u32 %r703, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_23];
ld.param.u32 %r51, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_24];
ld.param.u32 %r41, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_26];
ld.param.u32 %r42, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_27];
ld.param.u64 %rd30, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_28];
ld.param.u32 %r43, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_29];
ld.param.u32 %r44, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_30];
ld.param.u64 %rd31, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_31];
ld.param.u32 %r45, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_33];
ld.param.u32 %r46, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_34];
ld.param.u32 %r47, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_35];
ld.param.u64 %rd32, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_36];
ld.param.u64 %rd33, [_Z18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed_param_37];
griddepcontrol.launch_dependents;
mov.u32 %r2, %ctaid.x;
mov.u32 %r52, %ctaid.z;
div.u32 %r3, %r52, %r39;
mul.lo.s32 %r53, %r3, %r39;
sub.s32 %r4, %r52, %r53;
div.s32 %r5, %r39, %r51;
mul.lo.s32 %r54, %r48, %r2;
mad.lo.s32 %r55, %r3, %r50, %r54;
mad.lo.s32 %r6, %r4, %r49, %r55;
setp.eq.s64 %p1, %rd25, 0;
mov.b64 %rd124, 0;
@%p1 bra $L__BB26_2;
cvta.to.global.u64 %rd35, %rd25;
rem.s32 %r56, %r3, %r46;
cvt.u64.u32 %rd36, %r56;
rem.s32 %r57, %r4, %r45;
cvt.s64.s32 %rd37, %r57;
mul.lo.s32 %r58, %r47, %r2;
cvt.s64.s32 %rd38, %r58;
mad.lo.s64 %rd39, %rd33, %rd36, %rd38;
mad.lo.s64 %rd40, %rd32, %rd37, %rd39;
shl.b64 %rd41, %rd40, 1;
add.s64 %rd124, %rd35, %rd41;
$L__BB26_2:
setp.le.ftz.f32 %p2, %f257, 0f00000000;
mov.f32 %f1536, 0f3F800000;
@%p2 bra $L__BB26_4;
setp.lt.u32 %p3, %r4, %r38;
selp.f32 %f261, %f258, %f259, %p3;
sub.s32 %r59, %r4, %r38;
shl.b32 %r60, %r59, 1;
selp.b32 %r61, %r4, %r60, %p3;
add.s32 %r62, %r61, 1;
cvt.rn.f32.s32 %f262, %r62;
lg2.approx.ftz.f32 %f263, %f261;
mul.ftz.f32 %f264, %f263, %f262;
ex2.approx.ftz.f32 %f1536, %f264;
$L__BB26_4:
mov.u32 %r7, %tid.y;
shl.b32 %r8, %r7, 5;
mov.u32 %r9, %tid.x;
add.s32 %r10, %r8, %r9;
griddepcontrol.wait;
shl.b32 %r63, %r9, 2;
and.b32 %r64, %r63, 28;
cvt.u64.u32 %rd3, %r64;
cvt.s64.s32 %rd42, %r6;
add.s64 %rd43, %rd42, %rd3;
cvta.to.global.u64 %rd44, %rd22;
shl.b64 %rd45, %rd43, 3;
add.s64 %rd46, %rd44, %rd45;
ld.global.v4.f32 {%f265, %f266, %f267, %f268}, [%rd46];
ld.global.v4.f32 {%f269, %f270, %f271, %f272}, [%rd46+16];
ld.global.v4.f32 {%f273, %f274, %f275, %f276}, [%rd46+256];
ld.global.v4.f32 {%f277, %f278, %f279, %f280}, [%rd46+272];
ld.global.v4.f32 {%f281, %f282, %f283, %f284}, [%rd46+512];
ld.global.v4.f32 {%f285, %f286, %f287, %f288}, [%rd46+528];
ld.global.v4.f32 {%f289, %f290, %f291, %f292}, [%rd46+768];
ld.global.v4.f32 {%f293, %f294, %f295, %f296}, [%rd46+784];
mul.ftz.f32 %f3, %f256, %f265;
mul.ftz.f32 %f4, %f256, %f266;
mul.ftz.f32 %f5, %f256, %f267;
mul.ftz.f32 %f6, %f256, %f268;
mul.ftz.f32 %f7, %f256, %f269;
mul.ftz.f32 %f8, %f256, %f270;
mul.ftz.f32 %f9, %f256, %f271;
mul.ftz.f32 %f10, %f256, %f272;
mul.ftz.f32 %f11, %f256, %f273;
mul.ftz.f32 %f12, %f256, %f274;
mul.ftz.f32 %f13, %f256, %f275;
mul.ftz.f32 %f14, %f256, %f276;
mul.ftz.f32 %f15, %f256, %f277;
mul.ftz.f32 %f16, %f256, %f278;
mul.ftz.f32 %f17, %f256, %f279;
mul.ftz.f32 %f18, %f256, %f280;
mul.ftz.f32 %f19, %f256, %f281;
mul.ftz.f32 %f20, %f256, %f282;
mul.ftz.f32 %f21, %f256, %f283;
mul.ftz.f32 %f22, %f256, %f284;
mul.ftz.f32 %f23, %f256, %f285;
mul.ftz.f32 %f24, %f256, %f286;
mul.ftz.f32 %f25, %f256, %f287;
mul.ftz.f32 %f26, %f256, %f288;
mul.ftz.f32 %f27, %f256, %f289;
mul.ftz.f32 %f28, %f256, %f290;
mul.ftz.f32 %f29, %f256, %f291;
mul.ftz.f32 %f30, %f256, %f292;
mul.ftz.f32 %f31, %f256, %f293;
mul.ftz.f32 %f32, %f256, %f294;
mul.ftz.f32 %f33, %f256, %f295;
mul.ftz.f32 %f34, %f256, %f296;
setp.eq.s64 %p4, %rd27, 0;
@%p4 bra $L__BB26_6;
mov.u32 %r65, %nctaid.x;
mad.lo.s32 %r66, %r3, %r65, %r2;
cvta.to.global.u64 %rd47, %rd27;
mul.wide.u32 %rd48, %r66, 4;
add.s64 %rd49, %rd47, %rd48;
ld.global.u32 %r703, [%rd49];
$L__BB26_6:
cvt.u64.u32 %rd50, %r3;
div.s32 %r67, %r4, %r5;
mov.u32 %r13, %ctaid.y;
shl.b32 %r704, %r13, 7;
mul.lo.s32 %r68, %r41, %r704;
cvt.u64.u32 %rd51, %r68;
mad.lo.s64 %rd52, %rd30, %rd50, %rd51;
mul.lo.s32 %r69, %r67, %r42;
cvt.s64.s32 %rd53, %r69;
add.s64 %rd54, %rd52, %rd53;
cvta.to.global.u64 %rd55, %rd23;
add.s64 %rd127, %rd55, %rd54;
mul.lo.s32 %r70, %r43, %r704;
cvt.u64.u32 %rd56, %r70;
mad.lo.s64 %rd57, %rd31, %rd50, %rd56;
mul.lo.s32 %r71, %r67, %r44;
cvt.s64.s32 %rd58, %r71;
add.s64 %rd59, %rd57, %rd58;
cvta.to.global.u64 %rd60, %rd24;
add.s64 %rd126, %rd60, %rd59;
setp.ge.s32 %p5, %r704, %r703;
shl.b32 %r72, %r10, 2;
mov.u32 %r73, _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r15, %r73, %r72;
mov.f32 %f1647, 0fFEFFFFFF;
mov.f32 %f1580, 0f00000000;
mov.f32 %f1581, %f1580;
mov.f32 %f1582, %f1580;
mov.f32 %f1583, %f1580;
mov.f32 %f1584, %f1580;
mov.f32 %f1585, %f1580;
mov.f32 %f1586, %f1580;
mov.f32 %f1587, %f1580;
mov.f32 %f1588, %f1580;
mov.f32 %f1589, %f1580;
mov.f32 %f1590, %f1580;
mov.f32 %f1591, %f1580;
mov.f32 %f1592, %f1580;
mov.f32 %f1593, %f1580;
mov.f32 %f1594, %f1580;
mov.f32 %f1595, %f1580;
mov.f32 %f1596, %f1580;
mov.f32 %f1597, %f1580;
mov.f32 %f1598, %f1580;
mov.f32 %f1599, %f1580;
mov.f32 %f1600, %f1580;
mov.f32 %f1601, %f1580;
mov.f32 %f1602, %f1580;
mov.f32 %f1603, %f1580;
mov.f32 %f1604, %f1580;
mov.f32 %f1605, %f1580;
mov.f32 %f1606, %f1580;
mov.f32 %f1607, %f1580;
mov.f32 %f1608, %f1580;
mov.f32 %f1609, %f1580;
mov.f32 %f1610, %f1580;
mov.f32 %f1611, %f1580;
mov.f32 %f1613, %f1580;
@%p5 bra $L__BB26_25;
and.b32 %r74, %r9, 120;
add.s32 %r16, %r8, %r74;
and.b32 %r17, %r9, 7;
shr.u32 %r75, %r9, 3;
add.s32 %r76, %r75, %r8;
shl.b32 %r77, %r9, 3;
and.b32 %r18, %r77, 56;
mov.u32 %r78, %nctaid.y;
shl.b32 %r19, %r78, 7;
mul.lo.s32 %r20, %r41, %r19;
mul.lo.s32 %r21, %r43, %r19;
mul.lo.s32 %r22, %r16, %r41;
mul.lo.s32 %r23, %r76, %r43;
shl.b32 %r79, %r76, 2;
add.s32 %r24, %r73, %r79;
shl.b32 %r81, %r43, 2;
add.s32 %r25, %r23, %r81;
shl.b32 %r82, %r43, 3;
add.s32 %r26, %r82, %r23;
add.s32 %r27, %r26, %r81;
shl.b32 %r83, %r43, 4;
add.s32 %r28, %r83, %r23;
add.s32 %r29, %r28, %r81;
add.s32 %r30, %r82, %r28;
add.s32 %r31, %r30, %r81;
mul.wide.u32 %rd61, %r704, 2;
add.s64 %rd125, %rd124, %rd61;
mov.f32 %f1571, 0fFEFFFFFF;
mov.f32 %f1580, 0f00000000;
cvt.s64.s32 %rd62, %r22;
shl.b64 %rd63, %rd3, 2;
$L__BB26_8:
setp.eq.s64 %p6, %rd25, 0;
add.s64 %rd10, %rd127, %rd62;
add.s64 %rd64, %rd10, %rd63;
ld.global.v4.u32 {%r85, %r87, %r89, %r91}, [%rd64];
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f302, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r85;
cvt.f32.f16 %f303, high;}
fma.rn.ftz.f32 %f334, %f302, %f3, 0f00000000;
fma.rn.ftz.f32 %f335, %f303, %f4, %f334;
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f304, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r87;
cvt.f32.f16 %f305, high;}
fma.rn.ftz.f32 %f336, %f304, %f5, %f335;
fma.rn.ftz.f32 %f337, %f305, %f6, %f336;
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f306, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r89;
cvt.f32.f16 %f307, high;}
fma.rn.ftz.f32 %f338, %f306, %f7, %f337;
fma.rn.ftz.f32 %f339, %f307, %f8, %f338;
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f308, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r91;
cvt.f32.f16 %f309, high;}
fma.rn.ftz.f32 %f340, %f308, %f9, %f339;
fma.rn.ftz.f32 %f341, %f309, %f10, %f340;
ld.global.v4.u32 {%r93, %r95, %r97, %r99}, [%rd64+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f310, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r93;
cvt.f32.f16 %f311, high;}
fma.rn.ftz.f32 %f342, %f310, %f11, %f341;
fma.rn.ftz.f32 %f343, %f311, %f12, %f342;
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f312, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r95;
cvt.f32.f16 %f313, high;}
fma.rn.ftz.f32 %f344, %f312, %f13, %f343;
fma.rn.ftz.f32 %f345, %f313, %f14, %f344;
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f314, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r97;
cvt.f32.f16 %f315, high;}
fma.rn.ftz.f32 %f346, %f314, %f15, %f345;
fma.rn.ftz.f32 %f347, %f315, %f16, %f346;
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f316, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r99;
cvt.f32.f16 %f317, high;}
fma.rn.ftz.f32 %f348, %f316, %f17, %f347;
fma.rn.ftz.f32 %f349, %f317, %f18, %f348;
ld.global.v4.u32 {%r101, %r103, %r105, %r107}, [%rd64+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f318, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r101;
cvt.f32.f16 %f319, high;}
fma.rn.ftz.f32 %f350, %f318, %f19, %f349;
fma.rn.ftz.f32 %f351, %f319, %f20, %f350;
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f320, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r103;
cvt.f32.f16 %f321, high;}
fma.rn.ftz.f32 %f352, %f320, %f21, %f351;
fma.rn.ftz.f32 %f353, %f321, %f22, %f352;
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f322, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r105;
cvt.f32.f16 %f323, high;}
fma.rn.ftz.f32 %f354, %f322, %f23, %f353;
fma.rn.ftz.f32 %f355, %f323, %f24, %f354;
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f324, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r107;
cvt.f32.f16 %f325, high;}
fma.rn.ftz.f32 %f356, %f324, %f25, %f355;
fma.rn.ftz.f32 %f357, %f325, %f26, %f356;
ld.global.v4.u32 {%r109, %r111, %r113, %r115}, [%rd64+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f326, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r109;
cvt.f32.f16 %f327, high;}
fma.rn.ftz.f32 %f358, %f326, %f27, %f357;
fma.rn.ftz.f32 %f359, %f327, %f28, %f358;
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f328, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r111;
cvt.f32.f16 %f329, high;}
fma.rn.ftz.f32 %f360, %f328, %f29, %f359;
fma.rn.ftz.f32 %f361, %f329, %f30, %f360;
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f330, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r113;
cvt.f32.f16 %f331, high;}
fma.rn.ftz.f32 %f362, %f330, %f31, %f361;
fma.rn.ftz.f32 %f363, %f331, %f32, %f362;
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f332, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r115;
cvt.f32.f16 %f333, high;}
fma.rn.ftz.f32 %f364, %f332, %f33, %f363;
fma.rn.ftz.f32 %f365, %f333, %f34, %f364;
mov.b32 %r116, %f365;
shfl.sync.bfly.b32	%r117|%p7, %r116, 4, 6175, -1;
mov.b32 %f366, %r117;
add.ftz.f32 %f367, %f365, %f366;
mov.b32 %r118, %f367;
shfl.sync.bfly.b32	%r119|%p8, %r118, 2, 6175, -1;
mov.b32 %f368, %r119;
add.ftz.f32 %f369, %f367, %f368;
mov.b32 %r120, %f369;
shfl.sync.bfly.b32	%r121|%p9, %r120, 1, 6175, -1;
mov.b32 %f370, %r121;
add.ftz.f32 %f1572, %f369, %f370;
mul.wide.u32 %rd65, %r16, 2;
add.s64 %rd11, %rd125, %rd65;
@%p6 bra $L__BB26_10;
ld.global.u16 %rs1, [%rd11];
{ cvt.f32.f16 %f371, %rs1;}
fma.rn.ftz.f32 %f1572, %f1536, %f371, %f1572;
$L__BB26_10:
setp.eq.s64 %p10, %rd25, 0;
cvt.s64.s32 %rd66, %r41;
add.s64 %rd12, %rd10, %rd66;
add.s64 %rd68, %rd12, %rd63;
ld.global.v4.u32 {%r123, %r125, %r127, %r129}, [%rd68];
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f372, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r123;
cvt.f32.f16 %f373, high;}
fma.rn.ftz.f32 %f404, %f372, %f3, 0f00000000;
fma.rn.ftz.f32 %f405, %f373, %f4, %f404;
{.reg .f16 low,high;
mov.b32 {low,high},%r125;
cvt.f32.f16 %f374, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r125;
cvt.f32.f16 %f375, high;}
fma.rn.ftz.f32 %f406, %f374, %f5, %f405;
fma.rn.ftz.f32 %f407, %f375, %f6, %f406;
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f376, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r127;
cvt.f32.f16 %f377, high;}
fma.rn.ftz.f32 %f408, %f376, %f7, %f407;
fma.rn.ftz.f32 %f409, %f377, %f8, %f408;
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f378, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r129;
cvt.f32.f16 %f379, high;}
fma.rn.ftz.f32 %f410, %f378, %f9, %f409;
fma.rn.ftz.f32 %f411, %f379, %f10, %f410;
ld.global.v4.u32 {%r131, %r133, %r135, %r137}, [%rd68+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f380, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r131;
cvt.f32.f16 %f381, high;}
fma.rn.ftz.f32 %f412, %f380, %f11, %f411;
fma.rn.ftz.f32 %f413, %f381, %f12, %f412;
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f382, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r133;
cvt.f32.f16 %f383, high;}
fma.rn.ftz.f32 %f414, %f382, %f13, %f413;
fma.rn.ftz.f32 %f415, %f383, %f14, %f414;
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f384, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r135;
cvt.f32.f16 %f385, high;}
fma.rn.ftz.f32 %f416, %f384, %f15, %f415;
fma.rn.ftz.f32 %f417, %f385, %f16, %f416;
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f386, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r137;
cvt.f32.f16 %f387, high;}
fma.rn.ftz.f32 %f418, %f386, %f17, %f417;
fma.rn.ftz.f32 %f419, %f387, %f18, %f418;
ld.global.v4.u32 {%r139, %r141, %r143, %r145}, [%rd68+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f388, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r139;
cvt.f32.f16 %f389, high;}
fma.rn.ftz.f32 %f420, %f388, %f19, %f419;
fma.rn.ftz.f32 %f421, %f389, %f20, %f420;
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f390, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r141;
cvt.f32.f16 %f391, high;}
fma.rn.ftz.f32 %f422, %f390, %f21, %f421;
fma.rn.ftz.f32 %f423, %f391, %f22, %f422;
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f392, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r143;
cvt.f32.f16 %f393, high;}
fma.rn.ftz.f32 %f424, %f392, %f23, %f423;
fma.rn.ftz.f32 %f425, %f393, %f24, %f424;
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f394, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r145;
cvt.f32.f16 %f395, high;}
fma.rn.ftz.f32 %f426, %f394, %f25, %f425;
fma.rn.ftz.f32 %f427, %f395, %f26, %f426;
ld.global.v4.u32 {%r147, %r149, %r151, %r153}, [%rd68+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f396, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r147;
cvt.f32.f16 %f397, high;}
fma.rn.ftz.f32 %f428, %f396, %f27, %f427;
fma.rn.ftz.f32 %f429, %f397, %f28, %f428;
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f398, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r149;
cvt.f32.f16 %f399, high;}
fma.rn.ftz.f32 %f430, %f398, %f29, %f429;
fma.rn.ftz.f32 %f431, %f399, %f30, %f430;
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f400, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r151;
cvt.f32.f16 %f401, high;}
fma.rn.ftz.f32 %f432, %f400, %f31, %f431;
fma.rn.ftz.f32 %f433, %f401, %f32, %f432;
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f402, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r153;
cvt.f32.f16 %f403, high;}
fma.rn.ftz.f32 %f434, %f402, %f33, %f433;
fma.rn.ftz.f32 %f435, %f403, %f34, %f434;
mov.b32 %r154, %f435;
shfl.sync.bfly.b32	%r155|%p11, %r154, 4, 6175, -1;
mov.b32 %f436, %r155;
add.ftz.f32 %f437, %f435, %f436;
mov.b32 %r156, %f437;
shfl.sync.bfly.b32	%r157|%p12, %r156, 2, 6175, -1;
mov.b32 %f438, %r157;
add.ftz.f32 %f439, %f437, %f438;
mov.b32 %r158, %f439;
shfl.sync.bfly.b32	%r159|%p13, %r158, 1, 6175, -1;
mov.b32 %f440, %r159;
add.ftz.f32 %f1573, %f439, %f440;
@%p10 bra $L__BB26_12;
ld.global.u16 %rs2, [%rd11+2];
{ cvt.f32.f16 %f441, %rs2;}
fma.rn.ftz.f32 %f1573, %f1536, %f441, %f1573;
$L__BB26_12:
setp.eq.s32 %p14, %r17, 1;
setp.eq.s64 %p15, %rd25, 0;
add.ftz.f32 %f474, %f1573, 0f40051340;
add.ftz.f32 %f475, %f1572, 0f40051340;
max.ftz.f32 %f476, %f1571, %f475;
max.ftz.f32 %f76, %f476, %f474;
setp.eq.s32 %p16, %r17, 0;
selp.f32 %f477, %f1572, %f1569, %p16;
selp.f32 %f77, %f1573, %f477, %p14;
add.s64 %rd13, %rd12, %rd66;
add.s64 %rd71, %rd13, %rd63;
ld.global.v4.u32 {%r161, %r163, %r165, %r167}, [%rd71];
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f442, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r161;
cvt.f32.f16 %f443, high;}
fma.rn.ftz.f32 %f478, %f442, %f3, 0f00000000;
fma.rn.ftz.f32 %f479, %f443, %f4, %f478;
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f444, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r163;
cvt.f32.f16 %f445, high;}
fma.rn.ftz.f32 %f480, %f444, %f5, %f479;
fma.rn.ftz.f32 %f481, %f445, %f6, %f480;
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f446, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r165;
cvt.f32.f16 %f447, high;}
fma.rn.ftz.f32 %f482, %f446, %f7, %f481;
fma.rn.ftz.f32 %f483, %f447, %f8, %f482;
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f448, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r167;
cvt.f32.f16 %f449, high;}
fma.rn.ftz.f32 %f484, %f448, %f9, %f483;
fma.rn.ftz.f32 %f485, %f449, %f10, %f484;
ld.global.v4.u32 {%r169, %r171, %r173, %r175}, [%rd71+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f450, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r169;
cvt.f32.f16 %f451, high;}
fma.rn.ftz.f32 %f486, %f450, %f11, %f485;
fma.rn.ftz.f32 %f487, %f451, %f12, %f486;
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f452, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r171;
cvt.f32.f16 %f453, high;}
fma.rn.ftz.f32 %f488, %f452, %f13, %f487;
fma.rn.ftz.f32 %f489, %f453, %f14, %f488;
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f454, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r173;
cvt.f32.f16 %f455, high;}
fma.rn.ftz.f32 %f490, %f454, %f15, %f489;
fma.rn.ftz.f32 %f491, %f455, %f16, %f490;
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f456, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r175;
cvt.f32.f16 %f457, high;}
fma.rn.ftz.f32 %f492, %f456, %f17, %f491;
fma.rn.ftz.f32 %f493, %f457, %f18, %f492;
ld.global.v4.u32 {%r177, %r179, %r181, %r183}, [%rd71+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f458, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r177;
cvt.f32.f16 %f459, high;}
fma.rn.ftz.f32 %f494, %f458, %f19, %f493;
fma.rn.ftz.f32 %f495, %f459, %f20, %f494;
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f460, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r179;
cvt.f32.f16 %f461, high;}
fma.rn.ftz.f32 %f496, %f460, %f21, %f495;
fma.rn.ftz.f32 %f497, %f461, %f22, %f496;
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f462, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r181;
cvt.f32.f16 %f463, high;}
fma.rn.ftz.f32 %f498, %f462, %f23, %f497;
fma.rn.ftz.f32 %f499, %f463, %f24, %f498;
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f464, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r183;
cvt.f32.f16 %f465, high;}
fma.rn.ftz.f32 %f500, %f464, %f25, %f499;
fma.rn.ftz.f32 %f501, %f465, %f26, %f500;
ld.global.v4.u32 {%r185, %r187, %r189, %r191}, [%rd71+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f466, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r185;
cvt.f32.f16 %f467, high;}
fma.rn.ftz.f32 %f502, %f466, %f27, %f501;
fma.rn.ftz.f32 %f503, %f467, %f28, %f502;
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f468, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r187;
cvt.f32.f16 %f469, high;}
fma.rn.ftz.f32 %f504, %f468, %f29, %f503;
fma.rn.ftz.f32 %f505, %f469, %f30, %f504;
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f470, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r189;
cvt.f32.f16 %f471, high;}
fma.rn.ftz.f32 %f506, %f470, %f31, %f505;
fma.rn.ftz.f32 %f507, %f471, %f32, %f506;
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f472, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r191;
cvt.f32.f16 %f473, high;}
fma.rn.ftz.f32 %f508, %f472, %f33, %f507;
fma.rn.ftz.f32 %f509, %f473, %f34, %f508;
mov.b32 %r192, %f509;
shfl.sync.bfly.b32	%r193|%p17, %r192, 4, 6175, -1;
mov.b32 %f510, %r193;
add.ftz.f32 %f511, %f509, %f510;
mov.b32 %r194, %f511;
shfl.sync.bfly.b32	%r195|%p18, %r194, 2, 6175, -1;
mov.b32 %f512, %r195;
add.ftz.f32 %f513, %f511, %f512;
mov.b32 %r196, %f513;
shfl.sync.bfly.b32	%r197|%p19, %r196, 1, 6175, -1;
mov.b32 %f514, %r197;
add.ftz.f32 %f1574, %f513, %f514;
@%p15 bra $L__BB26_14;
ld.global.u16 %rs3, [%rd11+4];
{ cvt.f32.f16 %f515, %rs3;}
fma.rn.ftz.f32 %f1574, %f1536, %f515, %f1574;
$L__BB26_14:
setp.eq.s32 %p20, %r17, 2;
setp.eq.s64 %p21, %rd25, 0;
add.ftz.f32 %f548, %f1574, 0f40051340;
max.ftz.f32 %f81, %f76, %f548;
selp.f32 %f82, %f1574, %f77, %p20;
add.s64 %rd14, %rd13, %rd66;
add.s64 %rd74, %rd14, %rd63;
ld.global.v4.u32 {%r199, %r201, %r203, %r205}, [%rd74];
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f516, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r199;
cvt.f32.f16 %f517, high;}
fma.rn.ftz.f32 %f549, %f516, %f3, 0f00000000;
fma.rn.ftz.f32 %f550, %f517, %f4, %f549;
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f518, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r201;
cvt.f32.f16 %f519, high;}
fma.rn.ftz.f32 %f551, %f518, %f5, %f550;
fma.rn.ftz.f32 %f552, %f519, %f6, %f551;
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f520, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r203;
cvt.f32.f16 %f521, high;}
fma.rn.ftz.f32 %f553, %f520, %f7, %f552;
fma.rn.ftz.f32 %f554, %f521, %f8, %f553;
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f522, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r205;
cvt.f32.f16 %f523, high;}
fma.rn.ftz.f32 %f555, %f522, %f9, %f554;
fma.rn.ftz.f32 %f556, %f523, %f10, %f555;
ld.global.v4.u32 {%r207, %r209, %r211, %r213}, [%rd74+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f524, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r207;
cvt.f32.f16 %f525, high;}
fma.rn.ftz.f32 %f557, %f524, %f11, %f556;
fma.rn.ftz.f32 %f558, %f525, %f12, %f557;
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f526, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r209;
cvt.f32.f16 %f527, high;}
fma.rn.ftz.f32 %f559, %f526, %f13, %f558;
fma.rn.ftz.f32 %f560, %f527, %f14, %f559;
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f528, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r211;
cvt.f32.f16 %f529, high;}
fma.rn.ftz.f32 %f561, %f528, %f15, %f560;
fma.rn.ftz.f32 %f562, %f529, %f16, %f561;
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f530, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r213;
cvt.f32.f16 %f531, high;}
fma.rn.ftz.f32 %f563, %f530, %f17, %f562;
fma.rn.ftz.f32 %f564, %f531, %f18, %f563;
ld.global.v4.u32 {%r215, %r217, %r219, %r221}, [%rd74+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f532, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r215;
cvt.f32.f16 %f533, high;}
fma.rn.ftz.f32 %f565, %f532, %f19, %f564;
fma.rn.ftz.f32 %f566, %f533, %f20, %f565;
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f534, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r217;
cvt.f32.f16 %f535, high;}
fma.rn.ftz.f32 %f567, %f534, %f21, %f566;
fma.rn.ftz.f32 %f568, %f535, %f22, %f567;
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f536, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r219;
cvt.f32.f16 %f537, high;}
fma.rn.ftz.f32 %f569, %f536, %f23, %f568;
fma.rn.ftz.f32 %f570, %f537, %f24, %f569;
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f538, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r221;
cvt.f32.f16 %f539, high;}
fma.rn.ftz.f32 %f571, %f538, %f25, %f570;
fma.rn.ftz.f32 %f572, %f539, %f26, %f571;
ld.global.v4.u32 {%r223, %r225, %r227, %r229}, [%rd74+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f540, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r223;
cvt.f32.f16 %f541, high;}
fma.rn.ftz.f32 %f573, %f540, %f27, %f572;
fma.rn.ftz.f32 %f574, %f541, %f28, %f573;
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f542, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r225;
cvt.f32.f16 %f543, high;}
fma.rn.ftz.f32 %f575, %f542, %f29, %f574;
fma.rn.ftz.f32 %f576, %f543, %f30, %f575;
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f544, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r227;
cvt.f32.f16 %f545, high;}
fma.rn.ftz.f32 %f577, %f544, %f31, %f576;
fma.rn.ftz.f32 %f578, %f545, %f32, %f577;
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f546, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r229;
cvt.f32.f16 %f547, high;}
fma.rn.ftz.f32 %f579, %f546, %f33, %f578;
fma.rn.ftz.f32 %f580, %f547, %f34, %f579;
mov.b32 %r230, %f580;
shfl.sync.bfly.b32	%r231|%p22, %r230, 4, 6175, -1;
mov.b32 %f581, %r231;
add.ftz.f32 %f582, %f580, %f581;
mov.b32 %r232, %f582;
shfl.sync.bfly.b32	%r233|%p23, %r232, 2, 6175, -1;
mov.b32 %f583, %r233;
add.ftz.f32 %f584, %f582, %f583;
mov.b32 %r234, %f584;
shfl.sync.bfly.b32	%r235|%p24, %r234, 1, 6175, -1;
mov.b32 %f585, %r235;
add.ftz.f32 %f1575, %f584, %f585;
@%p21 bra $L__BB26_16;
ld.global.u16 %rs4, [%rd11+6];
{ cvt.f32.f16 %f586, %rs4;}
fma.rn.ftz.f32 %f1575, %f1536, %f586, %f1575;
$L__BB26_16:
setp.eq.s32 %p25, %r17, 3;
setp.eq.s64 %p26, %rd25, 0;
add.ftz.f32 %f619, %f1575, 0f40051340;
max.ftz.f32 %f86, %f81, %f619;
selp.f32 %f87, %f1575, %f82, %p25;
add.s64 %rd15, %rd14, %rd66;
add.s64 %rd77, %rd15, %rd63;
ld.global.v4.u32 {%r237, %r239, %r241, %r243}, [%rd77];
{.reg .f16 low,high;
mov.b32 {low,high},%r237;
cvt.f32.f16 %f587, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r237;
cvt.f32.f16 %f588, high;}
fma.rn.ftz.f32 %f620, %f587, %f3, 0f00000000;
fma.rn.ftz.f32 %f621, %f588, %f4, %f620;
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f589, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r239;
cvt.f32.f16 %f590, high;}
fma.rn.ftz.f32 %f622, %f589, %f5, %f621;
fma.rn.ftz.f32 %f623, %f590, %f6, %f622;
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f591, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r241;
cvt.f32.f16 %f592, high;}
fma.rn.ftz.f32 %f624, %f591, %f7, %f623;
fma.rn.ftz.f32 %f625, %f592, %f8, %f624;
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f593, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r243;
cvt.f32.f16 %f594, high;}
fma.rn.ftz.f32 %f626, %f593, %f9, %f625;
fma.rn.ftz.f32 %f627, %f594, %f10, %f626;
ld.global.v4.u32 {%r245, %r247, %r249, %r251}, [%rd77+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f595, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r245;
cvt.f32.f16 %f596, high;}
fma.rn.ftz.f32 %f628, %f595, %f11, %f627;
fma.rn.ftz.f32 %f629, %f596, %f12, %f628;
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f597, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r247;
cvt.f32.f16 %f598, high;}
fma.rn.ftz.f32 %f630, %f597, %f13, %f629;
fma.rn.ftz.f32 %f631, %f598, %f14, %f630;
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f599, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r249;
cvt.f32.f16 %f600, high;}
fma.rn.ftz.f32 %f632, %f599, %f15, %f631;
fma.rn.ftz.f32 %f633, %f600, %f16, %f632;
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f601, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r251;
cvt.f32.f16 %f602, high;}
fma.rn.ftz.f32 %f634, %f601, %f17, %f633;
fma.rn.ftz.f32 %f635, %f602, %f18, %f634;
ld.global.v4.u32 {%r253, %r255, %r257, %r259}, [%rd77+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f603, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r253;
cvt.f32.f16 %f604, high;}
fma.rn.ftz.f32 %f636, %f603, %f19, %f635;
fma.rn.ftz.f32 %f637, %f604, %f20, %f636;
{.reg .f16 low,high;
mov.b32 {low,high},%r255;
cvt.f32.f16 %f605, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r255;
cvt.f32.f16 %f606, high;}
fma.rn.ftz.f32 %f638, %f605, %f21, %f637;
fma.rn.ftz.f32 %f639, %f606, %f22, %f638;
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f607, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r257;
cvt.f32.f16 %f608, high;}
fma.rn.ftz.f32 %f640, %f607, %f23, %f639;
fma.rn.ftz.f32 %f641, %f608, %f24, %f640;
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f609, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r259;
cvt.f32.f16 %f610, high;}
fma.rn.ftz.f32 %f642, %f609, %f25, %f641;
fma.rn.ftz.f32 %f643, %f610, %f26, %f642;
ld.global.v4.u32 {%r261, %r263, %r265, %r267}, [%rd77+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f611, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r261;
cvt.f32.f16 %f612, high;}
fma.rn.ftz.f32 %f644, %f611, %f27, %f643;
fma.rn.ftz.f32 %f645, %f612, %f28, %f644;
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f613, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r263;
cvt.f32.f16 %f614, high;}
fma.rn.ftz.f32 %f646, %f613, %f29, %f645;
fma.rn.ftz.f32 %f647, %f614, %f30, %f646;
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f615, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r265;
cvt.f32.f16 %f616, high;}
fma.rn.ftz.f32 %f648, %f615, %f31, %f647;
fma.rn.ftz.f32 %f649, %f616, %f32, %f648;
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f617, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r267;
cvt.f32.f16 %f618, high;}
fma.rn.ftz.f32 %f650, %f617, %f33, %f649;
fma.rn.ftz.f32 %f651, %f618, %f34, %f650;
mov.b32 %r268, %f651;
shfl.sync.bfly.b32	%r269|%p27, %r268, 4, 6175, -1;
mov.b32 %f652, %r269;
add.ftz.f32 %f653, %f651, %f652;
mov.b32 %r270, %f653;
shfl.sync.bfly.b32	%r271|%p28, %r270, 2, 6175, -1;
mov.b32 %f654, %r271;
add.ftz.f32 %f655, %f653, %f654;
mov.b32 %r272, %f655;
shfl.sync.bfly.b32	%r273|%p29, %r272, 1, 6175, -1;
mov.b32 %f656, %r273;
add.ftz.f32 %f1576, %f655, %f656;
@%p26 bra $L__BB26_18;
ld.global.u16 %rs5, [%rd11+8];
{ cvt.f32.f16 %f657, %rs5;}
fma.rn.ftz.f32 %f1576, %f1536, %f657, %f1576;
$L__BB26_18:
setp.eq.s32 %p30, %r17, 4;
setp.eq.s64 %p31, %rd25, 0;
add.ftz.f32 %f690, %f1576, 0f40051340;
max.ftz.f32 %f91, %f86, %f690;
selp.f32 %f92, %f1576, %f87, %p30;
add.s64 %rd16, %rd15, %rd66;
add.s64 %rd80, %rd16, %rd63;
ld.global.v4.u32 {%r275, %r277, %r279, %r281}, [%rd80];
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f658, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r275;
cvt.f32.f16 %f659, high;}
fma.rn.ftz.f32 %f691, %f658, %f3, 0f00000000;
fma.rn.ftz.f32 %f692, %f659, %f4, %f691;
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f660, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r277;
cvt.f32.f16 %f661, high;}
fma.rn.ftz.f32 %f693, %f660, %f5, %f692;
fma.rn.ftz.f32 %f694, %f661, %f6, %f693;
{.reg .f16 low,high;
mov.b32 {low,high},%r279;
cvt.f32.f16 %f662, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r279;
cvt.f32.f16 %f663, high;}
fma.rn.ftz.f32 %f695, %f662, %f7, %f694;
fma.rn.ftz.f32 %f696, %f663, %f8, %f695;
{.reg .f16 low,high;
mov.b32 {low,high},%r281;
cvt.f32.f16 %f664, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r281;
cvt.f32.f16 %f665, high;}
fma.rn.ftz.f32 %f697, %f664, %f9, %f696;
fma.rn.ftz.f32 %f698, %f665, %f10, %f697;
ld.global.v4.u32 {%r283, %r285, %r287, %r289}, [%rd80+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f666, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r283;
cvt.f32.f16 %f667, high;}
fma.rn.ftz.f32 %f699, %f666, %f11, %f698;
fma.rn.ftz.f32 %f700, %f667, %f12, %f699;
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f668, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r285;
cvt.f32.f16 %f669, high;}
fma.rn.ftz.f32 %f701, %f668, %f13, %f700;
fma.rn.ftz.f32 %f702, %f669, %f14, %f701;
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f670, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r287;
cvt.f32.f16 %f671, high;}
fma.rn.ftz.f32 %f703, %f670, %f15, %f702;
fma.rn.ftz.f32 %f704, %f671, %f16, %f703;
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f672, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r289;
cvt.f32.f16 %f673, high;}
fma.rn.ftz.f32 %f705, %f672, %f17, %f704;
fma.rn.ftz.f32 %f706, %f673, %f18, %f705;
ld.global.v4.u32 {%r291, %r293, %r295, %r297}, [%rd80+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f674, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r291;
cvt.f32.f16 %f675, high;}
fma.rn.ftz.f32 %f707, %f674, %f19, %f706;
fma.rn.ftz.f32 %f708, %f675, %f20, %f707;
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f676, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r293;
cvt.f32.f16 %f677, high;}
fma.rn.ftz.f32 %f709, %f676, %f21, %f708;
fma.rn.ftz.f32 %f710, %f677, %f22, %f709;
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f678, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r295;
cvt.f32.f16 %f679, high;}
fma.rn.ftz.f32 %f711, %f678, %f23, %f710;
fma.rn.ftz.f32 %f712, %f679, %f24, %f711;
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f680, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r297;
cvt.f32.f16 %f681, high;}
fma.rn.ftz.f32 %f713, %f680, %f25, %f712;
fma.rn.ftz.f32 %f714, %f681, %f26, %f713;
ld.global.v4.u32 {%r299, %r301, %r303, %r305}, [%rd80+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f682, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r299;
cvt.f32.f16 %f683, high;}
fma.rn.ftz.f32 %f715, %f682, %f27, %f714;
fma.rn.ftz.f32 %f716, %f683, %f28, %f715;
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f684, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r301;
cvt.f32.f16 %f685, high;}
fma.rn.ftz.f32 %f717, %f684, %f29, %f716;
fma.rn.ftz.f32 %f718, %f685, %f30, %f717;
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f686, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r303;
cvt.f32.f16 %f687, high;}
fma.rn.ftz.f32 %f719, %f686, %f31, %f718;
fma.rn.ftz.f32 %f720, %f687, %f32, %f719;
{.reg .f16 low,high;
mov.b32 {low,high},%r305;
cvt.f32.f16 %f688, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r305;
cvt.f32.f16 %f689, high;}
fma.rn.ftz.f32 %f721, %f688, %f33, %f720;
fma.rn.ftz.f32 %f722, %f689, %f34, %f721;
mov.b32 %r306, %f722;
shfl.sync.bfly.b32	%r307|%p32, %r306, 4, 6175, -1;
mov.b32 %f723, %r307;
add.ftz.f32 %f724, %f722, %f723;
mov.b32 %r308, %f724;
shfl.sync.bfly.b32	%r309|%p33, %r308, 2, 6175, -1;
mov.b32 %f725, %r309;
add.ftz.f32 %f726, %f724, %f725;
mov.b32 %r310, %f726;
shfl.sync.bfly.b32	%r311|%p34, %r310, 1, 6175, -1;
mov.b32 %f727, %r311;
add.ftz.f32 %f1577, %f726, %f727;
@%p31 bra $L__BB26_20;
ld.global.u16 %rs6, [%rd11+10];
{ cvt.f32.f16 %f728, %rs6;}
fma.rn.ftz.f32 %f1577, %f1536, %f728, %f1577;
$L__BB26_20:
setp.eq.s32 %p35, %r17, 5;
setp.eq.s64 %p36, %rd25, 0;
add.ftz.f32 %f761, %f1577, 0f40051340;
max.ftz.f32 %f96, %f91, %f761;
selp.f32 %f97, %f1577, %f92, %p35;
add.s64 %rd17, %rd16, %rd66;
add.s64 %rd83, %rd17, %rd63;
ld.global.v4.u32 {%r313, %r315, %r317, %r319}, [%rd83];
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f729, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r313;
cvt.f32.f16 %f730, high;}
fma.rn.ftz.f32 %f762, %f729, %f3, 0f00000000;
fma.rn.ftz.f32 %f763, %f730, %f4, %f762;
{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f731, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r315;
cvt.f32.f16 %f732, high;}
fma.rn.ftz.f32 %f764, %f731, %f5, %f763;
fma.rn.ftz.f32 %f765, %f732, %f6, %f764;
{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f733, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r317;
cvt.f32.f16 %f734, high;}
fma.rn.ftz.f32 %f766, %f733, %f7, %f765;
fma.rn.ftz.f32 %f767, %f734, %f8, %f766;
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f735, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r319;
cvt.f32.f16 %f736, high;}
fma.rn.ftz.f32 %f768, %f735, %f9, %f767;
fma.rn.ftz.f32 %f769, %f736, %f10, %f768;
ld.global.v4.u32 {%r321, %r323, %r325, %r327}, [%rd83+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f737, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r321;
cvt.f32.f16 %f738, high;}
fma.rn.ftz.f32 %f770, %f737, %f11, %f769;
fma.rn.ftz.f32 %f771, %f738, %f12, %f770;
{.reg .f16 low,high;
mov.b32 {low,high},%r323;
cvt.f32.f16 %f739, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r323;
cvt.f32.f16 %f740, high;}
fma.rn.ftz.f32 %f772, %f739, %f13, %f771;
fma.rn.ftz.f32 %f773, %f740, %f14, %f772;
{.reg .f16 low,high;
mov.b32 {low,high},%r325;
cvt.f32.f16 %f741, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r325;
cvt.f32.f16 %f742, high;}
fma.rn.ftz.f32 %f774, %f741, %f15, %f773;
fma.rn.ftz.f32 %f775, %f742, %f16, %f774;
{.reg .f16 low,high;
mov.b32 {low,high},%r327;
cvt.f32.f16 %f743, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r327;
cvt.f32.f16 %f744, high;}
fma.rn.ftz.f32 %f776, %f743, %f17, %f775;
fma.rn.ftz.f32 %f777, %f744, %f18, %f776;
ld.global.v4.u32 {%r329, %r331, %r333, %r335}, [%rd83+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f745, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r329;
cvt.f32.f16 %f746, high;}
fma.rn.ftz.f32 %f778, %f745, %f19, %f777;
fma.rn.ftz.f32 %f779, %f746, %f20, %f778;
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f747, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r331;
cvt.f32.f16 %f748, high;}
fma.rn.ftz.f32 %f780, %f747, %f21, %f779;
fma.rn.ftz.f32 %f781, %f748, %f22, %f780;
{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f749, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r333;
cvt.f32.f16 %f750, high;}
fma.rn.ftz.f32 %f782, %f749, %f23, %f781;
fma.rn.ftz.f32 %f783, %f750, %f24, %f782;
{.reg .f16 low,high;
mov.b32 {low,high},%r335;
cvt.f32.f16 %f751, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r335;
cvt.f32.f16 %f752, high;}
fma.rn.ftz.f32 %f784, %f751, %f25, %f783;
fma.rn.ftz.f32 %f785, %f752, %f26, %f784;
ld.global.v4.u32 {%r337, %r339, %r341, %r343}, [%rd83+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f753, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r337;
cvt.f32.f16 %f754, high;}
fma.rn.ftz.f32 %f786, %f753, %f27, %f785;
fma.rn.ftz.f32 %f787, %f754, %f28, %f786;
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f755, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r339;
cvt.f32.f16 %f756, high;}
fma.rn.ftz.f32 %f788, %f755, %f29, %f787;
fma.rn.ftz.f32 %f789, %f756, %f30, %f788;
{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f757, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r341;
cvt.f32.f16 %f758, high;}
fma.rn.ftz.f32 %f790, %f757, %f31, %f789;
fma.rn.ftz.f32 %f791, %f758, %f32, %f790;
{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f759, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r343;
cvt.f32.f16 %f760, high;}
fma.rn.ftz.f32 %f792, %f759, %f33, %f791;
fma.rn.ftz.f32 %f793, %f760, %f34, %f792;
mov.b32 %r344, %f793;
shfl.sync.bfly.b32	%r345|%p37, %r344, 4, 6175, -1;
mov.b32 %f794, %r345;
add.ftz.f32 %f795, %f793, %f794;
mov.b32 %r346, %f795;
shfl.sync.bfly.b32	%r347|%p38, %r346, 2, 6175, -1;
mov.b32 %f796, %r347;
add.ftz.f32 %f797, %f795, %f796;
mov.b32 %r348, %f797;
shfl.sync.bfly.b32	%r349|%p39, %r348, 1, 6175, -1;
mov.b32 %f798, %r349;
add.ftz.f32 %f1578, %f797, %f798;
@%p36 bra $L__BB26_22;
ld.global.u16 %rs7, [%rd11+12];
{ cvt.f32.f16 %f799, %rs7;}
fma.rn.ftz.f32 %f1578, %f1536, %f799, %f1578;
$L__BB26_22:
setp.eq.s32 %p40, %r17, 6;
setp.eq.s64 %p41, %rd25, 0;
add.ftz.f32 %f832, %f1578, 0f40051340;
max.ftz.f32 %f101, %f96, %f832;
selp.f32 %f102, %f1578, %f97, %p40;
add.s64 %rd85, %rd17, %rd66;
add.s64 %rd87, %rd85, %rd63;
ld.global.v4.u32 {%r351, %r353, %r355, %r357}, [%rd87];
{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f800, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r351;
cvt.f32.f16 %f801, high;}
fma.rn.ftz.f32 %f833, %f800, %f3, 0f00000000;
fma.rn.ftz.f32 %f834, %f801, %f4, %f833;
{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f802, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r353;
cvt.f32.f16 %f803, high;}
fma.rn.ftz.f32 %f835, %f802, %f5, %f834;
fma.rn.ftz.f32 %f836, %f803, %f6, %f835;
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f804, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r355;
cvt.f32.f16 %f805, high;}
fma.rn.ftz.f32 %f837, %f804, %f7, %f836;
fma.rn.ftz.f32 %f838, %f805, %f8, %f837;
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f806, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r357;
cvt.f32.f16 %f807, high;}
fma.rn.ftz.f32 %f839, %f806, %f9, %f838;
fma.rn.ftz.f32 %f840, %f807, %f10, %f839;
ld.global.v4.u32 {%r359, %r361, %r363, %r365}, [%rd87+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r359;
cvt.f32.f16 %f808, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r359;
cvt.f32.f16 %f809, high;}
fma.rn.ftz.f32 %f841, %f808, %f11, %f840;
fma.rn.ftz.f32 %f842, %f809, %f12, %f841;
{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f810, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r361;
cvt.f32.f16 %f811, high;}
fma.rn.ftz.f32 %f843, %f810, %f13, %f842;
fma.rn.ftz.f32 %f844, %f811, %f14, %f843;
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f812, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r363;
cvt.f32.f16 %f813, high;}
fma.rn.ftz.f32 %f845, %f812, %f15, %f844;
fma.rn.ftz.f32 %f846, %f813, %f16, %f845;
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f814, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r365;
cvt.f32.f16 %f815, high;}
fma.rn.ftz.f32 %f847, %f814, %f17, %f846;
fma.rn.ftz.f32 %f848, %f815, %f18, %f847;
ld.global.v4.u32 {%r367, %r369, %r371, %r373}, [%rd87+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f816, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r367;
cvt.f32.f16 %f817, high;}
fma.rn.ftz.f32 %f849, %f816, %f19, %f848;
fma.rn.ftz.f32 %f850, %f817, %f20, %f849;
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f818, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r369;
cvt.f32.f16 %f819, high;}
fma.rn.ftz.f32 %f851, %f818, %f21, %f850;
fma.rn.ftz.f32 %f852, %f819, %f22, %f851;
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f820, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r371;
cvt.f32.f16 %f821, high;}
fma.rn.ftz.f32 %f853, %f820, %f23, %f852;
fma.rn.ftz.f32 %f854, %f821, %f24, %f853;
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f822, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r373;
cvt.f32.f16 %f823, high;}
fma.rn.ftz.f32 %f855, %f822, %f25, %f854;
fma.rn.ftz.f32 %f856, %f823, %f26, %f855;
ld.global.v4.u32 {%r375, %r377, %r379, %r381}, [%rd87+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f824, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r375;
cvt.f32.f16 %f825, high;}
fma.rn.ftz.f32 %f857, %f824, %f27, %f856;
fma.rn.ftz.f32 %f858, %f825, %f28, %f857;
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f826, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r377;
cvt.f32.f16 %f827, high;}
fma.rn.ftz.f32 %f859, %f826, %f29, %f858;
fma.rn.ftz.f32 %f860, %f827, %f30, %f859;
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f828, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r379;
cvt.f32.f16 %f829, high;}
fma.rn.ftz.f32 %f861, %f828, %f31, %f860;
fma.rn.ftz.f32 %f862, %f829, %f32, %f861;
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f830, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r381;
cvt.f32.f16 %f831, high;}
fma.rn.ftz.f32 %f863, %f830, %f33, %f862;
fma.rn.ftz.f32 %f864, %f831, %f34, %f863;
mov.b32 %r382, %f864;
shfl.sync.bfly.b32	%r383|%p42, %r382, 4, 6175, -1;
mov.b32 %f865, %r383;
add.ftz.f32 %f866, %f864, %f865;
mov.b32 %r384, %f866;
shfl.sync.bfly.b32	%r385|%p43, %r384, 2, 6175, -1;
mov.b32 %f867, %r385;
add.ftz.f32 %f868, %f866, %f867;
mov.b32 %r386, %f868;
shfl.sync.bfly.b32	%r387|%p44, %r386, 1, 6175, -1;
mov.b32 %f869, %r387;
add.ftz.f32 %f1579, %f868, %f869;
@%p41 bra $L__BB26_24;
ld.global.u16 %rs8, [%rd11+14];
{ cvt.f32.f16 %f870, %rs8;}
fma.rn.ftz.f32 %f1579, %f1536, %f870, %f1579;
$L__BB26_24:
cvt.s64.s32 %rd88, %r31;
cvt.s64.s32 %rd89, %r30;
cvt.s64.s32 %rd90, %r29;
cvt.s64.s32 %rd91, %r28;
cvt.s64.s32 %rd92, %r27;
cvt.s64.s32 %rd93, %r26;
cvt.s64.s32 %rd94, %r25;
cvt.s64.s32 %rd95, %r23;
setp.eq.s32 %p45, %r17, 7;
cvt.u64.u32 %rd96, %r21;
cvt.u64.u32 %rd97, %r20;
add.ftz.f32 %f1127, %f1579, 0f40051340;
max.ftz.f32 %f1128, %f101, %f1127;
selp.f32 %f1129, %f1579, %f102, %p45;
mov.b32 %r644, %f1128;
shfl.sync.bfly.b32	%r645|%p46, %r644, 8, 31, -1;
mov.b32 %f1130, %r645;
max.ftz.f32 %f1131, %f1128, %f1130;
mov.b32 %r646, %f1131;
shfl.sync.bfly.b32	%r647|%p47, %r646, 16, 31, -1;
mov.b32 %f1132, %r647;
max.ftz.f32 %f1647, %f1131, %f1132;
sub.ftz.f32 %f1133, %f1571, %f1647;
mul.ftz.f32 %f1134, %f1133, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f1135, %f1134;
sub.ftz.f32 %f1136, %f1129, %f1647;
mul.ftz.f32 %f1137, %f1136, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f1569, %f1137;
fma.rn.ftz.f32 %f1613, %f1613, %f1135, %f1569;
st.shared.f32 [%r15], %f1569;
bar.warp.sync -1;
add.s64 %rd98, %rd126, %rd95;
ld.shared.f32 %f1138, [%r24];
mul.wide.u32 %rd99, %r18, 2;
add.s64 %rd100, %rd98, %rd99;
ld.global.v4.u32 {%r389, %r391, %r393, %r395}, [%rd100];
{.reg .f16 low,high;
mov.b32 {low,high},%r389;
cvt.f32.f16 %f871, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r389;
cvt.f32.f16 %f872, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f873, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r391;
cvt.f32.f16 %f874, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f875, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r393;
cvt.f32.f16 %f876, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r395;
cvt.f32.f16 %f877, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r395;
cvt.f32.f16 %f878, high;}
mul.ftz.f32 %f1139, %f1138, %f871;
fma.rn.ftz.f32 %f1140, %f1135, %f1607, %f1139;
mul.ftz.f32 %f1141, %f1138, %f872;
fma.rn.ftz.f32 %f1142, %f1135, %f1606, %f1141;
mul.ftz.f32 %f1143, %f1138, %f873;
fma.rn.ftz.f32 %f1144, %f1135, %f1605, %f1143;
mul.ftz.f32 %f1145, %f1138, %f874;
fma.rn.ftz.f32 %f1146, %f1135, %f1604, %f1145;
mul.ftz.f32 %f1147, %f1138, %f875;
fma.rn.ftz.f32 %f1148, %f1135, %f1603, %f1147;
mul.ftz.f32 %f1149, %f1138, %f876;
fma.rn.ftz.f32 %f1150, %f1135, %f1602, %f1149;
mul.ftz.f32 %f1151, %f1138, %f877;
fma.rn.ftz.f32 %f1152, %f1135, %f1601, %f1151;
mul.ftz.f32 %f1153, %f1138, %f878;
fma.rn.ftz.f32 %f1154, %f1135, %f1600, %f1153;
ld.global.v4.u32 {%r397, %r399, %r401, %r403}, [%rd100+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r397;
cvt.f32.f16 %f879, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r397;
cvt.f32.f16 %f880, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r399;
cvt.f32.f16 %f881, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r399;
cvt.f32.f16 %f882, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f883, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r401;
cvt.f32.f16 %f884, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f885, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r403;
cvt.f32.f16 %f886, high;}
mul.ftz.f32 %f1155, %f1138, %f879;
fma.rn.ftz.f32 %f1156, %f1135, %f1599, %f1155;
mul.ftz.f32 %f1157, %f1138, %f880;
fma.rn.ftz.f32 %f1158, %f1135, %f1598, %f1157;
mul.ftz.f32 %f1159, %f1138, %f881;
fma.rn.ftz.f32 %f1160, %f1135, %f1597, %f1159;
mul.ftz.f32 %f1161, %f1138, %f882;
fma.rn.ftz.f32 %f1162, %f1135, %f1596, %f1161;
mul.ftz.f32 %f1163, %f1138, %f883;
fma.rn.ftz.f32 %f1164, %f1135, %f1595, %f1163;
mul.ftz.f32 %f1165, %f1138, %f884;
fma.rn.ftz.f32 %f1166, %f1135, %f1594, %f1165;
mul.ftz.f32 %f1167, %f1138, %f885;
fma.rn.ftz.f32 %f1168, %f1135, %f1593, %f1167;
mul.ftz.f32 %f1169, %f1138, %f886;
fma.rn.ftz.f32 %f1170, %f1135, %f1592, %f1169;
ld.global.v4.u32 {%r405, %r407, %r409, %r411}, [%rd100+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r405;
cvt.f32.f16 %f887, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r405;
cvt.f32.f16 %f888, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r407;
cvt.f32.f16 %f889, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r407;
cvt.f32.f16 %f890, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r409;
cvt.f32.f16 %f891, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r409;
cvt.f32.f16 %f892, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r411;
cvt.f32.f16 %f893, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r411;
cvt.f32.f16 %f894, high;}
mul.ftz.f32 %f1171, %f1138, %f887;
fma.rn.ftz.f32 %f1172, %f1135, %f1591, %f1171;
mul.ftz.f32 %f1173, %f1138, %f888;
fma.rn.ftz.f32 %f1174, %f1135, %f1590, %f1173;
mul.ftz.f32 %f1175, %f1138, %f889;
fma.rn.ftz.f32 %f1176, %f1135, %f1589, %f1175;
mul.ftz.f32 %f1177, %f1138, %f890;
fma.rn.ftz.f32 %f1178, %f1135, %f1588, %f1177;
mul.ftz.f32 %f1179, %f1138, %f891;
fma.rn.ftz.f32 %f1180, %f1135, %f1587, %f1179;
mul.ftz.f32 %f1181, %f1138, %f892;
fma.rn.ftz.f32 %f1182, %f1135, %f1586, %f1181;
mul.ftz.f32 %f1183, %f1138, %f893;
fma.rn.ftz.f32 %f1184, %f1135, %f1585, %f1183;
mul.ftz.f32 %f1185, %f1138, %f894;
fma.rn.ftz.f32 %f1186, %f1135, %f1584, %f1185;
ld.global.v4.u32 {%r413, %r415, %r417, %r419}, [%rd100+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r413;
cvt.f32.f16 %f895, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r413;
cvt.f32.f16 %f896, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r415;
cvt.f32.f16 %f897, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r415;
cvt.f32.f16 %f898, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r417;
cvt.f32.f16 %f899, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r417;
cvt.f32.f16 %f900, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f901, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r419;
cvt.f32.f16 %f902, high;}
mul.ftz.f32 %f1187, %f1138, %f895;
fma.rn.ftz.f32 %f1188, %f1135, %f1583, %f1187;
mul.ftz.f32 %f1189, %f1138, %f896;
fma.rn.ftz.f32 %f1190, %f1135, %f1582, %f1189;
mul.ftz.f32 %f1191, %f1138, %f897;
fma.rn.ftz.f32 %f1192, %f1135, %f1581, %f1191;
mul.ftz.f32 %f1193, %f1138, %f898;
fma.rn.ftz.f32 %f1194, %f1135, %f1580, %f1193;
mul.ftz.f32 %f1195, %f1138, %f899;
fma.rn.ftz.f32 %f1196, %f1135, %f1608, %f1195;
mul.ftz.f32 %f1197, %f1138, %f900;
fma.rn.ftz.f32 %f1198, %f1135, %f1609, %f1197;
mul.ftz.f32 %f1199, %f1138, %f901;
fma.rn.ftz.f32 %f1200, %f1135, %f1610, %f1199;
mul.ftz.f32 %f1201, %f1138, %f902;
fma.rn.ftz.f32 %f1202, %f1135, %f1611, %f1201;
add.s64 %rd101, %rd126, %rd94;
ld.shared.f32 %f1203, [%r24+16];
add.s64 %rd102, %rd101, %rd99;
ld.global.v4.u32 {%r421, %r423, %r425, %r427}, [%rd102];
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f903, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r421;
cvt.f32.f16 %f904, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r423;
cvt.f32.f16 %f905, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r423;
cvt.f32.f16 %f906, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r425;
cvt.f32.f16 %f907, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r425;
cvt.f32.f16 %f908, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r427;
cvt.f32.f16 %f909, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r427;
cvt.f32.f16 %f910, high;}
fma.rn.ftz.f32 %f1204, %f1203, %f903, %f1140;
fma.rn.ftz.f32 %f1205, %f1203, %f904, %f1142;
fma.rn.ftz.f32 %f1206, %f1203, %f905, %f1144;
fma.rn.ftz.f32 %f1207, %f1203, %f906, %f1146;
fma.rn.ftz.f32 %f1208, %f1203, %f907, %f1148;
fma.rn.ftz.f32 %f1209, %f1203, %f908, %f1150;
fma.rn.ftz.f32 %f1210, %f1203, %f909, %f1152;
fma.rn.ftz.f32 %f1211, %f1203, %f910, %f1154;
ld.global.v4.u32 {%r429, %r431, %r433, %r435}, [%rd102+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r429;
cvt.f32.f16 %f911, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r429;
cvt.f32.f16 %f912, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r431;
cvt.f32.f16 %f913, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r431;
cvt.f32.f16 %f914, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r433;
cvt.f32.f16 %f915, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r433;
cvt.f32.f16 %f916, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r435;
cvt.f32.f16 %f917, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r435;
cvt.f32.f16 %f918, high;}
fma.rn.ftz.f32 %f1212, %f1203, %f911, %f1156;
fma.rn.ftz.f32 %f1213, %f1203, %f912, %f1158;
fma.rn.ftz.f32 %f1214, %f1203, %f913, %f1160;
fma.rn.ftz.f32 %f1215, %f1203, %f914, %f1162;
fma.rn.ftz.f32 %f1216, %f1203, %f915, %f1164;
fma.rn.ftz.f32 %f1217, %f1203, %f916, %f1166;
fma.rn.ftz.f32 %f1218, %f1203, %f917, %f1168;
fma.rn.ftz.f32 %f1219, %f1203, %f918, %f1170;
ld.global.v4.u32 {%r437, %r439, %r441, %r443}, [%rd102+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f919, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r437;
cvt.f32.f16 %f920, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f921, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r439;
cvt.f32.f16 %f922, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r441;
cvt.f32.f16 %f923, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r441;
cvt.f32.f16 %f924, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r443;
cvt.f32.f16 %f925, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r443;
cvt.f32.f16 %f926, high;}
fma.rn.ftz.f32 %f1220, %f1203, %f919, %f1172;
fma.rn.ftz.f32 %f1221, %f1203, %f920, %f1174;
fma.rn.ftz.f32 %f1222, %f1203, %f921, %f1176;
)PTX"
R"PTX(fma.rn.ftz.f32 %f1223, %f1203, %f922, %f1178;
fma.rn.ftz.f32 %f1224, %f1203, %f923, %f1180;
fma.rn.ftz.f32 %f1225, %f1203, %f924, %f1182;
fma.rn.ftz.f32 %f1226, %f1203, %f925, %f1184;
fma.rn.ftz.f32 %f1227, %f1203, %f926, %f1186;
ld.global.v4.u32 {%r445, %r447, %r449, %r451}, [%rd102+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r445;
cvt.f32.f16 %f927, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r445;
cvt.f32.f16 %f928, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r447;
cvt.f32.f16 %f929, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r447;
cvt.f32.f16 %f930, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r449;
cvt.f32.f16 %f931, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r449;
cvt.f32.f16 %f932, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r451;
cvt.f32.f16 %f933, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r451;
cvt.f32.f16 %f934, high;}
fma.rn.ftz.f32 %f1228, %f1203, %f927, %f1188;
fma.rn.ftz.f32 %f1229, %f1203, %f928, %f1190;
fma.rn.ftz.f32 %f1230, %f1203, %f929, %f1192;
fma.rn.ftz.f32 %f1231, %f1203, %f930, %f1194;
fma.rn.ftz.f32 %f1232, %f1203, %f931, %f1196;
fma.rn.ftz.f32 %f1233, %f1203, %f932, %f1198;
fma.rn.ftz.f32 %f1234, %f1203, %f933, %f1200;
fma.rn.ftz.f32 %f1235, %f1203, %f934, %f1202;
add.s64 %rd103, %rd126, %rd93;
ld.shared.f32 %f1236, [%r24+32];
add.s64 %rd104, %rd103, %rd99;
ld.global.v4.u32 {%r453, %r455, %r457, %r459}, [%rd104];
{.reg .f16 low,high;
mov.b32 {low,high},%r453;
cvt.f32.f16 %f935, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r453;
cvt.f32.f16 %f936, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r455;
cvt.f32.f16 %f937, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r455;
cvt.f32.f16 %f938, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r457;
cvt.f32.f16 %f939, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r457;
cvt.f32.f16 %f940, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r459;
cvt.f32.f16 %f941, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r459;
cvt.f32.f16 %f942, high;}
fma.rn.ftz.f32 %f1237, %f1236, %f935, %f1204;
fma.rn.ftz.f32 %f1238, %f1236, %f936, %f1205;
fma.rn.ftz.f32 %f1239, %f1236, %f937, %f1206;
fma.rn.ftz.f32 %f1240, %f1236, %f938, %f1207;
fma.rn.ftz.f32 %f1241, %f1236, %f939, %f1208;
fma.rn.ftz.f32 %f1242, %f1236, %f940, %f1209;
fma.rn.ftz.f32 %f1243, %f1236, %f941, %f1210;
fma.rn.ftz.f32 %f1244, %f1236, %f942, %f1211;
ld.global.v4.u32 {%r461, %r463, %r465, %r467}, [%rd104+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r461;
cvt.f32.f16 %f943, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r461;
cvt.f32.f16 %f944, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r463;
cvt.f32.f16 %f945, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r463;
cvt.f32.f16 %f946, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r465;
cvt.f32.f16 %f947, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r465;
cvt.f32.f16 %f948, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r467;
cvt.f32.f16 %f949, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r467;
cvt.f32.f16 %f950, high;}
fma.rn.ftz.f32 %f1245, %f1236, %f943, %f1212;
fma.rn.ftz.f32 %f1246, %f1236, %f944, %f1213;
fma.rn.ftz.f32 %f1247, %f1236, %f945, %f1214;
fma.rn.ftz.f32 %f1248, %f1236, %f946, %f1215;
fma.rn.ftz.f32 %f1249, %f1236, %f947, %f1216;
fma.rn.ftz.f32 %f1250, %f1236, %f948, %f1217;
fma.rn.ftz.f32 %f1251, %f1236, %f949, %f1218;
fma.rn.ftz.f32 %f1252, %f1236, %f950, %f1219;
ld.global.v4.u32 {%r469, %r471, %r473, %r475}, [%rd104+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r469;
cvt.f32.f16 %f951, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r469;
cvt.f32.f16 %f952, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r471;
cvt.f32.f16 %f953, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r471;
cvt.f32.f16 %f954, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f955, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r473;
cvt.f32.f16 %f956, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f957, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r475;
cvt.f32.f16 %f958, high;}
fma.rn.ftz.f32 %f1253, %f1236, %f951, %f1220;
fma.rn.ftz.f32 %f1254, %f1236, %f952, %f1221;
fma.rn.ftz.f32 %f1255, %f1236, %f953, %f1222;
fma.rn.ftz.f32 %f1256, %f1236, %f954, %f1223;
fma.rn.ftz.f32 %f1257, %f1236, %f955, %f1224;
fma.rn.ftz.f32 %f1258, %f1236, %f956, %f1225;
fma.rn.ftz.f32 %f1259, %f1236, %f957, %f1226;
fma.rn.ftz.f32 %f1260, %f1236, %f958, %f1227;
ld.global.v4.u32 {%r477, %r479, %r481, %r483}, [%rd104+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f959, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r477;
cvt.f32.f16 %f960, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f961, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r479;
cvt.f32.f16 %f962, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f963, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r481;
cvt.f32.f16 %f964, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f965, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r483;
cvt.f32.f16 %f966, high;}
fma.rn.ftz.f32 %f1261, %f1236, %f959, %f1228;
fma.rn.ftz.f32 %f1262, %f1236, %f960, %f1229;
fma.rn.ftz.f32 %f1263, %f1236, %f961, %f1230;
fma.rn.ftz.f32 %f1264, %f1236, %f962, %f1231;
fma.rn.ftz.f32 %f1265, %f1236, %f963, %f1232;
fma.rn.ftz.f32 %f1266, %f1236, %f964, %f1233;
fma.rn.ftz.f32 %f1267, %f1236, %f965, %f1234;
fma.rn.ftz.f32 %f1268, %f1236, %f966, %f1235;
add.s64 %rd105, %rd126, %rd92;
ld.shared.f32 %f1269, [%r24+48];
add.s64 %rd106, %rd105, %rd99;
ld.global.v4.u32 {%r485, %r487, %r489, %r491}, [%rd106];
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f967, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r485;
cvt.f32.f16 %f968, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f969, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r487;
cvt.f32.f16 %f970, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f971, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r489;
cvt.f32.f16 %f972, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f973, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r491;
cvt.f32.f16 %f974, high;}
fma.rn.ftz.f32 %f1270, %f1269, %f967, %f1237;
fma.rn.ftz.f32 %f1271, %f1269, %f968, %f1238;
fma.rn.ftz.f32 %f1272, %f1269, %f969, %f1239;
fma.rn.ftz.f32 %f1273, %f1269, %f970, %f1240;
fma.rn.ftz.f32 %f1274, %f1269, %f971, %f1241;
fma.rn.ftz.f32 %f1275, %f1269, %f972, %f1242;
fma.rn.ftz.f32 %f1276, %f1269, %f973, %f1243;
fma.rn.ftz.f32 %f1277, %f1269, %f974, %f1244;
ld.global.v4.u32 {%r493, %r495, %r497, %r499}, [%rd106+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f975, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r493;
cvt.f32.f16 %f976, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f977, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r495;
cvt.f32.f16 %f978, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f979, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r497;
cvt.f32.f16 %f980, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r499;
cvt.f32.f16 %f981, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r499;
cvt.f32.f16 %f982, high;}
fma.rn.ftz.f32 %f1278, %f1269, %f975, %f1245;
fma.rn.ftz.f32 %f1279, %f1269, %f976, %f1246;
fma.rn.ftz.f32 %f1280, %f1269, %f977, %f1247;
fma.rn.ftz.f32 %f1281, %f1269, %f978, %f1248;
fma.rn.ftz.f32 %f1282, %f1269, %f979, %f1249;
fma.rn.ftz.f32 %f1283, %f1269, %f980, %f1250;
fma.rn.ftz.f32 %f1284, %f1269, %f981, %f1251;
fma.rn.ftz.f32 %f1285, %f1269, %f982, %f1252;
ld.global.v4.u32 {%r501, %r503, %r505, %r507}, [%rd106+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r501;
cvt.f32.f16 %f983, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r501;
cvt.f32.f16 %f984, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r503;
cvt.f32.f16 %f985, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r503;
cvt.f32.f16 %f986, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r505;
cvt.f32.f16 %f987, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r505;
cvt.f32.f16 %f988, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f989, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r507;
cvt.f32.f16 %f990, high;}
fma.rn.ftz.f32 %f1286, %f1269, %f983, %f1253;
fma.rn.ftz.f32 %f1287, %f1269, %f984, %f1254;
fma.rn.ftz.f32 %f1288, %f1269, %f985, %f1255;
fma.rn.ftz.f32 %f1289, %f1269, %f986, %f1256;
fma.rn.ftz.f32 %f1290, %f1269, %f987, %f1257;
fma.rn.ftz.f32 %f1291, %f1269, %f988, %f1258;
fma.rn.ftz.f32 %f1292, %f1269, %f989, %f1259;
fma.rn.ftz.f32 %f1293, %f1269, %f990, %f1260;
ld.global.v4.u32 {%r509, %r511, %r513, %r515}, [%rd106+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r509;
cvt.f32.f16 %f991, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r509;
cvt.f32.f16 %f992, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r511;
cvt.f32.f16 %f993, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r511;
cvt.f32.f16 %f994, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f995, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r513;
cvt.f32.f16 %f996, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
cvt.f32.f16 %f997, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r515;
cvt.f32.f16 %f998, high;}
fma.rn.ftz.f32 %f1294, %f1269, %f991, %f1261;
fma.rn.ftz.f32 %f1295, %f1269, %f992, %f1262;
fma.rn.ftz.f32 %f1296, %f1269, %f993, %f1263;
fma.rn.ftz.f32 %f1297, %f1269, %f994, %f1264;
fma.rn.ftz.f32 %f1298, %f1269, %f995, %f1265;
fma.rn.ftz.f32 %f1299, %f1269, %f996, %f1266;
fma.rn.ftz.f32 %f1300, %f1269, %f997, %f1267;
fma.rn.ftz.f32 %f1301, %f1269, %f998, %f1268;
add.s64 %rd107, %rd126, %rd91;
ld.shared.f32 %f1302, [%r24+64];
add.s64 %rd108, %rd107, %rd99;
ld.global.v4.u32 {%r517, %r519, %r521, %r523}, [%rd108];
{.reg .f16 low,high;
mov.b32 {low,high},%r517;
cvt.f32.f16 %f999, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r517;
cvt.f32.f16 %f1000, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r519;
cvt.f32.f16 %f1001, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r519;
cvt.f32.f16 %f1002, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r521;
cvt.f32.f16 %f1003, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r521;
cvt.f32.f16 %f1004, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f1005, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r523;
cvt.f32.f16 %f1006, high;}
fma.rn.ftz.f32 %f1303, %f1302, %f999, %f1270;
fma.rn.ftz.f32 %f1304, %f1302, %f1000, %f1271;
fma.rn.ftz.f32 %f1305, %f1302, %f1001, %f1272;
fma.rn.ftz.f32 %f1306, %f1302, %f1002, %f1273;
fma.rn.ftz.f32 %f1307, %f1302, %f1003, %f1274;
fma.rn.ftz.f32 %f1308, %f1302, %f1004, %f1275;
fma.rn.ftz.f32 %f1309, %f1302, %f1005, %f1276;
fma.rn.ftz.f32 %f1310, %f1302, %f1006, %f1277;
ld.global.v4.u32 {%r525, %r527, %r529, %r531}, [%rd108+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f1007, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r525;
cvt.f32.f16 %f1008, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r527;
cvt.f32.f16 %f1009, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r527;
cvt.f32.f16 %f1010, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r529;
cvt.f32.f16 %f1011, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r529;
cvt.f32.f16 %f1012, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r531;
cvt.f32.f16 %f1013, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r531;
cvt.f32.f16 %f1014, high;}
fma.rn.ftz.f32 %f1311, %f1302, %f1007, %f1278;
fma.rn.ftz.f32 %f1312, %f1302, %f1008, %f1279;
fma.rn.ftz.f32 %f1313, %f1302, %f1009, %f1280;
fma.rn.ftz.f32 %f1314, %f1302, %f1010, %f1281;
fma.rn.ftz.f32 %f1315, %f1302, %f1011, %f1282;
fma.rn.ftz.f32 %f1316, %f1302, %f1012, %f1283;
fma.rn.ftz.f32 %f1317, %f1302, %f1013, %f1284;
fma.rn.ftz.f32 %f1318, %f1302, %f1014, %f1285;
ld.global.v4.u32 {%r533, %r535, %r537, %r539}, [%rd108+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r533;
cvt.f32.f16 %f1015, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r533;
cvt.f32.f16 %f1016, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r535;
cvt.f32.f16 %f1017, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r535;
cvt.f32.f16 %f1018, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r537;
cvt.f32.f16 %f1019, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r537;
cvt.f32.f16 %f1020, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r539;
cvt.f32.f16 %f1021, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r539;
cvt.f32.f16 %f1022, high;}
fma.rn.ftz.f32 %f1319, %f1302, %f1015, %f1286;
fma.rn.ftz.f32 %f1320, %f1302, %f1016, %f1287;
fma.rn.ftz.f32 %f1321, %f1302, %f1017, %f1288;
fma.rn.ftz.f32 %f1322, %f1302, %f1018, %f1289;
fma.rn.ftz.f32 %f1323, %f1302, %f1019, %f1290;
fma.rn.ftz.f32 %f1324, %f1302, %f1020, %f1291;
fma.rn.ftz.f32 %f1325, %f1302, %f1021, %f1292;
fma.rn.ftz.f32 %f1326, %f1302, %f1022, %f1293;
ld.global.v4.u32 {%r541, %r543, %r545, %r547}, [%rd108+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f1023, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r541;
cvt.f32.f16 %f1024, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f1025, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r543;
cvt.f32.f16 %f1026, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r545;
cvt.f32.f16 %f1027, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r545;
cvt.f32.f16 %f1028, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r547;
cvt.f32.f16 %f1029, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r547;
cvt.f32.f16 %f1030, high;}
fma.rn.ftz.f32 %f1327, %f1302, %f1023, %f1294;
fma.rn.ftz.f32 %f1328, %f1302, %f1024, %f1295;
fma.rn.ftz.f32 %f1329, %f1302, %f1025, %f1296;
fma.rn.ftz.f32 %f1330, %f1302, %f1026, %f1297;
fma.rn.ftz.f32 %f1331, %f1302, %f1027, %f1298;
fma.rn.ftz.f32 %f1332, %f1302, %f1028, %f1299;
fma.rn.ftz.f32 %f1333, %f1302, %f1029, %f1300;
fma.rn.ftz.f32 %f1334, %f1302, %f1030, %f1301;
add.s64 %rd109, %rd126, %rd90;
ld.shared.f32 %f1335, [%r24+80];
add.s64 %rd110, %rd109, %rd99;
ld.global.v4.u32 {%r549, %r551, %r553, %r555}, [%rd110];
{.reg .f16 low,high;
mov.b32 {low,high},%r549;
cvt.f32.f16 %f1031, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r549;
cvt.f32.f16 %f1032, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r551;
cvt.f32.f16 %f1033, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r551;
cvt.f32.f16 %f1034, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r553;
cvt.f32.f16 %f1035, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r553;
cvt.f32.f16 %f1036, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r555;
cvt.f32.f16 %f1037, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r555;
cvt.f32.f16 %f1038, high;}
fma.rn.ftz.f32 %f1336, %f1335, %f1031, %f1303;
fma.rn.ftz.f32 %f1337, %f1335, %f1032, %f1304;
fma.rn.ftz.f32 %f1338, %f1335, %f1033, %f1305;
fma.rn.ftz.f32 %f1339, %f1335, %f1034, %f1306;
fma.rn.ftz.f32 %f1340, %f1335, %f1035, %f1307;
fma.rn.ftz.f32 %f1341, %f1335, %f1036, %f1308;
fma.rn.ftz.f32 %f1342, %f1335, %f1037, %f1309;
fma.rn.ftz.f32 %f1343, %f1335, %f1038, %f1310;
ld.global.v4.u32 {%r557, %r559, %r561, %r563}, [%rd110+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r557;
cvt.f32.f16 %f1039, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r557;
cvt.f32.f16 %f1040, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r559;
cvt.f32.f16 %f1041, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r559;
cvt.f32.f16 %f1042, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r561;
cvt.f32.f16 %f1043, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r561;
cvt.f32.f16 %f1044, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r563;
cvt.f32.f16 %f1045, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r563;
cvt.f32.f16 %f1046, high;}
fma.rn.ftz.f32 %f1344, %f1335, %f1039, %f1311;
fma.rn.ftz.f32 %f1345, %f1335, %f1040, %f1312;
fma.rn.ftz.f32 %f1346, %f1335, %f1041, %f1313;
fma.rn.ftz.f32 %f1347, %f1335, %f1042, %f1314;
fma.rn.ftz.f32 %f1348, %f1335, %f1043, %f1315;
fma.rn.ftz.f32 %f1349, %f1335, %f1044, %f1316;
fma.rn.ftz.f32 %f1350, %f1335, %f1045, %f1317;
fma.rn.ftz.f32 %f1351, %f1335, %f1046, %f1318;
ld.global.v4.u32 {%r565, %r567, %r569, %r571}, [%rd110+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r565;
cvt.f32.f16 %f1047, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r565;
cvt.f32.f16 %f1048, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r567;
cvt.f32.f16 %f1049, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r567;
cvt.f32.f16 %f1050, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r569;
cvt.f32.f16 %f1051, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r569;
cvt.f32.f16 %f1052, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r571;
cvt.f32.f16 %f1053, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r571;
cvt.f32.f16 %f1054, high;}
fma.rn.ftz.f32 %f1352, %f1335, %f1047, %f1319;
fma.rn.ftz.f32 %f1353, %f1335, %f1048, %f1320;
fma.rn.ftz.f32 %f1354, %f1335, %f1049, %f1321;
fma.rn.ftz.f32 %f1355, %f1335, %f1050, %f1322;
fma.rn.ftz.f32 %f1356, %f1335, %f1051, %f1323;
fma.rn.ftz.f32 %f1357, %f1335, %f1052, %f1324;
fma.rn.ftz.f32 %f1358, %f1335, %f1053, %f1325;
fma.rn.ftz.f32 %f1359, %f1335, %f1054, %f1326;
ld.global.v4.u32 {%r573, %r575, %r577, %r579}, [%rd110+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r573;
cvt.f32.f16 %f1055, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r573;
cvt.f32.f16 %f1056, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r575;
cvt.f32.f16 %f1057, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r575;
cvt.f32.f16 %f1058, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r577;
cvt.f32.f16 %f1059, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r577;
cvt.f32.f16 %f1060, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r579;
cvt.f32.f16 %f1061, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r579;
cvt.f32.f16 %f1062, high;}
fma.rn.ftz.f32 %f1360, %f1335, %f1055, %f1327;
fma.rn.ftz.f32 %f1361, %f1335, %f1056, %f1328;
fma.rn.ftz.f32 %f1362, %f1335, %f1057, %f1329;
fma.rn.ftz.f32 %f1363, %f1335, %f1058, %f1330;
fma.rn.ftz.f32 %f1364, %f1335, %f1059, %f1331;
fma.rn.ftz.f32 %f1365, %f1335, %f1060, %f1332;
fma.rn.ftz.f32 %f1366, %f1335, %f1061, %f1333;
fma.rn.ftz.f32 %f1367, %f1335, %f1062, %f1334;
add.s64 %rd111, %rd126, %rd89;
ld.shared.f32 %f1368, [%r24+96];
add.s64 %rd112, %rd111, %rd99;
ld.global.v4.u32 {%r581, %r583, %r585, %r587}, [%rd112];
{.reg .f16 low,high;
mov.b32 {low,high},%r581;
cvt.f32.f16 %f1063, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r581;
cvt.f32.f16 %f1064, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r583;
cvt.f32.f16 %f1065, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r583;
cvt.f32.f16 %f1066, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r585;
cvt.f32.f16 %f1067, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r585;
cvt.f32.f16 %f1068, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r587;
cvt.f32.f16 %f1069, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r587;
cvt.f32.f16 %f1070, high;}
fma.rn.ftz.f32 %f1369, %f1368, %f1063, %f1336;
fma.rn.ftz.f32 %f1370, %f1368, %f1064, %f1337;
fma.rn.ftz.f32 %f1371, %f1368, %f1065, %f1338;
fma.rn.ftz.f32 %f1372, %f1368, %f1066, %f1339;
fma.rn.ftz.f32 %f1373, %f1368, %f1067, %f1340;
fma.rn.ftz.f32 %f1374, %f1368, %f1068, %f1341;
fma.rn.ftz.f32 %f1375, %f1368, %f1069, %f1342;
fma.rn.ftz.f32 %f1376, %f1368, %f1070, %f1343;
ld.global.v4.u32 {%r589, %r591, %r593, %r595}, [%rd112+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r589;
cvt.f32.f16 %f1071, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r589;
cvt.f32.f16 %f1072, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r591;
cvt.f32.f16 %f1073, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r591;
cvt.f32.f16 %f1074, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r593;
cvt.f32.f16 %f1075, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r593;
cvt.f32.f16 %f1076, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r595;
cvt.f32.f16 %f1077, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r595;
cvt.f32.f16 %f1078, high;}
fma.rn.ftz.f32 %f1377, %f1368, %f1071, %f1344;
fma.rn.ftz.f32 %f1378, %f1368, %f1072, %f1345;
fma.rn.ftz.f32 %f1379, %f1368, %f1073, %f1346;
fma.rn.ftz.f32 %f1380, %f1368, %f1074, %f1347;
fma.rn.ftz.f32 %f1381, %f1368, %f1075, %f1348;
fma.rn.ftz.f32 %f1382, %f1368, %f1076, %f1349;
fma.rn.ftz.f32 %f1383, %f1368, %f1077, %f1350;
fma.rn.ftz.f32 %f1384, %f1368, %f1078, %f1351;
ld.global.v4.u32 {%r597, %r599, %r601, %r603}, [%rd112+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r597;
cvt.f32.f16 %f1079, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r597;
cvt.f32.f16 %f1080, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r599;
cvt.f32.f16 %f1081, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r599;
cvt.f32.f16 %f1082, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r601;
cvt.f32.f16 %f1083, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r601;
cvt.f32.f16 %f1084, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r603;
cvt.f32.f16 %f1085, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r603;
cvt.f32.f16 %f1086, high;}
fma.rn.ftz.f32 %f1385, %f1368, %f1079, %f1352;
fma.rn.ftz.f32 %f1386, %f1368, %f1080, %f1353;
fma.rn.ftz.f32 %f1387, %f1368, %f1081, %f1354;
fma.rn.ftz.f32 %f1388, %f1368, %f1082, %f1355;
fma.rn.ftz.f32 %f1389, %f1368, %f1083, %f1356;
fma.rn.ftz.f32 %f1390, %f1368, %f1084, %f1357;
fma.rn.ftz.f32 %f1391, %f1368, %f1085, %f1358;
fma.rn.ftz.f32 %f1392, %f1368, %f1086, %f1359;
ld.global.v4.u32 {%r605, %r607, %r609, %r611}, [%rd112+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r605;
cvt.f32.f16 %f1087, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r605;
cvt.f32.f16 %f1088, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r607;
cvt.f32.f16 %f1089, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r607;
cvt.f32.f16 %f1090, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r609;
cvt.f32.f16 %f1091, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r609;
cvt.f32.f16 %f1092, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r611;
cvt.f32.f16 %f1093, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r611;
cvt.f32.f16 %f1094, high;}
fma.rn.ftz.f32 %f1393, %f1368, %f1087, %f1360;
fma.rn.ftz.f32 %f1394, %f1368, %f1088, %f1361;
fma.rn.ftz.f32 %f1395, %f1368, %f1089, %f1362;
fma.rn.ftz.f32 %f1396, %f1368, %f1090, %f1363;
fma.rn.ftz.f32 %f1397, %f1368, %f1091, %f1364;
fma.rn.ftz.f32 %f1398, %f1368, %f1092, %f1365;
fma.rn.ftz.f32 %f1399, %f1368, %f1093, %f1366;
fma.rn.ftz.f32 %f1400, %f1368, %f1094, %f1367;
add.s64 %rd113, %rd126, %rd88;
ld.shared.f32 %f1401, [%r24+112];
add.s64 %rd114, %rd113, %rd99;
ld.global.v4.u32 {%r613, %r615, %r617, %r619}, [%rd114];
{.reg .f16 low,high;
mov.b32 {low,high},%r613;
cvt.f32.f16 %f1095, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r613;
cvt.f32.f16 %f1096, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r615;
cvt.f32.f16 %f1097, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r615;
cvt.f32.f16 %f1098, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r617;
cvt.f32.f16 %f1099, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r617;
cvt.f32.f16 %f1100, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r619;
cvt.f32.f16 %f1101, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r619;
cvt.f32.f16 %f1102, high;}
fma.rn.ftz.f32 %f1607, %f1401, %f1095, %f1369;
fma.rn.ftz.f32 %f1606, %f1401, %f1096, %f1370;
fma.rn.ftz.f32 %f1605, %f1401, %f1097, %f1371;
fma.rn.ftz.f32 %f1604, %f1401, %f1098, %f1372;
fma.rn.ftz.f32 %f1603, %f1401, %f1099, %f1373;
fma.rn.ftz.f32 %f1602, %f1401, %f1100, %f1374;
fma.rn.ftz.f32 %f1601, %f1401, %f1101, %f1375;
fma.rn.ftz.f32 %f1600, %f1401, %f1102, %f1376;
ld.global.v4.u32 {%r621, %r623, %r625, %r627}, [%rd114+128];
{.reg .f16 low,high;
mov.b32 {low,high},%r621;
cvt.f32.f16 %f1103, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r621;
cvt.f32.f16 %f1104, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r623;
cvt.f32.f16 %f1105, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r623;
cvt.f32.f16 %f1106, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r625;
cvt.f32.f16 %f1107, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r625;
cvt.f32.f16 %f1108, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r627;
cvt.f32.f16 %f1109, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r627;
cvt.f32.f16 %f1110, high;}
fma.rn.ftz.f32 %f1599, %f1401, %f1103, %f1377;
fma.rn.ftz.f32 %f1598, %f1401, %f1104, %f1378;
fma.rn.ftz.f32 %f1597, %f1401, %f1105, %f1379;
fma.rn.ftz.f32 %f1596, %f1401, %f1106, %f1380;
fma.rn.ftz.f32 %f1595, %f1401, %f1107, %f1381;
fma.rn.ftz.f32 %f1594, %f1401, %f1108, %f1382;
fma.rn.ftz.f32 %f1593, %f1401, %f1109, %f1383;
fma.rn.ftz.f32 %f1592, %f1401, %f1110, %f1384;
ld.global.v4.u32 {%r629, %r631, %r633, %r635}, [%rd114+256];
{.reg .f16 low,high;
mov.b32 {low,high},%r629;
cvt.f32.f16 %f1111, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r629;
cvt.f32.f16 %f1112, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r631;
cvt.f32.f16 %f1113, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r631;
cvt.f32.f16 %f1114, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r633;
cvt.f32.f16 %f1115, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r633;
cvt.f32.f16 %f1116, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r635;
cvt.f32.f16 %f1117, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r635;
cvt.f32.f16 %f1118, high;}
fma.rn.ftz.f32 %f1591, %f1401, %f1111, %f1385;
fma.rn.ftz.f32 %f1590, %f1401, %f1112, %f1386;
fma.rn.ftz.f32 %f1589, %f1401, %f1113, %f1387;
fma.rn.ftz.f32 %f1588, %f1401, %f1114, %f1388;
fma.rn.ftz.f32 %f1587, %f1401, %f1115, %f1389;
fma.rn.ftz.f32 %f1586, %f1401, %f1116, %f1390;
fma.rn.ftz.f32 %f1585, %f1401, %f1117, %f1391;
fma.rn.ftz.f32 %f1584, %f1401, %f1118, %f1392;
ld.global.v4.u32 {%r637, %r639, %r641, %r643}, [%rd114+384];
{.reg .f16 low,high;
mov.b32 {low,high},%r637;
cvt.f32.f16 %f1119, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r637;
cvt.f32.f16 %f1120, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r639;
cvt.f32.f16 %f1121, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r639;
cvt.f32.f16 %f1122, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r641;
cvt.f32.f16 %f1123, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r641;
cvt.f32.f16 %f1124, high;}
{.reg .f16 low,high;
mov.b32 {low,high},%r643;
cvt.f32.f16 %f1125, low;}
{.reg .f16 low,high;
mov.b32 {low,high},%r643;
cvt.f32.f16 %f1126, high;}
fma.rn.ftz.f32 %f1583, %f1401, %f1119, %f1393;
fma.rn.ftz.f32 %f1582, %f1401, %f1120, %f1394;
fma.rn.ftz.f32 %f1581, %f1401, %f1121, %f1395;
fma.rn.ftz.f32 %f1580, %f1401, %f1122, %f1396;
fma.rn.ftz.f32 %f1608, %f1401, %f1123, %f1397;
fma.rn.ftz.f32 %f1609, %f1401, %f1124, %f1398;
fma.rn.ftz.f32 %f1610, %f1401, %f1125, %f1399;
fma.rn.ftz.f32 %f1611, %f1401, %f1126, %f1400;
bar.warp.sync -1;
add.s32 %r704, %r704, %r19;
add.s64 %rd127, %rd127, %rd97;
add.s64 %rd126, %rd126, %rd96;
mul.wide.u32 %rd115, %r19, 2;
add.s64 %rd125, %rd125, %rd115;
setp.lt.s32 %p48, %r704, %r703;
mov.f32 %f1571, %f1647;
@%p48 bra $L__BB26_8;
$L__BB26_25:
setp.eq.s64 %p49, %rd26, 0;
setp.ne.s32 %p50, %r13, 0;
or.pred %p51, %p50, %p49;
@%p51 bra $L__BB26_30;
cvta.to.global.u64 %rd116, %rd26;
mul.wide.s32 %rd117, %r4, 4;
add.s64 %rd118, %rd116, %rd117;
ld.global.f32 %f175, [%rd118];
setp.ne.s32 %p52, %r7, 0;
@%p52 bra $L__BB26_30;
max.ftz.f32 %f176, %f175, %f1647;
sub.ftz.f32 %f1403, %f1647, %f176;
mul.ftz.f32 %f177, %f1403, 0f3FB8AA3B;
setp.ne.s32 %p53, %r9, 0;
mov.f32 %f1614, 0f00000000;
@%p53 bra $L__BB26_29;
sub.ftz.f32 %f1404, %f175, %f176;
mul.ftz.f32 %f1405, %f1404, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f1614, %f1405;
$L__BB26_29:
ex2.approx.ftz.f32 %f1406, %f177;
fma.rn.ftz.f32 %f1613, %f1613, %f1406, %f1614;
mul.ftz.f32 %f1607, %f1406, %f1607;
mul.ftz.f32 %f1606, %f1406, %f1606;
mul.ftz.f32 %f1605, %f1406, %f1605;
mul.ftz.f32 %f1604, %f1406, %f1604;
mul.ftz.f32 %f1603, %f1406, %f1603;
mul.ftz.f32 %f1602, %f1406, %f1602;
mul.ftz.f32 %f1601, %f1406, %f1601;
mul.ftz.f32 %f1600, %f1406, %f1600;
mul.ftz.f32 %f1599, %f1406, %f1599;
mul.ftz.f32 %f1598, %f1406, %f1598;
mul.ftz.f32 %f1597, %f1406, %f1597;
mul.ftz.f32 %f1596, %f1406, %f1596;
mul.ftz.f32 %f1595, %f1406, %f1595;
mul.ftz.f32 %f1594, %f1406, %f1594;
mul.ftz.f32 %f1593, %f1406, %f1593;
mul.ftz.f32 %f1592, %f1406, %f1592;
mul.ftz.f32 %f1591, %f1406, %f1591;
mul.ftz.f32 %f1590, %f1406, %f1590;
mul.ftz.f32 %f1589, %f1406, %f1589;
mul.ftz.f32 %f1588, %f1406, %f1588;
mul.ftz.f32 %f1587, %f1406, %f1587;
mul.ftz.f32 %f1586, %f1406, %f1586;
mul.ftz.f32 %f1585, %f1406, %f1585;
mul.ftz.f32 %f1584, %f1406, %f1584;
mul.ftz.f32 %f1583, %f1406, %f1583;
mul.ftz.f32 %f1582, %f1406, %f1582;
mul.ftz.f32 %f1581, %f1406, %f1581;
mul.ftz.f32 %f1580, %f1406, %f1580;
mul.ftz.f32 %f1608, %f1406, %f1608;
mul.ftz.f32 %f1609, %f1406, %f1609;
mul.ftz.f32 %f1610, %f1406, %f1610;
mul.ftz.f32 %f1611, %f1406, %f1611;
mov.f32 %f1647, %f176;
$L__BB26_30:
setp.ne.s32 %p54, %r7, 0;
mov.u32 %r649, _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_max_shared;
add.s32 %r34, %r649, %r63;
mov.u32 %r650, _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r35, %r650, %r63;
@%p54 bra $L__BB26_32;
mov.b32 %r651, -16777217;
st.shared.u32 [%r34], %r651;
mov.b32 %r652, 0;
st.shared.u32 [%r35], %r652;
$L__BB26_32:
bar.sync 0;
setp.ne.s32 %p55, %r9, 0;
@%p55 bra $L__BB26_34;
shl.b32 %r653, %r7, 2;
add.s32 %r655, %r649, %r653;
st.shared.f32 [%r655], %f1647;
$L__BB26_34:
setp.ne.s32 %p56, %r9, 0;
bar.sync 0;
ld.shared.f32 %f1407, [%r34];
mov.b32 %r656, %f1407;
shfl.sync.bfly.b32	%r657|%p57, %r656, 16, 31, -1;
mov.b32 %f1408, %r657;
max.ftz.f32 %f1409, %f1407, %f1408;
mov.b32 %r658, %f1409;
shfl.sync.bfly.b32	%r659|%p58, %r658, 8, 31, -1;
mov.b32 %f1410, %r659;
max.ftz.f32 %f1411, %f1409, %f1410;
mov.b32 %r660, %f1411;
shfl.sync.bfly.b32	%r661|%p59, %r660, 4, 31, -1;
mov.b32 %f1412, %r661;
max.ftz.f32 %f1413, %f1411, %f1412;
mov.b32 %r662, %f1413;
shfl.sync.bfly.b32	%r663|%p60, %r662, 2, 31, -1;
mov.b32 %f1414, %r663;
max.ftz.f32 %f1415, %f1413, %f1414;
mov.b32 %r664, %f1415;
shfl.sync.bfly.b32	%r665|%p61, %r664, 1, 31, -1;
mov.b32 %f1416, %r665;
max.ftz.f32 %f247, %f1415, %f1416;
sub.ftz.f32 %f1417, %f1647, %f247;
mul.ftz.f32 %f1418, %f1417, 0f3FB8AA3B;
ex2.approx.ftz.f32 %f1419, %f1418;
shl.b32 %r666, %r9, 4;
and.b32 %r667, %r666, 1920;
shl.b32 %r668, %r7, 9;
mul.ftz.f32 %f1420, %f1419, %f1607;
mul.ftz.f32 %f1421, %f1419, %f1606;
mul.ftz.f32 %f1422, %f1419, %f1605;
mul.ftz.f32 %f1423, %f1419, %f1604;
mul.ftz.f32 %f1424, %f1419, %f1603;
mul.ftz.f32 %f1425, %f1419, %f1602;
mul.ftz.f32 %f1426, %f1419, %f1601;
mul.ftz.f32 %f1427, %f1419, %f1600;
mul.ftz.f32 %f1428, %f1419, %f1599;
mul.ftz.f32 %f1429, %f1419, %f1598;
mul.ftz.f32 %f1430, %f1419, %f1597;
mul.ftz.f32 %f1431, %f1419, %f1596;
mul.ftz.f32 %f1432, %f1419, %f1595;
mul.ftz.f32 %f1433, %f1419, %f1594;
mul.ftz.f32 %f1434, %f1419, %f1593;
mul.ftz.f32 %f1435, %f1419, %f1592;
mul.ftz.f32 %f1436, %f1419, %f1591;
mul.ftz.f32 %f1437, %f1419, %f1590;
mul.ftz.f32 %f1438, %f1419, %f1589;
mul.ftz.f32 %f1439, %f1419, %f1588;
mul.ftz.f32 %f1440, %f1419, %f1587;
mul.ftz.f32 %f1441, %f1419, %f1586;
mul.ftz.f32 %f1442, %f1419, %f1585;
mul.ftz.f32 %f1443, %f1419, %f1584;
mul.ftz.f32 %f1444, %f1419, %f1583;
mul.ftz.f32 %f1445, %f1419, %f1582;
mul.ftz.f32 %f1446, %f1419, %f1581;
mul.ftz.f32 %f1447, %f1419, %f1580;
mul.ftz.f32 %f1448, %f1419, %f1608;
mul.ftz.f32 %f1449, %f1419, %f1609;
mul.ftz.f32 %f1450, %f1419, %f1610;
mul.ftz.f32 %f1451, %f1419, %f1611;
add.s32 %r669, %r667, %r668;
shl.b32 %r670, %r669, 3;
shl.b32 %r671, %r9, 5;
and.b32 %r672, %r671, 224;
or.b32 %r673, %r672, %r670;
mov.u32 %r674, _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE2KQ;
add.s32 %r675, %r674, %r673;
st.shared.v4.f32 [%r675], {%f1420, %f1421, %f1422, %f1423};
st.shared.v4.f32 [%r675+16], {%f1424, %f1425, %f1426, %f1427};
st.shared.v4.f32 [%r675+256], {%f1428, %f1429, %f1430, %f1431};
st.shared.v4.f32 [%r675+272], {%f1432, %f1433, %f1434, %f1435};
st.shared.v4.f32 [%r675+512], {%f1436, %f1437, %f1438, %f1439};
st.shared.v4.f32 [%r675+528], {%f1440, %f1441, %f1442, %f1443};
st.shared.v4.f32 [%r675+768], {%f1444, %f1445, %f1446, %f1447};
st.shared.v4.f32 [%r675+784], {%f1448, %f1449, %f1450, %f1451};
mul.ftz.f32 %f1452, %f1613, %f1419;
mov.b32 %r676, %f1452;
shfl.sync.bfly.b32	%r677|%p62, %r676, 16, 31, -1;
mov.b32 %f1453, %r677;
add.ftz.f32 %f1454, %f1452, %f1453;
mov.b32 %r678, %f1454;
shfl.sync.bfly.b32	%r679|%p63, %r678, 8, 31, -1;
mov.b32 %f1455, %r679;
add.ftz.f32 %f1456, %f1454, %f1455;
mov.b32 %r680, %f1456;
shfl.sync.bfly.b32	%r681|%p64, %r680, 4, 31, -1;
mov.b32 %f1457, %r681;
add.ftz.f32 %f1458, %f1456, %f1457;
mov.b32 %r682, %f1458;
shfl.sync.bfly.b32	%r683|%p65, %r682, 2, 31, -1;
mov.b32 %f1459, %r683;
add.ftz.f32 %f1460, %f1458, %f1459;
mov.b32 %r684, %f1460;
shfl.sync.bfly.b32	%r685|%p66, %r684, 1, 31, -1;
mov.b32 %f1461, %r685;
add.ftz.f32 %f248, %f1460, %f1461;
@%p56 bra $L__BB26_36;
shl.b32 %r686, %r7, 2;
mov.u32 %r687, _ZZ18flash_attn_ext_vecILi256ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexedE13KQ_sum_shared;
add.s32 %r688, %r687, %r686;
st.shared.f32 [%r688], %f248;
$L__BB26_36:
bar.sync 0;
ld.shared.f32 %f1462, [%r35];
mov.b32 %r689, %f1462;
shfl.sync.bfly.b32	%r690|%p67, %r689, 16, 31, -1;
mov.b32 %f1463, %r690;
add.ftz.f32 %f1464, %f1462, %f1463;
mov.b32 %r691, %f1464;
shfl.sync.bfly.b32	%r692|%p68, %r691, 8, 31, -1;
mov.b32 %f1465, %r692;
add.ftz.f32 %f1466, %f1464, %f1465;
mov.b32 %r693, %f1466;
shfl.sync.bfly.b32	%r694|%p69, %r693, 4, 31, -1;
mov.b32 %f1467, %r694;
add.ftz.f32 %f1468, %f1466, %f1467;
mov.b32 %r695, %f1468;
shfl.sync.bfly.b32	%r696|%p70, %r695, 2, 31, -1;
mov.b32 %f1469, %r696;
add.ftz.f32 %f1470, %f1468, %f1469;
mov.b32 %r697, %f1470;
shfl.sync.bfly.b32	%r698|%p71, %r697, 1, 31, -1;
mov.b32 %f1471, %r698;
add.ftz.f32 %f249, %f1470, %f1471;
mov.u32 %r36, %nctaid.y;
setp.ne.s32 %p72, %r36, 1;
mad.lo.s32 %r699, %r3, %r1, %r2;
mad.lo.s32 %r700, %r699, %r39, %r4;
mad.lo.s32 %r37, %r700, %r36, %r13;
ld.shared.f32 %f1472, [%r15];
add.ftz.f32 %f1473, %f1472, 0f00000000;
ld.shared.f32 %f1474, [%r15+1024];
add.ftz.f32 %f1475, %f1473, %f1474;
ld.shared.f32 %f1476, [%r15+2048];
add.ftz.f32 %f1477, %f1475, %f1476;
ld.shared.f32 %f1478, [%r15+3072];
add.ftz.f32 %f1479, %f1477, %f1478;
ld.shared.f32 %f1480, [%r15+4096];
add.ftz.f32 %f1481, %f1479, %f1480;
ld.shared.f32 %f1482, [%r15+5120];
add.ftz.f32 %f1483, %f1481, %f1482;
ld.shared.f32 %f1484, [%r15+6144];
add.ftz.f32 %f1485, %f1483, %f1484;
ld.shared.f32 %f1486, [%r15+7168];
add.ftz.f32 %f1487, %f1485, %f1486;
ld.shared.f32 %f1488, [%r15+8192];
add.ftz.f32 %f1489, %f1487, %f1488;
ld.shared.f32 %f1490, [%r15+9216];
add.ftz.f32 %f1491, %f1489, %f1490;
ld.shared.f32 %f1492, [%r15+10240];
add.ftz.f32 %f1493, %f1491, %f1492;
ld.shared.f32 %f1494, [%r15+11264];
add.ftz.f32 %f1495, %f1493, %f1494;
ld.shared.f32 %f1496, [%r15+12288];
add.ftz.f32 %f1497, %f1495, %f1496;
ld.shared.f32 %f1498, [%r15+13312];
add.ftz.f32 %f1499, %f1497, %f1498;
ld.shared.f32 %f1500, [%r15+14336];
add.ftz.f32 %f1501, %f1499, %f1500;
ld.shared.f32 %f1502, [%r15+15360];
add.ftz.f32 %f250, %f1501, %f1502;
mov.f32 %f1649, %f250;
@%p72 bra $L__BB26_39;
setp.eq.ftz.f32 %p73, %f249, 0f00000000;
setp.eq.ftz.f32 %p74, %f250, 0f00000000;
and.pred %p75, %p74, %p73;
mov.f32 %f1649, 0f00000000;
@%p75 bra $L__BB26_39;
div.approx.ftz.f32 %f1649, %f250, %f249;
$L__BB26_39:
setp.ne.s32 %p76, %r36, 1;
shl.b32 %r701, %r37, 8;
add.s32 %r702, %r701, %r10;
cvta.to.global.u64 %rd119, %rd28;
mul.wide.u32 %rd120, %r702, 4;
add.s64 %rd21, %rd119, %rd120;
st.global.f32 [%rd21], %f1649;
ld.shared.f32 %f1504, [%r15+512];
add.ftz.f32 %f1505, %f1504, 0f00000000;
ld.shared.f32 %f1506, [%r15+1536];
add.ftz.f32 %f1507, %f1505, %f1506;
ld.shared.f32 %f1508, [%r15+2560];
add.ftz.f32 %f1509, %f1507, %f1508;
ld.shared.f32 %f1510, [%r15+3584];
add.ftz.f32 %f1511, %f1509, %f1510;
ld.shared.f32 %f1512, [%r15+4608];
add.ftz.f32 %f1513, %f1511, %f1512;
ld.shared.f32 %f1514, [%r15+5632];
add.ftz.f32 %f1515, %f1513, %f1514;
ld.shared.f32 %f1516, [%r15+6656];
add.ftz.f32 %f1517, %f1515, %f1516;
ld.shared.f32 %f1518, [%r15+7680];
add.ftz.f32 %f1519, %f1517, %f1518;
ld.shared.f32 %f1520, [%r15+8704];
add.ftz.f32 %f1521, %f1519, %f1520;
ld.shared.f32 %f1522, [%r15+9728];
add.ftz.f32 %f1523, %f1521, %f1522;
ld.shared.f32 %f1524, [%r15+10752];
add.ftz.f32 %f1525, %f1523, %f1524;
ld.shared.f32 %f1526, [%r15+11776];
add.ftz.f32 %f1527, %f1525, %f1526;
ld.shared.f32 %f1528, [%r15+12800];
add.ftz.f32 %f1529, %f1527, %f1528;
ld.shared.f32 %f1530, [%r15+13824];
add.ftz.f32 %f1531, %f1529, %f1530;
ld.shared.f32 %f1532, [%r15+14848];
add.ftz.f32 %f1533, %f1531, %f1532;
ld.shared.f32 %f1534, [%r15+15872];
add.ftz.f32 %f253, %f1533, %f1534;
mov.f32 %f1650, %f253;
@%p76 bra $L__BB26_42;
setp.eq.ftz.f32 %p77, %f249, 0f00000000;
setp.eq.ftz.f32 %p78, %f253, 0f00000000;
and.pred %p79, %p78, %p77;
mov.f32 %f1650, 0f00000000;
@%p79 bra $L__BB26_42;
div.approx.ftz.f32 %f1650, %f253, %f249;
$L__BB26_42:
st.global.f32 [%rd21+512], %f1650;
setp.eq.s32 %p80, %r36, 1;
setp.ne.s32 %p81, %r10, 0;
or.pred %p82, %p80, %p81;
@%p82 bra $L__BB26_44;
cvta.to.global.u64 %rd121, %rd29;
mul.wide.u32 %rd122, %r37, 8;
add.s64 %rd123, %rd121, %rd122;
st.global.v2.f32 [%rd123], {%f247, %f249};
$L__BB26_44:
ret;
}
)PTX"
