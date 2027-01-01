@src fpops.cu
@nvcc -ftz=true
@cmp o_add exact
@cmp o_mul exact
@cmp o_fma exact
@cmp o_div exact
@cmp o_sqrt exact
@cmp o_rcp exact
@cmp o_rsqrt ulp
@cmp o_exp ulp
@cmp o_log ulp
@cmp o_sin ulp
@cmp o_cos ulp
@cmp o_exp2 ulp
@cmp o_minmax exact
@cmp o_round exact
@cmp o_f2i exact
@cmp o_i2f exact
@cmp o_cvtd exact
@cmp o_dr0 exact
@cmp o_dr1 exact
@cmp o_dr2 exact
@cmp o_dr3 exact
@cmp o_dr4 exact
@cmp o_dr5 exact
@cmp o_dr6 exact
@cmp o_dr7 exact
@cmp o_cmp exact
kernel fp_ops
grid 16
block 256
buf a f32 4096 edge:-50:50
buf b f32 4096 edge:-5:5
buf c f32 4096 edge:-20:20
buf ia i32 4096 lcg:-2000000000:2000000000
buf o_add f32 4096 bytes:0xCD
buf o_mul f32 4096 bytes:0xCD
buf o_fma f32 4096 bytes:0xCD
buf o_div f32 4096 bytes:0xCD
buf o_sqrt f32 4096 bytes:0xCD
buf o_rcp f32 4096 bytes:0xCD
buf o_rsqrt f32 4096 bytes:0xCD
buf o_exp f32 4096 bytes:0xCD
buf o_log f32 4096 bytes:0xCD
buf o_sin f32 4096 bytes:0xCD
buf o_cos f32 4096 bytes:0xCD
buf o_exp2 f32 4096 bytes:0xCD
buf o_minmax f32 4096 bytes:0xCD
buf o_round f32 4096 bytes:0xCD
buf o_f2i i32 4096 bytes:0xCD
buf o_i2f f32 4096 bytes:0xCD
buf o_cvtd f64 4096 bytes:0xCD
buf o_dr0 f32 4096 bytes:0xCD
buf o_dr1 f32 4096 bytes:0xCD
buf o_dr2 f32 4096 bytes:0xCD
buf o_dr3 f32 4096 bytes:0xCD
buf o_dr4 f32 4096 bytes:0xCD
buf o_dr5 f32 4096 bytes:0xCD
buf o_dr6 f32 4096 bytes:0xCD
buf o_dr7 f32 4096 bytes:0xCD
buf o_cmp f32 4096 bytes:0xCD
arg buf a
arg buf b
arg buf c
arg buf ia
arg buf o_add
arg buf o_mul
arg buf o_fma
arg buf o_div
arg buf o_sqrt
arg buf o_rcp
arg buf o_rsqrt
arg buf o_exp
arg buf o_log
arg buf o_sin
arg buf o_cos
arg buf o_exp2
arg buf o_minmax
arg buf o_round
arg buf o_f2i
arg buf o_i2f
arg buf o_cvtd
arg buf o_dr0
arg buf o_dr1
arg buf o_dr2
arg buf o_dr3
arg buf o_dr4
arg buf o_dr5
arg buf o_dr6
arg buf o_dr7
arg buf o_cmp
arg i32 4096
out o_add o_mul o_fma o_div o_sqrt o_rcp o_rsqrt o_exp o_log o_sin o_cos o_exp2 o_minmax o_round o_f2i o_i2f o_cvtd o_dr0 o_dr1 o_dr2 o_dr3 o_dr4 o_dr5 o_dr6 o_dr7 o_cmp
