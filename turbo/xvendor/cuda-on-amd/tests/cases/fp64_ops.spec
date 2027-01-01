@src fp64.cu
@cmp o_arith exact
@cmp o_div exact
@cmp o_sqrt exact
@cmp o_rcp exact
@cmp o_fma exact
@cmp o_cvt exact
@cmp o_f32 exact
@cmp o_misc exact
@cmp o_cmp exact
kernel fp64_ops
grid 16
block 256
buf a f64 4096 edge:-1000:1000
buf b f64 4096 edge:-30:30
buf c f64 4096 edge:-5000:5000
buf o_arith f64 4096 bytes:0xCD
buf o_div f64 4096 bytes:0xCD
buf o_sqrt f64 4096 bytes:0xCD
buf o_rcp f64 4096 bytes:0xCD
buf o_fma f64 4096 bytes:0xCD
buf o_cvt f64 4096 bytes:0xCD
buf o_f32 f32 4096 bytes:0xCD
buf o_misc f64 4096 bytes:0xCD
buf o_cmp i32 4096 bytes:0xCD
arg buf a
arg buf b
arg buf c
arg buf o_arith
arg buf o_div
arg buf o_sqrt
arg buf o_rcp
arg buf o_fma
arg buf o_cvt
arg buf o_f32
arg buf o_misc
arg buf o_cmp
arg i32 4096
out o_arith o_div o_sqrt o_rcp o_fma o_cvt o_f32 o_misc o_cmp
