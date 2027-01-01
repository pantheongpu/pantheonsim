@src bench.cu
@cmp C exact
kernel gemm_k
grid 4 32
block 32 4
buf A f32 16384 lcg:-1:1
buf B f32 16384 lcg:-1:1
buf C f32 16384 lcg:-1:1
arg i32 128
arg i32 128
arg i32 128
arg f32 1.5
arg f32 0.5
arg buf A
arg buf B
arg buf C
out C
