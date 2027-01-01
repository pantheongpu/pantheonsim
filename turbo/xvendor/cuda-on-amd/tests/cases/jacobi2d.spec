@src bench.cu
@cmp B exact
kernel jacobi2d
grid 5 33
block 32 4
buf A f32 16900 lcg:-10:10
buf B f32 16900 zeros
arg i32 130
arg buf A
arg buf B
out B
