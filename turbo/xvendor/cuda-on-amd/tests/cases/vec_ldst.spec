@src memory.cu
@cmp out4 exact
@cmp out2 exact
@cmp outi4 exact
kernel vec_ldst
grid 16
block 256
buf in4 f32 16384 lcg:-100:100
buf out4 f32 16384 bytes:0xCD
buf in2 i32 8192 lcg:-1000:1000
buf out2 i32 8192 bytes:0xCD
buf ini4 i32 16384 lcg:-100000:100000
buf outi4 i32 16384 bytes:0xCD
arg buf in4
arg buf out4
arg buf in2
arg buf out2
arg buf ini4
arg buf outi4
arg i32 4096
out out4 out2 outi4
