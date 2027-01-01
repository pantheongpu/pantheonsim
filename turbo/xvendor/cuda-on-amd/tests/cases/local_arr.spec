@src memory.cu
@cmp out exact
kernel local_arr
grid 16
block 128
buf idx i32 2048 lcg:0:1000000
buf out i32 2048 bytes:0xCD
arg buf idx
arg buf out
arg i32 2048
out out
