@src intops.cu
@cmp o1 exact
@cmp o2 exact
@cmp o3 exact
@cmp o4 exact
kernel int_ops
grid 8
block 256
buf u u32 2048 lcg:0:4294967295
buf s i32 2048 lcg:-2000000000:2000000000
buf w u64 2048 lcg:0:4294967295
buf o1 u32 2048 bytes:0xCD
buf o2 i32 2048 bytes:0xCD
buf o3 u64 2048 bytes:0xCD
buf o4 u32 2048 bytes:0xCD
arg buf u
arg buf s
arg buf w
arg buf o1
arg buf o2
arg buf o3
arg buf o4
arg i32 2048
out o1 o2 o3 o4
