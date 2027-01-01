@src memory.cu
@cmp o1 exact
@cmp o2 exact
@cmp sym_d_counter exact
kernel const_mem
grid 8
block 256
sym c_tab f32 16 lcg:-3:3
buf idx i32 2048 lcg:0:1000
buf o1 f32 2048 bytes:0xCD
buf o2 i32 2048 bytes:0xCD
arg buf idx
arg buf o1
arg buf o2
arg i32 2048
out o1 o2
outsym d_counter i32 1
