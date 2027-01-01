@src memory.cu
@cmp out exact
kernel generic_ptr
grid 8
block 128
buf g f32 1024 lcg:-10:10
buf out f32 1024 bytes:0xCD
arg buf g
arg buf out
arg i32 1024
out out
