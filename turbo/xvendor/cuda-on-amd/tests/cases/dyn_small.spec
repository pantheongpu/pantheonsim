@src memory.cu
@cmp ob8 exact
@cmp os16 exact
@cmp o32 exact
kernel dyn_small
grid 8
block 128
shared 128
buf b8 u8 1024 lcg:0:255
buf s16 i16 1024 lcg:-30000:30000
buf u16 u16 1024 lcg:0:65535
buf ob8 u8 1024 bytes:0xCD
buf os16 i16 1024 bytes:0xCD
buf o32 u32 1024 bytes:0xCD
arg buf b8
arg buf s16
arg buf u16
arg buf ob8
arg buf os16
arg buf o32
arg i32 1024
out ob8 os16 o32
