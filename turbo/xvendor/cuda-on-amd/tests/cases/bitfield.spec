@src asmops.cu
@cmp out exact
kernel bitfield
grid 8
block 128
buf x u32 1024 lcg:0:4294967295
buf y i32 1024 lcg:-2000000000:2000000000
buf out u32 5120 bytes:0xCD
arg buf x
arg buf y
arg buf out
arg i32 1024
out out
