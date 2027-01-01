@src asmops.cu
@cmp out exact
kernel carry_chain
grid 8
block 128
buf x u32 4096 lcg:0:4294967295
buf out u32 12288 bytes:0xCD
arg buf x
arg buf out
arg i32 1024
out out
