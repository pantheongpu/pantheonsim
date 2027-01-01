@src asmops.cu
@cmp out exact
@cmp flag exact
kernel cache_ops
grid 8
block 128
buf in f32 1024 lcg:-10:10
buf out f32 1024 bytes:0xCD
buf flag i32 1024 bytes:0xCD
arg buf in
arg buf out
arg buf flag
arg i32 1024
out out flag
