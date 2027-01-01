@src bench.cu
@cmp out exact
kernel reduce256
grid 257
block 256
buf in f32 65636 lcg:-1:1
buf out f32 257 bytes:0xCD
arg buf in
arg buf out
arg i32 65636
out out
