@src bench.cu
@cmp out exact
kernel scan_blk
grid 40
block 256
buf in i32 10000 lcg:-100:100
buf out i32 10000 bytes:0xCD
arg buf in
arg buf out
arg i32 10000
out out
