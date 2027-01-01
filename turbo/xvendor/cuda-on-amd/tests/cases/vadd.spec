@src vadd.cu
@cmp c exact
kernel vadd
grid 4097
block 256
buf a f32 1048613 lcg:-1000:1000
buf b f32 1048613 lcg:-0.001:0.001
buf c f32 1048613 bytes:0xCD
arg buf a
arg buf b
arg buf c
arg i32 1048613
out c
