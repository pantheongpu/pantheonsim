@src memory.cu
@cmp oi exact
@cmp of exact
@cmp ow exact
kernel call_fn
grid 8
block 256
buf a i32 2048 lcg:-100000:100000
buf x f32 2048 lcg:-4:4
buf oi i32 2048 bytes:0xCD
buf of f32 2048 bytes:0xCD
buf ow u64 2048 bytes:0xCD
arg buf a
arg buf x
arg buf oi
arg buf of
arg buf ow
arg i32 2048
out oi of ow
