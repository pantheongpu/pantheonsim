@src atomics.cu
@cmp acc exact
@cmp sacc exact
@cmp hist exact
kernel atom_int
grid 64
block 256
buf acc u32 16 list:0,4294967295,0,4294967295,0,0,0,9,0,0,0
buf sacc i32 4 list:0,2147483647,-2147483648
buf hist u32 64 zeros
buf in u32 16384 lcg:0:100000
arg buf acc
arg buf sacc
arg buf hist
arg buf in
arg i32 16384
out acc sacc hist
