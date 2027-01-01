@src atomics.cu
@cmp a64 exact
@cmp af exact
@cmp ad exact
@cmp aex invariant
kernel atom_wide
grid 16
block 256
buf a64 u64 4 list:0,0,18446744073709551615,0
buf af f32 4 zeros
buf ad f64 4 zeros
buf aex f32 4 zeros
buf in u32 4096 lcg:0:100000
arg buf a64
arg buf af
arg buf ad
arg buf aex
arg buf in
arg i32 4096
out a64 af ad aex
