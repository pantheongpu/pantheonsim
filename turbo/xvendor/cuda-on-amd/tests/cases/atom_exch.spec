@src atomics.cu
@cmp slot invariant
@cmp sumold invariant
kernel atom_exch
grid 16
block 256
buf slot u32 4 zeros
buf sumold u32 4 zeros
buf in u32 4096 lcg:1:1000000
arg buf slot
arg buf sumold
arg buf in
arg i32 4096
out slot sumold
