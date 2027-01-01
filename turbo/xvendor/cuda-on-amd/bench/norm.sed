# norm.sed -- the ONLY normalisation applied to benchmark stdout before comparing machines. It drops lines whose content is
# device identity or wall-clock time by design; everything else is compared byte for byte.
/^setting device [0-9]* with name /d
/Time consumed(ms)/d
/^Time total (including memory transfers)/d
/^Time for CUDA kernels/d
/^Exec: /d
/^Total Device found/d
/^Device Name/d
/^\*\*\*\*\*\*\*\*\*/d
/^Total Global Memory/d
/^Shared memory available per block/d
/^Number of registers per thread block/d
/^Warp size in threads/d
/^Memory Pitch/d
/^Maximum threads per block/d
/^Maximum Thread Dimension/d
/^Total constant memory/d
/^CUDA ver /d
/^Clock rate/d
/^Texture Alignment/d
/^Device Overlap/d
/^Number of Multi processors/d
