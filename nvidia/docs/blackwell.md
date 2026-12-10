# Blackwell (sm_100a): Tensor Memory and tcgen05

A simulated B200 (`VGPU_GPU=nvidia/b200`, compute capability 10.0) runs code
built for `sm_100a` or `sm_100f` that uses the fifth-generation tensor core:
Tensor Memory, `tcgen05.*`, and what CUTLASS's SM100 kernels need around them
(cluster launch control, TMA's `.cta_group::2` and the wider swizzle atoms).
Everything here follows the PTX ISA's text and figures (section 9.7.18); none
of it comes from looking at how NVIDIA's hardware or libraries do it inside.

## Tensor Memory

Each CTA has 128 lanes by 512 columns of 32-bit cells. `tcgen05.alloc` hands
out a power-of-two run of at least 32 columns (any multiple of 32 with
`.exclusive`) and writes its address -- lane 0, the first column -- to shared
memory. Where in the 512 columns a run goes is not documented; here it is the
lowest free run aligned to its size, and a kernel uses the address it is given.
Contents start at zero, as shared memory does here; on hardware they are
undefined.

With `.cta_group::2` the two CTAs of a pair (cluster ranks differing in the
last bit) allocate together: the first warp to arrive allocates the same
columns in both, and the peer's warp takes that allocation when it gets there.
Deallocation pairs the same way.

Checked, because each is a bug the hardware would not report clearly:

- a block that exits with columns still allocated (the ISA requires a
  `tcgen05.dealloc` first);
- a `tcgen05.ld`/`st` outside the warp's quarter of the lanes (warp `w` of a
  warpgroup reaches lanes `32(w%4)` to `32(w%4)+31`), or into columns no
  allocation covers;
- an allocation after `tcgen05.relinquish_alloc_permit`;
- a `.cta_group::2` operation in a CTA with no peer.

An allocation that does not fit blocks, as the ISA says `tcgen05.alloc` may: the
warp retries until another warp's `tcgen05.dealloc` frees enough columns (in a CTA
pair, the peer's too). When no other warp that could free them is still running it
is a deadlock, and says so instead of hanging.

## tcgen05.ld and tcgen05.st

All five shapes -- `.32x32b`, `.16x64b`, `.16x128b`, `.16x256b` and
`.16x32bx2` -- with `.x1` to `.x128`, and `.pack::16b`/`.unpack::16b`. Each
thread's registers go where figures 186-190 put them. For `.16x32bx2` the
figure draws the second half-warp at lanes 16-31, but the text says the shape
accesses 16 lanes and CUTLASS's copy traits agree: threads 16-31 use lanes
0-15 at `immHalfSplitoff` columns further on.

## tcgen05.mma

One thread issues a whole `M x N x K` product; every active thread that
reaches the instruction issues its own, which is what single-thread semantics
means (CUTLASS elects one).

- Kinds: `.kind::f16` (f16 and bf16 into f16 or f32), `.kind::tf32`,
  `.kind::f8f6f4` (e4m3, e5m2, e2m3, e3m2, e2m1), `.kind::i8` (s8/u8 into
  s32, with the saturate bit), and the block-scaled `.kind::mxf8f6f4`,
  `mxf4` and `mxf4nvf4` (below).
- The 6- and 4-bit types of `.kind::f8f6f4` sit 16 to a 16-byte group in
  shared memory, packed from the group's start with the rest padding (the
  layouts `tcgen05.cp` calls `.b6x16_p32` and `.b4x16_p64`); MN-major, the
  same groups run along M or N (Table 62 allows the transpose except at
  sm_107's dense K = 64, and never for the `mxf4` kinds). In Tensor Memory each takes an 8-bit container: fp6 in bits 0-5,
  fp4 in bits 2-5 (figure 202). Under `.kind::mxf4*`, fp4 is packed two to
  a byte in both. The OCP MX types have no infinities or NaNs.
- Shapes: `.cta_group::1` with M = 64 or 128, and `.cta_group::2` with M = 128
  or 256; N from the instruction descriptor.
- D's placement is the data-path layout of 9.7.18.10.5: layout D (M = 128,
  lane = row), F (M = 64, rows in lanes 0-15 or 16-31 of each quarter), A
  (M = 256 over a pair, 128 rows each) and B (M = 128 over a pair, 64 rows
  each, the upper half of N in lanes 64-127 at the same columns). An f16 D is
  one half in the low 16 bits of its cell.
- Over a pair, each CTA supplies half of A's rows and half of B's columns
  from its own shared memory at the descriptor's offsets.
- A can come from Tensor Memory (`[a-tmem]`), packed 32 bits to a column. It
  is read from the lane each D row is written to, so layout B's duplicated A
  must really be in both halves, as on the hardware.
- `enable-input-d`, `scale-input-d`, `disable-output-lane` (one CTA), and the
  instruction descriptor's negate and transpose bits.
- Shared-memory descriptors: the canonical layouts of 9.7.18.3.3 with no
  swizzle, or 32-, 64- or 128-byte swizzles, including the 128-byte swizzle in
  32-byte atoms (mode 1, CuTe's `Swizzle<2,5,2>`). A nonzero base offset and
  the absolute leading-dimension mode (sm_103a) are refused.

Numerics are wgmma's: every product of these input types is exact in f32 and
the sum is kept in f32, in K order. The ISA does not say how tf32 inputs are
narrowed for tcgen05; they are truncated to tf32 as it says for wgmma.

### Block scaling

`.block_scale` (9.7.18.10.7) multiplies each block of K by a scale factor of
A's row and one of B's column: `D = sum (A * SA) * (B * SB) (+ D)`, into f32.

- `.kind::mxf8f6f4`: one UE8M0 factor per 32 of K (`.scale_vec::1X`).
- `.kind::mxf4`: two UE8M0 factors, blocks of 32 (`2X`), K = 64.
- `.kind::mxf4nvf4`: `2X` with UE8M0, or `4X` (blocks of 16) with UE8M0 or
  UE4M3. UE8M0 is `2^(v - 127)` (255 is NaN); UE4M3 is e4m3 without a sign.
- The instruction descriptor is Table 52/53's: SFB_ID in bits 4-5, the scale
  type from bit 23, M / 128 in bits 27-28, SFA_ID in bits 29-30.
- Factors come from Tensor Memory at `[scale-A-tmem]` and `[scale-B-tmem]`:
  row m's j-th in byte `SF_ID + j` of lane `m % 32`, column `address + m /
  32` (B's column n likewise). The ISA shows them in every 32-lane partition,
  where `tcgen05.cp .32x128b.warpx4` puts them, and each D row reads the
  copy in its own partition.
- Refused by name as sm_107's: UE5M3 factors, UE4M3 with `.block32`, the
  128-lane scale layout (bit 26) and the larger K of bits 3 and 31.

### Sparse A: tcgen05.mma.sp

`tcgen05.mma.sp` (9.7.18.10.9) doubles K and reads A as M x K/2: each chunk
of a row keeps half of its elements, placed by a 4-bit metadata field -- 2:4
(two 2-bit positions, low first) for most kinds, 1:2 for tf32 (0b0100 or
0b1110), and 4:8 in pairs for `mxf4`/`mxf4nvf4` (sparsity version v0). The
instruction descriptor's bit 2 must say sparse. The metadata matrix is in
Tensor Memory at `[sp-meta-tmem]`, laid out as figures 287-292 draw it, each
32-lane partition holding its own rows:

- `.kind::f16` and `tf32`: rows r and r + 8 share a lane (r's fields in bits
  0-15), the upper half of K eight lanes further on, and the sparsity
  selector (0 or 1) picks the column. Selectors 2 and 3 are refused: the
  figures show only 0 and 1.
- The 8-bit kinds: row r in lane r, sixteen fields over two columns. The
  selector must be 0 (`i8`, `f8f6f4`) or is taken as 0 (the `mx` kinds).

For M = 64 the metadata starts at D's lane (0 or 16). With block scaling a
sparse `mxf4` K = 128 keeps the counts of its aliases -- `.block32` is 2X
and `.block16` 4X "when K = 64 or 128" -- so each factor covers 64 or 32
of K. (Table 68's six- and eight-factor rows are sm_103/107's larger K,
which is refused; CUTLASS's sparse nvf4 GEMMs issue `.block16` over
K = 128 with one factor per 32, which is what settled the reading.)

### Weight-stationary: tcgen05.mma.ws

`.ws` is `.cta_group::1` only, for `.kind::f16`, `tf32`, `f8f6f4` and `i8`,
at M = 32, 64 or 128 by N = 64, 128 or 256 (N up to 128 with `.sp`), per
Table 48.

- **Where D goes.** Below M = 128, `.ws` spreads N over the lanes the rows
  leave idle:
  - Layout E (M = 64) puts N's upper half in lanes 64-127, at the same
    columns.
  - Layout G (M = 32) puts N's four quarters in the four warps' lanes.
  - M = 128 is layout D.

  Figures 219 and 223 draw them that way, and so do CUTLASS's `tmem_frg_ws`
  and tilelang's layouts. Figures 220 and 224 address the regions at lanes 0
  and 32, but a warp reaches only its own quarter of the lanes, so those
  addresses can only be a slip in the figures.
- **The zero-column mask descriptor** (9.7.18.4.3) is the optional last
  operand.
  - It zeroes whole columns of B, and MMA column n reads B's column
    n + shift.
  - Each sub-mask (one per N/1, N/2 or N/4 columns as M is 128, 64 or 32) is a
    first run of `fs_i`'s value, `sc_i` bits short, then alternating runs.
  - The ISA's four worked examples make a run of 1s (zeroed columns) Skip
    Span + 1 long and a run of 0s Use Span + 1 long, as the names say. Table
    54's one-line descriptions have the two the other way round; the examples
    are what is followed here.
  - A start count that skips a whole first run is refused, because no example
    shows one. So is a shift over 32 (16 at M = 32).
- **Collector buffers.** `.collector::b0-b3::fill/use/lastuse/discard`
  (default `b0::discard`) give the tensor core permission to keep B. Reuse
  is optional on the hardware, so B is read from shared memory every time,
  which is one of the allowed behaviours.
  - What is checked: a `::use` or `::lastuse` must follow a fill of the same
    B (descriptor, type, transpose, N) that no `::lastuse` or `::discard` has
    ended.
  - Otherwise the hardware may multiply by whatever the buffer holds, so this
    stops with an error.
  - The instruction descriptor's bits 30-31 (the most shift a reuse may use)
    are accepted.
- **Not drawn by the ISA, and refused:**
  - A from Tensor Memory below M = 128: layouts E and G are D's layouts, not
    A's.
  - `.ws.sp` below M = 128: figures 287-292 place the metadata for M = 64
    without `.ws` and for M >= 128 only.

  Both are allowed at M = 128, where the layouts are the usual ones.

### tcgen05.cp

One thread copies a matrix from shared memory (a descriptor, K-major, no
swizzle) into Tensor Memory: `.128x256b`, `.4x256b`, `.128x128b` row by row
from the address's lane, `.32x128b.warpx4` into all four 32-lane quarters,
and `.64x128b.warpx2` -- `::02_13` puts row r at lanes r and r + 64,
`::01_23` at 64(r / 32) + r % 32 and 32 lanes on, so each warp of a pair
holds the same 32 rows. The ISA says only that each warp of a pair receives
half; the halves are CuTe's, whose UTCCP 2x64dp copy traits lay the
destination out that way. It completes at once, like `mma`. With
`.b8x16.b4x16_p64` / `.b6x16_p32` each 16-byte group of packed fp4 / fp6
is decompressed into sixteen bytes, fp4 in bits 2-5 and fp6 in bits 0-5
(figures 197-201).

### tcgen05.shift

`tcgen05.shift.down` moves rows 0-30 of the 32 lanes at its (32-aligned)
address down one row, 256 bits (eight columns) each -- the implicit
`.31x256b` shape of 9.7.18.2.3; row 0 is left as it was. One thread
issues it, for its CTA or both of a pair.

### Blackwell Ultra (sm_103a, the B300)

A simulated B300 (`VGPU_GPU=nvidia/b300`, compute capability 10.3) runs
`sm_103a` code as the B200 runs `sm_100a` code, plus what CUTLASS's SM103
kernels use:

- **K = 96 for `.kind::mxf4` and `.kind::mxf4nvf4`.** Instruction descriptor
  bit 31, dense only, on an `sm_103a` module (9.7.18.2.1.1).
  - `.block32` gives three scale factors a row and `.block16` six (Table 68).
  - A row's factors are one byte stream from byte SF_ID. Byte b is byte b % 4
    of the row's column, `stride` columns further on for each four bytes. The
    stride is 4, or 8 for a B of more than 128 columns (figures 243-275).
    Below four bytes this is every other size's layout.
  - `.block16` takes SF_ID 0 or 2 there, and the `.scale_vec::NX` spellings
    name no K = 96 form.
  - Sparse A with bit 31 (a K of 192) is refused: CuTe's descriptor calls it
    invalid, and the ISA's note names only K = 96.
- **The absolute leading-dimension address** (shared-memory descriptor bit
  52, 9.7.18.4.1).
  - For a swizzled K-major operand, a row's bytes run to the end of its
    swizzle row, then continue at the same row of the atom at that address.
  - CUTLASS's SM103 kernels step K = 96 fp4 blocks (48 bytes) through
    128-byte buffers, so every third block straddles two buffers. They set
    the field to the next buffer's start.
  - Other operand layouts are refused, since the ISA doesn't say what the
    mode means for them.
- **`tcgen05.ld.red`** (sm_103f and later in the family, not sm_100).
  - It loads as `tcgen05.ld` does, at `.32x32b` or `.16x32bx2`, `.x2` or
    more, and reduces each thread's loaded values into `redval`.
  - The operation is min or max over f32, or over u32/s32.
  - f32 follows `min`/`max` (9.7.3.11-12): -0.0 is below +0.0, and a NaN is
    ignored unless `.NaN`, which gives the canonical NaN. `.abs` compares
    magnitudes.
  - `.spcompress` (sm_107) is refused.
- **What stays refused:** sm_107's forms.

The profile's SM count (148) is unverified. NVIDIA gives "up to 160 SMs ...
available SM count varies by SKU". The PCI device (0x3182, "B300 SXM6 AC")
is from the name table in NVIDIA's open kernel modules.

### When things complete

The asynchronous operations -- `mma`, `ld`, `st` -- complete when they are
issued. The ISA lets them complete any time up to their `tcgen05.commit` or
`tcgen05.wait`, and at once is one of the allowed orders; the fences and waits
then have nothing left to order. `tcgen05.commit` arrives on its mbarrier
straight away, on every CTA its mask names with `.multicast::cluster`. The
consequence is the same as for wgmma: a kernel that reads an accumulator
before waiting for it is not caught here.

## Around the tensor core

- **Cluster launch control.** `clusterlaunchcontrol.try_cancel` takes the next
  cluster (or block, without clusters) that has not started in the range the
  running host thread is working through; it then never launches, and the
  canceller gets its first CTA's coordinates. With nothing left to take, the
  request fails, as it does on a device with nothing pending. This exercises
  the persistent loop of CUTLASS's SM100 scheduler rather than letting every
  tile run as its own cluster. The 16-byte response is this engine's own
  encoding; the ISA calls it opaque.
- **`.b128` registers.** A `.reg .b128` is held as two 64-bit registers;
  `ld`/`st` `.b128` move both halves, and `query_cancel` reads them.
- **TMA `.cta_group::2`.** A copy may complete on the barrier in its
  destination's peer CTA, and a multicast one signals, for each destination,
  whichever CTA of its pair has the barrier's rank parity.
- **TMA `.tile::gather4` / `.tile::scatter4`.** Four rows of a 2D tensor at
  one x (`{x, row0, row1, row2, row3}`, as CUTLASS issues them), one row-high
  box each, packed one after another in shared memory.
- **Packed sub-byte tensors.** Maps of `16U4_ALIGN8B`, `16U4_ALIGN16B` and
  `16U6_ALIGN16B` (the ISA's `.b4x16`, `.b4x16_p64`, `.b6x16_p32`), with
  cuda.h's rules for each. Global memory holds the values packed; a copy
  moves sixteen at a time, into 8 bytes of shared memory for `.b4x16` and a
  16-byte slot for the others -- the packed bytes first, the padding left as
  it was, as the ISA calls it uninitialized. The barrier completes the
  packed bytes (12 a group of fp6, not 16): CUTLASS's block-scaled kernels
  expect exactly that and never finish otherwise. A store of type 15 is
  `.b6p2x16`: sixteen bytes with the value in bits 0-5, packed into twelve.
  `.b4x16_p64` cannot be stored, the padded types' first coordinate must be
  a multiple of 128, and a `.b4x16` copy that does not start on a group of
  sixteen is refused.
- **Swizzle atoms.** Tensor maps accept `CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B`
  and `_ATOM_64B` ("swizzle 32B/64B chunks within 128B span"), and
  `tensormap.replace` their atomicity field. The `_FLIP_8B` variant is refused.

## Rubin (sm_107): PTX ISA 9.4

A simulated Rubin (`VGPU_GPU=nvidia/vr200`, compute capability 10.7) runs PTX for
`sm_107a` and `sm_107f`. None of this is checked against a card -- CUDA 13.2's ptxas
has no sm_107 target and there is no such GPU -- so each form is written from the
ISA's text and its figures, and its tests (`tests/unit/test_rubin.cpp`, and the
`ti16` and `spcompress` tests of `tests/unit/test_blackwell.cpp`) are the ISA's own
examples or cases it states. There is no SASS for these forms; the PTX engine runs
them.

- **`tcgen05.mma.kind::ti16`** (and `.sp`, `.ws`): 16-bit `s1z4m11` elements -- a
  sign, four zero bits and eleven bits of magnitude, range -2047..2047, read as sign
  and magnitude -- into `s32`, K = 16 (32 sparse), the shapes of Table 48. Negate and
  transpose are allowed, saturation is not (the instruction descriptor's bit 3 must
  be 0); the accumulator wraps. Its sparse metadata is `.kind::f16`'s (figures
  287-290).
- **`tcgen05.ld{.red}.spcompress`**: the `.32x32b.xN` (N from 4) load of f32 columns
  compressed 2:4 on the way into registers -- see `spcompress` below, with the rowop
  (`.max`/`.min`, `.abs`) as the selection. `cdata` is N/2 registers, `mdata` N/32 (two
  bits an index, low first). With `.red` the reduction covers the whole load, and
  `.NaN` applies to it alone.
- **`spcompress` / `spdecompress`** (9.7.10.30-31), as figures 43 and 44 draw them: of
  each four elements, the two the descriptor's selection keeps, in index order, with
  their indices in `mdata` a nibble (`.b4`) or two bits (`.b2`) each, low first; a NaN
  is always kept, -0.0 is below +0.0, and where the ISA leaves ties to the
  implementation the lower index goes first. `spdecompress` takes every `.sp::N:M`
  factor of the ISA; an index past M is dropped (the ISA says that case is
  implementation-specific).
- **`cvt`**: `.rz` to the fp8, fp6 and fp4 types, `.pzo` (a -0.0 result becomes +0.0),
  and `.scaled::n1::ue8m0` (one scale factor, the low byte, divides both inputs).
- **The packed integer forms**: `add{.sat}`, `sub{.sat}`, `neg`, `min`/`max{.relu}` and
  `set.CmpOp` on `.u8x4`, `.s8x4`, `.u16x2` and `.s16x2`, a lane at a time.
  The SASS engine matches the PTX one on sm_120f (checked against a host loop in
  `packed_int_forms`; the card here is sm_86, so these forms are derived from the
  documentation, not checked against a card).
- **Four-wide narrow-float arithmetic** (9.7.6, sm_100a and sm_103a): `add`, `sub`,
  `mul` and `fma` with `.rn` and `.satfinite`, destination `.e5m2x4` or `.e4m3x4`,
  sources of any of `.e5m2x4`, `.e4m3x4`, `.e3m2x4`, `.e2m3x4`, `.e2m1x4`,
  `.e2m1p4x4`, `.ue8m0x4`. Each lane is combined exactly and rounded once, so `fma`
  is fused; without `.satfinite` an e4m3 result past 448 is NaN and an e5m2 one
  infinity. Derived from documentation, not checked against a card: ptxas of CUDA 13.2
  rejects these forms ('Unexpected instruction types'), so there is no SASS for the
  SASS engine to run; the PTX interpreter is the only engine for them.

Refused by name, and why:

- **`.ashift`**, still: the ISA 9.4 says no more about it than 9.2 did.
- **`cvt.rs` to the x4 types**: figures 41 and 42 give a and b, e and f one shared field
  of random bits each, without saying how a pair splits it.
- **`.ue5m3x2`** and the UE5M3 scale type: the ISA gives the format's width and its NaN
  but not its exponent bias.
- **`decompress::lut::b`**: the packing of the three-bit indices in shared memory, the
  lookup table's place in Tensor Memory and the compressed matrix's descriptor are only
  in figures 279-282.

## PTX ISA 9.5

Each addition is taken with the target and `.version` ptxas 13.5 asks for, and refused
below them with ptxas's reason (`tests/unit/test_ptx_isa95.cpp`).

- **`sin.approx.2pi.ftz.f32`, `cos.approx.2pi.ftz.f32`** (any target): the operand is in
  turns. ptxas makes a lone `MUFU.SIN` / `MUFU.COS` of each (sm_75, sm_89, sm_90), so the
  interpreter runs the card's unit on the operand as it is. Checked on an L4 over all
  2^32 operands: its hashes (`tools/numerics/mufu/l4.2pi-ptx.hashes.txt`, made by
  `tools/numerics/mufu_2pi_probe.cpp`) are the RTX 3060's for the bare unit, so the
  vectors `tests/unit/test_mufu_model.cpp` runs the PTX on are the card's results. `.ftz`
  is required, as ptxas requires it.
- **`tensormap.replace` `.alloc_small` / `.alloc_large` / `.alloc_same`** (with
  `.global_address`, or without a field) and **`tensormap.query.alloc_class_large`**
  (sm_90a, and the sm_100/110/120 `f` targets): the allocation class is bit 21 of the
  map's word at 0x08, as ptxas 13.5 sets, clears and tests it. A `.global_address`
  replace without a class makes it small (the ISA's 9.5 wording; ptxas 13.5 clears the
  bit for every `.version`). The class decides how far out of bounds the card's copy
  engine may address, which no copy here depends on, so it is kept and reported and
  nothing else. `cuTensorMapEncodeTiled` makes a small map; what
  `CU_TENSOR_MAP_ALLOC_CLASS_AUTO` picks on a card where the class matters is not
  measured (an L4 refuses to encode a tensor map).
- **`%locality_domain_id`, `%locality_domain_supplemental_sm`** (sm_100): 0 and 0. A
  simulated device is one locality domain whose guaranteed set is every SM, which is
  what an L4's driver reports (`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT` 1,
  `..._LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT` 58, all its SMs). ptxas reads both from a
  per-SM byte table in constant bank 0 (at 0x40 on sm_100a, indexed by `SR_VIRTID`),
  which a launch here leaves zero, so the SASS engine gives the same.
- Run as nothing, with the reason:
  - **`trace.mark`** (sm_107f / sm_107a), every form: its event record goes to
    performance tools and holds a timestamp, and there is no timing model. ptxas 13.5
    makes `ELECT` and a `UIADD3` into `URZ` of it. The event id must be an immediate
    0..4095 and a label must be declared by a `.metadata_label`. The ISA's example
    leaves out the comma before the label; ptxas takes the label only after one.
  - **`.metadata_section`** (sm_107f, domain 1): parsed and checked (one per module,
    unique indices, `.metadata_index` naming an earlier element, unique labels); it
    describes `trace.mark` events and nothing a kernel computes.
  - **`fabric.submit`, `fabric.submit.commit_group`, `fabric.wait.sync_restrict::read N`**
    (and the deprecated `::reads`), sm_100: no fabric operation runs here (each is
    refused by name), so every submit group is empty and complete. ptxas makes
    `UTMACMDFLUSH` and `DEPBAR.LE SB0, N` of them, which decode.
  - **`cp.async.bulk.wait_group.sync_restrict::proxy::async N`** (sm_90): a weaker wait
    than the plain one, and bulk copies here complete when issued.
  - **`fence.alias.sync_restrict::read.release.sys`** (sm_90): the host fence this
    becomes orders all prior accesses, reads among them. ptxas makes a `NOP` of it.

## Refused by name

- **`.ashift`.** The ISA says only that A's rows shift down one "except for
  the last row". It doesn't say whether the MMA reads A before or after the
  shift, whether rows cross the 32-lane quarters, or what row 0 holds. No
  public code uses it to check against.
- **The rest of sm_107's tensor core** (the 128-lane scale-factor layout, UE5M3 scales,
  UE4M3 with `.block32`, the larger K of descriptor bits 3, 29 and 31, sparsity version 1,
  `decompress::lut`): see the Rubin section.
- **TMA's `.im2col::w` modes.** The ISA shows their halo walk only in
  figures. They leave open where `::w::128`'s halos come from and whether a
  halo crosses into the next image. No kernel code uses them to check
  against: CUTLASS doesn't, and cuda-python only wraps the encode call.

## How it is checked

- Nothing in this page has been compared with a Blackwell GPU: the forms are written from the PTX ISA's text and CUTLASS's usage. The `mma.sync` block-scaled and fp4/fp6 forms of sm_120a (not `tcgen05`, which sm_120 does not have) have a card runner, `nvidia/tests/e2e/run_lowprec.sh ptx120 --card <profile> --update` (three programs that print hashes of their results), which needs a g7e instance; the `tcgen05` and Tensor Memory forms need an sm_100 GPU, which AWS rents only as an eight-GPU p6-b200.48xlarge. Until one is rented, this page is documentation-derived throughout.

- `tests/unit/test_blackwell.cpp`: the ld/st fragments against figures 186-190
  written as tables; the MMA against a host GEMM with operands laid out from
  the ISA's CuTe canonical layouts, for each kind, both majors, the swizzles,
  A from Tensor Memory, the accumulate/scale/negate/mask options, and both
  pair layouts.
- `.ws`:
  - layouts E and G, as figures 219 and 223 draw them;
  - the ISA's zero-column mask examples 3 and 4 bit for bit;
  - the collector rules;
  - the `.ws` forms, which match what CUDA 13's `ptxas` assembles.
- `nvidia/tests/e2e/run_cutlass_sm103.sh` (`e2e_cutlass_sm103`): CUTLASS's
  SM103 fp4 GEMMs, 1-SM and 2-SM, on a simulated B300.
- `nvidia/tests/e2e/run_cutlass_sm100.sh`: CUTLASS's own SM100 GEMM unit tests,
  unmodified, on a simulated B200, checked against CUTLASS's host reference.
