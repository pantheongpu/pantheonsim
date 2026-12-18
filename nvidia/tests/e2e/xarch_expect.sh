# What may differ between NVIDIA profiles, for nvidia/tests/e2e/run_xarch.sh (sourced by it). xarch_groups[<program>] lists the profiles that
# must give one answer, groups separated by "|": profiles in different groups may differ, and every difference has a reason below, with the
# evidence for it. <program>@ptx and <program>@native hold in that mode only. A program not here must agree on every profile that runs it.
# Profiles: t4 (sm_75), a100 (sm_80), a10g (sm_86), l4 (sm_89), h100 and h200 (sm_90), b200 (sm_100), rtx5090 (sm_120).

# --- real hardware: the tensor core's sum (docs/numerics/per-profile.md): Turing and Ampere and Ada "ampere" (chunks of 8, tf32 4), Hopper and
# Blackwell "hopper" (chunks of 16, tf32 8). t4 is measured, a10g and l4 measured, h100 inferred from vectors others recorded (arXiv 2512.07004).
tc="t4 a100 a10g l4 | h100 h200 b200 rtx5090"
xarch_groups[float_half_forms]="$tc"      # mma.sync / wmma results (nvidia/tests/data/float_half_forms.h100.txt, .rtx3060.txt)
xarch_groups[simd_lane_forms]="$tc"       # nvidia/tests/data/simd_lane_forms.{t4,rtx3060,h100}.txt
xarch_groups[round9_probe@ptx]="$tc"
xarch_groups[round9_probe@native]="a100 a10g l4 | h100 h200 | b200 rtx5090"   # the probe builds other f64 and NaN forms for sm_100 and sm_120 (__CUDA_ARCH__); the PTX engine agrees across them

# The int8 .satfinite clamp (numerics.tensor_int_sat_blocks: once) is measured on an H100 SXM5 card: the h100 profile gives its hash (78eaef8c79913f66), every other profile the RTX 3060's.
xarch_groups[mma_forms@ptx]="t4 a100 a10g l4 h200 rtx5090 | h100 b200"

# --- real hardware: what the architecture has.
xarch_groups[mma_accumulate_probe]="t4 a100 a10g l4 h100 h200 b200"   # block-scaled mma.sync exists on compute capability 12 only (it SKIPs on b200)
xarch_groups[mma_forms@native]="a100 a10g l4 h200 | h100 b200"          # the same: sm_120's block-scaled forms are built there only
xarch_groups[vector_atomics]="t4 a100 a10g l4 | h100 h200 b200 rtx5090"   # red/atom .v2/.v4 need sm_90 (the program says SKIP below it)
xarch_groups[smem_size_regs@native]="t4 a100 a10g l4 | h100 h200 b200 rtx5090"   # %aggr_smem_size is from sm_90 (PTX ISA 7.8)
xarch_groups[launch_refusals]="t4 a100 a10g l4 | h100 h200 b200 rtx5090"          # clusters are from sm_90: cudaErrorInvalidClusterSize below
xarch_groups[device_limits]="t4 a100 a10g l4 | h100 h200 b200 rtx5090"           # cudaLimitDevRuntimeSyncDepth is unsupported from 9.0 (CUDA docs)
xarch_groups[shared_max]="t4 | a100 | a10g l4 rtx5090 | h100 h200 b200"          # the opt-in shared memory per block: 64, 163, 99, 227 KiB (CUDA programming guide, compute capability table)
xarch_groups[reserved_smem_attr]="t4 | a100 | a10g l4 rtx5090 | h100 h200 b200"  # the same carveouts
# A program that builds PTX for compute_80 loads on a Turing card only if it is for sm_75 or below: the T4 refuses the module (a Tesla T4 card
# run of launch_cache and driver_entry_late, 2026-11-23, answers as the t4 profile does).
xarch_groups[launch_cache]="a100 a10g l4 h100 h200 b200 rtx5090"
xarch_groups[driver_entry_late]="a100 a10g l4 h100 h200 b200 rtx5090"
xarch_groups[memo_api_matrix@native]="a100 a10g l4 h100 h200 b200 rtx5090"          # a cooperative launch's size follows the SM count; the T4's differs

# --- programs that ask the device what it is: SM count, memory, resident blocks. Profiles of one generation with the same SM count agree.
all_apart="t4 | a100 | a10g | l4 | h100 | h200 | b200 | rtx5090"
for p in limits_probe async_launch_events cdp_device_api device_graph_launch leak_soak lockstep_blocks occupancy_rules; do xarch_groups[$p]="$all_apart"; done
xarch_groups[cluster_occupancy]="a10g l4 | h100 h200"      # the cluster counts follow the GPC layout of each profile (nvidia/docs/clusters.md); #750
xarch_groups[smid]="h100 h200"
xarch_groups[libraries]="h100 h200"                         # the names of the CUB kernels carry the architecture
xarch_groups[sass_archs@ptx]="t4 a100 a10g l4 | h100 h200 | b200 rtx5090"      # the program tests what each generation has (clusters, CLC from sm_100)
xarch_groups[sass_archs@native]="a100 a10g l4 | h100 h200 | b200 rtx5090"      # (mbarrier from sm_80: the T4 build runs other kernels)

# --- programs that read the device's compute capability at run time and gate their code on __CUDA_ARCH__ at build time: the PTX mode runs a build for
# a lower architecture on a higher device, which tries forms the build lacks. In native mode each profile runs its own build, so they differ only by form.
xarch_groups[minmax_forms@ptx]="a10g l4 h100 h200 | b200 rtx5090"
xarch_groups[minmax_forms@native]="a10g l4 h100 h200 | b200 rtx5090"   # a100 lacks the xorsign forms (sm_86), b200 and rtx5090 the 3-input forms (sm_100)

xarch_groups[packed_f32x2@native]="b200 | rtx5090"   # two NaN-payload slots (171, 172) differ between the sm_100 and the sm_120 build: other SASS for the same PTX; the program says NaN payloads are unchecked on hardware, and the PTX engine agrees on both profiles

# --- test programs whose output depends on host threads or on the order of host callbacks: their memory digests are not comparable.
xarch_nodigest=" sched_pool async_event_rerecord "   # (async_event_rerecord: kernels of streams that wait on each other run in host-thread order, so the order of its digest lines varies from run to run and profile to profile; its checks print the result)

# --- known defects, each tracked: the profile listed last differs and should not. Delete the entry when its issue is fixed.
# #752: from sm_90 ptxas lowers %reserved_smem_offset_begin to 0, _cap to 0x400 and _0 to 0 (sm_90) or 0x40 (sm_100, sm_120) as constants (the reserved 1 KiB is
# the start of shared memory and the kernel's own data starts at 0x400), so the SASS engine, which runs that code, is right for those three and the PTX engine's sm_86
# formula (the region after the kernel's data) is not what a card compiled from PTX gives. %reserved_smem_offset_end and _1 are driver words in bank 0 (c[0x68], c[0x6c] on
# sm_90; c[0x278], c[0x27c] indexed by SR_CgaSize on sm_100 and sm_120) the SASS engine leaves at 0: one run of cg_multi_warp_tiles on an H100 and on a B200 or an RTX PRO 6000
# Blackwell (CUDA 13.0, the card's own arch) prints them; then both engines get the card's values. DONE for sm_120 in the SASS engine (an RTX PRO 6000 printed end 0x160 and
# offset_1 0x40, 2026-11-29, nvidia/tests/data/cg_multi_warp_tiles.rtx-pro-6000-server.txt); the PTX engine, the H100 and the B200 are still open.
xarch_groups[cg_multi_warp_tiles@native]="a100 a10g l4 | h100 h200 | b200 | rtx5090"   # rtx5090: the sm_120 card's end (0x160) and offset_1 (0x40), measured; b200 keeps 0 (no card)
xarch_groups[graph_capture_driver@native]="t4 a100 a10g l4 h100 h200 b200"           # sm_120's code makes other last bits (ptxas contracts differently); not a defect of the simulator; #754
