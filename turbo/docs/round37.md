# Round 37

Started 2026-12-25 on main 9b78cfb09 (round 36 merged as #37). One pull request for the round; each part's result and the decision on its
default are recorded here as it is folded.

| part | work | state |
|---|---|---|
| E | pull the public engine for the AMD exit fix (#42) | folded; CI is the first build |
| A | LAUNCHPATH on an A10G, towards a default | running |
| B | CARDMEM on an sm_120 card, towards a default | running |
| C | LAUNCHPATH and CARDMEM together: the router that did not settle | running |
| D | TORCHFIRST on an A10G, and the tile-size hazard | running |
| F | two driver queues with CONVPLAN; CUTGUARD and UNBACK proofs | running |
| G | JAX and TensorFlow slower than the real GPU | running |
| H | SpMV at 3.3x the real GPU | running |
| I | mini-B's cold run going to the CPU | running |

## Fold decision: part E, the public engine at 8eb0f6e4

Folded. `engine/` moves from 4321d945 to public 8eb0f6e4 (30 commits, the AMD exit fix of pantheonsim#842 included); details in
`turbo/docs/engine-r37.md`. Seven patches were re-fitted (0001, 0010, 0021, 0026, 0034, 0036, 0037); the other 149 are unchanged.

Two changes of meaning came with it:
- 0001: public's count of NVLink peer traffic is now also made on turbo's card-gate branch, which returned before it.
- 0010: sine and cosine on gfx950 no longer use turbo's vector kernels, as on gfx1030, because the public engine now has card-measured
  functions there. exp and log still do. The speed cost on gfx950 is not measured.

Nothing was built or run before the fold: this part had no rig. CI on this pull request is the first build. Still to prove on a rig: the
140-file proof against the new engine (public changed some exact results on purpose), the AMD exit time with turbo on (#42), and card rows.

## Fold decision: the engine pull's first build (part H, job 1, first result)

Part H built 1b9c93bb9 whole on an A10G rig (CUDA 13.0, g++-13, LTO off): 205 of 207 unit tests passed; `test_card_gate`, every
`test_host_gpu_*` and `test_turbo_amd` in simple mode among them. The two failures (`test_turbo_amd_on`, `test_turbo_amd_on_avx2`) had one
cause: turbo's AMD exp/log adapter held two exact kernels a function, and the new gfx950 case used both. Folded: three slots (one hunk in
patch 0010). With it the seven `test_turbo_amd*` tests pass on the rig. Still to come from part H: the stand-in suites, the 140 files
against the old engine, and the AMD exit time (#42).

## Fold decision: part R, leftovers of the engine pull

Folded (patch 0210, `turbo/docs/leftovers-r37.md`). Four stale references fixed, `scripts/r36-issue4/b64.py` reads its 10 rows from beside
itself, and the layer's 220 tests have rows in `turbo/files/tests/ci/test-profile-turbo.tsv`, which patch 0210 makes the engine's reader
take as well. turbo-lint now fails when a turbo test has no row; `python3 -I scripts/ci/turbo-test-profile.py` writes the file again and is
run after every fold that adds a test. Nothing was built for this part. Not added to CI yet: the check of the list against ctest's own
(`ci_profile.py check-ctest --subset`); part H runs it on its rig first.

## Fold decision: the engine pull is proven (part H, job 1)

`turbo/docs/engineproof-r37.md`. Old = main 9b78cfb09, new = 40a79acae, both built from empty on an A10G rig: unit tests 207 of 207 on both,
stand-in suites 21 of 21 on both, the 140 files 0 different (unset and DEFAULTS=0). Process exit on a simulated MI300X with turbo on
(#42), median of 5: 1.229 s -> 0.465 s (one product), 1.604 s -> 0.844 s (a small training loop).

The 140 files do not reach what public changed on purpose, so 27 to 30 PyTorch library results a card were compared too: H100 and A10G
none differ; L4 and L40S 1 of 30 (a TF32 product on the profiles' new threshold); MI300X 17 of 27 and MI350X 21 of 27 (19 in turbo).
The AMD changes are wider than `turbo/docs/engine-r37.md` says: public #834 changes most f16, bf16 and f32 products on MI300X as well. This
belongs in the release notes. Not tested: FP8 attention on H100, the new cuBLASLt refusals, the cuBLAS orders, NVLink counts on a real card.

Coverage gap found: before this round nothing in CI ran a real card under another architecture's profile (see part D below).

## Fold decision: patch 0199, kernels shaped by the simulated architecture stay off a card of another one (part D)

Folded, no switch: a correctness fix for the defaults. `turbo/docs/torchfirst-a10g-r37.md`.

The fault, on main since 6b270fbe6 (2026-11-18, when turbo first gave the card its own image; every round since; no public release has
it): when a real card runs under another architecture's profile, a kernel whose host side sizes its work for the simulated architecture
was launched on the card's own build. On an A10G: as a T4, a torch sort faulted on the card (error 700) and the process ended; as an
H100, `torch.sort` returned wrong values with no error. A card simulating its own architecture is not affected.

The rule: between images of two architectures a kernel stays in the simulator if (a) its two builds differ in launch bound or static
shared memory, (b) it is in the namespace cub or thrust, or (c) it is ggml's flash_attn_ext_f16 and exactly one of the two is older
than Ampere. On the A10G, wrong checks of 410 (torch) and 330 (thrust): 0 as t4, h100, a100 and rtx-pro-6000-server with the defaults,
ALL=1 and TORCHFIRST=1. Proofs on the part's tree (main + 0199): unit 208 of 208, stand-in 22 suites, 140 files 0 different (unset and
DEFAULTS=0). New in CI: the stand-in suite `archtile` (10 of 24 runs fail on main) and `test_turbo_archtile_r37`.

Not built on the merged tree before this fold; CI is its first build. Still open: a program's own kernel that takes a size from
`__CUDA_ARCH__` without it showing in the launch bound or static shared memory is not caught. Its cost on settled rows is being measured.
After a card fault the process still ends; the simulator cannot take over, since the newest data may exist only on the card.

## Fold decision: 0199's admission of cub kernels whose policy two architectures share (part D)

Folded. 0199 as first folded cost a simulated-T4 mini-B on an A10G 7.68 s -> 11.44 s settled (three refused torch.nonzero kernels,
each bringing memory back). The admission lets a cub kernel run on the card when cub's own policy hub gives both architectures the same
policy: select sweep between sm_60..79 and sm_86..89, ordinary reduce and its single tile within sm_60..99, compact init everywhere.
Everything else in cub and thrust stays refused. With it mini-B is 7.78 s (native 5.92).

The table was checked by a second reader against cub's source from 1.15 to 3.6.1 and confirmed; that review found the hub test also
accepted a program's own hub in the global or a short namespace, fixed here (the hub must be the first template argument, written as
the substitution of the kernel's own namespace), with the bad names in the unit test. Reach: programs built with CUB 3.0 to 3.3 (CUDA
13.0 to 13.2). CUDA 12 wheels and CUB 3.4 and later name these kernels otherwise and stay refused, so 0199's cost remains there
(inferred, not measured). The table must not be extended to policy_selector names: deterministic reduce differs by tier from CUB 3.2.

Proofs on this code: unit 208 of 208, archtile 27 runs, 410 + 330 checks as t4 with the defaults and ALL=1 0 wrong; h100, a100 and
rtx-pro-6000-server on the commit before the hub fix. The other stand-in suites and the 140 files follow with the TORCHFIRST tree.
CI on 2cf8caec3 (0199 without the admission): the turbo run passed.

## Fold decision: patch 0198, a run planned on the CPU no longer marks the program as short (part C, first half)

Folded, no switch: a bug fix in the default path. A complete run that the router planned on the CPU never starts the driver, and the
per-program history (patch 0071) took that for a short program; the next run, often the card's second trial, was then held in the
simulator for about 26,000 launches and priced that way for good. Seen on the RTX PRO 6000 by three parts: held runs 8 to 11 a variant
on main and 0 with the fix (part K); in run 3 of exactly the 11 cold mini-B series whose first run missed the card (part I).

Proofs on this code merged with 24e3c2eaf, against a build of 24e3c2eaf (RTX PRO 6000 rig; summary read from the rig by the fold too):
unit 208 of 208; stand-in 22 suites, 0 failed, with the new step 198 that fails on main; 140 files 0 different, unset and DEFAULTS=0.
No timed rows on the merged tree; the timed rows are on the main-based tree.

What it does not do: plain mini-h2048 after an empty compile cache still settles on the card in only 2 of 12 series (part C) and 2 of
11 (part K), because the card's first priced run carries one-time loads and is not tried again. That is the second half (ROUTE_FIRSTUSE
or the simpler form), still being decided on short programs. With the first decode switch (HELPKEEP) the fix gives 10 of 11.

## Fold decision: patch 0207, reading the environment is safe while the program changes it (part M)

Folded, no switch. `turbo/docs/setenv-r37.md`. glibc's getenv takes no lock; when a program calls setenv with a new name on another thread
the array of variables is reallocated and the engine's and turbo's own getenv calls and environ walks read freed memory. On main a
PyTorch program doing so died in 7 to 17 of 60 runs by mode (36 of 37 stacks in the engine or turbo); with 0207 0 to 3 of 120, and
all 5 remaining crashes are PyTorch's own getenv, as on a real GPU without the simulator. A CUDA program without PyTorch: 28 of 60 -> 0
of 60. The fix: one reader with a checked list per thread, reached by every getenv of the engine, shims and turbo through the linker's
--wrap=getenv, and by the environ walks. Cost on the A10G: inside the A/A spread on the card path; exact mode about 0.2 ms a run.

Proofs: before the merge against main, and merged with 2cf8caec3: unit 208/208 and 209/209, stand-in 22/22 and 23/23, 140 files 0
different (unset and DEFAULTS=0). On the final merge with 7bb03ca8b: unit 209/209 and stand-in 23/23; the 140 files were not run again.
New: test_turbo_setenv_r37 (fails on main) and the stand-in suite `setenv`. Not tested: other cards, a real AMD card, ARM, a container
that forbids process_vm_readv (falls back to the old read), the full proofs with link-time optimisation on.

## Note on 0198 as folded: provisional (part C, after the fold)

Short programs lose up to about 0.06 s a run with both halves of part C's fix on (last of 10 runs, s, main -> fix: bilateral 0.15 ->
0.21, GEMM 0.24 -> 0.31, pathfinder 0.56 -> 0.62, silu 0.20 -> 0.21; ATAX and sc_gpu unchanged). For a program that short the hold
was right: it saves starting the driver. Which half costs it is not yet shown. A narrower rule (a run planned on the CPU still marks
the program as short when the simulator's work in it really was short) is being built and proven. This PR must not merge with 0198
in its present form: either the narrower rule lands with these rows back at main's, or the fix goes behind a switch.

## Fold decision: 0198 narrowed, the provisional note above is closed (part C)

Folded, no switch; it replaces the rule folded first. A run planned on the CPU marks the program as short only if its kernels took
some simulator time, less than 0.125 s, and no library call was computed on the host. History half alone, last of 10 runs, s, before
0198 -> first rule -> narrow rule (RTX PRO 6000, 4 series): bilateral 0.15 -> 0.21 -> 0.15, GEMM 0.24 -> 0.29 -> 0.24, pathfinder
0.56 -> 0.63 -> 0.56, silu 0.18 -> 0.21 -> 0.18; ATAX and sc_gpu unchanged throughout. So the history half was what cost the short
programs, and the narrow rule gives the time back. Still cured: the dense product (3,743 steps/s against 674), and mini-h2048's held
runs, 0 of 64.

Proofs on the tree before the merge with bdd9a2f7d (so without 0207), against 24e3c2eaf: unit 208 of 208, stand-in 22 suites,
140 files 0 different (unset and DEFAULTS=0); step 198 covers both sides of the rule. Merged with 0207 it was not built before this
fold: CI is its first build. Plain mini-h2048 after an empty compile cache still needs ROUTE_FIRSTUSE (0 of 4 series here).

## Fold decision: patch 0208, a card library's own libraries are NVIDIA's, not the simulator's (part N)

Folded, no switch: a correctness fix like 0195. `turbo/docs/libresolve-r37.md`. On main, three cases where a library loaded on the card side
found the simulator's copy of a library it asks for: cuDNN 9.24 (PyTorch cu130) asking for libcublasLt.so.13 with CUDA_HOME at a CUDA
12 toolkit, the program aborts, 3 of 3; cuDNN 9.28 (PyTorch cu129) asking for libnvrtc.so.12, its compiled engines dropped, values
right; cuSOLVER of CUDA 13 asking for cuBLAS, refused on the card and solved on the host, values right. With 0208 turbo loads
NVIDIA's own copy of each such name first; all three run on the card with native's values. 236 thread keys are set apart, not 108.

Proofs merged with bdd9a2f7d: unit 210 of 210, stand-in 23 of 23, 140 files 0 different (unset and DEFAULTS=0), the audits and the
new card test clean. On the merge with 973cfda37 (0198 narrowed): unit 210 of 210 and the CUDA 13 card test only. Cost: 6 to 7 ms
once a process and about 5 MB; step rows inside the A/A spread. Not tested: other cards, CuPy, TensorFlow, the CUDA 12.9 card test on
the last merge, many-thread programs with 236 keys.

## Fold decision: 0198 healing rule (part C, r37-histfix 95ea74c94)

Folded. The narrow rule stopped new wrong "short program" records but left old ones in place: a program of library calls alone
that ran three or more times on an unfixed build kept its record, because a held run uses no simulator time and confirmed it again.
A held run now counts the time its library calls took on the host; at 0.125 s or more the program becomes "long" and is not held again.

Proofs on exactly this tree (it already contained b142d471e), fresh build, RTX PRO 6000 rig: unit tests 210 of 210, stand-in suites
23 of 23, the 140 files 0 different with nothing set and with `VGPU_HOST_GPU_DEFAULTS=0` (against r37-pr 24e3c2eaf).
Measured on the card with a real stuck record (200 products, m @ m): 611 steps/s on every run before; with this tree the first run
gave 1,067 steps/s and turned the record to long, the next 3,866. One series. This rule alone does not make mini-h2048 settle on the
card from an empty cache (0 of 4 series); that needs the first-use pricing fix or the launch-path and card-memory switches.

## Fold decision: AMD card path, two defects found on a real card (part U, r37-amdverify ae3a917d7)

Folded at once, before the full proofs, because without the first fix every program that starts a real AMD card crashes, on main too.

1. Crash at the card's start. Since round 36's time limit, ROCm's calls run on a helper thread that the program's C library starts.
   In ROCm's own link namespace that thread had no character tables, so `hipInit` died with SIGSEGV. The fix sets them up
   (`__ctype_init`) on each thread before its first ROCm call, as the NVIDIA path does. The stand-in driver could not show the
   defect; its `hipInit` now reads those tables on the real helper thread and aborts without them.
2. Code objects with no `amdhsa.target` note (all 219 of hipBLASLt's for gfx950) were refused as `arch`, so PyTorch's matrix
   products stayed in the simulator. The processor is now read from the ELF header; an unknown value is still refused.

Run on the real card's machine (MI350X, gfx950, ROCm 7.2.4): suite `amd-stub` fails on the base tree and passes on the fixed one;
the new row `notarget` fails with fix 1 alone and passes with both; `test_turbo_amdcard_r30` 11 of 11.
NOT run before this fold: the full unit set, the other stand-in suites, the 140-file proof. No NVIDIA file is changed; CI on the
pull request is the first full run.

Proof of the fold above, added after it (part V's AWS rig, no card, plain r37-pr 07780593a): unit tests 210 of 210, stand-in
suites 23 of 23 with none skipped, and the 140 files 0 different against b142d471e with nothing set and with
`VGPU_HOST_GPU_DEFAULTS=0`, and against itself. That proof covers the NVIDIA programs with no host card; the AMD card rows are part U's.

## Fold decision: real AMD card verification (part U, r37-amdverify 3a2709ea2)

Folded: the write-up (`turbo/docs/amdverify-r37.md`), its data and scripts. The two fixes were folded earlier (07780593a).
Everything is from one MI350X (gfx950, ROCm 7.2.4); nothing was checked on an MI300X (gfx942).

- Card path: after the fixes 660 of 660 timed runs pass; checked products differ from the card in 0 words.
- Matrix sums, 27 PyTorch cases byte-equal to native ROCm: old engine 6, new engine simple 24, turbo without a card 20, turbo on
  the card 24. The 3 left are not wrong sums: the library picks other kernels under this runtime. Cause open.
- Exit time (issue 42), median s, product / train: native 0.30 / 0.51, old engine 0.88 / 1.06, new 0.26 / 0.41, new on the card 0.33 / 0.49.
- 0207: 0 crashes in 90 runs. Router: 5 of 5 series the same. A real hang: given up at the limit, rerun in the simulator, card usable after.

Open, for the next round:
- Without a card the new engine's products are slower: rbgemm4096 18.2 s against 2.8 s, rbgemm2048 2.65 s against 0.75 s; the new
  sums are the likely cost (`VGPU_MFMA_MODEL=double` restores the old time for `rbtypes`). rope_fast 0.124 s against 0.028 s, cause unknown.
- rbgemm1024 now goes to the card by default and takes 0.355 s; without a card the old engine took 0.151 s.
- Turbo without a card misses exp, log, tanh and sdpa.f32 where the simple engine matches the card.
- 6 of 11 checked-in gfx950 programs print something different from the card; v_sin and v_cos are off by up to 10 ulp.

## Fold decision: LAUNCHPATH on by default (part A, r37-launchpath-a10g 5ee11f5a9, patch 0196)

Folded, as a default. A10G, median of 5 kept runs, r37-pr against the default: mini-B 62.80 -> 45.15 ms a token (native 37.75),
mini-h2048 35.18 -> 23.65 (19.00), Qwen3-4B 55.62 -> 49.83 (44.39), Ollama qwen3.5:4b decode 11.08 -> 10.90 and prefill
511 -> 442 us a token, spectral training 6.13 -> 5.42 ms a step; all nine training programs gain or are level; ResNet-50
inference unchanged. Every kept decode run gave native's tokens. RTX PRO 6000 rows are round 36's (Qwen4 127.8 -> 101.5).

Proofs on the merge with r37-pr b142d471e (2a2546661): unit tests 210 of 210 with the switch unset, 0 and 1; stand-in suites
23 of 23 unset and exported; the 140 files 0 different unset, with `VGPU_HOST_GPU_DEFAULTS=0` and with the switch at 0.
NOT built before this fold: the tree with the later folds (0198's healing rule, the AMD card fixes). Part A's rig proves the
folded head next; the result is added below.

0196 also removes the ROUTE_LOG gate and looks up the router's name by the kernel's number. Known cost: a run that sets the
switch to 0 is about 1% slower than before the switch existed (about 60 ns a launch); cause not found.
Not tested: LAUNCHPATH with CARDMEM (part C's tree), models over 24 GB, other cards this round.
`scripts/r36-w7-launchpath/proofs.sh` builds no unit tests under ninja and still reports a good build: do not reuse it.

## Fold decision: 512-bit kernel on Zen 5 (part T, issue 40, r37-zen5 abe3c4fa9)

Folded: `turbo/docs/zen5-r37.md` and its data only. No code change; the 512-bit default stays on Zen 5 and patch number 0213 is unused.
AWS c8a.4xlarge (EPYC 9R45, family 26, SMT off). AVX2 time over 512-bit time, geometric mean of the 10 programs: 1.077 at 1 thread
(1.080 in a repeat 83 minutes later), 1.051 at default threads over 41 runs, 1.065 with larger inputs; Sapphire Rapids was 1.115.
No program is slower beyond the noise. Digests, counters and exit status are equal between the kernels for all 10 programs.
Not measured: turbo mode, other Zen 5 parts, SMT on, Zen 4 at more than 4 threads.

## Fold decision: AMD card path features (part V, r37-amdfeat a1562d02d, patch 0214)

Folded, all three switches OFF unless set to 1: `VGPU_HOST_GPU_AMD_ADMIT` (pinned, registered or managed memory, printing
kernels, modules with string constants), `VGPU_HOST_GPU_AMD_RESIDENT` (results stay on the card; card-side copies and fills),
`VGPU_HOST_GPU_AMD_QUEUE` (queued launches, needs RESIDENT). One change has no switch: a deadlock in the page-delta path
(a program that allocated just behind a queued launch stopped for ever; 16 of 16 on the stand-in before, 0 of 16 after).
With RESIDENT, or pinned memory under ADMIT, a hang after the card alone holds data ends the program with status 124.

Real MI350X (gfx950, ROCm 7.2.4), loop seconds, native / before / ADMIT+RESIDENT: decode 12 layers 0.205 / 26.2 / 0.539;
training 6 layers 0.073 / 136.6 / 0.121; rocBLAS loop 4096 0.060 / 1.41 / 0.062. Whole program: large training 153 s -> 4.2 s
(native 4.7), large decode 36.7 s -> 12.3 s (native 12.1). Small programs get slower with the gate off (training 3.5 -> 4.0 s,
decode 4.9 -> 6.7 s); ADMIT alone is slower than before; QUEUE is not a measured gain. 380 of 380 random-operation runs on the
card give the simulator's exact output. Large decode gives native's tokens; the logits' sum differs in the 7th digit, cause open.

Proofs (AWS CPU rig, the branch merged with r37-pr 63ba63434): unit tests 211 of 211, stand-in suites 23 of 23, the 140 files
0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0`. Nothing was checked on an MI300X (gfx942).

Open: without RESIDENT two threads launching at once can lose bytes or fail (older, 12 of 12 on the stand-in); registered memory
keeps a program in the simulator on this host; the gate starts small training on the card too late; a kernel that writes a module
variable through a host-passed address loses the write with RESIDENT. Not defaults for those reasons and for lack of a second card.

Proof of the LAUNCHPATH fold, added after it (part A's A10G rig, r37-pr 63ba63434 built from empty, against 529001abb):
unit tests 210 of 210 with the switch unset, 0 and 1; stand-in suites 23 of 23 with nothing set; the 140 files 0 different unset,
with `VGPU_HOST_GPU_DEFAULTS=0` and with the switch at 0. On the card with nothing set, 5 kept runs, tokens equal native's:
mini-B 45.64 ms a token (native 37.26), mini-h2048 23.41 (native 19.12), no launch in the simulator.
One stand-in failure with the switch exported as 1, not seen again in three re-runs (the full set 23 of 23, `stub` alone on this
head and on 529001abb): `stub`'s exact-mode streak step said "host_gpu_streak says 4 sent, not 6". Likely a timing flake of the
test: the output check passed, exact mode never learns launch sites, and a neighbouring step already sets
`VGPU_HOST_GPU_SHORT=0` for the same reason. Not reproduced, not traced; if CI shows those two lines, it is this.

## Fold decision: MEMTRACK kept at the start (part K, patch 0205) and CARDMEM beside lazy pulls (part B, patch 0197), r37-cardmem-120 5e1e147ae

Folded together, from part B's branch, which carries part K's r37-helpkeep ddadba575. 0205 has no switch; CARDMEM stays OFF by
default in this fold (reverting 5e1e147ae makes it a default; that is decided with part C's result).

0205: `r28memtrack_init` turned MEMTRACK off again after the router's start had turned it on, so a run planned on the card pulled
everything back at each refused launch. Refused-kernel run on a steady card plan, A10G: 1,733 s -> 24.8 s. A10G no-regression rows,
r37-pr / 0205 (native): mini-h2048 34.41 / 28.72 ms a token (18.70), mini-B 61.06 / 56.53 (35.95), others level. mini-h2048 from an
empty cache on the RTX PRO 6000 settles on the card in 20 of 20 series (4 of 20 before). MEMTRACK now follows the router's policy:
a card trial that ends early puts back what the environment said (first form of 0205 left it on: 25,658 flips and 21.8 s in that
run; fixed 17.1 s; the 17.0 s first given as r37-pr's was r37-pr 63ba63434, which has LAUNCHPATH on). Not covered: a card window that begins after the start still leaves the helpers on, as before.

CARDMEM "lazy": copies and fills now work chunk by chunk beside lazy pulls. RTX PRO 6000, own profile, 0205 in, ms a step,
off -> on (native): gcn 3.79 -> 1.71 (1.28), gat 2.68 -> 1.80 (1.27), fno 4.75 -> 0.79 (0.56), gpt 6.45 -> 4.43 (3.96),
convnext_tiny 39.98 -> 34.58 (32.95), irfft2 2.17 -> 0.14 (0.029), spmm_csc 3.97 -> 0.33 (0.28). mini-B gains nothing from CARDMEM
once 0205 is in (29.2 off, 28.8 to 29.1 on; native 19.5).

Proofs on 5e1e147ae itself (RTX PRO 6000 rig; contains r37-pr up to b1c91a7e0): unit tests 210 of 210, stand-in suites 23 of 23,
cardmem suite 3 of 3, the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0`. With CARDMEM as a default (the parent
tree): the same, plus the cardmem suite 10 of 10 and the stub suite 3 of 3 on an A10G. NOT built together with patch 0214 (AMD,
off by default) and the later docs before this fold.

Added after the fold: part B's write-up (`turbo/docs/cardmem-120-r37.md`), and the proof of the tree with part V's AMD patch
(3af2f749d, the same `turbo/` as r37-pr 49c911344; RTX PRO 6000 rig): unit tests 211 of 211, stand-in suites 23 of 23, the 140
files 0 different with nothing set. Part K's proofs of 0205 alone (ddadba575 against 07780593a, A10G): 210 of 210, 23 of 23,
140 files 0 different both ways; refused-kernel run 25.7 and 24.7 s. 0197 (test only) steadies the `stub` suite's timing steps:
2 of 480 loops failed before on either setting, 0 of 480 after beside 8 busy processes.

## Fold decision: library-only programs keep results on the card (part H, r37-spmv 8a7fba991, patch 0202)

Folded with `VGPU_HOST_GPU_LIBSTAY` and `VGPU_HOST_GPU_LIBS2_MORE_SPARSE` OFF by default (reverting 8a7fba991 makes both
defaults; that waits for the RTX PRO 6000 confirmation now running). A program that only calls libraries never counted as holding
memory on the card, so every call waited, copied its result back and rescanned its operands.

A10G, ms a step, native / both off / both on, every row with native's bytes: spmv 0.062 / 0.207 / 0.072; chain of 20
0.479 / 4.678 / 0.613; fft 0.024 / 0.418 / 0.041; gemv 0.056 / 0.118 / 0.073. The 512 x 512 dense product gains only on the card
plan (0.296 -> 0.047, native 0.042); under the router's own plan it stays at 0.29, two causes open. Conjugate gradients about
1.8x native, not traced. A crash at a library's first call refused before the driver was loaded (20 of 24 on the unfixed build)
is fixed for cuBLAS gemm, gemv and trsm, cuBLASLt and cuFFT: 0 of 40.

Proofs on exactly 8a7fba991 (r37-pr e783139b3 plus the patch, A10G rig, built from empty): unit tests 212 of 212, stand-in
suites 24 of 24, the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0`. With both names on (355bfd44c): 211 of 211,
24 of 24, 0 different both ways. NOT built together with 0205 and CARDMEM's "lazy" part before this fold.
`turbo/docs/spmv-r37.md` at this commit still says both names are defaults; a correction follows with the RTX PRO 6000 results.

## Fold decision: the cold run left on the CPU (patch 0203) and a dead run stored as a price (patch 0211), part I, r37-coldrun 30084c006

Folded, both active with no new switch (`VGPU_HOST_GPU_ROUTE_LOAD_BUDGET=0` brings 0203's old rule back).

0203: the router may spend 3 % of the run's time so far on trials, and the card's module loads, paid once, were charged to that.
On the RTX PRO 6000 the first card window needs about 0.77 s (0.72 s of it loads) and had 0.58 s, so it ended early and the choice
was chance. A window over budget only because of loads now goes on while the loads are under a tenth of the run's time so far.
Cold mini-B series with the first run left on the CPU: RTX PRO 6000 11 of 30 -> 0 of 30 (after the merges 7 of 15 -> 0 of 15);
A10G 0 of 70 and 0 of 30; A10G with emulated slower loads 13 of 30 -> 0 of 30. A miss costs about 4.6 s over the first four runs.
No loss outside the noise on mini-h2048, resnet50, the 6-layer GPT, short programs and Ollama; two small-kernel programs are at
most 1.1 % slower over four runs, ranges overlapping. Tie-aware verify: 881 runs as native, 15 at a tie, 0 failures.

0211: a run that the engine itself stopped (memory refused, or a kernel's fatal error) stored its short time as a price and could
also be taken for a short program by the history. Now no price is stored; a memory stop sets the policy aside until the settings
differ or a tenth more memory is free. Reproduced with a small program on both cards, one series each.

Proofs (A10G rig): on the merge with r37-pr 49c911344 (396f87b0b) unit tests 213 of 213 and stand-in suites 24 of 24; the 140
files 0 different both ways on the merges up to 6a6c79524 and unset on the merge with 63ba63434. NOT built together with patch
0202 before this fold. Not tested: 0211 with a full spill disk or a kernel fault on a real card; a real driver compile of many
seconds inside a card window.

Proof of r37-pr 8cd1eb7a1 itself (0202, 0203 and 0211 together with 0205, CARDMEM's "lazy" part and 0214), part K's rigs, built
from empty: unit tests 214 of 214 and stand-in suites 25 of 25 on the A10G; the 140 files 0 different unset and with
`VGPU_HOST_GPU_DEFAULTS=0` on the RTX PRO 6000 against 49c911344. 49c911344 itself on the A10G: 211 of 211, 23 of 23, 140 files 0
different both ways. On the card with nothing set (A10G, 5 runs each): mini-B settles at 7.5 s (native 7.0 to 7.1), native's
tokens 5 of 5; mini-h2048 at 6.4 to 6.5 s (native 6.3), native's tokens in the settled runs. Part K's write-up is
`turbo/docs/helpkeep-r37.md`; HELPKEEP and LAUNCHREP stay off (what HELPKEEP gained was the defect 0205 fixes).

## Fold decision: CARDMEM and ROUTE_FIRSTUSE become defaults beside LAUNCHPATH (part C, r37-settle-def aa7566ccd)

Folded with all three names in both default lists (`VGPU_HOST_GPU_DEFAULTS=0`, or each name at 0, turns them off).

The round 36 series where the router did not settle with LAUNCHPATH and CARDMEM both on was not caused by the two switches: main
with neither on fails most often. From an empty compile cache two faults kept a program off the card: the card's first whole run
carries about 1.2 s of one-time loads, loses by more than 1.10x and is never retried (`VGPU_HOST_GPU_ROUTE_FIRSTUSE` allows one
more run), and the history hold (0198, folded earlier). mini-h2048, empty caches, RTX PRO 6000, 20 series of 8 runs, settled on
the card, main -> with both fixes: neither switch 0 -> 20; LAUNCHPATH 13 -> 20; CARDMEM 6 -> 20; both 14 -> 20.

All three on (15157d89b, last 5 runs of 2 series, tokens a second; native / before / on): mini-B empty caches 49.6 / 28.4 / 41.0;
mini-h2048 empty caches 97.1 / 40.2 / 77.0, kept caches 97.2 / 51.2 / 76.8. Seven short programs: identical outputs, six level,
sc_gpu with empty caches 0.330 -> 0.360 s (FIRSTUSE's cost).

Proofs on 8495c3c72 (the code of this fold; RTX PRO 6000 rig, built from empty): unit tests 215 of 215; stand-in suites 25 of 25;
the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0` against a build of r37-pr 8cd1eb7a1; from empty caches
mini-h2048 settled on the card in 4 of 4 series (last run 4.11 s) and mini-B in 2 of 2 (3.97 s); tokens against native: mini-B 16
of 16 the same, mini-h2048 19 of 32, the other 13 first differing at a 1-ulp native tie; the logit check found nothing bad but
covers only 2 of the 4 mini-h2048 series. Not tested: Qwen4 with FIRSTUSE (does not fit the 62 GB host); an A10G with the three
together; AMD.

## Fold decision: the persistent helper's AUTO mode, off, and three fixes with no switch (part L, r37-helperdef c8281cdab, patch 0206)

Folded with `VGPU_HOST_GPU_HELPER_AUTO` OFF (reverting c8281cdab makes it a default). The default is the user's decision: a
helper process outlives the program by 60 s.

The 250 MiB the round 36 helper held is the CUDA context, all of it. AUTO gives the context back 1 s after a program and starts
the helper only for the second short program in a row. After the last program: card memory 250 MiB for 1.02 s then 0 (round 36
helper: 250 MiB for 60 s); host memory 118 MB for 1 s, then 30.5 MB until 60 s. A program that runs alone starts no helper.
A10G, no helper divided by the variant, round 36 helper / AUTO: suite of 11 programs 1.32 / 1.26; programs 2 s apart 1.63 / 1.33;
build and run x 5 2.79 / 1.65; 48 CUDA Samples under 2 s 1.20 / 1.19; geometric mean of 9 sequences 1.82 / 1.53. Two samples are
slower with either helper (radixSortThrust 0.51 -> 0.60 s, simpleIPC 0.31 -> 0.36 s).

Active with no switch, each with a unit test: a negative steady time no longer makes the parser drop every program's router
record (the round 29 router; with AUTO it had made the 48 samples 0.78x); a run through the helper no longer clears the program's
note that it is faster in the simulator; a helper with libraries no longer loses idle time with every program.

Proofs on c8281cdab (A10G rig, built from empty, against r37-pr 8cd1eb7a1): unit tests 214 of 214, stand-in suites 25 of 25,
helper test 53 of 53, the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0`. On earlier merged trees with AUTO as a
default: 211 of 211, 23 of 23, helper test 53 of 53 plain and under ASan+UBSan and TSan, 140 files identical in three settings,
480 random helper kills all right. NOT built together with the CARDMEM and ROUTE_FIRSTUSE defaults before this fold.

## Fold decision: driver-API launches on LAUNCHPATH's sites and the launch lane, both off (part J, r37-qwen4bypass 4300939da, patch 0204)

Folded with `VGPU_HOST_GPU_DRVPATH` and `VGPU_HOST_GPU_LAUNCHLANE` OFF by default, as the part recommends: the lane skips a lock
every other path takes, and one card and driver are behind it. Both do nothing where LAUNCHPATH is off.

Qwen4's 29,577 launches outside the cached path are Triton's (`cuLaunchKernelEx`); 81 % come before the first token, so they were
not the decode gap. Most of the gap was LAUNCHPATH's own cost per launch (about 0.8 us in Qwen4, cache misses). RTX PRO 6000, ms a
token, native / LAUNCHPATH + both / LAUNCHPATH / LAUNCHPATH off: Qwen4 86.02 / 89.97 / 93.63 / 116.19; mini-B 19.42 / 22.25 /
23.12 / 33.49; mini-h2048 10.28 / 12.46 / 12.77 / 19.31. Token ids native's in every kept run. The stress test found a deadlock
in the lane (fixed) and two devices sharing one lane (fixed); ThreadSanitizer 0 reports; 1,500 rounds on the card 0 words wrong.
`vgpu smi` can be up to 127 launches behind between waits (63 with LAUNCHPATH alone).

Proofs on 4300939da (RTX PRO 6000 rig, built from empty, nothing set, against a build of r37-pr 8cd1eb7a1): unit tests 216 of
216, stand-in suites 28 of 28, the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0`. With the switches on, on
earlier merged trees: 212 of 212, 26 of 26, 140 files 0 different. NOT built together with the CARDMEM and ROUTE_FIRSTUSE defaults
or patch 0206 before this fold. Not tested: two GPUs, CARDMEM with the lane, AMD, a training run, another card.

Test fix taken alone (part F, 4cf1809ee): step 4 of the `stopped` stand-in suite (0211) priced its three policies within 3 % of
each other, so the fifth run's choice was nearly a coin toss, and when the card was chosen the memory shortage the step waits for
never came. Under load (10 busy loops on 8 vCPUs) the step failed 8 of 10 on r37-pr 8cd1eb7a1. The step now makes the stand-in
card slow (`STUB_SYNC_MS=5`) and checks the card was not chosen: 25 of 25 under the same load. One test file; none of 0211's code.

Second test fix for the `stopped` suite (part F, 7e14ebc77), replacing the check added in 4cf1809ee. That check ("the fifth run is
not on the slow card") failed in 1 of 8 quiet runs on r37-pr ceb3b5ce7 and 6 of 24 in part D's loops: a 5 ms wait does not make
the card's price lose reliably (the fifth run got the card as a trial in 27 of 34 failures), and `ROUTE_FIRSTUSE=0` did not help.
Step 4 now requires that memory stopped the fifth run (the program's "stopped by cudaErrorMemoryAllocation" and the engine's
`host_gpu_route2_stopped: by=memory`), however the run started; the 5 ms wait stays so that a card run cannot finish whole.
Loops with nothing set, 25 quiet and 25 beside 10 busy loops: ceb3b5ce7 0 failures in 50, part F's merge 342fd441c 0 in 50;
17 of the 100 fifth runs started on the card and memory stopped all 17. The first fix was taken on loops from trees older than
the head it went onto; this one was looped on the head itself.

## Fold decision: LIBSTAY and LIBS2_MORE_SPARSE become defaults (part H, r37-spmv 4a0eb02f6)

Both names are now in both default lists, beside LAUNCHPATH, CARDMEM and ROUTE_FIRSTUSE.

Proofs on 4a0eb02f6 (r37-pr 07ca6ea87 plus the two names; RTX PRO 6000 rig, built from empty): unit tests 215 of 215, stand-in
suites 25 of 25 run alone, the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0` against a build of 07ca6ea87;
crash hunt 0 of 80; the early call right for all 8 libraries; operand guard 30 of 30; sparse checks with native's bytes 174
(native repeats 176), library checks 106 (native repeats 134). On the A10G with both on (355bfd44c, an older head): 211 of 211,
24 of 24, 140 files 0 different both ways, crash hunt 0 of 40.

RTX PRO 6000, ms, native / 07ca6ea87 / both on, native's bytes in every row: spmv 0.0307 / 0.125 / 0.0336; chain of 20 0.243 /
2.78 / 0.305; fft 0.0161 / 0.416 / 0.0255; gemv 0.0212 / 0.0603 / 0.0235; dot 0.0170 / 0.0322 / 0.0188; conv 0.0357 / 0.743 /
0.0376; 1,000 triangular solves 3.08 / 48.9 / 3.11; conjugate gradients 0.734 / 0.986 / 0.979 (no gain left). No regression:
resnet18 0.750 / 0.754; mini-B decode 0.811 / 0.805 s; mini-h2048 0.280 / 0.282 s; tokens native's in all kept runs.

The 2-file difference of heat2d in an extra sm_120-built comparison is the program's own: it reads a malloc'ed buffer it only
partly sets (the reference tree alone gives 9 results in 12 runs; with zeroed mallocs all 48 runs over both trees give one hash).
One cold first run of mini-B gave other tokens; the same sequence came from a cold first run with both switches off, so cold
first runs of mini-B are not always token-equal, with or without this change (open, see part L's rows).
NOT built with what r37-pr gained after 07ca6ea87 (0204, off by default, and the two `stopped` test fixes) before this fold. No
A10G run of the two names together with CARDMEM and ROUTE_FIRSTUSE.

## Fold decision: TORCHFIRST becomes a default, and merge sort is admitted in 0199 (part D, r37-torchfirst-a10g 922f2bce2)

TORCHFIRST is now in both default lists (`VGPU_HOST_GPU_TORCHFIRST=0` turns it off). 0199 admits CUB's merge sort (three kernels,
one tuning from the older generations to the newest in CUDA 13.0 to 13.3; an independent review of the policy hub called it safe;
CUDA 12 stays refused). Unique-by-key, transform and radix sort stay refused when another card generation is simulated.

A10G, own profile, empty caches, seconds, medians of 2 series on 1a873eecc; native run 1 / TORCHFIRST=0 run 1 / default run 1,
then runs 1 to 4: enc 2.20 / 13.76 / 2.32, 20.83 -> 9.14; mlp 3.88 / 12.00 / 4.13, 23.71 -> 15.79; mini-B 5.94 / 10.60 / 7.24,
29.06 -> 26.32; h2048 5.46 / 7.10 / 6.34, 24.16 -> 23.37. On an earlier tree the 6-layer GPT's first run: 214.56 -> 5.84 s
(native 5.59). Outputs within the same bounds as with the switch off. Cost: h2048's first run is 0.7 to 1.0 s slower when another
card is simulated.

Merge sort, graph training on the A10G, ms a step (native 3.8), main / 0199 / 0199 with merge sort: as rtx-pro-6000-server
error 700 in 5 of 5 / 488.7 / 188.0; as t4 7.3 (and right at this size) / 706.5 / 234.8. The t4 case is still 32 times slower
than main was: a release note. Measured before 0205 and CARDMEM; not repeated.

Proofs on 1a873eecc (r37-pr ceb3b5ce7 merged; A10G rig, built from empty, nothing set): unit tests 217 of 217; the 140 files 0
different unset and with `VGPU_HOST_GPU_DEFAULTS=0`; the 410 + 330 sort checks as t4 0 wrong with defaults and ALL=1; stand-in
suites 27 of 28, the one failure being the `stopped` suite's old step 4, which passes 20 of 20 on this tree with the corrected
test. The full suite set was not run again with that test. On 78a86809f (r37-pr 8cd1eb7a1): 214 of 214, 25 of 25, 0 different,
0 wrong. NOT built together with the LIBSTAY and LIBS2_MORE_SPARSE defaults before this fold. Not tested: any sm_120 card with
either change this round; CUDA 12 wheels on a card.

Proof of r37-pr 07ca6ea87 itself on an A10G (LAUNCHPATH, CARDMEM and ROUTE_FIRSTUSE as defaults with part L's fixes; part L's
rig, built from empty, nothing set): unit tests 215 of 215; stand-in suites 25 of 25; the 140 files 0 different unset and with
`VGPU_HOST_GPU_DEFAULTS=0` against a rebuilt 8cd1eb7a1. Three cold series of 6 runs each, all caches emptied: mini-B settled on
the card in 3 of 3 from run 1, run 6 6.11 s [6.08, 6.13] (native 5.95), all 62,438 launches on the card; mini-h2048 run 1 on the
CPU then settled on the card in 3 of 3, run 6 5.39 s [4.98, 5.40] (native 5.45), decode 38.8 to 39.3 tok/s against about 50
native. Tokens: mini-h2048 18 of 18 native's; mini-B 17 of 18. Twenty more cold first runs of mini-B with logits per tree:
07ca6ea87 15 the same, 5 ties, 0 bad; 8cd1eb7a1 16 the same, 4 ties, 0 bad; every tie at step 12, where native's two best
logits are 2 ulps apart, so cold first runs of mini-B differing in tokens is that tie and not new. The 11-program suite, sum of
wall time: nothing set 5.13 s, `DEFAULTS=0` 6.35 s, native 6.44 s; all 308 runs right. The raw rows of this proof were lost in
the rig clean-up; only these summaries remain.

## Fold decision: a library call during the driver's start is no longer answered "never in this process" (part H, r37-libstart b9ee97f49, patch 0216)

Folded, active with no switch. A defect older than round 37: a library call made while the start thread loads the card's cuBLAS
(SAFEWARM's record, 0130) was answered "never in this process"; the shim then asked no more and the rest of the program ran on
the host. It showed in the router's CPU trial run and in nearly every run when the driver is not started ahead. The refusal is
now its own flag, set only when a load has ended and failed.

RTX PRO 6000, 8,000 products of 512 x 512 per process, one series each, 07ca6ea87 / with 0216: driver not started ahead, runs 2
to 6, 13.3-13.6 s / 3.8 s; the same with LIBSTAY and LIBS2_MORE_SPARSE on 13.4-13.6 / 1.9-2.0 s; driver ahead, run 3 (the CPU
trial) 13.5 / 6.6 s; other warm runs level (3.3-3.7 / 3.4-3.5 s).

Proofs on 5f5c28ba7 (0216 alone on r37-pr 07ca6ea87; RTX PRO 6000 rig): unit tests 215 of 215, stand-in suites 26 of 26, the 140
files 0 different both ways, crash hunt 0 of 80; the new `libstart` suite fails on 07ca6ea87 in 3 of 3 runs and passes with the
patch in 5 of 5. NOT built on one tree with LIBSTAY and LIBS2_MORE_SPARSE as defaults (the rows set them by hand), nor with what
r37-pr gained after 07ca6ea87 (0204, TORCHFIRST default, merge sort) before this fold. Not run on an A10G.

## Fold decision: JAX, TensorFlow and CuPy speed under FRAMEWORKS=1 (part G, r37-fwspeed 7393f73ce, patch 0201)

Folded as built, OFF: everything sits behind `VGPU_HOST_GPU_FWSPEED`, which acts only under `VGPU_HOST_GPU_FRAMEWORKS=1`, and
FRAMEWORKS stays off by default (PyTorch rows incomplete; no card of another architecture). Write-up: turbo/docs/fwspeed-r37.md.

A10G, FRAMEWORKS=1, third of 3 runs, native / turbo ms a step, on b339459a8: JAX MLP with native's saved autotuner picks
1.655 / 1.702; TF MLP 3.522 / 3.527; CuPy mix 6.217 / 7.224; all 18 runs with native's bits, no launch in the simulator. Earlier
rows (0201 over r37-pr 2cf8caec3), native / before / now: TF transformer forward 11.94 / 197.0 / 11.89; CuPy mix 6.209 / 41.52 /
7.263; JAX MLP's first result 1,236 s -> 7.2 s (native 9.4).

JAX's run-to-run output difference (0.23) is XLA's autotuner picking different kernels per run, natively too; with the picks
fixed turbo gives native's bits for all five saved sets. A 0.63 difference seen once came from another process filling the card:
266 launches fell back to the simulator, whose rounding this training loop amplifies (native with its starting weights moved one
rounding step ends 0.54 to 0.64 off). Open, not from 0201: that fall-back gives no warning naming the cause.

Proofs on b339459a8 (0201 merged with r37-pr 095b45404; A10G rig, built from empty, nothing set): unit tests 218 of 218; stand-in
suites 28 of 28 alone; the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0` against 095b45404. NOT built with what
r37-pr gained after 095b45404 (TORCHFIRST default, merge sort, 0216) before this fold. Not run on that head: the card test, the
PyTorch rows, the convolution nets and transformers.

## Fold decision: UNBACK becomes a default and QUEUES defaults to auto (part F, r37-queues f3edb64c6, patch 0200)

UNBACK (card memory released when the program frees it) is now in both default lists, the seventh default of the round, and
`VGPU_HOST_GPU_QUEUES` defaults to `auto` (two driver queues when the convolution fix is active). CUTGUARD stays built and off:
it never acts on an A10G and needs an sm_100+ card before it can be a default. Write-up: turbo/docs/queues-r37.md.

A10G, 95323f374 against r37-pr ac803c8a3: convnext_tiny training 77.07 ms a step [77.01, 77.13] against 80.84 (native 75.20);
mini-B 44.17 and 44.09 ms a token (A/A) against 43.81, no change shown, native's tokens in 9 of 9; the 128 MiB allocate/free loop
0 wrong, 546 MiB on the card at round 50 against 6,674 with `UNBACK=0`, a round 5.16 ms against 1.29; the 4-model program, 4
loops x3, 7.82 s against 7.52 (4 % slower: UNBACK's known cost when the card never fills; with 12 loops, where it would fill,
22.6 s against 140.6 s on an earlier tree, native 13.5). A kernel reading freed card memory now gets zeros.

Proofs on 95323f374 (r37-queues merged with r37-pr ac803c8a3, the six-defaults head; A10G rig, built from empty, nothing set):
unit tests 217 of 217; stand-in suites 28 of 28; the 140 files 0 different unset and with `VGPU_HOST_GPU_DEFAULTS=0` against
ac803c8a3. NOT built with 0216 and 0201 before this fold. Not covered: any card but an A10G, more than one card.

Proof of r37-pr ac803c8a3 itself (the six defaults together; part D's A10G rig, built from empty, nothing set): unit tests 217 of
217; stand-in suites 28 of 28; 99 cold first-run rows clean (gpt run 1 209.51 -> 5.81 s, native 5.59; enc 13.89 -> 2.31; mlp
11.98 -> 4.15; mini-B 10.58 -> 7.47; h2048 7.09 -> 6.10); the 140 files 0 different both ways against 095b45404; the 740 sort
checks as t4 0 wrong.
