# Round 29 part J: the whole Ergo over N host cards (branch r29-multicard, no turbo patch)

Branch `r29-multicard` off `r29-fold` 22091a26. Status: the code for the 8-card run is ready and measured on a 4-card dev rig; the 8-card run itself
has not happened (section 6 is its plan). Every number here is measured unless it says "estimate". Data: `docs/multicard-r29-data/`. Scripts:
`scripts/r29-multicard/`.

Dev rig: g6.12xlarge, 4x NVIDIA L4 24 GB (sm_89, no P2P: `nvidia-smi topo -m` says NODE between every pair), 48 vCPU, 181 GiB, us-east-1,
driver 620.70.10, CUDA 13.0 toolkit, ROOT `~/r29` on the instance-store RAID (`/opt/dlami/nvme`). Tree `base` = r29-fold 22091a26 built by
`scripts/r29-multicard/build.sh` (Release, LTO off). Profile `nvidia/l4`, `VGPU_DEVICE_COUNT` = the cards used, one simulated device per card.

## 1. What existed

- **One simulated device per host card** (patch 0008 era; `turbo/files/docs/perf-design/12-host-gpu-turbo.md` section 19). Turbo makes one
  `Runtime::Impl` per simulated device: its own driver context on host card S, window, residency, module cache, statistics. Every card path
  (ALL, BIGCARD, MEMTRACK, ERGOCARD, ERGO2, the library hand-overs) lives in that per-device runtime, so it already works per device.
- **MULTI2** (0082, `turbo/docs/multi2-r28.md`): card-to-card copies between two devices' windows; with peer trust 2.24x on `all_reduce` (2 L4s).
- **Part G** (branch `r29-multi3` 73c2a91c, `turbo/docs/multi3-r29.md`, never built): NVLink peer grants and pricing (0096), and `ergo_multi.cu`:
  ergo_real with its layers split over several devices, the hidden state crossing with `cudaMemcpyPeer`, software E2M1 below sm_100.
- **The Ergo harness** `scripts/r16/ergo_real.cu`: one decode token through real MoE layers 1-63 (not layer 0, not the head), a pseudo-random
  cache, its own stage-by-stage check (`turbo/docs/ergocard-r28.md`, `turbo/docs/ergo2-r29.md`).

## 2. Route chosen, and why no turbo patch

The model is a chain of layers; one token visits them in order. The simplest split is a pipeline: layer blocks on devices 0..N-1, each simulated
device on its own host card, the 32 KiB hidden state copied between devices once per block boundary. That needs nothing turbo does not already do
(section 1, first item), so the work is in the program. Measured before building anything (section 4): on 1, 2 and 4 L4s every launch of every
device ran on its own card (`host_gpu_card: device_slot=S ... launches_sim=0` for each S), the check passed, the bits were the same for every
card count once one timing-dependent library route is pinned (section 4b), and MULTI2's card-to-card copy changed nothing (the crossings are
32 KiB, about 30 us each). Peer access, NVLink and part G's grants are not used: the program never enables peer access and never reads another
device's memory in a kernel.

## 3. The program: `scripts/r29-multicard/ergo_full.cu`

Part G's `ergo_multi.cu` (itself ergo_real), with:
- **layer 0**, the dense one (`feed_forward.up.weight` 32768 x 8192, relu^2, `feed_forward.down.weight`; transformers' `ErgoMLP`, read from
  `transformers/models/ergo/modeling_ergo.py` on the rig), with its stages in the check;
- **the head** on the last device: final norm (`norm.weight`), output projection (`output.weight`, 262144 x 8192 bf16, float32 sums through
  `cublasGemmEx`, as `ErgoLinearWithFP32Output`), greedy token; the token's embedding row (`tok_embeddings.weight`, float32) is copied from the
  mapped file, so the 8 GiB table never goes to a device; the check adds `final_norm`, `lm_head` and "the device's token is the reference's
  unless the two logits are within the bound";
- **split=auto**: contiguous blocks with the smallest largest block in bytes, the head counted with the last block; `split=0,0,1,...` by hand;
  `layers=all` takes every layer in the manifest;
- **gen mode** (`prompt=<ids> new=<n>`): a real token sequence from position 0, one decode step per token, the key/value cache filled by the
  device (allocated with `cap` rows per head, the attention reading the first C through the cache's stride; ERGO2's in-place attention accepts
  the stride), n greedy tokens out; one uncounted step first; `check=1` checks the last step (the cache rows before it are the device's own);
- **load_threads=N**: each device's layers loaded by a thread of its own (8.1 s against 17.0 s for 68.6 GiB on 4 L4s, same bits);
- bench mode (no `prompt=`) is ergo_real's (pseudo-random cache, ctx 512 and 32768), with `embed=<id>` for a real token's row.

Helpers: `ergo_prep_full.py` (ergo_prep.py for every shard present, shard 1 and layer 0 included), `tok.py` (the checkpoint's tokenizer.json),
`ergo.sh` (build and run variants), `decide.sh` / `confirm.sh` (the dev-rig matrices), `table.py`, `setup.sh`, `push.sh`, `full8.sh` (the
8-card run), `build.sh` / `checks.sh` (part G's).

The weights: Amazon-FMR/Ergo revision 6c3135eb, 65 shards, 583.1 GiB (Hub tree listing); shard 1 = `tok_embeddings.weight` (F32), `norm.weight`,
`output.weight` (BF16); shard N+2 = layer N. On the device: 69.35 GiB for layers 0-7 + head (native, 4 L4s). Whole model on devices (estimate
from the per-layer bytes): layer 0 1.4 GiB, each MoE layer 9.04 GiB, head 4 GiB: 574 GiB, 72 GiB a card on 8 cards.

## 4. Dev-rig results (4x L4)

Variants (`scripts/r29-multicard/ergo.sh`; every simulated row with `VGPU_HOST_GPU_ROUTE_DIR=off VGPU_MEMO=0 VGPU_THREADS=16 VGPU_JIT=1
VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1 VGPU_TC_EXACT=0`, taskset 0-47, `load_threads=4`):
- `native`: `ergo_full_native` on the real cards (CUDA 13.0 cuBLAS, cuDNN 9.29 from the venv), no simulator;
- `ec2`: the 0090 defaults + `ALL BIGCARD MEMTRACK MEMTRACK_USER ERGOCARD ERGO2` (part D's best one-card set);
- `ec2w`: ec2 + `VGPU_HOST_GPU_LIBS_WARM=0`; `ec2w_again`: the same command (A/A); `ec2m` / `ec2wm`: + `MULTI2`;
- `d0ec2w`: ec2w with `VGPU_HOST_GPU_DEFAULTS=0` (the control); `d0` / `dflt`: DEFAULTS=0 / nothing set, without ALL (most work in the simulator).

Layouts: A = layers 4,5 (bench, ctx 512 and 32768, `head=0`); B = layers 4-7 (7 is global); C = gen, layers 0-7 + head over 4 cards (the only
count 69 GiB fits), prompt "The capital of France is" = `2,1120,5339,544,8630,593`, 6 new tokens; D = gen, layers 0,1 + head (14.3 GiB). The
output of a truncated model is not text: C and D check plumbing, bits and time, not language.

### 4a. decides (`decide.sh`, `docs/multicard-r29-data/decide/`), 3 runs each, median (min-max)

| layout | cards | native | ec2 | ec2m | d0 | dflt |
|---|---|---|---|---|---|---|
| A, s/group 512 / 32768 | 1 | 0.0077 / 0.0077 | 0.0092 (0.0092-0.0092) / 0.0081 | - | 0.778 / 0.794 | 0.790 / 0.815 |
| A | 2 | 0.0077 / 0.0077 | 0.0083 / 0.0082 | 0.0083 / 0.0082 | 1.057 / 1.057 | 1.059 / 1.066 |
| B | 2 | 0.0154 / 0.0161 | 0.0164 / 0.0192 | 0.0164 / 0.0192 | - | - |
| B | 4 | 0.0154 / 0.0161 | 0.0165 / 0.0193 | 0.0165 / 0.0193 | - | - |
| C, s per token (tok/s) | 4 | 0.0509 (19.64) | 0.0528 (18.92) | 0.0528 (18.93) | 1.475 (0.678) | 1.486 (0.673) |

- Every device's launches ran on its own card in every ALL row: C ec2 `host_gpu_card: device_slot=0..3 launches_card=1032/960/960/492
  launches_sim=0`, 19.8 / 18.5 / 18.5 / 13.4 GiB to the cards, 2-13 MiB back.
- **Bits.** native: the same on 1, 2 and 4 cards. ec2: the same on 2 and 4 cards at both contexts, the A/A rows equal, **but 1 card against 2
  cards differed at ctx 512** (out hash cec8a8c8 against dc952160; 32768 equal). Cause (summary lines of the two runs): cuBLAS's warm-up
  diversion (`VGPU_HOST_GPU_LIBS_WARM`, patch 0029/0061: a product of a new shape goes 0060's held path while the card library loads its kernel on
  a thread of its own). It took 40 calls on one card and 5 on device 0 of two (`host_gpu_libs warm_calls=40` / `5`, `host_gpu_settle host=40` /
  `5`): which products go which way depends on timing and on how many calls a runtime sees, so the bits depend on the card count. Not a multi-card
  path; it is the same on one card from run to run only because the timing repeats.
- MULTI2 changes nothing: the only copies between devices are the 32 KiB hidden state (`xfer_s` 0.00003 s per crossing, both ways).
- The simulator rows (d0, dflt) are 36 % slower on 2 devices than on 1 (0.778 -> 1.057 s): not investigated (not the card path; section 8).

### 4b. confirm with LIBS_WARM=0 (`confirm.sh`, `docs/multicard-r29-data/confirm/`), 3 runs each

| layout | cards | native | ec2w | ec2w_again | d0ec2w |
|---|---|---|---|---|---|
| A, s/group 512 / 32768 | 1 | 0.0077 / 0.0077 | 0.0081 / 0.0081 | 0.0081 / 0.0081 | 0.0082 / 0.0082 |
| A | 2 | 0.0077 / 0.0077 | 0.0082 / 0.0082 | 0.0082 / 0.0082 | 0.0083 / 0.0083 |
| B | 2 | (4a) | 0.0164 / 0.0191 | - | 0.0165 / 0.0193 |
| B | 4 | (4a) | 0.0165 / 0.0192 | - | 0.0166 / 0.0194 |
| D, s per token (tok/s) | 1 | 0.0277 (36.06) | 0.0284 (35.26) | - | 0.0283 (35.32) |
| D | 2 | 0.0278 (36.02) | 0.0284 (35.19) | - | 0.0283 (35.33) |
| C | 4 | 0.0509 (19.65) | 0.0528 (18.94) | 0.0527 (18.96) | 0.0528 (18.95) |

Every range is within 0.0001 s of its median except native C (0.0509-0.0514). ec2 in C (LIBS_WARM unset): 0.0528, the same as ec2w.

Output bits (FNV of every layer's output; in gen, of every step's logits):

| layout | native | ec2w (and its A/A) | d0ec2w |
|---|---|---|---|
| A 512 / 32768, 1 card = 2 cards | b2c6218c / e6387200 | dc952160 / ce43cd2a | cec8a8c8 / 6ccd5f5a |
| B 512 / 32768, 2 cards = 4 cards | dd940cf7 / 9c77d111 | 91219c39 / dff797fc | d12c66df / 0faa0af5 |
| D logits, 1 card = 2 cards | f0d26d74 | 7bb7bebf | 8407817a |
| C logits, 4 cards | c2a62886 | eaee4e61 (= ec2) | 5b6ff537 |

- **With LIBS_WARM=0 every turbo setting gives the same bits on 1, 2 and 4 cards**, and the same as its A/A run. Different settings give
  different bits (card cuBLAS against 0060's kernels, ERGO2's attention order), as on one card before.
- Tokens: every row of C gives `1473,60073,230980,169678,106455,15158`, every row of D `62957,136706,215385,75593,202811,232923` (native, card,
  simulator alike).
- LIBS_WARM=0 also removes the one-card first-context cost: A 1 card ctx 512 0.0092 -> 0.0081 s/group.
- ec2w is 1.037x native on C (0.0528 / 0.0509), 1.025x on D, 1.07x on B ctx 512 and 1.19x on B ctx 32768 (the global layer's attention on the
  L4: part D measured 1.15x native on the RTX PRO 6000).

Verify error per timed row (ergo_full's check, the same in every run of a row): worst stage error / bound 0.5 in every row (native included);
routing same as the reference in every layer of every row; head: the device's token = the reference's in every gen row
(`head_top_ok=1`, `chain_top_same=1`). Chain (independent double-precision pass) relative RMS difference, judged part:
A 512 / 32768: native 2.08e-3 / 4.26e-3, ec2w 2.00e-3 / 2.51e-3, d0ec2w 2.01e-3 / 3.54e-3; B: native 7.60e-3 / 5.81e-3, ec2w 6.34e-3 / 5.05e-3,
d0ec2w 6.88e-3 / 7.17e-3 (chain routing 3/4 at 32768 for native and ec2w: the near tie documented in ergocard-r28); C: native 5.13e-3, ec2w
5.48e-3, d0ec2w 9.69e-3; D: native 2.86e-3, ec2w 3.09e-3, d0ec2w 3.39e-3. All under ergo_real's 0.05 bound.

Memory (`memsample.sh`, C ec2w, 68.6 GiB on the devices): host memory in use at most 74 GiB, process peak RSS 138 GiB (the simulator's copy of the
weights plus the mapped files). Load: 7.5 s with `load_threads=4`, 17.0 s with one thread (same bits); native 2.5 s.

### 4c. More on the dev rig (`docs/multicard-r29-data/extra/`), 2 runs each unless said

| run | native | ec2w | d0ec2w | cpu (no card) |
|---|---|---|---|---|
| gen, layers 0-7 + head, 4 cards, 64 new tokens: s per token (tok/s) | 0.0513 (19.49) | 0.0529 (18.93) | - | - |
| gen, the same, 2 new tokens, 1 run | - | - | - | 1.507 (0.663) |
| bench, layers 0-7 + head, 4 cards, pseudo-random input: s/group 512 / 32768 | 0.0510 / 0.0522 | 0.0534 / 0.0589 | 0.0534 / 0.0587 | - |
| bench, the same, input = the embedding of token 8630: s/group 512 / 32768 | 0.0510 / 0.0522 | 0.0534 / 0.0588 | 0.0534 / 0.0587 | - |

- 64 tokens: native and ec2w agree on the first 11 tokens and then part (the truncated model's logits are near ties; every step's check of
  the last step passes in both). Two runs of the same row give the same 64 tokens.
- **Bench with a pseudo-random input through the real layers 0-3 fails the chain bound**: with ec2w and d0ec2w the judged chain difference is
  9.7e-2 at ctx 512 (bound 0.05; native 3.0e-2), rising at layer 4 (max |diff| 30.7 against an RMS of 3.6) while every stage check passes
  (worst 0.5 of its bound). It is the independent pass amplifying bf16 rounding on an input no token produces. With a real token's embedding as the
  input every row passes with 4.6e-3 to 6.4e-3. full8.sh's bench rows therefore use `embed=8630`.
- cpu (turbo, no card): 1.51 s per token for 8 layers + head, 29x the card rows.

### 4d. full8.sh dry run on the L4 rig (`docs/multicard-r29-data/smoke-l4/`)

`NDEV=4 G=nvidia/l4 full8.sh smoke` on the mc tree (r29-multicard head) with the 8 layers that fit: native 0.0509 s per token (19.63 tok/s),
ec2w 0.0527 (18.96), both CHECK ok, the same 4 tokens; `text.txt` decodes them (" fl LF insta Gaps": the truncated model). The script's
phases, table and decode work end to end; only the layer count and the card differ on the 8-card rig.

## 5. Proofs

This branch changes no file under `turbo/`, `engine/` or `.github/` (`git diff 22091a26 -- turbo engine .github` is empty): only
`scripts/r29-multicard/` and `docs/`. The proofs are therefore of the tree the program ran on (r29-fold 22091a26, "base"), on the L4 rig:
- `turbo/tools/check.sh` on the mc tree: "turbo layer reproduces public resolved (615 files checked)".
- Unit lists (`checks.sh base us`): turbo list 109/109 passed, host_gpu list 11/11 passed.
- The 10 stand-in suites: 9 rc=0 with 0 FAIL (multi, stub, graph, alt, vmm, warm_exit, r28_settle, r28_torchk, fusion);
  **run_host_gpu_r28_libs2_stub.sh rc=1, 2 FAIL in step 7** (part B's 0092 PREFILL4 step: `host_gpu_prefill4: on=1 trsm_calls=0 entries=0
  syms=0000`, "the stand-in's trsm results did not reach the program"). It fails the same way on origin/r29-fold 988c074e built on the same rig,
  and with DEFAULTS=0, LEAN=0, START=0 or LIBS_WARM=0: it comes with the fold tree on this rig (L4, driver 620.70.10, CUDA 13.0), not with this part (no turbo diff).
  Part B reported it passing on its own rig and tree (p4b). Left to the fold owner (section 7).
- 140-file proof: not run; it proves a turbo or engine change bit-for-bit with switches off, and there is none here.
- Program checks: every timed row of section 4 has CHECK ok (stage errors at most 0.5 of their bound, routing as the reference, the head's token
  as the reference's, chain within 0.05 except the pseudo-random-input bench of 4c, explained there).

## 6. The 8-card run (planned, not run)

**Instance: g7e.48xlarge** (8x RTX PRO 6000 Blackwell Server 96 GB, sm_120, 192 vCPU, 2 TiB): the card of every Ergo number so far, sm_120a for
the hardware E2M1 convert, ERGO2 measured there. NVLink does not matter for this program: one token crosses 7 device boundaries, 32 KiB each
(30 us measured per crossing on PCIe without P2P; MULTI2 changed nothing). Fallbacks with the same scripts: **p5en.48xlarge** (8x H200 141 GB,
sm_90: the software E2M1 decode, `G=nvidia/h200`) or **p6-b200.48xlarge** (8x B200, sm_100a, `G=nvidia/b200`). Not p5.48xlarge (H100 80 GB):
`split=auto` puts 73.8 GiB on card 0 (layers 0-8), 72.5 GiB on cards 1-6 (8 layers each), 67.4 GiB on card 7 (layers 57-63 + head), plus up to
1.1 GiB of cache at ctx 32768 (computed from the measured per-layer bytes; estimate).

**Disk:** the instance-store NVMe (`/opt/dlami/nvme` on the Deep Learning AMI; setup.sh puts `~/r29` there); 583.1 GiB of weights + ~3 GiB of
prepared files + 2 trees ~40 GiB. Root EBS 200 GiB is enough. Without instance store: gp3 1 TiB at 1000 MiB/s and 16000 IOPS (gp3 at its
125 MiB/s default would take 80 min to write the weights).

**Weights:** `hf download` with hf_transfer and 32 workers straight to the NVMe, revision 6c3135eb, all 65 shards plus tokenizer and config
(`setup.sh weights all`; hf checks every file's sha256 against the Hub). Measured on the dev rig: 77 GB in 71 s (1.08 GiB/s); 583 GiB: ~9 min
(estimate), in parallel with the build. Host memory: the simulator keeps its own copy of every device's memory (measured: host memory in use
~ the weights on the devices, RSS ~ twice with the mapped files), so ~580 GiB in use + page cache; fits 2 TiB.

**Steps** (`scripts/r29-multicard/full8.sh`; laptop: `push.sh <ip> r29-multicard mc`; rig: `nohup bash ~/r29/mc/scripts/r29-multicard/full8.sh
<phase>`, progress in `~/r29/runs/full/STATUS`):

| phase | what | hours (estimate) | what it measures |
|---|---|---|---|
| `prep` | packages, CUDA 13.0, venv; then the mc build and the 65-shard download + `ergo_prep_full.py` at the same time; binaries for sm_120a | 0:00-0:30 | download rate, build |
| `smoke` | gen, native and ec2w, prompt + 4 tokens, check=1 | 0:30-0:45 | go / no-go: the first end-to-end tokens of the whole model, native and turbo, CHECK on all 64 layers + head |
| `ab 3` | 3 rounds, rotating order: gen (16 new tokens) then bench (ctx 512, 32768, rep 3) for native, ec2w, ec2w_again, d0ec2w, ec2 | 0:45-2:30 | tok/s and s/group against native, A/A, DEFAULTS=0 control, LIBS_WARM unset, bits run to run |
| `cpu` | one gen run with no card (2-4 tokens) | 2:30-2:45 | the no-card baseline |

A turbo run is load (~30-60 s from the page cache with 8 threads: 7.5 s for 68.6 GiB with 4 threads here) + the first push to the cards
(~50 s: 6.2 s for 68.6 GiB here) + the steps + the check (~30 s); about 3 min (estimate), native about 1.5 min. Suggested hard cap 4 h.

Expected (estimate, not measured): from part D's 9-layer RTX PRO 6000 rows (ec2-like 0.0106 s/group, native 0.0092) scaled to 64 layers +
head: turbo ~0.08 s per token (~12-13 tok/s), native ~0.07 (~14-15 tok/s).

## 7. Not tested

- **The 64-layer run itself** (section 6): no 8-card rig yet. Whole-model numbers in this doc are estimates.
- **8 simulated devices.** `VGPU_HOST_GPU_DEVICES` takes no repeated card, so 8 devices on 4 cards cannot run; 1, 2 and 4 were measured.
- NVLink / peer access (part G's 0096 design stays unbuilt: one token moves 7 x 32 KiB between devices, 30 us each without peer access).
- Cards other than the L4 for the multi-device program (sm_120 RTX PRO 6000, H200, B200); the FP4 MMA path (L4 has none: the MXFP4 GEMVs ran
  as ERGOCARD's decode kernels, the same as the one-card L4 rows).
- Why the simulator path (d0, dflt, no ALL) is 36 % slower with 2 devices than with 1 (0.778 -> 1.057 s/group, layout A).
- Summary lines per device: only the first runtime prints the full summary; the others print `host_gpu_card` only.
- Contexts longer than 32768; batch > 1; tensor or expert parallel splits (pipeline only).
- Why run_host_gpu_r28_libs2_stub.sh step 7 fails on the fold tree on this rig (section 5).

## 8. Recommendation

- **No turbo patch** for multi-card: one Runtime per simulated device on its own card already gives every card path per device, the right
  bits and 0 simulated launches; the program does the split (`ergo_full`, `split=auto`).
- **Run set for multi-card: `ec2w`** = `VGPU_HOST_GPU_ALL=1 BIGCARD=1 MEMTRACK=1 MEMTRACK_USER=1 ERGOCARD=1 ERGO2=1 LIBS_WARM=0`. LIBS_WARM=0 is the
  one setting that makes the output bits the same for 1, 2 and 4 cards (and run to run without relying on timing), and it was not slower in any
  row (A 1 card: faster). Default: leave `VGPU_HOST_GPU_LIBS_WARM` on for one-card programs (a separate default question, not measured here
  outside Ergo); switch it off for multi-card runs and whenever bits must not depend on the card count.
- MULTI2 not needed for a pipeline split (no change in any row).
