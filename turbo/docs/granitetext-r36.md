# granite's text under Ollama against native's (round 36 part P6)

Part K5 found granite3.1-moe:1b's text different from native's on 4 of its 12 prompts in every simulated variant, unchanged defaults included
(`turbo/docs/prefill-r36.md`). This is why, and what it takes to get native's text.

- **The differing tokens are near-ties; native changes the same ones when only its batch size changes** (section 2).
- **Two things of ours tip them** (section 3): the occupancy answer for one flash-attention kernel (2 blocks a multiprocessor where the card says 3), a wrong
  answer; and the first cuBLAS product of each new shape computed on the CPU while the card's library loads, which is only rounded differently.
- **`VGPU_HOST_GPU_CARDREGS`** (new, patch 0179, on by default since the fold) fixes the first. **`VGPU_HOST_GPU_LIBS_WARM=0`** (an existing switch) removes the second.
  Together: 12 of 12. Either alone does not give native's text on all prompts, and CARDREGS alone gives one match fewer than the defaults.
- **llama3.1:8b and qwen3.5:4b: 12 of 12 with unchanged defaults, log-probabilities equal to native's in every bit printed.**

Measured on one A10G (g5.2xlarge, 8 vCPUs, driver 620.70.10), profile nvidia/a10g, Release without LTO, base 33e889e14, `ROUTE_DIR=off`, `VGPU_MEMO=0`,
Ollama 0.21 (granite) and 0.40.21 (the other two), greedy, 8 new tokens, the top 20 log-probabilities kept. Scripts: `scripts/r36-w6-granitetext/`. Data:
`docs/granitetext-r36-data/`.

## 1. Texts

Prompts whose text equals native's, of 12 (`defaults` in this document: before CARDREGS and CARDSTAY became defaults):

| | defaults | CARDREGS=1 | LIBS_WARM=0 | both | both, all-card |
|---|---:|---:|---:|---:|---:|
| granite3.1-moe:1b | 8 | 7 | 10 | **12** | **12** |
| the same, `repeat_penalty` 1 | 9 | 8 | - | 11 | **12** |
| llama3.1:8b | **12** | 12 | 12 | 12 | - |
| qwen3.5:4b | **12** | 12 | 12 | 12 | - |

granite prompt by prompt (`=` native's text), 3 runs each on the merged tree, every run of a variant alike:

| | 66a | 66b | 66c | 195a | 195b | 195c | 483a | 483b | 483c | 1899a | 1899b | 1899c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| defaults | x | x | = | = | = | x | = | = | = | = | x | = |
| CARDREGS=1 | x | x | = | x | = | x | = | = | = | = | x | = |
| both | = | = | = | = | = | = | = | = | = | = | = | = |

(LIBS_WARM=0 alone: 195c and 1899b differ; 1 run per build. The llama3.1:8b and qwen3.5:4b LIBS_WARM=0 cells are one run on the tree without the patch. The row with
the penalty at 1 is one run each.)

`all-card` is `VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PUSH_RENT=0`: nothing starts in the simulator. With both switches and all-card every log-probability is
native's bit for bit, with either penalty. **Without all-card the two switches do not guarantee native's text**: the log-probabilities still differ by up to 0.29, because
the first launches still run in the simulator, and with `repeat_penalty` 1 that tips one prompt (66a step 5, native's gap 0.011).

## 2. Tie or wrong value

Where the defaults leave native's text (steps count from 0; the gap is between the two best candidates):

| prompt | step | native | simulated | native's gap | largest log-probability difference there |
|---|---:|---|---|---:|---:|
| 66a | 3 | ` H` | ` Mc` | 0.007 | 0.093 |
| 66b | 2 | ` flow` | ` found` | not readable (below) | 0.181 |
| 195c | 4 | ` s` | ` tree` | 0.124 | 0.133 |
| 1899b | 4 | ` road` | ` bird` | 0.000 | 0.181 |

Ollama multiplies a repeat penalty (1.1) in after the log-probabilities it reports, so the token chosen is often not the first of the list; at 66b step 2 the two
candidates are penalised differently and the printed gap is not the margin. With the penalty at 1 the gaps are the
true margins: the defaults then leave native at 66a step 5 (0.011), 66b step 3 (0.137) and 1899b step 4 (0.000), each no larger than about the difference the run already
has there (0.108, 0.124, 0.181).

Native against itself, same card, same prompts:

| native run | equal to the default native run | prompts that change |
|---|---:|---|
| repeated | 12 of 12, bit for bit | |
| `num_batch` 64 | 8 | 66a 66b 195c 1899b |
| 128 | 8 | 195b 195c 483b 1899b |
| 256 | 11 | 483b |
| 384, 448 | 10 | 483b 1899b |
| ggml's operation fusion off | 7 | 66a 66b 195c 483b 1899b |

`num_batch` 64 changes the same four prompts as the simulator does, and moves log-probabilities by up to 0.59 before a text changes (the simulator: 0.62). The model
is a mixture of experts: a difference in the last bits changes which experts a token takes, and that is worth tenths. The repo's `tieverify.py` reads
PyTorch logits, so it was not usable here; this native-against-native table takes its place.

## 3. Which launch first differs

`launchdiff.c` records every launch of native's prefill of 66b (936 launches: the memory it reads and writes), then replays: before each launch of another run native's
inputs are put in place, and the output is compared. A native run against the record: 0 words differ.

| run | launches that differ | what |
|---|---|---|
| defaults | 48 | all 24 flash-attention launches (first: launch 16) and the 24 that merge their parts; 2 cuBLAS products |
| native's occupancy answers put in | 1 | launch 16, run by the simulator before the card took over; 2 cuBLAS products |
| the same, all-card | 0 | 1 cuBLAS product: 2,146 words, at most 1.3e-5 |

Every kernel that ran on the card gave native's bits. No round 34 to 36 default is involved: with each of 22 of them off, one at a time, text and log-probabilities
are those of the defaults exactly (`bisect.md`). TF32 is not either (`LIBS_SAME_TF32=0`: the same; the product is FP32). `LIBS=0`: 6 of 12, `DEFAULTS=0`: 6 of
12; with ggml's fusion guard back (`DEFAULTS=0 FUSION=1`) it is the defaults' text again.

**The occupancy.** ggml launches `blocks per multiprocessor x multiprocessors` blocks of `flash_attn_ext_f16`; each sums a part of the tiles and a second kernel adds
the parts. For `<64,64,32,2>` with 128 threads and 23,040 bytes of shared memory the card says 3 blocks, the simulator said 2: 160 blocks instead of 240, another order
of additions. The answer follows from the registers a thread needs, and for a PTX kernel the simulator estimates those from the live values in the text: 176, where the
driver's compile takes 148. The estimate is off both ways in general (104 for 215, 96 for 255, 176 for 167; `registers.tsv`): it cannot be made exact without ptxas's
allocator, so the driver is asked. The other three attention kernels this series asks about happened to get the right answer.

**The product.** `LIBS_WARM` (on) gives the first product of a new shape to the older path while a helper loads the card's kernel for it: 9 of 483 products in the
series. The value is an FP32 sum in another order, not a wrong one.

## 4. The change (patch 0179)

`VGPU_HOST_GPU_CARDREGS` (`=0` or `VGPU_HOST_GPU_DEFAULTS=0` turns it off): at the first occupancy question about a PTX kernel (`cudaOccupancyMaxActiveBlocksPerMultiprocessor[WithFlags]`, `cuOccupancy*`, the cluster
questions) the card's driver compiles the program's own PTX cut to that kernel, says its register count, and the module is dropped again. The kernel keeps the count. The
estimate stays when the card is another architecture than the simulated one, when the module comes as SASS (its count is exact already), when the driver refuses the
text, and without a card; exact and simple mode do not reach the code. `cudaFuncGetAttributes` does not ask by itself (CUB calls it for every kernel): its `numRegs` is
the card's only after an occupancy question. All four counts asked in the series equal native's.

## 5. Cost

Milliseconds, median [min, max]; warm: 2 runs left out, 5 kept, a driver cache per variant; cold: 3 runs, an empty driver cache each. The 12 requests of the series
(whole table with loads and first requests: `cost.md`; measured on the tree before r36-pr2's 0166 was merged in):

| | native | defaults | defaults (A/A) | CARDREGS=1 | LIBS_WARM=0 | both |
|---|---:|---:|---:|---:|---:|---:|
| granite, warm | 2712 | 4954 [4894, 4967] | 4948 [4904, 4992] | 4931 [4825, 4938] | 4845 [4808, 4892] | 4824 [4737, 4931] |
| granite, cold | 14579 | 10614 [10573, 10705] | 10834 [10645, 10868] | 10690 [10661, 11051] | 10695 [10546, 10750] | 10740 [10660, 11122] |
| llama3.1:8b, warm | 3565 | 4574 [4556, 4628] | 4596 [4567, 4682] | 4606 [4586, 4759] | 4566 [4554, 4638] | 4572 [4557, 4642] |
| llama3.1:8b, cold | 47176 | 13205 [13129, 13365] | 13232 [13165, 13288] | 14079 [14073, 14160] | 13049 [13010, 13105] | 14191 [14030, 14201] |

CARDREGS costs about a second, once per new driver cache: on granite in the load (1.35 to 2.79 s, and the first request is then about 0.5 s shorter), on llama3.1:8b in
the first request. Warm it is inside the noise. LIBS_WARM=0 costs nothing measurable in these programs; it was made for first runs of PyTorch programs, which were not
measured. The round's decision: CARDREGS on by default, LIBS_WARM stays on.

## 6. Proofs

`proofs.sh` on the rig, each time this branch against the r36-pr2 commit merged into it. The last column's tree has the
same files as the fold into r36-pr2 (7ab73b8bc).

| | first tree, switch off by default | both switches default | with 0182 | with 0177, 0178, 0180 |
|---|---|---|---|---|
| this branch / r36-pr2 | 8d4c2f809 / 5cc2fbedc | 517333668 / b11b5c918 | 0a81797bb / 688e77525 | b917ff6f4 / 82dd0c65b |
| `apply.sh`, `check.sh`, `turbo-lint.sh` | applies, 615 files, ok | applies, 615 files, ok | applies, 615 files, ok | applies, 615 files, ok |
| unit tests, nothing set | 181 of 181 | 184 of 184 | 189 of 189 | 192 of 192 |
| unit tests, switches exported | 181 of 181 (CARDREGS=1) | 184 of 184 (both 0) | 189 of 189 (both 0) | 192 of 192 (both 0) |
| stand-in suites, nothing set | 19 of 19 | 19 of 19 | 19 of 19 | 19 of 19 |
| stand-in suites, CARDREGS=1 | 19 of 19 | (the default) | (the default) | (the default) |
| 140-file proof (no card): nothing set, `DEFAULTS=0`, switches exported | 0 different, all three | 0 different, all three | 0 different, all three | 0 different, all three |

With both as defaults (2 runs each, and one run on each of the last two trees with the same counts): granite 7 of 12 (8 with both set to 0, 12 with `LIBS_WARM=0`, 12 and bit-identical all-card with it), llama3.1:8b and qwen3.5:4b 12
of 12 with native's log-probabilities bit for bit. CARDSTAY changes none of granite's texts (`CARDSTAY=0`: the same).

`test_turbo_cardregs_r36` checks the switch, the cut text, when the card may be asked, that 176 registers give 2 blocks and 148 give 3 on nvidia/a10g, and that without a
card the estimate stays. The stand-in suites do not ask an occupancy question, so the driver call itself is proven only by the card runs of section 1.

## 7. Not tested

- Another card, another driver, FIRSTFWD or the helper process (`VGPU_HOST_GPU_HELPER`) together with CARDREGS (there the asked module stays loaded: the helper has no unload).
- The driver-API and cluster occupancy questions on the card (the shims call the same function; only the runtime API was used by a program here).
- PyTorch programs that ask for occupancy; prompts longer than 1,899 words; more than 8 new tokens; the router on (`ROUTE_DIR=off` throughout).
- LIBS_WARM=0 on PyTorch programs' first runs.
- What makes the estimate wrong, kernel by kernel.

## 8. Add-on: CARDSTAY (patch 0166, part C4) on this card

`cardstay.sh`, r36-pr2 at 5cc2fbedc merged in; medians [min, max], 2 warm + 5 kept (mini-B 7 warm + 5), a route directory per variant (`cardstay.md`, `cardstay-*`).

| | native | off | off (A/A) | CARDSTAY=1 |
|---|---:|---:|---:|---:|
| granite, decode ms a token | 2.57 | 3.23 [3.23, 3.25] | 3.24 [3.20, 3.25] | 3.20 [3.18, 3.31] |
| llama3.1:8b, decode | 11.79 | 12.49 [12.48, 12.50] | 12.49 [12.46, 12.50] | 12.39 [12.38, 12.42] |
| qwen3.5:4b, decode | 11.70 | 12.91 [12.87, 12.94] | 12.92 [12.89, 12.94] | 12.84 [12.79, 12.95] |
| mini-B, decode tokens/s | 26.95 | 15.93 [15.72, 16.05] | 15.88 [15.79, 16.13] | 16.30 [16.21, 16.46] |
| resnet50, ms a batch | 11.11 | 13.58 [12.97, 13.84] | 13.62 [13.47, 13.88] | 13.01 [12.93, 13.51] |

No row is slower and the Ollama texts are the same as without it. mini-B's settled output is native's with the switch (10 of 10 runs) and is not without it. With the switch
exported the unit tests passed (181 of 181) and 16 of 19 stand-in suites; the other three held expectations for the unset case: cardstay's "unset" step, torchk's "direct copies
without", and step 93 of stub, whose pattern did not know the `let_go=` field at the end of the `host_gpu_thin` line. The switch is a default now and the three suites
expect it.
