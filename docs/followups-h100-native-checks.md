# The H100 session's failed native checks (2026-12-15), analysed from the recorded files

An H100 80GB HBM3 (Lambda, driver 570.148.08, nvcc 13.0.88, torch 2.10+cu130) ran `nvidia/tools/card-session-remote.sh`. The data is on main under
`nvidia/tests/data/card/h100/` and `nvidia/tests/data/tcpapers/fp8-card/h100.*`. Several native checks failed and were never looked at. This file
sorts them. No card, no simulator run, no build was used: only the recorded files, the sources, and Python ports (`python3 -I`).

Marks: **measured** = read from a recorded file or reproduced by a script in this repository that anyone can run; **inferred** = an argument from
other cards' files or from the code, not seen for this card; **unknown** = no file says.


## Settled by the H100's own logs (2026-12-15)

The per-check logs of the session do exist: run 3 of the Lambda H100 session (Lambda H100 80GB HBM3, driver 570.148.08, `cuda-compat-13-0` on the loader path,
toolkit 13.0.88) kept them on the launching machine and they were never committed. The logs that back a finding are under `nvidia/tests/data/card/h100/logs/`: `summary.txt` (exit codes), `environment.txt`, `native/` for the failing checks
(`mma_forms`, `lt_paths`, `lt_blockscaled_paths`, `cudnn-dnn_attention`, `cudnn-dnn_frontend_ops`), the two crash logs (`lowprec-lt`, `lowprec-sparselt`), the FP8-attention probe
log and its 13 raw O8 dumps in `fp8attn/`. The rest (build and pip logs, duplicate copies, checks that passed, and the large `sparselt_paths`, `lt_epilogue_paths` and
Hopper engine dumps) were not kept: the findings drawn from them are stated below and are marked as such.
**No new card was rented for this triage**: the logs answer the "needs a card" column already; what they cannot answer is marked unknown. Everything below is
**measured** from those files unless it says inferred. The tables further down were written before the logs and are superseded where this section says so.

| Check | Measured on the H100 | Settles |
|---|---|---|
| `mma_forms` | exactly 1 of 123 fails: `s8_m16n8k32_satfinite`, card hash `78eaef8c79913f66` (RTX 3060 `4168a5c5ce5afb48`) | the sm_90 card clamps **once after the whole K**, like sm_120, not every 128 bits of K as the simulator does for every profile. `h100_card_replicas.py` now also reads the committed log and holds the hash to the one-clamp replica |
| `lt_paths` | the one failure is the **row-wise (outer-vector) scales** matmul at m 4 n 6 k 8, `cublasLtMatmul` returns 15 (NOT_SUPPORTED); the tensor-wise FP8 matmul at the same shape passes. (sm_120 failed at `AlgoGetHeuristic` instead: a different call, so the two cards are not the same line) | the earlier "16-byte alignment on cc 9.0" was **not** what the H100 showed; whether the refusal is the 8-byte leading dimension or the outer-vector mode on cc 9.0 is **unknown** (one more probe: same call with n=16, k=16) |
| `lt_blockscaled_paths` | 4 fails are MXFP8, MXFP8 D, NVFP4, NVFP4 D (Blackwell-only modes, as inferred); `FP8 with VEC128_32F A scales and BLK128x128_32F B scales` and 6 refusal checks **pass on Hopper** (first Hopper measurement of the 128-element modes); the fifth fail is `the 128-element modes need M and N multiples of 4` (n=3 does not give INVALID_VALUE; the status it gave was not printed) | the test now skips the Blackwell-only checks on a real card below cc 10 and prints (not asserts) the n=3 status on a real cc 9 card |
| `sparselt_paths` | 25 fails: algorithm defaults and attributes 0/3/5 (as sm_120), compressed size of type 3 for six shapes (got 2560/512 where 4096/1024 expected, and so on), compressed layout of types 0, 2, 3 at 64x64 (0 values differ, 787 to 896 metadata codes differ), fp16 alpha and alpha/beta vectors, tf32 rounding and transposed-A products, int8 into types 2 and 14 with a float bias, graph re-capture | all are sm_86-written expectations meeting the Hopper library: **card behaviour, not fixed here** (the compressed sizes and metadata layout need their own fit; nothing in the data is yet enough for a rule). The library loads and runs to the end |
| `lowprec-lt` | rc 134 (SIGABRT) in group `scalemix`, after `RUN scalemix/outer_b128_e4m3` (the last line); no backtrace, no stderr message beyond the shell's `Aborted`; the transcript was deleted by the runner | consistent with the `lt_paths` finding that outer-vector scales are not supported at small shapes on Hopper; the abort itself (the probe not checking a status) is the probe's, not the card's. **Inferred**, not shown |
| `lowprec-sparselt` | rc 139 (SIGSEGV) in group `alphabeta`, after `RUN alphabeta/e4m3_f16_alphavec`; consistent with `sparselt_paths` failing the alpha-vector attribute and plan | the probe goes on with a plan the library refused; probe bug, **inferred** |
| `dnn-fp8-attention` / `-frontend` | both FAIL as on sm_120, same two lines, with both amax checks `ok`. The 13-configuration probe (`dnn-fp8-attention-probe.log`, raw bytes in `fp8attn/`): with unit scales or a uniform input every one of 256 bytes matches the documented formula (scale_O 1 and 4, descale_V 1 and 2 included), so **`scale_O` is honoured and is not a factor of two or a flush**; with random data 145 of 256 bytes match (132 at scale_S 100, 140 at scale_O 3), the best variant is `no_quant_P` at 177 of 256 and no variant of the nine reaches 256 | the earlier reading ("scale_O is not the documented formula") is **wrong for the H100**: the difference is in how the softmax P is quantized, which none of the nine variants reproduces. Not implemented: no rule is determined |
| `cudnn-dnn_frontend_ops` | the only fails are `rotary embedding alone` and `rotary embedding backward alone`: cuDNN **plans** both on cc 9.0 (no engine on the RTX 3060). Every other refusal (MoE, upsampling, block mask, resampling) holds on the H100 | the test no longer asserts that refusal from cc 9.0; the h100 profile now plans these graphs as the card does (`numerics.cudnn_rope_alone: true`, measured on this card; other cc 9.0 profiles keep the refusal), held by `e2e_dnn_rope_alone` |
| `cudnn-dnn_attention` | one fail: `raw SDPA backward operation, half, sink runs` (the unified-engine sink forward and backward checks before it pass); the log is full of `ARCH_MISMATCH` warnings for the SDPA engines that do not run on cc 9.0, which are normal | the raw backward descriptor for a sink on a Hopper is refused or fails in `finalize`; the reason is not in the log. **Finding**, not changed |

What this changes in the plan under "Order of work": step 1 is done except the two probes (n=16 row-wise scales; n=3 status); step 2's alignment-on-cc-9.0 item is
dropped (the H100 does not show it), and the clamp item is now **measured for sm_90 and sm_120** and **held back on purpose**: the rule would be a new
profile key (`profile.hpp`, `profile.cpp`, `memo.cpp` digest, `main.cpp`, the SIMD `tile_i32` call and the interpreter's second integer path) that this session could not
build or run, so it is not in this change. **Done in the numerics-2026-12-17 change (written without a build; first run in CI):** key `numerics.tensor_int_sat_blocks` (default current behaviour: every 128 bits of K; `once` for
h100 and rtx-pro-6000), digests of every other profile unchanged, hold the hash to the committed log.

## The H100 session of 2026-12-17: the probes ran (measured)

One Lambda `gpu_1x_h100_sxm5` (H100 80GB HBM3, driver 570.148.08, `cuda-compat-13-0` on the loader path, nvcc 13.0.88; 27 minutes of card time, about $0.9 of the $10 cap, ledger
`lambda-h100-ledger3.md`; the four launch attempts of the day cost about $1.3 in total, three were terminated within a minute because the driver's remote start hung). Every raw log is
under `nvidia/tests/data/card/h100/probes/` (232 KB, large ones gzipped; `steps.txt` is the session's own timeline). No probe needed a compile fix. What each one settled:

| Item | Measured on the H100 | Status |
|---|---|---|
| (1) row-wise (outer-vector) scales, `lt_rowwise_sweep.txt` | 576 rows (324 cells, 240 of the rows repeated): the tensor-wise control is accepted in **all 576**; the outer-vector matmul is accepted in 240 and refused (`AlgoGetHeuristic` returns 15, no algorithm found) in 336. The refusal is **exactly** `m % 8 != 0 or lda % 16 != 0` (0 violations of that rule in 576 rows; m in 4, 8, 12, 16, 32, 64, lda in 8 to 48 bytes, k in 8, 16, 32, n in 3 to 32 do not matter otherwise). So **both** an 8-byte leading dimension and m = 4 (or 12) refuse: the earlier "8-byte leading dimension" and "outer-vector mode" explanations were each half right | **settled** for the H100 and **implemented** (see "Implemented from the 2026-12-17 data"): `numerics.cublaslt_outer_vector_align`, named by `nvidia/h100` only; sm_120 refused at a different call, so the rule is profile-keyed |
| (2) block-scaled n = 3 | status **0** (accepted) for the 128-element modes at n = 3; the simulator answers INVALID_VALUE (`m % 4 \|\| n % 4`, `cublaslt_api.cpp`). The sanity line is printed by `lt_blockscaled_paths` and kept in `session-lt_blockscaled_paths.txt.gz` | **settled** for n = 3 and **implemented** for the N half only (`numerics.cublaslt_hopper_scale_n_any`, `nvidia/h100` only); which other n, and whether M is checked at all, are **unknown** |
| (3) raw SDPA backward with a sink | `cudnnBackendExecute returned 2000 (CUDNN_STATUS_BAD_PARAM), cudaDeviceSynchronize no error` (the unified-engine and composite sink backward checks pass; only the raw backend descriptor path fails) | **settled** as a status; the cause inside cuDNN is **unknown** |
| (4) `lowprec-lt` abort | SIGABRT inside `cublasLtMatmul` (probe line 310) from `libcublasLt.so.13` (the cu13.3 wheel), in a `pthread_once` initializer, at `scalemix/outer_b128_e4m3` (outer-vector scale on A, 128x128 block scale on B, E4M3); no message. The probe is not at fault: it is a library abort on an unsupported mixed-scale descriptor. `gdb-lowprec-lt.txt.gz` | **settled** (library abort; not a simulator behaviour to model) |
| (4) `lowprec-sparselt` segfault | SIGSEGV inside `cusparseLtMatmul` at `alphabeta/e4m3_f16_alphavec` (probe line 185), one frame under the call. The probe passes a **device** vector as alpha; the library on this card does not take it (the alpha-vector attribute is one of the 25 `sparselt_paths` failures). The probe now skips the call when the attribute was refused (not run: no card left to test the guard) | **settled** as the call site; whether the segfault needs the refused attribute is **inferred** |
| (6) `mma_forms` hashes | 123 forms recorded in `mma_forms_hashes.txt`; `s8_m16n8k32_satfinite` = `78eaef8c79913f66` **confirmed**; the test run says `PASS: 123 of 123 mma forms match the RTX 3060` with that one form expected to differ, so the other 122 equal the RTX 3060's | **settled** |
| (5) FP8 attention sweep | see the next section | formula **not** exact |

The `lt_paths` failure that remains on the H100 is a different line: `cublasLtMatmul` with an **FP8 output** (D scale and amax, `d8`, m 4 n 6 k 8, no algorithm passed) returns 15. The sweep did not cover FP8 outputs, so the cause (m = 4, a 4-byte ldd, or the null algorithm) is **unknown**.

## Implemented from the 2026-12-17 data (branch h100-rules-2026-12; measured vs implemented vs unknown)

Written without a build or a test run on this machine (`g++ -fsyntax-only` and `python3 -I` only); **CI is the first run of everything below**.

| Item | Measured (file) | Implemented | Unknown / not done |
|---|---|---|---|
| FP8 outer-vector (row-wise) scales | `probes/lt_rowwise_sweep.txt`: 576 rows, tensor-wise control accepted in all, outer-vector refused (status 15) iff `m % 8 != 0 or lda % 16 != 0`, 0 violations (m 4..64, n 3..32, k 8..32, ld 8..48, E4M3 x E4M3 into BF16) | profile key `numerics.cublaslt_outer_vector_align` (true only on `nvidia/h100`): `narrow_kernel_check` answers NOT_SUPPORTED when A and B both use scale mode 3, both are E4M3, D is BF16, and `m % 8` or an operand's `ld % 16`. Held by `e2e_lt_h100_rules` (replays all 576 rows on h100 and the same rows on b200 as accepted: `e2e_lt_h100_rules_other`), `lt_paths` (m 4 refused, then the numbers at m 8, ld 16) and a unit test that only h100 names the key | The sweep kept `lda == ldb`, so which operand the rule applies to is **unknown** (refusing on either is inferred); FP8 or other D types, E5M2, B transposed, mixed scalar and outer-vector modes, batches: **not measured**, not refused. h100-pcie, h100-nvl, H200 keep accepting every shape |
| Block-scaled n = 3 | `probes/session-lt_blockscaled_paths.txt.gz` line 4: VEC128_32F (A) + BLK128x128_32F (B), m 8, n 3, k 256, status 0 | profile key `numerics.cublaslt_hopper_scale_n_any` (true only on `nvidia/h100`): `n % 4` no longer refuses on that profile; `m % 4` still does | **One point.** Which other n are accepted (1, 2, 5, 6, 7, ...), and whether the card checks M, were never swept: not guessed. The probe `lt_blockscaled_paths` keeps its note on a real cc 9 card |
| FP8 attention P quantisation | `fp8attn_sweep.txt.gz`: unnormalised-P formula 99.79% of 17,408 bytes, documented 73.7% | **nothing**: not exact, so it is not a default, and cuDNN FP8 attention is not selectable per profile in the code, so no key was added | the 36 differing bytes (a small error in the card's exp argument, see above) |
| Raw SDPA backward with a sink | status 2000 (BAD_PARAM) from the raw backend path only | **nothing** | the cause inside cuDNN; the existing code has no switch that expresses a raw-path-only refusal |
| `lt_paths` FP8-output matmul, m 4 n 6 k 8, status 15 | one line | **nothing** | m = 4 breaks the row-wise rule above, but this call has an FP8 D and tensor-wise scales, and the sweep had neither: the cause (m, a 4-byte ldd, the null algorithm, the FP8 D) is **unknown**; do not read the rule above as explaining it |

Digests: no recorded digest is expected to change (no workload under `tests/` or `nvidia/tests/pytorch` uses outer-vector FP8 scales or the 128-element modes on `nvidia/h100`; `torch._scaled_mm` in `ops.py` is tensor-wise). The profile hash used by the memo cache does change for `nvidia/h100` only.

## FP8 attention: the 36 bytes are the tensor core's sum, and the B200 (2026-12-18, offline)

**H100, measured fit, 100%.** Take the unnormalized-P form above and compute **both GEMMs with the H100's FP8 tensor-core sum** instead of an exact one: `S = Q.K` and `O = P.V`
each as one chain of 32-product blocks, every product aligned to the block's largest exponent, 13 fraction bits kept and the rest cut toward zero (the `h100` model of
`tools/tcpapers/khattak_fp8_model.py`, which is the simulator's own `tensor_sum_wgmma_fp8` rule: chunk 32, out_bits 13). That reproduces **17,408 of 17,408 bytes, all 49 dumps**
(13 fixed + 36 sweep). Exact sums: 17,372. S alone: 17,394; O alone: 17,378; blocks of 16: 17,400; the B200's 25-bit rule: 17,372. The 36 bytes are therefore not an exp
error: S carries a relative error of about 2^-13 (1.2e-4), which is exactly why they sat within about 1e-4 of an E4M3 rounding boundary. The earlier "exp argument error" reading is replaced.
Held by `tcpapers_fp8_attention_fit` (`model_tc`, pinned to every byte).
Limits: the 13 + 36 dumps have D and Skv up to 64 (two chunks of 32 at most); the wgmma rule is itself **inferred** for the H100 (other people's vectors, zero accumulator), but the fit
now also tests it through a different path. cuDNN's real instruction (wgmma vs mma.sync via f16) is not named by the data: only the 13-bit, 32-product rule fits.
**Simulator not changed** (not built here): `cudnn_backend.cpp` computes S with the host GEMM and the second GEMM through `hostgemm::gemm<double>` (exact sums), so a change has to route
both through the profile's `tensor_sum_wgmma_fp8_*` rule, keyed to profiles that name it, with the FP8 attention sweep as a CI test; the digests of every profile that does not name the key stay unchanged.
That change needs a build and CI to learn the digests; no digest was guessed.

**B200, same structure.** Its 13 fixed dumps are in `nvidia/tests/data/card/b200/native/dnn-fp8-attention-probe.log.gz` (printed O8 bytes; Q, K, V are the probe's own pattern). The unnormalized-P form with an
exact sum reproduces **12 of the 13 configurations byte for byte (3,129 of 3,328)**; the "best 177 of 256" of `no_quant_P` came from the normalized variants and is superseded. The 13th, `scale_S_100`, gives
57 of 256 (the H100's same dump fits exactly): every byte is within one E4M3 code, not a flush or a factor. Tried and rejected for it: scale_S and descale_S combinations (best 123), round-toward-zero P (124 with a
quantized-sum denominator), quantized-sum or fp16 denominators, f16 or f32 stages, the B200's 25-bit and the H100's 13-bit tensor sums (no change on the 12 exact ones). A non-power-of-two `scale_S` is the only
different input, so the B200 applies it differently (P scaled in the exponent, or a scale rounded to a power of two with a correction); **unknown**, and one card run with `PROBE_SWEEP=1` on a B200
(scale_S 3, 5, 10, 100, 448 against 2, 4, 128) would separate those. Pinned in the fit's `--check` (3,129 bytes, 12 of 13), not a simulator rule.

## The H100 probe run of 2026-12-19 (Lambda H100 80GB HBM3, driver 570.148.08, toolkit 13.0.88, cuDNN 9.29, cuBLASLt 13.3; one instance, about 17 minutes, $1.36)

Raw logs: `nvidia/tests/data/card/h100/probes/` (`lt_fp8d_sweep.txt`, `lt_paths_2026-12-19.txt`, `dnn_attention_2026-12-19.txt`, `dnn_attention_cudnn_log.err.gz`, `dnn_attention_cudnn_info_tail.err.gz`,
`fp8attn-probe_2026-12-19.log`, `fp8sweep_2026-12-19.log.gz`, `fp8dumps_2026-12-19.sha256`, `steps_2026-12-19.txt`). Driver: `nvidia/tools/h100_probes/remote2.sh`. The first run of the script stopped after the FP8-output sweep on an
unset variable (`set -u`); the rest ran from a resume script with the same commands, and `steps_2026-12-19.txt` shows the join. The script is fixed in the repository.

* **(a) FP8-output matmul, 576 rows (324 cells), measured.** E4M3 x E4M3, tensor-wise A and B scales, E4M3 D with a D scale and amax, BF16 C, A transposed: 432 rows are refused (`cublasLtMatmulAlgoGetHeuristic` returns 15, no
  algorithm; `cublasLtMatmul` with a null algorithm returns 15 as well) and 144 accepted (matmul status 0). The refused rows are **exactly** those where `m % 16`, `k % 16` or `lda % 16` is non-zero: 0 violations in 576. `n` is free (3 to 32 all
  accepted). The failing call of `lt_paths` (m 4, n 6, k 8, ld 8) is one of the refused rows, so it is the alignment of an FP8 matmul with an FP8 D, not the null algorithm, and not specific to outer-vector scales (which refuse at `m % 8`, `ld % 16`). The
  per-cell raw statuses are in `lt_fp8d_sweep.txt`. **Inferred, not separable by the grid:** which of `m`, `ldc` and `ldd` refuses (lda = ldb and ldc = ldd in the grid, and ldc is a multiple of 16 whenever m is), and whether another Hopper does the same.
  **Not a control:** the BF16-D column of the same sweep (same D scale pointer) is refused in all 576 rows with status 7 (INVALID_VALUE), so a D scale on a BF16 D is not a valid call; there is no accepted-BF16-D comparison in this file.
  **Implemented:** profile key `numerics.cublaslt_fp8_out_align` (true only on `nvidia/h100`; `profile.hpp`, `profile.cpp`, the memo digest, `runtime_api.cpp` rule bit 8, `narrow_kernel_check`), replayed row for row by `e2e_lt_h100_rules`
  (and accepted everywhere on the b200 profile in `e2e_lt_h100_rules_other`, which has no data for this call); `lt_paths` now expects the refusal at m 4 and checks the E4M3-out numbers at m 16, n 6, k 16 on any cc 9 device (a card passes
  there per the sweep). Written without a build (`g++ -fsyntax-only` on the C++ parts only); CI is the first run.
* **(b) raw SDPA backward with a sink: the cause is the probe's, measured.** With `CUDNN_LOGERR_DBG=1 CUDNN_LOGDEST_DBG=stderr` cuDNN says: `cudnnBackendExecute(): CUDNN_STATUS_BAD_PARAM; Reason: Execution plan requires 4608 bytes of workspace, but
  workspace pointer is NULL` (`dnn_attention_cudnn_log.err.gz`). `dnn_attention.cpp` passed a null workspace. The card's refusal is therefore not a sink or stride rule. The check now reads `CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE` and allocates it
  (the simulator reports 0, so nothing changes there). **Re-run on the card after the fix (H100 80GB HBM3, driver 570.148.08, cuDNN 9.29.0, cudnn-frontend 1.30.0, 2026-12-19, card-measured):** the whole `dnn_attention` binary prints PASS; `raw SDPA backward operation, half, sink runs` is ok (status 0, no 2000) and dQ, dK, dV and dSink are all within the check's tolerance (`gtol` 1.6e-2) of the double-precision reference the test uses. The test prints only ok/fail for the errors, not their values, so the margins are not recorded. With `CUDNN_LOGERR_DBG=1 CUDNN_LOGWARN_DBG=1` the log has no `BAD_PARAM` and no workspace message (only the `ARCH_MISMATCH`/`NOT_SUPPORTED` engine-selection warnings). Data: `nvidia/tests/data/card/h100/probes/dnn_attention_sinkfix_2026-12-19.txt`, `dnn_attention_sinkfix_cudnn_log.err.gz`, `steps_sinkfix_2026-12-19.txt`; driver `nvidia/tools/h100_probes/remote3.sh`. The card therefore agrees with the simulator's expectation for this check; no simulator rule was needed or written, and no new test. The card needs 4,608 bytes for this one shape; the simulator
  models no workspace and no rule was written.
* **(c) FP8 attention, confirmed on the card.** The existing probe, fixed and `PROBE_SWEEP=1`, was run again on the same card: all 13 raw O8 dumps are byte-identical to the committed ones (3,328 bytes) and all 36 sweep configurations have
  identical Q, K, V and O hex (14,080 bytes), 17,408 of 17,408 bytes, so the card reproduces its own earlier output and the committed fit (`tcpapers_fp8_attention_fit`, 17,408 of 17,408 with the wgmma e4m3 sum) applies to this run. The 36-byte
  difference of the exact-sum model is therefore not run-to-run noise. The size 1x16x16 case again returned status 0 without output ("did not run"), as before. New dumps are not committed (identical); their sha256 are in `fp8dumps_2026-12-19.sha256`.
  Nothing new to implement: the rule and its replay (`e2e_dnn_fp8_attention_h100_card`) exist.

## #733 unknowns, what the saved data allows (2026-12-18, offline)

* **(a) `lt_paths` FP8-output matmul, m 4 n 6 k 8, status 15.** Cannot be derived. The only sweep with a status per cell (`lt_rowwise_sweep.txt`, 576 cells) has a BF16 D and outer-vector scales; the failing call has an FP8 D and
  tensor-wise scales, and no saved row has that combination. Settling probe: the same 324-cell sweep (m 4..64, n 3..32, k 8..32, ld 8..48) with D = E4M3 and tensor-wise scales, one H100 and one B200, about 1 minute.
* **(b) cuDNN sink backward, status 2000.** Cannot be derived: the log has the status and no text, and the unified-engine and composite sink backward pass on the same card. Probe: print `CUDNN_BACKEND_*` error text
  (the check now does) and run the raw descriptor with and without the sink tensor's stride set, on an H100.
* **(c) B200 split-K, 19 odd cases of 240.** The survey file records only the fitted layout (L, slices) and a verdict, not the products, so the verdict cannot be recomputed. What the layout shows: 14 of the 19 have K = 16384
  (of 31 K = 16384 cases); 5 are one 16384-long slice with m*n >= 2^20 or m = 2048; the others have irregular slice lengths (2368, 1856, 928, 464, 448) or a 16-long slice at tf32 (256x256x4096, 128x64x2048); ok cases include
  irregular lengths too (2752), so no rule on (type, m, n, K, transposes) separates odd from ok. No rule was written. Probe: rerun `tools/cublas_splitk` on the 19 shapes keeping the raw products (checksums) and refit L per
  output tile rather than per product; two or three shapes first (64x128x16384 f16, 256x256x4096 tf32, 2048x512x16384 bf16).
* **(d) B200 cuDNN FP8 attention.** Now **mostly derived**, see the section above: 12 of 13 configurations exact with the unnormalized-P form; one unknown (`scale_S` = 100).

## B200 probes of 2026-12-19: split-K raw scans and non-power-of-two scale_S (card-measured; no simulator rule)

One Vast B200 (driver 595.112.13, CUDA 13.2.1 image, cuBLAS 13.2, cuDNN 9.29.0.40 from the `nvidia-cudnn-cu13` wheel because the image's cuDNN lacks the SDPA descale attributes); four launches of 2 to 6 minutes each (the first ran the split-K part and its FP8 build failed on the image's old cuDNN headers, the next two failed the same build before the wheel fallback worked), about $1.2 in total. Data: `nvidia/tests/data/card/b200/probes/splitk-scan/` (28 scans, `survey.txt`) and `probes/fp8attn/` (79 dumps with Q, K, V, O, the probe
log, the session timeline). The probe is `nvidia/tests/e2e/dnn_fp8_attention_probe.cu` (new `PROBE_SS=1` configurations, and `PROBE_SS` also writes the text dump of the fixed ones); the run script is `nvidia/tools/b200_probes/remote.sh`.

**Split-K (#733 (c)), measured.** `split_probe survey` was rerun with chunk 16 / tf32 8 on 7 shapes: the 4 odd (f16 64x128x16384 nt, bf16 64x64x16384 nt, tf32 256x256x4096 nt, f16 1024x1024x16384 nt) are odd again and the
3 ok (f16 128x512x16384 nt L 4096, bf16 2048x64x16384 nt L 8192, tf32 128x64x8192 nn L 256) are ok again, with the same L and slice counts as the 2026-12-17 survey (the verdicts are deterministic). The raw products were kept:
`split_probe shape` for a = 0, 1000, 8191 and 16383 over every b (16,383 rows each; the tf32 256x256x4096 shape a = 0, 1000, 4095). `tools/cublas_splitk/scan_check.py --check` (ctest `cublas_splitk_scan_check`) replays them against the slice model.
What they show:

* For a = 0, 1000 and 8191 **all four fp16/bf16 shapes, odd or ok, follow the slice model in every row** (0 of 16,383 disagree). The survey's "odd" verdict for the K = 16384 shapes comes from the third probe value, a = k - 1, alone.
* With the last product as a, the odd shapes disagree on a contiguous block of b: bf16 64x64x16384 (L 1856, 9 slices) b in 9280..14847 (5,568 rows), f16 64x128x16384 (L 2368, 7 slices) b in 9472..14207 (4,736 rows), f16 1024x1024x16384 (one slice)
  b in 8192..16367 (8,191 rows). There the card's count is k (no product of the k - 2 ones is lost) where the model says 0, and for the unsplit shape b in 16368..16382 (the last chunk) gives 8192 where the model says 0. So the last product of
  the last slice is not the last term of a chain: it meets the middle slices (and, unsplit, the second half of K) in a sum of its own, which is not the "slices added in order" tree. The ok shapes have 0 disagreeing rows for a = k - 1.
* tf32 256x256x4096 (the survey's L 16) follows no slice model at chunk 8 for any a: for a = 0 the counts are those of a chain of chunks of 8 that starts with a chunk of 4 (b 1..3 give k - 4, b 4..11 give k - 12, b 12..19 give k - 20), and a = 1000 gives
  non-monotonic blocks (b 0..911: 2956, 912..991: 4004).

**No rule is written.** Four values of a fix where the last product goes but not the tree the middle slices are summed in, and the simulator's `cublas_splitk.hpp` table has no way to name a tail rule; a layout rule would need the scan with a = every
slice start and end (a few thousand rows per shape, a few minutes of card time). Nothing changes in the simulator. **Unknown**: the tree of the last slice; the tf32 offset-4 chunking.

**FP8 attention scale_S (#664, #733), measured on the B200.** The probe ran the 13 fixed configurations, the 36 PROBE_SWEEP ones and 30 new ones (scale_S 2, 3, 4, 5, 10, 100, 128, 448 each with descale_S 1/scale_S, 1/256 and 1, and 6 at scale_S 100 including 16x32x32). The unnormalized-P form with an exact sum
(`fp8_attention_fit.py`, pinned in `--check`) reproduces **24,916 of 26,624 bytes and 38 of 79 dumps**; the H100's tensor-core-sum variant is not better on these (scale_S_100: 57 of 256 either way). Where it fails:

* **scale_S 100.** Solving each output row for the P codes that reproduce its 16 O bytes (all other P codes at the model's, only the row-max element free) explains **183 of 192 rows at scale_S 100 completely**, and the only element that differs from
  the model is the row maximum, whose e * scale_S is exactly 100.0, a tie between the E4M3 codes 96 and 104. The model rounds it to 96 (nearest even); the card gives **104 in 113 rows and 96 in 70 rows** (some rows fit both). So scale_S_100's 57 of 256 is not a different formula: it is one
  element per row, and which side the card takes **varies by row**. It is not row-parity, not the tensor-core sum, not an FMA residual of `qk * c - max * c` (tested in f32 with three constant forms: no relation to the 96/104 choice); 104 is favoured when the second largest score is close to the max
  (mean gap 0.45 vs 3.2 at Skv 8) and 96 when the max dominates, and with Skv 32 inputs 96 is the common case. Nine rows (8 of the 16 of scale_S_100 itself, 1 of the 32 of one 16x32x32 dump) have other elements wrong too. **Unknown**: what decides the tie. No rule: rounding every P tie away from zero (not only the row maximum) gives 24,694 bytes, fewer than the pinned model's 24,916, because it breaks the Skv 32 dumps; the pinned model rounds ties to even (96).
* **small scale_S** (1 to 10; most P land in the E4M3 subnormal range): 180 to 254 of 256 bytes, e.g. scale_S 1: 180/256, 2 with descale_S 1/2: 216/256, 10: 244/256. The row solver finds the card's P codes 1 to 3 codes below the model's for P around 0.1 and a denominator that is not exactly the sum of the
  exp values (best-fit rows keep 1 to 5 bytes wrong with all P codes free), so the model is also wrong in the denominator or in P of small entries; not derived.
* scale_S 16, 64, 128, 256, 448 are exact or within 6 bytes of 256 (descale_S held at 1/256 with scale_S 128 gives 2 wrong bytes).

The earlier "the only different input is a non-power-of-two scale_S, so P is scaled in the exponent or the scale is rounded" is **not what the data show**: scale_S 3, 5 and 10 (also non-powers of two) deviate no more than 2 and 4 do, and the 100 failure is one tie-rounded element per row.
Not implemented: cuDNN FP8 attention has no per-profile switch in the simulator code.

### Second B200 session of 2026-12-19: split-K scans at every slice boundary, and the scale_S 100 tie with the card's denominator (card-measured; no simulator rule)

Three short Vast B200 launches (driver 595.112.13), about $0.93 in total: one on the CUDA 13.2.1 image (cuBLAS 13.2, cuDNN 9.29.0.40 from the wheel) for the FP8 probe, two on the 13.0.0 image (cuBLAS 13.0) for split-K; the first
split-K launch on 13.2.1 showed that **cuBLAS 13.2 picks other layouts** (survey kept as `fp8tie/survey-cublas-13.2.txt`: f16 64x128 L 1216, 14 slices; bf16 64x64 L 1216; bf16 2048x64 L 4096, 4 slices), and its a-lists were truncated by a
shell comparison bug, so its scans were dropped; the 13.0 survey equals the committed ones (L 2368 / 1856 / 16 / 16384 / 4096 / 8192 / 256). Run script `nvidia/tools/b200_probes/remote.sh` (`SKIP_FP8`, `SKIP_SPLITK`), probe
changes: `split_probe shape ... @alist b-first b-last` (runs "a b-first b-last count"), `dnn_fp8_attention_probe.cu` `PROBE_TIE=1`.

**Split-K (#733 (c)), `probes/splitk-scan2/`** (7 shapes, a at every slice start and end and the +-1 neighbours, 1000 and k - 1: 6 to 1,025 values of a each, every b; replay `tools/cublas_splitk/scan_check.py --check`):

* The two `ok` fp16/bf16 shapes follow the slice model in all 524,276 rows; so does tf32 128x64x8192 (L 256) in all 1,318,848.
* The `odd` fp16/bf16 shapes disagree **only where a lies after b in K** (0 rows with a before b; bf16 64x64 55,680 of 753,646 rows, fp16 64x128 35,520 of 589,810, fp16 1024x1024 16,382 with a after b and 16 with a before b: the last chunk). So the
  disagreement is a function of the order of the two cancelling products, not of the slice layout alone. It sits in the tail of K (b >= 9280 for bf16 64x64, b >= 9472 for fp16 64x128: slices 5 to 7 and 4 to 5) with a in a later slice: the
  card's count there is k or above (k plus the ones of the slices after a's, e.g. a in slice 6 of 9: k + 3392 for b in slice 5) where the model says "lost up to the end of a's slice". Counts above k mean the ones are not just lost: the
  result is rounded, so this is fp32 rounding of a partial next to 2^30 (the spacing is 64 below and 128 above), which is sign-dependent.
* A direct emulation (chunks of 16 summed exactly into each slice's fp32 accumulator, slice partials added in order, round-to-nearest or toward zero) does **not** reproduce them (0 of 35 sampled rows), so the tree of the partials is still **unknown**.
* tf32 256x256x4096 (L 16, 256 slices) disagrees in 4,101,554 of 4,198,266 rows with the chunk-8 slice model for every a; the counts are not a function of slice structure at chunk 8.

**FP8 attention (#664, #733), `probes/fp8tie/`, replay `tools/tcpapers/fp8_tie_check.py --check`** (450 dumps: scale_S 100 x 100 inputs, scale_S 1, 2, 3, 5, 10 x 25 inputs; each input at two scale_O): Sq 4, Skv 8 or 16, V the identity (the O row is the P8 row), only row 0 of head 0 has
a query, so `amax_S` is the card's own 1 / denominator of the row (the other rows are uniform).

* The card's denominator is not the exact sum of exp (relative difference about 2e-6, one to two f32 ulps times a few), so the card's exp is an approximation.
* **scale_S 100 tie** (row maximum, e * scale_S = 100.0, E4M3 96 or 104): 52 rows give 96, 47 give 104, 1 ambiguous. With Skv 16 and the maximum in the **second group of 8 columns** the card gives 96 in all 29 rows. In the first group and in every
  Skv 8 row, 104 when `amax_S * sum(exp(s - max)) < 1` (the card's denominator above the exact one), else 96: 54 of those 70 rows right, 83 of all 99 (Skv 8: 42 of 49, the misses within 1.5e-7 of the boundary where the card's own f32 sums decide; Skv 16 first group: only 12 of 21, with misses far from it, so the tile structure is not just 8 columns). **A rule must
  reproduce 100% of the rows and this does not, so none is written**; what is solid: a dependence on the column position (the 8-column tile of the maximum) and a sign relation to the denominator; unknown: the exact f32 sums of the card.
* **small scale_S** (1, 2, 3, 5, 10): with the card's own denominator, the model's P8 code is inconsistent with the card's O in 77, 61, 72, 52 and 51 of 296 elements (and 200 of 1,200 non-maximum elements at scale_S 100), 300 of the 313 at scale_S 1 to 10
  with e * scale_S < 0.2 (the card's code is 0 to 3 codes away, both above and below). The P8 of small entries is therefore not the model's; no form was found.

## FP8 attention sweep and the P-quantisation fit, out of sample (2026-12-17)

`PROBE_SWEEP=1` ran 36 random-input configurations (Skv up to 64, D 16 to 64, 2 heads, scale_S 1 to 448, scale_O 0.5 to 100, descale_V, magnitude and Q/K scale combinations; 14,080 bytes, `fp8attn_sweep.txt.gz`); the size 1x16x16 case did not run (status 0 returned, no output). Against **all 49 dumps (13 fixed + 36 sweep, 17,408 bytes)**:

* the **documented** formula (normalised softmax, then quantise): 12,837 bytes (73.7%), 6 dumps exact;
* the **unnormalised-P** formula fitted on the 13 small dumps: 17,372 bytes (**99.79%**), 41 dumps exact: all 13 fixed, 28 of the 36 sweep configurations (14,044 of 14,080 bytes). So the structure is **confirmed out of sample** (longer Skv up to 64 and D up to 64 need no running-max rescale or chunked softmax: the 4x64x32 dump with 64 keys has 1 wrong byte of 256), but the formula is **not bit-exact**: 36 bytes differ, +-1 code mostly, a few larger where an output row cancels;
* the 36 bytes sit in rows where an exp value times scale_S lies within about 1e-4 (relative) of an E4M3 rounding boundary, on both sides (16.9946 becomes 18 on the card, 216.008 becomes 208), so the card's exp, or the argument it exponentiates, carries a small error this model lacks. **Tried and rejected** (all worse than the exact exp, 52 to 1,200 differing bytes): float32 for any stage (identical to exact: 36), `ex2` with a float32 `log2e` product, fp16 or bf16 for S, S - rowmax, exp or the row sum, fp16 `log2e` products, flush-to-zero of subnormal P, summing the quantised P, round-toward-zero. Chunked softmax and running-max variants were not needed to explain any mismatch (they appear in 8-key dumps too) and were not separately fitted. **Unknown**: the exp implementation that reproduces the last 36 bytes.

`tools/tcpapers/fp8_attention_fit.py --check` (ctest `tcpapers_fp8_attention_fit`) now holds the formula to the 13 fixed dumps **exactly** and **pins** the sweep result (14,044 of 14,080 bytes, 28 of 36) so a better or worse model shows up. The simulator is **not changed**: it still uses the documented formula (6 of 13 fixed dumps exact); switching the h100 profile to the unnormalised-P form would raise the match to 99.8% of the sweep but not to 100%, and the profile key needs a build and a card to check the other profiles' digests stay unchanged.

## Offline fit of the FP8 attention P quantization (2026-12-16)

`tools/tcpapers/fp8_attention_fit.py` searches 972 variants of the formula against the 13 committed raw O8 dumps (3,328 bytes). **Measured fit, 100%:** one
variant reproduces **every byte of all 13 dumps** (the documented formula reproduces 2,533 of 3,328 and 6 dumps): P is **not normalized before it is quantized**.
`e_j = exp(S_j - rowmax)` is multiplied by `scale_S` and rounded to E4M3 (nearest even, saturating); the second GEMM runs on those values; the result is multiplied by
`descale_S` and `descale_V` and **divided by the row sum of the unquantized `e_j`** at the end; then `scale_O` and E4M3 again. This is flash-attention's
unnormalized-P form (the earlier nine variants all normalized first, which is why none fitted). Limits, stated plainly: **all 13 dumps have Skv = 8 (one softmax block), D = 16
and 2 heads**; variants that differ only in the precision of the sum (exact or float32) or of the intermediate P (f64, f32, f16) fit equally, so the data do not choose between them; a
longer sequence may add a running-max rescale (several blocks) that these dumps cannot show. The probe now has a `PROBE_SWEEP=1` mode (random inputs, other
sizes, other scale combinations, `PROBE_DUMP` also writes Q, K, V and O as text) to test the fit out of sample: **it was run on 2026-12-17, see the section above** (the 2026-12-16 attempt got no H100: Lambda
had no `gpu_1x_h100_sxm5` capacity for 60 minutes, one instance never left `booting`; nothing was billed that is known, ledger `lambda-h100-ledger3.md`). `tcpapers_fp8_attention_fit` holds the fit to the 13 dumps. The simulator
is **not changed**: its documented formula (`cudnn_backend.cpp`, normalized softmax then `round_to(E4M3, p * scale_S)`) disagrees with the card on 6 of 13 configurations, and a rule keyed to the h100
profile needs a build and the sweep first.

Also added, still **unrun on a card** (the same missing session): `nvidia/tools/h100_probes/lt_rowwise_sweep.cu` (324 cells of m, n, k and leading dimensions, tensor-wise control and
outer-vector scales, status per cell: separates the 8-byte leading dimension from the outer-vector mode), the `raw SDPA backward ... sink` check now prints the status and error text
of `cudnnBackendExecute` when it fails, `nvidia/tools/h100_probes/remote.sh` (the whole session: toolkit + `cuda-compat-13-0` on the loader path, the standard session, the sweeps, `gdb -batch` backtraces of
`lowprec-lt` and `lowprec-sparselt`, every `mma_forms` hash with `MMA_FORMS_RECORD=1`). The `lt_blockscaled_paths` n = 3 status is already printed by the current test on a cc 9 card. Items 1 to 4 and 6 of the
list were **settled by the 2026-12-17 session** (section above).

## What was and was not kept (the main limit)

`card/h100/summary.txt` holds one line a check: the exit code and the last line of output. The per-check logs (`native/<prog>.txt`,
`cudnn-*.log`, `dnn-fp8-attention*.log`, `lowprec-*.log`, the `lowprec/*.h100.txt` transcripts the summary says were written) are **not in the
repository**. The two other recent Blackwell/Ada sessions kept them (`card/rtx-pro-6000-server/`, `card/l40s/`), so they are the nearest evidence and are
used below, marked inferred when applied to the H100. Nothing in `card/h100/` names which form or which check failed. **Next time, commit every
`$out/native/*.txt` and `$out/*.log`**; without them the rows below stop at "inferred".

Environment check (b): everything that needs the 13.0 runtime on the 570 driver worked in the same session (native programs, `wgmma`, TMA, cuDNN's
`dnn_hopper_engines` and `dnn_sdpa_mask` PASS, torch cu130 in `native/sdpa_backends.txt`), so no failing check is explained by a missing
`cuda-compat-13-0` or a missing library: those would fail at load or at the first call, not in one check after another passed. **Measured** (that
those worked), **inferred** (that compat was therefore in place).

## The table

| Check | Result on the card | Class | Evidence | Next step | Needs a card |
|---|---|---|---|---|---|
| `mma_forms` | 122 of 123 forms match the RTX 3060; which one is not recorded | **(a) card behaviour**, inferred for H100 to be the same form as on sm_120 | **Measured (sm_120):** the RTX PRO 6000 fails exactly 1 of 123, `s8_m16n8k32_satfinite` (card 78eaef8c79913f66, RTX 3060 4168a5c5ce5afb48), the L40S (sm_89) passes 123 of 123. **Measured (script):** `tools/tcpapers/h100_card_replicas.py` re-implements that form's inputs and hash: clamping after every 16 products of K (the simulator's rule, `interpreter.cpp` near lines 10400 and 10747, not gated by profile) gives 4168a5c5ce5afb48, **one clamp after the whole K gives the sm_120 card's 78eaef8c79913f66.** **Inferred:** the H100 fails the same form (same count, same shape of failure as the only other Hopper-or-later card; not seen) | Make the clamp placement a profile key (3060 and sm_89: every 128 bits of K; sm_120: once); decide sm_90 only after the H100 log | sm_120: no (rule fitted, would be `measured` there). H100: yes, one run of `mma_forms s8_m16n8k32` on any H100, keep the output |
| `lt_paths` | `FAIL: 1 cuBLASLt checks` | **(a) card behaviour the simulator does not model** (inferred to be the same line as sm_120's) | **Measured (sm_120 log):** the one failure is `cublasLtMatmulAlgoGetHeuristic(...) returned 15` (NOT_SUPPORTED) in `fp8_scaled()` (E4M3, m=4 n=6 k=8, leading dimension 8 bytes); all other checks `ok`. **Measured (code):** the simulator's `narrow_kernel_check` returns success early for every compute capability above 8.9 except 12.0 ("documentation-derived, not checked against a card", `nvidia/src/cublaslt_api.cpp`), so the h100 profile never reaches the 16-byte alignment rule that the L4 and the RTX PRO 6000 follow; CI runs this test on `nvidia/h100` and passes. **Inferred:** a real H100 refuses too (same count). cuBLAS version in use (toolkit 13.0 or the 13.3 wheel) is not recorded | After the H100 line is confirmed: apply the alignment rule to cc 9.0, and change the test's FP8 shape (it can pass on no card as written) | Yes, to confirm the line (4 s) |
| `lt_blockscaled_paths` | `FAIL: 5 block-scaled cuBLASLt checks` (sm_120: 4) | Mostly **(b) a test run against the wrong architecture** (inferred), 1 unknown | **Measured (code):** the test's expectations are Blackwell's: CI runs it on `nvidia/b200` and the simulator itself says MXFP8 (`VEC32_UE8M0`), NVFP4 and FP4 are Blackwell-only (`narrow_kernel_check`: `blackwell = cc >= 100`). `card-session-remote.sh` runs it on cc 90 as on cc 120. **Inferred:** the four checks MXFP8, MXFP8 D, NVFP4, NVFP4 D cannot pass on Hopper, and a fifth fails for a reason not recorded. The Hopper-only checks (`VEC128_32F`, `BLK128x128_32F`) fail on the RTX PRO 6000 (not Hopper) and may pass on the H100: that would be the first Hopper measurement of those modes | Make the card run skip or invert the Blackwell-only checks on cc 90, then keep the log; the 128-element modes are the part worth reading | Yes (2 s) |
| `sparselt_paths` | `FAIL (25 failures)` (sm_120: 7) | **(a) card behaviour**, in part; the split is **unknown** | **Measured:** the program is written for sm_86 ("types and layouts sm_86 takes"). The RTX PRO 6000's 7 failures (`algorithm defaults`, `algorithm attribute 0/3/5`, `type 0 64x64 compressed ... layout`, `tf32 operand rounding`) are library- or sm_120-level, not the H100's list. The H100 has 18 more, names not recorded. Not a library problem: the program ran to the end (the RTX PRO 6000's first try, rc=127, was a missing `libcusparseLt.so.0`, a (b) of that host, not seen on the H100) | Read the H100 log against the sm_120 one; the compressed-layout and product checks are where a Hopper rule would show | Yes (3 s) |
| `lowprec-lt` (not in the ask, same session) | rc 134 (abort) after 6 s; no `lt.h100.txt` | **(c) unknown** | **Measured:** same probe passes on sm_120 (rc 0, 23 s). The libraries load on the H100 (`lt_paths` and `lt_epilogue_paths` ran in the same session). No probe line survived (`run_lowprec.sh` deletes its temporary transcript on exit). Cannot tell a cuBLASLt abort on a Hopper descriptor from a probe assumption | Rerun by `--group` with stderr kept, `gdb -batch -ex bt` | Yes |
| `lowprec-sparselt` (not in the ask) | rc 139 (segfault) after 5 s | **(c) unknown** | **Measured:** passes on sm_120 (2 s); native `sparselt_paths` ran to its end on the H100 with the same library directory, so the library loads. Same lack of output | Same as above | Yes |
| `dnn-fp8-attention` (backend graph) | `FAIL` (3 s); the probe (`dnn_fp8_attention_probe`) rc 0 but its output was not kept | **(a) card behaviour, inferred**: cuDNN's `scale_O` quantization is not the documented formula | **Measured (sm_120 log):** same two failures, `O, quantized to E4M3 with scale_O, is the documented attention within one FP8 step (4.7619)` while both amax checks are `ok`; `nvidia/docs/lowprec.md` reads that as a factor of two or a flush, not rounding. **Inferred:** the H100 fails the same line (same last line, similar run time). CI runs it on `nvidia/h100` and passes because the simulator implements the documented formula | Read the H100 probe's raw O8 bytes against the nine formula variants (the probe prints them); that is what the probe was written for | Yes (4 s), **and the output must be kept** |
| `dnn-fp8-attention-frontend` | `FAIL` (26 s) | same as above | **Measured (sm_120 log):** `O is the documented FP8 attention within one FP8 step (29)`, amax of S and O `ok`; the planner (`sdpa_fp8`) and the run succeed. Same inference for the H100 | Same | Yes |
| `cudnn-dnn_frontend_ops` | `FAIL` (33 s) | **(b) or (a), unknown which** | **Measured:** cuDNN itself works (`dnn_hopper_engines` and `dnn_sdpa_mask` pass in the same session). **Measured (source header):** the program asserts that graphs "cuDNN's engines on an RTX 3060 (sm_86) do not run" are refused (rotary embedding outside a matmul graph, MoE backward, attention with a block mask, resampling) and says "the refusals above are checked on both" cards: on a Hopper those engines may exist, which would fail the refusal checks. **Inferred**, no line recorded | Gate the refusal checks on compute capability (< 9.0), then read what fails on the H100 | Yes (33 s) |
| `cudnn-dnn_attention` | `FAIL` (44 s) | **(b) or (a), unknown which** | **Measured (source header):** compares against a double reference and says a configuration with no engine is skipped, so a failure is a wrong answer or a heuristic that offered an engine and then failed. `dnn_sdpa_mask` (block mask, same family) passes on the same card, so it is not the SDPA path as a whole | Run with the log kept; the first failing configuration names it | Yes (44 s) |

Not failures, for completeness: `dsmem_cluster`, `cooperative_cluster`, `setmaxnreg`, `stmatrix`, `vector_atomics`, `wgmma_cute`, `tma_gemm_cute`,
`tma_im2col`, `tma_reduce_cute`, `mma_fragment_layout`, `wmma_gemm`, `wmma_types`, `uldc_narrow`, `lt_epilogue_paths`, `dnn_hopper_engines`,
`dnn_sdpa_mask`, `cluster-occupancy` all passed on the H100 (`wmma_types` did not compile on the RTX PRO 6000's CUDA 13.2/13.5, an environment gap not seen here).

## What is held to a test now (no card, no simulator run needed to read it)

- `tcpapers_h100_card_replicas` (`tools/tcpapers/h100_card_replicas.py`): the two `s8_m16n8k32_satfinite` hashes above, and the first 200 vectors of each H100
  `mma.sync` file through `khattak_fp8_model.py`'s `via_f16` rule and each `wgmma` file through its `h100` rule. **Measured**; the full 5,000 per file also match (below).
- `test_tc_fp8_h100_card` (unit): all 10,000 recorded H100 `wgmma` e4m3 and e5m2 vectors (zero accumulator) through `kHopperWgmmaFp8Rule` (`fp8_dot`), bit for bit, and
  four neighbouring rules (grid one more or less, chunks of 16, a 23-bit result) must each miss some. Until now this rule stood on vectors others recorded; these are our own.
  **Written without being run** (only `g++ -fsyntax-only`): its first run is in CI.
- `e2e_fp8_h100_card` (`nvidia/tests/e2e/run_fp8_h100_card.sh`): the 10,000 recorded H100 `mma.sync` vectors with an f32 accumulator through a real `mma.sync` on the
  `h100` profile, SASS and PTX engines, must give 0 mismatches. The two f16-accumulator files are **reported, not enforced** (see below). **Written without being run.**

**The `s8_m16n8k32_satfinite` clamp is now profile-gated** (`numerics.tensor_int_sat_blocks: once` on `nvidia/h100` and `nvidia/rtx-pro-6000-server`, **measured** on one card of each; `e2e_mma_forms` holds both to the card hash 78eaef8c79913f66 and every other profile to the 3060's; the h100-pcie, h100-nvl, rtx-pro-6000, -max-q and other sm_100/sm_120 profiles keep `block`, UNVERIFIED). **Where the simulator is known to disagree and nothing is held to it, on purpose:** the FP8 `lt_paths` alignment on cc 9.0, and the
FP8 attention `scale_O` formula. These are findings, not fixed here.

## The FP8 `mma.sync` vectors: H100 against sm_120

Same inputs in both (`fp8_gen_inputs.py`, seed 20261208, 5,000 vectors a file); only the results differ. **Measured** counts, from
`h100.mma.*` against `rtx-pro-6000-server.mma.*`:

| File | Vectors that differ | Of which |
|---|---|---|
| e4m3, f32 accumulator | 1,493 | 1,299 have C != 0 (34% of the 3,824 vectors with C != 0), 194 have C = 0 (16.5% of 1,176) |
| e5m2, f32 accumulator | 1,291 | 1,141 with C != 0 (31% of 3,733), 150 with C = 0 (12% of 1,267) |
| e4m3, f16 accumulator | 720 | 144 H100 NaN where sm_120 has an infinity; 138 H100 infinity where sm_120 is finite; 87 both infinite but different (sign); 351 finite both |
| e5m2, f16 accumulator | 982 | 344 H100 NaN where sm_120 has an infinity; 19 H100 infinity where sm_120 is finite; 497 both infinite but different; 122 finite both |

Size of the f32 differences (distance in float units): e4m3 1,106 of 1,493 are one unit, 160 two or three, 125 four to fifteen, 79 sixteen to 255, 23 more; e5m2 869, 74, 91, 112
and 145. The large ones are the cancellation vectors (result far below the sum of the absolute terms: relative difference up to 8e-4 for e4m3 and 0.32 for e5m2).
Differences occur in every operand class: wide-range products (max/min above 2^20) 1,188 of 3,449 (34%) against 305 of 1,551 narrow (20%) for e4m3; 1,117 of 3,750 and 174 of 1,250
for e5m2.

**Each card is explained by one rule, measured:** the H100's `mma.sync` by `via_f16`: both f32 files 5,000 of 5,000 and the finite vectors of both f16 files (2,720 of 2,720 e4m3, 1,164 of 1,164 e5m2),
by the Python port in `tools/tcpapers/khattak_fp8_model.py`. Until these vectors the simulator's f32 form on sm_90 was inferred from B200 data and the SASS only; the port says it holds on an
H100 (the simulator itself has not been run on these files). The RTX PRO 6000 is one chunk of 32 products and C, terms cut at 2^(top-26), result cut toward zero (`fp8-vectors.md`). The H100 `wgmma` files:
`khattak_fp8_model.py h100` (one chunk of 32, 13 fraction bits), 5,000 of 5,000 each; `fit_fp8.py --zero-c` over the first 1,500: L=32 F=13 rz13, 1,500 of 1,500, the next best 1,341 (e4m3) and 1,411 (e5m2).

What differs, **inferred** from the two rules (not a separate fit): (1) the H100 sums 16 products per HMMA twice (K split 0 1 4 5 .. then 2 3 6 7 ..) and adds C afterwards by an f32 add rounded to nearest even;
sm_120 puts C in the one chunk and cuts toward zero once. That fits what the data show: most differences are one float unit, more with C != 0, and the zero-C differences are the
two-halves split. (2) With an f16 accumulator the H100 rounds each half to binary16: a half that overflows gives an infinity that the other half's opposite infinity turns into NaN (144 and 344 vectors,
where sm_120's single chunk gives an infinity), and an intermediate overflow gives an infinity where the single chunk comes back finite (138 and 19). A model for sm_120 therefore needs no change from
this; **do not fit anything to the f16 NaN cases until the simulator's own result on them is known** (the Python port skips non-finite vectors, the e2e test reports them).

## Order of work

1. One short card session (any H100, about 3 minutes, keep every log): `mma_forms`, `lt_paths`, `lt_blockscaled_paths`, `sparselt_paths`, `dnn_frontend_ops`, `dnn_attention`,
   `dnn_fp8_attention_probe` and the two `lowprec` probes with `--group` one at a time. This turns every "inferred" above into measured or wrong.
2. No card: (the `s8` `.satfinite` clamp is gated, above) apply the 16-byte alignment rule to cc 9.0, then hold both to the files.
3. After CI has run the two new tests: if `e2e_fp8_h100_card` passes, `numerics.tensor_sum_fp8: via_f16` on the h100 profile can be `measured` (profile files are another agent's, not touched here).

## B200 (sm_100) card run, 2026-12-17

Data: `nvidia/tests/data/card/b200/` (fit, corners, 123 `mma_forms` hashes, the cuBLASLt sweep, cuBLAS split-K surveys, probe outputs), `nvidia/tests/data/tcpapers/fp8-card/b200.*` (20,000 FP8 vectors). Implemented: the profile keys `numerics.cublaslt_outer_vector_refused` (every FP8 outer-vector matmul refused: all 576 sweep cells; the H100 alone refuses by alignment) and `numerics.tensor_int_sat_blocks: once`, class `measured` for the tensor sum and the FP8 sum. Written without a build here; CI is the first run.

### B200: unexplained (no claim is made, nothing is implemented)

- **cuBLAS split-K, 19 odd cases of 240** (`probes/splitk-survey2.txt.gz`: bf16 2, f16 to f16 3, f16 to f32 5, tf32 9). 221 of 240 and all 48 of the first survey are ok; slice lengths follow K (4096 for k = 8192, two slices). Why those 19 differ is unknown, so no cuBLAS pin was written for sm_100.
- **cuDNN FP8 attention**: no candidate formula reproduces more than 177 of 256 bytes (best: `no_quant_P`); the closed form for the sink case is 256 of 256. The documented test FAILs and so does the frontend test, as on the H100.
- **`lt_paths` FAIL 1 on the B200**: the `cublasLtMatmul` that returned 15 is the outer-vector call, now explained by the sweep (refused in all 576 cells). `lt_blockscaled_paths` FAIL 4 (MXFP8 D, NVFP4 D, FP8 with VEC128_32F / BLK128x128_32F, 128-element modes need M and N multiples of 4) and cuSPARSELt (36 failures, attribute calls return status 3, for example the GELU activation and algorithm attributes) are **not explained** and not modelled; these ran on cuBLAS 13.0 because the 13.3 wheel download timed out.
- **tcgen05.mma**: no vectors; the Hopper model stays `inferred`.
- Not run: the full torch install of the cross-architecture run, cuDNN graph probes beyond FP8 attention, split-K at the shapes of the issue.

## cuDNN FP8 attention on the h100 profile (issues #664, #733)

A profile that names `numerics.tensor_sum_wgmma_fp8` (h100, h100-pcie, h100-nvl, gh200) now runs per-tensor FP8 attention as the card does: `S = Q K^T` and `O = P8 V` are both the profile's wgmma e4m3 tensor-core sum (`fp8_dot`, one chunk of 32 products), and P is not normalised before it is quantised (`P8 = E4M3(exp(S - rowmax) scale_S)`, the row sum divides at the end). `e2e_dnn_fp8_attention_h100_card` replays the 13 fixed and 36 random dumps (17,408 bytes) through the simulator; `e2e_dnn_fp8_attention_h100_card_other` runs it on the b200 profile, which does not name the rule and keeps the exact sum and the normalised P (its `scale_S = 100` configuration is still not reproduced).
