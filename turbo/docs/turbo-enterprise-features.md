# Turbo and Enterprise: what could be only ours

Status: design, 2026-11-18. Nothing here is built, run or measured by this document; it was written from the
repository and the engine's own documents. It answers `turbo/docs/plan.md` item 3: turbo today is the open engine's switches
(`docs/modes.md`), "a convenience, not a moat". Four candidates were named there: a shared team result cache, an
approximate-function tier with proven error bounds, a faster JIT, a production-grade host-GPU offload. For each this page says
what it is, which customer problem it solves, what the engine already has, where the seam is, the main risk, the measurement that
decides whether to build it, and a rough effort. Then a ranking and one recommendation.

Tags on claims: **[M]** measured (by the open project, or in a document of this repository; the page says where, and none of it
was measured on `vgpu-enterprise` itself), **[D]** documented (what a document states the code does, not re-run here), **[I]**
inferred by reading, **[U]** unknown. Efforts are engineer-time guesses **[I]**, not estimates from a measurement. Thresholds
written as "build if" are proposals for the owner to accept or change, not measurements.

## 0. How this fits what exists

* **Modes** (`docs/modes.md`). `simple` is bit accurate and already turns on the cache and the JIT; `turbo` adds relaxed tensor-core
  sums and host-GPU offload and needs a license. Two facts from that page shape every candidate: the result cache is **dropped when
  `VGPU_HOST_GPU` is set** (engine `runtime.cpp`) [D], so cache and host-GPU never act in the same run today; and diagnostics
  (counters, trace, race, faults, profiler) switch both the cache and the JIT off [D].
* **Honest observation about the title.** The strongest candidates for a CI customer are not turbo features at all: the cache and the
  JIT keep every bit and live in `simple`. Turbo's own differentiator is the card path and the relaxed arithmetic. This page
  keeps the two apart, and says per candidate which mode it belongs to.
* **License** (`docs/license.md`). The file has `modes=simple,turbo`; unknown fields are allowed and signed [D]. A feature gate
  that is not a mode (for example `features=cache-sync`) fits the format with no change to the signing code. But `simple` does not
  read the license at all, "even if the file is bad" [D]; any simple-mode feature that is sold has to read the license when it is
  asked for (a flag), and only then. That is a decision for the owner, listed in section 7.
* **Where code can live** (`turbo/docs/turbo.md` on `origin/port-turbo`, read with `git show`; being written by another session). The
  layer design [D]: `engine/` stays an unedited subtree; turbo's restored files (`turbo/files/`) and patches (`turbo/patches/`) are
  applied to a copy of `engine/` in the build tree; one enterprise-owned hook (`0002-enterprise-gate.patch`) lets the engine turn
  turbo on only when `VGPU_ENTERPRISE_MODE=turbo`. So there are three kinds of seam, used below: **(W)** the wrapper in `src/`
  (outside the engine process, sets environment, runs before and after), **(P)** a patch in `turbo/patches/` against the engine's
  source, **(E)** a hook the open engine would have to grow. The layer's own text calls (E) "not available now": the public removal
  must stay a pure removal with no new hooks [D]. So (W) is cheap, (P) costs a drift check on every pull
  (`turbo/tools/check.sh`), and (E) needs the owner's agreement with the open project.
* **The two scope documents** (`engine/docs/design/local-card-oracle.md` and `-results.md`, removed by the 2026-12-04 engine pull and now only in this
  repository's history, `git show 9c98e79cc^:engine/docs/design/local-card-oracle.md`; and `turbo/files/docs/perf-design/08-host-gpu-opt-in-scope.md`).
  They fix what a card is for: the *card oracle* is capture on a card host (native, prebuilt programs) plus comparison on a CI
  runner [D]; *host-GPU* is a mode of the simulator that runs eligible launches on the machine's card. Results so far: on an A10G
  the simulator agreed with the live card on 122 of 124 programs and on an L4 on 121 of 124 [M, oracle results section 2]; exact
  host-GPU put launches on the card for 33 of 124 programs, 3,409 verified launches with 1 difference, and one real failure
  (`hadamard-cuda`, illegal memory access in most runs) [M, oracle results section 3]. The oracle is a different product from the
  four candidates (it checks the simulator; it does not run the customer's code faster) and is not ranked here, see section 6.

Two customer workflows are used as the test of each candidate:

* **W1, CI-time correctness checks of LLM-generated kernels.** A pipeline generates candidate CUDA kernels, compiles them and has
  to say, per candidate and with no GPU on the runner, whether they are correct (same results as a reference, no out-of-bounds, no
  race) and how many candidates survive. Many candidates, many reruns, many developers, a reference harness that does not change
  between candidates. Wants: bit-accurate answers (simple), low cost per candidate, determinism.
* **W2, software enablement before hardware exists.** A team ports or tunes software for a GPU that is not on their desk (a new
  architecture, a cloud instance they cannot yet get). Long runs of the whole software stack, many engineers, a need to keep going on
  laptops and runners. Wants: the whole program to finish in useful time; fidelity to the target, not to some other card.

## 1. Shared team result cache

**What it is.** The engine's launch-level result cache (`VGPU_MEMO`) made to work across machines and people: entries written by
one run (CI job, laptop) are used by another. A service-shaped feature around a mechanism that exists: team store, sync, signing,
retention, and a report of what the cache saved.

**Problem it solves.** W1: the reference kernels, input generation and unchanged harness are re-simulated on every candidate, every
retry and every developer's machine; only the candidate kernel is new. W2: the same long prefix of a program (setup, library calls)
is re-simulated by every engineer and every CI run of the same commit. The cache turns "re-run" into "replay".

**What the engine already has.**
* Mechanism [D, cli.md `VGPU_MEMO*`, perf-design/rounds/10 Round sp35]: a launch whose kernel code, grid, arguments, launch
  environment and device-memory *history* were seen before is not run; its stored write set, counters and kernel digest are
  applied. The memory is named by a 128-bit hash chain; a launch or call the cache cannot describe restarts the chain, so the
  failure mode is a lost hit, not a wrong answer.
* Store [D]: one file per key, 256-way fan-out, written to a temporary name and renamed, a hash of the whole file at its end (a file
  that does not parse or hash is deleted and is a miss), least recently used removed past `VGPU_MEMO_MAX_MB` (4096). `simple` mode
  already sets `VGPU_MEMO_DIR` to `<cache>/pantheonsim-turbo/memo` (`docs/modes.md`).
* Correctness evidence [M, Round sp35]: 476,867 pantheon-workload hits run for real as well with 0 mismatches
  (`VGPU_MEMO_VERIFY=2`); 38,472 corpus hits and 730 + 636 e2e hits with 0 mismatches except programs that differ between two
  uncached runs; 28 mutants of the rules, all caught by named tests.
* Hit value [M, Round sp35, A10 profile, 1 GiB, 3 s, warm run of the same program]: 24 of 39 pantheon workloads 2x or more, 22
  at 10x or more, 14 at 100x or more; corpus total wall 0.79x on a second run; miss-path cost 1.09 percent over 54 corpus programs
  of 50 ms or more, worst program +14 percent before Round sp38 and +6.5 percent after [M, Round sp38 as quoted in Round sp35].
* Limits [D]: NVIDIA only (not AMD), one device, no virtual memory management or IPC, no cooperative or cluster launches, no
  texture objects, atomics on several host threads poison the chain unless `VGPU_THREADS=1`.
* **Two properties that matter for sharing.** The initial state hash includes "the identity of the simulator's own object file, so a
  rebuild never replays an older build's results" [D]: entries are valid only for the exact binary that wrote them, so a team store
  must be keyed by release and a new release starts cold. And the file's integrity hash detects damage, not forgery [I: the design
  text names a hash of the file, not a MAC]: a store that several people can write is a store that can be poisoned, and a poisoned
  hit is a wrong answer delivered as bit-accurate.

**Seam.** Milestone 1 needs none in the engine: **(W)**. The engine already reads and writes one directory. The wrapper makes a
local `VGPU_MEMO_DIR`, before the run fetches the entries the team store has (or lets the engine find them lazily if the store is a
mounted directory), after the run pushes the new entry files, and checks a signature on every file it fetched before the engine
sees it. Files are content-keyed and immutable, so sync is "copy files that are missing", with no locking. The engine's own
integrity hash stays as the second line. Later (**E**), a store interface in `runtime/memo.cpp` (get, put by key) would let a miss
ask the store for just that key instead of syncing buckets; that is an engine hook and is not needed to start. Interaction to settle
(**decision, section 7**): the cache is off whenever host-GPU is on, so a turbo run with a card has no cache; the cache is a
`simple` feature (and turbo without a card).

**Main risk.** Value: it only pays where launches repeat on identical history, and the code is in the key. For W1 a *new* candidate
kernel never hits (new code), and everything after it in the same program follows a changed history and misses too unless the
candidate's effect on memory is identical. So the hit rate is about re-runs and unchanged parts, not about candidates [I]. If the
customer's pipeline is mostly fresh candidates, the shared cache does little. Second: it is easy to copy (rsync the directory),
so the product is trust and operation (signed entries, per-team stores, retention, a "time saved" report), not the mechanism.
Third: cross-machine determinism is assumed but not shown [U], see the measurement.

**Measurement that decides.**
1. *Replay on a real series.* Take a customer-shaped history of runs of the same pinned binary (for a pilot: their CI job over
   N commits; without a pilot: the open corpus and the pantheon workloads, run on a series of small edits to one kernel). With
   `VGPU_MEMO=1 VGPU_MEMO_DIR=<fresh> VGPU_MEMO_STATS=1` run the series in order and read launches, hits and bytes per run. Number
   that decides: the share of simulated warp instructions (and of wall time) in hitting launches after the first run. Proposed:
   build if at least 30 percent of CI wall time hits on the pilot's history; stop if under 10 percent.
2. *Cross-machine hits.* Fill the store on host A, run on host B (a different CPU, the same binary, the same thread setting) with
   `VGPU_MEMO_VERIFY=1`. Decides whether a team store can span a laptop and a runner at all. Result today: unknown [U].
3. *Poisoning.* Hand-edit one entry's write set and fix its trailing hash; confirm what the engine does without the wrapper's
   signature (expected: replays it) [I]. This does not decide whether to build, it sizes the signing work.

**Rough effort [I].** Milestone 1 (below): 2 to 3 engineer-weeks, the wrapper and CI tests, no engine change. Production (service,
retention, report, license field): 2 to 3 months more. An engine store hook: weeks in the open repo plus agreement.

## 2. Production-grade host-GPU offload

**What it is.** Turbo's card path (`VGPU_HOST_GPU=turbo`) made something a customer can rely on without watching it: it never loses
a run to a card fault, it can be cancelled, several jobs share a card, and what ran where is reported.

**Problem it solves.** W2: the long programs. Where the machine has an NVIDIA card, 93.8 percent of kernels in the open corpora
(3,115 of 3,321, a10g profile on an sm_86 card) and 2,484 of the 2,485 simulator seconds known for 120 programs are admitted
whole [M, turbo doc section 18, census tool, static scan only]. Gains on long programs are large (open-project A10G figures,
FDTD-2D 92 s to 4.3 s) [M, quoted in `docs/modes.md`]; and since 2026-11-17 a simulated profile of another architecture than the
card's runs on the card with the card's own image [D, cli.md]. W1 barely applies: turbo's values are the card's, not the
simulator's, so a verdict from it is not a bit-accurate verdict; it can be a fast first filter that only `simple` confirms
(`docs/modes.md`, "confirm important results in simple") [I].

**What the engine already has** [D unless tagged]: sections 1 to 29 of `docs/perf-design/12-host-gpu-turbo.md` in the built tree (the file lives in `turbo/files/docs/perf-design/`): class scan and
fit check, image choice (cubin, driver compile of PTX, retargeting), verify by tolerance (`VGPU_HOST_GPU_VERIFY`, ATOL/RTOL),
program history (`VGPU_HOST_GPU_HISTORY`, which decides where a launch runs and never what it computes), several host cards
(simulated device N on card N), `__device__`/`__constant__` variables, printf, assert and trap, cooperative launches. Measured on
one A10G: a driver start costs 0.15 to 0.24 s per process whatever the program is, so programs of 0.01 to 0.06 s took 0.24 to
0.5 s [M, section 21 and cli.md]. What is not production-grade, all stated by the engine:
* **A kernel on the card cannot be cancelled**, and its memory cannot be read back; after `VGPU_HOST_GPU_TIMEOUT` (600 s) the
  process ends with status 124 [D, modes.md]. A kernel that faults on the card (error 700, as `srad_v2`) ends the mode; in
  exact mode an illegal address on the card killed `hadamard-cuda` in most runs [M, oracle results 3.2]. There is no fall back to
  the simulator for a launch already lost.
* One process owns the driver, the address reservation (`cuMemAddressReserve` at the simulator's addresses) and the residency of
  memory chunks [D, scope doc 08, section 2]: a hang or fault on the card is a hang or fault of the simulator.
* Results are the card's, and the card differs across hosts and drivers: not reproducible between two customers' machines
  [I]. The distance from the simulator is bounded only per kernel class and per tolerance, by tests (turbo doc sections 4 and 5).
* Verify mode is far slower than the mode itself (9 of 33 verify runs on the A10G hit a 90 s limit) [M, oracle results summary].

**Seam.** The behaviours a customer needs are cancel, recover and isolate. The engine's design keeps the card inside the simulator's
process because pointers must stay valid at the same addresses. An isolated worker (card calls in a child process that the parent
can kill and restart) is therefore **(P)**, a large patch to `host_gpu.cpp` (about 2,300 lines in the layer's own count, `turbo/docs/turbo.md`),
with memory residency across a process boundary (shared memory or copies) as the hard part [I]. A cheaper step is **(P)** plus
**(W)**: a watchdog and retry at the process level (the wrapper reruns the whole program in `simple` when a turbo run ends
with status 124 or a card error), which solves "never lose the run" without isolating anything and is pure wrapper. Neither needs
(E); the layer already carries `host_gpu.cpp`.

**Main risk.** It is the biggest, most card-dependent and least testable of the four: tests need a card (the layer's CI runs only
unit and stub-driver tests; the card scripts are manual, `turbo/docs/turbo.md` section on card validation). Every card, driver and
toolkit pairing is a new unknown. It sits on top of a mode whose promise is "may differ". And the gate for W2 (fidelity to a
chip that does not exist) is not met by running on a different card [I]. It also forks from the open code: every public fix to
host-GPU exact mode has to be merged into the patch.

**Measurement that decides.**
1. *Failure census.* Run the corpus (PolyBench, Rodinia, HeCBench, samples: 654 binaries) in turbo with `VGPU_HOST_GPU_LOG=1` on
   an A10G and one other card (an L4 or an RTX PRO 6000) and count programs where the process ends because of the card (error,
   timeout, wrong output against the simulator under tolerance). If under 1 percent of programs end that way the watchdog-and-rerun
   step is enough; if over 5 percent the isolated worker is the product.
2. *Cost of the rerun.* For the programs that fail on the card, the extra wall time of failing, restarting in `simple`: the loss
   a watchdog adds. Known only in part: srad_v2 0.37 s with the failure against 0.064 s after history [M, section 21].
3. *Who has a card on the runner.* A customer question, not a measurement: CI runners with no GPU (the premise of W1) cannot use
   this at all. Decides the market size before any code.

**Rough effort [I].** Watchdog and rerun in the wrapper: 1 to 2 weeks. Isolated card worker with recovery: 3 to 6 months and
a card rig for the whole time. Production support (matrix of cards and drivers): ongoing.

## 3. Approximate-function tier with proven error bounds

**What it is.** A mode of the simulator that replaces expensive exact models (tensor-core sums in the card's measured order, the
card's `MUFU` bits, `.approx` and `div.full` forms) with faster arithmetic *and states, per kernel, a bound on the result's
distance from the exact simulator*, so the answer is "within these units of the card" and not only "may differ". The bound is the
moat: turning turbo's disclaimer into a number.

**Problem it solves.** W1 where candidate kernels use fast-math or tensor cores and the check needs a tolerance, not equality:
"is this fast kernel numerically acceptable?", answered cheaply and with a certificate. W2 numeric sign-off of ported kernels.
Customers who must justify a tolerance to an auditor.

**What the engine already has.**
* A first relaxed tier, without bounds: `VGPU_TC_EXACT=0` adds tensor products one at a time in f32; the exact model costs 3.5 to
  4.5 times the time of those instructions [D, cli.md; modes.md]. Whether the relaxed form is within a bound of the card's is
  not stated [U].
* The reverse tier: `VGPU_MUFU_EXACT=0` is MUFU at host precision, the pre-2026-11-15 behaviour; the default now models the
  card's bits on all 2^32 inputs for each of the ten sub-operations, measured on an RTX 3060, an A10G and an H100 PCIe
  (Blackwell inferred) [M, `numerics/math-functions.md`; cli.md]. Before the model the distance to the card was 4 to 25 percent
  of float patterns, by one or two ulps [M, turbo doc section 1]. So per-function bounds are *available by exhaustive
  enumeration*, a strong form of "proven" for 32-bit unary functions; this is already the project's method.
* The tolerance machinery for compare (`VGPU_HOST_GPU_ATOL/RTOL`, `TOL_TYPE`), with its known blind spots: memory has no types,
  and `sinf`/`cosf` of the card are fixed-point (about 3.6e-7 absolute) so relative tolerances fail near zero [M, turbo doc
  sections 4 and 5].
* No speed number exists for the approximate-function replacement alone [U].

**Seam.** Per-function bounds are data (a table next to the model) and the tier is a switch the engine already has in two forms;
the new part is the *composition*: a kernel-level bound from instruction-level bounds, plus the instrumentation that finds
which instructions a kernel used. That analysis is a static or counter-based pass: **(W)** if it reads the kernel digest or the
counters the engine already writes (`VGPU_COUNTERS_FILE`, `VGPU_KERNEL_DIGEST`), **(P)** if it needs per-instruction facts the
engine does not report. The interpreter itself needs no change for the bound table.

**Main risk.** A bound on one instruction is not a bound on a program: the engine itself says that a few-ulp difference "which a
program can amplify (a comparison that goes the other way, an iteration count)" [D, cli.md `VGPU_HOST_GPU`]. A provable
program-level bound exists only for straight-line numerics (a GEMM, a reduction with a known order); for data-dependent control
flow it does not. A certificate that holds for GEMM and is silent elsewhere is a narrow product. A worst-case bound on a sum of n
terms is also usually loose by orders of magnitude [I], so the customer sees a large number and ignores it. "Proven" must be earned
or the word is a liability: the claim must say what is proved, for which instructions and which inputs, and nothing wider. It is
also the candidate nearest to a research project.

**Measurement that decides.**
1. *Headroom.* For the pantheon workloads and the corpus, time with `VGPU_TC_EXACT=1` against `0` and `VGPU_MUFU_EXACT=1`
   against `0` on the pinned engine, same host, A/A control (the engine's own `tools/bench/bench.sh --ab` protocol). If the
   whole-program gain is under about 10 percent on the workloads a customer runs, there is nothing to sell; the engine says tensor
   code gets 3.5 to 4.5x *on those instructions*, which says nothing yet about programs [I].
2. *Measured distance.* For the same programs, the largest difference (ulps and relative) between exact and relaxed outputs,
   against the a-priori bound of a standard summation analysis. The ratio of bound to observed decides whether a certificate is
   useful (proposed: build only if the bound is within two orders of magnitude of what is observed on the tensor workloads).
3. *Share of programs the bound covers* (no data-dependent branch on a relaxed value): from the kernel digests plus a scan.

**Rough effort [I].** A bound table for the instructions already modelled and a report for straight-line kernels: 1 to 2 months.
A general program-level analysis: research, no estimate.

## 4. A faster JIT

**What it is.** The engine's tier-2 JIT (hot SASS regions compiled to C++ in the background and cached) extended beyond the
current limit, "block compilation": generated code that includes memory and shared-memory operations and keeps execution inside
generated code across more kernels.

**Problem it solves.** Everything that is compute-bound on the simulator: W2's long runs and W1's reference runs, with no card.

**What the engine already has** [M unless tagged; `engine/docs/perf-design/round15-jit.md`, performance.md]: JIT, linking and fusing
are on in `simple` (`VGPU_JIT=1`, `_LINK`, `_FUSE`). Round 15: geometric mean 1.099 over 22 programs, goal 1.15 not met, no program
more than 2 percent slower; 18 of 22 run generated regions (geometric mean 1.122); generated code computes 55 percent of the
22 programs' warp instructions. The study's own limit: 36 percent of the time is in loads, stores, shared-memory ops and atomics,
which the generated code still calls out to (to keep exact counters and faults); "making every ALU op free would give 1.2x at
most"; getting from 1.10 to 1.15 "needs the memory ops and shared memory inside generated code with their exact counters, which
is a different design problem". A cold compile of a unit costs 2.3 s on average (cold run 1.22x the tier's wall); the cache is
verified by instruction words before it loads and is not built for the exact host (`-march=native` is not used; "the cache may be
shared") [D, 06-tier2-jit.md].

**Seam.** This is where the project's own rule bites: "Bit-exact speed work still lands in the open repo" (`turbo/docs/plan.md`). A
faster bit-exact JIT built here would either be given away or be a private fork of the hottest code. What can be ours without
breaking the rule is a **turbo-only** JIT form: generated code that drops exact per-launch counters, or reorders memory
operations, because turbo does not promise counters or bits. That is **(P)**, a patch inside the JIT generator, with the drift
cost of the largest churn in the engine [I]. A shared *JIT object cache* is a second, smaller idea under candidate 1 (objects
are native code: loading someone else's is a code-execution decision, so it needs the same signing, **W**).

**Main risk.** The measured ceiling is small (1.1 to 1.2x [M, above]) for a very large effort, and the open project is working
the same ground: an enterprise fork has to keep up with, or be absorbed by, upstream. A turbo-only JIT also helps only
turbo runs with no card, the narrowest mode. And it is the hardest to test: same-bits suites do not apply to a form that changes
bits.

**Measurement that decides.** *The ceiling without exact counters.* On the 22 programs of Round 15, count the warp instructions
that go through escaped loads, stores, shared ops and atomics and what the run spends in them with counters on and with the
counter code compiled out of those handlers (a scratch build, not a feature; AWS host only, never WSL). If dropping counters in the
escapes does not move the geometric mean past 1.3x, stop. Today the number is unknown [U].

**Rough effort [I].** 3 to 6 months for one engineer to get memory ops into generated code under a turbo-only rule; more to keep
it merged.

## 5. Ranking

| Rank | Candidate | Mode | Needs engine change | Evidence today | Ours (hard to copy) | Effort | Main risk |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | Shared team result cache | simple (and turbo with no card) | no, for milestone 1 (**W**) | strong: mechanism measured and tested [M] | medium: trust, operation, report; the mechanism is open | 2 to 3 weeks to a pilot | hit rate on fresh candidates [I] |
| 2 | Production-grade host-GPU | turbo | yes, large (**P**) for isolation; no for a watchdog (**W**) | partial: big gains on long programs [M], failures on two programs [M] | high: card path is in the layer, not public | 1 to 2 weeks (watchdog); 3 to 6 months (worker) | needs a card at the customer; fidelity to unbuilt chips [I] |
| 3 | Approximate tier with bounds | turbo | small for a table, none for digests | thin: parts exist, no speed number [U] | high if the bounds hold up | 1 to 2 months (narrow) | a bound on an instruction is not a bound on a program [D] |
| 4 | Faster JIT | simple, or turbo-only | yes, large (**P**) | ceiling 1.1 to 1.2x [M] | low: open rule says bit-exact speed goes upstream | 3 to 6 months | small ceiling, merge cost |

Why this order. Rank 1 is the only one whose first milestone needs no engine change, whose mechanism has the strongest correctness
evidence in the repository, and whose deciding measurement can be run on the engine as it is. Rank 2 has the largest gain where it
applies and is the most clearly "ours", but it applies only where a card is present, is the least testable without a rig, and its
cheap form (watchdog and rerun) is worth doing inside rank 1's pilot rather than as a headline. Rank 3 is the best moat if it works
and the worst-evidenced. Rank 4 is last because the open project owns the bit-exact version and the measured ceiling is small.

## 6. Recommendation: build the shared team result cache first

**Why.** It serves W1 directly (the most concrete workflow: LLM-generated kernels checked in CI, with a reference harness that
repeats on every candidate), it keeps every bit so it can be sold in `simple`, and its first milestone is a wrapper (`src/`) that
needs no engine patch, so it adds nothing to the drift the layer already carries.

**Do first, before any code: the two measurements of section 1** (replay on a series; cross-machine hit). They need only the
engine as pinned and an AWS host (no tests on WSL), a day of work. If the replay says under 10 percent,
stop and move to rank 2's census.

**Minimal first milestone (about 2 to 3 weeks if both measurements pass), no engine change.**
1. A wrapper subcommand pair in `src/`: `vgpu-enterprise cache pull|push --store <dir-or-url>`, and an optional
   `--cache-store <dir>` on a run that does pull before and push after. The store is a **customer-owned** directory or mounted
   volume (an object store later); this repository stores nothing for customers.
2. Store layout = the engine's own: one file per key, keyed under a release identity (the hash of the engine object, since entries
   are valid for one binary only [D]); never mixed across releases.
3. Every pushed file gets a detached signature with a **team key** (Ed25519, the code already vendored: `third_party/monocypher`
   and `docs/license.md`); every pulled file is verified before it is copied to the engine's local directory; a file that fails is
   dropped and reported. The engine's integrity hash is untouched.
4. License: a `features` field, checked only when `--cache-store` is given (simple stays license-free otherwise;
   decision, section 7).
5. Report: `VGPU_MEMO_STATS` lines parsed and shown at exit: launches, hits, share of warp instructions replayed.
6. Tests with mutations, CI-wired, no GPU: the wrapper runs a stub program through a two-run sequence on a shared directory
   (second run all hits); mutations that must fail: signature not checked, entry from another release accepted, a tampered entry
   replayed, a corrupt entry not dropped, a push that overwrites an existing key. `VGPU_MEMO_VERIFY=1` on the second run proves
   the shared hit equals a real run. The two measurements of section 1 are the acceptance numbers, written into
   `docs/performance.md` with their tags.

Out of the milestone: a service with accounts, an engine store hook (**E**), turbo with a card (the cache is off there), a shared
JIT object cache, AMD.

## 7. Decisions needed from the owner

1. Is the shared cache sold under `simple`? Then `simple` reads the license when `--cache-store` is used (a change to the rule in
   `docs/license.md` and `docs/modes.md` that simple "does not read" it); the alternative is to make it turbo-only, which the
   observation above argues against (turbo with a card has no cache).
2. May an engine store hook (**E**) be proposed to the open project, or must everything stay in the wrapper and the layer?
3. A pilot customer's CI history for the replay measurement (otherwise the proxy is the open corpus, which says less about W1).
4. Whether the oracle (section 0) is positioned as a fifth feature: a signed "this card against the simulator" capture would be
   the evidence a customer needs for bit-accurate claims, and the cache's trust model (signed files) is the same machinery.

## 8. What is not known

* Whether a cache entry written on one CPU hits and verifies on another with the same binary [U].
* The hit rate of any real CI series of LLM-generated kernels [U]. All hit numbers above are repeat runs of the same program.
* Any speed figure for the relaxed arithmetic tier on whole programs [U].
* Host-GPU behaviour outside the A10G and L4 (and, for exact mode, the RTX 3060), and any run of the ported layer on a card:
  `turbo/docs/turbo.md` says no card run of the layered build has been made [D].
* All efforts; they are inferred from the size of the code and the history of the open project, not from a plan.
