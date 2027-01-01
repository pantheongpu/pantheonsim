# The 512-bit binary64 kernel on Zen 5 (round 37 part T, issue #40)

**Decision: Zen 5 keeps the 512-bit default. No code change, no patch (0213 is unused).** On the 10 programs of `turbo/docs/issue4-r36.md` section 2 the 512-bit
kernel is 1.077x to 1.080x faster than AVX2 at 1 thread and 1.03x to 1.05x at default threads (1.065x with inputs large enough to time well). No program is slower beyond the noise at either
thread count. Kernel digests, counters and exit status are the same with both kernels.

## Machine and method

| | |
|---|---|
| host | AWS c8a.4xlarge (KVM), AMD EPYC 9R45 (Turin), family 26 model 2: Zen 5 |
| AVX-512 | `avx512f/bw/dq/vl/vnni/bf16/vp2intersect` in `lscpu`. That the data path is a full 512 bits wide is AMD's description of this server part; `lscpu` cannot show it and it was not tested |
| CPUs | 16 vCPU, 1 thread per core (SMT off): a vCPU is a core. Round 36's Sapphire Rapids rig had 8 cores / 16 vCPU |
| tree | `origin/r37-pr` b142d471e, `scripts/r36-issue4/build.sh` (Release, LTO off, gcc 13.3) |
| programs, sides | as round 36: `scripts/r36-issue4/b64.py`, simple mode, simulated RTX 3060, result cache and JIT off, `VGPU_SIMD=avx2` against the default |
| runs | 2 warm + 7 kept a side, six sides interleaved, order reversed every round; 1 thread is pinned to cpu 2; default threads is `VGPU_THREADS` unset, not pinned (16 threads) |

`b64.py` had no option for threads or warm-ups; the few lines added on the rig are `zen5-r37-data/b64-threads.diff`. The programs are the same prebuilt binaries.

## 1 thread

Seconds, median [min, max]. Ratios are AVX2 / 512-bit: above 1 the 512-bit kernel is faster. *Repeat* is the whole pass again 83 minutes later.
The Sapphire Rapids column is round 36's.

| program | AVX2 | 512-bit | Zen 5 | second pair | repeat | Sapphire Rapids |
|---|---|---|---:|---:|---:|---:|
| lavaMD (Rodinia) | 1.484 [1.480, 1.525] | 1.320 [1.303, 1.351] | **1.124** | 1.152 | 1.146 | 1.231 |
| kalman | 1.332 [1.324, 1.342] | 1.184 [1.173, 1.198] | **1.125** | 1.130 | 1.152 | 1.189 |
| vanGenuchten | 1.510 [1.494, 1.522] | 1.335 [1.317, 1.373] | **1.130** | 1.139 | 1.131 | 1.176 |
| rsbench | 1.571 [1.565, 1.574] | 1.447 [1.435, 1.456] | **1.086** | 1.085 | 1.087 | 1.135 |
| lulesh | 3.472 [3.462, 3.480] | 3.179 [3.172, 3.196] | **1.092** | 1.090 | 1.082 | 1.104 |
| burger | 2.539 [2.531, 2.564] | 2.394 [2.383, 2.403] | **1.061** | 1.061 | 1.062 | 1.120 |
| zmddft | 2.523 [2.511, 2.545] | 2.403 [2.379, 2.416] | **1.050** | 1.054 | 1.041 | 1.077 |
| romberg | 2.370 [2.362, 2.405] | 2.270 [2.240, 2.284] | **1.044** | 1.056 | 1.054 | 1.068 |
| aop | 1.713 [1.709, 1.728] | 1.667 [1.654, 1.687] | **1.028** | 1.029 | 1.029 | 1.035 |
| xsbench | 1.140 [1.127, 1.146] | 1.104 [1.097, 1.113] | **1.032** | 1.028 | 1.026 | 1.030 |
| **geometric mean** | | | **1.077** | 1.082 | 1.080 | 1.115 |
| SYRK (control) | 4.683 [4.653, 4.735] | 4.659 [4.643, 4.688] | 1.005 | 1.002 | 0.999 | 0.999 |
| gaussian (control) | 3.670 [3.657, 3.712] | 3.671 [3.603, 3.698] | 1.000 | 1.002 | 1.001 | 1.001 |
| radixsort2 (control) | 1.902 [1.887, 1.909] | 1.895 [1.893, 1.919] | 1.004 | 0.996 | 0.998 | 1.001 |
| HeCBench lavaMD (control) | 2.488 [2.353, 2.510] | 2.473 [2.336, 2.511] | 1.006 | 1.003 | 1.000 | 1.000 |

* A/A (a side against itself in the same pass): 0.991 to 1.016 over both passes. In all 10 programs the slowest 512-bit run is faster than the fastest AVX2 run, in both passes.
* The gain is smaller than on Sapphire Rapids, and largest on roughly the same programs.
* With the JIT on and a warm cache the geometric mean is the same, 1.077 and 1.080. Of the 10 only romberg compiled anything (1.032 against 1.044 without the JIT).

## Default threads (16)

At these sizes the programs take 0.13 to 0.5 s on 16 cores and single runs vary by up to 40 %, so 7 runs decide little for the shortest. Two more passes: the
same with 41 kept runs, and nine programs with larger arguments (7 kept runs, 1.5 to 4 s each, `b64long.py`; aop was left out).

| program | AVX2, 41 runs | 512-bit, 41 runs | 41 runs | second pair | 7 runs | 7 runs, repeat | larger input: AVX2 | 512-bit | ratio | second pair |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|
| lavaMD (Rodinia) | 0.135 [0.119, 0.163] | 0.127 [0.111, 0.166] | 1.064 | 1.083 | 1.041 | 1.113 | 2.667 [2.613, 2.709] | 2.432 [2.385, 2.477] | **1.097** | 1.106 |
| kalman | 0.390 [0.388, 0.392] | 0.359 [0.355, 0.362] | 1.085 | 1.085 | 1.083 | 1.111 | 2.011 [2.002, 2.022] | 1.777 [1.774, 1.790] | **1.132** | 1.130 |
| vanGenuchten | 0.161 [0.146, 0.175] | 0.145 [0.133, 0.162] | 1.110 | 1.063 | 1.058 | 1.053 | 2.046 [2.029, 2.060] | 1.852 [1.832, 1.871] | **1.105** | 1.106 |
| rsbench | 0.153 [0.126, 0.179] | 0.143 [0.117, 0.170] | 1.066 | 1.055 | 1.007 | 1.056 | 2.271 [2.257, 2.279] | 2.118 [2.104, 2.141] | **1.073** | 1.071 |
| lulesh | 0.390 [0.383, 0.399] | 0.376 [0.369, 0.383] | 1.039 | 1.041 | 1.037 | 1.043 | 3.586 [3.573, 3.630] | 3.426 [3.412, 3.453] | **1.047** | 1.043 |
| burger | 0.284 [0.276, 0.346] | 0.275 [0.266, 0.339] | 1.035 | 1.039 | 1.020 | 1.026 | 3.707 [3.695, 3.762] | 3.572 [3.543, 3.581] | **1.038** | 1.041 |
| zmddft | 0.483 [0.475, 0.495] | 0.472 [0.465, 0.496] | 1.022 | 1.019 | 1.021 | 1.025 | 1.582 [1.572, 1.590] | 1.525 [1.516, 1.542] | **1.037** | 1.037 |
| romberg | 0.177 [0.157, 0.201] | 0.169 [0.153, 0.186] | 1.048 | 1.059 | 1.062 | 1.062 | 2.336 [2.296, 2.378] | 2.216 [2.198, 2.270] | **1.054** | 1.046 |
| aop | 0.206 [0.193, 0.217] | 0.201 [0.190, 0.213] | 1.026 | 1.024 | 1.007 | 1.025 | | | | |
| xsbench | 0.442 [0.422, 0.458] | 0.435 [0.418, 0.461] | 1.017 | 0.989 | 1.002 | 0.986 | 4.003 [3.991, 4.052] | 3.968 [3.945, 4.013] | **1.009** | 1.011 |
| **geometric mean** | | | 1.051 | 1.045 | 1.034 | 1.049 | | | **1.065** (9) | 1.065 |
| A/A, all 14 (9) rows | | | 0.969 to 1.021 | | 0.935 to 1.195 | 0.944 to 1.021 | | | 0.995 to 1.011 | |

* xsbench is level: its ratios run from 0.986 to 1.017, inside the A/A range. The only other ratio below 1 for any of the 10 is the second pair of rsbench in the first 7-run pass (0.967,
  where rsbench against itself was 0.935); with 41 runs and with the larger input it is 1.055 to 1.073.
* The controls are at 0.987 to 1.011 with 41 runs.

## Clock and neighbours

* **No lower clock for 512-bit code**, with all 16 cores on it: user cycles over CPU time is the same for both kernels within 0.04 GHz on the larger inputs (4.27 to 4.44 GHz, by program;
  `ghz` in `long-tdefault.tsv`). In one 1-thread lavaMD run of each kernel it was 4.39 (512-bit) and 4.50 GHz (AVX2); not repeated.
* **Steal time** was 18 ticks of 10 ms, summed over all CPUs and the five `b64.py` passes.
* **Drift.** 83 minutes later the AVX2 medians of the 10 programs were within 1.1 % at 1 thread; kalman's 512-bit median was 2.4 % lower, which moved its ratio from 1.125 to 1.152.
  So a single ratio is good to about 3 points between passes, and the geometric mean moved by 0.3 points. The decision does not depend on that: at 1 thread the smallest gain is 2.6 %, in both passes.
* One virtual machine on one host. Another host or instance size was not tried.

## Same bits

`VGPU_COUNTERS_FILE` and `VGPU_KERNEL_DIGEST` in runs of their own, both kernels, each twice, in every pass; hashes are in the `.tsv` files.

* All 10 programs: counters, digests and exit status equal between the kernels at 1 thread, at default threads and with the larger inputs. (rsbench exits 1 with both, because it knows its checksum only for its default size.)
* The controls too, with one exception that is not the kernel's: radixsort2's **counters** at default threads differ between any two runs, the same kernel against itself included. Its digests are equal. Round sp54 found the same.
* `test_lanes512`, `test_simd_dispatch` and `test_tier` pass on this CPU with `VGPU_SIMD` unset, `avx2` and `avx512`.

## Zen 4

Measured already, by the public engine's round sp54 (`engine/docs/perf-design/rounds/11-rounds-sp36-sp41.md`): Ryzen 7 PRO 8840U, which splits a 512-bit operation into two halves, the same 10
programs, **1 thread**. AVX2 / 512-bit with the same binary is 1.019 to 1.384, geometric mean 1.108 (computed here from its `W2/W` column). Same bits there at 1 and 4 threads. Zen 4 speed at more
than one thread, and any Zen 4 server part, remain unmeasured.

## Not tested

* Turbo mode: all runs are simple mode, as in round 36. By reading, turbo does not replace this kernel; its speed there was not measured.
* Zen 5 desktop and mobile parts (some mobile parts have a half-width data path), Zen 5c, and hosts with SMT on.
* `VGPU_SIMD=avx2` also puts the matrix tile kernels back to 256 bits. These programs were chosen for binary64 lane arithmetic; the tile kernels were not measured here.
* The full unit set, the stand-in suites and the 140-file proof: not run, as no code changed.

## Files

`docs/zen5-r37-data/`: every kept run in `a-t1`, `a-tdefault` (first pass), `b-t1`, `b-tdefault` (repeat), `c-tdefault` (41 runs) and `long-tdefault` (larger inputs), all `.tsv`. Sides: `z`, `z2` 512-bit;
`y`, `y2` AVX2; `jz`, `jy` the same with the JIT. `zen5.sh` runs a pass, `b64long.py` the larger inputs.
