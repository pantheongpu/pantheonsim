# Round 36 part S: the keep walk, the heap's give-back, and the KRENT guard

server1, RTX 3080 Ti 12 GB, driver 595.99.02, simulated `nvidia/rtx3080ti`. **There was no 48 GB card this round: no Qwen4 number here, those are deferred.**
Data: `keepwalk-r36-data/`; scripts: `scripts/r36-keepwalk/`. The torch rows of `dec-*.jsonl` were taken before patch 0155, when the driver refused torch's
card images (turbo/docs/cutload-r36.md); the rows of sections 1 (`cg-mix`) and 3 (`ch-krent`) after it, on a build with its
fallback but not yet its call-graph fix (torch modules loaded whole).

## 1. The keep walk (patch 0154, `VGPU_HOST_GPU_KEEPHUGE`, off)

**Cause.** Before a card launch that follows simulator launches, the settle asks PAGEMAP_SCAN over all kept memory. Write-protecting part of a 2 MiB page
splits it for good, and the scan then walks 4 KiB entries. `walkbench.cpp` on server3 (no GPU), 8 GiB, medians of 3 runs:

| memory | one walk |
|---|---|
| 2 MiB pages, whole | 0.18-0.22 ms |
| half of each page marked once (split) | 13.7-14.0 ms |
| 4 KiB pages | 13.7-14.5 ms |
| split, 4 threads | 5.0-5.1 ms |

**The change.** KEEPHUGE=1 marks a huge page whole when no other chunk of it was ever marked, so it stays whole.

**It bought nothing here:**

| program | walks | walk time | wall s, off / on |
|---|---|---|---|
| llama3.1:8b, Ollama, 32 tokens, 2 rounds | 0 | 0 | 16.39, 11.96 / 12.02, 11.84 |
| qwen3.5:4b, same | 0 | 0 | 14.16, 9.12 / 9.46, 9.16 |
| moeload, 2 rounds | 0 | 0 | 23.3, 24.2 / 24.5, 24.4 |
| **constructed** mixwalk.py, 6 GiB kept, 1 round | 60 | 0.83, 0.83 (off twice) / 0.81 s | 86.2, 81.4 / 89.6 |

(The first run of each Ollama model is the slow one: page cache.) mixwalk.py is made up to provoke the walk and is no user's model; even there the walk is 1% of
the run. DEFAULTS=0 took 110.3 s, 2.36 s of it in the walk. Its output differs from native's in every simulated variant alike (not traced).

KEEPHUGE marked only 1,524 pages whole against 1.9 million partial marks. One reason is likely the box: only 2.2-2.8 GB of about 9.7 GB resident was in huge
pages, and the kernel failed to find a huge page 3,481 times against 2,314 successes during one run. A long-running host with fragmented memory gives this change
little to work on. A 48 GB card with a freshly started host could look different.

**Recommendation: leave it off** until a model with real keep walks shows a gain.

## 2. The heap's MADV_DONTNEED (no change)

turbo/docs/qwen4b-r35.md counted it as 16% of a Qwen4 decode token's samples. Here the calls number 54,590 a run for llama3.1:8b (3.3 GiB of 64 KiB chunks) and 35,331
for qwen3.5:4b (2.2 GiB). That is about one release of the model beyond the heap's 1 GiB pool, so probably unloading and not decode. This is inferred from the
counts; the calls were not timed. walkbench: 3.5-3.7 us per 64 KiB chunk, 0.26-0.31 us per chunk when 2 MiB go back in one call, but rewriting a chunk given back
alone costs 24-25 us against 3.7 us in place. Giving back 2 MiB at once is the thing to try if a 48 GB run shows the calls during decode.

## 3. The KRENT guard (`VGPU_HOST_GPU_KRENT_GUARD`, on whenever KRENT is on)

`KRENT=all` can send a kernel to the card while a program is still loading weights; each new weight is then written by the simulator and pushed again.
The guard (1) holds a push of 256 MiB or more while the heap is still growing, and (2) bars a kernel once pulling its results back has cost more than it saved.

moeload.py (7 GiB of expert weights concatenated, then fill and matmul steps), first runs, 3 rounds, median [min, max]:

| variant | wall s | load s | steps s | launches on the card |
|---|---|---|---|---|
| defaults | 21.0 [20.4, 22.2] | 9.76 | 8.30 | 0 |
| KRENT=all, guard off | **stopped at 90 s, still loading, 3 of 3** | - | - | - |
| KRENT=all, guard on | 25.1 [24.5, 25.4] | 9.54 | 12.08 | 3 |
| DEFAULTS=0 | 21.4 [21.2, 21.5] | 10.05 | 8.25 | 0 |

An earlier unguarded run also reached a 300 s limit. With the guard loading takes as long as with the defaults; both rules fired (`guard_filling=2
guard_barred=1954-1966`). The steps are still 46% slower than the defaults, so **KRENT=all is not a setting to recommend; the guard makes it safe, not fast**.
(One pair before patch 0155 shows no stall: the driver refused all the images KRENT had paid for, so nothing reached the card.)
