# Freed card memory goes back to the card: `VGPU_HOST_GPU_UNBACK`

Round 36 wave 7, part B7, patch 0194. **Off by default.** A10G (driver 620.70.10), PyTorch 2.14.1+cu130, simulated profile `nvidia/a10g`.

- **The leak.** A program that frees memory and allocates more never got its card memory back. Once the sum of all its allocations passed the card's memory, every later launch
  ran in the simulator, without an error: in the small test 106 ms a round against 1.3; in PyTorch's benchmark mode about 1,000 ms a step against 41, from about 1,100 shapes on.
- **With the switch on** the same programs stay at 0.4 to 0.6 GiB of card memory and keep running on the card. Every value that was checked is right (`leak.cu`, and the deterministic training run of section 3).
- **Cost.** resnet50 inference and mini-B: no difference. convnext_tiny training: 149.8 ms a step against 149.3, within the spread of the runs. A loop that does little else than allocate and free takes
  4.7 ms a round against 1.3 (native 2.0).

## 1. The cause

The simulator never gives an address twice, so that a freed pointer can be diagnosed. Turbo gives the card physical memory at the simulator's own addresses, as one run from
the first address up to the highest one in use. That run only grew. A program that allocates and frees in a loop therefore held, on the card, the sum of all it ever allocated.

`leak.cu` (no PyTorch, no libraries): allocate 128 MiB, launch, check, free, 400 times, 50 GiB in all.

| card MiB | after 10 rounds | 90 | 170 | 370 | ms a round, before / after the card is full | launches on the card |
|---|---|---|---|---|---|---|
| native | 257 | 257 | 257 | 257 | 2.0 / 2.0 | |
| turbo, switch off | 1,554 | 11,794 | 22,034 | 22,290 | 1.3 / 106 | 171 of 400 |
| turbo, `UNBACK=1` | 402 | 402 | 402 | 402 | 4.7 / 4.7 | 399 of 400 |

With 6,000 allocations of 7 MiB, five alive at a time (`leak-many.md`): off, the card is full after 3,200 and a round goes from 0.40 to 13.5 ms; on, 310 to 550 MiB and 0.73 to 0.83 ms; native 289 MiB and 0.40 ms.

**When the card is full** nothing fails and no value is wrong. The window cannot be backed any further, so every later launch runs in the simulator, for the rest of the process.

PyTorch meets this in benchmark mode, because it empties its memory pool after timing each new shape (`turbo/docs/plancache-r36.md`, section 6). So does any program that frees and allocates.

## 2. The change

With `VGPU_HOST_GPU_UNBACK=1`:

1. Each live allocation is backed alone, as was already done for programs that reserve address space. Freed address space then needs no memory.
2. Every mapping is remembered. One that no live allocation touches is given back (`cuMemUnmap`, `cuMemRelease`), after waiting for the card.
3. That happens when 256 MiB of them have come together, or when a new mapping would not fit.
4. The last 2 MiB of an allocation is a mapping of its own, because the next allocation may begin in it.

Addresses are still never used twice. A freed allocation's record of what the card holds is dropped at the free, as before, so there is nothing to pull back or to push again.

**Where it does nothing:** while the persistent helper holds the driver, with more than one simulated device, with `VGPU_HOST_GPU_MULTI3`, with `VGPU_HOST_GPU_VMM=0`, and once the window is spread over several cards.

**One difference to know:** a kernel on the card that reads far outside every live allocation used to find zeros or old bytes in the backed run. With the switch on it can
fault, as it can natively and as it already could in programs that reserve address space.

`host_gpu_unback:` prints the memory backed now and at most, mapped and given back, and the time that took, at exit.

## 3. PyTorch in benchmark mode

The small training network of `turbo/docs/plancache-r36.md`, benchmark on, CONVPLAN off, one run a cell. Card memory less PyTorch's own pool, MiB:

| shapes | 0 | 600 | 1,000 | 1,100 | 1,500 | ms a step: all new shapes / first return / second return |
|---|---|---|---|---|---|---|
| native | 311 | 311 | 311 | 311 | 311 | 189 / 110 / 0.9 |
| off | 560 | 12,360 | 20,312 | 22,292 | 22,312 | 317 / 885 / 291 |
| `UNBACK=1` | 560 | 464 | 574 | 444 | 580 | 41 / 39 / 1.9 |

- Off, the last 400 new shapes take about 1,000 ms a step, and 8,201 of 26,630 launches ran in the simulator.
- On, 33 GiB were mapped and given back in 125 waits, 1.06 s in all.
- With CONVPLAN=1 as well, 600 shapes: 1,530 MiB of card memory (switch off: 13,426, `turbo/docs/plancache-r36.md`).
- Deterministic, benchmark off, 600 shapes, both switches on: all 1,002 of 1,002 results are native's bytes.

## 4. Speed

Median [min, max] of 5 kept runs after 2 warm ones; two sets of each (`rows.md`, `mini-b.md`).

| row | native | off | `UNBACK=1` |
|---|---|---|---|
| convnext_tiny training, ms a step | 75.52 / 75.51 | 149.37 / 149.31 | 149.83 / 149.80 |
| resnet50 inference, ms | 18.83 / 18.84 | 18.90 / 18.91 | 18.91 / 18.90 |
| mini-B, 32 tokens, s | 1.188 / 1.184 | 1.960 / 1.937 | 1.953 / 1.955 |
| smollm2 1.7B (Ollama), decode tok/s, one set (`ollama.md`) | 217.6 | 203.8 | 204.0 |

The convnext_tiny difference is 0.3%, and the two ranges overlap (off 148.85 to 149.97, on 149.42 to 150.39).

mini-B: the 20 kept turbo runs give native's logits exactly. One warm run with the switch on took the other token at step 12. That is the known fp16 tie of `turbo/docs/minib3-r36.md`, which happens without this patch too.

## 5. Proofs

Trees with this patch and CONVPLAN in the default list (`turbo/docs/plancache-r36.md`, section 10). This patch alone is such a tree with `CONVPLAN=0`.

On `origin/r36-pr2` at fb4de231b (`proofs-tip.md`):

- Unit tests: 198 of 198.
- Stand-in suites: 20 of 20 with nothing set, with `CONVPLAN=0` and with `UNBACK=1`.
- 140-file proof against `origin/r36-pr2`: 0 files differ with nothing set, `CONVPLAN=0`, `UNBACK=1` and `DEFAULTS=0`. It runs without a card, so it shows that the simulator is untouched, not that the
  unmapping is right; sections 1, 3 and 4 and the stand-in card do that.
- `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh`: ok.

An earlier round, on 5334a9e1d, gave the same except one stand-in suite with `UNBACK=1` (`proofs.md`): step 7 of the `vmm` suite, new here, did not set the switch to 0 for its "off" run. It does now.

Three later merges:

- 1d4ab8cdb (with 0186), `proofs-last.md`: unit tests 199 of 199, stand-in suites 20 of 20 with nothing set, 140 files with nothing set and with `UNBACK=1`: 0 differ.
- 11d26ef0a (with 0187 and 0191), `proofs-tip2.md`: unit tests 201 of 201, stand-in suites 20 of 20 with nothing set. On the card, 200 deterministic training shapes: 302 of 302 results are native's bytes,
  with nothing set and with `UNBACK=1`; `leak.cu` stays at 402 MiB. The 140-file proof and the speed rows were not run again on it.
- 9931cec46 (with 0183), the branch's last merge, `proofs-tip3.md`: unit tests 202 of 202 and the same card check with the same result. The stand-in suites were not run again on it.
## 6. Not tested

- Other cards, several GPUs, the persistent helper and spreading with the switch on, beyond the unit tests and stand-in suites.
- Larger Ollama models, and unloading and loading models in one server with the switch on.
- A kernel that reads freed or never allocated memory (section 2).
- Programs with two threads that allocate, free and launch at once.
- Memory the card's libraries need themselves, while up to 256 MiB of freed memory waits to be given back.

## 7. Before it becomes a default

Rows on a second card, an Ollama server that changes models, and the out-of-range read above. The gain is large for programs that free and allocate a lot, and nothing for the rest.

## 8. Files

`files/include/vgpu/host_gpu_r36_unback.hpp`, `files/src/runtime/host_gpu_r36_unback_members.inc`, `patches/0194-unback.patch`. Tests: `test_turbo_unback_r36.cpp`; `run_host_gpu_vmm_stub.sh` step 7, a stand-in card of
1.5 GiB. Scripts: `scripts/r36-w7-unback/`. Data: `docs/unback-r36-data/`. Sections 1, 3 and 4 were measured on 0190's tree at a5cf90ef0, before 0193.
