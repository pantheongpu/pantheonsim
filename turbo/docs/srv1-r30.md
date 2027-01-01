# Round 30 part K (srv1): RTX 3080 Ti row of the same-build cross-card table: NOT MEASURED

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Machine: server1, AMD Ryzen 9 5900X 12-Core (24 threads), 31 GB RAM, NVIDIA GeForce RTX 3080 Ti 12 GB (sm_86), driver 595.99.02.
Build to measure: origin/r29-fold 0cba0d48 (newest head on 2026-12-13).

## Result

No row. server1 never went idle: every build and every timed round was gated on "no GitHub Actions runner job
(`Runner.Worker spawnclient`) running and 1-min load below 2", checked every 5 min. The build waited from 2026-12-13 14:07 UTC
(`srv1-r30-data/idle.log`: runner jobs=1) until the run was stopped on main's request at 2026-12-14 ~02:05 UTC, about 12 h. In that time
the load went as high as ~55 (CI builds), and at the stop a pantheonsim CI job (ASan/UBSan container) had been running for 2 h 22 min.
Nothing was built and no row (native, r29, all, cpu on granite3.1-moe:1b, smollm2:135m, qwen3.5:4b, mini-B, mini-h2048, resnet50) was run.

## What was done

- Setup (network and unpacking only, all under ~/r30-srv1, no root, nothing system-wide): CUDA 13.0.2 toolkit from NVIDIA's runfile
  (`--toolkit --toolkitpath`, nvcc reports cuda_13.0.r13.0/compiler.36424714_0), Ollama 0.21.0 with granite3.1-moe:1b and smollm2:135m,
  Ollama 0.40.21 with qwen3.5:4b (3.3 GB, fits the 12 GB card), torch 2.14.1+cu130 (sees the 3080 Ti), the fold tree. `srv1-r30-data/setup-pre.out`.
- Scripts, `scripts/r30-srv1/`: the fold's `scripts/r29-fold/ab.sh` and `cross.sh` with the same rows, variants and 2 warm + 3 kept rounds,
  changed only for server1: root ~/r30-srv1, `wait_idle` before the build, every Ollama/resnet50 round and every mini row, a 20 s load/runner
  monitor log, and stopping only this part's Ollama/vgpu processes (the original `pkill -f "ollama serve"` would hit anything on the host).
  `build.sh` is `scripts/r29-start/build.sh` with -j4 under nice -n 10 and the user-local toolkit. `all.sh` chains setup, build, license, cross.
  mini-h8192 is left out (task's row list; 12 GB card).
- Clean-up: ~/r30-srv1 (toolkit, venv, Ollama, weights, tree) deleted and all processes of this part stopped; no /tmp state was created.

## To run it later

Copy the fold tree to ~/r30-srv1/fold and `scripts/r30-srv1/*.sh` to ~/r30-srv1/s, run the download block (see all.sh's expectations:
logs/dl.log with DL_ALL_DONE) then `bash s/all.sh`. Needs a window with no runner job: about 1 h of build at -j4 plus the rounds.
Pausing the runners is the user's call, not this part's.
