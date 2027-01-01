# Round 37 part R: what the engine pull left behind

Branch `r37-leftovers`, off `origin/r37-pr` with part E's pull (`turbo/docs/engine-r37.md`). Text work on the laptop only. **Nothing was compiled, configured
with cmake or run as a test.** Section 4 says what is still unproven.

## 1. Stale references

The sweep: every path that was deleted or moved between `engine/` before the pull (9b78cfb09) and after it (1,554 deletions, 11 moves), less the ones the
layer puts back, searched as a full path, as the tail of a path, as a directory and as a file name that is now nowhere, in all tracked files outside
`engine/` (in patches only the added lines). Paths put together at run time by a script are not found by such a search.

| where | what was wrong | now |
|---|---|---|
| `turbo/files/docs/perf-design/07-host-gpu.md` (two places) | `docs/ci-card-check.md` moved | `docs/ci/ci-card-check.md` |
| `turbo/files/docs/perf-design/08-host-gpu-opt-in-scope.md` | raw data in `data/check/`, deleted | says so, with the `git show` that finds it in the public history |
| `scripts/r36-issue4/b64.py` | reads `docs/perf-design/data/sp54/progs2.txt`, deleted | the 10 rows it uses are in `scripts/r36-issue4/progs2.txt`, read from beside the script |
| `turbo/docs/turbo-enterprise-features.md`, `turbo/docs/upstream-sync.md` | name `engine/docs/design/local-card-oracle*.md` and `host-gpu-mode.md`, gone since the pull of 2026-12-04 | say so, with the commit that still has them |

`scripts/vgpu-run.sh`, also deleted by public, is named nowhere. Two files under `turbo/files/` are in `turbo/manifest.sha256`; their hashes were updated.

`turbo/docs/turbo/removed-public-text.md` keeps public text as it was, relative links included, so those links do not resolve from there. Left alone.

## 2. The turbo tests in the engine's CI profile

The engine lists every ctest in `tests/ci/test-profile.tsv`, and its test `lint_ci_profile` fails for a test without a row. The layer adds 220 tests, none
of which had one.

- `turbo/files/tests/ci/test-profile-turbo.tsv` (new) has their rows, in the engine's format.
- `turbo/patches/0210-test-profile.patch` makes `CMakeLists.txt` and `tests/ci/ci_profile.py` read that file along with the engine's. The engine's own
  file is not patched, because every pull changes it.
- `scripts/ci/turbo-test-profile.py` (new) writes the file. It reads sources only: no build, no cmake.
- `scripts/ci/turbo-lint.sh` has a fifth check: every test the layer adds has a row, no row is left over, and the engine's own profile check
  (`tests/lint/check_ci_profile.py`) passes on the turbo tree.

**After adding, renaming or removing a turbo test, or after a merge conflict in the file:**

```
python3 -I scripts/ci/turbo-test-profile.py
```

Then commit the file. The lint's error prints the same command. The output is sorted, has no dates, and a row that exists is never changed, so two branches
that each add a test change different lines. If the two lines are neighbours git reports a conflict: run the command again, it drops the markers.

### How a new test's values are chosen

By the engine's own rules (`ci_profile.py seed`), called by the script:

| column | value |
|---|---|
| `kind` | from the name: `test_*` unit, `e2e_*` e2e, a name with `selftest` lint, the rest tool. Two exceptions, set in the script: `turbo_error_selftest` is `lint_build` (it runs a built program), `numerics_mutations` is `lint` (scripts only) |
| `pure` | yes for lint kinds and digests, no otherwise |
| `threads` | yes if the test's sources, or the scripts it runs, start a thread or a process (`evidence` names the first place), no if they were read and do not, unknown if no source was found. The engine's search also takes the word `srun` (Slurm); the script leaves that out, because it is a shell function in the layer's stand-in suites |
| `asan_pr` | yes unless pure |
| `tsan_pr` | yes if not pure and `threads` is yes or unknown |
| `asan_full`, `tsan_full` | yes |
| ASan shards | from a checksum of the test's name, 1 to 3. The engine balances its rows by measured time, which moves other rows when one is added; this does not |
| times, `lock`, `mem_mib`, `peak_mib` | empty: not measured |
| `note` | "registered only ..." for the three tests that a compiler without AVX512-BF16 or a machine that is not x86-64 does not have; `check-ctest` then does not ask for them |

The values are defaults read from text, not measurements. To change one, edit the row; to have it made again, delete the row and run the command.

## 3. What changes in CI

- The `turbo` workflow's `unit` job runs `turbo-lint.sh`, so it now also runs the new check (a few seconds, `python3` needed, which the job already uses).
- No job runs more, fewer or other tests. The rows give the turbo tests ctest labels (`asan_pr`, `tsan_full` and so on), but no workflow or script here
  selects by label (`ctest -L`): all select by name. No row has a lock or a memory size, so ctest's scheduling does not change. ctest's summary by
  label at the end of a run will count the turbo tests too.
- The engine's `ci.yml`, which does select by label, does not run in this repository.

## 4. What CI must prove, and what it does not

1. `cmake` configures with patch 0210 (any job that builds). This is the only effect of the patch on a build.
2. The `unit` job still selects and passes the same tests.

Not covered: no workflow runs `lint_ci_profile` itself. The list of turbo tests is worked out from `CMakeLists.txt` as text, and was not compared with
ctest's own list. On a configured build this does it, without building:

```
python3 -I build/engine-src/tests/ci/ci_profile.py check-ctest build/engine-build --subset
```

Without `--subset`, as `lint_ci_profile` runs it, the check also fails for engine rows whose test the machine does not register. Not tried here.
`b64.py` was compiled as Python but not run.
