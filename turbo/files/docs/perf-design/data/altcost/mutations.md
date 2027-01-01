# Section 29 mutations (AWS g5.xlarge, 2026-11-18). Each one applied alone to the tree, rebuilt (test_host_gpu_logic, libvgpucuda, libvgpucudart), run, reverted.
Format: unit failures (FAIL lines of `test_host_gpu_logic`) / e2e failures (FAIL lines of `nvidia/tests/e2e/run_host_gpu_alt_stub.sh`).

| mutation | edit | unit / e2e |
|---|---|---|
| M1_paying_never | `paying()` returns false | 3 / 3 |
| M2_sim_side_not_counted | `on_sim` does not count a change or its bytes | 3 / 0 |
| M3_no_per_change_floor | the "8 MiB per change on average" test replaced by `true` | 1 / 0 |
| M4_card_counts_every_push | `on_card` counts every push as a change, not only after a simulator launch | 3 / 0 |
| M5_runtime_ignores_rule | `fit_send` does not look at `side.paying()` | 0 / 2 |
| M6_before_simulated_not_noted | `before_simulated` does not call `on_sim` | 0 / 3 |
| M7_not_sticky | `paying()` also requires the last launch to have been the simulator's | 3 / 0 |
| restored | (no edit) | 0 / 0 |
