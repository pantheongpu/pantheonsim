# Mutations of section 25 (each applied alone to the rig's copy of the sources, rebuilt, then `test_card_gate`, `test_host_gpu_track` and `run_host_gpu_vmm_stub.sh` run)

| mutation | what it breaks | test_card_gate FAIL | test_host_gpu_track FAIL | e2e FAIL lines |
|---|---|---|---|---|
| unmap_no_pull | `cuMemUnmap` does not bring the card's bytes back | 1 | 0 | 1 (`vm_unmap`: output is not the mode-off output) |
| alias_allowed | a handle mapped at two addresses is not a blocker | 1 | 0 | 1 (`vm_alias`: a launch reached the card) |
| rw_not_required | a mapping without write access is not a blocker | 1 | 0 | 1 (`vm_ro`) |
| export_allowed | an exported handle is not a blocker | 1 | 0 | 1 (`vm_export`) |
| no_mapping_ranges | `card_ranges(true)` leaves the mappings out | 1 | 1 | 4 (`vm_map`, `vm_unmap`, `vm_release`, `vm_big`: wrong bytes) |
| slot_not_found | `card_slot` of a mapping's address is null | 0 | 1 | 4 (same four) |
| linear_window | the window is backed as one run up to the highest address | 0 | 0 | 1 (`vm_big`: the 2 GiB reservation does not fit the card told to hold 1 GiB) |
| backing_overlap | `Backing::ensure_range` forgets an entry that runs into the range | 0 | 2 | 4 |
| run_ignores_sparse | `Backing::ensure_run` backs granules the sparse set already holds | 0 | 1 | 0 |
