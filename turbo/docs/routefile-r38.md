# Round 38 part T: the router's table read and written by the record (patch 0231)

`VGPU_HOST_GPU_ROUTEFILE`, on by default; `0` or `VGPU_HOST_GPU_DEFAULTS=0` gives the old reader and writer.

## What was wrong

The router keeps the records of all programs in one file, `<hex>.route3`. A run read and parsed the whole file at its start and again at each save (about 15 to 20 a run:
its checkpoints and its exit), and wrote the whole file each time. The file gains one record for every new command line and nothing left it.

1. **It slowed every program as it grew.** A settled run of 1.4 s took 5.3 s with 4000 records.
2. **At 4097 records it was thrown away.** The reader skipped the first line of the 4097th record, took that record's next line for damage and dropped the whole file. The next run of
   every program was a first run. Any one bad line in the file did the same.

## What it does now

* The file is split into records by the keys at the start of its lines. Only the records asked for are parsed; the others are copied as they are.
* **The file's order says what was used last.** A run puts its own record at the end at each save. There is no stamp in the file.
* At a write the last **512** records are kept. The first ones, not used for longest, go. A program whose record went has one more first run.
* A line that belongs to no record is dropped, and a record that does not parse is as if it were not there. The others stay.
* Nothing is written when the text would be the same. At a checkpoint this program's record normally has changed (its profile grows), so a run still writes at its checkpoints:
  what is saved is parsing and formatting everyone else's records.
* Of a file longer than 64 MiB only the end is read.

**Older files and older builds.** The format is unchanged. An older file loads as it is, also with more than 4096 records; an older build wrote its records in no order, so the first
trimming of an old file to 512 is not by last use. An older build reads what this one writes (at most 512 records). When it saves, it writes them back in no order, and the order of last
use starts again; no record is lost by that.

**What is left.** Two programs that save at the same moment still overwrite one another's last save, as before. Another program's damaged record is not looked at, so an older
build that reads the file still drops all of it for that line. The other files of the route directory (`*.warm`, one for each command line; `load-*`, `parse-*`) are not bounded by this patch.
The older `<hex>.route` table (routers before round 28) and the AMD card path's record have their own readers and are unchanged.

## Measured

A10G, profile nvidia/a10g. A settled CUDA program (60,000 small launches, `scripts/r38-routekey/seedsim.cu`), its table filled with copies of its own record under other keys
(`grown.py`); 5 runs each, median [min, max]; before is 53f9e0177.

| Records in the table | Table | Before: wall s | plan | Now: wall s | plan | records after | Now with the switch at 0: wall s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 KiB | 1.375 [1.365, 1.395] | choice card | 1.375 [1.360, 1.404] | choice card | 1 | 1.368 [1.360, 1.375] |
| 200 | 209 KiB | 1.512 [1.507, 1.516] | choice card | 1.369 [1.367, 1.384] | choice card | 200 | 1.508 [1.500, 1.513] |
| 1000 | 1,044 KiB | 2.093 [2.088, 2.100] | choice card | 1.382 [1.374, 1.389] | choice card | 512 | 2.104 [2.102, 2.110] |
| 2000 | 2,089 KiB | 3.689 [3.674, 3.715] | choice card | 1.381 [1.378, 1.398] | choice card | 512 | 3.708 [3.693, 3.718] |
| 4000 | 4,179 KiB | 5.330 [5.311, 5.341] | choice card | 1.381 [1.375, 1.389] | choice card | 512 | 5.364 [5.355, 5.368] |
| 4097 | 4,281 KiB | 2.283 [2.271, 2.288] | cold default | 1.389 [1.374, 1.398] | choice card | 512 | 2.281 [2.271, 2.293] |
| 10000 | 10,449 KiB | 2.276 [2.264, 2.285] | cold default | 1.389 [1.387, 1.400] | choice card | 512 | 2.283 [2.274, 2.305] |

A program with fewer checkpoints or a longer run loses a smaller share: the cost is by the save.

Code: `include/vgpu/host_gpu_r38_routefile.hpp`, used in `host_gpu_r28_route2_members.inc`. Tests: `tests/unit/test_turbo_routefile_r38.cpp` (the cap, what goes first, files of 4096, 4097
and 10000 records, a file cut at every 11th byte, bad lines, an older build's file, and an older build's reading of ours).

## Proofs

`scripts/r38-routekey/proofs.sh` on the A10G host, against 53f9e0177. The commit after 6f536cbb3 changes documents, data and scripts only.

| | 0a97f2f30 (0230 alone) | 6f536cbb3 (0230 and 0231) |
| --- | --- | --- |
| Unit tests | 219 of 219 | 220 of 220 |
| Stand-in suites | 30 of 30 | 30 of 30 |
| 140 files, nothing set | 0 different | 0 different |
| 140 files, `VGPU_HOST_GPU_DEFAULTS=0` | 0 different | 0 different |
| `check.sh`, `turbo-lint.sh` | ok | ok |

The 140 files run without a card, so they say that simple mode and the CPU paths kept their bits; the router's part is in the unit tests, the stand-in suites and the rows. `ROUTEKEY=1` was not run
through the 140 files or the other stand-in suites. Data: `routekey-r38-data/`.
