# Simple mode and Turbo mode

| | Simple | Turbo |
| --- | --- | --- |
| Status | What this repository builds today | Its files are in `turbo/`; not built yet |
| Goal | The same bits a real GPU gives | Speed |
| Runs on | The host CPU only; no GPU needed | The host CPU, and a real GPU when there is one |
| Results | Meant to match the card bit for bit; [status.md](status.md) and [accuracy/accuracy-coverage.md](accuracy/accuracy-coverage.md) say where that is measured | May differ in the last bits |
| Use it for | Tests, debugging, checking results | Long runs where speed matters more than the last bit |

There is nothing to switch on for Simple mode: every command in these documents uses it.

## Where the code is

Both modes share one simulator, so the simulator is not split in two:

- `src/`, `include/`, `nvidia/`, `amd/` and `intel/` are the shared engine. On their own they are Simple mode.
- [`turbo/`](../turbo/README.md) is the place for everything only Turbo needs.
