# AMD follow-up session (RunPod, 2026-12-17)

What ran on an MI350X (gfx950) and, when stock allowed, an MI300X (gfx942). Kit layout on the pod: `probe.cpp` is `tools/fttn/amd_mfma_probe.cpp` (forms 22-27 added), `mfma_models.hpp` is `amd/src/mfma_models.hpp`, `v/` is what
`python3 -I gen_all.py <repo root>` writes, `run.sh` builds and runs everything and ends with `modelcheck` (the repository's model against the words just recorded). `fit/` holds the offline fits (python3 -I, no numpy):
`f32k1.py` (K = 1 forms), `f64layout.py`, `f64fit.py`, `bf16fix.py`, `fp8_950.py` (partial), `smfmac_fit.py`, `smfmac_check.py`, `scalar_fit.py`, `f8cvt.py`. Our own scripts.
Raw words (gzip) are in the session's durable folder, not in the tree; the replay files the tests use are under `amd/tests/data/card/`.
