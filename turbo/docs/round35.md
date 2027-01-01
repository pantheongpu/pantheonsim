# Round 35 plan

One PR for the round; every part is folded into branch r35-pr as it finishes.

| Part | Work | Patch |
|---|---|---|
| A | Router: a trial that waited on background warm or finalization work does not count, so COLDSTART (0139) can be a default | 0145 |
| B | Qwen4's remaining ~45 s in the simulator (fill, cat, batched matmul under the size floor) | 0146 |
| C | Other Triton / LLVM PTX programs (torch.compile, hand Triton kernels, clang CUDA) under PTXLLVM | 0147 |
| D | T4 Qwen3.5 4B warm prefill -14% against DEFAULTS=0 | 0148 |
| E | gpt-oss:20b 483-token prompt loss | 0149 |
| F | Ollama time-to-first-token +0.25 s with SECONDRUN; SECONDRUN as a default | 0150 |
| G | Re-time the full table on the merged round 34 code (RTX PRO 6000, A10G, L4, L40S, T4) | none |
| H | Multi-card on NVLink (8x A100), only if capacity | none |
| I | RTX 5090 check | none |
