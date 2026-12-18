#!/usr/bin/env python3
"""Architecture facts the microbenchmark papers state, against the profiles (no build, no GPU, standard library only).

Papers (read 2026-12-08), each fact with where it comes from:
  [BW]  Jarmusch, Graddon, Chandrasekaran, arXiv 2507.10789 (RTX 5080 GB203 vs H100 PCIe): tables I and II, section V.
  [HOP] Luo et al., arXiv 2501.12084 (A100 PCIe, RTX 4090, H800 PCIe; table 2, section 7): H800 PCIe is the H100 PCIe die (114 SMs).
  [MOD] Jarmusch and Chandrasekaran, arXiv 2605.04178 (B200, MI300A): table II, section III.
  [UPM] Wahlgren et al., arXiv 2508.12743 (MI300A): section 2, figure 1.
  [GB]  Graddon, Jarmusch, Chandrasekaran, arXiv 2610.20354 (GB200, GH200, GB10): table I.
A fact is AGREE (the profile has what the paper says: pinned so a later edit is noticed), SET (the profile was changed to the paper's
value in this change) or CONFLICT (paper and profile differ, the profile keeps its value and says why: pinned the same way).
Timing facts of the papers (latencies, throughputs, bandwidths) are out of scope: pantheonsim has no timing model.
Usage: check_paper_arch_facts.py [repo-root]
"""
import os, re, sys

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
problems = []

def prof(path):
    d = {}
    with open(os.path.join(root, path), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*([a-z0-9_]+):\s*(\"?[^#\s\"]*\"?)", line)
            if m and m[2] != "":
                d.setdefault(m[1], m[2].strip('"'))
    return d

def want(path, key, value, why):
    got = prof(path).get(key)
    if got != str(value):
        problems.append("%s: %s is %s, expected %s (%s)" % (path, key, got, value, why))

KiB, MiB = 1024, 1024 * 1024

# --- H100 PCIe against [HOP] table 2 (H800 PCIe, same 114-SM die) and [BW] tables I, II: AGREE ---
h = "nvidia/profiles/h100-pcie.yaml"
want(h, "multiprocessors", 114, "[HOP] 114 SMs")
want(h, "registers_per_sm", 65536, "[BW] register file 256 KB/SM = 65536 x 4 B")
want(h, "shared_mem_per_sm", 228 * KiB, "[BW] 228 KB shared memory per SM (unified with L1, 256 KB)")
want(h, "shared_mem_per_block_optin_bytes", 227 * KiB, "[BW] cudaFuncAttributeMaxDynamicSharedMemorySize about 227 KB")
want(h, "shared_mem_per_block_bytes", 48 * KiB, "[BW] static shared memory 48 KB")
want(h, "l2_cache_bytes", 50 * MiB, "[BW],[HOP] 50 MB L2 (two partitions)")
want(h, "memory_bus_width_bits", 5120, "[HOP] 5120-bit bus")
want(h, "sm_clock_max_mhz", 1755, "[HOP] 1755 MHz")
want(h, "mem_clock_max_mhz", 1593, "[HOP] 1593 MHz")

# --- sm_120 (GB203 and the other 12.x parts) against [BW]: 128 KB L1+shared per SM, about 99 KB dynamic, 48 KB static: AGREE ---
for n in ("rtx5090", "rtx-pro-6000", "gb10"):
    p = "nvidia/profiles/%s.yaml" % n
    want(p, "shared_mem_per_block_optin_bytes", 99 * KiB, "[BW] about 99 KB of dynamic shared memory on GB203 (cc 12.x)")
    want(p, "shared_mem_per_block_bytes", 48 * KiB, "[BW] static shared memory 48 KB")
    want(p, "registers_per_sm", 65536, "[BW] register file 256 KB/SM")
    want(p, "shared_mem_per_sm", 100 * KiB, "[BW] 128 KB L1+shared, 100 KB of it shared memory (99 KB + 1 KB reserved)")

# --- GH200 and GB200 memory: [GB] table I "CUDA-visible GPU memory" ---
want("nvidia/profiles/gh200-480gb.yaml", "framebuffer_mb", 97871, "[GB] GH200 97,871 MiB: AGREE")
want("nvidia/profiles/gb200.yaml", "framebuffer_mb", 189471, "[GB] GB200 189,471 MiB per GPU: SET (was 190464)")
want("nvidia/profiles/gb200.yaml", "vram_bytes", 189471 * MiB, "[GB] upper bound at the same count of MiB: SET")

# --- B200 conflicts, pinned: the profile keeps NVIDIA's own documents ---
b = "nvidia/profiles/b200.yaml"
want(b, "multiprocessors", 148, "CONFLICT: [MOD] table II says 176 SMs 'datasheet'; NVIDIA's GB100 die has 160 SMs and a B200 shows 148")
want(b, "l2_cache_bytes", 132644864, "CONFLICT: [MOD] table II says 64 MB; NVIDIA's Blackwell Tuning Guide says 126 MB for the two-die part; a B200 reads 132644864 (126.5 MiB, cudaDevAttrL2CacheSize, 2026-12-17: nvidia/tests/data/card/b200/session)")
want(b, "shared_mem_per_block_optin_bytes", 227 * KiB, "sm_100, as sm_90")

# --- Tensor Memory: [MOD] 256 KB/SM = 128 lanes x 512 32-bit columns; Hopper's largest cluster is 16 [HOP] section 7.1 ---
def src(path):
    with open(os.path.join(root, path), encoding="utf-8") as f:
        return f.read()
m = re.search(r"kLanes\s*=\s*(\d+),\s*kCols\s*=\s*(\d+)", src("include/vgpu/exec/tcgen05.hpp"))
if not m or int(m[1]) * int(m[2]) * 4 != 256 * KiB:
    problems.append("include/vgpu/exec/tcgen05.hpp: Tensor Memory is not 256 KB/SM (kLanes x kCols x 4 B), [MOD] table II")
if not re.search(r"max_nonportable_cluster\(const DeviceProfile& p\)\s*\{\s*return p\.cc_major >= 9 \? 16 :", src("include/vgpu/exec/cluster.hpp")):
    problems.append("include/vgpu/exec/cluster.hpp: the non-portable cluster limit is not 16 for cc 9+, [HOP] section 7.1")

# --- the doc that lists what was read and what is out of scope must exist ---
if not os.path.exists(os.path.join(root, "docs/numerics/architecture-microbenchmark-papers.md")):
    problems.append("docs/numerics/architecture-microbenchmark-papers.md is missing")

for p in problems:
    print("FAIL:", p)
print("check_paper_arch_facts: %s" % ("%d problem(s)" % len(problems) if problems else "ok"))
sys.exit(1 if problems else 0)
