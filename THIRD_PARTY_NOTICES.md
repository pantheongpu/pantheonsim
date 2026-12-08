# Third-party notices

PantheonSim is Apache-2.0 (see `LICENSE`). It includes or fetches the following
third-party material.

| Component | Where | License |
|---|---|---|
| NVIDIA NCCL public headers | `nvidia/third_party/nccl_include/` | Apache-2.0 / BSD-3-Clause (SPDX tags in each file; text in `nccl_include/LICENSE.txt`). Some files under `nccl_device/` are Amazon.com, Inc. (GPL-2.0 OR BSD-2-Clause OR Apache-2.0) |
| NVIDIA Video Codec SDK `nvEncodeAPI.h` | `nvidia/third_party/nvenc_include/` | MIT (text at the top of the file) |
| Joe-Kuo Sobol' direction numbers | `nvidia/third_party/joe_kuo/` | BSD-style (text at the top of the file) |
| AMD GPU register headers | `amd/registers/` | see `amd/registers/LICENSES/` |
| NVIDIA open-gpu-kernel-modules register headers | `nvidia/registers/` | see `nvidia/registers/LICENSES/` |
| NVIDIA cuDNN headers | **not included**; downloaded at build time by `scripts/fetch-cudnn-headers.py` from the `nvidia-cudnn-cu12` wheel into the build directory, each file checked against `scripts/cudnn-headers.sha256` | NVIDIA SDK license (in the wheel); not redistributed |
| METIS 5.1.0 (graph ordering, used by `cusolverSpXcsrmetisndHost`) | `nvidia/third_party/metis/` | Apache-2.0 (`LICENSE.txt` there); Copyright 1995-2013 Regents of the University of Minnesota |
| SFU-Sim recorded A100 outputs (reduced) | `nvidia/tests/data/mufu/sfu-sim.a100.vectors.txt` (test data only, never linked) | MIT; Copyright (c) 2026 SFU-Sim contributors; text below |

## SFU-Sim (test data)

From https://github.com/hzX40000000/SFU-Sim, `test/offline/a100_sm80.tsv` (arXiv:2611.13879). Licence text:

    MIT License
    
    Copyright (c) 2026 SFU-Sim contributors
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
