# PantheonSim

PantheonSim runs CUDA and HIP programs on a CPU, with no GPU and no GPU driver. It supplies the
driver, runtime and library files and a profile for each GPU model (T4, H100, MI300X and more), so a
program built with the real `nvcc` or `hipcc` runs against it. It checks what a program computes; it
does not model how fast a GPU would run it.

```bash
pip install pantheonsim          # CUDA 13 programs (libcudart.so.13); pantheonsim-cu12 for CUDA 12
vgpu list-gpus
VGPU_GPU=nvidia/h100 vgpu run ./my_cuda_program    # built with: nvcc -cudart shared
```

The wheel carries the simulator and its simulated libraries, and no compiler: `nvcc` and `hipcc`
stay yours. Linux x86-64 only (glibc 2.35 or newer). `vgpu` is the command; the `nvidia-smi`,
`rocm-smi` and `amd-smi` drop-ins are installed as `vgpu-nvidia-smi`, `vgpu-rocm-smi` and
`vgpu-amd-smi`, so they never shadow a real driver's tools (`python -m pantheonsim --bin-dir` prints a
directory that has them under their own names, for `PATH`).

Documentation, source and issues: https://github.com/pantheongpu/pantheonsim
