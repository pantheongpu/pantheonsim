// Turbo mode's fit (docs/perf-design/12-host-gpu-turbo.md "Turbo fit", nvidia/tests/e2e/run_host_gpu_stub.sh): launches whose fate depends on the card the
// stand-in driver reports, not on the simulated profile: a launch too small for the performance rules, a block of 1024 threads, 64 KiB of dynamic shared
// memory, a long grid, an allocation, and (built for sm_90) a kernel of one instruction that no turbo class names (QMMA, sm_89) and one that is class never (ELECT, sm_90).
// Every mode prints a checksum of what the kernels wrote, which is the program's whole output: the stand-in card computes nothing, so a launch that went to
// it either left the simulator's result (a verify run) or never reached it (the card refused the launch or the module).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>

__global__ void tiny(int* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = i * 3 + 1;
}

__global__ void __launch_bounds__(1024) wide(int* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = i * 5 + 2;
}

extern __shared__ int dyn[];
__global__ void shared_user(int* p) {
  dyn[threadIdx.x] = static_cast<int>(threadIdx.x) * 7;
  __syncthreads();
  p[threadIdx.x] = dyn[(threadIdx.x + 1) % blockDim.x];
}

// 40 KiB of static shared memory beside the dynamic kind: a launch whose TOTAL is what a profile's per-block limit is judged on (the runtime API checks the dynamic part alone).
__global__ void shared_both(int* p) {
  __shared__ int tile[10240];
  tile[threadIdx.x] = static_cast<int>(threadIdx.x) * 3;
  dyn[threadIdx.x] = tile[threadIdx.x] + 1;
  __syncthreads();
  p[threadIdx.x] = dyn[(threadIdx.x + 1) % blockDim.x];
}

// A kernel compiled for at most 128 threads a block, launched with 256: the simulator refuses it (launch bounds are checked by its launch validation, not by the runtime API).
__global__ void __launch_bounds__(128) bounded(int* p) { p[threadIdx.x] = static_cast<int>(threadIdx.x) + 1; }

// Programmatic dependent launch (round 28, docs/models-r28.md): griddepcontrol.wait before the first read and .launch_dependents after the last write, as ggml's
// CUDA kernels have them (built only with FIT_GDC, as PTX for compute_90: the module of run_host_gpu_stub.sh's fit90g).
#ifdef FIT_GDC
__global__ void gdc(int* p, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = i * 11 + 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
#endif

// stmatrix (round 28, docs/models-r28.md): one warp stores an 8x8 tile of b16 values to shared memory, as Triton's FP8 matmuls for sm_90+ store theirs, and
// reads it back (built only with FIT_STM, as PTX for compute_90: run_host_gpu_stub.sh's fit90s). Thread t holds row t / 4, columns 2 (t % 4) and 2 (t % 4) + 1.
#ifdef FIT_STM
__global__ void stm(int* p, int n) {
  __shared__ __align__(16) unsigned short tile[64];
  const unsigned lane = threadIdx.x & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const unsigned v = ((lane * 2 + 1 + blockIdx.x) << 16) | (lane * 2 + blockIdx.x);
  const unsigned row = static_cast<unsigned>(__cvta_generic_to_shared(&tile[(lane & 7) * 8]));
  asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};" ::"r"(row), "r"(v) : "memory");
#endif
  __syncwarp();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = tile[lane * 2] * 7 + tile[lane * 2 + 1] + 3;
}
#endif

// One instruction nothing in include/vgpu/host_gpu.hpp names: elect.sync is ELECT on sm_90 (the stand-in is told its card is an sm_90 one).
#ifndef FIT_NO_ELECT
__global__ void elect(int* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  unsigned is = 0;
  asm volatile("{ .reg .pred %%p; elect.sync _|%%p, 0xffffffff; selp.u32 %0, 1, 0, %%p; }" : "=r"(is));
  p[threadIdx.x] = static_cast<int>(is);
#else
  p[threadIdx.x] = 1;
#endif
}


// An FP8 tensor-core multiply (QMMA on sm_89): an instruction no turbo class names, which runs on an sm_89 card.
__global__ void qmma(int* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204   // ptxas before 12.4 has no FP8 mma (measured: 12.4.131, 12.8 and 13.0 assemble this to QMMA.16832.F32.E4M3.E4M3 for sm_89)
  unsigned a0 = threadIdx.x, a1 = 1, a2 = 2, a3 = 3, b0 = 4, b1 = 5;
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  p[threadIdx.x] = static_cast<int>(d0 + d1 + d2 + d3);
#else
  p[threadIdx.x] = 1;
#endif
}

#endif

// A float atomic with its old value used: class atomic-float (turbo keeps it out with VGPU_HOST_GPU_ATOMICS=0), also in PTX the card compiles. The value is used so that
// every nvcc spells it `atom.global.add.f32` (measured: with the result unused nvcc 12.8 and 13.0 write `atom.global.add.f32` and nvcc 12.4 writes `red.global.add.f32`,
// which is the other class, float-red).
#ifndef FIT_NO_ATOM
__global__ void fatom(float* p) { p[1] = atomicAdd(p, 1.0f); }
#endif

// A float reduction with no returned value, spelled `red.global.add.f32` in the PTX whichever nvcc built it: class float-red (kept out by VGPU_HOST_GPU_TURBO_OFF=red,
// not by ATOMICS=0 or TURBO_OFF=atomics).
__global__ void fred(float* p) { asm volatile("red.global.add.f32 [%0], 0f3F800000;" ::"l"(p) : "memory"); }

static long long sum(const int* a, int n) {
  long long s = 0;
  for (int i = 0; i < n; ++i) s += a[i];
  return s;
}

// (round 36 part K, patch 0160) Waits until the stand-in driver's call log (FIT_WAIT_LOG) holds the line `want`: true, or false after 60 s.
static bool wait_for_line(const char* log, const char* want) {
  for (int i = 0; i < 60000; ++i) {
    if (FILE* f = std::fopen(log, "r")) {
      char line[256];
      bool seen = false;
      while (!seen && std::fgets(line, sizeof line, f)) {
        line[std::strcspn(line, "\n")] = 0;
        seen = !std::strcmp(line, want);
      }
      std::fclose(f);
      if (seen) return true;
    }
    const timespec t = {0, 1000000L};
    nanosleep(&t, nullptr);
  }
  std::fprintf(stderr, "coldpair: no \"%s\" in %s after 60 s\n", want, log);
  return false;
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "tiny";
  const int n = 1 << 14;
  int* d = nullptr;
  if (cudaMalloc(&d, (std::strcmp(mode, "mem") == 0 ? 8u << 20 : n * sizeof(int))) != cudaSuccess) return 2;
  cudaMemset(d, 0, n * sizeof(int));
  if (!std::strcmp(mode, "tiny") || !std::strcmp(mode, "mem")) {
#ifndef FIT_NO_ATOM
    if (!std::strcmp(mode, "tiny") && std::getenv("FIT_ATOM")) fatom<<<1, 32>>>(reinterpret_cast<float*>(d) + 4096);   // (a launch in the module with the atomic)
#endif
    if (!std::strcmp(mode, "tiny") && std::getenv("FIT_RED")) fred<<<1, 32>>>(reinterpret_cast<float*>(d) + 4096);   // (a launch in the module with the reduction)
    for (int i = 0; i < 3; ++i) tiny<<<1, 32>>>(d, 32);
    // (round 36 part K) FIT_WAIT_LOG with STUB_PTX_HOLD and STUB_PTX_RELEASE: tiny's compile has begun by now, and may end only now that the launches are over
    if (const char *log = std::getenv("FIT_WAIT_LOG"), *file = std::getenv("STUB_PTX_RELEASE"); log && file) {
      if (!wait_for_line(log, "ptx_hold")) return 3;
      if (FILE* f = std::fopen(file, "w")) std::fclose(f);
    }
#ifndef FIT_NO_ATOM
  } else if (!std::strcmp(mode, "coldpair")) {   // (round 34 part B) tiny, then the atomic's kernel (a second compile) and tiny again
    // (round 36 part K) FIT_WAIT_LOG: the program goes on when the stand-in has done what the next launch is about, not after a time: tiny's compile has
    // ended, then the second compile has begun (STUB_PTX_HOLD=2: it lasts until a launch comes). The one worker takes the second compile only after
    // the first is marked done, so the last launches of tiny find their kernel ready.
    const char* log = std::getenv("FIT_WAIT_LOG");
    tiny<<<1, 32>>>(d, 32);
    if (log && !wait_for_line(log, "ptx_loaded")) return 3;
    tiny<<<1, 32>>>(d, 32);
    fatom<<<1, 32>>>(reinterpret_cast<float*>(d) + 4096);
    if (log && !wait_for_line(log, "ptx_hold")) return 3;
    for (int i = 0; i < 2; ++i) tiny<<<1, 32>>>(d, 32);
#endif
  } else if (!std::strcmp(mode, "wide")) {
    wide<<<2, 1024>>>(d, 2048);
  } else if (!std::strcmp(mode, "shared")) {
    const char* kb = std::getenv("FIT_SHARED_KB");   // (the profile's limit is the simulator's to enforce: tests ask for more or less than a profile allows)
    const int bytes = (kb ? std::atoi(kb) : 64) * 1024;
    const cudaError_t sa = cudaFuncSetAttribute(shared_user, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    shared_user<<<1, 256, bytes>>>(d);
    std::printf("set_attribute=%d launch=%d\n", static_cast<int>(sa), static_cast<int>(cudaGetLastError()));
  } else if (!std::strcmp(mode, "bounds")) {
    const int t = std::getenv("FIT_THREADS") ? std::atoi(std::getenv("FIT_THREADS")) : 256;
    bounded<<<1, t>>>(d);
    std::printf("launch=%d\n", static_cast<int>(cudaGetLastError()));
  } else if (!std::strcmp(mode, "shared2")) {
    const char* kb = std::getenv("FIT_SHARED_KB");
    const int bytes = (kb ? std::atoi(kb) : 30) * 1024;
    shared_both<<<1, 256, bytes>>>(d);
    std::printf("launch=%d\n", static_cast<int>(cudaGetLastError()));
  } else if (!std::strcmp(mode, "grid")) {
    tiny<<<4096, 4>>>(d, n);
  } else if (!std::strcmp(mode, "hostmap")) {   // the kernel writes pinned host memory the program mapped (zero-copy)
    int *h = nullptr, *dh = nullptr;
    if (cudaHostAlloc(&h, 32 * sizeof(int), cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dh, h, 0) != cudaSuccess) return 2;
    std::memset(h, 0, 32 * sizeof(int));
    cudaFree(d);   // (no device memory at all, as in a zero-copy program)
    tiny<<<1, 32>>>(dh, 32);
    cudaDeviceSynchronize();
    std::printf("hostsum=%lld\n", sum(h, 32));
    cudaFreeHost(h);
    return 0;
  } else if (!std::strcmp(mode, "qmma")) {
#ifndef FIT_NO_ELECT
    qmma<<<1, 32>>>(d);
#endif
  } else if (!std::strcmp(mode, "stm")) {
#ifdef FIT_STM
    stm<<<(n + 31) / 32, 32>>>(d, n);
#endif
  } else if (!std::strcmp(mode, "gdc")) {
#ifdef FIT_GDC
    gdc<<<(n + 127) / 128, 128>>>(d, n);
#endif
  } else if (!std::strcmp(mode, "elect")) {
#ifndef FIT_NO_ELECT
    elect<<<1, 32>>>(d);
#endif
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 3;
  }
  int* h = static_cast<int*>(std::malloc(n * sizeof(int)));
  cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
  std::printf("mode=%s sum=%lld\n", mode, sum(h, n));
  if (std::getenv("FIT_CHILD")) {   // section 27: what a child process of the program inherits (a fork and exec by the shell that popen runs)
    FILE* c = popen("echo ${CUDA_DEVICE_MAX_CONNECTIONS-unset}", "r");
    char line[64] = "";
    if (c) { if (!std::fgets(line, sizeof line, c)) line[0] = 0; pclose(c); }
    std::fprintf(stderr, "child_connections=[%s]\n", [&] { for (char* q = line; *q; ++q) if (*q == '\n') *q = 0; return line; }());
  }
  std::free(h);
  cudaFree(d);
  return 0;
}
