// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_LAUNCHLANE under threads. Launching threads (two on the default stream with one set of kernels and shapes, two on
// streams of their own, one in a context of its own) while another thread loads a module, launches from it and unloads it, allocates and frees, makes and destroys streams and texture
// objects, and another copies and sets variables of the environment. Every thread's memory has one writer, so what it must hold at the end is known: argv[2] = 1 (a card) compares it.   host_gpu_r37_lanethreads [rounds] [check]
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
__global__ void add(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] += a; }
__global__ void mul(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] *= a; }
static const char* kPtx = R"(.version 7.0
.target sm_60
.address_size 64
.visible .entry bump(.param .u64 p) {
  .reg .b64 %rd<4>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd3, %r1, 4;
  add.s64 %rd2, %rd2, %rd3;
  ld.global.u32 %r2, [%rd2];
  add.u32 %r2, %r2, 1;
  st.global.u32 [%rd2], %r2;
  ret;
})";
static constexpr int kN = 1024;
static std::atomic<int> g_errors{0}, g_wrong{0}, g_running{0};
static int g_check;
static void ok(int e, const char* what) {
  if (e && !g_errors.fetch_add(1)) std::printf("%s: error %d\n", what, e);
}
static void check(const unsigned* d, const std::vector<unsigned>& h) {
  std::vector<unsigned> r(h.size());
  ok(cudaMemcpy(r.data(), d, h.size() * 4, cudaMemcpyDeviceToHost), "the copy back");
  if (g_check)
    for (size_t i = 0; i < h.size(); ++i) g_wrong += r[i] != h[i];
}
static void launcher(int id, int rounds, cudaStream_t s, bool wait) {
  unsigned* d;
  ok(cudaMalloc(&d, kN * 4), "cudaMalloc");
  std::vector<unsigned> h(kN);
  for (int i = 0; i < kN; ++i) h[i] = i + id;
  ok(cudaMemcpy(d, h.data(), kN * 4, cudaMemcpyHostToDevice), "the copy in");
  for (int l = 0; l < rounds; ++l) {
    const unsigned a = l * 2 + 3;
    add<<<4, 256, 0, s>>>(d, a);
    mul<<<4, 256, 0, s>>>(d, a);
    for (unsigned& x : h) x = (x + a) * a;
    if (wait && l % 64 == 63) ok(cudaStreamSynchronize(s), "cudaStreamSynchronize");
  }
  ok(cudaGetLastError(), "a launch");
  ok(cudaStreamSynchronize(s), "cudaStreamSynchronize");
  check(d, h);
  ok(cudaFree(d), "cudaFree");
  --g_running;
}
int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 400;
  g_check = argc > 2 && std::atoi(argv[2]);
  launcher(9, 200, nullptr, false);   // (the kernels are known and the lane is open before the threads start)
  g_running = 5;
  std::vector<std::thread> ts;
  for (int t = 0; t < 2; ++t) ts.emplace_back(launcher, t, rounds, nullptr, t == 1);
  for (int t = 2; t < 4; ++t)
    ts.emplace_back([t, rounds] {
      cudaStream_t s;
      ok(cudaStreamCreate(&s), "cudaStreamCreate");
      launcher(t, rounds, s, true);
      ok(cudaStreamDestroy(s), "cudaStreamDestroy");
    });
  ts.emplace_back([rounds] {
    CUdevice dev;
    CUcontext c;
    ok(cuDeviceGet(&dev, 0), "cuDeviceGet");
    ok(cuCtxCreate(&c, nullptr, 0, dev), "cuCtxCreate");
    launcher(4, rounds, nullptr, false);
    ok(cuCtxDestroy(c), "cuCtxDestroy");
  });
  int modules = 0;
  std::thread churn([&] {   // modules, memory, streams, texture objects
    CUdeviceptr p;
    ok(cudaMalloc(reinterpret_cast<void**>(&p), 1024), "cudaMalloc");
    ok(cudaMemset(reinterpret_cast<void*>(p), 0, 1024), "cudaMemset");
    while (g_running > 0 || modules < 8) {
      CUmodule m;
      CUfunction f;
      ok(cuModuleLoadData(&m, kPtx), "cuModuleLoadData");
      ok(cuModuleGetFunction(&f, m, "bump"), "cuModuleGetFunction");
      void* args[] = {&p};
      ok(cuLaunchKernel(f, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel");
      ok(cuCtxSynchronize(), "cuCtxSynchronize");
      ok(cuModuleUnload(m), "cuModuleUnload");
      void* t;
      ok(cudaMalloc(&t, 65536 + 4096 * (modules % 32)), "cudaMalloc");
      ok(cudaFree(t), "cudaFree");
      cudaStream_t s;
      ok(cudaStreamCreate(&s), "cudaStreamCreate");
      add<<<1, 256, 0, s>>>(reinterpret_cast<unsigned*>(p), 0);
      ok(cudaStreamSynchronize(s), "cudaStreamSynchronize");
      ok(cudaStreamDestroy(s), "cudaStreamDestroy");
      cudaResourceDesc r{};
      r.resType = cudaResourceTypeLinear;
      r.res.linear.devPtr = reinterpret_cast<void*>(p);
      r.res.linear.desc = cudaCreateChannelDesc<unsigned>();
      r.res.linear.sizeInBytes = 1024;
      cudaTextureDesc td{};
      cudaTextureObject_t o;
      ok(cudaCreateTextureObject(&o, &r, &td, nullptr), "cudaCreateTextureObject");
      ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
      ++modules;
    }
    std::vector<unsigned> h(256, unsigned(modules));
    check(reinterpret_cast<unsigned*>(p), h);
  });
  std::thread copies([&] {   // copies both ways, page-locked memory that comes and goes, variables that are new or change
    unsigned* d;
    ok(cudaMalloc(&d, kN * 4), "cudaMalloc");
    std::vector<unsigned> h(kN);
    for (int l = 0; g_running > 0 || l < 8; ++l) {
      setenv(("R37_LANE_" + std::to_string(l % 64)).c_str(), std::to_string(l).c_str(), 1);   // (patch 0207: reading the environment meanwhile is safe)
      for (int i = 0; i < kN; ++i) h[i] = l * i;
      ok(cudaMemcpy(d, h.data(), kN * 4, cudaMemcpyHostToDevice), "the copy in");
      unsigned* pinned;
      ok(cudaHostAlloc(reinterpret_cast<void**>(&pinned), 4096, cudaHostAllocMapped), "cudaHostAlloc");
      ok(cudaFreeHost(pinned), "cudaFreeHost");
      check(d, h);
    }
  });
  for (auto& t : ts) t.join();
  churn.join(), copies.join();
  launcher(8, rounds, nullptr, false);
  std::printf("%d errors, %d words wrong\n%s\n", g_errors.load(), g_wrong.load(), g_errors || g_wrong ? "FAILED" : "done");
  return g_errors || g_wrong;
}
