// Round 38 part E1 (patch 0221, docs/proofs-a10g-r38.md): VGPU_HOST_GPU_LAUNCHLANE in a program that sees two devices. The lane needs pass-through (patch 0077), which is for a program
// that sees one device, so no launch here may go by the lane, whichever thread and device it comes from. `bump` is the kernel the stand-in card computes too (STUB_CARD_BUMP), so a
// launch that reached the wrong card or ran twice, or not at all, changes the words printed.
//   host_gpu_r38_lanedev <bursts>     steps: device 0 alone, device 1 joins, one thread going from device to device, a thread for each device at once, the first device again.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
__global__ void bump(int* p) { if (threadIdx.x < 4) p[threadIdx.x] += 1; }
static constexpr int kDevs = 2, kBurst = 50;
static int g_errors;
static int* g_mem[kDevs][2];
static void ok(int e, const char* what) {
  if (e && !g_errors++) std::printf("%s: error %d\n", what, e);
}
static void burst(int dev, int which, int n) {
  ok(cudaSetDevice(dev), "cudaSetDevice");
  for (int i = 0; i < n; ++i) bump<<<1, 128>>>(g_mem[dev][which]);
  ok(cudaGetLastError(), "a launch");
}
static void make(int d) {
  for (int w = 0; w < 2; ++w) {
    const int v[4] = {1000 * d + 100 * w, 1, 2, 3};
    ok(cudaSetDevice(d), "cudaSetDevice");
    ok(cudaMalloc(&g_mem[d][w], sizeof v), "cudaMalloc");
    ok(cudaMemcpy(g_mem[d][w], v, sizeof v, cudaMemcpyHostToDevice), "the copy in");
  }
}
static void show(const char* step, int devs) {
  for (int d = 0; d < devs; ++d)
    for (int w = 0; w < 2; ++w) {
      int v[4];
      ok(cudaSetDevice(d), "cudaSetDevice");
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      ok(cudaMemcpy(v, g_mem[d][w], sizeof v, cudaMemcpyDeviceToHost), "the copy back");
      std::printf("%s: device %d buffer %d: %d %d %d %d\n", step, d, w, v[0], v[1], v[2], v[3]);
    }
}
int main(int argc, char** argv) {
  const int bursts = argc > 1 ? std::atoi(argv[1]) : 40;
  make(0);
  burst(0, 0, 10 * kBurst);
  show("alone", 1);
  std::thread second([] {
    make(1);
    burst(1, 0, 4 * kBurst);
  });
  burst(0, 0, 100 * kBurst);
  second.join();
  show("joined", 2);
  for (int b = 0; b < bursts; ++b)
    for (int d = 0; d < kDevs; ++d) burst(d, b % 2, 1 + b % kBurst);
  show("in turn", 2);
  std::vector<std::thread> ts;
  for (int d = 0; d < kDevs; ++d)
    ts.emplace_back([d, bursts] {
      for (int b = 0; b < bursts; ++b) {
        burst(d, d, kBurst);
        if (b % 8 == 7) cudaDeviceSynchronize();
      }
    });
  for (auto& t : ts) t.join();
  show("at once", 2);
  burst(0, 0, 4 * kBurst);
  show("again", 2);
  std::printf("%d errors\n%s\n", g_errors, g_errors ? "FAILED" : "done");
  return g_errors != 0;
}
