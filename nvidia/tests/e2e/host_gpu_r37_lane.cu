// Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): what VGPU_HOST_GPU_LAUNCHLANE's launches may meet between one and the next. Each step's answers are printed, and with
// argv[2] = 1 (a card) the memory is compared with the host's own sums.      host_gpu_r37_lane [rounds] [check]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
__global__ void add(unsigned* p, unsigned a) { p[blockIdx.x * blockDim.x + threadIdx.x] += a; }
__global__ void mix(unsigned* p, const unsigned* q, unsigned a) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  p[i] = p[i] * 5 + q[i] + a;
}
__global__ void shared_sum(unsigned* p, unsigned a) {
  extern __shared__ unsigned s[];
  s[threadIdx.x] = a + threadIdx.x;
  __syncthreads();
  p[blockIdx.x * blockDim.x + threadIdx.x] += s[(threadIdx.x + 1) % blockDim.x];
}
struct Big { unsigned v[48]; };
__global__ void big(unsigned* p, Big b) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  p[i] += b.v[i % 48];
}
static constexpr int kN = 4096;
static int g_check, g_failed;
static unsigned *d, *q;
static std::vector<unsigned> h(kN), hq(kN);
static void step(const char* name, cudaError_t e = cudaGetLastError()) {
  unsigned bad = 0;
  std::vector<unsigned> r(kN);
  const cudaError_t c = cudaMemcpy(r.data(), d, kN * 4, cudaMemcpyDeviceToHost);
  if (g_check)
    for (int i = 0; i < kN; ++i) bad += r[i] != h[i];
  g_failed += bad != 0;
  std::printf("%s: last error %d, copy %d, %u words wrong\n", name, int(e), int(c), bad);
}
static void adds(int n, unsigned seed, int blocks = 16) {
  for (int l = 0; l < n; ++l) {
    const unsigned a = seed + l;
    add<<<blocks, 256>>>(d, a);
    for (int i = 0; i < blocks * 256; ++i) h[i] += a;
  }
}
static void mixes(int n, unsigned seed) {
  for (int l = 0; l < n; ++l) {
    mix<<<16, 256>>>(d, q, seed ^ l);
    for (int i = 0; i < kN; ++i) h[i] = h[i] * 5 + hq[i] + (seed ^ l);
  }
}
int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 200;
  g_check = argc > 2 && std::atoi(argv[2]);
  cudaMalloc(&d, kN * 4);
  cudaMalloc(&q, kN * 4);
  for (int i = 0; i < kN; ++i) h[i] = i * 2654435761u, hq[i] = i * 40503u + 7;
  cudaMemcpy(d, h.data(), kN * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(q, hq.data(), kN * 4, cudaMemcpyHostToDevice);
  adds(rounds, 1), mixes(rounds, 9);
  step("two kernels");
  for (int r = 0; r < rounds; ++r) adds(1, r, 1 + r % 16), mixes(1, r);
  step("shapes in turn");
  for (int r = 0; r < rounds / 8; ++r) {   // memory that comes and goes between launches
    unsigned* t = nullptr;
    adds(3, r);
    cudaMalloc(&t, 65536 + 4096 * r);
    adds(3, r);
    cudaFree(t);
    adds(3, r);
  }
  step("allocations between");
  for (int r = 0; r < rounds / 8; ++r) {   // the program writes and reads the memory between launches
    adds(4, r);
    hq[r] = r * 77;
    cudaMemcpy(q + r, &hq[r], 4, cudaMemcpyHostToDevice);
    mixes(4, r);
  }
  step("copies between");
  for (int r = 0; r < rounds / 8; ++r) {   // launches that are refused, and the ones after them
    adds(2, r);
    add<<<0, 256>>>(d, 1);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaErrorInvalidValue) std::printf("a launch of no blocks: %d\n", int(e)), ++g_failed;
    adds(2, r);
  }
  step("refused launches between");
  for (int r = 0; r < rounds / 4; ++r) {   // dynamic shared memory, a long argument
    shared_sum<<<16, 256, 1024>>>(d, r);
    for (int i = 0; i < kN; ++i) h[i] += r + (i % 256 + 1) % 256;
    Big b;
    for (int i = 0; i < 48; ++i) b.v[i] = r * i;
    big<<<16, 256>>>(d, b);
    for (int i = 0; i < kN; ++i) h[i] += b.v[i % 48];
    adds(1, r);
  }
  step("shared memory and long arguments");
  unsigned* pinned = nullptr;   // an argument in page-locked host memory: the program reads it after a wait
  cudaHostAlloc(&pinned, kN * 4, cudaHostAllocMapped);
  for (int i = 0; i < kN; ++i) pinned[i] = i;
  unsigned wrong = 0;
  for (int r = 0; r < 20; ++r) {
    adds(2, r);
    add<<<16, 256>>>(pinned, 3);
    adds(1, r);
    cudaDeviceSynchronize();
    if (g_check)
      for (int i = 0; i < kN; ++i) wrong += pinned[i] != unsigned(i + 3 * (r + 1));
  }
  std::printf("page-locked: %u words wrong\n", wrong), g_failed += wrong != 0;
  step("page-locked memory");
  cudaFreeHost(pinned);
  cudaStream_t s;   // a stream of the program's own, events, a callback's time
  cudaStreamCreate(&s);
  cudaEvent_t ev;
  cudaEventCreate(&ev);
  for (int r = 0; r < 20; ++r) {
    adds(2, r);
    cudaEventRecord(ev, 0);
    cudaStreamWaitEvent(s, ev, 0);
    add<<<16, 256, 0, s>>>(d, 5);
    for (unsigned& x : h) x += 5;
    cudaStreamSynchronize(s);
    adds(2, r);
  }
  cudaEventDestroy(ev);
  cudaStreamDestroy(s);
  step("another stream");
  for (int r = 0; r < 6; ++r) {   // two threads in turn, then a thread that ends
    std::thread([&] { adds(20, r); }).join();
    adds(20, r);
  }
  step("threads in turn");
  std::vector<std::thread> ts;   // at once: the sums do not depend on the order
  for (int t = 0; t < 4; ++t)
    ts.emplace_back([&, t] {
      for (int l = 0; l < rounds; ++l) add<<<16, 256>>>(d, unsigned(t * l));
    });
  for (auto& t : ts) t.join();
  for (int t = 0; t < 4; ++t)
    for (int l = 0; l < rounds; ++l)
      for (unsigned& x : h) x += unsigned(t * l);
  step("threads at once");
  setenv("VGPU_MAX_STEPS", "1000000000", 1);   // a variable the launch asks for: such launches are the simulator's
  adds(150, 3);
  unsetenv("VGPU_MAX_STEPS");
  adds(150, 4);
  step("the environment");
  cudaFree(d);
  cudaFree(q);
  std::printf("%s\n", g_failed ? "FAILED" : "done");
  return g_failed != 0;
}
