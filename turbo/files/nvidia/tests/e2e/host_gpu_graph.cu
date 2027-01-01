// Round 26 part E (patch 0062, docs/card-graph-r26.md): CUDA graphs and queued launches on the card in turbo mode (run_host_gpu_graph.sh with a card,
// run_host_gpu_graph_stub.sh with the stand-in driver). `bump` adds 1 to four ints, which the stand-in card also "computes" (STUB_CARD_BUMP=1), so every form
// prints the same "int:" lines; memory the mode did not send to the card, or did not bring back, changes them.
//   argv[1] = replays of the graph (default 12); argv[2] = "mix" adds a float kernel to the graph (a card only: its "float:" lines are the card's arithmetic);
//   argv[2] = "pdl" (round 28, docs/models-r28.md) launches the graph's kernels with programmatic stream serialization, as ggml does on sm_90+, so the
//   captured graph holds programmatic edges (an sm_90 or newer profile); the printed lines are the same as without it.
// What it does: (1) 20 launches in a row with no read between them, then a read; (2) a graph of five kernels on three buffers, captured once and replayed,
// with a write of the program's between replays and a read in the middle; (3) the graph's first node pointed at another buffer
// (cudaGraphExecKernelNodeSetParams) and replayed again; (4) a launch outside the graph between replays.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void bump(int* p, int n) {
  const int i = threadIdx.x;
  if (i < n) p[i] += 1;
}
__global__ void mix(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = sqrtf(x[i] + 1.0f) * 1.0001f + expf(-x[i] * 0.001f);
}

// One bump in the graph: a plain launch, or (pdl) one with programmatic stream serialization allowed.
static void bump_in(cudaStream_t s, int* p, bool pdl) {
  if (!pdl) {
    bump<<<1, 32, 0, s>>>(p, 4);
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(32);
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int four = 4;
  if (cudaLaunchKernelEx(&cfg, bump, p, four) != cudaSuccess) std::printf("pdl launch failed\n");
}

static void say(const char* what, const int* d) {
  int h[4] = {};
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  std::printf("int: %s %d %d %d %d\n", what, h[0], h[1], h[2], h[3]);
}

int main(int argc, char** argv) {
  const int replays = argc > 1 ? std::atoi(argv[1]) : 12;
  const bool with_mix = argc > 2 && std::strcmp(argv[2], "mix") == 0;
  const bool pdl = argc > 2 && std::strcmp(argv[2], "pdl") == 0;
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  int *a = nullptr, *b = nullptr, *c = nullptr;
  float* x = nullptr;
  cudaMalloc(&a, 1 << 20);
  cudaMalloc(&b, 1 << 20);
  cudaMalloc(&c, 1 << 20);
  const int n = 1 << 16;
  cudaMalloc(&x, n * sizeof(float));
  const int ha[4] = {10, 20, 30, 40}, hb[4] = {1, 2, 3, 4}, hc[4] = {-5, -6, -7, -8};
  cudaMemcpy(a, ha, sizeof ha, cudaMemcpyHostToDevice);
  cudaMemcpy(b, hb, sizeof hb, cudaMemcpyHostToDevice);
  cudaMemcpy(c, hc, sizeof hc, cudaMemcpyHostToDevice);
  std::vector<float> hx(n);
  for (int i = 0; i < n; ++i) hx[i] = static_cast<float>(i % 977) * 0.37f;
  cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  // (1) launches in a row
  for (int i = 0; i < 20; ++i) bump<<<1, 32, 0, s>>>(a, 4);
  cudaStreamSynchronize(s);
  say("after 20 launches: a", a);
  // (2) a graph
  cudaGraph_t g;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  bump_in(s, a, pdl);
  bump_in(s, b, pdl);
  bump_in(s, a, pdl);
  if (with_mix) mix<<<(n + 255) / 256, 256, 0, s>>>(x, n);
  bump_in(s, c, pdl);
  bump_in(s, b, pdl);
  cudaStreamEndCapture(s, &g);
  cudaGraphExec_t e;
  if (cudaGraphInstantiate(&e, g, 0) != cudaSuccess) {
    std::printf("instantiate failed\n");
    return 1;
  }
  for (int r = 0; r < replays; ++r) {
    if (r == 3) {
      const int nb[4] = {100, 200, 300, 400};
      cudaMemcpy(b, nb, sizeof nb, cudaMemcpyHostToDevice);   // the program's write between replays
    }
    if (r == 7) bump<<<1, 32, 0, s>>>(c, 4);   // a launch outside the graph
    cudaGraphLaunch(e, s);
    if (r == replays / 2) {
      cudaStreamSynchronize(s);
      say("middle: c", c);
    }
  }
  cudaStreamSynchronize(s);
  say("after the replays: a", a);
  say("after the replays: b", b);
  say("after the replays: c", c);
  // (3) the first node pointed at c
  size_t count = 0;
  cudaGraphGetNodes(g, nullptr, &count);
  std::vector<cudaGraphNode_t> nodes(count);
  cudaGraphGetNodes(g, nodes.data(), &count);
  cudaKernelNodeParams kp{};
  cudaGraphKernelNodeGetParams(nodes[0], &kp);
  int* to = c;
  int four = 4;
  void* params[2] = {&to, &four};
  kp.kernelParams = params;
  if (cudaGraphExecKernelNodeSetParams(e, nodes[0], &kp) != cudaSuccess) std::printf("set params failed\n");
  for (int r = 0; r < 4; ++r) cudaGraphLaunch(e, s);
  cudaStreamSynchronize(s);
  say("after the change: a", a);
  say("after the change: c", c);
  if (with_mix) {
    cudaMemcpy(hx.data(), x, n * sizeof(float), cudaMemcpyDeviceToHost);
    double sum = 0;
    for (float v : hx) sum += v;
    std::printf("float: sum %.6f x[1] %.9g\n", sum, hx[1]);
  }
  cudaGraphExecDestroy(e);
  cudaGraphDestroy(g);
  return 0;
}
