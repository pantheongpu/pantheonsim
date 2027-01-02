// Round 26 part E (patch 0062, docs/card-graph-r26.md): CUDA graphs and queued launches on the card in turbo mode (run_host_gpu_graph.sh with a card,
// run_host_gpu_graph_stub.sh with the stand-in driver). `bump` adds 1 to four ints, which the stand-in card also "computes" (STUB_CARD_BUMP=1), so every form
// prints the same "int:" lines; memory the mode did not send to the card, or did not bring back, changes them.
//   argv[1] = replays of the graph (default 12); argv[2] = "mix" adds a float kernel to the graph (a card only: its "float:" lines are the card's arithmetic);
//   argv[2] = "pdl" (round 28, docs/models-r28.md) launches the graph's kernels with programmatic stream serialization, as ggml does on sm_90+, so the
//   captured graph holds programmatic edges (an sm_90 or newer profile); the printed lines are the same as without it.
//   argv[2] = "copy" (round 28 part U, patch 0077): a device-to-device copy node in the graph (the first four ints of a to d, then a bump of d).
//   argv[2] = "twin" (round 28 part AE, patch 0084): after (3), the graph is captured and instantiated again as a NEW exec whose first node points at b
//   (the same kernels, one argument value different: what llama-server does for a prompt of another length), and replayed 4 times.
//   argv[2] = "pin" (round 38 part S, patch 0229): at the end, large copies back into page-locked memory between replays, the memory written and copied from,
//   freed, and taken again at (most likely) the same address.
//   argv[2] = "host" (round 38 part C, patch 0219): a program of its own, host_form() below: graphs with a host function between the kernels.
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

// Graphs no card graph can hold whole: a host function three times in the middle (as ggml's cuBLAS calls are captured), so with VGPU_HOST_GPU_GRAPHSEG=1
// three segments go to the card (two kernels; a copy and two kernels; a copy alone) and one kernel stays a launch. e1 and e2 are alive together and are the same kernels with
// another first pointer; e1 is then destroyed and e3 made. The host function counts its calls. Then a registered buffer is filled from the card.
static void count_call(void* n) { ++*static_cast<int*>(n); }
static cudaGraphExec_t host_graph(cudaStream_t s, int* first, int* a, int* b, int* c, int* d, int* calls) {
  cudaGraph_t g;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  bump_in(s, first, false);
  bump_in(s, b, false);
  cudaLaunchHostFunc(s, count_call, calls);
  cudaMemcpyAsync(d, a, 4 * sizeof(int), cudaMemcpyDeviceToDevice, s);
  bump_in(s, d, false);
  bump_in(s, c, false);
  cudaLaunchHostFunc(s, count_call, calls);
  bump_in(s, b, false);
  cudaLaunchHostFunc(s, count_call, calls);
  cudaMemcpyAsync(d + 4, c, 4 * sizeof(int), cudaMemcpyDeviceToDevice, s);
  cudaStreamEndCapture(s, &g);
  cudaGraphExec_t e = nullptr;
  if (cudaGraphInstantiate(&e, g, 0) != cudaSuccess) std::printf("instantiate failed\n");
  cudaGraphDestroy(g);
  return e;
}
static int host_form(int replays) {
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  int* p[4];
  for (int k = 0; k < 4; ++k) {
    const int h[4] = {k, 10 * k, -k, 7};
    cudaMalloc(&p[k], 1 << 20);
    cudaMemcpy(p[k], h, sizeof h, cudaMemcpyHostToDevice);
  }
  int calls = 0;
  cudaGraphExec_t e1 = host_graph(s, p[0], p[0], p[1], p[2], p[3], &calls), e2 = host_graph(s, p[2], p[0], p[1], p[2], p[3], &calls);
  for (int r = 0; r < replays; ++r) {
    if (r == 3) {
      const int nb[4] = {100, 200, 300, 400};
      cudaMemcpy(p[1], nb, sizeof nb, cudaMemcpyHostToDevice);
    }
    cudaGraphLaunch(e1, s);
    if (r % 2) cudaGraphLaunch(e2, s);
  }
  cudaStreamSynchronize(s);
  static const char* const names[4] = {"host form: a", "host form: b", "host form: c", "host form: d"};
  for (int k = 0; k < 4; ++k) say(names[k], p[k]);
  say("host form: d + 4", p[3] + 4);
  cudaGraphExecDestroy(e1);
  cudaGraphExec_t e3 = host_graph(s, p[1], p[0], p[1], p[2], p[3], &calls);
  for (int r = 0; r < 4; ++r) cudaGraphLaunch(e3, s);
  cudaGraphLaunch(e2, s);
  cudaStreamSynchronize(s);
  for (int k = 0; k < 4; ++k) say(names[k], p[k]);
  say("host form: d + 4", p[3] + 4);
  std::printf("int: host calls %d\n", calls);
  // a buffer registered while it already holds something: the registration changes no byte
  const size_t n = (5u << 20) + 123;
  unsigned char* h = static_cast<unsigned char*>(std::malloc(n));
  for (size_t i = 0; i < n; i += 4096) h[i] = static_cast<unsigned char>(i / 4096);
  const int reg = cudaHostRegister(h, n, cudaHostRegisterDefault);
  bool same = true;
  for (size_t i = 0; i < n; i += 4096) same &= h[i] == static_cast<unsigned char>(i / 4096);
  int* big = nullptr;
  cudaMalloc(&big, 5u << 20);
  cudaMemset(big, 3, 5u << 20);
  cudaMemcpy(h, big, 5u << 20, cudaMemcpyDeviceToHost);
  size_t threes = 0;
  for (size_t i = 0; i < (5u << 20); ++i) threes += h[i] == 3;
  std::printf("int: registered %d same %d threes %zu unregistered %d\n", reg, same ? 1 : 0, threes, static_cast<int>(cudaHostUnregister(h)));
  std::free(h);
  cudaGraphExecDestroy(e2);
  cudaGraphExecDestroy(e3);
  return 0;
}

int main(int argc, char** argv) {
  const int replays = argc > 1 ? std::atoi(argv[1]) : 12;
  const bool with_mix = argc > 2 && std::strcmp(argv[2], "mix") == 0;
  const bool pdl = argc > 2 && std::strcmp(argv[2], "pdl") == 0;
  const bool with_copy = argc > 2 && std::strcmp(argv[2], "copy") == 0;
  if (argc > 2 && std::strcmp(argv[2], "host") == 0) return host_form(replays);
  const bool twin = argc > 2 && std::strcmp(argv[2], "twin") == 0;
  const bool pin = argc > 2 && std::strcmp(argv[2], "pin") == 0;
  int* d = nullptr;
  cudaMalloc(&d, 1 << 20);
  cudaMemset(d, 0, 64);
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
  if (with_copy) {
    cudaMemcpyAsync(d, a, 4 * sizeof(int), cudaMemcpyDeviceToDevice, s);
    bump<<<1, 32, 0, s>>>(d, 4);
  }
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
  if (with_copy) say("after the replays: d", d);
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
  if (with_copy) say("after the change: d", d);
  if (twin) {   // (4) another exec of the same kernels
    cudaGraph_t g2;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    bump_in(s, b, false);
    bump_in(s, b, false);
    bump_in(s, a, false);
    bump_in(s, c, false);
    bump_in(s, b, false);
    cudaStreamEndCapture(s, &g2);
    cudaGraphExec_t e2;
    if (cudaGraphInstantiate(&e2, g2, 0) != cudaSuccess) {
      std::printf("instantiate failed\n");
      return 1;
    }
    for (int r = 0; r < 4; ++r) cudaGraphLaunch(e2, s);
    cudaStreamSynchronize(s);
    say("after the twin: a", a);
    say("after the twin: b", b);
    say("after the twin: c", c);
    cudaGraphExecDestroy(e2);
    cudaGraphDestroy(g2);
  }
  if (pin) {
    for (int take = 0; take < 2; ++take) {
      int* h = nullptr;
      if (cudaMallocHost(reinterpret_cast<void**>(&h), 2 << 20) != cudaSuccess) std::printf("no page-locked memory\n");
      std::memset(h, 0, 2 << 20);
      for (int r = 0; r < 4; ++r) {
        cudaGraphLaunch(e, s);
        cudaMemcpyAsync(h + 1024, r % 2 ? a : c, 1 << 20, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        std::printf("int: page-locked %d.%d %d %d %d %d\n", take, r, h[1024], h[1025], h[1026], h[1027]);
        h[0] = h[1024] + 7 + r;   // copied to the card, then written again at once: the copy has the first value
        cudaMemcpy(b, h, sizeof(int), cudaMemcpyHostToDevice);
        h[0] = -1;
      }
      say("after the page-locked copies: b", b);
      cudaFreeHost(h);
    }
  }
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
