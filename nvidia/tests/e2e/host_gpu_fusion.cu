// Round 28 part T (patch 0076, docs/fusion-r28.md): a kernel with the name and the argument list of ggml-cuda's fused router kernel
// (topk_moe_cuda<32, true, false>), launched as Ollama v0.21.0 launches it for granite3.1-moe:1b: 66 rows of 32 logits, 8 weights a row, with the
// weights 0x800 bytes into the logits. Each warp loads its row of logits and stores its weights, so with the blocks run one after another the rows
// 16 to 32 read weights other rows stored. (The body is not the real kernel's: a weight is a function of one logit, enough for the order to show.)
//   argv[1] = "plain" (default): one launch.  "graph": the launch (between two launches of a small kernel) captured into a CUDA graph and replayed argv[2] times (default 4), the buffer
//   written again before each replay.
// Prints the logits' address and, for each run, "result=first" when every weight is what the logits gave as they were before the launch (every load
// before any store), else "result=other" (run_host_gpu_fusion_stub.sh).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

template <int n_experts, bool with_norm, bool delayed_softmax>
__global__ void topk_moe_cuda(const float* logits, float* weights, int32_t* ids, const int n_rows, const int n_expert_used, const float clamp_val) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= n_rows) return;
  logits += n_experts * row;
  weights += n_expert_used * row;
  ids += n_experts * row;
  float w = logits[threadIdx.x];
  for (int i = 0; i < 8; ++i) w = w * 0.5f + clamp_val;
  if (threadIdx.x < n_expert_used) {
    weights[threadIdx.x] = w;
    ids[threadIdx.x] = threadIdx.x;
  }
}

// (a card graph is made of two kernels or more: the graph form has this one on each side of the router kernel)
__global__ void touch(int* p, int n) {
  const int i = threadIdx.x;
  if (i < n) p[i] += 1;
}

static float weight_of(float v, float clamp) {
  for (int i = 0; i < 8; ++i) v = v * 0.5f + clamp;
  return v;
}

int main(int argc, char** argv) {
  const bool graph = argc > 1 && std::strcmp(argv[1], "graph") == 0;
  const int replays = argc > 2 ? std::atoi(argv[2]) : 4;
  const int rows = 66, used = 8, ne = 32;
  const float clamp = 0.25f;
  const size_t bytes = 0x20000;
  float* buf = nullptr;
  if (cudaMalloc(&buf, bytes) != cudaSuccess) return 1;
  std::vector<float> h(bytes / 4);
  for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>((i * 2654435761u) % 1000) * 0.01f - 5.0f;
  const float* logits = buf;
  float* weights = buf + 0x800 / 4;
  int32_t* ids = reinterpret_cast<int32_t*>(buf) + 0x10000 / 4;
  std::vector<float> first(static_cast<size_t>(rows) * used);
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < used; ++k) first[r * used + k] = weight_of(h[r * ne + k], clamp);
  std::printf("fusion: logits=%p weights=%p\n", static_cast<const void*>(logits), static_cast<void*>(weights));
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  const dim3 grid((rows + 3) / 4), block(32, 4);
  const auto check = [&](const char* what, int n) {
    std::vector<float> got(first.size());
    cudaMemcpy(got.data(), weights, got.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<int32_t> gi(static_cast<size_t>(ne) * rows);
    cudaMemcpy(gi.data(), ids, gi.size() * 4, cudaMemcpyDeviceToHost);
    bool ids_ok = true;
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < used; ++k) ids_ok = ids_ok && gi[r * ne + k] == k;
    std::printf("fusion: %s %d result=%s ids=%s\n", what, n, std::memcmp(got.data(), first.data(), got.size() * 4) == 0 ? "first" : "other", ids_ok ? "ok" : "bad");
  };
  if (!graph) {
    cudaMemcpy(buf, h.data(), bytes, cudaMemcpyHostToDevice);
    topk_moe_cuda<32, true, false><<<grid, block, 0, s>>>(logits, weights, ids, rows, used, clamp);
    cudaStreamSynchronize(s);
    check("launch", 0);
    return 0;
  }
  int* aux = nullptr;
  if (cudaMalloc(&aux, 4096) != cudaSuccess) return 1;
  cudaMemset(aux, 0, 4096);
  cudaGraph_t g;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  touch<<<1, 32, 0, s>>>(aux, 4);
  topk_moe_cuda<32, true, false><<<grid, block, 0, s>>>(logits, weights, ids, rows, used, clamp);
  touch<<<1, 32, 0, s>>>(aux, 4);
  cudaStreamEndCapture(s, &g);
  cudaGraphExec_t e;
  if (cudaGraphInstantiate(&e, g, 0) != cudaSuccess) {
    std::printf("instantiate failed\n");
    return 1;
  }
  for (int r = 0; r < replays; ++r) {
    cudaMemcpy(buf, h.data(), bytes, cudaMemcpyHostToDevice);
    cudaGraphLaunch(e, s);
    cudaStreamSynchronize(s);
    check("replay", r);
  }
  cudaGraphExecDestroy(e);
  cudaGraphDestroy(g);
  return 0;
}
