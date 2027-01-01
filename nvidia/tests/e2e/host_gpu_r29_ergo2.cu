// Round 29 part D (patch 0094, docs/ergo2-r29.md): a stand-in for real Ergo's attention step in the host-GPU stub suite (run_host_gpu_stub.sh step 94).
// A kernel writes Q, K and V (so that under the card-first admission the card holds them), cuDNN's graph SDPA (built by cudnn-frontend) attends one query row
// of 8 heads over 256 keys, bf16, and a second kernel folds O into one line of output. With VGPU_HOST_GPU_ERGO2=1 and VGPU_HOST_GPU_ALL=1 the shim hands
// the attention to the runtime with its device operands (host_gpu_ergo2: card=1); without ALL the runtime declines and the output is the switch-off one.
//   nvcc -std=c++17 -cudart shared -gencode arch=compute_120a,code=sm_120a -I<cudnn headers> -I<cudnn-frontend include> host_gpu_r29_ergo2.cu
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cuda_runtime.h>
#include <cudnn_frontend.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>

namespace fe = cudnn_frontend;
namespace cudnn_frontend {
void* cudnn_dlhandle = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_GLOBAL);
}

static constexpr int H = 8, S = 256, D = 64;

__global__ void fill(unsigned short* q, unsigned short* k, unsigned short* v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto bf = [](float f) { unsigned u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<unsigned short>(u >> 16); };
  if (i < H * D) q[i] = bf(0.05f * float((i * 7) % 23 - 11));
  if (i < H * S * D) {
    k[i] = bf(0.03f * float((i * 13) % 29 - 14));
    v[i] = bf(0.02f * float((i * 5) % 31 - 15));
  }
}

__global__ void fold(const unsigned short* o, float* sum) {
  if (blockIdx.x || threadIdx.x) return;
  float s = 0.f;
  for (int i = 0; i < H * D; ++i) s += __uint_as_float(static_cast<unsigned>(o[i]) << 16) * float(1 + (i % 7));
  *sum = s;
}

int main() {
  unsigned short *q, *k, *v, *o;
  float* sum;
  cudaMalloc(&q, H * D * 2);
  cudaMalloc(&k, H * S * D * 2);
  cudaMalloc(&v, H * S * D * 2);
  cudaMalloc(&o, H * D * 2);
  cudaMalloc(&sum, 4);
  fill<<<(H * S * D + 255) / 256, 256>>>(q, k, v);
  using CreateFn = cudnnStatus_t (*)(cudnnHandle_t*);
  auto create = reinterpret_cast<CreateFn>(dlsym(cudnn_frontend::cudnn_dlhandle, "cudnnCreate"));
  cudnnHandle_t h;
  if (!create || create(&h) != CUDNN_STATUS_SUCCESS) { std::printf("FAIL cudnnCreate\n"); return 1; }
  fe::graph::Graph g;
  g.set_io_data_type(fe::DataType_t::BFLOAT16).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
  auto t = [&](int64_t uid, const char* n, std::vector<int64_t> dim, std::vector<int64_t> str) {
    return g.tensor(fe::graph::Tensor_attributes().set_name(n).set_uid(uid).set_dim(dim).set_stride(str));
  };
  auto tq = t(1, "Q", {1, H, 1, D}, {H * D, D, D, 1});
  auto tk = t(2, "K", {1, H, S, D}, {H * S * D, S * D, D, 1});
  auto tv = t(3, "V", {1, H, S, D}, {H * S * D, S * D, D, 1});
  auto opt = fe::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(false).set_attn_scale(1.0f / std::sqrt(float(D)));
  auto [to, stats] = g.sdpa(tq, tk, tv, opt);
  (void)stats;
  to->set_output(true).set_uid(4).set_dim({1, H, 1, D}).set_stride({H * D, D, D, 1});
  auto st = g.validate();
  if (st.is_good()) st = g.build_operation_graph(h);
  if (st.is_good()) st = g.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
  if (st.is_good()) st = g.check_support();
  if (st.is_good()) st = g.build_plans();
  if (!st.is_good()) { std::printf("FAIL plan %s\n", st.get_message().c_str()); return 1; }
  std::unordered_map<int64_t, void*> pack{{1, q}, {2, k}, {3, v}, {4, o}};
  if (!g.execute(h, pack, nullptr).is_good()) { std::printf("FAIL execute\n"); return 1; }
  fold<<<1, 1>>>(o, sum);
  float hs = 0;
  cudaMemcpy(&hs, sum, 4, cudaMemcpyDeviceToHost);
  std::printf("sum=%.6e\n", hs);
  return 0;
}
