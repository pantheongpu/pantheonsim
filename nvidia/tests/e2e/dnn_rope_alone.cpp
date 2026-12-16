// A rotary embedding alone in a cuDNN graph (forward, and backward): the engine search on the profile's card.
//
// An RTX 3060 (sm_86) finds no engine for either ("No valid engine configs", dnn_frontend_ops.cpp holds that); an H100 (cc 9.0) PLANS both: the graphs
// went through validate, build_operation_graph, create_execution_plans, check_support and build_plans with code 0 (nvidia/tests/data/card/h100/
// logs/native/cudnn-dnn_frontend_ops.txt.gz, 2026-12-15). The simulator takes that from the profile (numerics.cudnn_rope_alone), so this program is run
// on nvidia/h100 and checks the plan, and on any other device (compute capability below 9) checks the refusal. It runs nothing: the card's data
// is the plan, not an output.
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>
#include <cuda_runtime.h>

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace fe = cudnn_frontend;
namespace cudnn_frontend {
void* cudnn_dlhandle = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_GLOBAL);
}

static int fails = 0;
static void expect(const std::string& what, bool ok) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  fails += !ok;
}

// Does the graph plan, and if not at which stage and with what?
static bool plans(fe::graph::Graph& g, cudnnHandle_t h, std::string* why) {
  auto bad = [&](const char* at, const fe::error_t& st) { *why = std::string(at) + ": " + st.get_message().substr(0, 100); return false; };
  fe::error_t st = g.validate();
  if (!st.is_good()) return bad("validate", st);
  st = g.build_operation_graph(h);
  if (!st.is_good()) return bad("build_operation_graph", st);
  st = g.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
  if (!st.is_good()) return bad("create_execution_plans", st);
  st = g.check_support();
  if (!st.is_good()) return bad("check_support", st);
  st = g.build_plans();
  if (!st.is_good()) return bad("build_plans", st);
  return true;
}

int main() {
  cudnnHandle_t h;
  if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) {
    std::printf("SKIP: cudnnCreate failed\n");
    return 0;
  }
  int cc_major = 0;
  cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
  const bool hopper = cc_major >= 9;
  const int64_t B = 1, H = 2, S = 16, D = 64;
  const std::vector<int64_t> st{H * S * D, S * D, D, 1};
  const fe::DataType_t bf = fe::DataType_t::BFLOAT16, fl = fe::DataType_t::FLOAT;
  using TA = fe::graph::Tensor_attributes;
  for (int backward = 0; backward < 2; ++backward) {
    fe::graph::Graph g;
    g.set_intermediate_data_type(fl).set_compute_data_type(fl);
    auto x = g.tensor(TA().set_name("x").set_dim({B, H, S, D}).set_stride(st).set_data_type(bf).set_uid(1));
    auto f = g.tensor(TA().set_name("freqs").set_dim({S, 1, 1, D}).set_stride({D, D, D, 1}).set_data_type(fl).set_uid(2));
    auto y = backward ? g.rope_backward(x, f, fe::graph::RoPE_backward_attributes().set_name("rope_bwd"))
                      : g.rope(x, f, fe::graph::RoPE_attributes().set_name("rope"));
    y->set_output(true).set_data_type(bf).set_dim({B, H, S, D}).set_stride(st).set_uid(3);
    std::string why;
    const bool ok = plans(g, h, &why);
    const std::string what = std::string(backward ? "rotary embedding backward alone" : "rotary embedding alone") + (hopper ? ": planned (cc 9.0, the H100 card's)" : ": no engine (below cc 9)");
    if (ok != hopper) std::printf("     %s\n", ok ? "planned" : why.c_str());
    expect(what, ok == hopper);
  }
  cudnnDestroy(h);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
