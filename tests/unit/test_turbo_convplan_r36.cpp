// Round 36 part N6 (docs/convplan-r36.md, patch 0178): VGPU_HOST_GPU_CONVPLAN (vgpu/host_gpu_r36_convplan.hpp) without the card: the switch, the tensors' numbering and
// the graph's key (what may make two graphs one, and what must not), the TF32 note, and that the call's shape key does not carry the configuration.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
r36cp::NodeAttr ints(int name, std::vector<int64_t> v) {
  r36cp::NodeAttr a;
  a.name = name, a.type = 3, a.count = static_cast<int64_t>(v.size());
  a.bytes.resize(v.size() * 8);
  std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
  return a;
}
r36cp::Node tensor(int64_t uid, std::vector<int64_t> strides, int64_t align = 32) {
  r36cp::Node t;
  t.type = 17;
  t.attrs = {ints(900, {align}), ints(902, {96, 1, 7, 7}), ints(903, std::move(strides)), ints(906, {uid})};
  return t;
}
r36cp::Node graph(int lib2_op, int64_t uid0, std::vector<int64_t> w_strides, int64_t align = 32) {
  const r36tr::ConvOp o = r36tr::conv_op(lib2_op);
  r36cp::Node op;
  op.type = o.type;
  for (int k = 0; k < 3; ++k) {
    r36cp::NodeAttr a;
    a.name = o.t[k], a.type = 15, a.count = 1;
    a.kids = {tensor(uid0 + 7 * k, k == 1 ? w_strides : std::vector<int64_t>{49, 49, 7, 1}, align)};
    op.attrs.push_back(a);
  }
  r36cp::NodeAttr ops;
  ops.name = 801, ops.type = 15, ops.count = 1;
  ops.kids = {op};
  r36cp::Node g;
  g.type = 15;
  g.attrs = {ops};
  return g;
}
std::string key(r36cp::Node g) {
  std::string s;
  VCHECK(r36cp::number_tensors(g));
  r36cp::append(s, g);
  return s;
}
}  // namespace

VTEST(convplan_switch) {
  g_env.clear();
  VCHECK(r36cp::switch_with(env) == r28_default_on("VGPU_HOST_GPU_CONVPLAN"));
  g_env["VGPU_HOST_GPU_CONVPLAN"] = "1";
  VCHECK(r36cp::switch_with(env));
  for (const char* v : {"0", "", "10", "yes"}) {
    g_env["VGPU_HOST_GPU_CONVPLAN"] = v;
    VCHECK(!r36cp::switch_with(env));
  }
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r36cp::switch_with(env));
}

VTEST(convplan_graph_key) {
  const std::vector<int64_t> nchw{49, 49, 7, 1}, nhwc{49, 1, 7, 1};
  for (int op : {static_cast<int>(kL2ConvFwd), static_cast<int>(kL2ConvData), static_cast<int>(kL2ConvFilter)}) {
    VCHECK(key(graph(op, 10, nchw)) == key(graph(op, 500, nchw)));   // (the program's tensor ids are new ones every time)
    VCHECK(key(graph(op, 10, nchw)) != key(graph(op, 10, nhwc)));    // (one memory layout, two declarations: cuDNN ranks another engine first)
    VCHECK(key(graph(op, 10, nchw)) != key(graph(op, 10, nchw, 16)));
  }
  VCHECK(key(graph(kL2ConvFwd, 10, nchw)) != key(graph(kL2ConvData, 10, nchw)));
}

VTEST(convplan_tensor_numbers) {   // in LIBS2's order, whatever the attributes' order
  r36cp::Node g = graph(kL2ConvFilter, 40, {49, 49, 7, 1});
  VCHECK(r36cp::number_tensors(g));
  const r36tr::ConvOp o = r36tr::conv_op(kL2ConvFilter);
  for (int k = 0; k < 3; ++k) {
    const r36cp::NodeAttr* t = g.get(801)->kids[0].get(o.t[k]);
    int64_t id = 0;
    VCHECK(t && t->kids[0].get(906));
    std::memcpy(&id, t->kids[0].get(906)->bytes.data(), 8);
    VCHECK(id == k + 1);
  }
}

VTEST(convplan_not_one_convolution) {
  r36cp::Node g = graph(kL2ConvFwd, 1, {49, 49, 7, 1});
  r36cp::Node two = g;
  two.attrs[0].kids.push_back(two.attrs[0].kids[0]);
  VCHECK(!r36cp::number_tensors(two));
  r36cp::Node other = g;
  other.attrs[0].kids[0].type = 13;   // (another operation)
  VCHECK(!r36cp::number_tensors(other));
  r36cp::Node missing = g;
  missing.attrs[0].kids[0].attrs.pop_back();
  VCHECK(!r36cp::number_tensors(missing));
  r36cp::Node empty;
  VCHECK(!r36cp::number_tensors(empty));
}

VTEST(convplan_notes_and_call) {
  r36cp::Engine e;
  VCHECK(!e.tensor_core());
  e.num_notes = {4, 5};
  VCHECK(!e.tensor_core());
  e.num_notes = {2, 0};
  VCHECK(e.tensor_core());
  Lib2Call a;
  a.family = kL2Conv, a.op = kL2ConvFwd;
  Lib2Call b = a;
  b.card_cfg = 5;
  VCHECK(a.card_cfg == 0 && lib2_plan_key(a) == lib2_plan_key(b));   // (the older call's kept objects are the shape's, whichever configuration fell back to them)
}

VTEST_MAIN
