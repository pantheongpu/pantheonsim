// Round 36 part N6 (patch 0178, docs/convplan-r36.md): VGPU_HOST_GPU_CONVPLAN, the shim's side. A part of cudnn_backend.cpp, after make_engine. A heuristics query over a
// graph of one convolution is answered with the card's own engine configurations (vgpu/host_gpu_r36_convplan.hpp); what the program does with them (its TF32 and
// determinism filters, its benchmark) is its own code, as natively. R36Card (before Desc) names the card's configuration in an engine and in its configuration.

static uint32_t r28_dnn_elem(cudnnDataType_t t) {   // bytes an element, of the types LIBS2 gives the card (r28_dnn_type); 0: another
  return t == CUDNN_DATA_FLOAT ? 4 : t == CUDNN_DATA_DOUBLE ? 8 : t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16 ? 2 : 0;
}

// The descriptor as the runtime rebuilds it. False: it holds a pointer or an attribute type that is not plain data.
static bool r36_node(const Desc* d, vgpu::hostgpu::r36cp::Node* n, int depth = 0) {
  if (!d || depth > 4) return false;
  n->type = d->type;
  for (const auto& [name, a] : d->attrs) {
    vgpu::hostgpu::r36cp::NodeAttr x;
    x.name = name, x.type = a.type, x.count = a.count;
    if (a.type == CUDNN_TYPE_VOID_PTR) return false;
    if (a.type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
      for (int64_t i = 0; i < a.count; ++i) {
        x.kids.emplace_back();
        if (!r36_node(d->desc(name, static_cast<size_t>(i)), &x.kids.back(), depth + 1)) return false;
      }
      if (x.kids.empty()) return false;
    } else if (a.type != CUDNN_TYPE_HANDLE) {
      x.bytes = a.bytes;
    }
    n->attrs.push_back(std::move(x));
  }
  return true;
}

// The card's answer to a query of `heur`'s results: true with q filled. False: the simulator's own engines (nothing was changed).
static bool r36_query(const Desc* heur, const Desc* graph, int64_t requested, bool array, vgpu::hostgpu::r36cp::Query* q) {
  using namespace vgpu::hostgpu;
  if (!r36cp::process_on() || !r28_wanted(kL2Conv)) return false;
  for (const auto& [name, a] : heur->attrs)
    if (name != CUDNN_ATTR_ENGINEHEUR_MODE && name != CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH) return false;   // (another device's properties, an SM count)
  std::vector<Op> order;
  std::string why;
  if (!schedule(graph, &order, &why) || order.size() != 1) return false;
  const Op& op = order[0];
  if ((op.kind != Kind::ConvFwd && op.kind != Kind::ConvData && op.kind != Kind::ConvFilter) || !op.gap.empty() || op.in.size() != 2 || op.sub) return false;
  for (const GTensor* t : {&op.in[0], &op.in[1], &op.out})
    if (t->is_virtual || t->by_value || t->ragged || t->vdim >= 0 || t->int8x32_reordered || r28_dnn_elem(t->l.type) == 0) return false;
  if (!r36_node(graph, &q->graph) || !r36cp::number_tensors(q->graph)) return false;
  q->mode = static_cast<int>(heur->i64(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_HEUR_MODE_INSTANT));
  q->asked = array ? requested : 0;
  const vc::ConvGeom& G = op.geom;
  q->work = static_cast<double>(G.N) * static_cast<double>(G.K) * static_cast<double>(G.out[0] * G.out[1] * G.out[2]) * static_cast<double>(G.Cg) *
            static_cast<double>(G.flt[0] * G.flt[1] * G.flt[2]);
  q->in_bytes = static_cast<uint64_t>(op.in[0].l.count() + op.in[1].l.count()) * r28_dnn_elem(op.in[0].l.type);
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || vgpu_turbo_lib2_engines_v1(dev, q, 0) != r36cp::kGiven) return false;
  // (each is held once from here on, by r36_fill's R36Card or, when the program's array was not good, by r36_unused)
  for (r36cp::Engine& e : q->engines) e.id |= static_cast<int64_t>(dev + 1) << 48;   // (a configuration belongs to one device's runtime: R28Try::offer)
  return true;
}

// Configurations from the i-th on that no descriptor was filled from (patch 0190).
static void r36_unused(const vgpu::hostgpu::r36cp::Query& q, size_t i) {
  for (; i < q.engines.size(); ++i) {
    R36Card gone;
    gone.id = q.engines[i].id;
  }
}
// Fills the program's configuration descriptor from a configuration of the card's.
static void r36_fill(Desc* cfg, const Desc* graph, const vgpu::hostgpu::r36cp::Engine& e) {
  auto card = std::make_shared<R36Card>();
  card->id = e.id;
  card->tf32 = e.tensor_core();   // (the host path, should it compute the call: FP32 operands read as TF32)
  Desc* engine = make_engine(cfg, graph, e.index);
  engine->r36_card = card;
  if (!e.num_notes.empty()) engine->set(CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE, static_cast<int64_t>(e.num_notes.size()), e.num_notes.data());
  if (!e.beh_notes.empty()) engine->set(CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, static_cast<int64_t>(e.beh_notes.size()), e.beh_notes.data());
  cfg->set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
  std::vector<Desc*> knobs;
  for (const auto& [type, value] : e.knobs) {
    auto k = std::make_unique<Desc>();
    k->type = CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR;
    k->set(CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE, CUDNN_TYPE_KNOB_TYPE, 1, &type);
    k->set(CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE, CUDNN_TYPE_INT64, 1, &value);
    k->finalized = true;
    knobs.push_back(k.get());
    cfg->owned.push_back(std::move(k));
  }
  if (!knobs.empty()) cfg->set(CUDNN_ATTR_ENGINECFG_KNOB_CHOICES, CUDNN_TYPE_BACKEND_DESCRIPTOR, static_cast<int64_t>(knobs.size()), knobs.data());
  cfg->r36_card = std::move(card);
  cfg->finalized = true;
}

// A plan finalized from a configuration of the card's: cuDNN's own refusal (over 0), or 0.
static int r36_plan(const Desc* eng) {
  if (!eng->r36_card) return 0;
  const int r = vgpu_turbo_lib2_engines_v1(static_cast<int>(eng->r36_card->id >> 48) - 1, nullptr, eng->r36_card->id & ((1ll << 48) - 1));
  return r > 0 ? r : 0;
}
// The serialized form of a plan made from a configuration of the card's: the card's own. Empty: the simulator's.
static std::string r36_plan_json(const Desc* plan) {
  const Desc* cfg = plan->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
  const Desc* eng = cfg ? cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE) : nullptr;
  if (!eng || !eng->r36_card) return "";
  vgpu::hostgpu::r36cp::Query q;
  q.json_of = eng->r36_card->id & ((1ll << 48) - 1);
  return vgpu_turbo_lib2_engines_v1(static_cast<int>(eng->r36_card->id >> 48) - 1, &q, 0) == vgpu::hostgpu::r36cp::kGiven ? q.json : "";
}
// Whether the host path of a plan reads FP32 operands as TF32: the simulator's TF32 engine, or what the card's configuration notes.
static bool r36_engine_tf32(const Desc* eng) { return eng->r36_card ? eng->r36_card->tf32 : eng->i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, -1) == kTf32Engine; }
