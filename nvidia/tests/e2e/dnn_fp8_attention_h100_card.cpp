// cuDNN's per-tensor FP8 attention (CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR, E4M3 in and out) on the h100 profile, held to the bytes an H100 SXM5
// recorded (nvidia/tests/data/card/h100/, 2026-12-16 and 2026-12-17): the probe's 13 fixed configurations (logs/fp8attn/*.bin; Q, K and V are the probe's
// own pattern, dnn_fp8_attention_probe.cu) and 36 random-input configurations (probes/fp8attn_sweep.txt.gz; the dump holds Q, K, V and O). 17,408 bytes.
//
// The card's formula (tools/tcpapers/fp8_attention_fit.py --check, `model_tc`): S = Q K^T and O = P8 V are both the H100's wgmma e4m3 tensor-core sum
// (numerics.tensor_sum_wgmma_fp8: chunks of 32 products, terms aligned to the largest exponent, 13 fraction bits kept, cut toward zero), and P is not
// normalised before it is quantised: P8 = E4M3(exp(S - rowmax) scale_S), O8 = E4M3(scale_O descale_S descale_V (P8 V) / rowsum(exp(S - rowmax))).
// Every byte must match. A profile that does not name the rule (the b200 here, whose scale_S = 100 configuration is not reproduced) keeps the exact
// sum and the normalised P; `dnn_fp8_attention_h100_card other` runs the program on it and holds it to that: the output is not the h100's bytes.
//
// Host-only, no framework: compiled by run_lib_check.sh with -lcudnn. Data: $VGPU_E2E_DATA/card/h100/.
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fails = 0;
static cudnnHandle_t H;
using Desc = cudnnBackendDescriptor_t;
static Desc make(cudnnBackendDescriptorType_t t) {
  Desc d = nullptr;
  cudnnBackendCreateDescriptor(t, &d);
  return d;
}
static void set(Desc d, cudnnBackendAttributeName_t n, cudnnBackendAttributeType_t t, int64_t c, const void* v) { cudnnBackendSetAttribute(d, n, t, c, v); }
static void set_desc(Desc d, cudnnBackendAttributeName_t n, Desc v) { set(d, n, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &v); }

static Desc tensor(int64_t uid, const std::vector<int64_t>& dims, cudnnDataType_t t) {
  Desc d = make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
  std::vector<int64_t> strides(dims.size(), 1);
  for (size_t i = dims.size() - 1; i-- > 0;) strides[i] = strides[i + 1] * dims[i + 1];
  const int64_t align = 16;
  const bool v = false;
  set(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &t);
  set(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, (int64_t)dims.size(), dims.data());
  set(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, (int64_t)strides.size(), strides.data());
  set(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
  set(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &align);
  set(d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &v);
  cudnnBackendFinalize(d);
  return d;
}

// Plans and runs one operation; true when it ran.
static bool run(Desc op, const std::vector<int64_t>& uids, const std::vector<void*>& ptrs) {
  Desc graph = make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &H);
  set_desc(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, op);
  bool ok = false;
  if (cudnnBackendFinalize(graph) == CUDNN_STATUS_SUCCESS) {
    for (cudnnBackendHeurMode_t hm : {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK}) {
      Desc heur = make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
      set_desc(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
      set(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &hm);
      if (cudnnBackendFinalize(heur) != CUDNN_STATUS_SUCCESS) { cudnnBackendDestroyDescriptor(heur); continue; }
      int64_t n = 0;
      cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &n, nullptr);
      std::vector<Desc> cfgs((size_t)n);
      for (auto& c : cfgs) c = make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
      if (n) cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, n, &n, cfgs.data());
      for (int64_t i = 0; i < n && !ok; ++i) {
        Desc plan = make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
        set(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &H);
        set_desc(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, cfgs[i]);
        if (cudnnBackendFinalize(plan) == CUDNN_STATUS_SUCCESS) {
          int64_t ws = 0, one = 1;
          cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &one, &ws);
          void* work = nullptr;
          if (ws > 0) cudaMalloc(&work, (size_t)ws);
          Desc pack = make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
          set(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, (int64_t)ptrs.size(), ptrs.data());
          set(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, (int64_t)uids.size(), uids.data());
          set(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &work);
          cudnnBackendFinalize(pack);
          ok = cudnnBackendExecute(H, plan, pack) == CUDNN_STATUS_SUCCESS;
          cudaDeviceSynchronize();
          cudnnBackendDestroyDescriptor(pack);
          if (work) cudaFree(work);
        }
        cudnnBackendDestroyDescriptor(plan);
      }
      for (auto& c : cfgs) cudnnBackendDestroyDescriptor(c);
      cudnnBackendDestroyDescriptor(heur);
      if (ok) break;
    }
  }
  cudnnBackendDestroyDescriptor(graph);
  return ok;
}

// ---- E4M3 (bias 7, 0x7f = NaN, max 448): the value of a code, and the code of a value that is exactly one ----
static double e4m3_value(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  if ((b & 0x7f) == 0x7f) return NAN;
  const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
  return b & 0x80 ? -v : v;
}
static uint8_t e4m3_code(double x) {
  for (int b = 0; b < 256; ++b)
    if (e4m3_value((uint8_t)b) == x) return (uint8_t)b;
  return 0;
}

struct Cfg {
  std::string name;
  int H = 2, Sq = 8, Skv = 8, D = 16;
  float dq = 1, dk = 1, dv = 1, ds = 1, ss = 1, so = 1, attn = 1;
  std::vector<uint8_t> Q, K, V, O;
};

// Runs one configuration; returns the number of O8 bytes that differ from the card's (-1: it did not run).
static long run_cfg(const Cfg& c) {
  const size_t nq = (size_t)c.H * c.Sq * c.D, nk = (size_t)c.H * c.Skv * c.D;
  const std::vector<int64_t> qd = {1, c.H, c.Sq, c.D}, kd = {1, c.H, c.Skv, c.D}, one = {1, 1, 1, 1};
  Desc q = tensor(1, qd, CUDNN_DATA_FP8_E4M3), k = tensor(2, kd, CUDNN_DATA_FP8_E4M3), v = tensor(3, kd, CUDNN_DATA_FP8_E4M3),
       o = tensor(4, qd, CUDNN_DATA_FP8_E4M3), sc = tensor(5, one, CUDNN_DATA_FLOAT), dqt = tensor(6, one, CUDNN_DATA_FLOAT),
       dkt = tensor(7, one, CUDNN_DATA_FLOAT), dvt = tensor(8, one, CUDNN_DATA_FLOAT), dst = tensor(9, one, CUDNN_DATA_FLOAT),
       sst = tensor(10, one, CUDNN_DATA_FLOAT), sot = tensor(11, one, CUDNN_DATA_FLOAT), as = tensor(12, one, CUDNN_DATA_FLOAT),
       ao = tensor(13, one, CUDNN_DATA_FLOAT);
  Desc op = make(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, q);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, k);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, v);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, o);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, sc);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC, dqt);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC, dkt);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC, dvt);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_SDESC, dst);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC, sst);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC, sot);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_SDESC, as);
  set_desc(op, CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC, ao);
  long diff = -1;
  if (cudnnBackendFinalize(op) == CUDNN_STATUS_SUCCESS) {
    const float f[7] = {c.attn, c.dq, c.dk, c.dv, c.ds, c.ss, c.so};
    void* p[13] = {};
    cudaMalloc(&p[0], nq), cudaMalloc(&p[1], nk), cudaMalloc(&p[2], nk), cudaMalloc(&p[3], nq);
    for (int i = 0; i < 7; ++i) cudaMalloc(&p[4 + i], 4);
    cudaMalloc(&p[11], 4), cudaMalloc(&p[12], 4);
    cudaMemcpy(p[0], c.Q.data(), nq, cudaMemcpyHostToDevice);
    cudaMemcpy(p[1], c.K.data(), nk, cudaMemcpyHostToDevice);
    cudaMemcpy(p[2], c.V.data(), nk, cudaMemcpyHostToDevice);
    cudaMemset(p[3], 0x55, nq);
    for (int i = 0; i < 7; ++i) cudaMemcpy(p[4 + i], &f[i], 4, cudaMemcpyHostToDevice);
    cudaMemset(p[11], 0, 4), cudaMemset(p[12], 0, 4);
    if (run(op, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, std::vector<void*>(p, p + 13))) {
      std::vector<uint8_t> got(nq);
      cudaMemcpy(got.data(), p[3], nq, cudaMemcpyDeviceToHost);
      diff = 0;
      for (size_t i = 0; i < nq; ++i) diff += got[i] != c.O[i];
    }
    for (void* d : p) cudaFree(d);
  }
  for (Desc d : {q, k, v, o, sc, dqt, dkt, dvt, dst, sst, sot, as, ao, op}) cudnnBackendDestroyDescriptor(d);
  return diff;
}

static std::vector<uint8_t> unhex(const std::string& s) {
  std::vector<uint8_t> v;
  for (size_t i = 0; i + 1 < s.size(); i += 2) v.push_back((uint8_t)std::strtoul(s.substr(i, 2).c_str(), nullptr, 16));
  return v;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const bool other = argc > 1 && std::strcmp(argv[1], "other") == 0;
  const char* data = std::getenv("VGPU_E2E_DATA");
  if (!data) { std::printf("SKIP: VGPU_E2E_DATA is not set\n"); return 0; }
  if (cudnnCreate(&H) != CUDNN_STATUS_SUCCESS) { std::printf("FAIL cudnnCreate\n"); return 1; }
  const std::string root = std::string(data) + "/card/h100/";
  std::vector<Cfg> cfgs;

  // The 13 fixed configurations: the probe's pattern for Q, K and V, the card's O8 in logs/fp8attn/fp8attn_<name>.bin.
  struct Fixed { const char* name; float dq, dk, dv, ds, ss, so, attn; bool zero_q, v_const; };
  const Fixed fixed[] = {
      {"documented_test", 0.5f, 0.25f, 2.0f, 1.0f / 256, 256.0f, 4.0f, 0.25f, false, false},
      {"scale_O_1", 0.5f, 0.25f, 2.0f, 1.0f / 256, 256.0f, 1.0f, 0.25f, false, false},
      {"scale_O_16", 0.5f, 0.25f, 2.0f, 1.0f / 256, 256.0f, 16.0f, 0.25f, false, false},
      {"scale_S_16", 0.5f, 0.25f, 2.0f, 1.0f / 16, 16.0f, 4.0f, 0.25f, false, false},
      {"scale_S_100", 0.5f, 0.25f, 2.0f, 0.01f, 100.0f, 4.0f, 0.25f, false, false},
      {"scale_O_3", 0.5f, 0.25f, 2.0f, 1.0f / 256, 256.0f, 3.0f, 0.25f, false, false},
      {"descale_V_1", 0.5f, 0.25f, 1.0f, 1.0f / 256, 256.0f, 4.0f, 0.25f, false, false},
      {"unit_scales", 1, 1, 1, 1, 1, 1, 1, false, false},
      {"uniform_dv1_so1", 1, 1, 1, 1.0f / 256, 256.0f, 1.0f, 0.25f, true, true},
      {"uniform_dv2_so1", 1, 1, 2, 1.0f / 256, 256.0f, 1.0f, 0.25f, true, true},
      {"uniform_dv1_so4", 1, 1, 1, 1.0f / 256, 256.0f, 4.0f, 0.25f, true, true},
      {"uniform_dv2_so4", 1, 1, 2, 1.0f / 256, 256.0f, 4.0f, 0.25f, true, true},
      {"uniform_dv1_so2_ss1", 1, 1, 1, 1.0f, 1.0f, 2.0f, 0.25f, true, true},
  };
  const double vals[8] = {1, -1, 0.5, -0.5, 2, -2, 0.25, 3};
  for (const Fixed& f : fixed) {
    Cfg c;
    c.name = f.name, c.dq = f.dq, c.dk = f.dk, c.dv = f.dv, c.ds = f.ds, c.ss = f.ss, c.so = f.so, c.attn = f.attn;
    const size_t n = (size_t)c.H * c.Sq * c.D;
    auto gen = [&](int salt) {
      std::vector<uint8_t> v(n);
      for (size_t i = 0; i < n; ++i) v[i] = e4m3_code(vals[(i * 7 + salt * 3 + i / 5) % 8]);
      return v;
    };
    c.Q = gen(1), c.K = gen(2), c.V = gen(3);
    if (f.zero_q) std::fill(c.Q.begin(), c.Q.end(), (uint8_t)0);
    if (f.v_const)
      for (int h = 0; h < c.H; ++h)
        for (int j = 0; j < c.Skv; ++j)
          for (int d = 0; d < c.D; ++d) c.V[(size_t)(h * c.Skv + j) * c.D + d] = e4m3_code(vals[(d + 3 * h) % 8]);
    const std::string path = root + "logs/fp8attn/fp8attn_" + f.name + ".bin";
    if (std::FILE* fp = std::fopen(path.c_str(), "rb")) {
      c.O.resize(n);
      if (std::fread(c.O.data(), 1, n, fp) != n) c.O.clear();
      std::fclose(fp);
    }
    if (c.O.size() != n) { std::printf("FAIL cannot read %s\n", path.c_str()); ++fails; continue; }
    cfgs.push_back(std::move(c));
  }

  // The 36 random-input configurations.
  {
    const std::string path = root + "probes/fp8attn_sweep.txt.gz";
    std::FILE* fp = popen(("gzip -dc '" + path + "'").c_str(), "r");
    if (!fp) { std::printf("FAIL cannot open %s\n", path.c_str()); return 1; }
    std::vector<char> buf(1 << 20);
    Cfg cur;
    bool have = false;
    auto flush = [&] {
      if (have && !cur.O.empty()) cfgs.push_back(cur);
      cur = Cfg();
    };
    while (std::fgets(buf.data(), (int)buf.size(), fp)) {
      const char* l = buf.data();
      char a[64];
      double x[8];
      int i0, i1, i2, i3;
      if (std::sscanf(l, "name %63s", a) == 1) { flush(); cur.name = a, have = true; }
      else if (std::sscanf(l, "B %*d H %d Sq %d Skv %d D %d", &i0, &i1, &i2, &i3) == 4) cur.H = i0, cur.Sq = i1, cur.Skv = i2, cur.D = i3;
      else if (std::sscanf(l, "dq %lf dk %lf dv %lf ds %lf scale_s %lf scale_o %lf attn %lf", &x[0], &x[1], &x[2], &x[3], &x[4], &x[5], &x[6]) == 7)
        cur.dq = (float)x[0], cur.dk = (float)x[1], cur.dv = (float)x[2], cur.ds = (float)x[3], cur.ss = (float)x[4], cur.so = (float)x[5], cur.attn = (float)x[6];
      else if (l[0] && std::strchr("QKVO", l[0]) && l[1] == ' ') {   // a tensor: its tag, then its bytes as hex
        std::string hex(l + 2);
        while (!hex.empty() && (hex.back() == '\n' || hex.back() == '\r')) hex.pop_back();
        (l[0] == 'Q' ? cur.Q : l[0] == 'K' ? cur.K : l[0] == 'V' ? cur.V : cur.O) = unhex(hex);
      }
    }
    flush();
    pclose(fp);
  }
  if (cfgs.size() != 49) { std::printf("FAIL %zu configurations read, 49 expected\n", cfgs.size()); ++fails; }

  long total = 0, bad = 0;
  int exact = 0;
  for (const Cfg& c : cfgs) {
    const long d = run_cfg(c);
    total += (long)c.O.size();
    if (d < 0) { std::printf("FAIL %s did not run\n", c.name.c_str()); ++fails; bad += (long)c.O.size(); continue; }
    bad += d;
    exact += d == 0;
    if (d && !other) { std::printf("FAIL %s: %ld of %zu bytes differ from the H100's\n", c.name.c_str(), d, c.O.size()); ++fails; }
  }
  std::printf("%d of %zu configurations exact, %ld of %ld bytes differ from the H100's\n", exact, cfgs.size(), bad, total);
  if (other && bad == 0) { std::printf("FAIL a profile without the wgmma rule gave every one of the H100's bytes\n"); ++fails; }
  cudnnDestroy(H);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
