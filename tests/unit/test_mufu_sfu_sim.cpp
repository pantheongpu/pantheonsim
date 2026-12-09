// The approximate-math model (include/vgpu/exec/mufu_model.hpp, fitted to an RTX 3060, sm_86) against a second card of a
// second architecture: the recorded outputs of an NVIDIA A100-SXM4-40GB (sm_80) published by Xie and Su, "SFU-Sim: Bit-Exact
// Reverse Engineering of NVIDIA MUFU and Validation of PTX Paths", arXiv:2611.13879 (2026), test/offline/a100_sm80.tsv of
// https://github.com/hzX40000000/SFU-Sim (MIT), reduced to nvidia/tests/data/mufu/sfu-sim.a100.vectors.txt by
// tools/numerics/sfu_sim_import.py. Provenance: documented (a third party's measurement), not measured by this project.
//
// Also the rules the paper gives in its Table IV and Section IV (docs/numerics/sfu-sim-paper.md says which of them we had, which are
// new, and which are only a different description of the same bits). Each check below names the paper's statement it holds.
//
// No framework: a failure prints the line and the exit status is 1.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "vgpu/exec/mufu_model.hpp"

using namespace vgpu;

namespace {

int failures = 0;
void fail(const std::string& what, uint64_t in, uint64_t want, uint64_t got) {
  if (++failures <= 40)
    std::printf("FAIL %s: operand %llx, A100 %llx, model %llx\n", what.c_str(), static_cast<unsigned long long>(in),
                static_cast<unsigned long long>(want), static_cast<unsigned long long>(got));
}
void expect(const std::string& what, uint64_t in, uint64_t want, uint64_t got) {
  if (want != got) fail(what, in, want, got);
}

// FMUL.RZ.FTZ of x by the float nearest 1/(2 pi), 0x3e22f983 (paper Section III-B1: the one operation around MUFU.SIN/COS on
// sin.approx.ftz.f32; the docs of this repository read the same constant from the RTX 3060's SASS). A zero or subnormal operand
// is a zero of its sign, a subnormal result is flushed, the product is cut toward zero.
uint32_t prescale(uint32_t x) {
  const uint32_t sign = x & 0x80000000u, e = (x >> 23) & 0xffu;
  if (e == 0xff) return x;
  if (e == 0) return sign;
  const uint64_t prod = static_cast<uint64_t>(0x800000u | (x & 0x7fffffu)) * (0x800000u | (0x3e22f983u & 0x7fffffu));   // 2^46 .. 2^48
  const int64_t ec = (0x3e22f983u >> 23) & 0xff;
  const bool hi = (prod >> 47) != 0;
  const int64_t ef = static_cast<int64_t>(e) + ec - 127 + (hi ? 1 : 0);
  const uint32_t mant = static_cast<uint32_t>(prod >> (hi ? 24 : 23)) & 0x7fffffu;
  if (ef <= 0) return sign;
  if (ef >= 255) return sign | 0x7f800000u;
  return sign | (static_cast<uint32_t>(ef) << 23) | mant;
}

uint64_t fnv_words(const std::vector<uint32_t>& v) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint32_t x : v) h = (h ^ x) * 0x100000001b3ull;
  return h;
}

struct File {
  std::map<std::string, std::vector<std::pair<uint64_t, uint64_t>>> rows;
  std::map<std::string, uint64_t> hashes;
};
File load() {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/nvidia/tests/data/mufu/sfu-sim.a100.vectors.txt";
  std::ifstream in(path);
  if (!in) { std::printf("FAIL cannot read %s\n", path.c_str()); std::exit(1); }
  File f;
  std::string cur, hash_of;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    if (line.compare(0, 7, "= hash ") == 0) { hash_of = line.substr(7); cur.clear(); continue; }
    if (line[0] == '=') { cur = line.substr(2); hash_of.clear(); continue; }
    std::istringstream ss(line);
    std::string a, b;
    ss >> a >> b;
    if (!hash_of.empty()) { f.hashes[hash_of] = std::stoull(a, nullptr, 16); continue; }
    if (cur.empty() || b.empty()) { std::printf("FAIL malformed line: %s\n", line.c_str()); std::exit(1); }
    f.rows[cur].emplace_back(std::stoull(a, nullptr, 16), std::stoull(b, nullptr, 16));
  }
  return f;
}

}  // namespace

int main() {
  const File f = load();

  // 1. The A100's recorded outputs. Eight single-precision paths: one MUFU (the sin/cos ones behind the FMUL.RZ above), 40 operands each.
  const struct { const char* path; unsigned op; bool pre; } k32[] = {
      {"ex2.approx.ftz.f32", mufu::OpEx2, false}, {"lg2.approx.ftz.f32", mufu::OpLg2, false}, {"rcp.approx.ftz.f32", mufu::OpRcp, false},
      {"rsqrt.approx.ftz.f32", mufu::OpRsq, false}, {"sqrt.approx.ftz.f32", mufu::OpSqrt, false}, {"tanh.approx.f32", mufu::OpTanh, false},
      {"sin.approx.ftz.f32", mufu::OpSin, true}, {"cos.approx.ftz.f32", mufu::OpCos, true}};
  size_t checked = 0;
  for (const auto& k : k32) {
    const auto it = f.rows.find(k.path);
    if (it == f.rows.end() || it->second.size() != 40) { std::printf("FAIL %s: section missing or not 40 rows\n", k.path); return 1; }
    for (const auto& [in, out] : it->second) {
      const uint32_t x = static_cast<uint32_t>(in);
      expect(k.path, in, out, mufu::eval(k.op, k.pre ? prescale(x) : x));
      ++checked;
    }
  }
  // Two double-precision paths: the upper word goes in, the upper word comes out, the lower word of the result is zero (paper Table I).
  const struct { const char* path; unsigned op; } k64[] = {{"rcp.approx.ftz.f64", mufu::OpRcp64h}, {"rsqrt.approx.ftz.f64", mufu::OpRsq64h}};
  for (const auto& k : k64) {
    const auto it = f.rows.find(k.path);
    if (it == f.rows.end() || it->second.size() != 19) { std::printf("FAIL %s: section missing or not 19 rows\n", k.path); return 1; }
    for (const auto& [in, out] : it->second) {
      expect(k.path, in, out, static_cast<uint64_t>(mufu::eval(k.op, static_cast<uint32_t>(in >> 32))) << 32);
      ++checked;
    }
  }
  // Two half paths: every 16th pattern, and the hash of all 65,536.
  const struct { const char* path; unsigned op; } kh[] = {{"ex2.approx.f16", mufu::OpEx2}, {"tanh.approx.f16", mufu::OpTanh}};
  for (const auto& k : kh) {
    const auto it = f.rows.find(k.path);
    if (it == f.rows.end() || it->second.size() != 4096) { std::printf("FAIL %s: section missing or not 4096 rows\n", k.path); return 1; }
    for (const auto& [in, out] : it->second) {
      expect(k.path, in, out, mufu::eval_f16(k.op, static_cast<uint32_t>(in)));
      ++checked;
    }
    std::vector<uint32_t> all(65536);
    for (uint32_t h = 0; h < 65536; ++h) all[h] = mufu::eval_f16(k.op, h);
    const auto hs = f.hashes.find(k.path);
    if (hs == f.hashes.end()) { std::printf("FAIL %s: no hash\n", k.path); return 1; }
    expect(std::string(k.path) + " hash of all 65536", 0, hs->second, fnv_words(all));
  }

  // 2. The paper's statements (Table IV, Section III-C), as bits. All of them hold on the A100 rows above or on the RTX 3060's.
  // "Every FP32 NaN output is the fixed encoding 0x7fffffff, and the input payload is not kept."
  for (unsigned op : {mufu::OpEx2, mufu::OpLg2, mufu::OpRcp, mufu::OpRsq, mufu::OpSqrt, mufu::OpTanh, mufu::OpSin, mufu::OpCos})
    for (uint32_t nan : {0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xffa5a5a5u, 0x7fffffffu})
      expect("NaN in, 0x7fffffff out, op " + std::to_string(op), nan, 0x7fffffffu, mufu::eval(op, nan));
  // "A narrow-format NaN returns 0x7fff" (FP16 and BF16).
  for (unsigned op : {mufu::OpEx2, mufu::OpTanh}) {
    expect("f16 NaN", 0x7e00, 0x7fff, mufu::eval_f16(op, 0x7e00));
    expect("f16 NaN, negative", 0xfe01, 0x7fff, mufu::eval_f16(op, 0xfe01));
    expect("bf16 NaN", 0x7fc0, 0x7fff, mufu::eval_bf16(op, 0x7fc0));
    expect("bf16 NaN, negative", 0xffc1, 0x7fff, mufu::eval_bf16(op, 0xffc1));
  }
  // "EX2: x >= 128 -> +inf; x <= -128 -> +0; zero/subnormal -> 1."
  expect("ex2 128", 0x43000000, 0x7f800000, mufu::ex2(0x43000000));
  expect("ex2 -128", 0xc3000000, 0x00000000, mufu::ex2(0xc3000000));
  expect("ex2 3.4e38", 0x7f7fffff, 0x7f800000, mufu::ex2(0x7f7fffff));
  expect("ex2 -3.4e38", 0xff7fffff, 0x00000000, mufu::ex2(0xff7fffff));
  expect("ex2 subnormal", 0x00000001, 0x3f800000, mufu::ex2(0x00000001));
  expect("ex2 -subnormal", 0x807fffff, 0x3f800000, mufu::ex2(0x807fffff));
  // "RCP: +-inf -> +-0; zero/subnormal -> +-inf."
  expect("rcp +inf", 0x7f800000, 0x00000000, mufu::rcp(0x7f800000));
  expect("rcp -inf", 0xff800000, 0x80000000, mufu::rcp(0xff800000));
  expect("rcp -subnormal", 0x80000001, 0xff800000, mufu::rcp(0x80000001));
  // "RSQ: NaN/-inf/negative normal -> NaN; +inf -> +0; zero/subnormal -> +-inf."
  expect("rsq -inf", 0xff800000, 0x7fffffff, mufu::rsq(0xff800000));
  expect("rsq -1", 0xbf800000, 0x7fffffff, mufu::rsq(0xbf800000));
  expect("rsq +inf", 0x7f800000, 0x00000000, mufu::rsq(0x7f800000));
  expect("rsq -0", 0x80000000, 0xff800000, mufu::rsq(0x80000000));
  // "SQRT: +inf -> +inf; zero/subnormal -> +-0; negative normal and -inf -> NaN."
  expect("sqrt +inf", 0x7f800000, 0x7f800000, mufu::sqrt(0x7f800000));
  expect("sqrt -subnormal", 0x80000001, 0x80000000, mufu::sqrt(0x80000001));
  expect("sqrt -inf", 0xff800000, 0x7fffffff, mufu::sqrt(0xff800000));
  // "LG2: zero/subnormal -> -inf; 1 -> +0; +inf -> +inf; NaN/-inf/negative normal -> NaN."
  expect("lg2 subnormal", 0x00000001, 0xff800000, mufu::lg2(0x00000001));
  expect("lg2 1", 0x3f800000, 0x00000000, mufu::lg2(0x3f800000));
  expect("lg2 +inf", 0x7f800000, 0x7f800000, mufu::lg2(0x7f800000));
  expect("lg2 -inf", 0xff800000, 0x7fffffff, mufu::lg2(0xff800000));
  // "TANH: |x| <= 2^-8 -> x; |x| >= 8 -> +-1" (on the card the value at 2^-8 is 2^-8 too: tanh(2^-8) is below it by far less than a unit).
  expect("tanh 2^-8", 0x3b800000, 0x3b800000, mufu::tanh(0x3b800000));
  expect("tanh -2^-8", 0xbb800000, 0xbb800000, mufu::tanh(0xbb800000));
  expect("tanh subnormal", 0x00000001, 0x00000001, mufu::tanh(0x00000001));
  expect("tanh 8", 0x41000000, 0x3f800000, mufu::tanh(0x41000000));
  expect("tanh -8", 0xc1000000, 0xbf800000, mufu::tanh(0xc1000000));
  expect("tanh +inf", 0x7f800000, 0x3f800000, mufu::tanh(0x7f800000));
  // "SIN/COS: NaN/+-inf -> NaN; zero/subnormal: SIN -> +-0, COS -> 1." (the bare instruction, the argument in turns)
  expect("sin +inf", 0x7f800000, 0x7fffffff, mufu::eval(mufu::OpSin, 0x7f800000));
  expect("cos -inf", 0xff800000, 0x7fffffff, mufu::eval(mufu::OpCos, 0xff800000));
  expect("sin -0", 0x80000000, 0x80000000, mufu::eval(mufu::OpSin, 0x80000000));
  expect("sin subnormal", 0x00000001, 0x00000000, mufu::eval(mufu::OpSin, 0x00000001));
  expect("cos subnormal", 0x80000001, 0x3f800000, mufu::eval(mufu::OpCos, 0x80000001));
  // "RCP64H/RSQ64H pad the high 20 mantissa bits with three zeros and run the FP32 model, keep the top 20 mantissa bits of its output":
  // the double 3.0 is 0x4008000000000000; its reciprocal's upper word is the float model's 1/3 with the low three bits dropped.
  expect("rcp64h(3.0), upper word", 0x40080000, 0x3fd55555, mufu::rcp64h(0x40080000));
  expect("rcp64h, as the float unit", 0x40080000, (mufu::rcp(0x40400000u) & 0x7fffffu) >> 3, mufu::rcp64h(0x40080000) & 0xfffffu);

  std::printf("%s: %zu A100 rows, 2 half hashes, paper statements; %d failure(s)\n", failures ? "FAIL" : "PASS", checked, failures);
  return failures ? 1 : 0;
}
