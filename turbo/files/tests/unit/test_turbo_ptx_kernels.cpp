// Round 17 (ptxjit), patch 0031: the PTX kernels turbo runs whole as host code (include/vgpu/exec/ptx_host_kernels.inc) against the
// interpreter running the same kernel.
//
// The kernel is ggml-cuda's mul_mat_vec_q<GGML_TYPE_Q8_0, 1, has_fusion> in both forms, as Ollama v0.21.0's cuda_v13 library carries
// it (ggml_mmvq_q8_0.ptx.inc: the two entries of that library's PTX, unchanged; llama.cpp is MIT licensed). Every case builds a
// matrix of Q8_0 blocks, a vector of Q8_1 blocks and the launch llama.cpp makes for them, and runs it twice in one process: with
// VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and without (under `vgpu-enterprise --mode turbo` the host code; in simple mode the
// interpreter again, so the test is registered both ways). The bytes of the destination must be the same. The cases cover rows shorter
// than, equal to and longer than one pass of the 128 threads (the kernel's remainder loop and its loop unrolled by four), several
// channels and samples, the id table of a mixture of experts, the fused bias, the fused gate with each activation and with its own
// bias, and scales that are NaN, infinite, zero and subnormal halves. It also holds the rules around the fast path: a kernel of the
// same name with one instruction changed, an output that overlaps an input, and a diagnostic switch all stay in the interpreter (and
// give its bytes), and VGPU_TURBO_PTX_KERNELS=check finds no difference.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kPtx =
#include VGPU_GGML_PTX(ggml_mmvq_q8_0)
    ;

const std::string kLog = "/tmp/test_turbo_ptx_kernels." + std::to_string(static_cast<long>(getpid())) + ".log";
// (Before the first launch: the engine reads the log's name once.)
[[maybe_unused]] const int kLogSet = (std::remove(kLog.c_str()), setenv("VGPU_TURBO_PTX_KERNELS_LOG", kLog.c_str(), 1));

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

const ptx::Module& module() {
  static const ptx::Module m = ptx::parse(kPtx);
  return m;
}
const ptx::EntryFn& kernel(bool fusion) {
  for (const auto& e : module().entries)
    if ((e.name.find("Lb1EE") != std::string::npos) == fusion) return e;
  throw vtest::Failure("the kernel is not in the module");
}

struct Rng {
  uint64_t x;
  uint32_t next() {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return static_cast<uint32_t>(x >> 16);
  }
};

// ggml's init_fastdiv_values: {mp, L, d} with n / d == (mulhi(n, mp) + n) >> L.
void fastdiv_values(uint32_t d, uint32_t out[3]) {
  uint32_t L = 0;
  while (L < 32 && (uint32_t{1} << L) < d) ++L;
  out[0] = static_cast<uint32_t>(((uint64_t{1} << 32) * ((uint64_t{1} << L) - d)) / d + 1);
  out[1] = L;
  out[2] = d;
}

template <typename T>
std::vector<uint8_t> bytes_of(const T& v) {
  std::vector<uint8_t> b(sizeof v);
  std::memcpy(b.data(), &v, sizeof v);
  return b;
}

struct Case {
  bool fusion = false;
  uint32_t ncols = 1024;       // columns of the matrix (the kernel uses ncols / 32 blocks)
  uint32_t rows = 5;           // grid x
  uint32_t chan_x = 1, chan_y = 1, chan_dst = 1;   // channels of the matrix, of the vector, of the result (grid y)
  uint32_t samples = 1;        // grid z
  bool ids = false;            // an id per result channel picks the matrix channel (a mixture of experts)
  bool bias = false, gate = false, gate_bias = false;
  uint32_t glu = 0;
  uint32_t odd = 0;            // one scale in `odd` is a NaN, an infinity, a zero or a subnormal half (0: none)
  uint64_t seed = 1;
  bool overlap = false;        // the destination is inside the matrix's allocation
  bool vmm = false;            // a virtual-memory reservation on the device, as llama.cpp's pool makes (the result cache refuses it)
};

struct Outcome {
  std::vector<uint8_t> dst;
  exec::LaunchStats stats;
};

uint16_t scale_half(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00, 0x7C01, 0x7C00, 0xFC00, 0x0000, 0x8000, 0x0001, 0x83FF, 0x7BFF, 0xFBFF};
    return kOdd[r.next() % 10];
  }
  // a normal half between about 2^-10 and 2^2, either sign now and then
  return static_cast<uint16_t>(((5 + r.next() % 13) << 10) | (r.next() & 0x3FF) | (r.next() % 16 == 0 ? 0x8000 : 0));
}

Outcome run(const Case& c, const char* host_kernels, const ptx::EntryFn* other_kernel = nullptr) {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  const uint32_t n = c.ncols / 32;
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 1};
  const uint64_t x_blocks = uint64_t{c.samples} * c.chan_x * c.rows * n, y_blocks = uint64_t{c.samples} * c.chan_y * n;
  const uint64_t out_elems = uint64_t{c.samples} * c.chan_dst * c.rows;
  auto matrix = [&](uint64_t blocks) {
    std::vector<uint8_t> m(blocks * 34 + 64);
    for (uint64_t b = 0; b < blocks; ++b) {
      const uint16_t d = scale_half(r, c.odd);
      std::memcpy(m.data() + b * 34, &d, 2);
      for (int i = 0; i < 32; ++i) m[b * 34 + 2 + i] = static_cast<uint8_t>(r.next() % 7 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
    }
    return m;
  };
  const std::vector<uint8_t> x = matrix(x_blocks), g = matrix(x_blocks);
  std::vector<uint8_t> y(y_blocks * 36 + 64);
  for (uint64_t b = 0; b < y_blocks; ++b) {
    const uint16_t d = scale_half(r, c.odd), s = static_cast<uint16_t>(r.next());
    std::memcpy(y.data() + b * 36, &d, 2);
    std::memcpy(y.data() + b * 36 + 2, &s, 2);
    for (int i = 0; i < 32; ++i) y[b * 36 + 4 + i] = static_cast<uint8_t>(r.next() % 5 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
  }
  auto floats = [&](uint64_t count) {
    std::vector<uint32_t> f(count + 8);
    for (auto& v : f) {
      const uint32_t k = r.next() % 24;
      v = k == 0 ? 0x7FC00001u : k == 1 ? 0x7F800000u : k == 2 ? 0x00000003u : k == 3 ? 0x80000000u
          : std::bit_cast<uint32_t>((static_cast<float>(r.next() % 20001) - 10000.0f) / 37.0f);
    }
    return f;
  };
  const std::vector<uint32_t> bias = floats(out_elems), gbias = floats(out_elems);
  std::vector<uint32_t> ids(c.chan_dst + 8);
  for (auto& v : ids) v = r.next() % c.chan_x;

  MemoryManager mem{1ull << 28};
  if (c.vmm) VCHECK(mem.reserve(1ull << 21, 0) != 0);
  DeviceProfile prof = load_gpu("nvidia/a10g");
  auto put = [&](const void* p, uint64_t len) {
    const uint64_t a = mem.alloc(len + 64);
    mem.write(a, p, len);
    return a;
  };
  const uint64_t px = put(x.data(), x.size()), pg = put(g.data(), g.size()), py = put(y.data(), y.size());
  const uint64_t pbias = put(bias.data(), bias.size() * 4), pgbias = put(gbias.data(), gbias.size() * 4), pids = put(ids.data(), ids.size() * 4);
  // (the overlap case: the destination is the tail of the matrix's own allocation, which the kernel also reads)
  const uint64_t pdst = c.overlap ? px + (x_blocks * 34 - out_elems * 4) / 4 * 4 : mem.alloc(out_elems * 4 + 64);
  if (!c.overlap) {
    std::vector<uint8_t> fill(out_elems * 4 + 64, 0xA5);
    mem.write(pdst, fill.data(), fill.size());
  }

  struct Fusion {
    uint64_t x_bias, gate, gate_bias;
    uint32_t glu_op, pad;
  } fusion{c.bias ? pbias : 0, c.gate ? pg : 0, c.gate_bias ? pgbias : 0, c.glu, 0};
  uint32_t nchan_y[3], chan_ratio[3], sample_ratio[3];
  fastdiv_values(c.chan_y, nchan_y);
  fastdiv_values(c.ids ? 1 : c.chan_dst / c.chan_x, chan_ratio);
  fastdiv_values(1, sample_ratio);
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(uint64_t{c.ids ? pids : 0}), bytes_of(fusion), bytes_of(pdst), bytes_of(c.ncols),
      bytes_of(nchan_y), bytes_of(n) /*stride_row_x*/, bytes_of(n) /*stride_col_y*/, bytes_of(c.rows) /*stride_col_dst*/,
      bytes_of(chan_ratio), bytes_of(static_cast<uint32_t>(c.rows * n)) /*stride_channel_x*/, bytes_of(n) /*stride_channel_y*/,
      bytes_of(c.rows) /*stride_channel_dst*/, bytes_of(sample_ratio), bytes_of(static_cast<uint32_t>(c.chan_x * c.rows * n)),
      bytes_of(static_cast<uint32_t>(c.chan_y * n)), bytes_of(static_cast<uint32_t>(c.chan_dst * c.rows))};
  LaunchConfig cfg;
  cfg.grid = {c.rows, c.chan_dst, c.samples};
  cfg.block = {32, 4, 1};
  Outcome o;
  o.stats = exec::launch(other_kernel ? *other_kernel : kernel(c.fusion), cfg, args, mem, prof);
  o.dst.resize(out_elems * 4);
  mem.read(pdst, o.dst.data(), o.dst.size());
  unsetenv("VGPU_TURBO_PTX_KERNELS");
  return o;
}

std::string describe(const Case& c) {
  char b[256];
  std::snprintf(b, sizeof b, "fusion=%d ncols=%u rows=%u chan=%u/%u/%u samples=%u ids=%d bias=%d gate=%d gate_bias=%d glu=%u odd=%u seed=%llu",
                c.fusion, c.ncols, c.rows, c.chan_x, c.chan_y, c.chan_dst, c.samples, c.ids, c.bias, c.gate, c.gate_bias, c.glu, c.odd,
                static_cast<unsigned long long>(c.seed));
  return b;
}

// The interpreter's bytes and the default path's (the host code in turbo); returns how many launches the host code took.
int same_bytes(const Case& c) {
  const Outcome a = run(c, "0"), b = run(c, nullptr);
  VCHECK(a.stats.instructions > 0);
  if (a.dst != b.dst) {
    size_t i = 0;
    while (a.dst[i] == b.dst[i]) ++i;
    uint32_t va, vb;
    std::memcpy(&va, a.dst.data() + i / 4 * 4, 4);
    std::memcpy(&vb, b.dst.data() + i / 4 * 4, 4);
    char v[64];
    std::snprintf(v, sizeof v, ": interpreter 0x%08x, host 0x%08x", va, vb);
    throw vtest::Failure("the stored bytes differ at element " + std::to_string(i / 4) + v + " (" + describe(c) + ")");
  }
  return b.stats.instructions == 0 ? 1 : 0;
}

std::vector<Case> cases() {
  std::vector<Case> v;
  uint64_t seed = 1;
  // The row lengths: nothing to do, less than one pass, exactly one, the remainder loop's one, two and three passes, the unrolled loop.
  for (uint32_t ncols : {0u, 31u, 32u, 96u, 992u, 1024u, 1056u, 2048u, 2080u, 3072u, 3200u, 4096u, 5120u, 9248u})
    for (int fusion = 0; fusion < 2; ++fusion) {
      Case c;
      c.fusion = fusion, c.ncols = ncols, c.rows = 3 + seed % 4, c.seed = seed++;
      if (fusion) c.bias = seed & 1, c.gate = true, c.gate_bias = seed & 2, c.glu = seed % 4;
      v.push_back(c);
    }
  // Channels, samples and the id table.
  for (int fusion = 0; fusion < 2; ++fusion)
    for (int ids = 0; ids < 2; ++ids) {
      Case c;
      c.fusion = fusion, c.ncols = 1056, c.rows = 4, c.chan_x = ids ? 5 : 3, c.chan_y = ids ? 2 : 3, c.chan_dst = ids ? 4 : 3, c.samples = 2;
      c.ids = ids, c.seed = seed++;
      if (fusion) c.bias = true, c.gate = true, c.gate_bias = true, c.glu = 2;
      v.push_back(c);
      c.chan_x = ids ? 5 : 1, c.chan_y = ids ? 2 : 6, c.chan_dst = 6, c.seed = seed++;   // one matrix channel under six vector channels
      v.push_back(c);
    }
  // Every fusion: bias and gate and gate bias on and off, each activation (4: the kernel's default arm, a plain product).
  for (int bias = 0; bias < 2; ++bias)
    for (int gate = 0; gate < 2; ++gate)
      for (int gate_bias = 0; gate_bias < 2; ++gate_bias)
        for (uint32_t glu = 0; glu < 5; ++glu) {
          Case c;
          c.fusion = true, c.ncols = 2112, c.rows = 40, c.bias = bias, c.gate = gate, c.gate_bias = gate_bias, c.glu = glu, c.seed = seed++;
          v.push_back(c);
        }
  // Scales that are not ordinary numbers, sparse and dense.
  for (uint32_t odd : {2u, 9u, 60u})
    for (int fusion = 0; fusion < 2; ++fusion) {
      Case c;
      c.fusion = fusion, c.ncols = 4224, c.rows = 24, c.odd = odd, c.seed = seed++;
      if (fusion) c.bias = true, c.gate = true, c.gate_bias = true, c.glu = 1 + seed % 3;
      v.push_back(c);
    }
  // A larger launch, enough rows for several host threads.
  for (int fusion = 0; fusion < 2; ++fusion) {
    Case c;
    c.fusion = fusion, c.ncols = 1024, c.rows = 700, c.chan_x = 2, c.chan_y = 2, c.chan_dst = 2, c.seed = seed++;
    if (fusion) c.bias = true, c.gate = true, c.glu = 2;
    v.push_back(c);
  }
  return v;
}

}  // namespace

VTEST(the_host_kernels_give_the_interpreters_bytes) {
  int taken = 0, n = 0;
  for (const Case& c : cases()) taken += same_bytes(c), ++n;
  // Turbo takes every one of these launches; simple mode none.
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(one_host_thread_gives_the_same_bytes) {
  Case c;
  c.fusion = true, c.ncols = 2048, c.rows = 300, c.bias = true, c.gate = true, c.glu = 2, c.seed = 77;
  const Outcome many = run(c, nullptr);
  setenv("VGPU_THREADS", "1", 1);
  const Outcome one = run(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(many.dst == one.dst);
  VCHECK(run(c, "0").dst == one.dst);
}

VTEST(a_taken_launch_reports_its_blocks_and_warps) {
  if (!turbo_mode()) return;
  Case c;
  c.rows = 9, c.chan_x = 2, c.chan_y = 2, c.chan_dst = 2;
  const Outcome o = run(c, nullptr);
  VCHECK_EQ(o.stats.blocks, uint64_t{18});
  VCHECK_EQ(o.stats.warps, uint64_t{72});
  VCHECK_EQ(o.stats.instructions, uint64_t{0});
}

VTEST(another_build_of_the_kernel_stays_in_the_interpreter) {
  if (ptx_other()) return;   // (edits the sm_86 text by hand)
  // The same name, one instruction of the reduction changed (the first butterfly step takes lane ^ 8 where the kernel takes ^ 16).
  std::string text = kPtx;
  const std::string from = "mov.u32 %r143, 16;", to = "mov.u32 %r143, 8;";
  const size_t at = text.find(from);
  VCHECK(at != std::string::npos);
  text.replace(at, from.size(), to);
  const ptx::Module other = ptx::parse(text);
  const ptx::EntryFn* fn = nullptr;
  for (const auto& e : other.entries)
    if (e.name.find("Lb0EE") != std::string::npos) fn = &e;
  VCHECK(fn != nullptr);
  Case c;
  c.ncols = 2048, c.rows = 6;
  const Outcome a = run(c, "0", fn), b = run(c, nullptr, fn), real = run(c, "0");
  VCHECK(b.stats.instructions > 0);   // not taken
  VCHECK(a.dst == b.dst);
  VCHECK(a.dst != real.dst);          // (and the change is one that shows)
}

VTEST(an_output_inside_an_input_stays_in_the_interpreter) {
  Case c;
  c.ncols = 1024, c.rows = 6, c.overlap = true;
  setenv("VGPU_THREADS", "1", 1);   // (blocks that read what other blocks write: one order)
  const Outcome a = run(c, "0"), b = run(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  VCHECK(a.dst == b.dst);
}

VTEST(a_diagnostic_keeps_the_interpreter_and_force_overrides_it) {
  Case c;
  c.fusion = true, c.ncols = 1056, c.rows = 6, c.gate = true, c.glu = 2;
  const Outcome plain = run(c, "0");
  const std::pair<const char*, const char*> diags[] = {{"VGPU_KERNEL_DIGEST", "/dev/null"}, {"VGPU_COUNTERS", "1"}, {"VGPU_MEMO", "1"}};
  for (const auto& [name, value] : diags) {
    setenv(name, value, 1);
    const Outcome with_diag = run(c, nullptr), forced = run(c, "force");
    unsetenv(name);
    VCHECK(with_diag.stats.instructions > 0);
    VCHECK_EQ(forced.stats.instructions == 0, turbo_mode());
    VCHECK(with_diag.dst == plain.dst);
    VCHECK(forced.dst == plain.dst);
  }
  // The result cache (which the vgpu-enterprise wrapper turns on in both modes) refuses every launch on memory it cannot track, as
  // llama.cpp's virtual-memory pool is: then it does not keep the host code out.
  {
    Case v = c;
    v.vmm = true;
    setenv("VGPU_MEMO", "1", 1);
    const Outcome memo_vmm = run(v, nullptr);
    unsetenv("VGPU_MEMO");
    VCHECK_EQ(memo_vmm.stats.instructions == 0, turbo_mode());
    VCHECK(memo_vmm.dst == plain.dst);
  }
}

VTEST(check_mode_runs_the_interpreter_and_finds_no_difference) {
  int n = 0;
  for (const Case& c : cases()) {
    if (++n % 3) continue;
    const Outcome o = run(c, "check");
    VCHECK(o.stats.instructions > 0);
    VCHECK(o.dst == run(c, "0").dst);
  }
  // The log: in turbo a `check-same` line for every launch above and no CHECK-DIFFERENT anywhere; nothing about checks in simple mode.
  int same = 0, different = 0;
  if (std::FILE* f = std::fopen(kLog.c_str(), "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      same += std::strncmp(line, "check-same", 10) == 0;
      different += std::strncmp(line, "CHECK-DIFFERENT", 15) == 0;
    }
    std::fclose(f);
  }
  std::remove(kLog.c_str());
  VCHECK_EQ(different, 0);
  VCHECK_EQ(same, turbo_mode() ? n / 3 : 0);
}

VTEST_MAIN
