// Round 28 part T (patch 0076, docs/fusion-r28.md): ggml-cuda's fused kernels launched with their output on their input.
//
// What is checked, with no driver and no kernel image: the kernels' names and argument layouts (vgpu/host_gpu_r28_fusion.hpp), the two byte ranges
// and the overlap test against the launches Ollama v0.21.0 makes (smollm2:135m: mul_mat_vec_f with dst == y; granite3.1-moe:1b: topk_moe_cuda with
// weights == logits + 0x800); and the CPU side's copy (vgpu/runtime/host_gpu_r28_fusion_cpu.hpp) over a MemoryManager, with the kernels written
// out as "one block after another" loops (the order the simulator runs at one thread, the one that shows the overlap): on the copy they must leave
// the bytes of "every load before any store", and without it they must not (or the test would prove nothing).
//
// Registered three times (CMakeLists.txt): as is (VGPU_HOST_GPU_FUSION=1 is set here when the variable is unset), _off (VGPU_HOST_GPU_FUSION=0:
// nothing is copied, nothing is written) and _verify (with VGPU_HOST_GPU_VERIFY=1: the copy is made before the card is offered the launch).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_fusion.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/runtime/host_gpu_r28_fusion_cpu.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace rf = vgpu::r28fusion;

namespace {

const bool g_env = [] {
  setenv("VGPU_HOST_GPU_FUSION", "1", 0);   // (not overwritten: the _off registration sets 0)
  return true;
}();
bool guard_on() { return rf::mode() == rf::Mode::Guard; }

// The kernels' names as Ollama v0.21.0's cuda_v13 library has them.
const char kMmvfFused[] = "_Z13mul_mat_vec_fI6__halffLi1ELi160ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii";
const char kMmvfPlain[] = "_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii";
const char kMmvq[] = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj";
const char kTopk[] = "_Z13topk_moe_cudaILi32ELb1ELb0EEvPKfPfPiiif";

std::vector<uint8_t> u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
std::vector<uint8_t> i32(int32_t v) {
  std::vector<uint8_t> b(4);
  std::memcpy(b.data(), &v, 4);
  return b;
}

struct Mmvf {
  uint64_t x = 0, y = 0, ids = 0, dst = 0;
  int ncols2 = 0, nchannels_y = 1, stride_row = 0, stride_col_y2 = 0, stride_col_dst = 0, stride_channel_x = 0, stride_channel_y = 0, stride_channel_dst = 0;
  int stride_sample_x = 0, stride_sample_y = 0, stride_sample_dst = 0;
  std::vector<std::vector<uint8_t>> args() const {
    return {u64(x), u64(y), u64(ids), std::vector<uint8_t>(32, 0), u64(dst), i32(ncols2), i32(nchannels_y), i32(stride_row), i32(stride_col_y2), i32(stride_col_dst),
            std::vector<uint8_t>(12, 0), i32(stride_channel_x), i32(stride_channel_y), i32(stride_channel_dst), std::vector<uint8_t>(12, 0), i32(stride_sample_x),
            i32(stride_sample_y), i32(stride_sample_dst)};
  }
};

float f32_at(const MemoryManager& mm, uint64_t a) {
  float v;
  mm.read(a, &v, 4);
  return v;
}

// mul_mat_vec_f<float, float, 1, ...> without a gate, one block after another: block (row, channel) reads all of its channel's y, then stores dst[row].
void mmvf_blocks_in_turn(MemoryManager& mm, const std::vector<std::vector<uint8_t>>& a, const uint32_t* grid) {
  uint64_t x, y, dst;
  int32_t ncols2, stride_row, stride_channel_x, stride_channel_y, stride_channel_dst;
  std::memcpy(&x, a[0].data(), 8), std::memcpy(&y, a[1].data(), 8), std::memcpy(&dst, a[4].data(), 8);
  std::memcpy(&ncols2, a[5].data(), 4), std::memcpy(&stride_row, a[7].data(), 4), std::memcpy(&stride_channel_x, a[11].data(), 4);
  std::memcpy(&stride_channel_y, a[12].data(), 4), std::memcpy(&stride_channel_dst, a[13].data(), 4);
  for (uint32_t ch = 0; ch < grid[1]; ++ch)
    for (uint32_t row = 0; row < grid[0]; ++row) {
      float sum = 0;
      for (int c = 0; c < 2 * ncols2; ++c)
        sum += f32_at(mm, x + 4ull * (uint64_t{ch} * stride_channel_x + uint64_t{row} * stride_row + c)) * f32_at(mm, y + 4ull * (uint64_t{ch} * stride_channel_y + c));
      mm.write(dst + 4ull * (uint64_t{ch} * stride_channel_dst + row), &sum, 4);
    }
}

// topk_moe_cuda's memory traffic, one warp after another: the row's logits loaded, then k weights (the k largest, in order) and k ids stored.
void topk_rows_in_turn(MemoryManager& mm, const std::vector<std::vector<uint8_t>>& a, uint32_t n_experts) {
  uint64_t logits, weights, ids;
  int32_t n_rows, used;
  std::memcpy(&logits, a[0].data(), 8), std::memcpy(&weights, a[1].data(), 8), std::memcpy(&ids, a[2].data(), 8);
  std::memcpy(&n_rows, a[3].data(), 4), std::memcpy(&used, a[4].data(), 4);
  for (int row = 0; row < n_rows; ++row) {
    std::vector<float> l(n_experts);
    mm.read(logits + 4ull * n_experts * row, l.data(), 4ull * n_experts);
    for (int k = 0; k < used; ++k) {
      uint32_t best = 0;
      for (uint32_t e = 1; e < n_experts; ++e)
        if (l[e] > l[best]) best = e;
      const float w = l[best];
      const int32_t id = static_cast<int32_t>(best);
      l[best] = -1e30f;
      mm.write(weights + 4ull * (uint64_t(used) * row + k), &w, 4);
      mm.write(ids + 4ull * (uint64_t{n_experts} * row + k), &id, 4);
    }
  }
}

std::vector<uint8_t> bytes_at(const MemoryManager& mm, uint64_t addr, uint64_t len) {
  std::vector<uint8_t> b(len);
  mm.read(addr, b.data(), len);
  return b;
}
void fill_floats(MemoryManager& mm, std::mt19937& rng, uint64_t addr, uint64_t n) {
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (float& f : v) f = d(rng);
  mm.write(addr, v.data(), 4 * n);
}

}  // namespace

VTEST(names_and_modes) {
  uint64_t nd = 0, bs = 0;
  bool fused = false;
  VCHECK(rf::parse_mmvf(kMmvfFused, &nd, &bs, &fused) && nd == 1 && bs == 160 && fused);
  VCHECK(rf::parse_mmvf(kMmvfPlain, &nd, &bs, &fused) && nd == 1 && bs == 256 && !fused);
  VCHECK(rf::parse_mmvf("_Z13mul_mat_vec_fI14__nv_bfloat16fLi3ELi32ELb0EEvPKT_", &nd, &bs, &fused) && nd == 3 && bs == 32);
  VCHECK(!rf::parse_mmvf(kMmvq, &nd, &bs, &fused));
  VCHECK(!rf::parse_mmvf("_Z13mul_mat_vec_fI6__halffLi1ELi160EEvPKT_", &nd, &bs, &fused));
  VCHECK(!rf::parse_mmvf("_Z13mul_mat_vec_fI6__halffLi1ELi160ELb2EEv", &nd, &bs, &fused));
  uint64_t ne = 0;
  VCHECK(rf::parse_topk(kTopk, &ne) && ne == 32);
  VCHECK(rf::parse_topk("_Z13topk_moe_cudaILi128ELb0ELb1EEvPKfPfPiiif", &ne) && ne == 128);
  VCHECK(!rf::parse_topk("_Z13topk_moe_cudaILi32ELb1ELb0EEvPKfPfPiii", &ne));
  VCHECK(!rf::parse_topk("_Z13topk_moe_cudaILi32ELb1EEvPKfPfPiiif", &ne));
  VCHECK(rf::mode_of(nullptr) == rf::Mode::Off && rf::mode_of("") == rf::Mode::Off && rf::mode_of("0") == rf::Mode::Off);
  VCHECK(rf::mode_of("1") == rf::Mode::Guard && rf::mode_of("report") == rf::Mode::Report && rf::mode_of("01") == rf::Mode::Guard);
  // Other kernels, and these kernels with another argument list, are not touched.
  const uint32_t grid[3] = {4, 1, 1};
  Mmvf m;
  m.x = 0x1000, m.y = 0x2000, m.dst = 0x2000, m.ncols2 = 8, m.stride_row = 16;
  VCHECK(rf::consider(kMmvq, grid, m.args()).kind == rf::Kind::None);
  VCHECK(rf::consider("_Z9rms_normfPKfPfiif", grid, m.args()).kind == rf::Kind::None);
  auto short_args = m.args();
  short_args.pop_back();
  VCHECK(rf::consider(kMmvfFused, grid, short_args).kind == rf::Kind::None);
  auto wide = m.args();
  wide[5].resize(8);
  VCHECK(rf::consider(kMmvfFused, grid, wide).kind == rf::Kind::None);
  const uint32_t empty[3] = {0, 1, 1};
  VCHECK(rf::consider(kMmvfFused, empty, m.args()).kind == rf::Kind::None);
}

VTEST(mmvf_ranges) {
  // smollm2:135m's launch: 576 columns (ncols2 288), 1536 rows, one channel, dst == y.
  const uint32_t grid[3] = {1536, 1, 1};
  Mmvf m;
  m.x = 0x7f0000000000, m.y = 0x12ec4e00, m.dst = 0x12ec4e00, m.ncols2 = 288, m.stride_row = 576, m.stride_col_y2 = 288, m.stride_col_dst = 1536;
  m.stride_channel_x = 576 * 1536, m.stride_channel_y = 576, m.stride_channel_dst = 1536, m.stride_sample_x = 576 * 1536, m.stride_sample_y = 576, m.stride_sample_dst = 1536;
  rf::Plan p = rf::consider(kMmvfFused, grid, m.args());
  VCHECK(p.kind == rf::Kind::Mmvf && p.overlap && p.arg == 1 && p.in == m.y && p.in_bytes == 4 * 576 && p.out == m.dst && p.out_bytes == 4 * 1536);
  VCHECK(rf::wants_copy(p));
  const auto patched = rf::with_copy(m.args(), p, 0xabcdef0000ull);
  VCHECK(patched[1] == u64(0xabcdef0000ull) && patched[4] == u64(m.dst) && patched[0] == u64(m.x) && patched.size() == 18);
  // The output right behind the input, and one float into it.
  m.dst = m.y + 4 * 576;
  VCHECK(!rf::consider(kMmvfFused, grid, m.args()).overlap);
  m.dst = m.y + 4 * 576 - 4;
  VCHECK(rf::consider(kMmvfFused, grid, m.args()).overlap);
  // The output ahead of the input: its last float on the input's first.
  m.dst = m.y - 4 * 1536;
  VCHECK(!rf::consider(kMmvfFused, grid, m.args()).overlap);
  m.dst = m.y - 4 * 1536 + 4;
  VCHECK(rf::consider(kMmvfFused, grid, m.args()).overlap);
  // The plain kernel is read the same way (a launch of it that overlaps is as order-dependent).
  VCHECK(rf::consider(kMmvfPlain, grid, m.args()).overlap);
  // Three channels (mul_mat_id's experts without ids): the input and the output are three vectors each.
  const uint32_t grid3[3] = {1536, 3, 1};
  m.dst = m.y + 4 * 576 * 3;
  p = rf::consider(kMmvfFused, grid3, m.args());
  VCHECK(p.in_bytes == 4 * 576 * 3 && p.out_bytes == 4 * 1536 * 3 && !p.overlap);
  m.dst = m.y + 4 * 576 * 2;
  VCHECK(rf::consider(kMmvfFused, grid3, m.args()).overlap);
  // With ids every channel reads channel_dst % nchannels_y: one vector with nchannels_y 1.
  m.ids = 0x5000;
  p = rf::consider(kMmvfFused, grid3, m.args());
  VCHECK(p.in_bytes == 4 * 576 && !p.overlap);
  // An input over the copy's limit is found and not copied.
  Mmvf big = m;
  big.ids = 0, big.ncols2 = 3 << 20, big.dst = big.y;
  p = rf::consider(kMmvfFused, grid, big.args());
  VCHECK(p.overlap && !rf::wants_copy(p));
}

VTEST(topk_ranges) {
  // granite3.1-moe:1b's launch (docs/simple-thread-determinism.md): 66 rows of 32 logits, k = 8, weights 0x800 into the logits, ids far behind.
  const uint64_t logits = 0x20005aab1e00;
  const uint32_t grid[3] = {17, 1, 1};
  std::vector<std::vector<uint8_t>> a = {u64(logits), u64(logits + 0x800), u64(logits + 0x10000), i32(66), i32(8), i32(0)};
  rf::Plan p = rf::consider(kTopk, grid, a);
  VCHECK(p.kind == rf::Kind::TopkMoe && p.overlap && p.arg == 0 && p.in == logits && p.in_bytes == 0x2100 && p.out == logits + 0x800 && p.out_bytes == 4 * 8 * 66);
  a[1] = u64(logits + 0x2100);
  VCHECK(!rf::consider(kTopk, grid, a).overlap);
  a[2] = u64(logits + 0x2100 - 4);   // the ids on the last logit
  p = rf::consider(kTopk, grid, a);
  VCHECK(p.overlap && p.out == logits + 0x2100 - 4);
  a[2] = u64(logits - (4 * (32 * 65 + 8)));   // the ids end where the logits begin
  VCHECK(!rf::consider(kTopk, grid, a).overlap);
  a[4] = i32(33);   // more experts used than there are
  VCHECK(rf::consider(kTopk, grid, a).kind == rf::Kind::None);
}

VTEST(cpu_copy_mmvf) {
  MemoryManager mm{1ull << 28};
  std::mt19937 rng(28);
  const int rows = 96, cols = 64;
  const uint64_t x = mm.alloc(4ull * rows * cols), buf = mm.alloc(4096 * 4);
  fill_floats(mm, rng, x, uint64_t(rows) * cols);
  const uint32_t grid[3] = {uint32_t(rows), 1, 1};
  Mmvf m;
  m.x = x, m.y = buf, m.dst = buf, m.ncols2 = cols / 2, m.stride_row = cols, m.stride_col_y2 = cols / 2, m.stride_col_dst = rows;
  m.stride_channel_x = rows * cols, m.stride_channel_y = cols, m.stride_channel_dst = rows;
  const auto args = m.args();
  // The reference: the product from the input as it was, stored somewhere else.
  fill_floats(mm, rng, buf, 4096);
  const auto buf0 = bytes_at(mm, buf, 4096 * 4);
  Mmvf apart = m;
  apart.dst = buf + 4 * 1024;
  mmvf_blocks_in_turn(mm, apart.args(), grid);
  const auto want = bytes_at(mm, apart.dst, 4ull * rows);
  // Without the copy, one block after another on the overlapped buffer gives something else.
  mm.write(buf, buf0.data(), buf0.size());
  mmvf_blocks_in_turn(mm, args, grid);
  VCHECK(bytes_at(mm, buf, 4ull * rows) != want);
  // With it: the same bytes as the reference, whatever the order of the blocks.
  mm.write(buf, buf0.data(), buf0.size());
  const uint64_t copies0 = rf::cpu_stats().copies.load(), made0 = rf::cpu_stats().scratch_made.load();
  int ran = 0;
  const auto again = [&](const std::vector<std::vector<uint8_t>>& a) {
    ++ran;
    VCHECK(a[1] != args[1] && a[4] == args[4] && a[0] == args[0]);
    VCHECK(rf::cpu_phase() == (rf::verify_first() ? 1 : 2) && rf::skip_card() == !rf::verify_first());
    // (inside the launch nothing is copied again)
    VCHECK(!rf::cpu_take(kMmvfFused, grid, a, mm, true, rf::verify_first(), [&](const std::vector<std::vector<uint8_t>>&) { VCHECK(false); }));
    mmvf_blocks_in_turn(mm, a, grid);
  };
  const bool took = rf::cpu_take(kMmvfFused, grid, args, mm, true, rf::verify_first(), again);
  VCHECK(rf::cpu_phase() == 0);
  if (!guard_on()) {
    VCHECK(!took && ran == 0 && bytes_at(mm, buf, 4096 * 4) == buf0 && rf::cpu_stats().copies.load() == copies0 && rf::cpu_stats().scratch_made.load() == made0);
    return;
  }
  VCHECK(took && ran == 1);
  VCHECK(bytes_at(mm, buf, 4ull * rows) == want);
  VCHECK(rf::cpu_stats().copies.load() == copies0 + 1 && rf::cpu_stats().scratch_made.load() == made0 + 1);
  // The other call site (before the card in a verify run, after it otherwise) does nothing; nor does anything outside turbo mode.
  mm.write(buf, buf0.data(), buf0.size());
  VCHECK(!rf::cpu_take(kMmvfFused, grid, args, mm, true, !rf::verify_first(), again) && ran == 1);
  VCHECK(!rf::cpu_take(kMmvfFused, grid, args, mm, false, rf::verify_first(), again) && ran == 1);
  // A second launch uses the same scratch; a launch with no overlap is left alone.
  VCHECK(rf::cpu_take(kMmvfFused, grid, args, mm, true, rf::verify_first(), again) && ran == 2);
  VCHECK(bytes_at(mm, buf, 4ull * rows) == want && rf::cpu_stats().scratch_made.load() == made0 + 1);
  VCHECK(!rf::cpu_take(kMmvfFused, grid, apart.args(), mm, true, rf::verify_first(), again) && ran == 2);
  // An error of the launch leaves the phase clear.
  bool threw = false;
  try {
    rf::cpu_take(kMmvfFused, grid, args, mm, true, rf::verify_first(), [&](const std::vector<std::vector<uint8_t>>&) { throw 7; });
  } catch (int) {
    threw = true;
  }
  VCHECK(threw && rf::cpu_phase() == 0);
  // A larger input than the scratch holds: the scratch is made again, larger.
  const int cols_big = 40000;
  const uint64_t xb = mm.alloc(4ull * 2 * cols_big), yb = mm.alloc(4ull * cols_big);
  fill_floats(mm, rng, xb, 2ull * cols_big);
  fill_floats(mm, rng, yb, cols_big);
  const uint32_t grid2[3] = {2, 1, 1};
  Mmvf b;
  b.x = xb, b.y = yb, b.dst = yb, b.ncols2 = cols_big / 2, b.stride_row = cols_big, b.stride_col_y2 = cols_big / 2, b.stride_col_dst = 2;
  Mmvf b_apart = b;
  const uint64_t outb = mm.alloc(64);
  b_apart.dst = outb;
  mmvf_blocks_in_turn(mm, b_apart.args(), grid2);
  const auto want_b = bytes_at(mm, outb, 8);
  int ran_b = 0;
  VCHECK(rf::cpu_take(kMmvfFused, grid2, b.args(), mm, true, rf::verify_first(), [&](const std::vector<std::vector<uint8_t>>& a) { ++ran_b; mmvf_blocks_in_turn(mm, a, grid2); }));
  VCHECK(ran_b == 1 && bytes_at(mm, yb, 8) == want_b && rf::cpu_stats().scratch_made.load() == made0 + 2);
}

VTEST(cpu_copy_topk) {
  if (!guard_on()) return;
  MemoryManager mm{1ull << 28};
  std::mt19937 rng(29);
  const uint32_t ne = 32;
  const int rows = 66, used = 8;
  const uint64_t buf = mm.alloc(0x20000);
  fill_floats(mm, rng, buf, 0x20000 / 4);
  const auto buf0 = bytes_at(mm, buf, 0x20000);
  const uint32_t grid[3] = {17, 1, 1};
  const std::vector<std::vector<uint8_t>> args = {u64(buf), u64(buf + 0x800), u64(buf + 0x10000), i32(rows), i32(used), i32(0)};
  const std::vector<std::vector<uint8_t>> apart = {u64(buf), u64(buf + 0x4000), u64(buf + 0x10000), i32(rows), i32(used), i32(0)};
  topk_rows_in_turn(mm, apart, ne);
  const auto want_w = bytes_at(mm, buf + 0x4000, 4ull * used * rows), want_i = bytes_at(mm, buf + 0x10000, 4ull * ne * rows);
  mm.write(buf, buf0.data(), buf0.size());
  topk_rows_in_turn(mm, args, ne);
  VCHECK(bytes_at(mm, buf + 0x800, 4ull * used * rows) != want_w);   // rows 16 to 32 read the weights of the rows before them
  mm.write(buf, buf0.data(), buf0.size());
  VCHECK(rf::cpu_take(kTopk, grid, args, mm, true, rf::verify_first(), [&](const std::vector<std::vector<uint8_t>>& a) { topk_rows_in_turn(mm, a, ne); }));
  VCHECK(bytes_at(mm, buf + 0x800, 4ull * used * rows) == want_w && bytes_at(mm, buf + 0x10000, 4ull * ne * rows) == want_i);
}

VTEST(cpu_scratch_after_reset) {
  if (!guard_on()) return;
  // After a device reset the scratch's address may be the program's: it is recognised by its mark, never written, and made again.
  MemoryManager mm{1ull << 28};
  std::mt19937 rng(30);
  const int rows = 8, cols = 16;
  const auto run = [&](uint64_t x, uint64_t buf) {
    const uint32_t grid[3] = {uint32_t(rows), 1, 1};
    Mmvf m;
    m.x = x, m.y = buf, m.dst = buf, m.ncols2 = cols / 2, m.stride_row = cols, m.stride_col_y2 = cols / 2, m.stride_col_dst = rows;
    return rf::cpu_take(kMmvfFused, grid, m.args(), mm, true, rf::verify_first(), [&](const std::vector<std::vector<uint8_t>>& a) { mmvf_blocks_in_turn(mm, a, grid); });
  };
  uint64_t x = mm.alloc(4ull * rows * cols), buf = mm.alloc(1024);
  fill_floats(mm, rng, x, uint64_t(rows) * cols);
  fill_floats(mm, rng, buf, 256);
  const uint64_t made0 = rf::cpu_stats().scratch_made.load();
  VCHECK(run(x, buf) && rf::cpu_stats().scratch_made.load() == made0 + 1);
  mm.free_all();
  // The program's allocations after the reset, among them ones of the scratch's size: whichever address they get, their bytes are not touched.
  x = mm.alloc(4ull * rows * cols), buf = mm.alloc(1024);
  std::vector<uint64_t> victims;
  for (int i = 0; i < 4; ++i) victims.push_back(mm.alloc(rf::kScratchBytes));
  std::vector<std::vector<uint8_t>> before;
  for (uint64_t v : victims) {
    fill_floats(mm, rng, v, rf::kScratchBytes / 4);
    before.push_back(bytes_at(mm, v, rf::kScratchBytes));
  }
  fill_floats(mm, rng, x, uint64_t(rows) * cols);
  fill_floats(mm, rng, buf, 256);
  VCHECK(run(x, buf) && rf::cpu_stats().scratch_made.load() == made0 + 2);
  for (size_t i = 0; i < victims.size(); ++i) VCHECK(bytes_at(mm, victims[i], rf::kScratchBytes) == before[i]);
  VCHECK(run(x, buf) && rf::cpu_stats().scratch_made.load() == made0 + 2);
}

VTEST_MAIN
