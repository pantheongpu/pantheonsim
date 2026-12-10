// VGPU_PTX_EXACT (docs/exact-threads.md, "The PTX engine"): a PTX launch of a kernel with no atomics gives the bits of its blocks
// run in order on one host thread, at any VGPU_THREADS. Several host threads run its blocks on trial under the shadow of device
// memory; a trial in which a block touched what another wrote is undone and the launch runs in order.
//
// The kernels here race on purpose. `chain` is the pattern of llama.cpp's fused top-k kernel (docs/exact-threads.md): its output
// lies inside its input, shifted, so block b loads what block b-1 stores. In order every block sees its predecessor's store and the
// values climb by one per block; on several threads without the check most blocks load before their predecessor stores and the
// buffer comes out different from run to run. The checks:
//   * `chain` at 2, 3, 4 and 8 threads, many times each, on ordinary memory and on a virtual-memory mapping (cuMemMap: ggml's
//     pool), equals the one-thread run byte for byte, and its counters equal the one-thread counters; the trials were stopped;
//   * an independent kernel commits its trial, with the one-thread bytes and counters;
//   * a kernel that updates its buffer in place (blocks share 4 KiB pages) commits, after the page-grain stop is retried by word;
//   * a kernel that reads %smid on a grid larger than the device stops its trial and gives the one-thread bytes;
//   * a kernel with an atomic, VGPU_PTX_EXACT=0, and a handle mapped at two addresses are not tried;
//   * the shadow is empty again after each trial (a second launch of the independent kernel commits too).
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {

// Every launch here may use the host threads, however little work it has (the pool's width cap would keep the small ones on one).
const bool kNoWidthCap = (setenv("VGPU_POOL_MIN_WORK_US", "0", 1), true);

std::vector<uint8_t> arg64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
std::vector<uint8_t> arg32(uint32_t v) {
  std::vector<uint8_t> b(4);
  std::memcpy(b.data(), &v, 4);
  return b;
}

// chain(float* p, unsigned spin): thread t of block b loads p[b*64 + t], spins `spin` turns, and stores the value plus 1 at
// p[(b+1)*64 + t] -- the next block's input. Block b's stores are block b+1's loads.
const char* const kChain = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry chain(.param .u64 pp, .param .u32 pspin)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [pp];
    ld.param.u32 %r9, [pspin];
    cvta.to.global.u64 %rd1, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 6;
    add.u32 %r4, %r3, %r1;
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra DONE;
    add.f32 %f1, %f1, 0f00000000;
    add.u32 %r10, %r10, 1;
    bra LOOP;
DONE:
    add.f32 %f2, %f1, 0f3F800000;
    st.global.f32 [%rd3+256], %f2;
    ret;
}
)";

// indep(float* in, float* out): out[i] = in[i] * 2 + 1, one element per thread.
const char* const kIndep = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry indep(.param .u64 pin, .param .u64 pout)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [pin];
    ld.param.u64 %rd2, [pout];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mad.lo.u32 %r4, %r2, %r3, %r1;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    fma.rn.f32 %f2, %f1, 0f40000000, 0f3F800000;
    st.global.f32 [%rd5], %f2;
    ret;
}
)";

// inplace(float* p): p[i] = p[i] * 3, one element per thread (ggml's in-place element-wise kernels).
const char* const kInplace = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry inplace(.param .u64 pp)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [pp];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mad.lo.u32 %r4, %r2, %r3, %r1;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, 0f40400000;
    st.global.f32 [%rd4], %f2;
    ret;
}
)";

// smid(unsigned* p): p[block] = %smid (one thread a block).
const char* const kSmid = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry smid(.param .u64 pp)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pp];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %smid;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    st.global.u32 [%rd4], %r3;
    ret;
}
)";

// atomic_chain(float* p, unsigned* counter): chain's race plus an atomic increment: not tried.
const char* const kAtomic = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry atomic_chain(.param .u64 pp, .param .u64 pc)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [pp];
    ld.param.u64 %rd6, [pc];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 6;
    add.u32 %r4, %r3, %r1;
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    add.f32 %f2, %f1, 0f3F800000;
    st.global.f32 [%rd3+256], %f2;
    atom.global.add.u32 %r5, [%rd6], 1;
    ret;
}
)";

constexpr unsigned kChainBlocks = 48;

struct Env {
  const char* name;
  std::string old;
  bool had;
  Env(const char* n, const char* v) : name(n) {
    const char* o = std::getenv(n);
    had = o != nullptr;
    if (had) old = o;
    if (v) setenv(n, v, 1);
    else unsetenv(n);
  }
  ~Env() {
    if (had) setenv(name, old.c_str(), 1);
    else unsetenv(name);
  }
};

const DeviceProfile& prof() {
  static const DeviceProfile p = load_gpu("nvidia/a10g");
  return p;
}

struct Run {
  std::vector<uint8_t> bytes;
  exec::LaunchStats st;
};

// A buffer of (kChainBlocks + 1) * 64 floats, row 0 = 0..63 and the rest a pattern a store would change, at `addr`.
void fill_chain(MemoryManager& mem, uint64_t addr) {
  std::vector<float> v((kChainBlocks + 1) * 64);
  for (size_t i = 0; i < v.size(); ++i) v[i] = i < 64 ? static_cast<float>(i) : -1000.0f - static_cast<float>(i);
  mem.write(addr, v.data(), v.size() * 4);
}

Run run_chain(MemoryManager& mem, uint64_t addr, const char* threads, uint32_t spin) {
  Env t("VGPU_THREADS", threads);
  static const auto m = ptx::parse(kChain);
  fill_chain(mem, addr);
  exec::LaunchConfig cfg;
  cfg.grid = {kChainBlocks, 1, 1};
  cfg.block = {64, 1, 1};
  Run r;
  r.st = exec::launch(m.entries[0], cfg, {arg64(addr), arg32(spin)}, mem, prof());
  r.bytes.resize((kChainBlocks + 1) * 64 * 4);
  mem.read(addr, r.bytes.data(), r.bytes.size());
  return r;
}

void same_stats(const exec::LaunchStats& a, const exec::LaunchStats& b) {
  VCHECK_EQ(a.blocks, b.blocks);
  VCHECK_EQ(a.warps, b.warps);
  VCHECK_EQ(a.instructions, b.instructions);
  VCHECK_EQ(a.thread_instructions, b.thread_instructions);
  VCHECK_EQ(a.global_loads, b.global_loads);
  VCHECK_EQ(a.global_stores, b.global_stores);
  VCHECK_EQ(a.global_bytes_read, b.global_bytes_read);
  VCHECK_EQ(a.global_bytes_written, b.global_bytes_written);
}

// The chain on [addr, ...) at several thread counts against one thread; returns how many trials were stopped.
uint64_t check_chain(MemoryManager& mem, uint64_t addr) {
  const Run ref = run_chain(mem, addr, "1", 200);
  // In order each row is the one before plus 1: row k holds i + k.
  std::vector<float> f(ref.bytes.size() / 4);
  std::memcpy(f.data(), ref.bytes.data(), ref.bytes.size());
  for (unsigned k = 0; k <= kChainBlocks; ++k)
    for (unsigned i = 0; i < 64; ++i) VCHECK_EQ(f[k * 64 + i], static_cast<float>(i + k));
  const uint64_t stopped0 = exec::ptx_exact_counts().stopped;
  for (const char* threads : {"2", "3", "4", "8"})
    for (int rep = 0; rep < 12; ++rep) {
      const Run r = run_chain(mem, addr, threads, 200);
      VCHECK(r.bytes == ref.bytes);
      same_stats(r.st, ref.st);
    }
  return exec::ptx_exact_counts().stopped - stopped0;
}

}  // namespace

VTEST(chain_on_ordinary_memory_is_the_one_thread_result) {
  MemoryManager mem{1 << 26};
  const uint64_t p = mem.alloc((kChainBlocks + 1) * 64 * 4);
  VCHECK(check_chain(mem, p) > 0);   // (the first trial of each thread count, at least, was stopped; the rest were held in order)
}

VTEST(chain_on_a_virtual_memory_mapping_is_the_one_thread_result) {
  MemoryManager mem{1 << 26};
  const uint64_t size = MemoryManager::kVmmGranularity;
  const uint64_t va = mem.reserve(4 * size, 0);
  const uint64_t h = mem.create_handle(size);
  mem.map(va + size, size, 0, h);
  mem.set_access(va + size, size, true, true);
  VCHECK(mem.spec_possible());
  // Near the mapping's end, so the stores the undo puts back are in the handle's chunks at an offset.
  VCHECK(check_chain(mem, va + 2 * size - (kChainBlocks + 1) * 64 * 4 - 4096) > 0);
}

VTEST(a_handle_mapped_twice_is_not_tried) {
  MemoryManager mem{1 << 26};
  const uint64_t size = MemoryManager::kVmmGranularity;
  const uint64_t va = mem.reserve(2 * size, 0);
  const uint64_t h = mem.create_handle(size);
  mem.map(va, size, 0, h);
  mem.map(va + size, size, 0, h);
  mem.set_access(va, 2 * size, true, true);
  VCHECK(!mem.spec_possible());
  const uint64_t trials0 = exec::ptx_exact_counts().trials;
  run_chain(mem, va, "4", 0);
  VCHECK_EQ(exec::ptx_exact_counts().trials, trials0);
}

VTEST(independent_blocks_commit_with_the_one_thread_bits) {
  MemoryManager mem{1 << 26};
  constexpr unsigned kN = 256 * 64;
  const uint64_t in = mem.alloc(kN * 4), out = mem.alloc(kN * 4);
  std::vector<float> v(kN);
  for (unsigned i = 0; i < kN; ++i) v[i] = static_cast<float>(i) * 0.25f - 7.0f;
  mem.write(in, v.data(), kN * 4);
  const auto m = ptx::parse(kIndep);
  exec::LaunchConfig cfg;
  cfg.grid = {256, 1, 1};
  cfg.block = {64, 1, 1};
  exec::LaunchStats ref;
  {
    Env t("VGPU_THREADS", "1");
    ref = exec::launch(m.entries[0], cfg, {arg64(in), arg64(out)}, mem, prof());
  }
  std::vector<float> want(kN);
  mem.read(out, want.data(), kN * 4);
  for (int rep = 0; rep < 2; ++rep) {   // (twice: the shadow must be clean for the second)
    const uint8_t zero = 0;
    mem.fill(out, &zero, 1, kN * 4);
    const auto c0 = exec::ptx_exact_counts();
    Env t("VGPU_THREADS", "4");
    const exec::LaunchStats st = exec::launch(m.entries[0], cfg, {arg64(in), arg64(out)}, mem, prof());
    const auto c1 = exec::ptx_exact_counts();
    VCHECK_EQ(c1.committed, c0.committed + 1);
    VCHECK_EQ(c1.stopped, c0.stopped);
    std::vector<float> got(kN);
    mem.read(out, got.data(), kN * 4);
    VCHECK(got == want);
    same_stats(st, ref);
  }
}

VTEST(an_in_place_update_commits_after_a_retry_by_word) {
  MemoryManager mem{1 << 26};
  constexpr unsigned kN = 512 * 64;
  const uint64_t p = mem.alloc(kN * 4);
  const auto m = ptx::parse(kInplace);
  exec::LaunchConfig cfg;
  cfg.grid = {512, 1, 1};
  cfg.block = {64, 1, 1};
  std::vector<float> v(kN), want(kN), got(kN);
  for (unsigned i = 0; i < kN; ++i) v[i] = static_cast<float>(i % 1000) - 3.5f;
  mem.write(p, v.data(), kN * 4);
  {
    Env t("VGPU_THREADS", "1");
    exec::launch(m.entries[0], cfg, {arg64(p)}, mem, prof());
  }
  mem.read(p, want.data(), kN * 4);
  for (int rep = 0; rep < 3; ++rep) {
    mem.write(p, v.data(), kN * 4);
    const auto c0 = exec::ptx_exact_counts();
    Env t("VGPU_THREADS", "4");
    exec::launch(m.entries[0], cfg, {arg64(p)}, mem, prof());
    const auto c1 = exec::ptx_exact_counts();
    VCHECK_EQ(c1.committed, c0.committed + 1);   // (by word every block has its own words: no real conflict)
    mem.read(p, got.data(), kN * 4);
    VCHECK(got == want);
  }
}

VTEST(smid_on_a_grid_larger_than_the_device_runs_in_order) {
  MemoryManager mem{1 << 26};
  const unsigned blocks = prof().limits.multiprocessors * 3;
  const uint64_t p = mem.alloc(blocks * 4);
  const auto m = ptx::parse(kSmid);
  exec::LaunchConfig cfg;
  cfg.grid = {blocks, 1, 1};
  cfg.block = {32, 1, 1};
  std::vector<uint32_t> want(blocks), got(blocks);
  {
    Env t("VGPU_THREADS", "1");
    exec::launch(m.entries[0], cfg, {arg64(p)}, mem, prof());
  }
  mem.read(p, want.data(), blocks * 4);
  for (int rep = 0; rep < 4; ++rep) {
    const uint8_t ones = 0xff;
    mem.fill(p, &ones, 1, blocks * 4);
    Env t("VGPU_THREADS", "4");
    exec::launch(m.entries[0], cfg, {arg64(p)}, mem, prof());
    mem.read(p, got.data(), blocks * 4);
    VCHECK(got == want);
  }
}

VTEST(atomics_and_the_switch_are_not_tried) {
  MemoryManager mem{1 << 26};
  const uint64_t p = mem.alloc((kChainBlocks + 1) * 64 * 4), c = mem.alloc(4);
  const auto m = ptx::parse(kAtomic);
  exec::LaunchConfig cfg;
  cfg.grid = {kChainBlocks, 1, 1};
  cfg.block = {64, 1, 1};
  const uint64_t trials0 = exec::ptx_exact_counts().trials, in_order0 = exec::ptx_exact_counts().in_order;
  {
    Env t("VGPU_THREADS", "4");
    fill_chain(mem, p);
    exec::launch(m.entries[0], cfg, {arg64(p), arg64(c)}, mem, prof());
  }
  {
    Env t("VGPU_THREADS", "4");
    Env x("VGPU_PTX_EXACT", "0");
    run_chain(mem, p, "4", 0);
  }
  VCHECK_EQ(exec::ptx_exact_counts().trials, trials0);
  VCHECK_EQ(exec::ptx_exact_counts().in_order, in_order0);
}

VTEST_MAIN
