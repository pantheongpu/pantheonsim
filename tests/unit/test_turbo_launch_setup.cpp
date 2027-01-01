// Round 15, the launch path (enterprise docs/ergo-launch.md, turbo/patches/0025-launch-setup.patch). Two things, both held to "same values as before":
//
//  * LDC from constant bank 0 (the tier's h_ldc): the handler now reads the launch's own buffer for bank 0, once for the warp when the load has no
//    index register. Checked here against the words a plain `MOV R, c[0x0][off]` reads (another handler, and Runner::cbank32 in the interpreter),
//    for every size, aligned and not, with an index register that differs from lane to lane, past the end of the bank (zero) and with an address
//    that wraps in the bank's 64 KiB, and against the fields a launch is known to put in bank 0 (the block's and the grid's sizes, the parameter).
//  * The launch set-up kept between launches (Module::KernelStatics, the kernel's place in the module): launches of two modules whose kernels share
//    a name, in turns and through one name string, each run their own module's code; an unknown name is still refused.
//
// ctest runs this three times: as is, with VGPU_TIER=0 (the interpreter's LDC is the rule the handler must give) and with VGPU_LAUNCH_SETUP=0 (the
// set-up worked out by every launch, as before the patch). Every run makes the same checks.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "turbo_exec_test.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace exec_test;

namespace {

// LDC<size> Rd, c[0x0][Ra + off] for sm_86 (the words of nvidia/tests/data/sass/sm_86.txt: the size is three bits at bit 9 of the high word,
// the offset sixteen bits at bit 38 of the low one; Ra = 255 is "no index register").
Word ldc(unsigned size, unsigned d, unsigned a, uint32_t off) { return word(0x000e220000000000ull | uint64_t{size} << 9, 0x7b82, d, a, uint64_t{off} << 6); }
Word mov_c0(unsigned d, uint32_t off) { return word(0x000fc60000000f00ull, 0x7a02, d, 0, uint64_t{off} << 6); }
Word movi_w(unsigned d, uint32_t imm) { return movi(d, imm); }

const char* const kSizeName[6] = {".U8", ".S8", ".U16", ".S16", "", ".64"};

uint32_t extend(unsigned size, uint32_t v) {
  switch (size) {
    case 0: return v & 0xffu;
    case 1: return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v)));
    case 2: return v & 0xffffu;
    case 3: return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v)));
    default: return v;
  }
}

std::string hex(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(v));
  return b;
}

struct Rig {
  MemoryManager mem{1 << 26};
  const DeviceProfile prof = load_gpu("nvidia/a10");   // sm_86
};

// One kernel, 64 or 40 threads (two warps, the second one's lanes numbered on, whole or of 8 threads):
//   R10 = (tid & 3) * 4 + radd                       an index that differs from lane to lane
//   R1  = LDC<size> c[0x0][R10 + base + bo - radd]   the indexed load
//   R2  = LDC<size> c[0x0][base + 4 + bo]            the load with no index register (radd 0), or with R11 = 4 + radd, the same in every lane
//   R3..R7 = MOV c[0x0][base + 0, 4, 8, 12, 16]      the words themselves
//   R8:R9 = LDC.64 c[0x0][R10 + base - radd]         the indexed pair
// `radd` moves the index and the offset apart by the same amount, so that the sum wraps in the bank (0x10000) or the index is negative.
struct Case {
  unsigned size;      // 0..4 (the pair is always made too)
  uint32_t base;      // a multiple of 4
  unsigned bo;        // byte within the word (0 for the 32-bit form)
  uint32_t radd;      // 0, 0x10000 (wraps), 0xfffffff8 (a negative index), 0x10 (a negative offset)
};

void run_case(Rig& rig, const Case& k) {
  const uint32_t off_i = (k.base + k.bo - k.radd) & 0xffffu;   // the encoded offset of the indexed load (16 bits)
  const uint32_t off_p = (k.base - k.radd) & 0xffffu;
  std::vector<Word> c;
  begin(c);
  c.push_back(movi_w(5, 3));
  c.push_back(lop3(10, 0, 5, 0xc0));    // R10 = tid & 3
  c.push_back(shf_li(10, 10, 2));       // * 4
  c.push_back(movi_w(5, k.radd));
  c.push_back(iadd3(10, 10, 5));
  // The second load: no index register, or (when the index is moved) an index register that is the same in every lane, R11 = 4 + radd.
  const bool uni = k.radd != 0;
  const uint32_t off_u = (k.base + k.bo - k.radd) & 0xffffu;
  c.push_back(movi_w(11, 4 + k.radd));
  const Word li = ldc(k.size, 1, 10, off_i), lc = uni ? ldc(k.size, 2, 11, off_u) : ldc(k.size, 2, kRZ, k.base + 4 + k.bo), lp = ldc(5, 8, 10, off_p);
  // (the words are LDCs of the forms meant: a field that moved in the decoder fails here, not in the values)
  // (the offset beside an index register is a signed sixteen bits, and nvdisasm prints it so)
  const auto plus = [](uint32_t off) { return !off ? std::string() : off < 0x8000 ? "+" + hex(off) : "+-" + hex(0x10000 - off); };
  const std::string want_i = std::string("LDC") + kSizeName[k.size] + " R1, c[0x0][R10" + plus(off_i) + "]";
  const std::string want_c = std::string("LDC") + kSizeName[k.size] + " R2, c[0x0][" + (uni ? "R11" + plus(off_u) : hex(k.base + 4 + k.bo)) + "]";
  const std::string want_p = std::string("LDC.64 R8, c[0x0][R10") + plus(off_p) + "]";
  if (sass::to_text(sass::decode(li, 0, 86)) != want_i) throw vtest::Failure("built \"" + sass::to_text(sass::decode(li, 0, 86)) + "\", not \"" + want_i + "\"");
  if (sass::to_text(sass::decode(lc, 0, 86)) != want_c) throw vtest::Failure("built \"" + sass::to_text(sass::decode(lc, 0, 86)) + "\", not \"" + want_c + "\"");
  if (sass::to_text(sass::decode(lp, 0, 86)) != want_p) throw vtest::Failure("built \"" + sass::to_text(sass::decode(lp, 0, 86)) + "\", not \"" + want_p + "\"");
  c.push_back(li);
  c.push_back(lc);
  for (unsigned j = 0; j < 5; ++j) c.push_back(mov_c0(3 + j, k.base + 4 * j));
  c.push_back(lp);
  end(c);
  const std::string image = make_cubin(c);
  std::shared_ptr<sass::Module> m = sass::load(reinterpret_cast<const uint8_t*>(image.data()), image.size(), rig.mem, rig.prof);
  for (int pass = 0; pass < 3; ++pass) {   // (the second and third launches take the kept set-up; the third has a warp of 8 threads)
    const uint32_t threads = pass == 2 ? 40 : 64;
    const std::vector<uint32_t> r = run(*m, rig.mem, rig.prof, threads);
    for (uint32_t t = 0; t < threads; ++t) {
      const uint32_t* v = &r[t * (kStride / 4)];   // v[n] is Rn
      const uint32_t* T = v + 3;                   // the five words from base
      const std::string where = "size " + std::to_string(k.size) + " base " + hex(k.base) + " byte " + std::to_string(k.bo) + " radd " + hex(k.radd) +
                                " thread " + std::to_string(t) + " launch " + std::to_string(pass);
      const unsigned i = t & 3;
      const uint32_t want1 = extend(k.size, T[i] >> (8 * k.bo)), want2 = extend(k.size, T[1] >> (8 * k.bo));
      if (v[1] != want1) throw vtest::Failure(where + ": the indexed LDC gave " + hex(v[1]) + ", the word says " + hex(want1));
      if (v[2] != want2) throw vtest::Failure(where + ": the LDC all lanes make alike gave " + hex(v[2]) + ", the word says " + hex(want2));
      if (v[8] != T[i] || v[9] != T[i + 1])
        throw vtest::Failure(where + ": LDC.64 gave " + hex(v[8]) + " " + hex(v[9]) + ", the words say " + hex(T[i]) + " " + hex(T[i + 1]));
      // What a launch puts in bank 0 before sm_90: the block's size at 0x0, the grid's at 0xc; nothing past the bank's end.
      if (k.base == 0 && !(T[0] == threads && T[1] == 1 && T[2] == 1 && T[3] == 1 && T[4] == 1))
        throw vtest::Failure(where + ": bank 0 does not start with the block's and the grid's sizes");
      if (k.base == 0x4000 && (T[0] | T[1] | T[2] | T[3] | T[4]))
        throw vtest::Failure(where + ": a word past the end of bank 0 is not zero");
    }
    // The parameter (the address the results went to) is in the bank, at the kernel's parameter offset: thread 0's results start there.
    if (k.base == 0x160 && r[3] == 0 && r[4] == 0) throw vtest::Failure("the parameter's words read as zero");
  }
  sass::unload(*m, rig.mem);
}

// A kernel that stores `value` in R1 of every thread (and the noise of begin() in none: R1 is overwritten).
std::string const_kernel(uint32_t value) {
  std::vector<Word> c;
  begin(c);
  c.push_back(movi_w(1, value));
  for (unsigned r = 2; r <= 9; ++r) c.push_back(movi_w(r, value + r));
  end(c);
  return make_cubin(c);
}

uint32_t launch_named(sass::Module& m, const std::string& name, Rig& rig) {
  const uint64_t out = rig.mem.alloc(32 * kStride);
  exec::LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {32, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &out, 8);
  sass::launch(m, name, cfg, {arg}, rig.mem, rig.prof);
  uint32_t v[2];
  rig.mem.read(out + 31 * kStride, v, 8);   // the last thread's R0 slot (unwritten) and R1
  rig.mem.free(out);
  return v[1];
}

}  // namespace

VTEST(ldc_from_bank_0_reads_the_words_a_mov_reads_for_every_size_and_address) {
  setenv("VGPU_THREADS", "1", 1);
  Rig rig;
  for (uint32_t base : {0x0u, 0x160u, 0x210u, 0x4000u})   // the launch's fields, the parameter, across the end of the bank (0x220 on sm_86), far past it
    for (uint32_t radd : {0u, 0x10000u, 0xfffffff8u, 0x10u})   // (0x10: the encoded offset is negative for the first two bases)
      for (unsigned size = 0; size < 5; ++size)
        for (unsigned bo = 0; bo < 4; ++bo) {
          if (size == 4 && bo) continue;            // the 32-bit form is aligned
          if ((size == 2 || size == 3) && (bo & 1)) continue;   // so are the 16-bit ones
          run_case(rig, Case{size, base, bo, radd});
        }
}

VTEST(kernels_of_two_modules_that_share_a_name_each_run_their_own_code) {
  Rig rig;
  const std::string a = const_kernel(0x11111111u), b = const_kernel(0x22222222u);
  std::shared_ptr<sass::Module> ma = sass::load(reinterpret_cast<const uint8_t*>(a.data()), a.size(), rig.mem, rig.prof);
  std::shared_ptr<sass::Module> mb = sass::load(reinterpret_cast<const uint8_t*>(b.data()), b.size(), rig.mem, rig.prof);
  const std::string name = "k", other = "not_there";   // one name string for both modules: the kept place must be the module's, not the string's
  for (int i = 0; i < 6; ++i) {
    sass::Module& m = (i % 3 == 1) ? *mb : *ma;   // a b a a b a
    const uint32_t want = (i % 3 == 1) ? 0x22222222u : 0x11111111u;
    const uint32_t got = launch_named(m, name, rig);
    if (got != want) throw vtest::Failure("launch " + std::to_string(i) + " ran the other module's kernel: " + hex(got));
    bool refused = false;
    try {
      launch_named(m, other, rig);
    } catch (const Error&) {
      refused = true;
    }
    if (!refused) throw vtest::Failure("a kernel name the module does not have was launched");
  }
  // A module loaded after another was unloaded (it may sit where that one sat): its own code again.
  sass::unload(*ma, rig.mem);
  ma.reset();
  const std::string c = const_kernel(0x33333333u);
  std::shared_ptr<sass::Module> mc = sass::load(reinterpret_cast<const uint8_t*>(c.data()), c.size(), rig.mem, rig.prof);
  if (const uint32_t got = launch_named(*mc, name, rig); got != 0x33333333u) throw vtest::Failure("the module loaded last ran " + hex(got));
  if (const uint32_t got = launch_named(*mb, name, rig); got != 0x22222222u) throw vtest::Failure("the second module ran " + hex(got));
  // What the kernel's statics hold for these modules: no Tensor Memory handshake symbols (they are sm_86 images), no device heap.
  const sass::Module::KernelStatics* ks = mb->statics_slots ? mb->statics_slots[0].load() : nullptr;
  if (!ks) throw vtest::Failure("a launched kernel has no statics");
  if (ks->alloc_handshake != ~0u || ks->alloc_mbar != ~0u || ks->heap_externs) throw vtest::Failure("the kept set-up of a plain sm_86 kernel is not the plain one");
  const char* sw = std::getenv("VGPU_LAUNCH_SETUP");
  if (sass::Module::launch_setup_kept() != !(sw && sw[0] == '0')) throw vtest::Failure("VGPU_LAUNCH_SETUP is not what launch_setup_kept() says");
  sass::unload(*mb, rig.mem);
  sass::unload(*mc, rig.mem);
}

VTEST_MAIN
