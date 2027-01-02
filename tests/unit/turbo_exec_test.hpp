// SASS for sm_86 word by word, a cubin around it and a launch: what the CPU-turbo tests that go through the executor share (test_turbo_bf16.cpp: F2F;
// test_turbo_sfu.cpp: MUFU, FCHK, HFMA2). The encodings are those of tests/unit/test_sass_alu_runs.cpp. A kernel stores R1..R9 of every thread.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/sass.hpp"

namespace exec_test {
using vgpu::sass::Word;
constexpr unsigned kRZ = 255;
constexpr uint32_t kStride = 0x40;   // bytes a thread's results take

inline Word word(uint64_t hi, uint64_t op, unsigned rd, unsigned ra, uint64_t b) {
  Word w;
  w.hi = hi, w.lo = op | uint64_t{rd} << 16 | uint64_t{ra} << 24 | b << 32;
  return w;
}
inline Word movi(unsigned d, uint32_t imm) { return word(0x000fe20000000f00ull, 0x7802, d, 0, imm); }
inline Word lop3(unsigned d, unsigned a, unsigned b, unsigned lut) { return word(0x000fe200078e0000ull | lut << 8 | kRZ, 0x7212, d, a, b); }
inline Word imadi(unsigned d, unsigned a, uint32_t imm, unsigned c) { return word(0x000fe400078e0200ull | c, 0x7824, d, a, imm); }
inline Word imad(unsigned d, unsigned a, unsigned b, unsigned c) { return word(0x000fca00078e0200ull | c, 0x7224, d, a, b); }
inline Word shf_li(unsigned d, unsigned a, unsigned imm) { return word(0x000fe200000006ffull, 0x7819, d, a, imm); }
inline Word iadd3(unsigned d, unsigned a, unsigned b) { return word(0x000fc80007ffe000ull | kRZ, 0x7210, d, a, b); }
inline Word stg(unsigned a, unsigned k, unsigned off) {   // STG.E [Ra.64 + off], Rk
  Word w = word(0x000fe2000c101904ull, 0x7986, 0, a, k);
  w.lo |= uint64_t{off} << 40;
  return w;
}
// What every kernel starts with: R0 the thread number, R14:R15 the address of the thread's results, R1 noise that differs from lane to lane.
inline void begin(std::vector<Word>& c) {
  c.push_back(word(0x000e220000002100ull, 0x7919, 0, 0, 0));                                     // S2R R0, SR_TID.X
  c.push_back(word(0x000fc60000000f00ull, 0x7a02, 12, 0, 0x5800));                               // MOV R12, c[0x0][0x160]
  c.push_back(word(0x000fc60000000f00ull, 0x7a02, 13, 0, 0x5900));                               // MOV R13, c[0x0][0x164]
  c.push_back(word(0x000fe200078e0000ull | 12, 0x7825, 14, 0, kStride));                         // IMAD.WIDE.U32 R14, R0, kStride, R12
  c.push_back(imadi(1, 0, 0x9e3779b1u & 0x7fffffffu, kRZ));
  c.push_back(imad(1, 1, 1, 0));
  c.push_back(shf_li(6, 1, 13));
  c.push_back(lop3(1, 1, 6, 0x3c));
  c.push_back(imadi(1, 1, 0x2545f491u, 0));
}
// Rr = (Rr & and_m) | or_m, plus the thread number at bit 23 (an exponent that grows with the lane) if `ramp`. Uses R5 and R6.
inline void shape(std::vector<Word>& c, unsigned r, uint32_t and_m, uint32_t or_m, bool ramp) {
  c.push_back(movi(5, and_m));
  c.push_back(lop3(r, r, 5, 0xc0));
  c.push_back(movi(5, or_m));
  c.push_back(lop3(r, r, 5, 0xfc));
  if (ramp) {
    c.push_back(shf_li(6, 0, 23));
    c.push_back(iadd3(r, r, 6));
  }
}
// What every kernel ends with: R1..R9 stored, EXIT.
inline void end(std::vector<Word>& c) {
  for (unsigned r = 1; r <= 9; ++r) c.push_back(stg(14, r, 4 * r));
  c.push_back(word(0x000fea0003800000ull, 0x794d, 0, 0, 0));                                     // EXIT
}

// A cubin for sm_86 with one kernel `k` taking one 8-byte pointer.
template <class T>
void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
inline std::string make_cubin(const std::vector<Word>& code) {
  const std::string names("\0.shstrtab\0.text.k\0.nv.info.k\0", 31);
  std::string info;   // KPARAM_INFO: index, ordinal | offset << 16, size << 18
  put<uint8_t>(info, 4), put<uint8_t>(info, 0x17), put<uint16_t>(info, 12);
  put<uint32_t>(info, 0), put<uint32_t>(info, 0), put<uint32_t>(info, 8u << 18);
  std::string out(64, '\0');
  const uint64_t names_off = out.size();
  out += names;
  while (out.size() % 16) out.push_back('\0');
  const uint64_t text_off = out.size();
  for (const Word& w : code) put(out, w.lo), put(out, w.hi);
  const uint64_t info_off = out.size();
  out += info;
  while (out.size() % 8) out.push_back('\0');
  const uint64_t shoff = out.size();
  const auto shdr = [&](uint32_t name, uint32_t type, uint64_t off, uint64_t size) {
    put<uint32_t>(out, name), put<uint32_t>(out, type);
    put<uint64_t>(out, 0), put<uint64_t>(out, 0), put<uint64_t>(out, off), put<uint64_t>(out, size);
    put<uint32_t>(out, 0), put<uint32_t>(out, 0), put<uint64_t>(out, 16), put<uint64_t>(out, 0);
  };
  shdr(0, 0, 0, 0);
  shdr(1, 3, names_off, names.size());
  shdr(11, 1, text_off, 16 * code.size());
  shdr(19, 0x70000000, info_off, info.size());
  out[0] = 0x7f, out[1] = 'E', out[2] = 'L', out[3] = 'F', out[4] = 2, out[5] = 1, out[6] = 1, out[7] = 0x41, out[8] = 8;
  const uint16_t type = 2, machine = 190, shentsize = 64, shnum = 4, shstrndx = 1;
  const uint32_t flags = 0x06000002u | (86u << 8);
  std::memcpy(&out[16], &type, 2), std::memcpy(&out[18], &machine, 2);
  std::memcpy(&out[0x28], &shoff, 8), std::memcpy(&out[0x30], &flags, 4);
  std::memcpy(&out[0x3a], &shentsize, 2), std::memcpy(&out[0x3c], &shnum, 2), std::memcpy(&out[0x3e], &shstrndx, 2);
  return out;
}

inline std::vector<uint32_t> run(vgpu::sass::Module& m, vgpu::MemoryManager& mem, const vgpu::DeviceProfile& prof, uint32_t threads) {
  const uint32_t words = threads * kStride / 4;
  const uint64_t out = mem.alloc(words * 4);
  const std::vector<uint32_t> poison(words, 0x5a5a5a5au);
  mem.write(out, poison.data(), words * 4);
  vgpu::exec::LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {threads, 1, 1};
  std::vector<uint8_t> arg(8);
  std::memcpy(arg.data(), &out, 8);
  vgpu::sass::launch(m, "k", cfg, {arg}, mem, prof);
  std::vector<uint32_t> r(words);
  mem.read(out, r.data(), words * 4);
  mem.free(out);
  return r;
}
}  // namespace exec_test
