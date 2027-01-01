// The interpreter's results, bit for bit, instruction by instruction, against a recorded run of the
// build before the dispatch of its instructions was rewritten (amd/tools/ladder-to-switch.py, decode-time
// flags, hoisted lane-invariant operands): every instruction shape of the ISA corpora
// (amd/tests/data/isa_corpus*.txt, the ones test_gcn.cpp checks against llvm-objdump) is decoded and run
// once on a wave of pseudo-random registers, LDS and memory in four ways (any bits, small integers,
// floats with the special values among them, half the lanes off), and a digest of everything it left
// behind (registers, masks, LDS, memory, the instruction counts, or the text of the error it threw) is
// compared with amd/tests/data/same_bits_digests.txt.
//
// The digests were recorded from the baseline build (VGPU_SAME_BITS_UPDATE=<file> writes them). They
// depend on the host's libm for the transcendental instructions; if a different libm makes them differ
// on the instructions whose names say sin, cos, exp, log, rcp, rsq or sqrt, record them again from the
// commit before the change under test, never from the one being tested.
//
// Three digests were recorded after a fix, from the tree that has it (gfx1030's VOP3 v_ashrrev_i16, v_max_i16 and v_min_i16, lines 14927, 15810 and
// 15838): the baseline's digest of them was the text of "decoded but not implemented", and a real RX 6800 runs the instructions (the bench-amd probe
// workload p_pk16 uses all three and matches its host reference there). Nine more were recorded after the fix of issue #613, from the tree that has
// it: gfx1250's v_div_fmas_f32/f64 and v_div_fixup_f32/f64 with a clamp or an output modifier (lines 12493 to 12577), which the baseline wrote
// unclamped and unscaled. Twenty more were recorded after the integer clamp fix (test_amd_gcn_int_clamp), from the tree that has it: v_mad_i64_i32 and
// gfx1250's v_mad_co_i64_i32, whose scalar bit is bit 64 of the 65-bit result (the CDNA3 guide and an RX 6800) where the baseline wrote whether the
// sum overflowed, and integer instructions with the clamp bit (v_add_co_u32, v_sub_co_u32, v_subrev_nc_u32, v_mul_i32_i24, v_mad_i32_i24, v_mad_u16)
// that the baseline left unsaturated (lines 1230-1232, 3193-3195, 5072-5074, 7305, 9109, 12041, 12412, 12593, 12766-12768, 12770, 12775, 16046).
// Ninety-six more were recorded after the modifier audit (test_amd_gcn_mods), from the tree that has it: gfx90a's and gfx1030's v_min/v_max (f16,
// f32, packed, SDWA), which now take the guides' rule for -0 against +0 and for a NaN (the CDNA2 guide's pseudocode, and an RX 6800) where the
// baseline took the host's fmin and fmax (9 gfx90a lines in 5094-5304, 6 gfx1030 lines); gfx1250's v_div_scale_f32/f64 with a clamp
// or an output modifier, which the baseline wrote unmodified (lines 12755, 12757, 12761, 12762); and gfx1030's SDWA comparisons (v_cmp_*_sdwa,
// 77 lines; with the 6 above, the gfx1030 lines in 14958-15958), whose baseline digest was the text of "decoded but not implemented".
// Eight more were recorded after gfx950's f32 transcendentals moved to the RDNA2 functions the card matches (test_amd_gfx950_trans), from the tree that
// has it, with the values CI printed: v_exp_f32, v_log_f32, v_rcp_f32 (e32 and two e64), v_rcp_iflag_f32, v_rsq_f32 and v_sqrt_f32 in isa_corpus_gfx950.txt
// (digest lines 3081, 3147, 3471-3473, 3475, 3488 and 3491).
// A hundred and forty-six more were recorded 2026-12-24 with the values CI printed: 144 v_smfmac_* lines, whose A values both count when two indices name
// one place (an MI350X and an MI300X; amd/tests/hipcc/smfmac.cpp), and gfx950's v_sin_f32 and v_cos_f32, which are the RX 6800's (test_amd_gfx950_trans).
// A hundred and eighteen more the same day, with the values CI printed: gfx950's fp8 / bf8 v_mfma_* (48) and float v_smfmac_* (70) lines, which round by the
// rules fitted to an MI350X (test_amd_cdna3_card_matrix, docs/matrix-numerics.md).
// Sixty-four more were recorded after the high-half fix (test_amd_gcn_hi16), from the tree that has it: gfx1030's 16-bit VOP1, VOP2 and VOP3
// results (57 lines in 14869-16049: v_add_f16, v_fma_f16, v_add_nc_u16, v_cvt_f16_f32 and the rest), which keep the destination's high half as an RX
// 6800 does where the baseline zeroed it, and gfx90a's v_fma_f16 and v_div_fixup_f16 (7 lines in 4930-4971), which keep it as the CDNA2 guide says.
// Thirty-one more after the gfx1030 NaN rules (test_amd_gcn_nan), from the tree that has them: 20 gfx1030 lines in 14954-16019 whose result is a
// NaN (v_sub_f16/f32, v_div_fixup_f16/f32, v_fma_f32, v_min_f32, v_floor_f32, v_ceil_f32, v_frexp_mant_f32: now the cards' NaN) or a sine of a
// whole number of turns (v_sin_f32, now +0), and v_div_fixup_f16 on the other targets (11 lines: 1098, 3046-3047, 4930-4931, 6842-6844, 8653,
// 12637-12638), whose 0/y case now gives the guides' signed zero where the baseline gave the quotient's magnitude.
// Seven more after gfx1100 ran its VOP3 v_ashrrev_i16, v_max_i16 and v_min_i16 as gfx1030 does (lines 6229, 7083-7085, 7116-7118), whose
// baseline digest was the text of "decoded but not implemented".
// Nineteen more after the gfx1030 NaN rules reached the remaining forms (test_amd_gcn_nan2), from the tree that has them: 17 gfx1030 lines in
// 14871-16054 whose result is a NaN (SDWA v_add/v_sub/v_min_f16, v_dot2c_f32_f16, and the doubles v_ceil, v_trunc, v_fract, v_frexp_mant, v_mul,
// v_fma and v_div_fixup x4: now the cards' NaN), and v_cvt_f32_f64_e64 with a negated source on gfx950 and gfx90a (lines 3017 and 4906), which
// the baseline converted without its neg.
// One hundred and eight more after the cross-architecture census (test_amd_gcn_cross_arch, issues #721 to #724), from the tree that has it: the
// transcendentals' denormal flush (v_rcp, v_rsq, v_sqrt, v_exp, v_log, e32, e64 and DPP, every target), the sine and cosine's fraction of a turn
// (gfx90a, gfx1201, and gfx1250's DPP forms), and RDNA4's and gfx1100's minimum and maximum (v_min_num_f32, v_max3_num_f32, v_dual_max_num_f32
// and the rest of gfx1201's "_num" lines, gfx1100's v_pk_min_f16): the lines of those instructions in isa_corpus*.txt, and no others.
// Every other digest is the baseline's.
// Five more after gfx1030's v_rcp_f32 (e32, e64, iflag), v_rsq_f32 and v_sqrt_f32 became the RX 6800's bits (test_amd_rdna2_trans, issues #729 and #741), from the
// tree that has it: lines 15973, 15974, 15976, 15989 and 15993 of same_bits_digests.txt (isa_corpus_gfx1030.txt) (found by a run with VGPU_SAME_BITS_ALL=1: nothing else differed).
// MFMA digests re-recorded after the CDNA3 card model became the default for the binary16 K = 16 forms (v_mfma_f32_16x16x16_f16 on gfx942 and gfx950,
// v_mfma_f32_32x32x16_f16 on gfx950; #730, an MI300X and an MI350X card), from the tree that has it: the lines of those instructions in isa_corpus.txt,
// isa_corpus_gfx950.txt, isa_corpus_matrix_gfx942.txt and isa_corpus_matrix_gfx950.txt, and no others.
// 113 more MFMA digests re-recorded after the card-fitted models became the default (#730 and the MI300X/MI350X second session: the CDNA3 model for the binary16 K = 4, 8 and 32 shapes on gfx942 and gfx950, for the fp8 and bf8 same-format forms on gfx942, and the fused multiply-add chain for v_mfma_f32_32x32x2_f32 and v_mfma_f32_16x16x4_f32 on gfx942), from the tree that has them: only v_mfma lines of isa_corpus.txt, isa_corpus_gfx950.txt, isa_corpus_matrix_gfx942.txt and isa_corpus_matrix_gfx950.txt (the CI run printed every differing line; nothing else differed). The models reproduce the recorded card words on every finite vector, so the new digests are the correct ones.
// 208 more digests re-recorded 2026-12-17 from the CI run of the tree that has the bfloat16 / xf32 CDNA3 model with its two card rules on gfx942 and gfx950, the binary32 K = 1 (gfx942 and gfx950) and K = 2, 4 (gfx950) fused multiply-add chains, the mixed fp8 x bf8 forms on gfx942, gfx942's and gfx950's v_cvt_rpi_i32_f32 NaN, and the fp8 / bf8 conversion overflow rules (MI300X and MI350X words): lines of isa_corpus.txt (14), isa_corpus_gfx950.txt (12), isa_corpus_matrix_gfx942.txt (97) and isa_corpus_matrix_gfx950.txt (85); the run printed every differing line and nothing else differed.
// One more after gfx1030's v_exp_f32 became the RX 6800's bits (test_amd_rdna2_trans, issue #729): line 15646 (v_exp_f32_e32 v14, v14 of isa_corpus_gfx1030.txt), the only one.
// Two more after gfx1030's v_log_f32 became the RX 6800's bits and its v_sin_f32 of a tiny angle did too (test_amd_rdna2_trans_binades, issue #729): lines 15723 (v_log_f32_e32 v13, v13) and 15991 (v_sin_f32_e32 v16, v14) of isa_corpus_gfx1030.txt, the only two (the test reported 2 of 16806 differing).
// One more after gfx1030's v_cos_f32 became the RX 6800's bits for the operands of exponent fields 111 to 121 (test_amd_rdna2_trans_binades, issue #729): line 15574 (v_cos_f32_e32 v14, v14 of
// isa_corpus_gfx1030.txt), the only one; recorded from the tree that has it (the CI run of that tree gave 5e70d501 on both test_amd_gcn_same_bits and its simd_base form).
// Four more after sin and cos of gfx1030 and gfx950 moved to the one rule both cards match (test_amd_rdna2_trans, issue #729): lines 2997 (v_cos_f32_e32
// v35, v35) and 3490 (v_sin_f32_e32 v37, v35) of isa_corpus_gfx950.txt, and 15574 (v_cos_f32_e32 v14, v14) and 15991 (v_sin_f32_e32 v16, v14) of
// isa_corpus_gfx1030.txt, the only four; recorded with the values the CI run of that tree printed, the same on this test and its simd_base form.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "vgpu/amd_exec.hpp"
#include "vgpu/amd_gcn.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {

struct Corpus {
  const char* file;
  amd::gcn::Target target;
};
const Corpus kCorpora[] = {
    {"isa_corpus.txt", amd::gcn::Target::Gfx942},          {"isa_corpus_sopp_gfx942.txt", amd::gcn::Target::Gfx942},          {"isa_corpus_gfx950.txt", amd::gcn::Target::Gfx950},
    {"isa_corpus_gfx90a.txt", amd::gcn::Target::Gfx90a},  {"isa_corpus_gfx1100.txt", amd::gcn::Target::Gfx1100},
    {"isa_corpus_gfx1201.txt", amd::gcn::Target::Gfx1200}, {"isa_corpus_gfx1250.txt", amd::gcn::Target::Gfx1250},
    {"isa_corpus_gfx1030.txt", amd::gcn::Target::Gfx1030},
    // The matrix instructions (amd/tools/matrix-asm.py), every MFMA, SMFMAC and WMMA form the interpreter has, recorded from f81cc0c1.
    {"isa_corpus_matrix_gfx942.txt", amd::gcn::Target::Gfx942}, {"isa_corpus_matrix_gfx950.txt", amd::gcn::Target::Gfx950},
    {"isa_corpus_matrix_gfx1100.txt", amd::gcn::Target::Gfx1100}, {"isa_corpus_matrix_gfx1201.txt", amd::gcn::Target::Gfx1200},
    {"isa_corpus_matrix_gfx1250.txt", amd::gcn::Target::Gfx1250},
};

std::vector<std::string> lines_of(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw vtest::Failure("no fixture at " + path);
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) out.push_back(line);
  return out;
}

// Shapes the gfx1250 fuzz corpus holds that no assembler would write, which the digest does not cover: on the base
// commit (f81cc0c1) they took the probe down (the executor read the address operand of an LDS instruction that has
// none, off the end of an empty vector), so no base digest exists to record. They run, and are checked, in
// ds_instructions_without_an_address_fail_gracefully below.
bool skipped(const amd::gcn::Inst& in) {
  return in.name == "ds_nop" || in.name == "ds_consume" || in.name == "ds_append";
}

// One digest per instruction of the corpus (0 where the decoder refuses it), and the instruction texts.
void digest_corpus(const Corpus& c, std::vector<uint32_t>* digests, std::vector<std::string>* texts) {
  for (const std::string& line : lines_of(std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/" + c.file)) {
    if (line[0] == '#') continue;
    const size_t tab = line.find('\t');
    std::vector<uint8_t> code;
    std::istringstream words(line.substr(0, tab));
    for (std::string w; words >> w;) {
      const uint32_t v = static_cast<uint32_t>(std::stoul(w, nullptr, 16));
      for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>(v >> (8 * b)));
    }
    uint64_t d = 0;
    std::string text = line.substr(tab + 1);
    if (const char* only = std::getenv("VGPU_SAME_BITS_ONLY"); only && text.find(only) == std::string::npos) {
      digests->push_back(0);
      texts->push_back(text);
      continue;
    }
    if (std::getenv("VGPU_SAME_BITS_TRACE")) std::fprintf(stderr, "%s: %s\n", c.file, text.c_str());
    try {
      amd::gcn::Inst in = amd::gcn::decode(code, 0, 0, c.target);
      // (A branch the corpus holds goes where it was: send it elsewhere, so that taking it shows.)
      if (in.name.rfind("s_branch", 0) == 0 || in.name.rfind("s_cbranch", 0) == 0) in.target = 0x1000;
      if (skipped(in)) {
        digests->push_back(0);
        texts->push_back(text);
        continue;
      }
      const uint64_t seed = digests->size();
      // (An instruction that reads the clock gives a different digest every time: recorded as such, not compared.)
      bool stable = true;
      for (uint32_t flavour = 0; flavour < 4; ++flavour) {
        // (An LDS access with a wild address is a crash this probe must not meet: small integers only.)
        const uint32_t f = in.enc == amd::gcn::Enc::Ds ? 1 : flavour;
        const uint64_t x = amd::digest_instruction(in, c.target, seed + flavour, f);
        stable = stable && x == amd::digest_instruction(in, c.target, seed + flavour, f);
        d = d * 0x9E3779B97F4A7C15ull + x;
      }
      d ^= d >> 32;
      if (!stable) d = 0xFFFFFFFFu;
    } catch (const std::exception& e) {
      if (std::getenv("VGPU_SAME_BITS_TRACE")) std::fprintf(stderr, "   refused: %s\n", e.what());
    }
    digests->push_back(static_cast<uint32_t>(d));
    texts->push_back(text);
  }
}

}  // namespace

VTEST(every_instruction_of_the_isa_corpora_gives_the_recorded_bits) {
  // VGPU_SAME_BITS_REFERENCE=1: the matrix instructions the way they were worked out before the tile path (the reference must give the recorded bits too).
  if (const char* r = std::getenv("VGPU_SAME_BITS_REFERENCE"); r && *r == '1') amd::set_matrix_fast_path(false);
  const std::string golden_path = std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/same_bits_digests.txt";
  if (const char* update = std::getenv("VGPU_SAME_BITS_UPDATE"); update && *update) {
    std::ofstream out(update);
    for (const Corpus& c : kCorpora) {
      std::vector<uint32_t> digests;
      std::vector<std::string> texts;
      digest_corpus(c, &digests, &texts);
      out << "# " << c.file << " " << digests.size() << "\n";
      char buf[16];
      for (uint32_t d : digests) {
        std::snprintf(buf, sizeof buf, "%08x\n", d);
        out << buf;
      }
    }
    std::fprintf(stderr, "same-bits digests written to %s\n", update);
    return;
  }
  const std::vector<std::string> golden = lines_of(golden_path);
  size_t at = 0, checked = 0, wrong_total = 0, nonzero = 0;
  std::string report;
  for (const Corpus& c : kCorpora) {
    if (at >= golden.size() || golden[at].rfind(std::string("# ") + c.file, 0) != 0)
      throw vtest::Failure(std::string("same_bits_digests.txt has no section for ") + c.file);
    const size_t n = std::stoul(golden[at].substr(golden[at].rfind(' ') + 1));
    ++at;
    std::vector<uint32_t> digests;
    std::vector<std::string> texts;
    digest_corpus(c, &digests, &texts);
    if (digests.size() != n) throw vtest::Failure(std::string(c.file) + " has a different number of instructions than the digests");
    size_t wrong = 0;
    for (size_t i = 0; i < n; ++i, ++at) {
      char buf[16];
      std::snprintf(buf, sizeof buf, "%08x", digests[i]);
      ++checked;
      nonzero += digests[i] != 0;
      if (golden[at] != buf && golden[at] != "ffffffff" && digests[i] != 0xFFFFFFFFu && ++wrong <= 100000u) report += std::string("\n  L") + std::to_string(at + 1) + " " + c.file + ": " + texts[i] + ": got " + buf + ", recorded " + golden[at];
    }
    wrong_total += wrong;
  }
  VCHECK(nonzero > 10000);   // most shapes ran (or threw a definite error), not all refused
  if (wrong_total)
    throw vtest::Failure(std::to_string(wrong_total) + " of " + std::to_string(checked) + " instructions differ from the recorded bits:" + report);
}

// ds_nop does nothing; ds_append and ds_consume (the wave-wide counters, which origin/main's guide sweep models) run. None may read an
// address operand the decoder did not give them (a segfault in the build this test was added to).
VTEST(ds_instructions_without_an_address_run_without_reading_one) {
  struct Case {
    const char* name;
    uint32_t word0;
    bool has_vdst;
  };
  const Case cases[] = {{"ds_nop", 0xD8500000u, false}, {"ds_consume", 0xD8F40000u, true}, {"ds_append", 0xD8F80000u, true}};
  const amd::gcn::Target targets[] = {amd::gcn::Target::Gfx1030, amd::gcn::Target::Gfx1100, amd::gcn::Target::Gfx1200,
                                      amd::gcn::Target::Gfx1250};
  size_t checked = 0;
  for (amd::gcn::Target t : targets)
    for (const Case& c : cases)
      for (uint32_t vdst : {0u, 5u, 0xC9u}) {
        const uint32_t word1 = c.has_vdst ? vdst << 24 : 0u;
        std::vector<uint8_t> code;
        for (uint32_t v : {c.word0, word1})
          for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>(v >> (8 * b)));
        amd::gcn::Inst in;
        try {
          in = amd::gcn::decode(code, 0, 0, t);
        } catch (const std::exception&) {
          continue;   // (an architecture without the instruction)
        }
        if (in.name != c.name) continue;
        for (uint32_t flavour = 0; flavour < 4; ++flavour) {
          std::string error;
          amd::digest_instruction(in, t, 7 + flavour, flavour, &error);
          VCHECK(error.empty());
          ++checked;
        }
      }
  VCHECK(checked >= 36);   // (the three instructions, three registers, four flavours, on at least one architecture)
}

VTEST_MAIN
