// Unit tests for the PTX lexer/parser subset.
#include "vgpu/ptx/parser.hpp"

#include <fstream>
#include <memory>
#include <sstream>

#include "vgpu/error.hpp"
#include "vtest.hpp"

using namespace vgpu::ptx;
using vgpu::Err;
using vgpu::Error;

namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path);
  VCHECK(f.good());
  std::ostringstream os;
  os << f.rdbuf();
  return os.str();
}

// PTX requires every register to be declared, and an undeclared %name is a
// special register rather than a register -- so these fixtures declare the
// usual files up front instead of relying on names springing into existence.
std::string wrap_kernel(const std::string& body, const std::string& params = "") {
  return ".version 8.3\n.target sm_90\n.address_size 64\n.visible .entry k(" + params + ")\n{\n" +
         ".reg .b32 %r<16>;\n.reg .b64 %rd<16>;\n.reg .f32 %f<16>;\n.reg .f64 %fd<16>;\n"
         ".reg .b16 %rs<16>;\n.reg .pred %p<16>;\n" + body + "\n}\n";
}

}  // namespace

VTEST(parses_reference_vector_add) {
  Module m = parse(read_file(VGPU_KERNEL_DIR "/vector_add.ptx"));
  VCHECK_EQ(m.version, "8.3");
  VCHECK_EQ(m.target, "sm_90");
  VCHECK_EQ(m.address_size, 64u);
  VCHECK_EQ(m.entries.size(), size_t{1});

  const EntryFn& fn = m.entries[0];
  VCHECK_EQ(fn.name, "vecAdd");
  VCHECK_EQ(fn.params.size(), size_t{4});
  VCHECK_EQ(fn.params[0].name, "vecAdd_param_0");
  VCHECK_EQ(fn.params[0].ty.bytes(), 8u);
  VCHECK_EQ(fn.params[3].ty.bytes(), 4u);
  VCHECK_EQ(fn.body.size(), size_t{22});

  // Spot-check a few decoded instructions.
  VCHECK(std::holds_alternative<OpLd>(fn.body[0].op));
  VCHECK(std::get<OpLd>(fn.body[0].op).space == Space::Param);
  VCHECK(std::holds_alternative<OpMadLo>(fn.body[7].op));
  VCHECK(std::holds_alternative<OpSetp>(fn.body[8].op));
  const Instr& bra = fn.body[9];
  VCHECK(bra.has_pred);
  VCHECK(!bra.pred_negated);
  VCHECK_EQ(bra.pred, "%p1");
  VCHECK_EQ(std::get<OpBra>(bra.op).target, size_t{21});  // label points at ret
  VCHECK(std::holds_alternative<OpRet>(fn.body[21].op));
  // %p0/%p1 declared via .reg .pred %p<2>
  VCHECK(fn.reg_decls.count("%p1") == 1);
}

VTEST(special_registers_decoded) {
  Module m = parse(wrap_kernel("mov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %laneid;\nret;"));
  auto& body = m.entries[0].body;
  VCHECK(std::get<SregOperand>(std::get<OpMov>(body[0].op).src).reg == Sreg::CtaidX);
  VCHECK(std::get<SregOperand>(std::get<OpMov>(body[1].op).src).reg == Sreg::LaneId);
}

VTEST(float_hex_immediates) {
  Module m = parse(wrap_kernel("mov.f32 %f1, 0f3F800000;\nret;"));
  auto imm = std::get<ImmFloatBits>(std::get<OpMov>(m.entries[0].body[0].op).src);
  VCHECK_EQ(imm.bits, 0x3F800000ull);
  VCHECK_EQ(imm.width, 32u);
}

VTEST(negative_offsets_and_immediates) {
  Module m = parse(wrap_kernel("ld.global.f32 %f1, [%rd1+-8];\nmov.s32 %r1, -5;\nret;"));
  VCHECK_EQ(std::get<OpLd>(m.entries[0].body[0].op).addr.offset, int64_t{-8});
  VCHECK_EQ(std::get<ImmInt>(std::get<OpMov>(m.entries[0].body[1].op).src).value, int64_t{-5});
}

VTEST(unsupported_instruction_names_kernel_and_line) {
  // Spelled out rather than wrapped, so the line the diagnostic reports is
  // visible here and does not move when the fixture's prelude changes.
  auto err = VCAPTURE(Error, parse(".version 8.3\n"                                    // 1
                                   ".target sm_90\n"                                   // 2
                                   ".address_size 64\n"                                // 3
                                   ".visible .entry k()\n"                             // 4
                                   "{\n"                                               // 5
                                   ".reg .f32 %f<4>;\n"                                // 6
                                   ".reg .b64 %rd<4>;\n"                               // 7
                                   "wmma.load.a.sync.aligned.m8n8k4.row.f16 {%f1}, [%rd1];\n"  // 8
                                   "ret;\n}\n"));
  VCHECK(err.code() == Err::UnsupportedPtx);
  VCHECK_CONTAINS(err.what(), "wmma.load");
  VCHECK_CONTAINS(err.what(), "kernel 'k'");
  VCHECK_CONTAINS(err.what(), "line 8");
}

VTEST(an_unknown_special_register_is_not_silently_a_register) {
  // %lanemask_le used to fall through to an ordinary register, which nothing
  // had written -- so it read as zero and CUB's radix sort ranked every lane at
  // zero and stored four bytes below its shared array. An unimplemented special
  // register has to say so.
  //
  // The example used to be a real register not yet implemented, and the test
  // kept outliving its examples: %total_smem_size, then %clusterid, then
  // %current_graph_exec. Every special register the PTX ISA defines is now
  // either implemented or refused by name, so the example is a name no
  // register has.
  auto err = VCAPTURE(Error, parse(wrap_kernel("mov.u64 %rd1, %not_a_special_register;\nret;")));
  VCHECK(err.code() == Err::UnsupportedPtx);
  VCHECK_CONTAINS(err.what(), "%not_a_special_register");
}

VTEST(registers_with_no_honest_value_are_refused_by_name) {
  // The performance-monitor counters, 32- and 64-bit: VirtualGPU has no
  // timing model, so they have nothing to count.
  for (const char* r : {"%pm0", "%pm7", "%pm0_64", "%pm3_64", "%pm7_64"}) {
    const bool wide = std::string(r).size() > 4;
    auto err = VCAPTURE(Error, parse(wrap_kernel(std::string("mov.u") + (wide ? "64 %rd1, " : "32 %r1, ") +
                                                 r + ";\nret;")));
    VCHECK(err.code() == Err::UnsupportedPtx);
    VCHECK_CONTAINS(err.what(), r);
    VCHECK_CONTAINS(err.what(), "performance-monitor counter");
  }
  // %pm8 is no register at all, and is refused as an unknown one.
  auto pm8 = VCAPTURE(Error, parse(wrap_kernel("mov.u32 %r1, %pm8;\nret;")));
  VCHECK(pm8.code() == Err::UnsupportedPtx);
  VCHECK(std::string(pm8.what()).find("performance-monitor") == std::string::npos);
}

VTEST(current_graph_exec_is_a_special_register) {
  // cudaGetCurrentGraphExec(): the device graph a kernel runs in, now that
  // device-side graph launch exists (it used to be refused by name).
  Module m = parse(wrap_kernel("mov.u64 %rd1, %current_graph_exec;\nret;"));
  const auto& body = m.entries.at(0).body;
  bool found = false;
  for (const auto& ins : body)
    if (const auto* mov = std::get_if<OpMov>(&ins.op))
      if (const auto* sr = std::get_if<SregOperand>(&mov->src)) found = sr->reg == Sreg::CurrentGraphExec;
  VCHECK(found);
}

VTEST(aggr_smem_size_needs_sm_90_and_ptx_8_1) {
  // As ptxas has it: an RTX 3060's driver refused an sm_86 module reading it.
  const std::string body = ".reg .b32 %r<2>;\nmov.u32 %r1, %aggr_smem_size;\nret;\n}\n";
  auto module = [&](const char* version, const char* target) {
    return std::string(".version ") + version + "\n.target " + target +
           "\n.address_size 64\n.visible .entry k()\n{\n" + body;
  };
  auto old_target = VCAPTURE(Error, parse(module("8.1", "sm_86")));
  VCHECK_CONTAINS(old_target.what(), "requires .target sm_90 or higher");
  auto old_isa = VCAPTURE(Error, parse(module("8.0", "sm_90")));
  VCHECK_CONTAINS(old_isa.what(), "requires PTX ISA .version 8.1 or later");
  Module m = parse(module("8.1", "sm_90a"));
  VCHECK_EQ(m.entries.size(), size_t{1});
}

VTEST(lane_masks_are_the_masks_they_name) {
  Module m = parse(wrap_kernel("mov.u32 %r1, %lanemask_le;\n"
                               "mov.u32 %r2, %lanemask_lt;\n"
                               "mov.u32 %r3, %lanemask_gt;\n"
                               "mov.u32 %r4, %lanemask_ge;\n"
                               "mov.u32 %r5, %lanemask_eq;\nret;"));
  const auto& body = m.entries[0].body;
  VCHECK_EQ(body.size(), size_t{6});
  VCHECK(std::get<SregOperand>(std::get<OpMov>(body[0].op).src).reg == Sreg::LaneMaskLe);
  VCHECK(std::get<SregOperand>(std::get<OpMov>(body[4].op).src).reg == Sreg::LaneMaskEq);
}

VTEST(shared_memory_declarations_parse) {
  Module m = parse(wrap_kernel(".shared .align 4 .b8 buf[512];\n"
                               "st.shared.u32 [%rd1], %r1;\nret;"));
  const EntryFn& fn = m.entries[0];
  VCHECK_EQ(fn.shared.size(), size_t{1});
  VCHECK_EQ(fn.shared.at("buf").size, 512u);
  VCHECK_EQ(fn.static_shared_size, 512u);
  VCHECK(std::get<OpSt>(fn.body[0].op).space == Space::Shared);
}

VTEST(dynamic_shared_memory_sits_above_static) {
  Module m = parse(".version 8.3\n.target sm_90\n.address_size 64\n"
                   ".extern .shared .align 8 .b8 dyn[];\n"
                   ".visible .entry k()\n{\n.shared .align 4 .b8 st[256];\nret;\n}\n");
  const EntryFn& fn = m.entries[0];
  VCHECK_EQ(fn.static_shared_size, 256u);
  VCHECK(fn.uses_dynamic_shared);
  VCHECK_EQ(fn.shared.at("dyn").offset, 256u);
}

VTEST(undefined_label_is_parse_error) {
  auto err = VCAPTURE(Error, parse(wrap_kernel("bra NOWHERE;\nret;")));
  VCHECK(err.code() == Err::PtxParse);
  VCHECK_CONTAINS(err.what(), "NOWHERE");
}

VTEST(bad_syntax_reports_line) {
  auto err = VCAPTURE(Error, parse(".version 8.3\n.target sm_90\n.address_size 64\n.entry k {\nadd.f32 %f1 %f2;\n}\n"));
  VCHECK(err.code() == Err::PtxParse);
  VCHECK_CONTAINS(err.what(), "line 5");
}

VTEST(predicate_negation) {
  Module m = parse(wrap_kernel("setp.eq.s32 %p1, %r1, 0;\n@!%p1 bra DONE;\nmov.u32 %r2, 1;\nDONE:\nret;"));
  const Instr& bra = m.entries[0].body[1];
  VCHECK(bra.has_pred);
  VCHECK(bra.pred_negated);
  VCHECK_EQ(std::get<OpBra>(bra.op).target, size_t{3});
}

VTEST(comments_are_skipped) {
  Module m = parse(wrap_kernel("// line comment\n/* block\ncomment */ ret;"));
  VCHECK_EQ(m.entries[0].body.size(), size_t{1});
}

VTEST(only_64bit_address_size_supported) {
  auto err = VCAPTURE(Error, parse(".version 8.3\n.target sm_90\n.address_size 32\n"));
  VCHECK(err.code() == Err::UnsupportedPtx);
}

// nvcc emits a prototype ahead of the definition whenever something refers to
// a kernel before it appears -- taking its address, for instance, which is
// exactly what NVRTC's name expressions compile to.
VTEST(entry_prototype_is_a_declaration_not_a_definition) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".visible .entry k(\n.param .u64 k_param_0\n)\n;\n"
      ".visible .entry k(\n.param .u64 k_param_0\n)\n{\nret;\n}\n");
  VCHECK_EQ(m.entries.size(), size_t{1});
  VCHECK_EQ(m.entries[0].name, std::string("k"));
  VCHECK_EQ(m.entries[0].body.size(), size_t{1});
}

// The lexer gives numbers and identifiers the same token kind, so a scalar
// initialiser is one character away from being mistaken for a symbol -- which
// silently zeroed every initialised global the first time this was written.
VTEST(global_scalar_initialiser_is_not_a_symbol) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".global .align 4 .u32 answer = 42;\n"
      ".global .align 4 .f32 one = 0f3F800000;\n"
      ".visible .entry k()\n{\nret;\n}\n");
  VCHECK_EQ(m.globals.size(), size_t{2});
  VCHECK(m.globals[0].init_symbols.empty());
  VCHECK_EQ(m.globals[0].init.size(), size_t{4});
  VCHECK_EQ(int(m.globals[0].init[0]), 42);
  VCHECK(m.globals[1].init_symbols.empty());
  VCHECK_EQ(m.globals[1].init.size(), size_t{4});
  // 1.0f, little-endian: the float literal is its bits, not 0.
  VCHECK_EQ(int(m.globals[1].init[2]), 0x80);
  VCHECK_EQ(int(m.globals[1].init[3]), 0x3F);
}

// A __managed__ variable is ".attribute(.managed)" before the type, and
// ".attribute(.unified(...))" names one across devices: both parse, the first
// flags the global, and neither changes its layout or initialiser.
VTEST(managed_global_attribute) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".global .attribute(.managed) .align 4 .u32 counter = 5;\n"
      ".global .attribute(.unified(19, 95)) .align 8 .b8 table[16];\n"
      ".global .align 4 .u32 plain;\n"
      ".visible .entry k()\n{\nret;\n}\n");
  VCHECK_EQ(m.globals.size(), size_t{3});
  VCHECK(m.globals[0].managed);
  VCHECK_EQ(m.globals[0].name, std::string("counter"));
  VCHECK_EQ(m.globals[0].align, uint32_t{4});
  VCHECK_EQ(int(m.globals[0].init[0]), 5);
  VCHECK(!m.globals[1].managed);
  VCHECK_EQ(m.globals[1].size, uint64_t{16});
  VCHECK(!m.globals[2].managed);
}

// ".common" is a tentative definition: zero-initialised, and merged with any
// other definition of the same symbol at link time. Once a module is loaded
// there is nothing left to merge with, so it declares exactly what ".global"
// does -- but refusing the directive stopped every Numba module at load, since
// Numba emits one per kernel.
VTEST(common_linkage_declares_an_ordinary_global) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".common .global .align 8 .u64 numba_env;\n"
      ".visible .entry k()\n{\nret;\n}\n");
  VCHECK_EQ(m.globals.size(), size_t{1});
  VCHECK_EQ(m.globals[0].name, std::string("numba_env"));
  VCHECK_EQ(m.globals[0].size, uint64_t{8});
  VCHECK(m.globals[0].init.empty());  // tentative: zero, with no explicit bytes
}

// Debug line tables. Anything compiled with source locations carries ".file"
// at module scope and a ".loc" per statement; Triton emits both. They describe
// where the code came from, not what it does.
VTEST(debug_line_directives_are_skipped) {
  Module m = parse(
      ".version 8.3\n.target sm_86\n.address_size 64\n"
      ".file 1 \"/tmp/kernel.py\"\n"
      ".visible .entry k(.param .u64 out)\n{\n"
      ".reg .b64 %rd<4>;\n"
      ".loc 1 23 17\n"
      "ld.param.u64 %rd1, [out];\n"
      ".loc 1 24 5\n"
      "ret;\n}\n");
  VCHECK_EQ(m.entries.size(), size_t{1});
  // Two real instructions survive; the markers between them do not.
  VCHECK_EQ(m.entries[0].body.size(), size_t{2});
}

// A one-element braced list is legal PTX for a scalar load or store, and it is
// the form Triton's inline-asm memory ops take. The braces say nothing the
// vector count does not already say.
VTEST(braced_single_element_ld_and_st_parse_as_scalars) {
  Module m = parse(
      ".version 8.3\n.target sm_86\n.address_size 64\n"
      ".visible .entry k(.param .u64 out)\n{\n"
      ".reg .b32 %r<4>;\n.reg .b64 %rd<4>;\n"
      "ld.param.u64 %rd1, [out];\n"
      "ld.global.b32 { %r1 }, [ %rd1 + 0 ];\n"
      "st.global.b32 [ %rd1 + 4 ], { %r1 };\n"
      "ret;\n}\n");
  const auto& body = m.entries[0].body;
  const OpLd* ld = nullptr;
  const OpSt* st = nullptr;
  for (const auto& ins : body) {
    if (const auto* l = std::get_if<OpLd>(&ins.op); l && l->space == Space::Global) ld = l;
    if (const auto* t = std::get_if<OpSt>(&ins.op)) st = t;
  }
  VCHECK(ld != nullptr);
  VCHECK_EQ(ld->dsts.size(), size_t{1});
  VCHECK(st != nullptr);
  VCHECK_EQ(st->srcs.size(), size_t{1});
}

// ldmatrix comes in two forms that differ in what the address register holds.
// Reading a bare shared offset as a generic address lands at 0.
VTEST(ldmatrix_records_whether_the_shared_space_was_named) {
  Module m = parse(
      ".version 8.3\n.target sm_86\n.address_size 64\n"
      ".visible .entry k()\n{\n"
      ".reg .b32 %r<8>;\n"
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r1, %r2, %r3, %r4}, [%r5];\n"
      "ldmatrix.sync.aligned.m8n8.x4.b16 {%r1, %r2, %r3, %r4}, [%r5];\n"
      "ret;\n}\n");
  const auto& body = m.entries[0].body;
  std::vector<const OpLdMatrix*> lms;
  for (const auto& ins : body)
    if (const auto* l = std::get_if<OpLdMatrix>(&ins.op)) lms.push_back(l);
  VCHECK_EQ(lms.size(), size_t{2});
  VCHECK(lms[0]->shared_space);
  VCHECK(!lms[1]->shared_space);
}

// A bare "ldmatrix" (no modifiers) is the shortest opcode that reaches the "not a form the ISA defines" diagnostic; naming the
// modifiers used opcode.substr(9), which throws std::out_of_range on the 8 characters (found by the libFuzzer job).
VTEST(ldmatrix_without_modifiers_is_an_error_not_an_exception) {
  auto err = VCAPTURE(Error, parse(".version 8.3\n.target sm_86\n.address_size 64\n"
                                   ".visible .entry k()\n{\nldmatrix;\nret;\n}\n"));
  VCHECK(err.code() == Err::UnsupportedPtx);
  VCHECK_CONTAINS(err.what(), "ldmatrix");
}

// stmatrix takes the address first and the registers after it, the opposite of
// ldmatrix, and the count in the modifier has to match how many were given.
VTEST(stmatrix_parses_its_forms_and_checks_the_arity) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".visible .entry k()\n{\n"
      ".reg .b32 %r<8>;\n"
      "stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r5], {%r1};\n"
      "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%r5], {%r1, %r2, %r3, %r4};\n"
      "stmatrix.sync.aligned.m8n8.x2.b16 [%r5], {%r1, %r2};\n"
      "ret;\n}\n");
  const auto& body = m.entries[0].body;
  std::vector<const OpStMatrix*> sms;
  for (const auto& ins : body)
    if (const auto* st = std::get_if<OpStMatrix>(&ins.op)) sms.push_back(st);
  VCHECK_EQ(sms.size(), size_t{3});
  VCHECK_EQ(sms[0]->count, 1u);
  VCHECK(sms[0]->shared_space);
  VCHECK(!sms[0]->trans);
  VCHECK_EQ(sms[1]->count, 4u);
  VCHECK(sms[1]->trans);
  VCHECK_EQ(sms[1]->srcs.size(), size_t{4});
  // Without ".shared" the address register holds a generic address instead.
  VCHECK(!sms[2]->shared_space);
  VCHECK_EQ(sms[2]->count, 2u);
}

// A count that does not match the registers given is a mistake in the kernel,
// not something to store half of.
VTEST(stmatrix_refuses_a_count_that_does_not_match) {
  bool threw = false;
  try {
    parse(".version 8.3\n.target sm_90\n.address_size 64\n"
          ".visible .entry k()\n{\n"
          ".reg .b32 %r<8>;\n"
          "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r5], {%r1, %r2};\n"
          "ret;\n}\n");
  } catch (const std::exception&) {
    threw = true;
  }
  VCHECK(threw);
}

VTEST(global_initialised_with_a_symbol) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".global .align 4 .u32 target[4];\n"
      ".global .align 8 .u64 pointer = target;\n"
      ".visible .entry k()\n{\nret;\n}\n");
  VCHECK_EQ(m.globals.size(), size_t{2});
  VCHECK_EQ(m.globals[1].name, std::string("pointer"));
  VCHECK_EQ(m.globals[1].init_symbols.size(), size_t{1});
  VCHECK_EQ(m.globals[1].init_symbols[0].name, std::string("target"));
  VCHECK_EQ(m.globals[1].init_symbols[0].offset, uint64_t{0});
  // The slot is zeroed; the address is written by the loader.
  VCHECK_EQ(m.globals[1].init.size(), size_t{8});
}

// Cache hints tell the hardware how far to prefetch; they never change what a
// load returns. The lexer has to keep the doubled colon inside the opcode --
// splitting on it tore "ld.global.nc.L2::128B.u32" in half and made every
// flash-attention kernel unparseable rather than merely unsupported.
VTEST(cache_hints_are_accepted_and_ignored) {
  Module m = parse(
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".visible .entry k(.param .u64 p)\n{\n"
      ".reg .b64 %rd<3>;\n.reg .b32 %r<3>;\n"
      "ld.param.u64 %rd1, [p];\n"
      "cvta.to.global.u64 %rd2, %rd1;\n"
      "ld.global.nc.L2::128B.u32 %r1, [%rd2];\n"
      "ld.global.L1::no_allocate.u32 %r2, [%rd2];\n"
      "st.global.L2::256B.u32 [%rd2], %r1;\n"
      "ret;\n}\n");
  VCHECK_EQ(m.entries.size(), size_t{1});
  // The hinted loads parse to exactly the instructions the unhinted ones would.
  const auto& body = m.entries[0].body;
  size_t loads = 0, stores = 0;
  for (const auto& i : body) {
    if (std::holds_alternative<OpLd>(i.op)) ++loads;
    if (std::holds_alternative<OpSt>(i.op)) ++stores;
  }
  VCHECK_EQ(loads, size_t{3});   // ld.param plus the two hinted global loads
  VCHECK_EQ(stores, size_t{1});
}

// A fence orders memory between blocks, which run on different host threads.
// It was once a no-op (and before that a block-wide barrier); neither is what
// CUB's decoupled look-back needs.
VTEST(membar_and_fence_parse_as_fences_not_barriers) {
  Module m = parse(wrap_kernel("membar.gl;\nmembar.cta;\nfence.acq_rel.gpu;\nfence.sc.sys;\nret;"));
  size_t fences = 0, bars = 0;
  for (const auto& i : m.entries[0].body) {
    if (std::holds_alternative<OpFence>(i.op)) ++fences;
    if (std::holds_alternative<OpBar>(i.op)) ++bars;
  }
  VCHECK_EQ(fences, size_t{4});
  VCHECK_EQ(bars, size_t{0});
}

// ld.acquire and st.release carry their ordering to the interpreter; the
// relaxed and volatile forms, and a plain access, carry none.
VTEST(acquire_and_release_are_recorded_on_loads_and_stores) {
  Module m = parse(wrap_kernel(
      "ld.acquire.gpu.global.u32 %r1, [%rd1];\n"
      "ld.relaxed.gpu.global.u32 %r2, [%rd1];\n"
      "ld.volatile.global.u32 %r3, [%rd1];\n"
      "ld.global.u32 %r4, [%rd1];\n"
      "st.release.gpu.global.u32 [%rd1], %r1;\n"
      "st.relaxed.gpu.global.u32 [%rd1], %r1;\n"
      "st.global.u32 [%rd1], %r1;\n"
      "ret;"));
  std::vector<const OpLd*> lds;
  std::vector<const OpSt*> sts;
  for (const auto& i : m.entries[0].body) {
    if (const auto* l = std::get_if<OpLd>(&i.op)) lds.push_back(l);
    if (const auto* t = std::get_if<OpSt>(&i.op)) sts.push_back(t);
  }
  VCHECK_EQ(lds.size(), size_t{4});
  VCHECK(lds[0]->acquire);
  VCHECK(!lds[1]->acquire);
  VCHECK(!lds[2]->acquire);
  VCHECK(!lds[3]->acquire);
  VCHECK_EQ(sts.size(), size_t{3});
  VCHECK(sts[0]->release);
  VCHECK(!sts[1]->release);
  VCHECK(!sts[2]->release);
}

// A recursive device function is freed with its module. Its call to itself
// used to hold a shared_ptr to itself, a cycle that leaked the whole module
// (AddressSanitizer's leak report on e2e_device_functions).
VTEST(recursive_device_function_is_freed_with_its_module) {
  const std::string ptx =
      ".version 8.3\n.target sm_90\n.address_size 64\n"
      ".func (.param .b32 r) down(.param .b32 n)\n{\n"
      ".reg .b32 %r<4>;\n.reg .pred %p<2>;\n"
      "ld.param.b32 %r1, [n];\n"
      "setp.eq.s32 %p1, %r1, 0;\n"
      "@%p1 bra DONE;\n"
      "sub.s32 %r2, %r1, 1;\n"
      "{\n.param .b32 a;\nst.param.b32 [a+0], %r2;\n.param .b32 b;\n"
      "call (b), down, (a);\nld.param.b32 %r1, [b+0];\n}\n"
      "DONE:\nst.param.b32 [r+0], %r1;\nret;\n}\n"
      ".visible .entry k()\n{\n.reg .b32 %r<2>;\n"
      "{\n.param .b32 a;\nst.param.b32 [a+0], 3;\n.param .b32 b;\n"
      "call (b), down, (a);\nld.param.b32 %r1, [b+0];\n}\nret;\n}\n";
  std::weak_ptr<EntryFn> down;
  {
    Module m = parse(ptx);
    VCHECK_EQ(m.funcs.size(), size_t{1});
    down = m.funcs[0];
    const EntryFn* self = nullptr;
    for (const auto& i : m.funcs[0]->body)
      if (const auto* c = std::get_if<OpCall>(&i.op)) self = c->target;
    VCHECK(self == m.funcs[0].get());   // the recursive call is resolved
  }
  VCHECK(down.expired());
}

VTEST_MAIN
