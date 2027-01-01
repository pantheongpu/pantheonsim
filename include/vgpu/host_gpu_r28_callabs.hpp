// Round 28 part AC (patch 0085, docs/qwen4call-r28.md): a call through a register to __assertfail (or an admitted vprintf) that comes right after
// another such call, admitted when the card runs the simulator's own image.
//
// What the refusal was. Qwen4-35B-A3B-FP8 on the RTX PRO 6000 (sm_120 profile, the card's own image) left 460 launches of at::native
// reduce_kernel<128,4,sum_functor<float>> in the simulator, refused for "CALL.ABS.NOINC R14" (class never). That kernel holds 17 calls, all of them
// `CALL.ABS.NOINC Rt` through a register loaded from slot 0 of constant bank 4, which the module's relocations fill with __assertfail
// (`.rela.nv.constant4` offset 0; `cuobjdump -sass`, `readelf -r` of libtorch_cuda.so's sm_120 cubin 1984, torch 2.14.1+cu130). 9 were bounded by
// register_call_to_admitted_extern (vgpu/host_gpu_regcall.hpp); 8 were not, all of the same shape, two failed-assert calls one after the other:
//
//     MOV R30, 0x0 ; ... ; LDC.64 R2, c[0x4][R30] ; ... ; CALL.ABS.NOINC R2 ;   <- bounded: slot 0 (__assertfail)
//     (return point) ... ; LDC.64 R14, c[0x4][R30] ; ... ; CALL.ABS.NOINC R14   <- refused
//
// The second call's index register R30 was set before the first call, so the walk back from its load crosses the first call's return point, which
// register_call_slot (vgpu/host_gpu.hpp) treats as a join (another path can arrive there) and refuses. But the only way to arrive at the instruction
// after a call, when no branch, LEPC aside, names it, is the return of that very call; and the compiler read R30 after the call without writing it,
// so by the calling convention it holds after the call what it held before. When the call crossed is itself a bounded call to an admitted external
// function (__assertfail, or vprintf with printf admitted), the second call's slot is as well known as the first's. nvcc 13.0 emits the same shape for
// two asserts in one block on sm_86 and sm_120 (nvidia/tests/e2e/host_gpu_trap.cu, mode assert2): a common form, not torch's own.
//
// What it calls: __assertfail. It is admitted in turbo mode already (section 20 of docs/perf-design/12-host-gpu-turbo.md: a failed assert ends the
// kernel with error 710 on the card as in the simulator; VGPU_HOST_GPU_TURBO_OFF=assert keeps such kernels out, and still does). Nothing new reaches
// the card: no memory, no table, no state the simulator keeps in its own format.
//
// Rule: with VGPU_HOST_GPU_CALLABS=1, a return point is not a join when (a) the instruction before it is a call through a register that this same
// rule bounds to an admitted external function, and (b) no branch target other than an LEPC's (the call's own return address) names it. The calls are
// then bounded by register_call_slot's walk, unchanged otherwise (a MOV immediate index, a 64-bit load of bank 4, no other write, no other join).
// Only when the card's image is the simulator's own SASS (no retarget, no other build, no PTX): the bound is read from the simulator's cubin and its
// relocations, which are the card's only then. Off by default (wave 2's rule); unit test tests/unit/test_turbo_callabs_r28.cpp, stand-in step 59b of
// run_host_gpu_stub.sh.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <set>
#include <vector>

#include "vgpu/exec/devrt.hpp"
#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)
#include "vgpu/sass/exec.hpp"

namespace vgpu::hostgpu {

inline bool r28callabs_env_on() {
  const char* v = r28_env("VGPU_HOST_GPU_CALLABS");   // (round 28 fold, patch 0090: on when not set)
  return v && v[0] == '1' && !v[1];
}

// The pure part. `v` is register_call_slot's view; `ret_only[i]`: instruction i is a join only because it follows a call (no branch target but an
// LEPC's names it); `slot_ok(slot)`: the slot names an admitted external function. Clears `entry` at every return point whose call is bounded (in
// code order: a call's slot depends only on the instructions before it) and returns the slot of the call at `call` on that view, or -1.
template <class SlotOk>
inline int64_t r28callabs_slot(std::vector<RcInsn> v, const std::vector<char>& ret_only, size_t call, SlotOk slot_ok) {
  if (call >= v.size() || ret_only.size() != v.size()) return -1;
  for (size_t i = 0; i + 1 < v.size() && i < call; ++i) {
    if (v[i].kind != RcInsn::CallReg || !v[i + 1].entry || !ret_only[i + 1]) continue;
    const int64_t s = register_call_slot(v, i);
    if (s >= 0 && slot_ok(s)) v[i + 1].entry = false;
  }
  return register_call_slot(v, call);
}

// The slot's relocation names an external function turbo admits (register_call_to_admitted_extern's tail). Sets *assert_seen for __assertfail.
inline bool r28callabs_slot_admitted(const sass::Module& m, int64_t slot, const TurboSwitches& sw, bool* assert_seen) {
  if (slot < 0) return false;
  const sass::CubinSection* bank4 = m.cubin.section(".nv.constant4");
  if (!bank4) return false;
  const sass::CubinReloc* hit = nullptr;
  for (const sass::CubinReloc& r : bank4->relocs)
    if (r.offset == static_cast<uint64_t>(slot)) {
      if (hit) return false;   // (two relocations at one slot: not understood)
      hit = &r;
    }
  if (!hit || hit->addend != 0 || hit->symbol_index >= m.cubin.symbols.size()) return false;
  const sass::CubinSymbol& sym = m.cubin.symbols[hit->symbol_index];
  if (!sym.function || !sym.section.empty()) return false;
  const bool devrt = exec::devrt::lookup(sym.name) != exec::devrt::Fn::None;
  const ExternKind k = extern_kind(sym.name, devrt);
  if (!extern_admitted(k, Mode::Turbo, sw.printf_off, sw.assert_off)) return false;
  if (k == ExternKind::Assert && assert_seen) *assert_seen = true;
  return true;
}

// The view of a decoded section (register_call_to_admitted_extern's, plus ret_only). False for a section with a jump table (any instruction can be entered).
inline bool r28callabs_view(const sass::Code& sec, std::vector<RcInsn>* view, std::vector<char>* ret_only) {
  view->assign(sec.count, RcInsn{});
  ret_only->assign(sec.count, 0);
  std::set<uint64_t> targets, lepc;
  for (size_t i = 0; i < sec.count; ++i) {
    const sass::Instr& x = sec.instr(i);
    if (x.op == sass::Op::BRX || x.op == sass::Op::JMP) return false;
    for (const auto& o : x.src)
      if (o.kind == sass::Kind::Label) (x.mnemonic == "LEPC" ? lepc : targets).insert(static_cast<uint64_t>(o.imm));
  }
  for (size_t i = 0; i < sec.count; ++i) {
    const sass::Instr& x = sec.instr(i);
    RcInsn& r = (*view)[i];
    r.guarded = x.guard != sass::kPT || x.guard_uniform;
    const bool after_call = i > 0 && sec.instr(i - 1).op == sass::Op::CALL;
    r.entry = targets.count(x.pc) != 0 || lepc.count(x.pc) != 0 || after_call;
    (*ret_only)[i] = after_call && targets.count(x.pc) == 0;
    unsigned regs_written = 0;
    for (const auto& d : x.dst)
      if (d.kind == sass::Kind::Reg && d.reg != sass::kRZ) {
        if (!regs_written++) r.dst_reg = d.reg, r.dst_n = d.width;
        else r.dst_reg = 0, r.dst_n = 256;
      }
    switch (x.op) {
      case sass::Op::BRA: case sass::Op::BRX: case sass::Op::JMP: case sass::Op::EXIT: case sass::Op::RET: case sass::Op::BSSY: case sass::Op::BSYNC: case sass::Op::BREAK:
        r.kind = RcInsn::Control;
        break;
      case sass::Op::CALL:
        r.kind = (mods_have(x.mods, "ABS") && !x.src.empty() && x.src[0].kind == sass::Kind::Reg) ? RcInsn::CallReg : RcInsn::Control;
        if (r.kind == RcInsn::CallReg) r.reg = x.src[0].reg;
        break;
      case sass::Op::MOV:
        if (x.src.size() == 1 && x.src[0].kind == sass::Kind::Imm && !x.dst.empty() && x.dst[0].kind == sass::Kind::Reg) {
          r.kind = RcInsn::MovImm;
          r.reg = x.dst[0].reg;
          r.imm = x.src[0].imm;
        }
        break;
      case sass::Op::LDC:
        if (x.src.size() == 1 && x.src[0].kind == sass::Kind::Mem && !x.dst.empty()) {
          r.kind = RcInsn::LdcBank;
          r.reg = x.src[0].reg;
          r.imm = x.src[0].imm;
          r.bank = x.f[4];
          r.wide = mods_have(x.mods, "64");
        }
        break;
      default:
        break;
    }
  }
  return true;
}

// A call through a register that register_call_to_admitted_extern refused, bounded by the rule above.
inline bool r28callabs_admit(const sass::Module& m, const sass::Code& sec, size_t call, const TurboSwitches& sw, bool* assert_seen) {
  const sass::Instr& ci = sec.instr(call);
  if (ci.op != sass::Op::CALL || !mods_have(ci.mods, "ABS") || ci.src.empty() || ci.src[0].kind != sass::Kind::Reg) return false;
  std::vector<RcInsn> view;
  std::vector<char> ret_only;
  if (!r28callabs_view(sec, &view, &ret_only)) return false;
  const int64_t slot = r28callabs_slot(view, ret_only, call, [&](int64_t s) { return r28callabs_slot_admitted(m, s, sw, nullptr); });
  return r28callabs_slot_admitted(m, slot, sw, assert_seen);
}

}  // namespace vgpu::hostgpu
