// Round 28 part AC (patch 0085, docs/qwen4call-r28.md): a call through a register to an admitted external function right after another such call.
// The pure rule of vgpu/host_gpu_r28_callabs.hpp (r28callabs_slot) on synthetic views shaped like the SASS nvcc 13.0 emits for two asserts in one
// block (torch's reduce_kernel on sm_120, host_gpu_trap.cu's k_assert2 on sm_86 and sm_120), and the switch. No driver, no card (the card side is step
// 59b of nvidia/tests/e2e/run_host_gpu_stub.sh, with the stand-in driver).
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vgpu/host_gpu_r28_callabs.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
using K = RcInsn::Kind;
RcInsn mov(uint32_t reg, int64_t imm) { RcInsn r; r.kind = K::MovImm; r.reg = reg; r.imm = imm; r.dst_reg = reg; r.dst_n = 1; return r; }
RcInsn ldc(uint32_t dst, uint32_t idx, int64_t off = 0) { RcInsn r; r.kind = K::LdcBank; r.reg = idx; r.imm = off; r.bank = 4; r.wide = true; r.dst_reg = dst; r.dst_n = 2; return r; }
RcInsn other(uint32_t dst, uint32_t n = 1) { RcInsn r; r.dst_reg = dst; r.dst_n = n; return r; }
RcInsn call(uint32_t reg) { RcInsn r; r.kind = K::CallReg; r.reg = reg; return r; }
RcInsn ret_point(RcInsn r) { r.entry = true; return r; }

// reduce_kernel's shape (0x159c0..0x15bc0 of libtorch_cuda's sm_120 cubin 1984):
//   0 MOV R30, 0x0 ; 1 other ; 2 LDC.64 R2, c[0x4][R30] ; 3 LEPC R20 ; 4 CALL R2 ; 5 (return point) other ; 6 LDC.64 R14, c[0x4][R30] ; 7 other ; 8 LEPC R20 ; 9 CALL R14
struct Shape {
  std::vector<RcInsn> v;
  std::vector<char> ret_only;
};
Shape two_asserts() {
  Shape s;
  s.v = {mov(30, 0), other(8), ldc(2, 30), other(20, 2), call(2), ret_point(other(12)), ldc(14, 30), other(8), other(20, 2), call(14)};
  s.ret_only.assign(s.v.size(), 0);
  s.ret_only[5] = 1;
  return s;
}
const auto admitted = [](int64_t slot) { return slot == 0; };   // slot 0: __assertfail (the module's .rela.nv.constant4)
const auto none = [](int64_t) { return false; };
}  // namespace

VTEST(the_second_call_is_refused_by_the_old_walk_and_bounded_by_the_new_one) {
  const Shape s = two_asserts();
  VCHECK(register_call_slot(s.v, 4) == 0);    // the first call: bounded before this patch
  VCHECK(register_call_slot(s.v, 9) == -1);   // the second: the walk back to R30's MOV crosses the first call's return point
  VCHECK(r28callabs_slot(s.v, s.ret_only, 9, admitted) == 0);
  VCHECK(r28callabs_slot(s.v, s.ret_only, 4, admitted) == 0);   // (the first call keeps its slot)
}

VTEST(the_crossed_call_must_itself_reach_an_admitted_function) {
  const Shape s = two_asserts();
  VCHECK(r28callabs_slot(s.v, s.ret_only, 9, none) == -1);   // the first call's slot names nothing turbo admits: its return point stays a join
  Shape t = two_asserts();
  t.v[0] = mov(30, 8);   // both slots 8; only slot 0 admitted
  VCHECK(r28callabs_slot(t.v, t.ret_only, 9, admitted) == -1);
  Shape u = two_asserts();
  u.v[2] = ldc(2, 31);   // the first call's index register is set nowhere: unbounded, so the second stays refused
  VCHECK(r28callabs_slot(u.v, u.ret_only, 9, admitted) == -1);
}

VTEST(a_return_point_that_a_branch_names_stays_a_join) {
  Shape s = two_asserts();
  s.ret_only[5] = 0;   // a branch elsewhere targets the instruction after the first call
  VCHECK(r28callabs_slot(s.v, s.ret_only, 9, admitted) == -1);
}

VTEST(the_rest_of_the_walk_is_unchanged) {
  Shape a = two_asserts();
  a.v[5] = other(30);   // the index register written after the first call (at its return point): not the MOV's value
  VCHECK(r28callabs_slot(a.v, a.ret_only, 9, admitted) == -1);
  Shape b = two_asserts();
  b.v[7] = other(14);   // the target overwritten between its load and the call
  VCHECK(r28callabs_slot(b.v, b.ret_only, 9, admitted) == -1);
  Shape c = two_asserts();
  c.v[5].kind = K::Control;   // a branch between the calls
  VCHECK(r28callabs_slot(c.v, c.ret_only, 9, admitted) == -1);
  Shape d = two_asserts();
  d.v[6].guarded = true;   // a guarded load
  VCHECK(r28callabs_slot(d.v, d.ret_only, 9, admitted) == -1);
  Shape e = two_asserts();
  e.v[1].entry = true;   // a join between the index's MOV and the first load (another path, any R30)
  VCHECK(r28callabs_slot(e.v, e.ret_only, 9, admitted) == -1);
  Shape f = two_asserts();
  f.ret_only.pop_back();   // (a view and a ret_only of different lengths: nothing)
  VCHECK(r28callabs_slot(f.v, f.ret_only, 9, admitted) == -1);
  VCHECK(r28callabs_slot(two_asserts().v, two_asserts().ret_only, 99, admitted) == -1);
}

VTEST(a_chain_of_three_and_the_sm86_form) {
  // three asserts in a row on one index register: each return point is cleared in code order
  std::vector<RcInsn> v{mov(22, 0), ldc(2, 22), call(2), ret_point(other(9)), ldc(2, 22), call(2), ret_point(other(9)), ldc(4, 22), call(4)};
  std::vector<char> r(v.size(), 0);
  r[3] = r[6] = 1;
  VCHECK(register_call_slot(v, 5) == -1 && register_call_slot(v, 8) == -1);
  VCHECK(r28callabs_slot(v, r, 5, admitted) == 0 && r28callabs_slot(v, r, 8, admitted) == 0);
  // sm_86 (host_gpu_trap.cu k_assert2): MOV R22, 0x0 ; LDC.64 R2, c[0x4][R22] ; MOV R20/R21 (the return address) ; CALL R2 ; MOV R9 (return point) ; LDC.64 R2, c[0x4][R22] ; CALL R2
  std::vector<RcInsn> w{mov(22, 0), ldc(2, 22), other(20), other(21), call(2), ret_point(other(9)), ldc(2, 22), other(20), other(21), call(2)};
  std::vector<char> rw(w.size(), 0);
  rw[5] = 1;
  VCHECK(register_call_slot(w, 9) == -1 && r28callabs_slot(w, rw, 9, admitted) == 0);
  // the load right at the return point (no instruction between): entering there is the return alone
  std::vector<RcInsn> x{mov(30, 0), ldc(2, 30), call(2), ret_point(ldc(14, 30)), call(14)};
  std::vector<char> rx(x.size(), 0);
  rx[3] = 1;
  VCHECK(register_call_slot(x, 4) == -1 && r28callabs_slot(x, rx, 4, admitted) == 0);
}

VTEST(the_switch_is_on_when_not_set_and_off_unless_set_to_1) {   // (round 28 fold, patch 0090: on when not set, off with VGPU_HOST_GPU_DEFAULTS=0)
  unsetenv("VGPU_HOST_GPU_CALLABS");
  setenv("VGPU_HOST_GPU_DEFAULTS", "0", 1);
  VCHECK(!r28callabs_env_on());
  unsetenv("VGPU_HOST_GPU_DEFAULTS");
  VCHECK(r28callabs_env_on());
  setenv("VGPU_HOST_GPU_CALLABS", "0", 1);
  VCHECK(!r28callabs_env_on());
  setenv("VGPU_HOST_GPU_CALLABS", "11", 1);
  VCHECK(!r28callabs_env_on());
  setenv("VGPU_HOST_GPU_CALLABS", "1", 1);
  VCHECK(r28callabs_env_on());
  unsetenv("VGPU_HOST_GPU_CALLABS");
}

VTEST_MAIN
