"""Text-only tests of the warp-primitive translation (no compiler, no GPU):
   python3 -m unittest discover tests"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module
from ptxtrans import warp

K = os.path.join(os.path.dirname(__file__), '..', 'kernels')


def ptx(body, regs='.reg .b32 %r<16>; .reg .f32 %f<4>; .reg .pred %p<8>;'):
    return (f'.version 8.0\n.target sm_86\n.address_size 64\n.visible .entry k(.param .u32 k_p0)\n{{\n{regs}\n'
            f'{body}\nret;\n}}\n')


def tr(body, mode='strict', regs=None):
    warp.OPTS['membermask'] = mode
    try:
        return emit_module(parse(ptx(body, regs) if regs else ptx(body)))
    finally:
        warp.OPTS['membermask'] = 'strict'


class T(unittest.TestCase):
    def test_laneid_and_masks(self):
        ll = tr('mov.u32 %r1, %laneid; mov.u32 %r2, %lanemask_lt; mov.u32 %r3, %lanemask_ge; mov.u32 %r4, %nwarpid;')
        self.assertIn('@llvm.amdgcn.mbcnt.hi', ll)
        self.assertIn('store i32 48,', ll)            # sm_86

    def test_shfl_maps_to_bpermute_with_ptx_pval(self):
        for mode in ('up', 'down', 'bfly', 'idx'):
            ll = tr(f'mov.u32 %r1, -1; shfl.sync.{mode}.b32 %r2|%p1, %r3, 1, 31, %r1; selp.b32 %r4, 1, 0, %p1;')
            self.assertIn('@llvm.amdgcn.ds.bpermute', ll)
        self.assertIn('icmp sge', tr('shfl.sync.up.b32 %r2|%p1, %r3, 1, 0, -1;'))      # up: j >= maxLane
        self.assertIn('icmp sle', tr('shfl.sync.down.b32 %r2|%p1, %r3, 1, 31, -1;'))

    def test_vote_exact_mask(self):
        ll = tr('vote.sync.all.pred %p2, !%p1, %r5; vote.sync.ballot.b32 %r6, %p1, %r5;')   # any mask: exact
        self.assertIn('@llvm.amdgcn.ballot.i32', ll)
        self.assertIn('and i32', ll)

    def test_membermask_policy(self):
        shfl = 'shfl.sync.down.b32 %r2|%p1, %r3, 1, 31, %r5;'
        with self.assertRaises(Unsupported):
            tr(shfl)                                                    # unknown mask register: strict refuses
        with self.assertRaises(Unsupported):
            tr('shfl.sync.down.b32 %r2, %r3, 1, 31, 65535;')           # constant partial mask: strict refuses
        tr(shfl, 'trust')
        ll = tr(shfl, 'check')
        self.assertIn('@__xv_warp_violation', ll)
        tr('mov.u32 %r5, -1; ' + shfl)                                  # constant full mask via mov: accepted
        tr('activemask.b32 %r5; ' + shfl)                               # activemask of this block: accepted
        with self.assertRaises(Unsupported):                            # activemask in another block: not provable
            tr('activemask.b32 %r5; bra L; L: ' + shfl)
        tr('shfl.sync.down.b32 %r2, %r3, 1, 31, -1;')

    def test_other_forms(self):
        tr('mov.u32 %r1, -1; match.any.sync.b32 %r2, %r3, %r1; match.all.sync.b32 %r4|%p1, %r3, %r1;')
        tr('mov.u32 %r1, -1; redux.sync.add.u32 %r2, %r3, %r1; redux.sync.min.s32 %r4, %r3, %r1; redux.sync.xor.b32 %r5, %r3, %r1;')
        tr('bar.warp.sync -1;')
        tr('popc.b32 %r1, %r2; clz.b32 %r3, %r2; brev.b32 %r4, %r2; bfind.shiftamt.u32 %r5, %r2;')
        with self.assertRaises(Unsupported):
            tr('redux.sync.min.f32 %r2, %r3, -1;')
        with self.assertRaises(Unsupported):
            tr('mov.u32 %r1, %gridid;')

    @staticmethod
    def _tr(p):
        with open(p) as fh:
            emit_module(parse(fh.read()))

    def test_corpus_translates_in_check_mode(self):
        warp.OPTS['membermask'] = 'check'
        try:
            for f in ('warp_tests.ptx', 'raw.ptx'):
                p = os.path.join(K, f)
                if os.path.exists(p):
                    self._tr(p)
        finally:
            warp.OPTS['membermask'] = 'strict'


if __name__ == '__main__':
    unittest.main()


class Timers(unittest.TestCase):
    def test_smid_nsmid_clock_globaltimer(self):
        ll = tr('mov.u32 %r1, %smid; mov.u32 %r2, %nsmid; mov.u32 %r3, %clock;')
        self.assertIn('urem i32', ll)
        self.assertIn('llvm.readcyclecounter', ll)
        ll = tr('mov.u64 %rd1, %globaltimer; mov.u64 %rd2, %clock64; mov.u32 %r1, %globaltimer_lo; mov.u32 %r2, %globaltimer_hi;',
                regs='.reg .b32 %r<16>; .reg .b64 %rd<4>; .reg .f32 %f<4>; .reg .pred %p<8>;')
        self.assertIn('llvm.amdgcn.s.memrealtime', ll)


class Half(unittest.TestCase):
    REGS = '.reg .b16 %h<8>; .reg .b32 %r<8>; .reg .f32 %f<4>; .reg .pred %p<4>;'

    def t(self, body):
        return tr(body, regs=self.REGS)

    def test_scalar_half_ops(self):
        ll = self.t('add.rn.f16 %h3, %h1, %h2; mul.rn.f16 %h4, %h3, %h2; sub.rn.f16 %h5, %h4, %h1; fma.rn.f16 %h6, %h1, %h2, %h3; neg.f16 %h7, %h6; abs.f16 %h7, %h7;')
        self.assertIn('fadd half', ll)
        self.assertIn('@llvm.fma.f16', ll)
        self.assertIn('@llvm.fabs.f16', ll)

    def test_half_conversions(self):
        ll = self.t('cvt.rn.f16.f32 %h1, %f1; cvt.f32.f16 %f2, %h1; cvt.rn.bf16.f32 %h2, %f1; cvt.f32.bf16 %f3, %h2;')
        self.assertIn('fptrunc float', ll)
        self.assertIn('fpext bfloat', ll)

    def test_packed_half(self):
        ll = self.t('add.rn.f16x2 %r3, %r1, %r2; fma.rn.f16x2 %r4, %r1, %r2, %r3; cvt.rn.f16x2.f32 %r5, %f1, %f2; mov.b32 {%h1, %h2}, %r5;')
        self.assertIn('fadd <2 x half>', ll)
        self.assertIn('@llvm.fma.v2f16', ll)
        self.assertIn('insertelement <2 x half>', ll)

    def test_half_mufu(self):
        ll = self.t('ex2.approx.f16 %h3, %h1; tanh.approx.f16x2 %r3, %r1;')
        self.assertIn('@xv_mufu_h_ex2', ll)
        self.assertIn('define internal i32 @xv_mufu_h_tanh', ll)
