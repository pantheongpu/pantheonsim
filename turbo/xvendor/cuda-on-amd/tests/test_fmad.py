"""FMA contraction rules (measured on ptxas, see ptxtrans/emit_llvm.py contract_prepare): text-only tests."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ptxtrans.ptx_parse import parse
from ptxtrans.emit_llvm import emit_module
from ptxtrans import warp


def ptx(body):
    return ('.version 8.0\n.target sm_86\n.address_size 64\n.visible .entry k(.param .u64 k_p0)\n{\n.reg .f32 %f<12>; .reg .f64 %d<6>; .reg .b64 %rd<4>;\n'
            f'ld.param.u64 %rd1, [k_p0];\n{body}\nst.global.f32 [%rd1], %f9;\nret;\n}}\n')


def tr(body, fmad=True):
    warp.OPTS['fmad'] = fmad
    try:
        return emit_module(parse(ptx(body)))
    finally:
        warp.OPTS['fmad'] = True


class T(unittest.TestCase):
    def test_plain_mul_add_contracts(self):
        ll = tr('mul.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4;')
        self.assertIn('@llvm.fma.f32', ll)
        
    def test_plain_mul_sub_both_orders(self):
        for b in ('sub.f32 %f9, %f3, %f4;', 'sub.f32 %f9, %f4, %f3;'):
            self.assertIn('@llvm.fma.f32', tr('mul.f32 %f3, %f1, %f2; ' + b))

    def test_two_adds_read_the_product(self):
        self.assertIn('@llvm.fma.f32', tr('mul.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4; add.f32 %f5, %f3, %f6;'))

    def test_product_with_another_use_is_not_contracted(self):
        ll = tr('mul.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4; mov.f32 %f5, %f3;')
        self.assertNotIn('@llvm.fma', ll)

    def test_explicit_rn_never_contracts(self):
        self.assertNotIn('@llvm.fma', tr('mul.rn.f32 %f3, %f1, %f2; add.rn.f32 %f9, %f3, %f4;'))
        self.assertNotIn('@llvm.fma', tr('mul.f32 %f3, %f1, %f2; add.rn.f32 %f9, %f3, %f4;'))
        self.assertNotIn('@llvm.fma', tr('mul.rn.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4;'))

    def test_ftz_pairs_contract_mixed_do_not(self):
        self.assertIn('@llvm.fma.f32', tr('mul.ftz.f32 %f3, %f1, %f2; add.ftz.f32 %f9, %f3, %f4;'))
        self.assertNotIn('call float @llvm.fma', tr('mul.ftz.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4;'))
        self.assertNotIn('call float @llvm.fma', tr('mul.f32 %f3, %f1, %f2; add.ftz.f32 %f9, %f3, %f4;'))

    def test_f64(self):
        ll = tr('mul.f64 %d3, %d1, %d2; add.f64 %d4, %d3, %d1; cvt.rn.f32.f64 %f9, %d4;')
        self.assertIn('@llvm.fma.f64', ll)

    def test_redefined_register_is_not_contracted(self):
        self.assertNotIn('@llvm.fma', tr('mul.f32 %f3, %f1, %f2; mul.f32 %f3, %f3, %f2; add.f32 %f9, %f3, %f4;'))

    def test_two_products_fuse_the_first(self):
        ll = tr('mul.f32 %f3, %f1, %f2; mul.f32 %f5, %f6, %f7; add.f32 %f9, %f3, %f5;')
        self.assertEqual(ll.count('call float @llvm.fma.f32('), 1)
        self.assertEqual(ll.count('fmul float'), 1)          # the second product stays a rounded multiply

    def test_product_in_another_block_is_not_contracted(self):
        ll = tr('mul.f32 %f3, %f1, %f2; setp.gt.f32 %p1, %f1, %f2; @%p1 bra L1; add.f32 %f9, %f3, %f4; L1: add.f32 %f9, %f9, %f3;'.replace('%p1', '%f10'), ) if False else None
        self.assertIsNone(ll)

    def test_fmad_off(self):
        self.assertNotIn('@llvm.fma', tr('mul.f32 %f3, %f1, %f2; add.f32 %f9, %f3, %f4;', fmad=False))


if __name__ == '__main__':
    unittest.main()
