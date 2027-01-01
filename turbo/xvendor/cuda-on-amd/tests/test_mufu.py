"""Text-only tests of the approximate-math lowering, half types and vprintf (the card tests are cuda_tests/mufu_sweep.cu, printf_test.cu)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module, printf_layout
from ptxtrans import warp, mufu


def ptx(body, extra=''):
    return (f'.version 8.0\n.target sm_86\n.address_size 64\n{extra}.visible .entry k(.param .u64 k_p0)\n{{\n.reg .f32 %f<8>; .reg .f64 %d<4>; .reg .b32 %r<8>; .reg .b64 %rd<4>; .reg .pred %p<4>;\n'
            f'ld.param.u64 %rd1, [k_p0];\n{body}\nst.global.f32 [%rd1], %f2;\nret;\n}}\n')


def tr(body, mode='exact', extra=''):
    warp.OPTS['mufu'] = mode
    try:
        return emit_module(parse(ptx(body, extra)))
    finally:
        warp.OPTS['mufu'] = 'exact'


class T(unittest.TestCase):
    def test_exact_calls_the_model_fast_calls_the_hardware(self):
        ll = tr('rcp.approx.ftz.f32 %f2, %f1; ex2.approx.f32 %f3, %f1; sin.approx.f32 %f4, %f1; div.approx.f32 %f5, %f1, %f3;')
        for op in ('rcp', 'ex2', 'sin'):
            self.assertIn(f'define internal i32 @xv_mufu_{op}(', ll)
        self.assertNotIn('llvm.amdgcn.rcp', ll)
        fast = tr('rcp.approx.ftz.f32 %f2, %f1; ex2.approx.f32 %f3, %f1;', mode='fast')
        self.assertIn('llvm.amdgcn.rcp.f32', fast)
        self.assertNotIn('xv_mufu', fast)

    def test_all_models_generate(self):
        ir = mufu.module_ir(set(mufu.OPS) | {'h_ex2', 'h_tanh'})
        for op in mufu.OPS:
            self.assertIn(f'@xv_mufu_{op}(i32 %x)', ir)
        self.assertEqual(ir.count('%xv.coef { i64'), sum(len(t) for t in mufu.load_tables().values()))

    def test_tables_are_pantheonsims(self):
        t = mufu.load_tables()
        self.assertEqual({k: len(v) for k, v in t.items()}, {'kRcp': 128, 'kRsq': 128, 'kSqrt': 128, 'kEx2': 64, 'kLg2': 64, 'kTanh': 51, 'kSin': 64})

    def test_sin_uses_the_rz_multiply(self):
        ll = tr('sin.approx.f32 %f2, %f1;')
        self.assertIn('select i1', ll)          # the RZ fix-up of the product
        self.assertIn('@xv_mufu_sin', ll)

    def test_printf_layout(self):
        self.assertEqual(printf_layout(b'%d %lld %f %c\n'), ([(0, 4, 'i'), (8, 8, 'l'), (16, 8, 'f'), (24, 4, 'i')], 28, 4))
        self.assertEqual(printf_layout(b'100%% sure\n')[2], 0)
        self.assertEqual(printf_layout(b'%s %*d\n')[0], [(0, 8, 's'), (8, 4, 'i'), (12, 4, 'i')])
        with self.assertRaises(ValueError):
            printf_layout(b'%.*f\n')

    def test_vprintf_lowering_and_rejection(self):
        body = ('mov.u64 %rd2, $str; cvta.global.u64 %rd3, %rd2; { .param .b64 param0; st.param.b64 [param0+0], %rd3; .param .b64 param1; '
                'st.param.b64 [param1+0], 0; .param .b32 retval0; call.uni (retval0), vprintf, (param0, param1); ld.param.b32 %r2, [retval0+0]; }')
        ll = tr(body, extra='.global .align 1 .b8 $str[4] = {104, 105, 10, 0};\n')
        self.assertIn('@xv_printf_buf', ll)
        self.assertIn('atomicrmw add', ll)
        with self.assertRaises(Unsupported):
            tr(body, extra='.global .align 1 .b8 $str[3] = {37, 46, 42, 102, 0};\n')


if __name__ == '__main__':
    unittest.main()
