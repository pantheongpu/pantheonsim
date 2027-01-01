"""Text-only tests (no compiler, no GPU): run with `python3 -m unittest discover tests`."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module

K = os.path.join(os.path.dirname(__file__), '..', 'kernels')


def ptx(body, regs='.reg .b32 %r<4>; .reg .f32 %f<4>; .reg .pred %p<2>;'):
    return f'.version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k(.param .u32 k_p0)\n{{\n{regs}\n{body}\nret;\n}}\n'


class T(unittest.TestCase):
    def test_vadd(self):
        m = parse(open(f'{K}/vadd.ptx').read())
        k = m.kernels[0]
        self.assertEqual(k.name, 'vadd')
        self.assertEqual(k.blocks[0].term.kind, 'cbr')
        ll = emit_module(m)
        self.assertIn('define amdgpu_kernel void @vadd(i64', ll)
        self.assertIn('fadd float', ll)

    def test_reduce(self):
        m = parse(open(f'{K}/reduce.ptx').read())
        ll = emit_module(m)
        self.assertIn('addrspace(3) global [1024 x i8]', ll)
        self.assertEqual(ll.count('@llvm.amdgcn.s.barrier()') - 1, 2)  # 2 calls + 1 declare

    def test_guard_lowering(self):
        m = parse(ptx('setp.lt.s32 %p1, %r1, %r2; @%p1 add.s32 %r3, %r1, %r2;'))
        ll = emit_module(m)
        self.assertIn('br i1', ll)

    def test_unsupported_loud(self):
        with self.assertRaises(Unsupported):
            emit_module(parse(ptx('tex.1d.v4.f32.s32 {%f1,%f2,%f3,%f0}, [t, {%r1}];')))
        with self.assertRaises(Unsupported):
            emit_module(parse(ptx('mov.u32 %r1, %gridid;')))
        with self.assertRaises(Unsupported):
            emit_module(parse(ptx('atom.global.min.f32 %f1, [%rd1], %f2;', regs='.reg .f32 %f<3>; .reg .b64 %rd<3>;')))

    def test_new_ops_translate(self):
        for body, regs in [
            ('add.ftz.f32 %f1, %f2, %f3;', '.reg .f32 %f<4>;'),
            ('add.rz.f32 %f1, %f2, %f3;', '.reg .f32 %f<4>;'),
            ('fma.rm.f32 %f1, %f2, %f3, %f1;', '.reg .f32 %f<4>;'),
            ('rcp.approx.ftz.f32 %f1, %f2;', '.reg .f32 %f<4>;'),
            ('atom.global.add.u32 %r1, [%rd1], %r2;', '.reg .b32 %r<4>; .reg .b64 %rd<3>;'),
            ('red.global.add.f32 [%rd1], %f1;', '.reg .f32 %f<4>; .reg .b64 %rd<3>;'),
            ('atom.shared.cas.b32 %r1, [%r2], %r3, %r1;', '.reg .b32 %r<4>;'),
            ('ld.global.v4.f32 {%f1,%f2,%f3,%f0}, [%rd1];', '.reg .f32 %f<4>; .reg .b64 %rd<3>;'),
            ('mov.b64 {%r1,%r2}, %rd1;', '.reg .b32 %r<4>; .reg .b64 %rd<3>;'),
            ('mad.lo.cc.u32 %r1, %r2, %r3, %r1; madc.hi.u32 %r2, %r2, %r3, 0;', '.reg .b32 %r<4>;'),
            ('prmt.b32 %r1, %r2, %r3, 4660;', '.reg .b32 %r<4>;'),
            ('shf.l.clamp.b32 %r1, %r2, %r3, %r1;', '.reg .b32 %r<4>;'),
            ('bfe.s32 %r1, %r2, %r3, %r1;', '.reg .b32 %r<4>;'),
            ('ld.local.u8 %r1, [%r2];', '.reg .b32 %r<4>;'),
            ('cvt.rz.f32.f64 %f1, %fd1;', '.reg .f32 %f<2>; .reg .f64 %fd<2>;'),
        ]:
            ll = emit_module(parse(ptx(body, regs=regs)))
            self.assertIn('define amdgpu_kernel', ll, body)

    def test_func_call_and_local(self):
        src = '''.version 8.0
.target sm_80
.address_size 64
.visible .func (.param .b32 f_retval0) f(.param .b32 f_param_0)
{
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [f_param_0];
	add.s32 %r2, %r1, 1;
	st.param.b32 [f_retval0+0], %r2;
	ret;
}
.visible .entry k(.param .u64 k_p0)
{
	.local .align 4 .b8 __local_depot0[16];
	.reg .b32 %r<4>; .reg .b64 %rd<4>;
	.param .b32 param0;
	.param .b32 retval0;
	mov.u64 %rd1, __local_depot0;
	mov.u32 %r1, 5;
	st.param.b32 [param0+0], %r1;
	call.uni (retval0), f, (param0);
	ld.param.b32 %r2, [retval0+0];
	st.local.u32 [%rd1], %r2;
	ret;
}
'''
        ll = emit_module(parse(src))
        self.assertIn('define internal i32 @f(i32', ll)
        self.assertIn('call i32 @f(', ll)
        self.assertIn('alloca [16 x i8]', ll)

    def test_scope_shadowing(self):
        m = parse(ptx('{ .reg .b32 %r1; mov.u32 %r1, 5; } mov.u32 %r2, %r1;'))
        regs = m.kernels[0].regs
        self.assertIn('%r1@s1', regs)
        names = [o.name for i in m.kernels[0].blocks[0].instrs for o in i.srcs if hasattr(o, 'name')]
        self.assertIn('%r1', names)   # the outer %r1 read after the scope


if __name__ == '__main__':
    unittest.main()
