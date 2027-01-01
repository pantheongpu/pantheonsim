"""The translator command line has ONE failure form: a single stderr line `ptx2gcn: unsupported: <reason>` and exit status 2,
whether the problem is found by the parser, the kernel selector, the emitter, or is an internal error.  Text only."""
import os, subprocess, sys, tempfile, unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
HDR = '.version 8.0\n.target sm_86\n.address_size 64\n'


def run(ptx_text, *extra):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'k.ptx')
        open(p, 'w').write(ptx_text)
        return subprocess.run([sys.executable, os.path.join(ROOT, 'ptx2gcn.py'), p, '-o', os.path.join(d, 'k.ll'), *extra],
                              capture_output=True, text=True)


def entry(name, body):
    return f'.visible .entry {name}(.param .u32 {name}_p0)\n{{\n.reg .b32 %r<8>; .reg .f32 %f<4>; .reg .pred %p<4>;\n{body}\nret;\n}}\n'


class CLI(unittest.TestCase):
    def one_line(self, r):
        self.assertEqual(r.returncode, 2, r.stderr)
        lines = r.stderr.strip().splitlines()
        self.assertEqual(len(lines), 1, r.stderr)
        self.assertTrue(lines[0].startswith('ptx2gcn: unsupported: '), lines[0])
        self.assertNotIn('Traceback', r.stderr)
        return lines[0]

    def test_ok(self):
        r = run(HDR + entry('k', 'ld.param.u32 %r1, [k_p0];'))
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_emitter_error(self):
        self.one_line(run(HDR + entry('k', 'tex.1d.v4.f32.s32 {%f0,%f1,%f2,%f3}, [t, {%r1}];')))

    def test_parse_time_error_no_traceback(self):
        # the parser rejects the special register: this used to escape as a traceback with exit status 1
        self.one_line(run(HDR + entry('k', 'mov.u32 %r1, %gridid;')))

    def test_unknown_kernel(self):
        self.assertIn('no such .entry', self.one_line(run(HDR + entry('k', 'bar.sync 0;'), '--kernel', 'nope')))

    def test_internal_error_is_one_line_too(self):
        self.one_line(run('this is not ptx at all {{{ )))\n'))

    def test_missing_file(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'ptx2gcn.py'), '/nonexistent.ptx', '-o', '/tmp/x.ll'], capture_output=True, text=True)
        self.one_line(r)

    def test_one_kernel_flag_isolates(self):
        m = HDR + entry('good', 'ld.param.u32 %r1, [good_p0];') + entry('bad', 'mov.u32 %r1, %gridid;')
        self.one_line(run(m))                               # whole module fails ...
        self.assertEqual(run(m, '--kernel', 'good').returncode, 0)   # ... the good kernel alone does not

    def test_keep_going_translates_what_it_can_and_reports(self):
        import json
        m = HDR + entry('good', 'ld.param.u32 %r1, [good_p0];') + entry('bad', 'mov.u32 %r1, %gridid;') + entry('bad2', 'tex.1d.v4.f32.s32 {%f0,%f1,%f2,%f3}, [t, {%r1}];')
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'k.ptx')
            open(p, 'w').write(m)
            r = subprocess.run([sys.executable, os.path.join(ROOT, 'ptx2gcn.py'), p, '-o', os.path.join(d, 'k.ll'), '--keep-going'], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.load(open(os.path.join(d, 'k.json')))
            self.assertEqual({k['name']: k['ok'] for k in rep['kernels']}, {'good': True, 'bad': False, 'bad2': False})
            self.assertTrue(all(k['reason'] for k in rep['kernels'] if not k['ok']))
            self.assertIn('@good', open(os.path.join(d, 'k.ll')).read())
            self.assertNotIn('@bad', open(os.path.join(d, 'k.ll')).read())

    def test_keep_going_fails_in_the_one_error_form_when_nothing_translates(self):
        self.one_line(run(HDR + entry('bad', 'mov.u32 %r1, %gridid;'), '--keep-going'))


if __name__ == '__main__':
    unittest.main()
