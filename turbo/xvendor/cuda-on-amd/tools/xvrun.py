#!/usr/bin/env python3
"""xvrun: generic oracle runner.

For each test (tests/cases/NAME.spec + the CUDA source it names):
  1. A10G (NVIDIA): nvcc -> PTX and cubin; run the cubin with host/runner.cpp  (reference run #1)
  2. here (text only): ptx2gcn.py --kernel K  PTX -> LLVM IR
  3. server2 (AMD RX 6800): opt/llc/ld.lld -> code object, run with the same runner (translated run);
     hipcc --genco of the same source, run likewise (native AMD run, informational)
  4. here: compare buffers (exact / ulp / invariant), CPU model where one exists

  tools/xvrun.py [--nv-ip IP] [--skip-nv] [--skip-amd] [--md results/r1_tests.md] TEST...   (TEST = spec basename)

Nothing heavy runs on this machine; remote files live in ~/xv-a/run (A10G) and /tmp/xvendor-a/run (server2) and the
latter is removed at the end unless --keep.
"""
import argparse, json, os, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from xvlib import parse_spec, compare, unpack
import models

AMD = 'user@server2'
AMD_DIR = '/tmp/xvendor-int/a1/run'
NV_DIR = '~/xv-int/a1/run'
SSH_OPTS = ['-o', 'ConnectTimeout=20', '-o', 'BatchMode=yes']


def sh(cmd, check=True, timeout=1500):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd[:6])} ... failed ({r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}')
    return r


def ssh(host, script, key=None, check=True, timeout=1500):
    cmd = ['ssh'] + SSH_OPTS + (['-i', key] if key else []) + [host, 'bash -s']
    r = subprocess.run(cmd, input=script, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f'ssh {host} failed ({r.returncode}):\n{r.stdout[-2500:]}\n{r.stderr[-1500:]}')
    return r


def scp(srcs, dst, key=None, recursive=False):
    cmd = ['scp', '-q'] + SSH_OPTS + (['-i', key] if key else []) + (['-r'] if recursive else []) + srcs + [dst]
    sh(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tests', nargs='+')
    ap.add_argument('--nv-ip', default=os.environ.get('XV_NV_IP'))
    ap.add_argument('--key', default=os.path.expanduser('~/.ssh/id_rsa'))
    ap.add_argument('--skip-nv', action='store_true')
    ap.add_argument('--skip-amd', action='store_true')
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--md', default=None)
    ap.add_argument('--work', default=os.path.join(ROOT, 'build', 'xv'))
    ap.add_argument('--allow-new-mnemonics', action='store_true')
    a = ap.parse_args()
    cases = os.path.join(ROOT, 'tests', 'cases')
    specs = {t: parse_spec(os.path.join(cases, t + '.spec')) for t in a.tests}
    os.makedirs(a.work, exist_ok=True)
    nvhost = f'ubuntu@{a.nv_ip}' if a.nv_ip else None
    res = {t: {'translate': None, 'assemble': None, 'gate': None, 'notes': []} for t in a.tests}

    # ---------------- NVIDIA ----------------
    if not a.skip_nv:
        if not nvhost:
            sys.exit('need --nv-ip')
        files = [os.path.join(ROOT, 'host', 'runner.cpp')]
        srcs = sorted({specs[t]['at']['src'] for t in a.tests})
        files += [os.path.join(cases, s) for s in srcs] + [os.path.join(cases, t + '.spec') for t in a.tests]
        ssh(nvhost, f'mkdir -p {NV_DIR}', a.key)
        scp(files, f'{nvhost}:{NV_DIR}/', a.key)
        script = [f'set -u; cd {NV_DIR}',
                  'if [ ! -x runner_nv ] || [ runner.cpp -nt runner_nv ]; then g++ -O2 -DXV_NVIDIA -I/usr/local/cuda/include '
                  '-o runner_nv runner.cpp -L/usr/local/cuda/lib64/stubs -lcuda || echo RUNNER_BUILD_FAILED; fi',
                  'nvidia-smi --query-gpu=name,memory.used --format=csv,noheader']
        for t in a.tests:
            sp = specs[t]
            flags = sp['at'].get('nvcc', '')
            src = sp['at']['src']
            script.append(f'echo "== {t}"; mkdir -p out/{t}; rm -f out/{t}/*')
            script.append(f'nvcc -arch=sm_86 -O3 -w {flags} -ptx {src} -o {t}.ptx 2>&1 | head -5')
            script.append(f'nvcc -arch=sm_86 -O3 -w {flags} -cubin {src} -o {t}.cubin 2>&1 | head -5')
            script.append(f'timeout -s KILL 60 ./runner_nv {t}.cubin {t}.spec out/{t} > out/{t}/run.log 2>&1; echo "rc=$?" >> out/{t}/run.log; tail -2 out/{t}/run.log')
        r = ssh(nvhost, '\n'.join(script), a.key, check=False, timeout=3000)
        print(r.stdout[-3000:])
        if r.returncode != 0:
            print(r.stderr[-1500:])
        for t in a.tests:
            d = os.path.join(a.work, t)
            os.makedirs(d, exist_ok=True)
            subprocess.run(['rm', '-rf', os.path.join(d, 'nv')])
            scp([f'{nvhost}:{NV_DIR}/out/{t}', f'{nvhost}:{NV_DIR}/{t}.ptx'], d + '/', a.key, recursive=True)
            os.replace(os.path.join(d, t), os.path.join(d, 'nv'))

    # ---------------- translate (text only) ----------------
    for t in a.tests:
        d = os.path.join(a.work, t)
        ptx = os.path.join(d, t + '.ptx')
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'ptx2gcn.py'), ptx, '-o', os.path.join(d, t + '.ll'),
                            '--kernel', specs[t]['kernel']], capture_output=True, text=True)
        res[t]['translate'] = 'ok' if r.returncode == 0 else 'FAIL: ' + r.stderr.strip()[-400:]

    # ---------------- AMD ----------------
    if not a.skip_amd:
        ok = [t for t in a.tests if res[t]['translate'] == 'ok']
        files = [os.path.join(ROOT, 'host', 'runner.cpp'), os.path.join(ROOT, 'scripts', 'build_co.sh'),
                 os.path.join(ROOT, 'results', 'vocab_hipcc.txt')]
        srcs = sorted({specs[t]['at']['src'] for t in ok})
        files += [os.path.join(cases, s) for s in srcs] + [os.path.join(cases, t + '.spec') for t in ok]
        files += [os.path.join(a.work, t, t + '.ll') for t in ok]
        ssh(AMD, f'uptime; free -m | sed -n 2p; mkdir -p {AMD_DIR}')
        scp(files, f'{AMD}:{AMD_DIR}/')
        script = [f'set -u; cd {AMD_DIR}; chmod +x build_co.sh',
                  'if [ ! -x runner_amd ] || [ runner.cpp -nt runner_amd ]; then nice hipcc -O2 --offload-arch=gfx1030 -o runner_amd runner.cpp 2>&1 | tail -3; fi',
                  'mn() { grep -E "^\\s+[sv]_|^\\s+(ds|global|buffer|flat|scratch)_" "$1" | awk \'{print $1}\' | sort -u; }',
                  'cp vocab_hipcc.txt vocab.txt']
        script.append(r'''run_one() {
  t=$1; src=$2
  echo "== $t"; mkdir -p out_x/$t out_n/$t; rm -f out_x/$t/* out_n/$t/*
  if ./build_co.sh $t.ll $t.co > $t.build.log 2>&1; then echo ASSEMBLE_OK; else echo ASSEMBLE_FAIL; tail -5 $t.build.log; return; fi
  if nice hipcc -x hip -include hip/hip_runtime.h --genco --offload-arch=gfx1030 -O2 -w -o ${t}_nat.co $src > $t.nat.log 2>&1; then echo NATIVE_OK
    nice hipcc -x hip -include hip/hip_runtime.h --cuda-device-only -S -O2 -w --offload-arch=gfx1030 $src -o ${t}_nat.s >> $t.nat.log 2>&1
    # the native run goes first: whatever hipcc's own code for this source does on the card defines the vocabulary
    flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./runner_amd ${t}_nat.co $t.spec out_n/$t > out_n/$t/run.log 2>&1; echo "native rc=$?"; tail -2 out_n/$t/run.log
    if grep -q "^out" out_n/$t/run.log; then mn ${t}_nat.s >> vocab.txt; fi
  else echo NATIVE_FAIL; head -3 $t.nat.log; fi
  if grep -E "ds_[a-z0-9_]*(b96|dwordx3)" $t.s; then echo GATE_B96; return; fi
  sort -u vocab.txt -o vocab.txt; mn $t.s | comm -23 - vocab.txt > $t.newmn
  # memory-family mnemonics (ds_/global_/buffer_/flat_/scratch_) hipcc has not produced block the launch; new plain ALU
  # mnemonics (s_/v_) are reported (NOTE_NEWALU) but allowed: the LLVM backend selects them for ordinary integer/float IR.
  grep -E '^(ds|global|buffer|flat|scratch)_' $t.newmn > $t.newmem || true
  grep -vE '^(ds|global|buffer|flat|scratch)_' $t.newmn > $t.newalu || true
  if [ -s $t.newalu ]; then echo "NOTE_NEWALU: $(tr '\n' ' ' < $t.newalu)"; fi
  if [ -s $t.newmem ] && [ "$ALLOW_NEW" != 1 ]; then echo "GATE_NEWMEM: $(tr '\n' ' ' < $t.newmem)"; return; fi
  echo GATE_OK
  flock /tmp/xvendor-gpu.lock timeout -s KILL 60 nice ./runner_amd $t.co $t.spec out_x/$t > out_x/$t/run.log 2>&1; echo "xlat rc=$?"; tail -3 out_x/$t/run.log
}
export ALLOW_NEW=''' + ('1' if a.allow_new_mnemonics else '0'))
        for t in ok:
            script.append(f"run_one {t} {specs[t]['at']['src']}")
        r = ssh(AMD, '\n'.join(script), check=False, timeout=3600)
        print(r.stdout[-6000:])
        if r.returncode != 0:
            print('AMD script rc', r.returncode, r.stderr[-1500:])
        cur = None
        for line in r.stdout.splitlines():
            if line.startswith('== '):
                cur = line[3:].strip()
            elif cur in res:
                if line.startswith('ASSEMBLE_'):
                    res[cur]['assemble'] = line.strip()
                elif line.startswith('GATE_'):
                    res[cur]['gate'] = line.strip()
                elif line.startswith('NOTE_'):
                    res[cur]['notes'].append(line.strip())
        for t in ok:
            d = os.path.join(a.work, t)
            for sub in ('xlat', 'native'):
                subprocess.run(['rm', '-rf', os.path.join(d, sub)])
            r1 = subprocess.run(['scp', '-q', '-r'] + SSH_OPTS + [f'{AMD}:{AMD_DIR}/out_x/{t}', d + '/'], capture_output=True)
            if r1.returncode == 0:
                os.replace(os.path.join(d, t), os.path.join(d, 'xlat'))
            r2 = subprocess.run(['scp', '-q', '-r'] + SSH_OPTS + [f'{AMD}:{AMD_DIR}/out_n/{t}', d + '/'], capture_output=True)
            if r2.returncode == 0:
                os.replace(os.path.join(d, t), os.path.join(d, 'native'))
            subprocess.run(['scp', '-q'] + SSH_OPTS + [f'{AMD}:{AMD_DIR}/{t}.s', d + '/'], capture_output=True)
            subprocess.run(['scp', '-q'] + SSH_OPTS + [f'{AMD}:{AMD_DIR}/vocab.txt', os.path.join(ROOT, 'results', 'vocab_hipcc.txt')], capture_output=True)
        if not a.keep:
            ssh(AMD, f'rm -rf {AMD_DIR}', check=False)

    # ---------------- compare ----------------
    lines = []
    summary = {}
    for t in a.tests:
        sp = specs[t]
        d = os.path.join(a.work, t)
        rows = []
        names = [(n, sp['bufs'][n][0], n) for n in sp['outs']] + [(f'sym_{n}', v[0], n) for n, v in sp['outsyms'].items()]

        def load(sub, name):
            p = os.path.join(d, sub, name + '.bin')
            return open(p, 'rb').read() if os.path.exists(p) else None
        inputs = {}
        for n in sp['bufs']:
            b = load('nv', 'in_' + n)
            if b is not None:
                inputs[n] = b
        for n in sp['syms']:
            b = load('nv', 'in_sym_' + n)
            if b is not None:
                inputs['sym_' + n] = b
        model = models.MODELS.get(t)
        expect = model(inputs, sp) if (model and inputs) else {}
        inv = models.INVARIANTS.get(t)
        status_all = []
        for fname, typ, _ in names:
            pol = sp['cmp'].get(fname, sp['cmp'].get(fname.replace('sym_', ''), 'exact'))
            nv, xl, nat = load('nv', fname), load('xlat', fname), load('native', fname)
            cell = {'buf': fname, 'type': typ, 'policy': pol}
            if pol == 'invariant':
                cell['nv'] = cell['xlat'] = cell['native'] = 'n/a'
            else:
                cell['nv_vs_xlat'] = compare(typ, nv, xl, pol) if nv is not None and xl is not None else ('MISSING', '')
                cell['nat_vs_nv'] = compare(typ, nat, nv, pol) if nat is not None and nv is not None else ('n/a', '')
                cell['nat_vs_xlat'] = compare(typ, nat, xl, pol) if nat is not None and xl is not None else ('n/a', '')
                ex = expect.get(fname)
                cell['cpu_vs_xlat'] = compare(typ, ex, xl, pol) if ex is not None and xl is not None else ('n/a', '')
                cell['cpu_vs_nv'] = compare(typ, ex, nv, pol) if ex is not None and nv is not None else ('n/a', '')
            rows.append(cell)
        invres = {}
        if inv:
            for sub in ('nv', 'xlat', 'native'):
                outs = {n: load(sub, n) for n in sp['outs']}
                if all(v is not None for v in outs.values()):
                    invres[sub] = inv(outs, inputs)
        summary[t] = {'rows': rows, 'inv': invres}
        lines.append((t, res[t], rows, invres))

    md = ['# r1 test results (translated PTX on RX 6800 vs nvcc on A10G)\n',
          f'Generated {time.strftime("%Y-%m-%d %H:%M")} by tools/xvrun.py.\n',
          'Status legend: IDENTICAL = same bytes; EQUIV = only NaN payloads differ; ULP = within tolerance policy `ulp` (max ulp shown); '
          'DIFF = not equal; n/a = not available.\n']
    allgood = True
    rank = {'IDENTICAL': 0, 'EQUIV': 1, 'ULP': 2, 'DIFF': 3, 'MISSING': 4}
    summ = ['\n## Summary: translated (RX 6800) vs nvcc-compiled (A10G)\n',
            '| test | kernel | buffers | identical | NaN-payload-only | within ulp policy | different | CPU model |',
            '|---|---|---|---|---|---|---|---|']
    for t, r, rows, invres in lines:
        cnt = {k: 0 for k in rank}
        cpu = []
        for c in rows:
            if c['policy'] == 'invariant':
                continue
            cnt[c['nv_vs_xlat'][0]] += 1
            if c['cpu_vs_xlat'][0] != 'n/a':
                cpu.append(c['cpu_vs_xlat'][0])
        inv = invres.get('xlat')
        parts = []
        if cpu:
            parts.append('all identical' if all(x == 'IDENTICAL' for x in cpu) else ', '.join(sorted(set(cpu))))
        if inv:
            parts.append('invariant ' + ('PASS' if inv[0] else 'FAIL'))
        cpus = ', '.join(parts) or 'n/a'
        nb = sum(cnt.values())
        status = r['translate'] if r['translate'] != 'ok' else ''
        summ.append(f'| {t} | `{specs[t]["kernel"]}` | {nb}{" (+ invariant)" if inv else ""} | {cnt["IDENTICAL"]} | {cnt["EQUIV"]} | {cnt["ULP"]} | '
                    f'{cnt["DIFF"] + cnt["MISSING"]} {status} | {cpus} |')
    md.extend(summ)
    for t, r, rows, invres in lines:
        md.append(f'\n## {t}\n')
        md.append(f'kernel `{specs[t]["kernel"]}`, source `{specs[t]["at"]["src"]}`' + (f', nvcc flags `{specs[t]["at"]["nvcc"]}`' if 'nvcc' in specs[t]['at'] else '') + '\n')
        md.append(f'- translate: {r["translate"]}; assemble: {r["assemble"]}; gate: {r["gate"]}' + ''.join(f'; {n}' for n in r['notes']) + '\n')
        md.append('| buffer | type | policy | translated vs A10G | translated vs hipcc-native | A10G vs hipcc-native | CPU model vs translated |')
        md.append('|---|---|---|---|---|---|---|')
        for c in rows:
            if c['policy'] == 'invariant':
                md.append(f'| {c["buf"]} | {c["type"]} | invariant | see below | | | |')
                continue
            def f(x):
                return x[0] + (f' ({x[1]})' if x[1] else '')
            md.append(f'| {c["buf"]} | {c["type"]} | {c["policy"]} | {f(c["nv_vs_xlat"])} | {f(c["nat_vs_xlat"])} | {f(c["nat_vs_nv"])} | {f(c["cpu_vs_xlat"])} |')
            if c['nv_vs_xlat'][0] not in ('IDENTICAL', 'EQUIV', 'ULP'):
                allgood = False
        for sub, (ok_, msg) in invres.items():
            md.append(f'- invariant on {sub} output: {"PASS" if ok_ else "FAIL"} ({msg})')
            if sub == 'xlat' and not ok_:
                allgood = False
    text = '\n'.join(md) + '\n'
    if a.md:
        open(a.md, 'w').write(text)
    print(text)
    json.dump({t: {'translate': res[t]['translate'], 'assemble': res[t]['assemble'], 'gate': res[t]['gate']} for t in a.tests},
              open(os.path.join(a.work, 'last.json'), 'w'))
    sys.exit(0 if allgood else 1)


if __name__ == '__main__':
    main()
