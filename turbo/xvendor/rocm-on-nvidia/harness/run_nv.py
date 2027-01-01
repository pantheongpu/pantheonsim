#!/usr/bin/env python3
"""Load lifted PTX with the CUDA driver API (JIT) on an NVIDIA GPU, run the same cases the HIP
runner ran natively on the AMD GPU, and compare:
  (1) byte for byte against the native AMD output files (data/native/*.bin),
  (2) against an independent float32 reference computed with numpy.
Usage: run_nv.py kernels.ptx data/native"""
import ctypes, sys, os
import numpy as np

cuda = ctypes.CDLL("libcuda.so.1")
def ck(r, what=""):
    if r != 0:
        s = ctypes.c_char_p(); cuda.cuGetErrorString(r, ctypes.byref(s))
        raise RuntimeError(f"CUDA error {r} {s.value.decode() if s.value else ''} {what}")

class Ctx:
    def __init__(self, ptx_path):
        ck(cuda.cuInit(0))
        dev = ctypes.c_int(); ck(cuda.cuDeviceGet(ctypes.byref(dev), 0))
        name = ctypes.create_string_buffer(100); cuda.cuDeviceGetName(name, 100, dev)
        maj, mino = ctypes.c_int(), ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev); cuda.cuDeviceGetAttribute(ctypes.byref(mino), 76, dev)
        print(f"device: {name.value.decode()} sm_{maj.value}{mino.value}")
        pc = ctypes.c_void_p(); ck(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(pc), dev)); ck(cuda.cuCtxSetCurrent(pc))
        ptx = open(ptx_path, 'rb').read() + b'\0'
        elog = ctypes.create_string_buffer(8192); ilog = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 4)(5, 6, 3, 4)       # ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE_BYTES, INFO_LOG_BUFFER, ..._SIZE
        vals = (ctypes.c_void_p * 4)(ctypes.cast(elog, ctypes.c_void_p), ctypes.c_void_p(8192),
                                     ctypes.cast(ilog, ctypes.c_void_p), ctypes.c_void_p(8192))
        self.mod = ctypes.c_void_p()
        r = cuda.cuModuleLoadDataEx(ctypes.byref(self.mod), ptx, 4, opts, vals)
        if r != 0: print("JIT error log:", elog.value.decode()); ck(r, "cuModuleLoadDataEx")
        print("JIT ok (driver compiled the lifted PTX for this GPU)")

    def func(self, name):
        f = ctypes.c_void_p(); ck(cuda.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), name); return f

    def launch(self, f, grid, block, args):
        """args: list of ctypes values (c_uint64 pointers / c_int)"""
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        ck(cuda.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, None, ptrs, None), "launch")
        ck(cuda.cuCtxSynchronize(), "sync")

def dalloc(n):
    p = ctypes.c_uint64(); ck(cuda.cuMemAlloc_v2(ctypes.byref(p), n)); return p
def h2d(p, arr): ck(cuda.cuMemcpyHtoD_v2(p, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes))
def d2h(arr, p): ck(cuda.cuMemcpyDtoH_v2(arr.ctypes.data_as(ctypes.c_void_p), p, arr.nbytes))

def ref_block_sum(inp, n, grid):
    out = np.zeros(grid, np.float32)
    for b in range(grid):
        acc = np.zeros(256, np.float32)
        base = b * 256
        k = 0
        while True:
            idx = base + np.arange(256) + k * grid * 256
            live = idx < n
            if not live.any(): break
            acc[live] = acc[live] + inp[idx[live]]          # float32 adds, same order as the kernel loop
            k += 1
        sm = acc.copy(); s = 128
        while s > 0:
            sm[:s] = sm[:s] + sm[s:2 * s]; s >>= 1
        out[b] = sm[0]
    return out

def ref_mix(x, n, alpha):
    of = np.full(x.size, -7.0, np.float32); oi = np.full(x.size, -7, np.int32)
    xs = x[:n]; steps = xs & 15; h = xs.astype(np.int32).copy(); f = np.full(n, alpha, np.float32)
    for k in range(16):
        live = k < steps
        with np.errstate(over='ignore'):
            h2 = (h.astype(np.int64) * 1664525 + 1013904223).astype(np.int64)
        h2 = ((h2 + 2**31) % 2**32 - 2**31).astype(np.int32)
        h2 = h2 ^ (h2.view(np.uint32) >> 13).astype(np.int32)
        term = np.float32(0.001) * (h2 & 255).astype(np.float32)
        f2 = (f.astype(np.float64) * np.float64(1.0009765625) + term.astype(np.float64)).astype(np.float32)
        h = np.where(live, h2, h); f = np.where(live, f2, f)
    oi[:n] = h; of[:n] = np.where(xs > 1000, f, -f)
    return of, oi

def main():
    ptx, nat = sys.argv[1], sys.argv[2]
    c = Ctx(ptx)
    a = np.fromfile(f"{nat}/in_a.bin", np.float32); b = np.fromfile(f"{nat}/in_b.bin", np.float32); N = a.size
    da, db, dc = dalloc(N * 4), dalloc(N * 4), dalloc(N * 4)
    h2d(da, a); h2d(db, b)
    fails = 0
    f = c.func("vector_add")
    for n, grid, block, name in [(N, (N + 255) // 256, 256, "vector_add_n100003_b256"),
                                 (N, (N + 99) // 100, 100, "vector_add_n100003_b100"),
                                 (40, 4, 256, "vector_add_n40_g4_b256"), (1, 1, 1, "vector_add_n1_b1")]:
        out = np.full(N, -1.0, np.float32); h2d(dc, out)
        c.launch(f, grid, block, [ctypes.c_uint64(da.value), ctypes.c_uint64(db.value), ctypes.c_uint64(dc.value), ctypes.c_int(n)])
        d2h(out, dc)
        exp = np.full(N, -1.0, np.float32); exp[:n] = a[:n] + b[:n]
        nativ = np.fromfile(f"{nat}/{name}.bin", np.uint8)
        same_native = out.view(np.uint8).tobytes() == nativ.tobytes()
        same_ref = out.view(np.uint8).tobytes() == exp.view(np.uint8).tobytes()
        print(f"{name:28s} vs-native-AMD-bytes: {'IDENTICAL' if same_native else 'DIFFERENT'}   vs-numpy-reference: {'IDENTICAL' if same_ref else 'DIFFERENT'}")
        fails += (not same_native) + (not same_ref)
    g = c.func("block_sum")
    for n, grid, name in [(N, 37, "block_sum_n100003_g37"), (N, 400, "block_sum_n100003_g400"), (1000, 3, "block_sum_n1000_g3")]:
        dout = dalloc(grid * 4); out = np.full(grid, -1.0, np.float32); h2d(dout, out)
        c.launch(g, grid, 256, [ctypes.c_uint64(da.value), ctypes.c_uint64(dout.value), ctypes.c_int(n)])
        d2h(out, dout)
        exp = ref_block_sum(a, n, grid)
        nativ = np.fromfile(f"{nat}/{name}.bin", np.uint8)
        same_native = out.view(np.uint8).tobytes() == nativ.tobytes()
        same_ref = out.view(np.uint8).tobytes() == exp.view(np.uint8).tobytes()
        print(f"{name:28s} vs-native-AMD-bytes: {'IDENTICAL' if same_native else 'DIFFERENT'}   vs-numpy-reference: {'IDENTICAL' if same_ref else 'DIFFERENT'}   o[0]={out[0]:g}")
        fails += (not same_native) + (not same_ref)
    # mix: per-lane divergent loops (reference mirrors the compiler's contraction: f = fma(f, 1.0009765625, 0.001f*(float)(h&255)))
    x = np.fromfile(f"{nat}/in_x.bin", np.int32); alpha = np.float32(0.75)
    dx, df, di = dalloc(N * 4), dalloc(N * 4), dalloc(N * 4); h2d(dx, x)
    hf = c.func("mix")
    for n, grid, block, name in [(N, (N + 255) // 256, 256, "mix_n100003_b256"), (N, (N + 99) // 100, 100, "mix_n100003_b100"),
                                 (77, 3, 32, "mix_n77_g3_b32")]:
        of = np.full(N, -7.0, np.float32); oi = np.full(N, -7, np.int32); h2d(df, of); h2d(di, oi)
        c.launch(hf, grid, block, [ctypes.c_uint64(dx.value), ctypes.c_uint64(df.value), ctypes.c_uint64(di.value),
                                   ctypes.c_int(n), ctypes.c_float(0.75)])
        d2h(of, df); d2h(oi, di)
        rf, ri = ref_mix(x, n, alpha)
        nf = np.fromfile(f"{nat}/{name}.f.bin", np.uint8); ni = np.fromfile(f"{nat}/{name}.i.bin", np.uint8)
        sn = of.view(np.uint8).tobytes() == nf.tobytes() and oi.view(np.uint8).tobytes() == ni.tobytes()
        sr = of.view(np.uint8).tobytes() == rf.view(np.uint8).tobytes() and oi.view(np.uint8).tobytes() == ri.view(np.uint8).tobytes()
        print(f"{name:28s} vs-native-AMD-bytes: {'IDENTICAL' if sn else 'DIFFERENT'}   vs-numpy-reference: {'IDENTICAL' if sr else 'DIFFERENT'}")
        fails += (not sn) + (not sr)
    print("RESULT:", "ALL MATCH" if fails == 0 else f"{fails} MISMATCHES")
    return 1 if fails else 0

if __name__ == "__main__": sys.exit(main())
