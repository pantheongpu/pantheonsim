"""Use a source-built CuPy on the simulator (scripts/build-cupy.sh).

Run under `vgpu run --preload`. Each check compares with NumPy.
"""
import numpy as np
import cupy as cp
import cupyx.scipy.sparse

host = np.random.default_rng(0).random((64, 64)).astype(np.float32)
gpu = cp.asarray(host)
square = host + 64 * np.eye(64, dtype=np.float32)


def same(got, want, tol=1e-3):
    np.testing.assert_allclose(cp.asnumpy(got), want, rtol=tol, atol=tol)


def raw_kernel():
    kernel = cp.RawKernel(
        r"""extern "C" __global__ void add(const float* x, float* y, int n) {
              int i = blockIdx.x * blockDim.x + threadIdx.x;
              if (i < n) y[i] = x[i] + 1.0f;
            }""",
        "add",
    )
    out = cp.empty_like(gpu.ravel())
    kernel((32,), (128,), args=(gpu.ravel(), out, cp.int32(gpu.size)))
    same(out, host.ravel() + 1)


def sparse():
    matrix = cupyx.scipy.sparse.csr_matrix(cp.where(gpu > 0.9, gpu, 0))
    same(matrix @ gpu[:, 0], np.where(host > 0.9, host, 0) @ host[:, 0])


def solve():
    got = cp.linalg.solve(cp.asarray(square), gpu[:, 0])
    same(got, np.linalg.solve(square, host[:, 0]))


checks = {
    "ufunc": lambda: same(cp.sin(gpu) + gpu, np.sin(host) + host),
    "reduction": lambda: same(gpu.sum(axis=0), host.sum(axis=0)),
    "sort": lambda: same(cp.sort(gpu.ravel()), np.sort(host.ravel())),
    "matmul (cuBLAS)": lambda: same(gpu @ gpu, host @ host),
    "solve (cuSOLVER)": solve,
    "fft (cuFFT)": lambda: same(cp.fft.fft2(gpu), np.fft.fft2(host), 1e-2),
    "random (cuRAND)": lambda: cp.random.rand(1000).mean(),
    "sparse (cuSPARSE)": sparse,
    "RawKernel (NVRTC)": raw_kernel,
}

assert cp.cuda.runtime.getDeviceCount() >= 1
for name, check in checks.items():
    check()
    print("ok", name, flush=True)
