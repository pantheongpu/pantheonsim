"""Round 37 part N (patch 0208, docs/libresolve-r37.md): PyTorch convolutions with cudnn.benchmark and no limit on the engines it times (cuDNN 9.28 compiles some of them with
NVRTC), then the card's cuSOLVER and cuFFT.   host_gpu_r37_libresolve.py [out.npz]"""
import sys, numpy as np, torch, torch.nn.functional as F
print("INFO", torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), flush=True)
torch.backends.cudnn.benchmark = True; torch.backends.cudnn.benchmark_limit = 0
g = torch.Generator().manual_seed(1); R = lambda *s: torch.randn(*s, generator=g).cuda(); r = {}
for n, x, w, k in (("conv3", (8, 32, 64, 64), (64, 32, 3, 3), {}), ("grouped", (8, 32, 64, 64), (64, 8, 3, 3), {"groups": 4}), ("dil", (8, 32, 64, 64), (64, 32, 3, 3), {"dilation": 3}), ("conv3d", (2, 8, 24, 32, 32), (16, 8, 3, 3, 3), {}), ("big", (4, 16, 64, 64), (16, 16, 15, 15), {"padding": 7})):
    for t in (torch.float32, torch.float16):
        a, b = R(*x).to(t), R(*w).to(t).requires_grad_(); a.requires_grad_(); f = F.conv3d if len(x) == 5 else F.conv2d
        for _ in range(3): b.grad = a.grad = None; y = f(a, b, **k); y.float().square().mean().backward()
        for q, v in (("y", y), ("gw", b.grad), ("gx", a.grad)): r[f"{n}-{t}-{q}{'-half' if t == torch.float16 else ''}"] = v
        print("CONV", n, t, float(y.detach().float().abs().sum()), flush=True)
a = R(512, 512); s = a @ a.T + 600 * torch.eye(512).cuda()
r["chol"] = torch.linalg.cholesky(s); r["eigh"] = torch.linalg.eigvalsh(s); r["fft"] = torch.fft.rfft(R(64, 4000))
print("SOLVER", float(r["chol"].sum()), "FFT", float(r["fft"].abs().sum()), flush=True)
if len(sys.argv) > 1: np.savez(sys.argv[1], **{k: v.detach().cpu().numpy() for k, v in r.items()})
print("END", flush=True)
