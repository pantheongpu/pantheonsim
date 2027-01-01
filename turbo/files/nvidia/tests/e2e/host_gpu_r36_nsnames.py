"""Round 36 part C7 (patch 0195, docs/nsnames-r36.md): PyTorch, cuDNN first and cuSOLVER after it.   host_gpu_r36_nsnames.py [out.npz]"""
import sys, threading, numpy as np, torch, torch.nn.functional as F
print("INFO", torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(0), flush=True)
g = torch.Generator().manual_seed(1); R = lambda *s: torch.randn(*s, generator=g).cuda()
x, w = R(32, 32, 64, 64), R(64, 32, 3, 3).requires_grad_()
for _ in range(20): y = F.conv2d(x, w, padding=1); y.square().mean().backward()
print("CONV ok", float(w.grad.abs().sum()), flush=True)
a = R(512, 512); s = a @ a.T + 600 * torch.eye(512).cuda(); r = {}
for _ in range(20): r["chol"] = torch.linalg.cholesky(s); r["eigh"] = torch.linalg.eigvalsh(s); r["solve"] = torch.linalg.solve(s, a[:, :4]); r["svd"] = torch.linalg.svdvals(a)
print("SOLVER ok", float(r["chol"].sum()), flush=True)
def work(): torch.linalg.inv(s).sum().item(); F.conv2d(x, w, padding=1).sum().item()
t = [threading.Thread(target=work) for _ in range(4)]; [q.start() for q in t]; [q.join() for q in t]
r["conv"] = y; r["grad"] = w.grad
if len(sys.argv) > 1: np.savez(sys.argv[1], **{k: v.detach().cpu().numpy() for k, v in r.items()})
print("END", flush=True)
