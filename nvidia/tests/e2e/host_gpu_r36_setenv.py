# Round 36 part A7 (docs/addmm-r36.md): a program that sets environment variables while turbo starts the card's driver on a thread of its own.
# run_host_gpu_r36_setenv_card.sh runs it many times.     host_gpu_r36_setenv.py [same|thread]   same: only the thread that calls CUDA; thread: another thread too
import os, sys, threading, time

os.environ["R36_A"] = "1"   # (from here on the C library's array of variables is on the heap: each new name frees it)
import torch

stop = False


def churn(tag, until):
    i = 0
    while time.perf_counter() < until and not stop:
        os.environ[f"R36_{tag}_{i}"] = "x" * (i % 97)
        if i % 3 == 2: del os.environ[f"R36_{tag}_{i - 1}"]
        i += 1
        if i % 50 == 0: junk = [bytearray(8 * (len(os.environ) + k)) for k in range(4)]   # (what the array left is written over)


if sys.argv[1:] == ["thread"]: threading.Thread(target=churn, args=("t", time.perf_counter() + 30), daemon=True).start()
a = torch.ones(1024, 1024, device="cuda")
churn("m", time.perf_counter() + 1.0)
s = float((a @ a).sum())
stop = True
assert s == 1024.0**3, s
print("ok")
