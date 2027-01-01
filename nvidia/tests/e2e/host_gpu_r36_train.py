# Round 36 part A7 (docs/addmm-r36.md): a few deterministic training steps of a torchvision resnet18, all of its state and every step's loss written to <out>.
# run_host_gpu_r36_train_card.sh runs it on the card itself and under turbo, and compares the files.     host_gpu_r36_train.py <out> <tf32 0|1> [steps]
import os, sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # (set in the program on purpose: the next test in the script needs an environment the program has changed)
import torch, torchvision

out, tf32, steps = sys.argv[1], sys.argv[2] == "1", int(sys.argv[3]) if len(sys.argv) > 3 else 3
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
torch.manual_seed(0)
model = torchvision.models.resnet18(weights=None).cuda().train()
x, y = torch.randn(16, 3, 224, 224).cuda(), (torch.arange(16) % 1000).cuda()
opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
state = {}
for step in range(steps):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    state[f"loss {step}"] = loss.detach().cpu()
state.update((k, v.cpu().clone()) for k, v in model.state_dict().items())
torch.save(state, out)
