"""Train the GAT by imitation of the all-neighbour expert (paper Sec. 4.2 eq. 8, App. E.2):
MSE between predicted and expert actions, Adam, lr 1e-4."""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, time, yaml, csv
import numpy as np
import torch
from unison.oeclbf.attention import build_gat

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(CONFIG))
ap.add_argument("--data", default=str(EXPERT))
ap.add_argument("--out", default=str(GAT))
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--arch", default=None, help="legacy or paper_table (overrides config)")
ap.add_argument("--resume", action="store_true", help="continue from <out>.ckpt if present")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
if args.arch:
    cfg["gat"]["arch"] = args.arch
torch.set_num_threads(args.threads)
torch.manual_seed(0)
d = np.load(args.data)
X = torch.from_numpy(d["X"]).float()
A = torch.from_numpy(d["A"]).bool()
U = torch.from_numpy(d["U"]).float() / cfg["agent"]["v_max"]
M = torch.from_numpy(d["active"]).float()
dev = torch.device(args.device)
X, A, U, M = X.to(dev), A.to(dev), U.to(dev), M.to(dev)
print("device", dev, flush=True)
n = len(X)
perm = torch.randperm(n).to(dev)
n_val = n // 10
val, tr = perm[:n_val], perm[n_val:]
model = build_gat(cfg["gat"].get("arch", "legacy"), X.shape[-1], cfg["gat"]["hidden"]).to(dev)
print("arch", cfg["gat"].get("arch", "legacy"), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=cfg["gat"]["lr"])
epochs = args.epochs or cfg["gat"]["epochs"]
bs = cfg["gat"]["batch_size"]


def loss_on(idx):
    pred, _ = model(X[idx], A[idx])
    m = M[idx].unsqueeze(-1)
    return (((pred - U[idx]) ** 2) * m).sum() / (m.sum() * 2).clamp(min=1)


import os
ckpt_path = args.out + ".ckpt"
start = 1
if args.resume and os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["rng"]); start = ck["epoch"] + 1
    print("resumed at epoch", start, flush=True)
log = open(args.out.replace(".pt", "_loss.csv"), "a" if start > 1 else "w", newline="")
wr = csv.writer(log)
if start == 1:
    wr.writerow(["epoch", "train_mse", "val_mse"])
t0 = time.time()
for ep in range(start, epochs + 1):
    model.train()
    order = tr[torch.randperm(len(tr), device=dev)]
    tot, cnt = 0.0, 0
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        loss = loss_on(idx)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(idx); cnt += len(idx)
    if ep % 10 == 0 or ep == 1:
        model.eval()
        with torch.no_grad():
            v = loss_on(val).item()
        wr.writerow([ep, tot / cnt, v]); log.flush()
    if ep % 50 == 0 or ep == 1:
        print(f"epoch {ep} train {tot/cnt:.4f} val {v:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                    "epoch": ep}, ckpt_path)
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
print("done", time.time() - t0)
