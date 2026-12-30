"""Training and basic attacks for this project. Data files come from prepare_rsna.py or prepare_data.py.

  python study.py train  --role target    --seed 1 --data rsna_224.npz --out runs
  python study.py train  --role surrogate --seed 1 --data ... --out runs
  python study.py train  --role defended  --seed 1 --data ... --out runs   (GPU advised)
  python study.py attack --victim target  --seed 1 --data ... --out runs
  python study.py report --victim target  --seed 1 --data ... --out runs

Training resumes from the last finished epoch, so re-run the same command after a disconnect.
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score, roc_curve

EPS = [2, 4, 8]          # /255
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    """Takes one grayscale channel in [0, 1]; replication and normalisation are inside the model."""
    def __init__(self, arch, pretrained=True):
        super().__init__()
        self.net = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1" if pretrained else None)
        if arch == "resnet18":
            self.net.fc = nn.Linear(self.net.fc.in_features, 2)
        elif arch == "densenet121":
            self.net.classifier = nn.Linear(self.net.classifier.in_features, 2)
        else:
            self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return self.net(x.contiguous(memory_format=torch.channels_last))


ROLES = {"target": ("resnet18", 32), "surrogate": ("densenet121", 16), "surrogate_b": ("efficientnet_b0", 32),
         "defended": ("resnet18", 32)}


def load(path, split, limit=0):
    d = np.load(path, allow_pickle=False)
    x, y = d[f"{split}_images"], d[f"{split}_labels"].ravel().astype(np.int64)
    if limit:                                   # smoke tests only: mixed-class subset
        i = np.random.RandomState(0).permutation(len(y))[:limit]
        x, y = x[i], y[i]
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y)


def batch(x, y, idx):
    return x[idx].to(DEV).float() / 255, y[idx].to(DEV)


def augment(x):
    n = len(x)
    a = (torch.rand(n, device=x.device) * 14 - 7) * np.pi / 180
    z = torch.zeros_like(a)
    theta = torch.stack([torch.stack([a.cos(), -a.sin(), z], 1), torch.stack([a.sin(), a.cos(), z], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    b = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=x.device)
    c = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=x.device)
    x = x * b
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m).clamp(0, 1)


def pgd(model, x, y, eps, steps, alpha, random_start=True):
    """FGSM is steps=1, alpha=eps, random_start=False. Full precision throughout."""
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1) if random_start else x.clone()
    for _ in range(steps):
        adv.requires_grad_(True)
        # reduction="sum": each image's gradient is independent of batch size
        g, = torch.autograd.grad(F.cross_entropy(model(adv), y, reduction="sum"), adv)
        adv = adv.detach() + alpha * g.sign()
        adv = torch.max(torch.min(adv, x + eps), x - eps).clamp(0, 1)
    return adv.detach()


@torch.no_grad()
def probs(model, xs, bs=32):
    model.eval()
    return torch.cat([model(xs[i:i + bs]).softmax(1)[:, 1].cpu() for i in range(0, len(xs), bs)])


def bal_acc(p, y, t=0.5):
    p, y = np.asarray(p), np.asarray(y)
    return ((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def save(obj, path):
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)


def train(a):
    arch, bs = ROLES[a.role]
    base = f"{a.out}/{a.role}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    seed_all(a.seed)
    xt, yt = load(a.data, "train", a.limit)
    xv, yv = load(a.data, "val", a.limit)
    cnt = torch.bincount(yt, minlength=2).float()
    w = (len(yt) / (2 * cnt)).to(DEV)
    model = Net(arch).to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    amp = lambda: torch.autocast(DEV, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16)
    start, best, bad, hist = 0, -float("inf"), 0, []
    if os.path.exists(base + "_last.pt"):
        s = torch.load(base + "_last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        start, best, bad, hist = s["epoch"] + 1, s["best"], s["bad"], s["hist"]
    for ep in range(start, a.epochs):
        if bad >= a.patience:
            break
        seed_all(a.seed * 1000 + ep)            # makes a resumed run follow the same path
        t0, tot = time.time(), 0.0
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            x, y = batch(xt, yt, idx)
            x = augment(x)
            opt.zero_grad(set_to_none=True)
            if a.role == "defended":
                model.eval()
                adv = pgd(model, x, y, 4 / 255, 7, 1 / 255)
                model.train()
                with amp():
                    out = model(torch.cat([x, adv]))
                l1, l2 = out.float().chunk(2)
                loss = (F.cross_entropy(l1, y, weight=w) + F.cross_entropy(l2, y, weight=w)) / 2
            else:
                model.train()
                with amp():
                    out = model(x)
                loss = F.cross_entropy(out.float(), y, weight=w)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(idx)
        model.eval()
        vl, vp = 0.0, []
        for i in range(0, len(yv), 32):
            x, y = batch(xv, yv, slice(i, i + 32))
            if a.role == "defended":
                x = pgd(model, x, y, 4 / 255, 20, 1 / 255)
            with torch.no_grad():
                o = model(x)
            vl += F.cross_entropy(o, y, weight=w, reduction="sum").item()
            vp.append(o.softmax(1)[:, 1].cpu())
        vl /= w[yv.to(DEV)].sum().item()
        vb = float(bal_acc(torch.cat(vp), yv))
        score = vb if a.role == "defended" else -vl
        hist.append(dict(epoch=ep, train_loss=tot / len(yt), val_loss=vl, val_bal_acc=vb, sec=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        if score > best:
            best, bad = score, 0
            save(model.state_dict(), base + "_best.pt")
        else:
            bad += 1
        save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep,
                  best=best, bad=bad, hist=hist), base + "_last.pt")
        json.dump(hist, open(base + "_history.json", "w"), indent=1)
    open(base + "_done", "w").close()


def get(a, role):
    m = Net(ROLES[role][0], pretrained=False)
    m.load_state_dict(torch.load(f"{a.out}/{role}_s{a.seed}_best.pt", map_location="cpu", weights_only=True))
    return m.to(DEV, memory_format=torch.channels_last).eval()


def attack(a):
    """Saves test-set pneumonia probabilities for every condition; metrics are computed in report()."""
    victim, sur = get(a, a.victim), get(a, "surrogate")
    x8, y8 = load(a.data, "test", a.limit)
    path = f"{a.out}/{a.victim}_s{a.seed}_probs.npz"
    res = dict(np.load(path)) if os.path.exists(path) else {}
    xv, yv = load(a.data, "val", a.limit)
    res.update(y=y8.numpy(), y_val=yv.numpy())
    bs = 32
    n = len(y8)
    conds = [("clean", 0)] + [(k, e) for e in EPS for k in ("noise", "wb_fgsm", "wb_pgd", "tr_fgsm", "tr_pgd")]
    for name, e in conds:
        key = f"{name}_{e}"
        if key in res:
            continue
        seed_all(a.seed * 100 + e)
        t0, eps, pv, ps, l2, li = time.time(), e / 255, [], [], [], []
        for i in range(0, n, bs):
            x, y = batch(x8, y8, slice(i, i + bs))
            src = victim if name.startswith("wb") else sur
            if name == "clean":
                adv = x
            elif name == "noise":
                adv = (x + eps * (torch.randint(0, 2, x.shape, device=DEV) * 2 - 1)).clamp(0, 1)
            elif name.endswith("fgsm"):
                adv = pgd(src, x, y, eps, 1, eps, random_start=False)
            else:
                adv = pgd(src, x, y, eps, 20, eps / 4)
            d = (adv - x).flatten(1)
            assert d.abs().max() <= eps + 1e-6 and adv.min() >= 0 and adv.max() <= 1
            l2.append(d.norm(dim=1).cpu()); li.append(d.abs().amax(1).cpu())
            pv.append(probs(victim, adv)); ps.append(probs(sur, adv))
        res[key] = torch.cat(pv).numpy()
        res["sur_" + key] = torch.cat(ps).numpy()
        res["l2_" + key], res["linf_" + key] = torch.cat(l2).numpy(), torch.cat(li).numpy()
        if name == "clean":
            v = torch.cat([batch(xv, yv, slice(i, i + bs))[0] for i in range(0, len(yv), bs)])
            res["val_clean"] = probs(victim, v).numpy()
        np.savez(path + ".tmp.npz", **res); os.replace(path + ".tmp.npz", path)
        print(key, f"{time.time() - t0:.0f}s", flush=True)


def report(a):
    r = np.load(f"{a.out}/{a.victim}_s{a.seed}_probs.npz")
    y, yv = r["y"], r["y_val"]
    fpr, tpr, th = roc_curve(yv, r["val_clean"])
    tval = float(th[np.argmax(tpr - fpr)])
    rng = np.random.RandomState(0)
    boot = [rng.randint(0, len(y), len(y)) for _ in range(2000)]

    def flips(p0, p1, m):                       # attack success: flipped / correctly classified when clean
        ok = ((p0 >= .5) == y) & m
        return ok, ok & ((p1 >= .5) != y)

    def rate(p0, p1, m):
        ok, fl = flips(p0, p1, m)
        return float(fl.sum() / max(ok.sum(), 1))
    rows = {}
    for k in [k for k in r.files if k.split("_")[0] in ("clean", "noise", "wb", "tr")]:
        p, c, al = r[k], r["clean_0"], np.ones(len(y), bool)
        ok, fl = flips(c, p, al)
        s = [fl[b].sum() / max(ok[b].sum(), 1) for b in boot]
        row = dict(acc=float(((p >= .5) == y).mean()), bal_acc=float(bal_acc(p, y)),
                   sens=float((p[y == 1] >= .5).mean()), spec=float((p[y == 0] < .5).mean()),
                   auc=float(roc_auc_score(y, p)), bal_acc_val_threshold=float(bal_acc(p, y, tval)),
                   success=rate(c, p, al), success_ci95=[float(v) for v in np.percentile(s, [2.5, 97.5])],
                   success_pneumonia=rate(c, p, y == 1), success_normal=rate(c, p, y == 0),
                   true_class_conf_change=float((np.where(y == 1, p, 1 - p) - np.where(y == 1, c, 1 - c)).mean()),
                   mean_l2=float(r["l2_" + k].mean()), mean_linf=float(r["linf_" + k].mean()))
        if k.startswith("tr"):
            row["success_on_surrogate_itself"] = rate(r["sur_clean_0"], r["sur_" + k], al)
        rows[k] = row
    sc = r["sur_clean_0"]
    out = dict(victim=a.victim, seed=a.seed, val_threshold=tval, n_test=len(y),
               surrogate_clean=dict(bal_acc=float(bal_acc(sc, y)), auc=float(roc_auc_score(y, sc)),
                                    sens=float((sc[y == 1] >= .5).mean()), spec=float((sc[y == 0] < .5).mean())),
               conditions=rows)
    json.dump(out, open(f"{a.out}/{a.victim}_s{a.seed}_metrics.json", "w"), indent=1)
    print(json.dumps(out["surrogate_clean"]), "val threshold", round(tval, 3))
    for k, v in rows.items():
        print(f"{k:10s} acc {v['acc']:.3f} bal {v['bal_acc']:.3f} sens {v['sens']:.3f} spec {v['spec']:.3f} "
              f"auc {v['auc']:.3f} success {v['success']:.3f} [{v['success_ci95'][0]:.3f},{v['success_ci95'][1]:.3f}] "
              f"pneu {v['success_pneumonia']:.3f} norm {v['success_normal']:.3f} "
              f"surr {v.get('success_on_surrogate_itself', float('nan')):.3f} bal@val {v['bal_acc_val_threshold']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "attack", "report"])
    p.add_argument("--role", choices=list(ROLES)); p.add_argument("--victim", default="target", choices=["target", "defended"])
    p.add_argument("--seed", type=int, default=1); p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs"); p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="use a small subset, for smoke tests")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    {"train": train, "attack": attack, "report": report}[a.cmd](a)
