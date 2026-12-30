"""Rebuild of the SHAP-based detectors of Watson and Al Moubayed on the RSNA subset (seed 1, eps 4/255).

  python shap_check.py maps --sets a,b,c    # attacked images and their GradientSHAP maps (resumable)
  python shap_check.py compare              # detectors trained on each kind of attack, tested on every attack
  python shap_check.py compare --maps cam   # the same, with Grad-CAM maps in place of SHAP maps
  python shap_check.py evade [--maps cam]   # direct attacker who also tries to hide from the detector
  python shap_check.py detect               # SHAP-VAE (clean maps only) and SHAP-Conv (sees attacks in training)

Taken from the paper: GradientSHAP, dense VAE with two hidden layers and code size 5, the SHAP-Conv layers and
dropout, Adam, normalised maps. Not given there, chosen here: 16 SHAP samples, training images as the baseline,
the predicted-class output, VAE hidden sizes 256 and 64, learning rate 0.001, epochs, and PGD with 20 steps.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from study import get, load, pgd, seed_all
from explanation_check import BS, b, batches, craft, run

p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--data"); p.add_argument("--out")
p.add_argument("--sets", default=""); p.add_argument("--only", default="vae,direct,transfer,noise"); p.add_argument("--seed", type=int, default=1)
p.add_argument("--maps", choices=("shap", "cam"), default="shap"); p.add_argument("--train", default="whitebox,directmidi,transferpgd,transfer")
p.add_argument("--steps", type=int, default=20); p.add_argument("--n", type=int, default=300); a = p.parse_args()
EPS, N_SUB, SAMPLES = 4 / 255, 1000, 16
# whitebox = PGD on the target; directmidi = MI-DI-FGSM on the target; transfer = MI-DI-FGSM, transferpgd = PGD, both on
# DenseNet-121; transferb and transferpgdb = the same two on EfficientNet-B0.
SEEDS = {"noise": 11, "whitebox": 12, "transfer": 104, "directmidi": 13, "transferpgd": 14, "transferb": 15, "transferpgdb": 16}


def images(split):
    x, y = load(a.data, "train" if split == "sub" else split)
    if split == "sub":                                       # training images used to train the supervised detector
        i = np.random.RandomState(3).permutation(len(y))[:N_SUB]; x, y = x[i], y[i]
    return x, y


def shap(m, xs, base):
    out, pred = [], []
    for i in range(0, len(xs), BS):
        x = b(xs, i)
        with torch.no_grad(): k = m(x).argmax(1)
        s = torch.zeros_like(x)
        for _ in range(SAMPLES):
            r = b(base[torch.randint(0, len(base), (len(x),))], 0); t = torch.rand(len(x), 1, 1, 1)
            z = (r + t * (x - r)).requires_grad_(True)
            g, = torch.autograd.grad(m(z).gather(1, k[:, None]).sum(), z)
            s += (x - r) * g / SAMPLES
        out.append(s[:, 0].numpy().astype(np.float32)); pred.append(k.numpy())
    return np.concatenate(out), np.concatenate(pred)


def maps():
    T = get(a, "target"); base, _ = load(a.data, "train")
    for name in a.sets.split(","):
        f, g = f"{a.out}/shap_{name}.npz", f"{a.out}/cam_{name}.npz"
        if os.path.exists(f) and os.path.exists(g): continue
        split, kind = name.split("_"); x, y = images(split)
        if kind != "clean":
            seed_all(SEEDS[kind] + {"test": 0, "val": 100, "sub": 200}[split])
            S = T if kind in ("whitebox", "directmidi") else get(a, "surrogate_b" if kind.endswith("b") else "surrogate")
            fn = {"noise": lambda u, v: (u + EPS * (torch.randint(0, 2, u.shape) * 2 - 1)).clamp(0, 1),
                  "pgd": lambda u, v: pgd(S, u, v, EPS, 20, EPS / 4), "midi": lambda u, v: craft(S, u, v, EPS)}[
                "noise" if kind == "noise" else "pgd" if kind == "whitebox" or "pgd" in kind else "midi"]
            x = batches(x, y, fn)
        with torch.no_grad(): o, _, c = [torch.cat(t) for t in zip(*[run(T, b(x, i)) for i in range(0, len(x), BS)])]
        np.savez(g + ".tmp.npz", s=c.view(-1, 7, 7).numpy(), pred=o.argmax(1).numpy(), y=y.numpy()); os.replace(g + ".tmp.npz", g)
        if os.path.exists(f):                                # SHAP maps made earlier: confirm these are the same images
            print(name, "Grad-CAM added; same predictions as the SHAP set", round(float((np.load(f)["pred"] == o.argmax(1).numpy()).mean()), 4), flush=True); continue
        seed_all(21); s, k = shap(T, x, base)
        np.savez(f + ".tmp.npz", s=s, pred=k, y=y.numpy()); os.replace(f + ".tmp.npz", f)
        print(name, "correct", round(float((k == y.numpy()).mean()), 3), flush=True)


class VAE(nn.Module):
    def __init__(self, d=224 * 224, c=5):
        super().__init__()
        self.e = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()); self.mu, self.lv = nn.Linear(64, c), nn.Linear(64, c)
        self.d = nn.Sequential(nn.Linear(c, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, x):
        h = self.e(x); mu, lv = self.mu(h), self.lv(h).clamp(-8, 8)
        return self.d(mu + torch.randn_like(mu) * (lv / 2).exp() if self.training else mu), mu, lv


def conv():
    return nn.Sequential(nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 5), nn.Dropout(.4), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(89888, 256), nn.ReLU(), nn.Linear(256, 84), nn.Dropout(.4), nn.ReLU(), nn.Linear(84, 1))


def detect():
    D = {f[5:-4]: np.load(f"{a.out}/{f}") for f in os.listdir(a.out) if f.startswith("shap_") and f.endswith(".npz")}
    mu, sd = D["train_clean"]["s"].mean(), D["train_clean"]["s"].std()
    skip = () if "vae" in a.only else ("train_clean",)       # large, and only the VAE needs it
    X = {k: torch.from_numpy((v["s"] - mu) / sd) for k, v in D.items() if k not in skip}
    y = D["test_clean"]["y"]; ok = D["test_clean"]["pred"] == y
    kinds = ("noise", "whitebox", "transfer")
    fl = {k: D[f"test_{k}"]["pred"] != y for k in kinds}

    def show(name, score):
        s = {k: score(X[k]) for k in ["val_clean", "test_clean", "test_other"] + [f"test_{k}" for k in kinds] if k in X}
        s["other_clean"] = score(X["other_clean"]); th = np.quantile(s["val_clean"], .95); auc = lambda u, v: roc_auc_score(np.r_[np.zeros(len(u)), np.ones(len(v))], np.r_[u, v])
        print(f"\n{name}: false alarms clean {np.mean(s['test_clean'] > th):.3f}, other abnormalities {np.mean(s['other_clean'] > th):.3f}")
        rng = np.random.RandomState(0)
        for k in kinds:
            z = s[f"test_{k}"]; q = ok & fl[k]; hit = (z > th)[q]
            ci = np.percentile([hit[rng.randint(0, len(hit), len(hit))].mean() for _ in range(2000)], [2.5, 97.5])
            print(f"  {k:9s} flips {fl[k][ok].mean():.3f}; flagged {np.mean((z > th)[ok]):.3f}; of successful caught {hit.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]; AUC vs clean {auc(s['test_clean'][ok], z[ok]):.3f}, vs noise {auc(s['test_noise'][ok], z[ok]):.3f}", flush=True)

    if "vae" in a.only:
        vae(X, show)
    # SHAP values have extreme peaks, which stalled training at first; they are clipped and three learning rates tried.
    for tag, name, pos, neg in (("direct", "trained on direct attacks", "whitebox", ["clean"]), ("transfer", "trained on transferred attacks", "transfer", ["clean"]),
                                ("noise", "trained on transferred attacks against clean and noise", "transfer", ["clean", "noise"])):
        if tag not in a.only:
            continue
        cat = lambda s: (torch.cat([X[f"{s}_{pos}"]] + [X[f"{s}_{n}"] for n in neg]).clamp(-5, 5), torch.cat([torch.ones(len(X[f"{s}_{pos}"]))] + [torch.zeros(len(X[f"{s}_{n}"])) for n in neg]))
        (xt, yt), (xv, yv) = cat("sub"), cat("val"); pw = torch.tensor(float(len(neg))); best = (0, None, None)
        for lr in (3e-5, 1e-4, 3e-4):
            seed_all(2); c = conv(); opt = torch.optim.Adam(c.parameters(), lr)
            sc = lambda u: torch.cat([c(q[:, None].clamp(-5, 5))[:, 0] for q in u.split(64)])
            for ep in range(8):
                c.train()
                for i in torch.randperm(len(yt)).split(32):
                    loss = F.binary_cross_entropy_with_logits(c(xt[i][:, None])[:, 0], yt[i], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
                c.eval()
                with torch.no_grad(): v = roc_auc_score(yv, sc(xv))
                if v > best[0]: best = (v, {k: t.clone() for k, t in c.state_dict().items()}, lr)
        c.load_state_dict(best[1]); print("\nvalidation AUC", round(best[0], 3), "learning rate", best[2], end="")
        with torch.no_grad(): show(f"SHAP-Conv, {name}", lambda u: sc(u).numpy())


def vae(X, show):
    seed_all(1); m = VAE(); opt = torch.optim.Adam(m.parameters(), 1e-3); tr = X["train_clean"].flatten(1); best = (1e9, None)
    err = lambda u: torch.cat([((m(q)[0] - q) ** 2).mean(1) for q in u.flatten(1).split(256)])
    for ep in range(30):
        m.train()
        for i in torch.randperm(len(tr)).split(64):
            r, u, lv = m(tr[i]); loss = ((r - tr[i]) ** 2).mean() + -.5 * (1 + lv - u ** 2 - lv.exp()).sum(1).mean() / tr.shape[1]
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = err(X["val_clean"]).mean().item()
        if v < best[0]: best = (v, {k: t.clone() for k, t in m.state_dict().items()})
    m.load_state_dict(best[1])
    print("VAE validation error", round(best[0], 3), "(1 = predicts the mean)")
    with torch.no_grad(): show("SHAP-VAE, trained on clean maps only", lambda u: err(u).numpy())
    show("SHAP size only (mean absolute value)", lambda u: u.abs().mean((1, 2)).numpy())


def loader():
    """Maps by name, scaled with the clean training maps, clipped, 224 x 224."""
    L = lambda k: np.load(f"{a.out}/{a.maps}_{k}.npz")
    c0 = L("sub_clean")["s"]; mu, sd = float(c0.mean()), float(c0.std())
    N = lambda k: scale(torch.from_numpy(L(k)["s"]), mu, sd)
    return L, N, mu, sd


def scale(s, mu, sd):
    z = (s - mu) / sd
    if z.shape[-1] != 224: z = F.interpolate(z[:, None], size=224, mode="bilinear")[:, 0]
    return z.clamp(-5, 5)


def compare():
    """The same detector network, trained on one kind of attack at a time and tested on every attack."""
    L, N, _, _ = loader()
    tc = L("test_clean"); y = tc["y"]; ok = tc["pred"] == y
    tests = [k for k in SEEDS if os.path.exists(f"{a.out}/{a.maps}_test_{k}.npz")]
    fl = {k: L(f"test_{k}")["pred"] != y for k in tests}; rng = np.random.RandomState(0)
    for pos in a.train.split(","):
        if not os.path.exists(f"{a.out}/{a.maps}_val_{pos}.npz"): continue
        xt, xv = torch.cat([N("sub_" + pos), N("sub_clean")]), torch.cat([N("val_" + pos), N("val_clean")])
        yt, yv = (torch.cat([torch.ones(len(q) // 2), torch.zeros(len(q) // 2)]) for q in (xt, xv)); best = (0, None, None)
        w = f"{a.out}/{a.maps}conv_{pos}.pt"; sc = lambda u: torch.cat([c(q[:, None])[:, 0] for q in u.split(64)])
        if os.path.exists(w):                                # reuse a detector that is already trained
            s = torch.load(w, weights_only=True); best = (s["tuning_auc"], s["state"], s["lr"]); c = conv(); c.eval()
        for lr in () if best[1] else (1e-4, 3e-4):
            seed_all(2); c = conv(); opt = torch.optim.Adam(c.parameters(), lr)
            for ep in range(8):
                c.train()
                for i in torch.randperm(len(yt)).split(32):
                    loss = F.binary_cross_entropy_with_logits(c(xt[i][:, None])[:, 0], yt[i]); opt.zero_grad(); loss.backward(); opt.step()
                c.eval()
                with torch.no_grad(): v = roc_auc_score(yv, sc(xv))
                if v > best[0]: best = (v, {k: t.clone() for k, t in c.state_dict().items()}, lr)
        c.load_state_dict(best[1]); torch.save({"state": best[1], "tuning_auc": float(best[0]), "lr": best[2]}, w); del xt, xv
        with torch.no_grad(): z = {k: sc(N(k)).numpy() for k in ["val_clean", "test_clean", "other_clean"] + ["test_" + t for t in tests]}
        th = np.quantile(z["val_clean"], .95); np.savez(f"{a.out}/{a.maps}conv_{pos}_scores.npz", y=y, ok=ok, th=th, **z, **{"flip_" + k: v for k, v in fl.items()})
        print(f"\nseed {a.seed}, {a.maps}, trained on {pos}: tuning AUC {best[0]:.3f} (lr {best[2]}); false alarms clean {np.mean(z['test_clean'] > th):.3f}, other {np.mean(z['other_clean'] > th):.3f}")
        for k in tests:
            q, hit = ok & fl[k], (z["test_" + k] > th); h = hit[q]
            ci = np.percentile([h[rng.randint(0, len(h), len(h))].mean() for _ in range(2000)], [2.5, 97.5])
            auc = roc_auc_score(np.r_[np.zeros(ok.sum()), np.ones(ok.sum())], np.r_[z["test_clean"][ok], z["test_" + k][ok]])
            print(f"  {k:12s} flips {fl[k][ok].mean():.3f}; of successful caught {h.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]; all flagged {hit[ok].mean():.3f}; AUC {auc:.3f}", flush=True)


class Smooth(nn.Module):
    """Stands in for ReLU while attacking: ReLU has no second derivative, so the detector's gradient would vanish."""
    def forward(self, x): return F.softplus(x, beta=10)


def smooth(m):
    for n, c in m.named_children():
        if isinstance(c, nn.ReLU): setattr(m, n, Smooth())
        else: smooth(c)
    return m


def evade():
    """Attacker with the model and the detector. Each step flips the answer if it is still right, otherwise lowers the detector's score."""
    L, _, mu, sd = loader(); T = get(a, "target"); M = smooth(get(a, "target")); base, _ = load(a.data, "train")
    w = torch.load(f"{a.out}/{a.maps}conv_whitebox.pt", weights_only=True); C = conv(); C.load_state_dict(w["state"]); C.eval()
    for q in (T, M, C): q.requires_grad_(False)
    zs = np.load(f"{a.out}/{a.maps}conv_whitebox_scores.npz"); th = float(zs["th"])
    X, Y = load(a.data, "test"); idx = np.random.RandomState(5).permutation(np.where(zs["ok"])[0])[:a.n]; res = []; seed_all(31)

    def score(x, graph, samples=4):
        """Detector score of the explanation; on the smooth model when a gradient is needed."""
        m = M if graph else T
        with torch.no_grad(): k = T(x).argmax(1)
        if a.maps == "cam": e = run(m, x)[2].view(-1, 7, 7)
        else:
            r = torch.cat([b(base[torch.randint(0, len(base), (len(x),))], 0) for _ in range(samples)]); u = torch.rand(len(r), 1, 1, 1); xx = x.repeat(samples, 1, 1, 1)
            z = r + u * (xx - r); z = z if graph else z.requires_grad_(True)
            g, = torch.autograd.grad(m(z).gather(1, k.repeat(samples)[:, None]).sum(), z, create_graph=graph)
            e = ((xx - r) * g).view(samples, len(x), 224, 224).mean(0)
        return C(scale(e, mu, sd)[:, None])[:, 0]

    for i in range(0, len(idx), 10):
        j = idx[i:i + 10]; x, y = X[j].float() / 255, Y[j]
        adv = (x + torch.empty_like(x).uniform_(-EPS, EPS)).clamp(0, 1); best = adv.clone(); low = torch.full((len(x),), 1e9)
        for t in range(a.steps + 1):
            adv = adv.detach().requires_grad_(True); o = T(adv); m = o.gather(1, y[:, None])[:, 0] - o.gather(1, 1 - y[:, None])[:, 0]
            gc, = torch.autograd.grad(-m.sum(), adv); v = score(adv, True); gd, = torch.autograd.grad(-v.sum(), adv); v = v.detach()
            fooled = m.detach() < 0; new = torch.where(fooled, v, 1e6 + m.detach()); up = new < low
            low = torch.where(up, new, low); best[up] = adv.detach()[up]
            if t == a.steps: break
            g = torch.where((m.detach() < -.5)[:, None, None, None], gd, gc); lr = EPS / 4 if t < a.steps // 2 else EPS / 8
            adv = torch.max(torch.min(adv.detach() + lr * g.sign(), x + EPS), x - EPS).clamp(0, 1)
        f = (T(best).argmax(1) != y).numpy(); s = score(best, False, SAMPLES).detach().numpy(); res += list(zip(j, f, s))
        R = np.array(res); f, h = R[:, 1] > 0, R[:, 2] > th; pf = zs["test_whitebox"][R[:, 0].astype(int)] > th
        print(f"{len(R)} images: fooled {f.mean():.3f}; of those caught {h[f].mean():.3f}; plain PGD on the same images caught {pf.mean():.3f}; fooled and unseen {np.mean(f & ~h):.3f} vs {np.mean(~pf):.3f}", flush=True)
    np.savez(f"{a.out}/evade_{a.maps}.npz", idx=R[:, 0].astype(int), fooled=f, score=R[:, 2], th=th, plain_caught=pf)


{"maps": maps, "detect": detect, "compare": compare, "evade": evade}[a.cmd]()
