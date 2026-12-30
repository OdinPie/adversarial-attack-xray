"""Explanation shift of the target under noise and surrogate-made attacks."""
import sys, json, argparse
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from study import get, load, batch, pgd, seed_all
p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--out"); p.add_argument("--limit", type=int, default=0); p.add_argument("--eps", default="4"); p.add_argument("--sur", default="surrogate"); p.add_argument("--threads", type=int, default=4)
a = p.parse_args(); a.seed = 1; torch.set_num_threads(a.threads)

def feats(m, x):
    x = (x.expand(-1, 3, -1, -1) - m.mean) / m.std
    n = m.net
    if hasattr(n, "fc"):
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x)))), n.fc
    if isinstance(n.classifier, torch.nn.Sequential): return n.features(x), n.classifier[1]   # EfficientNet
    return F.relu(n.features(x)), n.classifier

def cam(m, x, y):
    """Closed-form Grad-CAM at the final feature map (global average pool + linear head)."""
    f, h = feats(m, x)
    return torch.einsum("bchw,bc->bhw", f, h.weight[y]).relu().flatten(1), h(f.mean((2, 3)))

def di(x):                                           # input diversity, p = 0.5
    if torch.rand(1) > .5: return x
    s = int(torch.randint(200, 224, (1,))); z = F.interpolate(x, size=s, mode="nearest"); q = 224 - s
    l, t = int(torch.randint(0, q + 1, (1,))), int(torch.randint(0, q + 1, (1,)))
    return F.pad(z, (l, q - l, t, q - t))

def midi(m, x, y, eps, steps=10):
    adv, g = x.clone(), torch.zeros_like(x)
    for _ in range(steps):
        adv.requires_grad_(True)
        d, = torch.autograd.grad(F.cross_entropy(m(di(adv)), y, reduction="sum"), adv)
        g = g + d / d.abs().mean((1, 2, 3), keepdim=True).clamp_min(1e-12)
        adv = torch.max(torch.min(adv.detach() + eps / steps * g.sign(), x + eps), x - eps).clamp(0, 1)
    return adv.detach()

def spear(u, v):
    from scipy.stats import rankdata
    u, v = rankdata(u.numpy(), axis=1), rankdata(v.numpy(), axis=1)
    u, v = u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
    d = np.sqrt((u ** 2).sum(1) * (v ** 2).sum(1)); return np.where(d > 0, (u * v).sum(1) / np.maximum(d, 1e-12), np.nan)

T, S = get(a, "target"), get(a, a.sur)
X, Y = load(a.data, "test", a.limit); rows = {}
BX = np.unpackbits(np.load(a.data)["test_boxes"], axis=1).reshape(-1, 224, 224).astype(np.float32)
if a.limit: BX = BX[np.random.RandomState(0).permutation(len(BX))[:a.limit]]
BX = F.avg_pool2d(torch.from_numpy(BX)[:, None], 32).flatten(1)          # share of each 7x7 cell inside a box
inbox = lambda c, b: ((c * b).sum(1) / c.sum(1).clamp_min(1e-9)).numpy()
with torch.no_grad():                                # closed form must equal the real forward pass
    x, y = batch(X, Y, slice(0, 8))
    for m in (T, S): assert torch.allclose(cam(m, x, y)[1], m(x), atol=1e-3)
for e in map(int, a.eps.split(",")):
    for name in ("noise", "midi", "pgd"):
        seed_all(100 + e); sh, ok, fl, sf, ib = [], [], [], [], []
        for i in range(0, len(Y), 32):
            x, y = batch(X, Y, slice(i, i + 32)); eps = e / 255
            if name == "noise": adv = (x + eps * (torch.randint(0, 2, x.shape) * 2 - 1)).clamp(0, 1)
            elif name == "pgd": adv = pgd(S, x, y, eps, 20, eps / 4)
            else: adv = midi(S, x, y, eps)
            assert (adv - x).abs().max() <= eps + 1e-6
            with torch.no_grad():
                p0 = T(x).argmax(1); c0, _ = cam(T, x, p0); c1, o1 = cam(T, adv, p0)
                s0, s1 = S(x).argmax(1), S(adv).argmax(1)
            b = BX[i:i + 32]; ib.append(np.stack([inbox(c0, b), inbox(c1, b)], 1))
            sh.append(1 - spear(c0, c1)); ok.append((p0 == y).numpy()); fl.append((o1.argmax(1) != p0).numpy())
            sf.append(np.where((s0 == y).numpy(), (s1 != y).numpy(), np.nan).astype(float))
        sh, ok, fl, sf = map(np.concatenate, (sh, ok, fl, sf)); yn = Y.numpy()
        rows[f"{name}_{e}"] = sh; held = ~fl; ib = np.concatenate(ib); q = (yn == 1) & ok
        np.savez(f"{a.out}/shift_{a.sur}_{name}_{e}.npz", shift=sh, ok=ok, flip=fl, box=ib, y=yn)
        print(f"{name:5s} eps {e}: success {fl[ok].mean():.3f} (pneu {fl[ok&(yn==1)].mean():.3f}, norm {fl[ok&(yn==0)].mean():.3f}) on-surrogate {np.nanmean(sf):.3f} | shift all {np.nanmean(sh):.3f} held {np.nanmean(sh[held]):.3f} n_held {held.sum()} undefined {np.isnan(sh).sum()} | in-box share {ib[q,0].mean():.3f}->{ib[q,1].mean():.3f}", flush=True)
        if name != "noise":
            m = held & ~np.isnan(sh) & ~np.isnan(rows[f"noise_{e}"]); d = (sh - rows[f"noise_{e}"])[m]
            r = np.random.RandomState(0); b = [d[r.randint(0, len(d), len(d))].mean() for _ in range(2000)]
            print(f"      paired shift minus noise, prediction held: {d.mean():.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] n={len(d)}", flush=True)
