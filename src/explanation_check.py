"""The clean-only Grad-CAM check: does it catch transferred attacks, and can a transferred attacker hide from it?

  python explanation_check.py fit     # detectors, thresholds and false alarms
  python explanation_check.py tune    # attacker picks lambda on the surrogate, tuning images only
  python explanation_check.py attack --kind noise|standard|adaptive|whitebox
  python explanation_check.py report
Common options: --data rsna_224.npz --out runs --sur surrogate --seed 1 --eps 4
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from study import get, load, seed_all

BS = 32
border = torch.ones(7, 7); border[1:6, 1:6] = 0
border = border.flatten()


def feats(m, x):
    x = (x.expand(-1, 3, -1, -1) - m.mean) / m.std
    n = m.net
    if hasattr(n, "fc"):
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x)))), n.fc
    if isinstance(n.classifier, torch.nn.Sequential):
        return n.features(x), n.classifier[1]
    return F.relu(n.features(x)), n.classifier


def run(m, x):
    """Logits, pooled features and the closed-form Grad-CAM map of the predicted class."""
    f, h = feats(m, x)
    g = f.mean((2, 3)); o = h(g)
    return o, g, torch.einsum("bchw,bc->bhw", f, h.weight[o.argmax(1)]).relu().flatten(1)


class Check:
    """Distance of (map vs class average, map entropy, border share) from clean training images."""
    def __init__(self, cams, preds):
        self.ref = torch.stack([F.normalize(cams[preds == k], dim=1, eps=1e-6).mean(0) for k in (0, 1)])
        z = self.features(cams, preds)
        self.mu = z.mean(0)
        self.prec = torch.linalg.inv(torch.cov(z.T) + 1e-6 * torch.eye(3))

    def features(self, c, k):
        p = c / (c.sum(1, keepdim=True) + 1e-6)
        return torch.stack([1 - F.cosine_similarity(c, self.ref[k], dim=1, eps=1e-6),
                            -(p * (p + 1e-6).log()).sum(1), (p * border).sum(1)], 1)

    def score(self, c, k):
        d = self.features(c, k) - self.mu
        return ((d @ self.prec * d).sum(1) + 1e-6).sqrt()


@torch.no_grad()
def outputs(m, xs):
    r = [run(m, b(xs, i)) for i in range(0, len(xs), BS)]
    return [torch.cat(t) for t in zip(*r)]


def b(xs, i):
    x = xs[i:i + BS]
    return x.float() / 255 if x.dtype == torch.uint8 else x


class Suite:
    """The explanation check plus three comparison checks. Higher score = more suspicious."""
    def __init__(self, m, a):
        x, _ = load(a.data, "train"); o, g, c = outputs(m, x)
        self.m, self.check = m, Check(c, o.argmax(1))
        self.gm = g.mean(0); d = g - self.gm
        cov = d.T @ d / len(d); s = 0.1                      # shrink towards a diagonal matrix
        self.gp = torch.linalg.inv((1 - s) * cov + s * cov.diagonal().mean() * torch.eye(len(cov)))

    def scores(self, xs):
        o, g, c = outputs(self.m, xs)
        p = o.softmax(1); d = g - self.gm
        seed_all(7); ch = torch.zeros(len(xs))
        for _ in range(4):                                   # prediction change under Gaussian noise, sd 0.03
            q = torch.cat([run_logits(self.m, (z + 0.03 * torch.randn_like(z)).clamp(0, 1)) for z in (b(xs, i) for i in range(0, len(xs), BS))])
            ch += (q.softmax(1)[:, 1] - p[:, 1]) / 4
        return dict(pred=o.argmax(1), explanation=self.check.score(c, o.argmax(1)), confidence=1 - p.max(1)[0],
                    features=(d @ self.gp * d).sum(1).sqrt(), noise_change=ch.abs())


@torch.no_grad()
def run_logits(m, x):
    return m(x)


CHECKS = ["explanation", "confidence", "features", "noise_change"]


def diverse(x):
    if torch.rand(1) > .5:
        return x
    s = int(torch.randint(200, 224, (1,))); q = 224 - s
    l, t = int(torch.randint(0, q + 1, (1,))), int(torch.randint(0, q + 1, (1,)))
    return F.pad(F.interpolate(x, size=s, mode="nearest"), (l, q - l, t, q - t))


def craft(m, x, y, eps, lam=0.0, check=None, steps=10, di=True):
    """MI-DI-FGSM. With lam > 0 it also pushes down the check's score, rebuilt on the attacker's own model."""
    adv, g = x.clone(), torch.zeros_like(x)
    for _ in range(steps):
        adv.requires_grad_(True)
        if lam == 0:
            loss = F.cross_entropy(m(diverse(adv) if di else adv), y, reduction="sum")
        else:
            o, _, c = run(m, diverse(adv) if di else adv)
            loss = F.cross_entropy(o, y, reduction="sum") - lam * check.score(c, o.argmax(1)).sum()
        d, = torch.autograd.grad(loss, adv)
        g = g + d / d.abs().mean((1, 2, 3), keepdim=True).clamp_min(1e-12)
        a = eps / steps if di else eps / 10
        adv = torch.max(torch.min(adv.detach() + a * g.sign(), x + eps), x - eps).clamp(0, 1)
    return adv.detach()


def batches(x, y, f):
    return torch.cat([f(b(x, i), y[i:i + BS]) for i in range(0, len(y), BS)])


def main(a):
    eps, tag = a.eps / 255, f"{a.out}/check_{a.sur}_s{a.seed}"
    if a.cmd == "fit":
        S = Suite(get(a, "target"), a); res = {}
        th = {k: float(np.quantile(v, .95)) for k, v in S.scores(load(a.data, "val")[0]).items() if k in CHECKS}
        for s in ("val", "test", "other"):
            x, y = load(a.data, s); z = S.scores(x)
            np.savez(f"{a.out}/clean_{s}.npz", y=y, **{k: v.numpy() for k, v in z.items()})
            res[s] = {k: float((z[k].numpy() > th[k]).mean()) for k in CHECKS}
            print(s, "false alarms", {k: round(v, 3) for k, v in res[s].items()})
        json.dump(dict(thresholds=th, false_alarms=res), open(f"{a.out}/check_fit.json", "w"), indent=1)
        return
    if a.cmd == "tune":                                      # nothing here touches the target
        m = get(a, a.sur); x, _ = load(a.data, "train"); o, _, c = outputs(m, x); ck = Check(c, o.argmax(1))
        x, y = load(a.data, "val"); o, _, c = outputs(m, x); t = float(np.quantile(ck.score(c, o.argmax(1)), .95))
        ok, res = o.argmax(1) == y, {}
        for lam in map(float, a.lams.split(",")):
            seed_all(5); o, _, c = outputs(m, batches(x, y, lambda u, v: craft(m, u, v, eps, lam, ck)))
            fl = o.argmax(1) != y; pas = ck.score(c, o.argmax(1)) <= t
            res[lam] = float((fl & pas)[ok].float().mean())
            print(f"lambda {lam}: flips {fl[ok].float().mean():.3f}, flips and passes own check {res[lam]:.3f}", flush=True)
        old = json.load(open(tag + "_tune.json")) if os.path.exists(tag + "_tune.json") else {}
        old.update({str(k): v for k, v in res.items()}); json.dump(old, open(tag + "_tune.json", "w"))
        return
    if a.cmd == "attack":
        T = get(a, "target"); x, y = load(a.data, "test"); lam = 0.0
        src = T if a.kind == "whitebox" else get(a, a.sur)
        ck = None
        if a.kind in ("adaptive", "whitebox"):
            tr, _ = load(a.data, "train"); o, _, c = outputs(src, tr); ck = Check(c, o.argmax(1))
            t = json.load(open(tag + "_tune.json")); lam = a.lam or float(max(t, key=t.get))
        seed_all(100 + a.eps)
        f = {"noise": lambda u, v: (u + eps * (torch.randint(0, 2, u.shape) * 2 - 1)).clamp(0, 1),
             "standard": lambda u, v: craft(src, u, v, eps),
             "adaptive": lambda u, v: craft(src, u, v, eps, lam, ck),
             "whitebox": lambda u, v: craft(src, u, v, eps, lam, ck, steps=40, di=False)}[a.kind]
        adv = batches(x, y, f)
        assert (adv - x.float() / 255).abs().max() <= eps + 1e-6
        z = Suite(T, a).scores(adv)
        np.savez(f"{tag}_{a.kind}_{a.eps}.npz", y=y, lam=lam, **{k: v.numpy() for k, v in z.items()})
        print(a.kind, "lambda", lam, "done", flush=True)
        return
    th = json.load(open(f"{a.out}/check_fit.json"))["thresholds"]
    c = np.load(f"{a.out}/clean_test.npz"); y = c["y"]; ok = c["pred"] == y
    rng = np.random.RandomState(0); bs = [rng.randint(0, ok.sum(), ok.sum()) for _ in range(2000)]
    ci = lambda v: f"{v.mean():.3f} [{np.percentile([v[i].mean() for i in bs], 2.5):.3f},{np.percentile([v[i].mean() for i in bs], 97.5):.3f}]"
    und = {}
    for kind in ("noise", "standard", "adaptive", "whitebox"):
        p = f"{tag}_{kind}_{a.eps}.npz"
        if not os.path.exists(p):
            continue
        r = np.load(p); fl = (r["pred"] != y)[ok]
        print(f"\n{kind} (lambda {float(r['lam'])}): flips {ci(fl.astype(float))}; missed opacity {fl[y[ok] == 1].mean():.3f}, normal flagged {fl[y[ok] == 0].mean():.3f}")
        for k in CHECKS:
            al = (r[k] > th[k])[ok]; u = (fl & ~al).astype(float); und[kind, k] = u
            print(f"  {k:12s} catches {al.mean():.3f} of all, {al[fl].mean():.3f} of successful; AUC {roc_auc_score(np.r_[np.zeros(len(y)), np.ones(ok.sum())], np.r_[c[k], r[k][ok]]):.3f}; "
                  f"undetected success {ci(u)}; missed opacity undetected {u[y[ok] == 1].mean():.3f}")
    if ("adaptive", "explanation") in und:
        print("\nadaptive minus standard, undetected success:", ci(und["adaptive", "explanation"] - und["standard", "explanation"]))
    if ("standard", "explanation") in und:
        for k in CHECKS[1:]:
            print(f"standard attack, undetected with {k} minus undetected with explanation:", ci(und["standard", k] - und["standard", "explanation"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["fit", "tune", "attack", "report"])
    p.add_argument("--kind", choices=["noise", "standard", "adaptive", "whitebox"]); p.add_argument("--data", default="rsna_224.npz")
    p.add_argument("--out", default="runs"); p.add_argument("--sur", default="surrogate"); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eps", type=int, default=4); p.add_argument("--lams", default="0.1,1,10"); p.add_argument("--lam", type=float, default=0)
    main(p.parse_args())
