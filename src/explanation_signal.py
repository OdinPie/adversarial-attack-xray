"""Exploratory, added after the planned check failed: do explanation maps hold any usable sign of an attack?

A classifier is trained on tuning images (clean versus attacked) and tested on test images. It has seen the
attack, so it is a ceiling for checks built from these maps, not a defence. Also tests a second check that needs
no clean image: how much the map moves when slight noise is added.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from study import get, load, seed_all
from explanation_check import BS, b, batches, craft, outputs

p = argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--out"); a = p.parse_args(); a.seed = 1
T, S, eps = get(a, "target"), get(a, "surrogate"), 4 / 255


def describe(xs):
    o, g, c = outputs(T, xs)
    seed_all(9); q = torch.cat([(b(xs, i) + 0.02 * torch.randn(len(b(xs, i)), 1, 224, 224)).clamp(0, 1) for i in range(0, len(xs), BS)])
    c2 = outputs(T, q)[2]
    move = 1 - torch.nn.functional.cosine_similarity(c, c2, dim=1, eps=1e-6)
    shape = c / (c.sum(1, keepdim=True) + 1e-6)
    return dict(pred=o.argmax(1).numpy(), map_shape=shape.numpy(), map_raw=c.numpy(), features=g.numpy(), move=move.numpy())


D = {}
for s in ("val", "test"):
    f = f"{a.out}/signal_{s}.npz"
    if not os.path.exists(f):
        x, y = load(a.data, s); r = {"y": y.numpy()}
        seed_all(104 if s == "test" else 204)
        sets = {"standard": batches(x, y, lambda u, v: craft(S, u, v, eps)), "clean": x,
                "noise": batches(x, y, lambda u, v: (u + eps * (torch.randint(0, 2, u.shape) * 2 - 1)).clamp(0, 1))}
        for k, v in sets.items():
            r.update({f"{k}_{n}": q for n, q in describe(v).items()})
        np.savez(f, **r)
    D[s] = np.load(f)
v, t = D["val"], D["test"]; okv, okt = v["clean_pred"] == v["y"], t["clean_pred"] == t["y"]
for k in ("map_shape", "map_raw", "features"):
    for name, m in (("logistic", make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=6, cv=5, max_iter=3000))), ("forest", RandomForestClassifier(500, random_state=0, min_samples_leaf=3))):
        X = np.r_[v["clean_" + k][okv], v["standard_" + k][okv]]; m.fit(X, np.r_[np.zeros(okv.sum()), np.ones(okv.sum())])
        z = {c: m.predict_proba(t[f"{c}_{k}"][okt])[:, 1] for c in ("clean", "standard", "noise")}
        th = np.quantile(z["clean"], .95); auc = lambda c, o="clean": roc_auc_score(np.r_[np.zeros(okt.sum()), np.ones(okt.sum())], np.r_[z[o], z[c]])
        print(f"trained on {k:9s} {name:8s}: attack vs clean AUC {auc('standard'):.3f}, caught at 5% {np.mean(z['standard'] > th):.3f}; noise vs clean AUC {auc('noise'):.3f}; attack vs noise AUC {auc('standard', 'noise'):.3f}")
for c in ("noise", "standard"):
    print("map movement check,", c, "vs clean AUC %.3f" % roc_auc_score(np.r_[np.zeros(okt.sum()), np.ones(okt.sum())], np.r_[t["clean_move"][okt], t[c + "_move"][okt]]))
w = np.load(f"{a.out}/check_surrogate_s1_standard_4.npz")
print("same attack reproduced:", (w["pred"] == t["standard_pred"]).mean())
