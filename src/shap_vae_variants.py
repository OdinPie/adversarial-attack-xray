"""Exploratory: clean-only SHAP detectors on pooled maps, because the full-size autoencoder learned nothing.

  python shap_vae_variants.py runs/seed1      # needs the shap_*.npz files written by shap_check.py maps
"""
import os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

run = sys.argv[1]
load = lambda k: np.load(os.path.join(run, f"shap_{k}.npz"))
c = load("test_clean"); ok = c["pred"] == c["y"]


class VAE(nn.Module):
    def __init__(self, d, c=5):
        super().__init__()
        self.e = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()); self.mu, self.lv = nn.Linear(64, c), nn.Linear(64, c)
        self.d = nn.Sequential(nn.Linear(c, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, x):
        h = self.e(x); mu, lv = self.mu(h), self.lv(h).clamp(-8, 8)
        return self.d(mu + torch.randn_like(mu) * (lv / 2).exp() if self.training else mu), mu, lv


for n in (14, 28, 56):
    for mode in ("signed", "absolute"):
        def pooled(k):
            s = torch.from_numpy(load(k)["s"]); s = s.abs() if mode == "absolute" else s
            return F.avg_pool2d(s[:, None], 224 // n).flatten(1)
        tr = pooled("train_clean"); mu, sd = tr.mean(), tr.std(); tr = (tr - mu) / sd
        X = {k: (pooled(k) - mu) / sd for k in ("val_clean", "test_clean", "test_noise", "test_whitebox", "test_transfer")}
        torch.manual_seed(1); m = VAE(n * n); opt = torch.optim.Adam(m.parameters(), 1e-3); best = (1e9, None)
        err = lambda u: ((m(u)[0] - u) ** 2).mean(1)
        for _ in range(60):
            m.train()
            for i in torch.randperm(len(tr)).split(64):
                r, u, lv = m(tr[i]); loss = ((r - tr[i]) ** 2).mean() - .5 * (1 + lv - u ** 2 - lv.exp()).sum(1).mean() / tr.shape[1]
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v = err(X["val_clean"]).mean().item()
            if v < best[0]: best = (v, {k: t.clone() for k, t in m.state_dict().items()})
        m.load_state_dict(best[1]); pc = PCA(20, random_state=0).fit(tr.numpy())
        for name, f in (("VAE", lambda u: err(u).detach().numpy()), ("PCA", lambda u: ((pc.inverse_transform(pc.transform(u.numpy())) - u.numpy()) ** 2).mean(1))):
            s = {k: f(v) for k, v in X.items()}; th = np.quantile(s["val_clean"], .95)
            auc = lambda k: roc_auc_score(np.r_[np.zeros(ok.sum()), np.ones(ok.sum())], np.r_[s["test_clean"][ok], s[k][ok]])
            print(f"{n}x{n} {mode:8s} {name}: false alarms {np.mean(s['test_clean'] > th):.3f} | " + "; ".join(
                f"{k[5:]} AUC {auc(k):.3f}, flagged {np.mean(s[k][ok] > th):.3f}" for k in ("test_noise", "test_whitebox", "test_transfer")), flush=True)
