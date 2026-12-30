"""Draw every figure in figures/.

  python src/make_figures.py --run runs/seed1 --data rsna_224.npz

Charts need only the saved results. The X-ray panels also need the prepared data file (see README).
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": GRID,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=12, fontweight="bold", pad=28)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=SOFT, fontsize=9, va="bottom")


def grouped(rows, series, path, head, sub, xlabel):
    """rows: [(label, [value or None per series])]; series: [(name, colour)]."""
    n = len(series); h = .8 / n
    fig, ax = plt.subplots(figsize=(8, .9 + .3 * n * len(rows) + .35 * len(rows)))
    for j, (name, col) in enumerate(series):
        for i, (_, v) in enumerate(rows):
            y = i + (j - (n - 1) / 2) * h
            if v[j] is None: ax.text(.01, y, "not tested", va="center", fontsize=9, color=SOFT); continue
            ax.barh(y, v[j], h * .88, color=col, label=name if i == 0 else None); ax.text(v[j] + .01, y, f"{v[j]:.0%}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_xticks(np.linspace(0, 1, 5)); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.set_xlabel(xlabel)
    title(ax, head, sub); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.62 / (fig.get_figheight() * .77)), ncol=n)
    fig.savefig(path); plt.close(fig)


def charts(run, out):
    L = lambda k: np.load(f"{run}/shift_surrogate_{k}_4.npz")
    rows = []
    for k, name in (("noise", "Random noise"), ("pgd", "PGD, transferred"), ("midi", "MI-DI-FGSM, transferred")):
        r = L(k); f = lambda c: float(r["flip"][r["ok"] & (r["y"] == c)].mean()); rows.append((name, [f(1), f(0)]))
    grouped(rows, [("Opacity missed", BLUE), ("Normal wrongly flagged", ORANGE)], f"{out}/attack_success.png", "Transferred attacks flip most predictions",
            "Correctly classified test images whose prediction changed, strength 4/255, seed 1", "Share of images")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, name, col in (("noise", "Random noise", ORANGE), ("pgd", "PGD, transferred", AQUA), ("midi", "MI-DI-FGSM, transferred", BLUE)):
        s = np.sort(L(k)["shift"]); s = s[~np.isnan(s)]
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=col, lw=2, label=name)
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(color=GRID, lw=.8); ax.set_xlim(0, 2); ax.set_ylim(0, 1.01); ax.tick_params(length=0)
    ax.set_xlabel("Explanation shift (1 − Spearman correlation of the Grad-CAM maps before and after)"); ax.set_ylabel("Share of images at or below")
    title(ax, "Attacks move the explanation further than noise does", "1,200 test images, strength 4/255, seed 1. Curves further right mean larger shifts."); ax.legend(frameon=False, loc="lower right")
    fig.savefig(f"{out}/explanation_shift.png"); plt.close(fig)

    p = f"{run}/detector_summary.csv"
    if os.path.exists(p):
        g = lambda v: float(v) if v else None
        rows = [(r["detector"], [g(r["direct"]), g(r["transferred"]), g(r["false_alarms_clean"])]) for r in csv.DictReader(open(p))]
        grouped(rows, [("Direct attack caught", BLUE), ("Transferred attack caught", ORANGE), ("False alarms on clean X-rays", AQUA)], f"{out}/detector_catch_rates.png",
                "Checks that catch direct attacks miss transferred ones", "Share of successful attacks caught, strength 4/255, seed 1. Direct = PGD, transferred = MI-DI-FGSM.", "Share of images")
    p = f"{os.path.dirname(run.rstrip('/'))}/detectors_all.csv"      # made by collect_results.py
    if os.path.exists(p):
        R = [r for r in csv.DictReader(open(p)) if r["built_on"] != "EfficientNet-B0" and r["trained_attack"] == r["test_attack"]]
        get = {(r["seed"], r["explanation"], r["trained_access"], r["test_attack"], r["test_access"]): float(r["caught"]) for r in R}
        kinds = [(a, w) for a in ("PGD", "MI-DI-FGSM") for w in ("direct", "transferred")]
        grouped([(f"{a}, {w}", [get.get(("1", "SHAP", t, a, w)) for t in ("direct", "transferred")]) for a, w in kinds],
                [("Detector trained on direct attacks", BLUE), ("Detector trained on transferred attacks", ORANGE)], f"{out}/matched_training.png",
                "Fair training narrows the gap but does not close it", "Share of successful attacks caught by the SHAP detector, strength 4/255, seed 1", "Share of images")
        if any(k[1] == "Grad-CAM" for k in get):
            grouped([(f"{a}, {w}", [get.get(("1", e, w, a, w)) for e in ("SHAP", "Grad-CAM")]) for a, w in kinds], [("SHAP maps", BLUE), ("Grad-CAM maps", ORANGE)],
                    f"{out}/gradcam_vs_shap.png", "SHAP and Grad-CAM detectors, trained the same way", "Share of successful attacks caught, seed 1. Each detector was trained on the kind of attack it is tested on.", "Share of images")
        seeds = sorted({k[0] for k in get})
        if len(seeds) > 1:
            grouped([(f"Seed {n}", [get.get((n, "SHAP", w, "PGD", w)) for w in ("direct", "transferred")]) for n in seeds], [("Direct PGD", BLUE), ("Transferred PGD", ORANGE)],
                    f"{out}/seeds.png", "The gap between direct and transferred attacks, by seed", "Share of successful attacks caught by the SHAP detector, trained on the same kind of attack", "Share of images")


def panels(run, data, out):
    import torch, torch.nn.functional as F
    from types import SimpleNamespace
    from study import get, load, seed_all
    from explanation_check import craft, run as forward
    a = SimpleNamespace(out=run, seed=1, data=data); T, S = get(a, "target"), get(a, "surrogate")
    X, Y = load(data, "test"); B = np.unpackbits(np.load(data)["test_boxes"], axis=1).reshape(-1, 224, 224)
    i = np.random.RandomState(4).permutation(len(Y))[:32]; x, y = X[i].float() / 255, Y[i]
    seed_all(1); adv = craft(S, x, y, 4 / 255)
    with torch.no_grad(): (o0, _, c0), (o1, _, c1) = forward(T, x), forward(T, adv)
    p0, p1 = o0.softmax(1), o1.softmax(1); hit = ((o0.argmax(1) == y) & (o1.argmax(1) != y)).numpy()
    pick = [k for c in (1, 0) for k in np.where(hit & (y.numpy() == c))[0][:2]]
    up = lambda c: F.interpolate(c.view(1, 1, 7, 7), size=224, mode="bilinear")[0, 0].numpy()
    words = ("normal", "opacity"); heads = ("Original X-ray", "After the attack", "Change (×20)", "Explanation before", "Explanation after")
    fig, ax = plt.subplots(len(pick), 5, figsize=(11, 2.55 * len(pick)))
    for r, k in enumerate(pick):
        o, v = x[k, 0].numpy(), adv[k, 0].numpy()
        for j, im in enumerate((o, v, .5 + 20 * (v - o))): ax[r, j].imshow(im, cmap="gray", vmin=0, vmax=1)
        for j, (im, c) in enumerate(((o, c0[k]), (v, c1[k])), 3):
            h = up(c); ax[r, j].imshow(im, cmap="gray", vmin=0, vmax=1); ax[r, j].imshow(h / max(h.max(), 1e-9), cmap="Blues", alpha=.55 * h / max(h.max(), 1e-9), vmin=0, vmax=1)
        if y[k] == 1:
            for j in (0, 3, 4): ax[r, j].contour(B[i[k]], levels=[.5], colors=ORANGE, linewidths=1.3)
        for j, (o_, p) in ((0, (o0, p0)), (1, (o1, p1))):
            m = int(o_[k].argmax()); ax[r, j].set_xlabel(f"model: {words[m]} ({float(p[k, m]):.0%})", color=INK, fontsize=9)
        ax[r, 0].set_ylabel(f"truth: {words[int(y[k])]}", color=INK)
        for q in ax[r]: q.set_xticks([]); q.set_yticks([]); [s.set_visible(False) for s in q.spines.values()]
    for j, t in enumerate(heads): ax[0, j].set_title(t, fontsize=10, loc="left")
    fig.text(.01, -.005, "Attack: MI-DI-FGSM made on DenseNet-121, tested on ResNet-18, strength 4/255. Orange: radiologists' boxes. Blue: Grad-CAM for the predicted class.\n"
             "The first two successful attacks per class from a random batch of 32. X-rays: NIH Clinical Center; annotations: RSNA.", color=SOFT, fontsize=8, va="top")
    fig.tight_layout(); fig.savefig(f"{out}/xray_before_after.png", dpi=150); plt.close(fig)
    ex = f"{out}/examples"; os.makedirs(ex, exist_ok=True)
    for n, k in enumerate(pick, 1):
        for nm, im in (("original", x[k, 0]), ("attacked", adv[k, 0])):
            plt.imsave(f"{ex}/{n}_{words[int(y[k])]}_{nm}.png", im.numpy(), cmap="gray", vmin=0, vmax=1)

    f = {k: f"{run}/shap_test_{k}.npz" for k in ("clean", "whitebox", "transfer")}
    if all(map(os.path.exists, f.values())):
        M = {k: np.load(v)["s"][i[pick]] for k, v in f.items()}; fig, ax = plt.subplots(len(pick), 4, figsize=(9, 2.4 * len(pick)))
        for r, k in enumerate(pick):
            ax[r, 0].imshow(x[k, 0], cmap="gray", vmin=0, vmax=1); ax[r, 0].set_ylabel(f"truth: {words[int(y[k])]}", color=INK)
            for j, n in enumerate(f, 1):
                s = F.avg_pool2d(torch.from_numpy(M[n][r])[None, None], 4)[0, 0].numpy(); lim = np.percentile(np.abs(F.avg_pool2d(torch.from_numpy(M["clean"][r])[None, None], 4).numpy()), 99.5)
                ax[r, j].imshow(s, cmap="RdBu_r", vmin=-lim, vmax=lim)
            for q in ax[r]: q.set_xticks([]); q.set_yticks([]); [s.set_visible(False) for s in q.spines.values()]
        for j, t in enumerate(("X-ray", "SHAP, clean", "SHAP, direct attack", "SHAP, transferred attack")): ax[0, j].set_title(t, fontsize=10, loc="left")
        fig.text(.01, -.005, "Red raises the predicted class's score and blue lowers it. Each row uses the colour scale of its clean map; maps are averaged over 4×4 pixels.", color=SOFT, fontsize=8, va="top")
        fig.tight_layout(); fig.savefig(f"{out}/shap_maps.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/seed1"); p.add_argument("--data", default="rsna_224.npz"); p.add_argument("--out", default="figures")
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); charts(a.run, a.out)
    if os.path.exists(a.data): panels(a.run, a.data, a.out)
    else: print("No data file, so the X-ray panels were skipped.")
