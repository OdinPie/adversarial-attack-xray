"""Gathers every trained detector's scores into one table: python src/collect_results.py runs/seed1 runs/seed2 runs/seed3

Writes runs/detectors_all.csv, one row per seed, explanation, training attack and test attack.
"Caught" is the share of attacks that changed a correct answer and scored above the threshold, which is set
for 5% false alarms on the clean tuning images.
"""
import csv, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

NAMES = {"noise": ("Random noise", "none", "none"),
         "whitebox": ("PGD", "direct", "ResNet-18"), "directmidi": ("MI-DI-FGSM", "direct", "ResNet-18"),
         "transferpgd": ("PGD", "transferred", "DenseNet-121"), "transfer": ("MI-DI-FGSM", "transferred", "DenseNet-121"),
         "transferpgdb": ("PGD", "transferred", "EfficientNet-B0"), "transferb": ("MI-DI-FGSM", "transferred", "EfficientNet-B0")}


def main(folders):
    rows = []
    for d in folders:
        for maps in ("shap", "cam"):
            for tr in NAMES:
                f = f"{d}/{maps}conv_{tr}_scores.npz"
                if not os.path.exists(f): continue
                z = np.load(f); ok, th = z["ok"], float(z["th"]); rng = np.random.RandomState(0)
                for te in NAMES:
                    if "test_" + te not in z: continue
                    s = z["test_" + te]; hit = (s > th)[ok & z["flip_" + te]]
                    ci = np.percentile([hit[rng.randint(0, len(hit), len(hit))].mean() for _ in range(2000)], [2.5, 97.5])
                    auc = roc_auc_score(np.r_[np.zeros(ok.sum()), np.ones(ok.sum())], np.r_[z["test_clean"][ok], s[ok]])
                    rows.append([os.path.basename(d.rstrip("/")).replace("seed", ""), {"shap": "SHAP", "cam": "Grad-CAM"}[maps], *NAMES[tr][:2], *NAMES[te]]
                                + [f"{v:.3f}" for v in (z["flip_" + te][ok].mean(), hit.mean(), *ci, (s > th)[ok].mean(), auc, (z["test_clean"] > th).mean(), (z["other_clean"] > th).mean())])
    out = os.path.join(os.path.dirname(folders[0].rstrip("/")) or ".", "detectors_all.csv")
    with open(out, "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("seed explanation trained_attack trained_access test_attack test_access built_on flips caught ci_low ci_high all_flagged auc false_alarms_clean false_alarms_other".split()); w.writerows(rows)
    print(out, len(rows), "rows")


main(sys.argv[1:])
