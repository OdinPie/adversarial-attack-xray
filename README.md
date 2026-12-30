# When do explanation-based checks catch attacks on chest X-ray AI, and when do they fail?

**They work well against an attacker who has the model and doesn't try to hide. They mostly fail against one who doesn't have the model, and they fail against one who knows about the check.**

| Attacker | Result on PGD attacks |
|---|---|
| Has the model, doesn't try to hide | **Works:** SHAP caught 91% to 98% (three seeds), Grad-CAM 100% (one seed) |
| Doesn't have the model | **Mostly fails:** SHAP caught 26% to 42% (three seeds), Grad-CAM 28% (one seed) |
| Has the model, knows the check and hides | **Fails:** each check caught 1 of 200 (one seed) |

In the first two rows, each detector was trained on the kind of attack it was tested on, so the comparison is fair.

A chest X-ray classifier can be fooled by changes too small to notice. One proposed defence is to check the model's *explanation*, the map of which areas drove its answer, for signs of tampering. This project tests that defence against three kinds of attacker:

- **Direct:** the attacker has the model itself.
- **Transferred:** the attacker doesn't have the model, so they build the attack on a different one.
- **Hiding:** the attacker also knows about the check and tries to avoid it.

> **Status:** project complete, findings exploratory. The main comparison is repeated on three random seeds; everything else uses seed 1.

![X-rays before and after an attack, with the model's explanations](figures/xray_before_after.png)

## Findings

### What works

1. **The checks catch most direct attacks.** Trained on direct PGD, the SHAP detector catches 91% to 98% of it. False alarms on clean X-rays stay between 4% and 8% across all the trained detectors.
2. **Grad-CAM works even better here.** On seed 1 it catches 100% of direct PGD and 99.8% of direct MI-DI-FGSM, against 91% and 66% for SHAP.

### Where it fails

3. **The checks miss most attacks from someone without the model.** Even trained on transferred attacks, SHAP catches only 26% to 42% of transferred PGD. Grad-CAM catches 28% to 33% of transferred attacks.
4. **Testing only on direct attacks hides this.** A SHAP detector trained on direct attacks, the way earlier work tested the idea, catches just 14% to 31% of transferred PGD.
5. **An attacker with the model can hide.** One who also knew the detector fooled the model on all 200 test images and was caught on 1, by the SHAP detector and by the Grad-CAM one. Ordinary direct PGD was caught on 89% (SHAP) and 100% (Grad-CAM) of the same images.
6. **A second attacking model gives a similar result.** SHAP detectors trained on direct attacks catch 11% to 21% of successful attacks built on EfficientNet-B0.

### Why it matters

7. **Transferred attacks do real damage.** The stronger one, MI-DI-FGSM built on DenseNet-121, flips 74% of ResNet-18's correct predictions. Random noise of the same size flips 12%.
8. **They move the explanation, but it still looks normal.** The Grad-CAM map shifts much more than under noise, yet a check that has only seen clean X-rays catches 5% of successful attacks.

### Fair comparison: trained and tested on the same kind of attack

| Explanation | Attack | Direct caught | Transferred caught |
|---|---|---|---|
| SHAP | PGD | 91% | 26% |
| SHAP | MI-DI-FGSM | 66% | 39% |
| Grad-CAM | PGD | 100% | 28% |
| Grad-CAM | MI-DI-FGSM | 99.8% | 33% |

![SHAP and Grad-CAM detectors trained the same way](figures/gradcam_vs_shap.png)

Both explanations go through the same detector network with the same training. Direct PGD makes the Grad-CAM map about six times stronger than on a clean X-ray (median mean value 14.8 against 2.4), while transferred PGD leaves it slightly weaker (1.8). That is a likely reason direct attacks are easy to spot.

### The same test on three seeds (SHAP, PGD)

| Seed | Direct, matched training | Transferred, matched training | Transferred, detector trained on direct attacks |
|---|---|---|---|
| 1 | 91% | 26% | 14% |
| 2 | 95% | 39% | 27% |
| 3 | 98% | 42% | 31% |

![Catch rates by seed](figures/seeds.png)

### How much of the gap is the detector's training?

![Detectors trained on direct or transferred attacks](figures/matched_training.png)

Across all detectors in these three sections, false alarms on clean X-rays and on X-rays with other abnormalities range from 3% to 8%. Full numbers with confidence intervals are in [runs/detectors_all.csv](runs/detectors_all.csv).

### All checks from the first experiment

![Share of attacks caught by each check](figures/detector_catch_rates.png)

| Check | Direct attacks caught | Transferred attacks caught | False alarms, clean | False alarms, other abnormalities |
|---|---|---|---|---|
| SHAP-Conv, trained on direct attacks | 90% | 16% | 6% | 6% |
| SHAP-Conv, trained on transferred attacks | 27% | 33% | 5% | 6% |
| SHAP-VAE, trained on clean X-rays | 16% | 3% | 7% | 9% |
| Grad-CAM check, trained on clean X-rays | not tested | 5% | 4% | 6% |
| Internal features, trained on clean X-rays | not tested | 47% | 5% | 5% |

Figures are shares of attacks that changed a correct prediction, at strength 4/255. The internal-features check also flags 57% of images with harmless random noise, so it reacts to any disturbance.

<details>
<summary>More figures</summary>

**How often each attack succeeds**
![Attack success by class](figures/attack_success.png)

**How far explanations move**
![Explanation shift](figures/explanation_shift.png)

**SHAP maps for clean and attacked X-rays**
![SHAP maps](figures/shap_maps.png)

</details>

## Method

| Part | Choice |
|---|---|
| Task | Lung opacity or normal, adults only |
| Data | RSNA 2018 pneumonia set: 2,990 training, 400 tuning and 1,200 test images, plus 600 with other abnormalities for false alarms. No patient is in two sets. |
| Target model | ResNet-18, ImageNet weights, fine-tuned |
| Attacking models | DenseNet-121, EfficientNet-B0 |
| Attacks | PGD (20 steps) and MI-DI-FGSM (10 steps), L∞ strength 4/255 |
| Explanations | Grad-CAM and GradientSHAP (16 samples) |
| Checks | Grad-CAM map check, SHAP-Conv, SHAP-VAE, internal features, confidence, change under noise |

Clean test performance, seed 1:

| Model | Balanced accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| ResNet-18 (target) | 0.906 | 0.908 | 0.903 | 0.961 |
| DenseNet-121 | 0.904 | 0.907 | 0.902 | 0.958 |
| EfficientNet-B0 | 0.896 | 0.913 | 0.878 | 0.961 |

Every check's threshold is set to give 5% false alarms on the tuning images, never on the test images.

## Folder structure

```
├── README.md
├── DATA_AND_ATTRIBUTION.md      terms and citations for the X-rays
├── requirements.txt
├── src/
│   ├── prepare_rsna.py          builds the adult subset, split by patient
│   ├── prepare_data.py          builds the paediatric set planned as a second dataset
│   ├── study.py                 trains the models; basic attacks
│   ├── explanation_shift.py     how far Grad-CAM maps move under noise and attacks
│   ├── explanation_check.py     Grad-CAM check, comparison checks, attacker who tries to evade it
│   ├── explanation_signal.py    follow-up: do the maps hold any sign of an attack?
│   ├── shap_check.py            SHAP maps and the rebuilt SHAP detectors
│   ├── collect_results.py       gathers all detector results into one table
│   ├── shap_vae_variants.py     follow-up: other versions of the clean-only SHAP detector
│   └── make_figures.py          draws everything in figures/
├── runs/                        detectors_all.csv, and per seed: trained models, histories, scores and logs
└── figures/                     charts and X-ray panels; examples/ has the single images
```

## Reproduce the results

**1. Install** (Python 3.13 was used)

```bash
pip install -r requirements.txt
```

**2. Get the data.** From [RSNA's challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018), download these three files into `data/` (about 4 GB):

- images used in the Pneumonia Challenge (`...dataset-adjudicated-kaggle_2018.zip`)
- annotations used in the Pneumonia Challenge (`...annotations-adjudicated-kaggle_2018.json`)
- mapping to the original NIH dataset (`...dataset-mappings_2018.json`)

```bash
python src/prepare_rsna.py data rsna_224.npz
```

The prepared file is 186 MB, over GitHub's 100 MB limit, so it is not included. The script always picks the same images.

**3. Train** (or skip this and use the models in `runs/seed1`)

```bash
for role in target surrogate surrogate_b; do
  python src/study.py train --role $role --seed 1 --data rsna_224.npz --out runs/seed1
done
```

**4. Measure explanation shift and test the Grad-CAM check**

```bash
python src/explanation_shift.py --data rsna_224.npz --out runs/seed1
python src/explanation_check.py fit    --data rsna_224.npz --out runs/seed1
python src/explanation_check.py tune   --data rsna_224.npz --out runs/seed1
for kind in noise standard; do
  python src/explanation_check.py attack --kind $kind --data rsna_224.npz --out runs/seed1
done
python src/explanation_check.py attack --kind adaptive --lam 0.1 --data rsna_224.npz --out runs/seed1
python src/explanation_check.py report --out runs/seed1
```

**5. Test the SHAP detectors.** This is the slow part: several hours on 4 CPU cores. The maps need about 3 GB of disk.

```bash
python src/shap_check.py maps --data rsna_224.npz --out runs/seed1 --sets train_clean,val_clean,test_clean,other_clean,sub_clean,sub_whitebox,val_whitebox,test_whitebox,sub_transfer,val_transfer,test_transfer,sub_noise,val_noise,test_noise
python src/shap_check.py detect --data rsna_224.npz --out runs/seed1
```

**6. Run the fair comparison**

```bash
S="python src/shap_check.py"; A="--data rsna_224.npz --out runs/seed1"
$S maps $A --sets sub_directmidi,val_directmidi,test_directmidi,sub_transferpgd,val_transferpgd,test_transferpgd,test_transferb,test_transferpgdb
$S compare $A               # SHAP detectors, one per kind of attack
$S compare $A --maps cam    # the same with Grad-CAM maps
$S evade $A --n 200 --steps 10
$S evade $A --n 200 --steps 10 --maps cam
```

For the maps made in step 5, `maps` stores Grad-CAM alongside SHAP. The trained detectors (92 MB each) are not included; this step trains them again.

For seeds 2 and 3, train `target` and `surrogate` with `--seed 2 --out runs/seed2`, then:

```bash
B="--data rsna_224.npz --seed 2 --out runs/seed2"
$S maps $B --sets sub_clean,sub_whitebox,sub_transferpgd,val_clean,val_whitebox,val_transferpgd,test_clean,test_whitebox,test_transferpgd,other_clean
$S compare $B --train whitebox,transferpgd
python src/collect_results.py runs/seed1 runs/seed2 runs/seed3
```

**7. Draw the figures**

```bash
python src/make_figures.py --run runs/seed1 --data rsna_224.npz
```

Small differences between machines are normal.

## Limitations

- One target model and one dataset. Only the SHAP comparison on PGD covers three seeds; Grad-CAM, MI-DI-FGSM and the hiding attacker use seed 1.
- The hiding attacker was given full knowledge of the detector trained on direct PGD. Hiding was not tested against other detectors.
- The table of all checks from the first experiment compares different attack methods (PGD when direct, MI-DI-FGSM when transferred), so use the fair comparison for conclusions about transfer.
- The fair comparison was added after seeing the first results, and the main question was chosen after the experiments had run. Treat the findings as exploratory until they are confirmed on new data.
- Checks that use no explanation were not given the same matched training, so this does not show whether they would do better.
- The SHAP detectors follow [Watson and Al Moubayed](https://durham-repository.worktribe.com/OutputFile/1140183). Their paper leaves out some settings, so this is a close rebuild, not an exact copy.
- The first SHAP-Conv training run stalled. SHAP values were then clipped and the learning rate chosen on the tuning images.
- "Lung opacity" suggests pneumonia but does not confirm it.
- Attacks are digital only. This is research code and must not be used for diagnosis.

## Data and credit

X-rays: NIH Clinical Center. Annotations: RSNA and the Society of Thoracic Radiology. See [DATA_AND_ATTRIBUTION.md](DATA_AND_ATTRIBUTION.md) for the terms and citations.
