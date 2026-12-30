"""Build the adult RSNA pneumonia subset used in this project.

  pip install numpy pillow pydicom
  python prepare_rsna.py FOLDER rsna_224.npz

FOLDER holds the three files linked on RSNA's 2018 challenge page: the adjudicated image zip, the adjudicated
annotations JSON and the mappings JSON. The official zip is used because the mapping gives NIH patient numbers.

Rules: adults (18+); no patient in two splits; one image per patient in the tuning and test sets (training may
use several); opacity versus normal, balanced within each view (AP, PA) so the view cannot stand in for the label. Images read as "no opacity / not normal"
are left out of training and saved as a separate test of false alarms.
"""
import glob, io, json, re, sys, zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
import pydicom
from PIL import Image

NORMAL, OTHER, OPACITY = "L_o8w", "L_yd0", "L_v8n"      # the consensus ("Calculated") label group
SIZES = {"test": 300, "val": 100, "train": 1050}         # images per class per view
N_OTHER = 300                                            # per view
ZIP = None


def init(path):
    global ZIP
    ZIP = zipfile.ZipFile(path)


def header(name):
    d = pydicom.dcmread(io.BytesIO(ZIP.read(name)), stop_before_pixels=True)
    m = re.match(r"(\d+)Y?$", str(d.get("PatientAge", "")).strip())
    return str(d.SOPInstanceUID), name, int(m[1]) if m else -1, str(d.get("ViewPosition", "")), str(d.get("PatientSex", ""))


def pixels(name):
    d = pydicom.dcmread(io.BytesIO(ZIP.read(name)))
    a = d.pixel_array
    assert a.dtype == np.uint8 and a.ndim == 2 and a.shape[0] == a.shape[1], (a.dtype, a.shape)
    assert d.PhotometricInterpretation == "MONOCHROME2"
    return np.asarray(Image.fromarray(a).resize((224, 224), Image.BICUBIC)), a.shape[0]


def main(folder, dst):
    one = lambda p: glob.glob(f"{folder}/{p}")[0]
    src = one("*dataset-adjudicated*.zip")
    patient = {m["SOPInstanceUID"]: m["img_id"][:8] for m in json.load(open(one("*mappings*.json")))}
    labels, boxes = defaultdict(set), defaultdict(list)
    for ds in json.load(open(one("*annotations-adjudicated*.json")))["datasets"]:
        for a in ds["annotations"]:
            if a["labelId"] in (NORMAL, OTHER, OPACITY):
                labels[a["SOPInstanceUID"]].add(a["labelId"])
                if a["labelId"] == OPACITY:
                    b = a["data"]
                    boxes[a["SOPInstanceUID"]].append([b["x"], b["y"], b["width"], b["height"]])
    print("images by consensus label:", dict(Counter(tuple(sorted(v)) for v in labels.values())))
    with zipfile.ZipFile(src) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".dcm"))
    with Pool(4, init, (src,)) as pool:
        meta = pool.map(header, names, chunksize=200)
        print("ages: min", min(m[2] for m in meta), "max", max(m[2] for m in meta), "under 18:", sum(0 <= m[2] < 18 for m in meta))
        ok = [m for m in meta if 18 <= m[2] <= 100 and m[3] in ("AP", "PA") and len(labels[m[0]]) == 1 and m[0] in patient]
        rng = np.random.RandomState(0)
        ok = [ok[i] for i in rng.permutation(len(ok))]
        # Test and tuning choose first, then training takes any number of images from the patients left over.
        used, parts = set(), {}
        for s, n in list(SIZES.items())[:2] + [("other", N_OTHER), ("train", SIZES["train"])]:
            cells, taken = defaultdict(list), set()
            for lab in (OTHER,) if s == "other" else (OPACITY, NORMAL):
                for m in ok:
                    c, who = cells[m[3], lab], patient[m[0]]
                    if labels[m[0]] == {lab} and len(c) < n and who not in used and (s == "train" or who not in taken):
                        taken.add(who); c.append(m)
            used |= taken
            for v in ("AP", "PA"):                       # keep classes equal within a view
                k = min(len(c) for (view, _), c in cells.items() if view == v)
                for key in [q for q in cells if q[0] == v]:
                    cells[key] = cells[key][:k]
            print(s, {f"{v} {l}": len(c) for (v, l), c in cells.items()})
            parts[s] = [m for c in cells.values() for m in c]
        out, seen = {}, set()
        for s, part in parts.items():
            ids = {patient[m[0]] for m in part}
            assert (s == "train" or len(ids) == len(part)) and not ids & seen
            seen |= ids
            got = pool.map(pixels, [m[1] for m in part], chunksize=50)
            out[f"{s}_images"] = np.stack([g[0] for g in got])
            out[f"{s}_labels"] = np.array([[int(labels[m[0]] == {OPACITY})] for m in part], np.uint8)
            out[f"{s}_view"] = np.array([m[3] for m in part]); out[f"{s}_age"] = np.array([m[2] for m in part])
            out[f"{s}_sex"] = np.array([m[4] for m in part]); out[f"{s}_uid"] = np.array([m[0] for m in part])
            mask = np.zeros((len(part), 224, 224), bool)          # radiologists' boxes at 224 x 224
            for i, (m, g) in enumerate(zip(part, got)):
                for x, y, w, h in boxes[m[0]]:
                    k = 224 / g[1]
                    mask[i, int(y * k):int(np.ceil((y + h) * k)), int(x * k):int(np.ceil((x + w) * k))] = True
            out[f"{s}_boxes"] = np.packbits(mask.reshape(len(part), -1), axis=1)
            y = out[f"{s}_labels"]
            print(f"{s}: {len(part)} images, {len(ids)} patients, {int(y.sum())} opacity, median age {np.median(out[f'{s}_age']):.0f}, "
                  f"{(out[f'{s}_sex'] == 'F').mean():.0%} female, boxed area {mask[y[:, 0] == 1].mean() if y.any() else 0:.1%}")
    np.savez_compressed(dst, **out)
    print("saved", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
