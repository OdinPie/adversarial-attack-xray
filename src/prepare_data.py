"""Turn the original Kermany chest X-ray zip into one small file with a patient-grouped split.

  pip install numpy pillow
  python prepare_data.py ChestXRay2017.zip kermany_224.npz

Keeps the official test folder as the test set. About 10% of the training images become the tuning
("val") set; no filename group appears in both. Groups come from filenames, not verified patient IDs.
"""
import hashlib, io, re, sys, zipfile
from collections import defaultdict
import numpy as np
from PIL import Image

PATTERNS = [
    re.compile(r"^(person\d+)_(?:bacteria|virus)_\d+", re.I),       # person12_bacteria_46.jpeg
    re.compile(r"^((?:normal2-)?im-\d+)-\d+", re.I),                # NORMAL2-IM-0666-0001.jpeg
    re.compile(r"^(?:bacteria|virus|normal)-(\d+)-\d+", re.I),      # BACTERIA-1008087-0001.jpeg
]


def group(name):
    for p in PATTERNS:
        m = p.match(name)
        if m:
            return m.group(1).lower()
    raise SystemExit(f"Unexpected filename, please report it: {name}")


def main(src, dst):
    items = []
    with zipfile.ZipFile(src) as z:
        for f in sorted(z.namelist()):
            m = re.search(r"(?:^|/)(train|test)/(NORMAL|PNEUMONIA)/([^/]+\.jpe?g)$", f, re.I)
            if not m or "__MACOSX" in f or m[3].startswith("."):
                continue
            im = Image.open(io.BytesIO(z.read(f))).convert("L")
            h = hashlib.sha256(repr(im.size).encode() + im.tobytes()).hexdigest()
            s = min(im.size)
            x0, y0 = (im.width - s) // 2, (im.height - s) // 2
            im = im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BICUBIC)
            items.append((m[1].lower(), int(m[2].upper() == "PNEUMONIA"), m[3], h, np.asarray(im)))
            if len(items) % 500 == 0:
                print(len(items), "images read", flush=True)
    if not items:
        raise SystemExit("No images found: expected train/ and test/ folders with NORMAL and PNEUMONIA inside.")

    # Drop exact duplicates; test images are seen first so a copy is removed from training, not from test.
    seen, kept, dropped = set(), [], 0
    for it in sorted(items, key=lambda t: (t[0] != "test", t[2])):
        if it[3] in seen:
            dropped += 1
            continue
        seen.add(it[3]); kept.append(it)
    pool, test = [i for i in kept if i[0] == "train"], [i for i in kept if i[0] == "test"]

    members = defaultdict(list)
    for i in pool:
        members[(i[1], group(i[2]))].append(i)
    rng, val_keys = np.random.RandomState(0), set()
    for label in (0, 1):
        keys = sorted(k for k in members if k[0] == label)
        rng.shuffle(keys)
        need, n = 0.1 * sum(len(members[k]) for k in keys), 0
        for k in map(tuple, keys):
            if n >= need:
                break
            val_keys.add((int(k[0]), str(k[1]))); n += len(members[(int(k[0]), str(k[1]))])
    val = [i for i in pool if (i[1], group(i[2])) in val_keys]
    train = [i for i in pool if (i[1], group(i[2])) not in val_keys]
    assert not {(i[1], group(i[2])) for i in val} & {(i[1], group(i[2])) for i in train}

    out = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        out[f"{name}_images"] = np.stack([i[4] for i in part])
        out[f"{name}_labels"] = np.array([[i[1]] for i in part], np.uint8)
        out[f"{name}_files"] = np.array([i[2] for i in part])
        y = out[f"{name}_labels"]
        print(f"{name}: {len(part)} images, {int((y == 0).sum())} normal, {int(y.sum())} pneumonia, "
              f"{len({group(i[2]) for i in part})} groups")
    print("exact duplicates dropped:", dropped)
    np.savez_compressed(dst, **out)
    print("saved", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
