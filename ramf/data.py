"""Data sources.

1. make_case(): SYNTHETIC mammogram-like patches + clinical values. They exist so
   the pipeline can run without a dataset. They are not medical data.
2. load_manifest(): real data (CBIS-DDSM / INbreast) listed in a CSV; see README.

Images are float32 arrays in [0, 1], shape (IMG, IMG).
Clinical records are 1-D float arrays in CLINICAL order; NaN means "missing".
"""
import cv2
import numpy as np
import pandas as pd

IMG = 224
CLINICAL = ["age", "breast_density", "family_history", "palpable_lump", "lesion_size_mm", "prior_biopsy"]


def make_case(seed):
    """Return (image, clinical, label). Label 1 = malignant."""
    r = np.random.default_rng(seed)
    y = int(r.random() < 0.5)
    # Each modality sees the label through its own noise, so they complement each other.
    s = float(np.clip(0.5 + (y - 0.5) * 0.42 + r.normal(0, 0.20), 0, 1))
    density = int(np.clip(round(r.normal(2.4 + 0.25 * y, 0.9)), 1, 4))

    img = np.full((IMG, IMG), 0.18 + 0.05 * density, np.float32)
    for sigma, amp in [(24, 0.10), (9, 0.05), (3, 0.025), (1, 0.012)]:
        n = cv2.GaussianBlur(r.normal(size=(IMG, IMG)).astype(np.float32), (0, 0), sigma)
        img += amp * n / n.std()

    # Lesion: smooth oval when s is low, irregular and spiculated when s is high.
    cx, cy = r.uniform(IMG * 0.35, IMG * 0.65, 2)
    R = r.uniform(17, 30)
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rad = np.ones_like(th)
    for k in range(3, 9):
        rad += s * 0.10 * r.normal() * np.cos(k * th + r.uniform(0, 6.28))
    ecc, rot = r.uniform(0.75, 1.0), r.uniform(0, np.pi)
    px, py = R * rad * np.cos(th), R * ecc * rad * np.sin(th)
    pts = np.stack([cx + px * np.cos(rot) - py * np.sin(rot), cy + px * np.sin(rot) + py * np.cos(rot)], 1)
    mask = np.zeros((IMG, IMG), np.float32)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 1.0)
    for a in r.uniform(0, 2 * np.pi, int(4 + 16 * s)):
        end = R * (1.0 + s * r.uniform(0.3, 1.1))
        cv2.line(mask, (int(cx), int(cy)), (int(cx + end * np.cos(a)), int(cy + end * np.sin(a))), 0.8, 1, cv2.LINE_AA)
    img += (0.20 + 0.10 * s) * cv2.GaussianBlur(mask, (0, 0), 1.2)
    img = np.clip(img, 0, 1).astype(np.float32)

    clin = np.array([
        np.clip(r.normal(51 + 10 * y, 11), 25, 90),
        density,
        r.random() < 0.15 + 0.15 * y,
        r.random() < 0.35 + 0.30 * y,
        np.clip(r.normal(13 + 7 * y, 7), 3, 60),
        r.random() < 0.15 + 0.12 * y,
    ], np.float32).round()
    return img, clin, y


def synthetic_split(name):
    """Disjoint, reproducible seed ranges for each split."""
    start, n = {"train": (0, 480), "val": (10_000, 120), "test": (30_000, 240)}[name]
    cases = [make_case(start + i) for i in range(n)]
    return [c[0] for c in cases], np.stack([c[1] for c in cases]), np.array([c[2] for c in cases])


def to_patch(img):
    """Any greyscale/RGB, 8/16-bit image -> float32 square patch in [0, 1]."""
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5])
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    h, w = img.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
    return cv2.resize(canvas, (IMG, IMG), interpolation=cv2.INTER_AREA)


def load_manifest(path, seed=0):
    """Real data. CSV columns: image_path, label (0/1), patient_id + CLINICAL (blank = missing).

    Splits 60/15/25 BY PATIENT so no patient appears in two splits.
    """
    df = pd.read_csv(path)
    need = {"image_path", "label", "patient_id"} - set(df.columns)
    if need:
        raise ValueError(f"manifest is missing columns: {sorted(need)}")
    for c in CLINICAL:
        if c not in df:
            df[c] = np.nan
    pats = np.random.default_rng(seed).permutation(df.patient_id.unique())
    a, b = int(0.60 * len(pats)), int(0.75 * len(pats))
    out = {}
    for name, ids in (("train", pats[:a]), ("val", pats[a:b]), ("test", pats[b:])):
        d = df[df.patient_id.isin(ids)]
        imgs = []
        for p in d.image_path:
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise ValueError(f"cannot read image: {p}")
            imgs.append(to_patch(im))
        out[name] = (imgs, d[CLINICAL].to_numpy(np.float32), d.label.to_numpy(int))
    return out
