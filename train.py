"""Extract features, train the proposed model and baselines, evaluate, save artifacts/.

    python train.py                          # synthetic demo data
    python train.py --manifest my_data.csv   # real data (see README)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from ramf import imaging as im
from ramf.data import load_manifest, synthetic_split
from ramf.model import FUSIONS, FusionNet, ImageEncoder, loss_fn

ART = Path(__file__).parent / "artifacts"


def extract(encoder, images, ref, enhanced, batch=16):
    """-> (features, quality). Quality is always measured on the image as received."""
    q = np.array([im.quality(i, ref)["overall"] for i in images], np.float32)
    feats = []
    for k in range(0, len(images), batch):
        b = images[k:k + batch]
        if enhanced:
            b = [im.enhance(i, ref)[0] for i in b]
        feats.append(encoder.maps(b).mean((2, 3)).numpy())
    return np.concatenate(feats).astype(np.float32), q


def build_features(splits, cache):
    out = dict(np.load(cache)) if cache.exists() else {}
    todo = {s: v for s, v in splits.items() if f"{s}_y" not in out}
    if not todo:
        print("using cached features:", cache.name)
        return out
    enc, rng = ImageEncoder(), np.random.default_rng(0)
    ref = out["ref"] = im.calibrate(splits["train"][0])
    for split, (imgs, clin, y) in todo.items():
        out[f"{split}_clin"], out[f"{split}_y"] = clin, y
        if split == "test":
            variants = {n: [im.corrupt(i, **kw, seed=j) for j, i in enumerate(imgs)] for n, kw in im.CONDITIONS.items()}
        else:
            variants = {"Clean": imgs, "Mixed": [im.corrupt(i, **im.random_corruption(rng), seed=j) for j, i in enumerate(imgs)]}
        for v, ims in variants.items():
            for tag, enhanced in (("enh", True), ("raw", False)):
                t = time.time()
                out[f"{split}_{v}_{tag}"], out[f"{split}_{v}_q"] = extract(enc, ims, ref, enhanced)
                print(f"  {split:5s} {v:13s} {tag}: {len(ims)} images, {time.time() - t:.0f}s", flush=True)
    np.savez(cache, **out)
    return out


def tensors(D, split, variants, tag):
    f = torch.from_numpy(np.concatenate([D[f"{split}_{v}_{tag}"] for v in variants]))
    q = torch.from_numpy(np.concatenate([D[f"{split}_{v}_q"] for v in variants]))
    c = torch.from_numpy(np.tile(D[f"{split}_clin"], (len(variants), 1))).float()
    return f, c, q, torch.from_numpy(np.tile(D[f"{split}_y"], len(variants))).float()


def drop(c, g, p_mod=0.2, p_field=0.15):
    """Modality dropout: hide the image, the clinical record, or single fields - never everything."""
    u = torch.rand(len(c), generator=g)
    has = u >= p_mod
    c = c.clone()
    c[torch.rand(c.shape, generator=g) < p_field] = float("nan")
    c[(u >= p_mod) & (u < 2 * p_mod)] = float("nan")
    empty = ~has & ~torch.isfinite(c).any(1)
    return c, has | empty


def train_one(D, kind, tag="enh", seed=0, epochs=40):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    f, c, q, y = tensors(D, "train", ["Clean", "Mixed"], tag)
    vf, vc, vq, vy = tensors(D, "val", ["Clean", "Mixed"], tag)
    vc, vhas = drop(vc, torch.Generator().manual_seed(123))     # validate under missingness too
    net = FusionNet(kind)
    net.fit_scaler(f, c)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    best, state = np.inf, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(y), generator=g).split(64):
            cb, has = drop(c[b], g)
            loss = loss_fn(net(f[b], cb, q[b], has), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.binary_cross_entropy_with_logits(net(vf, vc, vq, vhas)[0], vy).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net


@torch.no_grad()
def score(net, f, c, q, has):
    out = net(f, c, q, has)
    return torch.sigmoid(out[0]).numpy(), out[1]


def scenarios(D, tag):
    """Test conditions: name -> inputs. Missing cases use the clean images."""
    s = {}
    for v in im.CONDITIONS:
        f, c, q, _ = tensors(D, "test", [v], tag)
        s[v] = (f, c, q, torch.ones(len(f), dtype=torch.bool))
    f, c, q, has = s["Clean"]
    s["Image missing"] = (torch.zeros_like(f), c, torch.zeros_like(q), ~has)
    s["Clinical missing"] = (f, torch.full_like(c, float("nan")), q, has)
    half = c.clone()
    half[torch.rand(c.shape, generator=torch.Generator().manual_seed(7)) < 0.5] = float("nan")
    s["50% clinical fields missing"] = (f, half, q, has)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    ART.mkdir(exist_ok=True)
    if a.manifest:
        splits, src = load_manifest(a.manifest), Path(a.manifest).name
        key = hashlib.md5(Path(a.manifest).read_bytes()).hexdigest()[:8]
    else:
        splits, src, key = {s: synthetic_split(s) for s in ("train", "val", "test")}, "synthetic", "synthetic"
    D = build_features(splits, ART / f"features_{key}.npz")
    y = D["test_y"]
    torch.set_num_threads(2)                                    # small networks: more threads only add overhead

    runs = [(k, k, "enh") for k in FUSIONS] + [("proposed_no_enhancement", "proposed", "raw")]
    auc, bacc, gates, saved = {}, {}, {}, None
    for name, kind, tag in runs:
        sc = scenarios(D, tag)
        for seed in range(a.seeds):
            net = train_one(D, kind, tag, seed)
            vf, vc, vq, vy = tensors(D, "val", ["Clean", "Mixed"], tag)
            fpr, tpr, th = roc_curve(vy, score(net, vf, vc, vq, torch.ones(len(vf), dtype=torch.bool))[0])
            thr = float(np.clip(th[np.argmax(tpr - fpr)], 0.05, 0.95))
            if name == "proposed" and seed == 0:
                saved = dict(state=net.state_dict(), threshold=thr, ref=D["ref"].tolist(), source=src)
            for cond, inp in sc.items():
                if (kind, cond) in {("image", "Image missing"), ("clinical", "Clinical missing")}:
                    continue                                    # this model has no input here
                p, w = score(net, *inp)
                auc.setdefault(name, {}).setdefault(cond, []).append(roc_auc_score(y, p))
                bacc.setdefault(name, {}).setdefault(cond, []).append(balanced_accuracy_score(y, p >= thr))
                if name == "proposed":
                    gates.setdefault(cond, []).append(w[:, 0].mean().item())
        print(f"{name:24s}", " ".join(f"{c}={np.mean(v):.3f}" for c, v in auc[name].items()), flush=True)

    agg = lambda d: {m: {c: [float(np.mean(v)), float(np.std(v))] for c, v in cs.items()} for m, cs in d.items()}
    torch.save(saved, ART / "model.pt")
    (ART / "results.json").write_text(json.dumps(dict(
        source=src, seeds=a.seeds, n_test=int(len(y)), auc=agg(auc), balanced_accuracy=agg(bacc),
        image_weight={c: float(np.mean(v)) for c, v in gates.items()},
        image_quality={v: float(D[f"test_{v}_q"].mean()) for v in im.CONDITIONS}), indent=1))
    print("saved", ART / "model.pt", "and results.json")


if __name__ == "__main__":
    main()
