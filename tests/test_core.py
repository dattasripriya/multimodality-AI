"""Fast tests: no ResNet, no trained model needed."""
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from ramf import imaging as im
from ramf.data import CLINICAL, load_manifest, make_case, to_patch
from ramf.model import FUSIONS, FusionNet, clinical_effects, grad_cam, mc_predict
from train import drop

IMGS = [make_case(i)[0] for i in range(20)]
REF = im.calibrate(IMGS)
NAN = float("nan")


def batch(n=8):
    torch.manual_seed(0)
    return torch.randn(n, 2048), torch.rand(n, len(CLINICAL)), torch.rand(n), torch.ones(n, dtype=torch.bool)


def test_cases_are_reproducible():
    a, b = make_case(5), make_case(5)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


@pytest.mark.parametrize("name,sub", [("Blur", "sharpness"), ("Noise", "noise"), ("Low contrast", "contrast"),
                                      ("Blur + noise", "sharpness"), ("Blur + noise", "noise")])
def test_quality_detects_each_corruption(name, sub):
    clean = np.mean([im.quality(i, REF)[sub] for i in IMGS])
    bad = np.mean([im.quality(im.corrupt(i, **im.CONDITIONS[name], seed=j), REF)[sub] for j, i in enumerate(IMGS)])
    assert clean > 0.9 and bad < 0.6


def test_enhancement_steps_follow_the_defect():
    steps = lambda **k: " ".join(im.enhance(im.corrupt(IMGS[0], **k), REF)[1])
    assert steps() == "CLAHE"
    assert "NLM" in steps(noise=0.15)
    assert "Richardson" in steps(blur=3)


def test_restoration_moves_image_closer_to_the_original():
    mse = lambda a, b: float(((a - b) ** 2).mean())
    blurred = im.corrupt(IMGS[0], blur=2)
    assert mse(im.richardson_lucy(blurred, 2.0), IMGS[0]) < mse(blurred, IMGS[0])
    noisy = im.corrupt(IMGS[0], noise=0.1)
    assert mse(im.nlm(noisy, 23), IMGS[0]) < mse(noisy, IMGS[0])


@pytest.mark.parametrize("kind", ["proposed", "gated"])
def test_missing_modality_is_ignored(kind):
    f, c, q, has = batch()
    net = FusionNet(kind).eval()
    logit, w, *_ = net(f, c, q, ~has)
    assert torch.allclose(w[:, 0], torch.zeros(8))
    assert torch.allclose(logit, net(f * 99, c, 1 - q, ~has)[0])   # a missing image cannot leak in
    _, w, *_ = net(f, torch.full_like(c, NAN), q, has)
    assert torch.allclose(w[:, 1], torch.zeros(8))


def test_lower_image_quality_lowers_image_weight():
    f, c, q, has = batch()
    net = FusionNet("proposed").eval()
    # Isolate the explicit reliability prior from the (untrained) learned gate.
    torch.nn.init.zeros_(net.gate[2].weight)
    hi = net(f, c, torch.full_like(q, 0.9), has)[1][:, 0]
    lo = net(f, c, torch.full_like(q, 0.1), has)[1][:, 0]
    assert (lo < hi).all()


@pytest.mark.parametrize("kind", FUSIONS)
def test_no_nan_with_partly_missing_fields(kind):
    f, c, q, has = batch()
    c[:, ::2] = NAN
    assert torch.isfinite(FusionNet(kind).eval()(f, c, q, has)[0]).all()


def test_modality_dropout_never_drops_everything():
    c, has = drop(torch.rand(5000, len(CLINICAL)), torch.Generator().manual_seed(0), 0.4, 0.5)
    assert (has | torch.isfinite(c).any(1)).all()


def test_explanations():
    f, c, q, has = batch(1)
    net = FusionNet("proposed")
    p, sd, w = mc_predict(net, f, c, q, has)
    assert 0 <= p <= 1 and sd > 0 and abs(w.sum().item() - 1) < 1e-5
    cam = grad_cam(net, torch.rand(1, 2048, 5, 5), c, q)
    assert cam.shape == (5, 5) and cam.min() >= 0 and cam.max() <= 1
    c[0, 0] = NAN
    assert set(clinical_effects(net, f, c, q, has)) == set(CLINICAL[1:])


def test_to_patch_accepts_16bit_and_rgb():
    for a in (np.random.randint(0, 65535, (300, 180), np.uint16), np.random.randint(0, 255, (90, 200, 3), np.uint8)):
        p = to_patch(a)
        assert p.shape == (224, 224) and p.min() >= 0 and p.max() <= 1


def test_manifest_splits_by_patient(tmp_path):
    rows = []
    for i in range(40):
        f = tmp_path / f"{i}.png"
        cv2.imencode(".png", np.random.default_rng(i).integers(0, 255, (64, 64), np.uint8))[1].tofile(f)
        rows.append(dict(image_path=str(f), label=i % 2, patient_id=f"P{i // 2}", age=50 if i % 3 else None))
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    s = load_manifest(tmp_path / "m.csv")
    assert [len(s[k][0]) for k in ("train", "val", "test")] == [24, 6, 10]
    assert np.isnan(s["train"][1][:, 1]).all()                     # absent column -> missing
