"""Corruption simulation, no-reference quality scoring, and enhancement."""
import cv2
import numpy as np


# ---------- corruption ----------
def corrupt(img, blur=0.0, noise=0.0, contrast=1.0, seed=0):
    """blur: Gaussian sigma (px); noise: Gaussian std; contrast: 1 = unchanged, 0 = flat."""
    out = img.astype(np.float32)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if contrast < 1:
        out = out.mean() + (out - out.mean()) * contrast
    if noise > 0:
        out = out + np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(out, 0, 1).astype(np.float32)


CONDITIONS = {
    "Clean": {},
    "Blur": dict(blur=3.0),
    "Noise": dict(noise=0.15),
    "Low contrast": dict(contrast=0.3),
    "Blur + noise": dict(blur=2.5, noise=0.10),
}


def random_corruption(rng):
    """Training-time corruption: random type mix and strength."""
    kw = {}
    if rng.random() < 0.6:
        kw["blur"] = rng.uniform(0.8, 4.0)
    if rng.random() < 0.6:
        kw["noise"] = rng.uniform(0.03, 0.20)
    if rng.random() < 0.4 or not kw:
        kw["contrast"] = rng.uniform(0.2, 0.8)
    return kw


# ---------- quality ----------
def _noise_gain():
    """Std of the smoothed Laplacian response to unit white noise."""
    d = np.zeros((41, 41), np.float32)
    d[20, 20] = 1
    return float(np.sqrt((cv2.Laplacian(cv2.GaussianBlur(d, (0, 0), 1.5), cv2.CV_32F) ** 2).sum()))


NOISE_GAIN = _noise_gain()


def raw_metrics(img):
    """(sharpness, noise sigma, contrast) measured without a reference image."""
    smooth = cv2.GaussianBlur(img, (0, 0), 1.5)
    contrast = float(np.subtract(*np.percentile(smooth, [97, 3])))
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)  # Immerkaer noise estimator
    noise = float(np.abs(cv2.filter2D(img, cv2.CV_32F, k)).mean() * np.sqrt(np.pi / 2) / 6)
    # Noise also creates edges; remove its expected share so it cannot hide blur.
    edge_var = float(cv2.Laplacian(smooth, cv2.CV_32F).var()) - (NOISE_GAIN * noise) ** 2
    sharp = max(edge_var, 0.0) ** 0.5 / max(contrast, 1e-3)
    return np.array([sharp, noise, contrast], np.float32)


def calibrate(images):
    """Reference levels from clean training images (lenient quartile of each metric)."""
    m = np.stack([raw_metrics(i) for i in images])
    return np.array([np.percentile(m[:, 0], 25), np.percentile(m[:, 1], 75), np.percentile(m[:, 2], 25)], np.float32)


def quality(img, ref):
    """Sub-scores and overall image reliability, each in [0, 1]."""
    sharp, noise, contrast = raw_metrics(img)
    s = float(np.clip(sharp / ref[0], 0, 1))
    n = float(np.exp(-max(0.0, noise - ref[1]) / 0.08))
    c = float(np.clip(contrast / ref[2], 0, 1))
    return {"sharpness": s, "noise": n, "contrast": c, "overall": s * n * c}


# ---------- enhancement ----------
def nlm(img, h):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.fastNlMeansDenoising(u8, None, float(h), 5, 15).astype(np.float32) / 255


def richardson_lucy(img, sigma, iters=10):
    est, eps = np.clip(img, 1e-3, 1), 1e-3
    for _ in range(iters):  # a Gaussian PSF is symmetric, so it is its own mirror
        ratio = img / (cv2.GaussianBlur(est, (0, 0), sigma) + eps)
        est = est * cv2.GaussianBlur(ratio, (0, 0), sigma)
    return np.clip(est, 0, 1).astype(np.float32)


def clahe(img, clip=2.0):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.createCLAHE(clip, (8, 8)).apply(u8).astype(np.float32) / 255


def enhance(img, ref):
    """NLM -> Richardson-Lucy -> CLAHE. Returns (image, list of steps applied).

    Denoising comes first because deconvolution and CLAHE both amplify noise. NLM and
    RL run only when the quality metrics show noise / blur; CLAHE always runs.
    """
    q, steps, out = quality(img, ref), [], img
    if q["noise"] < 0.9:
        h = float(np.clip(255 * raw_metrics(img)[1] * 0.9, 3, 40))
        out = nlm(out, h)
        steps.append(f"NLM denoising (h={h:.0f})")
    if q["sharpness"] < 0.7:
        sigma = 1.0 + 2.0 * (1 - q["sharpness"])
        out = richardson_lucy(out, sigma)
        steps.append(f"Richardson-Lucy deblurring (sigma={sigma:.1f})")
    steps.append("CLAHE")
    return clahe(out), steps
