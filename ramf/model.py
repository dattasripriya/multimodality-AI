"""ResNet-50 image branch, clinical MLP, and quality-aware gated attention fusion."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CLINICAL

N = len(CLINICAL)
FUSIONS = ("proposed", "softmax", "gated", "concat", "image", "clinical")


class ImageEncoder(nn.Module):
    """ImageNet-pretrained ResNet-50, frozen. Returns the last conv maps (B, 2048, H, W)."""

    def __init__(self, weights=True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if weights else None)
        self.body = nn.Sequential(*list(net.children())[:-2]).eval().to(memory_format=torch.channels_last)
        self.requires_grad_(False)

    @torch.inference_mode()
    def maps(self, images):
        # 160 px input: more than twice as fast as 224 px on a CPU.
        images = [cv2.resize(i, (160, 160), interpolation=cv2.INTER_AREA) for i in images]
        x = torch.from_numpy(np.stack(images))[:, None].float().repeat(1, 3, 1, 1)
        mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        x = (x - mean[:, None, None]) / std[:, None, None]
        return self.body(x.contiguous(memory_format=torch.channels_last))


class FusionNet(nn.Module):
    """Trainable part. `kind` selects the proposed fusion or a baseline.

    proposed : one independent 0-1 gate per modality, driven by content and quality
               (alpha * log quality). Gated encodings are concatenated, so evidence from
               two reliable modalities adds up.
    softmax  : same inputs, but gates compete (sum to 1) and encodings are averaged
    gated    : softmax gate, blind to quality scores
    concat   : zero-filled concatenation
    image / clinical : single modality
    """

    def __init__(self, kind="proposed", d=64, p=0.3):
        super().__init__()
        assert kind in FUSIONS
        self.kind = kind
        for name, dim, one in (("f", 2048, 0), ("c", N, 1)):
            self.register_buffer(f"{name}_mean", torch.zeros(dim))
            self.register_buffer(f"{name}_std", torch.ones(dim))
        self.img = nn.Sequential(nn.Dropout(p), nn.Linear(2048, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(p))
        self.clin = nn.Sequential(nn.Linear(2 * N, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, d),
                                  nn.LayerNorm(d), nn.ReLU(), nn.Dropout(p))
        self.gate = nn.Sequential(nn.Linear(2 * d + (4 if kind in ("proposed", "softmax") else 2), 32), nn.Tanh(), nn.Linear(32, 2))
        self.log_alpha = nn.Parameter(torch.zeros(1))
        self.head = nn.Linear(2 * d if kind in ("concat", "proposed") else d, 1)
        self.aux_img, self.aux_clin = nn.Linear(d, 1), nn.Linear(d, 1)

    def fit_scaler(self, feats, clin):
        self.f_mean, self.f_std = feats.mean(0), feats.std(0) + 1e-3
        c = clin.numpy()
        mean = np.nan_to_num(np.nanmean(c, 0)) if np.isfinite(c).any() else np.zeros(N)
        std = np.nan_to_num(np.nanstd(c, 0), nan=1.0) if np.isfinite(c).any() else np.ones(N)
        self.c_mean, self.c_std = torch.tensor(mean).float(), torch.tensor(np.where(std < 1e-3, 1, std)).float()

    def forward(self, feats, clin, q_img, has_img):
        """feats (B,2048); clin (B,N) with NaN = missing; q_img (B,) in [0,1]; has_img (B,) bool."""
        present = torch.isfinite(clin)
        has_clin = present.any(1)
        q_clin = present.float().mean(1)                       # completeness = clinical reliability
        z = torch.where(present, (torch.nan_to_num(clin) - self.c_mean) / self.c_std, 0.0)
        hi = self.img((feats - self.f_mean) / self.f_std) * has_img[:, None]
        hc = self.clin(torch.cat([z, present.float()], 1)) * has_clin[:, None]
        mask = torch.stack([has_img, has_clin], 1)
        aux = (self.aux_img(hi).squeeze(1), self.aux_clin(hc).squeeze(1))

        if self.kind in ("image", "clinical", "concat"):
            h = {"image": hi, "clinical": hc}.get(self.kind)
            h = torch.cat([hi, hc], 1) if h is None else h
            return self.head(h).squeeze(1), None, aux, mask

        q = torch.stack([q_img, q_clin], 1) * mask
        ctx = [hi, hc, mask.float()] + ([q] if self.kind != "gated" else [])
        logits = self.gate(torch.cat(ctx, 1))
        if self.kind != "gated":
            logits = logits + self.log_alpha.exp() * torch.log(q.clamp_min(0.02))
        if self.kind == "proposed":
            g = torch.sigmoid(logits + 2.0) * mask              # +2: start with the gates mostly open
            w = g / g.sum(1, keepdim=True).clamp_min(1e-6)      # reported as relative weights
            return self.head(torch.cat([g[:, :1] * hi, g[:, 1:] * hc], 1)).squeeze(1), w, aux, mask
        w = torch.softmax(logits.masked_fill(~mask, -1e9), 1)   # a missing modality gets weight 0
        return self.head(w[:, :1] * hi + w[:, 1:] * hc).squeeze(1), w, aux, mask


def loss_fn(out, y):
    logit, _, aux, mask = out
    loss = F.binary_cross_entropy_with_logits(logit, y)
    for k in (0, 1):                                            # keep each branch useful on its own
        if mask[:, k].any():
            loss = loss + 0.3 * F.binary_cross_entropy_with_logits(aux[k][mask[:, k]], y[mask[:, k]])
    return loss


@torch.no_grad()
def mc_predict(net, feats, clin, q, has, passes=40, seed=0):
    """Monte-Carlo dropout: mean probability, its std, and mean fusion weights."""
    net.train()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        outs = [net(feats, clin, q, has)[:2] for _ in range(passes)]
    net.eval()
    p = torch.stack([torch.sigmoid(o[0]) for o in outs])
    w = None if outs[0][1] is None else torch.stack([o[1] for o in outs]).mean(0)
    return p.mean(0), p.std(0), w


def grad_cam(net, maps, clin, q):
    """Grad-CAM on ResNet layer4 for the malignant logit. maps: (1,2048,H,W). Returns HxW in [0,1]."""
    net.eval()
    maps = maps.clone()                                         # leave inference mode
    feats = maps.mean((2, 3)).requires_grad_(True)
    logit = net(feats, clin, q, torch.tensor([True]))[0]
    g = torch.autograd.grad(logit.sum(), feats)[0]
    cam = F.relu((g[:, :, None, None] * maps).sum(1))[0].numpy()
    return cam / cam.max() if cam.max() > 0 else cam


@torch.no_grad()
def clinical_effects(net, feats, clin, q, has):
    """Occlusion: change in P(malignant) caused by knowing each clinical field."""
    net.eval()
    base = torch.sigmoid(net(feats, clin, q, has)[0]).item()
    out = {}
    for i, name in enumerate(CLINICAL):
        if torch.isfinite(clin[0, i]):
            c = clin.clone()
            c[0, i] = float("nan")
            if has.item() or torch.isfinite(c).any():
                out[name] = base - torch.sigmoid(net(feats, c, q, has)[0]).item()
    return out


def overlay(img, cam):
    cam = cv2.resize(cam, img.shape[::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1] / 255.0
    a = 0.55 * cam[..., None]
    return np.clip(img[..., None] * (1 - a) + heat * a, 0, 1)
