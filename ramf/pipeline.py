"""Single-case inference used by the app."""
import numpy as np
import torch

from . import imaging as im
from .data import CLINICAL
from .model import FusionNet, ImageEncoder, clinical_effects, grad_cam, mc_predict


class Pipeline:
    def __init__(self, path):
        ck = torch.load(path, weights_only=True)
        self.ref, self.threshold, self.source = np.array(ck["ref"], np.float32), ck["threshold"], ck["source"]
        self.net = FusionNet("proposed")
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.encoder = ImageEncoder()

    def __call__(self, image=None, clinical=None):
        """image: float patch in [0,1] or None. clinical: array in CLINICAL order (NaN = missing) or None."""
        clin = np.full(len(CLINICAL), np.nan, np.float32) if clinical is None else np.asarray(clinical, np.float32)
        r = {"quality": None, "enhanced": None, "steps": [], "cam": None}
        if image is None and not np.isfinite(clin).any():
            return {**r, "decision": "No prediction", "reason": "Both modalities are missing."}
        c = torch.from_numpy(clin)[None]
        has = torch.tensor([image is not None])
        feats, q = torch.zeros(1, 2048), torch.zeros(1)
        if image is not None:
            r["quality"] = im.quality(image, self.ref)
            r["enhanced"], r["steps"] = im.enhance(image, self.ref)
            maps = self.encoder.maps([r["enhanced"]]).clone()
            feats, q = maps.mean((2, 3)), torch.tensor([r["quality"]["overall"]])
            r["cam"] = grad_cam(self.net, maps, c, q)
        p, sd, w = mc_predict(self.net, feats, c, q, has)
        p, sd = p.item(), sd.item()
        r.update(prob=p, std=sd, w_img=w[0, 0].item(), w_clin=w[0, 1].item(),
                 effects=clinical_effects(self.net, feats, c, q, has))
        lo, hi = p - sd, p + sd
        if lo < self.threshold < hi:
            r.update(decision="Refer to radiologist", reason="The uncertainty range crosses the decision threshold.")
        else:
            r.update(decision="Suspicious: malignant pattern" if p >= self.threshold else "Benign pattern",
                     reason="The uncertainty range stays on one side of the decision threshold.")
        return r
