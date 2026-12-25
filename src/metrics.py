"""Mesures de qualité. Toutes prennent des images uint8 (H,W,3).

- PSNR  : fidélité pixel par pixel (plus haut = mieux)
- SSIM  : ressemblance de structure (1 = identique)
- LPIPS : distance perçue par un humain, calculée avec un réseau de neurones (plus bas = mieux)
- PSNR_trou : PSNR calculé UNIQUEMENT dans la zone manquante (les pixels connus sont recopiés,
              ils gonflent artificiellement le PSNR global)
- Diversité : LPIPS moyen entre les propositions d'une même image (plus haut = plus varié)
"""
import itertools

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(a, b):
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def psnr_hole(a, b, mask):
    sel = mask > 0.5
    if not sel.any():
        return float("nan")
    mse = np.mean((a[sel].astype(np.float64) - b[sel].astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


class LPIPSMetric:
    def __init__(self, device, net="alex"):
        import lpips
        self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        self.device = device

    def _t(self, a):
        return (torch.from_numpy(np.array(a, copy=True)).permute(2, 0, 1).float()[None] / 127.5 - 1).to(self.device)

    @torch.no_grad()
    def __call__(self, a, b):
        return float(self.model(self._t(a), self._t(b)).item())

    def diversity(self, samples):
        if len(samples) < 2:
            return 0.0
        return float(np.mean([self(a, b) for a, b in itertools.combinations(samples, 2)]))
