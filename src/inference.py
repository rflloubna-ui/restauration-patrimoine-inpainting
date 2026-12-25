"""Interface commune pour les 3 méthodes : chaque "inpainter" reçoit
   (image uint8 (H,W,3), masque (H,W) avec 1 = manquant) et renvoie une LISTE d'images uint8 complétées.
"""
import numpy as np
import torch

from .utils import to_uint8, from_uint8, mask_to_tensor
from .models_gan import UNetGenerator
from .models_vqvae import VQVAE, GatedPixelCNN, inpaint_vq
from .baseline import OpenCVInpainter  # noqa: F401  (ré-exporté pour les notebooks)


def _prep(img_uint8, mask, device):
    x = from_uint8(img_uint8)[None].to(device)
    m = mask_to_tensor((mask > 0.5).astype(np.float32))[None].to(device)
    return x, m


class GANInpainter:
    """stochastic=True : bruit z différent + dropout actif à chaque proposition (sinon les 4
    propositions d'un GAN de type pix2pix sont presque identiques)."""

    def __init__(self, G, device, stochastic=True):
        self.G, self.device, self.stochastic = G.to(device), device, stochastic
        self.name = "GAN"

    @torch.no_grad()
    def __call__(self, img_uint8, mask, n_samples=4):
        x, m = _prep(img_uint8, mask, self.device)
        self.G.train(self.stochastic)          # active/désactive le dropout (InstanceNorm : pas d'effet)
        x, m = x.repeat(n_samples, 1, 1, 1), m.repeat(n_samples, 1, 1, 1)
        out = self.G(x * (1 - m), m)
        comp = m * out + (1 - m) * x
        self.G.eval()
        return [to_uint8(c) for c in comp]


class VQInpainter:
    def __init__(self, vqvae, pixelcnn, device, temperature=1.0, dilate=1):
        self.vqvae, self.pixelcnn = vqvae.to(device).eval(), pixelcnn.to(device).eval()
        self.device, self.temperature, self.dilate = device, temperature, dilate
        self.name = "VQ-VAE+PixelCNN"

    @torch.no_grad()
    def __call__(self, img_uint8, mask, n_samples=4):
        x, m = _prep(img_uint8, mask, self.device)
        out = inpaint_vq(self.vqvae, self.pixelcnn, x, m, n_samples, self.temperature, self.dilate)
        return [to_uint8(c) for c in out]


# ---------------------------------------------------------------------------- chargement
def _load(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def load_gan(path, cfg, device):
    G = UNetGenerator(base=cfg["base"], noise_ch=cfg["noise_ch"])
    G.load_state_dict(_load(path, device)["G"])
    return G.to(device).eval()


def load_vqvae(path, cfg, device):
    m = VQVAE(cfg["hidden"], cfg["num_codes"], cfg["code_dim"], cfg["n_res"], cfg["commitment"], cfg["decay"])
    m.load_state_dict(_load(path, device)["model"])
    return m.to(device).eval()


def load_pixelcnn(path, cfg, num_codes, device):
    m = GatedPixelCNN(num_codes, cfg["dim"], cfg["n_layers"])
    m.load_state_dict(_load(path, device)["model"])
    return m.to(device).eval()
