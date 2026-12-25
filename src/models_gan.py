"""GAN d'inpainting : générateur U-Net + discriminateur PatchGAN.

Entrée du générateur : image abîmée (zone manquante mise à 0) + masque + bruit z  -> 5 canaux.
Sortie : image complète (3 canaux, tanh). On ne garde ensuite que la zone manquante.
"""
import torch
import torch.nn as nn


def down(in_c, out_c, norm=True):
    layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(out_c, affine=True))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def up(in_c, out_c, dropout=False):
    layers = [nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False),
              nn.InstanceNorm2d(out_c, affine=True), nn.ReLU(inplace=True)]
    if dropout:
        layers.append(nn.Dropout(0.5))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    """U-Net à 5 niveaux (128 -> 4 -> 128). Les connexions directes (skip) recopient les détails
    fins de l'encodeur vers le décodeur, ce qui garde les zones connues nettes."""

    def __init__(self, base=64, noise_ch=1):
        super().__init__()
        self.noise_ch = noise_ch
        c = 3 + 1 + noise_ch
        self.d1 = down(c, base, norm=False)        # 64
        self.d2 = down(base, base * 2)             # 32
        self.d3 = down(base * 2, base * 4)         # 16
        self.d4 = down(base * 4, base * 8)         # 8
        self.d5 = down(base * 8, base * 8)         # 4  (goulot)
        self.u1 = up(base * 8, base * 8, dropout=True)    # 8
        self.u2 = up(base * 16, base * 4, dropout=True)   # 16
        self.u3 = up(base * 8, base * 2)                  # 32
        self.u4 = up(base * 4, base)                      # 64
        self.final = nn.Sequential(nn.ConvTranspose2d(base * 2, 3, 4, 2, 1), nn.Tanh())  # 128

    def forward(self, img_masked, mask, z=None):
        x = [img_masked, mask]
        if self.noise_ch:
            if z is None:
                z = torch.randn(mask.size(0), self.noise_ch, mask.size(2), mask.size(3), device=mask.device)
            x.append(z)
        x = torch.cat(x, 1)
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        u = self.u1(d5)
        u = self.u2(torch.cat([u, d4], 1))
        u = self.u3(torch.cat([u, d3], 1))
        u = self.u4(torch.cat([u, d2], 1))
        return self.final(torch.cat([u, d1], 1))


class PatchDiscriminator(nn.Module):
    """PatchGAN : au lieu d'un seul score pour toute l'image, il donne une carte de scores
    (un par morceau d'environ 70x70 pixels). Il juge donc la qualité LOCALE des textures.
    Sortie = logits (pas de sigmoïde) -> on utilise BCEWithLogitsLoss, plus stable numériquement."""

    def __init__(self, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, base, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False), nn.InstanceNorm2d(base * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False), nn.InstanceNorm2d(base * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, base * 8, 4, 1, 1, bias=False), nn.InstanceNorm2d(base * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, 4, 1, 1),
        )

    def forward(self, img, mask):
        return self.net(torch.cat([img, mask], 1))


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
