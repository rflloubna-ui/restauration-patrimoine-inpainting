"""VQ-VAE (image -> grille de codes visuels) et Gated PixelCNN (prédit les codes un par un).

Pipeline d'inpainting :
  1. le VQ-VAE encode l'image abîmée en une grille 32x32 de numéros de codes ;
  2. on repère les codes touchés par la zone manquante ;
  3. le PixelCNN les remplace un par un (ordre de lecture : haut->bas, gauche->droite), en tirant au hasard
     selon les probabilités prédites -> chaque tirage donne une proposition différente ;
  4. le décodeur du VQ-VAE retransforme la grille en image, puis on recolle les pixels connus.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================ VQ-VAE
class ResBlock(nn.Module):
    def __init__(self, ch, hidden=None):
        super().__init__()
        hidden = hidden or ch // 2
        self.block = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, hidden, 3, 1, 1),
                                   nn.ReLU(), nn.Conv2d(hidden, ch, 1))

    def forward(self, x):
        return x + self.block(x)


class VectorQuantizerEMA(nn.Module):
    """Quantification vectorielle avec mise à jour du dictionnaire par moyenne mobile (EMA).

    Chaque vecteur de l'encodeur est remplacé par le code le plus proche du dictionnaire.
    Les codes jamais utilisés ("morts") sont réinitialisés sur des sorties réelles de l'encodeur.
    """

    def __init__(self, num_codes=512, dim=64, commitment=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.num_codes, self.dim = num_codes, dim
        self.commitment, self.decay, self.eps = commitment, decay, eps
        embed = torch.randn(num_codes, dim) * 0.1
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.ones(num_codes))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z):
        B, D, H, W = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, D)
        dist = (flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ self.embedding.t()
                + self.embedding.pow(2).sum(1)[None])
        idx = dist.argmin(1)
        onehot = F.one_hot(idx, self.num_codes).type(flat.dtype)
        q = self.embedding[idx].view(B, H, W, D).permute(0, 3, 1, 2)

        if self.training:
            with torch.no_grad():
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                cs = (self.cluster_size + self.eps) / (n + self.num_codes * self.eps) * n
                self.embedding.copy_(self.embed_avg / cs.unsqueeze(1))
                # réinitialisation des codes morts
                dead = self.cluster_size < 1e-2
                n_dead = int(dead.sum())
                if n_dead > 0:
                    rand = flat[torch.randint(0, flat.size(0), (n_dead,), device=flat.device)]
                    self.embedding[dead] = rand
                    self.embed_avg[dead] = rand
                    self.cluster_size[dead] = 1.0

        loss = self.commitment * F.mse_loss(z, q.detach())
        q_st = z + (q - z).detach()        # "straight-through" : le gradient traverse la quantification
        p = onehot.mean(0)
        perplexity = torch.exp(-(p * torch.log(p + 1e-10)).sum())   # nb de codes réellement utilisés
        return q_st, loss, idx.view(B, H, W), perplexity

    def lookup(self, idx):
        return self.embedding[idx].permute(0, 3, 1, 2)


class VQVAE(nn.Module):
    """Image 3x128x128 -> grille 32x32 de codes (facteur 4) -> image reconstruite."""

    def __init__(self, hidden=128, num_codes=512, code_dim=64, n_res=2, commitment=0.25, decay=0.99):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, hidden // 2, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden // 2, hidden, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            *[ResBlock(hidden) for _ in range(n_res)], nn.ReLU(),
            nn.Conv2d(hidden, code_dim, 1),
        )
        self.vq = VectorQuantizerEMA(num_codes, code_dim, commitment, decay)
        self.decoder = nn.Sequential(
            nn.Conv2d(code_dim, hidden, 3, 1, 1),
            *[ResBlock(hidden) for _ in range(n_res)], nn.ReLU(),
            nn.ConvTranspose2d(hidden, hidden // 2, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(hidden // 2, 3, 4, 2, 1), nn.Tanh(),
        )
        self.num_codes = num_codes

    def forward(self, x):
        q, vq_loss, idx, perplexity = self.vq(self.encoder(x))
        return self.decoder(q), vq_loss, idx, perplexity

    @torch.no_grad()
    def encode(self, x):
        _, _, idx, _ = self.vq(self.encoder(x))
        return idx

    @torch.no_grad()
    def decode_indices(self, idx):
        return self.decoder(self.vq.lookup(idx))


# ============================================================================ Gated PixelCNN
class GatedActivation(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.tanh(a) * torch.sigmoid(b)


class GatedMaskedConv2d(nn.Module):
    """Couche du Gated PixelCNN (van den Oord et al., 2016).

    Deux "piles" : la pile verticale voit toutes les lignes AU-DESSUS, la pile horizontale voit les
    pixels À GAUCHE sur la ligne courante. Ensemble, elles voient tout le contexte déjà généré,
    sans "angle mort", et jamais le futur (causalité).
    """

    def __init__(self, mask_type, dim, kernel, residual=True):
        super().__init__()
        assert kernel % 2 == 1
        self.mask_type, self.residual = mask_type, residual
        self.vert_stack = nn.Conv2d(dim, dim * 2, (kernel // 2 + 1, kernel), 1, (kernel // 2, kernel // 2))
        self.vert_to_horiz = nn.Conv2d(2 * dim, 2 * dim, 1)
        self.horiz_stack = nn.Conv2d(dim, dim * 2, (1, kernel // 2 + 1), 1, (0, kernel // 2))
        self.horiz_resid = nn.Conv2d(dim, dim, 1)
        self.gate = GatedActivation()

    def make_causal(self):
        # type A (1re couche) : on interdit de voir la ligne / le pixel courant lui-même
        self.vert_stack.weight.data[:, :, -1].zero_()
        self.horiz_stack.weight.data[:, :, :, -1].zero_()

    def forward(self, x_v, x_h):
        if self.mask_type == "A":
            self.make_causal()
        H, W = x_v.shape[-2:]
        h_vert = self.vert_stack(x_v)[:, :, :H, :]
        out_v = self.gate(h_vert)
        h_horiz = self.horiz_stack(x_h)[:, :, :, :W]
        out = self.gate(self.vert_to_horiz(h_vert) + h_horiz)
        out_h = self.horiz_resid(out) + (x_h if self.residual else 0)
        return out_v, out_h


class GatedPixelCNN(nn.Module):
    def __init__(self, num_codes=512, dim=64, n_layers=15):
        super().__init__()
        self.num_codes = num_codes
        self.embedding = nn.Embedding(num_codes, dim)
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            first = i == 0
            self.layers.append(GatedMaskedConv2d("A" if first else "B", dim, 7 if first else 3,
                                                 residual=not first))
        self.output = nn.Sequential(nn.Conv2d(dim, 512, 1), nn.ReLU(True), nn.Conv2d(512, num_codes, 1))

    def forward(self, idx):
        """idx : (B,H,W) entiers -> logits (B, num_codes, H, W)."""
        x = self.embedding(idx).permute(0, 3, 1, 2)
        x_v, x_h = x, x
        for layer in self.layers:
            x_v, x_h = layer(x_v, x_h)
        return self.output(x_h)


# ============================================================================ inpainting
def code_mask_from_pixel_mask(mask, factor, dilate=1):
    """Masque pixel (B,1,H,W) -> masque de codes (B,h,w) booléen.

    Un code est "inconnu" dès qu'un de ses pixels est manquant. On dilate d'un code pour aussi
    régénérer les codes du bord, contaminés par les zéros du trou à cause du champ réceptif de l'encodeur.
    """
    cm = F.max_pool2d(mask, factor)
    if dilate > 0:
        cm = F.max_pool2d(cm, 2 * dilate + 1, stride=1, padding=dilate)
    return cm[:, 0] > 0.5


@torch.no_grad()
def inpaint_vq(vqvae, pixelcnn, img, mask, n_samples=4, temperature=1.0, dilate=1):
    """img (1,3,H,W) dans [-1,1], mask (1,1,H,W). Renvoie n_samples images complétées (n,3,H,W)."""
    vqvae.eval()
    pixelcnn.eval()
    idx = vqvae.encode(img * (1 - mask))                   # (1,h,w)
    factor = img.shape[-1] // idx.shape[-1]
    cmask = code_mask_from_pixel_mask(mask, factor, dilate)[0]   # (h,w)
    idx = idx.repeat(n_samples, 1, 1)
    positions = cmask.nonzero(as_tuple=False)              # déjà dans l'ordre de lecture
    if len(positions):
        r_max = int(positions[:, 0].max()) + 1             # inutile de calculer les lignes en dessous
        for i, j in positions.tolist():
            logits = pixelcnn(idx[:, :r_max])[:, :, i, j] / max(temperature, 1e-4)
            idx[:, i, j] = torch.multinomial(F.softmax(logits, dim=1), 1)[:, 0]
    out = vqvae.decode_indices(idx)
    return mask * out + (1 - mask) * img
