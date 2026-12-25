"""Fonctions utilitaires communes : graine, périphérique, conversions, affichage, configs."""
import os
import random
import shutil

import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """Fixe toutes les graines aléatoires pour rendre les expériences reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Choisit automatiquement le meilleur périphérique disponible."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------- conversions
def to_uint8(t: torch.Tensor) -> np.ndarray:
    """Tenseur (3,H,W) dans [-1,1] -> tableau (H,W,3) uint8."""
    t = t.detach().float().cpu().clamp(-1, 1)
    return ((t + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()


def from_uint8(a: np.ndarray) -> torch.Tensor:
    """Tableau (H,W,3) uint8 -> tenseur (3,H,W) dans [-1,1]."""
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1


def mask_to_tensor(m: np.ndarray) -> torch.Tensor:
    """Masque (H,W) avec 1 = zone manquante -> tenseur (1,H,W) float."""
    return torch.from_numpy(np.ascontiguousarray(m)).float()[None]


def apply_mask_uint8(img: np.ndarray, mask: np.ndarray, color=(255, 255, 255)) -> np.ndarray:
    """Image abîmée pour l'affichage : la zone manquante est peinte en blanc."""
    out = img.copy()
    out[mask > 0.5] = color
    return out


# ----------------------------------------------------------------------------- affichage
def show_images(images, titles=None, ncols=None, size=2.4, save=None, suptitle=None):
    """Affiche une liste d'images uint8 (H,W,3) en grille."""
    n = len(images)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k < n:
            ax.imshow(images[k], cmap="gray" if images[k].ndim == 2 else None)
            if titles is not None and k < len(titles):
                ax.set_title(titles[k], fontsize=8)
    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


# ----------------------------------------------------------------------------- fichiers
def local_copy(src: str, dst: str):
    """Copie un dossier de Google Drive vers le disque local de Colab (lecture beaucoup plus rapide)."""
    if not os.path.exists(dst):
        shutil.copytree(src, dst)
    return dst


def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)          # écriture atomique : pas de fichier corrompu si Colab coupe


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
