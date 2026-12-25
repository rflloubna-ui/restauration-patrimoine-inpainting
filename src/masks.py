"""Génération des masques de zones manquantes (1 = pixel manquant, 0 = pixel connu).

Trois types : carré (position aléatoire), central, irrégulier (traits de pinceau).
Trois tailles visées : 10 %, 20 %, 40 % de la surface de l'image.
"""
import numpy as np
import cv2

MASK_KINDS = ("square", "central", "irregular")
MASK_RATIOS = (0.10, 0.20, 0.40)


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def mask_square(h, w, ratio, rng=None):
    rng = _rng(rng)
    s = int(round(np.sqrt(ratio * h * w)))
    m = np.zeros((h, w), np.float32)
    y = rng.integers(0, h - s + 1)
    x = rng.integers(0, w - s + 1)
    m[y:y + s, x:x + s] = 1
    return m


def mask_central(h, w, ratio, rng=None):
    s = int(round(np.sqrt(ratio * h * w)))
    m = np.zeros((h, w), np.float32)
    y, x = (h - s) // 2, (w - s) // 2
    m[y:y + s, x:x + s] = 1
    return m


def mask_irregular(h, w, ratio, rng=None, tol=0.03, max_tries=20):
    """Traits de pinceau aléatoires ajoutés jusqu'à atteindre la surface visée (à ±tol près)."""
    rng = _rng(rng)
    best = None
    for _ in range(max_tries):
        m = np.zeros((h, w), np.float32)
        while m.mean() < ratio:
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            for _ in range(int(rng.integers(3, 8))):
                step = max(4, h // 5)
                nx = int(np.clip(x + rng.integers(-step, step + 1), 0, w - 1))
                ny = int(np.clip(y + rng.integers(-step, step + 1), 0, h - 1))
                thick = int(rng.integers(max(2, h // 16), max(3, h // 8) + 1))
                cv2.line(m, (x, y), (nx, ny), 1.0, thickness=thick)
                x, y = nx, ny
                if m.mean() >= ratio:
                    break
        if abs(m.mean() - ratio) <= tol:
            return m
        if best is None or abs(m.mean() - ratio) < abs(best.mean() - ratio):
            best = m
    return best


MASK_FUNCS = {"square": mask_square, "central": mask_central, "irregular": mask_irregular}


def make_mask(kind, h, w, ratio, rng=None):
    return MASK_FUNCS[kind](h, w, ratio, rng)


def random_mask(h, w, rng=None, kinds=MASK_KINDS, ratio_range=(0.10, 0.40)):
    """Masque aléatoire pour l'entraînement : type et taille tirés au hasard."""
    rng = _rng(rng)
    kind = kinds[int(rng.integers(0, len(kinds)))]
    ratio = float(rng.uniform(*ratio_range))
    return make_mask(kind, h, w, ratio, rng)


def generate_fixed_masks(n, h, w, seed=123, kinds=MASK_KINDS, ratios=MASK_RATIOS):
    """Masques FIXES pour la validation / le test : toutes les méthodes voient exactement les mêmes trous.

    Retourne un dict {"square_10": array (n,h,w), ...}.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for kind in kinds:
        for r in ratios:
            out[f"{kind}_{int(round(r * 100))}"] = np.stack([make_mask(kind, h, w, r, rng) for _ in range(n)])
    return out


def save_masks(masks: dict, path: str):
    np.savez_compressed(path, **{k: v.astype(np.uint8) for k, v in masks.items()})


def load_masks(path: str) -> dict:
    data = np.load(path)
    return {k: data[k].astype(np.float32) for k in data.files}
