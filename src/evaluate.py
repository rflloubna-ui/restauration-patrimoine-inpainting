"""Évaluation de toutes les méthodes sur les mêmes images de test et les mêmes masques."""
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .metrics import psnr, ssim, psnr_hole


def evaluate_methods(methods, images, fixed_masks, lpips_metric, n_samples=4, n_eval=None, device=None):
    """
    methods     : dict {nom: inpainter}  (chaque inpainter renvoie une liste d'images uint8)
    images      : liste d'images de test uint8 (H,W,3)
    fixed_masks : dict {"square_10": (N,H,W), ...} généré par masks.generate_fixed_masks
    Renvoie un DataFrame : une ligne par (méthode, condition, image), métriques moyennées sur les propositions.
    """
    n_eval = min(n_eval or len(images), len(images))
    rows = []
    for name, method in methods.items():
        for cond, masks in fixed_masks.items():
            kind, ratio = cond.rsplit("_", 1)
            if device is not None and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for i in tqdm(range(n_eval), desc=f"{name} | {cond}", leave=False):
                img, mask = images[i], masks[i % len(masks)]
                t0 = time.perf_counter()
                samples = method(img, mask, n_samples=n_samples)
                if device is not None and device.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / len(samples)
                lp = [lpips_metric(s, img) for s in samples]
                rows.append({
                    "methode": name, "type_masque": kind, "taille": int(ratio), "image": i,
                    "PSNR": np.mean([psnr(s, img) for s in samples]),
                    "PSNR_trou": np.mean([psnr_hole(s, img, mask) for s in samples]),
                    "SSIM": np.mean([ssim(s, img) for s in samples]),
                    "LPIPS": float(np.mean(lp)),
                    "LPIPS_meilleur": float(np.min(lp)),
                    "diversite": lpips_metric.diversity(samples),
                    "temps_s": dt,
                    "vram_mo": (torch.cuda.max_memory_allocated() / 2**20
                                if device is not None and device.type == "cuda" else np.nan),
                })
    return pd.DataFrame(rows)


def summary_table(df, metric="LPIPS", by=("methode", "taille")):
    """Tableau méthode x taille du trou (moyenne sur les types de masques et les images)."""
    return df.groupby(list(by))[metric].mean().unstack().round(4)
