"""Préparation du jeu de données et Dataset PyTorch pour l'inpainting."""
import csv
import hashlib
import os

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .masks import random_mask, MASK_KINDS

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# dossiers ignorés (certains jeux Kaggle contiennent des masques de segmentation, pas des photos)
EXCLUDE_TOKENS = ("mask", "label", "annot", "seg", "__macosx")


def list_images(raw_dir, exclude_tokens=EXCLUDE_TOKENS):
    paths = []
    for root, _, files in os.walk(raw_dir):
        rel = os.path.relpath(root, raw_dir).lower()
        if any(tok in rel for tok in exclude_tokens):
            continue
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT and not f.startswith("."):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    """Recadre au centre en carré puis redimensionne (les zelliges ne sont pas déformés)."""
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def average_hash(img: Image.Image, hash_size=12) -> bytes:
    """Empreinte perceptuelle simple : deux images presque identiques ont la même empreinte."""
    g = np.asarray(img.convert("L").resize((hash_size, hash_size), Image.BILINEAR), dtype=np.float32)
    return np.packbits(g > g.mean()).tobytes()


def prepare_dataset(raw_dir, out_dir, size=128, max_images=1500, split=(0.70, 0.15, 0.15),
                    seed=42, min_side=64, source_url="", author="", licence=""):
    """Nettoie, déduplique, redimensionne et découpe les images en train/val/test.

    Écrit :
      out_dir/{train,val,test}/00000.png
      out_dir/index.csv        (nouveau nom -> fichier source, split)
      out_dir/licences.csv     (fichier, auteur, url, licence)
    """
    paths = list_images(raw_dir)
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)

    kept, seen_md5, seen_ahash = [], set(), set()
    stats = {"trouvees": len(paths), "illisibles": 0, "trop_petites": 0, "doublons": 0}
    for p in paths:
        if len(kept) >= max_images:
            break
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            stats["illisibles"] += 1
            continue
        if min(img.size) < min_side:
            stats["trop_petites"] += 1
            continue
        img = center_crop_resize(img, size)
        md5 = hashlib.md5(img.tobytes()).hexdigest()
        ah = average_hash(img)
        if md5 in seen_md5 or ah in seen_ahash:
            stats["doublons"] += 1
            continue
        seen_md5.add(md5)
        seen_ahash.add(ah)
        kept.append((p, img))

    n = len(kept)
    n_train = int(round(split[0] * n))
    n_val = int(round(split[1] * n))
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)

    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)
    rows = []
    for k, ((src, img), s) in enumerate(zip(kept, splits)):
        name = f"{k:05d}.png"
        img.save(os.path.join(out_dir, s, name))
        rows.append({"fichier": f"{s}/{name}", "source": os.path.relpath(src, raw_dir), "split": s})

    with open(os.path.join(out_dir, "index.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["fichier", "source", "split"])
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(out_dir, "licences.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["fichier", "source", "auteur", "url", "licence"])
        wr.writeheader()
        for r in rows:
            wr.writerow({"fichier": r["fichier"], "source": r["source"], "auteur": author,
                         "url": source_url, "licence": licence})

    stats.update({"gardees": n, "train": splits.count("train"), "val": splits.count("val"),
                  "test": splits.count("test")})
    return stats


def load_split_images(root, split):
    """Charge toutes les images d'un split en mémoire (petit jeu : ~1500 images 128x128 = ~70 Mo)."""
    folder = os.path.join(root, split)
    names = sorted(f for f in os.listdir(folder) if f.endswith(".png"))
    return [np.asarray(Image.open(os.path.join(folder, f)).convert("RGB")) for f in names], names


class InpaintingDataset(Dataset):
    """Renvoie (image dans [-1,1] de forme (3,H,W), masque (1,H,W) avec 1 = zone manquante).

    - entraînement : masque aléatoire différent à chaque appel + augmentations (symétries / rotations,
      naturelles pour les zelliges qui sont des motifs géométriques symétriques) ;
    - validation / test : on passe `fixed_masks` (tableau (N,H,W)) pour que les trous soient toujours les mêmes.
    """

    def __init__(self, root, split, augment=False, fixed_masks=None,
                 mask_kinds=MASK_KINDS, ratio_range=(0.10, 0.40)):
        self.images, self.names = load_split_images(root, split)
        self.augment = augment
        self.fixed_masks = fixed_masks
        self.mask_kinds = tuple(mask_kinds)
        self.ratio_range = tuple(ratio_range)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        # graine tirée depuis torch : chaque worker du DataLoader obtient bien des masques différents
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        if self.augment:
            img = np.rot90(img, k=int(rng.integers(0, 4)))
            if rng.random() < 0.5:
                img = img[:, ::-1]
        h, w = img.shape[:2]
        if self.fixed_masks is not None:
            mask = self.fixed_masks[idx % len(self.fixed_masks)]
        else:
            mask = random_mask(h, w, rng, self.mask_kinds, self.ratio_range)
        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 127.5 - 1
        m = torch.from_numpy(np.array(mask, dtype=np.float32, copy=True)).float()[None]
        return x, m
