"""Boucles d'entraînement : GAN, VQ-VAE, PixelCNN.

Toutes savent REPRENDRE après une coupure de Colab (resume=True) : un point de sauvegarde est écrit
à chaque époque dans le dossier `ckpt_dir` (sur Google Drive).
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .utils import save_checkpoint, to_uint8, apply_mask_uint8, show_images


def _load(path, device):
    return torch.load(path, map_location=device, weights_only=False)


# ============================================================================ GAN
def masked_l1(out, target, weight):
    """L1 moyenne sur les pixels où weight = 1 (weight de forme (B,1,H,W))."""
    return (torch.abs(out - target) * weight).sum() / (weight.sum() * out.size(1)).clamp(min=1)


def train_gan(G, D, train_loader, val_loader, cfg, device, ckpt_dir, resume=True, show_every=5):
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, "gan_last.pt")
    best_path = os.path.join(ckpt_dir, "gan_best.pt")
    optG = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    hist = {"lossD": [], "adv": [], "l1_hole": [], "l1_valid": [], "val_l1_hole": []}
    start, best = 0, float("inf")

    if resume and os.path.exists(last_path):
        ck = _load(last_path, device)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"Reprise à l'époque {start}")

    for epoch in range(start, cfg["epochs"]):
        G.train(); D.train()
        t0 = time.time()
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            out = G(img * (1 - mask), mask)
            comp = mask * out + (1 - mask) * img          # on garde les pixels connus

            # --- Discriminateur : vraie image -> 1, image complétée -> 0
            d_real, d_fake = D(img, mask), D(comp.detach(), mask)
            lossD = 0.5 * (bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake)))
            optD.zero_grad(set_to_none=True); lossD.backward(); optD.step()

            # --- Générateur : tromper D + rester proche de la vraie image
            d_fake = D(comp, mask)
            adv = bce(d_fake, torch.ones_like(d_fake))
            l1_hole = masked_l1(out, img, mask)
            l1_valid = masked_l1(out, img, 1 - mask)
            lossG = cfg["lambda_adv"] * adv + cfg["lambda_hole"] * l1_hole + cfg["lambda_valid"] * l1_valid
            optG.zero_grad(set_to_none=True); lossG.backward(); optG.step()

            hist["lossD"].append(lossD.item()); hist["adv"].append(adv.item())
            hist["l1_hole"].append(l1_hole.item()); hist["l1_valid"].append(l1_valid.item())

        # --- validation (masques fixes)
        G.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                out = G(img * (1 - mask), mask)
                tot += masked_l1(out, img, mask).item() * img.size(0); n += img.size(0)
        val = tot / max(n, 1)
        hist["val_l1_hole"].append(val)
        print(f"Époque {epoch + 1}/{cfg['epochs']} | D {np.mean(hist['lossD'][-50:]):.3f} | "
              f"adv {np.mean(hist['adv'][-50:]):.3f} | L1 trou {np.mean(hist['l1_hole'][-50:]):.3f} | "
              f"val L1 trou {val:.4f} | {time.time() - t0:.0f}s")

        state = {"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                 "optD": optD.state_dict(), "epoch": epoch, "best": min(best, val), "hist": hist, "cfg": cfg}
        if val < best:
            best = val
            save_checkpoint({"G": G.state_dict(), "epoch": epoch, "val": val, "cfg": cfg}, best_path)
        save_checkpoint(state, last_path)

        if show_every and (epoch + 1) % show_every == 0:
            preview_inpainting(lambda im, m: G(im * (1 - m), m), val_loader, device,
                               title=f"GAN – époque {epoch + 1}")
    return hist


@torch.no_grad()
def preview_inpainting(fn, loader, device, n=6, title=None):
    img, mask = next(iter(loader))
    img, mask = img[:n].to(device), mask[:n].to(device)
    out = fn(img, mask)
    comp = mask * out + (1 - mask) * img
    ims, titles = [], []
    for k in range(img.size(0)):
        m = mask[k, 0].cpu().numpy()
        ims += [apply_mask_uint8(to_uint8(img[k]), m), to_uint8(comp[k]), to_uint8(img[k])]
        titles += ["abîmée", "complétée", "originale"]
    show_images(ims, titles, ncols=6, size=1.8, suptitle=title)


# ============================================================================ VQ-VAE
def train_vqvae(model, train_loader, val_loader, cfg, device, ckpt_dir, resume=True, show_every=10):
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, "vqvae_last.pt")
    best_path = os.path.join(ckpt_dir, "vqvae_best.pt")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    hist = {"recon": [], "vq": [], "perplexity": [], "val_recon": []}
    start, best = 0, float("inf")
    if resume and os.path.exists(last_path):
        ck = _load(last_path, device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"Reprise à l'époque {start}")

    for epoch in range(start, cfg["epochs"]):
        model.train()
        t0 = time.time()
        for img, _ in train_loader:           # le VQ-VAE apprend sur des images COMPLÈTES (pas de trou)
            img = img.to(device)
            recon, vq_loss, _, perp = model(img)
            rec = F.mse_loss(recon, img)
            loss = rec + vq_loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            hist["recon"].append(rec.item()); hist["vq"].append(vq_loss.item())
            hist["perplexity"].append(perp.item())

        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for img, _ in val_loader:
                img = img.to(device)
                recon, _, _, _ = model(img)
                tot += F.mse_loss(recon, img).item() * img.size(0); n += img.size(0)
        val = tot / max(n, 1)
        hist["val_recon"].append(val)
        print(f"Époque {epoch + 1}/{cfg['epochs']} | recon {np.mean(hist['recon'][-50:]):.4f} | "
              f"perplexité {np.mean(hist['perplexity'][-50:]):.0f} | val recon {val:.4f} | {time.time() - t0:.0f}s")

        state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                 "best": min(best, val), "hist": hist, "cfg": cfg}
        if val < best:
            best = val
            save_checkpoint({"model": model.state_dict(), "epoch": epoch, "val": val, "cfg": cfg}, best_path)
        save_checkpoint(state, last_path)

        if show_every and (epoch + 1) % show_every == 0:
            show_reconstructions(model, val_loader, device, title=f"VQ-VAE – époque {epoch + 1}")
    return hist


@torch.no_grad()
def show_reconstructions(model, loader, device, n=8, title=None, save=None):
    model.eval()
    img, _ = next(iter(loader))
    img = img[:n].to(device)
    recon, _, _, _ = model(img)
    ims = [to_uint8(x) for x in img] + [to_uint8(x) for x in recon]
    titles = ["originale"] * len(img) + ["reconstruite"] * len(img)
    show_images(ims, titles, ncols=len(img), size=1.6, suptitle=title, save=save)


@torch.no_grad()
def build_code_dataset(vqvae, images_uint8, device, dihedral=True, batch_size=64):
    """Encode toutes les images en grilles de codes. Avec dihedral=True, chaque image est aussi encodée
    après rotations/symétries (x8 données : utile car le jeu est petit et les zelliges sont symétriques)."""
    vqvae.eval()
    x = torch.from_numpy(np.stack(images_uint8)).permute(0, 3, 1, 2).float() / 127.5 - 1
    variants = [x]
    if dihedral:
        variants = []
        for k in range(4):
            r = torch.rot90(x, k, dims=(2, 3))
            variants += [r, torch.flip(r, dims=(3,))]
    codes = []
    for v in variants:
        for i in range(0, len(v), batch_size):
            codes.append(vqvae.encode(v[i:i + batch_size].to(device)).cpu())
    return torch.cat(codes)


# ============================================================================ PixelCNN
def train_pixelcnn(model, codes_train, codes_val, cfg, device, ckpt_dir, resume=True):
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, "pixelcnn_last.pt")
    best_path = os.path.join(ckpt_dir, "pixelcnn_best.pt")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    train_loader = DataLoader(TensorDataset(codes_train), batch_size=cfg["batch_size"], shuffle=True,
                              drop_last=True)
    val_loader = DataLoader(TensorDataset(codes_val), batch_size=cfg["batch_size"])
    hist = {"loss": [], "val_loss": []}
    start, best = 0, float("inf")
    if resume and os.path.exists(last_path):
        ck = _load(last_path, device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"Reprise à l'époque {start}")

    for epoch in range(start, cfg["epochs"]):
        model.train()
        t0 = time.time()
        for (c,) in train_loader:
            c = c.to(device)
            loss = F.cross_entropy(model(c), c)       # prédire chaque code à partir des précédents
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            hist["loss"].append(loss.item())
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for (c,) in val_loader:
                c = c.to(device)
                tot += F.cross_entropy(model(c), c).item() * c.size(0); n += c.size(0)
        val = tot / max(n, 1)
        hist["val_loss"].append(val)
        print(f"Époque {epoch + 1}/{cfg['epochs']} | loss {np.mean(hist['loss'][-50:]):.3f} | "
              f"val {val:.3f} | {time.time() - t0:.0f}s")
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                 "best": min(best, val), "hist": hist, "cfg": cfg}
        if val < best:
            best = val
            save_checkpoint({"model": model.state_dict(), "epoch": epoch, "val": val, "cfg": cfg}, best_path)
        save_checkpoint(state, last_path)
    return hist
