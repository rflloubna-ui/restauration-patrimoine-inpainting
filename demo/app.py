"""Lancement de la démo hors notebook :
    python demo/app.py --ckpt checkpoints --share
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import get_device, load_config                                    # noqa: E402
from src.inference import (OpenCVInpainter, GANInpainter, VQInpainter,            # noqa: E402
                           load_gan, load_vqvae, load_pixelcnn)
from src.demo_app import build_demo                                               # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints")
    p.add_argument("--configs", default="configs")
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    device = get_device()
    cfg = {n: load_config(os.path.join(a.configs, f"{n}.yaml")) for n in ("gan", "vqvae", "pixelcnn")}
    inpainters = {"OpenCV": OpenCVInpainter("telea")}
    gan_path = os.path.join(a.ckpt, "gan_best.pt")
    if os.path.exists(gan_path):
        inpainters["GAN"] = GANInpainter(load_gan(gan_path, cfg["gan"], device), device)
    vq_path, px_path = os.path.join(a.ckpt, "vqvae_best.pt"), os.path.join(a.ckpt, "pixelcnn_best.pt")
    if os.path.exists(vq_path) and os.path.exists(px_path):
        inpainters["VQ-VAE+PixelCNN"] = VQInpainter(
            load_vqvae(vq_path, cfg["vqvae"], device),
            load_pixelcnn(px_path, cfg["pixelcnn"], cfg["vqvae"]["num_codes"], device),
            device, cfg["pixelcnn"]["temperature"], cfg["pixelcnn"]["dilate"])
    build_demo(inpainters).launch(share=a.share)


if __name__ == "__main__":
    main()
