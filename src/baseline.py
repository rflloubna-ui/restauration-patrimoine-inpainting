"""Méthode simple (baseline) : inpainting classique d'OpenCV, sans apprentissage.

- Telea (2004) : propage les pixels du bord vers l'intérieur, en commençant par les plus proches.
- Navier-Stokes : propage les contours en suivant les lignes de même intensité (isophotes).
"""
import numpy as np
import cv2


def inpaint_opencv(img_uint8: np.ndarray, mask: np.ndarray, method="telea", radius=3) -> np.ndarray:
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    m = (mask > 0.5).astype(np.uint8) * 255
    return cv2.inpaint(np.ascontiguousarray(img_uint8), m, radius, flag)


class OpenCVInpainter:
    """Même interface que les autres méthodes : renvoie une LISTE de propositions (ici une seule,
    car la méthode est déterministe)."""

    def __init__(self, method="telea", radius=3):
        self.method, self.radius = method, radius
        self.name = f"OpenCV-{method}"

    def __call__(self, img_uint8, mask, n_samples=1):
        return [inpaint_opencv(img_uint8, mask, self.method, self.radius)]
