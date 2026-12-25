"""Démo interactive Gradio : l'utilisateur charge une image, peint la zone abîmée et obtient 4 propositions."""
import numpy as np
from PIL import Image

from .data import center_crop_resize
from .utils import apply_mask_uint8


def _extract(editor_value, size):
    """Récupère l'image et le masque peint depuis le composant gr.ImageEditor."""
    bg, comp = editor_value.get("background"), editor_value.get("composite")
    layers = editor_value.get("layers") or []
    if bg is None and comp is None:
        raise ValueError("Charge d'abord une image.")
    base = np.asarray(bg if bg is not None else comp)
    if base.ndim == 2:
        base = np.stack([base] * 3, -1)
    mask = np.zeros(base.shape[:2], np.float32)
    for layer in layers:
        layer = np.asarray(layer)
        if layer.ndim == 3 and layer.shape[:2] == mask.shape:
            if layer.shape[2] == 4:
                mask = np.maximum(mask, (layer[..., 3] > 0).astype(np.float32))
            else:
                mask = np.maximum(mask, (layer.max(-1) > 0).astype(np.float32))
    # secours : si les calques sont vides, on compare l'image finale à l'image d'origine
    if mask.sum() == 0 and comp is not None and bg is not None:
        c = np.asarray(comp)[..., :3].astype(int)
        b = base[..., :3].astype(int)
        if c.shape == b.shape:
            mask = (np.abs(c - b).max(-1) > 30).astype(np.float32)
    img = center_crop_resize(Image.fromarray(base[..., :3].astype(np.uint8)), size)
    m = center_crop_resize(Image.fromarray((mask * 255).astype(np.uint8)), size)
    m = (np.asarray(m) > 127).astype(np.float32)
    return np.asarray(img), m


def build_demo(inpainters: dict, size=128, n_samples=4):
    import gradio as gr

    def run(editor_value, method_name):
        img, mask = _extract(editor_value, size)
        if mask.sum() == 0:
            raise gr.Error("Peins d'abord la zone à restaurer avec le pinceau.")
        props = inpainters[method_name](img, mask, n_samples=n_samples)
        up = lambda a: np.asarray(Image.fromarray(a).resize((256, 256), Image.NEAREST))
        gallery = [(up(p), f"Proposition {k + 1} (générée)") for k, p in enumerate(props)]
        return up(apply_mask_uint8(img, mask)), gallery

    with gr.Blocks(title="Restauration de zelliges") as demo:
        gr.Markdown("## Restauration du patrimoine par inpainting\n"
                    "1. Charge une image de zellige ou de manuscrit. 2. Peins la zone abîmée. "
                    "3. Choisis une méthode et clique sur **Restaurer**.\n\n"
                    "*Les résultats sont des propositions générées par un modèle, pas une vérité historique.*")
        with gr.Row():
            editor = gr.ImageEditor(label="Image + zone abîmée (pinceau)", type="numpy",
                                    brush=gr.Brush(colors=["#ff0000"], default_size=20),
                                    sources=["upload", "clipboard"])
            with gr.Column():
                method = gr.Radio(list(inpainters.keys()), value=list(inpainters.keys())[-1], label="Méthode")
                btn = gr.Button("Restaurer", variant="primary")
                damaged = gr.Image(label="Zone considérée comme manquante", height=256)
        gallery = gr.Gallery(label="Propositions", columns=4, height=300)
        btn.click(run, [editor, method], [damaged, gallery])
    return demo
