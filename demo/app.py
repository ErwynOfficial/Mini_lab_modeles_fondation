"""Application de démonstration Gradio — Modèles de fondation sur MSTAR (SAR).

Charge les modèles déjà entraînés sur le Drive partagé :
- CNN du BE (poids/cnn_be.pt)
- DINOv2-small gelé + linear probe (poids/dinov2_linear.joblib)
- CLIP ViT-B/32 gelé + linear probe (poids/clip_linear.joblib) + zero-shot
- SAM ViT-B (segmentation par point au centre)

Lancement recommandé sur Google Colab (GPU T4) via demo/launch_demo_colab.ipynb.
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

import gradio as gr
import joblib
import matplotlib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from src import config, data, features as F
from src.models import BECNN
from src.utils import get_device

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def _center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def _overlay_mask(img_rgb: np.ndarray, mask: np.ndarray, point_xy: tuple[int, int] | None = None) -> np.ndarray:
    out = img_rgb.astype(np.float32).copy()
    color = np.array([255.0, 50.0, 50.0], dtype=np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * color
    out = np.clip(out, 0, 255).astype(np.uint8)
    if point_xy is not None:
        cx, cy = point_xy
        h, w = out.shape[:2]
        r = max(2, min(h, w) // 40)
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        out[y0:y1, x0:x1] = [255, 230, 0]
    return out


def _overlay_heatmap(img_rgb: np.ndarray, grid_map: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    norm = (grid_map - grid_map.min()) / (grid_map.max() - grid_map.min() + 1e-8)
    cmap = matplotlib.colormaps["inferno"]
    heat_small = (cmap(norm)[:, :, :3] * 255.0).astype(np.uint8)
    heat = np.array(Image.fromarray(heat_small).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


class DemoEngine:
    """Regroupe les modèles et les fonctions d'inférence pour la démo live."""

    def __init__(self, data_root: Path | str | None = None, sam_ckpt: Path | str = "/content/sam_vit_b_01ec64.pth"):
        self.device = get_device()
        self.rng = np.random.default_rng(config.SEED)

        # 1. Jeu de test MSTAR (15°) en niveaux de gris 128 x 128
        if data_root is None:
            data_root = data.copy_to_local()
        _, _, self.test_raw, self.classes = data.get_datasets("raw", root=data_root, val_fraction=0, cache=True)
        self.descriptions = [config.CLASS_DESCRIPTIONS.get(c, c) for c in self.classes]

        # Indices par classe pour la navigation rapide
        self.indices_by_class = {
            c: np.flatnonzero(self.test_raw.targets == i).tolist()
            for i, c in enumerate(self.classes)
        }

        # Transforms communs (MSTAR 128x128) et transforms génériques (images externes)
        self.tf_cnn = data.get_transform("cnn", train=False)
        self.tf_dino = data.get_transform("dinov2", train=False)
        self.tf_clip = data.get_transform("clip", train=False)

        self.tf_ext_cnn = T.Compose([
            T.Resize((config.CNN_IMG_SIZE, config.CNN_IMG_SIZE), antialias=True),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,)),
        ])
        self.tf_ext_dino = T.Compose([
            T.Resize((config.FM_IMG_SIZE, config.FM_IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(data.IMAGENET_MEAN, data.IMAGENET_STD),
        ])
        self.tf_ext_clip = T.Compose([
            T.Resize((config.FM_IMG_SIZE, config.FM_IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(data.CLIP_MEAN, data.CLIP_STD),
        ])

        # 2. CNN du BE
        self.cnn = None
        cnn_path = config.WEIGHTS_DIR / "cnn_be.pt"
        if cnn_path.exists():
            self.cnn = BECNN(n_classes=len(self.classes)).to(self.device)
            self.cnn.load_state_dict(torch.load(cnn_path, map_location=self.device, weights_only=True))
            self.cnn.eval()
            print("✓ CNN du BE chargé :", cnn_path)
        else:
            print("⚠️ Poids CNN absents :", cnn_path)

        # 3. DINOv2-small + linear probe
        self.dino = F.load_dinov2(config.DINOV2_MODEL, device=self.device)
        self.dino_clf = self.dino_scaler = None
        dino_path = config.WEIGHTS_DIR / "dinov2_linear.joblib"
        if dino_path.exists():
            pack = joblib.load(dino_path)
            self.dino_clf, self.dino_scaler = pack["clf"], pack["scaler"]
            print("✓ DINOv2 linear probe chargé :", dino_path)
        else:
            print("⚠️ Classifieur DINOv2 absent :", dino_path)

        # 4. CLIP ViT-B/32 + linear probe + embeddings texte zero-shot
        self.clip, self.clip_tok = F.load_clip(config.CLIP_MODEL, device=self.device)
        self.clip_logit_scale = float(self.clip.logit_scale.exp().item())
        self.clip_clf = self.clip_scaler = None
        clip_path = config.WEIGHTS_DIR / "clip_linear.joblib"
        if clip_path.exists():
            pack = joblib.load(clip_path)
            self.clip_clf, self.clip_scaler = pack["clf"], pack["scaler"]
            print("✓ CLIP linear probe chargé :", clip_path)
        else:
            print("⚠️ Classifieur CLIP absent :", clip_path)

        # Embeddings texte zero-shot : 2 jeux (prompts radar SAR pour MSTAR, prompts photo pour images externes)
        self.text_emb_sar = F.clip_text_embeddings(
            self.clip, self.clip_tok, self.descriptions, templates=F.DEFAULT_TEMPLATES, device=self.device
        )
        self.text_emb_photo = F.clip_text_embeddings(
            self.clip, self.clip_tok, self.descriptions,
            templates=("a photo of a {}.", "a photograph of a military {}."),
            device=self.device,
        )
        print("✓ Embeddings texte CLIP prêts (radar SAR & photo)")

        # 5. SAM ViT-B
        self.sam_predictor = None
        try:
            from segment_anything import SamPredictor, sam_model_registry

            ckpt = Path(sam_ckpt)
            if not ckpt.exists():
                print("Téléchargement du checkpoint SAM ViT-B (~375 Mo)...")
                urllib.request.urlretrieve(SAM_URL, ckpt)
            sam = sam_model_registry["vit_b"](checkpoint=str(ckpt)).to(self.device).eval()
            self.sam_predictor = SamPredictor(sam)
            print("✓ SAM ViT-B chargé :", ckpt)
        except Exception as exc:
            print(f"⚠️ SAM indisponible ({exc})")

    def segment_center(self, img_rgb: np.ndarray, filter_sar: bool = True) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = img_rgb.shape[:2]
        cx, cy = w // 2, h // 2
        if self.sam_predictor is None:
            return np.zeros((h, w), dtype=bool), 0.0, (cx, cy)

        self.sam_predictor.set_image(img_rgb)
        cand_masks, cand_scores, _ = self.sam_predictor.predict(
            point_coords=np.array([[cx, cy]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        areas = cand_masks.mean(axis=(1, 2))
        if filter_sar:
            valid = [j for j in range(len(cand_masks)) if 0.02 <= areas[j] <= 0.50]
            chosen = max(valid, key=lambda j: cand_scores[j]) if valid else int(np.argmin(np.abs(areas - 0.15)))
        else:
            chosen = int(np.argmax(cand_scores))
        return cand_masks[chosen].astype(bool), float(cand_scores[chosen]), (cx, cy)

    def _apply_mask_mode(self, raw_gray: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
        if mode == "Original":
            return raw_gray
        bg_pixels = raw_gray[~mask]
        bg_med = int(np.median(bg_pixels)) if len(bg_pixels) > 0 else int(np.median(raw_gray))
        if mode == "Cible seule (masque SAM)":
            out = np.full_like(raw_gray, bg_med)
            out[mask] = raw_gray[mask]
            return out
        # Fond seul (cible effacée)
        out = raw_gray.copy()
        if mask.any() and len(bg_pixels) > 0:
            rng = np.random.default_rng(config.SEED)
            out[mask] = rng.choice(bg_pixels, size=int(mask.sum()), replace=True)
        return out

    @torch.no_grad()
    def _predict_all(self, pil_gray: Image.Image, pil_rgb: Image.Image, is_mstar: bool, prompt_mode: str = "sar"):
        # 1) CNN
        cnn_probs = {}
        if self.cnn is not None:
            x_cnn = (self.tf_cnn if is_mstar else self.tf_ext_cnn)(pil_gray).unsqueeze(0).to(self.device)
            p = torch.softmax(self.cnn(x_cnn)[0], dim=0).cpu().numpy()
            cnn_probs = {c: float(v) for c, v in zip(self.classes, p)}

        # 2) DINOv2 (embedding [CLS] + carte des patchs)
        x_dino = (self.tf_dino(pil_gray) if is_mstar else self.tf_ext_dino(pil_rgb)).unsqueeze(0).to(self.device)
        dino_out = self.dino(pixel_values=x_dino)
        cls_emb = dino_out.pooler_output.float().cpu().numpy()
        seq = dino_out.last_hidden_state[0].float().cpu().numpy()
        n_reg = getattr(self.dino.config, "num_register_tokens", 0)
        patches = seq[1 + n_reg :]
        cls_tok = seq[0]
        grid = int(round(len(patches) ** 0.5))
        patch_sim = (patches @ cls_tok) / (np.linalg.norm(patches, axis=1) * np.linalg.norm(cls_tok) + 1e-8)
        patch_sim = patch_sim.reshape(grid, grid)

        dino_probs = {}
        if self.dino_clf is not None:
            p = self.dino_clf.predict_proba(self.dino_scaler.transform(cls_emb))[0]
            dino_probs = {c: float(v) for c, v in zip(self.classes, p)}

        # 3) CLIP (linear probe + zero-shot)
        x_clip = (self.tf_clip(pil_gray) if is_mstar else self.tf_ext_clip(pil_rgb)).unsqueeze(0).to(self.device)
        clip_feat = self.clip.get_image_features(pixel_values=x_clip)
        if not torch.is_tensor(clip_feat):
            clip_feat = clip_feat.pooler_output
        clip_emb = clip_feat.float().cpu().numpy()

        clip_lp_probs = {}
        if self.clip_clf is not None:
            p = self.clip_clf.predict_proba(self.clip_scaler.transform(clip_emb))[0]
            clip_lp_probs = {c: float(v) for c, v in zip(self.classes, p)}

        clip_norm = clip_emb / (np.linalg.norm(clip_emb, axis=1, keepdims=True) + 1e-8)
        text_emb = self.text_emb_sar if prompt_mode == "sar" else self.text_emb_photo
        zs_logits = (clip_norm @ text_emb.T)[0] * self.clip_logit_scale
        zs_p = _softmax(zs_logits)
        clip_zs_probs = {c: float(v) for c, v in zip(self.classes, zs_p)}

        return cnn_probs, dino_probs, clip_lp_probs, clip_zs_probs, patch_sim

    def run_mstar(self, class_filter: str, img_rank: int, mode: str):
        pool = list(range(len(self.test_raw))) if class_filter == "Toutes" else self.indices_by_class[class_filter]
        idx = pool[int(img_rank) % len(pool)]
        raw_gray, label = self.test_raw[idx]
        true_class = self.classes[label]
        raw_rgb = np.repeat(raw_gray[:, :, None], 3, axis=2)

        # Segmentation SAM sur l'image originale
        mask, sam_score, pt = self.segment_center(raw_rgb, filter_sar=True)
        sam_overlay = _overlay_mask(raw_rgb, mask, point_xy=pt)

        # Variante évaluée (Original / Cible seule / Fond seul)
        eval_gray = self._apply_mask_mode(raw_gray, mask, mode)
        eval_rgb = np.repeat(eval_gray[:, :, None], 3, axis=2)
        pil_gray = Image.fromarray(eval_gray, mode="L")
        pil_rgb = Image.fromarray(eval_rgb, mode="RGB")

        cnn_p, dino_p, clip_lp_p, clip_zs_p, patch_sim = self._predict_all(
            pil_gray, pil_rgb, is_mstar=True, prompt_mode="sar"
        )
        dino_overlay = _overlay_heatmap(eval_rgb, patch_sim, alpha=0.55)

        # Résumé clair
        def fmt_pred(d):
            if not d:
                return "indisponible"
            best = max(d, key=d.get)
            mark = "✅" if best == true_class else "❌"
            return f"{mark} **{best}** ({d[best] * 100:.1f} %)"

        info = (
            f"### Image MSTAR test #{idx} — Vraie classe : `{true_class}` ({self.descriptions[label]})\n"
            f"- **Mode évalué** : {mode} · **Masque SAM** : {mask.mean() * 100:.1f} % de la vignette (IoU prédit {sam_score:.2f})\n"
            f"- **Verdicts** → CNN : {fmt_pred(cnn_p)} | DINOv2 : {fmt_pred(dino_p)} | "
            f"CLIP linear : {fmt_pred(clip_lp_p)} | CLIP zero-shot : {fmt_pred(clip_zs_p)}"
        )
        return eval_rgb, sam_overlay, dino_overlay, info, cnn_p, dino_p, clip_lp_p, clip_zs_p

    def run_external(self, uploaded_img: Image.Image | None, prompt_style: str):
        if uploaded_img is None:
            return None, None, None, "Dépose une image (photo Google d'un char/camion ou image radar) pour lancer l'analyse.", {}, {}, {}, {}

        sq_rgb = _center_square(uploaded_img.convert("RGB")).resize((384, 384), Image.Resampling.BICUBIC)
        rgb_np = np.array(sq_rgb, dtype=np.uint8)
        pil_gray = sq_rgb.convert("L")

        mask, sam_score, pt = self.segment_center(rgb_np, filter_sar=False)
        sam_overlay = _overlay_mask(rgb_np, mask, point_xy=pt)

        pmode = "photo" if "photo" in prompt_style.lower() else "sar"
        cnn_p, dino_p, clip_lp_p, clip_zs_p, patch_sim = self._predict_all(
            pil_gray, sq_rgb, is_mstar=False, prompt_mode=pmode
        )
        dino_overlay = _overlay_heatmap(rgb_np, patch_sim, alpha=0.50)

        info = (
            f"### Image externe ({uploaded_img.size[0]}×{uploaded_img.size[1]} → recadrée carré)\n"
            f"- **Masque SAM (point central)** : {mask.mean() * 100:.1f} % de l'image (IoU prédit {sam_score:.2f})\n"
            f"- **À observer** : sur une **photo naturelle**, SAM et CLIP zero-shot (prompts photo) sont dans leur domaine d'origine, "
            f"tandis que le CNN et les *linear probes* (entraînés uniquement sur du radar MSTAR) subissent le *domain shift* inverse !"
        )
        return rgb_np, sam_overlay, dino_overlay, info, cnn_p, dino_p, clip_lp_p, clip_zs_p


def build_demo(engine: DemoEngine) -> gr.Blocks:
    with gr.Blocks(title="Démo MSTAR — Modèles de fondation (DINOv2, CLIP, SAM)") as demo:
        gr.Markdown(
            "# Démo interactive : Modèles de fondation sur imagerie radar MSTAR\n"
            "Comparaison en direct du **CNN du BE** (1,14 M params entraînés) face aux modèles de fondation gelés : "
            "**DINOv2-small**, **CLIP ViT-B/32** (*linear probe* & *zero-shot*) et **SAM ViT-B**."
        )

        # ---- ONGLET 1 : MSTAR ----
        with gr.Tab("1. Jeu de test MSTAR (SAR 15°)"):
            with gr.Row():
                class_dd = gr.Dropdown(
                    choices=["Toutes"] + engine.classes, value="T72", label="Filtrer par classe MSTAR"
                )
                idx_slider = gr.Slider(0, 250, value=0, step=1, label="Indice de l'image dans la classe")
                mode_radio = gr.Radio(
                    choices=["Original", "Cible seule (masque SAM)", "Fond seul (cible effacée)"],
                    value="Original",
                    label="Test de biais de fond (SAM)",
                )
                rand_btn = gr.Button("🎲 Image aléatoire", variant="primary")

            info_md = gr.Markdown()

            with gr.Row():
                img_eval = gr.Image(label="Image SAR évaluée", height=260)
                img_sam = gr.Image(label="Segmentation SAM ViT-B (point central)", height=260)
                img_dino = gr.Image(label="Patchs DINOv2 (similarité au token [CLS])", height=260)

            with gr.Row():
                lbl_cnn = gr.Label(num_top_classes=3, label="CNN du BE (baseline, 1,14 M params)")
                lbl_dino = gr.Label(num_top_classes=3, label="DINOv2-small (linear probe, 3 850 params)")
                lbl_clip_lp = gr.Label(num_top_classes=3, label="CLIP ViT-B/32 (linear probe, 5 130 params)")
                lbl_clip_zs = gr.Label(num_top_classes=3, label="CLIP ViT-B/32 (zero-shot, 0 param)")

            mstar_outputs = [img_eval, img_sam, img_dino, info_md, lbl_cnn, lbl_dino, lbl_clip_lp, lbl_clip_zs]
            mstar_inputs = [class_dd, idx_slider, mode_radio]

            for comp in mstar_inputs:
                comp.change(engine.run_mstar, inputs=mstar_inputs, outputs=mstar_outputs)

            def pick_random(class_filter, mode):
                pool_len = len(engine.test_raw) if class_filter == "Toutes" else len(engine.indices_by_class[class_filter])
                new_rank = int(engine.rng.integers(0, min(pool_len, 251)))
                res = engine.run_mstar(class_filter, new_rank, mode)
                return (new_rank, *res)

            rand_btn.click(pick_random, inputs=[class_dd, mode_radio], outputs=[idx_slider, *mstar_outputs])
            demo.load(engine.run_mstar, inputs=mstar_inputs, outputs=mstar_outputs)

        # ---- ONGLET 2 : IMAGE EXTERNE (PHOTO GOOGLE / DOMAIN SHIFT INVERSE) ----
        with gr.Tab("2. Test libre (photo Google / hors MSTAR)"):
            gr.Markdown(
                "Dépose une **photo naturelle** d'un véhicule (ex. char T-72, bulldozer D7, camion) pour observer "
                "en direct le **domain shift inverse** : SAM et CLIP zero-shot excellent sur photo, tandis que les "
                "classifieurs entraînés sur du radar SAR perdent leurs repères."
            )
            with gr.Row():
                ext_in = gr.Image(type="pil", label="Importer une image (photo ou radar)", height=240)
                with gr.Column():
                    ext_prompt = gr.Radio(
                        choices=["Prompts photo (a photo of a ...)", "Prompts radar SAR"],
                        value="Prompts photo (a photo of a ...)",
                        label="Prompts texte pour CLIP zero-shot",
                    )
                    ext_btn = gr.Button("Analyser l'image", variant="primary")

            ext_info = gr.Markdown()
            with gr.Row():
                ext_orig = gr.Image(label="Image recadrée", height=260)
                ext_sam = gr.Image(label="Segmentation SAM ViT-B", height=260)
                ext_dino = gr.Image(label="Patchs DINOv2 (similarité [CLS])", height=260)

            with gr.Row():
                ext_cnn = gr.Label(num_top_classes=3, label="CNN du BE (entraîné sur SAR)")
                ext_dino_lbl = gr.Label(num_top_classes=3, label="DINOv2 linear probe (entraîné sur SAR)")
                ext_clip_lp = gr.Label(num_top_classes=3, label="CLIP linear probe (entraîné sur SAR)")
                ext_clip_zs = gr.Label(num_top_classes=3, label="CLIP zero-shot (texte ↔ image)")

            ext_outputs = [ext_orig, ext_sam, ext_dino, ext_info, ext_cnn, ext_dino_lbl, ext_clip_lp, ext_clip_zs]
            ext_btn.click(engine.run_external, inputs=[ext_in, ext_prompt], outputs=ext_outputs)
            ext_in.change(engine.run_external, inputs=[ext_in, ext_prompt], outputs=ext_outputs)
            ext_prompt.change(engine.run_external, inputs=[ext_in, ext_prompt], outputs=ext_outputs)

    return demo


def launch(share: bool = True, data_root: Path | str | None = None):
    engine = DemoEngine(data_root=data_root)
    demo = build_demo(engine)
    demo.launch(share=share, debug=False)


if __name__ == "__main__":
    launch(share=False)
