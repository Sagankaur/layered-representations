"""Layered representations from a single RGB image.

Pipeline: panoptic segmentation (Mask2Former) -> monocular depth (Depth Anything V2)
-> per-semantic-layer RGBA export -> Retinex-style albedo/shading split
-> far-to-near re-composition with PSNR/SSIM -> optional parallax preview.

Ported from the Kaggle notebook layered_representations_kaggle-v3.ipynb.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

SEG_MODEL_ID = "facebook/mask2former-swin-large-coco-panoptic"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


class Models:
    """Loads the segmentation and depth models once and reuses them."""

    def __init__(self, cache_dir: str | Path = "./checkpoints/hf_cache", device: str | None = None):
        from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation,
                                  pipeline)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache_dir = str(cache_dir)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.seg_processor = AutoImageProcessor.from_pretrained(SEG_MODEL_ID, cache_dir=cache_dir)
        self.seg_model = (Mask2FormerForUniversalSegmentation
                          .from_pretrained(SEG_MODEL_ID, cache_dir=cache_dir)
                          .to(self.device).eval())
        self.depth_pipe = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL_ID,
            device=0 if self.device == "cuda" else -1,
            model_kwargs={"cache_dir": cache_dir},
        )


def get_panoptic_segments(models: Models, image: Image.Image, ckpt_prefix: Path | None = None):
    """Panoptic segmentation, cached as <prefix>_seg.npz + <prefix>_seg_info.json."""
    if ckpt_prefix is not None:
        seg_npz = ckpt_prefix.with_name(ckpt_prefix.name + "_seg.npz")
        seg_json = ckpt_prefix.with_name(ckpt_prefix.name + "_seg_info.json")
        if seg_npz.exists() and seg_json.exists():
            seg_map = np.load(seg_npz)["seg_map"]
            meta = json.loads(seg_json.read_text())
            id2label = {int(k): v for k, v in meta["id2label"].items()}
            return seg_map, meta["segments_info"], id2label

    inputs = models.seg_processor(images=image, return_tensors="pt").to(models.device)
    with torch.no_grad():
        outputs = models.seg_model(**inputs)
    result = models.seg_processor.post_process_panoptic_segmentation(
        outputs, target_sizes=[image.size[::-1]]
    )[0]
    seg_map = result["segmentation"].cpu().numpy()
    segments_info = result["segments_info"]
    id2label = models.seg_model.config.id2label

    if ckpt_prefix is not None:
        np.savez_compressed(seg_npz, seg_map=seg_map)
        seg_json.write_text(json.dumps({"segments_info": segments_info, "id2label": id2label}))
    return seg_map, segments_info, id2label


def get_depth_map(models: Models, image: Image.Image, ckpt_prefix: Path | None = None):
    """Relative depth in [0, 1] (1 = near), cached as <prefix>_depth.npy."""
    if ckpt_prefix is not None:
        depth_npy = ckpt_prefix.with_name(ckpt_prefix.name + "_depth.npy")
        if depth_npy.exists():
            return np.load(depth_npy)

    depth = np.array(models.depth_pipe(image)["depth"], dtype=np.float32)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    if ckpt_prefix is not None:
        np.save(depth_npy, depth)
    return depth


def decompose_albedo_shading(rgb: np.ndarray, alpha: np.ndarray):
    """Approximate intrinsic split: shading = edge-preserving smooth of L channel,
    albedo = RGB / shading. This is a heuristic, not a learned intrinsic model."""
    rgb_f = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0

    shading = cv2.bilateralFilter(L, d=15, sigmaColor=0.25, sigmaSpace=25)
    shading = np.clip(shading, 0.08, 1.0)
    albedo = np.clip(rgb_f / shading[:, :, None], 0.0, 1.0)

    albedo_rgba = np.dstack([(albedo * 255).astype(np.uint8), alpha])
    s_u8 = (shading * 255).astype(np.uint8)
    shading_rgba = np.dstack([s_u8, s_u8, s_u8, alpha])
    return albedo_rgba, shading_rgba


def build_layers(models: Models, image: Image.Image, image_id: str, output_dir: Path,
                 checkpoint_dir: Path | None = None, min_area_ratio: float = 0.0005,
                 inpaint_background: bool = True):
    """Build, save and score the layered representation for one image.

    Returns (saved_layers, depth_map, recomposed_rgb, psnr_db, ssim).
    saved_layers entries: (name, median_depth, rgba, parallax_rgba, albedo_rgba, shading_rgba).
    """
    out_dir = Path(output_dir) / image_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_prefix = Path(checkpoint_dir) / image_id if checkpoint_dir is not None else None

    rgb = np.array(image.convert("RGB"))
    H, W = rgb.shape[:2]
    total = H * W

    seg_map, segments_info, id2label = get_panoptic_segments(models, image, ckpt_prefix)
    depth = get_depth_map(models, image, ckpt_prefix)

    # 1) Semantic grouping: one mask per label (things + stuff merged).
    grouped: dict[str, np.ndarray] = {}
    for seg in segments_info:
        mask = seg_map == seg["id"]
        if mask.sum() < min_area_ratio * total:
            continue
        label = id2label[seg["label_id"]]
        grouped[label] = mask if label not in grouped else (grouped[label] | mask)

    # 2) Catch-all so every pixel is covered (small dropped objects land here).
    covered = np.zeros((H, W), dtype=bool)
    for m in grouped.values():
        covered |= m
    if (~covered).any():
        grouped["unassigned_details"] = ~covered

    # 3) Depth ordering, near -> far; ties broken so smaller objects sit in front.
    layers = [{"name": n, "mask": m,
               "median_depth": float(np.median(depth[m])),
               "area_ratio": float(m.sum()) / total} for n, m in grouped.items()]
    layers.sort(key=lambda x: (x["median_depth"], -x["area_ratio"]), reverse=True)

    saved, metadata = [], []
    for idx, layer in enumerate(layers):
        name = layer["name"].replace(" ", "_").replace("/", "_")
        mask = layer["mask"]
        alpha = mask.astype(np.uint8) * 255
        rgba = np.dstack([rgb, alpha])
        albedo_rgba, shading_rgba = decompose_albedo_shading(rgb, alpha)

        Image.fromarray(rgba, "RGBA").save(out_dir / f"{idx:02d}_{name}_rgba.png")
        Image.fromarray(albedo_rgba, "RGBA").save(out_dir / f"{idx:02d}_{name}_albedo.png")
        Image.fromarray(shading_rgba, "RGBA").save(out_dir / f"{idx:02d}_{name}_shading.png")

        parallax_rgba = rgba
        if inpaint_background and idx == len(layers) - 1:
            hole = ((~mask).astype(np.uint8)) * 255
            bg = cv2.inpaint(rgb, hole, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            parallax_rgba = np.dstack([bg, np.full((H, W), 255, np.uint8)])
            Image.fromarray(parallax_rgba, "RGBA").save(out_dir / "background_inpainted_rgba.png")

        saved.append((name, layer["median_depth"], rgba, parallax_rgba, albedo_rgba, shading_rgba))
        metadata.append({
            "order_near_to_far": idx,
            "semantic_label": layer["name"],
            "median_depth": round(layer["median_depth"], 4),
            "area_ratio": round(layer["area_ratio"], 4),
            "rgba_file": f"{idx:02d}_{name}_rgba.png",
            "albedo_file": f"{idx:02d}_{name}_albedo.png",
            "shading_file": f"{idx:02d}_{name}_shading.png",
        })

    # 4) Re-composite far -> near with the un-inpainted RGBA layers.
    canvas = np.zeros((H, W, 3), np.float32)
    for _, _, rgba, _, _, _ in reversed(saved):
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        canvas = canvas * (1.0 - a) + rgba[:, :, :3].astype(np.float32) * a
    recon = np.clip(canvas, 0, 255).astype(np.uint8)

    p = float(psnr(rgb, recon, data_range=255))
    p = 99.99 if np.isinf(p) else p
    s = float(ssim(rgb, recon, channel_axis=2, data_range=255))

    (out_dir / "metadata.json").write_text(json.dumps(
        {"image_id": image_id, "num_layers": len(metadata), "psnr": round(p, 2),
         "ssim": round(s, 4), "layers": metadata}, indent=2))
    import matplotlib.pyplot as plt

    plt.imsave(out_dir / "depth_map.png", depth, cmap="inferno")
    Image.fromarray(recon).save(out_dir / "recomposed.png")
    return saved, depth, recon, p, s


def make_parallax_gif(saved, out_path: Path, n_frames: int = 20, max_shift: int = 25):
    """Depth-scaled horizontal shift of each layer; a crude parallax preview."""
    import imageio

    H, W = saved[0][2].shape[:2]
    frames = []
    for t in np.linspace(-1, 1, n_frames):
        canvas = np.zeros((H, W, 3), np.float32)
        for _, med_depth, _, par, _, _ in reversed(saved):
            shift = int(t * max_shift * med_depth)
            M = np.float32([[1, 0, shift], [0, 1, 0]])
            sh = cv2.warpAffine(par, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            a = sh[:, :, 3:4].astype(np.float32) / 255.0
            canvas = canvas * (1.0 - a) + sh[:, :, :3].astype(np.float32) * a
        frames.append(np.clip(canvas, 0, 255).astype(np.uint8))
    imageio.mimsave(out_path, frames + frames[::-1], duration=0.06, loop=0)
