# Layered Representations from a Single Image

Training-free pipeline that turns one RGB image into a stack of re-composable RGBA layers:

- **(a) Semantic grouping**: Mask2Former (Swin-L, COCO panoptic) — things and stuff.
- **(b) Depth order**: Depth Anything V2 (Small), layers sorted near → far by median depth.
- **(c) Intrinsic split (stretch)**: per-layer albedo and shading (bilateral-filter heuristic).
- **Verification**: far-to-near re-composition scored with PSNR and SSIM.
- **Bonus**: depth-scaled parallax GIF with Telea-inpainted background.

Project report (NeurIPS 2025 style): [`report/main.pdf`](report/main.pdf), source in `report/main.tex`.

## Repository layout

```
src/layered.py        core pipeline (models, segmentation, depth, layers, metrics, parallax)
run_batch.py          batch runner over samples.csv -> layers + metrics_summary.csv
samples.csv           evaluation set (image_id, domain, path or URL)
notebooks/            Kaggle notebooks: v2 (earlier) and v3 (current, identical logic to src/)
results/              saved outputs for restaurant_sample (metadata.json, depth map, recomposition)
report/               LaTeX report, figures, bibliography, NeurIPS style file
```

## Setup

Python 3.10+ and a CUDA GPU are recommended (CPU works but is slow).

```bash
pip install -r requirements.txt
```

The first run downloads two Hugging Face models (Mask2Former Swin-L and Depth Anything V2 Small) into `checkpoints/hf_cache/`.

## Run

```bash
python run_batch.py --samples samples.csv --out output_layers --checkpoints checkpoints
```

For each image this writes to `output_layers/<image_id>/`:

- `NN_<label>_rgba.png`, `_albedo.png`, `_shading.png` — one set per layer, index = near → far order
- `background_inpainted_rgba.png` — inpainted farthest layer, used only for parallax
- `metadata.json` — layer order, labels, median depth, area ratio, PSNR, SSIM
- `depth_map.png`, `recomposed.png`, `parallax.gif`

Metrics for all images go to `output_layers/metrics_summary.csv`.

Segmentation and depth outputs are cached in `checkpoints/`, so re-runs skip inference.

To add an anime or vector image, append a row to `samples.csv` with its domain label.

## Notes and known limits

- PSNR and SSIM measure re-composition fidelity against the input image. They do not measure semantic or depth accuracy, since no ground-truth layers exist.
- The albedo/shading split is a heuristic, not a learned intrinsic model.
- Parallax is a horizontal shift proportional to median depth, not true camera motion.
- Layers are merged by semantic label, so two separate chairs form one layer.
- Only photorealistic images have been measured so far.

## Acknowledgements

Models: Mask2Former (Cheng et al., 2022), Depth Anything V2 (Yang et al., 2024), both via Hugging Face Transformers.
