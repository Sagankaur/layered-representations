"""Batch runner: python run_batch.py --samples samples.csv --out output_layers

samples.csv columns: image_id,domain,path   (path = local file; URLs are downloaded once)
Writes <out>/<image_id>/ (layers, metadata.json, depth_map.png, recomposed.png, parallax.gif)
and <out>/metrics_summary.csv.
"""
import argparse
import csv
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

from src.layered import Models, build_layers, make_parallax_gif


def fetch(src: str, cache: Path) -> Path:
    if not src.startswith("http"):
        return Path(src)
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / (Path(src.split("?")[0]).name or "image.jpg")
    if not dst.exists():
        urllib.request.urlretrieve(src, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", default="output_layers")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()

    out, ckpt = Path(args.out), Path(args.checkpoints)
    models = Models(cache_dir=ckpt / "hf_cache")

    rows = []
    with open(args.samples, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img = Image.open(fetch(r["path"], ckpt / "images")).convert("RGB")
            saved, _, _, p, s = build_layers(models, img, r["image_id"], out, checkpoint_dir=ckpt)
            if not args.no_gif:
                make_parallax_gif(saved, out / r["image_id"] / "parallax.gif")
            rows.append({"image_id": r["image_id"], "domain": r["domain"],
                         "num_layers": len(saved), "psnr_dB": round(p, 2), "ssim": round(s, 4)})
            print(rows[-1])

    pd.DataFrame(rows).to_csv(out / "metrics_summary.csv", index=False)
    print(f"Wrote {out / 'metrics_summary.csv'}")


if __name__ == "__main__":
    main()
