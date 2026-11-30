"""Synthetic fixtures, NOT predictions from CLIP or a real inspection line."""
import csv
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image


def generate_dataset(root, seeds, size=96):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    yy, xx = np.mgrid[:size, :size]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for family in ("metal_grid", "woven", "gradient", "boundary", "dense_crossing"):
            count = 12 if family in ("metal_grid", "woven", "gradient") else (8 if family == "boundary" else 4)
            for seq in range(count):
                sample_id = f"s{seed}_{family}_{seq:03}"
                relative = Path(f"seed_{seed}") / family
                target = root / relative
                target.mkdir(parents=True, exist_ok=True)
                cx, cy = rng.integers(size // 4, 3 * size // 4, size=2)
                radius = int(rng.integers(3, 10))
                mask = ((xx-cx)**2 + (yy-cy)**2 <= radius**2) & (seq % 2 == 1)
                if family == "metal_grid":
                    texture = 0.45 + 0.12*np.sin(xx/3) + 0.1*np.cos(yy/4)
                elif family == "woven":
                    texture = 0.5 + 0.1*np.sin((xx+yy)/2) + 0.1*np.sin((xx-yy)/2)
                else:
                    texture = 0.3 + 0.4*xx/size
                image = np.clip(texture + rng.normal(0, 0.025, (size,size)) + 0.2*mask, 0, 1)
                # Deliberately explicit simulated score generator: no model inference.
                scores = 0.2 + 0.11*np.sin(xx/9)*np.cos(yy/11) + rng.normal(0,0.045,(size,size))
                scores += 0.5*mask
                if family == "boundary":
                    scores = rng.uniform(0.34, 0.40, (size,size))
                elif family == "dense_crossing":
                    scores = rng.uniform(0.367, 0.3699, (size,size))
                scores = np.clip(scores, 0, 1).astype(np.float32)
                score_path = relative / f"{sample_id}_score.npy"
                mask_path = relative / f"{sample_id}_mask.png"
                image_path = relative / f"{sample_id}_image.png"
                np.save(root/score_path, scores, allow_pickle=False)
                Image.fromarray((mask*255).astype(np.uint8)).save(root/mask_path)
                Image.fromarray((image*255).astype(np.uint8)).save(root/image_path)
                rows.append(dict(sample_id=sample_id, seed=seed, family=family,
                                 provenance="synthetic_not_model_inference",
                                 score_path=score_path.as_posix(), mask_path=mask_path.as_posix(),
                                 image_path=image_path.as_posix(), height=size,width=size,
                                 defect_present=int(mask.any()),
                                 score_sha256=hashlib.sha256((root/score_path).read_bytes()).hexdigest()))
    with (root/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows
