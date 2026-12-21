#!/usr/bin/env python3
"""N4b reference detector (owner: evaluator): Anomalib PatchCore, pinned version's defaults, PyTorch inference.

Defaults of anomalib.models.Patchcore() at the pinned anomalib version: wide_resnet50_2 (ImageNet weights),
layers layer2 + layer3, 3x3 average pooling, coreset sampling ratio 0.1, num_neighbors 9, float32, and its default
pre-processor (Resize 256x256 with antialias, ImageNet normalisation). Training batch size 32 (anomalib's default
train_batch_size). No settings are tuned.

Threshold rule (spec): just below the lowest defective score in the calibration split (no calibration escapes):
threshold = nextafter(min defective score, -inf), so predict = 1 exactly when score >= that score.

Training, same command line as the builder's:
    python eval/N4b/reference_patchcore.py --category metal_nut --data <train_only_root> --out <model_dir> --seed 0

Exempt (spec) from the TensorRT and no-PyTorch rules; scored by the harness in every other way.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TRAIN_BATCH = 32


def _model():
    from anomalib.models import Patchcore
    m = Patchcore()  # pinned version's defaults
    return m.model, m.pre_processor.transform


def _to_tensor(images: list[np.ndarray], device: str) -> torch.Tensor:
    x = torch.from_numpy(np.stack(images)).to(device, non_blocking=False)
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def train(category: str, data: Path, out: Path, seed: int) -> None:
    from lightning.pytorch import seed_everything

    from eval.N4b import common as C
    seed_everything(seed, workers=True)
    t0 = time.time()
    files = C.list_train_good(data, category)
    assert all("test" not in f.parts for f in files)
    model, transform = _model()
    model = model.cuda().train()
    with torch.no_grad():
        for i in range(0, len(files), TRAIN_BATCH):
            imgs = [C.load_rgb(f, category) for f in files[i:i + TRAIN_BATCH]]
            model(transform(_to_tensor(imgs, "cuda")))
        model.subsample_embedding(0.1)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"memory_bank": model.memory_bank.detach().cpu()}, out / "memory_bank.pt")
    import anomalib
    (out / "meta.json").write_text(json.dumps({"category": category, "n_train": len(files), "seed": seed,
                                               "memory_bank": list(model.memory_bank.shape),
                                               "anomalib": anomalib.__version__, "torch": torch.__version__,
                                               "train_s": round(time.time() - t0, 1)}))
    print(f"trained {category}: {len(files)} images, memory bank {tuple(model.memory_bank.shape)}, "
          f"{time.time() - t0:.1f} s")


class ReferencePatchCore:
    def __init__(self, category: str, model_dir: str) -> None:
        self.category = category
        self.model, self.transform = _model()
        mb = torch.load(Path(model_dir) / "memory_bank.pt", map_location="cpu")["memory_bank"]
        self.model.memory_bank = mb
        self.model = self.model.cuda().eval()
        self.threshold: float | None = None

    @torch.no_grad()
    def score(self, image: np.ndarray) -> float:
        x = self.transform(_to_tensor([image], "cuda"))
        return float(self.model(x).pred_score.reshape(-1)[0].item())   # .item() synchronises

    def calibrate(self, images: list[np.ndarray], labels: np.ndarray) -> None:
        s = np.array([self.score(im) for im in images])
        lab = np.asarray(labels)
        self.threshold = float(np.nextafter(s[lab == 1].min(), -np.inf))

    def predict(self, image: np.ndarray) -> int:
        if self.threshold is None:
            raise RuntimeError("predict() before calibrate()")
        return int(self.score(image) > self.threshold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.category, Path(a.data), Path(a.out), a.seed)
