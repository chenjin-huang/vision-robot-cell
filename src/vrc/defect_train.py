"""Train the N4b defect detector for one category and build its TensorRT FP16 engine.

    python -m vrc.defect_train --category <c> --data <train_only_root> --out <model_dir> --seed 0

PatchCore-style: ImageNet wide_resnet50_2 (timm) layer2+layer3 features, 3x3 local
average, a greedy-coreset memory bank of good patches. The scoring graph (backbone +
nearest-neighbour distance to the bank + max over patches) is exported to ONNX
(opset 17) and built into a TensorRT engine here. Inference (vrc.defect) is torch-free.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vrc.defect import CATEGORIES, ENGINE_FILE, INPUT_SIZE, META_FILE, preprocess

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CORESET_RATIO = 0.10
PROJ_DIM = 128
OPSET = 17


class FeatureNet(nn.Module):
    """x: (B, 3, S, S) float 0..255 RGB -> patch features (B, 1536, S/8, S/8)."""

    def __init__(self) -> None:
        super().__init__()
        import timm
        self.backbone = timm.create_model("wide_resnet50_2", pretrained=True,
                                          features_only=True, out_indices=(2, 3))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255.0)
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

    def forward(self, x):
        x = (x - self.mean) / self.std
        f2, f3 = self.backbone(x)
        f2 = self.pool(f2)
        f3 = self.pool(f3)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


class Head(nn.Module):
    """Image score = max over patches of the distance to the nearest memory-bank patch."""

    def __init__(self, bank: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("bank_t", bank.t().contiguous())                 # (C, M)
        self.register_buffer("bank_sq", (bank * bank).sum(1).view(1, -1))     # (1, M)

    def forward(self, feat):
        c = feat.shape[1]
        q = feat.reshape(c, -1).t()                                           # (P, C), batch 1
        q_sq = (q * q).sum(1, keepdim=True)                                   # (P, 1)
        d2 = self.bank_sq - 2.0 * (q @ self.bank_t)                           # (P, M)
        nn_d2 = d2.min(dim=1).values.view(-1, 1) + q_sq
        dist = torch.sqrt(torch.clamp(nn_d2, min=0.0))
        return dist.max().view(1, 1)


class ScoreNet(nn.Module):
    def __init__(self, feat: FeatureNet, bank: torch.Tensor) -> None:
        super().__init__()
        self.feat = feat
        self.head = Head(bank)

    def forward(self, x):
        return self.head(self.feat(x))


def load_images(root: str, category: str) -> list[str]:
    folder = os.path.join(root, category, "train", "good")
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        raise SystemExit(f"no training images in {folder}")
    return files


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)            # grayscale is copied to 3 channels
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def extract(feat: FeatureNet, files: list[str], device, batch=16) -> torch.Tensor:
    out = []
    for i in range(0, len(files), batch):
        x = np.concatenate([preprocess(read_rgb(p)) for p in files[i:i + batch]])
        f = feat(torch.from_numpy(x).to(device))
        out.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))
    return torch.cat(out)


@torch.no_grad()
def greedy_coreset(x: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """Greedy k-center selection on a random projection (as in PatchCore)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(x.shape[1], PROJ_DIM, generator=g).to(x.device) / PROJ_DIM ** 0.5
    z = x @ proj
    start = int(torch.randint(len(z), (1,), generator=g))
    idx = [start]
    mind = ((z - z[start]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        idx.append(i)
        mind = torch.minimum(mind, ((z - z[i]) ** 2).sum(1))
    return torch.tensor(idx, device=x.device)


def build_engine(onnx_path: str, engine_path: str) -> None:
    """ONNX -> TensorRT FP16 engine. The nearest-neighbour head is pinned to FP32
    (distances as |q|^2 - 2 q.m + |m|^2 lose too much precision in FP16)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed:\n" + "\n".join(errs))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    n_fp32 = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if "/head/" in layer.name and layer.type != trt.LayerType.SHAPE and all(
                layer.get_output(j).dtype in (trt.float32, trt.float16)
                for j in range(layer.num_outputs)):
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            n_fp32 += 1
    if n_fp32 == 0:
        raise RuntimeError("could not find the head layers to keep in FP32")
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    with open(engine_path, "wb") as f:
        f.write(blob)
    print(f"engine: {network.num_layers} layers, {n_fp32} head layers in FP32")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--category", required=True, choices=CATEGORIES)
    ap.add_argument("--data", required=True, help="train-only root: <data>/<category>/train/good/")
    ap.add_argument("--out", required=True, help="model_dir (outside the repo)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)

    files = load_images(args.data, args.category)
    feat = FeatureNet().to(device).eval()
    patches = extract(feat, files, device)
    n = max(1, int(round(CORESET_RATIO * len(patches))))
    print(f"{args.category}: {len(files)} images, {len(patches)} patches -> coreset {n}")
    idx = greedy_coreset(patches, n, args.seed)
    bank = patches[idx].float().contiguous()
    del patches
    t_bank = time.time() - t0

    model = ScoreNet(feat, bank).to(device).eval()
    onnx_path = os.path.join(args.out, "model.onnx")
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    with torch.no_grad():
        torch.onnx.export(model, (dummy,), onnx_path, input_names=["image"], output_names=["score"],
                          opset_version=OPSET, dynamo=False, do_constant_folding=True)
    engine_path = os.path.join(args.out, ENGINE_FILE)
    build_engine(onnx_path, engine_path)

    with open(engine_path, "rb") as f:
        engine_sha = hashlib.sha256(f.read()).hexdigest()
    import tensorrt as trt
    meta = {
        "category": args.category, "seed": args.seed, "n_train": len(files), "bank_size": n,
        "input_size": INPUT_SIZE, "backbone": "timm wide_resnet50_2 (layer2+layer3)",
        "coreset_ratio": CORESET_RATIO, "onnx_opset": OPSET, "tensorrt": trt.__version__,
        "torch": torch.__version__, "engine_sha256": engine_sha,
        "train_seconds": round(time.time() - t0, 1), "bank_seconds": round(t_bank, 1),
    }
    with open(os.path.join(args.out, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
