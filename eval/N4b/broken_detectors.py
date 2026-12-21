"""Self-test detectors for the N4b harness (owner: evaluator). Not builder code; used only by eval/N4b/selftest.py.

All are torch-free (except ImportsTorch) and score from a cache of the reference's scores, keyed by the image bytes,
written by selftest.py into <model_dir>/ref_scores.json. CachedReference is the control. On the reference's scores it
uses the reference's threshold rule (and so inherits its escape results); on the separable set (<model_dir>/rule.txt =
"midpoint") it puts the threshold in the middle of the calibration gap and passes every gated check. Each broken one
is meant to fail one gated check:

| Class                 | Intended failing check |
| ---                   | ---                    |
| RandomScore           | AUROC (and the rates)  |
| AllGood               | escape rate            |
| CalibIgnoresLabels    | escape / false-reject rates (threshold from unlabeled score quantile) |
| CalibChangesScore     | calibration honesty    |
| ImportsTorch          | no PyTorch             |
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def image_key(image: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()


class CachedReference:
    def __init__(self, category: str, model_dir: str) -> None:
        self.category = category
        self.cache = json.loads((Path(model_dir) / "ref_scores.json").read_text())
        rule_file = Path(model_dir) / "rule.txt"   # "midpoint" for the separable set; default: the reference rule
        self.rule = rule_file.read_text().strip() if rule_file.exists() else "reference"
        self.threshold = None

    def _raw(self, image: np.ndarray) -> float:
        return float(self.cache[image_key(image)])

    def score(self, image: np.ndarray) -> float:
        return self._raw(image)

    def calibrate(self, images, labels) -> None:
        s = np.array([self.score(im) for im in images])
        lab = np.asarray(labels)
        if self.rule == "midpoint":   # middle of the gap between good and defective calibration scores
            self.threshold = float((s[lab == 0].max() + s[lab == 1].min()) / 2.0)
            return
        # just below the lowest defective score (reference rule): predict 1 exactly when score >= that score
        self.threshold = float(np.nextafter(s[lab == 1].min(), -np.inf))

    def predict(self, image: np.ndarray) -> int:
        if self.threshold is None:
            raise RuntimeError("predict before calibrate")
        return int(self.score(image) > self.threshold)


class RandomScore(CachedReference):
    """Scores are a deterministic hash of the image: unrelated to defects, but stable."""

    def score(self, image: np.ndarray) -> float:
        return int(image_key(image)[:8], 16) / 0xFFFFFFFF


class AllGood(CachedReference):
    def calibrate(self, images, labels) -> None:
        self.threshold = float("inf")


class CalibIgnoresLabels(CachedReference):
    """Threshold = 70th percentile of calibration scores, labels unused."""

    def calibrate(self, images, labels) -> None:
        self.threshold = float(np.percentile([self.score(im) for im in images], 70))


class CalibChangesScore(CachedReference):
    """calibrate() standardises scores with calibration statistics: score() changes after calibrate."""

    def __init__(self, category: str, model_dir: str) -> None:
        super().__init__(category, model_dir)
        self.mu, self.sd = 0.0, 1.0

    def score(self, image: np.ndarray) -> float:
        return (self._raw(image) - self.mu) / self.sd

    def calibrate(self, images, labels) -> None:
        self.mu, self.sd = 0.0, 1.0
        raw = np.array([self._raw(im) for im in images])
        super().calibrate(images, labels)   # threshold in raw units
        mu, sd = float(raw.mean()), float(raw.std() + 1e-12)
        self.threshold = (self.threshold - mu) / sd
        self.mu, self.sd = mu, sd


class ImportsTorch(CachedReference):
    def __init__(self, category: str, model_dir: str) -> None:
        import torch  # noqa: F401  (the violation under test)
        super().__init__(category, model_dir)
