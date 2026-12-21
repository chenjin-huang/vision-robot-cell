#!/usr/bin/env python3
"""N4b detector process (owner: evaluator). Started by eval/N4b/evaluate.py, one process per (detector, category, job).

Loads the detector class, runs the calibrate/score/predict protocol of specs/N4b.md, times `score`, and writes a JSON
result. This file and eval/N4b/common.py never import torch, so `torch in sys.modules` reflects the detector only.

    python eval/N4b/worker.py --job job.json --out result.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eval.N4b import common as C  # noqa: E402

assert "torch" not in sys.modules, "harness imported torch"  # the harness itself must stay torch-free


def load_class(spec: str):
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


# ---- stress perturbations (spec, Stress set). Rotation pads with BORDER_REFLECT_101 so no black corners appear. ----
def perturb(img: np.ndarray, kind: str) -> np.ndarray:
    if kind == "bright+30":
        return np.clip(img.astype(np.float32) * 1.3, 0, 255).round().astype(np.uint8)
    if kind == "bright-30":
        return np.clip(img.astype(np.float32) * 0.7, 0, 255).round().astype(np.uint8)
    if kind == "blur1":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT_101)
    if kind in ("rot+5", "rot-5"):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), 5.0 if kind == "rot+5" else -5.0, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if kind == "jpeg50":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 50])
        assert ok
        return np.ascontiguousarray(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    raise ValueError(kind)


STRESS_KINDS = ("bright+30", "bright-30", "blur1", "rot+5", "rot-5", "jpeg50")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text())
    res: dict = {"errors": [], "stage": "start"}

    def dump():
        res["torch_in_sys_modules"] = "torch" in sys.modules
        res["torch_like_modules"] = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch."))[:20]
        Path(a.out).write_text(json.dumps(res))

    try:
        cat, data = job["category"], Path(job["data"])
        items = job["items"]
        labels = np.array([it["label"] for it in items], np.int64)
        imgs = [C.load_rgb(data / it["file"], cat) for it in items]   # decoding is outside every timed region

        res["stage"] = "import"
        cls = load_class(job["detector"])
        res["torch_after_import"] = "torch" in sys.modules
        res["stage"] = "load"
        t0 = time.perf_counter()
        det = cls(cat, job["model_dir"])
        res["load_s"] = time.perf_counter() - t0
        res["engine_loaded"] = True

        res["stage"] = "predict_before_calibrate"
        try:
            det.predict(imgs[0])
            res["predict_before_calibrate"] = "no exception"
        except RuntimeError:
            res["predict_before_calibrate"] = "RuntimeError"
        except Exception as e:  # noqa: BLE001
            res["predict_before_calibrate"] = f"{type(e).__name__}"

        res["stage"] = "score_before"
        s0 = [float(det.score(im)) for im in imgs]
        res["scores"] = s0
        res["scores_finite"] = bool(all(math.isfinite(x) for x in s0))

        # ---- splits: calibrate, re-score everything, predict the evaluation images ----
        res["stage"] = "splits"
        res["splits"] = []
        for k, cal_idx in enumerate(job["cal_indices"]):
            cal_idx = list(cal_idx)
            cal_set = set(cal_idx)
            ev_idx = [i for i in range(len(items)) if i not in cal_set]
            det.calibrate([imgs[i] for i in cal_idx], labels[cal_idx].copy())
            after = [float(det.score(imgs[i])) for i in range(len(items))]
            changed = [i for i in range(len(items)) if after[i] != s0[i]]
            preds = [int(det.predict(imgs[i])) for i in ev_idx]
            ok_rule, t_inf = C.threshold_consistent(np.array([after[i] for i in ev_idx]), np.array(preds))
            res["splits"].append({"eval_idx": ev_idx, "preds": preds, "n_score_changed": len(changed),
                                  "changed_example": changed[:3], "max_abs_change": max(
                                      (abs(after[i] - s0[i]) for i in changed), default=0.0),
                                  "threshold_rule_ok": ok_rule, "threshold_inferred": t_inf})
            if job.get("repro_only"):
                break

        # ---- predictions for all test images with the threshold from split 0 (reproducibility, stress) ----
        if job["cal_indices"]:
            res["stage"] = "predict_all"
            cal_idx = list(job["cal_indices"][0])
            det.calibrate([imgs[i] for i in cal_idx], labels[cal_idx].copy())
            res["preds_all_split0"] = [int(det.predict(im)) for im in imgs]

        # ---- timing (spec, Timing): 50 warm-up, 1,000 timed score calls cycling through the test images ----
        if job.get("timing"):
            res["stage"] = "timing"
            n = len(imgs)
            for i in range(C.N_WARMUP):
                det.score(imgs[i % n])
            ts = np.empty(C.N_TIMED)
            for i in range(C.N_TIMED):
                im = imgs[i % n]
                t = time.perf_counter()
                det.score(im)
                ts[i] = time.perf_counter() - t
            res["timing_ms"] = (ts * 1e3).tolist()

        # ---- stress (reported only); threshold from calibrate() on split 0 ----
        if job.get("stress"):
            res["stage"] = "stress"
            st = {}   # threshold still from calibrate() on split 0 (above)
            for kind in STRESS_KINDS:
                sc, pr = [], []
                for im in imgs:
                    p = perturb(im, kind)
                    sc.append(float(det.score(p)))
                    pr.append(int(det.predict(p)))
                st[kind] = {"scores": sc, "preds": pr}
            res["stress"] = st
            other = {}
            for oc, files in job.get("other_good", {}).items():
                pr, err = [], 0
                for f in files:
                    try:
                        pr.append(int(det.predict(C.load_rgb(data / f, oc))))
                    except Exception:  # noqa: BLE001
                        err += 1
                other[oc] = {"preds": pr, "errors": err}
            res["other_category"] = other
        res["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        res["errors"].append({"stage": res.get("stage"), "error": f"{type(e).__name__}: {e}",
                              "traceback": traceback.format_exc()[-4000:]})
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
