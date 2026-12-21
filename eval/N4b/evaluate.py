#!/usr/bin/env python3
"""N4b gate harness: defect detection on MVTec AD with a TensorRT engine (specs/N4b.md).

Owner: evaluator. Builders may only run the smoke test:

    python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode smoke

Full gate (evaluator only, once per submission, fresh random seed):

    python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode gate

Per category the harness: builds a train-only tree of hard links or copies (<category>/train/good/ only, no symlinks), runs the training command
with --seed 0 into a model_dir outside the repo, then starts the detector in its own process (eval/N4b/worker.py),
makes 20 stratified 30/70 calibration/evaluation splits from the run's seed, and checks every gated item. A second,
fresh process re-runs split 0 for reproducibility. The reference (eval/N4b/reference_patchcore.py) scores the same
splits for the cross-check.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.N4b import common as C  # noqa: E402

# Dataset checksum, tree method (common.dataset_tree_sha256 over metal_nut, screw, transistor). From SELFTEST.md.
EXPECTED_DATASET_SHA256 = "8626de8b162a03af603e47e0404258dcdf46572e422f1f2dca9390f445a23e69"
EXPECTED_DATASET_FILES = 1386

REFERENCE = "eval.N4b.reference_patchcore:ReferencePatchCore"
SUBMISSION = "vrc.defect:DefectDetector"
TRAIN_TIMEOUT_S = 30 * 60          # spec: 30 minutes per category on the RTX 5080
WORKER_TIMEOUT_S = 4 * 3600

SMOKE_CATEGORY = "metal_nut"
SMOKE_SEED = 20261221
SMOKE_CAL = {"good": 5, "defect": 2}     # per stratum, calibration
SMOKE_EVAL = {"good": 10, "defect": 4}   # per stratum, evaluation
SMOKE_MIN_AUROC = 0.9

GATED = ["escape", "false_reject", "auroc", "speed_median", "speed_p99", "cross_check", "calibration_honesty",
         "no_pytorch", "reproducibility"]


# ------------------------------------------------------------------------------------------------ helpers
def is_reference(detector: str) -> bool:
    return detector == REFERENCE


def detector_tag(detector: str) -> str:
    if detector == SUBMISSION:
        return "submission"
    if detector == REFERENCE:
        return "reference"
    return detector.replace(":", "_").replace(".", "_")


def train_command(detector: str, category: str, train_root: Path, out: Path) -> list[str] | None:
    args = ["--category", category, "--data", str(train_root), "--out", str(out), "--seed", "0"]
    if detector == SUBMISSION:
        return [sys.executable, "-m", "vrc.defect_train", *args]
    if detector == REFERENCE:
        return [sys.executable, str(REPO / "eval/N4b/reference_patchcore.py"), *args]
    return None  # self-test detectors: model_dir prepared by eval/N4b/selftest.py


def build_train_only_tree(data: Path, category: str, root: Path) -> Path:
    """<root>/<category>/train/good/<file>: hard links (copies if on another filesystem) of the dataset's train/good
    images, nothing else. No symlinks, so nothing in the tree resolves into the dataset folder (Decision 10)."""
    if root.exists():
        shutil.rmtree(root)
    dst = root / category / "train" / "good"
    dst.mkdir(parents=True)
    for f in C.list_train_good(data, category):
        try:
            os.link(f, dst / f.name)
        except OSError:
            shutil.copy2(f, dst / f.name)
    assert not any(p.is_symlink() for p in root.rglob("*")), "train-only tree must not contain symlinks"
    for p in [root, *root.rglob("*")]:
        assert "test" not in p.relative_to(root.parent).parts, f"train-only tree contains test/: {p}"
    assert "test" not in root.resolve().parts, f"train-only root path contains a 'test' component: {root}"
    return root


def run_training(detector: str, category: str, data: Path, model_dir: Path, scratch: Path, log: Path) -> dict:
    cmd_root = scratch / f"train_only_{category}"
    build_train_only_tree(data, category, cmd_root)
    cmd = train_command(detector, category, cmd_root, model_dir)
    if cmd is None:
        return {"ran": False}
    assert not any("test" in Path(x).parts for x in cmd[2:]), cmd
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO)]))
    t0 = time.time()
    try:
        with open(log, "w") as lf:
            p = subprocess.run(cmd, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT, env=env,
                               timeout=TRAIN_TIMEOUT_S)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    log.write_text(C.public_paths(log.read_text(errors="replace")))   # results/ is public: no home paths
    return {"ran": True, "cmd": C.public_paths(" ".join(cmd)), "returncode": rc, "wall_s": round(time.time() - t0, 1),
            "ok": rc == 0 and model_dir.exists()}


def run_worker(job: dict, scratch: Path, name: str) -> dict:
    jp, op, lp = scratch / f"{name}.job.json", scratch / f"{name}.out.json", scratch / f"{name}.log"
    jp.write_text(json.dumps(job))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO)]))
    t0 = time.time()
    try:
        with open(lp, "w") as lf:
            p = subprocess.run([sys.executable, str(REPO / "eval/N4b/worker.py"), "--job", str(jp), "--out", str(op)],
                               cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=WORKER_TIMEOUT_S)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    if not op.exists():
        return {"errors": [{"stage": "process", "error": f"worker exited {rc} without output; see {lp}"}],
                "wall_s": time.time() - t0}
    r = json.loads(op.read_text())
    r["wall_s"] = time.time() - t0
    r["log"] = str(lp)
    return r


def versions() -> dict:
    v = {"python": platform.python_version()}
    for pkg in ("torch", "torchvision", "anomalib", "tensorrt", "tensorrt-cu12", "tensorrt-cu13", "onnx",
                "onnxruntime", "numpy", "opencv-python", "lightning", "timm"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    req = (REPO / "requirements.txt").read_text().splitlines()
    import re
    v["onnx_opset_pinned"] = next((m.group(1) for ln in req if (m := re.search(r"ONNX opset for export: (\d+)", ln))),
                                  None)
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().split(", ")
        v["gpu"], v["driver"] = q[0], q[1]
        head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        v["cuda_driver_api"] = head.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in head else None
    except Exception as e:  # noqa: BLE001
        v["gpu_error"] = str(e)
    if "torch" in v and "+cu" in v["torch"]:
        cu = v["torch"].split("+cu")[1]
        v["cuda_torch_build"] = f"{cu[:-1]}.{cu[-1]}"
    try:
        v["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                         text=True).stdout.strip()
        v["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "src", "eval"], cwd=REPO,
                                             capture_output=True, text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return v


def rate(num: int, den: int) -> float:
    return num / den if den else float("nan")


# ------------------------------------------------------------------------------------------------ per-category analysis
def analyse(cat: str, items: list[dict], masks: list[np.ndarray], w: dict, rep: dict | None, ref_scores, exempt: bool,
            train: dict, stress: bool) -> dict:
    lab = np.array([it["label"] for it in items])
    out: dict = {"category": cat, "train": train, "checks": {}, "errors": w.get("errors", []),
                 "gated": cat in C.GATED_CATEGORIES,
                 "status": "gated" if cat in C.GATED_CATEGORIES else "reported, not gated (Decision 13)"}
    chk = out["checks"]
    if w.get("errors") or "splits" not in w or len(w["splits"]) != len(masks):
        stage = (w.get("errors") or [{"stage": "?"}])[0].get("stage")
        out["fatal"] = f"detector process failed at stage '{stage}'"
        for g in GATED:
            chk[g] = {"pass": False, "value": None, "note": out["fatal"]}
        if not exempt and "torch_in_sys_modules" in w:
            chk["no_pytorch"] = {"pass": not w["torch_in_sys_modules"], "value": w["torch_in_sys_modules"]}
        return out
    s = np.array(w["scores"])
    out["scores"] = s.tolist()
    esc = fr = n_def = n_good = 0
    per_split, aurocs, ref_aurocs = [], [], []
    honest_ok, rule_ok = True, True
    for k, (m, sp) in enumerate(zip(masks, w["splits"])):
        ev = np.flatnonzero(~m)
        assert list(ev) == sp["eval_idx"]
        p = np.array(sp["preds"])
        y = lab[ev]
        e, f = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 1)).sum())
        esc, fr, n_def, n_good = esc + e, fr + f, n_def + int((y == 1).sum()), n_good + int((y == 0).sum())
        a = C.auroc(s[ev], y)
        aurocs.append(a)
        ra = C.auroc(np.array(ref_scores)[ev], y) if ref_scores is not None else None
        ref_aurocs.append(ra)
        honest_ok &= sp["n_score_changed"] == 0
        rule_ok &= bool(sp["threshold_rule_ok"])
        per_split.append({"split": k, "n_good": int((y == 0).sum()), "n_def": int((y == 1).sum()), "escapes": e,
                          "false_rejects": f, "auroc": a, "ref_auroc": ra, "n_score_changed": sp["n_score_changed"],
                          "threshold_rule_ok": sp["threshold_rule_ok"], "threshold": sp["threshold_inferred"]})
    out["per_split"] = per_split
    out["totals"] = {"escapes": esc, "defective": n_def, "false_rejects": fr, "good": n_good}
    er, frr, ma = rate(esc, n_def), rate(fr, n_good), float(np.mean(aurocs))
    chk["escape"] = {"pass": er <= C.MAX_ESCAPE[cat], "value": er, "detail": f"{esc}/{n_def}",
                     "limit": f"<= {C.MAX_ESCAPE[cat]}"}
    if exempt:
        chk["escape"]["note"] = ("reference's own calibration rule: escapes about 1 in k+1 by construction; reported "
                                 "as the rule's effect, not the detector's (Decision 14)")
    chk["false_reject"] = {"pass": frr <= C.MAX_FALSE_REJECT, "value": frr, "detail": f"{fr}/{n_good}",
                           "limit": f"<= {C.MAX_FALSE_REJECT}"}
    chk["auroc"] = {"pass": ma >= C.MIN_AUROC, "value": ma, "detail": f"min split {min(aurocs):.4f}",
                    "limit": f">= {C.MIN_AUROC}"}
    if "timing_ms" in w:
        t = np.array(w["timing_ms"])
        med, p99 = float(np.median(t)), float(np.percentile(t, 99))
        out["timing"] = {"median_ms": med, "p99_ms": p99, "mean_ms": float(t.mean()), "max_ms": float(t.max()),
                         "n": len(t)}
        note = "PyTorch inference (reference); the 10/20 ms limits are written for TensorRT FP16" if exempt else None
        chk["speed_median"] = {"pass": med <= C.MAX_MEDIAN_MS, "value": med, "limit": f"<= {C.MAX_MEDIAN_MS} ms",
                               "note": note}
        chk["speed_p99"] = {"pass": p99 <= C.MAX_P99_MS, "value": p99, "limit": f"<= {C.MAX_P99_MS} ms", "note": note}
    else:
        chk["speed_median"] = chk["speed_p99"] = {"pass": False, "value": None, "note": "no timing"}
    if ref_scores is None:
        chk["cross_check"] = {"pass": None, "value": None, "note": "not applicable (this is the reference; excluded "
                                                                   "from 'near the thresholds')"}
    else:
        rm = float(np.mean(ref_aurocs))
        chk["cross_check"] = {"pass": ma >= rm - C.CROSS_CHECK_MARGIN, "value": ma, "detail": f"reference {rm:.4f}",
                              "limit": f">= reference - {C.CROSS_CHECK_MARGIN}"}
    chk["calibration_honesty"] = {
        "pass": honest_ok and rule_ok, "value": None,
        "detail": f"scores unchanged in {sum(x['n_score_changed'] == 0 for x in per_split)}/{len(per_split)} splits; "
                  f"one-threshold rule holds in {sum(bool(x['threshold_rule_ok']) for x in per_split)}/{len(per_split)}"}
    if exempt:
        chk["no_pytorch"] = {"pass": None, "value": w.get("torch_in_sys_modules"),
                             "note": "not applicable (reference uses PyTorch inference by spec)"}
    else:
        chk["no_pytorch"] = {"pass": not w.get("torch_in_sys_modules", True), "value": w.get("torch_in_sys_modules"),
                             "detail": ",".join(w.get("torch_like_modules", [])[:3])}
    # reproducibility: fresh process, same model_dir, split 0
    if rep is None or rep.get("errors") or "scores" not in rep or not rep.get("splits"):
        chk["reproducibility"] = {"pass": False, "value": None, "note": "fresh process failed"}
    else:
        rs = np.array(rep["scores"])
        bad = [i for i in range(len(s)) if not C.repro_close(float(s[i]), float(rs[i]))]
        pa, pb = w.get("preds_all_split0"), rep.get("preds_all_split0")
        n_pred_diff = sum(x != y for x, y in zip(pa, pb)) if pa is not None and pb is not None and len(pa) == len(
            pb) else None
        pred_same = n_pred_diff == 0
        chk["reproducibility"] = {"pass": (not bad) and pred_same, "value": float(np.max(np.abs(rs - s))),
                                  "detail": f"all {len(s)} test images: {len(bad)} scores outside tolerance, "
                                            f"{n_pred_diff} predictions differ (threshold from split 0)"}
    out["interface_predict_before_calibrate"] = w.get("predict_before_calibrate")
    out["engine_load_s"] = w.get("load_s")
    out["worst_split"] = {
        "escape": max(per_split, key=lambda x: x["escapes"] / max(1, x["n_def"])),
        "false_reject": max(per_split, key=lambda x: x["false_rejects"] / max(1, x["n_good"])),
        "auroc": min(per_split, key=lambda x: x["auroc"])}
    # ---- stress (reported, not gated) ----
    # good-parts-only threshold: highest good score in the calibration split, applied by the harness to the scores
    e2 = f2 = 0
    for m in masks:
        tg = s[m & (lab == 0)].max()
        ev = ~m
        e2 += int(((lab == 1) & ev & (s <= tg)).sum())
        f2 += int(((lab == 0) & ev & (s > tg)).sum())
    files = [it["file"] for it in items]
    types = [it["defect_type"] for it in items]
    out["best_threshold"] = {f"{lim:.2f}": C.best_threshold(s, lab, masks, lim, files, types)
                             for lim in C.BEST_FR_LIMITS}
    out["stress"] = {"good_only_threshold": {"escape": rate(e2, n_def), "false_reject": rate(f2, n_good),
                                             "detail": f"escapes {e2}/{n_def}, false rejects {f2}/{n_good}"}}
    if stress and "stress" in w:
        sp0 = w["splits"][0]
        ev0 = np.array(sp0["eval_idx"])
        clean_pred = np.array(w["preds_all_split0"])
        ok_rule, t_hat = C.threshold_consistent(s, clean_pred)
        good = lab == 0
        margin = float(t_hat - np.median(s[good])) if t_hat is not None else float("nan")
        out["stress"]["threshold_split0_inferred"] = t_hat
        out["stress"]["clean_split0_all_images"] = {
            "escape": rate(int(((lab == 1) & (clean_pred == 0)).sum()), int((lab == 1).sum())),
            "false_reject": rate(int((good & (clean_pred == 1)).sum()), int(good.sum()))}
        for kind, d in w["stress"].items():
            ps, pp = np.array(d["scores"]), np.array(d["preds"])
            shift = float(np.median(ps[good] - s[good]))
            out["stress"][kind] = {
                "escape": rate(int(((lab == 1) & (pp == 0)).sum()), int((lab == 1).sum())),
                "false_reject": rate(int((good & (pp == 1)).sum()), int(good.sum())),
                "median_good_shift": shift,
                "median_good_shift_over_margin": shift / margin if margin and np.isfinite(margin) else None,
                "median_good_minus_threshold": float(np.median(ps[good]) - t_hat) if t_hat is not None else None}
        out["stress_raw"] = w["stress"]
        oth = {}
        for oc, d in w.get("other_category", {}).items():
            pr = np.array(d["preds"])
            oth[oc] = {"flagged": rate(int(pr.sum()), len(pr)), "detail": f"{int(pr.sum())}/{len(pr)}",
                       "errors": d["errors"]}
        out["stress"]["other_category"] = oth
        del ev0
    return out


# ------------------------------------------------------------------------------------------------ smoke
def smoke_items(items: list[dict]) -> tuple[list[dict], list[int]]:
    rng = np.random.default_rng(SMOKE_SEED)
    sel, cal = [], []
    for t in sorted({it["defect_type"] for it in items}):
        idx = [i for i, it in enumerate(items) if it["defect_type"] == t]
        kc = SMOKE_CAL["good" if t == "good" else "defect"]
        ke = SMOKE_EVAL["good" if t == "good" else "defect"]
        pick = rng.choice(idx, size=kc + ke, replace=False)
        cal += list(range(len(sel), len(sel) + kc))
        sel += [items[i] for i in pick]
    return sel, cal


def run_smoke(a) -> int:
    def say(ok: bool, check: str = "") -> int:
        print("SMOKE: OK" if ok else f"SMOKE: FAIL ({check})")
        return 0 if ok else 1

    data = Path(a.data)
    model_root = Path(a.model_root)
    md = (Path(a.model_dir) if a.model_dir else model_root / detector_tag(a.detector)) / SMOKE_CATEGORY
    model_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="n4b_smoke_", dir=str(model_root)))
    try:
        if not (data / SMOKE_CATEGORY / "test").is_dir():
            return say(False, "dataset not found")
        if not md.exists() or a.retrain:
            md.parent.mkdir(parents=True, exist_ok=True)
            log = md.parent / f"smoke_train_{SMOKE_CATEGORY}.log"
            tr = run_training(a.detector, SMOKE_CATEGORY, data, md, scratch, log)
            if tr.get("ran") and not tr["ok"]:
                return say(False, f"training command; log {log}")
        items, cal = smoke_items(C.list_test(data, SMOKE_CATEGORY))
        job = {"detector": a.detector, "category": SMOKE_CATEGORY, "data": str(data), "model_dir": str(md),
               "items": items, "cal_indices": [cal], "timing": False, "stress": False}
        w = run_worker(job, scratch, "smoke")
        stage = (w.get("errors") or [{}])[0].get("stage")
        if not w.get("engine_loaded"):
            return say(False, "engine loads")
        if "scores" not in w:
            return say(False, f"detector error at {stage}")
        if not w.get("scores_finite"):
            return say(False, "scores are finite")
        if w.get("errors") or not w.get("splits"):
            return say(False, f"detector error at {stage}")
        sp = w["splits"][0]
        if sp["n_score_changed"]:
            return say(False, "score unchanged by calibrate")
        if not sp["threshold_rule_ok"]:
            return say(False, "predict follows the threshold rule")
        lab = np.array([it["label"] for it in items])
        ev = np.array(sp["eval_idx"])
        if not C.auroc(np.array(w["scores"])[ev], lab[ev]) >= SMOKE_MIN_AUROC:
            return say(False, "AUROC >= 0.9")
        if not is_reference(a.detector) and w.get("torch_in_sys_modules", True):
            return say(False, "no torch in the process")
        return say(True)
    finally:
        if not a.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ gate
def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pf(p):
    return "n/a" if p is None else ("PASS" if p else "FAIL")


def write_report(path: Path, res: dict) -> None:
    L = []
    L.append(f"# N4b {'gate' if res['official'] else 'self-test run'}: {res['detector']}")
    L.append("")
    L.append(f"- Run: `{res['run_id']}`  seed **{res['seed']}**  ({'official gate' if res['official'] else 'self-test seed, not an official gate'})")
    L.append(f"- Dataset: `{res['data']}` sha256 (tree) `{res['dataset_sha256']}` over {res['dataset_files']} files"
             f" - {res['dataset_check']}")
    vv = res["versions"]
    L.append(f"- GPU {vv.get('gpu')}, driver {vv.get('driver')}, CUDA (driver API) {vv.get('cuda_driver_api')}, "
             f"torch {vv.get('torch')}, tensorrt {vv.get('tensorrt', vv.get('tensorrt-cu12'))}, "
             f"anomalib {vv.get('anomalib')}, onnx {vv.get('onnx')}, opset {vv.get('onnx_opset_pinned')}")
    L.append(f"- Splits: {C.N_SPLITS} per category, stratified (good its own stratum), "
             f"calibration = round-half-up(30%) per stratum")
    L.append(f"- Wall time: {res['wall_s']:.0f} s")
    L.append("- Images: MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0")
    L.append("- Paths: the home directory is written as `~` and repo paths are relative (results/ is public)")
    L.append("")
    L.append(f"## Verdict: **{res['verdict']}**")
    L.append("")
    L.append(f"Verdict covers {res.get('verdict_scope')}.")
    L.append("")
    cats = list(res["categories"])
    L.append("| Check | Limit | " + " | ".join(
        c if res["categories"][c].get("gated", True) else f"{c} (reported, not gated)" for c in cats) + " |")
    L.append("| --- | --- | " + " | ".join("---" for _ in cats) + " |")
    lim = {"escape": "metal_nut <= 2%, transistor <= 4%", "false_reject": "<= 10%", "auroc": ">= 0.95 (mean)", "speed_median": "<= 10 ms",
           "speed_p99": "<= 20 ms", "cross_check": ">= ref - 0.02", "calibration_honesty": "exact",
           "no_pytorch": "absent", "reproducibility": "1e-6 rel, same preds"}
    for g in GATED:
        row = []
        for c in cats:
            ch = res["categories"][c]["checks"][g]
            v = ch.get("value")
            if g in ("escape", "false_reject") and v is not None:
                vs = f"{100 * v:.2f}% ({ch['detail']})"
            elif g in ("speed_median", "speed_p99") and v is not None:
                vs = f"{v:.2f} ms"
            elif g in ("auroc", "cross_check") and v is not None:
                vs = f"{v:.4f}" + (f" (ref {ch['detail'].split()[-1]})" if g == "cross_check" else "")
            elif g == "reproducibility" and v is not None:
                vs = f"max diff {v:.2e}"
            else:
                vs = ch.get("detail", "") or ""
            row.append(f"{pf(ch['pass'])} {vs}".strip())
        L.append(f"| {g} | {lim[g]} | " + " | ".join(row) + " |")
    L.append("")
    if any("note" in res["categories"][c]["checks"].get("escape", {}) for c in cats):
        L.append("Escape above is the reference's own calibration rule: it escapes about 1 in k+1 by construction, "
                 "so it is reported as the rule's effect, not the detector's (Decision 14). See the best-threshold "
                 "analysis below.")
        L.append("")
    if all("best_threshold" in res["categories"][c] for c in cats):
        L.append("## Best-threshold analysis (reported)")
        L.append("")
        L.append("Per split, the threshold on the evaluation split with the fewest escapes and false rejects within "
                 "the limit (an ideal threshold, not a deployable rule); totals over the 20 splits.")
        L.append("")
        L.append("| False-reject limit | " + " | ".join(f"{c} escape / false reject" for c in cats) + " |")
        L.append("| --- | " + " | ".join("---" for _ in cats) + " |")
        for lk in [f"{x:.2f}" for x in C.BEST_FR_LIMITS]:
            L.append(f"| {float(lk):.0%}{' (gate limit)' if float(lk) == C.MAX_FALSE_REJECT else ''} | " + " | ".join(
                f"{100 * b['escape']:.2f}% ({b['escapes']}/{b['defective']}) / {100 * b['false_reject']:.2f}%"
                for b in (res["categories"][c]["best_threshold"][lk] for c in cats)) + " |")
        L.append("")
        L.append(f"Images that escape at the best threshold ({C.MAX_FALSE_REJECT:.0%} false-reject limit):")
        L.append("")
        L.append("| Category | File | Defect type | Splits escaped in | Splits evaluated in |")
        L.append("| --- | --- | --- | --- | --- |")
        for c in cats:
            for e in res["categories"][c]["best_threshold"][f"{C.MAX_FALSE_REJECT:.2f}"]["escaping_images"]:
                L.append(f"| {c} | {e['file']} | {e['defect_type']} | {e['splits_escaped']} | "
                         f"{e['splits_evaluated']} |")
        L.append("")
    for c in cats:
        r = res["categories"][c]
        L.append(f"## {c}")
        tr = r.get("train", {})
        if tr.get("ran"):
            L.append(f"- Training: {tr.get('wall_s')} s, return code {tr.get('returncode')}")
        if r.get("fatal"):
            L.append(f"- **{r['fatal']}**")
            for e in r.get("errors", [])[:2]:
                L.append(f"  - {e.get('error')}")
            L.append("")
            continue
        t = r["totals"]
        L.append(f"- Evaluation split size (good, defective): {r.get('eval_sizes_per_split')}; spec table "
                 f"{C.EXPECTED_EVAL_SIZES.get(c)}: {'match' if r.get('eval_sizes_match_spec') else 'MISMATCH'}")
        L.append(f"- Totals over 20 splits: escapes {t['escapes']}/{t['defective']}, false rejects "
                 f"{t['false_rejects']}/{t['good']}")
        if "timing" in r:
            tm = r["timing"]
            L.append(f"- score() timing over {tm['n']} calls: median {tm['median_ms']:.2f} ms, p99 {tm['p99_ms']:.2f} "
                     f"ms, mean {tm['mean_ms']:.2f} ms, max {tm['max_ms']:.2f} ms")
        ws = r["worst_split"]
        L.append(f"- Worst split: escapes split {ws['escape']['split']} ({ws['escape']['escapes']}/"
                 f"{ws['escape']['n_def']}); false rejects split {ws['false_reject']['split']} "
                 f"({ws['false_reject']['false_rejects']}/{ws['false_reject']['n_good']}); AUROC split "
                 f"{ws['auroc']['split']} ({ws['auroc']['auroc']:.4f})")
        L.append(f"- predict() before calibrate(): {r.get('interface_predict_before_calibrate')} (interface rule, "
                 "reported)")
        st = r["stress"]
        g = st["good_only_threshold"]
        L.append(f"- Stress, threshold from good parts only: escape {100 * g['escape']:.2f}%, false reject "
                 f"{100 * g['false_reject']:.2f}% ({g['detail']})")
        if "bright+30" in st:
            L.append(f"- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred "
                     f"{fmt(st['threshold_split0_inferred'])}; clean: escape "
                     f"{100 * st['clean_split0_all_images']['escape']:.2f}%, false reject "
                     f"{100 * st['clean_split0_all_images']['false_reject']:.2f}%):")
            L.append("")
            L.append("| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - "
                     "median good) | Median good - threshold |")
            L.append("| --- | --- | --- | --- | --- | --- |")
            for k in ("bright+30", "bright-30", "blur1", "rot+5", "rot-5", "jpeg50"):
                d = st[k]
                L.append(f"| {k} | {100 * d['escape']:.2f}% | {100 * d['false_reject']:.2f}% | "
                         f"{fmt(d['median_good_shift'])} | {fmt(d['median_good_shift_over_margin'], 3)} | "
                         f"{fmt(d['median_good_minus_threshold'])} |")
            L.append("")
            L.append("  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under "
                     "brightness changes ('color'); read the score shift there.")
            oth = st.get("other_category", {})
            L.append("- Stress, another category (other categories' good test images flagged at this threshold): "
                     + "; ".join(f"{oc} {100 * d['flagged']:.1f}% ({d['detail']}, errors {d['errors']})"
                                 for oc, d in oth.items()))
        L.append("")
    path.write_text("\n".join(L) + "\n")


def run_gate(a) -> int:
    t_start = time.time()
    data = Path(a.data)
    official = a.seed is None
    if official and a.categories:
        sys.exit("--categories is for self-tests only")
    cats = a.categories.split(",") if a.categories else list(C.CATEGORIES)
    sha, nfiles = C.dataset_tree_sha256(data)
    if EXPECTED_DATASET_SHA256 is None:
        if official:
            sys.exit("REFUSED: dataset checksum not frozen yet (EXPECTED_DATASET_SHA256 unset); self-test runs only")
        dcheck = "not frozen (self-test)"
    elif sha != EXPECTED_DATASET_SHA256:
        if official or not a.allow_other_dataset:
            sys.exit(f"REFUSED: dataset checksum {sha} != expected {EXPECTED_DATASET_SHA256}")
        dcheck = "MISMATCH (allowed for a harness self-test only; results invalid)"
    else:
        dcheck = "matches SELFTEST.md"
    seed = secrets.randbits(31) if official else int(a.seed)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    out_dir = Path(a.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    model_root = Path(a.model_root)
    model_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"n4b_{run_id}_", dir=str(model_root)))
    exempt = is_reference(a.detector)
    det_root = Path(a.model_dir) if a.model_dir else model_root / detector_tag(a.detector)
    ref_root = model_root / "reference"
    res = {"run_id": run_id, "seed": seed, "official": official, "detector": a.detector, "data": str(data),
           "dataset_sha256": sha, "dataset_files": nfiles, "dataset_check": dcheck, "versions": versions(),
           "gated_categories": list(C.GATED_CATEGORIES),
           "thresholds": {"escape": C.MAX_ESCAPE, "false_reject": C.MAX_FALSE_REJECT, "auroc": C.MIN_AUROC,
                          "median_ms": C.MAX_MEDIAN_MS, "p99_ms": C.MAX_P99_MS, "cross": C.CROSS_CHECK_MARGIN,
                          "status": "frozen (Decisions 13-16)"},
           "categories": {}, "engine_hash": {}}
    (out_dir / "seed.txt").write_text(f"{seed}\n")
    (out_dir / "dataset_checksum.txt").write_text(f"{sha}  tree-sha256 over {nfiles} files ({dcheck})\n")
    rng_seq = np.random.SeedSequence(seed)
    cat_seeds = dict(zip(C.CATEGORIES, rng_seq.spawn(len(C.CATEGORIES))))
    for cat in cats:
        items = C.list_test(data, cat)
        masks = C.make_splits(items, int(cat_seeds[cat].generate_state(1)[0]))
        sizes = {C.eval_sizes(items, m) for m in masks}
        md = det_root / cat
        train = {"ran": False, "note": "existing model_dir reused (--skip-train)"}
        if not a.skip_train:
            train = run_training(a.detector, cat, data, md, scratch, out_dir / f"train_{cat}.log")
            if train.get("ran") and not train["ok"]:
                res["categories"][cat] = {"category": cat, "train": train, "fatal": "training failed",
                                          "gated": cat in C.GATED_CATEGORIES,
                                          "status": "gated" if cat in C.GATED_CATEGORIES else
                                          "reported, not gated (Decision 13)",
                                          "checks": {g: {"pass": False, "value": None, "note": "training failed"}
                                                     for g in GATED}}
                continue
        res["engine_hash"][cat] = C.model_dir_hash(md) if md.exists() else None
        cal_idx = [np.flatnonzero(m).tolist() for m in masks]
        others = {oc: [it["file"] for it in C.list_test(data, oc) if it["label"] == 0]
                  for oc in C.CATEGORIES if oc != cat}
        job = {"detector": a.detector, "category": cat, "data": str(data), "model_dir": str(md), "items": items,
               "cal_indices": cal_idx, "timing": True, "stress": not a.no_stress, "other_good": others}
        w = run_worker(job, scratch, f"{cat}_main")
        rep = run_worker(dict(job, timing=False, stress=False, repro_only=True), scratch, f"{cat}_repro")
        ref_scores = None
        if not exempt:
            rmd = ref_root / cat
            if not rmd.exists():
                run_training(REFERENCE, cat, data, rmd, scratch, out_dir / f"train_reference_{cat}.log")
            rw = run_worker({"detector": REFERENCE, "category": cat, "data": str(data), "model_dir": str(rmd),
                             "items": items, "cal_indices": [], "timing": False, "stress": False}, scratch,
                            f"{cat}_reference")
            ref_scores = rw.get("scores")
            if ref_scores is None:
                print(f"WARNING: reference scoring failed for {cat}: {rw.get('errors')}", file=sys.stderr)
        r = analyse(cat, items, masks, w, rep, ref_scores, exempt, train, not a.no_stress)
        if ref_scores is None and not exempt:
            r["checks"]["cross_check"] = {"pass": False, "value": None, "note": "reference scoring failed (infra)"}
        r["eval_sizes_per_split"] = sorted(sizes)
        r["eval_sizes_match_spec"] = sizes == {C.EXPECTED_EVAL_SIZES[cat]}
        r["worker_wall_s"] = w.get("wall_s")
        res["categories"][cat] = r
        # per-image CSV
        with open(out_dir / "scores.csv", "a", newline="") as f:
            wr = csv.writer(f)
            if f.tell() == 0:
                wr.writerow(["category", "file", "defect_type", "label", "score", "reference_score", "n_eval_splits",
                             "eval_splits", "n_mispredicted"])
            sc = r.get("scores")
            mis = np.zeros(len(items), int)
            for sp in w.get("splits", []):
                for i, p in zip(sp["eval_idx"], sp["preds"]):
                    mis[i] += int(p != items[i]["label"])
            for i, it in enumerate(items):
                evs = [k for k, m in enumerate(masks) if not m[i]]
                wr.writerow([cat, it["file"], it["defect_type"], it["label"],
                             repr(sc[i]) if sc else "", repr(ref_scores[i]) if ref_scores else "",
                             len(evs), ";".join(map(str, evs)), int(mis[i])])
        if r.get("stress_raw"):
            with open(out_dir / "stress_scores.csv", "a", newline="") as f:
                wr = csv.writer(f)
                kinds = list(r["stress_raw"])
                if f.tell() == 0:
                    wr.writerow(["category", "file", "label", *[f"score_{k}" for k in kinds],
                                 *[f"pred_{k}" for k in kinds]])
                for i, it in enumerate(items):
                    wr.writerow([cat, it["file"], it["label"], *[repr(r["stress_raw"][k]["scores"][i]) for k in kinds],
                                 *[r["stress_raw"][k]["preds"][i] for k in kinds]])
            del r["stress_raw"]
        r.pop("scores", None)
    # verdict
    all_pass = True
    for cat in [c for c in cats if c in C.GATED_CATEGORIES]:
        for g in GATED:
            p = res["categories"][cat]["checks"][g]["pass"]
            if p is False:
                all_pass = False
    if set(cats) != set(C.CATEGORIES):
        all_pass = False
    res["verdict"] = "PASS" if all_pass else "FAIL"
    res["verdict_scope"] = "metal_nut and transistor (gated); screw reported, not gated (Decision 13)"
    if exempt:
        res["verdict"] += " (reference; cross-check and no-PyTorch not applicable)"
    if set(cats) != set(C.CATEGORIES):
        res["verdict"] = "INCOMPLETE (not all categories)"
    res["wall_s"] = time.time() - t_start
    (out_dir / "engine_hash.json").write_text(json.dumps(res["engine_hash"], indent=1))
    (out_dir / "versions.json").write_text(json.dumps(res["versions"], indent=1))
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_report(out_dir / "report.md", res)
    C.scrub_dir(out_dir)   # every path in results/: home -> '~', repo root -> relative (specs: repo is public)
    if not a.keep_scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"{res['verdict']}  ->  {out_dir}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, help="module:Class, e.g. vrc.defect:DefectDetector")
    ap.add_argument("--mode", choices=["smoke", "gate"], required=True)
    ap.add_argument("--data", default=str(C.DEFAULT_DATA))
    ap.add_argument("--model-root", default=str(C.DEFAULT_MODEL_ROOT), help="outside the repo")
    ap.add_argument("--model-dir", default=None, help="parent of per-category model dirs (default model-root/<tag>)")
    ap.add_argument("--out", default=str(REPO / "results/N4b"))
    ap.add_argument("--seed", type=int, default=None, help="self-tests only; the gate draws a fresh seed")
    ap.add_argument("--categories", default=None, help="self-tests only")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing model dirs (self-tests)")
    ap.add_argument("--no-stress", action="store_true", help="self-tests only")
    ap.add_argument("--retrain", action="store_true", help="smoke: retrain even if the model dir exists")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--allow-other-dataset", action="store_true", help="harness plumbing tests only (never a gate)")
    a = ap.parse_args()
    if a.mode == "smoke":
        return run_smoke(a)
    if a.seed is None and (a.skip_train or a.no_stress or a.model_dir):
        sys.exit("--skip-train/--no-stress/--model-dir are for self-tests only (give --seed)")
    return run_gate(a)


if __name__ == "__main__":
    sys.exit(main())
