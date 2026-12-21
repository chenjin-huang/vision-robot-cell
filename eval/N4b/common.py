"""N4b shared harness code: dataset, checksum, splits, metrics (specs/N4b.md).

Owner: evaluator. This module must never import torch (it is loaded inside the detector process).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np

# ---- From specs/N4b.md (APPROVED 2026-12-21). Gate thresholds are PROVISIONAL until CJ freezes them (Decision 3). ----
CATEGORIES = ("metal_nut", "screw", "transistor")
RESOLUTION = {"metal_nut": (700, 700), "screw": (1024, 1024), "transistor": (1024, 1024)}
GRAY_ON_DISK = {"metal_nut": False, "screw": True, "transistor": False}
EXPECTED_EVAL_SIZES = {"metal_nut": (15, 64), "screw": (29, 83), "transistor": (42, 28)}  # (good, defective) per split
CAL_FRACTION = 0.30
N_SPLITS = 20

# FROZEN with the amendment of 2026-12-21 (Decisions 13-16).
GATED_CATEGORIES = ("metal_nut", "transistor")   # screw: run and reported with every check, not gated (Decision 13)
MAX_ESCAPE = {"metal_nut": 0.02, "transistor": 0.04, "screw": 0.02}  # screw's value is a reported reference line only
MAX_FALSE_REJECT = 0.10     # good predicted defective, totals over 20 splits
BEST_FR_LIMITS = (0.05, 0.10, 0.20, 0.30)       # best-threshold escape table (spec: for screw; computed for all)
MIN_AUROC = 0.95            # mean over 20 splits
MAX_MEDIAN_MS = 10.0
MAX_P99_MS = 20.0
CROSS_CHECK_MARGIN = 0.02   # mean AUROC >= reference mean AUROC - 0.02
REPRO_REL_TOL = 1e-6        # |a - b| <= 1e-6 * max(1, |a|)

N_WARMUP = 50
N_TIMED = 1000

DEFAULT_DATA = Path(os.path.expanduser("~/data/mvtec_ad"))
DEFAULT_MODEL_ROOT = Path(os.path.expanduser("~/vrc_models/N4b"))

IMG_EXT = (".png",)

# ---- public paths: everything written to results/ goes through public_paths() (the repo is public) ----
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_HOME = os.path.expanduser("~")


def public_paths(text: str) -> str:
    """Repo root -> relative path, home directory -> '~'. Changes only path strings."""
    for root in {_REPO_ROOT, os.path.realpath(_REPO_ROOT)}:
        text = text.replace(root + os.sep, "").replace(root, ".")
    for home in {_HOME, os.path.realpath(_HOME)}:
        if home and home != os.sep:
            text = text.replace(home + os.sep, "~" + os.sep).replace(home, "~")
    return text


def scrub_dir(out_dir: Path) -> None:
    """Apply public_paths() to every text file in a results folder, in place."""
    for p in sorted(Path(out_dir).rglob("*")):
        if p.is_file() and p.suffix in (".md", ".json", ".csv", ".txt", ".log"):
            t = p.read_text(errors="replace")
            s = public_paths(t)
            if s != t:
                p.write_text(s)


# ------------------------------------------------------------------------------------------------ dataset
def list_test(data_root: Path, category: str) -> list[dict]:
    """All official test images of a category: [{file, defect_type, label}] sorted by (defect_type, file)."""
    root = Path(data_root) / category / "test"
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                out.append({"file": f"{category}/test/{d.name}/{f.name}", "defect_type": d.name,
                            "label": 0 if d.name == "good" else 1})
    return out


def list_train_good(data_root: Path, category: str) -> list[Path]:
    root = Path(data_root) / category / "train" / "good"
    return sorted(f for f in root.iterdir() if f.suffix.lower() in IMG_EXT)


def load_rgb(path: Path, category: str | None = None) -> np.ndarray:
    """RGB uint8 (H, W, 3) at the original resolution; grayscale copied into 3 channels (spec, Data)."""
    import cv2  # local import keeps this module light
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.dtype != np.uint8:
        raise ValueError(f"{path}: dtype {img.dtype}, expected uint8")
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.ascontiguousarray(img)
    if category is not None and img.shape[:2] != RESOLUTION[category]:
        raise ValueError(f"{path}: shape {img.shape}, expected {RESOLUTION[category]} (spec table)")
    return img


def dataset_tree_sha256(data_root: Path, categories=CATEGORIES) -> tuple[str, int]:
    """Deterministic hash: for every file under <root>/<category>/ (sorted relative POSIX paths), feed
    'relpath\\0' + sha256(file contents) hex + '\\n' into one sha256. Returns (hex, number of files)."""
    data_root = Path(data_root)
    files = []
    for c in sorted(categories):
        base = data_root / c
        for dirpath, _dirs, names in os.walk(base):
            for n in names:
                p = Path(dirpath) / n
                files.append(p.relative_to(data_root).as_posix())
    files.sort()
    h = hashlib.sha256()
    for rel in files:
        fh = hashlib.sha256()
        with open(data_root / rel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(rel.encode() + b"\0" + fh.hexdigest().encode() + b"\n")
    return h.hexdigest(), len(files)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_dir_hash(model_dir: Path) -> dict:
    """sha256 of engine files (*.engine, *.plan, *.trt) if any, else of every file in model_dir."""
    model_dir = Path(model_dir)
    files = sorted(p for p in model_dir.rglob("*") if p.is_file())
    engines = [p for p in files if p.suffix.lower() in (".engine", ".plan", ".trt")]
    chosen = engines if engines else [p for p in files if p.suffix != ".log"]
    return {"kind": "engine" if engines else "all_files",
            "files": {p.relative_to(model_dir).as_posix(): file_sha256(p) for p in chosen}}


# ------------------------------------------------------------------------------------------------ splits
def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def make_splits(items: list[dict], seed: int, n_splits: int = N_SPLITS) -> list[np.ndarray]:
    """n_splits boolean masks (True = calibration). Stratified by defect type, 'good' its own stratum,
    calibration = round_half_up(0.30 * n) per stratum."""
    types = np.array([it["defect_type"] for it in items])
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(n_splits):
        m = np.zeros(len(items), bool)
        for t in sorted(set(types)):
            idx = np.flatnonzero(types == t)
            k = round_half_up(CAL_FRACTION * len(idx))
            m[rng.choice(idx, size=k, replace=False)] = True
        masks.append(m)
    return masks


def eval_sizes(items: list[dict], mask: np.ndarray) -> tuple[int, int]:
    lab = np.array([it["label"] for it in items])
    ev = ~mask
    return int(((lab == 0) & ev).sum()), int(((lab == 1) & ev).sum())


# ------------------------------------------------------------------------------------------------ metrics
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Image-level ROC AUC (Mann-Whitney, ties count 1/2). labels: 1 = defective (positive)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def repro_close(a: float, b: float) -> bool:
    return abs(a - b) <= REPRO_REL_TOL * max(1.0, abs(a))


def threshold_consistent(scores: np.ndarray, preds: np.ndarray) -> tuple[bool, float | None]:
    """True if one threshold t exists with pred == (score > t): max(score | pred 0) < min(score | pred 1).
    Returns (ok, t_inferred) with t_inferred = max score predicted good (or -inf/inf at the edges)."""
    s = np.asarray(scores, float)
    p = np.asarray(preds).astype(int)
    if not np.all((p == 0) | (p == 1)):
        return False, None
    lo = s[p == 0].max() if (p == 0).any() else -math.inf
    hi = s[p == 1].min() if (p == 1).any() else math.inf
    return bool(lo < hi), float(lo if (p == 0).any() else hi - 1.0 if math.isfinite(hi) else 0.0)


def best_threshold(scores, labels, masks, fr_limit: float = MAX_FALSE_REJECT, files=None, types=None) -> dict:
    """Best-threshold analysis (spec; Decision 14). Per split, on the evaluation images only: the threshold with the
    fewest escapes whose false-reject rate is within fr_limit (the lowest t with #(good > t) <= floor(fr_limit *
    n_good)), and among those the fewest false rejects (t raised to just below the next defective score); predict 1
    iff score > t. An oracle that shows what the scores could reach; not a deployable rule.
    Returns totals and, if files are given, the images that escape (with splits escaped in / evaluated in)."""
    s = np.asarray(scores, float)
    lab = np.asarray(labels).astype(int)
    esc = nd = fr = ng = 0
    n_esc = np.zeros(len(s), int)
    n_ev = np.zeros(len(s), int)
    for m in masks:
        ev = ~np.asarray(m)
        g = np.sort(s[ev & (lab == 0)])
        k = int(math.floor(fr_limit * len(g) + 1e-9))
        t = g[len(g) - 1 - k]                       # lowest threshold within the limit: fewest escapes
        above = s[ev & (lab == 1) & (s > t)]
        if above.size:                              # tie-break: same escapes, fewest false rejects
            t = max(t, float(np.nextafter(above.min(), -np.inf)))
        else:
            t = max(t, float(s[ev].max()))
        e_mask = (lab == 1) & ev & (s <= t)
        esc += int(e_mask.sum())
        nd += int(((lab == 1) & ev).sum())
        fr += int(((lab == 0) & ev & (s > t)).sum())
        ng += int(((lab == 0) & ev).sum())
        n_esc += e_mask
        n_ev += ev
    out = {"fr_limit": fr_limit, "escape": esc / nd, "false_reject": fr / ng, "escapes": esc, "defective": nd,
           "false_rejects": fr, "good": ng}
    if files is not None:
        out["escaping_images"] = [{"file": files[i], "defect_type": types[i], "splits_escaped": int(n_esc[i]),
                                   "splits_evaluated": int(n_ev[i])}
                                  for i in np.argsort(-n_esc, kind="stable") if n_esc[i] > 0]
    return out
