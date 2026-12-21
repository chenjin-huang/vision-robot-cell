#!/usr/bin/env python3
"""N4b harness self-test driver (owner: evaluator). Output goes outside the repo, not to results/.

1. Reference (eval/N4b/reference_patchcore.py) through the full gate on seeds 1, 2, 3 (trained once, seed 0).
2. A torch-free control that replays the reference's scores, and five broken detectors (eval/N4b/broken_detectors.py),
   through the gate on seed 1 without the stress set.
3. A one-line summary per run; SELFTEST.md is written from the results.json files.

    python eval/N4b/selftest.py [--seeds 1,2,3] [--out ~/vrc_models/N4b/selftest_results]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from eval.N4b import common as C  # noqa: E402
from eval.N4b.broken_detectors import image_key  # noqa: E402

BROKEN = ["CachedReference", "RandomScore", "AllGood", "CalibIgnoresLabels", "CalibChangesScore", "ImportsTorch"]


def gate(detector: str, seed: int, out: Path, extra: list[str]) -> Path:
    cmd = [sys.executable, str(REPO / "eval/N4b/evaluate.py"), "--detector", detector, "--mode", "gate",
           "--seed", str(seed), "--out", str(out), *extra]
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(p.stdout.strip(), p.stderr.strip()[-2000:], flush=True)
    line = [ln for ln in p.stdout.splitlines() if "->" in ln][-1]
    return Path(line.split("->")[1].strip())


def summary(run: Path) -> str:
    r = json.loads((run / "results.json").read_text())
    rows = [f"{run.name}: {r['verdict']}  wall {r['wall_s']:.0f}s"]
    for c, cr in r["categories"].items():
        fails = [g for g, ch in cr["checks"].items() if ch["pass"] is False]
        ch = cr["checks"]
        v = lambda g: ch[g].get("value")  # noqa: E731
        rows.append(f"  {c}: esc {v('escape')} fr {v('false_reject')} auroc {v('auroc')} med {v('speed_median')} "
                    f"p99 {v('speed_p99')} FAILS {fails}")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--out", default=str(C.DEFAULT_MODEL_ROOT / "selftest_results"))
    ap.add_argument("--data", default=str(C.DEFAULT_DATA))
    ap.add_argument("--model-root", default=str(C.DEFAULT_MODEL_ROOT))
    ap.add_argument("--only", choices=["reference", "broken", "separable", "all"], default="all")
    ap.add_argument("--extra", default="", help="extra args for evaluate.py, space separated")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = ["--data", a.data, "--model-root", a.model_root] + (a.extra.split() if a.extra else [])
    runs = []
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.only in ("reference", "all"):
        for i, s in enumerate(seeds):
            runs.append(gate("eval.N4b.reference_patchcore:ReferencePatchCore", s, out / "reference",
                             extra + ([] if i == 0 else ["--skip-train"])))
            print(summary(runs[-1]), flush=True)
    if a.only in ("broken", "all"):
        ref_run = runs[0] if runs else sorted((out / "reference").iterdir())[0]
        cache_root = Path(a.model_root) / "selftest_cached"
        import csv
        by_cat: dict = {}
        with open(ref_run / "scores.csv") as f:
            for row in csv.DictReader(f):
                by_cat.setdefault(row["category"], {})[row["file"]] = float(row["score"])
        data = Path(a.data)
        for cat, d in by_cat.items():
            cache = {}
            for fpath, sc in d.items():
                cache[image_key(C.load_rgb(data / fpath, cat))] = sc
            (cache_root / cat).mkdir(parents=True, exist_ok=True)
            (cache_root / cat / "ref_scores.json").write_text(json.dumps(cache))
        for b in BROKEN:
            r = gate(f"eval.N4b.broken_detectors:{b}", seeds[0], out / "broken",
                     extra + ["--skip-train", "--no-stress", "--model-dir", str(cache_root)])
            print(summary(r), flush=True)
    if a.only in ("separable", "all"):
        # Same detectors on a perfectly separable score cache (label + uniform noise in [0, 0.5)), so the control
        # passes every check and each broken detector's failure is not mixed with the reference's own failures.
        import numpy as np
        sep_root = Path(a.model_root) / "selftest_cached_separable"
        data = Path(a.data)
        rng = np.random.default_rng(0)
        for cat in C.CATEGORIES:
            cache = {image_key(C.load_rgb(data / it["file"], cat)): float(it["label"] + 0.5 * rng.random())
                     for it in C.list_test(data, cat)}
            (sep_root / cat).mkdir(parents=True, exist_ok=True)
            (sep_root / cat / "ref_scores.json").write_text(json.dumps(cache))
            (sep_root / cat / "rule.txt").write_text("midpoint\n")
        for b in BROKEN:
            r = gate(f"eval.N4b.broken_detectors:{b}", seeds[0], out / "broken_separable",
                     extra + ["--skip-train", "--no-stress", "--model-dir", str(sep_root)])
            print(summary(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
