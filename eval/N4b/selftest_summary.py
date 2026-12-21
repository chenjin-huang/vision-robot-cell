#!/usr/bin/env python3
"""Summarise N4b self-test runs into Markdown tables (owner: evaluator). Reads only the files the gate wrote.

    python eval/N4b/selftest_summary.py ~/vrc_models/N4b/selftest_results

Threshold-rule analysis (CJ, 2026-12-21: say whether escape fails only because of the reference's rule):
per split, the 'best threshold at the false-reject limit' is chosen on that split's own evaluation images
(an oracle, not a deployable rule): the lowest threshold whose false-reject rate is <= 10%. Its escape totals show
what the scores could give at the limit. If the oracle escape is <= 2% while the rule's is > 2%, the escape failure
comes from the rule; if the oracle also exceeds 2%, the scores themselves do not separate well enough.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.N4b import common as C  # noqa: E402

NEAR = ["escape", "false_reject", "auroc", "calibration_honesty", "reproducibility"]  # CJ: near = detection only


def splits_for(seed: int, cat: str, items):
    seqs = dict(zip(C.CATEGORIES, np.random.SeedSequence(seed).spawn(len(C.CATEGORIES))))
    return C.make_splits(items, int(seqs[cat].generate_state(1)[0]))


def oracle(run: Path, cat: str, seed: int):
    rows = [r for r in csv.DictReader(open(run / "scores.csv")) if r["category"] == cat]
    items = [{"file": r["file"], "defect_type": r["defect_type"], "label": int(r["label"])} for r in rows]
    assert [it["file"] for it in items] == [it["file"] for it in C.list_test(C.DEFAULT_DATA, cat)]
    s = np.array([float(r["score"]) for r in rows])
    lab = np.array([it["label"] for it in items])
    esc = nd = 0
    for m in splits_for(seed, cat, items):
        ev = ~m
        g = np.sort(s[ev & (lab == 0)])
        k = int(np.floor(C.MAX_FALSE_REJECT * len(g)))      # allowed false rejects in this split
        t = g[len(g) - 1 - k]                                # predict 1 iff score > t
        esc += int(((lab == 1) & ev & (s <= t)).sum())
        nd += int(((lab == 1) & ev).sum())
    return esc / nd, f"{esc}/{nd}"


def main() -> int:
    root = Path(sys.argv[1]).expanduser()
    ref_runs = sorted((root / "reference").iterdir())
    print("## Reference runs\n")
    for run in ref_runs:
        r = json.loads((run / "results.json").read_text())
        print(f"### seed {r['seed']} (`{run.name}`, wall {r['wall_s']:.0f} s)\n")
        print("| Check | metal_nut | screw | transistor |\n| --- | --- | --- | --- |")
        cats = list(r["categories"])

        def cell(c, g):
            ch = r["categories"][c]["checks"][g]
            v = ch.get("value")
            pf = "n/a" if ch["pass"] is None else ("PASS" if ch["pass"] else "FAIL")
            if g in ("escape", "false_reject"):
                return f"{pf} {100 * v:.2f}% ({ch['detail']})"
            if g == "auroc":
                return f"{pf} {v:.4f} (worst split {ch['detail'].split()[-1]})"
            if g.startswith("speed"):
                return f"{pf} {v:.2f} ms"
            if g == "reproducibility":
                return f"{pf} max diff {v:.1e}; {ch['detail']}"
            if g == "calibration_honesty":
                return f"{pf} {ch['detail']}"
            return pf
        for g in C.__dict__.get("GATED_ORDER", ["escape", "false_reject", "auroc", "speed_median", "speed_p99",
                                               "cross_check", "calibration_honesty", "no_pytorch",
                                               "reproducibility"]):
            print(f"| {g} | " + " | ".join(cell(c, g) for c in cats) + " |")
        orc = {c: oracle(run, c, r["seed"]) for c in cats}
        print("| (analysis) escape at best threshold with false reject <= 10%, chosen on the evaluation split | "
              + " | ".join(f"{100 * orc[c][0]:.2f}% ({orc[c][1]})" for c in cats) + " |")
        near = {c: all(r["categories"][c]["checks"][g]["pass"] is not False for g in NEAR) for c in cats}
        print("| near (detection checks only) | " + " | ".join("yes" if near[c] else "no" for c in cats) + " |")
        print()
        for c in cats:
            cr = r["categories"][c]
            st = cr["stress"]
            ws = cr["worst_split"]
            print(f"- {c}: sizes {cr['eval_sizes_per_split']} match spec: {cr['eval_sizes_match_spec']}; "
                  f"timing mean {cr['timing']['mean_ms']:.2f} max {cr['timing']['max_ms']:.2f} ms; worst split "
                  f"escapes {ws['escape']['escapes']}/{ws['escape']['n_def']}, false rejects "
                  f"{ws['false_reject']['false_rejects']}/{ws['false_reject']['n_good']}; good-only threshold: escape "
                  f"{100 * st['good_only_threshold']['escape']:.2f}% false reject "
                  f"{100 * st['good_only_threshold']['false_reject']:.2f}%; predict before calibrate: "
                  f"{cr['interface_predict_before_calibrate']}; train {cr['train'].get('wall_s', '-')} s")
            if "bright+30" in st:
                print("  - stress: " + "; ".join(
                    f"{k} esc {100 * st[k]['escape']:.1f}% fr {100 * st[k]['false_reject']:.1f}% "
                    f"shift/margin {st[k]['median_good_shift_over_margin']:.2f}"
                    for k in ("bright+30", "bright-30", "blur1", "rot+5", "rot-5", "jpeg50"))
                    + "; other category flagged: " + ", ".join(
                    f"{oc} {d['detail']}" for oc, d in st["other_category"].items()))
        print()
    for sub, title in (("broken", "reference's scores replayed"), ("broken_separable", "separable scores")):
        bdir = root / sub
        if not bdir.exists():
            continue
        print(f"## Control and broken detectors ({title})\n")
        print("| Detector | Verdict | Failing checks (metal_nut / screw / transistor) | Escape | False reject | AUROC |")
        print("| --- | --- | --- | --- | --- | --- |")
        for run in sorted(bdir.iterdir()):
            r = json.loads((run / "results.json").read_text())
            crs = list(r["categories"].values())
            fails = [",".join(g for g, ch in cr["checks"].items() if ch["pass"] is False) or "none" for cr in crs]
            v = lambda g: " / ".join(f"{cr['checks'][g]['value']:.3f}" for cr in crs)  # noqa: E731
            print(f"| {r['detector'].split(':')[1]} | {r['verdict']} | " + " / ".join(fails)
                  + f" | {v('escape')} | {v('false_reject')} | {v('auroc')} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
