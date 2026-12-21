#!/usr/bin/env python3
"""Summarise N4b self-test runs into Markdown tables (owner: evaluator). Reads only the files the gate wrote.

    python eval/N4b/selftest_summary.py ~/vrc_models/N4b/selftest_results

Runs made before the amendment (Decisions 13-16) are RE-SCORED from their saved results.json and scores.csv under the
frozen rules: per-category escape limits, verdict over metal_nut and transistor only (screw reported, not gated), and
the best-threshold analysis (common.best_threshold, the same function the gate uses), with splits regenerated from the
saved seed exactly as evaluate.py makes them.

"Near" (amended spec): on at least 2 of 3 seeds, for every gated category, the reference passes AUROC, calibration
honesty and reproducibility, and its best-threshold escape and false-reject rates (10% false-reject limit) are within
the limits. Speed is reported, not counted.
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

ORDER = ["escape", "false_reject", "auroc", "speed_median", "speed_p99", "cross_check", "calibration_honesty",
         "no_pytorch", "reproducibility"]


def splits_for(seed: int, cat: str, items):
    seqs = dict(zip(C.CATEGORIES, np.random.SeedSequence(seed).spawn(len(C.CATEGORIES))))
    return C.make_splits(items, int(seqs[cat].generate_state(1)[0]))


def rejudge(cat: str, cr: dict) -> dict:
    """pass/fail per check under the frozen rules (only the escape limit changed per category)."""
    out = {g: ch["pass"] for g, ch in cr["checks"].items()}
    v = cr["checks"]["escape"].get("value")
    if v is not None:
        out["escape"] = v <= C.MAX_ESCAPE[cat]
    return out


def best(run: Path, cat: str, seed: int) -> dict:
    rows = [r for r in csv.DictReader(open(run / "scores.csv")) if r["category"] == cat]
    items = [{"file": r["file"], "defect_type": r["defect_type"], "label": int(r["label"])} for r in rows]
    assert [it["file"] for it in items] == [it["file"] for it in C.list_test(C.DEFAULT_DATA, cat)]
    s = np.array([float(r["score"]) for r in rows])
    lab = np.array([it["label"] for it in items])
    masks = splits_for(seed, cat, items)
    # consistency with the saved run: regenerated evaluation splits must match the saved per-image split lists
    for i, r in enumerate(rows):
        assert r["eval_splits"] == ";".join(str(k) for k, m in enumerate(masks) if not m[i]), (cat, r["file"])
    return {f"{lim:.2f}": C.best_threshold(s, lab, masks, lim, [it["file"] for it in items],
                                           [it["defect_type"] for it in items]) for lim in C.BEST_FR_LIMITS}


def pct(x):
    return f"{100 * x:.2f}%"


def main() -> int:
    root = Path(sys.argv[1]).expanduser()
    ref_runs = sorted((root / "reference").iterdir())
    near_by_seed, screw_tab, escapes = {}, {}, {}
    print("## Reference runs (re-scored under Decisions 13-16)\n")
    for run in ref_runs:
        r = json.loads((run / "results.json").read_text())
        seed = r["seed"]
        cats = list(r["categories"])
        bt = {c: best(run, c, seed) for c in cats}
        rj = {c: rejudge(c, r["categories"][c]) for c in cats}
        print(f"### seed {seed} (`{run.name}`, wall {r['wall_s']:.0f} s)\n")
        print("| Check | metal_nut (gated) | screw (reported, not gated) | transistor (gated) |\n| --- | --- | --- | --- |")

        def cell(c, g):
            ch = r["categories"][c]["checks"][g]
            v = ch.get("value")
            p = rj[c][g]
            pf = "n/a" if p is None else ("PASS" if p else "FAIL")
            if g == "escape":
                return f"{pf} {pct(v)} ({ch['detail']}; limit {pct(C.MAX_ESCAPE[c])}{'' if c in C.GATED_CATEGORIES else ', not gated'}) - own rule's effect"
            if g == "false_reject":
                return f"{pf} {pct(v)} ({ch['detail']})"
            if g == "auroc":
                return f"{pf} {v:.4f} (worst split {ch['detail'].split()[-1]})"
            if g.startswith("speed"):
                return f"{v:.2f} ms (reported; PyTorch FP32)"
            if g == "reproducibility":
                return f"{pf} max diff {v:.1e}; {ch['detail']}"
            if g == "calibration_honesty":
                return f"{pf} {ch['detail']}"
            return pf
        for g in ORDER:
            print(f"| {g} | " + " | ".join(cell(c, g) for c in cats) + " |")
        b10 = {c: bt[c]["0.10"] for c in cats}
        print("| **best threshold, 10% false-reject limit: escape** | " + " | ".join(
            f"**{pct(b10[c]['escape'])}** ({b10[c]['escapes']}/{b10[c]['defective']}; limit {pct(C.MAX_ESCAPE[c])})"
            for c in cats) + " |")
        print("| **best threshold: false reject** | " + " | ".join(
            f"**{pct(b10[c]['false_reject'])}** ({b10[c]['false_rejects']}/{b10[c]['good']})" for c in cats) + " |")
        near = {}
        for c in C.GATED_CATEGORIES:
            near[c] = (rj[c]["auroc"] and rj[c]["calibration_honesty"] and rj[c]["reproducibility"]
                       and b10[c]["escape"] <= C.MAX_ESCAPE[c] and b10[c]["false_reject"] <= C.MAX_FALSE_REJECT)
        near_by_seed[seed] = all(near.values())
        print("| near (gated categories) | " + " | ".join(
            ("yes" if near[c] else "no") if c in near else "not gated" for c in cats) + " |")
        print()
        screw_tab[seed] = {k: bt["screw"][k] for k in bt["screw"]}
        for c in cats:
            escapes.setdefault(c, {})[seed] = b10[c]["escaping_images"]
        for c in cats:
            cr = r["categories"][c]
            st = cr["stress"]
            ws = cr["worst_split"]
            print(f"- {c}: sizes {cr['eval_sizes_per_split']} match spec: {cr['eval_sizes_match_spec']}; "
                  f"timing mean {cr['timing']['mean_ms']:.2f} max {cr['timing']['max_ms']:.2f} ms; own-rule worst split "
                  f"escapes {ws['escape']['escapes']}/{ws['escape']['n_def']}, false rejects "
                  f"{ws['false_reject']['false_rejects']}/{ws['false_reject']['n_good']}; good-only threshold: escape "
                  f"{pct(st['good_only_threshold']['escape'])} false reject "
                  f"{pct(st['good_only_threshold']['false_reject'])}; predict before calibrate: "
                  f"{cr['interface_predict_before_calibrate']}; train {cr['train'].get('wall_s', '-')} s")
            if "bright+30" in st:
                print("  - stress: " + "; ".join(
                    f"{k} esc {100 * st[k]['escape']:.1f}% fr {100 * st[k]['false_reject']:.1f}% "
                    f"shift/margin {st[k]['median_good_shift_over_margin']:.2f}"
                    for k in ("bright+30", "bright-30", "blur1", "rot+5", "rot-5", "jpeg50"))
                    + "; other category flagged: " + ", ".join(
                    f"{oc} {d['detail']}" for oc, d in st["other_category"].items()))
        print()
    seeds = sorted(near_by_seed)
    n_near = sum(near_by_seed.values())
    print("## Near the thresholds (amended definition)\n")
    print("| Seed | " + " | ".join(str(s) for s in seeds) + " |\n| --- | " + " | ".join("---" for _ in seeds) + " |")
    print("| Near (metal_nut and transistor) | " + " | ".join("yes" if near_by_seed[s] else "no" for s in seeds) + " |")
    print(f"\n**Near on {n_near} of {len(seeds)} seeds: {'NEAR' if n_near >= 2 else 'NOT NEAR'}.**\n")
    print("## Screw: best-threshold escape at false-reject limits\n")
    print("| False-reject limit | " + " | ".join(f"seed {s}" for s in seeds) + " | mean over seeds |")
    print("| --- | " + " | ".join("---" for _ in seeds) + " | --- |")
    for k in [f"{x:.2f}" for x in C.BEST_FR_LIMITS]:
        vals = [screw_tab[s][k]["escape"] for s in seeds]
        print(f"| {float(k):.0%} | " + " | ".join(
            f"{pct(screw_tab[s][k]['escape'])} (false reject {pct(screw_tab[s][k]['false_reject'])})" for s in seeds)
            + f" | {pct(float(np.mean(vals)))} |")
    print()
    print("## Images that escape at the best threshold (10% false-reject limit)\n")
    print("| Category | Seed | File | Defect type | Splits escaped in | Splits evaluated in |")
    print("| --- | --- | --- | --- | --- | --- |")
    for c in ("metal_nut", "transistor"):
        for s in seeds:
            for e in escapes[c][s]:
                print(f"| {c} | {s} | {e['file']} | {e['defect_type']} | {e['splits_escaped']} | "
                      f"{e['splits_evaluated']} |")
    sc = {}
    for s in seeds:
        for e in escapes["screw"][s]:
            sc.setdefault((e["file"], e["defect_type"]), []).append((s, e["splits_escaped"], e["splits_evaluated"]))
    print(f"\nScrew (reported): {len(sc)} distinct images escape on at least one seed; by defect type: " + ", ".join(
        f"{t} {n}" for t, n in sorted({t: sum(1 for (_, tt) in sc if tt == t) for (_, t) in sc}.items())) + ".")
    print("The 10 screw images escaping in the most splits (summed over seeds):\n")
    print("| File | Defect type | Splits escaped in (seed 1 / 2 / 3) | Splits evaluated in (seed 1 / 2 / 3) |")
    print("| --- | --- | --- | --- |")
    top = sorted(sc.items(), key=lambda kv: -sum(x[1] for x in kv[1]))[:10]
    for (f, t), v in top:
        d = {x[0]: x for x in v}
        print(f"| {f} | {t} | " + " / ".join(str(d[s][1]) if s in d else "0" for s in seeds) + " | "
              + " / ".join(str(d[s][2]) if s in d else "-" for s in seeds) + " |")
    print()
    for sub, title in (("broken", "reference's scores replayed"), ("broken_separable", "separable scores")):
        bdir = root / sub
        if not bdir.exists():
            continue
        print(f"## Control and broken detectors ({title}), gated categories, frozen rules\n")
        print("| Detector | Verdict (metal_nut + transistor) | Failing checks metal_nut / transistor | Escape | "
              "False reject | AUROC | screw failing checks (reported) |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for run in sorted(bdir.iterdir()):
            r = json.loads((run / "results.json").read_text())
            crs = r["categories"]
            rj = {c: rejudge(c, crs[c]) for c in crs}
            fails = {c: [g for g in ORDER if rj[c][g] is False] for c in crs}
            verdict = "FAIL" if any(fails[c] for c in C.GATED_CATEGORIES) else "PASS"
            v = lambda g: " / ".join(f"{crs[c]['checks'][g]['value']:.3f}" for c in C.GATED_CATEGORIES)  # noqa: E731
            print(f"| {r['detector'].split(':')[1]} | {verdict} | "
                  + " / ".join(",".join(fails[c]) or "none" for c in C.GATED_CATEGORIES)
                  + f" | {v('escape')} | {v('false_reject')} | {v('auroc')} | {','.join(fails['screw']) or 'none'} |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
