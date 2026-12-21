"""N4b-5a: export data for one post chart (illustration only, not gate data). N4b is closed as FAIL.

Reads the two N4b gate runs (read-only) and writes posts/N4b/media/n4b_chart_data.json:
  - per image (gated categories metal_nut, transistor): file, label, defect_type, score_loop1, score_loop2
  - per loop, per split: the detector's rule threshold as an interval INFERRED FROM PREDICTIONS
    (lower = per_split 'threshold' in results.json = highest eval score predicted good, as the gate recorded it;
     upper = lowest eval score above it = lowest eval score predicted defective, since the one-threshold rule held
     in 20/20 splits); the per-split escapes / false rejects re-derived from it are checked against results.json
  - per loop, per split: the best threshold at the 10% false-reject limit (common.best_threshold), as an interval
    (highest eval score let through, next eval score up)
  - per loop and category: totals copied from report.md (not recomputed)
  - checks: best-threshold totals re-derived from this export == report.md, both loops, both categories

Splits are regenerated with common.make_splits from the run's seed exactly as evaluate.py does, and compared with
the eval_splits column of scores.csv. No dataset access is needed.

Usage:  python eval/N4b/export_chart_data.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.N4b import common as C  # noqa: E402

RUNS = {"loop1": "20261221T074047Z_seed189134749", "loop2": "20261221T075211Z_seed359849570"}
CATS = ("metal_nut", "transistor")
OUT = REPO / "posts" / "N4b" / "media" / "n4b_chart_data.json"
FR = C.MAX_FALSE_REJECT
CREDIT = "MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0"


def read_scores(run_dir: Path, cat: str) -> list[dict]:
    with open(run_dir / "scores.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] == cat]
    return rows


def masks_for(seed: int, cat: str, items: list[dict]) -> list[np.ndarray]:
    rng_seq = np.random.SeedSequence(seed)
    cat_seeds = dict(zip(C.CATEGORIES, rng_seq.spawn(len(C.CATEGORIES))))
    return C.make_splits(items, int(cat_seeds[cat].generate_state(1)[0]))


def best_t(s: np.ndarray, lab: np.ndarray, ev: np.ndarray, fr_limit: float) -> float:
    """Same per-split threshold as common.best_threshold (copied logic; totals are cross-checked against it)."""
    g = np.sort(s[ev & (lab == 0)])
    k = int(math.floor(fr_limit * len(g) + 1e-9))
    t = g[len(g) - 1 - k]
    above = s[ev & (lab == 1) & (s > t)]
    if above.size:
        t = max(t, float(np.nextafter(above.min(), -np.inf)))
    else:
        t = max(t, float(s[ev].max()))
    return float(t)


def parse_report(path: Path) -> dict:
    txt = path.read_text()
    out = {}
    pct = r"([\d.]+%) \((\d+)/(\d+)\)"
    for line in txt.splitlines():
        if line.startswith("| escape |") or line.startswith("| false_reject |"):
            key = "escape" if line.startswith("| escape |") else "false_reject"
            cells = [c.strip() for c in line.strip("|").split("|")]
            # columns: check, limit, metal_nut, screw, transistor
            for cat, cell in (("metal_nut", cells[2]), ("transistor", cells[4])):
                m = re.search(r"(PASS|FAIL) " + pct, cell)
                out.setdefault(cat, {})[key] = {"verdict": m.group(1), "rate": m.group(2),
                                                 "count": int(m.group(3)), "of": int(m.group(4)),
                                                 "source_cell": cell}
        if line.startswith("| 10% (gate limit) |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            for cat, cell in (("metal_nut", cells[1]), ("transistor", cells[3])):
                m = re.fullmatch(pct + r" / ([\d.]+%)", cell)
                out.setdefault(cat, {})["best_threshold_10pct"] = {
                    "escape_rate": m.group(1), "escapes": int(m.group(2)), "defective": int(m.group(3)),
                    "false_reject_rate": m.group(4), "source_cell": cell}
    # per-category sections: "## metal_nut" style headers followed by the good-only stress line
    sec = None
    for line in txt.splitlines():
        h = re.match(r"^#+ .*?\b(metal_nut|screw|transistor)\b", line)
        if h:
            sec = h.group(1)
        if sec in CATS and line.startswith("- Stress, threshold from good parts only:"):
            out[sec]["stress_good_only_threshold"] = line[2:].strip()
    return out


def interval_stats(vals: list) -> dict:
    lo = [v["lower"] for v in vals if v["lower"] is not None]
    up = [v["upper"] for v in vals if v["upper"] is not None]
    return {"lower_min": min(lo) if lo else None, "lower_max": max(lo) if lo else None,
            "upper_min": min(up) if up else None, "upper_max": max(up) if up else None,
            "n_upper_missing": sum(v["upper"] is None for v in vals)}


def main() -> None:
    checks = []
    data = {"images": {}, "max_abs_score_diff_loop1_vs_loop2": {}, "loops": {}}
    per_loop_scores = {}
    for loop, rid in RUNS.items():
        run_dir = REPO / "results" / "N4b" / rid
        res = json.loads((run_dir / "results.json").read_text())
        seed = int(res["seed"])
        assert int((run_dir / "seed.txt").read_text().strip()) == seed
        rep = parse_report(run_dir / "report.md")
        ld = {"run_id": rid, "seed": seed, "verdict": res["verdict"], "categories": {}}
        for cat in CATS:
            rows = read_scores(run_dir, cat)
            items = [{"file": r["file"], "defect_type": r["defect_type"], "label": int(r["label"])} for r in rows]
            assert items == sorted(items, key=lambda it: (it["defect_type"], it["file"])), "row order != list_test"
            s = np.array([float(r["score"]) for r in rows])
            lab = np.array([it["label"] for it in items])
            masks = masks_for(seed, cat, items)
            # splits regenerated from the seed must equal scores.csv's eval_splits column
            for i, r in enumerate(rows):
                ev_k = [k for k, m in enumerate(masks) if not m[i]]
                assert ev_k == [int(x) for x in r["eval_splits"].split(";") if x != ""], (loop, cat, r["file"])
            per_loop_scores.setdefault(cat, {})[loop] = (items, s)
            ps = res["categories"][cat]["per_split"]
            rule, best = [], []
            n_rule_above_best = 0
            mism = 0
            for k, m in enumerate(masks):
                ev = ~m
                se = s[ev]
                lo = float(ps[k]["threshold"])
                assert ps[k]["threshold_rule_ok"]
                up_c = se[se > lo]
                up = float(up_c.min()) if up_c.size else None
                pred = (s > lo)
                e = int(((lab == 1) & ev & ~pred).sum())
                f = int(((lab == 0) & ev & pred).sum())
                ok = (e == ps[k]["escapes"] and f == ps[k]["false_rejects"])
                mism += not ok
                rule.append({"split": k, "lower": lo, "upper": up, "escapes": e, "false_rejects": f,
                             "n_good": int(((lab == 0) & ev).sum()), "n_def": int(((lab == 1) & ev).sum()),
                             "matches_results_json": ok})
                t = best_t(s, lab, ev, FR)
                let = se[se <= t]
                nxt = se[se > t]
                b_lo = float(let.max()) if let.size else None
                b_up = float(nxt.min()) if nxt.size else None
                be = int(((lab == 1) & ev & (s <= t)).sum())
                bf = int(((lab == 0) & ev & (s > t)).sum())
                best.append({"split": k, "lower": b_lo, "upper": b_up, "escapes": be, "false_rejects": bf})
                if b_lo is not None and lo > b_lo:
                    n_rule_above_best += 1
            # cross-checks
            ref_bt = res["categories"][cat]["best_threshold"][f"{FR:.2f}"]
            lib = C.best_threshold(s, lab, masks, FR)
            be_tot = sum(b["escapes"] for b in best)
            bf_tot = sum(b["false_rejects"] for b in best)
            nd = sum(r_["n_def"] for r_ in rule)
            ng = sum(r_["n_good"] for r_ in rule)
            rb = rep[cat]["best_threshold_10pct"]
            ok_report = (be_tot == rb["escapes"] and nd == rb["defective"]
                         and f"{100 * be_tot / nd:.2f}%" == rb["escape_rate"]
                         and f"{100 * bf_tot / ng:.2f}%" == rb["false_reject_rate"])
            ok_json = (be_tot == ref_bt["escapes"] and bf_tot == ref_bt["false_rejects"]
                       and nd == ref_bt["defective"] and ng == ref_bt["good"])
            ok_lib = (be_tot == lib["escapes"] and bf_tot == lib["false_rejects"])
            re_tot = sum(r_["escapes"] for r_ in rule)
            rf_tot = sum(r_["false_rejects"] for r_ in rule)
            ok_rule = (mism == 0 and re_tot == rep[cat]["escape"]["count"]
                       and rf_tot == rep[cat]["false_reject"]["count"])
            checks.append({"loop": loop, "category": cat,
                           "best_threshold_10pct_rederived": {"escapes": be_tot, "defective": nd,
                                                              "false_rejects": bf_tot, "good": ng,
                                                              "escape_rate": f"{100 * be_tot / nd:.2f}%",
                                                              "false_reject_rate": f"{100 * bf_tot / ng:.2f}%"},
                           "best_threshold_matches_report_md": ok_report,
                           "best_threshold_matches_results_json": ok_json,
                           "best_threshold_matches_common_best_threshold": ok_lib,
                           "rule_threshold_rederived": {"escapes": re_tot, "false_rejects": rf_tot,
                                                        "splits_mismatching_results_json": mism},
                           "rule_threshold_matches_report_md_and_results_json": ok_rule,
                           "splits_regenerated_match_scores_csv": True})
            ld["categories"][cat] = {
                "report_md_totals": rep[cat],
                "rule_threshold_per_split": rule,
                "rule_threshold_range": interval_stats(rule),
                "best_threshold_10pct_per_split": best,
                "best_threshold_10pct_range": interval_stats(best),
                "n_splits_rule_threshold_above_best_threshold": n_rule_above_best,
                "n_splits_rule_threshold_below_best_threshold": sum(
                    1 for r_, b in zip(rule, best) if b["lower"] is not None and r_["lower"] < b["lower"]),
                "n_splits_rule_threshold_same_as_best_threshold": sum(
                    1 for r_, b in zip(rule, best) if b["lower"] is not None and r_["lower"] == b["lower"]),
                "rule_vs_best_definition": ("compared by the lower bounds (both are evaluation-image scores): rule "
                                            "above best = the rule lets through every image the best threshold "
                                            "lets through and more; same = identical decisions on that split"),
            }
        data["loops"][loop] = ld

    for cat in CATS:
        (it1, s1), (it2, s2) = per_loop_scores[cat]["loop1"], per_loop_scores[cat]["loop2"]
        assert it1 == it2
        data["max_abs_score_diff_loop1_vs_loop2"][cat] = float(np.max(np.abs(s1 - s2)))
        data["images"][cat] = [{"file": a["file"], "label": a["label"], "defect_type": a["defect_type"],
                                "score_loop1": float(x), "score_loop2": float(y)}
                               for a, x, y in zip(it1, s1, s2)]

    all_ok = all(c["best_threshold_matches_report_md"] and c["best_threshold_matches_results_json"]
                 and c["best_threshold_matches_common_best_threshold"]
                 and c["rule_threshold_matches_report_md_and_results_json"] for c in checks)
    out = {
        "title": "N4b post chart data (illustration only, not gate data; N4b closed as FAIL after 2 loops)",
        "source_runs": {k: f"results/N4b/{v}" for k, v in RUNS.items()},
        "credit": CREDIT,
        "note": ("Scores are copied from scores.csv of each gate run; report_md_totals are copied from report.md. "
                 "Rule thresholds are inferred intervals: the detector's internal threshold is not saved, so it is "
                 "inferred from its predictions on each split's evaluation images (lower = highest eval score "
                 "predicted good, upper = lowest eval score predicted defective); the true threshold lies in "
                 "[lower, upper). Best thresholds (10% false-reject limit, common.best_threshold, an oracle on the "
                 "evaluation split, not a deployable rule) are given as the interval between the highest eval score "
                 "let through and the next eval score up. The engine was rebuilt for loop 2, so the per-image "
                 "scores differ slightly between loops. Gated categories only (metal_nut, transistor)."),
        "rule_threshold_label": "inferred from predictions",
        "best_threshold_label": "best threshold at 10% false-reject limit (oracle on the evaluation split)",
        "score_rule": "predicted defective iff score > threshold",
        "categories": list(CATS),
        "score_diff_note": ("max |score_loop1 - score_loop2| per gated category; metal_nut scores are identical in "
                            "both runs although the engine file hash differs; the larger difference (about 0.13) is "
                            "in screw, which is not gated and not exported"),
        "n_splits": C.N_SPLITS,
        "false_reject_limit": FR,
        "escape_limits": {c: C.MAX_ESCAPE[c] for c in CATS},
        "checks": {"all_pass": all_ok, "per_loop_category": checks},
        **data,
    }
    txt = json.dumps(out, indent=1)
    assert "/home" not in txt
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(txt + "\n")
    print(f"wrote {OUT.relative_to(REPO)}; checks all_pass={all_ok}")
    for loop in RUNS:
        for cat in CATS:
            c = data["loops"][loop]["categories"][cat]
            print(loop, cat, "rule", c["rule_threshold_range"], "best", c["best_threshold_10pct_range"],
                  "rule>best", c["n_splits_rule_threshold_above_best_threshold"],
                  "rule<best", c["n_splits_rule_threshold_below_best_threshold"])
    print("max diff", data["max_abs_score_diff_loop1_vs_loop2"])
    for c in checks:
        print(c["loop"], c["category"], c["best_threshold_10pct_rederived"], c["best_threshold_matches_report_md"],
              c["rule_threshold_rederived"])
    if not all_ok:
        sys.exit("CHECK FAILED")


if __name__ == "__main__":
    main()
