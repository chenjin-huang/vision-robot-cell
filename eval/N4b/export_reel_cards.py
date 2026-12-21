"""N4b-6a: export per-image data for the N4b Reel video (illustration only, not gate data). N4b is closed as FAIL.

Reads loop 2's gate run (read-only), results/N4b/20261221T075211Z_seed359849570/ (scores.csv, results.json,
failure_report.md), and writes posts/N4b/media/n4b_reel_cards.json with seven cards in a fixed order.
No images are copied: cards hold file paths relative to the dataset root.
Defective cards also carry `mask` (the dataset's ground-truth mask, path relative to dataset_root) and its
sha256; good cards have mask null. The dataset is read only to verify each mask exists, matches its image's size,
and to hash it. The mask is the dataset's annotation, not the detector's output.

Per card: file, truth, defect_type, loop 2 score, Y = n_eval_splits, X = splits where loop 2's rule flagged the image
defective (good: X = n_mispredicted; defective: X = Y - n_mispredicted), and a majority verdict.
X is re-derived independently from results.json's per-split rule thresholds (predicted defective iff
score > threshold, the inferred lower bound as in export_chart_data.py) and must match.

Usage:  python eval/N4b/export_reel_cards.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RUN_ID = "20261221T075211Z_seed359849570"
RUN = REPO / "results" / "N4b" / RUN_ID
OUT = REPO / "posts" / "N4b" / "media" / "n4b_reel_cards.json"
DATASET_ROOT = Path("~/data/mvtec_ad").expanduser()
MASK_NOTE = "mask = the dataset's ground-truth annotation, not the detector's output"
EXPECTED_MASKS = {"metal_nut/ground_truth/flip/020_mask.png", "metal_nut/ground_truth/color/004_mask.png",
                  "transistor/ground_truth/cut_lead/000_mask.png", "transistor/ground_truth/misplaced/002_mask.png"}
CREDIT = "MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0"
FIXED = {"metal_nut": "metal_nut/test/color/004.png", "transistor_good": "transistor/test/good/014.png",
         "transistor_def": "transistor/test/misplaced/002.png"}
EXPECTED_FAILURE_REPORT = {"metal_nut/test/color/004.png": (16, 17), "transistor/test/misplaced/002.png": (17, 17)}

TYPICAL_GOOD_RULE = ("Typical good part: the good test image of the category whose loop 2 score is the median of the "
                     "category's good-image scores; with an even count, the lower of the two middle images; ties "
                     "broken by file name (images sorted by (score, file), index (n-1)//2).")
CLEAR_CAUGHT_RULE = ("Clearly caught defective: among the category's defective test images that loop 2's rule flagged "
                     "defective in every split they were evaluated in (X = Y, n_mispredicted = 0), the one whose "
                     "score is the median of that group; with an even count, the lower of the two middle images; "
                     "ties broken by file name (sorted by (score, file), index (n-1)//2).")
VERDICT_RULE = ("Majority outcome over the Y splits the image was evaluated in. Good: 'passed' if X < Y/2, "
                "'false reject' if X > Y/2. Defective: 'caught' if X > Y/2, 'escaped' if X < Y/2. "
                "'mixed' if X = Y/2 exactly.")


def verdict(label: int, x: int, y: int) -> str:
    if 2 * x == y:
        return "mixed"
    if label == 0:
        return "passed" if 2 * x < y else "false reject"
    return "caught" if 2 * x > y else "escaped"


def mask_info(file: str, label: int) -> dict:
    """Ground-truth mask for a defective image: path, sha256, foreground pixel count; checks size match."""
    if label == 0:
        return {"mask": None}
    cat, test, dtype, name = file.split("/")
    assert test == "test" and name.endswith(".png"), file
    rel = f"{cat}/ground_truth/{dtype}/{name[:-4]}_mask.png"
    mp, ip = DATASET_ROOT / rel, DATASET_ROOT / file
    assert mp.is_file(), rel
    data = mp.read_bytes()
    with Image.open(mp) as m, Image.open(ip) as im:
        assert m.size == im.size, (rel, m.size, im.size)
        arr = np.asarray(m.convert("L"))
        size = m.size
    return {"mask": rel, "mask_sha256": hashlib.sha256(data).hexdigest(),
            "_fg_px": int((arr > 0).sum()), "_size": size}


def median_pick(rows: list[dict]) -> tuple[dict, int]:
    srt = sorted(rows, key=lambda r: (r["score"], r["file"]))
    return srt[(len(srt) - 1) // 2], len(srt)


def main() -> None:
    res = json.loads((RUN / "results.json").read_text())
    assert str(res["run_id"]) == RUN_ID, res["run_id"]
    with open(RUN / "scores.csv", newline="") as f:
        raw = list(csv.DictReader(f))
    rows = {}
    for r in raw:
        lab, y, mis = int(r["label"]), int(r["n_eval_splits"]), int(r["n_mispredicted"])
        x = mis if lab == 0 else y - mis
        splits = [int(k) for k in r["eval_splits"].split(";") if k != ""]
        assert len(splits) == y
        rows[r["file"]] = {"category": r["category"], "file": r["file"], "label": lab,
                           "defect_type": r["defect_type"], "score": float(r["score"]),
                           "eval_splits": splits, "n_mispredicted": mis, "X": x, "Y": y}

    # independent re-derivation of X from per-split rule thresholds in results.json
    def x_from_thresholds(r: dict) -> int:
        ps = res["categories"][r["category"]]["per_split"]
        return sum(1 for k in r["eval_splits"] if r["score"] > float(ps[k]["threshold"]))

    selection = {}
    picks = {}
    for cat in ("metal_nut", "transistor"):
        good = [r for r in rows.values() if r["category"] == cat and r["label"] == 0]
        g, ng = median_pick(good)
        clear = [r for r in rows.values() if r["category"] == cat and r["label"] == 1 and r["X"] == r["Y"]]
        d, nd = median_pick(clear)
        n_def = sum(1 for r in rows.values() if r["category"] == cat and r["label"] == 1)
        picks[cat] = (g, d)
        selection[cat] = {
            "typical_good": {"file": g["file"], "score": g["score"], "group_size": ng,
                             "median_index_0based": (ng - 1) // 2,
                             "group_score_min": min(r["score"] for r in good),
                             "group_score_max": max(r["score"] for r in good)},
            "clearly_caught_defective": {"file": d["file"], "score": d["score"], "group_size": nd,
                                         "n_defective_total": n_def, "median_index_0based": (nd - 1) // 2,
                                         "group_score_min": min(r["score"] for r in clear),
                                         "group_score_max": max(r["score"] for r in clear)},
        }

    order = [("typical good metal_nut", picks["metal_nut"][0]),
             ("clearly caught defective metal_nut", picks["metal_nut"][1]),
             ("fixed: metal_nut color/004", rows[FIXED["metal_nut"]]),
             ("typical good transistor", picks["transistor"][0]),
             ("fixed: transistor good/014", rows[FIXED["transistor_good"]]),
             ("clearly caught defective transistor", picks["transistor"][1]),
             ("fixed: transistor misplaced/002", rows[FIXED["transistor_def"]])]
    cards = []
    mism = []
    for i, (role, r) in enumerate(order, 1):
        xt = x_from_thresholds(r)
        if xt != r["X"]:
            mism.append(r["file"])
        cards.append({"card": i, "role": role, "category": r["category"], "file": r["file"],
                      "truth": "good" if r["label"] == 0 else "defective", "defect_type": r["defect_type"],
                      "score": r["score"], "X_flagged_defective": r["X"], "Y_eval_splits": r["Y"],
                      "n_mispredicted": r["n_mispredicted"], "verdict": verdict(r["label"], r["X"], r["Y"]),
                      "card_text_rule_line": f"loop 2 rule: flagged in {r['X']} of {r['Y']} splits"})
        cards[-1].update(mask_info(r["file"], r["label"]))
    mask_stats = {c["mask"]: (c.pop("_fg_px"), c.pop("_size")) for c in cards if c["mask"] is not None}
    assert set(mask_stats) == EXPECTED_MASKS, sorted(mask_stats)

    xcheck = []
    for f_, (esc, y) in EXPECTED_FAILURE_REPORT.items():
        r = rows[f_]
        ok = (r["n_mispredicted"] == esc and r["Y"] == y and r["X"] == y - esc)
        xcheck.append({"file": f_, "failure_report_escaped_of_evaluated": f"{esc} / {y}",
                       "export_X_of_Y": f"{r['X']} / {r['Y']}", "match": ok})
    fr_txt = (RUN / "failure_report.md").read_text()
    fr_ok = "| color/004.png | 16 / 17 |" in fr_txt and "| misplaced/002.png | 17 / 17 |" in fr_txt

    all_ok = not mism and all(c["match"] for c in xcheck) and fr_ok
    out = {
        "title": "N4b Reel cards (illustration only, not gate data; N4b closed as FAIL after 2 loops)",
        "source_run": f"results/N4b/{RUN_ID}",
        "run_id": RUN_ID,
        "loop": 2,
        "credit": CREDIT,
        "dataset_root": "~/data/mvtec_ad",
        "file_paths_note": "file is relative to dataset_root; no images are stored in the repo",
        "mask_note": MASK_NOTE,
        "note": ("Everything here is copied or derived from results/N4b/" + RUN_ID + "/: score, defect_type, "
                 "label, n_eval_splits and n_mispredicted are copied from scores.csv; X, verdict and the selections "
                 "are derived from them. X is re-derived from results.json per-split thresholds as a check."),
        "score_rule": "loop 2's rule: predicted defective iff score > the detector's threshold on that split",
        "X_definition": ("X = number of the Y evaluation splits in which loop 2's rule flagged the image defective; "
                         "good: X = n_mispredicted; defective: X = Y - n_mispredicted"),
        "Y_definition": "Y = n_eval_splits, the number of the 20 splits whose evaluation part contained the image",
        "selection_rules": {"typical_good": TYPICAL_GOOD_RULE, "clearly_caught_defective": CLEAR_CAUGHT_RULE},
        "verdict_rule": VERDICT_RULE,
        "selection": selection,
        "cards": cards,
        "checks": {"all_pass": all_ok,
                   "X_rederived_from_results_json_thresholds_mismatches": mism,
                   "failure_report_cross_check": xcheck,
                   "failure_report_table_rows_found": fr_ok},
    }
    txt = json.dumps(out, indent=1)
    assert "/home" not in txt
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(txt + "\n")
    print(f"wrote {OUT.relative_to(REPO)}; checks all_pass={all_ok}")
    for c in cards:
        print(c["card"], c["file"], c["truth"], c["defect_type"], f"{c['score']:.4f}",
              f"{c['X_flagged_defective']}/{c['Y_eval_splits']}", c["verdict"])
    print(json.dumps(selection, indent=1))
    print(json.dumps(xcheck))
    for m_, (fg, sz) in mask_stats.items():
        print(f"mask {m_}: size {sz[0]}x{sz[1]} (matches image), foreground px {fg}")
    if not all_ok:
        sys.exit("CHECK FAILED")


if __name__ == "__main__":
    main()
