"""Render the N4b post chart: score distributions vs. thresholds, two sizes.

Input (only): posts/N4b/media/n4b_chart_data.json (evaluator's export).
Outputs: posts/N4b/media/n4b_threshold_chart.png          (1208 px wide)
         posts/N4b/media/n4b_threshold_chart_vertical.png (1080 x 1920)

Every number drawn comes from the JSON. Dots use score_loop2; threshold ticks sit
at each split's interval lower bound ("highest score let through").
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "posts" / "N4b" / "media"
DATA = MEDIA / "n4b_chart_data.json"

FONT_FILES = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
for f in FONT_FILES:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK TC"

TEXT = "#191919"
TEXT2 = "#666666"
GOOD = "#257de0"
DEF = "#f47230"
GRID = "#e6e6e6"
TICK_COLS = {"best": "#191919", "loop1": "#7a7a7a", "loop2": "#4a4a4a"}
DPI = 100
PX = 72.0 / DPI  # points per pixel

TITLE = "The scores separate. The threshold didn't land."
SUBTITLE = "分數分得開，門檻卻沒落在對的地方。"


def pct(x):
    return f"{x * 100:g}%"


def load():
    d = json.loads(DATA.read_text())
    return d


def panel_rows(d, cat):
    """Return dots and tick positions for one category."""
    imgs = d["images"][cat]
    good = np.array([i["score_loop2"] for i in imgs if i["label"] == 0])
    bad = np.array([i["score_loop2"] for i in imgs if i["label"] == 1])
    L = d["loops"]
    ticks = {
        "best": [s["lower"] for s in L["loop2"]["categories"][cat]["best_threshold_10pct_per_split"]],
        "loop1": [s["lower"] for s in L["loop1"]["categories"][cat]["rule_threshold_per_split"]],
        "loop2": [s["lower"] for s in L["loop2"]["categories"][cat]["rule_threshold_per_split"]],
    }
    return good, bad, ticks


def table_rows(d, cat):
    L = d["loops"]
    rows = []
    for key, name in (("loop1", "Loop 1 rule"), ("loop2", "Loop 2 rule")):
        t = L[key]["categories"][cat]["report_md_totals"]
        rows.append((name, t["escape"]["rate"], t["escape"]["verdict"] == "FAIL",
                     t["false_reject"]["rate"], t["false_reject"]["verdict"] == "FAIL"))
    b = L["loop2"]["categories"][cat]["report_md_totals"]["best_threshold_10pct"]
    rows.append(("Best threshold", b["escape_rate"], False, b["false_reject_rate"], False))
    return rows


def draw_panel(ax, d, cat, s):
    """s: style dict with font sizes and layout switches."""
    good, bad, ticks = panel_rows(d, cat)
    rng = np.random.default_rng(4)  # fixed jitter seed
    Y = s["rows"]
    lo = min(good.min(), bad.min(), *(min(v) for v in ticks.values()))
    hi = max(good.max(), bad.max(), *(max(v) for v in ticks.values()))
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(s["ylim"])

    ms = s["marker_px"] * PX
    ring = 2 * PX
    for vals, y, col in ((good, Y["good"], GOOD), (bad, Y["def"], DEF)):
        jit = rng.uniform(-s["jitter"], s["jitter"], len(vals))
        ax.scatter(vals, y + jit, s=ms ** 2, c=col, edgecolors="white",
                   linewidths=ring, zorder=3)
    # One tick per split. Splits whose ticks would land on the same pixel column
    # (same or nearly same score) are stacked upward instead of drawn on top of each other.
    tol = s["stack_tol_px"] * (ax.get_xlim()[1] - ax.get_xlim()[0]) / s["axes_w_px"]
    u = s["tick_unit"]
    for key in ("best", "loop1", "loop2"):
        y = Y[key]
        placed = []
        for x in sorted(ticks[key]):
            level = sum(1 for p in placed if abs(p - x) < tol)
            placed.append(x)
            y0 = y + level * u
            ax.vlines(x, y0, y0 + 0.72 * u, colors=TICK_COLS[key],
                      linewidth=2.5 * PX, zorder=2)
        ax.axhline(y - 0.02, color=GRID, linewidth=1 * PX, zorder=1)

    n_good, n_bad = len(good), len(bad)
    labels = {
        "good": (f"Good (n={n_good})", GOOD),
        "def": (f"Defective (n={n_bad})", DEF),
        "best": ("Best threshold (ideal,\npicked on the answers)", TEXT),
        "loop1": ("Loop 1 rule *", TEXT),
        "loop2": ("Loop 2 rule *", TEXT),
    }
    if s["inline_labels"]:
        ax.set_yticks([])
        x0 = ax.get_xlim()[0]
        for k, (txt, col) in labels.items():
            txt = txt.replace("\n", " ")
            ax.text(x0, Y[k] + s["label_dy"][k], txt, color=col, fontsize=s["fs_row"],
                    ha="left", va="bottom", fontweight="bold" if k in ("good", "def") else "normal")
    else:
        ks = list(labels)
        ax.set_yticks([Y[k] + s["ylab_off"].get(k, 0) for k in ks])
        ax.set_yticklabels([labels[k][0] for k in ks], fontsize=s["fs_row"])
        for t, k in zip(ax.get_yticklabels(), ks):
            t.set_color(labels[k][1])
            if k in ("good", "def"):
                t.set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=8)

    ax.grid(axis="x", color=GRID, linewidth=1 * PX, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.spines["bottom"].set_linewidth(1 * PX)
    ax.tick_params(axis="x", colors=TEXT2, labelsize=s["fs_tick"], length=3, width=1 * PX)
    ax.set_xlabel("anomaly score (higher = more anomalous)", color=TEXT2, fontsize=s["fs_tick"],
                  labelpad=4)
    ax.set_title(cat, loc="left", color=TEXT, fontsize=s["fs_panel"], fontweight="bold", pad=s["title_pad"])


def draw_table(fig, d, cat, x, y, s):
    """Text table of escape / false reject. (x, y) = top-left in figure fraction."""
    esc_lim = d["escape_limits"][cat]
    fr_lim = d["false_reject_limit"]
    fs = s["fs_table"]
    lh = s["table_lh"]
    cx = s["table_cols"]
    fig.text(x, y, f"Limits: escape \u2264 {pct(esc_lim)}, false reject \u2264 {pct(fr_lim)}",
             fontsize=fs, color=TEXT2, va="top", ha="left")
    y -= lh
    fig.text(x + cx[1], y, "escape", fontsize=fs, color=TEXT2, va="top", ha="right")
    fig.text(x + cx[2], y, "false reject", fontsize=fs, color=TEXT2, va="top", ha="right")
    for name, esc, esc_fail, fr, fr_fail in table_rows(d, cat):
        y -= lh
        fig.text(x, y, name, fontsize=fs, color=TEXT, va="top", ha="left")
        fig.text(x + cx[1], y, esc, fontsize=fs, color=TEXT, va="top", ha="right",
                 fontweight="bold" if esc_fail else "normal")
        if esc_fail:
            fig.text(x + cx[1] + s["fail_dx"], y, "FAIL", fontsize=fs * 0.8, color="#b3261e",
                     va="top", ha="left", fontweight="bold")
        fig.text(x + cx[2], y, fr, fontsize=fs, color=TEXT, va="top", ha="right",
                 fontweight="bold" if fr_fail else "normal")
        if fr_fail:
            fig.text(x + cx[2] + s["fail_dx"], y, "FAIL", fontsize=fs * 0.8, color="#b3261e",
                     va="top", ha="left", fontweight="bold")


def footer_lines(d):
    diff = d["max_abs_score_diff_loop1_vs_loop2"]
    L = d["loops"]
    diff_txt = []
    for cat in d["categories"]:
        v = diff[cat]
        diff_txt.append(f"identical on {cat}" if v == 0 else f"within {v:.3f} on {cat}")
    return [
        "Dots: one per test image, loop 2 scores; vertical jitter only for visibility. "
        f"Loop 1 scores are {' and '.join(diff_txt)}.",
        f"Ticks: one per split ({d['n_splits']}), at the highest score let through; ticks at the same score are stacked. "
        f"* Rule thresholds {d['rule_threshold_label']}. Best threshold at the "
        f"{pct(d['false_reject_limit'])} false-reject limit, on loop 2's splits.",
        f"Data: N4b gate runs {L['loop1']['run_id']} (loop 1), {L['loop2']['run_id']} (loop 2).",
        f"Images: {d['credit']}.",
    ]


def render_wide(d, out):
    W, H = 1208, 800
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    left, right = 200 / W, 845 / W
    s = dict(rows={"good": 4.55, "def": 3.65, "best": 2.3, "loop1": 1.35, "loop2": 0.4},
             ylim=(0.3, 4.85), jitter=0.22, marker_px=9, inline_labels=False,
             tick_unit=0.075, stack_tol_px=3, axes_w_px=(right - left) * W,
             ylab_off={"best": 0.3, "loop1": 0.3, "loop2": 0.3},
             fs_row=10, fs_tick=9, fs_panel=13, title_pad=4, fs_table=10.5,
             table_lh=22 / H, table_cols=[0, 0.150, 0.265], fail_dx=0.005)
    fig.text(24 / W, 1 - 20 / H, TITLE, fontsize=19, fontweight="bold", color=TEXT, va="top")
    fig.text(24 / W, 1 - 54 / H, SUBTITLE, fontsize=14, color=TEXT2, va="top")

    panel_h = 265 / H
    tops = [1 - 105 / H, 1 - 425 / H]
    for cat, top in zip(d["categories"], tops):
        ax = fig.add_axes([left, top - panel_h, right - left, panel_h])
        draw_panel(ax, d, cat, s)
        draw_table(fig, d, cat, 868 / W, top - 30 / H, s)

    y = 66 / H
    for i, line in enumerate(footer_lines(d)):
        fig.text(24 / W, y - i * 15 / H, line, fontsize=8, color=TEXT2, va="top")
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)


def render_vertical(d, out):
    W, H = 1080, 1920
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    left, right = 300 / W, 1 - 40 / W
    s = dict(rows={"good": 4.75, "def": 3.75, "best": 2.25, "loop1": 1.25, "loop2": 0.25},
             ylim=(0.1, 5.05), jitter=0.2, marker_px=12, inline_labels=False,
             tick_unit=0.07, stack_tol_px=4, axes_w_px=(right - left) * W,
             ylab_off={"best": 0.35, "loop1": 0.35, "loop2": 0.35},
             fs_row=15, fs_tick=14, fs_panel=22, title_pad=8, fs_table=18,
             table_lh=32 / H, table_cols=[0, 0.50, 0.80], fail_dx=0.012)
    fig.text(54 / W, 1 - 32 / H, "The scores separate.", fontsize=34, fontweight="bold",
             color=TEXT, va="top")
    fig.text(54 / W, 1 - 87 / H, "The threshold didn't land.", fontsize=34, fontweight="bold",
             color=TEXT, va="top")
    fig.text(54 / W, 1 - 152 / H, SUBTITLE, fontsize=26, color=TEXT2, va="top")

    panel_h = 445 / H
    tops = [1 - 262 / H, 1 - 1000 / H]
    for cat, top in zip(d["categories"], tops):
        ax = fig.add_axes([left, top - panel_h, right - left, panel_h])
        draw_panel(ax, d, cat, s)
        ax.set_title("", loc="left")  # replace the panel title with one at the page margin
        ax.set_title(cat, x=-(left - 54 / W) / (right - left), ha="left", color=TEXT,
                     fontsize=s["fs_panel"], fontweight="bold", pad=s["title_pad"])
        draw_table(fig, d, cat, 54 / W, top - panel_h - 66 / H, s)

    import textwrap
    y = 200 / H
    k = 0
    for line in footer_lines(d):
        for part in textwrap.wrap(line, 92):
            fig.text(54 / W, y - k * 21 / H, part, fontsize=12, color=TEXT2, va="top")
            k += 1
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    d = load()
    MEDIA.mkdir(parents=True, exist_ok=True)
    render_wide(d, MEDIA / "n4b_threshold_chart.png")
    render_vertical(d, MEDIA / "n4b_threshold_chart_vertical.png")


if __name__ == "__main__":
    main()
