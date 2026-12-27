"""The README figures. Every line and dot is a recorded TabPFN-4 prediction. Uses no tokens.

    python scripts/story.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.stats import rankdata

from beat_the_clock.analysis import load
from beat_the_clock.check import agreement
from beat_the_clock.score import losses, paired_gain, summary
from beat_the_clock.tasks import CONTROLS, PILOT, ROOT

OUT = ROOT / "outputs" / "figures"
INK, SOFT, FAULT, FINE, OK, THINK = "#17211e", "#5b6b64", "#dc3c3d", "#c3d3cb", "#1f7a5a", "#f47230"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 15, "text.color": INK,
                     "axes.edgecolor": "#9c9c9c", "xtick.color": SOFT, "ytick.color": INK, "axes.labelcolor": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False})
MONO = {"family": ["Menlo", "DejaVu Sans Mono"]}
PART = {"rig_accumulator": "Accumulator", "rig_valve": "Valve"}


def strip(ax, y, p):
    """Every item is one line, sorted from 'model says fine' to 'model says faulty'."""
    order = np.lexsort((np.random.default_rng(0).random(len(p)), p))
    rgb = np.array([matplotlib.colors.to_rgb(FINE), matplotlib.colors.to_rgb(FAULT)])[y[order]]
    ax.imshow(rgb[None], aspect="auto", interpolation="nearest", extent=(0, 1, 0, 1))
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, facecolor="white")
    plt.close(fig)


def key(fig, x, y):
    for dx, c, text in ((0, FINE, "healthy"), (0.105, FAULT, "faulty")):
        fig.patches.append(plt.Rectangle((x + dx, y), 0.014, 0.032, color=c, transform=fig.transFigure))
        fig.text(x + dx + 0.02, y + 0.016, text, va="center", fontsize=14)


def flip(t, r):
    fig = plt.figure(figsize=(12, 6.3))
    fig.text(0.03, 0.925, "One extra argument turned Thinking upside down", fontsize=27, weight="bold")
    fig.text(0.03, 0.865, f"{len(t.y_stream)} real machine cycles, one line each, sorted by the model", fontsize=16, color=SOFT)
    key(fig, 0.795, 0.857)
    fig.text(0.30, 0.775, "Model says: fine", fontsize=14, color=SOFT)
    fig.text(0.84, 0.775, "Model says: faulty", fontsize=14, color=SOFT, ha="right")
    fig.add_artist(FancyArrowPatch((0.44, 0.784), (0.69, 0.784), transform=fig.transFigure, arrowstyle="->",
                                   mutation_scale=16, color="#9c9c9c", lw=1.5))
    rows = [("off", "Standard", None, 0.575), ("think", "Thinking", None, 0.345),
            ("think_context", "Thinking", '+ group_col="setting"', 0.06)]
    for arm, name, extra, y0 in rows:
        ax = fig.add_axes((0.30, y0, 0.54, 0.17))
        strip(ax, t.y_stream, r[arm].p)
        bad = extra is not None
        fig.text(0.03, y0 + (0.105 if bad else 0.085), name, fontsize=20, weight="bold", va="center")
        if bad:
            fig.text(0.03, y0 + 0.05, extra, fontsize=14, color=FAULT, va="center", **MONO)
        fig.text(0.86, y0 + 0.105, "Backwards" if bad else "Correct", fontsize=19, weight="bold", va="center",
                 color=FAULT if bad else OK)
        fig.text(0.86, y0 + 0.05, f"AUC {summary(t.y_stream, r[arm].p)['auc']:.2f}", fontsize=15, va="center", color=SOFT)
    fig.add_artist(plt.Line2D((0.03, 0.97), (0.288, 0.288), color="#dfe5e2", lw=1.5))
    save(fig, "1_flip.png")


def six_runs(rig, res):
    fig = plt.figure(figsize=(12, 6.0))
    fig.text(0.03, 0.925, "It happened in 4 of 6 runs, with no error", fontsize=25, weight="bold")
    key(fig, 0.795, 0.925)
    x0s, w, h, top = (0.25, 0.585), 0.30, 0.09, 0.72
    fig.text(x0s[0], 0.845, "Thinking", fontsize=17, weight="bold")
    fig.text(x0s[1], 0.845, "Thinking", fontsize=17, weight="bold")
    fig.text(x0s[1] + 0.095, 0.846, '+ group_col="setting"', fontsize=13, color=FAULT, **MONO)
    for i, t in enumerate(rig):
        y0 = top - i * 0.128
        fig.text(0.03, y0 + h / 2, f"{PART[t.name]}, cooler {t.replicate[6:]}%", va="center", fontsize=15)
        for x0, arm in zip(x0s, ("think", "think_context")):
            p = res[t.name][t.replicate][arm].p
            strip(fig.add_axes((x0, y0, w, h)), t.y_stream, p)
            if summary(t.y_stream, p)["auc"] < 0.5:
                fig.text(x0 + w + 0.01, y0 + h / 2, "Backwards", va="center", fontsize=14, weight="bold", color=FAULT)
    for x0 in x0s:
        fig.text(x0, 0.035, "fine", fontsize=13, color=SOFT)
        fig.text(x0 + w, 0.035, "faulty", fontsize=13, color=SOFT, ha="right")
        fig.text(x0 + w / 2, 0.035, "model says", fontsize=13, color=SOFT, ha="center")
    save(fig, "2_six_runs.png")


def catch(t, tasks, res):
    fig = plt.figure(figsize=(12, 5.4))
    fig.text(0.03, 0.915, "Catch it without labels: compare the order with a cheap Standard run", fontsize=23, weight="bold")
    r = res[t.name][t.replicate]
    for x0, arm, title, c in ((0.06, "think", "Same order: fine", OK), (0.30, "think_context", "Opposite order: stop", FAULT)):
        ax = fig.add_axes((x0, 0.17, 0.19, 0.55))
        ax.scatter(rankdata(r["off"].p), rankdata(r[arm].p), s=7, color=c, alpha=0.6, linewidth=0)
        ax.set(xticks=[], yticks=[], xlabel="Order by Standard")
        ax.set_title(title, fontsize=16, weight="bold", color=c, loc="left", pad=10)
        if arm == "think":
            ax.set_ylabel("Order by Thinking")
    pts = []
    for q in tasks:
        for arm in ("think", "think_context", "think_context_rolling"):
            b = res[q.name][q.replicate][arm].p
            pts.append((agreement(res[q.name][q.replicate]["off"].p, b), summary(q.y_stream, b)["auc"] < 0.5))
    for f in ("summary.json", "summary_rows.json"):  # the later runs; other seeds repeat the first ones, so they don't count
        for r in json.loads((ROOT / "outputs" / "replication" / f).read_text()):
            if f == "summary_rows.json" or r["task"].startswith("occupancy"):
                pts.append((r["agreement"], r["auc"] < 0.5))
    a, bad = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    assert (a[bad] < 0).all() and (a[~bad] > 0).all()  # the title of the panel says so
    ax = fig.add_axes((0.57, 0.17, 0.40, 0.55))
    ax.axvspan(-1, 0, color="#fdeceb", lw=0)
    level: dict = {}
    for v, b in sorted(zip(a, bad)):  # stack dots that would overlap
        k = round(v / 0.05)
        level[k] = level.get(k, 0) + 1
        ax.scatter(k * 0.05, level[k], s=95, color=FAULT if b else OK, edgecolor="white", linewidth=1, zorder=3, clip_on=False)
    ax.set(xlim=(-1.02, 1.02), ylim=(0.2, max(level.values()) + 0.8), yticks=[], xticks=[-1, 0, 1])
    for label, side in zip(ax.set_xticklabels(["opposite order", "unrelated", "same order"]), ("left", "center", "right")):
        label.set_ha(side)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"All {len(a)} Thinking runs", fontsize=16, weight="bold", loc="left", pad=10)
    ax.text(-0.97, max(level.values()) * 0.62, f"{bad.sum()} backwards runs,\nall caught", color=FAULT, fontsize=15, weight="bold", va="center")
    ax.text(0.03, max(level.values()) * 0.62, f"{(~bad).sum()} other runs,\nno false alarm", color=OK, fontsize=15, weight="bold", va="center")
    save(fig, "3_catch.png")


def fix(rig, res):
    refit = {(r["task"], r["case"]): r["stream"]["auc"] for r in json.loads((ROOT / "outputs/diagnostics/trigger.json").read_text())}
    rows = [("3 big groups", "one per cooler condition", lambda t: summary(t.y_stream, res[t.name][t.replicate]["think_context"].p)["auc"]),
            ("About 154 small groups", "ten cycles in a row", lambda t: refit[(t.key, "many small groups")]),
            ("No group_col", "", lambda t: summary(t.y_stream, res[t.name][t.replicate]["think"].p)["auc"])]
    fig = plt.figure(figsize=(12, 4.9))
    fig.text(0.03, 0.905, "Fix it: use many small groups, or none", fontsize=25, weight="bold")
    ax = fig.add_axes((0.27, 0.06, 0.62, 0.66))
    for i, (name, sub, auc) in enumerate(rows):
        good = 0
        for j, t in enumerate(rig):
            v = auc(t)
            good += v > 0.5
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, color=OK if v > 0.5 else FAULT, lw=0))
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", color="white", fontsize=18, weight="bold")
        ax.text(-0.15, i + (0.38 if sub else 0.5), name, ha="right", va="center", fontsize=16, weight="bold")
        ax.text(-0.15, i + 0.68, sub, ha="right", va="center", fontsize=13, color=SOFT)
        ax.text(6.15, i + 0.5, f"{good} of 6", va="center", fontsize=18, weight="bold", color=OK if good == 6 else FAULT)
    for j, t in enumerate(rig):
        ax.text(j + 0.5, -0.12, f"{PART[t.name]}\n{t.replicate[6:]}%", ha="center", va="bottom", fontsize=13, color=SOFT)
    fig.text(0.97, 0.915, "AUC: 1 = perfect, 0 = fully backwards", fontsize=14, color=SOFT, ha="right")
    ax.set(xlim=(0, 6), ylim=(3, 0), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    save(fig, "4_fix.png")


def score(tasks, res):
    rows = [("Hydraulic rig", "rig_accumulator", "off", "think", "without group_col"),
            ("Steel plant", "steel_peak", "off_rolling", None, ""),
            ("Citi Bike", "bikes", "off_rolling", "think_context_rolling", "with extra features")]
    fig = plt.figure(figsize=(12, 4.9))
    fig.text(0.03, 0.905, "Did Thinking win? Not by the rule we fixed beforehand", fontsize=25, weight="bold")
    ax = fig.add_axes((0.17, 0.2, 0.78, 0.60))
    ax.axvspan(0, 45, color="#eef6f1", lw=0)
    ax.axvline(0, color="#9c9c9c", lw=1.5)

    def gain(name, rival, arm):
        ts = [t for t in tasks if t.name == name]
        a, b = ([losses(t.y_stream, res[name][t.replicate][x].p) for t in ts] for x in (rival, arm))
        return 100 * np.array(paired_gain([x - y for x, y in zip(a, b)], [t.block for t in ts])) / np.mean([x.mean() for x in a])

    for i, (label, name, rival, later, how) in enumerate(rows):
        both = later is not None
        g, lo, hi = gain(name, rival, "think_context")
        y = i - (0.18 if both else 0)
        ax.plot((lo, hi), (y, y), color=INK, lw=3, solid_capstyle="round")
        ax.scatter(g, y, s=170, color=INK, zorder=3)
        if both:
            g, lo, hi = gain(name, rival, later)
            ax.plot((lo, hi), (i + 0.18,) * 2, color=THINK, lw=3, solid_capstyle="round")
            ax.scatter(g, i + 0.18, s=170, facecolor="white", edgecolor=THINK, linewidth=3, zorder=3)
            ax.text(lo - 1.2 if lo > 10 else hi + 1.2, i + 0.18, how, va="center", ha="right" if lo > 10 else "left",
                    fontsize=14, color=SOFT)
        ax.text(-51, i, label, va="center", ha="right", fontsize=17, weight="bold")
    ax.text(-49, -0.62, "Standard better", fontsize=14, color=SOFT)
    ax.text(44, -0.62, "Thinking better", fontsize=14, color=OK, ha="right", weight="bold")
    ax.set(xlim=(-50, 45), ylim=(2.5, -0.5), yticks=[], xticks=[-40, -20, 0, 20, 40])
    ax.set_xticklabels(["−40%", "−20%", "0", "+20%", "+40%"])
    fig.text(0.17, 0.053, "Error saved against the best Standard version, 95% interval", fontsize=14, color=SOFT, va="center")
    ax.spines["left"].set_visible(False)
    for x, edge, face, text in ((0.655, INK, INK, "planned"), (0.765, THINK, "white", "best, found afterwards")):
        fig.add_artist(plt.Line2D([x], [0.055], marker="o", ms=12, mfc=face, mec=edge, mew=2.5))
        fig.text(x + 0.013, 0.053, text, fontsize=14, va="center")
    save(fig, "5_score.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [f() for f in PILOT + CONTROLS]
    res = load(tasks, "tabpfn4")
    rig = [t for t in tasks if t.name.startswith("rig")]
    hero = next(t for t in rig if t.key == "rig_valve-cooler100")
    flip(hero, res[hero.name][hero.replicate])
    six_runs(rig, res)
    catch(next(t for t in rig if t.key == "rig_accumulator-cooler3"), tasks, res)
    fix(rig, res)
    score([t for t in tasks if t.name != "rig_valve"], res)


if __name__ == "__main__":
    main()
