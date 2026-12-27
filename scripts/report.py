"""Go / no-go decision, charts, animated belt GIF and app data from cached runs. Uses no tokens.

    python scripts/report.py --backend tabpfn4
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image, ImageDraw, ImageFont

from beat_the_clock.analysis import CHALLENGER, clock_costs, gate, load
from beat_the_clock.check import agreement
from beat_the_clock.clock import Belt, Speed, margin_from, simulate
from beat_the_clock.score import losses
from beat_the_clock.tasks import CONTROLS, PILOT, ROOT

LABEL = {"rig_accumulator": "Hydraulic rig: weak accumulator", "steel_peak": "Steel plant: power peaks",
         "bikes": "Citi Bike: station runs empty", "rig_valve": "Hydraulic rig: slow valve (control)"}
ARM = {"off": "Standard", "off_group": "Standard + groups", "off_rolling": "Standard + rolling features",
       "think": "Thinking (no context)", "think_context": "Thinking + context",
       "think_context_rolling": "Thinking + context + rolling"}
ALL_ARMS = ["off", "off_group", "off_rolling", "think", "think_context", "think_context_rolling"]
STYLE = {"off": ("#257de0", "o"), "off_group": ("#257de0", "s"), "off_rolling": ("#257de0", "^"),
         "think": ("#f47230", "o"), "think_context": ("#dc3c3d", "s"), "think_context_rolling": ("#17322b", "^")}
SPEEDS = np.geomspace(0.2, 100, 9)
HOLDS = np.geomspace(10, 7200, 8)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": "#191919",
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.titlelocation": "left", "axes.titlesize": 12})


def finish(fig, path, mock):
    if mock:
        fig.text(0.5, 0.5, "REHEARSAL: LightGBM, invented times", rotation=18, ha="center", va="center",
                 fontsize=26, color="#dc3c3d", alpha=0.45)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pareto(tasks, res, rows, path, mock):
    """Accuracy-vs-compute Pareto trade-off across all cached Standard and Thinking arms."""
    fig, axes = plt.subplots(1, len(rows), figsize=(4.45 * len(rows), 4.1), layout="constrained", squeeze=False)
    for ax, r in zip(axes[0], rows):
        name = r["dataset"]
        ts = [t for t in tasks if t.name == name]
        pts = []
        for arm in ALL_ARMS:
            if not all(arm in res[name][t.replicate] for t in ts):
                continue
            tok_k = float(np.mean([res[name][t.replicate][arm].tokens for t in ts])) / 1000.0
            ll = float(np.mean([losses(t.y_stream, res[name][t.replicate][arm].p).mean() for t in ts]))
            c, k = STYLE[arm]
            ax.scatter(tok_k, ll, s=88, color=c, marker=k, edgecolor="white", linewidth=1.6, label=ARM[arm], zorder=4)
            pts.append((tok_k, ll))
        # Draw lower-left non-dominated Pareto frontier
        pts.sort(key=lambda x: (x[0], x[1]))
        front = []
        best_ll = np.inf
        for tok_k, ll in pts:
            if ll < best_ll - 1e-6:
                front.append((tok_k, ll))
                best_ll = ll
        if len(front) >= 2:
            fx, fy = zip(*front)
            ax.plot(fx, fy, ls="--", lw=1.4, color="#17322b", alpha=0.65, zorder=2, label="Pareto frontier")
        ax.set(xscale="log", title=LABEL[name], xlabel="Thousand tokens per run (fit + predict)")
        ax.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlim(7, 500)
        ax.grid(axis="y", color="#efefef")
        ax.margins(y=0.18)
    axes[0][0].set_ylabel("Log loss (lower is better)")
    handles = {}
    for ax in axes[0]:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lbl, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, frameon=False)
    finish(fig, path, mock)


CLOCK_PANELS = [
    ("rig_accumulator", "off", "think_context", "Hydraulic rig: with 3-group group_col\n(inverted ranking)"),
    ("rig_accumulator", "off", "think", "Hydraulic rig: Thinking without group_col\n(calibrated probabilities)"),
    ("steel_peak", "off_rolling", "think_context", "Steel plant: Thinking + time_col\nvs Standard + rolling"),
    ("bikes", "off_rolling", "think_context_rolling", "Citi Bike: Thinking + context + rolling\nvs Standard + rolling"),
]


def clock_map(tasks, res, path, mock):
    """Operational cost saved (%) by the Holding Chute across belt speed and maximum wait time."""
    cmap = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#efefef", "#257de0"])
    panels = [p for p in CLOCK_PANELS
              if all(p[2] in res[p[0]][t.replicate] and p[1] in res[p[0]][t.replicate]
                     for t in tasks if t.name == p[0])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.35 * len(panels), 4.4), layout="constrained", squeeze=False)
    grids, keys = [], []
    for ds, riv, chal, title in panels:
        g = np.zeros((len(HOLDS), len(SPEEDS), 2))
        for i, h in enumerate(HOLDS):
            for j, s in enumerate(SPEEDS):
                c = clock_costs(tasks, res, ds, riv, Belt(seconds_per_item=s, max_hold_s=h), second_arm=chal)
                g[i, j] = 100 * c["chute_gain"] / c["cost"]["reflex"], c["lo"] > 0 or c["hi"] < 0
        grids.append(g)
        keys.append(f"{ds}__{chal}")
    cap = 15.0  # ±15% readable operational scale; inverted rig (-87%) saturates red cleanly
    tick = lambda v: f"{v:.2g} s" if v < 60 else f"{v / 60:.0f} min" if v < 5400 else f"{v / 3600:.0f} h"  # noqa: E731
    for ax, (_, _, _, title), g in zip(axes[0], panels, grids):
        im = ax.pcolormesh(np.clip(g[..., 0], -cap, cap), cmap=cmap, norm=TwoSlopeNorm(0, -cap, cap),
                           edgecolor="white", linewidth=1.8)
        for i, j in zip(*np.nonzero(g[..., 1])):
            ax.scatter(j + 0.5, i + 0.5, s=10, color="#191919")
        ax.set_xticks(np.arange(0, len(SPEEDS), 2) + 0.5, [tick(v) for v in SPEEDS[::2]])
        ax.set_yticks(np.arange(len(HOLDS)) + 0.5, [tick(v) for v in HOLDS])
        ax.set(title=title, xlabel="One item every")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("An item can wait up to")
    cb = fig.colorbar(im, ax=axes[0], label="Cost saved by Holding Chute over Standard, %", shrink=0.82, extend="min")
    cb.set_ticks([-15, -10, -5, 0, 5, 10, 15])
    cb.set_ticklabels(["≤−15%", "−10%", "−5%", "0%", "+5%", "+10%", "+15%"])
    fig.supxlabel("Blue = Holding Chute saves cost · Red = Chute loses cost · Dot = 95% interval excludes zero",
                  fontsize=10, color="#666666")
    finish(fig, path, mock)
    return dict(zip(keys, (g.tolist() for g in grids)))


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["/System/Library/Fonts/SFNSRounded.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        if bold else
        ["/System/Library/Fonts/SFNSRounded.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def belt_gif(tasks, res, path):
    """Render an animated 3-lane conveyor + Holding Chute GIF from recorded live TabPFN-4 predictions."""
    ts = [t for t in tasks if t.name == "rig_accumulator"]
    if len(ts) < 2 or not all("think" in res["rig_accumulator"][t.replicate] for t in ts):
        return
    belt = Belt(seconds_per_item=0.45, max_hold_s=300.0, cost_escape=10.0, cost_scrap=1.0, cost_hold=0.02, chute_share=0.2)
    c_good = clock_costs(tasks, res, "rig_accumulator", "off", belt, second_arm="think")["cost"]
    c_bad = clock_costs(tasks, res, "rig_accumulator", "off", belt, second_arm="think_context")["cost"]

    # Replay cooler20 (first 220 items @ 0.45 s/item spans startup + fault-to-healthy transition into the chute)
    n_vis = 220
    t_rep = next(t for t in ts if t.replicate == "cooler20")
    past = np.concatenate([res["rig_accumulator"][o.replicate]["off"].p for o in ts if o is not t_rep])
    margin = margin_from(past, belt)
    r_off = res["rig_accumulator"][t_rep.replicate]["off"]
    r_thk = res["rig_accumulator"][t_rep.replicate]["think"]
    sp_off, sp_thk = Speed(r_off.fit_s, r_off.predict_s), Speed(r_thk.fit_s, r_thk.predict_s)

    lanes = [
        ("ship_blind", "1. Wait, ship blind", "No inspection for 68 s while Thinking fits", c_good["ship_blind"], False),
        ("reflex", "2. Standard only", "Instant TabPFN-4 (2 s fit), over-scraps after shift", c_good["reflex"], False),
        ("chute", "3. Standard + Holding Chute", "Close calls wait in chute for calibrated Thinking", c_good["chute"], True),
    ]
    logs = {}
    for pol, *_ in lanes:
        _, lg = simulate(pol, t_rep.y_stream[:n_vis], r_off.p[:n_vis], r_thk.p[:n_vis], sp_off, sp_thk, belt, margin)
        ready = np.maximum(lg["arrive"], sp_thk.fit_s) + sp_thk.predict_s
        lg["leave"] = np.where(lg["held"], np.minimum(ready, lg["arrive"] + belt.max_hold_s), lg["arrive"])
        lg["bad"] = t_rep.y_stream[:n_vis] == 1
        lg["blind"] = (lg["arrive"] < sp_thk.fit_s) if pol == "ship_blind" else (lg["arrive"] < sp_off.fit_s)
        logs[pol] = lg

    W, H = 960, 446
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14)
    f_bold = _load_font(15, bold=True)
    f_small = _load_font(13)

    PISTACHIO, SUGAR, FIR, BELT = (223, 233, 211), (251, 253, 248), (23, 50, 43), (61, 86, 80)
    STD, THINK, BAD, GRAY = (37, 125, 224), (244, 114, 48), (220, 60, 61), (155, 176, 165)

    times = np.linspace(2.0, 112.0, 56)
    frames = []
    gate_x, belt_x0, belt_x1 = 430, 260, 745
    v_px = 9.0  # pixels per sim-second

    for sim_t in times:
        im = Image.new("RGB", (W, H), PISTACHIO)
        d = ImageDraw.Draw(im)

        # Header & live Thinking fit progress bar
        d.text((24, 16), "The belt doesn't stop while TabPFN-4 thinks", fill=FIR, font=f_title)
        d.text((24, 44), "Hydraulic rig stream (1 item / 0.45 s) · Recorded TabPFN-4 predictions & server timings",
               fill=BELT, font=f_sub)

        prog_x0, prog_x1 = 635, 936
        d.rounded_rectangle([prog_x0, 16, prog_x1, 62], radius=10, fill=SUGAR)
        frac = min(1.0, sim_t / sp_thk.fit_s)
        bar_w = max(8, int((prog_x1 - prog_x0 - 24) * frac))
        d.rounded_rectangle([prog_x0 + 12, 42, prog_x1 - 12, 52], radius=4, fill=PISTACHIO)
        d.rounded_rectangle([prog_x0 + 12, 42, prog_x0 + 12 + bar_w, 52], radius=4, fill=THINK)
        status = f"t = {sim_t:4.0f} s · Thinking READY (r = +0.99)" if sim_t >= sp_thk.fit_s else f"t = {sim_t:4.0f} s · Thinking fitting ({sim_t:.0f}/{sp_thk.fit_s:.0f} s)"
        d.text((prog_x0 + 12, 22), status, fill=FIR, font=f_small)

        # Three conveyor lanes
        for idx, (pol, title, desc, mean_cost, is_best) in enumerate(lanes):
            y0 = 76 + idx * 104
            d.rounded_rectangle([20, y0, W - 20, y0 + 94], radius=14, fill=SUGAR)
            if is_best:
                d.rounded_rectangle([20, y0, W - 20, y0 + 94], radius=14, outline=FIR, width=2)

            d.text((34, y0 + 14), title, fill=FIR, font=f_bold)
            d.text((34, y0 + 36), desc, fill=BELT, font=f_small)

            # Belt rail & gate marker
            by = y0 + 66
            d.rounded_rectangle([belt_x0, by + 6, belt_x1, by + 13], radius=3, fill=BELT)
            d.line([(gate_x, y0 + 12), (gate_x, by + 14)], fill=PISTACHIO, width=2)

            # Holding chute box on lane 3
            chute_x0, chute_y0, chute_w, chute_h = gate_x + 8, y0 + 8, 175, 42
            if pol == "chute":
                d.rounded_rectangle([chute_x0, chute_y0, chute_x0 + chute_w, chute_y0 + chute_h], radius=8, fill=PISTACHIO)
                d.text((chute_x0 + 8, chute_y0 + 4), "Holding chute", fill=FIR, font=f_small)

            lg = logs[pol]
            esc = waste = waiting = 0
            for k in range(len(lg["arrive"])):
                arr, lv = float(lg["arrive"][k]), float(lg["leave"][k])
                bad, scrap, sec, blind = bool(lg["bad"][k]), bool(lg["scrap"][k]), bool(lg["second_used"][k]), bool(lg["blind"][k])
                if arr > sim_t + (gate_x - belt_x0) / v_px:
                    continue
                out_dt = sim_t - lv
                if out_dt >= 0:
                    if bad and not scrap:
                        esc += 1
                    elif (not bad) and scrap:
                        waste += 1

                col = GRAY if (sim_t < arr or blind) else (THINK if (sec and out_dt >= 0) else STD)
                cx = cy = None
                if sim_t < arr:
                    cx = gate_x - (arr - sim_t) * v_px
                    cy = by
                elif out_dt < 0:
                    slot = waiting
                    waiting += 1
                    c_idx, r_idx = slot % 13, slot // 13
                    if r_idx < 2:
                        cx = chute_x0 + 12 + c_idx * 12
                        cy = chute_y0 + 23 + r_idx * 11
                else:
                    if scrap:
                        drop = out_dt * v_px
                        if drop < 26:
                            cx = gate_x + drop * 0.4
                            cy = by + 6 + drop * 0.65
                    else:
                        cx = gate_x + out_dt * v_px
                        cy = by
                        if cx > belt_x1 - 4:
                            cx = None

                if cx is not None and belt_x0 <= cx <= belt_x1:
                    r_px = 4
                    if bad:
                        d.rectangle([cx - r_px, cy - r_px, cx + r_px, cy + r_px], fill=col, outline=BAD, width=2)
                    else:
                        d.ellipse([cx - r_px, cy - r_px, cx + r_px, cy + r_px], fill=col)

            if pol == "chute":
                d.text((chute_x0 + chute_w - 58, chute_y0 + 4), f"{waiting} held", fill=BELT, font=f_small)

            # Right-side live counters & 3-run average cost
            rx = 762
            badge_col = FIR if is_best else BELT
            d.text((rx, y0 + 14), f"3-run cost: {mean_cost:,.0f} / 1k" + (" ★" if is_best else ""), fill=badge_col, font=f_bold)
            d.text((rx, y0 + 38), f"Defects escaped: {esc}", fill=BAD if esc > 5 else BELT, font=f_small)
            d.text((rx, y0 + 58), f"Good scrapped: {waste}", fill=BELT, font=f_small)

        # Footer legend + 3-group inversion guardrail callout
        fy = 396
        d.ellipse([24, fy + 4, 34, fy + 14], fill=STD)
        d.text((40, fy), "Standard", fill=FIR, font=f_small)
        d.ellipse([112, fy + 4, 122, fy + 14], fill=THINK)
        d.text((128, fy), "Thinking", fill=FIR, font=f_small)
        d.ellipse([200, fy + 4, 210, fy + 14], fill=GRAY)
        d.text((216, fy), "Uninspected", fill=FIR, font=f_small)
        d.rectangle([308, fy + 4, 318, fy + 14], fill=SUGAR, outline=BAD, width=2)
        d.text((324, fy), "Defect", fill=FIR, font=f_small)

        d.rounded_rectangle([392, fy - 4, W - 20, fy + 24], radius=7, fill=FIR)
        d.text((404, fy + 2),
               f"3-group group_col inverts Thinking (cost {c_bad['chute']:,.0f}/1k) — caught at 0 labels (r < 0)",
               fill=SUGAR, font=f_small)

        frames.append(im.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    durations = [110] * len(frames)
    durations[-1] = 1600
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


SETUPS = {"rig_accumulator": [("think_context", "with group_col (3 groups)"), ("think", "on its own (no group_col)"),
                              ("think_context_rolling", "with group_col and rolling features")],
          "rig_valve": [("think_context", "with group_col (3 groups)"), ("think", "on its own (no group_col)"),
                        ("think_context_rolling", "with group_col and rolling features")],
          "steel_peak": [("think_context", "with time_col"), ("think", "on its own (no time_col)"),
                         ("think_context_rolling", "with time_col and rolling features")],
          "bikes": [("think_context_rolling", "with group_col and rolling features"),
                    ("think_context", "with group_col"), ("think", "on its own")]}


def app_data(tasks, res, rows, backend, path):
    """Every Thinking setup next to the best standard version."""
    sets = {}
    for r in rows:
        name = r["dataset"]
        ts = [t for t in tasks if t.name == name and CHALLENGER in res[name][t.replicate]]
        setups = [(a, label) for a, label in SETUPS[name] if all(a in res[name][t.replicate] for t in ts)]
        if len(ts) < 2 or not setups:
            continue
        runs = []
        for t in ts:
            off = res[name][t.replicate][r["best_rival"]]
            runs.append({"y": t.y_stream.tolist(), "p_off": np.round(off.p, 4).tolist(),
                         "off": {"fit_s": off.fit_s, "predict_s": off.predict_s},
                         "second": {a: {"p": np.round(b.p, 4).tolist(), "fit_s": b.fit_s, "predict_s": b.predict_s,
                                        "agreement": agreement(res[name][t.replicate]["off"].p, b.p)}
                                    for a, b in ((a, res[name][t.replicate][a]) for a, _ in setups)}})
        sets[name] = {"label": LABEL[name], "standard": ARM[r["best_rival"]], "setups": dict(setups), "runs": runs}
    path.write_text("window.BTC_DATA=" + json.dumps({"backend": backend, "datasets": sets}, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "tabpfn4"], required=True)
    backend = ap.parse_args().backend
    mock = backend == "mock"
    out = ROOT / "outputs" / ("mock" if mock else "figures")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [f() for f in PILOT + CONTROLS]
    res = load(tasks, backend)
    rows = gate(tasks, res)
    if not rows:
        raise SystemExit("No Thinking runs cached yet. Run scripts/run.py first.")
    for r in rows:
        print(f"{'GO   ' if r['go'] else 'NO-GO'} {r['dataset']:16} vs {r['best_rival']:12} gain {r['gain']:+.4f} "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]  better in {r['wins']}/{r['replicates']} runs")
    # A control only shows where to leave Thinking off. It cannot trigger a GO.
    print("Decision:", "GO" if any(r["go"] for r in rows if r["dataset"] != "rig_valve") else "NO-GO")
    pareto(tasks, res, rows, out / "pareto.png", mock)
    maps = clock_map(tasks, res, out / "clock_map.png", mock) if any(r["replicates"] > 1 for r in rows) else {}
    (out / "summary.json").write_text(json.dumps({"backend": backend, "gate": rows, "clock_map": maps,
                                                  "speeds_s": SPEEDS.tolist(), "holds_s": HOLDS.tolist()}, indent=1))
    if not mock:
        belt_gif(tasks, res, out / "belt_teaser.gif")
    app_data(tasks, res, rows, backend, ROOT / "app" / "data.js")


if __name__ == "__main__":
    main()
