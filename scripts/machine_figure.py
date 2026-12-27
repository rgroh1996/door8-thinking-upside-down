"""Add the 'what TabPFN-4 gets' half to the machine drawing, with real rows and curves. Uses no tokens.

    python scripts/machine_figure.py
"""

import itertools
import zipfile

import numpy as np

from beat_the_clock.tasks import DATA, ROOT, _hydraulic_table, hydraulic

FILE = ROOT / "outputs" / "figures" / "0_machine.svg"
START, END = "<!-- input: start -->", "<!-- input: end -->"
INK, SOFT, RED, GREEN, BLUE = "#17211e", "#5b6b64", "#dc3c3d", "#1f7a5a", "#1a62b4"
COLS = [("PS1_mean", "Pressure", "bar", "{:.0f}"), ("FS1_mean", "Oil flow", "l/min", "{:.1f}"),
        ("TS1_mean", "Temperature", "°C", "{:.0f}")]


def curve(name, cycle, x0, y0, w, h, n=150):
    with zipfile.ZipFile(DATA / "raw" / "hydraulic.zip") as z, z.open(f"{name}.txt") as f:
        v = np.array(next(itertools.islice(f, cycle, None)).split(), float)
    if len(v) > n:
        v = v[: len(v) // n * n].reshape(n, -1).mean(1)
    y = y0 + h - (v - v.min()) / (np.ptp(v) or 1) * h
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(np.linspace(x0, x0 + w, len(v)), y))


def text(x, y, s, size=19, color=INK, anchor="start", weight=400, extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}"{extra}>{s}</text>'


def main():
    x, p = _hydraulic_table()
    t = hydraulic(100, "valve")
    cooler, faulty = p["cooler"].to_numpy(), p["valve"].to_numpy() < 100
    new = np.flatnonzero(cooler == 100)
    known, asked = new[:50], new[50:]
    assert len(t.train) == (cooler != 100).sum() + 50 and len(t.stream) == len(asked) and not faulty[known].any()

    def typical(c, f):
        found = np.flatnonzero((cooler == c) & (faulty == f))
        return int(found[len(found) // 2])

    shown = typical(3, True)
    rows = [(typical(3, False), "no"), (shown, "yes"), (typical(20, False), "no"), (typical(20, True), "yes"),
            (int(known[20]), "no"), (int(known[40]), "no"), (int(asked[200]), "?"), (int(asked[500]), "?")]
    out = ['<path d="M36 512 H1164" stroke="#dfe5e2" stroke-width="2"/>',
           text(36, 566, "What TabPFN-4 gets", 32, weight=700)]

    # one real cycle
    out.append(text(36, 618, "One cycle, 60 seconds", 19, weight=700))
    for i, (col, label, _, _) in enumerate(COLS):
        y = 640 + i * 84
        out += [f'<rect x="36" y="{y}" width="196" height="50" fill="#f3f7f5"/>',
                f'<polyline points="{curve(col[:3], shown, 40, y + 5, 188, 40)}" fill="none" stroke="{INK}" stroke-width="2.5"/>',
                text(36, y + 70, label, 16, SOFT)]
    out.append(text(36, 906, "… 17 sensor signals", 16, SOFT))

    # the table
    xs, top, rh = [372, 472, 582, 672], 712, 36
    x_set, x_ans, left, right = 772, 890, 312, 950
    for (_, label, unit, _), cx in zip(COLS, xs):
        out += [text(cx, 648, label, 17, anchor="middle", weight=700), text(cx, 670, unit, 15, SOFT, "middle")]
    out += [text(x_set, top + 7 * rh + 58, "which rows belong together", 17, BLUE, "middle", 700),
            text(left + 8, top + 7 * rh + 58, "Shown: averages over one cycle", 16, SOFT)]
    out += [text(xs[3], 648, "…", 19, anchor="middle", weight=700), text(xs[3], 670, "170 in all", 15, SOFT, "middle"),
            f'<rect x="{x_set - 58}" y="600" width="116" height="{top + 7 * rh + 32 - 600}" rx="8" fill="#e8f1fd" stroke="#257de0" stroke-width="2.5"/>',
            text(x_set, 624, "group_col", 17, BLUE, "middle", 700, ' font-family="Menlo, Consolas, monospace"'),
            text(x_set, 648, "Cooler", 17, BLUE, "middle", 700), text(x_set, 670, "condition", 15, BLUE, "middle"),
            text(x_ans, 648, "Valve", 17, anchor="middle", weight=700), text(x_ans, 670, "faulty?", 17, anchor="middle", weight=700)]
    for k, (row, answer) in enumerate(rows):
        gap = 8 * ((k >= 4) + (k >= 6))
        y = top + k * rh + gap
        if row == shown:
            out.append(f'<path d="M240 {y - 7} H296" stroke="{INK}" stroke-width="3"/><path d="M294 {y - 15} l14 8 l-14 8z"/>')
            out.append(f'<rect x="{left}" y="{y - 27}" width="{x_set - 62 - left}" height="32" rx="4" fill="#e6ece9"/>')
        if answer == "?":
            out.append(f'<rect x="{x_ans - 44}" y="{y - 27}" width="88" height="32" rx="4" fill="#fff4d6"/>')
        out += [text(cx, y, f.format(x.iloc[row][c]), anchor="middle") for (c, _, _, f), cx in zip(COLS, xs)]
        out += [text(xs[3], y, "…", color=SOFT, anchor="middle"), text(x_set, y, f"{cooler[row]}%", color=BLUE, anchor="middle"),
                text(x_ans, y, answer, 20 if answer != "?" else 22, {"yes": RED, "no": GREEN, "?": INK}[answer], "middle", 700)]

    # who knows what
    notes = [(0, 4, f"{(cooler != 100).sum():,} cycles", "two cooler conditions,", "answers known"),
             (4, 6, "50 cycles", "third condition,", "answers known, all “no”"),
             (6, 8, f"{len(asked)} cycles", "third condition,", "TabPFN-4 must answer")]
    for a, b, head, l1, l2 in notes:
        gap = 8 * ((a >= 4) + (a >= 6))
        y1, y2 = top + a * rh + gap - 26, top + (b - 1) * rh + gap + 6
        mid = (y1 + y2) / 2
        out += [f'<path d="M{right} {y1} h9 V{y2} h-9" fill="none" stroke="{SOFT}" stroke-width="2.5"/>',
                text(right + 22, mid - 13, head, 19, weight=700), text(right + 22, mid + 8, l1, 16, SOFT), text(right + 22, mid + 28, l2, 16, SOFT)]

    s = FILE.read_text()
    if START in s:
        s = s[: s.index(START)] + s[s.index(END) + len(END):].lstrip("\n")
    s = s.replace('viewBox="0 0 1200 500"', 'viewBox="0 0 1200 1050"').replace('<rect width="1200" height="500"', '<rect width="1200" height="1050"')
    s = s.replace("</svg>", f"{START}\n<g>\n" + "\n".join(out) + f"\n</g>\n{END}\n</svg>")
    FILE.write_text(s)


if __name__ == "__main__":
    main()
