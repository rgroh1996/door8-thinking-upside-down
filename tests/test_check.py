import json
import re

import numpy as np

from beat_the_clock.check import agreement
from beat_the_clock.tasks import ROOT


def test_agreement_reads_the_order_and_ignores_the_scale():
    p = np.random.default_rng(0).random(500)
    assert np.isclose(agreement(p, p**3), 1) and np.isclose(agreement(p, 1 - p), -1)
    assert np.isnan(agreement(p, np.full(500, 0.3)))


def test_app_data_has_every_setup_for_every_item():
    d = json.loads((ROOT / "app" / "data.js").read_text().removeprefix("window.BTC_DATA="))
    assert d["backend"] == "tabpfn4"
    for s in d["datasets"].values():
        for r in s["runs"]:
            assert set(r["second"]) == set(s["setups"])
            assert all(len(v["p"]) == len(r["y"]) == len(r["p_off"]) for v in r["second"].values())


def test_every_figure_in_the_documents_exists_and_is_not_empty():
    shown = {f for doc in ("README.md", "DETAILS.md") for f in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", (ROOT / doc).read_text())}
    assert {"outputs/figures/0_machine.svg", "outputs/figures/1_flip.png", "outputs/figures/pareto.png"} <= shown
    for f in shown:
        assert (ROOT / f).exists() and (ROOT / f).stat().st_size > 2_000, f"missing or empty figure: {f}"


def test_shipped_bike_answers_keep_every_recorded_run(tmp_path, monkeypatch):
    """A fresh copy has no bike data. It must still show the same arms, including Standard with groups."""
    from beat_the_clock import tasks
    from beat_the_clock.analysis import load

    monkeypatch.setattr(tasks, "DATA", tmp_path)
    monkeypatch.setenv("DOOR1_PARQUET", str(tmp_path))
    t = tasks.bikes("2026-11-05")
    runs = load([t], "tabpfn4")["bikes"]["2026-11-05"]
    assert set(runs) == {"off", "off_group", "off_rolling", "think", "think_context", "think_context_rolling"}
    assert all(len(r.p) == len(t.y_stream) for r in runs.values())


def test_medium_gives_the_same_predictions_as_micro():
    cache = ROOT / "outputs" / "cache"
    runs = sorted(cache.glob("rig_*__think_context_medium.json"))
    assert len(runs) == 6
    for f in runs:
        medium, micro = (json.loads((cache / name).read_text())["p"] for name in (f.name, f.name.replace("_medium", "")))
        assert medium == micro
