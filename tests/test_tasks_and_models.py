import json

import numpy as np
import pandas as pd
import pytest

from beat_the_clock import models as M
from beat_the_clock.score import losses, paired_gain
from beat_the_clock.tasks import CONTROLS, DATA, PILOT, Task, hydraulic, steel

needs = lambda *f: pytest.mark.skipif(not all((DATA / x).exists() for x in f), reason="data not built")  # noqa: E731


def toy(context):
    x = pd.DataFrame({"a": np.arange(40.0), "r": np.arange(40.0) ** 2, "unit": ["u", "v"] * 20, "t": range(40)})
    y = np.array([0, 1] * 20)
    return Task("toy", "0", x, y, x, y, ["a"], ["r"], context, np.arange(40))


def test_arms_get_only_what_they_may_use():
    t = toy({"group_col": "unit", "group_time_col": "t"})
    assert list(M.frames(t, "off")[0]) == ["a"] and M.frames(t, "off")[2] == {}
    assert M.frames(t, "off_group")[2] == {"group_col": "unit"}
    assert M.frames(t, "think_context")[2] == t.context
    assert list(M.frames(t, "think_context_rolling")[0]) == ["a", "r", "unit", "t"]
    assert not M.applicable(toy({"time_col": "t"}), "off_group")


def test_cache_never_mixes_mock_with_real(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    assert M.result_path("mock", "k", "off") != M.result_path("tabpfn4", "k", "off")
    t = toy({})
    r = M.run_cached(M.MockBackend(), t, "off")
    f = M.result_path("tabpfn4", t.key, "off")
    f.parent.mkdir(parents=True), f.write_text(M.result_path("mock", t.key, "off").read_text())

    class Real:
        name = "tabpfn4"

        def run(self, task, arm):
            return M.Result(task.key, arm, "tabpfn4", r.p, 1, 1, 1, {})

    assert M.run_cached(Real(), t, "off").backend == "tabpfn4"
    assert json.loads(f.read_text())["backend"] == "tabpfn4"


def test_budget_stops_before_any_call():
    b = object.__new__(M.TabPFNBackend)
    b.budget, b.start = 100, 0
    b.used, b.quote = lambda: 50, lambda t, a: 51
    with pytest.raises(M.BudgetExceeded):
        b.run(toy({}), "off")


def test_paired_gain_finds_a_real_gain_and_not_a_null():
    rng = np.random.default_rng(1)
    blocks = [np.arange(3000) // 10] * 3
    noise = [rng.normal(0, 1, 3000) for _ in range(3)]
    assert paired_gain([n + 0.2 for n in noise], blocks)[1] > 0
    g, lo, hi = paired_gain([n - n.mean() for n in noise], blocks)
    assert lo < 0 < hi
    assert losses([1, 0], [0.5, 0.5]) == pytest.approx([np.log(2)] * 2)


@needs("hydraulic_x.parquet", "hydraulic_y.parquet")
def test_rig_trains_on_the_new_setting_only_with_first_labels():
    t = hydraulic(100, first_labels=50)
    assert (t.train["setting"] == "cooler_100").sum() == 50
    assert set(t.stream["setting"]) == {"cooler_100"}
    assert t.train.loc[t.train["setting"] == "cooler_100", "cycle_in_setting"].max() < t.stream["cycle_in_setting"].min()
    assert not {"setting", "cycle_in_setting"} & set(t.base + t.rolling)


@needs("raw/steel.zip")
def test_steel_uses_nothing_younger_than_a_day():
    t = steel(10)
    assert t.train["slot_start"].max() < t.stream["slot_start"].min()
    x = pd.concat([t.train, t.stream]).set_index("slot")
    s = t.stream.iloc[500]
    # usage_1d at slot s is the usage of slot s-96, so it equals usage_2d one day later.
    assert x.loc[s["slot"], "usage_1d"] == x.loc[s["slot"] + 96, "usage_2d"]
    assert t.stream["slot_start"].is_monotonic_increasing


@needs("bikes_2026-11-05_100000_4000.parquet")
def test_bike_labels_are_known_before_the_stream_starts():
    from beat_the_clock.tasks import bikes

    t = bikes("2026-11-05")
    assert pd.Timestamp(t.train["started_at"].max()) + pd.Timedelta(hours=1) <= pd.Timestamp(t.stream["started_at"].min())
    assert not {"y_net_flow_60m", "y_stockout_crisis_60m"} & set(t.base + t.rolling)


@pytest.mark.skipif(len(list(DATA.glob("*.parquet"))) < 5, reason="data not built")
@pytest.mark.parametrize("make", PILOT + CONTROLS)
def test_context_columns_do_not_give_the_answer_away(make):
    """Position in time or in a schedule must not predict the label on its own."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    t = make()
    cols = list(t.context.values())
    a, b = (d[cols].apply(lambda s: s.astype("category").cat.codes if s.dtype.kind not in "iuf" else s)
            for d in (t.train, t.stream))
    p = LGBMClassifier(n_estimators=60, verbose=-1, n_jobs=4).fit(a, t.y_train).predict_proba(b)[:, 1]
    assert roc_auc_score(t.y_stream, p) < 0.75


@needs("raw/occupancy.zip")
@pytest.mark.parametrize("period", [1, 2, 3])
def test_occupancy_startup_labels_are_one_class_and_come_first(period):
    from beat_the_clock.tasks import occupancy

    t = occupancy(period)
    new = (t.train["setting"] == f"period_{period}").to_numpy()
    assert t.train["setting"].nunique() == 3 and 0 < new.sum() <= 50
    assert len(np.unique(t.y_train[new])) == 1 and set(t.stream["setting"]) == {f"period_{period}"}
    assert t.train.loc[new, "date"].max() < t.stream["date"].min()
    assert not {"date", "Occupancy", "cycle_in_setting"} & set(t.base)
