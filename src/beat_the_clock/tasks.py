"""Three real decision streams, each as (training table, items in arrival order).

Every feature is known when its item arrives. `base` holds the raw columns; `rolling` adds
hand-made history features, the cheap rival that Thinking has to beat.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
UCI = "https://archive.ics.uci.edu/static/public"
HYDRAULIC_URL = f"{UCI}/447/condition+monitoring+of+hydraulic+systems.zip"
OCCUPANCY_URL = f"{UCI}/357/occupancy+detection.zip"
STEEL_URL = f"{UCI}/851/steel+industry+energy+consumption.zip"
SENSORS = "CE CP SE TS1 TS2 TS3 TS4 VS1 FS1 FS2 PS1 PS2 PS3 PS4 PS5 PS6 EPS1".split()


@dataclass
class Task:
    name: str
    replicate: str
    train: pd.DataFrame
    y_train: np.ndarray
    stream: pd.DataFrame
    y_stream: np.ndarray
    base: list[str]
    rolling: list[str]
    context: dict[str, str] = field(default_factory=dict)  # group_col / time_col / group_time_col
    block: np.ndarray | None = None  # dependent items share a block in the bootstrap

    @property
    def key(self) -> str:
        return f"{self.name}-{self.replicate}"


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


# --- 1. Hydraulic test rig: the rig is switched to a cooler setting it has never run ------------


def _sensor(args: tuple[str, str]) -> pd.DataFrame:
    path, name = args
    with zipfile.ZipFile(path) as z, z.open(f"{name}.txt") as f:
        a = pd.read_csv(f, sep="\t", header=None, dtype=np.float32).to_numpy()
    parts = a.reshape(len(a), 6, -1)
    cols = {f"{name}_mean": a.mean(1), f"{name}_std": a.std(1), f"{name}_min": a.min(1), f"{name}_max": a.max(1)}
    cols |= {f"{name}_part{i}": parts[:, i].mean(1) for i in range(6)}
    return pd.DataFrame(cols)


def _hydraulic_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    fx, fy = DATA / "hydraulic_x.parquet", DATA / "hydraulic_y.parquet"
    if not (fx.exists() and fy.exists()):
        z = _download(HYDRAULIC_URL, DATA / "raw" / "hydraulic.zip")
        with ProcessPoolExecutor(4) as ex:
            x = pd.concat(list(ex.map(_sensor, [(str(z), s) for s in SENSORS])), axis=1)
        with zipfile.ZipFile(z) as f:
            y = pd.read_csv(f.open("profile.txt"), sep="\t", header=None,
                            names=["cooler", "valve", "pump", "accumulator", "unstable"])
        x.to_parquet(fx), y.to_parquet(fy)
    return pd.read_parquet(fx), pd.read_parquet(fy)


HYDRAULIC_TARGETS = {
    "accumulator": lambda p: p["accumulator"] <= 100,  # weak or near failure
    "valve": lambda p: p["valve"] < 100,  # any switching lag
}


def hydraulic(cooler: int, target: str = "accumulator", first_labels: int = 50) -> Task:
    """No arm may see the cycle number: the lab ran the same fault schedule in every cooler setting,
    so the position in the schedule gives the answer away (AUC 1.000 from LightGBM)."""
    x, p = _hydraulic_table()
    y = HYDRAULIC_TARGETS[target](p).to_numpy(int)
    x = x.copy()
    x["setting"] = p["cooler"].map({3: "cooler_3", 20: "cooler_20", 100: "cooler_100"})
    x["cycle_in_setting"] = x.groupby("setting").cumcount()
    base = [c for c in x if c not in ("setting", "cycle_in_setting")]
    means = [f"{s}_mean" for s in SENSORS]
    past = x.groupby("setting")[means].transform(lambda s: s.rolling(10, min_periods=1).mean())
    x = pd.concat([x, (x[means] - past).add_suffix("_vs_last10"), past.add_suffix("_last10")], axis=1)
    rolling = [c for c in x if c.endswith(("_vs_last10", "_last10"))]
    new = np.flatnonzero(p["cooler"] == cooler)
    tr, st = np.r_[np.flatnonzero(p["cooler"] != cooler), new[:first_labels]], new[first_labels:]
    # Consecutive cycles repeat one fault setting, so ten in a row are one block.
    return Task(f"rig_{target}", f"cooler{cooler}", x.iloc[tr].reset_index(drop=True), y[tr],
                x.iloc[st].reset_index(drop=True), y[st], base, rolling,
                {"group_col": "setting"}, np.arange(len(st)) // 10)


# --- 2. Steel plant: which 15-minute slots of the next day exceed the peak-power limit ----------


def steel(month: int) -> Task:
    z = _download(STEEL_URL, DATA / "raw" / "steel.zip")
    with zipfile.ZipFile(z) as f:
        d = pd.read_csv(f.open("Steel_industry_data.csv"), encoding="utf-8-sig")
    # The file stamps the last slot of each day as 00:00 of the same day. Rows are in order, so count.
    t = pd.Series(pd.date_range("2018-01-01 00:15", periods=len(d), freq="15min"))
    u = d["Usage_kWh"]
    day = u.shift(96)  # nothing younger than 24 h is known when the next day is planned
    x = pd.DataFrame({
        "slot_start": t, "minute": t.dt.hour * 60 + t.dt.minute, "weekday": t.dt.dayofweek,
        "usage_1d": day, "usage_2d": u.shift(192), "usage_7d": u.shift(672),
        "r_mean_2h": day.rolling(8).mean(), "r_mean_24h": day.rolling(96).mean(),
        "r_max_24h": day.rolling(96).max(), "r_std_24h": day.rolling(96).std(),
        "r_mean_7d": day.rolling(672).mean(),
    })
    start = pd.Timestamp(2018, month, 1)
    tr = ((t >= "2018-01-16") & (t < start)).to_numpy()
    st = ((t >= start + pd.DateOffset(days=1)) & (t < start + pd.DateOffset(months=1))).to_numpy()
    y = (u > u[tr].quantile(0.9)).to_numpy(int)
    x["slot"] = np.arange(len(x))
    base = ["minute", "weekday", "usage_1d", "usage_2d", "usage_7d"]
    return Task("steel_peak", f"month{month:02d}", x[tr].reset_index(drop=True), y[tr],
                x[st].reset_index(drop=True), y[st], base, [c for c in x if c.startswith("r_")],
                {"time_col": "slot"}, t[st].dt.dayofyear.to_numpy())


# --- Replication only: is the room occupied, in a recording period the model has not seen ---------


def _thin(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return d if len(d) <= n else d.iloc[np.linspace(0, len(d) - 1, n).astype(int)]


def occupancy(period: int, first_labels: int = 50, n_old: int = 1500, n_stream: int = 3000) -> Task:
    """Three separate recordings are the groups. The first labels stop before the first change, so
    they all belong to one class, as on the rig. No arm sees the date."""
    z = _download(OCCUPANCY_URL, DATA / "raw" / "occupancy.zip")
    parts = []
    with zipfile.ZipFile(z) as f:
        for i, name in enumerate(("datatest.txt", "datatraining.txt", "datatest2.txt"), 1):
            d = pd.read_csv(f.open(name)).reset_index(drop=True)
            parts.append(d.assign(setting=f"period_{i}"))
    new, old = parts[period - 1], [_thin(d, n_old) for i, d in enumerate(parts, 1) if i != period]
    y_new = new["Occupancy"].to_numpy()
    k = min(first_labels, int((y_new != y_new[0]).argmax()))
    tr, st = pd.concat([*old, new[:k]]), _thin(new[k:], n_stream)
    # Named like the rig's columns, so both datasets run through the same code.
    tr, st = (d.assign(cycle_in_setting=np.arange(len(d))) for d in (tr, st))
    base = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
    return Task("occupancy", f"period{period}", tr.reset_index(drop=True), tr["Occupancy"].to_numpy(int),
                st.reset_index(drop=True), st["Occupancy"].to_numpy(int), base, [], {"group_col": "setting"},
                np.arange(len(st)) // 10)


# --- 3. Citi Bike: which check-out is about to empty its station --------------------------------


def bikes(day: str, n_train: int = 100_000, n_stream: int = 4_000) -> Task:
    f = DATA / f"bikes_{day}_{n_train}_{n_stream}.parquet"
    src = Path(os.environ.get("DOOR1_PARQUET", ROOT.parent / "door1_go_big" / "data" / "parquet"))
    if not f.exists() and not (src / "train_pool.parquet").exists():
        # The repo ships only the answers (stations are numbered): enough to redraw, not to fit again.
        a = pd.read_csv(ROOT / "outputs" / "bikes_answers.csv").query("day == @day").reset_index(drop=True)
        return Task("bikes", day, a.iloc[:0], np.array([], int), a, a["empty_within_60m"].to_numpy(int), [], [],
                    {"group_col": "station_code", "group_time_col": "minute"}, a["station"].to_numpy())
    if not f.exists():
        import duckdb

        con = duckdb.connect()
        con.execute("SET threads=4; SET memory_limit='4GB'")
        pool = f"read_parquet(['{src}/train_pool.parquet', '{src}/test_pool.parquet'])"
        # A label needs 60 minutes to become known, so training stops 60 minutes before the stream.
        train = con.execute(f"""SELECT * FROM {pool} WHERE started_at < TIMESTAMP '{day} 05:00:00'
            ORDER BY started_at DESC, station_code LIMIT {n_train}""").df()
        live = con.execute(f"""SELECT * FROM {pool} WHERE started_at >= TIMESTAMP '{day} 06:00:00'
            AND started_at < TIMESTAMP '{day} 22:00:00' ORDER BY started_at, station_code""").df()
        live = live.sample(min(n_stream, len(live)), random_state=0)
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([train.assign(live=False), live.assign(live=True)]).sort_values(
            ["live", "started_at"]).to_parquet(f)
    d = pd.read_parquet(f)
    d["minute"] = (d["started_at"] - d["started_at"].min()).dt.total_seconds() / 60
    rolling = ["secs_since_prev_unlock", "recent_ebike_share_5", "past_15m_net", "past_60m_dep", "past_60m_net"]
    base = ["lat", "lon", "capacity", "is_charging", "is_ebike", "is_member", "hour_float", "day_of_week",
            "temp_c", "precip_mm", "wind_kph"]
    a, b = d[~d["live"]].reset_index(drop=True), d[d["live"]].reset_index(drop=True)
    return Task("bikes", day, a, a["y_stockout_crisis_60m"].to_numpy(int), b,
                b["y_stockout_crisis_60m"].to_numpy(int), base, rolling,
                {"group_col": "station_code", "group_time_col": "minute"}, b["station_code"].to_numpy())


PILOT = [
    *[lambda c=c: hydraulic(c) for c in (3, 20, 100)],
    *[lambda m=m: steel(m) for m in (8, 10, 12)],
    *[lambda d=d: bikes(d) for d in ("2026-11-05", "2026-11-14", "2026-11-24")],
]
CONTROLS = [lambda c=c: hydraulic(c, "valve") for c in (3, 20, 100)]
