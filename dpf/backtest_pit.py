"""Point-in-time check of intraday v2 over the window the recorder covers.

backtest-id runs on archived data: today's metered actuals, the final A40, capacity from
today's table, monthly cuts on target time. Since 2026-09-30 the recorder keeps every
version with the time it was first seen (vintages/), so the same model can be fed exactly
what was public at issue time and scored against the A18 as it stood then.

Four runs on the same issue times, each removing one shortcut:
  final    like backtest-id
  actuals  + actuals as recorded at issue time
  tso      + A01/A40 as recorded at issue time (A01 until the A40 has been seen)
  pit      + capacity from the snapshot of the day, training labels older than every test issue

Benchmarks are point-in-time in every run: A18 as recorded at issue time, the same with its
recent mean error removed, and the TSO forecast plus its last known error. The recorder runs
every 15 min, so its A18 can be one cycle behind what was public; `a18_plus15` looks it up
15 min later and gives the TSO the benefit of the doubt. Targets are the archived metered
actuals, as in backtest-id.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import baseline, model_id
from .config import UTC
from .model_da import capacity_known
from .store import Store
from .util import iso, month_start, now
from .vintage import asof_join

LOG = logging.getLogger(__name__)

PIT_FROM = datetime(2026, 10, 1, tzinfo=UTC)      # first full month with the recorder running
CLEAN_CUT = pd.Timedelta(hours=10)                # labels known before the first test issue (T - 8 h)
REPORT = "reports/model_id_pit.json"
PREDICTIONS = "reports/model_id_pit.parquet"
RUNS = ("final", "actuals", "tso", "pit")
Q = model_id.Q


def load_vintages(store: Store, area: str = "DE") -> pd.DataFrame:
    frames = [store.read_parquet(p) for p in store.list("vintages/entsoe") if p.endswith(".parquet")]
    log = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)
    log = log[log["area"] == area].drop_duplicates()
    for col in ("ts", "seen_at"):
        log[col] = pd.to_datetime(log[col], utc=True).astype("datetime64[ns, UTC]")
    return log[["stream", "psr", "ts", "mw", "seen_at"]]


def lookup(log: pd.DataFrame, stream: str, psr: str, issues: pd.DatetimeIndex):
    """ts -> value of (stream, psr, ts) as recorded at or before the matching issue time."""
    part = log[(log["stream"] == stream) & (log["psr"] == psr)][["ts", "mw", "seen_at"]]

    def at(ts):
        q = pd.DataFrame({"ts": pd.DatetimeIndex(ts).astype("datetime64[ns, UTC]"),
                          "issue_time": pd.DatetimeIndex(issues).astype("datetime64[ns, UTC]")})
        return asof_join(q, part, by=["ts"])["mw"].to_numpy(dtype="float64")
    return at


def intraday_or_dayahead(log: pd.DataFrame, psr: str, issues: pd.DatetimeIndex):
    """A40 as recorded by issue time; A01 while the A40 of that day has not been seen yet."""
    id_, da = lookup(log, "a69_id", psr, issues), lookup(log, "a69_da", psr, issues)

    def at(ts):
        v = id_(ts)
        return np.where(np.isnan(v), da(ts), v)
    return at


def load_snapshots(store: Store) -> list[pd.DataFrame]:
    snaps = []
    for p in store.list("capacity/snapshots"):
        s = store.read_parquet(p) if p.endswith(".parquet") else None
        if s is not None and not s.empty:
            s = s.assign(month=pd.to_datetime(s["month"], utc=True), seen_at=pd.to_datetime(s["seen_at"], utc=True))
            snaps.append(s)
    return sorted(snaps, key=lambda s: s["seen_at"].max())


def capacity_asof(snaps: list[pd.DataFrame], tech: str, issues: pd.DatetimeIndex):
    """t -> capacity of the month two months before t, from the last snapshot taken by issue time."""
    name = baseline.CAPACITY_TYPE[tech]
    taken = pd.DatetimeIndex([s["seen_at"].max() for s in snaps])
    which = taken.searchsorted(issues, side="right") - 1

    def at(t):
        back = pd.DatetimeIndex(t) - pd.DateOffset(months=2)
        mon = (back - pd.to_timedelta(back.day - 1, unit="D")).normalize()
        out = np.full(len(mon), np.nan)
        for i in np.unique(which[which >= 0]):
            gw = snaps[i][snaps[i]["type"] == name].set_index("month")["gw"].sort_index()
            sel = which == i
            out[sel] = gw.reindex(mon[sel], method="ffill").to_numpy() * 1000
        return out
    return at


def bias_corrected(res: pd.DataFrame) -> pd.Series:
    """A18 minus its mean error over the last four weeks, per lead; errors of a day count from D+2 on."""
    day = res["target"].dt.floor("D")
    err = res["a18"] - res["y"]
    out = pd.Series(np.nan, index=res.index)
    for _, i in res.groupby("k").groups.items():
        daily = err.loc[i].groupby(day.loc[i]).mean()
        bias = daily.shift(2).rolling(28, min_periods=7).mean()
        out.loc[i] = res.loc[i, "a18"] - day.loc[i].map(bias)
    return out


def backtest(store: Store, start: datetime, end: datetime) -> pd.DataFrame:
    idx = pd.date_range(model_id.TRAIN_FROM - pd.Timedelta(days=2), end + pd.Timedelta(hours=9), freq="15min")
    actual = baseline.load(store, "a75").reindex(idx)
    da = baseline.load(store, "a69_da").reindex(idx)
    id_ = baseline.load(store, "a69_id").reindex(idx)
    cap = capacity_known(store, idx)
    log, snaps = load_vintages(store), load_snapshots(store)
    issues = pd.date_range(pd.Timestamp(start) - pd.Timedelta(hours=8), end, freq="15min", inclusive="left")
    test_months = list(pd.date_range(month_start(start), end, freq="MS", inclusive="left"))
    hourly = pd.date_range(model_id.TRAIN_FROM, test_months[-1], freq="h", inclusive="left")
    out = []
    for tech in model_id.TECHS:
        y_rec = lookup(log, "a75", tech, issues)
        tso_rec = intraday_or_dayahead(log, tech, issues)
        da_rec = lookup(log, "a69_da", tech, issues)
        inputs = {
            "final": (actual[tech], da[tech], id_[tech], cap[tech]),
            "actuals": (y_rec, da[tech], id_[tech], cap[tech]),
            "tso": (y_rec, da_rec, tso_rec, cap[tech]),
            "pit": (y_rec, da_rec, tso_rec, capacity_asof(snaps, tech, issues)),
        }
        test = {run: model_id.rows(*inputs[run], issues, model_id.EVAL_K) for run in RUNS}
        res = test["pit"][["issue", "target", "k", "tso_best", "tso_last_error"]].copy()
        res["y"] = model_id._at(actual[tech], pd.DatetimeIndex(res["target"]))
        a18, a18_later = lookup(log, "a69_current", tech, issues), lookup(log, "a69_current", tech, issues + Q)
        res["a18"] = np.concatenate([a18(issues + k * Q) for k in model_id.EVAL_K])     # rows() order: k, then issue
        res["a18_plus15"] = np.concatenate([a18_later(issues + k * Q) for k in model_id.EVAL_K])
        res["a18_bc"] = bias_corrected(res)
        res["actual_late"] = test["pit"]["y_last_cf"].isna().to_numpy()
        train_all = model_id.rows(actual[tech], da[tech], id_[tech], cap[tech], hourly, model_id.TRAIN_K)
        for i, m in enumerate(test_months):
            nxt = test_months[i + 1] if i + 1 < len(test_months) else pd.Timestamp(end)
            sel = ((res["target"] >= m) & (res["target"] < nxt)).to_numpy()
            standard = model_id.fit(train_all[train_all["target"] < m])
            clean = model_id.fit(train_all[train_all["target"] < m - CLEAN_CUT])
            for run in RUNS:
                model = clean if run == "pit" else standard
                res.loc[sel, f"p50_{run}"] = model_id.predict(model, test[run][sel])
            LOG.info("point-in-time %s %s done", tech, f"{m:%Y-%m}")
        res["tech"] = tech
        out.append(res[(res["target"] >= pd.Timestamp(start)) & (res["target"] < pd.Timestamp(end))])
    res = pd.concat(out, ignore_index=True)
    res["tech"] = res["tech"].astype("string")
    return res


def _compare(g: pd.DataFrame, bench: str, c_of) -> dict:
    g = g.dropna(subset=["y", "p50_pit", bench])
    c = c_of(g)
    em, eb = (g["p50_pit"] - g["y"]).to_numpy() / c, (g[bench] - g["y"]).to_numpy() / c
    t = model_id.paired_t(g["target"], em, eb)
    return {"n": int(len(g)), "model_nmae_pct": round(float(np.abs(em).mean() * 100), 3),
            "bench_nmae_pct": round(float(np.abs(eb).mean() * 100), 3),
            "skill": round(float(1 - np.abs(em).mean() / np.abs(eb).mean()), 3),
            "t": round(t, 1), "verdict": model_id.verdict(t)}


def score(res: pd.DataFrame, cap_eval: pd.DataFrame) -> list[dict]:
    out = []
    for (tech, k), g in res.groupby(["tech", "k"]):
        def c_of(h, tech=tech):
            return cap_eval[tech].reindex(pd.DatetimeIndex(h["target"])).to_numpy()
        row = {"tech": tech, "lead_min": int(15 * k), "days": int(g["target"].dt.date.nunique()),
               "vs_a18_at_issue": _compare(g, "a18", c_of),
               "vs_a18_15min_later": _compare(g, "a18_plus15", c_of),
               "vs_a18_bias_corrected": _compare(g, "a18_bc", c_of),
               "vs_tso_last_error": _compare(g, "tso_last_error", c_of),
               "actual_late_share": round(float(g["actual_late"].mean()), 3)}
        h = g.dropna(subset=["y", *[f"p50_{r}" for r in RUNS]])
        ch = c_of(h)
        row["shortcuts_nmae_pct"] = {r: round(float(((h[f"p50_{r}"] - h["y"]).abs() / ch).mean() * 100), 3)
                                     for r in RUNS}
        out.append(row)
    return out


def run(store: Store) -> int:
    t = now()
    end = datetime(t.year, t.month, t.day, tzinfo=UTC) - timedelta(days=1)   # metered actuals lag a day
    res = backtest(store, PIT_FROM, end)
    cap_eval = baseline.capacity_mw(store, pd.DatetimeIndex(res["target"].unique()).sort_values())
    report = {
        "generated_at": iso(t),
        "test_period": {"from": iso(PIT_FROM), "to": iso(end)},
        "method": {
            "runs": "final = backtest-id; actuals, tso, pit remove one shortcut each (see module docstring)",
            "a18_at_issue": "A18 as recorded at issue time; rows without a public A18 then are left out",
            "a18_15min_later": "same, looked up 15 min after issue time (recorder cycle), in the TSO's favour",
            "a18_bias_corrected": "A18 at issue time minus its mean error over the four weeks up to D-2",
            "rows": "each comparison uses every row where both sides exist; late actuals are not dropped",
            "target": "archived metered actuals (A75)",
            "significance": "paired test on daily mean absolute errors, autocorrelation-adjusted; |t| > 2",
        },
        "scores": score(res, cap_eval),
    }
    store.put_json(REPORT, report)
    store.put_parquet(PREDICTIONS, res)
    store.commit(f"point-in-time intraday check {t:%Y-%m-%d}")
    for r in report["scores"]:
        a, b = r["vs_a18_at_issue"], r["vs_a18_15min_later"]
        LOG.info("%-8s %3d min  model %.3f %%  A18 %.3f %% (%+.1f %%, t %.1f)  A18+15 %.3f %% (%+.1f %%, t %.1f)  %s",
                 r["tech"], r["lead_min"], a["model_nmae_pct"], a["bench_nmae_pct"], -100 * a["skill"], a["t"],
                 b["bench_nmae_pct"], -100 * b["skill"], b["t"], r["shortcuts_nmae_pct"])
    return 0
