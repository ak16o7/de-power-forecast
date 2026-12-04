from datetime import timezone

import numpy as np
import pandas as pd

from dpf import backtest_pit, model_id

UTC = timezone.utc
t = pd.Timestamp


def vlog():
    rows = [
        ("a75", "wind_on", "2026-10-05T10:00Z", 1000.0, "2026-10-05T10:45Z"),
        ("a75", "wind_on", "2026-10-05T10:00Z", 1100.0, "2026-10-06T03:00Z"),   # metered revision
        ("a69_da", "wind_on", "2026-10-05T12:00Z", 900.0, "2026-10-04T16:10Z"),
        ("a69_id", "wind_on", "2026-10-05T12:00Z", 950.0, "2026-10-05T06:05Z"),
        ("a69_id", "wind_on", "2026-10-05T12:00Z", 970.0, "2026-10-05T07:45Z"),   # 09:45 local revision
    ]
    df = pd.DataFrame(rows, columns=["stream", "psr", "ts", "mw", "seen_at"])
    for c in ("ts", "seen_at"):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[ns, UTC]")
    return df


def test_lookup_returns_the_version_known_at_issue_time():
    issues = pd.DatetimeIndex([t("2026-10-05T10:30Z"), t("2026-10-05T11:00Z"), t("2026-10-06T04:00Z")])
    y = backtest_pit.lookup(vlog(), "a75", "wind_on", issues)
    out = y(pd.DatetimeIndex([t("2026-10-05T10:00Z")] * 3))
    assert np.isnan(out[0]) and out[1] == 1000.0 and out[2] == 1100.0


def test_intraday_falls_back_to_dayahead_until_seen():
    issues = pd.DatetimeIndex([t("2026-10-05T06:00Z"), t("2026-10-05T07:00Z"), t("2026-10-05T08:00Z")])
    tso = backtest_pit.intraday_or_dayahead(vlog(), "wind_on", issues)
    assert list(tso(pd.DatetimeIndex([t("2026-10-05T12:00Z")] * 3))) == [900.0, 950.0, 970.0]


def test_capacity_comes_from_the_snapshot_taken_by_issue_time():
    def snap(taken, gw):
        return pd.DataFrame({"month": pd.to_datetime(["2026-08-01", "2026-09-01"], utc=True),
                             "type": "Wind onshore", "gw": gw, "seen_at": pd.Timestamp(taken, tz=UTC)})
    snaps = [snap("2026-10-01T04:00", [70.0, 71.0]), snap("2026-11-01T04:00", [70.5, 71.5])]
    issues = pd.DatetimeIndex([t("2026-10-20T12:00Z"), t("2026-11-20T12:00Z")])
    cap = backtest_pit.capacity_asof(snaps, "wind_on", issues)
    out = cap(pd.DatetimeIndex([t("2026-10-20T12:00Z"), t("2026-11-20T12:00Z")]))
    assert list(out) == [70_000.0, 71_500.0]       # Aug from the old snapshot, Sep from the new one


def test_rows_accept_lookups_as_well_as_series():
    idx = pd.date_range("2026-01-01", "2026-01-10", freq="15min", tz=UTC)
    rng = np.random.default_rng(3)
    y = pd.Series(5000 + rng.normal(0, 100, len(idx)), index=idx)
    da, id_, cap = y + 200, y + 100, pd.Series(50_000.0, index=idx)
    issues = pd.date_range("2026-01-05", "2026-01-06", freq="15min", tz=UTC)
    a = model_id.rows(y, da, id_, cap, issues, model_id.EVAL_K)
    as_fn = [lambda ts, s=s: model_id._at(s, ts) for s in (y, da, id_, cap)]
    b = model_id.rows(*as_fn, issues, model_id.EVAL_K)
    pd.testing.assert_frame_equal(a, b)
