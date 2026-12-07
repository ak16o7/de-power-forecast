from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd
import pytest

from dpf import daily, entsoe, openmeteo, record, weather_backfill
from dpf.config import AREAS, MODELS, POINTS
from dpf.store import LocalStore
from tests.fakes import FakeEntsoe, FakeOpenMeteo

UTC = timezone.utc
REAL_ENTSOE, REAL_OM = entsoe.Client, openmeteo.Client


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTSOE_API_KEY", "test-key")
    fake_e = FakeEntsoe()
    fake_o = FakeOpenMeteo()
    monkeypatch.setattr(entsoe, "Client", lambda: REAL_ENTSOE(session=fake_e, min_interval=0))
    monkeypatch.setattr(openmeteo, "Client", lambda budget=None: REAL_OM(budget, session=fake_o))
    monkeypatch.setattr(openmeteo.time, "sleep", lambda s: None)
    monkeypatch.setattr(entsoe.time, "sleep", lambda s: None)
    return LocalStore(tmp_path), fake_e, fake_o, monkeypatch


def at(monkeypatch, iso):
    monkeypatch.setenv("DPF_NOW", iso)


# ---------------------------------------------------------------- recorder
def test_recorder_logs_only_changes_and_compacts(env):
    store, fe, fo, mp = env
    fo.meta_runs = {"dwd_icon_d2": datetime(2026, 9, 29, 9, tzinfo=UTC)}
    at(mp, "2026-09-29T12:07:00Z")
    assert record.run(store) == 0
    parts = store.list("vintages/entsoe/parts/2026-09-29")
    assert len(parts) == 1
    first = store.read_parquet(parts[0])
    assert set(first["stream"]) == {"a75", "a69_da", "a69_id", "a69_current"}
    assert set(first["area"]) == set(AREAS)
    assert set(first["psr"]) == {"solar", "wind_on", "wind_off"}      # B04 gas filtered out
    assert first["seen_at"].notna().all()

    # same data again: nothing new to log
    at(mp, "2026-09-29T12:22:00Z")
    record.run(store)
    assert len(store.list("vintages/entsoe/parts/2026-09-29")) == 2   # new quarter hour only
    second = store.read_parquet(store.list("vintages/entsoe/parts/2026-09-29")[1])
    assert set(second["stream"]) == {"a75"} and second["ts"].min() == pd.Timestamp("2026-09-29T12:15Z")

    # a revision of the day-ahead forecast is logged
    fe.bump["a69_da"] = 50
    at(mp, "2026-09-29T12:37:00Z")
    record.run(store)
    third = store.read_parquet(store.list("vintages/entsoe/parts/2026-09-29")[2])
    assert "a69_da" in set(third["stream"])

    # after midnight yesterday's parts are compacted into one file
    at(mp, "2026-09-30T00:07:00Z")
    record.run(store)
    assert store.list("vintages/entsoe/parts/2026-09-29") == []
    day = store.read_parquet("vintages/entsoe/2026/2026-09-29.parquet")
    assert len(day) == len(first) + len(second) + len(third)
    state = store.read_json("state/record.json")
    assert state["last"]["entsoe"]["compacted_days"] == ["2026-09-29"]


def test_recorder_saves_each_weather_run_once(env):
    store, fe, fo, mp = env
    run = datetime(2026, 9, 29, 9, tzinfo=UTC)
    fo.meta_runs = {"dwd_icon_d2": run}
    at(mp, "2026-09-29T12:07:00Z")
    record.run(store)
    path = "weather/runs/icon_d2/2026-09/20260929T09.parquet"
    df = store.read_parquet(path)
    assert len(df) == len(POINTS) * MODELS["icon_d2"].horizon_h
    assert (df["available_at"] == pd.Timestamp(run) + pd.Timedelta(seconds=5400)).all()
    assert df["source"].eq("live").all()
    n = len(fo.calls)
    at(mp, "2026-09-29T12:22:00Z")
    record.run(store)
    assert len(fo.calls) == n          # no new run, no API call
    state = store.read_json("state/record.json")
    assert any("ecmwf_ifs" in e for e in state["last"]["errors"])  # meta missing is reported, not fatal


def test_recorder_survives_a_failing_area(env):
    store, fe, fo, mp = env
    fe.fail.add(("A75", AREAS["TTG"]))
    at(mp, "2026-09-29T12:07:00Z")
    assert record.run(store) == 0
    df = store.read_parquet(store.list("vintages/entsoe/parts/2026-09-29")[0])
    assert "TTG" not in set(df.loc[df["stream"] == "a75", "area"])
    assert any("a75/TTG" in e for e in store.read_json("state/record.json")["last"]["errors"])


# ---------------------------------------------------------------- daily ENTSO-E
def test_daily_backfill_is_resumable_and_refreshes_recent(env):
    store, fe, fo, mp = env
    mp.setattr(daily, "ENTSOE_HISTORY_START", datetime(2026, 6, 1, tzinfo=UTC))
    mp.setattr(daily, "capacity", lambda s, t: {"skipped": True})
    at(mp, "2026-09-29T03:41:00Z")
    fe.no_data_areas.add(AREAS["TBW"])
    daily.run(store, budget_s=3600)
    st = store.read_json("state/daily.json")
    assert st["backfilled"] == ["2026-06", "2026-07"]
    assert st["last"]["entsoe"]["refreshed"] == ["2026-08", "2026-09"]
    df = store.read_parquet("entsoe/a75/DE/2026/2026-06.parquet")
    assert df["ts"].min() == pd.Timestamp("2026-06-01T00:00Z") and len(df) == 30 * 96 * 3
    assert store.read("entsoe/a75/TBW/2026/2026-06.parquet") is None
    assert store.read("README.md").startswith(b"---\nlicense: cc-by-4.0")
    calls = len(fe.calls)
    daily.run(store, budget_s=3600)
    assert len(fe.calls) - calls == 2 * len(daily.STREAMS) * len(AREAS)   # next run: only the recent months again
    status = store.read_json("status.json")
    assert status["health"]["problems"] == []      # grace period on the first day
    at(mp, "2026-09-29T12:00:00Z")
    daily.run(store, budget_s=0)
    assert len(store.read_json("status.json")["health"]["problems"]) == 2   # recorder + backfill never ran


# ---------------------------------------------------------------- weather backfill
def _wb(store, mp, iso, **caps):
    at(mp, iso)
    mp.setattr(weather_backfill, "OM_MINUTE_CAP", 1e9)   # sleep is patched out: never pace in tests
    for k, v in caps.items():
        mp.setattr(weather_backfill, k, v)
    weather_backfill.run(store, max_s=600)
    return store.read_json("state/weather_backfill.json")


def test_weather_backfill_previous_runs_then_single_runs(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("previous_runs", "ecmwf_ifs"), ("single_runs", "icon_d2")))
    mp.setitem(MODELS, "ecmwf_ifs", replace(MODELS["ecmwf_ifs"], previous_runs_from=datetime(2026, 6, 1, tzinfo=UTC)))
    mp.setitem(MODELS, "icon_d2", replace(MODELS["icon_d2"], single_runs_from=datetime(2026, 9, 27, tzinfo=UTC)))
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert st["probe"]["previous_day1_matches_run"]
    assert sorted(store.list("weather/previous_runs/ecmwf_ifs")) == [
        f"weather/previous_runs/ecmwf_ifs/2026/2026-0{m}.parquet" for m in (6, 7, 8)]
    prev = store.read_parquet("weather/previous_runs/ecmwf_ifs/2026/2026-08.parquet")
    lead = prev["valid"] - prev["available_at"]
    assert set(lead.dt.total_seconds() / 3600) == {24 - 8.5, 48 - 8.5}  # never later than the safe bound
    runs = store.list("weather/runs/icon_d2")
    # 2026-09-27 00:00 .. 2026-09-29 06:00 (newest = now - 12 h floored to the 3 h cycle)
    assert len(runs) == 19
    df = store.read_parquet(runs[0])
    assert df["source"].eq("archive").all()
    assert (df["available_at"] - df["run"]).eq(pd.Timedelta(hours=2.5)).all()
    assert st["complete"] is True and st["last"]["stop"] == "complete"
    calls = len(fo.calls)
    st = _wb(store, mp, "2026-09-29T20:47:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert len(fo.calls) == calls        # nothing left to do, nothing fetched
    st = _wb(store, mp, "2026-09-29T21:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert len(fo.calls) == calls + 2    # the 09:00 run is now 12 h old: fetched (onshore + offshore)


def test_weather_backfill_budget_and_resume(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("single_runs", "icon_d2"),))
    mp.setitem(MODELS, "icon_d2", replace(MODELS["icon_d2"], single_runs_from=datetime(2026, 9, 25, tzinfo=UTC)))
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=16 * 5 + 10, OM_DAILY_CAP=10_000)
    assert st["last"]["stop"] == "budget"
    assert len(store.list("weather/runs/icon_d2")) == 5
    assert st["day_used"] == pytest.approx(16 * 5 + 10)   # 10 = one-off probe
    st = _wb(store, mp, "2026-09-29T21:17:00Z", OM_RUN_CAP=16 * 5, OM_DAILY_CAP=16 * 8 + 10)
    assert len(store.list("weather/runs/icon_d2")) == 8   # daily cap hit after 3 more runs
    assert st["day_used"] == pytest.approx(16 * 8 + 10)
    st = _wb(store, mp, "2026-09-30T00:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert st["day"] == "2026-09-30" and st["complete"] is True


def test_weather_backfill_handles_429_unknown_variable_and_archive_start(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("single_runs", "icon_d2"),))
    mp.setitem(MODELS, "icon_d2", replace(MODELS["icon_d2"], single_runs_from=datetime(2026, 9, 20, tzinfo=UTC)))
    fo.reject_vars.add("snow_depth")
    fo.empty_before = datetime(2026, 9, 26, 0, tzinfo=UTC)
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    q = st["queues"]["single_runs/icon_d2"]
    assert q["drop_vars"] == ["snow_depth"]
    assert q["first"].startswith("2026-09-26T00:00")
    df = store.read_parquet(store.list("weather/runs/icon_d2")[0])
    assert "snow_depth" not in df.columns
    fo.rate_limit_after = len(fo.calls)
    store.delete("weather/runs/icon_d2/")
    store.commit("wipe")
    st = _wb(store, mp, "2026-09-29T21:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert st["last"]["stop"].startswith("429") and st["complete"] is False


def test_wrong_request_stops_single_runs_without_marking_runs_missing(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("single_runs", "icon_d2"),))
    mp.setitem(MODELS, "icon_d2", replace(MODELS["icon_d2"], single_runs_from=datetime(2026, 9, 1, tzinfo=UTC)))
    fo.bad_request = "Parameter 'start_hour' must not be set"
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    q = st["queues"]["single_runs/icon_d2"]
    assert q["status"] == "error" and not q.get("unavailable") and not q.get("tried_empty")
    assert len([c for c in fo.calls if "run" in c[1]]) <= 2 + 9   # one run tried (+ probe), not the whole queue


def test_state_from_v01_is_repaired(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("single_runs", "icon_d2"),))
    mp.setitem(MODELS, "icon_d2", replace(MODELS["icon_d2"], single_runs_from=datetime(2026, 9, 28, tzinfo=UTC)))
    store.put_json("state/weather_backfill.json", {"queues": {"single_runs/icon_d2": {
        "unavailable": ["20260928T00"], "tried_empty": {"20260928T03": "2026-09-29T20:00:00+00:00"}, "status": "done"}}})
    store.commit("old state")
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    assert st["schema"] == 2 and "probe" in st
    runs = {p.rsplit("/", 1)[-1][:11] for p in store.list("weather/runs/icon_d2")}
    assert {"20260928T00", "20260928T03"} <= runs


def test_previous_runs_stop_after_three_empty_months(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("previous_runs", "icon_eu"),))
    mp.setitem(MODELS, "icon_eu", replace(MODELS["icon_eu"], previous_runs_from=datetime(2025, 1, 1, tzinfo=UTC)))
    fo.empty_before = datetime(2026, 6, 1, tzinfo=UTC)
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=10_000, OM_DAILY_CAP=10_000)
    q = st["queues"]["previous_runs/icon_eu"]
    assert q["first"].startswith("2026-06-01")
    assert len(store.list("weather/previous_runs/icon_eu")) == 3          # Jun, Jul, Aug
    prev_calls = [c for c in fo.calls if "previous-runs" in c[0] and "icon_eu" == c[1]["models"]]
    assert len(prev_calls) == 2 * (3 + 3)                                  # 3 with data + 3 empty, 2 requests each


def test_missing_cycle_is_learned_and_skipped(env):
    store, fe, fo, mp = env
    mp.setattr(weather_backfill, "BACKFILL_ORDER", (("single_runs", "ecmwf_ifs"),))
    mp.setitem(MODELS, "ecmwf_ifs", replace(MODELS["ecmwf_ifs"], single_runs_from=datetime(2026, 6, 1, tzinfo=UTC)))
    fo.missing_hours = ({6, 18}, datetime(2026, 9, 1, tzinfo=UTC))
    st = _wb(store, mp, "2026-09-29T20:17:00Z", OM_RUN_CAP=100_000, OM_DAILY_CAP=100_000)
    q = st["queues"]["single_runs/ecmwf_ifs"]
    assert set(q["hour_gap"]) == {"06", "18"}
    runs = store.list("weather/runs/ecmwf_ifs")
    # newest run = 29.09. 06 UTC: 00 UTC 121x, 12 UTC 120x since June; 06 UTC 29x, 18 UTC 28x since September
    assert len(runs) == 121 + 120 + 29 + 28
    refused = [c for c in fo.calls if "run" in c[1] and c[1]["run"][11:13] in ("06", "18")
               and c[1]["run"] < "2026-09-01"]
    assert len(refused) <= 2 * 2 * weather_backfill.HOUR_GAP_STOP  # stopped asking, 2 requests per run
    assert "complete" in st["last"]["stop"]


def test_new_stream_is_backfilled_without_refetching_old_ones(env):
    store, fe, fo, mp = env
    mp.setattr(daily, "ENTSOE_HISTORY_START", datetime(2026, 6, 1, tzinfo=UTC))
    mp.setattr(daily, "capacity", lambda s, t: {"skipped": True})
    store.put_json("state/daily.json", {"backfilled": ["2026-06", "2026-07"], "first_run": "2026-09-01T00:00:00Z"})
    store.commit("state from before A18")
    at(mp, "2026-09-29T03:41:00Z")
    daily.run(store, budget_s=3600)
    old_months = [c for c in fe.calls if c["periodStart"].startswith(("202606", "202607"))]
    assert {c.get("processType") for c in old_months} == {"A18"}          # only the new stream
    st = store.read_json("state/daily.json")
    assert st["backfilled_streams"]["a69_current"] == ["2026-06", "2026-07"]
    assert st["backfilled"] == ["2026-06", "2026-07"]
    assert store.read("entsoe/a69_current/DE/2026/2026-06.parquet") is not None


# ---------------------------------------------------------------- monthly squash
class _SquashLog(LocalStore):
    """LocalStore that records tag/squash calls like the HF store would see them."""

    def __init__(self, root, fail_tag=False, tag_survives=True):
        super().__init__(root)
        self.calls, self.tags, self.fail_tag, self.tag_survives = [], set(), fail_tag, tag_survives

    def tag_head(self, tag):
        self.calls.append(("tag", tag))
        if self.fail_tag:
            raise RuntimeError("hub said no")
        self.tags.add(tag)
        return "c0ffee"

    def squash_history(self):
        self.calls.append(("squash",))
        if not self.tag_survives:
            self.tags.clear()
        return True

    def has_tag(self, tag):
        return tag in self.tags


def _quiet_daily(mp):
    mp.setattr(daily, "ENTSOE_HISTORY_START", datetime(2026, 9, 1, tzinfo=UTC))
    mp.setattr(daily, "capacity", lambda s, t: {"skipped": True})


def test_squash_tags_the_head_first_and_records_it(env, tmp_path):
    _, fe, fo, mp = env
    _quiet_daily(mp)
    store = _SquashLog(tmp_path / "s")
    store.put_json(daily.STATE, {"last_squash": "2026-10-30T04:41:24Z"})
    at(mp, "2026-11-29T04:41:30Z")
    daily.run(store, budget_s=3600)
    st = store.read_json(daily.STATE)
    assert store.calls == [("tag", "snapshot-2026-11-29"), ("squash",)]
    assert st["snapshots"] == [{"tag": "snapshot-2026-11-29", "commit": "c0ffee", "at": "2026-11-29T04:41:30Z"}]
    assert st["last_squash"] == "2026-11-29T04:41:30Z" and st["last"]["errors"] == []
    at(mp, "2026-11-29T12:00:00Z")   # same day again: nothing to do
    daily.run(store, budget_s=0)
    assert store.calls == [("tag", "snapshot-2026-11-29"), ("squash",)]


def test_no_tag_no_squash_and_retry_next_run(env, tmp_path):
    _, fe, fo, mp = env
    _quiet_daily(mp)
    store = _SquashLog(tmp_path / "s", fail_tag=True)
    store.put_json(daily.STATE, {"last_squash": "2026-10-30T04:41:24Z"})
    at(mp, "2026-11-29T04:41:30Z")
    daily.run(store, budget_s=3600)
    st = store.read_json(daily.STATE)
    assert store.calls == [("tag", "snapshot-2026-11-29")]          # never squashed untagged
    assert st["last_squash"] == "2026-10-30T04:41:24Z"              # so the next run tries again
    assert any("squash: RuntimeError" in e for e in st["last"]["errors"])


def test_a_tag_lost_in_the_squash_is_reported(env, tmp_path):
    _, fe, fo, mp = env
    _quiet_daily(mp)
    store = _SquashLog(tmp_path / "s", tag_survives=False)
    store.put_json(daily.STATE, {"last_squash": "2026-10-30T04:41:24Z"})
    at(mp, "2026-11-29T04:41:30Z")
    daily.run(store, budget_s=3600)
    assert any("is gone after the squash" in e for e in store.read_json(daily.STATE)["last"]["errors"])


# ---------------------------------------------------------------- overdue / stale weather runs
def test_recorder_asks_for_runs_the_metadata_never_announced(env):
    """30 Nov - 2 Dec 2026: Open-Meteo's metadata stood still for both DWD models for 45 h."""
    store, fe, fo, mp = env
    fo.meta_runs = {"dwd_icon_eu": datetime(2026, 11, 30, 12, tzinfo=UTC)}
    at(mp, "2026-11-30T17:07:00Z")
    assert record.run(store) == 0
    assert store.read_parquet("weather/runs/icon_eu/2026-11/20261130T12.parquet")["source"].eq("live").all()
    at(mp, "2026-12-01T10:07:00Z")                 # metadata still at 12 UTC the day before
    assert record.run(store) == 0                  # newest run now 7 h old: not stale
    df = store.read_parquet("weather/runs/icon_eu/2026-12/20261201T03.parquet")
    assert df["source"].eq("single_run").all()
    assert (df["available_at"] == df["fetched_at"]).all()      # the time we got it, not run + delay
    assert store.read_parquet("weather/runs/icon_eu/2026-12/20261201T00.parquet") is not None
    assert store.read_parquet("weather/runs/icon_eu/2026-11/20261130T21.parquet") is None   # at most 2 per job
    state = store.read_json("state/record.json")
    assert pd.Timestamp(state["last_run"]["icon_eu"]) == pd.Timestamp("2026-12-01T03:00Z")
    assert state["stale"] == {}


def test_stale_weather_model_fails_the_job_and_the_daily_check(env):
    store, fe, fo, mp = env
    fo.meta_runs = {"dwd_icon_eu": datetime(2026, 11, 30, 12, tzinfo=UTC)}
    fo.missing_hours = (set(range(24)), datetime(2027, 1, 1, tzinfo=UTC))   # nothing in the Single Runs API
    at(mp, "2026-11-30T17:07:00Z")
    assert record.run(store) == 0
    at(mp, "2026-11-30T21:22:00Z")                 # 9.4 h: not overdue yet
    assert record.run(store) == 0
    at(mp, "2026-11-30T21:37:00Z")                 # 9.6 h > 3 + 4.5 + 2
    assert record.run(store) == 1
    at(mp, "2026-11-30T21:52:00Z")                 # already reported: no second mail within 3 h
    assert record.run(store) == 0
    at(mp, "2026-12-01T00:37:00Z")
    assert record.run(store) == 1
    state = store.read_json("state/record.json")
    assert state["stale"]["icon_eu"]["newest_run"].startswith("2026-11-30T12")
    assert any("overdue" in e for e in state["last"]["errors"])
    t = datetime(2026, 12, 1, 4, 41, tzinfo=UTC)
    problems = daily.health(store, t, datetime(2026, 9, 1, tzinfo=UTC))["problems"]
    assert any(p.startswith("weather icon_eu: no new run since") for p in problems)


def test_backfilled_runs_of_the_live_period_count_from_when_we_got_them(env):
    store, fe, fo, mp = env
    at(mp, "2026-12-02T12:30:00Z")
    client = openmeteo.Client(openmeteo.Budget(run_cap=1e6, day_left=1e9, minute_cap=1e9))
    runner = weather_backfill.Runner(store, {"queues": {}}, client, datetime(2026, 12, 2, 12, 30, tzinfo=UTC), 600)
    runner.single_runs("icon_eu", {"first": "2026-12-01T21:00:00+00:00"})
    runner.checkpoint(force=True)
    store.commit("test")
    df = store.read_parquet("weather/runs/icon_eu/2026-12/20261202T00.parquet")
    assert df["source"].eq("archive").all() and (df["available_at"] == df["fetched_at"]).all()

    # files written before the fix are restamped once; runs before the live period stay as they are
    def put(path, run, source):
        base = pd.DataFrame({"point": ["BB"], "valid": [pd.Timestamp(run) + pd.Timedelta(hours=30)], "x": [1.0]})
        base.insert(0, "run", pd.Timestamp(run))
        base.insert(1, "available_at", pd.Timestamp(run) + pd.Timedelta(hours=4.5))
        base.insert(2, "fetched_at", pd.Timestamp(run) + pd.Timedelta(hours=13))
        base.insert(3, "source", source)
        store.put_parquet(path, base)
    put("weather/runs/icon_eu/2026-12/20261201T03.parquet", "2026-12-01T03:00Z", "archive")
    put("weather/runs/icon_eu/2026-12/20261201T06.parquet", "2026-12-01T06:00Z", "live")
    put("weather/runs/icon_eu/2026-09/20260920T03.parquet", "2026-09-20T03:00Z", "archive")
    store.commit("old files")
    state = {"queues": {}}
    runner = weather_backfill.Runner(store, state, client, datetime(2026, 12, 7, 12, tzinfo=UTC), 600)
    assert runner.restamp_live() == "done"
    runner.checkpoint(force=True)
    store.commit("restamp")
    a = store.read_parquet("weather/runs/icon_eu/2026-12/20261201T03.parquet")
    assert (a["available_at"] == a["fetched_at"]).all()
    for p in ("weather/runs/icon_eu/2026-12/20261201T06.parquet", "weather/runs/icon_eu/2026-09/20260920T03.parquet"):
        b = store.read_parquet(p)
        assert (b["available_at"] < b["fetched_at"]).all()
    assert state["restamp_live"]["complete"] and runner.restamp_live() == "done"
