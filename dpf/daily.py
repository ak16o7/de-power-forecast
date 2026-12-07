"""Daily job: consolidated ENTSO-E history, installed capacity, dataset card, health.

- Month files of A75 actuals and A69 day-ahead / intraday forecasts, DE + 4 control
  areas. The last 35 days are fetched again every day because TSOs replace
  provisional actuals with metered values.
- Missing months back to 2024-01 are backfilled, a time budget per run, resumable.
- Installed capacity (energy-charts, monthly) is kept as dated snapshots because
  it gets revised as late registrations come in.
- Health: fails the workflow (one e-mail a day at most) if the recorder or the
  weather backfill have been silent for too long.
"""
from __future__ import annotations

import logging
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from . import entsoe
from .config import AREAS, ENERGY_CHARTS_CAPACITY, ENTSOE_HISTORY_START, USER_AGENT, UTC
from .store import Store
from .util import berlin_midnight, iso, months, next_month, now, parse_iso

LOG = logging.getLogger(__name__)

STATE = "state/daily.json"
SNAPSHOT_TAG = "snapshot-{t:%Y-%m-%d}"   # one per monthly squash
STREAMS = {"a75": None, "a69_da": "A01", "a69_id": "A40",
           # final archived version of the TSO's continuously updated forecast (see model_id)
           "a69_current": "A18"}
LEGACY_STREAMS = ("a75", "a69_da", "a69_id")   # tracked in state["backfilled"] before per-stream bookkeeping
REFRESH_DAYS = 35


def entsoe_client() -> entsoe.Client:
    client = entsoe.Client()
    client.min_interval = 0.5   # <= 120 requests/min: the recorder shares the 400/min ENTSO-E limit
    return client


def month_path(stream: str, area: str, m: datetime) -> str:
    return f"entsoe/{stream}/{area}/{m:%Y}/{m:%Y-%m}.parquet"


def fetch_month(client: entsoe.Client, stream: str, area: str, m: datetime, until: datetime) -> pd.DataFrame:
    end = min(next_month(m), until)
    process = STREAMS[stream]
    df = client.actual(area, m, end) if process is None else client.forecast(area, process, m, end)
    df["fetched_at"] = pd.Timestamp(datetime.now(UTC)).floor("s")
    for c in ("area", "psr"):
        df[c] = df[c].astype("string")
    return df.sort_values(["psr", "ts"]).reset_index(drop=True)


def entsoe_months(store: Store, t: datetime, state: dict, client: entsoe.Client,
                  errors: list[str], budget_s: float) -> dict:
    t0 = time.monotonic()
    until = berlin_midnight(t, 2)  # end of tomorrow (Berlin): A69 day-ahead reaches into it
    recent = set(months(t - timedelta(days=REFRESH_DAYS), until))
    legacy = set(state.get("backfilled", []))
    done = {s: set(state.get("backfilled_streams", {}).get(s, legacy if s in LEGACY_STREAMS else []))
            for s in STREAMS}
    history = list(reversed(months(ENTSOE_HISTORY_START, min(recent))))
    todo = [(m, True, list(STREAMS)) for m in sorted(recent)]
    todo += [(m, False, [s for s in STREAMS if f"{m:%Y-%m}" not in done[s]]) for m in history]
    todo = [x for x in todo if x[2]]
    written, stopped = 0, False

    def save_state():
        state["backfilled_streams"] = {s: sorted(v) for s, v in done.items()}
        state["backfilled"] = sorted(set.intersection(*(done[s] for s in LEGACY_STREAMS)))

    for m, is_recent, streams in todo:
        if time.monotonic() - t0 > budget_s:
            stopped = True
            break
        for stream in streams:
            stream_ok = True
            for area in AREAS:
                try:
                    df = fetch_month(client, stream, area, m, until)
                except Exception as exc:
                    stream_ok = False
                    errors.append(entsoe.mask(f"{stream}/{area}/{m:%Y-%m}: {type(exc).__name__}: {exc}")[:300])
                    continue
                if df.empty:
                    continue
                path = month_path(stream, area, m)
                old = store.read_parquet(path) if is_recent else None
                if old is not None:  # a short answer must not erase points we already have
                    df = (pd.concat([old, df], ignore_index=True)
                          .drop_duplicates(["area", "psr", "ts"], keep="last")
                          .sort_values(["psr", "ts"]).reset_index(drop=True))
                store.put_parquet(path, df)
                written += 1
            if stream_ok and not is_recent:
                done[stream].add(f"{m:%Y-%m}")
        if store.pending >= 30:
            save_state()
            store.put_json(STATE, state)
            store.commit(f"entsoe months up to {m:%Y-%m}")
    save_state()
    missing = [f"{s}/{m:%Y-%m}" for m in history for s in STREAMS if f"{m:%Y-%m}" not in done[s]]
    return {"files_written": written, "requests": client.requests, "refreshed": sorted(f"{m:%Y-%m}" for m in recent),
            "backfill_missing": missing, "stopped_on_time_budget": stopped}


def capacity(store: Store, t: datetime) -> dict:
    r = requests.get(ENERGY_CHARTS_CAPACITY, params={"country": "de", "time_step": "monthly",
                                                     "installation_decommission": "false"},
                     headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    j = r.json()
    month = pd.to_datetime(pd.Series(j["time"]), format="%m.%Y", utc=True)
    rows = []
    for pt in j["production_types"]:
        for m, v in zip(month, pt["data"]):
            if v is not None:
                rows.append((m, pt["name"], float(v)))
    df = pd.DataFrame(rows, columns=["month", "type", "gw"])
    df["type"] = df["type"].astype("string")
    prev = store.read_parquet("capacity/latest.parquet")
    same = prev is not None and prev[["month", "type", "gw"]].reset_index(drop=True).equals(df)
    if not same:
        snap = df.assign(seen_at=pd.Timestamp(t).floor("s"))
        store.put_parquet("capacity/latest.parquet", snap)
        store.put_parquet(f"capacity/snapshots/{t:%Y-%m-%d}.parquet", snap)
    return {"changed": not same, "types": sorted(df["type"].unique().tolist()), "last_month": str(month.max().date())}


def health(store: Store, t: datetime, since: datetime) -> dict:
    rec = store.read_json("state/record.json", default={}) or {}
    wb = store.read_json("state/weather_backfill.json", default={}) or {}
    rec_ok, wb_run = parse_iso(rec.get("last_ok")), parse_iso((wb.get("last") or {}).get("finished"))
    problems = []
    grace = t - since < timedelta(hours=6)   # first day: the other jobs may not have run yet
    if (rec_ok is None and not grace) or (rec_ok is not None and t - rec_ok > timedelta(hours=3)):
        problems.append(f"recorder: no successful run since {iso(rec_ok)}")
    if not wb.get("complete") and ((wb_run is None and not grace) or
                                   (wb_run is not None and t - wb_run > timedelta(hours=26))):
        problems.append(f"weather backfill: no run since {iso(wb_run)}")
    for name, s in (rec.get("stale") or {}).items():
        problems.append(f"weather {name}: no new run since {s.get('newest_run')} ({s.get('age_h')} h)")
    return {"recorder_last_ok": iso(rec_ok), "weather_backfill_last_run": iso(wb_run),
            "weather_backfill_progress": wb.get("progress"), "problems": problems}


def dataset_card(store: Store) -> bool:
    card = (Path(__file__).parent / "dataset_card.md").read_bytes()
    if store.read("README.md") == card:
        return False
    store.put("README.md", card)
    return True


def run(store: Store, budget_s: float = 1500) -> int:
    t = now()
    state = store.read_json(STATE, default={}) or {}
    errors: list[str] = []
    summary: dict = {"started": iso(t)}
    last_squash = parse_iso(state.get("last_squash"))
    if last_squash is None or t - last_squash > timedelta(days=30):
        # ~200 commits a day would otherwise pile up on main. Before the squash the head
        # is tagged: the tag keeps that commit and all its ancestors, so every revision a
        # consumer recorded since the previous squash (e.g. de-power-spread's signals)
        # stays resolvable by its hash. No tag, no squash: a failure retries next run.
        try:
            tag = SNAPSHOT_TAG.format(t=t)
            head = store.tag_head(tag)
            if store.squash_history():
                summary["squashed"] = True
                if not store.has_tag(tag):
                    errors.append(f"squash: tag {tag} is gone after the squash; revisions before {iso(t)} are lost")
            if head:
                state.setdefault("snapshots", []).append({"tag": tag, "commit": head, "at": iso(t)})
                summary["snapshot"] = tag
            state["last_squash"] = iso(t)
        except Exception as exc:
            errors.append(f"squash: {type(exc).__name__}: {str(exc)[:200]}")
    for name, fn in (("entsoe", lambda: entsoe_months(store, t, state, entsoe_client(), errors, budget_s)),
                     ("capacity", lambda: capacity(store, t)),
                     ("dataset_card", lambda: dataset_card(store))):
        try:
            summary[name] = fn()
        except Exception as exc:
            errors.append(entsoe.mask(f"{name}: {type(exc).__name__}: {exc}")[:300])
            LOG.error(entsoe.mask(traceback.format_exc()))
    state.setdefault("first_run", iso(t))
    summary["health"] = health(store, t, parse_iso(state["first_run"]))
    summary["finished"] = iso(datetime.now(UTC))
    summary["errors"] = errors
    state["last"] = summary
    store.put_json(STATE, state)
    store.put_json("status.json", {"updated": summary["finished"], "health": summary["health"],
                                   "entsoe_backfill_missing_months": len((summary.get("entsoe") or {}).get("backfill_missing", [])),
                                   "errors_today": errors})
    store.commit(f"daily {t:%Y-%m-%d}")
    for e in errors:
        LOG.warning(e)
    LOG.info("daily summary: %s", {k: v for k, v in summary.items() if k != "errors"})
    return 1 if summary["health"]["problems"] or len(errors) > 5 else 0
