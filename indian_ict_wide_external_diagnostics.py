"""Check NSE responses to archived US releases and lagged dollar/rate observations."""

import argparse
import csv
from bisect import bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path

from indian_ict_wide_public_inputs import (
    _stats_bps,
    _write_csv,
    _write_json,
    load_sessions,
    ny_dt,
    run_fomc_diagnostic,
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def news_checks(root, out, sessions):
    opens = [session.open_ts for session in sessions]
    source = read_rows(root / "bls_release_archive.csv")
    summaries = {}
    mapped = []
    for kind in ("cpi", "payrolls"):
        events = []
        for row in source:
            if row["event_type"] != kind:
                continue
            day = date.fromisoformat(row["release_date_ny"])
            hour, minute, _ = map(int, row["release_clock_ny"].split(":"))
            released = ny_dt(day.year, day.month, day.day, hour, minute)
            i = bisect_right(opens, released)
            event = {
                "statement_date": day.isoformat(),
                "first_nse_open_date": sessions[i].trade_date.isoformat() if i < len(sessions) else "",
            }
            events.append(event)
            mapped.append({**row, "release_ts_ny": released.isoformat(),
                           "first_nse_open_date": event["first_nse_open_date"]})
        summaries[kind] = run_fomc_diagnostic(events, sessions, out, kind)
    _write_csv(out / "bls_matched_opens.csv", list(mapped[0]), mapped)
    return summaries


def daily_context(root, sessions):
    public = root / "public"
    usd = sorted(
        (datetime.fromisoformat(r["conservative_avail_ts_ny"]), float(r["dtwexbgs"]))
        for r in read_rows(public / "us_broad_dollar.csv")
    )
    yields = []
    for row in read_rows(public / "treasury_yield_curve.csv"):
        if row["bc_10year"]:
            # A conservative lag, measured from the observation date.
            ready = date.fromisoformat(row["date"]) + timedelta(days=2)
            yields.append((ny_dt(ready.year, ready.month, ready.day, 16, 15), float(row["bc_10year"])))

    out = []
    for label, observations in (("fed_broad_usd", usd), ("us_10y_yield", sorted(yields))):
        dates, values = zip(*observations)
        buckets = {}
        for session in sessions:
            if session.year < 2023 or session.intraday_ret is None:
                continue
            i = bisect_right(dates, session.open_ts) - 1
            if i < 5 or session.open_ts - dates[i] > timedelta(days=16):
                continue
            change = values[i] - values[i - 5]
            direction = "rising" if change > 0 else "falling" if change < 0 else "flat"
            buckets.setdefault((session.year, direction), []).append(session.intraday_ret)
        for (year, direction), returns in sorted(buckets.items()):
            out.append({"series": label, "year": year, "prior_5_observations": direction, **_stats_bps(returns)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Existing external_data directory.")
    args = parser.parse_args()
    out = args.out / "news_and_intermarket"
    out.mkdir(exist_ok=True)
    sessions = load_sessions(Path("indian_data/hourly_1h/NIFTYBEES.csv"))
    news = news_checks(args.out, out, sessions)
    context = daily_context(args.out, sessions)
    _write_csv(out / "lagged_context_nse_intraday.csv", list(context[0]), context)
    _write_json(out / "summary.json", {
        "news": news, "lagged_context": context,
        "scope": "Raw benchmark diagnostics. News results measure the gap to the first later NSE open. "
                 "Dollar and yield results use NSE open-to-close returns after progressively available "
                 "observations. The broad dollar index is a proxy. Archival rates can be revised.",
    })
    for kind, result in news.items():
        print(f"{kind}: {result['event']['n']} first-later-open observations")
    print(f"Intermarket: {len(context)} series/year/direction rows")


if __name__ == "__main__":
    main()
