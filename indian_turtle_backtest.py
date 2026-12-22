"""Long-only Turtle System 2 daily backtest on the local NSE cash data."""
from dataclasses import dataclass
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "indian_data"
OUT = ROOT / "output" / "indian_turtle"
STARTING_CASH = 1_000_000
MIN_TURNOVER = 50_000_000
UNIT_WEIGHT = 0.025
COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_daily(path):
    frame = pd.read_csv(path, usecols=COLUMNS)
    frame["Date"] = frame["Date"].str[:10]
    frame = frame.groupby("Date").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    prices = frame[["Open", "High", "Low", "Close"]]
    valid = (
        np.isfinite(prices).all(axis=1)
        & prices.gt(0).all(axis=1)
        & prices.max(axis=1).eq(frame.High)
        & prices.min(axis=1).eq(frame.Low)
        & frame.Volume.gt(0)
    )
    return frame.loc[valid]


def combined_daily(symbol):
    parts = []
    for folder in ("daily_1d", "hourly_1h"):
        path = DATA / folder / f"{symbol}.csv"
        if path.exists():
            parts.append(load_daily(path))
    frame = pd.concat(parts)
    return frame.loc[~frame.index.duplicated(keep="first")].sort_index()


def load_market(excluded=()):
    benchmark = combined_daily("NIFTYBEES")
    paths = {path.stem for folder in ("daily_1d", "hourly_1h") for path in (DATA / folder).glob("*.csv")}
    instruments = pd.read_csv(DATA / "instruments_filtered.csv")
    normal = instruments.loc[instruments.security_type.eq("NORMAL"), "trading_symbol"]
    symbols = sorted((paths & set(normal)) - set(excluded))
    dates = benchmark.index
    bars = np.full((len(dates), len(symbols), 6), np.nan, dtype=np.float32)
    usable = 0
    for idx, symbol in enumerate(symbols):
        frame = combined_daily(symbol).reindex(dates).dropna()
        if frame.empty:
            continue
        usable += 1
        prior_close = frame.Close.shift()
        true_range = pd.concat(
            [frame.High - frame.Low, (frame.High - prior_close).abs(), (frame.Low - prior_close).abs()],
            axis=1,
        ).max(axis=1)
        # Seed the Turtle N recursion with the first 20 true ranges.
        n = true_range.copy()
        n.iloc[:19] = np.nan
        if len(n) >= 20:
            n.iloc[19] = true_range.iloc[:20].mean()
        n = n.ewm(alpha=1 / 20, adjust=False).mean().shift()
        entry = frame.High.rolling(55).max().shift()
        exit_level = frame.Low.rolling(20).min().shift()
        turnover = (frame.Close * frame.Volume).rolling(20).median().shift()
        score = turnover.where(frame.Close.gt(entry) & turnover.ge(MIN_TURNOVER) & n.gt(0))
        bars[dates.get_indexer(frame.index), idx] = np.column_stack(
            [frame.Open, frame.Low, frame.Close, n, exit_level, score]
        )
    print(f"{usable} symbols with usable data, {dates[0]} to {dates[-1]}, {len(dates)} sessions", flush=True)
    return dates, symbols, bars, benchmark


@dataclass
class Position:
    quantity: int
    units: int
    n: float
    last_fill: float
    stop: float
    mark: float
    mark_date: str


def simulate(dates, symbols, bars, cost):
    cash = equity = STARTING_CASH
    holdings = {}
    orders = []
    fills = []
    daily = []

    def sell(idx, price, reason):
        nonlocal cash
        position = holdings.pop(idx)
        value = position.quantity * price
        cash += value * (1 - cost)
        fills.append((date, symbols[idx], "sell", reason, position.quantity, price, value * cost))

    for date, session in zip(dates, bars, strict=True):
        opens, lows, closes, volatility, exit_levels, scores = session.T
        exits = {idx for idx, action, _ in orders if action == "exit"}
        for idx, position in list(holdings.items()):
            price = float(opens[idx])
            if np.isfinite(price) and (price <= position.stop or idx in exits):
                sell(idx, price, "gap_stop" if price <= position.stop else "channel_exit")

        for idx, action, signal_n in orders:
            position = holdings.get(idx)
            if action == "exit" or (action == "add" and position is None):
                continue
            price = float(opens[idx])
            if not np.isfinite(price):
                continue
            if position is not None and price < position.last_fill + 0.5 * position.n:
                continue
            n = signal_n if position is None else position.n
            quantity = min(
                floor(equity * 0.01 / n),
                floor(equity * UNIT_WEIGHT / price),
                floor(cash / (price * (1 + cost))),
            )
            if quantity <= 0:
                continue
            value = quantity * price
            cash -= value * (1 + cost)
            if position is None:
                holdings[idx] = Position(quantity, 1, n, price, price - 2 * n, price, date)
            else:
                position.quantity += quantity
                position.units += 1
                position.last_fill = price
                position.stop = max(position.stop, price - 2 * n)
            fills.append((date, symbols[idx], "buy", action, quantity, price, value * cost))

        orders = []
        adds = []
        for idx, position in list(holdings.items()):
            if lows[idx] <= position.stop:
                sell(idx, position.stop, "intraday_stop")
                continue
            close = float(closes[idx])
            if not np.isfinite(close):
                if idx in exits:
                    orders.append((idx, "exit", 0.0))
                continue
            position.mark = close
            position.mark_date = date
            if close < exit_levels[idx]:
                orders.append((idx, "exit", 0.0))
            elif position.units < 4 and close >= position.last_fill + 0.5 * position.n:
                adds.append((idx, "add", position.n))

        orders.extend(adds)
        candidates = np.flatnonzero(np.isfinite(scores))
        for idx in candidates[np.argsort(-scores[candidates], kind="stable")]:
            if idx not in holdings:
                orders.append((idx, "entry", float(volatility[idx])))

        equity = cash + sum(position.quantity * position.mark for position in holdings.values())
        assert cash >= -0.01 and np.isfinite(equity)
        stale = sum(p.quantity * p.mark for p in holdings.values() if p.mark_date != date)
        daily.append((date, equity, cash, len(holdings), stale))

    ledger = pd.DataFrame(fills, columns=["date", "symbol", "side", "reason", "shares", "price", "cost"])
    curve = pd.DataFrame(daily, columns=["date", "equity", "cash", "positions", "stale_value"]).set_index("date")
    return curve, ledger


def main(excluded=()):
    dates, symbols, bars, benchmark = load_market(excluded)
    output = OUT / "exclusions" if excluded else OUT
    output.mkdir(parents=True, exist_ok=True)
    annual = pd.DataFrame()
    for bps in (0, 20, 40):
        curve, fills = simulate(dates, symbols, bars, bps / 10_000)
        curve["niftybees_equity"] = STARTING_CASH * benchmark.Close / benchmark.Close.iloc[0]
        year = curve.index.str[:4]
        year_end = curve.groupby(year).equity.last()
        annual[f"turtle_{bps}bps_pct"] = 100 * (year_end / year_end.shift(fill_value=STARTING_CASH) - 1)
        if bps == 20:
            curve.to_csv(output / "daily_equity.csv")
            fills.to_csv(output / "fills.csv", index=False)
            annual["entries"] = fills[fills.reason.eq("entry")].groupby(fills.date.str[:4]).size()
            annual["exits"] = fills[fills.side.eq("sell")].groupby(fills.date.str[:4]).size()
        total = curve.equity.iloc[-1] / STARTING_CASH
        years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.2425
        drawdown = (curve.equity / curve.equity.cummax() - 1).min()
        print(f"{bps} bps: equity {curve.equity.iloc[-1]:,.2f}, CAGR {total ** (1 / years) - 1:.2%}, "
              f"drawdown {drawdown:.2%}, max stale {(curve.stale_value / curve.equity).max():.2%}, "
              f"last stale {curve.stale_value.iloc[-1]:,.2f}, fills {len(fills)}", flush=True)
    spy = curve.groupby(year).niftybees_equity.last()
    annual["niftybees_pct"] = 100 * (spy / spy.shift(fill_value=STARTING_CASH) - 1)
    annual.index.name = "year"
    annual.to_csv(output / "annual_returns.csv", float_format="%.6f")
    print(annual.round(2).to_string())
    print(f"NIFTYBEES: CAGR {(spy.iloc[-1] / STARTING_CASH) ** (1 / years) - 1:.2%}, "
          f"drawdown {(curve.niftybees_equity / curve.niftybees_equity.cummax() - 1).min():.2%}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", nargs="*", default=[], metavar="SYMBOL")
    main(parser.parse_args().exclude)
