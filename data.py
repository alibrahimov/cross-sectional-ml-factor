"""Daily adjusted prices for two stock universes.

1. Fifty of today's US large caps, from Yahoo Finance. The list is chosen with hindsight.
2. Every stock that was in the S&P 500, only on the days it was in the index, including companies that later went
   bankrupt, were taken over or dropped out. Source: https://github.com/Johnbrick123/sp500-data (240 MB, downloaded once).
"""
import logging
import os
import urllib.request

import duckdb
import pandas as pd
import yfinance as yf

START, END = "1997-01-01", "2026-12-19"
RELEASE = "https://github.com/Johnbrick123/sp500-data/releases/download/data/"
LARGE_CAPS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "UNH",
    "HD", "PG", "MA", "DIS", "BAC", "XOM", "KO", "PFE", "INTC", "CSCO",
    "CMCSA", "PEP", "ABT", "T", "CRM", "ADBE", "NFLX", "WMT", "COST", "ORCL",
    "AVGO", "ACN", "MCD", "DHR", "QCOM", "LLY", "MDT", "TXN", "HON", "LIN",
    "LOW", "AMGN", "IBM", "INTU", "NEE", "UPS", "PM", "RTX", "SPGI", "BA",
]


def load_large_caps() -> tuple:
    prices = yf.download(LARGE_CAPS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    return prices, prices.notna()


def download(name: str) -> str:
    path = os.path.join("data", name)
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        logging.info(f"Downloading {name}...")
        urllib.request.urlretrieve(RELEASE + name, path + ".part")
        os.replace(path + ".part", path)
    return path


def load_sp500_members() -> tuple:
    """Prices (days x tickers) and a table of the same shape that is True on the days a stock was in the index."""
    prices, members = download("prices.parquet"), download("membership_intervals.parquet")
    rows = duckdb.sql(f"""
        with members as (
            select ticker, "start", coalesce("end", timestamp '2100-01-01') as "end"
            from '{members}'
            where coalesce("end", timestamp '2100-01-01') > timestamp '{START}'
        )
        select
            p.date,
            p.ticker,
            p.adj_close,
            exists (select 1 from members m where m.ticker = p.ticker and p.date >= m."start" and p.date < m."end") as in_index
        from '{prices}' p
        where p.date >= timestamp '{START}'
          and p.date < timestamp '{END}'
          and p.ticker in (select ticker from members)
    """).df()
    rows["date"] = pd.to_datetime(rows["date"])
    table = rows.pivot(index="date", columns="ticker")
    return table["adj_close"], table["in_index"].fillna(False).astype(bool)
