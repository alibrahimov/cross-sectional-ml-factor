import os

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# Note: this list is today's large caps, so the backtest has survivorship bias (see README)
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "UNH",
    "HD", "PG", "MA", "DIS", "BAC", "XOM", "KO", "PFE", "INTC", "CSCO",
    "CMCSA", "PEP", "ABT", "T", "CRM", "ADBE", "NFLX", "WMT", "COST", "ORCL",
    "AVGO", "ACN", "MCD", "DHR", "QCOM", "LLY", "MDT", "TXN", "HON", "LIN",
    "LOW", "AMGN", "IBM", "INTU", "NEE", "UPS", "PM", "RTX", "SPGI", "BA",
]
START, END = "2012-01-01", "2025-01-01"
HOLD = 21                 # holding period in trading days (about one month)
FEATURES = ["momentum", "volatility", "mean_reversion"]
os.makedirs("results", exist_ok=True)

prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
log_ret = np.log(prices).diff()

# Features use only information up to day t
momentum = prices.pct_change(HOLD)
volatility = log_ret.rolling(HOLD).std()
mean_reversion = -log_ret.rolling(5).sum()

# Target: total log return over the NEXT 21 days (t+1 ... t+21)
forward_return = log_ret.rolling(HOLD).sum().shift(-HOLD)

panel = pd.concat(
    [momentum.stack(), volatility.stack(), mean_reversion.stack(), forward_return.stack()], axis=1
)
panel.columns = FEATURES + ["forward_return"]
panel = panel.dropna()

# Cross-sectional z-scores: compare stocks with each other on the same day
panel[FEATURES] = panel.groupby(level=0)[FEATURES].transform(lambda x: (x - x.mean()) / x.std())
panel = panel.dropna()

dates = panel.index.get_level_values(0).unique().sort_values()
cutoff = int(len(dates) * 0.7)
# Drop the last 21 training days: their targets overlap the test period (embargo against leakage)
train_dates = dates[: cutoff - HOLD]
test_dates = dates[cutoff:]

train = panel.loc[train_dates]
model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
model.fit(train[FEATURES], train["forward_return"])

# Rebalance once every 21 days so holding periods do not overlap
rebalance_dates = test_dates[::HOLD]
portfolio_returns, ics = [], []
for date in rebalance_dates:
    day = panel.loc[date]
    pred = pd.Series(model.predict(day[FEATURES]), index=day.index)
    realised = np.exp(day["forward_return"]) - 1          # simple return over the holding period
    k = max(int(len(pred) * 0.1), 1)
    long_leg = realised.loc[pred.nlargest(k).index].mean()
    short_leg = realised.loc[pred.nsmallest(k).index].mean()
    portfolio_returns.append(long_leg - short_leg)
    ics.append(pred.corr(day["forward_return"], method="spearman"))   # rank IC

r = pd.Series(portfolio_returns, index=rebalance_dates)
periods_per_year = 252 / HOLD
cum = (1 + r).cumprod()
cagr = cum.iloc[-1] ** (periods_per_year / len(r)) - 1
vol = r.std() * np.sqrt(periods_per_year)
sharpe = r.mean() / r.std() * np.sqrt(periods_per_year)
max_dd = (cum / cum.cummax() - 1).min()

results = pd.DataFrame({
    "Metric": ["CAGR", "Annualized Volatility", "Sharpe Ratio (rf = 0)", "Max Drawdown", "Mean Rank IC",
               "Rebalances in test"],
    "Value": [cagr, vol, sharpe, max_dd, np.nanmean(ics), len(r)],
}).round(4)
print(results.to_string(index=False))
results.to_csv("results/cross_sectional_metrics.csv", index=False)

plt.figure(figsize=(10, 6))
plt.plot(cum)
plt.title("Cross-Sectional ML Factor Strategy: Out-of-Sample Equity Curve")
plt.ylabel("Growth of 1")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/cross_sectional_equity_curve.png", dpi=120)
plt.show()