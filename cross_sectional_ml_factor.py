import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from data import load_large_caps, load_sp500_members

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

HOLD = 21                         # holding period in trading days (about one month)
PERIODS_PER_YEAR = 252 / HOLD
PANEL_START = "1998-06-01"
TEST_START = "2005-01-01"
REFIT_EVERY = 12                  # rebalances between two refits (about one year)
COST_BPS = 10.0                   # per unit of traded notional
BORROW_FEE = 0.005                # yearly fee on the short leg

MODELS = {
    "Random forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=50, max_features=0.5,
                                                   random_state=42, n_jobs=-1),
    "Linear (ridge)": lambda: Ridge(alpha=1.0),
}


def build_features(prices: pd.DataFrame) -> dict:
    """Price-based features. The value on day t uses prices up to and including day t."""
    returns = prices.pct_change(fill_method=None)
    market = returns.mean(axis=1)
    covariance = returns.mul(market, axis=0).rolling(252).mean() - returns.rolling(252).mean().mul(market.rolling(252).mean(), axis=0)
    return {
        "return_1m": prices / prices.shift(21) - 1,
        "momentum_12_1": prices.shift(21) / prices.shift(252) - 1,
        "momentum_6_1": prices.shift(21) / prices.shift(126) - 1,
        "reversal_5d": 1 - prices / prices.shift(5),
        "volatility_1m": returns.rolling(21).std(),
        "volatility_1y": returns.rolling(252).std(),
        "distance_to_high": prices / prices.rolling(252).max(),
        "max_daily_return": returns.rolling(21).max(),
        "beta": covariance.div(market.rolling(252).var(), axis=0),
    }


def build_panel(prices: pd.DataFrame, in_universe: pd.DataFrame, start: str = PANEL_START) -> pd.DataFrame:
    """One row per stock and rebalance date. Features and target are cross-sectional ranks between -0.5 and 0.5.
    If a stock stops trading during the holding period, its last price is used."""
    features = build_features(prices)
    forward = prices.ffill(limit=HOLD).shift(-HOLD) / prices - 1
    first = prices.index.searchsorted(pd.Timestamp(start))
    rows = []
    for date in prices.index[first:len(prices) - HOLD:HOLD]:
        day = pd.DataFrame({name: table.loc[date] for name, table in features.items()})
        day["forward_return"] = forward.loc[date]
        day = day[in_universe.loc[date]].dropna()
        day.index = pd.MultiIndex.from_product([[date], day.index], names=["date", "ticker"])
        rows.append(day)
    panel = pd.concat(rows)
    by_date = panel.groupby(level="date")
    ranks = by_date[list(features)].rank(pct=True) - 0.5
    ranks["target"] = by_date["forward_return"].rank(pct=True) - 0.5
    ranks["forward_return"] = panel["forward_return"]
    return ranks


def feature_names(panel: pd.DataFrame) -> list:
    return [c for c in panel.columns if c not in ("target", "forward_return")]


def walk_forward(panel: pd.DataFrame, make_model, test_start: str = TEST_START) -> pd.Series:
    """Scores for every test date. The model is refitted once a year on all earlier rebalance dates. Their holding
    periods end on or before the first test date, so no training target overlaps the test period."""
    names, dates = feature_names(panel), panel.index.unique(level="date")
    scores = []
    for i in range(dates.searchsorted(pd.Timestamp(test_start)), len(dates), REFIT_EVERY):
        train = panel.loc[:dates[i - 1]]
        test = panel.loc[dates[i]: dates[min(i + REFIT_EVERY, len(dates)) - 1]]
        model = make_model().fit(train[names], train["target"])
        scores.append(pd.Series(model.predict(test[names]), index=test.index))
    return pd.concat(scores)


def long_short(scores: pd.Series, forward_return: pd.Series, cost_bps: float = COST_BPS) -> pd.DataFrame:
    """Long the best tenth, short the worst tenth, equal weights, 100% in each leg."""
    held = pd.Series(dtype=float)
    rows = []
    for date, score in scores.groupby(level="date"):
        score, realised = score.droplevel("date"), forward_return.loc[date]
        n = max(len(score) // 10, 1)
        target = pd.concat([pd.Series(1 / n, index=score.nlargest(n).index), pd.Series(-1 / n, index=score.nsmallest(n).index)])
        turnover = target.sub(held, fill_value=0).abs().sum()
        gross = (target * realised[target.index]).sum()
        rows.append({
            "date": date,
            "gross": gross,
            "net": gross - turnover * cost_bps / 10000 - BORROW_FEE / PERIODS_PER_YEAR,
            "turnover": turnover,
            "rank_ic": score.corr(realised[score.index], method="spearman"),
        })
        held = target * (1 + realised[target.index])            # positions drift until the next rebalance
    return pd.DataFrame(rows).set_index("date")


def performance(r: pd.Series) -> dict:
    growth = (1 + r).cumprod()
    return {
        "CAGR": growth.iloc[-1] ** (PERIODS_PER_YEAR / len(r)) - 1,
        "Volatility": r.std() * np.sqrt(PERIODS_PER_YEAR),
        "Sharpe": r.mean() / r.std() * np.sqrt(PERIODS_PER_YEAR),
        "Max drawdown": (growth / growth.cummax() - 1).min(),
    }


def t_stat(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(len(x))


def summarise(result: pd.DataFrame) -> dict:
    net = performance(result["net"])
    return {
        "Mean rank IC": result["rank_ic"].mean(),
        "IC t-stat": t_stat(result["rank_ic"]),
        "Sharpe before costs": performance(result["gross"])["Sharpe"],
        "Sharpe after costs": net["Sharpe"],
        "CAGR after costs": net["CAGR"],
        "Volatility": net["Volatility"],
        "Max drawdown": net["Max drawdown"],
        "Turnover per year": result["turnover"].mean() * PERIODS_PER_YEAR,
        "Rebalances": len(result),
    }


def single_feature_ic(panel: pd.DataFrame) -> pd.DataFrame:
    """Rank IC of each feature on its own over the test period."""
    test = panel.loc[TEST_START:]
    ic = test.groupby(level="date").apply(lambda day: day[feature_names(panel)].corrwith(day["target"]))
    return pd.DataFrame({"IC": ic.mean(), "t-stat": ic.apply(t_stat)})


def main() -> None:
    os.makedirs("results", exist_ok=True)
    universes = {"50 large caps of today": load_large_caps, "S&P 500 members at the time": load_sp500_members}
    summary, returns, features = [], {}, {}
    for universe, load in universes.items():
        logging.info(f"{universe}: loading prices")
        panel = build_panel(*load())
        features[universe] = single_feature_ic(panel)
        market = performance(panel.loc[TEST_START:, "forward_return"].groupby(level="date").mean())
        logging.info(f"{universe}: {len(panel):,} rows, equal-weighted CAGR {market['CAGR']:.1%}")
        for model, make_model in MODELS.items():
            logging.info(f"{universe}: walk-forward with {model}")
            result = long_short(walk_forward(panel, make_model), panel["forward_return"])
            summary.append({"Universe": universe, "Model": model, **summarise(result), "Equal-weighted CAGR": market["CAGR"]})
            returns[(universe, model)] = result["net"]

    summary = pd.DataFrame(summary).set_index(["Universe", "Model"])
    features = pd.concat(features, axis=1)
    print(summary.T.round(3).to_string())
    print("\nEach feature on its own\n" + features.round(3).to_string())
    summary.round(4).to_csv("results/summary.csv")
    features.round(4).to_csv("results/feature_ic.csv")
    pd.concat(returns, axis=1).round(5).to_csv("results/returns_after_costs.csv")

    plt.figure(figsize=(10, 6))
    for universe in universes:
        plt.plot((1 + returns[(universe, "Random forest")]).cumprod(), label=universe)
    plt.axhline(1, color="black", linewidth=0.8)
    plt.yscale("log")
    plt.gca().yaxis.set_major_formatter("{x:g}")
    plt.gca().yaxis.set_minor_formatter("{x:g}")
    plt.title("Same model, two universes: long-short random forest after costs")
    plt.ylabel("Growth of 1 (log scale)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/equity_curves.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
