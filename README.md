# Cross-Sectional Machine Learning Factor Strategy
![CI](https://github.com/alibrahimov/cross-sectional-ml-factor/actions/workflows/ci.yml/badge.svg)

## Overview
Can a machine learning model rank US large caps well enough to make money by buying the best tenth and shorting the worst tenth? The same model is run on two lists of stocks: fifty of today's large caps, and the stocks that were really in the S&P 500 at each date.

**Short answer:** on today's large caps it looks like a good strategy, with a Sharpe ratio of 0.61 after costs. On the stocks that were in the index at the time it loses money (−0.12). The difference is survivorship bias.

![Equity curves](results/equity_curves.png)

## Method
- **Features:** nine price-based signals, ranked across stocks on each date: 1-month return, 12-1 and 6-1 month momentum, 5-day reversal, 1-month and 1-year volatility, distance to the 52-week high, largest daily return of the month, and beta.
- **Target:** the rank of the return over the next 21 trading days.
- **Models:** `RandomForestRegressor` (200 trees, max depth 6), and a ridge regression as a simple benchmark.
- **Validation:** walk-forward from January 2005 to November 2026. The model is refitted once a year on all earlier data, and no training target overlaps the test period.
- **Portfolio:** long the top 10%, short the bottom 10%, equal weights, rebalanced every 21 trading days (263 times).
- **Costs:** 10 bp per unit of traded notional and a 0.5% yearly fee on the short leg (assumptions).

## Results (out of sample)

| Metric | Random forest, 50 large caps of today | Random forest, S&P 500 members at the time | Ridge, 50 large caps of today | Ridge, S&P 500 members at the time |
| :--- | ---: | ---: | ---: | ---: |
| Mean rank IC (t-stat) | 0.051 (3.5) | 0.018 (2.2) | 0.053 (3.5) | 0.017 (1.5) |
| Sharpe ratio before costs | 0.73 | 0.09 | 0.64 | 0.03 |
| Sharpe ratio after costs | 0.61 | −0.12 | 0.50 | −0.15 |
| CAGR after costs | 14.1% | −4.1% | 9.8% | −6.3% |
| Max drawdown | −47.6% | −76.5% | −41.4% | −84.2% |
| Turnover per year | 31x | 34x | 29x | 34x |

- With the real index members the ranking still contains a little information (IC 0.018), but not enough to pay for trading.
- Two months explain almost all of the loss. From 9 March to 7 May 2009 the strategy lost 60%, because the beaten-down stocks it was short rebounded sharply. Without those two months it would have ended about where it started, so there is still no gain.
- The random forest is only slightly better than a linear model.
- Other random seeds give the same picture: 0.54 to 0.66 on the 50 stocks and −0.17 to −0.07 on the index members.

## Why today's list is misleading
Rank IC of single features over the same period:

| Feature | 50 large caps of today | S&P 500 members at the time |
| :--- | ---: | ---: |
| 1-year volatility | 0.061 (t = 3.4) | 0.000 (t = 0.0) |
| Beta | 0.050 (t = 2.6) | 0.004 (t = 0.2) |
| Distance to the 52-week high | −0.043 (t = −2.8) | 0.002 (t = 0.1) |

On today's list, risky stocks and stocks far below their high look like good buys. The risky companies that went bankrupt or shrank are missing from the list, so every fall in it was followed by a recovery. In the real index that pattern does not exist. The bias is also visible without any model: holding all stocks in equal weights returned 16.9% a year on today's list and 10.4% for the real index members.

## Data
- Prices for the 50 large caps come from Yahoo Finance through `yfinance`.
- Prices and membership dates of all S&P 500 members, including those that disappeared, come from the public dataset [sp500-data](https://github.com/Johnbrick123/sp500-data). It is a 240 MB download that is kept in `data/` and not committed here.
- If a stock stops trading during a holding period, its last price is used.

## Tests
`test_factor.py` runs on simulated prices, so it needs no download. It checks that features and training data never use the future, that only index members are traded, how delisted stocks are treated, and the turnover and cost accounting.

## Limitations
- Price-based features only. Value, quality or earnings signals would need company accounts as they were known at the time.
- Costs are flat. In 2008 and 2009 trading and borrowing were more expensive.

## How to Run
```bash
git clone https://github.com/alibrahimov/cross-sectional-ml-factor.git
cd cross-sectional-ml-factor
pip install -r requirements.txt
python cross_sectional_ml_factor.py    # downloads the data, then runs for about five minutes on two cores
python -m pytest -q
```
