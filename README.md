# Cross-Sectional Machine Learning Factor Strategy
![CI](https://github.com/alibrahimov/cross-sectional-ml-factor/actions/workflows/ci.yml/badge.svg)

## Overview
A market-neutral test: can a random forest rank 50 US large caps on simple features well enough to make money going long the top decile and short the bottom decile? Out of sample, the answer here is no.

## Method
- **Features (cross-sectional z-scores each day):** 21-day momentum, 21-day volatility, 5-day reversal.
- **Target:** total log return over the next 21 trading days.
- **Model:** `RandomForestRegressor` (200 trees, max depth 6).
- **Validation:** first 70% of dates for training, last 30% (roughly 2021–2024) for testing. The last 21 training days are dropped so no training target overlaps the test period.
- **Portfolio:** rebalanced every 21 days, so holding periods do not overlap; annualised with 12 periods per year.

## Results (out of sample)

![Equity curve](results/cross_sectional_equity_curve.png)

| Metric | Value |
| :--- | ---: |
| CAGR | −6.5% |
| Annualised volatility | 22.6% |
| Sharpe ratio (rf = 0) | −0.19 |
| Max drawdown | −53.9% |
| Mean rank IC | −0.008 |
| Rebalances | 47 |

## What this shows
A rank IC of about zero means the model's ranking carries no information about next month's returns. An earlier version of this script looked better, but it measured a single day's return 21 days ahead and annualised daily data as monthly. Once the target and the annualisation were fixed, the edge disappeared.

## Limitations
- The 50 stocks are today's large caps, so the sample has survivorship bias.
- No transaction costs, slippage or borrow fees.
- Three features only; adding value, quality or earnings-revision factors is the obvious next test.

## How to Run
```bash
git clone https://github.com/alibrahimov/cross-sectional-ml-factor.git
cd cross-sectional-ml-factor
pip install -r requirements.txt
python cross_sectional_ml_factor.py
```
