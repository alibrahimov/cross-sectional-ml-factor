import numpy as np
import pandas as pd
import pytest

import cross_sectional_ml_factor as m


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    days, stocks = 700, 30
    returns = rng.normal(0.0005, 0.02, size=(days, stocks))
    index = pd.bdate_range("2015-01-01", periods=days)
    return pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=index, columns=[f"S{i:02d}" for i in range(stocks)])


@pytest.fixture(scope="module")
def panel(prices):
    return m.build_panel(prices, prices.notna(), start="2016-01-04")


def test_features_do_not_use_future_prices(prices):
    changed = prices.copy()
    changed.iloc[500:] *= np.linspace(1, 5, 200)[:, None]
    before, after = m.build_features(prices), m.build_features(changed)
    for name in before:
        pd.testing.assert_frame_equal(before[name].iloc[:500], after[name].iloc[:500])


def test_forward_return_is_the_next_holding_period(prices, panel):
    date = panel.index.unique(level="date")[3]
    t = prices.index.get_loc(date)
    expected = prices["S05"].iloc[t + m.HOLD] / prices["S05"].iloc[t] - 1
    assert abs(panel.loc[(date, "S05"), "forward_return"] - expected) < 1e-12


def test_stock_that_stops_trading_is_held_at_its_last_price(prices, panel):
    date = panel.index.unique(level="date")[3]
    t = prices.index.get_loc(date)
    delisted = prices.copy()
    delisted.iloc[t + 5, 0] *= 0.1                      # crashes by 90%, then disappears
    delisted.iloc[t + 6:, 0] = np.nan
    again = m.build_panel(delisted, delisted.notna(), start="2016-01-04")
    expected = delisted.iloc[t + 5, 0] / prices.iloc[t, 0] - 1
    assert abs(again.loc[(date, "S00"), "forward_return"] - expected) < 1e-12


def test_only_members_of_the_universe_are_used(prices):
    members = prices.notna()
    members.iloc[:, :10] = False
    panel = m.build_panel(prices, members, start="2016-01-04")
    assert set(panel.index.unique(level="ticker")) == set(prices.columns[10:])


def test_walk_forward_trains_on_the_past_only(panel):
    dates = panel.index.unique(level="date")
    seen = []

    class Recorder:
        def fit(self, X, y):
            self.last = X.index.get_level_values("date").max()
            return self

        def predict(self, X):
            seen.append((self.last, X.index.get_level_values("date").min()))
            return np.zeros(len(X))

    m.walk_forward(panel, Recorder, test_start=dates[6])
    assert seen
    for last_train, first_test in seen:
        assert dates.get_loc(last_train) == dates.get_loc(first_test) - 1


def test_perfect_forecast_and_costs(panel):
    perfect = m.long_short(panel["forward_return"], panel["forward_return"], cost_bps=0)
    assert np.allclose(perfect["rank_ic"], 1)
    assert (perfect["gross"] > 0).all()
    assert abs(perfect["turnover"].iloc[0] - 2) < 1e-12           # both legs bought from zero
    costly = m.long_short(panel["forward_return"], panel["forward_return"], cost_bps=10)
    fee = costly["turnover"] * 0.001 + m.BORROW_FEE / m.PERIODS_PER_YEAR
    assert np.allclose(costly["gross"] - costly["net"], fee)
