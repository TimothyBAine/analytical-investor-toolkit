import numpy as np
import pandas as pd
import pytest

from analytical_investor import clustering, simulate


def panel(weeks=520, per=6, country_vol=0.03, sector_vol=0.01, idio=0.03, seed=0):
    """Four countries x two sectors, with country factors stronger than sector factors."""
    rng = np.random.default_rng(seed)
    countries, sectors = ["NG", "KE", "ZA", "EG"], ["banks", "consumer"]
    cf = {c: rng.normal(0, country_vol, weeks) for c in countries}
    sf = {s: rng.normal(0, sector_vol, weeks) for s in sectors}
    cols, meta = {}, []
    for c in countries:
        for j in range(per):
            s = sectors[j % 2]
            t = f"{c}{j}"
            cols[t] = cf[c] + sf[s] + rng.normal(0, idio, weeks)
            meta.append({"ticker": t, "country": c, "sector": s})
    idx = pd.date_range("2016-01-08", periods=weeks, freq="W-FRI")
    return pd.DataFrame(cols, index=idx), pd.DataFrame(meta).set_index("ticker")


def test_adjusted_rand_bounds():
    a = [1, 1, 2, 2, 3, 3]
    assert clustering.adjusted_rand(a, a) == pytest.approx(1.0)
    assert clustering.adjusted_rand(a, [7, 7, 8, 8, 9, 9]) == pytest.approx(1.0)  # names don't matter
    rng = np.random.default_rng(0)
    scores = [clustering.adjusted_rand(rng.integers(0, 4, 400), rng.integers(0, 4, 400))
              for _ in range(50)]
    assert abs(np.mean(scores)) < 0.02


def test_recovers_country_structure():
    r, meta = panel()
    labels = clustering.hierarchical(clustering.lagged_correlation(r, lags=0), k=4)
    agree = clustering.label_agreement(labels, meta)
    assert agree["country"] > 0.9
    assert agree["sector"] < 0.1


def test_lagged_correlation_undoes_stale_prices():
    rng = np.random.default_rng(3)
    common = rng.normal(0, 0.03, 2000)
    a = common + rng.normal(0, 0.02, 2000)
    b = simulate.smooth_returns(common + rng.normal(0, 0.02, 2000), a=0.7)  # reacts late
    r = pd.DataFrame({"a": a, "b": b})
    true = 0.03 ** 2 / (0.03 ** 2 + 0.02 ** 2)  # 0.69
    naive = clustering.lagged_correlation(r, lags=0).loc["a", "b"]
    dimson = clustering.lagged_correlation(r, lags=4).loc["a", "b"]
    assert naive < true - 0.15
    assert abs(dimson - true) < abs(naive - true) / 2


def test_correlation_matrix_is_valid():
    r, _ = panel(weeks=60, per=10)  # fewer weeks than stocks: raw estimate is singular
    c = clustering.lagged_correlation(r, lags=1).values
    assert np.allclose(np.diag(c), 1)
    assert np.linalg.eigvalsh(c).min() > -1e-9


def test_screen_drops_thin_stocks():
    days = pd.bdate_range("2019-01-01", periods=1300)
    rng = np.random.default_rng(1)
    liquid = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    thin = liquid.copy()
    thin[rng.random(len(days)) < 0.7] = np.nan   # trades 30% of days
    stale = pd.Series(liquid).where(rng.random(len(days)) < 0.3).ffill().values  # price carried forward
    p = pd.DataFrame({"liquid": liquid, "thin": thin, "stale": stale}, index=days)
    kept = clustering.screen(p)
    assert kept == ["liquid"]


def test_weekly_returns_leave_untraded_weeks_missing():
    days = pd.bdate_range("2020-01-06", periods=30)
    p = pd.DataFrame({"x": np.linspace(100, 130, 30)}, index=days)
    p.iloc[10:15] = np.nan  # a whole week without a trade
    r = clustering.weekly_returns(p, min_weeks=1)
    assert r["x"].isna().sum() == 1


def test_to_usd():
    idx = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"ng": [1500.0, 1500, 1500], "us": [10.0, 10, 10]}, index=idx)
    fx = pd.DataFrame({"NGN": [1500.0, 1500, 3000]}, index=idx)
    usd = clustering.to_usd(prices, fx, {"ng": "NGN", "us": "USD"})
    assert usd["ng"].tolist() == [1, 1, 0.5]
    assert usd["us"].tolist() == [10, 10, 10]


def test_spanning_tree_and_kmeans_shapes():
    r, _ = panel(per=4)
    c = clustering.lagged_correlation(r, lags=0)
    edges = clustering.spanning_tree(c)
    assert len(edges) == len(c) - 1
    f = clustering.characteristics(r)
    assert set(f.columns) == {"vol", "beta", "r2", "ac1", "max_drawdown"}
    labels = clustering.kmeans(f, k=3)
    assert labels.nunique() == 3


def test_bootstrap_stability_is_high_for_strong_structure():
    r, _ = panel(weeks=260, per=4)
    s = clustering.bootstrap_stability(r, k=4, n=20, lags=0)
    assert np.median(s) > 0.8


def test_corporate_actions_flags_splits():
    idx = pd.bdate_range("2024-01-01", periods=6)
    close = pd.DataFrame({"A": [10, 10.1, 5.05, 5.1, 5.0, 5.0],    # 2-for-1 split, adjusted
                          "B": [10, 10.0, 10.1, 3.3, 3.3, 3.4]},   # split the adjusted series missed
                         index=idx)
    adj = close.copy()
    adj.loc[idx[:2], "A"] /= 2
    out = clustering.corporate_actions(close, adj).set_index("ticker")
    assert out.loc["A", "status"] == "adjusted"
    assert out.loc["B", "status"] == "not adjusted"
    assert out.loc["A", "close_return"] == pytest.approx(-0.5)
    assert len(out) == 2


def test_remove_spikes_keeps_devaluations():
    idx = pd.bdate_range("2024-01-01", periods=12)
    fx = pd.Series([100, 101, 1.0, 102, 101, 160, 161, 2.0, 3.0, 162, 163, 162], index=idx, dtype=float)
    clean, removed = clustering.remove_spikes(fx)
    assert removed == [idx[2], idx[7], idx[8]]       # one-day and two-day bad ticks
    assert clean.loc[idx[5]] == 160                  # the 60% devaluation stays
    assert len(clean) == 9


def test_load_prices_drops_zero_volume_days(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("date,ticker,close,volume\n2024-01-01,A,10,5\n2024-01-02,A,10,0\n"
                 "2024-01-03,A,11,\n2024-01-01,B,5,1\n")
    p = clustering.load_prices(f)
    assert list(p["A"].dropna()) == [10, 11]   # the zero-volume day is gone, missing volume kept
    assert p["B"].count() == 1
