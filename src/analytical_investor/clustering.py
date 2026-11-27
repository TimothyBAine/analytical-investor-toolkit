"""Clustering stocks by how they move, built for thin, multi-currency markets.

Blog: Playground (clustering African stocks). Data-agnostic: every function takes a
wide price table (dates x tickers) or returns derived from one, so any source that
can be put in that shape will do. See load_prices for the input layout.

African exchanges trade thinly and on different calendars, which biases naive
correlations towards zero. The defaults here answer that: weekly returns, a
liquidity screen, and a lead-lag (Dimson-style) correlation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy, vq
from scipy.sparse.csgraph import minimum_spanning_tree as _mst
from scipy.spatial.distance import squareform

from .efficiency import autocorrelation
from .returns import max_drawdown

# ---------------------------------------------------------------- data in

def load_prices(path, date="date", ticker="ticker", close="close", volume="volume") -> pd.DataFrame:
    """Long CSV (one row per ticker per day: date, ticker, close[, volume]) -> wide table of closes.
    Days a stock did not trade should be absent or blank, not filled with the last price. Some
    exchanges publish a close on days with no trades, so rows with zero volume are dropped
    (missing volume is kept: some exchanges don't report it at all)."""
    df = pd.read_csv(path, parse_dates=[date])
    if volume in df:
        df = df[df[volume].isna() | (df[volume] > 0)]
    return df.pivot_table(index=date, columns=ticker, values=close, aggfunc="last").sort_index()


def to_usd(prices: pd.DataFrame, fx: pd.DataFrame, currency: dict) -> pd.DataFrame:
    """Convert local closes to US dollars. fx: dates x currency codes, local units per US$1;
    currency: ticker -> currency code ("USD" passes through)."""
    fx = fx.reindex(prices.index).ffill()
    out = prices.copy()
    for t in prices:
        code = currency[t]
        if code != "USD":
            out[t] = prices[t] / fx[code]
    return out


def remove_spikes(rates: pd.Series, jump: float = 0.15, max_days: int = 3) -> tuple:
    """Blank out bad ticks: runs of up to `max_days` points that sit more than `jump` (log)
    away from the level before them, after which the series returns to within jump/3 of that
    level. Real devaluations don't come back, so they survive. Returns (cleaned, removed dates)."""
    x = rates.dropna().copy()
    v = np.log(x.values)
    bad = np.zeros(len(v), bool)
    for k in range(1, max_days + 1):
        for t in range(1, len(v) - k):
            if bad[t - 1]:
                continue
            prev, nxt = v[t - 1], v[t + k]
            if abs(nxt - prev) < jump / 3 and np.all(np.abs(v[t:t + k] - prev) > jump):
                bad[t:t + k] = True
    return x[~bad], list(x.index[bad])


# ---------------------------------------------------------------- screening

def liquidity_stats(prices: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: share of weekdays with a price, share of zero-return days among those,
    lag-1 autocorrelation of daily returns, and years of history."""
    rows = {}
    for t, p in prices.items():
        p = p.dropna()
        r = p.pct_change().dropna()
        span = pd.bdate_range(p.index.min(), p.index.max()) if len(p) else []
        rows[t] = {"coverage": len(p) / max(len(span), 1),
                   "zero_days": float((r == 0).mean()) if len(r) else np.nan,
                   "ac1": autocorrelation(r.values, 1) if len(r) > 2 else np.nan,
                   "years": len(span) / 261}
    return pd.DataFrame(rows).T


def screen(prices: pd.DataFrame, min_years: float = 3, max_zero_days: float = 0.5,
           min_coverage: float = 0.5) -> list:
    """Tickers liquid enough to cluster. The thresholds are judgment calls: report them."""
    s = liquidity_stats(prices)
    keep = (s.years >= min_years) & (s.zero_days <= max_zero_days) & (s.coverage >= min_coverage)
    return list(s.index[keep])


def corporate_actions(close: pd.DataFrame, adj: pd.DataFrame, jump: float = 0.3) -> pd.DataFrame:
    """Days where the published close moves by more than `jump` (log), and whether the
    adjusted series absorbs the move. "adjusted": adj moves less than half as much, so a split
    or bonus issue was probably handled. "not adjusted": both jump, so either a real crash or
    an action the adjusted series missed. Check each row against the exchange's announcements."""
    rows = []
    for t in close:
        c, a = close[t].dropna(), adj[t].reindex(close[t].dropna().index)
        rc, ra = np.log(c).diff(), np.log(a).diff()
        for d in rc.index[rc.abs() > jump]:
            moved = ra.get(d)
            status = ("no adjusted price" if pd.isna(moved) else
                      "adjusted" if abs(moved) < abs(rc[d]) / 2 else "not adjusted")
            rows.append({"ticker": t, "date": d, "close_return": float(np.expm1(rc[d])),
                         "adj_return": float(np.expm1(moved)) if pd.notna(moved) else np.nan,
                         "status": status})
    return pd.DataFrame(rows, columns=["ticker", "date", "close_return", "adj_return", "status"])


def weekly_returns(prices: pd.DataFrame, min_weeks: int = 104) -> pd.DataFrame:
    """Friday-to-Friday log returns. Weekly sampling blunts holiday and time-zone mismatches
    between exchanges. A week with no trade is a missing value, not a zero; the week trading
    resumes carries the whole move since the last trade."""
    w = prices.resample("W-FRI").last()
    traded = w.notna()
    r = np.log(w.ffill()).diff().where(traded).iloc[1:]
    return r.loc[:, r.count() >= min_weeks]


# ---------------------------------------------------------------- co-movement

def nearest_correlation(c: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Clip negative eigenvalues and rescale to a unit diagonal (a simple, not optimal, fix)."""
    vals, vecs = np.linalg.eigh((c + c.T) / 2)
    c = vecs @ np.diag(np.maximum(vals, floor)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def lagged_correlation(returns: pd.DataFrame, lags: int = 1) -> pd.DataFrame:
    """Correlation that adds lead and lag cross-covariances (Dimson 1979) so a stock that
    reacts a week late still counts as moving together. lags=0 is plain pairwise correlation."""
    x = returns - returns.mean()
    n = x.shape[1]
    cov = np.zeros((n, n))
    for k in range(-lags, lags + 1):
        a, b = (x, x.shift(-k)) if k >= 0 else (x.shift(k), x)
        # pairwise over weeks where both are present
        for i in range(n):
            ai = a.iloc[:, i]
            cov[i] += (b.mul(ai, axis=0)).mean().values
    cov = (cov + cov.T) / 2
    d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = nearest_correlation(np.clip(cov / np.outer(d, d), -1, 1))
    return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)


def correlation_distance(corr) -> np.ndarray:
    """Mantegna's metric distance, sqrt(2(1 - rho)): 0 for identical, 2 for opposite."""
    return np.sqrt(np.clip(2 * (1 - np.asarray(corr)), 0, None))


def hierarchical(corr: pd.DataFrame, k: int, method: str = "average") -> pd.Series:
    """Cut a correlation-distance dendrogram into k clusters. Returns ticker -> label (1..k)."""
    d = correlation_distance(corr)
    np.fill_diagonal(d, 0)
    z = hierarchy.linkage(squareform(d, checks=False), method=method)
    return pd.Series(hierarchy.fcluster(z, k, criterion="maxclust"), index=corr.index)


def spanning_tree(corr: pd.DataFrame) -> list:
    """Edges (a, b, distance) of the minimum spanning tree: the backbone of who moves with whom."""
    d = correlation_distance(corr)
    np.fill_diagonal(d, 0)
    t = _mst(d + 1e-12 * (d == 0)).tocoo()  # keep exact zeros as edges
    names = corr.index
    return sorted((names[i], names[j], float(d[i, j])) for i, j in zip(t.row, t.col))


# ---------------------------------------------------------------- characteristics

def characteristics(returns: pd.DataFrame, periods_per_year: int = 52) -> pd.DataFrame:
    """Per stock: volatility, beta and R-squared against an equal-weighted market of the
    sample, lag-1 autocorrelation and max drawdown. Inputs to profile-based clustering."""
    mkt = returns.mean(axis=1)
    rows = {}
    for t, r in returns.items():
        ok = r.notna() & mkt.notna()
        ri, mi = r[ok].values, mkt[ok].values
        beta = np.cov(ri, mi)[0, 1] / np.var(mi, ddof=1)
        rows[t] = {"vol": ri.std(ddof=1) * np.sqrt(periods_per_year), "beta": beta,
                   "r2": np.corrcoef(ri, mi)[0, 1] ** 2, "ac1": autocorrelation(ri, 1),
                   "max_drawdown": max_drawdown(np.expm1(ri))}
    return pd.DataFrame(rows).T


def kmeans(features: pd.DataFrame, k: int, seed: int = 0, restarts: int = 20) -> pd.Series:
    """k-means on standardised features, best of several restarts. Returns ticker -> label (1..k)."""
    z = ((features - features.mean()) / features.std(ddof=0)).values
    rng = np.random.default_rng(seed)
    best, best_sse = None, np.inf
    for _ in range(restarts):
        cent, lab = vq.kmeans2(z, k, minit="++", seed=rng)
        sse = ((z - cent[lab]) ** 2).sum()
        if sse < best_sse:
            best, best_sse = lab, sse
    return pd.Series(best + 1, index=features.index)


# ---------------------------------------------------------------- validation

def adjusted_rand(a, b) -> float:
    """Agreement between two labellings, corrected for chance: 1 identical, ~0 random."""
    a, b = pd.factorize(pd.Series(a))[0], pd.factorize(pd.Series(b))[0]
    table = pd.crosstab(a, b).values
    comb = lambda x: x * (x - 1) / 2
    pairs = comb(table).sum()
    ra, rb, n = comb(table.sum(1)).sum(), comb(table.sum(0)).sum(), comb(table.sum())
    expected = ra * rb / n
    top = (ra + rb) / 2
    return float((pairs - expected) / (top - expected)) if top != expected else 1.0


def label_agreement(clusters: pd.Series, labels: pd.DataFrame) -> pd.Series:
    """Adjusted Rand index of the clusters against each known grouping (e.g. country,
    sector, currency columns of a metadata table). The research question in one line."""
    labels = labels.loc[clusters.index]
    return pd.Series({c: adjusted_rand(clusters, labels[c]) for c in labels})


def bootstrap_stability(returns: pd.DataFrame, k: int, n: int = 200, block: int = 13,
                        lags: int = 1, seed: int = 0) -> np.ndarray:
    """Re-cluster on block-bootstrapped weeks (blocks of ~a quarter keep volatility clusters
    intact) and score each against the full-sample clusters. Low scores: don't trust the map."""
    rng = np.random.default_rng(seed)
    base = hierarchical(lagged_correlation(returns, lags), k)
    T = len(returns)
    out = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, T - block + 1, size=int(np.ceil(T / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        sample = returns.iloc[idx].reset_index(drop=True)
        out[i] = adjusted_rand(base, hierarchical(lagged_correlation(sample, lags), k))
    return out
