"""Frontier markets 4: "Does Investing Across Africa Actually Diversify You?"

    PYTHONPATH=src:articles python articles/frontier04_diversify.py [--out DIR]

Writes article4-numbers.json to output/frontier-markets/. Everything is in US dollars, on the
exchange baskets from frontier_baskets.py, against the iShares MSCI ACWI ETF as "global
stocks" (and the S&P 500 for the dates the article quotes).

1. March 2020: each basket's fall from 19 February to its low, when the low came, where it
   stood at the end of June, and the week of 16-20 March.
2. Rolling 52-week correlations (weekly returns, one week of leads and lags) between African
   exchanges, and of each with global stocks.
3. Forbes-Rigobon: correlation with global stocks in 2017-2019 against the 2020 crash window
   (21 Feb - 26 Jun, 19 weeks), before and after correcting for global stocks' higher variance
   (portfolio.forbes_rigobon). Plain weekly correlation here; see contagion().
4. Effective number of bets, N / (1 + (N - 1) x average correlation), as exchanges are added
   from the most investable down (article 1's count of shares that pass), and averaged over
   random orders.

Exchanges: those with ten years of prices and a daily exchange rate. That leaves out the six
whose Mansa history starts in 2026 and Zimbabwe's ZSE. Namibia is left out too
(frontier_baskets.TOO_FEW): without the Johannesburg companies also listed in Windhoek, too few
Namibian shares have prices to stand for the market.
Data: Mansa Markets (derived results only), Yahoo Finance (FX, ACWI, S&P 500).
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

import frontier_baskets as B
from analytical_investor import clustering as C
from analytical_investor.portfolio import effective_number_of_bets, forbes_rigobon

LAGS = 1
CALM = ("2017-01-01", "2019-12-31")
CRASH = ("2020-02-21", "2020-06-26")
GLOBAL = "ACWI"


def weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Friday-to-Friday log returns from daily simple returns."""
    return np.log1p(daily).resample("W-FRI").sum(min_count=1)


def covid(usd: pd.DataFrame, local: pd.DataFrame, glob: pd.DataFrame) -> dict:
    out = {}
    g = glob.pct_change()
    cols = {**{ex: usd[ex] for ex in usd}, "ACWI": g[GLOBAL], "S&P 500": g["^GSPC"]}
    for ex, s in cols.items():
        s = s.loc["2020-01-01":"2020-06-30"].dropna()
        if len(s) < 100:
            continue
        lvl = (1 + s).cumprod()
        lvl = lvl / lvl.loc[:"2020-02-19"].iloc[-1]
        after = lvl.loc["2020-02-19":]
        low = after.idxmin()
        wk = (1 + s.loc["2020-03-16":"2020-03-20"]).prod() - 1
        row = {"name": B.name(ex) if ex in usd else ex,
               "fall_to_low": round(float(after.min() - 1), 4), "low_date": str(low.date()),
               "end_june": round(float(after.iloc[-1] - 1), 4),
               "recovered_from_low": round(float(after.iloc[-1] / after.min() - 1), 4),
               "week_16_20_march": round(float(wk), 4)}
        if ex in local:
            loc = local[ex].loc["2020-02-20":"2020-06-30"].dropna()
            row["local_end_june"] = round(float((1 + loc).prod() - 1), 4)
        out[ex] = row
    return out


def rolling(wk: pd.DataFrame, africa: list, window=52) -> dict:
    """Median pairwise lagged correlation among African exchanges, and median correlation of
    each with global stocks, over rolling windows."""
    pairs, vs_global, dates = [], [], []
    for i in range(window, len(wk) + 1):
        w = wk.iloc[i - window:i]
        cols = [c for c in africa + [GLOBAL] if w[c].notna().sum() >= 0.8 * window]
        if len(cols) < 4:
            continue
        c = C.lagged_correlation(w[cols], LAGS)
        a = [x for x in cols if x != GLOBAL]
        iu = np.triu_indices(len(a), 1)
        pairs.append(float(np.median(c.loc[a, a].values[iu])))
        vs_global.append(float(np.median(c.loc[a, GLOBAL])) if GLOBAL in cols else np.nan)
        dates.append(w.index[-1])
    s = pd.DataFrame({"africa_pairs": pairs, "vs_global": vs_global}, index=dates)
    calm = s.loc[str(int(CALM[0][:4]) + 1):CALM[1]]  # windows that sit wholly inside 2017-2019
    out = {"series": {str(d.date()): [round(a, 3), round(b, 3)] for d, (a, b) in s.iterrows()}}
    for col in s:
        top = s[col].idxmax()
        out[col] = {"calm_2017_2019_median": round(float(calm[col].median()), 3),
                    "full_median": round(float(s[col].median()), 3),
                    "peak": round(float(s[col].max()), 3), "peak_window_end": str(top.date()),
                    "top_windows": {str(d.date()): round(float(v), 3)
                                    for d, v in s[col].nlargest(40).resample("QE").max()
                                    .dropna().items()}}
    return out


def contagion(wk: pd.DataFrame, africa: list, lags: int = 0) -> dict:
    """Plain weekly correlation (lags=0) by default: on 19 crash weeks the lead-lag sums are
    unstable and several hit the +1 bound. Thin trading lowers both periods' figures alike."""
    calm, crash = wk.loc[CALM[0]:CALM[1]], wk.loc[CRASH[0]:CRASH[1]]
    ratio = float(crash[GLOBAL].var() / calm[GLOBAL].var())
    rows = {}
    for ex in africa:
        a = calm[[ex, GLOBAL]].dropna()
        b = crash[[ex, GLOBAL]].dropna()
        if len(b) < 10:
            continue
        r_calm = float(C.lagged_correlation(a, lags).iloc[0, 1])
        r_crash = float(C.lagged_correlation(b, lags).iloc[0, 1])
        rows[ex] = {"name": B.name(ex), "calm": round(r_calm, 3), "crash": round(r_crash, 3),
                    "crash_adjusted": round(float(forbes_rigobon(r_crash, ratio)), 3)}
    t = pd.DataFrame(rows).T
    # African pairs: the shock's source is each market's own turbulence; average both directions.
    pr = []
    for x, y in itertools.combinations(africa, 2):
        a, b = calm[[x, y]].dropna(), crash[[x, y]].dropna()
        if len(b) < 10:
            continue
        rc = float(C.lagged_correlation(a, lags).iloc[0, 1])
        rk = float(C.lagged_correlation(b, lags).iloc[0, 1])
        adj = np.mean([forbes_rigobon(rk, b[z].var() / a[z].var()) for z in (x, y)])
        pr.append((rc, rk, float(adj)))
    pr = np.array(pr)
    return {"calm": list(CALM), "crash": list(CRASH), "crash_weeks": len(crash), "lags": lags,
            "global_variance_ratio": round(ratio, 2),
            "vs_global": rows,
            "vs_global_median": {k: round(float(t[k].astype(float).median()), 3)
                                 for k in ["calm", "crash", "crash_adjusted"]},
            "africa_pairs_median": {"calm": round(float(np.median(pr[:, 0])), 3),
                                    "crash": round(float(np.median(pr[:, 1])), 3),
                                    "crash_adjusted": round(float(np.median(pr[:, 2])), 3),
                                    "pairs": len(pr)}}


def bets(wk: pd.DataFrame, order: list, seed=0, draws=2000) -> dict:
    c = C.lagged_correlation(wk[order], LAGS)

    def enb(cols):
        if len(cols) == 1:
            return 1.0
        sub = c.loc[cols, cols].values
        avg = (sub.sum() - len(cols)) / (len(cols) * (len(cols) - 1))
        return effective_number_of_bets(len(cols), avg)

    curve = [round(enb(order[:i]), 2) for i in range(1, len(order) + 1)]
    rng = np.random.default_rng(seed)
    rand = np.array([[enb(list(p[:i])) for i in range(1, len(order) + 1)]
                     for p in (rng.permutation(order) for _ in range(draws))])
    iu = np.triu_indices(len(order), 1)
    return {"order": [B.name(x) for x in order], "by_size": curve,
            "random_mean": [round(float(x), 2) for x in rand.mean(axis=0)],
            "gain_per_exchange": [round(b - a, 2) for a, b in zip([0] + curve[:-1], curve)],
            "avg_corr_all": round(float(c.values[iu].mean()), 3),
            "corr": c.round(3).rename(index=B.name, columns=B.name).to_dict()}


def run() -> dict:
    meta = B.load_meta()
    adj = B.load_adjusted(meta)
    r = B.stock_returns(adj)
    local, _ = B.baskets(r, meta)
    fx = B.load_fx()
    usd = B.to_usd(local, fx).loc[: fx.index.max()]
    glob = B.fetch_global()
    end = fx.index.max()
    start = end - pd.DateOffset(years=10)
    usd = usd.drop(columns=[c for c in B.TOO_FEW if c in usd])
    africa = [ex for ex in usd if usd[ex].loc[start:end].notna().mean() > 0.9]
    wk = weekly(pd.concat([usd[africa], glob.pct_change()[[GLOBAL, "^GSPC"]]], axis=1)
                .loc["2008-01-01":end])
    # Article 1's output (run frontier01_investable.py first), or the copy in the playground entry.
    a1_path = next(p for p in [B.ROOT / "output" / "frontier-markets" / "article1-numbers.json",
                               B.ROOT.parent / "wp-theme" / "playground-entries" / "frontier-markets"
                               / "article1-numbers.json"] if p.exists())
    a1 = json.loads(a1_path.read_text())
    rank = {x["exchange"]: (x["passes"], x["traded"]) for x in a1["by_exchange"]}
    order = sorted(africa, key=lambda x: rank.get(x, (0, 0)), reverse=True)
    return {
        "source": "Mansa Markets (https://mansamarkets.com); Yahoo Finance (FX, ACWI, S&P 500)",
        "exchanges": [B.name(x) for x in africa],
        "window": [str(start.date()), str(end.date())],
        "covid": covid(usd, local, glob),
        "rolling": rolling(wk.loc["2012-01-01":], africa),
        "contagion": contagion(wk, africa),
        "bets": bets(wk.loc[start:end], order),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=B.Path, default=B.ROOT / "output" / "frontier-markets")
    a = ap.parse_args()
    n = run()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "article4-numbers.json").write_text(json.dumps(n, indent=1, default=str))
    show = {k: v for k, v in n.items() if k != "rolling"}
    show["rolling"] = {k: v for k, v in n["rolling"].items() if k != "series"}
    show["bets"] = {k: v for k, v in n["bets"].items() if k != "corr"}
    print(json.dumps(show, indent=1, default=str))
