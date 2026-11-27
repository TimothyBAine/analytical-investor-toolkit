"""Playground: clustering African stocks. Runs the whole pipeline on real files.

    python examples/cluster_african_stocks.py prices.csv meta.csv [fx.csv] --k 6 --out results.json

prices.csv  date, ticker, close[, adj_close]   one row per ticker per trading day; no filled-in prices
meta.csv    ticker, name, exchange, country, currency, sector
fx.csv      date, then one column per currency: local units per US$1, from examples/fetch_fx.py
            (optional; without it,
            returns stay in local currency and currency moves are left out of the clusters)

Writes one JSON file with everything the entry draws: the screen, the clusters, how far they
agree with country, sector and currency, their stability, and the spanning tree.
"""
import argparse
import json

import numpy as np
import pandas as pd

from analytical_investor import clustering as C

ap = argparse.ArgumentParser()
ap.add_argument("prices"), ap.add_argument("meta"), ap.add_argument("fx", nargs="?")
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--lags", type=int, default=1)
ap.add_argument("--min-years", type=float, default=3)
ap.add_argument("--max-zero-days", type=float, default=0.5)
ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--price", default="close", choices=["close", "adj_close"])
ap.add_argument("--start", help="first date, e.g. 2019-01-01")
ap.add_argument("--end", help="last date; 2026-06-25 keeps the JSE (its Mansa history stops there)")
ap.add_argument("--source", default="Mansa Markets (https://mansamarkets.com)",
                help="credit written into the results; Mansa requires it on every chart and table")
ap.add_argument("--out", default="results.json")
a = ap.parse_args()

prices = C.load_prices(a.prices, close=a.price).loc[a.start:a.end]
meta = pd.read_csv(a.meta).set_index("ticker")
if a.fx:
    fx = pd.read_csv(a.fx, parse_dates=["date"]).set_index("date")
    cur = meta["currency"].reindex(prices.columns)
    no_fx = cur.index[~cur.isin(list(fx.columns) + ["USD"])]
    if len(no_fx):  # e.g. Zimbabwe's ZWG: no daily rate, so these stocks sit out the US$ run
        print(f"No exchange rate for {len(no_fx)} stocks ({', '.join(sorted(set(cur[no_fx].astype(str))))}); "
              "left out of the US$ run")
        prices = prices.drop(columns=no_fx)
    prices = C.to_usd(prices, fx, meta["currency"].to_dict())

liq = C.liquidity_stats(prices)
kept = C.screen(prices, a.min_years, a.max_zero_days)
r = C.weekly_returns(prices[kept])
corr = C.lagged_correlation(r, a.lags)
clusters = C.hierarchical(corr, a.k)
profile = C.characteristics(r)
stability = C.bootstrap_stability(r, a.k, n=a.boot, lags=a.lags)

out = {
    "settings": vars(a) | {"currency": "USD" if a.fx else "local",
                           "weeks": len(r), "start": str(r.index.min().date()),
                           "end": str(r.index.max().date())},
    "source": a.source,
    "screen": {"in": len(prices.columns), "kept": len(r.columns),
               "dropped": sorted(set(prices.columns) - set(r.columns))},
    "agreement": C.label_agreement(clusters, meta[["country", "sector", "currency"]]).round(3).to_dict(),
    "stability": {"median": float(np.median(stability)),
                  "p10": float(np.percentile(stability, 10))},
    "stocks": [{"ticker": t, **meta.loc[t, ["name", "country", "sector"]].to_dict(),
                "cluster": int(clusters[t]), **profile.loc[t].round(4).to_dict(),
                "zero_days": round(float(liq.loc[t, "zero_days"]), 4)} for t in r.columns],
    "tree": [{"a": x, "b": y, "d": round(d, 4)} for x, y, d in C.spanning_tree(corr)],
}
with open(a.out, "w") as f:
    json.dump(out, f, indent=1)
print(f"{out['screen']['kept']} of {out['screen']['in']} stocks, {len(r)} weeks -> {a.out}")
print("Agreement with known groupings (adjusted Rand):", out["agreement"])
print(f"Stability: median {out['stability']['median']:.2f}, 10th percentile {out['stability']['p10']:.2f}")
