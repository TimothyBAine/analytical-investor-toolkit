"""Frontier markets 2: "Why Do African Stocks Look So Calm?"

    PYTHONPATH=src python articles/frontier02_calm.py [--out DIR]

Writes article2-numbers.json (and prints it) to output/frontier-markets/:

1. Volatility on paper against Geltner-unsmoothed, per exchange basket, over the ten years to
   the last price date, with the S&P 500 alongside. Geltner is applied only where lag-1
   autocorrelation is positive (stale prices); a negative value is bid-ask bounce, which the
   method doesn't model. Monthly-return volatility is a second check: it lets a stale price
   catch up over a month, not just a day.
2. The catch-up move: mean absolute one-day return on the first trade after a gap, by gap length.
3. Local against US$ cumulative returns for four markets, and the currency's drag.
4. Event windows around the Egyptian and Nigerian devaluations (60 trading days either side,
   and the first week).
5. Ghana in calendar 2022, in cedis and US$, with dividends (the basket) and on prices alone
   (how the GSE Composite Index is measured), so the article can quote both.

Baskets are built in frontier_baskets.py; read its notes on weights before quoting levels.
Data: Mansa Markets (derived results only), Yahoo Finance FX and S&P 500.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import frontier_baskets as B
from analytical_investor.distributions import geltner_unsmooth
from analytical_investor.efficiency import autocorrelation

CHART2 = ["nigeria", "egypt", "ghana", "kenya"]
EVENTS = {"Egypt, Nov 2016": ("egypt", "2016-11-03"), "Egypt, Mar 2024": ("egypt", "2024-03-06"),
          "Nigeria, Jun 2023": ("nigeria", "2023-06-14"),
          "Nigeria, Jan 2024": ("nigeria", "2024-01-29")}


def vol_table(local: pd.DataFrame, kind: dict, spx: pd.Series, start, end) -> list:
    rows = []
    for ex in local:
        if ex in B.TOO_FEW:
            continue
        s = local[ex].loc[start:end].dropna()
        if len(s) < 0.8 * len(pd.bdate_range(start, end)):
            continue  # short histories (2026 starters) can't give a ten-year figure
        x = s.values
        ac = autocorrelation(x, 1)
        g = geltner_unsmooth(x) if ac > 0 else x
        monthly = (1 + s).resample("ME").prod() - 1
        rows.append({"exchange": ex, "name": B.name(ex), "weights": kind[ex], "days": len(x),
                     "vol": x.std() * np.sqrt(252), "ac1": ac,
                     "vol_unsmoothed": g.std() * np.sqrt(252), "corrected": bool(ac > 0),
                     "vol_monthly": monthly.std() * np.sqrt(12)})
    s = spx.pct_change().loc[start:end].dropna()
    rows.append({"exchange": "sp500", "name": "S&P 500", "weights": "index", "days": len(s),
                 "vol": s.std() * np.sqrt(252), "ac1": autocorrelation(s.values, 1),
                 "vol_unsmoothed": s.std() * np.sqrt(252), "corrected": False,
                 "vol_monthly": ((1 + s).resample("ME").prod() - 1).std() * np.sqrt(12)})
    t = pd.DataFrame(rows)
    t["multiplier"] = t.vol_unsmoothed / t.vol
    return t.round(4).to_dict(orient="records")


def catch_up(adj: pd.DataFrame, start, end) -> dict:
    """Mean and median absolute one-day return by weekdays since the previous trade."""
    parts = []
    for t in adj:
        s = adj[t].loc[start:end].dropna()
        if len(s) < 200:
            continue
        gap = np.diff(np.searchsorted(pd.bdate_range(s.index[0], s.index[-1]), s.index))
        r = s.pct_change().iloc[1:].values
        ok = np.abs(r) <= B.CORP_ACTION
        parts.append(pd.DataFrame({"ex": t.split(":")[0], "gap": gap[ok], "absr": np.abs(r[ok])}))
    d = pd.concat(parts)
    d["bucket"] = pd.cut(d.gap, [0, 1, 4, 9, np.inf],
                         labels=["next weekday", "2-4 weekdays", "5-9 weekdays", "10+ weekdays"])
    out = {}
    for label, sub in {"all": d, "kenya": d[d.ex == "kenya"]}.items():
        g = sub.groupby("bucket", observed=True).absr.agg(["mean", "median", "size"])
        out[label] = g.round(4).reset_index().to_dict(orient="records")
    return out


def cumulative(local, usd, fx, start, end) -> dict:
    out = {}
    for ex in CHART2:
        d = pd.concat([local[ex], usd[ex]], axis=1, keys=["local", "usd"]).loc[start:end].dropna()
        yrs = (d.index[-1] - d.index[0]).days / 365.25
        L, U = (1 + d["local"]).prod(), (1 + d.usd).prod()
        f = fx[B.CURRENCY[ex]].loc[d.index[0]:d.index[-1]].dropna()
        out[ex] = {"start": str(d.index[0].date()), "end": str(d.index[-1].date()),
                   "local_growth": round(L, 3), "usd_growth": round(U, 3),
                   "local_cagr": round(L ** (1 / yrs) - 1, 4),
                   "usd_cagr": round(U ** (1 / yrs) - 1, 4),
                   "fx_start": round(float(f.iloc[0]), 2), "fx_end": round(float(f.iloc[-1]), 2),
                   "currency_change": round(float(f.iloc[0] / f.iloc[-1] - 1), 4),
                   "currency_cagr": round(float((f.iloc[0] / f.iloc[-1]) ** (1 / yrs) - 1), 4),
                   # Every local unit of value is worth this share of its starting dollars
                   "usd_kept_per_local": round(float(f.iloc[0] / f.iloc[-1]), 3),
                   "yearly": {str(y.year): {"local": round(float(v["local"]), 3),
                                            "usd": round(float(v.usd), 3)}
                              for y, v in (1 + d).cumprod().resample("YE").last().iterrows()}}
    return out


def events(local, usd, fx) -> dict:
    out = {}
    for label, (ex, day) in EVENTS.items():
        d = pd.concat([local[ex], usd[ex], fx[B.CURRENCY[ex]].reindex(local.index).ffill()],
                      axis=1, keys=["local", "usd", "fx"]).dropna()
        i = d.index.searchsorted(pd.Timestamp(day))
        row = {"exchange": ex, "date": day}
        for key, (lo, hi) in {"window_60": (-60, 60), "first_week": (-1, 5),
                              "first_month": (-1, 21)}.items():
            w = d.iloc[max(i + lo, 0): i + hi + 1]
            row[key] = {"from": str(w.index[0].date()), "to": str(w.index[-1].date()),
                        "local": round(float((1 + w["local"]).prod() - 1), 4),
                        "usd": round(float((1 + w.usd).prod() - 1), 4),
                        "fx_from": round(float(w.fx.iloc[0]), 2),
                        "fx_to": round(float(w.fx.iloc[-1]), 2)}
        out[label] = row
    return out


def calendar_year(meta, local, usd, fx, ex="ghana", year="2022") -> dict:
    """One exchange's calendar-year return, with dividends (the basket) and on prices alone."""
    price_only, _ = B.baskets(B.stock_returns(B.load_adjusted(meta, "close")), meta)
    code = B.CURRENCY[ex]
    f0, f1 = fx[code].loc[:f"{int(year) - 1}-12-31"].iloc[-1], fx[code].loc[:f"{year}-12-31"].iloc[-1]
    po = (1 + price_only[ex].loc[year].dropna()).prod() - 1
    return {"exchange": ex, "year": year,
            "with_dividends": {"local": round(float((1 + local[ex].loc[year].dropna()).prod() - 1), 4),
                               "usd": round(float((1 + usd[ex].loc[year].dropna()).prod() - 1), 4)},
            "price_only": {"local": round(float(po), 4),
                           "usd": round(float((1 + po) * f0 / f1 - 1), 4)},
            "fx_from": round(float(f0), 2), "fx_to": round(float(f1), 2),
            "currency_change": round(float(f0 / f1 - 1), 4)}


def run() -> dict:
    meta = B.load_meta()
    adj = B.load_adjusted(meta)
    r = B.stock_returns(adj)
    local, kind = B.baskets(r, meta)
    fx = B.load_fx()
    usd = B.to_usd(local, fx)
    spx = B.fetch_global()["^GSPC"].dropna()
    end = min(adj.index.max(), spx.index.max())
    start = end - pd.DateOffset(years=10)
    fx_end = fx.index.max()
    return {
        "source": "Mansa Markets (https://mansamarkets.com); Yahoo Finance (FX, S&P 500)",
        "vol_window": [str(start.date()), str(end.date())],
        "volatility": vol_table(local, kind, spx, start, end),
        "catch_up": catch_up(adj, start, end),
        "cumulative_2014": cumulative(local, usd, fx, "2014-01-01", fx_end),
        "cumulative_10y": cumulative(local, usd, fx, fx_end - pd.DateOffset(years=10), fx_end),
        "events": events(local, usd, fx),
        "ghana_2022": calendar_year(meta, local, usd, fx),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=B.Path, default=B.ROOT / "output" / "frontier-markets")
    a = ap.parse_args()
    n = run()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "article2-numbers.json").write_text(json.dumps(n, indent=2, default=str))
    print(pd.DataFrame(n["volatility"]).to_string(index=False))
    print(json.dumps({k: v for k, v in n.items() if k != "volatility"}, indent=1, default=str))
