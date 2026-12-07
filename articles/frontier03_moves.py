"""Frontier markets 3: "What Really Moves African Stocks: Country, Sector, or Currency?"

    PYTHONPATH=src:articles python articles/frontier03_moves.py [--boot 200] [--out DIR]

Writes article3-numbers.json and article3-tree.json to output/frontier-markets/.

Method:
1. Universe: ordinary shares, adjusted closes, the five years to the last FX date, Zimbabwe's
   ZSE left out (no usable exchange rate, hyperinflation). Trade-to-trade moves beyond +/-40%
   are treated as missed corporate actions and removed before anything else.
2. Screen: clustering.screen over the window, with at least 4.5 of the 5 years of history.
3. Weekly (Friday) log returns, local and US$; lead-lag correlation with one week either side.
4. Average-linkage clusters on correlation distance, cut at K; adjusted Rand index against
   country, currency and sector. Sector only exists for some exchanges, so the sector test
   uses that subset and the country score is reported on the same subset alongside it.
5. Minimum spanning tree: share of links that join two stocks of the same country, currency,
   and sector.
6. The cases that split country from currency: BRVM (home country from the ticker suffix),
   Namibian dual listings of JSE companies, Kenyan shares cross-listed in East Africa.
7. Block bootstrap (13-week blocks): how often each pair lands in the same cluster.
8. The two portfolios from the article's opening.

Labels added here, to be checked by hand:
- BRVM_COUNTRY: the BRVM's ticker convention ends in the home country's code.
- SECTOR_MAP: each exchange's own sector names, mapped to ten broad groups.
Data: Mansa Markets (derived results only), Yahoo Finance FX.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import frontier_baskets as B
from analytical_investor import clustering as C

K = 12
LAGS = 1
YEARS = 5

BRVM_SUFFIX = [("BF", "Burkina Faso"), ("C", "Côte d'Ivoire"), ("S", "Senegal"), ("B", "Benin"),
               ("M", "Mali"), ("N", "Niger"), ("T", "Togo")]
SECTOR_MAP = {
    "Financials": ["FINANCIAL SERVICES", "Financial Services", "Financials", "Banking", "Banks",
                   "Insurance", "Life Insurance", "Nonlife Insurance", "Investment",
                   "Investment Services", "INVESTMENT", "and/or Insurance",
                   "Financial Services and Insurance", "ASSURANCE", "Banque", "BANQUE"],
    "Real estate": ["Real Estate Investment Trusts", "Real Estate Investment & Services",
                    "CONSTRUCTION/REAL ESTATE", "Property and Property Trust"],
    "Consumer": ["General Retailers", "Food & Drug Retailers", "CONSUMER GOODS", "Consumer Goods",
                 "Food Producers", "Travel & Leisure", "Consumer Services", "Tobacco",
                 "Personal Goods", "Household Goods & Home Construction", "Media",
                 "Automobiles & Parts", "Automobiles & Accessories", "Beverages",
                 "Retail and Wholesaling", "Tourism", "HOTELERIE"],
    "Agriculture": ["Agricultural", "AGRICULTURE", "Agriculture"],
    "Materials": ["Mining", "Industrial Metals & Mining", "Basic Materials", "Chemicals",
                  "Forestry & Paper", "and/or Industrial Metals", "Construction & Materials",
                  "Construction & Allied", "NATURAL RESOURCES", "Mining and Material"],
    "Industrials": ["Commercial & Services", "General Industrials", "SERVICES", "Support Services",
                    "Industrial Transportation", "INDUSTRIAL GOODS", "CONGLOMERATES",
                    "Manufacturing & Allied", "Industrial Engineering", "Industrials",
                    "Electronic & Electrical Equipment", "Security Services"],
    "Energy": ["Energy & Petroleum", "OIL AND GAS", "Oil & Gas Producers", "Oil & Gas", "Energy"],
    "Utilities": ["UTILITIES"],
    "Telecoms & tech": ["ICT", "Telecom", "Telecommunication", "Fixed Line Telecommunications",
                        "Mobile Telecommunications", "Software & Computer Services",
                        "Technology Hardware & Equipment", "Technology", "Telecommunications", "Technologies"],
    "Health care": ["Health Care Equipment & Services", "HEALTHCARE", "Health Care",
                    "Pharmaceuticals & Biotechnology", "Health", "PHARMACEUTIQUE"],
}
SECTOR = {name: group for group, names in SECTOR_MAP.items() for name in names}
CROSS_LISTED = {"KCB Group": ["kenya:KCB", "uganda:KCB", "tanzania:KCB", "rwanda:KCB"],
                "Equity Group": ["kenya:EQTY", "uganda:EBL", "rwanda:EQTY"],
                "East African Breweries": ["kenya:EABL", "uganda:EABL", "tanzania:EABL"]}
# The article's opening: five banks in five countries, and five businesses in one country.
PORTFOLIO_A = ["kenya:KCB", "nigeria:ZENITHBANK", "south-africa:SBK", "morocco:ATW", "ivory-coast:SGBC"]
# Kenya: Bamburi Cement isn't in Mansa's data; East African Portland Cement stands in.
PORTFOLIO_B = ["kenya:KCB", "kenya:SCOM", "kenya:EABL", "kenya:PORT", "kenya:KEGN"]


def labels(meta: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=meta.index)
    out["exchange"] = meta.exchange
    country = meta.country.copy()
    for t in meta.index[meta.exchange == "ivory-coast"]:
        code = t.split(":")[1]
        country[t] = next(c for s, c in BRVM_SUFFIX if code.endswith(s))
    out["country"] = country
    out["currency"] = meta.currency.replace({"NAD": "ZAR", "SZL": "ZAR"})  # rand area
    out["sector"] = meta.sector.map(SECTOR)
    out["name"] = meta.name
    return out


def clean_prices(adj: pd.DataFrame) -> pd.DataFrame:
    """Trade-to-trade returns with moves beyond the corporate-action cut removed, rebuilt into
    a price index on trading days only (no filled days)."""
    out = {}
    for t in adj:
        p = adj[t].dropna()
        p = p[p > 0]
        if len(p) < 2:
            continue
        r = p.pct_change()
        r[r.abs() > B.CORP_ACTION] = 0.0
        out[t] = (1 + r.fillna(0)).cumprod()
    return pd.DataFrame(out)


def weekly(prices: pd.DataFrame, fx: pd.DataFrame | None, lab: pd.DataFrame) -> pd.DataFrame:
    if fx is not None:
        prices = C.to_usd(prices, fx, lab.currency.reindex(prices.columns)
                          .replace({"ZAR": "ZAR"}).to_dict())
    return C.weekly_returns(prices, min_weeks=int(52 * (YEARS - 1)))


def tree_stats(edges, lab) -> dict:
    same = {c: [] for c in ["country", "currency", "exchange", "sector"]}
    cross_sector = []
    for a, b, _ in edges:
        for c in same:
            x, y = lab.at[a, c], lab.at[b, c]
            if pd.notna(x) and pd.notna(y):
                same[c].append(x == y)
        sa, sb = lab.at[a, "sector"], lab.at[b, "sector"]
        if pd.notna(sa) and pd.notna(sb):
            cross_sector.append(sa == sb and lab.at[a, "country"] != lab.at[b, "country"])
    return {"links": len(edges),
            **{f"same_{c}": round(float(np.mean(v)), 3) for c, v in same.items()},
            **{f"links_with_{c}": len(v) for c, v in same.items()},
            "same_sector_cross_border": round(float(np.mean(cross_sector)), 3),
            "cross_border_links": int(sum(lab.at[a, "country"] != lab.at[b, "country"]
                                          for a, b, _ in edges))}


def agreement(corr, lab, ks) -> dict:
    out = {}
    with_sector = lab.sector.reindex(corr.index).notna()
    for k in ks:
        cl = C.hierarchical(corr, k)
        sub = cl[with_sector.values]
        out[k] = {"all": {c: round(C.adjusted_rand(cl, lab.loc[cl.index, c]), 3)
                          for c in ["country", "currency", "exchange"]},
                  "sector_subset": {c: round(C.adjusted_rand(sub, lab.loc[sub.index, c]), 3)
                                    for c in ["country", "currency", "sector"]},
                  "cluster_sizes": sorted(cl.value_counts().tolist(), reverse=True)}
    return out


def pair_means(corr, lab, tickers, group) -> dict:
    """Mean lagged correlation for pairs within `tickers`, split by whether `group` matches."""
    t = [x for x in tickers if x in corr.index]
    same, diff = [], []
    for i, a in enumerate(t):
        for b in t[i + 1:]:
            (same if lab.at[a, group] == lab.at[b, group] else diff).append(corr.at[a, b])
    return {"pairs_same": len(same), "mean_same": round(float(np.mean(same)), 3) if same else None,
            "pairs_diff": len(diff), "mean_diff": round(float(np.mean(diff)), 3) if diff else None}


def brvm(corr, lab, edges) -> dict:
    b = [t for t in corr.index if lab.at[t, "exchange"] == "ivory-coast"]
    others = [t for t in corr.index if t not in b]
    nbr = {}
    for x, y, _ in edges:
        nbr.setdefault(x, []).append(y)
        nbr.setdefault(y, []).append(x)
    non_ci = [t for t in b if lab.at[t, "country"] != "Côte d'Ivoire"]
    return {"stocks": len(b), "outside_cote_divoire": len(non_ci),
            "by_home_country": pair_means(corr, lab, b, "country"),
            "mean_with_other_exchanges": round(float(corr.loc[b, others].values.mean()), 3),
            "non_ci_tree_neighbours_on_brvm": round(float(np.mean(
                [lab.at[n, "exchange"] == "ivory-coast" for t in non_ci for n in nbr.get(t, [])])), 3),
            "non_ci_tree_neighbours_same_home": round(float(np.mean(
                [lab.at[n, "country"] == lab.at[t, "country"] for t in non_ci
                 for n in nbr.get(t, [])])), 3)}


def namibia(corr_usd, corr_loc, lab, edges, meta) -> dict:
    """Namibian listings of companies also on the JSE: the twin's correlation and whether the
    tree puts them side by side."""
    jse = meta[meta.exchange == "south-africa"]
    rows = []
    nbr = {}
    for x, y, _ in edges:
        nbr.setdefault(x, []).append(y)
        nbr.setdefault(y, []).append(x)
    for t in [x for x in corr_usd.index if lab.at[x, "exchange"] == "namibia"]:
        twin = jse.index[jse.name.str.lower().str[:12] == str(meta.at[t, "name"]).lower()[:12]]
        twin = [x for x in twin if x in corr_usd.index]
        if not twin:
            continue
        rows.append({"nsx": t, "jse": twin[0], "name": meta.at[t, "name"],
                     "corr_usd": round(float(corr_usd.at[t, twin[0]]), 3),
                     "corr_local": round(float(corr_loc.at[t, twin[0]]), 3),
                     "tree_neighbour": twin[0] in nbr.get(t, []),
                     "neighbours_on_jse": round(float(np.mean([lab.at[n, "exchange"] == "south-africa"
                                                               for n in nbr.get(t, [])])), 3)})
    nsx = [t for t in corr_usd.index if lab.at[t, "exchange"] == "namibia"]
    return {"dual_listed": rows,
            "nsx_stocks": len(nsx),
            "nsx_tree_neighbours_on_jse": round(float(np.mean(
                [lab.at[n, "exchange"] == "south-africa" for t in nsx for n in nbr.get(t, [])])), 3)}


def cross_listed(prices_usd, prices_loc) -> dict:
    """Weekly correlation of each foreign listing with Nairobi, and how often it trades."""
    out = {}
    for name, tickers in CROSS_LISTED.items():
        home = tickers[0]
        rows = []
        for t in tickers[1:]:
            if t not in prices_usd:
                continue
            pair_u = C.weekly_returns(prices_usd[[home, t]], min_weeks=0)
            pair_l = C.weekly_returns(prices_loc[[home, t]], min_weeks=0)
            both = pair_u.dropna()
            rows.append({"listing": t, "weeks_traded": int(pair_u[t].notna().sum()),
                         "share_of_weeks": round(float(pair_u[t].notna().mean()), 3),
                         "weeks_both": len(both),
                         "corr_usd": round(float(both.corr().iloc[0, 1]), 3) if len(both) > 20 else None,
                         "corr_local": round(float(pair_l.dropna().corr().iloc[0, 1]), 3)
                         if len(pair_l.dropna()) > 20 else None,
                         "lagged_corr_usd": round(float(C.lagged_correlation(pair_u, LAGS).iloc[0, 1]), 3)
                         if len(both) > 20 else None})
        out[name] = rows
    return out


def bootstrap_pairs(r: pd.DataFrame, lab, k, n, block=13, seed=0, threshold=0.8) -> dict:
    """How often each pair of stocks shares a cluster when the weeks are resampled in blocks."""
    rng = np.random.default_rng(seed)
    T, N = len(r), r.shape[1]
    together = np.zeros((N, N))
    scores = []
    base = C.hierarchical(C.lagged_correlation(r, LAGS), k)
    for _ in range(n):
        starts = rng.integers(0, T - block + 1, size=int(np.ceil(T / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        cl = C.hierarchical(C.lagged_correlation(r.iloc[idx].reset_index(drop=True), LAGS), k)
        v = cl.values
        together += v[:, None] == v[None, :]
        scores.append(C.adjusted_rand(base, cl))
    freq = together / n
    iu = np.triu_indices(N, 1)
    f = freq[iu]
    a, b = r.columns[iu[0]], r.columns[iu[1]]
    stable = f >= threshold
    same_country = lab.country.reindex(a).values == lab.country.reindex(b).values
    same_currency = lab.currency.reindex(a).values == lab.currency.reindex(b).values
    sa, sb = lab.sector.reindex(a).values, lab.sector.reindex(b).values
    labelled = pd.notna(sa) & pd.notna(sb)
    same_sector = labelled & (sa == sb)
    # Pairs the full-sample clusters put together: how many survive?
    v = base.values
    base_pairs = (v[:, None] == v[None, :])[iu]
    return {"runs": n, "block_weeks": block, "threshold": threshold,
            "ari_vs_full_sample": {"median": round(float(np.median(scores)), 3),
                                   "p10": round(float(np.percentile(scores, 10)), 3)},
            "stable_pairs": int(stable.sum()),
            "stable_same_country": round(float(same_country[stable].mean()), 3),
            "stable_same_currency": round(float(same_currency[stable].mean()), 3),
            "full_sample_pairs": int(base_pairs.sum()),
            "full_sample_pairs_stable": round(float(stable[base_pairs].mean()), 3),
            "same_country_pairs_stable": round(float(stable[base_pairs & same_country].mean()), 3),
            "cross_border_pairs_stable": round(float(stable[base_pairs & ~same_country].mean()), 3)
            if (base_pairs & ~same_country).any() else None,
            "cross_border_same_sector_pairs": int((base_pairs & ~same_country & same_sector).sum()),
            "cross_border_same_sector_stable": round(float(
                stable[base_pairs & ~same_country & same_sector].mean()), 3)
            if (base_pairs & ~same_country & same_sector).any() else None}


def portfolios(prices_usd, lab) -> dict:
    out = {}
    for name, tickers in {"A: five banks, five countries": PORTFOLIO_A,
                          "B: five businesses, one country": PORTFOLIO_B}.items():
        have = [t for t in tickers if t in prices_usd]
        r = C.weekly_returns(prices_usd[have], min_weeks=0).dropna(how="all")
        corr = C.lagged_correlation(r, LAGS).values
        avg = (corr.sum() - len(have)) / (len(have) * (len(have) - 1))
        vols = r.std() * np.sqrt(52)
        port = r.mean(axis=1)  # equal weights, rebalanced weekly, over the stocks that traded
        out[name] = {"stocks": {t: str(lab.at[t, "name"]) for t in have},
                     "missing": [t for t in tickers if t not in have],
                     "avg_lagged_corr": round(float(avg), 3),
                     "effective_bets": round(len(have) / (1 + (len(have) - 1) * avg), 2),
                     "avg_stock_vol": round(float(vols.mean()), 3),
                     "portfolio_vol": round(float(port.std() * np.sqrt(52)), 3),
                     "worst_13_weeks": round(float(np.expm1(port.rolling(13).sum().min())), 3)}
    return out


def run(boot: int) -> tuple[dict, dict]:
    meta = B.load_meta()
    lab = labels(meta)
    adj = B.load_adjusted(meta)
    fx = B.load_fx()
    end = fx.index.max()
    start = end - pd.DateOffset(years=YEARS)
    adj = adj.loc[start:end, [c for c in adj if not c.startswith("zimbabwe:")]]
    prices = clean_prices(adj)
    kept = C.screen(prices, min_years=YEARS - 0.5)
    usd_all = C.to_usd(prices, fx, lab.currency.reindex(prices.columns).to_dict())
    r_loc = C.weekly_returns(prices[kept], min_weeks=int(52 * (YEARS - 1)))
    r_usd = C.weekly_returns(usd_all[kept], min_weeks=int(52 * (YEARS - 1)))
    kept = [t for t in r_loc.columns if t in r_usd.columns]
    r_loc, r_usd = r_loc[kept], r_usd[kept]
    corr_loc = C.lagged_correlation(r_loc, LAGS)
    corr_usd = C.lagged_correlation(r_usd, LAGS)
    edges = C.spanning_tree(corr_usd)
    ks = [6, 8, 10, 12, 15, 20]
    n = {
        "source": "Mansa Markets (https://mansamarkets.com); Yahoo Finance (FX)",
        "window": [str(r_usd.index.min().date()), str(r_usd.index.max().date())],
        "weeks": len(r_usd), "stocks": len(kept),
        "by_exchange": pd.Series([lab.at[t, "exchange"] for t in kept]).value_counts().to_dict(),
        "by_country": pd.Series([lab.at[t, "country"] for t in kept]).value_counts().to_dict(),
        "with_sector": int(lab.sector.reindex(kept).notna().sum()),
        "k": K, "lags": LAGS,
        "agreement_usd": agreement(corr_usd, lab, ks),
        "agreement_local": agreement(corr_loc, lab, ks),
        "tree_usd": tree_stats(edges, lab),
        "tree_local": tree_stats(C.spanning_tree(corr_loc), lab),
        "brvm": brvm(corr_usd, lab, edges),
        "namibia": namibia(corr_usd, corr_loc, lab, edges, meta),
        "cross_listed": cross_listed(usd_all, prices),
        "portfolios": portfolios(usd_all, lab),
        "brvm_home_country": {t: lab.at[t, "country"] for t in lab.index
                              if lab.at[t, "exchange"] == "ivory-coast"},
    }
    if boot:
        n["bootstrap_usd"] = bootstrap_pairs(r_usd, lab, K, boot)
    cl = C.hierarchical(corr_usd, K)
    tree = {"source": n["source"],
            "nodes": [{"id": t, **{c: (None if pd.isna(lab.at[t, c]) else lab.at[t, c])
                                   for c in ["name", "exchange", "country", "currency", "sector"]},
                       "cluster": int(cl[t])} for t in kept],
            "edges": [{"a": a, "b": b, "d": round(d, 4)} for a, b, d in edges]}
    return n, tree


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", type=B.Path, default=B.ROOT / "output" / "frontier-markets")
    a = ap.parse_args()
    n, tree = run(a.boot)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "article3-numbers.json").write_text(json.dumps(n, indent=1, default=str))
    (a.out / "article3-tree.json").write_text(json.dumps(tree, default=str))
    print(json.dumps({k: v for k, v in n.items() if k != "brvm_home_country"}, indent=1, default=str))
