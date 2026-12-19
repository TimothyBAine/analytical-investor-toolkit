"""Shared building blocks for frontier-markets articles 2-4: one daily return series per
exchange ("basket"), plus the S&P 500 and FX.

A basket stands in for the exchange's main index, which Mansa doesn't serve as history:

- Ordinary shares only (frontier01_investable.NON_ORDINARY), adjusted closes.
- Zero-volume rows are dropped, then each price is carried forward for up to ten weekdays, as
  a factsheet does. That's the "on paper" view article 2 starts from: no-trade days show 0%.
- A one-day move beyond +/-40% is treated as a corporate action the adjusted series missed
  (JSE consolidations such as Aveng and Hammerson) and left out. Real crashes that size in a
  large company are rare; the cost is that they're missed too.
- Rebuilt each January and held through the year, weighted by each share's market cap on the
  first day of the year: today's cap (Mansa fundamentals) divided by the share's return since
  (at most 20 times today's cap, see MIN_GROWTH), times the share count then over the count
  today where a new-money issue is listed in SHARE_ISSUES. Elsewhere that assumes the share
  count hasn't changed, but avoids weighting 2014 by which firms became large later (with
  today's weights, Lagos came out x27 since 2014 against about x6 for the All-Share index). Where Mansa has no market caps (BRVM, Mauritius, Tanzania, Zambia), equal
  weights at the start of each year.
- Secondary listings are left out (SECONDARY): a company counts on its home exchange only.
- Survivorship: only shares still listed in Mansa's data are in it.
- A day counts only if at least three shares have a price.

Data: Mansa Markets (mansamarkets.com), derived results only. FX: Yahoo Finance via
examples/fetch_fx.py. S&P 500 (^GSPC) and ACWI: Yahoo Finance, data/raw/global/global.csv.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from frontier01_investable import NAMES, NON_ORDINARY

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
CORP_ACTION = 0.4
MIN_GROWTH = 0.05
CURRENCY = {"nigeria": "NGN", "ghana": "GHS", "kenya": "KES", "south-africa": "ZAR",
            "egypt": "EGP", "morocco": "MAD", "ivory-coast": "XOF", "tanzania": "TZS",
            "zambia": "ZMW", "uganda": "UGX", "rwanda": "RWF", "malawi": "MWK",
            "botswana": "BWP", "namibia": "NAD", "mauritius": "MUR", "algeria": "DZD",
            "cape-verde": "CVE", "eswatini": "SZL", "bvmac": "XAF", "vfex": "USD",
            "zimbabwe": None}


# Share issues that raised new money, so today's share count overstates the count in earlier
# years. Bonus issues and splits need no entry: the adjusted prices already absorb them. Each
# entry is (first day the new shares counted, shares in issue before it); the last count is
# Mansa's current one. Only the biggest distortions are listed (both Lagos brewers held 14-53%
# of the Lagos basket before this fix); the 2024-26 bank recapitalisations, about x1.2-1.7
# each, aren't, so bank weights before 2024 are still somewhat overstated.
SHARE_ISSUES = {
    # International Breweries: merger with Intafact Beverages, new shares listed 14 Dec 2017
    # (NSE); rights issue, 18,266,206,614 shares at N9.00 listed 7 Feb 2020 (Proshare); rights
    # issue, 161.17bn shares offered at N3.65, 87.75% taken up, listed by Aug 2024
    # (BusinessDay, 27 Aug 2024), taking the count to 168.29bn.
    "nigeria:INTBREW": [("2017-12-14", 3_294_249_280), ("2020-02-07", 8_595_861_936),
                        ("2024-08-22", 26_862_068_550)],
    # Nigerian Breweries: rights issue, 20,706,894,542 shares at N26.50 listed 30 Dec 2024.
    "nigeria:NB": [("2024-12-30", 10_276_132_378)],
}
# Shares in issue after the last listed issue, the count behind Mansa's market cap.
SHARES_NOW = {"nigeria:INTBREW": 168_290_000_000, "nigeria:NB": 30_983_026_920}

# Secondary listings: a company counts only on its home exchange. On a small exchange, a
# secondary line carries the company's whole global market cap and swamped the basket (Anglo
# American was 99% of Botswana's, Tullow up to 64% of Ghana's). The exchanges' own headline
# measures leave most of these out too: Botswana's Domestic Companies Index, the NSX Local
# Index, Uganda's Local Company Index. Johannesburg's inward listings (BHP, Glencore, BAT,
# AB InBev, Prosus) stay in: the FTSE/JSE All Share includes them.
SECONDARY = {
    "botswana": {"ANG", "INV", "LUCA", "TLOU", "BOTA", "BOD"},
    "namibia": {"ANM", "FST", "SNB", "SLA", "SRH", "NBKNA", "IVD", "B2G", "OMM", "MMT", "KFS",
                "SNM", "PDN", "VKN", "TRW", "DYL", "OCG", "BMN", "REC", "ATM", "AAE", "EL8",
                "CER", "BAN", "KYX", "ONG", "SEI", "THR"},
    "ghana": {"ETI", "TLW", "AGA", "AADS", "ASG", "ALLGH"},
    "nigeria": {"ETI"},
    "malawi": {"OMU"},
    "kenya": {"UMME"},
    "uganda": {"EBL", "KCB", "EABL", "KA", "JHL", "CENT", "NMG", "UMEM"},
    "tanzania": {"EABL", "JHL", "KCB", "KA", "NMG", "NICO"},
    "rwanda": {"EQTY", "KCB", "NMG", "USL", "RHB"},
    "zambia": {"SHOP"},
    "south-africa": {"OAO", "CAC", "CHP", "CAA", "RHB"},
}


def share_count_ratio(tickers, day) -> pd.Series:
    """Shares in issue on `day` over shares in issue today: 1 unless SHARE_ISSUES lists an
    issue after `day`."""
    day = pd.Timestamp(day)
    out = pd.Series(1.0, index=tickers)
    for t in out.index.intersection(list(SHARE_ISSUES)):
        before = [n for d, n in SHARE_ISSUES[t] if day < pd.Timestamp(d)]
        if before:
            out[t] = before[0] / SHARES_NOW[t]
    return out


def is_secondary(ticker: str) -> bool:
    ex, _, code = ticker.partition(":")
    return code in SECONDARY.get(ex, ())


# Baskets too thin to stand for their market, left out of articles 2 and 4: once the
# Johannesburg companies also listed in Windhoek are excluded (SECONDARY), only three to eight
# Namibian shares have prices at the start of each year, and Trustco alone is up to 58% of them.
TOO_FEW = {"namibia"}


def load_meta() -> pd.DataFrame:
    return pd.read_csv(DATA / "mansa" / "meta.csv").drop_duplicates("ticker").set_index("ticker")


def load_adjusted(meta: pd.DataFrame, value: str = "adj_close") -> pd.DataFrame:
    """Wide table of adjusted closes for ordinary shares, zero-volume rows dropped, with the
    five-year supplement for long JSE histories Mansa wouldn't serve. value="close" gives
    prices without dividends, the way most exchange price indices are measured."""
    df = pd.read_csv(DATA / "mansa" / "prices.csv", parse_dates=["date"])
    sup = pd.read_csv(DATA / "mansa" / "prices_5y_supplement.csv", parse_dates=["date"])
    df = pd.concat([df, sup[~sup.ticker.isin(df.ticker.unique())]])
    df = df[df.volume.isna() | (df.volume > 0)]
    label = meta.name.fillna("") + " " + meta.sector.fillna("")
    ordinary = {t for t in meta.index if not NON_ORDINARY.search(label[t])}
    df = df[df.ticker.isin(ordinary)]
    return df.pivot_table(index="date", columns="ticker", values=value, aggfunc="last")


def stock_returns(adj: pd.DataFrame, start="2008-01-01", end=None) -> pd.DataFrame:
    """Factsheet-view daily returns on weekdays: last price carried up to ten days."""
    days = pd.bdate_range(start, end or adj.index.max())
    p = adj.reindex(adj.index.union(days)).ffill(limit=10).reindex(days)
    r = p.pct_change(fill_method=None)
    return r.mask(r.abs() > CORP_ACTION)


def baskets(r: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One daily local-currency return series per exchange, and how each is weighted.

    Rebuilt every January and held without rebalancing through the year, like an index. A
    share joins if it has a price on the year's first weekday. Weights: its market cap on that
    day, backed out from today's cap and the (filtered) return since, so no hindsight about
    which firms grew. Shares that stop trading count as 0% until the year ends."""
    # Value today per unit held from day t. Floored at 5%: a share that has since lost 95%+ in
    # moves under 40% is usually a consolidation done in steps or a bad series (Aveng, Visual
    # International on the JSE), and backing its cap out unfloored made it most of the index.
    growth_to_end = (1 + r.fillna(0))[::-1].cumprod()[::-1].clip(lower=MIN_GROWTH)
    out, kind = {}, {}
    r = r[[c for c in r.columns if not is_secondary(c)]]
    for ex, cols in r.columns.groupby(r.columns.str.split(":").str[0]).items():
        rr = r[cols]
        cap = meta.market_cap.reindex(cols)
        use_cap = cap.notna().mean() > 0.8
        kind[ex] = "market cap" if use_cap else "equal"
        parts = []
        for _, yr in rr.groupby(rr.index.year):
            first = yr.index[0]
            members = yr.columns[yr.iloc[0].notna()]
            if len(members) < 3:
                continue
            w0 = (cap[members] / growth_to_end.loc[first, members]
                  * share_count_ratio(members, first)).fillna(0) if use_cap \
                else pd.Series(1.0, index=members)
            if w0.sum() <= 0:
                continue
            value = ((1 + yr[members].fillna(0)).cumprod() * w0).sum(axis=1) / w0.sum()
            ret = value.pct_change()
            ret.iloc[0] = value.iloc[0] - 1
            parts.append(ret.where(yr[members].notna().sum(axis=1) >= 3))
        out[ex] = pd.concat(parts) if parts else pd.Series(dtype=float)
    return pd.DataFrame(out).reindex(r.index), kind


def load_fx() -> pd.DataFrame:
    return pd.read_csv(DATA / "fx" / "fx.csv", parse_dates=["date"]).set_index("date")


def to_usd(local: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """US$ daily returns: (1 + local) x (yesterday's rate / today's rate) - 1. Exchanges with
    no daily rate (Zimbabwe's ZSE) are left out. FX ends earlier than prices; later days are NaN."""
    out = {}
    for ex in local:
        code = CURRENCY.get(ex)
        if code is None:
            continue
        if code == "USD":
            out[ex] = local[ex]
            continue
        f = fx[code].reindex(local.index.union(fx.index)).ffill().reindex(local.index)
        f = f.where(local.index <= fx[code].last_valid_index())
        out[ex] = (1 + local[ex]) * (f.shift(1) / f) - 1
    return pd.DataFrame(out)


def fetch_global(codes=("^GSPC", "ACWI"), start="2008-01-01") -> pd.DataFrame:
    """Daily adjusted closes from Yahoo Finance, cached in data/raw/global/global.csv."""
    path = DATA / "global" / "global.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"]).set_index("date")
    out = {}
    for code in codes:
        p1, p2 = int(pd.Timestamp(start).timestamp()), int(time.time())
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(code)}"
               f"?period1={p1}&period2={p2}&interval=1d")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        j = json.loads(urllib.request.urlopen(req, timeout=60).read())["chart"]["result"][0]
        ind = j["indicators"]
        px = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
        s = pd.Series(px, index=pd.to_datetime(j["timestamp"], unit="s").normalize(), dtype=float)
        out[code] = s[~s.index.duplicated(keep="last")]
    d = pd.DataFrame(out)
    d.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path)
    return d


def name(ex: str) -> str:
    return NAMES.get(ex, ex)
