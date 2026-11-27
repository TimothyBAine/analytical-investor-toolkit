"""Playground: frontier markets. Daily exchange rates (local units per US$1) for the Mansa exchanges.

    python examples/fetch_fx.py [--start 2008-01-01] [--out data/raw/fx]

Daily rates come from Yahoo Finance (personal use; not redistributed, only derived results are
published). Two fixes before use:

- Pegged currencies are computed, not downloaded: XOF and XAF = 655.957 per euro, CVE = 110.265
  per euro (fixed since 1999), NAD and SZL = 1 rand. Their Yahoo series carry bad ticks.
- Bad ticks are removed with clustering.remove_spikes (moves of 15%+ that reverse within three
  days); real devaluations don't reverse, so they stay.

Each month-end is then checked against the IMF's end-of-period rate (dataset ER, api.imf.org).
ZWG (Zimbabwe) has no daily source: ZSE stocks stay in local currency. VFEX trades in US$.

Writes fx.csv (date + one column per currency), removed.csv (every blanked tick) and
imf_check.csv (Yahoo month-end vs IMF, % difference).
"""
import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from analytical_investor import clustering as C

DIRECT = {"NGN": "NGA", "GHS": "GHA", "KES": "KEN", "ZAR": "ZAF", "EGP": "EGY", "MAD": "MAR",
          "TZS": "TZA", "ZMW": "ZMB", "UGX": "UGA", "RWF": "RWA", "MWK": "MWI", "BWP": "BWA",
          "MUR": "MUS", "DZD": "DZA"}
PEGS = {"XOF": ("EUR", 655.957, "CIV"), "XAF": ("EUR", 655.957, "CMR"),
        "CVE": ("EUR", 110.265, "CPV"), "NAD": ("ZAR", 1.0, "NAM"), "SZL": ("ZAR", 1.0, "SWZ")}
UA = {"User-Agent": "Mozilla/5.0"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def yahoo(code: str, start: str) -> pd.Series:
    p1, p2 = int(pd.Timestamp(start).timestamp()), int(time.time())
    j = json.loads(get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}=X"
                       f"?period1={p1}&period2={p2}&interval=1d"))
    r = j["chart"]["result"][0]
    s = pd.Series(r["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(r["timestamp"], unit="s").normalize(), dtype=float)
    return s[~s.index.duplicated(keep="last")].dropna()


def imf_month_end(countries, start: str) -> pd.DataFrame:
    key = "+".join(countries)
    # the API answers in CSV when asked
    req = urllib.request.Request(
        f"https://api.imf.org/external/sdmx/2.1/data/IMF.STA,ER/{key}.XDC_USD.EOP_RT.M"
        f"?startPeriod={start[:7]}",
        headers=UA | {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    d = pd.read_csv(io.BytesIO(raw), usecols=["COUNTRY", "TIME_PERIOD", "OBS_VALUE"])
    d["month"] = pd.PeriodIndex(d.TIME_PERIOD.str.replace("-M", "-"), freq="M")
    return d.pivot_table(index="month", columns="COUNTRY", values="OBS_VALUE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data/raw/fx"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    series, removed = {}, []
    for cur in list(DIRECT) + ["EUR"]:
        clean, bad = C.remove_spikes(yahoo(cur, a.start))
        series[cur] = clean
        removed += [{"currency": cur, "date": d.date()} for d in bad]
        time.sleep(1)
    fx = pd.DataFrame(series).sort_index()
    fx = fx.loc[fx.index.day_of_week < 5].ffill()
    for cur, (base, rate, _) in PEGS.items():
        fx[cur] = fx[base] * rate
    fx = fx.drop(columns="EUR")
    fx.index.name = "date"
    fx.to_csv(out / "fx.csv", float_format="%.6g")
    pd.DataFrame(removed).to_csv(out / "removed.csv", index=False)

    iso = DIRECT | {c: v[2] for c, v in PEGS.items()}
    imf = imf_month_end(iso.values(), a.start)
    ours = fx.groupby(fx.index.to_period("M")).last()
    rows = []
    for cur, ctry in iso.items():
        if ctry not in imf:
            continue
        both = pd.concat([ours[cur], imf[ctry]], axis=1, keys=["yahoo", "imf"]).dropna()
        both = both.loc[both.index < pd.Timestamp.today().to_period("M")]  # skip the open month
        for m, r in both.iterrows():
            rows.append({"currency": cur, "month": str(m), "yahoo": r.yahoo, "imf": r.imf,
                         "diff": r.yahoo / r.imf - 1})
    chk = pd.DataFrame(rows)
    chk.to_csv(out / "imf_check.csv", index=False)

    summary = chk.assign(absdiff=chk["diff"].abs()).groupby("currency").agg(
        months=("month", "size"), median_diff=("absdiff", "median"),
        over_5pct=("absdiff", lambda s: int((s > 0.05).sum())), worst=("absdiff", "max"))
    print(f"{fx.shape[1]} currencies, {fx.index.min().date()} to {fx.index.max().date()} "
          f"-> {out / 'fx.csv'}; {len(removed)} bad ticks removed")
    print("Yahoo month-end vs IMF end-of-period:")
    print(summary.round(4).to_string())
    print("Missing from IMF:", sorted(c for c, k in iso.items() if k not in imf) or "none")
