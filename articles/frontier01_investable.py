"""Frontier markets 1: "Can You Actually Invest in Africa's Stock Markets?"

Counts the ordinary shares on each exchange that trade often enough to own, writes the
per-exchange table and the numbers the article quotes, and builds the chart as a Custom HTML
block for WordPress.

    python articles/frontier01_investable.py [--data data/raw/mansa] [--out DIR]

Output goes to output/frontier-markets/ (git-ignored) unless --out says otherwise.

Method (the thresholds are judgment calls, and the article says so):
1. Ordinary shares only: names or sectors that mark ETFs, ETNs, other fund products, bonds,
   preference shares and debentures are left out (NON_ORDINARY below).
2. Days with zero volume are dropped (clustering.load_prices): several exchanges publish a
   close on days with no trade.
3. Universe: shares with at least one trade in the three months to the last price date.
4. Window: the three years to the last price date. A share passes if it has a price on at
   least half of all weekdays in the window (a fixed denominator, so a recent listing can't
   pass on a few months of trading) and its price moved on at least half of those days.
5. Sensitivity: the same screen at 40% and at 60%.

Data: Mansa Markets (mansamarkets.com). Their terms allow derived results only, credited
with a link, so this script writes counts and shares, never prices.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analytical_investor.clustering import load_prices

ROOT = Path(__file__).resolve().parents[1]
NON_ORDINARY = re.compile(
    r"\bETF|\bETN\b|AMETF|Exchange Traded|Satrix|Prtf|Portfolio|Feeder|Fund of Funds|UCITS|"
    r"CoreSolutions|Income Provider|New Gold|Prescient China|\bBond|\bPref|Preference|Debenture",
    re.I)

# Display names, in the article's terms: the big four by city, the rest by country.
NAMES = {
    "south-africa": "Johannesburg", "egypt": "Cairo", "nigeria": "Lagos", "kenya": "Nairobi",
    "morocco": "Casablanca", "mauritius": "Mauritius", "ivory-coast": "BRVM (West Africa)",
    "botswana": "Botswana", "namibia": "Namibia", "ghana": "Ghana", "zimbabwe": "Zimbabwe (ZSE)",
    "vfex": "Zimbabwe (VFEX, US$)", "tanzania": "Tanzania", "zambia": "Zambia",
    "uganda": "Uganda", "malawi": "Malawi", "rwanda": "Rwanda", "eswatini": "Eswatini",
    "algeria": "Algeria", "bvmac": "BVMAC (Central Africa)", "cape-verde": "Cape Verde",
}


def liquidity(prices: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Coverage over all weekdays in the window, and the share of priced days whose price moved."""
    start = end - pd.DateOffset(years=3)
    win = prices.loc[start:end]
    weekdays = len(pd.bdate_range(start, end))
    rows = {}
    for t in win:
        p = win[t].dropna()
        r = p.pct_change().dropna()
        rows[t] = {"coverage": len(p) / weekdays,
                   "moved": float((r != 0).mean()) if len(r) else 0.0,
                   "first": prices[t].first_valid_index()}
    return pd.DataFrame(rows).T


def run(data: Path) -> dict:
    meta = pd.read_csv(data / "meta.csv").set_index("ticker")
    prices = load_prices(data / "prices.csv")
    # Stocks whose full history Mansa couldn't serve (HTTP 500s on long ranges) were fetched
    # for five years instead: enough for a three-year screen, kept apart from the full histories.
    extra = data / "prices_5y_supplement.csv"
    if extra.exists():
        more = load_prices(extra)
        prices = prices.join(more[[t for t in more if t not in prices]], how="outer")
    end = prices.index.max()

    label = meta.name.fillna("") + " " + meta.sector.fillna("")
    ordinary = [t for t in prices if t in meta.index and not NON_ORDINARY.search(label[t])]
    recent = prices.loc[end - pd.DateOffset(months=3):, ordinary].notna().any()
    universe = list(recent.index[recent])

    s = liquidity(prices[universe], end)
    s["exchange"] = [t.split(":")[0] for t in s.index]
    for name, cut in {"pass": 0.5, "pass_tight": 0.6, "pass_loose": 0.4}.items():
        s[name] = (s.coverage >= cut) & (s.moved >= cut)

    s["moves_enough"] = s.moved >= 0.5  # the second test alone, which short histories can still meet
    by = s.groupby("exchange").agg(
        traded=("pass", "size"), passes=("pass", "sum"),
        passes_tight=("pass_tight", "sum"), passes_loose=("pass_loose", "sum"),
        moves_enough=("moves_enough", "sum"),
        median_coverage=("coverage", "median"), median_moved=("moved", "median"),
        history_start=("first", "min"))
    # Exchanges whose Mansa history starts inside the window can't meet the coverage test.
    by["short_history"] = by.history_start > end - pd.DateOffset(years=3)
    listed = meta.exchange.value_counts().rename("listed")
    by = by.join(listed, how="outer").fillna(0)
    for c in ["traded", "passes", "passes_tight", "passes_loose", "listed"]:
        by[c] = by[c].astype(int)
    by["name"] = [NAMES.get(x, x) for x in by.index]
    by = by.sort_values(["passes", "traded"], ascending=False)

    total = int(by.passes.sum())
    big2 = int(by.loc[["south-africa", "egypt"], "passes"].sum())
    big2_tight = int(by.loc[["south-africa", "egypt"], "passes_tight"].sum())
    big2_loose = int(by.loc[["south-africa", "egypt"], "passes_loose"].sum())
    vfex_first = s.loc[s.exchange == "vfex", "first"].min()
    numbers = {
        "download_end": str(end.date()),
        "window_start": str((end - pd.DateOffset(years=3)).date()),
        "listed_in_meta": int(len(meta)),
        "ordinary_traded_3m": len(universe),
        "exchanges_with_trades": int((by.traded > 0).sum()),
        "pass": total,
        "pass_tight_60": int(by.passes_tight.sum()),
        "pass_loose_40": int(by.passes_loose.sum()),
        "jse_cairo_pass": big2,
        "jse_cairo_share": round(big2 / total, 3),
        "jse_cairo_share_tight": round(big2_tight / int(by.passes_tight.sum()), 3),
        "jse_cairo_share_loose": round(big2_loose / int(by.passes_loose.sum()), 3),
        "outside_jse_cairo_pass": total - big2,
        "zero_pass_exchanges": [NAMES[x] for x in by.index[(by.passes == 0) & (by.traded > 0)]],
        "short_history_exchanges": {NAMES[x]: str(pd.Timestamp(by.history_start[x]).date())
                                    for x in by.index[by.short_history & (by.traded > 0)]},
        "zero_pass_exchanges_loose": int(((by.passes_loose == 0) & (by.traded > 0)).sum()),
        "lagos_median_unmoved": round(1 - float(by.loc["nigeria", "median_moved"]), 3),
        "uganda_median_coverage": round(float(by.loc["uganda", "median_coverage"]), 3),
        "uganda_pass": [meta.name[t] for t in s.index[(s.exchange == "uganda") & s["pass"]]],
        "vfex_history_months": round((end - vfex_first).days / 30.44, 1),
        "by_exchange": by[["name", "listed", "traded", "passes", "passes_tight", "passes_loose",
                           "moves_enough", "median_coverage", "median_moved", "history_start",
                           "short_history"]].round(3).reset_index()
                       .to_dict(orient="records"),
    }
    return numbers


def chart_block(n: dict) -> str:
    """The chart as a Custom HTML block: one row per exchange, the shares traded in the last
    three months as a light track and the ones that pass as a solid bar inside it. Colours
    come from the theme's tokens, so it follows light and dark; the hex values are fallbacks
    for email and RSS."""
    rows = [r for r in n["by_exchange"] if r["traded"] > 0]
    top = max(r["traded"] for r in rows)
    end = pd.Timestamp(n["download_end"]).strftime("%-d %B %Y")
    starts = sorted(pd.Timestamp(r["history_start"]) for r in rows if r["short_history"])
    if not starts:
        short_start = ""
    elif starts[0].to_period("M") == starts[-1].to_period("M"):
        short_start = f"in {starts[0]:%B %Y}"
    else:
        short_start = f"between {starts[0]:%B} and {starts[-1]:%B %Y}"
    line = "var(--ql-line,#8b7be0)"
    track = f"color-mix(in srgb,{line} 26%,transparent)"
    out = [
        "<!-- Paste into a Custom HTML block where the article says [Chart]. Built by",
        "     articles/frontier01_investable.py in analytical-investor-toolkit; rebuild, don't edit. -->",
        '<figure class="ai-bars" style="margin:2rem 0;font-size:.875rem;line-height:1.3;'
        'font-variant-numeric:tabular-nums lining-nums">',
        '<p style="margin:0 0 .25rem;font-weight:500;color:var(--ink,#1d2731)">'
        "Shares that trade often enough to own, by exchange</p>",
        f'<p style="margin:0 0 .9rem;color:var(--ink-2,#55616c)">Ordinary shares with a trade in '
        f"the last three months, and how many pass the liquidity screen over the three years to {end}</p>",
        '<div role="list" aria-label="Shares that pass and shares traded, by exchange">',
    ]
    # Four columns: exchange, bar, then the two counts in their own labelled columns, so
    # "pass" and "traded" stay apart at phone width. The column headers carry the swatches
    # and double as the legend.
    grid = ("display:grid;grid-template-columns:minmax(5.75rem,30%) minmax(0,1fr) 2.6rem 3.1rem;"
            "gap:.5rem;align-items:center")
    swatch = ('<span aria-hidden="true" style="display:inline-block;width:.6rem;height:.6rem;'
              'border-radius:2px;margin-right:.3rem;vertical-align:0;background:{}"></span>')
    out.append(
        f'<div aria-hidden="true" style="{grid};padding:0 0 .35rem;font-size:.75rem;'
        'color:var(--ink-2,#55616c);border-bottom:1px solid var(--rule,#e3e8ee)">'
        '<span>Exchange</span><span></span>'
        f'<span style="text-align:right;white-space:nowrap">{swatch.format(line)}Pass</span>'
        f'<span style="text-align:right;white-space:nowrap">'
        f'{swatch.format("#e0dcf7;background:" + track)}Traded</span></div>')
    for r in rows:
        w = 100 * r["traded"] / top
        f = 100 * r["passes"] / r["traded"]
        tip = (f'{r["name"]}: {r["passes"]} of {r["traded"]} shares pass '
               f'({round(100 * r["passes"] / r["traded"])}%)')
        out.append(
            f'<div role="listitem" title="{html.escape(tip)}" aria-label="{html.escape(tip)}" '
            f'style="{grid};padding:.3rem 0;border-bottom:1px solid var(--rule,#e3e8ee)">'
            f'<span style="color:var(--ink,#1d2731)">{html.escape(r["name"])}'
            f'{"*" if r["short_history"] else ""}</span>'
            '<span style="display:block;min-width:0">'
            f'<span style="display:block;width:{w:.2f}%;height:14px;'
            f'border-radius:0 4px 4px 0;background:#e0dcf7;background:{track};overflow:hidden">'
            f'<span style="display:block;height:100%;width:{f:.2f}%;background:{line};'
            'border-radius:0 4px 4px 0"></span></span></span>'
            f'<span style="text-align:right;font-weight:600;color:var(--ink,#1d2731)">{r["passes"]}</span>'
            f'<span style="text-align:right;color:var(--ink-2,#55616c)">{r["traded"]}</span>'
            "</div>")
    out += [
        "</div>",
        '<figcaption style="margin-top:.6rem;font-size:.8125rem;color:var(--ink-2,#55616c)">'
        "A share passes if it had a price on at least half of all weekdays and its price moved "
        "on at least half of those days. ETFs, bonds and preference shares are left out. "
        + (f"*Price history in the data starts {short_start}, so these exchanges can't "
           "meet the three-year test. " if short_start else "")
        + 'Source: <a href="https://mansamarkets.com">Mansa Markets</a>; '
        "calculations: The Analytical Investor.</figcaption>",
        "</figure>",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "mansa")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "frontier-markets")
    a = ap.parse_args()
    n = run(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "article1-numbers.json").write_text(json.dumps(n, indent=2, default=str))
    pd.DataFrame(n["by_exchange"]).to_csv(a.out / "article1-by-exchange.csv", index=False)
    (a.out / "chart-investable-block.html").write_text(chart_block(n))
    print(json.dumps({k: v for k, v in n.items() if k != "by_exchange"}, indent=2, default=str))
    print(pd.DataFrame(n["by_exchange"]).to_string(index=False))
