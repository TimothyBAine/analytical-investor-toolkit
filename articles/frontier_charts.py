"""Charts for frontier-markets articles 2-4, as Custom HTML blocks for WordPress.

    PYTHONPATH=src:articles python articles/frontier_charts.py [--out DIR]

Run frontier02_calm.py, frontier03_moves.py and frontier04_diversify.py first: this reads
their JSON and rebuilds the few series they don't store (cumulative paths, event windows,
March 2020) from the same baskets. Writes one file per [CHART] placeholder to
output/frontier-markets/charts/. Rebuild, don't edit the output.

Each block is static: inline SVG or HTML, no script. Colours come from the theme's tokens
(--ink, --rule, ...) and five chart slots defined in a small style block, with light and dark
steps checked with the dataviz palette validator (all-pairs, light on #f7f9fb and dark on
#1d2731). Every value is also in a "Show the numbers" table, and every mark carries a
native tooltip (<title> or title=). Presentation attributes hold the light colours, so the
charts still draw where the style block is stripped (email, RSS).

Palette (light / dark), in fixed order:
  1 violet  #8b7be0 / #9789e6  (theme --ql-line)
  2 orange  #e89b52 / #ca8c54  (theme --es-line)
  3 green   #45b88f / #51b18d  (theme --ssf-line)
  4 indigo  #5b49c2 / #6657ce  (theme --ql-text)
  5 rose    #b23a5e / #ce4f75  (theme --desk-text)
The theme's dark line colours sit just above the validator's dark lightness band, so the
charts use slightly deeper dark steps. Green against orange is in the colour-blind "floor"
band (delta E 7.4 light), legal only with labels: every chart that uses both labels them.
Data: Mansa Markets (derived results only); Yahoo Finance (FX, ACWI, S&P 500).
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

import frontier_baskets as B

OUT = B.ROOT / "output" / "frontier-markets"
LIGHT = ["#8b7be0", "#e89b52", "#45b88f", "#5b49c2", "#b23a5e"]
DARK = ["#9789e6", "#ca8c54", "#51b18d", "#6657ce", "#ce4f75"]
INK, INK2, RULE, RULE2, PAPER = "#1d2731", "#55616c", "#e3e8ee", "#cfd6de", "#f7f9fb"
W = 380  # SVG viewBox width: phone-first, so 12-unit text stays readable at 340px
MANSA = '<a href="https://mansamarkets.com">Mansa Markets</a>'
CREDIT_FX = f"Source: {MANSA}; exchange rates from Yahoo Finance; calculations: The Analytical Investor."
CREDIT = f"Source: {MANSA}; calculations: The Analytical Investor."

e = html.escape


def style() -> str:
    dark = ";".join(f"--s{i + 1}:{c}" for i, c in enumerate(DARK))
    light = ";".join(f"--s{i + 1}:{c}" for i, c in enumerate(LIGHT))
    cls = "".join(f".fmc .c{i}{{stroke:var(--s{i})}}.fmc .f{i}{{fill:var(--s{i})}}" for i in range(1, 6))
    return (
        "<style>"
        f".fmc{{{light};margin:2rem 0;font-size:.875rem;line-height:1.35;"
        "font-variant-numeric:tabular-nums lining-nums;color:var(--ink,#1d2731)}"
        f"@media (prefers-color-scheme:dark){{:root:not([data-theme=\"light\"]) .fmc{{{dark}}}}}"
        f":root[data-theme=\"dark\"] .fmc{{{dark}}}"
        ".fmc svg{display:block;width:100%;height:auto;max-width:32rem;overflow:visible;"
        "font-family:inherit}"
        f"{cls}"
        ".fmc .t{fill:var(--ink,#1d2731)}.fmc .t2{fill:var(--ink-2,#55616c)}"
        ".fmc .grid{stroke:var(--rule,#e3e8ee)}.fmc .axis{stroke:var(--rule-2,#cfd6de)}"
        ".fmc .ctx{stroke:var(--rule-2,#cfd6de)}.fmc .ink{stroke:var(--ink,#1d2731)}"
        ".fmc .fink{fill:var(--ink,#1d2731)}.fmc .ring{stroke:var(--paper,#f7f9fb)}"
        ".fmc .fpaper{fill:var(--paper,#f7f9fb)}.fmc .edge{stroke:var(--ink-3,#646f7a)}"
        ".fmc .halo{paint-order:stroke;stroke:var(--paper,#f7f9fb);stroke-width:3px;"
        "stroke-linejoin:round}"
        ".fmc .hit{stroke:transparent;fill:none}"
        ".fmc .ttl{margin:0 0 .25rem;font-weight:500}"
        ".fmc .sub{margin:0 0 .8rem;color:var(--ink-2,#55616c)}"
        ".fmc .key{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:0 0 .6rem;font-size:.8125rem;"
        "color:var(--ink-2,#55616c)}"
        ".fmc .key span{display:inline-flex;align-items:center;gap:.35rem}"
        ".fmc figcaption{margin-top:.6rem;font-size:.8125rem;color:var(--ink-2,#55616c)}"
        ".fmc details{margin-top:.5rem;font-size:.8125rem;color:var(--ink-2,#55616c)}"
        ".fmc summary{cursor:pointer}"
        ".fmc table{border-collapse:collapse;margin-top:.5rem;width:100%}"
        ".fmc th,.fmc td{padding:.2rem .5rem .2rem 0;text-align:right;"
        "border-bottom:1px solid var(--rule,#e3e8ee)}"
        ".fmc th:first-child,.fmc td:first-child{text-align:left}"
        "</style>")


def figure(name: str, title: str, sub: str, body: str, caption: str, table: str,
           key: str = "") -> str:
    return "\n".join([
        f"<!-- Paste into a Custom HTML block where the article says [Chart: {name}]. Built by",
        "     articles/frontier_charts.py in analytical-investor-toolkit; rebuild, don't edit. -->",
        style(),
        '<figure class="fmc">',
        f'<p class="ttl">{title}</p>',
        f'<p class="sub">{sub}</p>',
        key,
        body,
        f"<figcaption>{caption}</figcaption>",
        f"<details><summary>Show the numbers</summary>{table}</details>",
        "</figure>", ""])


def table(head: list, rows: list) -> str:
    h = "".join(f"<th>{e(str(x))}</th>" for x in head)
    num = lambda x: bool(re.fullmatch(r"[−+\-×]?[\d.,]+%?(–[\d.,]+)?( / [\d.,]+)?", str(x)))
    b = "".join("<tr>" + "".join(f"<td>{e(str(x))}</td>" if num(x) or i == 0 else
                                 f'<td style="text-align:left">{e(str(x))}</td>' for i, x in enumerate(r))
                + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def swatch(slot: int | None, kind: str = "line") -> str:
    """Legend key: a short line, a dot or a ring, in a slot colour (None = ink)."""
    col = f"var(--s{slot},{LIGHT[slot - 1]})" if slot else f"var(--ink,{INK})"
    if kind == "line":
        return (f'<svg width="18" height="8" aria-hidden="true" style="display:inline;width:18px;'
                f'max-width:none"><line x1="1" y1="4" x2="17" y2="4" stroke="{LIGHT[(slot or 1) - 1]}" '
                f'style="stroke:{col}" stroke-width="2" stroke-linecap="round"/></svg>')
    if kind == "ring":
        return (f'<span aria-hidden="true" style="width:10px;height:10px;border-radius:50%;'
                f'box-sizing:border-box;border:2px solid {col};background:var(--paper,{PAPER})"></span>')
    return (f'<span aria-hidden="true" style="width:10px;height:10px;border-radius:50%;'
            f'background:{col}"></span>')


def key(items: list) -> str:
    return '<div class="key" aria-hidden="true">' + "".join(
        f"<span>{swatch(s, k)}{e(label)}</span>" for s, k, label in items) + "</div>"


def path(xs, ys) -> str:
    pts = [(x, y) for x, y in zip(xs, ys) if np.isfinite(y)]
    return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def svg(h: float, label: str, inner: str) -> str:
    return (f'<svg viewBox="0 0 {W} {h:.0f}" role="img" aria-label="{e(label)}" '
            f'font-size="12">{inner}</svg>')


def text(x, y, s, cls="t2", anchor="start", size=None, extra="") -> str:
    fill = INK if cls.split()[0] == "t" else INK2
    sz = f' font-size="{size}"' if size else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" fill="{fill}" text-anchor="{anchor}"'
            f'{sz}{extra}>{e(s)}</text>')


def pct(x, d=0, sign=False) -> str:
    s = f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%"
    return s.replace("-", "−")


# --------------------------------------------------------------------------- article 2

def a2_volatility(n2: dict) -> str:
    rows = [r for r in n2["volatility"] if r["exchange"] not in ("zimbabwe",)]
    spx = next(r for r in rows if r["exchange"] == "sp500")
    rows = sorted([r for r in rows if r["exchange"] != "sp500"], key=lambda r: -r["vol_unsmoothed"])
    top = 0.25
    x = lambda v: 100 * v / top
    grid = "display:grid;grid-template-columns:minmax(6.5rem,32%) minmax(0,1fr) 3rem;gap:.5rem;align-items:center"
    track = "position:relative;height:18px"
    dot = ("position:absolute;top:4px;width:10px;height:10px;margin-left:-5px;border-radius:50%;"
           "box-sizing:border-box;box-shadow:0 0 0 2px var(--paper,#f7f9fb)")
    out = ['<div role="list" aria-label="Volatility on paper and corrected, by exchange">']
    for r in rows + [spx]:
        lo, hi = sorted([r["vol"], r["vol_unsmoothed"]])
        is_spx = r["exchange"] == "sp500"
        col = f"var(--ink,{INK})" if is_spx else f"var(--s1,{LIGHT[0]})"
        note = ("index, no correction needed" if is_spx else
                "no correction: returns don't lag" if not r["corrected"] else
                f'{r["multiplier"]:.2f} times the figure on paper')
        weights = "" if is_spx else f', {r["weights"]} weights'
        tip = (f'{r["name"]}: {pct(r["vol"], 1)} on paper, {pct(r["vol_unsmoothed"], 1)} corrected '
               f'({note}{weights})')
        marks = (f'<span style="position:absolute;top:8px;height:2px;left:{x(lo):.2f}%;'
                 f'width:{x(hi) - x(lo):.2f}%;background:{col};opacity:.45"></span>')
        if r["corrected"]:
            marks += (f'<span style="{dot};left:{x(r["vol"]):.2f}%;border:2px solid {col};'
                      f'background:var(--paper,{PAPER})"></span>')
        marks += f'<span style="{dot};left:{x(r["vol_unsmoothed"]):.2f}%;background:{col}"></span>'
        ref = (f'<span aria-hidden="true" style="position:absolute;top:-4px;bottom:-4px;width:1px;'
               f'left:{x(spx["vol"]):.2f}%;background:var(--ink-2,{INK2});opacity:.55"></span>')
        star = "*" if r.get("weights") == "equal" else ""
        out.append(
            f'<div role="listitem" title="{e(tip)}" aria-label="{e(tip)}" style="{grid};padding:.2rem 0;'
            f'border-bottom:1px solid var(--rule,{RULE})">'
            f'<span style="{"font-weight:500;" if is_spx else ""}">{e(r["name"])}{star}</span>'
            f'<span style="{track}">{ref}{marks}</span>'
            f'<span style="text-align:right;font-weight:600">{pct(r["vol_unsmoothed"], 1)}</span></div>')
    ticks = "".join(f'<span style="position:absolute;left:{x(t):.2f}%;transform:translateX(-50%)">'
                    f'{int(round(t * 100))}%</span>' for t in [0, .05, .1, .15, .2, .25])
    out.append(f'<div aria-hidden="true" style="{grid};padding-top:.3rem;font-size:.75rem;'
               f'color:var(--ink-2,{INK2})"><span></span><span style="position:relative;height:1rem">'
               f'{ticks}</span><span></span></div></div>')
    k = key([(1, "ring", "On paper: daily closes as a factsheet shows them"),
             (1, "dot", "Corrected for days without trades (Geltner)")])
    tab = table(["Exchange", "On paper", "Corrected", "Lag-1 autocorrelation", "Monthly-return check"],
                [[r["name"], pct(r["vol"], 1), pct(r["vol_unsmoothed"], 1), f'{r["ac1"]:.2f}',
                  pct(r["vol_monthly"], 1)] for r in rows + [spx]])
    w0, w1 = n2["vol_window"]
    cap = (f"Annualized volatility of daily returns in local currency, {fmt_date(w0)} to "
           f"{fmt_date(w1)}. Each exchange is a basket of its ordinary shares, weighted by market "
           "cap and rebuilt each January, with secondary listings left out (*equal weights where "
           "the data has no market caps). "
           "The thin vertical line is the S&P 500. Where returns don't lag (Johannesburg, Uganda, "
           "Zambia) there is nothing to correct. Zimbabwe's ZSE is left out: hyperinflation and "
           "currency changes swamp the measure. So is Namibia: without the Johannesburg companies "
           "also listed in Windhoek, too few Namibian shares have prices to stand for the market. "
           f"{CREDIT} S&P 500: Yahoo Finance.")
    return figure("chart-a2-1-volatility.html",
                  "Corrected for stale prices, Nairobi is riskier than the S&P 500",
                  "Annualized volatility over ten years, as measured and corrected", "\n".join(out),
                  cap, tab, k)


def fmt_date(s: str) -> str:
    return pd.Timestamp(s).strftime("%-d %B %Y")


def small_multiples(panels: list, ylog: bool, yticks: list, ytick_label, xticks: list,
                    xlabel_fn, h_panel=150, label="", vline=None, end_labels=True,
                    xcaption="") -> tuple[str, float]:
    """2x2 grid of line panels sharing both scales. panels: dicts with title, x (numbers),
    series [(values, slot, name)]."""
    gap_x, gap_y, left, top_pad = 26, 44 if xcaption else 40, 34, 18
    pw = (W - left - gap_x - 30) / 2
    ys = np.concatenate([np.asarray(v, float) for p in panels for v, _, _ in p["series"]])
    ys = ys[np.isfinite(ys)]
    lo, hi = min(min(ys), min(yticks)), max(max(ys), max(yticks))
    f = np.log if ylog else (lambda v: np.asarray(v, float))
    flo, fhi = f(lo), f(hi)
    xs_all = np.concatenate([p["x"] for p in panels])
    xmin, xmax = float(np.min(xs_all)), float(np.max(xs_all))
    out = []
    for i, p in enumerate(panels):
        cx = left + (i % 2) * (pw + gap_x)
        cy = top_pad + (i // 2) * (h_panel + gap_y)
        X = lambda v: cx + (np.asarray(v, float) - xmin) / (xmax - xmin) * pw
        Y = lambda v: cy + h_panel - (f(np.asarray(v, float)) - flo) / (fhi - flo) * h_panel
        out.append(text(cx, cy - 6, p["title"], "t", size=12.5, extra=' font-weight="500"'))
        for t in yticks:
            y = float(Y(t))
            out.append(f'<line x1="{cx:.1f}" x2="{cx + pw:.1f}" y1="{y:.1f}" y2="{y:.1f}" class="grid" '
                       f'stroke="{RULE}" stroke-width="1"/>')
            if i % 2 == 0:
                out.append(text(cx - 5, y + 4, ytick_label(t), anchor="end", size=11))
        for j, t in enumerate(xticks):
            xx = float(X(t))
            anchor = "start" if j == 0 else "end" if j == len(xticks) - 1 else "middle"
            out.append(text(xx, cy + h_panel + 14, xlabel_fn(t), anchor=anchor, size=11))
        if xcaption and i == len(panels) - 1:
            out.append(text(left + pw + gap_x / 2, cy + h_panel + 28, xcaption, anchor="middle", size=10.5))
        if vline is not None:
            xx = float(X(vline))
            out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{cy:.1f}" y2="{cy + h_panel:.1f}" '
                       f'class="axis" stroke="{RULE2}" stroke-width="1"/>')
        for vals, slot, name in p["series"]:
            px, py = X(p["x"]), Y(vals)
            d = path(px, py)
            last = np.where(np.isfinite(py))[0][-1]
            out.append(f'<path d="{d}" fill="none" class="c{slot}" stroke="{LIGHT[slot - 1]}" '
                       f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            out.append(f'<path d="{d}" class="hit" stroke-width="10"><title>{e(p["title"])}, '
                       f'{e(name)}: ends at {e(p["fmt"](vals[last]))}</title></path>')
            out.append(f'<circle cx="{px[last]:.1f}" cy="{py[last]:.1f}" r="4" class="f{slot} ring" '
                       f'fill="{LIGHT[slot - 1]}" stroke="{PAPER}" stroke-width="2"/>')
        if end_labels:
            ends = sorted([(float(Y(v[np.where(np.isfinite(v))[0][-1]])), p["fmt"](v[np.where(np.isfinite(v))[0][-1]]))
                           for v, _, _ in p["series"]])
            for j in range(1, len(ends)):  # keep labels 12 units apart
                if ends[j][0] - ends[j - 1][0] < 12:
                    ends[j] = (ends[j - 1][0] + 12, ends[j][1])
            for y, s in ends:
                out.append(text(cx + pw + 6, y + 4, s, "t", size=11))
    h = top_pad + 2 * (h_panel + gap_y)
    return svg(h, label, "".join(out)), h


def a2_cumulative(local, usd) -> str:
    end = usd.dropna(how="all").index.max()
    panels, rows = [], []
    for ex, title in [("nigeria", "Lagos (Nigeria)"), ("egypt", "Cairo (Egypt)"),
                      ("ghana", "Ghana"), ("kenya", "Nairobi (Kenya)")]:
        d = pd.concat([local[ex], usd[ex]], axis=1, keys=["l", "u"]).loc["2014-01-01":end].dropna()
        m = (1 + d).cumprod().resample("ME").last()
        m = pd.concat([pd.DataFrame({"l": [1.0], "u": [1.0]}, index=[d.index[0] - pd.Timedelta(days=1)]), m])
        x = m.index.year + (m.index.dayofyear - 1) / 365.25
        panels.append({"title": title, "x": np.asarray(x), "fmt": lambda v: f"×{v:.2f}",
                       "series": [(m.l.values, 2, "local currency"), (m.u.values, 1, "US dollars")]})
        for yr, r in m.resample("YE").last().iterrows():
            rows.append([title, yr.year, f"{r.l:.2f}", f"{r.u:.2f}"])
    body, _ = small_multiples(panels, True, [0.25, 0.5, 1, 2, 4, 8],
                              lambda t: f"{t:g}", [2015, 2020, 2025], lambda t: f"{t:.0f}",
                              label="Cumulative returns in local currency and US dollars, four markets, 2014 to 2026")
    k = key([(2, "line", "Local currency"), (1, "line", "US dollars")])
    cap = ("Value of 1 unit invested in January 2014 (Ghana: January 2015, where its data begin), "
           f"dividends included where the data adjusts for them, to {fmt_date(str(end.date()))}. "
           "Log scale: each gridline doubles. Exchange baskets weighted by market cap, rebuilt each "
           "January, secondary listings left out. For comparison, Nigeria's All-Share index (prices "
           "only, no dividends) rose from 41,329 at the end of 2013 to 252,367 on 12 November 2026, "
           f"×6.1 in naira. {CREDIT_FX}")
    tab = table(["Market", "Year end", "Local currency", "US dollars"], rows)
    lagos = [r for r in rows if r[0] == "Lagos (Nigeria)"][-1]
    lx, ux = float(lagos[2]), float(lagos[3])
    fold = {2: "twofold", 3: "threefold", 4: "fourfold", 5: "fivefold", 6: "sixfold",
            7: "sevenfold", 8: "eightfold", 9: "ninefold", 10: "tenfold"}.get(round(lx), f"{lx:.0f}-fold")
    headline = (f"In Lagos, shares rose {fold} in naira and "
                f"{'lost' if ux < 1 else 'gained'} {abs(ux - 1):.0%} in dollars")
    return figure("chart-a2-2-local-vs-dollars.html", headline,
                  "Growth of 1 unit invested in January 2014, local currency against US dollars",
                  body, cap, tab, k)


def a2_events(local, usd, fx) -> str:
    events = [("Egypt, November 2016", "egypt", "2016-11-03"), ("Egypt, March 2024", "egypt", "2024-03-06"),
              ("Nigeria, June 2023", "nigeria", "2023-06-14"), ("Nigeria, January 2024", "nigeria", "2024-01-29")]
    panels, rows = [], []
    for title, ex, day in events:
        d = pd.concat([local[ex], usd[ex]], axis=1, keys=["l", "u"]).dropna()
        i = d.index.searchsorted(pd.Timestamp(day))
        w = d.iloc[i - 60: i + 61]
        # Indexed to the window's first day, so the end values are the window returns the
        # article quotes; the first-week fall shows as the drop at day 0.
        lv = (1 + w.l.iloc[1:]).cumprod()
        uv = (1 + w.u.iloc[1:]).cumprod()
        lv = pd.concat([pd.Series([1.0], index=[w.index[0]]), lv]) - 1
        uv = pd.concat([pd.Series([1.0], index=[w.index[0]]), uv]) - 1
        x = np.arange(-60, -60 + len(w))
        panels.append({"title": title, "x": x, "fmt": lambda v: pct(v, 0, True),
                       "series": [(lv.values, 2, "local currency"), (uv.values, 1, "US dollars")]})
        for t in [-60, 0, 5, 20, 60]:
            j = t + 60
            if j < len(w):
                rows.append([title, t, str(w.index[j].date()), pct(lv.iloc[j], 1, True), pct(uv.iloc[j], 1, True)])
    body, _ = small_multiples(panels, False, [-0.4, -0.2, 0, 0.2, 0.4],
                              lambda t: pct(t, 0, True) if t else "0", [-60, 0, 60],
                              lambda t: f"{t:+.0f}".replace("-", "−") if t else "0", vline=0,
                              xcaption="Trading days from the devaluation",
                              label="Share prices in local currency and US dollars, 60 trading days either side of four devaluations")
    k = key([(2, "line", "Local currency"), (1, "line", "US dollars")])
    cap = ("Change from 60 trading days before each devaluation to 60 days after; day 0, the "
           "vertical line, is the devaluation. Egypt floated the pound on 3 November 2016 and 6 March 2024; Nigeria "
           "unified its exchange-rate windows on 14 June 2023 and changed how the official rate is "
           "set at the end of January 2024. Ghana's 2022 fall was gradual, with no single date, so "
           f"it isn't shown. Exchange baskets weighted by market cap. {CREDIT_FX}")
    tab = table(["Devaluation", "Trading day", "Date", "Local currency", "US dollars"], rows)
    return figure("chart-a2-3-devaluations.html",
                  "Local prices rose through each devaluation; dollar holders lost in a week",
                  "Change over 60 trading days either side of four devaluations, local currency against US dollars",
                  body, cap, tab, k)


# --------------------------------------------------------------------------- article 3

GROUP = {"south-africa": 1, "namibia": 1, "egypt": 2, "nigeria": 3, "kenya": 4, "ivory-coast": 5}


def stress_layout(n: int, edges: list, iters=400, seed=0) -> np.ndarray:
    """Stress majorization on hop distances (Gansner, Koren & North 2004): every pair of
    stocks sits about as far apart as the number of tree links between them."""
    i = [a for a, b in edges] + [b for a, b in edges]
    j = [b for a, b in edges] + [a for a, b in edges]
    D = shortest_path(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr(), unweighted=True)
    # classical MDS start
    J = np.eye(n) - 1 / n
    Bm = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(Bm)
    X = vecs[:, -2:] * np.sqrt(np.maximum(vals[-2:], 1e-9))
    X += np.random.default_rng(seed).normal(0, 1e-3, X.shape)
    Wt = 1 / np.where(D > 0, D, 1) ** 2
    np.fill_diagonal(Wt, 0)
    for _ in range(iters):
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        np.fill_diagonal(dist, 1)
        coef = Wt * D / dist
        X = ((Wt[:, :, None] * X[None, :, :]).sum(1) + (coef[:, :, None] * diff).sum(1)) / Wt.sum(1)[:, None]
    # rotate so the long axis is horizontal
    X -= X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt.T


def a3_tree(tree: dict, n3: dict) -> str:
    nodes = tree["nodes"]
    idx = {nd["id"]: k for k, nd in enumerate(nodes)}
    edges = [(idx[ed["a"]], idx[ed["b"]]) for ed in tree["edges"]]
    X = stress_layout(len(nodes), edges)
    H = 330
    pad = 14
    span = X.max(0) - X.min(0)
    s = min((W - 2 * pad) / span[0], (H - 2 * pad) / span[1])
    P = (X - X.min(0)) * s + pad
    P[:, 0] += (W - 2 * pad - span[0] * s) / 2
    P[:, 1] += (H - 2 * pad - span[1] * s) / 2
    out = []
    d = "".join(f"M{P[a, 0]:.1f},{P[a, 1]:.1f}L{P[b, 0]:.1f},{P[b, 1]:.1f}" for a, b in edges)
    out.append(f'<path d="{d}" class="edge" stroke="#646f7a" stroke-width=".6" stroke-opacity=".55" fill="none"/>')
    # grey first, then the coloured groups on top
    order = sorted(range(len(nodes)), key=lambda k: GROUP.get(nodes[k]["exchange"], 0))
    for k in order:
        nd = nodes[k]
        g = GROUP.get(nd["exchange"])
        ring = (nd["exchange"] == "namibia" or
                (nd["exchange"] == "ivory-coast" and nd["country"] != "Côte d'Ivoire"))
        tip = f'{nd["name"]} ({B.name(nd["exchange"])}' + (
            f', {nd["country"]}' if nd["exchange"] == "ivory-coast" else "") + ")"
        if g is None:
            out.append(f'<circle cx="{P[k, 0]:.1f}" cy="{P[k, 1]:.1f}" r="2.6" class="fink" fill="{INK}" '
                       f'fill-opacity=".28"><title>{e(tip)}</title></circle>')
        elif ring:
            out.append(f'<circle cx="{P[k, 0]:.1f}" cy="{P[k, 1]:.1f}" r="2.6" class="fpaper c{g}" '
                       f'fill="{PAPER}" stroke="{LIGHT[g - 1]}" stroke-width="1.5"><title>{e(tip)}</title></circle>')
        else:
            out.append(f'<circle cx="{P[k, 0]:.1f}" cy="{P[k, 1]:.1f}" r="2.9" class="f{g} ring" '
                       f'fill="{LIGHT[g - 1]}" stroke="{PAPER}" stroke-width=".6"><title>{e(tip)}</title></circle>')
    # direct labels: one per exchange, at the densest part of its branch, pushed outward
    centre = P.mean(0)
    labels, boxes = [], []
    for ex in ["south-africa", "egypt", "nigeria", "kenya", "ivory-coast", "morocco", "malawi"]:
        pts = P[[k for k, nd in enumerate(nodes) if nd["exchange"] == ex]]
        if len(pts) < 5:
            continue
        m = np.median(pts, 0)
        v = m - centre
        v = v / (np.linalg.norm(v) + 1e-9)
        far = pts[np.argmax((pts - centre) @ v)]
        p = far + v * 10
        name = {"ivory-coast": "BRVM"}.get(ex, B.name(ex))
        s_ = f"{name} ({len(pts)})"
        tw = 6.6 * len(s_)
        anchor = "start" if v[0] > 0.3 else "end" if v[0] < -0.3 else "middle"
        x0 = {"start": p[0], "end": p[0] - tw, "middle": p[0] - tw / 2}[anchor]
        x0 = float(np.clip(x0, 2, W - 2 - tw))
        y = float(np.clip(p[1] + 4, 12, H - 2))
        for dy in [0, 14, -14, 28, -28, 42, -42]:  # step away from labels already placed
            yy = float(np.clip(y + dy, 12, H - 2))
            box = (x0, yy - 11, x0 + tw, yy + 3)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes):
                y = yy
                break
        boxes.append((x0, y - 11, x0 + tw, y + 3))
        x, anchor = x0, "start"
        labels.append(text(x, y, s_, "t halo", anchor=anchor, size=11.5,
                           extra=' font-weight="500"'))
    out += labels
    body = svg(H, "Minimum spanning tree of 591 liquid African stocks, coloured by exchange", "".join(out))
    k = key([(1, "dot", "Johannesburg"), (1, "ring", "Namibia (rand)"), (2, "dot", "Cairo"),
             (3, "dot", "Lagos"), (4, "dot", "Nairobi"), (5, "dot", "BRVM, Côte d'Ivoire"),
             (5, "ring", "BRVM, other member states")]) .replace(
        "</div>", '<span><span aria-hidden="true" style="width:10px;height:10px;border-radius:50%;'
                  f'background:var(--ink,{INK});opacity:.28"></span>Other exchanges</span></div>')
    # table: each exchange's links
    ex_of = {nd["id"]: nd["exchange"] for nd in nodes}
    rows = []
    for ex in sorted({nd["exchange"] for nd in nodes}, key=lambda x: -sum(nd["exchange"] == x for nd in nodes)):
        links = [(a, b) for a, b in ((ed["a"], ed["b"]) for ed in tree["edges"]) if ex in (ex_of[a], ex_of[b])]
        same = sum(ex_of[a] == ex_of[b] for a, b in links)
        rows.append([B.name(ex), sum(nd["exchange"] == ex for nd in nodes), len(links),
                     pct(same / len(links)) if links else "–"])
    t = n3["tree_usd"]
    cap = (f"Each dot is one of {n3['stocks']} shares that traded through most of the five years to "
           f"{fmt_date(n3['window'][1])}; each line joins a share to the one it moves most closely "
           "with (weekly US$ returns, one week of leads and lags), with no labels given to the "
           f"algorithm. {pct(t['same_country'])} of the {t['links']} links join two companies "
           f"listed in the same country. Rings mark the cases where country and currency differ: "
           "Namibian listings (priced in rand-pegged Namibian dollars) and BRVM companies based "
           "outside Côte d'Ivoire. Grey: Casablanca, Malawi, Mauritius, Uganda and Tanzania. "
           f"{CREDIT_FX}")
    tab = table(["Exchange", "Stocks", "Tree links", "Links within the same exchange"], rows)
    return figure("chart-a3-1-tree.html",
                  "Left to group themselves, African stocks sort by where they're listed",
                  "Minimum spanning tree of weekly US$ returns, 591 stocks, coloured by exchange",
                  body, cap, tab, k)


def a3_agreement(n3: dict) -> str:
    k = str(n3["k"])
    usd, loc = n3["agreement_usd"][k]["sector_subset"], n3["agreement_local"][k]["sector_subset"]
    grid = "display:grid;grid-template-columns:minmax(5rem,24%) minmax(0,1fr) 2.6rem;gap:.5rem;align-items:center"
    out = ['<div role="list" aria-label="Adjusted Rand index by label and currency">']
    for lab, name in [("currency", "Currency"), ("country", "Country"), ("sector", "Sector")]:
        bars = ""
        for slot, v, cur in [(2, loc[lab], "local currency"), (1, usd[lab], "US dollars")]:
            tip = f"{name}, {cur}: {v:.2f}"
            bars += (f'<div title="{e(tip)}" aria-label="{e(tip)}" role="listitem" style="{grid};margin:2px 0">'
                     f'<span></span><span style="display:block"><span style="display:block;height:12px;'
                     f'width:{max(100 * v, 0.6):.2f}%;background:var(--s{slot},{LIGHT[slot - 1]});'
                     f'border-radius:0 4px 4px 0"></span></span><span style="text-align:right;'
                     f'font-weight:{600 if slot == 1 else 400}">{v:.2f}</span></div>')
        out.append(f'<div style="padding:.35rem 0;border-bottom:1px solid var(--rule,{RULE})">'
                   f'<div style="{grid}"><span style="font-weight:500">{name}</span><span></span><span></span></div>'
                   f"{bars}</div>")
    ticks = "".join(f'<span style="position:absolute;left:{100 * t:.0f}%;transform:translateX(-50%)">{t:g}</span>'
                    for t in [0, .25, .5, .75, 1])
    out.append(f'<div aria-hidden="true" style="{grid};padding-top:.3rem;font-size:.75rem;color:var(--ink-2,{INK2})">'
               f'<span></span><span style="position:relative;height:1rem">{ticks}</span><span></span></div></div>')
    keyh = key([(2, "dot", "Local currency"), (1, "dot", "US dollars")])
    rows = [[name, f"{loc[lab]:.3f}", f"{usd[lab]:.3f}"] for lab, name in
            [("currency", "Currency"), ("country", "Country"), ("sector", "Sector")]]
    a_all = n3["agreement_usd"][k]["all"]
    rows.append(["All 591 stocks, US$: currency / country",
                 f'{n3["agreement_local"][k]["all"]["currency"]:.3f} / {n3["agreement_local"][k]["all"]["country"]:.3f}',
                 f'{a_all["currency"]:.3f} / {a_all["country"]:.3f}'])
    cap = (f"Adjusted Rand index between the {k} groups the data forms and each label: 1 means the groups "
           "match the label exactly, 0 no better than chance. Only "
           f"{n3['with_sector']} of the {n3['stocks']} stocks have a sector label (Mansa has none for "
           "Cairo, Casablanca, the BRVM or Mauritius), so all three bars use those stocks. Sector "
           "names are mapped by hand to ten broad groups. "
           f"{CREDIT_FX}")
    return figure("chart-a3-2-agreement.html",
                  "In dollars, the groups match currency and country, not sector",
                  f"How closely the data's own groups match each label, {n3['with_sector']} stocks with a sector",
                  "\n".join(out), cap, table(["Label", "Local currency", "US dollars"], rows), keyh)


def a3_cases(n3: dict) -> str:
    b = n3["brvm"]
    nam = n3["namibia"]["dual_listed"]
    kcb = n3["cross_listed"]["KCB Group"][0]
    rows = [("BRVM: two companies from the same member state", [b["by_home_country"]["mean_same"]],
             f'{b["by_home_country"]["pairs_same"]} pairs'),
            ("BRVM: two companies from different member states", [b["by_home_country"]["mean_diff"]],
             f'{b["by_home_country"]["pairs_diff"]} pairs'),
            ("A BRVM company and a company on another exchange", [b["mean_with_other_exchanges"]],
             "average over all pairs"),
            ("Namibian listing and its Johannesburg twin", [r["corr_usd"] for r in nam],
             ", ".join(f'{r["name"]} {r["corr_usd"]:.2f}' for r in nam)),
            ("KCB in Dar es Salaam and KCB in Nairobi", [kcb["lagged_corr_usd"]],
             f'{kcb["weeks_both"]} weeks with trades in both')]
    grid = "display:grid;grid-template-columns:minmax(8rem,40%) minmax(0,1fr) 3.4rem;gap:.5rem;align-items:center"
    dot = ("position:absolute;top:5px;width:10px;height:10px;margin-left:-5px;border-radius:50%;"
           f"background:var(--s1,{LIGHT[0]});box-shadow:0 0 0 2px var(--paper,{PAPER})")
    out = ['<div role="list" aria-label="Average weekly correlation, by case">']
    for name, vals, note in rows:
        marks = "".join(f'<span style="{dot};left:{100 * max(v, 0):.2f}%"></span>' for v in vals)
        val = f"{vals[0]:.2f}" if len(vals) == 1 else f"{min(vals):.2f}–{max(vals):.2f}"
        tip = f"{name}: {val} ({note})"
        out.append(f'<div role="listitem" title="{e(tip)}" aria-label="{e(tip)}" style="{grid};padding:.35rem 0;'
                   f'border-bottom:1px solid var(--rule,{RULE})"><span>{e(name)}</span>'
                   f'<span style="position:relative;height:20px">{marks}</span>'
                   f'<span style="text-align:right;font-weight:600">{val}</span></div>')
    ticks = "".join(f'<span style="position:absolute;left:{100 * t:.0f}%;transform:translateX(-50%)">{t:g}</span>'
                    for t in [0, .5, 1])
    out.append(f'<div aria-hidden="true" style="{grid};padding-top:.3rem;font-size:.75rem;color:var(--ink-2,{INK2})">'
               f'<span></span><span style="position:relative;height:1rem">{ticks}</span><span></span></div></div>')
    cap = ("Correlation of weekly US$ returns over the five years to "
           f"{fmt_date(n3['window'][1])}, with one week of leads and lags. BRVM home countries come "
           "from each company's ticker. The Kenyan cross-listings barely trade: Mansa's data shows "
           "no trades in KCB, Equity or East African Breweries in Kampala in five years, and "
           "Kigali's prices start in 2026, so KCB in Dar es Salaam (in the data from June 2025) is the "
           f"only pair that can be measured. {CREDIT_FX}")
    tab = table(["Case", "Correlation", "Based on"], [[n, (f"{v[0]:.3f}" if len(v) == 1 else
                                                         f"{min(v):.3f}–{max(v):.3f}"), note] for n, v, note in rows])
    return figure("chart-a3-3-country-or-currency.html",
                  "Inside the BRVM, a company's home country makes no difference",
                  "Average weekly correlation in the cases that split country from currency",
                  "\n".join(out), cap, tab)


# --------------------------------------------------------------------------- article 4

def a4_covid(usd, glob) -> str:
    start, end, base = "2020-02-03", "2020-06-30", "2020-02-19"
    days = pd.bdate_range(start, end)
    acwi = glob["ACWI"].reindex(days).ffill()
    series = {}
    for ex in usd:
        s = usd[ex].loc[start:end]
        if ex in B.TOO_FEW or s.notna().sum() < 80:
            continue
        lv = (1 + s.fillna(0)).cumprod()
        series[ex] = lv / lv.loc[:base].iloc[-1] - 1
    g = acwi / acwi.loc[:base].iloc[-1] - 1
    H, left, top, ph = 250, 34, 10, 210
    pw = W - left - 8
    t0, t1 = days[0], days[-1]
    X = lambda d: left + (pd.DatetimeIndex(d) - t0).days / (t1 - t0).days * pw
    lo, hi = -0.55, 0.12
    Y = lambda v: top + (hi - np.asarray(v, float)) / (hi - lo) * ph
    out = []
    for t in [-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1]:
        y = float(Y(t))
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" class="{"axis" if t == 0 else "grid"}" '
                   f'stroke="{RULE2 if t == 0 else RULE}" stroke-width="1"/>')
        out.append(text(left - 5, y + 4, pct(t, 0, True) if t else "0", anchor="end", size=11))
    for m in pd.date_range("2020-03-01", "2020-06-01", freq="MS"):
        out.append(text(float(X([m])[0]), top + ph + 15, m.strftime("%b"), anchor="middle", size=11))
    out.append(text(float(X([pd.Timestamp("2020-02-03")])[0]), top + ph + 15, "Feb", anchor="start", size=11))
    hl = {"south-africa": 1, "egypt": 2, "nigeria": 3, "kenya": 4}
    for ex, s in series.items():
        if ex in hl:
            continue
        out.append(f'<path d="{path(X(s.index), Y(s.values))}" fill="none" class="ctx" stroke="{RULE2}" '
                   f'stroke-width="1"><title>{e(B.name(ex))}: {pct(s.iloc[-1], 0, True)} by 30 June</title></path>')
    for ex, slot in hl.items():
        s = series[ex]
        d = path(X(s.index), Y(s.values))
        out.append(f'<path d="{d}" fill="none" class="c{slot}" stroke="{LIGHT[slot - 1]}" stroke-width="2" '
                   'stroke-linejoin="round"/>')
        out.append(f'<path d="{d}" class="hit" stroke-width="10"><title>{e(B.name(ex))}: low '
                   f'{pct(s.min(), 0, True)} on {s.idxmin():%-d %B}, {pct(s.iloc[-1], 0, True)} by 30 June</title></path>')
    d = path(X(g.index), Y(g.values))
    out.append(f'<path d="{d}" fill="none" class="ink" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>')
    out.append(f'<path d="{d}" class="hit" stroke-width="10"><title>Global stocks (ACWI): low {pct(g.min(), 0, True)} '
               f'on {g.idxmin():%-d %B}, {pct(g.iloc[-1], 0, True)} by 30 June</title></path>')
    # two direct labels: Johannesburg's low and global stocks' low
    j = series["south-africa"]
    lx = float(X([pd.Timestamp("2020-04-20")])[0])
    for s, slot, name, ly in [(g, None, "Global stocks", float(Y(-0.43))), (j, 1, "Johannesburg", float(Y(-0.50)))]:
        x, y = float(X([s.idxmin()])[0]), float(Y(s.min()))
        cls = f"f{slot} ring" if slot else "fink ring"
        out.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx - 3:.1f}" y2="{ly - 4:.1f}" class="axis" '
                   f'stroke="{RULE2}" stroke-width="1"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="{cls}" fill="{LIGHT[(slot or 1) - 1] if slot else INK}" '
                   f'stroke="{PAPER}" stroke-width="2"/>')
        out.append(text(lx, ly, f"{name}, low {pct(s.min(), 0, True)}", "t halo", size=11.5))
    body = svg(H, "US dollar value of African exchange baskets and global stocks, February to June 2020", "".join(out))
    ctx = (f'<svg width="18" height="8" aria-hidden="true" style="display:inline;width:18px;max-width:none">'
           f'<line x1="1" y1="4" x2="17" y2="4" stroke="{RULE2}" style="stroke:var(--rule-2,{RULE2})" '
           'stroke-width="1"/></svg>')
    k = key([(None, "line", "Global stocks (ACWI)"), (1, "line", "Johannesburg"), (2, "line", "Cairo"),
             (3, "line", "Lagos"), (4, "line", "Nairobi")]).replace(
        "</div>", f"<span>{ctx}Other African exchanges</span></div>")
    rows = []
    for ex, s in list(series.items()) + [("ACWI", g)]:
        wk = (1 + s).loc["2020-03-13":"2020-03-20"]
        week = wk.iloc[-1] / wk.iloc[0] - 1
        rows.append([B.name(ex) if ex != "ACWI" else "Global stocks (ACWI)", pct(s.min(), 1, True),
                     f"{s.idxmin():%-d %b}", pct(week, 1, True), pct(s.iloc[-1], 1, True)])
    cap = ("Change in US dollars since 19 February 2020. Exchange baskets weighted by market cap; "
           "global stocks are the iShares MSCI ACWI ETF. Grey lines: the other African exchanges with "
           f"data for 2020. {CREDIT_FX} ACWI: Yahoo Finance.")
    tab = table(["Market", "Low", "Date of low", "Week of 16–20 March", "30 June"], rows)
    return figure("chart-a4-1-march-2020.html",
                  "In March 2020, Johannesburg fell further than global stocks",
                  "US dollar value since 19 February 2020", body, cap, tab, k)


def a4_rolling(n4: dict) -> str:
    s = pd.DataFrame(n4["rolling"]["series"], index=["pairs", "global"]).T
    s.index = pd.to_datetime(s.index)
    H, left, top, ph = 230, 34, 12, 190
    pw = W - left - 8
    t0, t1 = s.index[0], s.index[-1]
    X = lambda d: left + (pd.DatetimeIndex(d) - t0).days / (t1 - t0).days * pw
    lo, hi = -0.1, 0.8
    Y = lambda v: top + (hi - np.asarray(v, float)) / (hi - lo) * ph
    out = []
    for t in [0, 0.2, 0.4, 0.6, 0.8]:
        y = float(Y(t))
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" class="{"axis" if t == 0 else "grid"}" '
                   f'stroke="{RULE2 if t == 0 else RULE}" stroke-width="1"/>')
        out.append(text(left - 5, y + 4, f"{t:.1f}", anchor="end", size=11))
    for yr in [2014, 2016, 2018, 2020, 2022, 2024, 2026]:
        x = float(X([pd.Timestamp(f"{yr}-01-01")])[0])
        out.append(text(x, top + ph + 15, str(yr), anchor="middle", size=11))
    for col, slot, name in [("global", 2, "with global stocks"), ("pairs", 1, "between African markets")]:
        d = path(X(s.index), Y(s[col].values))
        out.append(f'<path d="{d}" fill="none" class="c{slot}" stroke="{LIGHT[slot - 1]}" stroke-width="2" '
                   'stroke-linejoin="round"/>')
        out.append(f'<path d="{d}" class="hit" stroke-width="10"><title>Median correlation {name}: peak '
                   f'{s[col].max():.2f} in the year to {s[col].idxmax():%-d %B %Y}, latest {s[col].iloc[-1]:.2f}</title></path>')
    pk = s["global"].idxmax()
    x, y = float(X([pk])[0]), float(Y(s["global"].max()))
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f2 ring" fill="{LIGHT[1]}" stroke="{PAPER}" stroke-width="2"/>')
    out.append(text(x - 8, y + 4, f"Year to March 2020: {s['global'].max():.2f}", "t halo", anchor="end", size=11.5))
    body = svg(H, "Rolling 52-week median correlations of African markets, 2012 to 2026", "".join(out))
    k = key([(2, "line", "African market with global stocks"), (1, "line", "Two African markets")])
    yearly = s.resample("YE").last()
    rows = [[str(d.year), f"{r.pairs:.2f}", f"{r['global']:.2f}"] for d, r in yearly.iterrows()]
    r4 = n4["rolling"]
    rows.append(["2017–2019 median", f'{r4["africa_pairs"]["calm_2017_2019_median"]:.2f}',
                 f'{r4["vs_global"]["calm_2017_2019_median"]:.2f}'])
    rows.append(["Peak", f'{r4["africa_pairs"]["peak"]:.2f}', f'{r4["vs_global"]["peak"]:.2f}'])
    cap = ("Median correlation over 52-week windows, plotted at each window's last week: weekly US$ "
           f"returns with one week of leads and lags, across the {len(n4['exchanges'])} exchanges with ten "
           "years of data (Namibia left out: too few shares once the Johannesburg companies also listed "
           f"in Windhoek are excluded), and against the iShares MSCI ACWI ETF. {CREDIT_FX} ACWI: Yahoo Finance.")
    tab = table(["Window ending", "Two African markets", "With global stocks"], rows)
    return figure("chart-a4-2-rolling-correlation.html",
                  "African markets move apart in calm years and together in a global crash",
                  "Median 52-week correlation, between African markets and with global stocks",
                  body, cap, tab, k)


WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 10: "ten", 11: "eleven", 12: "twelve",
         13: "thirteen", 14: "fourteen", 15: "fifteen"}


def a4_bets(n4: dict) -> str:
    b = n4["bets"]
    by, rnd, order = b["by_size"], b["random_mean"], b["order"]
    n = len(by)
    H, left, top, ph = 230, 30, 12, 186
    pw = W - left - 40
    X = lambda i: left + (np.asarray(i, float) - 1) / (n - 1) * pw
    hi = 6
    Y = lambda v: top + (hi - np.asarray(v, float)) / hi * ph
    out = []
    for t in [0, 2, 4, 6]:
        y = float(Y(t))
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" class="{"axis" if t == 0 else "grid"}" '
                   f'stroke="{RULE2 if t == 0 else RULE}" stroke-width="1"/>')
        out.append(text(left - 5, y + 4, str(t), anchor="end", size=11))
    for i in [1, 5, 10, n]:
        out.append(text(float(X(i)), top + ph + 15, str(i), anchor="middle", size=11))
    out.append(text(left + pw / 2, top + ph + 30, "Exchanges held, largest first", anchor="middle", size=11))
    # reference: if every market moved on its own, N bets
    out.append(f'<line x1="{X(1):.1f}" y1="{Y(1):.1f}" x2="{X(hi):.1f}" y2="{Y(hi):.1f}" class="ctx" '
               f'stroke="{RULE2}" stroke-width="1"/>')
    out.append(text(float(X(hi)) + 5, float(Y(hi)) + 10, "If every market moved on its own", size=11))
    xs = np.arange(1, n + 1)
    out.append(f'<path d="{path(X(xs), Y(rnd))}" fill="none" class="c2" stroke="{LIGHT[1]}" stroke-width="2" '
               'stroke-linejoin="round"/>')
    out.append(f'<path d="{path(X(xs), Y(by))}" fill="none" class="c1" stroke="{LIGHT[0]}" stroke-width="2" '
               'stroke-linejoin="round"/>')
    for i, (v, name) in enumerate(zip(by, order), start=1):
        out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" class="f1 ring" fill="{LIGHT[0]}" stroke="{PAPER}" '
                   f'stroke-width="2"><title>Adding {e(name)}: {v:.2f} effective bets from {i} exchange'
                   f'{"s" if i > 1 else ""}</title></circle>')
    out.append(text(float(X(n)) + 7, float(Y(by[-1])) + 4, f"{by[-1]:.1f} bets", "t", size=11.5,
                    extra=' font-weight="600"'))
    body = svg(H + 18, "Effective number of bets as African exchanges are added", "".join(out))
    k = key([(1, "line", "Added largest first"), (2, "line", "Average over random orders")])
    rows = [[i, name, f"{v:.2f}", f"{r:.2f}"] for i, (name, v, r) in enumerate(zip(order, by, rnd), start=1)]
    cap = ("Effective number of bets, N / (1 + (N − 1) × average correlation), for equal amounts in each "
           "exchange basket, from weekly US$ returns over the ten years to "
           f"{fmt_date(n4['window'][1])} (one week of leads and lags). Exchanges are added in order of "
           "how many of their shares pass article 1's liquidity screen; the second line averages 2,000 "
           f"random orders. The {n} are the exchanges with ten years of prices and a daily exchange rate, "
           f"Namibia aside. {CREDIT_FX}")
    tab = table(["Exchanges", "Added", "Effective bets", "Random-order average"], rows)
    return figure("chart-a4-3-effective-bets.html",
                  f"{WORDS.get(n, str(n)).capitalize()} African exchanges add up to about "
                  f"{WORDS.get(round(by[-1]), str(round(by[-1])))} independent bets",
                  "Effective number of bets as exchanges are added", body, cap, tab, k)


# --------------------------------------------------------------------------- run

def run(out: Path) -> list:
    n2 = json.loads((OUT / "article2-numbers.json").read_text())
    n3 = json.loads((OUT / "article3-numbers.json").read_text())
    n4 = json.loads((OUT / "article4-numbers.json").read_text())
    tree = json.loads((OUT / "article3-tree.json").read_text())
    meta = B.load_meta()
    adj = B.load_adjusted(meta)
    local, _ = B.baskets(B.stock_returns(adj), meta)
    fx = B.load_fx()
    usd = B.to_usd(local, fx).loc[: fx.index.max()]
    glob = B.fetch_global()
    charts = {
        "chart-a2-1-volatility.html": a2_volatility(n2),
        "chart-a2-2-local-vs-dollars.html": a2_cumulative(local, usd),
        "chart-a2-3-devaluations.html": a2_events(local, usd, fx),
        "chart-a3-1-tree.html": a3_tree(tree, n3),
        "chart-a3-2-agreement.html": a3_agreement(n3),
        "chart-a3-3-country-or-currency.html": a3_cases(n3),
        "chart-a4-1-march-2020.html": a4_covid(usd, glob),
        "chart-a4-2-rolling-correlation.html": a4_rolling(n4),
        "chart-a4-3-effective-bets.html": a4_bets(n4),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, body in charts.items():
        (out / name).write_text(body)
    return [(name, len(body)) for name, body in charts.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "charts")
    a = ap.parse_args()
    for name, size in run(a.out):
        print(f"{name}: {size / 1024:.0f} KB")
