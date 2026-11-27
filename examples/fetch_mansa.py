"""Playground: clustering African stocks. Download inputs from the Mansa Markets API.

    export MANSA_API_KEY=...                       # never commit the key
    python examples/fetch_mansa.py meta   [--exchanges kenya nigeria ... | all] [--budget 90]
    python examples/fetch_mansa.py prices [--exchanges ...] [--budget 9000]   # Pro tier

Every response is cached as JSON under data/raw/mansa/ (git-ignored), so reruns cost nothing
and a run cut short by the daily request limit picks up where it stopped. Writes:

meta.csv    ticker, name, exchange, country, currency, price_unit, sector, market_cap  (the runner's layout;
            tickers are prefixed with the exchange id, since tickers repeat across exchanges)
prices.csv  date, ticker, close, adj_close, volume
            Mansa said untraded days are omitted, but several exchanges (NGX, ZSE, USE, BSE,
            RSE, SEM ...) carry zero-volume days at the last close: load_prices drops them. close is as published; adj_close is
            Mansa's adjusted series "where available": check it with clustering.corporate_actions.

Mansa gave written permission (email, 2026-11-04) to publish derived results only: correlations,
clusters, summary statistics and charts. Each must credit Mansa Markets with a link to
mansamarkets.com. Raw prices may not be republished. JSE history ends on 25 June 2026.
FX history is not offered; fx.csv must come from another source.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://mansaapi.com/api/v1/markets"
CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "mansa"
# Every exchange by default. The ones that separate country from currency: BRVM (ivory-coast)
# and BVMAC (CFA francs across several countries), Namibia and Eswatini (pegged to the rand),
# and Kenyan stocks cross-listed in Uganda, Tanzania and Rwanda. Zimbabwe's ZWG prices are
# unreliable in US$ terms after repeated currency changes.
DEFAULT = ["all"]


class OutOfBudget(Exception):
    pass


class ServerError(Exception):
    pass


class Client:
    def __init__(self, budget: int, pause: float = 1.1):
        self.key = os.environ["MANSA_API_KEY"]
        self.budget, self.pause, self.calls = budget, pause, 0

    def get(self, path: str, cache_name: str):
        f = CACHE / cache_name
        if f.exists():
            return json.loads(f.read_text())
        if self.calls >= self.budget:
            raise OutOfBudget
        req = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {self.key}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = json.load(r)
                break
            except urllib.error.HTTPError as e:
                body = json.loads(e.read() or b"{}")
                code = body.get("error", {}).get("code")
                if code == "TIER_REQUIRED":
                    raise SystemExit(f"{path}: {body['error']['message']}")
                if e.code == 429:
                    raise OutOfBudget
                if e.code == 404:
                    break
                if e.code < 500 or attempt == 2:
                    raise ServerError(f"{path}: HTTP {e.code}")
            except OSError as e:  # dropped connections, resets and timeouts
                if attempt == 2:
                    raise ServerError(f"{path}: {e}")
            finally:
                self.calls += 1
                time.sleep(self.pause * (1 + 4 * attempt))  # 60 a minute, longer after errors
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(body))  # 404s are cached too, so they aren't re-asked
        return body


def meta(c: Client, exchanges) -> pd.DataFrame:
    info = {e["id"]: e for e in c.get("/exchanges", "exchanges.json")["data"]}
    if "all" in exchanges:
        exchanges = list(info)
    rows = []
    for x in exchanges:
        offset, more = 0, True
        while more:  # the list pages at 50 by default; ask for big pages
            body = c.get(f"/exchanges/{x}/stocks?limit=500&offset={offset}",
                         f"{x}/stocks_{offset}.json")
            unit = body.get("meta", {}).get("price_unit")
            for s in body.get("data", []):
                rows.append({"ticker": f"{x}:{s['ticker']}", "name": s.get("name"),
                             "exchange": x, "country": info[x]["country"],
                             "currency": s.get("currency"), "price_unit": unit,
                             "symbol": s["ticker"]})
            page = body.get("pagination", {})
            more = page.get("has_more", False)
            offset += page.get("limit", 500)
    out = pd.DataFrame(rows)
    sector, mcap, skipped = [], [], 0
    for x, sym in zip(out.exchange, out.symbol):
        try:  # past the budget, cached answers still come back; the rest are skipped
            d = c.get(f"/exchanges/{x}/stocks/{sym}/fundamentals",
                      f"{x}/fundamentals/{sym}.json").get("data") or {}
        except OutOfBudget:
            d, skipped = {}, skipped + 1
        sector.append(d.get("sector")), mcap.append(d.get("market_cap"))
    if skipped:
        print(f"Request budget used up: {skipped} of {len(out)} fundamentals still to fetch.")
    out["sector"], out["market_cap"] = sector, mcap
    return out.drop(columns="symbol")


def history_rows(body) -> list:
    """The first list of records with a date and a close, wherever the response nests it."""
    stack = [body]
    while stack:
        x = stack.pop()
        if isinstance(x, list) and x and isinstance(x[0], dict) and "close" in x[0]:
            return x
        if isinstance(x, dict):
            stack.extend(x.values())
    return []


def prices(c: Client, tickers) -> pd.DataFrame:
    frames, skipped, failed = [], 0, []
    for t in tickers:
        x, sym = t.split(":", 1)
        cache = f"{x}/history/{sym}.json"
        try:
            try:
                body = c.get(f"/exchanges/{x}/stocks/{sym}/history?range=ALL&order=asc", cache)
            except ServerError:  # range=ALL fails for some stocks where explicit dates work
                body = c.get(f"/exchanges/{x}/stocks/{sym}/history?from=1980-01-01"
                             f"&to={pd.Timestamp.today().date()}&order=asc", cache)
        except OutOfBudget:
            skipped += 1
            continue
        except ServerError as e:
            failed.append(t)
            print(f"Failed, will retry on the next run: {e}")
            continue
        rows = history_rows(body)
        if rows:
            df = pd.DataFrame(rows)
            date = next(k for k in ("date", "trade_date", "timestamp", "time") if k in df)
            frames.append(pd.DataFrame({"date": pd.to_datetime(df[date]).dt.date,
                                        "ticker": t, "close": df["close"],
                                        "adj_close": df.get("adj_close"),
                                        "volume": df.get("volume")}))
    if skipped:
        print(f"Request budget used up: {skipped} of {len(tickers)} histories still to fetch.")
    if failed:
        print(f"{len(failed)} histories failed: {' '.join(failed)}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["meta", "prices"])
    ap.add_argument("--exchanges", nargs="+", default=DEFAULT)
    ap.add_argument("--budget", type=int, default=90, help="max uncached requests this run")
    ap.add_argument("--meta", default="meta.csv", help="written by 'meta', read by 'prices'")
    ap.add_argument("--out", default="prices.csv")
    a = ap.parse_args()
    c = Client(a.budget)
    if a.what == "meta":
        m = meta(c, a.exchanges)
        m.to_csv(a.meta, index=False)
        print(f"{len(m)} stocks, {m.sector.notna().sum()} with a sector -> {a.meta} "
              f"({c.calls} requests)")
    else:
        m = pd.read_csv(a.meta)
        p = prices(c, list(m.ticker if "all" in a.exchanges else
                           m.ticker[m.exchange.isin(a.exchanges)]))
        p.to_csv(a.out, index=False)
        print(f"{p.ticker.nunique() if len(p) else 0} stocks, {len(p)} rows -> {a.out} "
              f"({c.calls} requests)")
