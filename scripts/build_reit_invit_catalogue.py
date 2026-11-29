"""Build the Indian REIT / InvIT catalogue from Yahoo Finance (version 2).

Run from the project root:   python scripts/build_reit_invit_catalogue.py

For each trust it collects candidate symbols from Yahoo search, adds the NSE/BSE twin
of each, plus a few direct symbols, and keeps one ONLY if:
  - it returns real, recent price history, and
  - Yahoo's own name for it matches the trust.
NSE is preferred over BSE. Anything that cannot be verified is reported and left out.
Output: app/modules/module2_market_analysis/data/india_reit_invit_catalogue.json
"""
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import yfinance as yf

OUT = Path("app/modules/module2_market_analysis/data/india_reit_invit_catalogue.json")
MAX_STALE_DAYS = 21  # the last trade must be recent

# (type, search queries, name keyword groups [a group matches if ALL words appear], direct symbols to try)
ENTITIES = [
    ("reit", ["Embassy Office Parks REIT", "Embassy Office Parks"], [["embassy"]], []),
    ("reit", ["Mindspace Business Parks REIT", "Mindspace REIT", "Mindspace"],
     [["mindspace"]], ["MINDSPACE.NS", "MINDSPACE.BO"]),
    ("reit", ["Brookfield India Real Estate Trust", "Brookfield India REIT"], [["brookfield"]], []),
    ("reit", ["Nexus Select Trust"], [["nexus", "select"]], []),
    ("reit", ["Knowledge Realty Trust"], [["knowledge", "realty"]], []),
    ("reit", ["Bagmane Prime Office REIT", "Bagmane REIT"], [["bagmane"]], []),
    ("invit", ["IndiGrid Infrastructure Trust", "India Grid Trust"],
     [["indigrid"], ["india", "grid"]], ["INDIGRID.NS", "INDIGRID.BO"]),
    ("invit", ["PowerGrid Infrastructure Investment Trust"], [["powergrid", "infrastructure"]], []),
    ("invit", ["IRB InvIT Fund"], [["irb", "invit"]], []),
    ("invit", ["Raajmarg Infra Investment Trust"], [["raajmarg"]], []),
    ("invit", ["Indus Infra Trust"], [["indus", "infra"]], []),
    ("invit", ["Capital Infra Trust", "Capital Infra InvIT"],
     [["capital", "infra"]], ["CAPINVIT.NS", "CAPINVIT.BO"]),
]


def name_matches(name: str, groups) -> bool:
    low = name.lower()
    return any(all(word in low for word in group) for group in groups)


def search_candidates(query: str):
    try:
        quotes = yf.Search(query, max_results=10).quotes or []
    except Exception as exc:  # noqa: BLE001
        print(f"    search error for '{query}': {exc!r}")
        quotes = []
    time.sleep(1)  # be polite to Yahoo
    return quotes


def twin(symbol: str) -> str:
    base, _, suffix = symbol.partition(".")
    return f"{base}.{'BO' if suffix == 'NS' else 'NS'}"


def verify(symbol: str, groups, fallback_name: str = ""):
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="max", interval="1d", auto_adjust=False,
                            actions=False, timeout=20)
        if df is None or df.empty or "Close" not in df.columns:
            return None
        closes = df["Close"].dropna()
        if closes.empty:
            return None
        meta = ticker.history_metadata or {}
        name = meta.get("longName") or meta.get("shortName") or fallback_name
        if not name or not name_matches(name, groups):
            return None
        info = {
            "name": name,
            "currency": meta.get("currency") or "INR",
            "first_date": closes.index[0].date().isoformat(),
            "last_date": closes.index[-1].date().isoformat(),
            "points": len(closes),
        }
        if (date.today() - date.fromisoformat(info["last_date"])).days > MAX_STALE_DAYS:
            return None
        return info
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    entries, missing = [], []
    previous = []
    if OUT.exists():
        try:
            previous = json.loads(OUT.read_text(encoding="utf-8")).get("entries", [])
        except (OSError, ValueError):
            previous = []
    for kind, queries, groups, direct in ENTITIES:
        label = queries[0]
        found = {}  # symbol -> name seen in search
        for query in queries:
            for item in search_candidates(query):
                symbol = (item.get("symbol") or "").upper()
                name = item.get("longname") or item.get("shortname") or ""
                base = symbol.split(".")[0]
                if (symbol.endswith((".NS", ".BO")) and "-" not in base
                        and name_matches(name, groups)):
                    found.setdefault(symbol, name)
            if found:
                break

        remembered = [e["symbol"] for e in previous
                      if e.get("type") == kind and name_matches(e.get("name", ""), groups)]
        to_try = (list(found) + [twin(s) for s in found]
                  + [d.upper() for d in direct] + remembered)
        ordered = sorted(dict.fromkeys(to_try), key=lambda s: (not s.endswith(".NS"), s))

        chosen = None
        for symbol in ordered:
            info = verify(symbol, groups, found.get(symbol, ""))
            if info:
                chosen = {"symbol": symbol, "type": kind,
                          "exchange": "NSE" if symbol.endswith(".NS") else "BSE", **info}
                break

        if chosen:
            entries.append(chosen)
            print(f"[OK]        {kind.upper():5} {label} -> {chosen['symbol']} | {chosen['name']} | "
                  f"{chosen['first_date']} to {chosen['last_date']} | {chosen['points']} days | "
                  f"{chosen['currency']}")
        else:
            missing.append(label)
            print(f"[NOT FOUND] {kind.upper():5} {label}   (symbols tried: {ordered or 'none'})")

    if not entries:
        sys.exit("Nothing could be verified. The catalogue file was NOT written.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "source": "Yahoo Finance symbol search; each symbol verified by downloaded "
                          "price history and a matching Yahoo name",
                "entries": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {len(entries)} entries to {OUT}")
    if missing:
        print("Not verified (left out):", ", ".join(missing))


main()