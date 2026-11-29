"""Throwaway helper: download the World Bank monthly Pink Sheet and show its layout."""
import re
import sys
from pathlib import Path

import httpx
import pandas as pd

PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AlgoRidge-student-project"}
OUT = Path("scripts/pinksheet_monthly.xlsx")
CATALOGUE = Path("scripts/pinksheet_columns.txt")


def find_link() -> str:
    html = httpx.get(PAGE_URL, headers=HEADERS, timeout=30, follow_redirects=True).text
    found = re.findall(
        r'(?:https?://thedocs\.worldbank\.org)?/en/doc/[^"\'\s<>]*CMO-Historical-Data-Monthly\.xlsx',
        html,
    )
    links = []
    for link in found:
        if link.startswith("/"):
            link = "https://thedocs.worldbank.org" + link
        if link not in links:
            links.append(link)
    print("Links found on the page:", links)
    if not links:
        sys.exit(
            "No link found. Open the page in your browser, right-click 'Monthly prices (XLS)', "
            "choose 'Copy link address', and run:\n"
            '  python scripts/inspect_worldbank.py "<paste link here>"'
        )
    return links[0]


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else find_link()
    print("Downloading:", url)
    resp = httpx.get(url, headers=HEADERS, timeout=90, follow_redirects=True)
    print("HTTP status:", resp.status_code, "| size:", len(resp.content), "bytes")
    if resp.status_code != 200:
        sys.exit("Download failed. Tell me the status above.")
    OUT.write_bytes(resp.content)

    print("\nSheet names:", pd.ExcelFile(OUT).sheet_names)
    raw = pd.read_excel(OUT, sheet_name="Monthly Prices", header=None)
    print("Sheet shape (rows, columns):", raw.shape)

    lines = []
    for c in range(raw.shape[1]):
        parts = [str(raw.iat[r, c]) for r in range(min(10, raw.shape[0])) if str(raw.iat[r, c]) != "nan"]
        lines.append(f"col {c}: " + " | ".join(p[:40] for p in parts))
    CATALOGUE.write_text("\n".join(lines), encoding="utf-8")
    print("Column catalogue written to", CATALOGUE)

    metal_cols = []
    for c in range(raw.shape[1]):
        head = " | ".join(str(raw.iat[r, c]) for r in range(min(10, raw.shape[0])))
        if re.search(r"\b(gold|silver|platinum)\b", head, re.I):
            metal_cols.append(c)
    print("Metal columns:", metal_cols)

    show = [0] + metal_cols
    print("\nTop 10 rows (header area) of the date column and metal columns:")
    print(raw.iloc[:10, show].to_string())
    print("\nLast 4 rows:")
    print(raw.iloc[-4:, show].to_string())


main()