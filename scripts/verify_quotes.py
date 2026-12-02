"""Check that every quote in data/raw/news_quotes.csv really appears on its source page.

For each row: download source_url again (with --all-urls also every URL in also_seen_at),
take the visible text of the page and look for the quote in it. Both sides are normalized first:
    NFKC, lower case, ё -> е, all kinds of quotes removed, all dashes -> "-",
    any whitespace (incl. non-breaking) -> one space,
    and, as a second try, Latin look-alikes inside Cyrillic words -> Cyrillic ("Hужно" -> "нужно").

Only the standard library is used (urllib + html.parser + gzip), no extra dependencies.
Pages sent gzip-compressed (Content-Encoding: gzip) are decompressed. Certificate checks are never
switched off: a site with a broken certificate chain gets fetch_status=ssl_error.

Who verified a row is written in the column `verified_by`: "script" or "manual YYYY-MM-DD".
What --write may change (function `new_verification`):
    page not downloaded (http error, ssl_error, ...)  -> nothing changes; the reason is in report
    page downloaded, quote found                       -> quote_verified=true
    page downloaded, quote NOT found                   -> quote_verified=false
    rows checked by a person (verified_by "manual ...") are never changed by the script.

Command line:
    python scripts/verify_quotes.py                      # report only, CSV unchanged
    python scripts/verify_quotes.py --write              # also write quote_verified into the CSV
    python scripts/verify_quotes.py --all-urls --write   # check also_seen_at URLs too

Report: data/raw/news_quotes_verify_report.csv (git-ignored, like all of data/raw).
"""

import argparse
import csv
import gzip
import re
import ssl
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "raw" / "news_quotes.csv"
REPORT = ROOT / "data" / "raw" / "news_quotes_verify_report.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 RadarQuoteVerifier/1.0",
    "Accept-Language": "ru,kk;q=0.9,en;q=0.5",
}

# Latin letters that look like Cyrillic ones (after lower()).
HOMOGLYPHS = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "k": "к", "m": "м", "t": "т", "h": "н", "b": "в",
})
QUOTES_RE = re.compile(r"[\"'«»„“”‚‘’‹›`´]")
DASHES_RE = re.compile(r"[‐-―−­-]")
SPACE_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"[а-яёәғқңөұүһі]")


def normalize(text: str, homoglyphs: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    text = QUOTES_RE.sub("", text)
    text = DASHES_RE.sub("-", text)
    text = SPACE_RE.sub(" ", text).strip()
    if homoglyphs:
        # Only inside words that already contain Cyrillic, so "Kaspi Pay" stays as it is.
        words = text.split(" ")
        text = " ".join(w.translate(HOMOGLYPHS) if CYRILLIC_RE.search(w) else w for w in words)
    return text


def quote_found(quote: str, page: str) -> bool:
    if normalize(quote) in normalize(page):
        return True
    return normalize(quote, homoglyphs=True) in normalize(page, homoglyphs=True)


class _TextExtractor(HTMLParser):
    """Collects visible text; skips <script>, <style>, <noscript>."""

    SKIP = {"script", "style", "noscript"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def fetch_text(url: str) -> tuple[str | None, str]:
    """Return (visible text, status). Status is "ok", "http_404", "error:..." etc."""
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            body = response.read()
            if response.headers.get("Content-Encoding", "").lower() == "gzip":
                body = gzip.decompress(body)  # some sites compress even when not asked to
            html = body.decode(charset, errors="replace")
    except urllib.error.HTTPError as err:
        return None, f"http_{err.code}"
    except urllib.error.URLError as err:
        if isinstance(err.reason, ssl.SSLError):  # e.g. the site does not send its full chain
            return None, "ssl_error"
        return None, f"error:{type(err).__name__}"
    except (TimeoutError, OSError) as err:
        return None, f"error:{type(err).__name__}"
    parser = _TextExtractor()
    parser.feed(html)
    return " ".join(parser.parts), "ok"


def new_verification(row: dict, status: str, found: bool) -> tuple[str, str]:
    """(quote_verified, verified_by) for a row after its primary page was checked."""
    old = (row.get("quote_verified", ""), row.get("verified_by", ""))
    if old[1].startswith("manual"):
        return old  # a person checked it; the script never overrides that
    if status != "ok":
        return old  # the page did not load: we learned nothing, keep what was there
    return ("true", "script") if found else ("false", "script")


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-check quotes against their source pages.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--write", action="store_true", help="write quote_verified into the CSV")
    parser.add_argument("--all-urls", action="store_true", help="also check also_seen_at URLs")
    parser.add_argument("--delay", type=float, default=1.0, help="pause between requests, s")
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for column in ("quote_verified", "verified_by"):
        if column not in fields:
            fields.append(column)

    pages: dict[str, tuple[str | None, str]] = {}  # each page is downloaded once
    report = []
    for row in rows:
        urls = [row["source_url"].strip()]
        if args.all_urls:
            urls += [u.strip() for u in (row.get("also_seen_at") or "").split("|") if u.strip()]

        for position, url in enumerate(urls):
            if url not in pages:
                pages[url] = fetch_text(url)
                time.sleep(args.delay)
            page, status = pages[url]
            found = page is not None and quote_found(row["text"], page)
            if position == 0:
                row["quote_verified"], row["verified_by"] = new_verification(row, status, found)
            report.append({"id": row.get("id", ""), "url": url, "is_primary": position == 0,
                           "fetch_status": status, "found": found,
                           "quote_verified": row["quote_verified"],
                           "verified_by": row["verified_by"]})

        mark = "OK " if row["quote_verified"] == "true" else "-- "
        print(f"{mark}{row.get('id', '')}  {row['text'][:70]}")

    with open(REPORT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "url", "is_primary", "fetch_status", "found",
                                               "quote_verified", "verified_by"])
        writer.writeheader()
        writer.writerows(report)

    if args.write:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    verified = sum(row["quote_verified"] == "true" for row in rows)
    unreachable = sorted({r["url"] for r in report if r["fetch_status"] != "ok"})
    print(f"\nrows={len(rows)} found_on_page={verified} not_found={len(rows) - verified}")
    for url in unreachable:
        print(f"  not downloaded (check by hand): {url}")
    print(f"report: {REPORT}")
    return 0 if verified == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
