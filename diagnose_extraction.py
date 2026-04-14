#!/usr/bin/env python3
"""Diagnose why Item 1C extraction is failing on cached 10-K files."""

import sys
import re
import json
import warnings
from pathlib import Path
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for br in soup.find_all(["br"]):
        br.replace_with("\n")
    for blk in soup.find_all(["p", "div", "li", "tr", "h1", "h2", "h3", "h4"]):
        blk.append("\n\n")
    text = soup.get_text()
    text = re.sub(r"\u00a0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "./cyber_disclosure_dataset")
    cache = out_dir / ".cache"
    raw_filings = out_dir / "raw_filings.jsonl"

    tenk_accessions = []
    with raw_filings.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["form"].startswith("10-K"):
                tenk_accessions.append(rec["accession"])

    print(f"Found {len(tenk_accessions):,} 10-K accessions in raw_filings.jsonl")

    sampled = []
    for acc in tenk_accessions:
        cf = cache / f"{acc}.txt"
        if cf.exists() and cf.stat().st_size > 1000:
            sampled.append((acc, cf))
            if len(sampled) >= 5:
                break

    print(f"Inspecting {len(sampled)} cached 10-K files:\n")

    for acc, cf in sampled:
        print("=" * 78)
        print(f"ACCESSION: {acc}")
        print(f"FILE SIZE: {cf.stat().st_size:,} bytes")

        html = cf.read_text(encoding="utf-8", errors="ignore")
        text = html_to_text(html)
        print(f"EXTRACTED TEXT LENGTH: {len(text):,} chars")

        positions = [m.start() for m in re.finditer(r"item\s*1c", text, re.I)]
        print(f"'Item 1C' occurrences: {len(positions)} at positions {positions[:10]}")

        item2_pos = [m.start() for m in re.finditer(r"item\s*2[\.\s]", text, re.I)]
        print(f"'Item 2' occurrences: {len(item2_pos)} at positions {item2_pos[:10]}")

        if positions:
            last = positions[-1]
            snippet = text[last:last + 800]
            print(f"\n--- Context around LAST 'Item 1C' (pos {last}) ---")
            print(repr(snippet[:800]))
            print()

            ITEM1C_RE = re.compile(
                r"item\s*1c[\.\):\s]*\s*cybersecurity[\.\s\S]*?"
                r"(?=item\s*2[\.\s]|part\s*ii\b|item\s*1d\b)",
                re.I,
            )
            matches = list(ITEM1C_RE.finditer(text))
            print(f"Current regex matches: {len(matches)}")
            if matches:
                best = max(matches, key=lambda m: len(m.group(0)))
                print(f"  longest match: {len(best.group(0)):,} chars")
                print(f"  starts with: {best.group(0)[:200]!r}")
            else:
                alt = re.compile(r"item\s*1c.{0,100}?cybersecurity", re.I | re.S)
                alt_matches = list(alt.finditer(text))
                print(f"  Simple 'item 1c...cybersecurity' matches: {len(alt_matches)}")
                if alt_matches:
                    m = alt_matches[-1]
                    print(f"  at pos {m.start()}: {text[m.start():m.start()+300]!r}")
        print()


if __name__ == "__main__":
    main()