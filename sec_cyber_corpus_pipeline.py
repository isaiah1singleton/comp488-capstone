#!/usr/bin/env python3
"""
build_cyber_disclosure_dataset.py
=================================

End-to-end pipeline that builds an unlabeled paragraph-level corpus for a
classifier of cybersecurity governance & incident disclosure quality in SEC
filings (10-K Item 1C and 8-K Item 1.05).

Usage
-----
    pip install httpx beautifulsoup4 lxml pandas pyarrow tqdm numpy
    python build_cyber_disclosure_dataset.py \
        --email "you@yourinstitution.edu" \
        --out-dir ./cyber_disclosure_dataset \
        --workers 12
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from tqdm import tqdm

import httpx
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from tqdm.asyncio import tqdm as atqdm

# Silence cosmetic warnings
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
ARCHIVE_BASE = "https://www.sec.gov/Archives"

ITEM1C_START = "2024-01-01"
ITEM105_START = "2023-12-18"

MAX_RPS = 8.0

MIN_PARA_CHARS = 120
MAX_PARA_CHARS = 6000
MIN_PARA_WORDS = 20

SPAM_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^table of contents", re.I),
    re.compile(r"^\s*page\s*\d+", re.I),
    re.compile(r"^exhibit\s+\d", re.I),
    re.compile(r"^\s*\(continued\)\s*$", re.I),
]

INCIDENT_HINTS = re.compile(
    r"\b(incident|breach|unauthorized access|ransom|threat actor|"
    r"exfiltrat|compromis|material impact|material effect)\b",
    re.I,
)


# ---------------------------------------------------------------------------
# Async rate-limited HTTP
# ---------------------------------------------------------------------------

def _parse_one(args_tuple):
    """Worker function for process pool. Must be top-level for pickling."""
    accession, form, cik, company, filed, cache_path = args_tuple
    try:
        with open(cache_path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        text = html_to_text(html)
        chunk = extract_item(text, form)
        if not chunk:
            return []
        rows = []
        for i, para in enumerate(paragraphs_of(chunk)):
            rows.append({
                "cik": cik,
                "company": company,
                "accession": accession,
                "form": form,
                "filed": filed,
                "item": "1C" if form.startswith("10-K") else "1.05",
                "para_index": i,
                "text": para,
            })
        return rows
    except Exception:
        return []

class RateLimiter:
    def __init__(self, rps: float):
        self.rps = rps
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self):
        async with self._lock:
            now = time.monotonic()
            wait_time = max(0.0, self._next - now)
            self._next = max(now, self._next) + 1.0 / self.rps
        if wait_time > 0:
            await asyncio.sleep(wait_time)


async def get_json(client, url, params=None, limiter=None, retries=4):
    for attempt in range(retries):
        if limiter:
            await limiter.wait()
        try:
            r = await client.get(url, params=params, timeout=30)
            if r.status_code == 429:
                await asyncio.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, json.JSONDecodeError):
            if attempt == retries - 1:
                raise
            await asyncio.sleep(1.5 ** attempt)
    return None


async def get_text(client, url, limiter=None, retries=4):
    for attempt in range(retries):
        if limiter:
            await limiter.wait()
        try:
            r = await client.get(url, timeout=60)
            if r.status_code == 429:
                await asyncio.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.text
        except httpx.HTTPError:
            if attempt == retries - 1:
                return None
            await asyncio.sleep(1.5 ** attempt)
    return None


# ---------------------------------------------------------------------------
# Stage 1: Discover filings
# ---------------------------------------------------------------------------


@dataclass
class FilingHit:
    cik: str
    accession: str
    form: str
    filed: str
    primary_doc: str
    company: str = ""

    @property
    def archive_url(self) -> str:
        acc_raw = self.accession.replace("-", "")
        return f"{ARCHIVE_BASE}/edgar/data/{int(self.cik)}/{acc_raw}/{self.primary_doc}"


def _parse_hit(hit) -> FilingHit | None:
    src = hit.get("_source", {})
    adsh_parts = hit.get("_id", "").split(":")
    if len(adsh_parts) != 2:
        return None
    accession, primary_doc = adsh_parts
    ciks = src.get("ciks") or []
    if not ciks:
        return None
    # EFTS returns form as a single string under "form", not a list under "forms"
    form = src.get("form") or src.get("file_type") or ""
    return FilingHit(
        cik=str(int(ciks[0])),
        accession=accession,
        form=form,
        filed=src.get("file_date", ""),
        primary_doc=primary_doc,
        company=(src.get("display_names") or [""])[0],
    )


async def search_window(client, limiter, query, forms, start, end) -> list[FilingHit]:
    hits: list[FilingHit] = []
    for offset in range(0, 10000, 100):
        params = {
            "q": query,
            "forms": forms,
            "dateRange": "custom",
            "startdt": start,
            "enddt": end,
            "from": offset,
        }
        data = await get_json(client, EFTS_URL, params=params, limiter=limiter)
        if not data:
            break
        page = data.get("hits", {}).get("hits", [])
        if not page:
            break
        for h in page:
            fh = _parse_hit(h)
            if fh is not None:
                hits.append(fh)
        total = data.get("hits", {}).get("total", {}).get("value", 0)
        if offset + 100 >= min(total, 10000):
            break
    return hits


def _month_windows(start: str, end: str) -> list[tuple[str, str]]:
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    out = []
    cur = s
    while cur <= e:
        nxt = (cur + pd.offsets.MonthEnd(1)).normalize()
        if nxt > e:
            nxt = e
        out.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    return out


async def discover_filings(client, limiter, end_date: str) -> list[FilingHit]:
    tasks = []
    for s, e in _month_windows(ITEM1C_START, end_date):
        tasks.append(search_window(client, limiter,
            query='"Item 1C" "Cybersecurity"', forms="10-K", start=s, end=e))
        tasks.append(search_window(client, limiter,
            query='"Item 1C" "Cybersecurity"', forms="10-K/A", start=s, end=e))
    tasks.append(search_window(client, limiter,
        query='"Item 1.05"', forms="8-K", start=ITEM105_START, end=end_date))
    tasks.append(search_window(client, limiter,
        query='"Item 1.05"', forms="8-K/A", start=ITEM105_START, end=end_date))

    all_hits: list[FilingHit] = []
    for coro in atqdm.as_completed(tasks, total=len(tasks), desc="Search windows"):
        try:
            all_hits.extend(await coro)
        except Exception as ex:
            print(f"  search window failed: {ex}", file=sys.stderr)

    seen = set()
    unique = []
    for h in all_hits:
        if h.accession in seen:
            continue
        seen.add(h.accession)
        unique.append(h)
    return unique


# ---------------------------------------------------------------------------
# Stage 2 & 3: Fetch + extract target item
# ---------------------------------------------------------------------------


# Tolerant regex: allow arbitrary whitespace/punctuation between "Item 1C"
# and "Cybersecurity", and accept several possible terminators.
ITEM1C_RE = re.compile(
    r"item\s*1c[\.\):\s]*\s*cybersecurity[\.\s\S]*?"
    r"(?=item\s*2[\.\s]|part\s*ii\b|item\s*1d\b)",
    re.I,
)
ITEM105_RE = re.compile(
    r"item\s*1\.?05[\.\):\s\S]*?"
    r"(?=item\s*[2-9]\.\d{2}|signatures?\b|pursuant to the requirements)",
    re.I,
)


def extract_item(text: str, form: str) -> str | None:
    pat = ITEM1C_RE if form.startswith("10-K") else ITEM105_RE
    matches = list(pat.finditer(text))
    if not matches:
        return None
    # Multiple matches usually means one is a TOC entry and one is the real
    # section. The real section is almost always the longest.
    best = max(matches, key=lambda m: len(m.group(0)))
    chunk = best.group(0).strip()
    if len(chunk) < 300:
        return None
    return chunk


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


def paragraphs_of(chunk: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", chunk) if p.strip()]
    merged: list[str] = []
    for p in paras:
        if merged and len(p) < 60 and not p.endswith("."):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


async def fetch_and_extract(client, limiter, hit: FilingHit, cache_dir: Path) -> list[dict]:
    cache_file = cache_dir / f"{hit.accession}.txt"
    if cache_file.exists():
        # Cache hit: no network, no rate limit. Yield to the event loop so
        # tqdm can update, then do CPU work off the hot path.
        await asyncio.sleep(0)
        html = cache_file.read_text(encoding="utf-8", errors="ignore")
    else:
        html = await get_text(client, hit.archive_url, limiter=limiter)
        if html is None:
            return []
        try:
            cache_file.write_text(html, encoding="utf-8")
        except OSError:
            pass

    text = html_to_text(html)
    chunk = extract_item(text, hit.form)
    if not chunk:
        return []

    rows = []
    for i, para in enumerate(paragraphs_of(chunk)):
        rows.append({
            "cik": hit.cik,
            "company": hit.company,
            "accession": hit.accession,
            "form": hit.form,
            "filed": hit.filed,
            "item": "1C" if hit.form.startswith("10-K") else "1.05",
            "para_index": i,
            "text": para,
        })
    return rows

    rows = []
    for i, para in enumerate(paragraphs_of(chunk)):
        rows.append({
            "cik": hit.cik,
            "company": hit.company,
            "accession": hit.accession,
            "form": hit.form,
            "filed": hit.filed,
            "item": "1C" if hit.form.startswith("10-K") else "1.05",
            "para_index": i,
            "text": para,
        })
    return rows


# ---------------------------------------------------------------------------
# Stage 4: Clean + dedupe
# ---------------------------------------------------------------------------


def is_spammy(text: str) -> bool:
    t = text.strip()
    if len(t) < MIN_PARA_CHARS or len(t) > MAX_PARA_CHARS:
        return True
    if len(t.split()) < MIN_PARA_WORDS:
        return True
    for pat in SPAM_PATTERNS:
        if pat.search(t):
            return True
    alpha = sum(ch.isalpha() for ch in t)
    if alpha / max(len(t), 1) < 0.55:
        return True
    return False


def norm_key(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower())
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return hashlib.md5(t.encode()).hexdigest()


def shingles(text: str, k: int = 5) -> set:
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + k]) for i in range(max(len(toks) - k + 1, 0))}


def clean_corpus(df: pd.DataFrame) -> pd.DataFrame:
    print(f"Pre-clean paragraphs: {len(df):,}")
    df = df[~df["text"].map(is_spammy)].copy()
    print(f"  after spam/len filter: {len(df):,}")

    df["_key"] = df["text"].map(norm_key)
    df = df.drop_duplicates("_key")
    print(f"  after exact dedupe:    {len(df):,}")

    buckets: dict[str, int] = {}
    keep = np.ones(len(df), dtype=bool)
    for i, txt in enumerate(df["text"].values):
        shs = list(shingles(txt))
        if not shs:
            continue
        sig = shs[0] + "|" + (shs[len(shs) // 2] if len(shs) > 1 else "")
        if sig in buckets:
            keep[i] = False
        else:
            buckets[sig] = i
    df = df[keep].copy()
    print(f"  after near-dupe:       {len(df):,}")
    df = df.drop(columns=["_key"])
    df["n_chars"] = df["text"].str.len()
    df["n_words"] = df["text"].str.split().map(len)
    # Use .map to avoid pandas regex-group warning
    df["has_incident_hint"] = df["text"].map(
        lambda t: 1 if INCIDENT_HINTS.search(t) else 0
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 5: Split (CIK-disjoint holdout, form-balanced)
# ---------------------------------------------------------------------------


def length_bucket(n_words: int) -> str:
    if n_words < 40: return "S"
    if n_words < 100: return "M"
    if n_words < 200: return "L"
    return "XL"


def make_splits(df: pd.DataFrame, n_train_test=20000, n_holdout=1200, seed=13):
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["len_bucket"] = df["n_words"].map(length_bucket)
    df["stratum"] = (
        df["form"].str[:4] + "|" + df["len_bucket"] + "|" + df["has_incident_hint"].astype(str)
    )

    # --- Holdout: CIK-disjoint, form-balanced ------------------------------
    # Target composition: ~25% from 8-K filers (over-represented vs corpus
    # since incidents are scarce/critical), ~75% from 10-K-only filers.
    n_holdout_8k = min(n_holdout // 4, 300)
    n_holdout_10k = n_holdout - n_holdout_8k

    holdout_rows: list[int] = []
    holdout_ciks: set[str] = set()

    # Pass 1: 8-K filers. Only take their 8-K paragraphs.
    eight_k_ciks = np.array(
        df.loc[df["form"].str.startswith("8-K"), "cik"].unique()
    )
    rng.shuffle(eight_k_ciks)
    total_8k = 0
    for cik in eight_k_ciks:
        if total_8k >= n_holdout_8k:
            break
        sub = df[(df["cik"] == cik) & (df["form"].str.startswith("8-K"))]
        if sub.empty:
            continue
        holdout_ciks.add(cik)
        holdout_rows.extend(sub.index.tolist())
        total_8k += len(sub)

    # Pass 2: 10-K-only filers (never disclosed an 8-K 1.05), stratum-aware.
    eight_k_set = set(df.loc[df["form"].str.startswith("8-K"), "cik"].unique())
    all_ciks = df["cik"].unique()
    tenk_only_ciks = np.array([c for c in all_ciks if c not in eight_k_set])
    rng.shuffle(tenk_only_ciks)

    tenk_strata = (
        df[df["form"].str.startswith("10-K")]["stratum"]
        .value_counts(normalize=True)
        .to_dict()
    )
    target_counts = {s: int(round(p * n_holdout_10k)) for s, p in tenk_strata.items()}
    taken: Counter = Counter()
    total_10k = 0

    for cik in tenk_only_ciks:
        if total_10k >= n_holdout_10k:
            break
        sub = df[df["cik"] == cik]
        if sub.empty:
            continue
        if any(taken[s] < target_counts.get(s, 0) for s in sub["stratum"]):
            holdout_ciks.add(cik)
            holdout_rows.extend(sub.index.tolist())
            for s in sub["stratum"]:
                taken[s] += 1
            total_10k += len(sub)

    # Pass 3: if still short, fill with any remaining 10-K-only CIKs
    if total_10k < n_holdout_10k:
        for cik in tenk_only_ciks:
            if total_10k >= n_holdout_10k:
                break
            if cik in holdout_ciks:
                continue
            sub = df[df["cik"] == cik]
            if sub.empty:
                continue
            holdout_ciks.add(cik)
            holdout_rows.extend(sub.index.tolist())
            total_10k += len(sub)

    holdout_idx = pd.Index(holdout_rows).unique()
    holdout_pool = df.loc[holdout_idx].copy()

    # Trim to exact n_holdout while preserving form balance
    if len(holdout_pool) > n_holdout:
        frac = n_holdout / len(holdout_pool)
        holdout = holdout_pool.groupby("form", group_keys=False)[holdout_pool.columns.tolist()].apply(
            lambda g: g.sample(frac=frac, random_state=seed)
        ).reset_index(drop=True)
        if len(holdout) > n_holdout:
            holdout = holdout.sample(n=n_holdout, random_state=seed).reset_index(drop=True)
        elif len(holdout) < n_holdout:
            extras = holdout_pool.drop(holdout.index, errors="ignore").sample(
                n=n_holdout - len(holdout), random_state=seed
            )
            holdout = pd.concat([holdout, extras], ignore_index=True)

    # --- Train/test pool: everything NOT from a holdout CIK ----------------
    pool = df[~df["cik"].isin(holdout_ciks)].copy()

    if len(pool) > n_train_test:
        frac = n_train_test / len(pool)
        sampled = pool.groupby("stratum", group_keys=False)[pool.columns.tolist()].apply(
            lambda g: g.sample(frac=frac, random_state=seed)
        ).reset_index(drop=True)
        if len(sampled) > n_train_test:
            sampled = sampled.sample(n=n_train_test, random_state=seed).reset_index(drop=True)
        elif len(sampled) < n_train_test:
            extras = pool.drop(sampled.index, errors="ignore").sample(
                n=n_train_test - len(sampled), random_state=seed
            )
            sampled = pd.concat([sampled, extras], ignore_index=True)
    else:
        sampled = pool
        print(f"WARN: pool only has {len(pool):,} rows; under target {n_train_test:,}",
              file=sys.stderr)

    sampled = sampled.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_test = max(1, int(round(len(sampled) * 0.10)))
    test = sampled.iloc[:n_test].reset_index(drop=True)
    train = sampled.iloc[n_test:].reset_index(drop=True)
    return train, test, holdout


# ---------------------------------------------------------------------------
# Stage 6: Report + docs
# ---------------------------------------------------------------------------


def length_stats(df: pd.DataFrame) -> dict:
    return {
        "n": int(len(df)),
        "chars_mean": float(df["n_chars"].mean()),
        "chars_median": float(df["n_chars"].median()),
        "chars_p95": float(df["n_chars"].quantile(0.95)),
        "words_mean": float(df["n_words"].mean()),
        "words_median": float(df["n_words"].median()),
        "words_p95": float(df["n_words"].quantile(0.95)),
    }


def build_report(full, train, test, holdout) -> dict:
    return {
        "full_corpus": length_stats(full),
        "train":       length_stats(train),
        "test":        length_stats(test),
        "holdout":     length_stats(holdout),
        "form_balance_full":    full["form"].value_counts().to_dict(),
        "form_balance_train":   train["form"].value_counts().to_dict(),
        "form_balance_test":    test["form"].value_counts().to_dict(),
        "form_balance_holdout": holdout["form"].value_counts().to_dict(),
        "incident_hint_rate": {
            "train":   float(train["has_incident_hint"].mean()),
            "test":    float(test["has_incident_hint"].mean()),
            "holdout": float(holdout["has_incident_hint"].mean()),
        },
        "unique_ciks": {
            "train":   int(train["cik"].nunique()),
            "test":    int(test["cik"].nunique()),
            "holdout": int(holdout["cik"].nunique()),
        },
        "holdout_ciks_disjoint": bool(
            set(holdout["cik"]).isdisjoint(set(train["cik"]) | set(test["cik"]))
        ),
    }


README = """# Cybersecurity Disclosure Classifier — Dataset

Paragraph-level corpus from SEC filings for training a classifier of
cybersecurity governance and incident disclosure quality.

## Sources
- **Form 10-K, Item 1C (Cybersecurity)** — required for fiscal years ending
  on/after 2023-12-15 by SEC Release 33-11216.
- **Form 8-K, Item 1.05 (Material Cybersecurity Incidents)** — required
  on/after 2023-12-18 (smaller reporting companies: 2024-06-15).

Filings were discovered via EDGAR full-text search
(`https://efts.sec.gov/LATEST/search-index`) and fetched from
`https://www.sec.gov/Archives/...`.

## Files
| file | purpose |
|---|---|
| `paragraphs_clean.parquet` | full cleaned corpus |
| `train.parquet` | ~18,000 rows — training |
| `test.parquet`  | ~2,000  rows — dev / model selection |
| `holdout.parquet` | 1,200 rows — **LOCKED**, final eval only |
| `raw_filings.jsonl` | per-filing metadata |
| `dataset_report.json` | length + balance diagnostics |
| `labeling_rubric.md` | annotation rubric scaffold |

## Schema
`cik, company, accession, form, filed, item, para_index, text, n_chars,
n_words, has_incident_hint, len_bucket, stratum`.

## Splitting strategy
- **Holdout is CIK-disjoint** from train/test (no company leakage).
- **Holdout is form-balanced**: ~75% Item 1C, ~25% Item 1.05. 8-K filers are
  over-represented vs. the corpus because incident disclosures are scarce and
  critical for evaluating the classifier on the hardest cases.
- **Train/test is stratified** by `(form_type, length_bucket, has_incident_hint)`.

## Imbalance — what this pipeline does
1. Pulls **every** 8-K Item 1.05 available (no subsampling of minority class).
2. Stratifies splits on observable proxies so no split is systematically easier.
3. Reports incident-hint rates per split in `dataset_report.json`.

## Imbalance — what you still need to do after labeling
1. Compute per-label counts; expect long-tailed distributions.
2. Consider class-weighted or focal loss on the content-category head.
3. For specificity (ordinal), consider ordinal regression loss.
4. Report macro-F1 and per-class F1, not just accuracy.
5. Freeze `holdout.parquet` — do not touch it until the final evaluation.

## Reproducibility
- Random seed: 13
- Rate limit: 8 req/s (under SEC's 10 req/s guideline)
- HTTP cache: `.cache/` (resumable)
"""


RUBRIC = """# Labeling Rubric Scaffold

Each paragraph receives **two independent labels**. Anchors come from SEC
Release 33-11216.

## Axis 1 — Content Category (single-label, mutually exclusive)

| code | label | description |
|---|---|---|
| RM-PROC  | Risk management process | Item 1C(b)(1): processes for assessing, identifying, managing material risks from cyber threats. |
| RM-INTEG | Integration with ERM      | Item 1C(b)(1)(i): integration into overall risk management program. |
| RM-3P    | Third-party engagement    | Item 1C(b)(1)(ii): assessors, consultants, auditors, other third parties. |
| RM-VEND  | Supply chain / vendor risk | Item 1C(b)(1)(iii): oversight of third-party service provider risks. |
| IMPACT   | Prior incident impact     | Item 1C(b)(2): material effects from risks or prior incidents. |
| GOV-BRD  | Board oversight           | Item 1C(c)(1): board oversight, relevant committees. |
| GOV-MGT  | Management role/expertise | Item 1C(c)(2): management positions, expertise, reporting to board. |
| INC-FACT | Incident — facts          | 8-K Item 1.05: nature, scope, timing of a material incident. |
| INC-IMPACT | Incident — material impact | 8-K Item 1.05: material impact or reasonably likely impact. |
| BOILER   | Generic / boilerplate     | Generic cyber language without company-specific content. |
| OTHER    | Other                     | On-topic but not fitting above. |

## Axis 2 — Disclosure Specificity (ordinal, 0–3)

| score | label | anchor |
|---|---|---|
| 0 | Non-informative | Restates rule language or generic platitudes; no company-specific content. |
| 1 | Low specificity | Company-specific but vague; no named roles, frameworks, frequencies, or metrics. |
| 2 | Moderate        | Names at least one of: framework (NIST CSF, ISO 27001), role/committee, cadence, or external assessor. |
| 3 | High specificity | Multiple concrete elements AND/OR quantitative detail: dates, dollar amounts, incident facts, named systems, scoped impact. |

**Scope-adjustment**: a small company can earn a 3 with less absolute detail
than a mega-cap. Score relative to what a reasonable investor in *that*
company would expect.

## Protocol
1. Read the paragraph in the context of `item` (1C vs 1.05).
2. Assign content category first, then specificity.
3. Double-blind: two annotators per item; adjudicate disagreements.
4. Target Cohen's kappa ≥ 0.70 on content, weighted kappa ≥ 0.75 on specificity.
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def run(args):
    out = Path(args.out_dir)
    cache = out / ".cache"
    (out / ".cache").mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": f"CyberDisclosureResearch {args.email}",
        "Accept-Encoding": "gzip, deflate",
    }

    limiter = RateLimiter(MAX_RPS)
    limits = httpx.Limits(
        max_connections=args.workers,
        max_keepalive_connections=args.workers,
    )

    async with httpx.AsyncClient(
        headers=headers, limits=limits, http2=False, follow_redirects=True
    ) as client:

        # -------- 1. discover --------
        print("[1/5] Discovering filings via EDGAR full-text search...")
        end_date = args.end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        hits = await discover_filings(client, limiter, end_date)
        print(f"  discovered {len(hits):,} unique filings")

        with (out / "raw_filings.jsonl").open("w") as f:
            for h in hits:
                f.write(json.dumps(asdict(h)) + "\n")

        if args.max_filings:
            random.Random(13).shuffle(hits)
            hits = hits[: args.max_filings]
            print(f"  capped to {len(hits):,} for this run")

        # -------- 2+3. fetch & extract --------
        # -------- 2+3. fetch & extract --------
        print("[2/5] Fetching filings and extracting target item...")

        # Phase A: ensure every filing is in the cache (network-bound, async)
        sem = asyncio.Semaphore(args.workers)

        async def ensure_cached(h):
            async with sem:
                cache_file = cache / f"{h.accession}.txt"
                if cache_file.exists():
                    return h.accession
                try:
                    html = await get_text(client, h.archive_url, limiter=limiter)
                    if html is not None:
                        try:
                            cache_file.write_text(html, encoding="utf-8")
                        except OSError:
                            pass
                except Exception as ex:
                    print(f"    fetch fail {h.accession}: {ex}", file=sys.stderr)
                return h.accession

        fetch_tasks = [asyncio.create_task(ensure_cached(h)) for h in hits]
        for t in atqdm.as_completed(fetch_tasks, total=len(fetch_tasks), desc="Cache check"):
            await t

    # Phase B: parse everything from cache in a process pool (CPU-bound)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    n_procs = max(1, (mp.cpu_count() or 2) - 1)
    print(f"  parsing cached filings with {n_procs} processes...")

    # Build list of (accession, form, cik, company, filed, cache_path) tuples
    parse_args_list = [
        (h.accession, h.form, h.cik, h.company, h.filed,
         str(cache / f"{h.accession}.txt"))
        for h in hits
        if (cache / f"{h.accession}.txt").exists()
    ]

    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_procs) as pool:
        for result in tqdm(
            pool.map(_parse_one, parse_args_list, chunksize=50),
            total=len(parse_args_list),
            desc="Parse",
        ):
            all_rows.extend(result)

    if not all_rows:
        print("No paragraphs extracted. Aborting.", file=sys.stderr)
        return
    df = pd.DataFrame(all_rows)
    print(f"  extracted {len(df):,} raw paragraphs from {df['accession'].nunique():,} filings")

    # -------- 4. clean --------
    print("[3/5] Cleaning + deduping...")
    clean = clean_corpus(df)
    clean.to_parquet(out / "paragraphs_clean.parquet", index=False)

    # -------- 5. splits --------
    print("[4/5] Building splits...")
    train, test, holdout = make_splits(
        clean,
        n_train_test=args.n_train_test,
        n_holdout=args.n_holdout,
    )
    train.to_parquet(out / "train.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    holdout.to_parquet(out / "holdout.parquet", index=False)
    print(f"  train={len(train):,}  test={len(test):,}  holdout={len(holdout):,}")

    # -------- 6. reports + docs --------
    print("[5/5] Writing report + docs...")
    report = build_report(clean, train, test, holdout)
    (out / "dataset_report.json").write_text(json.dumps(report, indent=2))
    (out / "README.md").write_text(README)
    (out / "labeling_rubric.md").write_text(RUBRIC)

    print("\nDone.")
    print(f"  holdout CIK-disjoint: {report['holdout_ciks_disjoint']}")
    print(f"  holdout form balance: {report['form_balance_holdout']}")
    print(f"  outputs in: {out.resolve()}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--email", required=True,
                   help="Contact email for SEC User-Agent (required by EDGAR).")
    p.add_argument("--out-dir", default="./cyber_disclosure_dataset")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-train-test", type=int, default=20_000)
    p.add_argument("--n-holdout", type=int, default=1_200)
    p.add_argument("--end-date", default=None,
                   help="End of filing window (YYYY-MM-DD). Default: today.")
    p.add_argument("--max-filings", type=int, default=None,
                   help="Cap filings fetched (useful for smoke tests).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run(args))




