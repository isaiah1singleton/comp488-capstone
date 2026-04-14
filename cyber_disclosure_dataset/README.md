# Cybersecurity Disclosure Classifier — Dataset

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
