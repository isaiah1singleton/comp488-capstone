
import re
import numpy as np
import pandas as pd
from pathlib import Path

out = Path("./cyber_disclosure_dataset")
full = pd.read_parquet(out / "paragraphs_clean.parquet")
train = pd.read_parquet(out / "train.parquet")
test = pd.read_parquet(out / "test.parquet")
holdout = pd.read_parquet(out / "holdout.parquet")

rng = np.random.default_rng(13)

# -------- Step 1: Sentence-level augmentation for 8-K content --------
def split_sentences(text):
    # Simple regex-based splitter; good enough for SEC prose
    sents = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())
    return [s.strip() for s in sents if len(s.strip()) >= 60 and len(s.split()) >= 10]

eight_k_all = full[full["form"] == "8-K"].copy()
print(f"Starting: {len(eight_k_all)} 8-K paragraphs from {eight_k_all['cik'].nunique()} CIKs")

sentence_rows = []
for _, row in eight_k_all.iterrows():
    for i, sent in enumerate(split_sentences(row["text"])):
        new_row = row.to_dict()
        new_row["text"] = sent
        new_row["para_index"] = f"{row['para_index']}_s{i}"
        new_row["n_chars"] = len(sent)
        new_row["n_words"] = len(sent.split())
        new_row["unit"] = "sentence"
        sentence_rows.append(new_row)

eight_k_sent = pd.DataFrame(sentence_rows)
print(f"After sentence split: {len(eight_k_sent)} 8-K units")

# -------- Step 2: Mine 10-K Item 1C for incident-impact content --------
IMPACT_HINTS = re.compile(
    r"\b(prior incident|previous(ly)? (experienced|suffered|disclosed)|"
    r"in (20\d\d|the past|previous years?) .{0,80}? (incident|breach|attack|"
    r"unauthorized access|ransom)|experienced (a |an )?(incident|breach|attack)|"
    r"materially affect|material(ly)? impact.{0,60}?(incident|breach|cyber))\b",
    re.I,
)

tenk = full[full["form"] == "10-K"].copy()
tenk_impact = tenk[tenk["text"].str.contains(IMPACT_HINTS, na=False)].copy()
tenk_impact["unit"] = "paragraph_impact_mined"
print(f"Mined {len(tenk_impact)} impact-related 10-K paragraphs")

# -------- Step 3: Rebuild splits with realistic 8-K allocation --------
# 46 CIKs total. Allocate: 30 train, 6 test, 10 holdout — CIK-disjoint.
eight_k_ciks = sorted(eight_k_all["cik"].unique())
rng.shuffle(eight_k_ciks)
holdout_8k_ciks = set(eight_k_ciks[:10])
test_8k_ciks    = set(eight_k_ciks[10:16])
train_8k_ciks   = set(eight_k_ciks[16:])

print(f"8-K CIK allocation: train={len(train_8k_ciks)} test={len(test_8k_ciks)} holdout={len(holdout_8k_ciks)}")

new_train_8k = eight_k_sent[eight_k_sent["cik"].isin(train_8k_ciks)]
new_test_8k  = eight_k_sent[eight_k_sent["cik"].isin(test_8k_ciks)]
new_holdout_8k = eight_k_sent[eight_k_sent["cik"].isin(holdout_8k_ciks)]

print(f"8-K sentence units: train={len(new_train_8k)} test={len(new_test_8k)} holdout={len(new_holdout_8k)}")

# -------- Step 4: Strip old 8-K content from train/test/holdout, add new --------
train = train[train["form"] != "8-K"].copy()
test  = test[test["form"] != "8-K"].copy()
holdout = holdout[holdout["form"] != "8-K"].copy()

# Also remove any 10-K paragraphs from CIKs now in the 8-K holdout set,
# to preserve CIK-disjointness of the holdout
train = train[~train["cik"].isin(holdout_8k_ciks)].copy()
test = test[~test["cik"].isin(holdout_8k_ciks)].copy()

# Tag existing 10-K rows as paragraph-level units
for df in (train, test, holdout):
    if "unit" not in df.columns:
        df["unit"] = "paragraph"

# Ensure 10-K rows don't contain any CIKs that are now in the 8-K splits
# (to keep the promise that each CIK appears in only one split)
train = train[~train["cik"].isin(test_8k_ciks | holdout_8k_ciks)]
test  = test[~test["cik"].isin(train_8k_ciks | holdout_8k_ciks)]
holdout = holdout[~holdout["cik"].isin(train_8k_ciks | test_8k_ciks)]

# Append new 8-K sentence content
train = pd.concat([train, new_train_8k], ignore_index=True)
test = pd.concat([test, new_test_8k], ignore_index=True)
holdout = pd.concat([holdout, new_holdout_8k], ignore_index=True)

# Mark mined impact paragraphs (they're ambiguous — tag them for annotator attention)
# Put them ONLY in train, never holdout — they're pseudo-labeled hints, not ground truth
train_mined = tenk_impact[tenk_impact["cik"].isin(set(train["cik"]))]
print(f"Impact-mined 10-K paragraphs already in train: {len(train_mined)}")
# These are already in train; we just add a flag so annotators can prioritize
train["impact_mined"] = train["text"].str.contains(IMPACT_HINTS, na=False).fillna(False)
test["impact_mined"] = False
holdout["impact_mined"] = False

# Trim train to stay near 18K, test to stay near 2K, holdout to 1200
if len(train) > 18500:
    keep_8k = train[train["form"] == "8-K"]
    trim_10k = train[train["form"] == "10-K"].sample(n=18500 - len(keep_8k), random_state=13)
    train = pd.concat([keep_8k, trim_10k], ignore_index=True)

if len(test) > 2100:
    keep_8k = test[test["form"] == "8-K"]
    trim_10k = test[test["form"] == "10-K"].sample(n=2100 - len(keep_8k), random_state=13)
    test = pd.concat([keep_8k, trim_10k], ignore_index=True)

if len(holdout) > 1200:
    keep_8k = holdout[holdout["form"] == "8-K"]
    needed_10k = 1200 - len(keep_8k)
    trim_10k = holdout[holdout["form"] == "10-K"].sample(n=min(needed_10k, (holdout["form"] == "10-K").sum()), random_state=13)
    holdout = pd.concat([keep_8k, trim_10k], ignore_index=True)

# Write
train.to_parquet(out / "train.parquet", index=False)
test.to_parquet(out / "test.parquet", index=False)
holdout.to_parquet(out / "holdout.parquet", index=False)

print()
print("=" * 60)
print("FINAL SPLITS")
print("=" * 60)
print(f"Train:   {len(train):,}  — 10-K: {(train['form']=='10-K').sum():,}  8-K: {(train['form']=='8-K').sum():,}")
print(f"Test:    {len(test):,}  — 10-K: {(test['form']=='10-K').sum():,}  8-K: {(test['form']=='8-K').sum():,}")
print(f"Holdout: {len(holdout):,}  — 10-K: {(holdout['form']=='10-K').sum():,}  8-K: {(holdout['form']=='8-K').sum():,}")
print()
print(f"Impact-mined 10-K paragraphs in train: {train['impact_mined'].sum()}")
print(f"CIK-disjoint: {set(holdout['cik']).isdisjoint(set(train['cik']) | set(test['cik']))}")
print(f"Train CIKs: {train['cik'].nunique()}  Test: {test['cik'].nunique()}  Holdout: {train['cik'].nunique() if False else holdout['cik'].nunique()}")
