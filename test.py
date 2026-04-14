import json
import pandas as pd
from pathlib import Path

out = Path("./cyber_disclosure_dataset")

def restore_form(df):
    # item is "1C" for 10-K, "1.05" for 8-K
    df = df.copy()
    df["form"] = df["item"].map(lambda i: "10-K" if i == "1C" else "8-K")
    return df

full    = restore_form(pd.read_parquet(out / "paragraphs_clean.parquet"))
train   = restore_form(pd.read_parquet(out / "train.parquet"))
test    = restore_form(pd.read_parquet(out / "test.parquet"))
holdout = restore_form(pd.read_parquet(out / "holdout.parquet"))

# Rewrite the parquets with the form column restored
full.to_parquet(out / "paragraphs_clean.parquet", index=False)
train.to_parquet(out / "train.parquet", index=False)
test.to_parquet(out / "test.parquet", index=False)
holdout.to_parquet(out / "holdout.parquet", index=False)

def length_stats(df):
    return {
        "n": int(len(df)),
        "chars_mean": float(df["n_chars"].mean()),
        "chars_median": float(df["n_chars"].median()),
        "chars_p95": float(df["n_chars"].quantile(0.95)),
        "words_mean": float(df["n_words"].mean()),
        "words_median": float(df["n_words"].median()),
        "words_p95": float(df["n_words"].quantile(0.95)),
    }

report = {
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

(out / "dataset_report.json").write_text(json.dumps(report, indent=2))

print("=" * 60)
print("RECOVERY COMPLETE")
print("=" * 60)
print(f"Full corpus:    {len(full):,} rows")
print(f"Train:          {len(train):,} rows")
print(f"Test:           {len(test):,} rows")
print(f"Holdout:        {len(holdout):,} rows")
print()
print(f"Holdout form balance:  {report['form_balance_holdout']}")
print(f"Train form balance:    {report['form_balance_train']}")
print(f"Test form balance:     {report['form_balance_test']}")
print()
print(f"CIK-disjoint holdout:  {report['holdout_ciks_disjoint']}")
print(f"Unique CIKs — train: {report['unique_ciks']['train']:,}  "
      f"test: {report['unique_ciks']['test']:,}  "
      f"holdout: {report['unique_ciks']['holdout']:,}")
print()
print(f"Incident hint rates — train: {report['incident_hint_rate']['train']:.3f}  "
      f"test: {report['incident_hint_rate']['test']:.3f}  "
      f"holdout: {report['incident_hint_rate']['holdout']:.3f}")