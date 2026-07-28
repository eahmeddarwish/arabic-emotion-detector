"""
Arabic Multimodal Emotion Detection — Data Aggregation Pipeline
================================================================
Takes raw human-annotated Excel files (one row per text segment, each
labeled by one or more human annotators plus an optional judge/arbitrator
column) and produces a single clean, deduplicated master dataset with a
resolved ground-truth label per sample.

Pipeline:
  1. Validate every raw Excel file has the required columns.
  2. Normalize free-text emotion labels (typos, synonyms) into a fixed
     8-class taxonomy.
  3. Resolve a Final_Ground_Truth label per row using a priority cascade:
       - two independent human annotators agree            -> that label
       - two annotators disagree, a judge column exists     -> judge's label
       - only one human annotator available                -> that label
       - a pre-labeled "final emotion" column exists         -> that label
       - only a machine-generated label exists (no human)    -> that label,
         flagged as lowest-confidence source
  4. Measure inter-rater reliability (Cohen's Kappa) between the two
     annotators wherever both labeled the same row.
  5. Merge, deduplicate, and split into stratified train/val/test sets.

NOTE ON ANONYMIZATION
----------------------
The original raw annotation spreadsheets have columns named after the two
individual human annotators who helped label this dataset. Since this
project is published open-source, those columns are referenced here only
through the generic, configurable patterns below (RATER_1 / RATER_2 /
JUDGE) — no personal names appear anywhere in this codebase. To reuse this
script on your own raw files, just point these patterns at whatever your
annotator columns are actually called.
"""

import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

# ================================================================
# CONFIG — point these at your own raw annotation column names
# ================================================================
RAW_DATA_DIR = "raw_annotations"          # folder of per-batch .xlsx files
RATER_1_PATTERN = r"\brater_1\b"          # regex matching annotator #1's column
RATER_2_PATTERN = r"\brater_2\b"          # regex matching annotator #2's column
JUDGE_PATTERN = "judge"                   # substring matching the arbitrator column

REQUIRED_COLS = ["text"]
EMOTION_COL_HINTS = ["rater_1", "rater_2", "judge", "final_emotion",
                     "text_emotion", "text emotion"]

VALID_EMOTIONS = {"sadness", "joy", "anger", "surprise",
                   "anxiety", "disgust", "fear", "neutral"}

LABEL_MAP = {
    "sadnes": "sadness", "sadness": "sadness",
    "angry": "anger", "anger": "anger", "angriness": "anger",
    "digust": "disgust", "disgust": "disgust",
    "happy": "joy", "happiness": "joy", "joy": "joy",
    "scared": "fear", "fear": "fear",
    "anxiety": "anxiety", "surprise": "surprise",
    "neutral": "neutral",
    "sarcasm": None, "saecasm": None, "hate": None,
}


def clean_label(val):
    """Normalize a raw free-text emotion label to the fixed taxonomy, or None."""
    if pd.isna(val) or str(val).strip() == "":
        return None
    val = str(val).strip().lower()
    if not val.isalpha():
        return None
    mapped = LABEL_MAP.get(val, val)
    return mapped if mapped in VALID_EMOTIONS else None


def find_col(df, *keywords, exclude=None):
    """Find the first column whose lowercased name contains all keywords."""
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in keywords):
            if exclude and any(e in lc for e in exclude):
                continue
            return c
    return None


def collect_excel_files(root_dir):
    files = []
    for root, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith(".xlsx") and not f.startswith("~$"):
                files.append(os.path.join(root, f))
    return files


def validate_files(excel_files):
    invalid = []
    for file in excel_files:
        df = pd.read_excel(file, engine="openpyxl")
        cols = [c.strip().lower() for c in df.columns]
        has_text = any(c == "text" for c in cols)
        has_emotion = any(any(e in c for e in EMOTION_COL_HINTS) for c in cols)
        if not has_text or not has_emotion:
            invalid.append({"file": file, "has_text": has_text,
                             "has_emotion": has_emotion, "columns": list(df.columns)})
    if invalid:
        for f in invalid:
            print(f"  File   : {f['file']}")
            print(f"  Text   : {f['has_text']}")
            print(f"  Emotion: {f['has_emotion']}")
            print(f"  Cols   : {f['columns']}")
        raise ValueError(f"{len(invalid)} invalid file(s) — fix before continuing.")
    print(f"All {len(excel_files)} files are valid — ready to process")


def aggregate_labels(excel_files):
    """Resolve a Final_Ground_Truth label per row across all raw files."""
    all_results, kappa_r1, kappa_r2, file_reports = [], [], [], []

    for fpath in excel_files:
        fname = os.path.basename(fpath)
        df = pd.read_excel(fpath, engine="openpyxl")
        df.columns = [str(c).strip() for c in df.columns]

        text_col = next((c for c in df.columns if c.lower() == "text"), None)
        r1_col = next((c for c in df.columns if re.search(RATER_1_PATTERN, c.lower())), None)
        r2_col = next((c for c in df.columns
                       if re.search(RATER_2_PATTERN, c.lower()) and "judge" not in c.lower()), None)
        judge_col = next((c for c in df.columns if JUDGE_PATTERN in c.lower()), None)
        final_col = next((c for c in df.columns
                          if c.lower() in ("final_emotion", "final_ground_truth")), None)
        sys_col = (find_col(df, "text", "emotion", exclude=["rater_1", "rater_2"])
                   or find_col(df, "text_emotion", exclude=["rater_1", "rater_2"]))

        if text_col is None:
            file_reports.append({"file": fname, "rows": 0, "type": "SKIPPED - no text col"})
            continue

        result = pd.DataFrame()
        result["Text"] = df[text_col]

        # CASE A: both human raters present (highest quality)
        if r1_col and r2_col:
            df["A1"] = df[r1_col].apply(clean_label)
            df["A2"] = df[r2_col].apply(clean_label)
            df["Agree"] = df["A1"] == df["A2"]
            both = df.dropna(subset=["A1", "A2"])
            kappa_r1.extend(both["A1"].tolist())
            kappa_r2.extend(both["A2"].tolist())
            if judge_col:
                df["Final_Ground_Truth"] = df.apply(
                    lambda x: x["A1"] if x["Agree"] and pd.notna(x["A1"])
                    else (clean_label(x[judge_col]) if pd.notna(x[judge_col]) else None), axis=1)
                df["Label_Source"] = df.apply(
                    lambda x: "human_agree" if x["Agree"] and pd.notna(x["A1"]) else "human_judged", axis=1)
            else:
                df["Final_Ground_Truth"] = df.apply(
                    lambda x: x["A1"] if x["Agree"] and pd.notna(x["A1"]) else None, axis=1)
                df["Label_Source"] = "human_agree"
            agree_pct = df["Agree"].mean() * 100
            file_type = f"2-raters (agree={agree_pct:.0f}%)"
            result["Final_Ground_Truth"] = df["Final_Ground_Truth"]
            result["Label_Source"] = df["Label_Source"]

        # CASE B: only rater 1 present
        elif r1_col and not r2_col:
            result["Final_Ground_Truth"] = df[r1_col].apply(clean_label)
            result["Label_Source"] = "human_single"
            file_type = "rater_1-only"

        # CASE C: a system/model label stands in for rater 1, rater 2 present
        elif sys_col and r2_col:
            df["A1"] = df[sys_col].apply(clean_label)
            df["A2"] = df[r2_col].apply(clean_label)
            df["Agree"] = df["A1"] == df["A2"]
            both = df.dropna(subset=["A1", "A2"])
            kappa_r1.extend(both["A1"].tolist())
            kappa_r2.extend(both["A2"].tolist())
            if judge_col:
                df["Final_Ground_Truth"] = df.apply(
                    lambda x: x["A1"] if x["Agree"] and pd.notna(x["A1"])
                    else (clean_label(x[judge_col]) if pd.notna(x[judge_col]) else x["A1"]), axis=1)
            else:
                df["Final_Ground_Truth"] = df["A1"]
            df["Label_Source"] = df.apply(
                lambda x: "human_agree" if x["Agree"] else "human_judged", axis=1)
            agree_pct = df["Agree"].mean() * 100
            file_type = f"system+rater_2 (agree={agree_pct:.0f}%)"
            result["Final_Ground_Truth"] = df["Final_Ground_Truth"]
            result["Label_Source"] = df["Label_Source"]

        # CASE D: pre-labeled Final_Emotion column
        elif final_col:
            result["Final_Ground_Truth"] = df[final_col].apply(clean_label)
            result["Label_Source"] = "human_prelabeled"
            file_type = "pre-labeled"

        # CASE E: machine-generated label only, no human review
        elif sys_col:
            result["Final_Ground_Truth"] = df[sys_col].apply(clean_label)
            result["Label_Source"] = "machine_fallback"
            file_type = "MACHINE ONLY"

        else:
            file_reports.append({"file": fname, "rows": len(df), "type": "SKIPPED"})
            continue

        result["Source_File"] = fname
        all_results.append(result)
        file_reports.append({"file": fname, "rows": len(result), "type": file_type})

    master_df = pd.concat(all_results, ignore_index=True)
    master_df = master_df[master_df["Final_Ground_Truth"].isin(VALID_EMOTIONS)]
    master_df = master_df.dropna(subset=["Text"])
    master_df = master_df.drop_duplicates(subset=["Text"])
    master_df = master_df.reset_index(drop=True)

    if len(kappa_r1) >= 10:
        kappa = cohen_kappa_score(kappa_r1, kappa_r2)
        klabel = "GOOD" if kappa >= 0.6 else "MODERATE" if kappa >= 0.4 else "POOR"
        print(f"Cohen's Kappa (inter-rater agreement): {kappa:.3f}  ({klabel})  n={len(kappa_r1)}")

    print(f"\nTotal samples: {len(master_df)}")
    print("\nFile reports:")
    for r in file_reports:
        print(f"  {r['file']:<30} {r['rows']:>4} rows  [{r['type']}]")
    print("\nLabel sources:")
    print(master_df["Label_Source"].value_counts())
    print("\nEmotion distribution:")
    dist = master_df["Final_Ground_Truth"].value_counts()
    for emotion, count in dist.items():
        bar = "X" * (count // 10)
        print(f"  {emotion:<10} {count:>4}  ({count/len(master_df)*100:.1f}%)  {bar}")

    machine_pct = (master_df["Label_Source"] == "machine_fallback").mean() * 100
    if machine_pct > 20:
        print(f"\nWARNING: machine_fallback = {machine_pct:.1f}% — consider removing before training")

    return master_df


def split_dataset(master_df, out_dir="."):
    """Stratified 70/15/15 train/val/test split."""
    dataset = master_df[["Text", "Final_Ground_Truth", "Label_Source"]].copy()

    class_counts = dataset["Final_Ground_Truth"].value_counts()
    too_few = class_counts[class_counts < 2].index.tolist()
    if too_few:
        print(f"Removed (too few samples): {too_few}")
        dataset = dataset[~dataset["Final_Ground_Truth"].isin(too_few)]

    weak_classes = dataset["Final_Ground_Truth"].value_counts()
    weak_classes = weak_classes[weak_classes < 10].index.tolist()
    if weak_classes:
        print("WARNING — classes with < 10 samples (may underperform):", weak_classes)

    train_df, temp_df = train_test_split(
        dataset, test_size=0.30, random_state=42,
        stratify=dataset["Final_Ground_Truth"])
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42,
        stratify=temp_df["Final_Ground_Truth"])

    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    print(f"\nTrain : {len(train_df)} samples (70%)")
    print(f"Val   : {len(val_df)} samples (15%)")
    print(f"Test  : {len(test_df)} samples (15%)")
    print("\nEmotion distribution in Train:")
    print(train_df["Final_Ground_Truth"].value_counts())
    return train_df, val_df, test_df


if __name__ == "__main__":
    if not os.path.isdir(RAW_DATA_DIR):
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        print(f"Created empty '{RAW_DATA_DIR}/' — put your raw labeled .xlsx files there and re-run.")
        print("See docs/TRAINING_GUIDE.md for the exact file format expected.")
        raise SystemExit(1)

    excel_files = collect_excel_files(RAW_DATA_DIR)
    if not excel_files:
        print(f"No .xlsx files found in '{RAW_DATA_DIR}/'.")
        print("See docs/TRAINING_GUIDE.md for the exact file format expected.")
        raise SystemExit(1)

    validate_files(excel_files)
    master_df = aggregate_labels(excel_files)
    master_df.to_excel("Master_Dataset_Final.xlsx", index=False)
    print("\nSaved: Master_Dataset_Final.xlsx")
    split_dataset(master_df)
