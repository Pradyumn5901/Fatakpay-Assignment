"""Train small, reproducible TF-IDF classifiers from an annotation CSV.

Expected CSV columns: call_id,text,label. Add speaker as a text prefix if desired.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


def train(annotation_csv: str, output_path: str, seed: int = 42) -> None:
    started = time.perf_counter()
    print(f"[1/5] Loading annotations: {annotation_csv}", flush=True)
    data = pd.read_csv(annotation_csv)
    print(f"      Loaded {len(data)} utterance rows.", flush=True)
    required = {"call_id", "text", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing annotation columns: {sorted(missing)}")

    print("[2/5] Creating a template-family train/test split...", flush=True)
    grouping_column = "template_group" if "template_group" in data.columns else "call_id"
    print(f"      Grouping by: {grouping_column}", flush=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, _ = next(splitter.split(data, data["label"], groups=data[grouping_column]))
    train_data = data.iloc[train_idx]
    print(f"      Training rows: {len(train_data)}", flush=True)
    print("[3/5] Building character TF-IDF features...", flush=True)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
    ])
    print("[4/5] Fitting Logistic Regression model...", flush=True)
    pipeline.fit(train_data["text"].fillna(""), train_data["label"].astype(int))
    print("[5/5] Saving trained model...", flush=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "threshold": 0.5}, output_path)
    elapsed = time.perf_counter() - started
    print(f"Done. Saved: {output_path} ({elapsed:.2f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("annotation_csv")
    parser.add_argument("output_path")
    args = parser.parse_args()
    train(args.annotation_csv, args.output_path)
