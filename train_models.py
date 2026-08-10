"""Train small, reproducible TF-IDF classifiers from an annotation CSV.

Expected CSV columns: call_id,text,label. Add speaker as a text prefix if desired.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


def train(annotation_csv: str, output_path: str, seed: int = 42) -> None:
    data = pd.read_csv(annotation_csv)
    required = {"call_id", "text", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing annotation columns: {sorted(missing)}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, _ = next(splitter.split(data, data["label"], groups=data["call_id"]))
    train_data = data.iloc[train_idx]
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
    ])
    pipeline.fit(train_data["text"].fillna(""), train_data["label"].astype(int))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "threshold": 0.5}, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("annotation_csv")
    parser.add_argument("output_path")
    args = parser.parse_args()
    train(args.annotation_csv, args.output_path)
