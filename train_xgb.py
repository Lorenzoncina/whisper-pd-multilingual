#!/usr/bin/env python3
"""Fit the pooled multilingual Parkinson XGBoost on Whisper features only.

Reads the three DDK feature tables (Czech, German, Colombian Spanish), keeps
columns whisper_0 .. whisper_1279, selects hyperparameters with speaker-grouped
cross-validation, and refits the chosen XGBoost on all labeled utterances.

The thesis numbers are nested cross-validation scores. This script saves the
single classifier trained on the full pooled set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from xgboost import XGBClassifier

LANG_FILES = {
    "cz": "features_Czech_whisper_DDK.csv",
    "de": "features_German_whisper_DDK.csv",
    "es": "features_Colombian_whisper_DDK.csv",
}
LABEL_TO_INT = {"A": 1, "C": 0}
INT_TO_LABEL = {1: "A", 0: "C"}
PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}


def whisper_columns(columns) -> list[str]:
    cols = [c for c in columns if str(c).startswith("whisper_")]
    cols.sort(key=lambda name: int(str(name).split("_", 1)[1]))
    return cols


def load_language(path: Path, lang: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for col in ("file_name", "speaker", "label", "task"):
        if col in frame.columns:
            frame[col] = frame[col].astype(str).str.strip()
    if "speaker" not in frame.columns or "label" not in frame.columns:
        raise ValueError(f"{path} must contain speaker and label columns")
    frame["label_num"] = frame["label"].map(LABEL_TO_INT)
    frame = frame.dropna(subset=["label_num", "speaker"]).copy()
    frame["label_num"] = frame["label_num"].astype(int)
    frame["language"] = lang
    frame["speaker_pool"] = lang + ":" + frame["speaker"].astype(str)
    return frame


def feature_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = whisper_columns(frame.columns)
    if not cols:
        raise ValueError("No whisper_* columns found")
    features = frame[cols].apply(pd.to_numeric, errors="coerce")
    features = features.dropna(axis=1, how="all")
    medians = features.median(numeric_only=True)
    features = features.fillna(medians)
    return features, medians.astype(float).to_dict()


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    root = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--czech-csv", type=Path, default=root / LANG_FILES["cz"])
    parser.add_argument("--german-csv", type=Path, default=root / LANG_FILES["de"])
    parser.add_argument("--spanish-csv", type=Path, default=root / LANG_FILES["es"])
    parser.add_argument("--output-dir", type=Path, default=here / "model")
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = {
        "cz": args.czech_csv,
        "de": args.german_csv,
        "es": args.spanish_csv,
    }
    frames = []
    for lang, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = load_language(path, lang)
        print(
            f"{lang}: {len(frame)} utterances, {frame['speaker'].nunique()} speakers "
            f"from {path.name}"
        )
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    features, medians = feature_matrix(data)
    labels = data["label_num"]
    groups = data["speaker_pool"]
    print(
        f"pooled: {len(data)} utterances, {groups.nunique()} speakers, "
        f"{features.shape[1]} whisper features"
    )
    print("label counts (1=PD/A, 0=HC/C):", labels.value_counts().sort_index().to_dict())

    estimator = XGBClassifier(
        random_state=args.seed,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=1,
    )
    splitter = StratifiedGroupKFold(
        n_splits=args.inner_splits,
        shuffle=True,
        random_state=args.seed,
    )
    cv_splits = list(splitter.split(features, labels, groups))
    search = GridSearchCV(
        estimator=estimator,
        param_grid=PARAM_GRID,
        cv=cv_splits,
        scoring="roc_auc",
        n_jobs=args.n_jobs,
        refit=True,
        verbose=1,
    )
    print("Selecting hyperparameters on the pooled set...", flush=True)
    search.fit(features, labels)
    model = search.best_estimator_
    print("best params:", search.best_params_)
    print(f"inner-CV ROC AUC: {search.best_score_:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "xgb_whisper_pooled.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "model_file": model_path.name,
        "task": "binary Parkinson vs healthy control on DDK utterances",
        "encoder": "openai/whisper-large-v3",
        "pooling": "mean of the final encoder hidden states",
        "features": "whisper_0 .. whisper_1279 only",
        "feature_names": list(features.columns),
        "feature_medians": medians,
        "label_map": {"A": 1, "C": 0, "positive_class": "A (Parkinson's disease)"},
        "decision_threshold": 0.5,
        "languages": ["Czech", "German", "Colombian Spanish"],
        "n_utterances": int(len(data)),
        "n_speakers": int(groups.nunique()),
        "n_features": int(features.shape[1]),
        "counts_by_language": {
            lang: int((data["language"] == lang).sum()) for lang in ("cz", "de", "es")
        },
        "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
        "inner_cv_roc_auc": float(search.best_score_),
        "inner_splits": int(args.inner_splits),
        "seed": int(args.seed),
        "param_grid": PARAM_GRID,
        "note": (
            "Hyperparameters were chosen by speaker-grouped cross-validation on the "
            "pooled Czech, German, and Spanish Whisper features, then the classifier "
            "was refit on every labeled utterance. Published thesis scores are the "
            "nested cross-validation means, not the training score of this file."
        ),
    }
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved {model_path}")
    print(f"saved {meta_path}")

    held = model.predict_proba(features)[:, 1]
    print(
        "in-sample mean predicted probability:",
        f"{float(np.mean(held)):.4f} (not a test score)",
    )


if __name__ == "__main__":
    main()
