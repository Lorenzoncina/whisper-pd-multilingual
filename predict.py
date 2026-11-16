#!/usr/bin/env python3
"""Score Parkinson probability from Whisper encoder features.

The input is a CSV that already contains mean-pooled Whisper-large-v3 encoder
features named whisper_0 .. whisper_1279. Other columns are ignored as features
and copied through to the output when they are identifiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

META_PASSTHROUGH = ("file_name", "speaker", "label", "task", "language")


def whisper_columns(columns) -> list[str]:
    cols = [c for c in columns if str(c).startswith("whisper_")]
    cols.sort(key=lambda name: int(str(name).split("_", 1)[1]))
    return cols


def load_bundle(model_dir: Path):
    meta_path = model_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(model_dir / metadata["model_file"])
    return model, metadata


def align_features(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    expected = list(metadata["feature_names"])
    present = set(whisper_columns(frame.columns))
    missing = [name for name in expected if name not in present]
    if missing:
        preview = ", ".join(missing[:8])
        extra = "" if len(missing) <= 8 else f" ... ({len(missing)} missing)"
        raise ValueError(f"Input is missing Whisper features: {preview}{extra}")
    features = frame[expected].apply(pd.to_numeric, errors="coerce")
    medians = pd.Series(metadata.get("feature_medians") or {}, dtype=float)
    if features.isna().any().any():
        features = features.fillna(medians.reindex(expected))
        features = features.fillna(0.0)
    return features


def score(frame: pd.DataFrame, model, metadata: dict, threshold: float) -> pd.DataFrame:
    features = align_features(frame, metadata)
    probability = model.predict_proba(features)[:, 1]
    predicted = (probability >= threshold).astype(int)
    columns = {col: frame[col].to_numpy() for col in META_PASSTHROUGH if col in frame.columns}
    columns["probability_pd"] = probability
    columns["predicted_label"] = np_where_label(predicted)
    return pd.DataFrame(columns)


def np_where_label(predicted) -> list[str]:
    return ["A" if int(v) == 1 else "C" for v in predicted]


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="CSV with whisper_* columns")
    parser.add_argument("--output", type=Path, required=True, help="CSV to write")
    parser.add_argument("--model-dir", type=Path, default=here / "model")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Probability cutoff for label A. Default: value stored with the model (0.5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, metadata = load_bundle(args.model_dir)
    threshold = float(metadata.get("decision_threshold", 0.5) if args.threshold is None else args.threshold)
    frame = pd.read_csv(args.features)
    scored = score(frame, model, metadata, threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    n_pd = int((scored["predicted_label"] == "A").sum())
    print(
        f"wrote {len(scored)} rows to {args.output} "
        f"(threshold={threshold:.3f}, predicted PD={n_pd}, HC={len(scored) - n_pd})"
    )


if __name__ == "__main__":
    main()
