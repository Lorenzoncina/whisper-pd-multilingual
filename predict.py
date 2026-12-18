#!/usr/bin/env python3
"""Score Parkinson probability from Whisper encoder features.

The input is a CSV that already contains mean-pooled Whisper-large-v3 encoder
features named whisper_0 .. whisper_1279. Other columns are ignored as features
and copied through to the output when they are identifiers.

Output columns: probability_pd (probability of label A) and predicted_label
(A = Parkinson's disease, C = healthy control), as in the training tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from parkinson_classifier_service import DEFAULT_CLASSIFIER_DIR, LABEL_CODES, ParkinsonClassifierService

META_PASSTHROUGH = ("file_name", "speaker", "label", "task", "language")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True, help="CSV with whisper_* columns")
    parser.add_argument("--output", type=Path, required=True, help="CSV to write")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_CLASSIFIER_DIR)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Probability cutoff for label A. Default: value stored with the model (0.5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # The features already exist: only the classifier is needed, not the Whisper encoder
    service = ParkinsonClassifierService(classifier_dir=args.model_dir, encoder_dir=None)
    threshold = service.threshold if args.threshold is None else float(args.threshold)

    frame = pd.read_csv(args.features)
    probability = service.predict_proba(frame)

    scored = pd.DataFrame({col: frame[col].to_numpy() for col in META_PASSTHROUGH if col in frame.columns})
    scored["probability_pd"] = probability
    scored["predicted_label"] = [LABEL_CODES[int(p >= threshold)] for p in probability]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    n_pd = int((scored["predicted_label"] == "A").sum())
    print(
        f"wrote {len(scored)} rows to {args.output} "
        f"(threshold={threshold:.3f}, predicted PD={n_pd}, HC={len(scored) - n_pd})"
    )


if __name__ == "__main__":
    main()
