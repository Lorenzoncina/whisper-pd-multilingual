#!/usr/bin/env python3
"""Write mean-pooled openai/whisper-large-v3 encoder features (whisper_* columns) for wav files.

These are the features the XGBoost classifier was trained on, computed by the same code as the
API (parkinson_classifier_service.py). One row per file:
file_name, speaker, label, task, whisper_0 .. whisper_1279.

Only the first 30 s of each file are analysed (Whisper's input window).
Needs the encoder saved by `python prepare_models.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from parkinson_classifier_service import (
    DEFAULT_CLASSIFIER_DIR,
    DEFAULT_ENCODER_DIR,
    FEATURE_PREFIX,
    MAX_AUDIO_SECONDS,
    AudioDecodeError,
    AudioTooShortError,
    ParkinsonClassifierService,
    load_audio,
)

META_COLUMNS = ["file_name", "speaker", "label", "task"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", type=Path, nargs="+", required=True, help="One or more audio files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, default=DEFAULT_ENCODER_DIR)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--speaker", default="unknown")
    parser.add_argument("--label", default="unknown", help="A = Parkinson's, C = control, if known")
    parser.add_argument("--task", default="ddk")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = ParkinsonClassifierService(
        classifier_dir=DEFAULT_CLASSIFIER_DIR, encoder_dir=args.encoder_dir, device=args.device
    )
    print(f"loaded the Whisper encoder from {args.encoder_dir} on {service.device}")

    rows = []
    for wav in args.wav:
        try:
            audio = load_audio(wav)
        except (AudioDecodeError, AudioTooShortError) as exc:
            print(f"warning: skipping {wav}: {exc}")
            continue
        note = f" (truncated: only the first {MAX_AUDIO_SECONDS:g} s are used)" if audio.truncated else ""
        print(f"embedding {wav}, {audio.duration_seconds:.1f} s{note}")

        vector = service.extract_features(audio.waveform)
        rows.append({
            "file_name": wav.stem,
            "speaker": args.speaker,
            "label": args.label,
            "task": args.task,
            **{f"{FEATURE_PREFIX}{i}": float(value) for i, value in enumerate(vector)},
        })
    if not rows:
        raise RuntimeError("No embeddings were extracted")

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    n_feat = len(frame.columns) - len(META_COLUMNS)
    print(f"saved {len(frame)} rows, {n_feat} whisper features -> {args.output}")


if __name__ == "__main__":
    main()
